"""The experiments behind the README: extraction, measurement checks, label audit, training."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import evaluation, image_features, pen_dynamics
from .dass21 import LOWER_LIMITS

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
PLANTED_SHEAR = 8.0


def shear(gray: np.ndarray, degrees: float) -> np.ndarray:
    """Lean a page right by a known angle, widening it so nothing is cut off."""
    k = np.tan(np.radians(degrees))
    rows, cols = gray.shape
    extra = int(np.ceil(abs(k) * rows))
    # output (r, c) samples input (r, c - offset(r)); higher rows move further right
    shift = extra if k < 0 else 0
    matrix = np.array([[1, 0], [k, 1]])
    return ndi.affine_transform(
        gray,
        matrix,
        offset=(0, -k * rows - shift),
        output_shape=(rows, cols + extra),
        order=1,
        mode="nearest",
    )


def _extract_one(path: Path, degrees: float) -> dict:
    row = {"file_name": path.name, "sha1": hashlib.sha1(path.read_bytes()).hexdigest()[:12]}
    try:
        gray = image_features.load_gray(path)
        row |= image_features.analyse(gray).features
        row["readable"] = True
        if degrees:
            try:
                leaned = image_features.analyse(shear(gray, degrees)).features
                row |= {f"sheared_{k}": v for k, v in leaned.items()}
            except image_features.UnreadableImage:
                pass
    except image_features.UnreadableImage:
        row["readable"] = False
    return row


def _images(folder: Path) -> list[Path]:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    return paths


def extract_folder(folder: Path, workers: int = 2, degrees: float = PLANTED_SHEAR) -> pd.DataFrame:
    """Measure every image, plus a sheared copy used as a positive control."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(partial(_extract_one, degrees=degrees), _images(folder), chunksize=4))
    return pd.DataFrame(rows)


def _distort_one(path: Path) -> list[dict]:
    rows = []
    try:
        gray = image_features.load_gray(path)
        base = image_features.analyse(gray)
        for angle in (-10, -5, 5, 10):
            found = image_features.analyse(shear(gray, angle)).features["slant_deg"]
            rows.append(
                {"kind": "shear", "applied": angle, "measured": found - base.features["slant_deg"]}
            )
        small = image_features.analyse(ndi.zoom(gray, 0.75, order=1)).features
        for name in ("line_spacing", "word_gap", "connectedness", "stroke_width"):
            rows.append(
                {
                    "kind": f"scale:{name}",
                    "applied": 1.0,
                    "measured": small[name] / base.features[name],
                }
            )
    except image_features.UnreadableImage:
        pass
    return rows


def validate_measurements(folder: Path, n: int = 40, workers: int = 2) -> dict:
    """Distort real pages by known amounts and check that the features respond."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    paths = _images(folder)
    pick = np.random.default_rng(0).choice(len(paths), min(n, len(paths)), replace=False)
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for rs in pool.map(_distort_one, [paths[i] for i in pick]) for r in rs]
    table = pd.DataFrame(rows)
    sheared = table[table.kind == "shear"]
    error = (sheared.measured - sheared.applied).abs()
    return {
        "pages": int(len(sheared) / 4),
        "slant_median_abs_error_deg": float(error.median()),
        "slant_within_2deg": float((error <= 2).mean()),
        "slant_by_angle": {
            str(a): float(m) for a, m in sheared.groupby("applied").measured.median().items()
        },
        "scale_ratio_median": {
            k.split(":")[1]: float(v)
            for k, v in table[table.kind != "shear"].groupby("kind").measured.median().items()
        },
    }


def _run(job: tuple) -> dict:
    x, y, groups, model, permutations, repeats = job
    return evaluation.evaluate(x, y, groups, model, permutations, repeats).as_dict()


def audit_labels(
    features: pd.DataFrame, labels: pd.DataFrame, permutations: int = 200, workers: int = 4
) -> dict:
    """Do the labels relate to the handwriting at all? Includes a positive control."""
    names = list(image_features.FEATURES)
    data = features[features.readable].merge(labels, on="file_name", validate="one_to_one")
    label_columns = [c for c in labels.columns if c != "file_name"]
    out: dict = {"images": len(features), "readable": int(features.readable.sum()), "labels": {}}
    jobs = {}
    for column in label_columns:
        part = data.dropna(subset=[column])
        x, y, groups = part[names].to_numpy(), part[column].to_numpy(str), part.sha1.to_numpy()
        forest = evaluation.models()["forest"].fit(x, y)
        out["labels"][column] = {"forest_training_accuracy": float(forest.score(x, y))}
        jobs[column, "logistic"] = (x, y, groups, "logistic", permutations, 3)
        # Ink darkness depends on lighting and camera, so repeat without it.
        no_ink = part[[n for n in names if not n.startswith("ink_")]].to_numpy()
        jobs[column, "logistic_no_ink"] = (no_ink, y, groups, "logistic", permutations, 3)
        jobs[column, "forest"] = (x, y, groups, "forest", permutations, 1)
    if len(label_columns) == 2:
        both = labels.dropna()
        out["agreement"] = evaluation.agreement(both[label_columns[0]], both[label_columns[1]])

    # Positive control: lean a random half of the pages and try to detect which.
    usable = data.dropna(subset=["sheared_slant_deg"])
    planted = np.random.default_rng(0).permutation(np.arange(len(usable)) % 2)
    leaned = usable[[f"sheared_{n}" for n in names]].to_numpy()
    x = np.where(planted[:, None] == 1, leaned, usable[names].to_numpy())
    jobs["control", ""] = (x, planted, usable.sha1.to_numpy(), "logistic", permutations, 3)

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        results = dict(zip(jobs, pool.map(_run, jobs.values()), strict=True))
    out["positive_control"] = results.pop(("control", "")) | {"shear_deg": PLANTED_SHEAR}
    for (column, model), result in results.items():
        out["labels"][column][model] = result
    return out


def train_pen_dynamics(folder: Path, labels: pd.DataFrame, permutations: int = 200) -> dict:
    """Evaluate pen-dynamics features against DASS scores, never splitting a person.

    ``labels`` needs columns subject, depression, anxiety, stress. ``subject`` is a
    path relative to ``folder``; every .svc file below it belongs to that person.
    """
    missing = {"subject", *LOWER_LIMITS} - set(labels.columns)
    if missing:
        raise ValueError(f"Labels file is missing columns: {sorted(missing)}")
    if labels.subject.duplicated().any():
        raise ValueError("Each subject must appear once in the labels file")
    rows, skipped = [], 0
    for person in labels.itertuples():
        recordings = []
        for path in sorted((Path(folder) / person.subject).rglob("*.svc")):
            try:
                recordings.append(pen_dynamics.extract(pen_dynamics.read_svc(path)))
            except ValueError:
                skipped += 1
        if recordings:
            mean = pd.DataFrame(recordings).mean().to_dict()
            rows.append(mean | {c: getattr(person, c) for c in ("subject", *LOWER_LIMITS)})
    if len(rows) < 20:
        raise ValueError(f"Only {len(rows)} people with usable recordings; need at least 20")
    table = pd.DataFrame(rows)
    x = table[list(pen_dynamics.FEATURES)].to_numpy()
    out = {"people": len(table), "skipped_recordings": skipped, "targets": {}}
    for target, limits in LOWER_LIMITS.items():
        y = (table[target] >= limits[1]).astype(int).to_numpy()  # above the normal band
        if min(y.sum(), len(y) - y.sum()) < 5:
            out["targets"][target] = {"skipped": "fewer than 5 people in one class"}
            continue
        out["targets"][target] = evaluation.evaluate(x, y, None, "logistic", permutations).as_dict()
    return out
