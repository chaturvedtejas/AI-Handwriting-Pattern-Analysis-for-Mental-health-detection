"""The experiments behind the README: extraction, measurement checks, label audit, training."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from . import evaluation, image_features, pen_dynamics
from .dass21 import LOWER_LIMITS

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
PLANTED_SHEAR = 8.0
PAGE_WORDS = 28  # every photo in the dataset copies the same sentences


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


def _capture(path: Path, gray: np.ndarray) -> dict:
    """Describe the photograph rather than the writing, to test for confounding."""
    with Image.open(path) as image:
        width, height = image.size
        rgb = np.asarray(image.convert("RGB").resize((64, 64)), float).mean(axis=(0, 1))
    paper = ndi.percentile_filter(gray[::16, ::16], 80, size=7)
    return {
        "capture_megapixels": width * height / 1e6,
        "capture_brightness": float(np.median(paper)),
        "capture_shading": float(paper.std() / paper.mean()),
        "capture_warmth": float(rgb[0] / max(rgb[2], 1)),
        "capture_sharpness": float(ndi.laplace(gray).std()),
    }


def _extract_one(job: tuple[Path, int | None], degrees: float) -> dict:
    path, turn = job
    digest = hashlib.sha1(path.read_bytes(), usedforsecurity=False)  # only finds duplicates
    row = {"file_name": path.name, "sha1": digest.hexdigest()[:12]}
    row |= {"readable": False, "problems": ""}
    try:
        gray = image_features.load_gray(path)
        row |= _capture(path, gray)
        result = image_features.analyse(gray, turn)
        row |= result.features
        row |= {"readable": True, "problems": " ".join(result.problems), "turn": result.turn}
        if degrees:
            leaned = shear(np.rot90(gray, result.turn // 90), degrees)
            result = image_features.analyse(leaned, 0)
            if not result.problems:
                row |= {f"sheared_{k}": v for k, v in result.features.items()}
    except image_features.UnreadableImage as error:
        row["problems"] = row["problems"] or str(error)
    return row


def _images(folder: Path) -> list[Path]:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    return paths


def _turns(annotations: pd.DataFrame | None) -> dict[str, int]:
    if annotations is None:
        return {}
    known = annotations.dropna(subset=["turn"])
    return dict(zip(known.file_name, known.turn.astype(int), strict=True))


def extract_folder(
    folder: Path,
    workers: int = 2,
    degrees: float = PLANTED_SHEAR,
    annotations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Measure every image, plus a sheared copy used as a positive control.

    Page direction comes from ``annotations`` when given and is detected otherwise.
    """
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    turns = _turns(annotations)
    jobs = [(path, turns.get(path.name)) for path in _images(folder)]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(partial(_extract_one, degrees=degrees), jobs, chunksize=4))
    return pd.DataFrame(rows)


def _photo_changes(gray: np.ndarray) -> dict[str, np.ndarray]:
    """The same page as it might look in a different photograph."""
    rng = np.random.default_rng(0)
    shade = np.linspace(0.45, 1.0, gray.shape[1])[None, :]
    return {
        "shadow": gray * shade,
        "smaller": ndi.zoom(gray, 0.75, order=1),
        "turned_3deg": ndi.rotate(gray, 3, order=1, mode="nearest"),
        "blur": ndi.gaussian_filter(gray, 1.2),
        "noise": np.clip(gray + rng.normal(0, 0.03, gray.shape), 0, 1),
    }


def _distort_one(job: tuple[Path, int | None]) -> list[dict]:
    path, turn = job
    rows = []
    try:
        gray = image_features.load_gray(path)
        base = image_features.analyse(gray, turn)
    except image_features.UnreadableImage:
        return rows
    if base.problems:
        return rows
    gray = np.rot90(gray, base.turn // 90)
    changes = {f"shear:{a}": shear(gray, a) for a in (-10, -5, 5, 10)} | _photo_changes(gray)
    for name, changed in changes.items():
        try:
            features = image_features.analyse(changed, 0).features
        except image_features.UnreadableImage:
            features = {}
        for feature, value in base.features.items():
            after = features.get(feature, np.nan)
            rows.append((path.name, name, feature, value, after))
    return rows


def validate_measurements(
    folder: Path, n: int = 40, workers: int = 2, annotations: pd.DataFrame | None = None
) -> dict:
    """Change real pages in known ways and check how the features respond."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    paths, turns = _images(folder), _turns(annotations)
    pick = np.random.default_rng(0).choice(len(paths), min(n, len(paths)), replace=False)
    jobs = [(paths[i], turns.get(paths[i].name)) for i in pick]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for rs in pool.map(_distort_one, jobs) for r in rs]
    table = pd.DataFrame(rows, columns=["page", "change", "feature", "before", "after"])
    leaned = table[table.change.str.startswith("shear:") & (table.feature == "slant_deg")]
    applied = leaned.change.str.split(":").str[1].astype(float)
    moved = leaned.after - leaned.before
    error = (moved - applied).abs()
    photo = table[~table.change.str.startswith("shear:")]
    reliability = {
        feature: {
            change: float(part.before.corr(part.after, method="spearman"))
            for change, part in rows.groupby("change")
        }
        for feature, rows in photo.groupby("feature")
    }
    return {
        "pages": int(table.page.nunique()),
        "slant_change": {
            "median_abs_error_deg": float(error.median()),
            "within_2deg": float((error <= 2).mean()),
            "by_angle": {str(a): float(m) for a, m in moved.groupby(applied).median().items()},
        },
        "reliability_spearman": reliability,
    }


def _count_one(job: tuple[Path, int]) -> tuple[int, bool, int, int]:
    path, truth = job
    try:
        result = image_features.analyse(path)
    except image_features.UnreadableImage:
        return truth, True, 0, 0
    return truth, bool(result.problems), len(result.lines), result.n_word_gaps


def validate_lines(folder: Path, annotations: pd.DataFrame, workers: int = 2) -> dict:
    """Compare text-line counts with counts made by eye, fully automatically."""
    out = {}
    for split, part in annotations.dropna(subset=["lines"]).groupby("split"):
        jobs = [(Path(folder) / f, int(n)) for f, n in zip(part.file_name, part.lines, strict=True)]
        with ProcessPoolExecutor(workers) as pool:
            table = pd.DataFrame(
                pool.map(_count_one, jobs), columns=["truth", "flagged", "found", "gaps"]
            )
        error = (table.found - table.truth).abs()
        kept = error[~table.flagged]
        right = table[~table.flagged & (error == 0)]
        extra = (right.gaps - (PAGE_WORDS - right.truth)).abs()
        out[split] = {
            "pages": len(table),
            "exact": int((error == 0).sum()),
            "within_one": int((error <= 1).sum()),
            "passed_quality_check": len(kept),
            "passed_and_exact": int((kept == 0).sum()),
            "word_gaps_median_error": float(extra.median()),
            "word_gaps_within_three": float((extra <= 3).mean()),
        }
    return out


def _looks_sideways(path: Path) -> bool:
    try:
        return image_features.is_sideways(*image_features._contrast(image_features.load_gray(path)))
    except image_features.UnreadableImage:
        return False


def validate_direction(folder: Path, annotations: pd.DataFrame, workers: int = 2) -> dict:
    """Compare the sideways detector with directions checked by eye."""
    known = annotations.dropna(subset=["turn"])
    with ProcessPoolExecutor(workers) as pool:
        said = np.array(
            list(pool.map(_looks_sideways, [Path(folder) / f for f in known.file_name]))
        )
    truth = (known.turn % 180 == 90).to_numpy()
    return {
        "sideways": int(truth.sum()),
        "found": int((said & truth).sum()),
        "others": int((~truth).sum()),
        "false_alarms": int((said & ~truth).sum()),
    }


def _run(job: tuple) -> dict:
    x, y, groups, model, permutations, repeats = job
    return evaluation.evaluate(x, y, groups, model, permutations, repeats).as_dict()


def audit_labels(
    features: pd.DataFrame, labels: pd.DataFrame, permutations: int = 500, workers: int = 4
) -> dict:
    """Do the labels relate to the handwriting at all? Includes a positive control.

    The main tests are every model on every label set, Holm-corrected together. The
    follow-up tests ask where any signal comes from; they are exploratory.
    """
    names = list(image_features.FEATURES)
    capture = [c for c in features.columns if c.startswith("capture_")]
    unmatched = sorted(set(labels.file_name) - set(features.file_name))
    if unmatched:
        raise ValueError(f"Labels without an image: {unmatched}")
    good = features[features.readable & (features.problems.fillna("") == "")]
    data = good.merge(labels, on="file_name", validate="one_to_one")
    label_columns = [c for c in labels.columns if c != "file_name"]
    out: dict = {
        "images": len(features),
        "used": len(good),
        "permutations": permutations,
        "labels": {},
    }
    subsets = {
        "capture_only": capture,
        "ink_only": [n for n in names if n.startswith("ink_")],
        "without_ink": [n for n in names if not n.startswith("ink_")],
        "size_cv_only": ["size_cv"],
        "without_size_cv": [n for n in names if n != "size_cv"],
    }
    jobs = {}
    for column in label_columns:
        part = data.dropna(subset=[column])
        y, groups = part[column].to_numpy(str), part.sha1.to_numpy()
        x = part[names].to_numpy()
        forest = evaluation.models()["forest"].fit(x, y)
        out["labels"][column] = {
            "counts": {k: int(v) for k, v in part[column].value_counts().items()},
            "forest_training_accuracy": float(forest.score(x, y)),
        }
        for model in evaluation.models():
            jobs["main", column, model] = (x, y, groups, model, permutations, 1)
        for name, columns in subsets.items():
            if columns:
                x_part = part[columns].to_numpy()
                jobs["follow_up", column, name] = (x_part, y, groups, "logistic", permutations, 1)
    if len(label_columns) == 2:
        both = labels.dropna()
        out["agreement"] = evaluation.agreement(both[label_columns[0]], both[label_columns[1]])

    # Positive control: lean a random half of the pages and try to detect which.
    usable = data.dropna(subset=["sheared_slant_deg"])
    planted = np.random.default_rng(0).permutation(np.arange(len(usable)) % 2)
    leaned = usable[[f"sheared_{n}" for n in names]].to_numpy()
    x = np.where(planted[:, None] == 1, leaned, usable[names].to_numpy())
    jobs["control", "", ""] = (x, planted, usable.sha1.to_numpy(), "logistic", permutations, 1)

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    slow_first = sorted(jobs, key=lambda k: k[2] not in ("forest", "boosting", "logistic_tuned"))
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        limit = pool.submit(evaluation.detection_limit, data[names].to_numpy())
        found = dict(zip(slow_first, pool.map(_run, [jobs[k] for k in slow_first]), strict=True))
        out["detection_limit"] = limit.result()
    out["positive_control"] = found.pop(("control", "", "")) | {"shear_deg": PLANTED_SHEAR}
    main = {k: r["p_value"] for k, r in found.items() if k[0] == "main"}
    adjusted = evaluation.holm(main)
    for key in jobs:
        if key in found:
            kind, column, name = key
            result = {k: v for k, v in found[key].items() if k not in ("model", "signal")}
            if kind == "main":
                result["p_holm"] = adjusted[key]
            out["labels"][column].setdefault(kind, {})[name] = result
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
