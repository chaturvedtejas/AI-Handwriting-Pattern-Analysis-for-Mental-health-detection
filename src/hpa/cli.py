"""Command line: python -m hpa <command>"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from . import experiments, image_features


def _versions() -> dict[str, str]:
    """What produced a result, so it can be reproduced."""
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "pillow")
    return {"python": platform.python_version()} | {p: version(p) for p in packages}


def _save(result: dict, path: Path | None) -> None:
    text = json.dumps(result, indent=2)
    print(text)
    if path:
        path.write_text(text + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hpa", description="Handwriting pattern analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("measure", help="measure one image")
    p.add_argument("image", type=Path)

    p = sub.add_parser("extract", help="measure a folder of images into a CSV")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/features.csv"))
    p.add_argument("--annotations", type=Path, help="CSV with known page directions")
    p.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("validate", help="check measurements against known changes")
    p.add_argument("folder", type=Path)
    p.add_argument("--annotations", type=Path, help="CSV with directions and line counts")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("audit", help="test whether labels relate to the handwriting")
    p.add_argument("--features", type=Path, default=Path("data/features.csv"))
    p.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    p.add_argument("--out", type=Path)
    p.add_argument("--permutations", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("train-pen", help="evaluate pen recordings against DASS scores")
    p.add_argument("folder", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if args.command == "measure":
        try:
            result = image_features.analyse(args.image)
        except image_features.UnreadableImage as error:
            parser.exit(1, f"{error}\n")
        _save(result.features, None)
        for warning in result.problems + result.warnings:
            print("note:", warning)
    elif args.command == "extract":
        notes = pd.read_csv(args.annotations) if args.annotations else None
        table = experiments.extract_folder(args.folder, args.workers, annotations=notes)
        table.to_csv(args.out, index=False, float_format="%.5g")
        passed = (table.readable & (table.problems == "")).sum()
        print(f"{passed} of {len(table)} images passed the quality check -> {args.out}")
    elif args.command == "validate":
        notes = pd.read_csv(args.annotations) if args.annotations else None
        result = experiments.validate_measurements(
            args.folder, workers=args.workers, annotations=notes
        )
        if notes is not None:
            result["line_counts"] = experiments.validate_lines(args.folder, notes, args.workers)
            result["direction"] = experiments.validate_direction(args.folder, notes, args.workers)
        _save(result | {"versions": _versions()}, args.out)
    elif args.command == "audit":
        features, labels = pd.read_csv(args.features), pd.read_csv(args.labels)
        result = experiments.audit_labels(features, labels, args.permutations, args.workers)
        _save(result | {"versions": _versions()}, args.out)
    else:
        labels = pd.read_csv(args.labels)
        _save(experiments.train_pen_dynamics(args.folder, labels), args.out)
