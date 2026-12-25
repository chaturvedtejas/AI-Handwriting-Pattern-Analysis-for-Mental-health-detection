"""Command line: python -m hpa <command>"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import experiments, image_features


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
    p.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("validate", help="check measurements against known distortions")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("audit", help="test whether labels relate to the handwriting")
    p.add_argument("--features", type=Path, default=Path("data/features.csv"))
    p.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    p.add_argument("--out", type=Path)
    p.add_argument("--permutations", type=int, default=200)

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
        for warning in result.warnings:
            print("note:", warning)
    elif args.command == "extract":
        table = experiments.extract_folder(args.folder, args.workers)
        table.to_csv(args.out, index=False, float_format="%.5g")
        print(f"{table.readable.sum()} of {len(table)} images measured -> {args.out}")
    elif args.command == "validate":
        _save(experiments.validate_measurements(args.folder, workers=args.workers), args.out)
    elif args.command == "audit":
        features, labels = pd.read_csv(args.features), pd.read_csv(args.labels)
        _save(experiments.audit_labels(features, labels, args.permutations), args.out)
    else:
        labels = pd.read_csv(args.labels)
        _save(experiments.train_pen_dynamics(args.folder, labels), args.out)
