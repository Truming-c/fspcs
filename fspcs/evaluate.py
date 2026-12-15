"""Evaluate Fusion + XYZ on S3DIS or ScanNet novel episodes."""

import argparse
from pathlib import Path

from fspcs.evaluation import evaluate
from fspcs.experiment import Experiment, sha256
from fspcs.pipeline import load_config
from fspcs.protocol import author_namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("s3dis", "scannet"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--coseg-root", type=Path, required=True)
    parser.add_argument("--weights",
                        type=Path,
                        required=True,
                        help="External Utonia-Small checkpoint")
    parser.add_argument("--head-dir", type=Path, required=True)
    args = parser.parse_args()
    with Experiment(f"evaluate_{args.dataset}_fusion_xyz", args, __doc__) as run:
        config = load_config(args.dataset)
        run.update(
            method="fusion_xyz",
            data=dict(manifest=str(args.manifest), sha256=sha256(args.manifest)),
            preprocessing=
            "COSeg-derived block preparation and occurrence-specific voxel sampling",
            splits=config["folds"],
            episodes="1 or 2 way, 1 or 5 shot, one query per class",
            seeds={
                key: config[key]
                for key in ("eval_seed", "subset_seed", "encoder_seed")
            },
            weights=dict(path=str(args.weights),
                         sha256=sha256(args.weights),
                         heads=str(args.head_dir)),
            metrics=
            "Foreground class IoU from pooled intersection and union, averaged over classes, folds, and settings",
            graph={
                "k": 10,
                "alpha": .5,
                "iterations": 30
            })
        result = evaluate(args, config, author_namespace(args.coseg_root, config), run)
        run.update(result=str(run.path / "results.json"))
        print(result["by_setting"], "Overall", result["overall"])


if __name__ == "__main__":
    main()
