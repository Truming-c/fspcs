"""Train Global and Local independently on the original fixed base episodes."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from fspcs.experiment import Experiment, read_json, sha256
from fspcs.pipeline import CONFIG_DIR, load_config
from fspcs.training import train_heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("s3dis", "scannet"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights",
                        type=Path,
                        required=True,
                        help="External Utonia-Small checkpoint")
    args = parser.parse_args()
    with Experiment(f"train_{args.dataset}", args, __doc__) as run:
        config = load_config(args.dataset)
        plan = CONFIG_DIR / f"{args.dataset}_train_episodes.json"
        run.update(
            data=dict(manifest=str(args.manifest), sha256=sha256(args.manifest)),
            preprocessing=
            "Real RGB, 2 cm voxelization, frozen Utonia, FP16 feature storage",
            splits=config["folds"],
            episodes=
            "160 fixed base episodes per fold, 80 1-way and 80 2-way, all 1-shot",
            seeds={
                key: config[key]
                for key in ("train_seed", "subset_seed", "encoder_seed")
            },
            training="Independent AdamW optimizers, 5 epochs, final epoch checkpoint",
            training_plan_sha256=sha256(plan),
            weights=dict(path=str(args.weights), sha256=sha256(args.weights)),
            metrics="Class-balanced query cross entropy on base classes")
        out = train_heads(args.manifest, read_json(plan), config, args.weights, run)
        run.update(result=str(out))
        print(out)


if __name__ == "__main__":
    main()
