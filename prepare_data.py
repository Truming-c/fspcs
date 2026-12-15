"""Prepare data for the paper's training or novel episode protocol."""

import argparse
from pathlib import Path

from fspcs.experiment import Experiment, read_json, sha256
from fspcs.pipeline import CONFIG_DIR, load_config
from fspcs.prepare import prepare_novel, prepare_training
from fspcs.protocol import author_namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("s3dis", "scannet"), required=True)
    parser.add_argument("--stage", choices=("train", "novel"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--coseg-root", type=Path)
    parser.add_argument("--scannet-metadata", type=Path)
    args = parser.parse_args()
    if args.stage == "novel" and args.coseg_root is None:
        parser.error("--coseg-root is required for the novel stage")
    with Experiment(f"prepare_{args.dataset}_{args.stage}", args, __doc__) as run:
        config = load_config(args.dataset)
        output = run.path / "data"
        run.update(data=str(args.dataset_root.resolve()),
                   splits=config["folds"],
                   preprocessing=
                   "Inclusive 1 m blocks, sensor RGB and 0.02 m voxels. See README.",
                   episodes="Fixed base training plan or novel episode block pool",
                   seed=config["subset_seed"]
                   if args.stage == "train" else config["eval_seed"])
        if args.stage == "train":
            path = CONFIG_DIR / f"{args.dataset}_train_episodes.json"
            run.update(training_plan_sha256=sha256(path))
            prepare_training(args.dataset_root, output, config, read_json(path))
        else:
            namespace = author_namespace(args.coseg_root, config)
            prepare_novel(args.dataset_root, output, config, namespace,
                          args.scannet_metadata)
        run.update(result=str(output / "manifest.json"))
        print(output / "manifest.json")


if __name__ == "__main__":
    main()
