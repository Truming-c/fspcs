# Regional Prototype Aggregation for Few-Shot 3D Point Cloud Semantic Segmentation

PyTorch implementation of Global and Local prototype aggregation on a frozen Utonia-Small encoder, followed by prototype fusion and XYZ graph propagation.

The same implementation supports S3DIS and ScanNet. Dataset configurations and the original base training episodes are provided in `configs/`.

## Installation

Use Linux with an NVIDIA GPU and a CUDA development toolkit. The experiments used Python 3.10, PyTorch 2.5.0 and CUDA 12.4.

From this repository's root, obtain the external encoder and sampling code.

```bash
mkdir -p external
git clone https://github.com/Pointcept/Utonia.git external/Utonia
git -C external/Utonia checkout 5fce241d3fd943bdef2db14fdd41fff8b090d98e

git clone https://github.com/ZhaochongAn/COSeg.git external/COSeg
git -C external/COSeg checkout 8f5568eccb17839ad8309f96d025a9d67d5e6f76
```

Create the environment and install the encoder dependencies.

```bash
conda env create -f environment.yml
conda activate fspcs

python -m pip install -r requirements.txt
python -m pip install torch-scatter==2.1.2+pt25cu124 \
    --find-links https://data.pyg.org/whl/torch-2.5.0+cu124.html
python -m pip install spconv-cu124==2.3.8
python -m pip install flash-attn==2.8.3.post2 --no-build-isolation
python -m pip install --no-deps -e external/Utonia
```

COSeg supplies the data sampling functions. Its training environment and pointops extensions are unnecessary for these entry points. The scripts verify the relevant source files against the versions used in the experiments.

## Pretrained encoder

Download `utonia_small.pth` from the [official Utonia model repository](https://huggingface.co/Pointcept/Utonia/tree/main).

```bash
mkdir -p weights
curl --fail --location \
    https://huggingface.co/Pointcept/Utonia/resolve/main/utonia_small.pth \
    --output weights/utonia_small.pth

sha256sum weights/utonia_small.pth
```

The expected SHA-256 is

```text
3d7afb731771556ebdf20abd1b6a1f022d9b9f105db8446f5eff02037f7fceb9
```

The encoder stays frozen during training. The code checks the checkpoint hash before loading it. See [weights/README.md](weights/README.md) for the encoder and head checkpoint formats.

## Datasets

Obtain [S3DIS](http://buildingparser.stanford.edu/dataset.html) and [ScanNet v2](http://www.scan-net.org/) under their dataset terms. Prepare S3DIS room arrays using the [COSeg preprocessing instructions](https://github.com/ZhaochongAn/COSeg#data-preparation). ScanNet requires the original mesh, semantic labels, instance aggregation and segment annotations.

The expected layout is

```text
data/
├── s3dis/
│   ├── Area_1_office_1.npy
│   └── ...
└── scannet/
    ├── tasks/
    │   ├── scannetv2_train.txt
    │   ├── scannetv2_val.txt
    │   └── scannetv2-labels.combined.tsv
    └── scans/
        └── scene0000_00/
            ├── scene0000_00_vh_clean_2.ply
            ├── scene0000_00_vh_clean_2.labels.ply
            ├── scene0000_00_vh_clean_2.0.010000.segs.json
            └── scene0000_00.aggregation.json
```

Set `--dataset-root` to the parent of `s3dis/` and `scannet/`. Existing data can be linked into this layout. The scripts read the source data and save derived blocks under `experiments/`.

[docs/DATASETS.md](docs/DATASETS.md) describes input formats, ScanNet annotations and the preparation steps.

## Head training

Run the following commands from the repository root. Use `DATASET=s3dis` or `DATASET=scannet`.

```bash
DATASET=s3dis
DATA_ROOT=/path/to/data
UTONIA_WEIGHTS=weights/utonia_small.pth
COSEG_ROOT=external/COSeg

python prepare_data.py --dataset "$DATASET" --stage train \
    --dataset-root "$DATA_ROOT"
```

The preparation command prints a path ending in `data/manifest.json`. Assign that path to `TRAIN_MANIFEST`, then train the two heads.

```bash
TRAIN_MANIFEST="experiments/prepare_s3dis_train_<timestamp>/data/manifest.json"

python train_heads.py --dataset "$DATASET" \
    --manifest "$TRAIN_MANIFEST" --weights "$UTONIA_WEIGHTS"
```

Replace `<timestamp>` with the run directory printed by the preparation command. Use the corresponding ScanNet directory when `DATASET=scannet`.

Each fold uses 160 fixed base episodes, comprising 80 1-way and 80 2-way episodes, all with one support per class. The Global and Local heads have separate optimizers and losses. Training runs for five epochs and saves the final epoch checkpoints in the printed `heads/` directory. The same heads are used for all evaluation settings.

## Evaluation

Prepare the novel evaluation block pool.

```bash
python prepare_data.py --dataset "$DATASET" --stage novel \
    --dataset-root "$DATA_ROOT" --coseg-root "$COSEG_ROOT"
```

Assign the printed novel manifest path and the training output directory to the variables below.

```bash
NOVEL_MANIFEST="experiments/prepare_s3dis_novel_<timestamp>/data/manifest.json"
HEAD_DIR="experiments/train_s3dis_<timestamp>/heads"

python evaluate.py --dataset "$DATASET" \
    --manifest "$NOVEL_MANIFEST" --head-dir "$HEAD_DIR" \
    --weights "$UTONIA_WEIGHTS" --coseg-root "$COSEG_ROOT"
```

Use the timestamps and dataset names of the completed runs. The evaluation command covers both folds and all four way/shot settings.

Evaluation uses Fusion + XYZ. Both trained heads are loaded to build fused prototypes, and XYZ graph propagation refines the query scores.

Results are saved in the evaluation run's `results.json`. Scores are fractions in [0, 1]. Multiply by 100 to obtain percentages.

## Evaluation protocol

- S3DIS uses the fourth encoder stage, with 288 channels. ScanNet concatenates five individually normalized stages, giving 972 channels.
- Novel episodes follow the COSeg sampling rules with evaluation seed 123. Each setting uses 1,000 episodes per class for 1-way tasks or 100 episodes per class pair for 2-way tasks. There is one query per class. This gives 30,000 S3DIS episodes and 58,000 ScanNet episodes across both folds and four settings.
- Evaluation accumulates foreground intersection and union for each category, then averages category IoUs within a fold. The setting score is the mean of its two folds. Overall is the mean of the four setting scores.
- XYZ propagation uses 10 neighbors, propagation strength 0.5 and 30 iterations. It operates on query coordinates and predicted scores.

The episodes reconstruct the published sampling distribution. The original authors' episode IDs were unavailable. Inclusive blocks can share boundary points. The paper's input audit found support/query source-point overlap in 183 of 30,000 S3DIS episodes and no overlap within the same raw ScanNet scan. Separation across scans was unverified. Utonia pretraining includes S3DIS and ScanNet. Novel-category results were accessed during development.

## Repository structure

```text
.
├── configs/                 # Dataset settings and fixed base training episodes
├── docs/DATASETS.md         # Data formats and preparation
├── fspcs/
│   ├── prototypes.py        # Global, Local and fused prototype banks
│   ├── encoder.py           # Frozen Utonia adapter
│   ├── training.py          # Feature caching and independent head training
│   ├── evaluation.py        # Episodic prediction and foreground mIoU
│   ├── graph.py             # XYZ graph propagation
│   └── ...
├── weights/README.md        # Encoder download and head checkpoint names
├── prepare_data.py
├── train_heads.py
├── evaluate.py
├── environment.yml
└── requirements.txt
```

Each command writes its configuration, source hashes, dependency versions, console log and completion status to a separate run directory. The entry points have been checked for syntax and command-line imports. Full benchmark reproduction with this package remains unverified.

## Acknowledgements

This implementation uses the pretrained encoder from [Utonia](https://github.com/Pointcept/Utonia) and episode sampling functions from [COSeg](https://github.com/ZhaochongAn/COSeg). Utonia code and pretrained weights retain the licenses stated in their official repositories. The documentation layout follows the environment, data, training and testing sections used by [WARM](https://github.com/JiyunIm00/WARM). [D2M-Net](https://github.com/fhstatue/D2M-Net) provides dataset configurations and separate training/testing options.
