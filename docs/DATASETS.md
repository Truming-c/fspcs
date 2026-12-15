# Data preparation

## S3DIS

Download S3DIS version 1.2 and follow the room collection step in [COSeg](https://github.com/ZhaochongAn/COSeg#data-preparation). For example, from the COSeg preprocessing directory, run

```bash
python collect_s3dis_data.py \
    --data_path /path/to/Stanford3dDataset_v1.2_Aligned_Version \
    --save_path /path/to/processed_s3dis
```

The collector writes room arrays under `/path/to/processed_s3dis/scenes/`. Link that directory to `DATA_ROOT/s3dis`, or copy its room `.npy` files there.

Each file must contain an `N x 7` float64 array.

| Columns | Contents |
| --- | --- |
| 0–2 | XYZ coordinates in meters |
| 3–5 | Original RGB values in [0, 255] |
| 6 | Integer semantic labels in [0, 12] |

Keep the original room filenames, point order and numeric precision. The training episode files refer to room names and block windows. Novel preparation expects the original scene arrays before the COSeg `room2blocks.py` step.

## ScanNet v2

Use the original ScanNet v2 files. Place each scan's files under `DATA_ROOT/scannet/scans/sceneNNNN_RR/`.

| File suffix | Contents |
| --- | --- |
| `_vh_clean_2.ply` | Mesh vertices and sensor RGB |
| `_vh_clean_2.labels.ply` | NYU40 semantic labels in the same vertex order |
| `_vh_clean_2.0.010000.segs.json` | Segment assignments |
| `.aggregation.json` | Instance groups and semantic category names |

Place the official training/validation scan lists and `scannetv2-labels.combined.tsv` under `DATA_ROOT/scannet/tasks/`. Scan IDs may appear as `scene0000_00` or `scene0000_00_vh_clean_2` in the split lists.

Training reads semantic labels from the annotation mesh and RGB from the original mesh. Novel block preparation follows the COSeg instance-group and vertex ordering. The label mesh's display colors encode semantic classes and must not be used as sensor RGB. Axis alignment is disabled in this pipeline.

If the aggregation and segment JSON files are stored together in a flat directory, pass that directory during novel data preparation.

```bash
python prepare_data.py --dataset scannet --stage novel \
    --dataset-root /path/to/data --coseg-root external/COSeg \
    --scannet-metadata /path/to/scannet_metadata
```

The flat metadata directory must contain the scene ID in each filename. Training preparation does not use this option.

## Generated data

Training preparation creates only the blocks referenced by the fixed training episode lists. It preserves the original 1 m inclusive block windows, deterministic 0.02 m voxel representatives and point cap of 20,480.

Novel preparation builds the full raw block pool. Blocks contain at least 1,000 raw points. A class is eligible for a block when its point count is strictly greater than `max(100, floor(0.05 * raw_points))`. Voxel representatives are sampled per episode occurrence during evaluation.

The expected populations are 7,547 S3DIS blocks and 36,350 ScanNet blocks. Preparation checks the population and the sampling-source hashes before evaluation.

Each preparation command creates a new directory under `experiments/`.

```text
experiments/prepare_<dataset>_<stage>_<timestamp>/
├── console.log
├── record.json
├── record.md
└── data/
    ├── manifest.json
    └── ... generated block files
```

Pass this run's `data/manifest.json` to the training or evaluation command. Source datasets stay at the paths supplied by `--dataset-root`.
