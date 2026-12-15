"""Prepare the fixed base training blocks and full novel evaluation pools."""

import csv
import io
from pathlib import Path

import numpy as np
from plyfile import PlyData

from .data import FOLDS, load_scene, reference_blocks, stable_seed, voxel_indices
from .experiment import read_json, write_json, sha256
from .protocol import cached_voxels


def scannet_scene(scene, root, metadata, names, raw2class):
    directory = root / "scannet/scans" / scene
    mesh_path = directory / f"{scene}_vh_clean_2.ply"
    labels_path = directory / f"{scene}_vh_clean_2.labels.ply"
    seg_path = metadata / f"{scene}_vh_clean_2.0.010000.segs.json"
    agg_path = metadata / f"{scene}.aggregation.json"
    segments = np.asarray(read_json(seg_path)["segIndices"])
    mesh = PlyData.read(mesh_path,
                        mmap="r",
                        known_list_len={"face": {
                            "vertex_indices": 3
                        }})["vertex"].data
    annotations = PlyData.read(labels_path,
                               mmap="r",
                               known_list_len={"face": {
                                   "vertex_indices": 3
                               }})["vertex"].data
    if len(segments) != len(mesh) or len(mesh) != len(annotations):
        raise ValueError(f"ScanNet vertex ordering mismatch: {scene}")
    if any(not np.array_equal(mesh[k], annotations[k]) for k in ("x", "y", "z")):
        raise ValueError("Mesh/label vertex coordinates differ")
    points = np.zeros((len(mesh), 6), dtype=np.float32)
    for j, key in enumerate(("x", "y", "z", "red", "green", "blue")):
        points[:, j] = mesh[key]
    # Preserve original instance group order, segment list order and vertex order.
    order = np.argsort(segments, kind="stable")
    seg_ids, starts, counts = np.unique(segments[order],
                                        return_index=True,
                                        return_counts=True)
    by_segment = {
        int(s): order[start:start + count]
        for s, start, count in zip(seg_ids, starts, counts)
    }
    arrays, indices = [], []
    for group in read_json(agg_path)["segGroups"]:
        ids = np.concatenate([by_segment[s] for s in group["segments"]])
        cid = raw2class.get(group["label"], 0)
        arrays.append(np.concatenate((points[ids], np.full((len(ids), 1), cid)),
                                     axis=1))
        indices.append(ids)
    raw = np.concatenate(arrays)
    selected = np.concatenate(indices)
    return raw, selected


def scene_ids(root):
    split_paths = [
        root / "scannet/tasks" / f"scannetv2_{s}.txt" for s in ("train", "val")
    ]
    return sorted({
        Path(line.strip()).stem.removesuffix("_vh_clean_2")
        for path in split_paths
        for line in path.read_text().splitlines() if line.strip()
    })


def prepare_training(root, output, config, plan):
    dataset = config["dataset"]
    needed = {}
    for bid, block in plan["blocks"].items():
        needed.setdefault(block["scene"],
                          {})[tuple(block["window"])] = (bid, block["points"])
    blocks = {}
    output.mkdir()
    for scene, windows in sorted(needed.items()):
        path = (root / "s3dis" / f"{scene}.npy" if dataset == "s3dis" else root /
                "scannet/scans" / scene / f"{scene}_vh_clean_2.labels.ply")
        coord, color, label = load_scene(dataset, path, align=False)
        if dataset == "scannet":
            label = np.where(label == 255, 0, label).astype(np.int16)
        for window, raw in reference_blocks(coord, 1., 1000):
            if window not in windows:
                continue
            bid, expected = windows[window]
            chosen = raw[voxel_indices(coord[raw], .02, 20480,
                                       stable_seed(config["subset_seed"], bid))]
            if len(chosen) != expected:
                raise ValueError(f"Training block point count changed: {bid}")
            bcoord = coord[chosen].copy()
            shift = bcoord.min(0)
            shift[:2] = (shift[:2] + bcoord[:, :2].max(0)) * .5
            bcoord -= shift
            grid = np.floor((coord[chosen] - coord[raw].min(0)) / .02).astype(np.int32)
            grid -= grid.min(0)
            path = output / (bid + ".npz")
            np.savez(path,
                     coord=bcoord,
                     color=color[chosen].astype(np.uint8),
                     label=label[chosen],
                     source_index=chosen,
                     coord_shift=shift,
                     grid_coord=grid)
            blocks[bid] = {
                "path": path.name,
                "points": len(chosen),
                "sha256": sha256(path)
            }
    if blocks.keys() != plan["blocks"].keys():
        raise ValueError(
            f"Missing training blocks: {sorted(plan['blocks'].keys() - blocks.keys())[:5]}"
        )
    write_json(output / "manifest.json", {"dataset": dataset, "blocks": blocks})


def prepare_novel(root, output, config, namespace, metadata_root):
    dataset, names = config["dataset"], config["class_names"]
    output.mkdir()
    (output / "blocks").mkdir()
    if dataset == "s3dis":
        scenes = [p.stem for p in sorted((root / "s3dis").glob("*.npy"))]
    else:
        scenes = scene_ids(root)
        label_map = (root / "scannet/tasks/scannetv2-labels.combined.tsv").read_text()
        if "\t" not in label_map and "\\t" in label_map:
            label_map = label_map.replace("\\t", "\t").replace("\\r", "")
        raw2class = {
            row["raw_category"]:
            names.index(row["nyu40class"]) if row["nyu40class"] in names else 0
            for row in csv.DictReader(io.StringIO(label_map), delimiter="\t")
        }
    blocks = []
    class2scans = {str(c): [] for c in range(len(names))}
    for number, scene in enumerate(scenes, 1):
        if dataset == "s3dis":
            raw = np.load(root / "s3dis" / f"{scene}.npy", allow_pickle=False)
            if raw.ndim != 2 or raw.shape[1] != 7 or raw.dtype != np.float64:
                raise ValueError(
                    f"Expected COSeg-format N x 7 float64 S3DIS scene: {scene}")
            indices = np.arange(len(raw))
        else:
            metadata = metadata_root if metadata_root else root / "scannet/scans" / scene
            raw, indices = scannet_scene(scene, root, metadata, names, raw2class)
        labels = raw[:, 6]
        if (not np.isfinite(raw).all() or not np.equal(labels, np.floor(labels)).all()
                or labels.min() < 0 or labels.max() >= len(names)):
            raise ValueError(f"Invalid source points or labels: {scene}")
        indexed = np.concatenate((raw, indices[:, None]), axis=1)
        for j, block in enumerate(namespace["room2blocks"](indexed, 1., 1., 1000)):
            bid = f"{scene}_block_{j}"
            block_path, voxel_path = f"blocks/{bid}.npy", f"blocks/{bid}_voxels.npz"
            order, counts = cached_voxels(block[:, :3], namespace)
            np.save(output / block_path, block, allow_pickle=False)
            np.savez(output / voxel_path, order=order, counts=counts)
            ids, sizes = np.unique(block[:, 6].astype(np.int16), return_counts=True)
            threshold = max(100, int(.05 * len(block)))
            for cid, size in zip(ids, sizes):
                if size > threshold:
                    class2scans[str(cid)].append(bid)
            blocks.append({"id": bid, "path": block_path, "voxel_path": voxel_path})
        if number % 20 == 0 or number == len(scenes):
            print(f"{dataset}: {number}/{len(scenes)} scenes, {len(blocks)} blocks",
                  flush=True)
    if len(blocks) != config["novel_block_count"]:
        raise ValueError(f"Evaluation block population changed: {len(blocks)}")
    if min(len(class2scans[str(c)]) for c in sum(FOLDS[dataset], [])) < 12:
        raise ValueError("Insufficient episode candidates")
    write_json(
        output / "manifest.json", {
            "dataset": dataset,
            "blocks": blocks,
            "class2scans": class2scans,
            "coseg_sha256": config["coseg_sha256"]
        })
