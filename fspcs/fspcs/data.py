"""Category splits and input preparation shared by the paper pipelines."""

import hashlib
from pathlib import Path

import numpy as np

S3DIS_NAMES = [
    "ceiling", "floor", "wall", "beam", "column", "window", "door", "table", "chair",
    "sofa", "bookcase", "board", "clutter"
]
SCANNET_NAMES = [
    "unannotated", "wall", "floor", "chair", "table", "desk", "bed", "bookshelf",
    "sofa", "sink", "bathtub", "toilet", "curtain", "counter", "door", "window",
    "shower curtain", "refrigerator", "picture", "cabinet", "otherfurniture"
]
# Position i maps raw NYU40 ID to COSeg's semantic ID i+1, using names rather than sorted IDs.
SCANNET_NYU40 = [1, 2, 5, 7, 14, 4, 10, 6, 34, 36, 33, 16, 12, 8, 9, 28, 24, 11, 3, 39]
FOLDS = {
    "s3dis": [[3, 11, 10, 0, 8, 4], [6, 1, 9, 7, 2, 5]],
    "scannet": [[10, 6, 7, 19, 3, 13, 12, 5, 14, 2],
                [20, 18, 17, 16, 9, 8, 4, 11, 1, 15]],
}
NAMES = {"s3dis": S3DIS_NAMES, "scannet": SCANNET_NAMES}
IGNORE = 255


def stable_seed(seed, key):
    value = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(value[:8], "little")


def map_scannet_labels(raw):
    raw = np.asarray(raw)
    if not np.issubdtype(raw.dtype, np.integer) or np.any((raw < 0) | (raw > 40)):
        raise ValueError("Expected integer ScanNet NYU40 labels in [0, 40]")
    mapping = np.full(41, IGNORE, dtype=np.int16)
    mapping[SCANNET_NYU40] = np.arange(1, 21)
    return mapping[raw]


def load_scene(dataset, path, align):
    path = Path(path)
    if dataset == "s3dis":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.ndim != 2 or data.shape[1] != 7:
            raise ValueError(
                f"Expected an N x 7 S3DIS XYZRGB/label array, got {path}, {data.shape}")
        raw_label = np.asarray(data[:, 6])
        if not np.isfinite(raw_label).all() or not np.equal(
                raw_label, np.floor(raw_label)).all() or np.any((raw_label < 0)
                                                                | (raw_label > 12)):
            raise ValueError(f"Expected integer S3DIS labels in [0, 12] in {path}")
        coord = np.asarray(data[:, :3], dtype=np.float32).copy()
        color = np.asarray(data[:, 3:6], dtype=np.float32).copy()
        labels = raw_label.astype(np.int16)
    else:
        from plyfile import PlyData
        # ScanNet faces are triangles; mmap them too, avoiding Python parsing
        # of every face when only vertices are needed. plyfile checks lengths.
        read_options = {"mmap": "r", "known_list_len": {"face": {"vertex_indices": 3}}}
        annotations = PlyData.read(path, **read_options)["vertex"].data
        # labels.ply RGB is a semantic palette, not sensor RGB: never use it.
        vertices = PlyData.read(
            path.with_name(path.name.removesuffix(".labels.ply") + ".ply"),
            **read_options)["vertex"].data
        if len(vertices) != len(annotations) or any(
                not np.array_equal(vertices[k], annotations[k])
                for k in ("x", "y", "z")):
            raise ValueError(f"ScanNet mesh / annotation vertex order mismatch: {path}")
        coord = np.stack([vertices[k] for k in ("x", "y", "z")],
                         axis=1).astype(np.float32)
        color = np.stack([vertices[k] for k in ("red", "green", "blue")],
                         axis=1).astype(np.float32)
        labels = map_scannet_labels(annotations["label"])
        if align:
            metadata = path.parent / f"{path.parent.name}.txt"
            lines = [
                line for line in metadata.read_text().splitlines()
                if line.startswith("axisAlignment =")
            ]
            if len(lines) != 1:
                raise ValueError(f"Expected one axisAlignment matrix in {metadata}")
            matrix = np.asarray([float(v) for v in lines[0].split("=", 1)[1].split()],
                                dtype=np.float32).reshape(4, 4)
            coord = coord @ matrix[:3, :3].T + matrix[:3, 3]
    if len(coord) == 0 or not np.isfinite(coord).all() or not np.isfinite(color).all():
        raise ValueError(f"Empty point cloud or nonfinite input in {path}")
    if color.min() < 0 or color.max() > 255:
        raise ValueError(f"Expected RGB values in [0, 255] in {path}")
    return coord, color, labels


def voxel_indices(coord, voxel_size, max_points, seed):
    """One uniformly randomized representative per voxel, without reading any labels."""
    if voxel_size <= 0 or max_points < 1 or len(coord) == 0:
        raise ValueError(
            "voxel_size and max_points must be positive, and input points must be nonempty"
        )
    rng = np.random.default_rng(seed)
    grid = np.floor((coord - coord.min(axis=0)) / voxel_size).astype(np.int64)
    order = rng.permutation(len(coord))
    _, first = np.unique(grid[order], axis=0, return_index=True)
    selected = order[first]
    if len(selected) > max_points:
        selected = rng.choice(selected, max_points, replace=False)
    return np.sort(selected)


def reference_blocks(coord, block_size=1., min_raw_points=1000):
    """Fast inclusive stride=block_size windows, equivalent to the local room2blocks.

    Boundary points may occur in adjacent blocks, including four windows at a
    corner. The scene edge follows ceil((extent-block_size)/stride)+1 exactly.
    Input arrays are never modified.
    """
    if block_size <= 0 or min_raw_points < 1 or not len(coord):
        raise ValueError(
            "block_size and min_raw_points must be positive, and input points must be nonempty"
        )
    xy = np.asarray(coord[:, :2]) - coord[:, :2].min(0)
    size = np.ceil((xy.max(0) - block_size) / block_size).astype(np.int64) + 1
    if np.any(size <= 0):
        return
    bins = np.floor(xy / block_size).astype(np.int64)
    origin = np.arange(len(xy), dtype=np.int64)
    keys, ids = [], []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        chosen = np.ones(len(xy), dtype=bool)
        if dx:
            chosen &= (xy[:, 0] == bins[:, 0] * block_size) & (bins[:, 0] > 0)
        if dy:
            chosen &= (xy[:, 1] == bins[:, 1] * block_size) & (bins[:, 1] > 0)
        bx, by = bins[:, 0] - dx, bins[:, 1] - dy
        chosen &= (bx >= 0) & (bx < size[0]) & (by >= 0) & (by < size[1])
        keys.append(bx[chosen] * size[1] + by[chosen])
        ids.append(origin[chosen])
    keys, ids = np.concatenate(keys), np.concatenate(ids)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    unique, starts, counts = np.unique(sorted_keys,
                                       return_index=True,
                                       return_counts=True)
    for code, start, count in zip(unique, starts, counts):
        if count >= min_raw_points:
            yield (int(code // size[1]),
                   int(code % size[1])), np.sort(ids[order[start:start + count]])


def subset_indices(count, maximum, seed):
    return np.sort(
        np.random.default_rng(seed).choice(count, min(count, maximum), replace=False))
