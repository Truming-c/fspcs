"""COSeg-derived episode sampling with a separately supplied upstream checkout."""

import ast
from collections import OrderedDict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .data import FOLDS, stable_seed
from .experiment import read_json, sha256

SOURCE_FILES = {
    "blocks": "preprocess/room2blocks.py",
    "voxel": "util/voxelize.py",
    "prepare": "util/data_util.py",
    "s3dis": "util/s3dis_fs.py",
    "scannet": "util/scannet_v2_fs.py"
}


def source_functions(path, names, namespace, class_name=None):
    tree = ast.parse(Path(path).read_text())
    body = tree.body if class_name is None else next(
        n.body for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == class_name)
    chosen = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in chosen} != set(names):
        raise ValueError(f"Author functions missing: {path}/{names}")
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"),
         namespace)


def author_namespace(root, config):
    paths = {k: Path(root) / v for k, v in SOURCE_FILES.items()}
    dataset = config["dataset"]
    for key, expected in config["coseg_sha256"].items():
        if sha256(paths[key]) != expected:
            raise ValueError(
                f"COSeg source differs from the paper version: {paths[key]}")
    namespace = {"np": np, "torch": torch}
    source_functions(paths["blocks"], ["room2blocks"], namespace)
    source_functions(paths["voxel"], ["fnv_hash_vec"], namespace)
    source_functions(paths[dataset], ["get_test_episode"], namespace,
                     "S3DIS_FS" if dataset == "s3dis" else "Scannetv2_FS")
    return namespace


def cached_voxels(coord, namespace):
    relative = coord - coord.min(0)
    grid = np.floor(relative / np.array(.02)).astype(np.int64)
    key = namespace["fnv_hash_vec"](grid)
    order = np.argsort(key)
    _, counts = np.unique(key[order], return_counts=True)
    return order.astype(np.uint32), counts.astype(np.uint32)


def fast_indices(order, counts, rng):
    counts = counts.astype(np.int64, copy=False)
    slots = np.cumsum(np.insert(
        counts, 0, 0)[:-1]) + rng.randint(0, counts.max(), len(counts)) % counts
    index = order[slots]
    if len(index) > 20480:
        index = index[rng.choice(np.arange(len(index)), 20480, replace=False)]
    return np.asarray(index, dtype=np.int64)


class AuthorBlocks:

    def __init__(self, manifest_path, namespace, maximum_cache_mib=256):
        self.manifest_path = Path(manifest_path)
        self.manifest = read_json(manifest_path)
        self.blocks = {v["id"]: v for v in self.manifest["blocks"]}
        self.dataset = self.manifest["dataset"]
        self.namespace = namespace
        self.cache, self.bytes = OrderedDict(), 0
        self.maximum = maximum_cache_mib * 2**20

    def arrays(self, block_id):
        if block_id in self.cache:
            self.cache.move_to_end(block_id)
            return self.cache[block_id][0]
        descriptor = self.blocks[block_id]
        raw = np.load(self.manifest_path.parent / descriptor["path"],
                      mmap_mode="r",
                      allow_pickle=False)
        with np.load(self.manifest_path.parent / descriptor["voxel_path"],
                     allow_pickle=False) as archive:
            order, counts = archive["order"], archive["counts"]
        result = raw, order, counts
        size = order.nbytes + counts.nbytes
        self.cache[block_id] = result, size
        self.bytes += size
        while self.bytes > self.maximum and len(self.cache) > 1:
            _, (_, removed) = self.cache.popitem(last=False)
            self.bytes -= removed
        return result

    def sample(self, block_id):
        raw, order, counts = self.arrays(block_id)
        selected = fast_indices(order, counts, np.random)
        values = raw[selected]
        relative = values[:, :3] - raw[:, :3].min(0)
        grid = np.floor(relative / np.array(.02)).astype(np.int32)
        coord = (relative - relative.min(0)).astype(np.float32)
        # Encoder-internal centering is the same as in the locked cached model.
        shift = coord.min(0)
        shift[:2] = (shift[:2] + coord[:, :2].max(0)) * .5
        centered = coord - shift
        grid -= grid.min(0)
        if len(np.unique(grid, axis=0)) != len(selected):
            raise ValueError("Original representative grid is not unique")
        return {
            "block_id": block_id,
            "indices": selected.astype(np.uint32),
            "coord": centered,
            "color": values[:, 3:6].astype(np.uint8),
            "grid_coord": grid,
            "semantic": values[:, 6].astype(np.int16),
            "source_index": values[:, 7].astype(np.uint32)
        }


class AuthorEpisodeSampler:

    def __init__(self, blocks, fold, way, shot):
        self.blocks = blocks
        self.classes = np.asarray(FOLDS[blocks.dataset][fold])
        self.class2scans = {
            int(c): blocks.manifest["class2scans"][str(c)]
            for c in self.classes
        }
        self.n_way, self.k_shot, self.n_queries = way, shot, 1

    def sample_test_pointcloud(self, scan_name, sampled_classes, sampled_class,
                               support):
        occurrence = self.blocks.sample(scan_name)
        occurrence["class_id"] = int(sampled_class)
        occurrence["is_support"] = support
        return occurrence, None

    def episode(self, classes, seed):
        # Isolate episode sampling from model/library RNG activity. Sampling
        # distribution is unchanged; these are new tasks, not author's task IDs.
        previous = np.random.get_state()
        try:
            np.random.seed(seed)
            supports, _, queries, _, selected = self.blocks.namespace[
                "get_test_episode"](self, classes)
        finally:
            np.random.set_state(previous)
        ids = [x["block_id"] for x in supports + queries]
        if len(ids) != len(set(ids)):
            raise ValueError("Author episode reused a block")
        return supports, queries, [int(c) for c in selected]


def support_subset(occurrence, maximum=512, seed=20261121):
    mask = occurrence["semantic"] == occurrence["class_id"]
    chosen = []
    for label in (0, 1):
        indices = np.flatnonzero(mask == label)
        if len(indices) > maximum:
            local = np.random.default_rng(
                stable_seed(
                    seed,
                    f"support/{occurrence['block_id']}/{occurrence['class_id']}/{label}"
                )).choice(len(indices), maximum, replace=False)
            indices = indices[local]
        chosen.extend(indices.tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def tasks(dataset, seed):
    for fold in (0, 1):
        for way in (1, 2):
            for shot in (1, 5):
                for classes in combinations(FOLDS[dataset][fold], way):
                    for number in range(1000 if way == 1 else 100):
                        key = f"{dataset}/S{fold}/{way}w{shot}s/{'-'.join(map(str,classes))}/{number:04d}"
                        yield key, fold, way, shot, list(classes), stable_seed(
                            seed, key) % 2**32
