"""Train the Global and Local prototype heads with the fixed base episodes."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from .data import FOLDS, stable_seed, subset_indices
from .experiment import read_json, sha256, write_json
from .pipeline import HEADS, build_head, encode_raw, make_encoder, representation


def support_points(labels, bid, cid, seed):
    mask = np.where(labels == 255, -1, (labels == cid).astype(np.int8))
    pieces = []
    for value in (0, 1):
        candidates = np.flatnonzero(mask == value)
        indices = subset_indices(len(candidates), 512,
                                 stable_seed(seed, f"support/{bid}/{cid}/{value}"))
        pieces.append(candidates[indices])
    if not len(pieces[1]):
        raise ValueError(f"Empty support foreground: {bid}/{cid}")
    index = np.sort(np.concatenate(pieces))
    return index, mask[index]


def query_points(count, bid, episode, epoch, seed):
    return subset_indices(
        count, 2048, stable_seed(seed, f"train-region/{epoch}/{episode['id']}/{bid}"))


def balanced_query_loss(logits, target):
    valid = target != 255
    if not valid.any():
        raise ValueError("Query contains no supervised points")
    losses = F.cross_entropy(logits[valid], target[valid], reduction="none")
    labels = target[valid]
    return torch.stack([losses[labels == c].mean() for c in labels.unique()]).mean()


class TrainingBlocks:

    def __init__(self, manifest, config, cache):
        info = read_json(manifest)
        if info["dataset"] != config["dataset"]:
            raise ValueError("Training manifest belongs to another dataset")
        self.root, self.blocks = manifest.parent, info["blocks"]
        self.config, self.cache = config, cache
        self.verified = set()

    @lru_cache(maxsize=12)
    def block(self, bid):
        descriptor = self.blocks[bid]
        path = self.root / descriptor["path"]
        if bid not in self.verified:
            if sha256(path) != descriptor["sha256"]:
                raise ValueError(f"Training block hash mismatch: {bid}")
            self.verified.add(bid)
        with np.load(path, allow_pickle=False) as raw:
            return dict(raw)

    @lru_cache(maxsize=4)
    def cached(self, bid):
        return tuple(
            np.load(self.cache / f"{bid}_{kind}.npy", mmap_mode="r", allow_pickle=False)
            for kind in ("features", "indices"))

    def features(self, bid, indices, device):
        values, selected = self.cached(bid)
        positions = np.searchsorted(selected, indices)
        if np.any(positions >= len(selected)) or not np.array_equal(
                selected[positions], indices):
            raise ValueError(f"Training features missing requested indices: {bid}")
        features = torch.from_numpy(np.array(values[positions],
                                             dtype=np.float32)).to(device)
        return representation(features, self.config)


def cache_training_features(store, adapter, by_fold, config):
    required = defaultdict(list)
    seed = config["subset_seed"]
    dataset = config["dataset"]
    for fold, tasks in by_fold.items():
        for episode in tasks:
            if (episode["fold"] != fold or episode["role"] != "train"
                    or not set(episode["classes"]) <= set(FOLDS[dataset][1 - fold])):
                raise ValueError(f"Invalid base training episode: {episode['id']}")
            support_ids = [bid for item in episode["support"] for bid in item["blocks"]]
            if set(support_ids) & set(episode["query"]):
                raise ValueError(f"Shared support and query block: {episode['id']}")
            for item in episode["support"]:
                for bid in item["blocks"]:
                    idx, _ = support_points(
                        store.block(bid)["label"], bid, item["class_id"], seed)
                    required[bid].append(idx)
            for bid in episode["query"]:
                for epoch in range(1, config["epochs"] + 1):
                    required[bid].append(
                        query_points(store.blocks[bid]["points"], bid, episode, epoch,
                                     seed))
    store.cache.mkdir()
    for i, (bid, pieces) in enumerate(sorted(required.items()), 1):
        idx = np.unique(np.concatenate(pieces))
        raw = encode_raw(adapter, store.block(bid), config)
        value = raw[idx].half().cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite training features: {bid}")
        np.save(store.cache / f"{bid}_features.npy", value, allow_pickle=False)
        np.save(store.cache / f"{bid}_indices.npy", idx, allow_pickle=False)
        if i % 25 == 0 or i == len(required):
            print(f"Training features {i}/{len(required)}", flush=True)


def train_heads(manifest, plan, config, weights, run):
    torch.set_num_threads(4)
    by_fold = {int(fold): tasks for fold, tasks in plan["episodes"].items()}
    adapter = make_encoder(weights, config)
    device = adapter.device
    store = TrainingBlocks(manifest, config, run.path / "feature_cache")
    cache_training_features(store, adapter, by_fold, config)
    run.update(frozen_encoder=adapter.verify_frozen(),
               encoder_source_sha256=adapter.implementation)
    del adapter

    torch.use_deterministic_algorithms(True)
    out = run.path / "heads"
    out.mkdir()
    seed = config["train_seed"]
    dataset = config["dataset"]
    history, checkpoints = [], {}
    for fold, tasks in sorted(by_fold.items()):
        models = {}
        for name in HEADS:
            torch.manual_seed(seed + fold)
            models[name] = build_head(config, name).to(device)
        optimizers = {
            n: torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001)
            for n, m in models.items()
        }
        for epoch in range(1, config["epochs"] + 1):
            losses = {n: [] for n in models}
            for step in np.random.default_rng(seed + epoch).permutation(len(tasks)):
                episode = tasks[int(step)]
                supports, queries = [], []
                for item in episode["support"]:
                    for bid in item["blocks"]:
                        cloud = store.block(bid)
                        cid = item["class_id"]
                        idx, mask = support_points(cloud["label"], bid, cid,
                                                   config["subset_seed"])
                        supports.append({
                            "features": store.features(bid, idx, device),
                            "mask": torch.as_tensor(mask, device=device),
                            "coord": cloud["coord"][idx],
                            "class_id": cid
                        })
                for bid in episode["query"]:
                    cloud = store.block(bid)
                    idx = query_points(len(cloud["label"]), bid, episode, epoch,
                                       config["subset_seed"])
                    semantic = cloud["label"][idx]
                    target = np.where(
                        (semantic == 255) | np.isin(semantic, FOLDS[dataset][fold]),
                        255, 0).astype(np.int64)
                    for local, cid in enumerate(episode["classes"], 1):
                        target[semantic == cid] = local
                    queries.append((store.features(bid, idx, device),
                                    torch.as_tensor(target, device=device)))
                for name, model in models.items():
                    bank = model.prototypes(supports, episode["classes"])
                    loss = torch.stack([
                        balanced_query_loss(model.logits(x, bank), y)
                        for x, y in queries
                    ]).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    optimizers[name].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   5.,
                                                   error_if_nonfinite=True)
                    optimizers[name].step()
                    losses[name].append(float(loss.detach()))
            row = dict(fold=fold,
                       epoch=epoch,
                       loss={
                           n: float(np.mean(v))
                           for n, v in losses.items()
                       })
            print(row, flush=True)
            history.append(row)
            write_json(run.path / "history.json", history)
        for name, model in models.items():
            path = out / f"{dataset}_S{fold}_{name}.pth"
            torch.save(
                dict(state_dict=model.cpu().state_dict(),
                     dataset=dataset,
                     fold=fold,
                     dimension=config["dimension"],
                     method=model.method,
                     count=model.count,
                     epoch=config["epochs"],
                     seed=seed,
                     representation=config["representation"],
                     encoder_sha256=config["encoder_sha256"]), path)
            checkpoints[f"S{fold}/{name}"] = dict(path=str(path), sha256=sha256(path))
        run.update(checkpoints=checkpoints)
    return out
