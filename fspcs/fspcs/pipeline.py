"""Frozen feature extraction, head checkpoints and episodic inference."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .data import FOLDS
from .encoder import FrozenUtonia
from .experiment import read_json, sha256
from .prototypes import InterpolatedPrototypeHead, RegionAttentionHead

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
HEADS = {"global": ("semantic", 1), "local": ("geometry", 8)}


def load_config(dataset):
    config = read_json(CONFIG_DIR / f"{dataset}.json")
    if config["dataset"] != dataset or config["folds"] != FOLDS[dataset]:
        raise ValueError("Invalid dataset or category split configuration")
    return config


def make_encoder(weights, config):
    if sha256(weights) != config["encoder_sha256"]:
        raise ValueError("Utonia weight SHA-256 differs from the paper checkpoint")
    return FrozenUtonia(weights, seed=config["encoder_seed"])


def representation(raw, config):
    layers = raw.split(config["channels"], dim=-1)
    mode = config["representation"]
    if mode == "layer3":
        return layers[3]
    if mode == "all_balanced":
        return torch.cat([F.normalize(x, dim=-1) for x in layers], dim=-1)
    raise ValueError(f"Unknown feature representation: {mode}")


def encode_raw(adapter, cloud, config):
    raw, channels = adapter.encode(cloud["coord"], cloud["color"], cloud["grid_coord"])
    if list(channels) != config["channels"]:
        raise ValueError(f"Unexpected encoder channels: {channels}")
    return raw


def encode(adapter, cloud, config):
    return representation(encode_raw(adapter, cloud, config).half().float(), config)


def build_head(config, name):
    mode, count = HEADS[name]
    return RegionAttentionHead(config["dimension"], count=count, method=mode)


def load_head(root, config, fold, name, device):
    path = Path(root) / f"{config['dataset']}_S{fold}_{name}.pth"
    if not path.is_file():
        # Original experiment filenames, with the same head tensors.
        legacy = {"global": "semantic_1", "local": "geometry_8"}[name]
        path = Path(root) / f"{config['dataset']}_S{fold}_{legacy}.pth"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_head(config, name)
    expected = {
        "dimension": config["dimension"],
        "count": model.count,
        "method": model.method,
        "fold": fold,
        "epoch": config["epochs"],
        "seed": config["train_seed"],
        "representation": config["representation"]
    }
    if any(saved.get(k) != v for k, v in expected.items()) or saved.get(
            "dataset", config["dataset"]) != config["dataset"]:
        raise ValueError(f"Head checkpoint metadata mismatch: {path}")
    weight_hash = saved.get("encoder_sha256") or saved.get("weights", {}).get("sha256")
    if weight_hash != config["encoder_sha256"]:
        raise ValueError(f"Head checkpoint encoder mismatch: {path}")
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).requires_grad_(False).eval(), {
        "path": str(path),
        "sha256": sha256(path)
    }


def make_fusion(global_head, local_head):
    return InterpolatedPrototypeHead(global_head, local_head).eval()
