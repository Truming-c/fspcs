"""A frozen Utonia adapter with deterministic serialization and explicit point mapping."""

import hashlib
from pathlib import Path
import numpy as np
import torch

from .experiment import sha256


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class FrozenUtonia:

    def __init__(self,
                 weights,
                 device="cuda",
                 scale=0.5,
                 voxel_size=0.02,
                 seed=20261119):
        if scale <= 0 or voxel_size <= 0:
            raise ValueError("scale and voxel_size must be positive")
        if not torch.cuda.is_available():
            raise RuntimeError("Utonia requires a CUDA device for sparse convolution")
        import utonia
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2**32))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.device = torch.device(device)
        self.scale, self.voxel_size = scale, voxel_size
        self.model = utonia.load(str(Path(weights).resolve()),
                                 custom_config={
                                     "shuffle_orders": False
                                 }).to(self.device)
        # GridPooling constructs its own shuffle_orders=True and does not inherit
        # the top-level config in the supplied implementation.
        self.serialization_modules = []
        for name, module in self.model.named_modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
                self.serialization_modules.append(name or "<root>")
        self.model.requires_grad_(False)
        self.model.eval()
        self.channels = list(self.model.enc_channels) if hasattr(
            self.model, "enc_channels") else None
        self.before = state_digest(self.model)
        self.weight_sha256 = sha256(weights)
        self.implementation = {
            str(p.relative_to(Path(utonia.__file__).parent)): sha256(p)
            for p in sorted(Path(utonia.__file__).parent.rglob("*.py"))
        }

    @torch.no_grad()
    def encode(self, coord, color, grid_coord=None):
        """Labels are deliberately absent from this interface; output order equals input order."""
        self.model.eval()
        coord = np.asarray(coord, dtype=np.float32)
        color = np.asarray(color, dtype=np.float32)
        if coord.ndim != 2 or coord.shape[
                1] != 3 or color.shape != coord.shape or not np.isfinite(
                    coord).all() or not np.isfinite(color).all():
            raise ValueError("Expected finite N x 3 coordinates and RGB values")
        position = coord * self.scale
        # Keep exactly the voxel origin used before representative selection.
        grid = (np.floor((coord - coord.min(axis=0)) / self.voxel_size).astype(np.int32)
                if grid_coord is None else np.asarray(grid_coord, dtype=np.int32))
        if grid.shape != coord.shape or grid.min() < 0 or len(np.unique(
                grid, axis=0)) != len(coord):
            raise ValueError(
                "Invalid or duplicate voxels. Pass grid_coord from data preparation.")
        data = {
            "coord":
            torch.as_tensor(position, device=self.device),
            "grid_coord":
            torch.as_tensor(grid, device=self.device),
            "feat":
            torch.as_tensor(np.concatenate(
                [position, color / 255.0,
                 np.zeros_like(position)], axis=1),
                            device=self.device),
            "offset":
            torch.tensor([len(coord)], dtype=torch.int32, device=self.device),
        }
        node = self.model(data)
        features, channels = node.feat, [node.feat.shape[1]]
        while "pooling_parent" in node:
            parent = node.pooling_parent
            features = torch.cat([parent.feat, features[node.pooling_inverse]], dim=-1)
            channels.insert(0, parent.feat.shape[1])
            node = parent
        if features.shape[0] != len(coord) or not torch.isfinite(features).all():
            raise RuntimeError(
                "Encoder features contain nonfinite values or have an incorrect point count"
            )
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("Encoder parameters must remain frozen")
        return features.float(), channels

    def verify_frozen(self):
        after = state_digest(self.model)
        if after != self.before:
            raise RuntimeError("Frozen encoder parameters or buffers changed")
        return {
            "state_before":
            self.before,
            "state_after":
            after,
            "unchanged":
            True,
            "trainable_parameters":
            sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "parameters":
            sum(p.numel() for p in self.model.parameters())
        }
