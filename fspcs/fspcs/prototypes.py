"""Regional attention and prototype matching."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def normalize(features):
    if features.ndim != 2 or len(features) == 0 or not torch.isfinite(features).all():
        raise ValueError("Expected a nonempty matrix of finite point features")
    if torch.any(torch.linalg.vector_norm(features, dim=-1) < 1e-8):
        raise ValueError("Cosine matching requires nonzero feature vectors")
    return F.normalize(features.float(), dim=-1)


class RegionAttentionHead(nn.Module):

    def __init__(self,
                 dimension,
                 count=8,
                 attention_dimension=64,
                 region_size=.15,
                 method="geometry",
                 temperature=.1):
        super().__init__()
        if method not in ("semantic", "geometry"):
            raise ValueError("Unknown prototype construction")
        if min(dimension, count, attention_dimension, region_size, temperature) <= 0:
            raise ValueError(
                "Head dimensions, region size and temperature must be positive")
        self.method, self.count = method, count
        self.region_size, self.temperature = region_size, temperature
        self.query = nn.Linear(dimension, attention_dimension, bias=False)
        self.key = nn.Linear(dimension, attention_dimension, bias=False)
        if method == "geometry":
            self.geometry_strength = nn.Parameter(torch.tensor(math.log(
                math.expm1(1.))))

    def regions(self, features, coordinates):
        xyz = np.asarray(coordinates, dtype=np.float64)
        if xyz.shape != (len(features), 3) or not np.isfinite(xyz).all():
            raise ValueError("Support coordinates must align with features")
        # Subtract the support-mask origin for translation-invariant grouping.
        cells = np.floor((xyz - xyz.min(0)) / self.region_size).astype(np.int64)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        membership = torch.as_tensor(inverse, device=features.device)
        weights = (torch.arange(
            int(inverse.max()) + 1,
            device=features.device)[:, None] == membership[None]).to(features.dtype)
        weights = weights / weights.sum(-1, keepdim=True)
        values = weights @ features
        positions = weights @ torch.as_tensor(
            xyz - xyz.min(0), dtype=features.dtype, device=features.device)
        return values, positions

    @torch.no_grad()
    def anchors(self, values):
        features = F.normalize(values, dim=-1)
        first = int((features @ features.mean(0)).argmax())
        selected = [first]
        closest = features @ features[first]
        for _ in range(1, min(self.count, len(values))):
            candidate = int(closest.argmin())
            if candidate in selected:
                break
            selected.append(candidate)
            closest = torch.maximum(closest, features @ features[candidate])
        return selected

    def aggregate(self, features, coordinates):
        if not len(features):
            return features.new_zeros(1, features.shape[1]), None
        features = normalize(features)
        values, positions = self.regions(features, coordinates)
        selected = self.anchors(values)
        keys = F.normalize(values, dim=-1)
        scores = self.query(keys[selected]) @ self.key(keys).T / math.sqrt(
            self.query.out_features)
        if self.method == "geometry":
            squared = (positions[selected, None] - positions[None]).square().sum(-1)
            # Ninth closest includes self and eight neighbours, or all available.
            scale = squared.sort(-1).values[:, min(8, len(values) - 1)].clamp_min(1e-6)
            scores = scores - F.softplus(self.geometry_strength) * squared / scale[:,
                                                                                   None]
        attention = scores.softmax(-1)
        return F.normalize(attention @ values, dim=-1), attention

    def prototypes(self, supports, classes):
        groups = [[] for _ in range(len(classes) + 1)]
        for support in supports:
            features, mask = support["features"], support["mask"]
            if mask.shape != (len(features), ) or not torch.all(
                (mask == -1) | (mask == 0) | (mask == 1)):
                raise ValueError(
                    "Support requires an aligned binary mask with optional ignore=-1")
            if support["class_id"] not in classes or not torch.any(mask == 1):
                raise ValueError(
                    "Missing target support points or unknown episode class")
            for label, local in ((0, 0), (1, classes.index(support["class_id"]) + 1)):
                chosen = mask == label
                coord = np.asarray(support["coord"])[chosen.cpu().numpy()]
                proto, _ = self.aggregate(features[chosen], coord)
                groups[local].append(proto)
        if any(not shots for shots in groups):
            raise ValueError("Missing support class")
        return groups

    def logits(self, query_features, prototypes):
        query = normalize(query_features)
        # Data-dependent anchors across shots do not share slot identities.
        return torch.stack([
            torch.stack([(query @ p.T).max(-1).values for p in shots]).mean(0)
            for shots in prototypes
        ],
                           dim=-1) / self.temperature


class InterpolatedPrototypeHead(nn.Module):

    def __init__(self, global_head, local_head):
        super().__init__()
        self.global_head, self.local_head = global_head, local_head
        if global_head.count != 1 or global_head.temperature != local_head.temperature:
            raise ValueError("One global prototype and matching temperatures required")

    def prototypes(self, supports, classes):
        global_groups = self.global_head.prototypes(supports, classes)
        local_groups = self.local_head.prototypes(supports, classes)
        output = []
        for globals_, locals_ in zip(global_groups, local_groups):
            if len(globals_) != len(locals_):
                raise ValueError("Support shot grouping changed")
            output.append(
                [F.normalize((g + p) * .5, dim=-1) for g, p in zip(globals_, locals_)])
        return output

    def logits(self, query_features, prototypes):
        return self.local_head.logits(query_features, prototypes)
