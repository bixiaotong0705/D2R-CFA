"""Matched-class reweighting and inter-class logit ranking."""

import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F


DRONEVEHICLE_CLASSES = ("car", "truck", "feright_car", "bus", "van")
DRONEVEHICLE_COMPETITORS = (4, 2, 1, -1, 0)


def weights_from_census(census):
    names = census["class_order"]
    if tuple(names) != DRONEVEHICLE_CLASSES:
        raise ValueError(f"Expected DroneVehicle class order {DRONEVEHICLE_CLASSES}")
    train = census["splits"]["train"]
    counts = [train["classes"][name]["targets"] for name in names]
    weights = weights_from_counts(counts)
    identity = {
        "class_order": names,
        "train_counts": counts,
        "train_label_sha256": train["label_tree_sha256"],
        "formula": "clip((max_train_count/class_train_count)**0.25,1,2)",
        "raw_weights": weights,
    }
    identity["statistics_sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return weights, identity


def weights_from_counts(counts):
    if not counts or any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Positive integer train counts required for each class")
    maximum = max(counts)
    return [min(2.0, max(1.0, (maximum / count) ** 0.25)) for count in counts]


class MatchedClassBCE(nn.Module):
    def __init__(self, weights, enabled=True):
        super().__init__()
        weights = torch.as_tensor(weights, dtype=torch.float64)
        if weights.ndim != 1 or not torch.isfinite(weights).all() or (weights < 1).any() or (weights > 2).any():
            raise ValueError("Class weights must be finite and in [1, 2]")
        self.register_buffer("weights", weights)
        self.enabled = bool(enabled)
        self.all_one = torch.equal(weights, torch.ones_like(weights))

    def element_weights(self, target):
        if not self.enabled or self.all_one or not (target > 0).any():
            return torch.ones_like(target)
        with torch.no_grad():
            weights = self.weights.to(device=target.device, dtype=target.dtype)
            normalization = (target * weights).sum() / target.sum()
            return torch.where(target > 0, weights / normalization, torch.ones_like(target))

    def forward(self, logits, target):
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if not self.enabled or self.all_one or not (target > 0).any():
            return loss
        if logits.shape[-1] != self.weights.numel():
            raise ValueError("Class dimension mismatch")
        return loss * self.element_weights(target)


class PairDiscriminationBCE(nn.Module):
    def __init__(self, weights=None, pair_enabled=True, pair_gain=0.1, competitors=DRONEVEHICLE_COMPETITORS):
        super().__init__()
        if pair_gain < 0:
            raise ValueError("Pair gain must be nonnegative")
        self.base = MatchedClassBCE(weights) if weights is not None else nn.BCEWithLogitsLoss(reduction="none")
        self.pair_enabled = pair_enabled
        self.pair_gain = float(pair_gain)
        self.register_buffer("competitor", torch.tensor(competitors, dtype=torch.long))
        self.last_pair_sum = None
        self.last_pair_per_quality = None

    def forward(self, logits, target):
        base = self.base(logits, target)
        if not self.pair_enabled or self.pair_gain == 0:
            self.last_pair_sum = base.detach().new_zeros(())
            self.last_pair_per_quality = self.last_pair_sum
            return base
        competitors = self.competitor.to(logits.device)
        other_logits = logits.index_select(-1, competitors.clamp_min(0))
        valid = competitors >= 0
        pair = target.detach() * valid * F.softplus(other_logits - logits)
        self.last_pair_sum = pair.detach().sum()
        self.last_pair_per_quality = self.last_pair_sum / target.detach().sum().clamp_min(1)
        return base + self.pair_gain * pair
