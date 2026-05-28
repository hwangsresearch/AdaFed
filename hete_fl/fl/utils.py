"""
FL weight extraction / injection utilities.

Handles the canonical key conversion between different model architectures
that share the same underlying backbone weights (e.g., ResNet-34 used
by TCP, TransFuser, LAV with different attribute naming).

Four sharing tiers:
  - resnet34_backbone: TCP, TransFuser, LAV
  - resnet50_backbone: InterFuser, ReasonNet, VAD, UniAD
  - bev_encoder:       TransFuser, InterFuser, LAV, ReasonNet
  - bev_lift:          VAD, UniAD
"""

from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn


# ── Tier → {model_name: attribute_name} mapping ──────────────
# None means special handling (TransFuser multiscale)

TIER_CONFIG = {
    "resnet34_backbone": {
        "TCP": "backbone",
        "TransFuser": None,        # img_stem + img_layer1..4
        "LAV": "img_backbone",
    },
    "resnet50_backbone": {
        "InterFuser": "img_backbone",
        "ReasonNet": "img_backbone",
        "VAD": "backbone",
        "UniAD": "backbone",
    },
    "bev_encoder": {
        "TransFuser": "lidar_backbone",   # BEVEncoderMultiscale
        "InterFuser": "lidar_backbone",   # BEVEncoder
        "LAV": "lidar_backbone",          # BEVEncoder
        "ReasonNet": "lidar_backbone",    # BEVEncoder
    },
    "bev_lift": {
        "VAD": "bev_lift",
        "UniAD": "bev_lift",
    },
}


# TransFuser image backbone: multiscale attrs → nn.Sequential index keys
# build_resnet34_multiscale returns (stem, layer1, layer2, layer3, layer4)
# where stem = Sequential(conv1, bn1, relu, maxpool)
# build_resnet34 returns Sequential(conv1, bn1, relu, maxpool, layer1..4)
# So: img_stem.X.* → X.*, img_layer{i}.* → {i+3}.*  (layer1=idx4, layer2=idx5, ...)
_TF_IMG_TO_CANONICAL = {
    "img_stem.": "",           # stem submodule keys map to index 0-3
    "img_layer1.": "4.",
    "img_layer2.": "5.",
    "img_layer3.": "6.",
    "img_layer4.": "7.",
}

# Reverse: canonical → TransFuser
_TF_IMG_FROM_CANONICAL = {v: k for k, v in _TF_IMG_TO_CANONICAL.items()}

# BEVEncoderMultiscale (stem.0=conv, stem.1=bn, stem.2=relu, stem.3=maxpool, layer1..4)
# BEVEncoder (conv1, bn1, relu, maxpool, layer1..4)
_BEV_MULTISCALE_TO_CANONICAL = {
    "stem.0.": "conv1.",
    "stem.1.": "bn1.",
    # stem.2 (relu) and stem.3 (maxpool) have no params
}

_BEV_MULTISCALE_FROM_CANONICAL = {v: k for k, v in _BEV_MULTISCALE_TO_CANONICAL.items()}


def get_model_tiers(model_name: str) -> list[str]:
    """Return list of tiers this model participates in."""
    tiers = []
    for tier, members in TIER_CONFIG.items():
        if model_name in members:
            tiers.append(tier)
    return tiers


def extract_shared_weights(
    model: nn.Module,
    model_name: str,
    tier: str,
) -> OrderedDict:
    """
    Extract shared-tier weights from a model, converting to canonical keys.

    Returns an OrderedDict with canonical key names so weights from different
    models in the same tier can be averaged together.
    """
    if tier not in TIER_CONFIG:
        raise ValueError(f"Unknown tier: {tier}")
    if model_name not in TIER_CONFIG[tier]:
        raise ValueError(f"{model_name} not in tier {tier}")

    sd = model.state_dict()

    # Special case: TransFuser image backbone (multiscale attrs)
    if tier == "resnet34_backbone" and model_name == "TransFuser":
        return _extract_transfuser_img(sd)

    # Special case: TransFuser BEV (BEVEncoderMultiscale)
    if tier == "bev_encoder" and model_name == "TransFuser":
        return _extract_bev_multiscale(sd, "lidar_backbone.")

    # General case: single attribute prefix
    attr_name = TIER_CONFIG[tier][model_name]
    prefix = attr_name + "."
    canonical = OrderedDict()
    for k, v in sd.items():
        if k.startswith(prefix):
            canonical_key = k[len(prefix):]
            canonical[canonical_key] = v.clone().cpu()
    return canonical


def inject_shared_weights(
    model: nn.Module,
    model_name: str,
    tier: str,
    canonical_weights: OrderedDict,
) -> None:
    """
    Inject aggregated canonical weights back into a model,
    converting from canonical keys to model-specific keys.
    """
    if tier not in TIER_CONFIG:
        raise ValueError(f"Unknown tier: {tier}")
    if model_name not in TIER_CONFIG[tier]:
        raise ValueError(f"{model_name} not in tier {tier}")

    # Special case: TransFuser image backbone
    if tier == "resnet34_backbone" and model_name == "TransFuser":
        _inject_transfuser_img(model, canonical_weights)
        return

    # Special case: TransFuser BEV
    if tier == "bev_encoder" and model_name == "TransFuser":
        _inject_bev_multiscale(model, canonical_weights, "lidar_backbone.")
        return

    # General case
    attr_name = TIER_CONFIG[tier][model_name]
    prefix = attr_name + "."
    sd = model.state_dict()
    for canonical_key, value in canonical_weights.items():
        model_key = prefix + canonical_key
        if model_key in sd:
            sd[model_key] = value.to(sd[model_key].device)
    model.load_state_dict(sd, strict=True)


def average_weights(
    weight_dicts: list[OrderedDict],
    weights: list[float] | None = None,
) -> OrderedDict:
    """
    Weighted average of OrderedDicts sharing the same keys.
    Default: equal weights.
    """
    if not weight_dicts:
        return OrderedDict()

    n = len(weight_dicts)
    if weights is None:
        weights = [1.0 / n] * n
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    result = OrderedDict()
    for key in weight_dicts[0]:
        stacked = torch.stack([wd[key].float() for wd in weight_dicts])
        w = torch.tensor(weights, dtype=torch.float32).view(-1, *([1] * (stacked.dim() - 1)))
        result[key] = (stacked * w).sum(dim=0)
    return result


# ── TransFuser image backbone helpers ─────────────────────────

def _extract_transfuser_img(sd: dict) -> OrderedDict:
    """Extract TransFuser's multiscale image backbone to canonical nn.Sequential keys."""
    canonical = OrderedDict()

    for orig_key, value in sd.items():
        for tf_prefix, canon_prefix in _TF_IMG_TO_CANONICAL.items():
            if orig_key.startswith(tf_prefix):
                canonical_key = canon_prefix + orig_key[len(tf_prefix):]
                canonical[canonical_key] = value.clone().cpu()
                break
    return canonical


def _inject_transfuser_img(model: nn.Module, canonical_weights: OrderedDict) -> None:
    """Inject canonical nn.Sequential keys back into TransFuser multiscale attrs."""
    sd = model.state_dict()

    for canonical_key, value in canonical_weights.items():
        # Find which TransFuser attr this maps to
        model_key = _canonical_to_transfuser_img_key(canonical_key)
        if model_key and model_key in sd:
            sd[model_key] = value.to(sd[model_key].device)
    model.load_state_dict(sd, strict=True)


def _canonical_to_transfuser_img_key(canonical_key: str) -> str | None:
    """Convert canonical key (e.g., '4.0.conv1.weight') to TransFuser key."""
    # Keys starting with digits 0-3 belong to img_stem
    # Keys starting with 4. belong to img_layer1, 5. to img_layer2, etc.
    for canon_prefix, tf_prefix in _TF_IMG_FROM_CANONICAL.items():
        if canon_prefix == "":
            # stem: canonical keys 0.*, 1.*, 2.*, 3.*
            # Check if key starts with a digit 0-3
            if canonical_key and canonical_key[0] in "0123":
                dot_pos = canonical_key.find(".")
                idx = int(canonical_key[:dot_pos]) if dot_pos > 0 else int(canonical_key)
                if idx <= 3:
                    return tf_prefix + canonical_key
        elif canonical_key.startswith(canon_prefix):
            return tf_prefix + canonical_key[len(canon_prefix):]
    return None


# ── BEV multiscale helpers ────────────────────────────────────

def _extract_bev_multiscale(sd: dict, full_prefix: str) -> OrderedDict:
    """Extract BEVEncoderMultiscale weights to canonical BEVEncoder keys."""
    canonical = OrderedDict()

    for orig_key, value in sd.items():
        if not orig_key.startswith(full_prefix):
            continue
        sub_key = orig_key[len(full_prefix):]

        # Remap stem.0/stem.1 → conv1/bn1
        remapped = False
        for ms_prefix, canon_prefix in _BEV_MULTISCALE_TO_CANONICAL.items():
            if sub_key.startswith(ms_prefix):
                canonical_key = canon_prefix + sub_key[len(ms_prefix):]
                canonical[canonical_key] = value.clone().cpu()
                remapped = True
                break
        if not remapped:
            # layer1..4 keys are the same
            canonical[sub_key] = value.clone().cpu()

    return canonical


def _inject_bev_multiscale(
    model: nn.Module,
    canonical_weights: OrderedDict,
    full_prefix: str,
) -> None:
    """Inject canonical BEVEncoder keys into BEVEncoderMultiscale."""
    sd = model.state_dict()

    for canonical_key, value in canonical_weights.items():
        # Reverse map: conv1.* → stem.0.*, bn1.* → stem.1.*
        model_sub_key = canonical_key
        for canon_prefix, ms_prefix in _BEV_MULTISCALE_FROM_CANONICAL.items():
            if canonical_key.startswith(canon_prefix):
                model_sub_key = ms_prefix + canonical_key[len(canon_prefix):]
                break

        model_key = full_prefix + model_sub_key
        if model_key in sd:
            sd[model_key] = value.to(sd[model_key].device)

    model.load_state_dict(sd, strict=True)
