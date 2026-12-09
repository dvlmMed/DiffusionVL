import json
import os

from .qwen_vision_tower import LlavaQwenVisionTower
from .qwen3_vision_tower import LlavaQwen3VisionTower
from .qwen3_5_vision_tower import LlavaQwen3_5VisionTower
from .siglip_encoder import SigLipVisionTower
from llava.model.model_family import (
    DIFFUSIONVL_QWEN3_5,
    DIFFUSIONVL_QWEN3VL,
    DIFFUSIONVL_QWENVL,
    resolve_family,
)
from llava.utils import rank0_print


from .openpangu_vision_tower import LlavaOpenPanguVisionTower
from ..model_family import DIFFUSIONVL_OPENPANGUVL

TOWER_BY_FAMILY = {
    DIFFUSIONVL_OPENPANGUVL: LlavaOpenPanguVisionTower,
    DIFFUSIONVL_QWEN3_5: LlavaQwen3_5VisionTower,
    DIFFUSIONVL_QWEN3VL: LlavaQwen3VisionTower,
    DIFFUSIONVL_QWENVL: LlavaQwenVisionTower,
}


def _config_model_type(vision_tower: str) -> str:
    """Read model_type from a local checkpoint config when available."""
    try:
        cfg_path = os.path.join(vision_tower, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fp:
                return str(json.load(fp).get("model_type", "")).lower()
    except Exception:
        pass
    return ""


def build_vision_tower(vision_tower_cfg, **kwargs):
    vision_tower = getattr(vision_tower_cfg, "mm_vision_tower", getattr(vision_tower_cfg, "vision_tower", None))

    # Prefer the checkpoint's own model_type. The parent config cannot be used
    # here: mm_vision_tower may point at a different checkpoint than the one the
    # config belongs to (that is the whole point of the field).
    family = resolve_family(_config_model_type(vision_tower))
    if family in TOWER_BY_FAMILY:
        tower_cls = TOWER_BY_FAMILY[family]
        rank0_print(f"Using {tower_cls.__name__} ({family}): {vision_tower}")
        return tower_cls(vision_tower, args=vision_tower_cfg, **kwargs)

    # Fallback for checkpoints without a readable config.json, e.g. a bare
    # directory of safetensors. Match "qwen3_5" before "qwen3" before "qwen".
    name_lower = vision_tower.lower()
    if "qwen3_5" in name_lower or "qwen3.5" in name_lower:
        rank0_print(f"Using LlavaQwen3_5VisionTower (path match): {vision_tower}")
        return LlavaQwen3_5VisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
    elif "qwen3" in name_lower:
        rank0_print(f"Using LlavaQwen3VisionTower (path match): {vision_tower}")
        return LlavaQwen3VisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
    elif "qwen" in name_lower:
        rank0_print(f"Using LlavaQwenVisionTower (path match): {vision_tower}")
        return LlavaQwenVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
    elif "siglip" in name_lower:
        rank0_print(f"Using SigLipVisionTower (path match): {vision_tower}")
        return SigLipVisionTower(vision_tower, vision_tower_cfg=vision_tower_cfg, **kwargs)

    raise ValueError(f"Unknown vision tower: {vision_tower}. Only Qwen3, Qwen and SigLip vision towers are supported.")
