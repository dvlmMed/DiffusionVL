"""openPangu-VL image preprocessing (transformers>=5 compatible).

Holds two things:

  * tensor-level helpers (`rescale_and_normalize`) used by the vision tower's
    model-side preprocessing, vendored from openPangu-VL's imageprocessor;
  * `OpenPanguVLImageProcessor`, the replacement for the shipped
    `OpenPanguVLImageProcessorFast` (which subclassed `Qwen2VLImageProcessorFast`,
    removed in transformers 5.x). It emits the original packed-patch format and,
    being an `ImageProcessingMixin`, can be saved/loaded with `save_pretrained`
    / `from_pretrained` and plugged into a `ProcessorMixin`.

This file only depends on torch / PIL / transformers, so it can be shipped
unchanged inside a self-contained checkpoint.
"""
from typing import Optional, TypedDict, Union

import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_base import ImageProcessingMixin


def _fuse_mean_std_and_rescale_factor(
    do_normalize: Optional[bool] = None,
    image_mean: Optional[Union[float, list]] = None,
    image_std: Optional[Union[float, list]] = None,
    do_rescale: Optional[bool] = None,
    rescale_factor: Optional[float] = None,
    device: Optional["torch.device"] = None,
):
    if do_rescale and do_normalize:
        image_mean = torch.tensor(image_mean, device=device) * (1.0 / rescale_factor)
        image_std = torch.tensor(image_std, device=device) * (1.0 / rescale_factor)
        do_rescale = False
    return image_mean, image_std, do_rescale


def rescale_and_normalize(images, do_rescale, rescale_factor, do_normalize, image_mean, image_std):
    image_mean, image_std, do_rescale = _fuse_mean_std_and_rescale_factor(
        do_normalize=do_normalize, image_mean=image_mean, image_std=image_std,
        do_rescale=do_rescale, rescale_factor=rescale_factor, device=images.device,
    )
    if do_normalize:
        mean = torch.tensor(image_mean, device=images.device, dtype=torch.float32)
        std = torch.tensor(image_std, device=images.device, dtype=torch.float32)
        x = images.to(dtype=torch.float32)
        if x.dim() >= 2:
            # broadcast the per-channel stats along the channel dim (dim 1
            # for (N, C, ...) inputs, dim -1 for already-flat (N, C*P*P))
            shape = [1] * x.dim()
            if x.dim() >= 3 and x.shape[1] == mean.numel():
                shape[1] = -1
            elif x.shape[-1] == mean.numel():
                shape[-1] = -1
            else:
                shape[-1] = -1
            mean = mean.view(shape)
            std = std.view(shape)
        images = (x - mean) / std
    elif do_rescale:
        images = images * rescale_factor
    return images.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Faithful replication of the ORIGINAL openPangu-VL image preprocessing.
#
# The shipped OpenPanguVLImageProcessorFast (transformers 4.52 fast stack)
# emits RAW (un-rescaled, un-normalized) float patches of shape
# (num_patches, C * P * P) with temporal_patch_size=1 — the class attribute
# overrides the config's value of 2. The fused rescale+normalize happens
# model-side (get_image_features), and the PatchEmbed adapter duplicates each
# channel plane across the temporal axis (588 -> 1176). Patch order is
# merged-unit-grouped: (merged_h, merged_w, merge_h, merge_w), matching the
# vision tower's rot_pos_emb permutation.
# ---------------------------------------------------------------------------

class OpenPanguVLImageProcessorKwargs(TypedDict, total=False):
    min_pixels: int
    max_pixels: int


class OpenPanguVLImageProcessor(ImageProcessingMixin):
    """Preprocessor emitting the original openPangu-VL packed-patch format.

    Returns `pixel_values` of shape (sum_i gh_i*gw_i, 3*P*P) holding raw 0-255
    values, and `image_grid_thw` of shape (num_images, 3) with T fixed to 1.
    """

    model_input_names = ["pixel_values", "image_grid_thw"]
    valid_kwargs = OpenPanguVLImageProcessorKwargs

    patch_size = 14
    merge_size = 2
    image_mean = (0.48145466, 0.4578275, 0.40821073)
    image_std = (0.26862954, 0.26130258, 0.27577711)
    rescale_factor = 1.0 / 255.0
    do_rescale = True
    do_normalize = True

    def __init__(self, min_pixels=50176, max_pixels=3312400, **kwargs):
        # Serialisable constants first, so the saved preprocessor_config.json
        # documents the full recipe and not only the two pixel limits.
        for name in ("patch_size", "merge_size", "do_rescale", "do_normalize", "rescale_factor"):
            setattr(self, name, kwargs.pop(name, getattr(type(self), name)))
        for name in ("image_mean", "image_std"):
            setattr(self, name, list(kwargs.pop(name, getattr(type(self), name))))
        # Fields a legacy Qwen2VL preprocessor_config.json carries that have no
        # meaning here: openPangu always packs with temporal_patch_size=1.
        for legacy in ("temporal_patch_size", "do_resize", "resample", "size", "do_convert_rgb",
                       "image_processor_type", "auto_map"):
            kwargs.pop(legacy, None)
        super().__init__(**kwargs)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    def preprocess(self, images, return_tensors=None, **kwargs):
        import numpy as np
        from PIL import Image
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        single = isinstance(images, Image.Image)
        imgs = [images] if single else list(images)
        P, M = self.patch_size, self.merge_size
        min_pixels = int(kwargs.get("min_pixels", self.min_pixels))
        max_pixels = int(kwargs.get("max_pixels", self.max_pixels))

        outs, grids = [], []
        for im in imgs:
            im = im.convert("RGB")
            w, h = im.size
            nh, nw = smart_resize(h, w, factor=P * M, min_pixels=min_pixels, max_pixels=max_pixels)
            im = im.resize((nw, nh), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()  # (3,H,W) raw 0-255
            gh, gw = nh // P, nw // P
            # (C, MH, m_h, P_h, MW, m_w, P_w) -> (MH, MW, m_h, m_w, C, P_h, P_w)
            # -> flatten to (N_patches, C*P*P), merged-unit-grouped order — the
            # exact view/permute of the shipped processor (T=1).
            x = (
                x.view(3, gh // M, M, P, gw // M, M, P)
                .permute(1, 4, 2, 5, 0, 3, 6)
                .reshape(gh * gw, 3 * P * P)
            )
            outs.append(x)
            grids.append([1, gh, gw])

        data = {
            "pixel_values": torch.cat(outs, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }
        return BatchFeature(data=data)

    def __call__(self, images=None, **kwargs):
        return self.preprocess(images, **kwargs)


# Name used by the training code before the class became a saveable processor.
OpenPanguVLPatchPacker = OpenPanguVLImageProcessor
