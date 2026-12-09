# coding=utf-8
# Copyright 2025 The HustVL Team and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on openPangu-VL, LLaDA-V, and Block Diffusion. It has been
# modified to create DiffusionVL.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DiffusionVL-openPanguVL processor: image processor + tokenizer.

The model splices visual features at `IMAGE_TOKEN_INDEX` (-200). openPangu's
native image format is the three-token wrapper

    [unused18] [unused19] [unused20]     (vision_start, image, vision_end)

and training expands every image to `[45986, -200, 46007]`. This processor
accepts both spellings in the prompt text and emits exactly that sequence:

  * the native wrapper (what the chat template renders for `{"type": "image"}`),
  * the literal LLaVA marker `<image>` (what MedEvalKit / the training data use).

Literal `<image>` is NOT a special token of the openPangu vocabulary, so it must
be handled at the text level here instead of through the tokenizer.
"""

import re
from typing import List, Optional, Union

from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput


IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"

# openPangu-VL ids ([unused18] / [unused20] wrap the image slot).
VISION_START_TOKEN_ID = 45986
VISION_END_TOKEN_ID = 46007

NATIVE_IMAGE_WRAPPER = "[unused18][unused19][unused20]"
NATIVE_VIDEO_WRAPPER = "[unused18][unused32][unused20]"

_IMAGE_MARKER_RE = re.compile("|".join(re.escape(m) for m in (NATIVE_IMAGE_WRAPPER, DEFAULT_IMAGE_TOKEN)))


class DiffusionVLOpenPanguVLProcessorKwargs(ProcessingKwargs, total=False):
    """Keyword arguments for DiffusionVLOpenPanguVLProcessor."""

    _defaults = {
        "text_kwargs": {
            "padding": False,
        },
    }


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    """Tokenize `prompt`, turning each image marker into `[start, -200, end]`.

    Mirrors the training-side `preprocess_openpangu`: text chunks are encoded
    with `add_special_tokens=False` (the chat template already contains the
    literal `<s>`), and every image becomes the native vision wrapper around the
    placeholder index.
    """
    if NATIVE_VIDEO_WRAPPER in prompt:
        raise ValueError("Video inputs are not supported by DiffusionVL-openPanguVL.")

    input_ids = []
    cursor = 0
    for match in _IMAGE_MARKER_RE.finditer(prompt):
        chunk = prompt[cursor:match.start()]
        if chunk:
            input_ids.extend(tokenizer(chunk, add_special_tokens=False).input_ids)
        input_ids.extend([VISION_START_TOKEN_ID, image_token_index, VISION_END_TOKEN_ID])
        cursor = match.end()
    tail = prompt[cursor:]
    if tail:
        input_ids.extend(tokenizer(tail, add_special_tokens=False).input_ids)

    if return_tensors is not None:
        if return_tensors == "pt":
            import torch

            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f"Unsupported tensor type: {return_tensors}")
    return input_ids


def count_image_markers(prompt):
    """Number of image slots in `prompt` (native wrapper or literal `<image>`)."""
    return len(_IMAGE_MARKER_RE.findall(prompt))


class DiffusionVLOpenPanguVLProcessor(ProcessorMixin):
    """Combines the openPangu-VL patch packer and the openPangu tokenizer.

    Example:

    ```python
    >>> from transformers import AutoProcessor
    >>> from PIL import Image

    >>> processor = AutoProcessor.from_pretrained("path/to/model", trust_remote_code=True)
    >>> image = Image.open("image.jpg")
    >>> messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
    >>> text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    >>> inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    ```
    """

    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = DEFAULT_IMAGE_TOKEN
        self.image_token_index = IMAGE_TOKEN_INDEX
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    def __call__(
        self,
        images: Optional[ImageInput] = None,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        **kwargs: Unpack[DiffusionVLOpenPanguVLProcessorKwargs],
    ) -> BatchFeature:
        """Process text and images into model inputs.

        Returns a BatchFeature with:
        - input_ids: token ids with -200 at each image slot (right-padded)
        - attention_mask
        - pixel_values / image_grid_thw (when images are provided)
        """
        output_kwargs = self._merge_kwargs(
            DiffusionVLOpenPanguVLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        image_inputs = {}
        if images is not None:
            image_inputs = self.image_processor(images=images, **output_kwargs.get("images_kwargs", {}))

        if text is None:
            return BatchFeature(data=image_inputs)

        if not isinstance(text, list):
            text = [text]

        # Fail loudly instead of silently dropping an image (or leaving a slot
        # with no features to splice).
        if images is not None:
            num_images = int(image_inputs["image_grid_thw"].shape[0])
            num_slots = sum(count_image_markers(t) for t in text)
            if num_slots != num_images:
                raise ValueError(
                    f"The prompt text has {num_slots} image placeholder(s) but {num_images} image(s) were given."
                )

        return_tensors = output_kwargs.get("text_kwargs", {}).pop("return_tensors", None)

        all_input_ids = [tokenizer_image_token(t, self.tokenizer, IMAGE_TOKEN_INDEX) for t in text]

        # BD3-LM shares a single prompt length, so the batch is always right-padded.
        max_len = max(len(ids) for ids in all_input_ids)
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        padded_input_ids = []
        attention_masks = []
        for ids in all_input_ids:
            padding_length = max_len - len(ids)
            padded_input_ids.append(ids + [pad_token_id] * padding_length)
            attention_masks.append([1] * len(ids) + [0] * padding_length)

        text_inputs = {"input_ids": padded_input_ids, "attention_mask": attention_masks}
        return BatchFeature(data={**text_inputs, **image_inputs}, tensor_type=return_tensors)

    def build_conversation_input_ids(self, messages, images=None, add_generation_prompt=True):
        """Render chat messages in the openPangu format, with `<image>` markers.

        Matches the shipped chat template:
        `<s>[unused9]系统：[unused10][unused9]用户：...[unused10][unused9]助手：`
        """
        role_names = {"assistant": "助手", "system": "系统", "user": "用户", "tool": "工具", "function": "方法"}
        text_parts = []
        for index, message in enumerate(messages):
            role = message.get("role", "user")
            if index == 0:
                text_parts.append("<s>" if role == "system" else "<s>[unused9]系统：[unused10]")
            text_parts.append(f"[unused9]{role_names.get(role, role)}：")

            content = message.get("content", "")
            if isinstance(content, str):
                text_parts.append(content)
            else:
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "image" or "image" in item or "image_url" in item:
                            text_parts.append(DEFAULT_IMAGE_TOKEN)
                        elif item.get("text") is not None:
                            text_parts.append(item["text"])
                    else:
                        text_parts.append(str(item))
            text_parts.append("[unused10]")

        if add_generation_prompt:
            text_parts.append("[unused9]助手：")
        return {"text": "".join(text_parts)}

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_names = self.tokenizer.model_input_names
        image_processor_names = self.image_processor.model_input_names
        return list(dict.fromkeys(tokenizer_names + image_processor_names))


__all__ = ["DiffusionVLOpenPanguVLProcessor", "tokenizer_image_token", "count_image_markers"]
