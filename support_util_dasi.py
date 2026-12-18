from __future__ import annotations

import logging
import os
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)

def resize_with_aspect_ratio(
    img_pil: Image.Image,
    target_long_side: int = 1024,
    patch_size: int = 16,
) -> Image.Image:
    orig_width, orig_height = img_pil.size
    aspect_ratio = orig_width / orig_height

    if orig_width >= orig_height:
        new_width = target_long_side
        new_height = int(target_long_side / aspect_ratio)
    else:
        new_height = target_long_side
        new_width = int(target_long_side * aspect_ratio)

    new_width = max((new_width // patch_size), 1) * patch_size
    new_height = max((new_height // patch_size), 1) * patch_size

    return img_pil.resize((new_width, new_height), resample=Image.BICUBIC)

def get_dinov2_features(
    dinov2_model: Any,
    dinov2_transform: Any,
    pil_img: Image.Image,
    device: str = 'cpu',
) -> torch.Tensor:
    resized_img = resize_with_aspect_ratio(pil_img, target_long_side=630, patch_size=14)
    image_tensor = dinov2_transform(resized_img)[None].to(device)
    with torch.inference_mode():
        output = dinov2_model.get_intermediate_layers(
            image_tensor,
            n=1,
            reshape=True,
            return_class_token=True,
            norm=False,
        )
        return torch.stack([out[0] for out in output], dim=0).sum(dim=0)

def extract_masks_from_support(
    sam_predictor: Any,
    pil_img: Image.Image,
    ref_boxes: list[float],
    device: str = 'cuda',
) -> np.ndarray:
    box_tensor = torch.tensor(ref_boxes)[None, :]
    if str(device).startswith('cuda'):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            sam_predictor.set_image(pil_img)
            masks, _scores, _logits = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_tensor,
                multimask_output=False,
            )
    else:
        with torch.inference_mode():
            sam_predictor.set_image(pil_img)
            masks, _scores, _logits = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_tensor,
                multimask_output=False,
            )
    return masks[0]

def normalize_sam_mask(
    sam_mask_np: np.ndarray,
    img_size: tuple[int, int],
) -> np.ndarray:
    image_width, image_height = int(img_size[0]), int(img_size[1])
    sam_mask = np.squeeze(np.asarray(sam_mask_np))
    if sam_mask.ndim != 2:
        raise ValueError(f'Expected a 2D SAM mask, got shape {sam_mask.shape}.')
    if sam_mask.shape != (image_height, image_width):
        sam_mask = cv2.resize(
            sam_mask.astype(np.float32),
            dsize=(image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return (sam_mask > 0).astype(np.float32)

def resize_mask_to_features(
    mask_np: np.ndarray,
    feature_map_shape: tuple[int, int],
) -> np.ndarray:
    feat_h, feat_w = feature_map_shape[0], feature_map_shape[1]
    if mask_np.ndim == 3:
        mask_np = mask_np[0]
    if mask_np.ndim != 2:
        raise ValueError(f'Expected 2D mask, got {mask_np.ndim}D with shape {mask_np.shape}.')
    resized_mask = cv2.resize(mask_np.astype(np.float32), dsize=(feat_w, feat_h))
    return (resized_mask > 0.5).astype(np.float32)

def ensure_min_crop_size(
    img_pil: Image.Image,
    min_short_side: int = 8,
) -> Image.Image:
    if not isinstance(img_pil, Image.Image):
        return img_pil

    width, height = img_pil.size
    if width <= 0 or height <= 0:
        return img_pil

    short_side = min(width, height)
    if short_side >= min_short_side:
        return img_pil

    scale = float(min_short_side) / float(short_side)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return img_pil.resize((new_w, new_h), resample=Image.BICUBIC)

def _pool_normalized_mask_feature(
    full_feat: torch.Tensor,
    mask_np: np.ndarray,
    eps: float = 1e-7,
) -> torch.Tensor | None:
    resized_mask = resize_mask_to_features(mask_np, (full_feat.shape[2], full_feat.shape[3]))
    mask_tensor = torch.from_numpy(resized_mask).unsqueeze(0).unsqueeze(0).to(
        device=full_feat.device,
        dtype=full_feat.dtype,
    )
    pixel_count = mask_tensor.sum()
    if pixel_count <= 0:
        return None

    feature = (full_feat * mask_tensor).sum(dim=[2, 3])
    feature = feature / (pixel_count + eps)
    feature = F.normalize(feature.float(), dim=1, eps=1e-6)
    return feature.squeeze(0)

def extract_support_features(
    support_data: dict[str, list[dict[str, Any]]],
    sam2_predictor: Any,
    feat_extractor: Any,
    image_transform: Any,
    data_dir: str,
    device: str = 'cuda',
) -> tuple[
    dict[str, list[torch.Tensor]],
    dict[str, list[torch.Tensor]],
    dict[str, list[torch.Tensor]],
]:
    memory_bank: dict[str, list[torch.Tensor]] = {}
    support_features: dict[str, list[torch.Tensor]] = {}
    background_features: dict[str, list[torch.Tensor]] = {
        class_name: [] for class_name in support_data
    }

    for class_name, samples in tqdm(support_data.items(), desc='Extracting Support Features'):
        foreground_instances: list[torch.Tensor] = []

        for sample in samples:
            image_path = os.path.join(data_dir, sample['image'])
            image = Image.open(image_path).convert('RGB')
            image_width, image_height = image.size

            x, y, width, height = sample['bbox']
            bbox_xyxy = [float(x), float(y), float(x + width), float(y + height)]

            raw_mask = extract_masks_from_support(
                sam2_predictor,
                image,
                bbox_xyxy,
                device=device,
            )
            raw_mask = np.squeeze(raw_mask)
            if raw_mask.ndim != 2:
                logger.warning('Invalid SAM mask shape %s for %s; skipping sample.', raw_mask.shape, image_path)
                continue

            sam_foreground_mask = normalize_sam_mask(raw_mask, (image_width, image_height))
            full_feature = get_dinov2_features(
                feat_extractor,
                image_transform,
                image,
                device=device,
            )

            foreground_feature = _pool_normalized_mask_feature(full_feature, sam_foreground_mask)
            if foreground_feature is None:
                logger.warning('Empty SAM mask on DINOv2 grid for %s; skipping sample.', image_path)
                continue
            foreground_instances.append(foreground_feature.detach().cpu())

            background_mask = 1.0 - (sam_foreground_mask > 0).astype(np.float32)
            background_feature = _pool_normalized_mask_feature(full_feature, background_mask)
            if background_feature is not None:
                background_features[class_name].append(background_feature.detach().cpu())

        support_features[class_name] = foreground_instances
        if foreground_instances:
            prototype = torch.stack(foreground_instances, dim=0).mean(dim=0)
            prototype = F.normalize(prototype, dim=0, eps=1e-6)
            memory_bank[class_name] = [prototype]
        else:
            logger.warning('No valid foreground features extracted for class %s.', class_name)
            memory_bank[class_name] = []

        if not background_features[class_name]:
            logger.warning('No valid background features extracted for class %s.', class_name)

    return memory_bank, background_features, support_features

def compute_prototype_weights(
    memory_bank: dict[str, list[torch.Tensor]],
    background_features: dict[str, list[torch.Tensor]],
    device: str,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    prototype_list: list[torch.Tensor] = []
    class_names: list[str] = []
    for class_name, features in memory_bank.items():
        if not features:
            logger.warning('No foreground prototype for class %s; skipping.', class_name)
            continue
        prototype_list.append(features[0].to(device=device, dtype=torch.float32))
        class_names.append(class_name)

    if not prototype_list:
        raise ValueError('No valid foreground prototypes were constructed.')

    proto_feat = torch.stack(prototype_list, dim=1)
    proto_feat = F.normalize(proto_feat, dim=0, eps=1e-6)
    feature_dim = proto_feat.shape[0]

    class_backgrounds: list[torch.Tensor] = []
    for class_name in class_names:
        features = background_features.get(class_name, [])
        if features:
            stacked = torch.stack(
                [torch.as_tensor(feat, device=device, dtype=torch.float32).reshape(-1) for feat in features],
                dim=0,
            )
            class_background = F.normalize(stacked.mean(dim=0), dim=0, eps=1e-6)
        else:
            logger.warning('No background features for class %s; using zero vector.', class_name)
            class_background = torch.zeros(feature_dim, device=device, dtype=proto_feat.dtype)
        class_backgrounds.append(class_background)

    bg_proto = torch.stack(class_backgrounds, dim=1)
    return proto_feat, class_names, bg_proto

def build_text_prototypes_clip(
    class_names: Sequence[str],
    clip_model: Any,
    clip_tokenizer: Any,
    device: str,
    prompt_templates: Sequence[str] | None = None,
    class_prompt_dict: dict[str, str | list[str]] | None = None,
) -> torch.Tensor:
    if prompt_templates is None:
        prompt_templates = (
            'a photo of a {}',
            'a close-up photo of a {}',
            'a cropped photo of a {}',
            'an image of a {}',
        )

    text_proto_list: list[torch.Tensor] = []

    with torch.no_grad():
        for cls in class_names:
            cls_name = cls.replace('_', ' ')
            if class_prompt_dict is not None and cls in class_prompt_dict:
                raw_prompts = class_prompt_dict[cls]
                if isinstance(raw_prompts, str):
                    prompts = [raw_prompts]
                elif isinstance(raw_prompts, (list, tuple)):
                    prompts = list(raw_prompts)
                else:
                    raise TypeError(
                        f'class_prompt_dict[{cls}] must be str or list[str], got {type(raw_prompts)}'
                    )
            else:
                prompts = [template.format(cls_name) for template in prompt_templates]

            text_inputs = clip_tokenizer(
                prompts,
                padding=True,
                truncation=True,
                return_tensors='pt',
            ).to(device)

            text_feat = clip_model.get_text_features(**text_inputs)
            if not torch.is_tensor(text_feat):
                text_outputs = clip_model.text_model(**text_inputs, return_dict=True)
                text_feat = clip_model.text_projection(text_outputs.pooler_output)

            text_feat = F.normalize(text_feat, dim=1, eps=1e-6)
            text_proto = F.normalize(text_feat.mean(dim=0), dim=0, eps=1e-6)
            text_proto_list.append(text_proto)

    return torch.stack(text_proto_list, dim=1)
