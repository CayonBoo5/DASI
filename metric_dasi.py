from __future__ import annotations

import datetime
import json
import logging
import os
import re
from typing import Any

import numpy as np
from PIL import Image
import pycocotools.coco
import pycocotools.cocoeval
import torch
import torch.nn.functional as F
from tqdm import tqdm

import support_util_dasi as support_util

logger = logging.getLogger(__name__)

def get_category_id_to_name(coco_style_loader: Any) -> dict[int, str]:
    cats = coco_style_loader.loadCats(coco_style_loader.getCatIds())
    return {cat['id']: cat['name'] for cat in cats}

def _build_clip_batch_inputs_safe(
    clip_processor: Any,
    crops: list[Image.Image],
    device: str,
) -> Any:
    image_processor = getattr(clip_processor, 'image_processor', clip_processor)
    try:
        inputs = image_processor(
            images=crops,
            return_tensors='pt',
            input_data_format='channels_last',
            data_format='channels_first',
        )
    except TypeError:
        try:
            inputs = image_processor(
                images=crops,
                return_tensors='pt',
                input_data_format='channels_last',
            )
        except TypeError:
            inputs = image_processor(images=crops, return_tensors='pt')
    except (RuntimeError, ValueError):
        inputs = image_processor(images=crops, return_tensors='pt')
    return inputs.to(device)

def _clip_image_features_batch(
    clip_model: Any,
    clip_processor: Any,
    crops: list[Image.Image],
    device: str,
) -> torch.Tensor:
    if len(crops) == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=device)
    clip_inputs = _build_clip_batch_inputs_safe(clip_processor, crops, device)
    with torch.inference_mode():
        features = clip_model.get_image_features(**clip_inputs)
        if not torch.is_tensor(features):
            vision_outputs = clip_model.vision_model(
                pixel_values=clip_inputs['pixel_values'],
                return_dict=True,
            )
            features = clip_model.visual_projection(vision_outputs.pooler_output)
        features = F.normalize(features.float(), dim=1, eps=1e-6)
    return features

def _build_class_centered_support_matrix(
    proto_feat: torch.Tensor,
    support_features: dict[str, list[torch.Tensor]],
    proto_cls: list[str],
) -> torch.Tensor:
    if proto_feat.ndim != 2:
        raise ValueError(f'proto_feat must be 2-D, got {proto_feat.ndim}-D.')

    feat_dim, num_classes = proto_feat.shape
    if len(proto_cls) != num_classes:
        raise ValueError(f'len(proto_cls)={len(proto_cls)} != num_classes={num_classes}')

    device = proto_feat.device
    dtype = proto_feat.dtype
    centered_all: list[torch.Tensor] = []

    for idx, cls_name in enumerate(proto_cls):
        if cls_name not in support_features:
            raise KeyError(f'{cls_name!r} is absent from support_features.')

        feats_list = support_features[cls_name]
        if not feats_list:
            raise ValueError(f'No support feature is available for class {cls_name!r}.')

        feats = torch.stack(
            [torch.as_tensor(feat, device=device, dtype=dtype).reshape(-1) for feat in feats_list],
            dim=0,
        )
        if feats.shape[1] != feat_dim:
            raise ValueError(f'Feature dimension mismatch for {cls_name}: expected {feat_dim}, got {feats.shape[1]}.')

        center_i = proto_feat[:, idx].unsqueeze(0)
        centered_all.append(feats - center_i)

    return torch.cat(centered_all, dim=0)

def build_rlda_precision(
    proto_feat: torch.Tensor,
    support_features: dict[str, list[torch.Tensor]],
    proto_cls: list[str],
    eps: float = 1e-6,
) -> torch.Tensor:
    proto_feat = proto_feat.to(dtype=torch.float32)
    center_vecs = _build_class_centered_support_matrix(
        proto_feat=proto_feat,
        support_features=support_features,
        proto_cls=proto_cls,
    )
    num_samples, feat_dim = center_vecs.shape
    if num_samples <= 1:
        raise ValueError('Covariance estimation requires Ns > 1.')

    centered = center_vecs - center_vecs.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(num_samples - 1)
    eye = torch.eye(feat_dim, device=cov.device, dtype=cov.dtype)
    reg = float(num_samples - 1) * cov + torch.trace(cov) * eye + float(eps) * eye
    return float(feat_dim) * torch.linalg.pinv(reg)

def _prepare_rlda_parameters(
    proto_feat: torch.Tensor,
    support_features: dict[str, list[torch.Tensor]],
    proto_cls: list[str],
    device: str,
    regularization_eps: float = 1e-6,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    shot_counts = [len(support_features.get(name, [])) for name in proto_cls]
    use_rlda = len(shot_counts) > 0 and min(shot_counts) > 1
    if not use_rlda:
        return None, None, False

    proto_feat = proto_feat.to(device=device, dtype=torch.float32)
    precision = build_rlda_precision(
        proto_feat=proto_feat,
        support_features=support_features,
        proto_cls=proto_cls,
        eps=regularization_eps,
    )
    mus = proto_feat.T.contiguous()
    num_classes = mus.shape[0]
    priors = torch.full((num_classes,), 1.0 / num_classes, device=device, dtype=mus.dtype)
    weights = torch.einsum('nd,dc->cn', mus, precision)
    biases = priors.log() - 0.5 * torch.einsum('nd,dc,nc->n', mus, precision, mus)
    return weights, biases, True

def graph_diffusion_ios(
    masks_binary: torch.Tensor,
    labels: torch.Tensor,
    class_num: int,
    max_iter: int,
    alpha: float,
    rank_score: bool = True,
    tol: float = 1e-6,
) -> torch.Tensor:
    n_masks = masks_binary.shape[0]
    masks = masks_binary.reshape(n_masks, -1).to(dtype=torch.float32)
    rw_ios = torch.zeros((n_masks,), device=masks_binary.device, dtype=torch.float32)

    if n_masks == 1:
        return rw_ios

    for cat_ind in range(class_num):
        cat_ind_tensor = torch.tensor(cat_ind, device=labels.device, dtype=labels.dtype)
        select_idxs = labels == cat_ind_tensor
        if select_idxs.sum() == 0:
            continue

        _masks = masks[select_idxs]
        if _masks.shape[0] == 0:
            continue

        n_cat = _masks.shape[0]
        pos_num = torch.clamp(_masks.sum(dim=-1).to(dtype=torch.float32), min=1e-6)
        inter_num = _masks @ _masks.t()
        inter_num.fill_diagonal_(0.0)
        if rank_score:
            inter_num = torch.tril(inter_num, diagonal=0)

        ios_matrix = inter_num / pos_num[:, None]
        personal_vector = ios_matrix.max(dim=-1)[0]
        transition = torch.zeros_like(ios_matrix)

        row_sums = ios_matrix.sum(dim=1)
        valid_rows = row_sums > 1e-10
        if valid_rows.any():
            for idx in torch.where(valid_rows)[0]:
                transition[idx] = ios_matrix[idx] / row_sums[idx]

        pi = torch.ones(n_cat, device=transition.device, dtype=transition.dtype) / n_cat
        for _ in range(max_iter):
            pi_old = pi.clone()
            pi = alpha * (transition @ pi) + (1.0 - alpha) * personal_vector
            if torch.norm(pi - pi_old) < tol:
                break

        rw_ios[select_idxs] += pi

    return rw_ios

def _apply_graph_diffusion_to_results(
    image_results: list[dict[str, Any]],
    masks_for_ios: torch.Tensor,
    diffusion_steps: int,
    alp: float,
    lamb: float,
    device: str,
) -> list[dict[str, Any]]:
    if not image_results:
        return image_results

    category_ids = [item['category_id'] for item in image_results]
    unique_categories = list(set(category_ids))
    category_to_idx = {category_id: idx for idx, category_id in enumerate(unique_categories)}
    labels = torch.tensor(
        [category_to_idx[category_id] for category_id in category_ids],
        device=device,
        dtype=torch.long,
    )
    masks = masks_for_ios.to(device=device, dtype=torch.float32)

    try:
        ios = graph_diffusion_ios(
            masks,
            labels,
            len(unique_categories),
            max_iter=diffusion_steps,
            alpha=alp,
        )
        for idx, item in enumerate(image_results):
            score_decay = torch.clamp(1.0 - ios[idx], min=0.0)
            item['score'] = float(item['score'] * torch.pow(score_decay, lamb).item())
    except (RuntimeError, ValueError) as exc:
        logger.warning('Graph diffusion failed: %s', exc)
    return image_results

def generate_dasi_predictions(
    coco_style_loader: Any,
    image_root_dir: str,
    sam2_mask_predictor: Any,
    feat_extractor: Any,
    image_transform: Any,
    proto_feat: torch.Tensor,
    proto_cls: list[str],
    bg_proto: torch.Tensor,
    support_features: dict[str, list[torch.Tensor]],
    text_feat: torch.Tensor,
    clip_model: Any,
    clip_processor: Any,
    upn: Any,
    diffusion_steps: int = 30,
    alp: float = 0.3,
    lamb: float = 0.5,
    device: str = 'cuda',
    min_threshold: float = 0.01,
    topk_proposals: int = 100,
    sam_batch_size: int = 32,
    alpha: float = 0.80,
    bg_lambda: float = 0.01,
    gda_temperature: float = 1000.0,
    max_detections_per_image: int = 100,
    regularization_eps: float = 1e-6,
) -> list[dict[str, Any]]:
    if upn is None:
        raise ValueError('UPN model is required for online Full DASI inference.')

    id_to_name = get_category_id_to_name(coco_style_loader)
    name_to_id = {name: category_id for category_id, name in id_to_name.items()}
    missing_classes = [name for name in proto_cls if name not in name_to_id]
    if missing_classes:
        raise KeyError(f'Support classes missing from test annotations: {missing_classes}')

    proto_feat = F.normalize(proto_feat.to(device=device, dtype=torch.float32), dim=0, eps=1e-6)
    text_feat = F.normalize(text_feat.to(device=device, dtype=torch.float32), dim=0, eps=1e-6)

    bg_proto = torch.as_tensor(bg_proto, device=device, dtype=torch.float32)
    if bg_proto.ndim == 1:
        bg_proto = bg_proto.unsqueeze(1)
    if bg_proto.ndim != 2 or bg_proto.shape[0] != proto_feat.shape[0]:
        raise ValueError(
            f'Invalid bg_proto shape {tuple(bg_proto.shape)} for proto_feat {tuple(proto_feat.shape)}.'
        )
    if bg_proto.shape[1] == 1 and proto_feat.shape[1] > 1:
        bg_proto = bg_proto.expand(-1, proto_feat.shape[1])
    elif bg_proto.shape[1] != proto_feat.shape[1]:
        raise ValueError(
            f'Expected {proto_feat.shape[1]} background prototypes, got {bg_proto.shape[1]}.'
        )
    bg_proto = F.normalize(bg_proto, dim=0, eps=1e-6)

    rlda_weights, rlda_biases, use_rlda = _prepare_rlda_parameters(
        proto_feat=proto_feat,
        support_features=support_features,
        proto_cls=proto_cls,
        device=device,
        regularization_eps=regularization_eps,
    )
    logger.info(
        'Online Full DASI inference | foreground rule: %s | alpha=%.2f | bg_lambda=%.3f',
        'regularized R-LDA' if use_rlda else '1-shot cosine fallback',
        alpha,
        bg_lambda,
    )

    candidate_prompt = 'coarse_grained_prompt'
    predictions: list[dict[str, Any]] = []

    for img_dict in tqdm(
        coco_style_loader.dataset['images'],
        desc='Online Full DASI inference',
    ):
        img_id = img_dict['id']
        file_name = img_dict['file_name']
        img_path = os.path.join(image_root_dir, file_name)

        try:
            img_pil = Image.open(img_path).convert('RGB')
        except (OSError, ValueError) as exc:
            logger.warning('Failed to load image %s: %s', img_path, exc)
            continue

        iw, ih = img_pil.size
        proposals_raw = upn.inference(img_pil, candidate_prompt)
        if proposals_raw is None or len(proposals_raw.get('original_xyxy_boxes', [])) == 0:
            continue

        proposals_coarse = upn.filter(proposals_raw, min_score=0.01, nms_value=1)
        proposals_filtered = upn.filter(proposals_raw, min_score=min_threshold, nms_value=1)
        if len(proposals_filtered.get('original_xyxy_boxes', [])) == 0:
            proposals_filtered = proposals_coarse

        boxes = list(proposals_filtered['original_xyxy_boxes'][0])
        scores = list(proposals_filtered['scores'][0])
        pairs = sorted(zip(scores, boxes), key=lambda item: item[0], reverse=True)[:topk_proposals]

        valid_boxes: list[list[float]] = []
        for _score, box in pairs:
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0.0, min(x1, float(iw)))
            y1 = max(0.0, min(y1, float(ih)))
            x2 = max(0.0, min(x2, float(iw)))
            y2 = max(0.0, min(y2, float(ih)))
            if x2 > x1 and y2 > y1:
                valid_boxes.append([x1, y1, x2, y2])

        if not valid_boxes:
            continue

        feat_map = support_util.get_dinov2_features(
            feat_extractor,
            image_transform,
            img_pil,
            device=device,
        )
        sam2_mask_predictor.set_image(img_pil)

        kept_boxes: list[list[float]] = []
        dino_feat_list: list[torch.Tensor] = []
        clip_feat_list: list[torch.Tensor] = []
        masks_for_ios_list: list[torch.Tensor] = []

        for start_idx in range(0, len(valid_boxes), sam_batch_size):
            end_idx = min(start_idx + sam_batch_size, len(valid_boxes))
            batch_boxes = valid_boxes[start_idx:end_idx]
            batch_boxes_array = np.asarray(batch_boxes, dtype=np.float32)

            masks, _mask_scores, _masks_256 = sam2_mask_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=batch_boxes_array,
                multimask_output=False,
            )

            crops: list[Image.Image] = []
            for bbox in batch_boxes:
                crop = img_pil.crop(tuple(bbox))
                crop = support_util.ensure_min_crop_size(crop, min_short_side=8)
                crops.append(crop)
            batch_clip_features = _clip_image_features_batch(
                clip_model, clip_processor, crops, device
            )

            for local_idx, (bbox, sam_mask) in enumerate(zip(batch_boxes, masks)):
                sam_mask = np.squeeze(sam_mask)
                if sam_mask.ndim != 2:
                    continue

                resized_mask = support_util.resize_mask_to_features(
                    sam_mask, (feat_map.shape[2], feat_map.shape[3])
                )
                if resized_mask.sum() <= 0:
                    continue

                mask_tensor = torch.from_numpy(
                    resized_mask.astype(np.float32)
                ).to(device=device, dtype=feat_map.dtype)
                pixel_count = mask_tensor.sum()
                if pixel_count <= 0:
                    continue

                feature = (feat_map * mask_tensor).sum(dim=[2, 3])
                feature = feature / (pixel_count + 1e-7)
                feature = F.normalize(feature.float(), dim=1, eps=1e-6)

                kept_boxes.append(bbox)
                dino_feat_list.append(feature.squeeze(0))
                clip_feat_list.append(batch_clip_features[local_idx])
                masks_for_ios_list.append(
                    torch.from_numpy(resized_mask.astype(np.uint8)).unsqueeze(0)
                )

        if not kept_boxes:
            continue

        dino_features = F.normalize(
            torch.stack(dino_feat_list, dim=0).to(device=device, dtype=torch.float32),
            dim=1,
            eps=1e-6,
        )
        clip_features = F.normalize(
            torch.stack(clip_feat_list, dim=0).to(device=device, dtype=torch.float32),
            dim=1,
            eps=1e-6,
        )

        prototype_scores = dino_features @ proto_feat
        semantic_scores = clip_features @ text_feat
        background_scores = dino_features @ bg_proto

        if use_rlda and rlda_weights is not None and rlda_biases is not None:
            raw_rlda = dino_features @ rlda_weights + rlda_biases.unsqueeze(0)
            foreground_scores = torch.sigmoid(raw_rlda / gda_temperature)
        else:
            foreground_scores = torch.clamp(prototype_scores, min=0.0, max=1.0)

        score_matrix = (
            alpha * foreground_scores
            + (1.0 - alpha) * semantic_scores
            - bg_lambda * (1.0 - foreground_scores) * background_scores
        )
        top_scores, top_class_indices = torch.max(score_matrix, dim=1)

        image_results: list[dict[str, Any]] = []
        for proposal_idx, bbox in enumerate(kept_boxes):
            class_idx = int(top_class_indices[proposal_idx].item())
            category_id = name_to_id[proto_cls[class_idx]]
            x1, y1, x2, y2 = bbox
            image_results.append({
                'image_id': img_id,
                'category_id': category_id,
                'bbox': [x1, y1, x2 - x1, y2 - y1],
                'score': float(top_scores[proposal_idx].item()),
            })

        if image_results:
            stacked_masks = torch.stack(masks_for_ios_list, dim=0)
            image_results = _apply_graph_diffusion_to_results(
                image_results=image_results,
                masks_for_ios=stacked_masks,
                diffusion_steps=diffusion_steps,
                alp=alp,
                lamb=lamb,
                device=device,
            )

        image_results.sort(key=lambda item: item['score'], reverse=True)
        predictions.extend(image_results[:max_detections_per_image])

    return predictions

def _infer_dataset_name(
    gt_json_path: str,
    pred_json: str | None = None,
    support_json_path: str | None = None,
    dataset_name: str | None = None,
) -> str:
    if dataset_name:
        return dataset_name

    alias_map = {
        'coco': 'coco',
        'clipart1k': 'clipart1k',
        'dior': 'DIOR',
        'fish': 'FISH',
        'neu-det': 'NEU-DET',
        'uodd': 'UODD',
        'artaxor': 'ArTaxOr',
        'pascalvoc': 'pascal',
        'pascal': 'pascal',
        'voc': 'pascal',
    }
    for path in (support_json_path, gt_json_path, pred_json):
        if not path:
            continue
        for part in re.split(r'[\\/]', str(path)):
            part_low = part.lower()
            for key, value in alias_map.items():
                if key in part_low:
                    return value

    if gt_json_path:
        match = re.search(r'[\\/]([^\\/]+)[\\/]annotations[\\/]', str(gt_json_path))
        if match:
            return match.group(1)
    return 'unknown'

def _infer_shot(
    pred_json: str | None = None,
    support_json_path: str | None = None,
    gt_json_path: str | None = None,
    shot: int | None = None,
) -> int | None:
    if shot is not None:
        return int(shot)

    patterns = (r'(\d+)[_-]?shot', r'(\d+)_shot', r'few_shot_(\d+)')
    for path in (support_json_path, pred_json, gt_json_path):
        if not path:
            continue
        text = str(path).lower()
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return int(match.group(1))
    return None

def run_coco_eval(
    gt_json_path: str,
    prediction_results: list[dict[str, Any]],
    pred_json: str = './results/temp_predictions.json',
    target_categories: list[str] | None = None,
    filter_by_categories: bool = True,
    save_results: bool = True,
    support_json_path: str | None = None,
    dataset_name: str | None = None,
    shot: int | None = None,
) -> dict[str, Any]:
    pred_parent = os.path.dirname(os.path.abspath(pred_json))
    os.makedirs(pred_parent, exist_ok=True)

    if not prediction_results:
        with open(pred_json, 'w', encoding='utf-8') as handle:
            json.dump([], handle)
        raise ValueError(
            'prediction_results is empty, COCO evaluation cannot run. '
            'Check that --test_json matches --test_img_dir and proposals are valid.'
        )

    for result in prediction_results:
        for drop_key in ('feat', 'segmentation', 'masks_for_ios'):
            result.pop(drop_key, None)
        for key, value in list(result.items()):
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()

    with open(pred_json, 'w', encoding='utf-8') as handle:
        json.dump(prediction_results, handle)

    coco_gt = pycocotools.coco.COCO(gt_json_path)
    if 'info' not in coco_gt.dataset:
        coco_gt.dataset['info'] = {'description': 'Auto-added info'}
    if 'licenses' not in coco_gt.dataset:
        coco_gt.dataset['licenses'] = []

    target_cat_ids: list[int] | None = None
    if filter_by_categories:
        if not target_categories:
            raise ValueError('filter_by_categories=True requires non-empty target_categories.')
        available_categories = {
            cat['name']: cat['id'] for cat in coco_gt.dataset.get('categories', [])
        }
        missing_categories = [name for name in target_categories if name not in available_categories]
        if missing_categories:
            raise ValueError(
                f'Target categories absent from GT annotations: {missing_categories}. '
                f'Available: {sorted(available_categories)}'
            )
        target_cat_ids = [available_categories[name] for name in target_categories]

    coco_dt = coco_gt.loadRes(prediction_results)
    eval_results: dict[str, Any] = {}

    logger.info('====== COCO Evaluation (BBOX) ======')
    coco_eval = pycocotools.cocoeval.COCOeval(coco_gt, coco_dt, iouType='bbox')
    if filter_by_categories and target_cat_ids:
        coco_eval.params.catIds = target_cat_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    eval_results['bbox'] = {
        'target_categories': target_categories if filter_by_categories else None,
        'stats': coco_eval.stats.tolist(),
    }

    if save_results:
        results_dir = './results'
        os.makedirs(results_dir, exist_ok=True)
        timestamp = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_pid{os.getpid()}"
        inferred_dataset = _infer_dataset_name(
            gt_json_path=gt_json_path,
            pred_json=pred_json,
            support_json_path=support_json_path,
            dataset_name=dataset_name,
        )
        inferred_shot = _infer_shot(
            pred_json=pred_json,
            support_json_path=support_json_path,
            gt_json_path=gt_json_path,
            shot=shot,
        )
        stats = coco_eval.stats
        summary_data = {
            'timestamp': timestamp,
            'dataset_name': inferred_dataset,
            'shot': inferred_shot,
            'gt_json_path': gt_json_path,
            'support_json_path': support_json_path,
            'pred_json': pred_json,
            'target_categories': target_categories,
            'summary_stats': {
                'bbox': {
                    'AP': float(stats[0]),
                    'AP50': float(stats[1]),
                    'AP75': float(stats[2]),
                    'APs': float(stats[3]),
                    'APm': float(stats[4]),
                    'APl': float(stats[5]),
                    'AR': float(stats[6]),
                    'AR50': float(stats[7]),
                    'AR75': float(stats[8]),
                    'ARs': float(stats[9]),
                    'ARm': float(stats[10]),
                    'ARl': float(stats[11]),
                }
            },
        }
        summary_path = os.path.join(results_dir, f'coco_eval_summary_{timestamp}.json')
        with open(summary_path, 'w', encoding='utf-8') as handle:
            json.dump(summary_data, handle, indent=2)
        logger.info('Evaluation summary saved to: %s', summary_path)

    return eval_results
