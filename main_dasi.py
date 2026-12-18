from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any

from chatrex.upn import UPNWrapper
import torch
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

import metric_dasi
import model.dinov2
import model.sam2
import query_util
import support_util_dasi

logger = logging.getLogger(__name__)

def load_class_prompt_dict(path: str) -> dict[str, str | list[str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext != '.json':
        raise ValueError(f'Unsupported prompt file extension: {ext}; use JSON.')
    with open(path, 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f'Prompt file must contain a dict, got {type(data)}')

    normalized: dict[str, str | list[str]] = {}
    for class_name, prompts in data.items():
        if isinstance(prompts, str):
            normalized[class_name] = prompts
        elif isinstance(prompts, (list, tuple)):
            if not all(isinstance(item, str) for item in prompts):
                raise TypeError(f'All prompts for {class_name} must be strings.')
            normalized[class_name] = list(prompts)
        else:
            raise TypeError(
                f'Prompts for {class_name} must be str or list[str], got {type(prompts)}'
            )
    return normalized

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Discriminant-Augmented Semantic Inference (Full DASI) for Training-Free FSOD.'
    )

    parser.add_argument(
        '--json_path',
        type=str,
        default='./data/coco/few_shot_10shot_seed33.json',
        help='支持集标注 JSON 路径。',
    )
    parser.add_argument(
        '--test_json',
        type=str,
        default='./data/coco/annotations/instances_val2017.json',
        help='COCO 格式测试集标注路径。',
    )
    parser.add_argument(
        '--test_img_dir',
        type=str,
        default='./data/coco/val2017',
        help='测试集图像目录路径。',
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='./data',
        help='支持集 JSON 中相对图像路径对应的数据根目录。',
    )
    parser.add_argument('--target_categories', type=str, nargs='+', default=None)
    parser.add_argument('--filter_by_categories', action='store_true')
    parser.add_argument('--pred_json', type=str, default='./results/dasi_pred.json')
    parser.add_argument('--output_summary_dir', type=str, default='')

    parser.add_argument(
        '--model_version',
        type=str,
        default='dinov2_vitl14',
        choices=[
            'dinov2_vits14', 'dinov2_vits14_reg',
            'dinov2_vitb14', 'dinov2_vitb14_reg',
            'dinov2_vitl14', 'dinov2_vitl14_reg',
            'dinov2_vitg14', 'dinov2_vitg14_reg',
        ],
    )
    parser.add_argument('--repo_or_dir', type=str, default='./dinov2')
    parser.add_argument('--dinov2_checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--dinov2_image_size', type=int, default=630)
    parser.add_argument('--sam2_model_type', type=str, default='large')
    parser.add_argument('--points_per_side', type=int, default=32)
    parser.add_argument('--upn_checkpoint', type=str, default='./checkpoints/upn_large.pth')
    parser.add_argument('--clip_model_dir', type=str, default='./checkpoints/clip-vit-large-patch14')
    parser.add_argument('--class_prompt_file', type=str, default='')
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
    )

    parser.add_argument('--topk_proposals', type=int, default=100)
    parser.add_argument('--sam_batch_size', type=int, default=32)
    parser.add_argument('--min_threshold', type=float, default=0.01)

    parser.add_argument('--alpha', type=float, default=0.80)
    parser.add_argument('--bg_lambda', type=float, default=0.01)
    parser.add_argument('--gda_temperature', type=float, default=1000.0)
    parser.add_argument('--diffusion_steps', type=int, default=30)
    parser.add_argument('--alp', type=float, default=0.3)
    parser.add_argument('--lamb', type=float, default=0.5)
    parser.add_argument('--max_detections_per_image', type=int, default=100)

    return parser.parse_args()

def build_dinov2_checkpoint_path(args: argparse.Namespace) -> str:
    base_name = args.model_version.replace('_reg', '')
    suffix = 'reg4_pretrain.pth' if args.model_version.endswith('_reg') else 'pretrain.pth'
    return os.path.join(args.dinov2_checkpoint_dir, f'{base_name}_{suffix}')

def load_clip(
    args: argparse.Namespace,
    need_tokenizer: bool = True,
) -> tuple[CLIPModel, CLIPProcessor, CLIPTokenizer | None]:
    if not args.clip_model_dir:
        raise ValueError('--clip_model_dir is required.')
    logger.info('Loading CLIP from %s...', args.clip_model_dir)
    clip_model = CLIPModel.from_pretrained(
        args.clip_model_dir,
        local_files_only=True,
    ).to(args.device)
    clip_model.eval()
    try:
        clip_processor = CLIPProcessor.from_pretrained(
            args.clip_model_dir,
            local_files_only=True,
            use_fast=False,
        )
    except TypeError:
        clip_processor = CLIPProcessor.from_pretrained(
            args.clip_model_dir,
            local_files_only=True,
        )
    clip_tokenizer = None
    if need_tokenizer:
        clip_tokenizer = CLIPTokenizer.from_pretrained(
            args.clip_model_dir,
            local_files_only=True,
        )
    return clip_model, clip_processor, clip_tokenizer

def load_support_data(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    if not args.json_path or not args.data_dir:
        raise ValueError('--json_path and --data_dir are required.')
    with open(args.json_path, 'r', encoding='utf-8') as handle:
        support_data = json.load(handle)
    if not isinstance(support_data, dict) or not support_data:
        raise ValueError('Support JSON must contain a non-empty class-to-instance dict.')
    for class_name, instances in support_data.items():
        logger.info('Support class=%s, instances=%d', class_name, len(instances))
    return support_data

def resolve_eval_categories(
    args: argparse.Namespace,
    proto_cls: list[str],
    coco_style_loader: Any,
) -> list[str] | None:
    eval_target_categories = args.target_categories
    if args.filter_by_categories and eval_target_categories is None:
        eval_target_categories = list(proto_cls)
        logger.info('Using support classes as target evaluation categories: %s', eval_target_categories)

    dataset_category_names = set(
        metric_dasi.get_category_id_to_name(coco_style_loader).values()
    )
    if args.filter_by_categories:
        if not eval_target_categories:
            raise ValueError('--filter_by_categories requires non-empty target categories.')
        missing = [name for name in eval_target_categories if name not in dataset_category_names]
        if missing:
            raise ValueError(f'Target categories absent from test annotations: {missing}')
    return eval_target_categories

def bbox_stats_from_eval(eval_results: dict[str, Any]) -> dict[str, float]:
    stats = eval_results['bbox']['stats']
    return {'AP': float(stats[0]), 'AP50': float(stats[1]), 'AP75': float(stats[2])}

def save_json(path: str, obj: dict[str, Any]) -> None:
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, 'w', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
    logger.info('Saved JSON to %s', abs_path)

def run_dasi(
    args: argparse.Namespace,
    coco_style_loader: Any,
    sam2_predictor: Any,
    feat_extractor: Any,
    image_transform: Any,
    upn: UPNWrapper,
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    clip_tokenizer: CLIPTokenizer,
) -> None:
    support_data = load_support_data(args)
    memory_bank, bg_features, support_features = support_util_dasi.extract_support_features(
        support_data=support_data,
        sam2_predictor=sam2_predictor,
        feat_extractor=feat_extractor,
        image_transform=image_transform,
        data_dir=args.data_dir,
        device=args.device,
    )
    proto_feat, proto_cls, bg_proto = support_util_dasi.compute_prototype_weights(
        memory_bank=memory_bank,
        background_features=bg_features,
        device=args.device,
    )

    class_prompt_dict = (
        load_class_prompt_dict(args.class_prompt_file)
        if args.class_prompt_file else None
    )
    text_feat = support_util_dasi.build_text_prototypes_clip(
        class_names=proto_cls,
        clip_model=clip_model,
        clip_tokenizer=clip_tokenizer,
        device=args.device,
        class_prompt_dict=class_prompt_dict,
    )

    predictions = metric_dasi.generate_dasi_predictions(
        coco_style_loader=coco_style_loader,
        image_root_dir=args.test_img_dir,
        sam2_mask_predictor=sam2_predictor,
        feat_extractor=feat_extractor,
        image_transform=image_transform,
        proto_feat=proto_feat,
        proto_cls=proto_cls,
        bg_proto=bg_proto,
        support_features=support_features,
        text_feat=text_feat,
        clip_model=clip_model,
        clip_processor=clip_processor,
        upn=upn,
        diffusion_steps=args.diffusion_steps,
        alp=args.alp,
        lamb=args.lamb,
        device=args.device,
        min_threshold=args.min_threshold,
        topk_proposals=args.topk_proposals,
        sam_batch_size=args.sam_batch_size,
        alpha=args.alpha,
        bg_lambda=args.bg_lambda,
        gda_temperature=args.gda_temperature,
        max_detections_per_image=args.max_detections_per_image,
    )

    eval_target_categories = resolve_eval_categories(args, proto_cls, coco_style_loader)
    eval_res = metric_dasi.run_coco_eval(
        gt_json_path=args.test_json,
        prediction_results=predictions,
        pred_json=args.pred_json,
        target_categories=eval_target_categories,
        filter_by_categories=args.filter_by_categories,
        support_json_path=args.json_path,
    )
    summary_metrics = {k: v * 100.0 for k, v in bbox_stats_from_eval(eval_res).items()}

    out_dir = (
        os.path.abspath(args.output_summary_dir)
        if args.output_summary_dir
        else os.path.dirname(os.path.abspath(args.pred_json))
    )
    os.makedirs(out_dir, exist_ok=True)
    save_json(
        os.path.join(out_dir, 'dasi_summary.json'),
        {
            'method': 'Full DASI (online)',
            'support_json': args.json_path,
            'alpha': args.alpha,
            'bg_lambda': args.bg_lambda,
            'gda_temperature': args.gda_temperature,
            'metrics': summary_metrics,
        },
    )
    csv_out = os.path.join(out_dir, 'dasi_summary.csv')
    with open(csv_out, 'w', encoding='utf-8') as handle:
        handle.write('method,nAP,nAP50,nAP75\n')
        handle.write(
            f"Full DASI,{summary_metrics['AP']:.2f},{summary_metrics['AP50']:.2f},{summary_metrics['AP75']:.2f}\n"
        )
    logger.info(
        'Full DASI finished: nAP=%.2f, nAP50=%.2f, nAP75=%.2f',
        summary_metrics['AP'],
        summary_metrics['AP50'],
        summary_metrics['AP75'],
    )

def main() -> None:
    # 将根日志器设为 WARNING 以屏蔽 SAM2 等第三方库向 root 输出的 INFO 刷屏，仅放行 DASI 模块日志
    logging.basicConfig(
        level=logging.WARNING,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    for module_name in ('__main__', 'main_dasi', 'metric_dasi', 'support_util_dasi', 'query_util'):
        logging.getLogger(module_name).setLevel(logging.INFO)
    args = parse_args()
    logger.info('Arguments:\n%s', json.dumps(vars(args), ensure_ascii=False, indent=2))

    _image_paths, coco_style_loader = query_util.load_voc2007_coco_json(
        args.test_json,
        args.test_img_dir,
    )

    pretrained_path = build_dinov2_checkpoint_path(args)
    logger.info('Loading DINOv2 (%s) from %s...', args.model_version, pretrained_path)
    feat_extractor, image_transform = model.dinov2.load_dinov2_model(
        args.device,
        args.model_version,
        image_size=(args.dinov2_image_size, args.dinov2_image_size),
        repo_or_dir=args.repo_or_dir,
        pretrained=pretrained_path,
    )
    logger.info('Loading SAM2 (%s)...', args.sam2_model_type)
    _sam2_model, sam2_predictor, _sam2_mask_generator = model.sam2.load_sam2_components(
        model_type=args.sam2_model_type,
        device=args.device,
        points_per_side=args.points_per_side,
    )
    logger.info('Loading UPN from %s...', args.upn_checkpoint)
    upn = UPNWrapper(args.upn_checkpoint)
    clip_model, clip_processor, clip_tokenizer = load_clip(args, need_tokenizer=True)
    if clip_tokenizer is None:
        raise RuntimeError('CLIPTokenizer failed to initialize.')

    run_dasi(
        args=args,
        coco_style_loader=coco_style_loader,
        sam2_predictor=sam2_predictor,
        feat_extractor=feat_extractor,
        image_transform=image_transform,
        upn=upn,
        clip_model=clip_model,
        clip_processor=clip_processor,
        clip_tokenizer=clip_tokenizer,
    )

if __name__ == '__main__':
    main()
