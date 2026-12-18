# Discriminant-Augmented Semantic Inference (DASI) for Training-Free Few-Shot Object Detection

This archive provides the official reference implementation of the **DASI** framework for training-free few-shot object detection (submitted to *Neural Networks*). Consistent with the FSOD-VFM pipeline, inference performs end-to-end online feature extraction and scoring over frozen foundation models without requiring pre-cached proposal features on disk.

## 1. Repository Structure

| File / Directory | Description |
| :--- | :--- |
| `main_dasi.py` | Main CLI entry point for loading DINOv2, SAM2, UPN, and CLIP and running online DASI inference and evaluation. |
| `metric_dasi.py` | Closed-form empirical-Bayes ridge-regularized R-LDA precision estimation, 1-shot cosine fallback, CLIP semantic fusion, background-modulated regularization, graph-diffusion post-processing, and `COCOeval` evaluation. |
| `support_util_dasi.py` | Support-set DINOv2 masked feature extraction, SAM2 foreground segmentation, class-specific global background prototype construction, and CLIP text-prototype construction. |
| `run_dasi.sh` | Shell evaluation script with calibrated configurations for CD-FSOD (and template commands for COCO-20$^i$ and Pascal-5$^i$). |
| `data/` | Official few-shot support-set annotation JSON splits and benchmark annotation schemas for COCO-20$^i$, Pascal-5$^i$, and CD-FSOD. |
| `model/`, `chatrex/`, `sam2/`, `dinov2/`, `query_util.py` | Upstream foundation-model wrappers and proposal/mask/query utilities following FSOD-VFM. |
| `fsod.yml` | Reference Conda environment specification. |

## 2. Environment & Frozen Pretrained Checkpoints

### Python Dependencies
- Python $\ge$ 3.10
- PyTorch $\ge$ 2.1, `torchvision`
- `transformers`, `pycocotools`, `opencv-python`, `Pillow`, `numpy`, `tqdm`

### Required Frozen Checkpoints
Place the frozen pretrained weights in `./checkpoints` (or pass explicit paths via CLI flags):
- `upn_large.pth` (Universal Proposal Network, UPN-L)
- `sam2.1_hiera_large.pt` (SAM2.1 Hiera-Large)
- `dinov2_vitl14_pretrain.pth` (DINOv2-ViT-L/14)
- `openai/clip-vit-large-patch14` (CLIP-ViT-L/14)

## 3. Calibrated Benchmark Configurations

| Benchmark Group | $\alpha$ (Foreground Weight) | $\lambda$ (Background Weight) | $\tau$ (Temperature) |
| :--- | :---: | :---: | :---: |
| Natural-image benchmarks (COCO-20$^i$, Pascal-5$^i$) | `0.80` | `0.01` | `1000.0` |
| Cross-domain benchmarks (CD-FSOD) | `0.70` | `0.10` | `1000.0` |

> Note: When $K > 1$ (multi-shot), the foreground branch uses closed-form regularized shared-covariance R-LDA scoring; when $K = 1$ (1-shot), it falls back to clamped cosine prototype matching.

## 4. Quick Start (Online Evaluation)

Example command on COCO-20$^i$ 10-shot:

```bash
python main_dasi.py \
  --json_path ./data/coco/few_shot_10shot_seed33.json \
  --data_dir ./data \
  --test_json ./data/coco/annotations/instances_val2017.json \
  --test_img_dir ./data/coco/val2017 \
  --upn_checkpoint ./checkpoints/upn_large.pth \
  --dinov2_checkpoint_dir ./checkpoints \
  --clip_model_dir ./checkpoints/clip-vit-large-patch14 \
  --topk_proposals 100 \
  --filter_by_categories \
  --alpha 0.80 \
  --bg_lambda 0.01 \
  --gda_temperature 1000 \
  --pred_json ./results/coco_10shot/pred.json
```

Or run the evaluation script after configuring dataset and checkpoint paths:

```bash
BASE_DATA_DIR=/path/to/datasets CLIP_MODEL_DIR=/path/to/clip-vit-large-patch14 bash run_dasi.sh
```
