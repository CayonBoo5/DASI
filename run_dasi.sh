#!/bin/bash
set -e

CUDA_DEVICE="${CUDA_DEVICE:-0}"
BASE_DATA_DIR="${BASE_DATA_DIR:-./data}"
CLIP_MODEL_DIR="${CLIP_MODEL_DIR:-./checkpoints/clip-vit-large-patch14}"
UPN_CHECKPOINT="${UPN_CHECKPOINT:-./checkpoints/upn_large.pth}"
DINOV2_DIR="${DINOV2_DIR:-./checkpoints}"
OUT_ROOT="${OUT_ROOT:-./results/dasi_outputs}"

mkdir -p "${OUT_ROOT}"

# for SHOT in 10 30; do
#   echo ">>> Running DASI: COCO-20i | ${SHOT}-shot"
#   CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python main_dasi.py \
#     --json_path "./data/coco/few_shot_${SHOT}shot_seed33.json" \
#     --data_dir "${BASE_DATA_DIR}" \
#     --test_json "${BASE_DATA_DIR}/coco/annotations/instances_val2017.json" \
#     --test_img_dir "${BASE_DATA_DIR}/coco/val2017" \
#     --upn_checkpoint "${UPN_CHECKPOINT}" \
#     --dinov2_checkpoint_dir "${DINOV2_DIR}" \
#     --clip_model_dir "${CLIP_MODEL_DIR}" \
#     --topk_proposals 100 \
#     --filter_by_categories \
#     --alpha 0.80 \
#     --bg_lambda 0.01 \
#     --gda_temperature 1000 \
#     --pred_json "${OUT_ROOT}/coco_${SHOT}shot/pred.json"
# done

CDFSOD_DATASETS=("ArTaxOr" "clipart1k" "DIOR" "FISH" "NEU-DET" "UODD")
for DATASET in "${CDFSOD_DATASETS[@]}"; do
  for SHOT in 1 5 10; do
    echo ">>> Running DASI: ${DATASET} | ${SHOT}-shot"
    CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python main_dasi.py \
      --json_path "./data/CDFSOD/${DATASET}/annotations/${SHOT}_shot_converted.json" \
      --data_dir "${BASE_DATA_DIR}" \
      --test_json "${BASE_DATA_DIR}/${DATASET}/annotations/test.json" \
      --test_img_dir "${BASE_DATA_DIR}/${DATASET}/test" \
      --upn_checkpoint "${UPN_CHECKPOINT}" \
      --dinov2_checkpoint_dir "${DINOV2_DIR}" \
      --clip_model_dir "${CLIP_MODEL_DIR}" \
      --topk_proposals 100 \
      --filter_by_categories \
      --alpha 0.70 \
      --bg_lambda 0.10 \
      --gda_temperature 1000 \
      --pred_json "${OUT_ROOT}/cdfsod/${DATASET}_${SHOT}shot/pred.json"
  done
done


# # Note: In Pascal-5i, pass --target_categories matching each split (split1: bus sofa cow bird motorbike; split2: horse aeroplane bottle sofa cow; split3: cat motorbike boat sofa sheep)
# PASCAL_TEST_JSON="./data/Pascal/VOC2007Test/voc07test_coco_format.json"
# PASCAL_TEST_IMG_DIR="${BASE_DATA_DIR}/Pascal/VOC2007Test/VOC2007/JPEGImages"
# for SPLIT in 1 2 3; do
#   for SHOT in 1 2 3 5 10; do
#     SUP_JSON="./data/Pascal/vocsplit/split${SPLIT}/${SHOT}shot_seed33.json"
#     if [ -f "${SUP_JSON}" ]; then
#       echo ">>> Running DASI: Pascal-5i Split ${SPLIT} | ${SHOT}-shot"
#       CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python main_dasi.py \
#         --json_path "${SUP_JSON}" \
#         --data_dir "${BASE_DATA_DIR}" \
#         --test_json "${PASCAL_TEST_JSON}" \
#         --test_img_dir "${PASCAL_TEST_IMG_DIR}" \
#         --upn_checkpoint "${UPN_CHECKPOINT}" \
#         --dinov2_checkpoint_dir "${DINOV2_DIR}" \
#         --clip_model_dir "${CLIP_MODEL_DIR}" \
#         --topk_proposals 100 \
#         --filter_by_categories \
#         --alpha 0.80 \
#         --bg_lambda 0.01 \
#         --gda_temperature 1000 \
#         --pred_json "${OUT_ROOT}/pascal/split${SPLIT}_${SHOT}shot/pred.json"
#     else
#       echo "[Skip] Support set annotation file not found: ${SUP_JSON}"
#     fi
#   done
# done
