#!/usr/bin/env bash

set -u
set -o pipefail
export PYTHONUNBUFFERED=1

DATA="${DATA:-bdd100k}"
MODEL="fcos"
BACKBONE="resnet50"
PWD="scripts/bash/fcos_HR_ratio"
MODEL_CFG="models/detection/cfg/$MODEL.yaml"
TRAIN_CFG="scripts/bash/cfg/fcos_train.yaml"
DEVICE="${DEVICE:-cuda:0}"
MODE="${MODE:-90K}"

mkdir -p "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0025"

uv run scripts/train.py \
  --config "$TRAIN_CFG" \
  --model "$MODEL_CFG" \
  --data "$DATA" \
  --seed 42 \
  --device "${DEVICE}" \
  --output-dir "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0025" \
  --remiss-config "$PWD/cfg/remiss.yaml" \
  --hard-replay-config "$PWD/cfg/HR_0025.yaml" \
  2>&1 | tee -a "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0025/train.log"

mkdir -p "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R005"

uv run scripts/train.py \
  --config "$TRAIN_CFG" \
  --model "$MODEL_CFG" \
  --data "$DATA" \
  --seed 42 \
  --device "${DEVICE}" \
  --output-dir "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R005" \
  --remiss-config "$PWD/cfg/remiss.yaml" \
  --hard-replay-config "$PWD/cfg/HR_005.yaml" \
  2>&1 | tee -a "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R005/train.log"

mkdir -p "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0075"

uv run scripts/train.py \
  --config "$TRAIN_CFG" \
  --model "$MODEL_CFG" \
  --data "$DATA" \
  --seed 42 \
  --device "${DEVICE}" \
  --output-dir "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0075" \
  --remiss-config "$PWD/cfg/remiss.yaml" \
  --hard-replay-config "$PWD/cfg/HR_0075.yaml" \
  2>&1 | tee -a "runs/train/$DATA/$MODEL/$BACKBONE/$MODE/HR-R0075/train.log"
