#!/usr/bin/env bash

set -u
set -o pipefail
export PYTHONUNBUFFERED=1

DATA="${DATA:-nuimages}"
MODEL="dino"
MODEL_CFG="models/detection/cfg/$MODEL.yaml"
TRAIN_CFG="scripts/bash/cfg/trainer/dino_train_nuimages.yaml"
DEVICE="${DEVICE:-cuda:0 cuda:1}"

# mkdir -p "runs/train/$DATA/$MODEL/baseline"

# python scripts/train.py \
#   --config "$TRAIN_CFG" \
#   --model "$MODEL_CFG" \
#   --data "$DATA" \
#   --seed 42 \
#   --device "${DEVICE}" \
#   --output-dir "runs/train/$DATA/$MODEL/baseline" \
#   --remiss-config "scripts/bash/cfg/baseline/mb_on.yaml" \
#   --hard-replay-config "scripts/bash/cfg/baseline/hr_off.yaml" \
#   2>&1 | tee -a "runs/train/$DATA/$MODEL/baseline/train.log"

# mkdir -p "runs/train/$DATA/$MODEL/HR-R0025"

# python scripts/train.py \
#   --config "$TRAIN_CFG" \
#   --model "$MODEL_CFG" \
#   --data "$DATA" \
#   --seed 42 \
#   --device "${DEVICE}" \
#   --output-dir "runs/train/$DATA/$MODEL/HR-R0025" \
#   --remiss-config "scripts/bash/cfg/hr_ratio/mb_on.yaml" \
#   --hard-replay-config "scripts/bash/cfg/hr_ratio/hr_0025.yaml" \
#   2>&1 | tee -a "runs/train/$DATA/$MODEL/HR-R0025/train.log"

# mkdir -p "runs/train/$DATA/$MODEL/HR-R0050"

# python scripts/train.py \
#   --config "$TRAIN_CFG" \
#   --model "$MODEL_CFG" \
#   --data "$DATA" \
#   --seed 42 \
#   --device "${DEVICE}" \
#   --output-dir "runs/train/$DATA/$MODEL/HR-R0050" \
#   --remiss-config "scripts/bash/cfg/hr_ratio/mb_on.yaml" \
#   --hard-replay-config "scripts/bash/cfg/hr_ratio/hr_0050.yaml" \
#   2>&1 | tee -a "runs/train/$DATA/$MODEL/HR-R0050/train.log"

mkdir -p "runs/train/$DATA/$MODEL/HR-R0075"

python scripts/train.py \
  --config "$TRAIN_CFG" \
  --model "$MODEL_CFG" \
  --data "$DATA" \
  --seed 42 \
  --device "${DEVICE}" \
  --output-dir "runs/train/$DATA/$MODEL/HR-R0075" \
  --remiss-config "scripts/bash/cfg/hr_ratio/mb_on.yaml" \
  --hard-replay-config "scripts/bash/cfg/hr_ratio/hr_0075.yaml" \
  2>&1 | tee -a "runs/train/$DATA/$MODEL/HR-R0075/train.log"