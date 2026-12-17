#!/bin/bash
# End-to-end BayesOD replication on public COCO 2017 images in BDD format:
# data preparation -> RetinaNet training (BayesOD loss, full covariance) ->
# BayesOD inference on the held-out split -> AP / MUE / PDQ evaluation.
# Also re-runs inference with the diagonal covariance (use_full_covar: False) as an ablation.
#   N_TRAIN, N_VAL  number of COCO train2017 / val2017 images (default 12000 / 1000)
#   STEPS           subset of "prep train infer eval" (default all)
#   CONFIG          yaml config (default docker/configs/retinanet_cocobdd_covar.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."
N_TRAIN=${N_TRAIN:-12000}
N_VAL=${N_VAL:-1000}
STEPS=${STEPS:-prep train infer eval}
CONFIG=${CONFIG:-docker/configs/retinanet_cocobdd_covar.yaml}
CKPT_NAME=$(basename "$CONFIG" .yaml)
PRED_ROOT=data/outputs/${CKPT_NAME}/predictions/testing/bdd

if [[ " $STEPS " == *" prep "* ]]; then
    python3 docker/prepare_coco_bdd.py /data/coco_bdd "$N_TRAIN" "$N_VAL"
fi
if [[ " $STEPS " == *" train "* ]]; then
    python3 docker/compat_run.py src/retina_net/experiments/run_training.py --yaml_path="$CONFIG" --gpu_device=0
fi
if [[ " $STEPS " == *" infer "* ]]; then
    python3 docker/compat_run.py src/retina_net/experiments/run_inference.py --yaml_path="$CONFIG" --gpu_device=0
    CKPT_NUM=$(find "$PRED_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -n | tail -1)
    # Ablation: same network, BayesOD with diagonal instead of full covariance.
    DIAG_CFG=$(mktemp --suffix=.yaml)
    sed "s/use_full_covar: True/use_full_covar: False/" "$CONFIG" > "$DIAG_CFG"
    mv "$PRED_ROOT/$CKPT_NUM/bayes_od_none" "$PRED_ROOT/$CKPT_NUM/bayes_od_full"
    mkdir -p "$(dirname "$DIAG_CFG")/$CKPT_NAME" && cp "$DIAG_CFG" "$(dirname "$DIAG_CFG")/$CKPT_NAME/$CKPT_NAME.yaml"
    python3 docker/compat_run.py src/retina_net/experiments/run_inference.py --yaml_path="$(dirname "$DIAG_CFG")/$CKPT_NAME/$CKPT_NAME.yaml" --gpu_device=0
    mv "$PRED_ROOT/$CKPT_NUM/bayes_od_none" "$PRED_ROOT/$CKPT_NUM/bayes_od_diag"
    rm -rf "$DIAG_CFG" "$(dirname "$DIAG_CFG")/$CKPT_NAME"
fi
if [[ " $STEPS " == *" eval "* ]]; then
    for m in bayes_od_full bayes_od_diag; do
        CKPT_NAME=$CKPT_NAME UNC_METHOD=$m docker/evaluate.sh
    done
fi
echo "[demo] RESULT: PASS (pipeline finished)"
