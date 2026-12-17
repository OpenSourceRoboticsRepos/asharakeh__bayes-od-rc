#!/bin/bash
# Run the repository's BDD offline evaluation (AP, PDQ, minimum uncertainty error)
# (PDQ through docker/fast_pdq.py: same heatmaps, vectorised bivariate normal CDF)
# on BayesOD predictions, with the hard-coded paths/names replaced through env vars.
#   CKPT_NAME   checkpoint/config name        (default retinanet_cocobdd_covar)
#   CKPT_NUM    checkpoint id of predictions  (default: the only/last one found)
#   UNC_METHOD  predictions sub-folder        (default bayes_od_none)
#   BDD_DIR     dataset root in BDD layout    (default /data/coco_bdd)
#   IM_H, IM_W  image size used for the PDQ GT masks (default 480 640; BDD is 720 1280)
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT_NAME=${CKPT_NAME:-retinanet_cocobdd_covar}
UNC_METHOD=${UNC_METHOD:-bayes_od_none}
BDD_DIR=${BDD_DIR:-/data/coco_bdd}
IM_H=${IM_H:-480}
IM_W=${IM_W:-640}
PRED_ROOT=data/outputs/${CKPT_NAME}/predictions/testing/bdd
if [ -z "${CKPT_NUM:-}" ]; then
    CKPT_NUM=$(find "$PRED_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -n | tail -1)
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
for s in compute_ap compute_pdq compute_uncertainty_error; do
    sed -e "s#os.path.expanduser('~/Datasets/bdd100k')#'${BDD_DIR}'#" \
        -e "s#checkpoint_name = '.*'#checkpoint_name = '${CKPT_NAME}'#" \
        -e "s#checkpoint_number = '.*'#checkpoint_number = '${CKPT_NUM}'#" \
        -e "s#uncertainty_method = 'bayes_od_none'#uncertainty_method = '${UNC_METHOD}'#" \
        -e "s#np.zeros(\[720, 1280\]#np.zeros([${IM_H}, ${IM_W}]#" \
        "src/retina_net/offline_eval/bdd/${s}.py" > "$WORK/${s}.py"
done
sed "s#entropy_method = 'categorical'#entropy_method = 'gaussian'#" \
    "$WORK/compute_uncertainty_error.py" > "$WORK/compute_uncertainty_error_gaussian.py"
echo "[eval] ${CKPT_NAME} ckpt ${CKPT_NUM} ${UNC_METHOD}"
echo "[eval] ---- AP (IoU 0.5) ----"
python3 "$WORK/compute_ap.py"
echo "[eval] ---- Minimum uncertainty error (categorical entropy, CMUE) ----"
python3 "$WORK/compute_uncertainty_error.py"
echo "[eval] ---- Minimum uncertainty error (Gaussian entropy, GMUE) ----"
python3 "$WORK/compute_uncertainty_error_gaussian.py"
echo "[eval] ---- PDQ ----"
python3 docker/fast_pdq.py "$WORK/compute_pdq.py" | grep -v "PDQ starting\|PDQ Ended"
