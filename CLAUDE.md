# CLAUDE.md

## What this is

TensorFlow 2 code for **BayesOD: A Bayesian Approach for Uncertainty Estimation in Deep Object
Detectors** (Harakeh, Smart, Waslander, ICRA 2020). A RetinaNet (ResNet-50 + FPN) predicts per-anchor
class logits, box regressions and (with `retinanet_bdd_covar.yaml`) a full 4x4 box covariance (Cholesky
parametrisation, loss from the paper). At test time MC dropout (10 samples) in the heads gives epistemic
uncertainty; BayesOD fuses anchor-level Gaussian (box) and Dirichlet/categorical (class) likelihoods with
priors, replaces NMS by Bayesian clustering, and outputs per-object box means, covariances and
categorical parameters. Evaluation: AP, PDQ and minimum uncertainty error (MUE).

## Layout

- `src/retina_net/models/` network (feature extractor, FPN decoder, cls/reg/cov heads, losses)
- `src/retina_net/anchor_generator/` FPN anchors and box encoding
- `src/retina_net/datasets/{bdd,kitti}/` tf.data handlers (BDD: flat label json, images under `images/100k/<split>`)
- `src/retina_net/experiments/run_training.py | run_validation.py | run_inference.py` entry points
  (`--yaml_path`, `--gpu_device`); outputs go to `<repo>/data/outputs/<checkpoint_name>/`
  (config file name must equal `checkpoint_name`)
- `src/retina_net/experiments/inference_utils.py` BayesOD inference and clustering
- `src/retina_net/offline_eval/{bdd,kitti}/compute_{ap,pdq,uncertainty_error}.py` evaluation (paths and
  checkpoint names hard-coded at the top of each script)
- `demos/` anchor demo, prediction/uncertainty visualisation (need the datasets)

## Data and weights

BDD100K and KITTI (the paper's datasets) require registration; the README's Google-Drive checkpoints
(BDD, COCO) return 404 (checked 2026-12-17). The COCO dataset handler/configs were never released.

## Docker (replication)

- `Dockerfile`: `tensorflow/tensorflow:2.6.0-gpu` (CUDA 11.2, Ampere OK, Python 3.6) + pinned pip deps;
  ImageNet ResNet-50 weights are fetched at build time. Default CMD `docker/smoke_test.py` builds the model,
  generates anchors and runs one BayesOD inference on a random image (no data).
- `docker/prepare_coco_bdd.py`: converts public COCO 2017 images of the BDD classes (car, truck, bus, person,
  bicycle->bike, motorcycle->motor) into the BDD layout, resized to 640x480.
- `docker/configs/retinanet_cocobdd_covar.yaml`: `retinanet_bdd_covar.yaml` with the dataset path, a reduced
  schedule and batch size changed.
- `docker/run_pipeline.sh`: prep -> train -> BayesOD inference (full and diagonal covariance) -> evaluation.
- `docker/evaluate.sh`: runs the repo's three BDD evaluation scripts with paths/names set by env vars
  (sed on temporary copies; PDQ GT mask size set to the image size; adds the Gaussian-entropy MUE).
- `docker/compat_run.py`: runs training/inference with the TF 2.0 element-wise `keras.losses.Huber`
  (TF >= 2.2 averages over the last axis, which breaks the covariance losses).
- `docker/fast_pdq.py`: runs `compute_pdq.py` with a vectorised bivariate normal CDF (Genz) in place of
  scipy's per-point `multivariate_normal.cdf` (identical values, hours -> minutes).
- Gotchas: `l2_norm_rate: 1e-6` is read as a string by PyYAML (use `1.0e-6` with TF >= 2.4); `ckpt_idx` is
  1-based (`ckpt_idx: 0` = last); with `checkpoint_interval: 1.0` the last epoch is never saved.

```
docker build -t osrr/asharakeh__bayes-od-rc:demo .
docker run --rm --gpus all osrr/asharakeh__bayes-od-rc:demo
docker run --rm --gpus all -v <work>/data:/data -v <work>/outputs:/opt/bayes-od-rc/data \
    osrr/asharakeh__bayes-od-rc:demo docker/run_pipeline.sh
```
