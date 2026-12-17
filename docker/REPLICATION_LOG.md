---
venue: ICRA
year: 2020
repo: asharakeh__bayes-od-rc
url: https://github.com/asharakeh/bayes-od-rc
commit: 3f478e5
paper: "BayesOD: A Bayesian Approach for Uncertainty Estimation in Deep Object Detectors"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/smoke_test.py, docker/prepare_coco_bdd.py, docker/configs/retinanet_cocobdd_covar.yaml, docker/run_pipeline.sh, docker/evaluate.sh, docker/compat_run.py, docker/fast_pdq.py
base_image: tensorflow/tensorflow:2.6.0-gpu
gpu_required: "yes"
data: downloaded COCO 2017 annotations (241 MB) and 13,000 COCO images of the BDD classes (12k train2017 + 1k val2017, ~1.3 GB after resizing to 640x480), converted to the BDD label format
demo: default command builds RetinaNet from the BayesOD covariance config and checks one MC-dropout forward pass (no data); docker/run_pipeline.sh prepares the COCO-in-BDD-format data, trains RetinaNet with the BayesOD full-covariance loss, runs BayesOD inference (full and diagonal covariance) and the repo's AP / MUE / PDQ evaluation
run_command: docker build -t osrr/asharakeh__bayes-od-rc:demo . && docker run --rm --gpus all osrr/asharakeh__bayes-od-rc:demo && docker run --rm --gpus all -v <work>/data:/data -v <work>/outputs:/opt/bayes-od-rc/data osrr/asharakeh__bayes-od-rc:demo docker/run_pipeline.sh
result: partial
result_detail: "BDD/KITTI need a login and both released checkpoints are 404; trained the BayesOD full-covariance RetinaNet on 12k COCO images of the 6 BDD classes (8 epochs at batch 4, 2.3 GPU-h; last saved checkpoint = 7 epochs) and evaluated BayesOD on 1k COCO val images: mAP@0.5 8.86%, PDQ 37.83, mCMUE 28.99%, mGMUE 45.78% (paper COCO: 35.41 / 23.15 / 24.13 / 30.23); diagonal-covariance inference 8.42 / 37.85 / 28.90 / 46.30; baselines not in the release, so the paper's comparison cannot be checked"
fixes: dm-tree pinned to 0.1.6 (py3.6 wheel); TF 2.6 image for sm_86; l2_norm_rate 1e-6 written as 1.0e-6 (PyYAML string rejected by TF >= 2.4); element-wise Huber loss restored through a wrapper (TF >= 2.2 Huber averages the last axis and breaks the covariance loss); PDQ heatmaps computed with a vectorised bivariate normal CDF instead of scipy's per-point cdf (hours to minutes, same values); evaluation scripts' hard-coded paths, checkpoint names and 720x1280 PDQ mask size set via sed on temporary copies; ckpt_idx 0 selects the last checkpoint
image_size: 6.2 GB
build_minutes: 8
work_minutes: 220
date: "2026-12-17"
---

## Summary

BayesOD replaces RetinaNet's NMS by Bayesian inference over anchor clusters: per-anchor
Gaussian (box, aleatoric full covariance from a Cholesky-style head, plus MC-dropout epistemic
spread) and Dirichlet/categorical (class) likelihoods are fused with priors into one posterior
per object. The paper's claim (Table I) is that BayesOD beats four uncertainty-estimation baselines
on mAP, PDQ and especially minimum uncertainty error (MUE) on BDD, KITTI, COCO and Pascal VOC.

None of the paper's experiments can be reproduced exactly: BDD100K and KITTI require a login (and
the BDD hosts did not even resolve from here), both released checkpoints (BDD, COCO) on Google
Drive return 404, the COCO/Pascal dataset handlers were never released, and the release only
contains BayesOD itself (the four baselines and the "standard NMS" ablation are not in the code).

What was done instead, entirely with public data: COCO 2017 images that contain the BDD classes
(car, truck, bus, person, bicycle->bike, motorcycle->motor; COCO has no "rider") were converted to
the BDD layout the repo reads, a RetinaNet was trained with the paper's full-covariance loss on 12k
of them (reduced schedule, 2.3 GPU-hours), and BayesOD inference plus the repo's AP / MUE / PDQ
evaluation were run on 1k held-out COCO val images. The whole pipeline (training, MC-dropout
inference, BayesOD fusion and clustering, the three metrics) works after four compatibility
fixes. Numbers are not comparable to the paper's (different data, 6 classes, ~1/40 of a COCO
schedule), and the claimed improvement over baselines cannot be tested from the release.

## Repository

- TensorFlow 2.0 code (README: Python 3.6, TF 2.0, Ubuntu 18.04), "Alpha"; author later moved to a
  PyTorch implementation (pod_compare).
- `src/retina_net/experiments/run_training.py | run_inference.py`, configs `retinanet_bdd.yaml`
  (Kendall diagonal loss) and `retinanet_bdd_covar.yaml` (paper loss, full covariance).
- `src/retina_net/offline_eval/{bdd,kitti}/compute_{ap,pdq,uncertainty_error}.py` with hard-coded
  dataset paths, checkpoint names and image size.
- No Dockerfile; no tests; README's "initial test" (`anchor_generation_demo.py`) needs BDD images.

## Steps

1. **Data/weights check.** `drive.google.com/uc?id=...` and `/file/d/.../view` for both checkpoints:
   HTTP 404. `dl.cv.ethz.ch`, `doc.bdd100k.com` do not resolve; `bdd-data.berkeley.edu` does not answer
   (and historically needs a login). KITTI needs registration. So: public COCO only.
2. **Docker.** `tensorflow/tensorflow:2.6.0-gpu` (CUDA 11.2 with sm_86 kernels, Python 3.6). No apt
   (expired CUDA key); pip pins. First build failed: `dm-tree` (tfp dependency) needed cmake to build
   from source -> pinned `dm-tree==0.1.6` (py3.6 wheel). ImageNet ResNet-50 weights fetched at build time
   from the URL in `run_training.py`.
3. **Smoke test** (`docker/smoke_test.py`, default CMD). Errors on the way:
   `KeyError: 'anchors_per_location'` (derived by `config_utils.setup`, replicated in the script);
   `ValueError: Value: 1e-6 is not a valid regularization penalty number` (PyYAML reads `1e-6` as a
   string; TF 2.0 accepted it, TF 2.6 does not -> `1.0e-6` in our config). BayesOD on an untrained head
   fails with `Input is not invertible` (singular fused covariances), so the smoke test only checks the
   MC-dropout outputs and that the full covariances are positive definite; BayesOD itself runs in the
   pipeline.
4. **Data.** `docker/prepare_coco_bdd.py` downloads the COCO annotations and the selected images one by
   one from `images.cocodataset.org`, resizes them to 640x480 (fixed size needed by the `tf.function`
   training step; COCO is mostly 640x480 already) and writes `labels/{train,val}.json` in BDD's flat
   format. 12,000 train images (56,646 boxes) and 1,000 val images (4,714 boxes; person 3,601, car 651,
   motor 130, truck 130, bike 116, bus 86). About 13 minutes.
5. **Training fix.** First step crashed in the covariance loss:
   `Dimensions must be equal, but are 57600 and 4 ... [4,57600,4], [4,57600]`. In TF >= 2.2,
   `keras.losses.Huber(reduction=NONE)` averages over the last axis; in TF 2.0 it was element-wise.
   `docker/compat_run.py` swaps in an element-wise Huber and runs the script unchanged via `runpy`.
6. **Schedule.** Measured 0.35 s/step at batch 4 (11 GB GPU memory). Paper config: batch 3, 10 epochs on
   BDD (70k images), decay at epochs 3 and 9. Used: batch 4, 8 epochs of 12k images (24,000 steps),
   lr 1e-3 Adam, decay x0.1 at epochs 3 and 7, checkpoint every epoch: 2 h 19 min. Loss 11,741 (step 0)
   -> 20.2 (1k) -> 12.7 (5k) -> 10.5 (20k) -> 10.2 (23k). Repo quirk: checkpoints are saved only at
   multiples of the interval, so the last one is step 21,000 (7 epochs); the 8th epoch (lr 1e-5) is lost.
7. **Inference.** `run_inference.py` (10 MC-dropout samples, BayesOD with non-informative Dirichlet and
   isotropic Gaussian priors, as released) on the 1,000 val images, 6.3 fps; repeated with
   `use_full_covar: False` as a cheap inference-time ablation. `ckpt_idx` is used as
   `list[ckpt_idx - 1]`, so `ckpt_idx: 0` = last checkpoint.
8. **Evaluation.** `docker/evaluate.sh` runs the repo's three BDD scripts on temporary sed-patched copies
   (dataset path, checkpoint name/number, predictions folder, PDQ GT mask 720x1280 -> 480x640) and also
   the Gaussian-entropy variant of MUE. PDQ with the released code took >17 min for 50 images: scipy's
   `multivariate_normal.cdf` loops over every pixel of each heatmap ROI. `docker/fast_pdq.py` replaces it in
   `pdq_data_holders` by Genz's vectorised bivariate normal CDF (max abs difference to scipy 3e-16 on
   random tests); PDQ for 1,000 images then takes ~10 min on 16 threads.

## Result

BayesOD on 1,000 COCO val2017 images (6 BDD classes), network trained 7 saved epochs on 12k COCO images:

| | mAP@0.5 (%) | PDQ | mCMUE (%) | mGMUE (%) |
|---|---|---|---|---|
| BayesOD, full covariance (this run) | 8.86 | 37.83 | 28.99 | 45.78 |
| BayesOD, diagonal covariance at inference (this run) | 8.42 | 37.85 | 28.90 | 46.30 |
| Paper, COCO->COCO, BayesOD full system (80 classes) | 35.41 | 23.15 | 24.13 | 30.23 |
| Paper, COCO, diagonal covariance (retrained with Eq. 2 loss) | 34.77 | 22.64 | 25.25 | 30.69 |
| Paper, COCO, best baseline per column | 33.71 | 23.08 | 25.76 | 40.39 |

Excerpt (full covariance):

```
[eval] retinanet_cocobdd_covar ckpt 8 bayes_od_full
Mean AP: 8.863401116915876
|  bike 5.85 | bus 12.48 | car 11.56 | motor 4.80 | person 15.41 | truck 3.08 |
Average categorical MUE: 0.28989981385773594
Average gaussian MUE: 0.4578007687398591
|       score       | True Positives | False Positives | False Negatives | Avg Spatial Q | Avg Label Q | Avg Overall Q |
| 37.82736254306937 |      3725      |      40058      |       454       |    0.5188     |   0.3502    |    0.3822     |
```

Smoke test (default command):

```
[demo] GPUs visible: 1
[demo] anchors: (57600, 4)
[demo] MC-dropout outputs: cls (10, 57600, 8) reg (10, 57600, 4) covar (10, 57600, 4, 4)
[demo] full covariances of 100 anchors: min eigenvalue 0.00203; MC-dropout box spread 2.5e+05
[demo] RESULT: PASS
```

Reading: the released pipeline trains, produces per-object box covariances and categorical
posteriors, and its metrics run end to end. Detection accuracy is low (8.9% mAP@0.5) because of the
short schedule on 12k images at 640x480, so the absolute MUE values are much worse than the paper's
and the PDQ (37.8, inflated by the repo's covariance scaling `* 70` and its 0.5445 score threshold, on
only 6 classes) is not comparable either. Full vs diagonal covariance makes almost no difference here
(+0.44 mAP, -0.5 mGMUE, PDQ and mCMUE equal), the same direction and size as the paper's small
Table II difference, but ours is only an inference-time switch on one network, not the paper's
retrained diagonal model.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/asharakeh__bayes-od-rc.git
cd asharakeh__bayes-od-rc
docker build -t osrr/asharakeh__bayes-od-rc:demo .
docker run --rm --gpus all osrr/asharakeh__bayes-od-rc:demo          # smoke test, ~1 min
mkdir -p <work>/data <work>/outputs
docker run --rm --gpus all -v <work>/data:/data -v <work>/outputs:/opt/bayes-od-rc/data \
    osrr/asharakeh__bayes-od-rc:demo docker/run_pipeline.sh          # ~15 min data, ~2.3 h train, ~35 min infer+eval
```

`N_TRAIN`, `N_VAL` (default 12000 / 1000) and `STEPS` (`prep train infer eval`) are environment
variables; the container runs as uid 1000, so `<work>` must be writable by that uid. Evaluation only:
`docker run ... -e UNC_METHOD=bayes_od_full osrr/asharakeh__bayes-od-rc:demo docker/evaluate.sh`.

## Limitations / notes

- Not the paper's data: BDD100K and KITTI need a login; COCO handler and Pascal VOC were not released.
  Our COCO subset uses only the 6 COCO classes that match BDD (no rider), resized to 640x480.
- Released checkpoints (BDD, COCO) are dead links, so the network was retrained on a reduced schedule
  (about 1/40 of a standard COCO RetinaNet schedule in images seen); training used batch 4 instead of 3.
  The last saved checkpoint is after 7 of 8 epochs (repo checkpointing quirk).
- The paper's main claim (BayesOD better than Sampling Free, Black Box, Anchor Redundancy, Joint
  Aleatoric-Epistemic; and the Table II ablations except diagonal covariance) cannot be tested: the
  release says "only bayes_od supported in release code".
- The repo's AP and MUE scripts average only over categories with nonzero AP / categories present; all 6
  categories had predictions here, so the means above are over the same 6 classes.
- Total GPU time about 2.7 h (training 2 h 19 min, two inference passes 2 x 2.6 min, short tests).
  Peak GPU memory ~11 GB, RAM < 8 GB.
