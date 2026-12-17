# BayesOD (ICRA 2020) - RetinaNet + Bayesian uncertainty estimation, TensorFlow 2.
#
# Base: TF 2.6 GPU image (CUDA 11.2, native sm_86 kernels, Python 3.6 as the repo expects).
#
# Build:
#   docker build -t osrr/asharakeh__bayes-od-rc:demo .
#
# Quick check (anchor generation + model build + one BayesOD forward pass on a
# random image, no dataset needed; GPU optional):
#   docker run --rm --gpus all osrr/asharakeh__bayes-od-rc:demo
#
# Full pipeline on public COCO images converted to BDD format (BDD100K/KITTI need a login):
#   mkdir -p <work>/data <work>/outputs
#   docker run --rm --gpus all -v <work>/data:/data -v <work>/outputs:/opt/bayes-od-rc/data \
#       osrr/asharakeh__bayes-od-rc:demo docker/run_pipeline.sh
#   (env: N_TRAIN, N_VAL, MAX_EPOCHS, CONFIG; see docker/run_pipeline.sh)
FROM tensorflow/tensorflow:2.6.0-gpu

# No apt-get: the CUDA apt key of this image has expired; everything comes from pip.
RUN python3 -m pip install --no-cache-dir \
        tensorflow-probability==0.14.1 dm-tree==0.1.6 \
        opencv-python-headless==4.5.5.64 \
        matplotlib==3.3.4 pillow==8.4.0 pypng==0.0.21 pyyaml==5.4.1 \
        scipy==1.5.4 cython==0.29.36 prettytable==2.5.0

RUN useradd -m -u 1000 bayes
COPY --chown=bayes:bayes . /opt/bayes-od-rc
WORKDIR /opt/bayes-od-rc
ENV PYTHONPATH=/opt/bayes-od-rc \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

USER bayes
# ImageNet ResNet-50 weights used by run_training.py (same URL and md5 as the repo).
RUN python3 -c "import tensorflow as tf; tf.keras.utils.get_file('resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5', 'https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5', cache_subdir='models', md5_hash='a268eb855778b3df3c7506639542a6af')"
CMD ["python3", "docker/smoke_test.py"]
