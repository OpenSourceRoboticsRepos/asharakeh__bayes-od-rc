"""Dataset-free smoke test of the BayesOD pipeline.

Builds the RetinaNet model from the BDD covariance config (docker/configs copy), generates the
FPN anchors for a 480x640 image, runs one MC-dropout forward pass (untrained heads, random
image) and checks the per-anchor outputs (8 class logits, 4 box targets, 4x4 covariances that
are positive definite, non-zero MC-dropout spread).
"""
import os

import numpy as np
import tensorflow as tf
import yaml

import src.core as core
import src.core.constants as constants
from src.retina_net.anchor_generator.fpn_anchor_generator import FpnAnchorGenerator
from src.retina_net.models.retinanet_model import RetinaNetModel


def main():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print('[demo] GPUs visible: {}'.format(len(gpus)))

    cfg_path = os.environ.get(
        'CONFIG', os.path.join(core.top_dir(), 'docker', 'configs', 'retinanet_cocobdd_covar.yaml'))
    with open(cfg_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    # Same derived header entries as src/retina_net/config_utils.setup()
    ds_cfg = config['dataset_config']
    anchor_cfg = ds_cfg['anchor_generator']
    config['model_config']['header']['num_classes'] = len(
        ds_cfg[ds_cfg['dataset']]['training_data_config']['categories'])
    config['model_config']['header']['anchors_per_location'] = (
        len(anchor_cfg['scales']) * len(anchor_cfg['aspect_ratios']))
    tf.keras.backend.set_learning_phase(0)
    model = RetinaNetModel(config['model_config'])

    im_shape = tf.constant([480, 640, 3])
    gen = FpnAnchorGenerator(config['dataset_config']['anchor_generator'])
    anchors = tf.concat([gen.generate_anchors(im_shape, layer)
                         for layer in config['dataset_config']['anchor_generator']['layers']], axis=0)
    print('[demo] anchors: {}'.format(anchors.shape))

    rng = np.random.RandomState(0)
    image = tf.constant(rng.normal(0.0, 50.0, size=(1, 480, 640, 3)).astype(np.float32))
    # MC-dropout forward pass exactly as in inference_utils.bayes_od_inference
    # (BayesOD itself needs a trained network: with random weights the fused
    # covariances are singular, so it is exercised by docker/run_pipeline.sh).
    pred = model(image, train_val_test='testing')
    n_mc = config['model_config']['mc_dropout_samples']
    cls = pred[constants.ANCHORS_CLASS_PREDICTIONS_KEY]
    reg = pred[constants.ANCHORS_BOX_PREDICTIONS_KEY]
    cov = pred[constants.ANCHORS_COVAR_PREDICTIONS_KEY]
    print('[demo] MC-dropout outputs: cls {} reg {} covar {}'.format(cls.shape, reg.shape, cov.shape))
    # Covariance from the Cholesky-style parametrisation used at test time
    log_d = tf.linalg.diag_part(cov[0, :100])
    lower = tf.linalg.inv(tf.linalg.set_diag(cov[0, :100], tf.ones_like(log_d)))
    full = tf.matmul(tf.matmul(lower, tf.linalg.diag(tf.exp(log_d))), lower, transpose_b=True)
    eig = np.linalg.eigvalsh(full.numpy())
    mc_spread = float(tf.reduce_mean(tf.math.reduce_std(reg, axis=0)))
    print('[demo] full covariances of 100 anchors: min eigenvalue {:.3g}; MC-dropout box spread {:.3g}'.format(
        float(eig.min()), mc_spread))
    ok = (cls.shape == (n_mc, anchors.shape[0], 8) and reg.shape == (n_mc, anchors.shape[0], 4)
          and cov.shape == (n_mc, anchors.shape[0], 4, 4) and eig.min() > 0 and mc_spread > 0)
    print('[demo] RESULT: {}'.format('PASS' if ok else 'FAIL'))


if __name__ == '__main__':
    main()
