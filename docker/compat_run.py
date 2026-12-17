"""Run one of the repository scripts with a TF 2.0 behaviour restored.

The repo was written for TF 2.0, where tf.keras.losses.Huber(reduction=NONE) returned
the element-wise loss (shape [batch, anchors, 4]); since TF 2.2 it averages over the
last axis, which breaks the 'regression_var' / 'regression_covar' losses of
src/retina_net/models/retinanet_model.py. This wrapper swaps in an element-wise Huber
loss and then runs the given script unchanged.

Usage: python3 docker/compat_run.py <script.py> [script args...]
"""
import runpy
import sys

import tensorflow as tf


class ElementwiseHuber(object):
    """Element-wise Huber loss, as tf.keras.losses.Huber returned it in TF 2.0."""

    def __init__(self, delta=1.0, reduction=None, name='huber_loss'):
        self.delta = delta
        self.reduction = reduction
        self.name = name

    def __call__(self, y_true, y_pred):
        abs_error = tf.abs(tf.cast(y_pred, tf.float32) - tf.cast(y_true, tf.float32))
        quadratic = tf.minimum(abs_error, self.delta)
        linear = abs_error - quadratic
        return 0.5 * quadratic * quadratic + self.delta * linear


def main():
    tf.keras.losses.Huber = ElementwiseHuber
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
