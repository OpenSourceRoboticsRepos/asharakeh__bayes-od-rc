"""Run a PDQ evaluation script with a vectorised bivariate normal CDF.

src/retina_net/offline_eval/pdq_data_holders.py builds every probabilistic-box heatmap
with scipy.stats.multivariate_normal(...).cdf over all pixels of a region of interest.
scipy evaluates that CDF point by point by numerical integration, which takes hours
for 1000 images. This wrapper replaces `multivariate_normal` in that module by an
object with the same cdf() interface, computed with Genz's vectorised algorithm for
the bivariate normal (Genz 2004, "Numerical computation of rectangular bivariate and
trivariate normal and t probabilities"; abs. error < 1e-7 versus scipy), then runs the
given script unchanged.

Usage: python3 docker/fast_pdq.py <compute_pdq.py> [args...]
"""
import runpy
import sys

import numpy as np
from scipy.special import ndtr

import src.retina_net.offline_eval.pdq_data_holders as pdq_data_holders

_GL = {
    3: ([0.1713244923791705, 0.3607615730481384, 0.4679139345726904],
        [0.9324695142031522, 0.6612093864662647, 0.2386191860831970]),
    6: ([0.04717533638651177, 0.1069393259953183, 0.1600783285433464,
         0.2031674267230659, 0.2334925365383547, 0.2491470458134029],
        [0.9815606342467191, 0.9041172563704750, 0.7699026741943050,
         0.5873179542866171, 0.3678314989981802, 0.1252334085114692]),
    10: ([0.01761400713915212, 0.04060142980038694, 0.06267204833410906,
          0.08327674157670475, 0.1019301198172404, 0.1181945319615184,
          0.1316886384491766, 0.1420961093183821, 0.1491729864726037,
          0.1527533871307259],
         [0.9931285991850949, 0.9639719272779138, 0.9122344282513259,
          0.8391169718222188, 0.7463319064601508, 0.6360536807265150,
          0.5108670019508271, 0.3737060887154196, 0.2277858511416451,
          0.07652652113349733]),
}


def bvnu(h, k, r):
    """P(X > h, Y > k) for a standard bivariate normal with correlation r (h, k arrays)."""
    lg = 3 if abs(r) < 0.3 else (6 if abs(r) < 0.75 else 10)
    w, x = (np.asarray(v) for v in _GL[lg])
    w = np.concatenate([w, w])
    x = np.concatenate([1.0 - x, 1.0 + x])
    h = np.asarray(h, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    hk = h * k
    if abs(r) < 0.925:
        hs = (h * h + k * k) / 2.0
        asr = np.arcsin(r) / 2.0
        sn = np.sin(asr * x)
        bvn = np.exp((sn * hk[..., None] - hs[..., None]) / (1.0 - sn ** 2)) @ w
        bvn = bvn * asr / (2.0 * np.pi) + ndtr(-h) * ndtr(-k)
    else:
        if r < 0:
            k = -k
            hk = -hk
        bvn = np.zeros_like(h)
        if abs(r) < 1:
            a_s = 1.0 - r * r
            a = np.sqrt(a_s)
            bs = (h - k) ** 2
            asr = -(bs / a_s + hk) / 2.0
            c = (4.0 - hk) / 8.0
            d = (12.0 - hk) / 80.0
            bvn = np.where(asr > -100,
                           a * np.exp(asr) * (1 - c * (bs - a_s) * (1 - d * bs) / 3 + c * d * a_s * a_s),
                           0.0)
            b = np.sqrt(bs)
            sp = np.sqrt(2 * np.pi) * ndtr(-b / a)
            bvn = np.where(hk > -100,
                           bvn - np.exp(-hk / 2) * sp * b * (1 - c * bs * (1 - d * bs) / 3),
                           bvn)
            a = a / 2.0
            xs = (a * x) ** 2                                    # (2*lg,)
            asr = -(bs[..., None] / xs + hk[..., None]) / 2.0    # (..., 2*lg)
            sp = 1 + c[..., None] * xs * (1 + 5 * d[..., None] * xs)
            rs = np.sqrt(1 - xs)
            ep = np.exp(-(hk[..., None] / 2) * xs / (1 + rs) ** 2) / rs
            terms = np.where(asr > -100, np.exp(np.maximum(asr, -100)) * (sp - ep), 0.0)
            bvn = (a * (terms @ w) - bvn) / (2 * np.pi)
        if r > 0:
            bvn = bvn + ndtr(-np.maximum(h, k))
        else:
            lower = np.where(h < 0, ndtr(k) - ndtr(h), ndtr(-h) - ndtr(-k))
            bvn = np.where(h >= k, -bvn, lower - bvn)
    return np.clip(bvn, 0.0, 1.0)


class FastBivariateNormal(object):
    """Drop-in for scipy.stats.multivariate_normal(mean, cov, allow_singular) in 2-D (cdf only)."""

    def __init__(self, mean, cov, allow_singular=True):
        self.mean = np.asarray(mean, dtype=np.float64).reshape(2)
        cov = np.asarray(cov, dtype=np.float64)
        self.sx = np.sqrt(max(cov[0, 0], 1e-12))
        self.sy = np.sqrt(max(cov[1, 1], 1e-12))
        self.r = float(np.clip(cov[0, 1] / (self.sx * self.sy), -1.0, 1.0))

    def cdf(self, x):
        x = np.asarray(x, dtype=np.float64)
        h = (x[..., 0] - self.mean[0]) / self.sx
        k = (x[..., 1] - self.mean[1]) / self.sy
        out = np.squeeze(bvnu(-h, -k, self.r))
        return out[()] if out.ndim == 0 else out


def main():
    pdq_data_holders.multivariate_normal = FastBivariateNormal
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
