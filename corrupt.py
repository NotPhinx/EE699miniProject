"""
Three corruption types:
  unit_mixup         large, always upward   (deadlift entered in lb, not kg)
  random_noise       small small, up or down      (ordinary recording noise)
  random_noise       large large, up or down      (same average size as the mix-up)
"""
import numpy as np

LB_PER_KG = 2.20462


def _pick(n, rate, rng):
    #Choose exactly round(rate * n) rows to corrupt
    mask = np.zeros(n, dtype=bool)
    k = int(round(rate * n))
    if k:
        mask[rng.choice(n, size=k, replace=False)] = True
    return mask


def unit_mixup(y, rate, rng):
    #A fraction of deadlifts recorded in pounds instead of kg
    y = np.asarray(y, dtype=float).copy()
    mask = _pick(len(y), rate, rng)
    y[mask] *= LB_PER_KG
    return y, mask


def random_noise(y, rate, rng, sigma):
    #Zero-mean Gaussian noise (std = sigma kg) on a fraction of labels.

    y = np.asarray(y, dtype=float).copy()
    mask = _pick(len(y), rate, rng)
    y[mask] += rng.normal(0.0, sigma, size=mask.sum())
    return y, mask


def matched_sigma(y_train):
    """Sigma that makes Gaussian noise as large ON AVERAGE as the mix-up.

    Mix-up adds (2.20462 - 1) * y, so its average added error is 1.20462 * mean(y).
    For Gaussian noise, average |error| = sigma * sqrt(2 / pi).
    Setting the two equal gives the sigma below.
    """
    return (LB_PER_KG - 1) * float(np.mean(y_train)) / np.sqrt(2 / np.pi)


SMALL_SIGMA = 10.0  # kg: a plausible honest recording / rounding error


def corrupt(y, kind, rate, rng, y_train_for_sigma=None):
    """One entry point for the training script.

    kind: "none", "mixup", "noise_small", "noise_large"
    """
    if kind == "none" or rate == 0:
        y = np.asarray(y, dtype=float).copy()
        return y, np.zeros(len(y), dtype=bool)
    if kind == "mixup":
        return unit_mixup(y, rate, rng)
    if kind == "noise_small":
        return random_noise(y, rate, rng, SMALL_SIGMA)
    if kind == "noise_large":
        ref = y if y_train_for_sigma is None else y_train_for_sigma
        return random_noise(y, rate, rng, matched_sigma(ref))
    raise ValueError(f"unknown corruption kind: {kind}")