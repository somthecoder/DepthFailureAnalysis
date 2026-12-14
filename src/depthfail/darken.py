"""Synthetic low light: a SIMPLIFIED sensor model (shot noise + read noise in linear light), as specified in CLAUDE.md.

darken(rgb_uint8, k, seed, full_well=1000, read_noise=2.0, gain=False):
  x = srgb_to_linear(rgb / 255)
  e = k * x * full_well                       # expected photo-electrons
  e = poisson(e) + normal(0, read_noise)      # shot noise + read noise
  y = clip(e / full_well, 0, 1)
  if gain: y = clip(y / k, 0, 1)              # optional "high ISO" variant
  return round(linear_to_srgb(y) * 255) as uint8

Not modelled: demosaicing, per-channel gains, tone curves, denoising, quantization before the ISP.
"""
import numpy as np


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def darken(rgb, k, seed, full_well=1000, read_noise=2.0, gain=False):
    assert rgb.dtype == np.uint8 and rgb.ndim == 3, (rgb.dtype, rgb.shape)
    rng = np.random.default_rng(seed)
    x = srgb_to_linear(rgb / 255.0)
    e = k * x * full_well
    e = rng.poisson(e).astype(np.float64) + rng.normal(0.0, read_noise, size=e.shape)
    y = np.clip(e / full_well, 0, 1)
    if gain:
        y = np.clip(y / k, 0, 1)
    return np.round(linear_to_srgb(y) * 255).astype(np.uint8)
