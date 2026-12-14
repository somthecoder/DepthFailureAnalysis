import numpy as np

from depthfail.darken import darken, linear_to_srgb, srgb_to_linear


def img(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (40, 50, 3), dtype=np.uint8)


def test_srgb_roundtrip():
    v = np.linspace(0, 1, 101)
    assert np.allclose(linear_to_srgb(srgb_to_linear(v)), v, atol=1e-9)


def test_deterministic_and_seed_dependent():
    a = img()
    assert np.array_equal(darken(a, 0.1, 7), darken(a, 0.1, 7))
    assert not np.array_equal(darken(a, 0.1, 7), darken(a, 0.1, 8))


def test_output_format_and_monotone_brightness():
    a = img()
    means = []
    for k in (1.0, 0.3, 0.1, 0.03):
        d = darken(a, k, 0)
        assert d.dtype == np.uint8 and d.shape == a.shape
        means.append(srgb_to_linear(d / 255.0).mean())
    assert all(m1 > m2 for m1, m2 in zip(means, means[1:]))
    # linear-light mean scales roughly with k (noise is zero-mean apart from clipping at 0)
    lin = srgb_to_linear(a / 255.0).mean()
    assert abs(means[2] / lin - 0.1) < 0.02


def test_k1_close_to_clean():
    a = img()
    d = darken(a, 1.0, 0)  # only shot/read noise, no darkening
    assert np.abs(d.astype(int) - a.astype(int)).mean() < 8


def test_gain_restores_brightness():
    a = img()
    d = darken(a, 0.1, 0, gain=True)
    assert abs(srgb_to_linear(d / 255.0).mean() - srgb_to_linear(a / 255.0).mean()) < 0.03
