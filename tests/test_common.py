import numpy as np

from depthfail.data.common import Sample, load_sample, resize_sample, save_sample


def make(H=60, W=80):
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 5, (H, W)).astype(np.float32)
    valid = np.ones((H, W), bool)
    valid[:2] = False
    depth[~valid] = 0
    m = np.zeros((H, W), bool)
    m[10:30, 10:40] = True
    return Sample(rgb=rng.integers(0, 256, (H, W, 3), dtype=np.uint8), depth=depth, valid=valid, hard_mask=m.copy(),
                  mask_mirror=m, mask_glass=np.zeros_like(m), category="mirror", source_id="x/1",
                  depth_virtual=np.where(m, depth * 1.5, 0).astype(np.float32), fx=50.0, fy=50.0, cx=(W - 1) / 2, cy=(H - 1) / 2)


def test_roundtrip(tmp_path):
    s = make()
    save_sample(tmp_path / "a.npz", s)
    t = load_sample(tmp_path / "a.npz")
    for k in ("rgb", "depth", "valid", "hard_mask", "mask_mirror", "mask_glass", "depth_virtual"):
        assert np.array_equal(getattr(s, k), getattr(t, k)), k
    assert (t.category, t.source_id, t.fx, t.cy) == ("mirror", "x/1", 50.0, 29.5)


def test_resize_nearest_and_intrinsics():
    s = make(H=600, W=800)
    r = resize_sample(s, 400)
    assert r.depth.shape == (300, 400) and r.rgb.shape == (300, 400, 3)
    assert set(np.unique(r.depth[r.valid])) <= set(np.unique(s.depth))  # nearest: no new depth values
    assert np.isclose(r.fx, 25.0) and np.isclose(r.cx, 199.5) and np.isclose(r.cy, 149.5)  # centre stays centre
    r.validate()


def test_no_resize_when_small():
    s = make()
    assert resize_sample(s, 1024) is s
