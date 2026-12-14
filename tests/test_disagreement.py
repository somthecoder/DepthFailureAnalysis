import numpy as np
from sklearn.metrics import roc_auc_score

from depthfail.disagreement import auroc, ause, disagreement_map, roc_at, sparsification


def test_disagreement_zero_when_models_agree_up_to_affine():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.5, 5.0, (40, 50)).astype(np.float32)
    preds = {"depthpro": (ref, "metric_depth"),
             "dav2": (3.0 / ref + 0.2, "disparity"),       # exact affine disparity
             "marigold": (0.4 * ref - 0.1, "affine_depth")}  # exact affine depth
    D = disagreement_map(preds, "depthpro", 0.1, 20.0)
    assert np.allclose(D, 0, atol=1e-5)


def test_disagreement_high_where_one_model_deviates():
    rng = np.random.default_rng(1)
    ref = rng.uniform(1.0, 4.0, (40, 50))
    mg = ref.copy()
    mg[:5, :5] *= 3  # a small patch where marigold disagrees
    D = disagreement_map({"depthpro": (ref, "metric_depth"), "dav2": (1 / ref, "disparity"),
                          "marigold": (mg, "affine_depth")}, "depthpro", 0.1, 20.0)
    assert D[:5, :5].mean() > 5 * D[10:, 10:].mean()


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(2)
    score = rng.integers(0, 5, 500).astype(float)  # many ties
    label = rng.random(500) < 0.3 + 0.1 * score
    assert np.isclose(auroc(score, label), roc_auc_score(label, score))
    assert np.isnan(auroc(score, np.zeros(500, bool)))


def test_roc_endpoints_and_perfect_score():
    label = np.r_[np.ones(10, bool), np.zeros(30, bool)]
    score = np.r_[np.full(10, 2.0), np.full(30, 1.0)]
    tpr = roc_at(score, label, np.linspace(0, 1, 11))
    assert tpr[-1] == 1 and np.all(tpr[1:] == 1)


def test_sparsification_oracle_is_lower_bound_and_ause():
    rng = np.random.default_rng(3)
    err = rng.exponential(1, 1000)
    fr = np.arange(0, 0.91, 0.1)
    oracle = sparsification(err, None, fr)
    rand = sparsification(err, None, fr, rng=np.random.default_rng(0))
    perfect = sparsification(err, err * 2 + 1, fr)  # monotone in err -> same ordering as oracle
    assert np.isclose(oracle[0], err.mean()) and np.all(np.diff(oracle) <= 1e-12)
    assert np.allclose(perfect, oracle) and ause(perfect, oracle, fr) == 0
    assert ause(rand, oracle, fr) > 0
