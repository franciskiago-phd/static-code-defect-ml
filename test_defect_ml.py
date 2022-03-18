import numpy as np
from features import extract_module_vector
from classifier import StumpBoostClassifier, roc_auc_score_binary


def test_feature_vector_shapes():
    src = "def f(a, b):\n    if a > 0:\n        return a + b\n    return 0\n"
    vec = extract_module_vector(src)
    assert vec.shape == (8,)
    assert vec[1] == 1.0
    assert vec[3] == 1.0


def test_stump_boost_separates_synthetic_defect_profiles():
    rng = np.random.default_rng(12)
    clean = rng.normal(loc=[30, 3, 0, 2, 1, 5, 2, 0.7], scale=0.8, size=(30, 8))
    buggy = rng.normal(loc=[180, 12, 2, 25, 0, 45, 7, 2.5], scale=2.0, size=(30, 8))
    X = np.vstack([clean, buggy])
    y = np.array([0] * 30 + [1] * 30)

    clf = StumpBoostClassifier(n_estimators=20, lr=0.3).fit(X, y)
    probs = clf.predict_proba(X)
    auc = roc_auc_score_binary(y, probs)
    assert auc > 0.98
