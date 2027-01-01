import numpy as np
import pandas as pd
import pytest
from scipy.stats import ranksums, ttest_ind
from sklearn.metrics import roc_auc_score

from regvelo.metrics import abundance_test

COLUMNS = ["A", "B", "C", "D"]


def _probs(seed=0, n=300):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame(rng.dirichlet(np.ones(len(COLUMNS)), n), columns=COLUMNS)
    pert = pd.DataFrame(np.clip(raw.to_numpy() + rng.normal(0, 0.05, raw.shape), 0, 1), columns=COLUMNS)
    pert.index = [f"{i}_perturb" for i in pert.index]
    return raw, pert


@pytest.mark.parametrize("method", ["likelihood", "t-statistics"])
def test_matches_reference_implementation(method):
    raw, pert = _probs()
    result = abundance_test(raw, pert, method=method)
    for col in COLUMNS:
        r, p = raw[col].to_numpy(), pert[col].to_numpy()
        if method == "likelihood":
            expected = roc_auc_score([1] * len(r) + [0] * len(p), np.concatenate([r, p]))
        else:
            expected = ttest_ind(p, r)[0]
        assert result.loc[col, "coefficient"] == pytest.approx(expected, abs=1e-12)
        assert result.loc[col, "p-value"] == pytest.approx(ranksums(p, r, alternative="less")[1], abs=1e-12)


@pytest.mark.parametrize("method", ["likelihood", "t-statistics"])
def test_columns_are_matched_by_name(method):
    raw, pert = _probs()
    expected = abundance_test(raw, pert, method=method)
    reordered = abundance_test(raw, pert[COLUMNS[::-1]], method=method)
    pd.testing.assert_frame_equal(reordered, expected)


def test_extra_perturbed_columns_are_ignored():
    raw, pert = _probs()
    pert_extra = pert.assign(E=0.5)
    pd.testing.assert_frame_equal(abundance_test(raw, pert_extra), abundance_test(raw, pert))


def test_missing_perturbed_column_raises():
    raw, pert = _probs()
    with pytest.raises(ValueError, match="missing columns"):
        abundance_test(raw, pert.drop(columns="B"))
