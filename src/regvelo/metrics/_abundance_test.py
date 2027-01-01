import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, ttest_ind
from typing import Literal

from ._utils import p_adjust_bh


def abundance_test(
    prob_raw : pd.DataFrame, 
    prob_pert : pd.DataFrame, 
    method : Literal["likelihood", "t-statistics"] = "likelihood"
    ) -> pd.DataFrame:
    r"""Perform an abundance test comparing cell fate probabilities between 
    raw and perturbed datasets.

    Parameters
    ----------
    prob_raw
        DataFrame containing fate probabilities from the original (unperturbed) data.
    prob_pert
        DataFrame containing fate probabilities from the perturbed data.
    method
        Scoring method to use: 

        - "t-statistics" (uses t-statistics),
        - "likelihood" (uses ROC AUC).

    Returns
    -------
    DataFrame containing: 

    - "coefficient" (test statistic or ROC AUC score), 
    - "p-value" (unadjusted p-value),
    - "FDR adjusted p-value" (Benjamini-Hochberg corrected p-value).
    """
    if method not in ("t-statistics", "likelihood"):
        raise NotImplementedError("Supported methods are 't-statistics' and 'likelihood'.")

    # The computation below is positional, so match the perturbed columns to the raw ones by name
    # (as pd.concat did before). Columns only in prob_pert are ignored.
    missing = [c for c in prob_raw.columns if c not in prob_pert.columns]
    if missing:
        raise ValueError(f"prob_pert is missing columns present in prob_raw: {missing}.")
    prob_pert = prob_pert.loc[:, prob_raw.columns]

    # All columns (terminal states) are processed at once instead of in a Python loop.
    raw = np.asarray(prob_raw, dtype=float)
    pert = np.asarray(prob_pert, dtype=float)
    n_raw, n_pert = raw.shape[0], pert.shape[0]
    X = np.vstack([raw, pert])

    # Columns whose total is zero are not testable (same rule as before).
    empty = X.sum(axis=0) == 0

    # One ranking per column; reused for the Wilcoxon rank-sum p-value and the ROC AUC.
    ranks = rankdata(X, axis=0)

    # Wilcoxon rank-sum, alternative="less" (perturbed < raw); identical to scipy.stats.ranksums
    rank_sum_pert = ranks[n_raw:].sum(axis=0)
    expected = n_pert * (n_raw + n_pert + 1) / 2.0
    z = (rank_sum_pert - expected) / np.sqrt(n_raw * n_pert * (n_raw + n_pert + 1) / 12.0)
    pval = norm.cdf(z)

    if method == "t-statistics":
        with np.errstate(all="ignore"):
            score = ttest_ind(pert, raw, axis=0)[0]
    else:
        # ROC AUC (raw = positive class) via the Mann-Whitney U relation; equals roc_auc_score
        rank_sum_raw = ranks[:n_raw].sum(axis=0)
        score = (rank_sum_raw - n_raw * (n_raw + 1) / 2.0) / (n_raw * n_pert)

    score = np.where(empty, np.nan, score)
    pval = np.where(empty, np.nan, pval)

    table = pd.DataFrame(
        np.column_stack([score, pval]), index=prob_raw.columns, columns=["coefficient", "p-value"]
    )
    table["FDR adjusted p-value"] = p_adjust_bh(table["p-value"].tolist())
    return table
