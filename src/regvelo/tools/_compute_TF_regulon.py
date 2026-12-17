import sys
import warnings

import numpy as np
import pandas as pd

import regvelo as rgv

def _select_edges(weights, threshold, max_edges=None):
    """Names of the edges with ``|weight| > threshold``; optionally only the ``max_edges`` strongest."""
    selected = weights[weights.abs() > threshold]
    if max_edges is not None and len(selected) > max_edges:
        order = np.argsort(-selected.abs().to_numpy(), kind="stable")[:max_edges]
        selected = selected.iloc[order]
    return np.array(selected.index.tolist())

def compute_TF_regulon(
    adata,
    rgv_model,
    cluster_key,
    TF,
    TERMINAL_STATES,
    threshold=0.4,
    n_states=7,
    n_samples=30,
    n_cells=30,
    solver="direct",
    max_edges=None,
):
    """Scan each candidate TF's regulon (targets and regulators) and save scores.

    For every TF in ``TF``, extracts the inferred GRN weights from the trained
    model, identifies that TF's targets and regulators above ``threshold`` (by
    absolute weight), and runs ``rgv.tl.regulation_scanning_pairs`` once over the
    de-duplicated union of all edges, returning the per-edge coefficient tables keyed by TF.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData used to train ``rgv_model``. Must contain ``uns["skeleton"]``
        (the prior-GRN adjacency) whose row/column labels name targets/regulators.
    rgv_model : str
        Path to a saved, trained RegVelo model directory (as produced by
        ``REGVELOVI.save``). Loaded via ``REGVELOVI.load(rgv_model, adata)`` to
        access the inferred GRN, and passed as-is to ``rgv.tl.regulation_scanning_pairs``.
    cluster_key : str
        ``adata.obs`` column used as the cluster label during scanning
    TF : str or list of str
        Candidate transcription factor(s) to scan.
    TERMINAL_STATES : list of str
        Terminal-state labels passed to ``rgv.tl.regulation_scanning_pairs``.
    threshold : float, optional
        Absolute GRN-weight cutoff for retaining an edge as a target/regulator.
        Default ``0.4``.
    n_states : int, optional
        Number of macrostates used by the scan. Default ``7``.
    n_samples : int, optional
        Number of samples drawn per scan. Default ``50``.
    n_cells : int, optional
        Number of cells per macrostate. Default ``30``.
    solver : str, optional
        Linear solver passed to the scan. Default ``"direct"``.
    max_edges : int, optional
        If set, keep only the ``max_edges`` strongest (by absolute weight) targets and, separately,
        regulators per TF. Default ``None`` (keep all edges above ``threshold``).

    Returns
    ----------
    coef_targets, coef_regulators: dict of str to DataFrame
        Per-TF target and regulator coefficient tables, keyed by TF, to be
        passed as the ``coef_targets`` / ``coef_regulators`` arguments of
        :func:`regvelo.pl.plot_TF_regulon`.

    """
    if isinstance(TF, str):
        TF = [TF]

    vae = rgv.REGVELOVI.load(rgv_model, adata)

    GRN = pd.DataFrame(
        vae.module.v_encoder.fc1.weight.detach().cpu().numpy(),
        index=adata.uns["skeleton"].index.tolist(),
        columns=adata.uns["skeleton"].columns.tolist(),
    )

    TF_candidate = TF
    coef_targets = {}
    coef_regulators = {}

    # Collect the edges of all TFs; ``pairs`` maps (regulator, target) -> position and de-duplicates
    edge_lists = {}
    pairs = {}
    
    for TF in TF_candidate:
        print(f'Candidate factor: {TF}')
        TF_targets_weights = GRN.loc[:, TF]
        TF_regulators_weights = GRN.loc[TF, :]

        targets = _select_edges(TF_targets_weights, threshold, max_edges)
        if targets.size == 0:
            print("No targets found - recommended to try lower threshold")
        else:
            print(f'Found {len(targets)} targets')

        regulators = _select_edges(TF_regulators_weights, threshold, max_edges)
        if regulators.size == 0:
            print("No regulators found - recommended to try lower threshold")
        else:
            print(f'Found {len(regulators)} regulators')

        edge_lists[TF] = (targets, regulators)
        for t in targets:
            pairs.setdefault((TF, t), len(pairs))
        for r in regulators:
            pairs.setdefault((r, TF), len(pairs))

    if len(pairs) == 0:
        return coef_targets, coef_regulators

    pair_list = list(pairs)
    print(f'Scanning {len(pair_list)} unique regulator -> target edges')

    with warnings.catch_warnings():
        if not sys.warnoptions:
            warnings.simplefilter("ignore")

        perturb_screening = rgv.tl.regulation_scanning_pairs(model=rgv_model,
                                                             adata=adata,
                                                             n_states=n_states,
                                                             cluster_label=cluster_key,
                                                             terminal_states=TERMINAL_STATES,
                                                             pairs=pair_list,
                                                             effect=0,
                                                             n_samples=n_samples,
                                                             n_cells=n_cells,
                                                             solver=solver)

    coef_all = pd.DataFrame(np.array(perturb_screening["coefficient"]))
    coef_all.index = perturb_screening["links"]
    coef_all.columns = list(perturb_screening["coefficient"][0].keys())

    # Split the shared results back into the per-TF tables
    for TF in TF_candidate:
        targets, regulators = edge_lists[TF]
        if targets.size > 0:
            coef_targets[TF] = coef_all.iloc[[pairs[(TF, t)] for t in targets]]
        if regulators.size > 0:
            coef_regulators[TF] = coef_all.iloc[[pairs[(r, TF)] for r in regulators]]

    return coef_targets, coef_regulators
