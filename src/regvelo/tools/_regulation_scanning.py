import numpy as np
import pandas as pd
import cellrank as cr
from anndata import AnnData
from scvelo import logging as logg
from typing import Literal, Any

from .._model import REGVELOVI
from ..metrics import abundance_test
from ._in_silico_block_regulation_simulation import in_silico_block_regulation_simulation

def _compute_baseline(
    model: str,
    adata: AnnData,
    n_states: int,
    cluster_label: str,
    terminal_states: list[str] | None,
    n_samples: int,
    n_cells: int,
    solver: str,
):
    """Compute everything that does not depend on the perturbed TF -> target pair (done once).

    Returns
    -------
    adata, fate_prob_original, terminal_states, ct_indices
    """
    # Load model and add outputs
    reg_vae = REGVELOVI.load(model, adata)
    adata = reg_vae.add_regvelo_outputs_to_adata(adata=adata, n_samples=n_samples)

    # Build kernel
    vk = cr.kernels.VelocityKernel(adata).compute_transition_matrix()
    ck = cr.kernels.ConnectivityKernel(adata).compute_transition_matrix()
    g = cr.estimators.GPCCA(0.8 * vk + 0.2 * ck)

    # Evaluate the fate prob on original space
    g.compute_macrostates(n_states=n_states, n_cells=n_cells, cluster_key=cluster_label)

    # Predict cell fate probabilities
    if terminal_states is None:
        g.predict_terminal_states()
        terminal_states = g.terminal_states.cat.categories.tolist()
    g.set_terminal_states(terminal_states)
    g.compute_fate_probabilities(solver=solver)
    fate_prob = pd.DataFrame(
        g.fate_probabilities,
        index=adata.obs.index.tolist(),
        columns=g.fate_probabilities.names.tolist(),
    )
    # Column order fixed to terminal_states so it aligns with the perturbed fate probabilities
    fate_prob_original = fate_prob.reindex(columns=terminal_states)

    # Cells of each terminal state (loop invariant, computed once)
    term_states_fwd = adata.obs["term_states_fwd"]
    ct_indices = {ct: term_states_fwd.index[term_states_fwd == ct].tolist() for ct in terminal_states}

    return adata, fate_prob_original, terminal_states, ct_indices


def regulation_scanning_pairs(
    model: str,
    adata: AnnData,
    n_states: int,
    cluster_label: str,
    terminal_states: list[str] | None,
    pairs: list[tuple[str, str]],
    effect: float = 1e-3,
    method: Literal["likelihood", "t-statistics"] = "likelihood",
    n_cells: int = 30,
    solver: str = "direct",
    **kwargs: Any,
) -> dict[str, list[str] | list[pd.Series]]:
    r"""Scan an explicit list of (regulator, target) pairs.

    The baseline (model loading, RegVelo outputs, kernels, macrostates, fate probabilities)
    is computed once and shared by all pairs.

    Parameters
    ----------
    model
        Path to the pretrained :class:`REGVELOVI` model.
    adata
        Annotated data matrix.
    n_states
        Number of macrostates to compute.
    cluster_label
        Key in ``adata.obs`` used for grouping cells into clusters.
    terminal_states
        List of terminal state labels. If ``None``, will be inferred by GPCCA.
    pairs
        List of ``(regulator, target)`` tuples whose regulation is blocked one at a time.
    effect
        Value to assign when blocking a regulation (default: ``1e-3``).
    method
        Method to use in :func:`abundance_test` (``"likelihood"`` or ``"t-statistics"``).
    n_cells
        Number of cells per macrostate, passed to ``GPCCA.compute_macrostates``.
    solver
        Linear solver passed to ``GPCCA.compute_fate_probabilities`` for both the original-space
        and the perturbed fate probabilities.
    **kwargs
        ``n_samples`` (default 30) is read from here.

    Returns
    -------
    Dictionary with keys (one entry per pair, in the order of ``pairs``):

    - ``"links"``: formatted regulator -> target strings.
    - ``"coefficient"``: perturbation coefficients.
    - ``"pvalue"``: FDR-adjusted p-values.
    """
    n_samples = kwargs.get("n_samples", 30)

    adata, fate_prob_original, terminal_states, ct_indices = _compute_baseline(
        model, adata, n_states, cluster_label, terminal_states, n_samples, n_cells, solver
    )
    obs_names = adata.obs.index

    # Load the model used for the perturbations once (not once per pair)
    reg_vae_perturb = REGVELOVI.load(model, adata)

    # Containers
    coef, pvalue, links = [], [], []

    # Loop over TF-target pairs
    for regulator, gene in pairs:
        adata_target = in_silico_block_regulation_simulation(
            model, adata, regulator, gene, n_samples=n_samples, effects=effect, reg_vae=reg_vae_perturb
        )

        # Perturb the regulations
        vk = cr.kernels.VelocityKernel(adata_target).compute_transition_matrix()
        ck = cr.kernels.ConnectivityKernel(adata_target).compute_transition_matrix()
        g2 = cr.estimators.GPCCA(0.8 * vk + 0.2 * ck)

        # Recompute fate probabilities (same solver as baseline)
        g2.set_terminal_states(ct_indices)
        g2.compute_fate_probabilities(solver=solver)
        fb = pd.DataFrame(
            g2.fate_probabilities,
            index=obs_names,
            columns=g2.fate_probabilities.names.tolist(),
        )

        # Align to original terminal states (vectorised)
        fate_prob2 = fb.reindex(columns=terminal_states).fillna(0.0)

        # Mask terminal states that vanished after the perturbation; builds a new frame,
        # so fate_prob_original is never mutated and no reset/copy is needed
        arr = (fate_prob2.sum(0).to_numpy() != 0).astype(float)
        fate_prob = fate_prob_original * arr

        # Abundance test
        fate_prob2.index = fate_prob2.index + "_perturb"
        test_result = abundance_test(fate_prob, fate_prob2, method)
        coef.append(test_result.loc[:, "coefficient"])
        pvalue.append(test_result.loc[:, "FDR adjusted p-value"])

        logg.info("Finished " + fr"{regulator} -> {gene}")
        links.append(fr"$\text{{{regulator}}} \to \text{{{gene}}}$")

    return {"links": links, "coefficient": coef, "pvalue": pvalue}

def regulation_scanning(
    model: str,
    adata: AnnData,
    n_states: int,
    cluster_label: str,
    terminal_states: list[str] | None,
    TF: list[str],
    target: list[str],
    effect: float = 1e-3,
    method: Literal["likelihood", "t-statistics"] = "likelihood",
    n_cells: int = 30,
    solver: str = "direct",
    **kwargs: Any,
) -> dict[str, list[str] | list[pd.Series]]:
    r"""Perform transcription factor (TF) scanning and perturbation analysis on a gene regulatory network.

    Parameters
    ----------
    model
        Path to the pretrained :class:`REGVELOVI` model.
    adata
        Annotated data matrix.
    n_states
        Number of macrostates to compute.
    cluster_label
        Key in ``adata.obs`` used for grouping cells into clusters.
    terminal_states
        List of terminal state labels. If ``None``, will be inferred by GPCCA.
    TF
        List of transcription factor genes to perturb.
    target
        List of target genes to perturb downstream of each TF.
    effect
        Value to assign when blocking a regulation (default: ``1e-3``).
    method
        Method to use in :func:`abundance_test` (``"likelihood"`` or ``"t-statistics"``).
    n_cells
        Number of cells per macrostate, passed to ``GPCCA.compute_macrostates``.
    solver
        Linear solver passed to ``GPCCA.compute_fate_probabilities`` for the original-space fate
        probabilities.
    **kwargs
        Additional keyboard parameters passed on to :func:`in_silico_block_regulation_simulation`.

    Returns
    -------
    Dictionary with keys:

    - ``"links"``: formatted regulator -> target strings.
    - ``"coefficient"``: perturbation coefficients.
    - ``"pvalue"``: FDR-adjusted p-values.
    """

    pairs = [(regulator, gene) for regulator in TF for gene in target]
    return regulation_scanning_pairs(
        model=model,
        adata=adata,
        n_states=n_states,
        cluster_label=cluster_label,
        terminal_states=terminal_states,
        pairs=pairs,
        effect=effect,
        method=method,
        n_cells=n_cells,
        solver=solver,
        **kwargs,
    )
