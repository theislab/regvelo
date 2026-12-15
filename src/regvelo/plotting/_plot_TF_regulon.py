import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import scanpy as sc
import scvelo as scv
import mplscience
from anndata import AnnData
import regvelo as rgv

def plot_TF_regulon(
    adata: AnnData,
    rgv_model: str,
    cluster_key: str,
    TF: str,
    terminal_state_to_plot: str,
    GRN_to_use: str,
    coef_targets: dict[str, pd.DataFrame],
    coef_regulators: dict[str, pd.DataFrame],
    n_hits: int = 10,
    device: str = "cpu",
) -> None:
    """Plot a TF's regulon ranking, regulatory network, and cell-resolved weights.

    Loads ``rgv_model``, builds the inferred GRN and the mixed GRN
    (prior ``adata.uns['skeleton']`` x inferred), and for both edge directions
    (``targets`` of the TF and ``regulators`` of the TF) draws, for
    ``terminal_state_to_plot``:

    - a ranking plot of the top ``n_hits`` regulon edges (by coefficient score), and
    - the corresponding signed regulatory-network diagram, once using the mixed
      GRN and once using the inferred GRN to sign the edges.

    Finally, it draws per-cell GRN-weight UMAPs (via :func:`plot_grn_weight`) for
    the inferred-GRN top-hit targets and top-hit regulators.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData used to train ``rgv_model``. Must contain ``uns["skeleton"]``
        (the prior-GRN adjacency) and a UMAP embedding. Updated in place with the
        per-cell edge-weight columns added by :func:`plot_grn_weight`.
    rgv_model : str
        Path to a saved, trained RegVelo model directory (as produced by
        ``REGVELOVI.save``). Loaded via ``REGVELOVI.load(rgv_model, adata)``
        and used to infer the GRN.
    cluster_key : str
        ``adata.obs`` column passed to ``rgv.tl.inferred_grn`` (the GRN grouping).
    TF : str or list of str
        The transcription factor(s) of interest. Each must be a key of
        ``coef_targets`` and/or ``coef_regulators`` and a gene in ``adata.var_names``.
        If a list is given, every TF is plotted in turn.
    terminal_state_to_plot : str
        The single terminal state to rank edges for. Must match a column name in
        the coefficient tables in ``coef_targets``/``coef_regulators``.
    GRN_to_use : str
        Set which GRN connection to use in the visualization. Accepted options are 
        ``prior``, ``inferred``, ``both``.
    coef_targets, coef_regulators : dict of str to DataFrame
        Per-TF target and regulator coefficient tables, keyed by TF, as returned
        by :func:`regvelo.tl.compute_TF_regulon`.
    n_hits : int, optional
        Number of top edges to show per ranking plot / network. Default ``10``.
    device : str, optional
        Device used for GRN inference (e.g. ``"cuda:0"`` or ``"cpu"``). Default ``"cpu"``.

    Returns
    -------
    None
        Figures are drawn (ranking plots, network diagrams, and weight UMAPs); no
        value is returned.
    """

    def plot_regulon(TF, terminal_state_to_plot, GRN_to_use, GRN, target_type, n_hits):
        """Plot the top ``n_hits`` regulon edges for one terminal state.

        Parameters
        ----------
        TF : str
            Transcription factor whose regulon is plotted.
        terminal_state_to_plot : str
            Terminal-state column to rank edges by (descending score).
        GRN_to_use : str
            GRN connection to use in the visualization. Accepted options are 
            ``prior``, ``inferred``, ``both``.
        GRN : pandas.DataFrame
            Gene-by-gene GRN (prior, inferred, or mixed) used to sign the edges in
            the network diagram.
        target_type : {"targets", "regulators"}
            Whether to use the targets-of-TF or regulators-of-TF coefficient
            table and which GRN orientation to use.
        n_hits : int
            Number of top edges to keep.

        Returns
        -------
        pandas.Series
            The top-hit gene names (targets if ``target_type == "targets"``,
            else regulators).
        """
        coef_table = coef_targets if target_type == "targets" else coef_regulators
        if TF not in coef_table:
            print(f"No {target_type} coefficients found for {TF} (nothing passed the threshold) - skipping.")
            return None
        coef = coef_table[TF]
        state_coef = coef.sort_values(by=terminal_state_to_plot, ascending=False)[:n_hits][terminal_state_to_plot]

        df = pd.DataFrame({"Gene": state_coef.index.tolist(), "Score": np.array(state_coef)})

        df[["source", "target"]] = df["Gene"].str.extract(r"\\text\{(\w+)\}.*?\\text\{(\w+)\}")

        df = df.sort_values(by="Score", ascending=False)

        with mplscience.style_context():
            sns.set_style(style="white")
            fig, ax = plt.subplots(figsize=(4, 6))
            sns.scatterplot(data=df, x="Score", y="Gene", palette="purple", s=200, legend=False)

            for _, row in df.iterrows():
                plt.hlines(
                    row["Gene"], xmin=0.5, xmax=row["Score"],
                    colors="grey", linestyles="-", alpha=0.5,
                )

            plt.xlabel("Depletion likelihood")
            plt.ylabel("")
            plt.title(f"{terminal_state_to_plot} {GRN_to_use}")

            plt.gca().spines["top"].set_visible(False)
            plt.gca().spines["right"].set_visible(False)
            plt.gca().spines["left"].set_color("black")
            plt.gca().spines["bottom"].set_color("black")

        motif = []
        if target_type == "targets":
            top_hits = df["target"]
            for factor in top_hits[0:n_hits]:
                motif.append([TF, factor, GRN.loc[factor, TF]])
        if target_type == "regulators":
            top_hits = df["source"]
            for factor in top_hits[0:n_hits]:
                motif.append([factor, TF, GRN.loc[TF, factor]])

        motif = pd.DataFrame(motif)
        motif = motif[motif.iloc[:, 2] != 0]
        motif.columns = ["from", "to", "weight"]
        motif["weight"] = np.sign(motif["weight"])

        with mplscience.style_context():
            rgv.pl.regulatory_network(motif=motif)

        return top_hits

    if isinstance(TF, str):
        TF = [TF]

    valid = {"prior", "inferred", "both"}
    if GRN_to_use not in valid:
        raise ValueError(f"GRN_to_use must be one of {sorted(valid)}, got {GRN_to_use!r}")

    vae = rgv.REGVELOVI.load(rgv_model, adata)

    GRN_prior = adata.uns["skeleton"].copy()
    GRN_infer = rgv.tl.inferred_grn(vae, adata, label=cluster_key, group="all", data_frame=True, device=device)
    GRN_mixed = GRN_prior * GRN_infer

    plans = []
    if GRN_to_use in ("prior", "both"):
        plans.append(("prior", GRN_mixed))    
    if GRN_to_use in ("inferred", "both"):
        plans.append(("inferred", GRN_infer))

    for tf in TF:
        for label, grn in plans:
            top_targets = plot_regulon(tf, terminal_state_to_plot, label, grn, "targets", n_hits)
            top_regulators = plot_regulon(tf, terminal_state_to_plot, label, grn, "regulators", n_hits)
            if top_targets is not None:
                rgv.pl.plot_grn_weight(adata, vae, tf, top_targets, device=device)
            if top_regulators is not None:
                rgv.pl.plot_grn_weight(adata, vae, tf, top_regulators, device=device)
