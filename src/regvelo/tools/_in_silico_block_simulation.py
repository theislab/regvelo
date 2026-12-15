import numpy as np
import torch
from anndata import AnnData
from typing import Union
from .._model import REGVELOVI

def in_silico_block_simulation(
        model: str,
        adata: AnnData,
        TF: Union[str, list[str]],
        effects: float = 0,
        cutoff: float = 1e-3,
        customized_GRN: torch.Tensor = None,
        batch_size: int = None,
        n_samples: int = 30,
        ) -> tuple[AnnData, REGVELOVI]:
    r"""Perform an in silico transcription factor (TF) regulon knock-out by modifying the gene regulatory network (GRN)
    in a trained RegVelo model.

    Parameters
    ----------
    model
        Path to the saved RegVelo model.
    adata
        Annotated data matrix.
    TF
        Transcription factor(s) to be knocked out (their regulons will be silenced).
    effect
        Coefficient used to replace weights in GRN
    cutoff
        Threshold to determine which links in the GRN are considered active and should be muted.
    customized_GRN
        A custom perturbed GRN weight matrix to directly replace the original GRN.
    batch_size
        the batch size used for velocity and latent time generation.
    n_samples
        Number of posterior samples to draw, passed to ``add_regvelo_outputs_to_adata``.

    Returns
    -------

    - Perturbed annotated data object with RegVelo outputs.
    - RegVelo model with modified GRN.
    """
    # Ensure TF is a list for consistent processing
    if isinstance(TF, str):
        TF = [TF]
        
    reg_vae_perturb = REGVELOVI.load(model,adata)

    perturb_GRN = reg_vae_perturb.module.v_encoder.fc1.weight.detach().clone()

    if customized_GRN is None:
        var_names = adata.var.index
        for tf in TF:
            # Integer column index of the current TF (no per-gene Python loop)
            tf_idx = np.flatnonzero(var_names == tf)
            # Replace all weights above the cutoff in this TF's column with the single effect value
            tf_cols = perturb_GRN[:, tf_idx]
            tf_cols[tf_cols.abs() > cutoff] = effects
            perturb_GRN[:, tf_idx] = tf_cols
        reg_vae_perturb.module.v_encoder.fc1.weight.data = perturb_GRN
    else:
        device = perturb_GRN.device
        customized_GRN =  customized_GRN.to(device)
        reg_vae_perturb.module.v_encoder.fc1.weight.data = customized_GRN
    
    adata_target_perturb = reg_vae_perturb.add_regvelo_outputs_to_adata(adata=adata, batch_size=batch_size, n_samples=n_samples)
    
    return adata_target_perturb, reg_vae_perturb
