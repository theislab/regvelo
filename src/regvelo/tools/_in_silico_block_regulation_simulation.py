import numpy as np
import torch
from anndata import AnnData

from .._model import REGVELOVI

def in_silico_block_regulation_simulation(
    model: str,
    adata: AnnData,
    regulator: str,
    target: str,
    n_samples: int = 30,
    effects: float = 0.0,
    reg_vae: REGVELOVI | None = None,
    
) -> AnnData:
    r"""Simulate in-silico blocking of a specific regulation between a regulator and a target gene.

    Parameters
    ----------
    model
        Path to the pretrained :class:`REGVELOVI` model.  Only used if ``reg_vae`` is ``None``.
    adata
        Annotated data matrix containing gene expression and cell-specific information.
    regulator
        Name of the regulator gene whose effect on the target gene will be blocked.
    target
        Name of the target gene affected by the regulator.
    n_samples
        Number of samples to generate during the simulation. Default is ``100``.
    effects
        Effect value to set for the (target, regulator) edge. Use ``0.0`` for a complete block.
    reg_vae
        Optional already loaded :class:`REGVELOVI` model (loaded with ``adata``). If given, it is
        used instead of loading ``model`` from disk, which saves the loading time when many
        regulations are scanned. Its GRN weight is changed only for the duration of the call and
        restored afterwards, so the same object can be passed for every pair.

    Returns
    -------
    AnnData
        Updated :class:`AnnData` object with perturbation results added as new outputs.
    """
    # Load model only if no preloaded model is supplied
    if reg_vae is None:
        reg_vae = REGVELOVI.load(model, adata)
    reg_vae_perturb = reg_vae

    # Positions of target (row) and regulator (column) in the GRN
    var_names = adata.var.index
    target_idx = np.flatnonzero(var_names == target)
    regulator_idx = np.flatnonzero(var_names == regulator) 
    
    if target_idx.size == 0 or regulator_idx.size == 0:
        raise ValueError(f"Regulator '{regulator}' or target '{target}' not found in adata.var.index.")

    # Change only the single (target, regulator) weight in place and restore it afterwards
    # (instead of cloning the full GRN matrix and replacing the weight tensor)
    fc1_weight = reg_vae_perturb.module.v_encoder.fc1.weight
    original_effect = fc1_weight.data[target_idx, regulator_idx].clone()
    fc1_weight.data[target_idx, regulator_idx] = effects
    try:
        adata_target_perturb = reg_vae_perturb.add_regvelo_outputs_to_adata(adata=adata, n_samples=n_samples)
    finally:
        fc1_weight.data[target_idx, regulator_idx] = original_effect

    return adata_target_perturb
