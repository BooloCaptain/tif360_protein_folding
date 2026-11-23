"""Total training objective:

L_total = lambda_geom * (NLL + lambda_mse * compass)
         + lambda_disto * distogram CE
         + lambda_3d    * sliding-window dRMSD

The NeRF reconstruction and 3D loss must be computed in fp32 (outside the
bf16 autocast region); `compute_losses` handles that split.
"""

from __future__ import annotations

import torch

from ..config import Config
from .distogram import distogram_cross_entropy
from .drmsd import sliding_window_drmsd
from .geometry import gaussian_nll_loss


def compute_losses(model, batch: dict, cfg: Config, device: torch.device) -> dict:
    """One forward + loss evaluation. Returns dict of scalar losses (with grad)."""
    loss_cfg = cfg.loss
    tokens = batch["tokens"].to(device, non_blocking=True)
    mask_1d = batch["mask_1d"].to(device, non_blocking=True)
    angles = torch.nan_to_num(batch["angles"].to(device, non_blocking=True), nan=0.0)
    distances = torch.nan_to_num(batch["distances"].to(device, non_blocking=True), nan=0.0)
    target_coords = torch.nan_to_num(batch["coords"].to(device, non_blocking=True), nan=0.0)

    # Honor the config flag (amp: false must actually disable AMP on GPU).
    use_amp = bool(cfg.training.amp) and device.type == "cuda"
    if "trunk_hidden" in batch:
        # Cached mode: the frozen trunk was precomputed on the FULL sequence;
        # only the LoRA tail + heads run here.
        trunk_hidden = batch["trunk_hidden"].to(device, non_blocking=True)
        tail_padding_mask = batch["tail_padding_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_1d, disto_logits = model.forward_from_trunk(trunk_hidden, tail_padding_mask)
    else:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_1d, disto_logits = model(tokens)

    # fp32 island: the Gaussian NLL (exp(-logvar), trig MSE on unit vectors),
    # the distogram CE (0.31 A bin boundaries), and the differentiable NeRF
    # must never run in bf16 -- none of them contain heavy matmuls, so bf16
    # would save nothing while risking rounding jitter. pred_1d already leaves
    # the head in fp32 (see heads.py); the explicit cast is a safety net.
    with torch.autocast(device_type=device.type, enabled=False):
        pred_1d = pred_1d.float()
        disto_logits = disto_logits.float()
        nll = gaussian_nll_loss(
            pred_1d, angles, distances, mask_1d,
            logvar_clamp=loss_cfg.logvar_clamp, lambda_mse=loss_cfg.lambda_mse,
        )
        disto = distogram_cross_entropy(
            disto_logits, target_coords[..., :3], mask_1d,
            num_bins=cfg.model.disto_bins,
            dist_min=cfg.model.disto_min, dist_max=cfg.model.disto_max,
            label_smoothing=loss_cfg.disto_label_smoothing,
            contact_threshold=loss_cfg.disto_contact_threshold,
            contact_weight=loss_cfg.disto_contact_weight,
            seq_weight_scale=loss_cfg.disto_seq_weight_scale,
            seq_weight_ref=loss_cfg.disto_seq_weight_ref,
        )
        pred_coords = model.predict_coords(pred_1d)
        loss_3d = sliding_window_drmsd(
            pred_coords, target_coords.float(), mask_1d, window=loss_cfg.window_3d
        )

    total = (loss_cfg.lambda_geom * nll
             + loss_cfg.lambda_disto * disto
             + loss_cfg.lambda_3d * loss_3d)

    return {
        "total": total,
        "nll": nll,
        "disto": disto,
        "3d_local": loss_3d,
        "pred_1d": pred_1d,
        "disto_logits": disto_logits,
        "pred_coords": pred_coords,
    }
