"""Geometry-tagged, validity-aware encoding of sparse acoustic rays."""
from typing import Tuple

import torch
from torch import Tensor, nn


class RayEncoder(nn.Module):
    """Map per-ray observations to 128-wide features and a pooled condition."""

    def __init__(self):
        super().__init__()
        self.token_projection = nn.Linear(8, 128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=8, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=4, norm=nn.LayerNorm(128), enable_nested_tensor=False,
        )
        self.pool_projection = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128), nn.LayerNorm(128),
        )

    def forward(
        self, tof_s: Tensor, transmitter_xy: Tensor, receiver_xy: Tensor,
        valid: Tensor, *, radius_m: float = 0.5,
    ) -> Tuple[Tensor, Tensor]:
        """Encode ToFs in seconds, endpoints in metres, and a Boolean ray mask.

        Shapes are (batch, rays) and (batch, rays, 2) for timing and endpoints.
        A batch entry with no valid rays yields zero features and condition.
        """
        if tof_s.ndim != 2 or tof_s.shape[1] == 0:
            raise ValueError("tof_s must have shape (batch, rays) with at least one ray slot")
        if transmitter_xy.shape != (*tof_s.shape, 2) or receiver_xy.shape != transmitter_xy.shape:
            raise ValueError("endpoint tensors must have shape (batch, rays, 2)")
        if valid.shape != tof_s.shape or valid.dtype != torch.bool:
            raise ValueError("valid must be a Boolean tensor with the shape of tof_s")
        if radius_m <= 0:
            raise ValueError("radius_m must be positive")

        mask = valid.unsqueeze(-1)
        tx = transmitter_xy.masked_fill(~mask, 0)
        rx = receiver_xy.masked_fill(~mask, 0)
        delta = rx - tx
        length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        direction = delta / length.clamp_min(torch.finfo(length.dtype).tiny)
        time = tof_s.masked_fill(~valid, 0).unsqueeze(-1) / 1e-3
        tokens = torch.cat((time, tx, rx, direction, length / (2 * radius_m)), dim=-1)

        # A dummy unmasked slot keeps attention defined for an empty ray set.
        observed = valid.any(dim=1, keepdim=True)
        first_slot = torch.arange(valid.shape[1], device=valid.device) == 0
        attention_valid = valid | (~observed & first_slot)
        rays = self.transformer(
            self.token_projection(tokens), src_key_padding_mask=~attention_valid,
        ).masked_fill(~mask, 0)
        means = rays.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        condition = self.pool_projection(means).masked_fill(~observed, 0)
        return rays, condition
