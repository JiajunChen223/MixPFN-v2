"""E01: four support-median spectral interventions in one TabPFNv2 call.

Call ``make_e01_views`` before the ordinary layer-8/10 hooks.  Its query layout
is [original, window 0, window 1, window 2, window 3], each block containing
the same number of query rows.  The *only* supervised/returned predictions are
the first query block.  Never enable this path without actual-mother query
isolation and 5Q-versus-Q replay qualification for the active API/device.

The model input X is the already standardized input to TabPFN, not a PFN
feature-token permutation.  ``stage_mean``/``stage_scale`` are the exact,
source-verified stage scalers used to produce the corresponding raw side.
The views are constructed before each native member's own preprocessing.  In a
single forward, all five views necessarily use that member's same support,
feature preprocessing and target transform; no mutable cross-call cache exists.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

WIDTH = 192
DIM = 64
LAYOUT = "original_then_4_ordered_support_median_views_v1"


def _wave_masks(wave):
    w = torch.as_tensor(wave, dtype=torch.float64, device="cpu").detach().clone()
    if (w.ndim != 1 or w.numel() < 48 or not bool(torch.isfinite(w).all())
            or not bool(torch.all(w[1:] > w[:-1]))):
        raise ValueError("invalid wavelength axis")
    edges = torch.linspace(float(w[0]), float(w[-1]) + 1e-8, 17, dtype=torch.float64)
    parts = [(w >= edges[j]) & (w < edges[j + 1]) for j in range(16)]
    if any(int(part.sum()) < 3 for part in parts):
        raise ValueError("each of SA05's 16 windows must contain at least 3 bands")
    masks = torch.stack([torch.stack(parts[4*j:4*j + 4]).any(dim=0) for j in range(4)])
    if not bool(torch.all(masks.sum(0) == 1)):
        raise ValueError("spectral windows do not partition wavelength axis")
    positions = torch.tensor([(float(edges[4*j] + edges[4*j+4]) / 2 - float(w[0]))
                              / float(w[-1] - w[0]) for j in range(4)], dtype=torch.float32)
    return w, masks, positions


class E01(nn.Module):
    """Read h_original - h_intervention and modify original query target only."""

    def __init__(self, wave, n_outputs=1):
        super().__init__()
        if int(n_outputs) < 1:
            raise ValueError("at least one target is required")
        w, masks, positions = _wave_masks(wave)
        self.register_buffer("wave_nm", w, persistent=True)
        self.register_buffer("masks", masks, persistent=True)
        self.register_buffer("positions", positions, persistent=True)
        self.q = nn.Linear(WIDTH, DIM, bias=False)
        self.k = nn.Linear(WIDTH + 1, DIM, bias=False)
        self.v = nn.Linear(WIDTH + 1, DIM, bias=False)
        self.out = nn.Linear(DIM, WIDTH, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h, side):
        if not isinstance(h, torch.Tensor) or h.ndim != 4 or h.shape[0] != 1 or h.shape[-1] != WIDTH:
            raise ValueError("E01 requires hidden states [1, support+5Q, feature, 192]")
        if side.get("e01_layout") != LAYOUT:
            raise RuntimeError("E01 5Q layout is missing; use make_e01_views")
        n, q = int(side["n_support"]), int(side["e01_query_count"])
        if n < 2 or q < 1 or h.shape[1] != n + 5*q:
            raise ValueError("E01 hidden/support/5Q dimensions disagree")
        raw = side["ordered_raw"]
        if raw.ndim != 2 or tuple(raw.shape) != (n + 5*q, len(self.wave_nm)):
            raise ValueError("E01 ordered side and 5Q hidden states disagree")
        targets = h[0, :, -1, :]
        original = targets[n:n+q]
        views = targets[n+q:].reshape(4, q, WIDTH).transpose(0, 1)
        differences = original[:, None, :] - views
        coordinates = self.positions.to(device=h.device, dtype=h.dtype)[None, :, None].expand(q, -1, -1)
        features = torch.cat((differences, coordinates), dim=-1)
        scores = (self.q(original)[:, None, :] * self.k(features)).sum(-1) / math.sqrt(DIM)
        message = (scores.softmax(-1)[..., None] * self.v(features)).sum(1)
        delta = self.out(message)
        revised_targets = torch.cat((targets[:n], original + delta, targets[n+q:]), dim=0)
        return torch.cat((h[:, :, :-1, :], revised_targets[None, :, None, :]), dim=2)


def make_e01_views(module, support_x, query_x, support_raw, query_raw, *, stage_mean, stage_scale):
    """Return (expanded_query_X, side) for one support/current-target episode.

    Inputs are finite 2-D torch tensors on a common device. ``stage_mean`` and
    ``stage_scale`` are band-wise positive affine parameters: raw = X*scale+mean.
    The median is the conventional midpoint for even support counts.  No labels
    are accepted.  The returned side can be augmented with existing metadata.
    """
    if not isinstance(module, E01):
        raise TypeError("E01 module required")
    arrays = (support_x, query_x, support_raw, query_raw)
    if any(not isinstance(a, torch.Tensor) or a.ndim != 2 or not a.is_floating_point() for a in arrays):
        raise TypeError("X and ordered spectra must be floating 2-D torch tensors")
    device = support_x.device
    if any(a.device != device for a in arrays):
        raise ValueError("all input tensors must use the same device")
    n, bands = support_x.shape
    q = query_x.shape[0]
    if (n < 2 or q < 1 or bands != len(module.wave_nm) or query_x.shape[1] != bands
            or support_raw.shape != support_x.shape or query_raw.shape != query_x.shape):
        raise ValueError("input shape mismatch")
    if any(not bool(torch.isfinite(a).all()) for a in arrays):
        raise ValueError("non-finite input")
    mean = torch.as_tensor(stage_mean, dtype=torch.float64, device=device).reshape(-1)
    scale = torch.as_tensor(stage_scale, dtype=torch.float64, device=device).reshape(-1)
    if (mean.shape != (bands,) or scale.shape != (bands,) or not bool(torch.isfinite(mean).all())
            or not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all())):
        raise ValueError("finite positive band-wise stage scaler required")
    for x, raw in ((support_x, support_raw), (query_x, query_raw)):
        reconstructed = (x.to(torch.float64) * scale + mean).to(raw.dtype)
        # Permit a few storage-precision ULPs, not a fixed absolute tolerance
        # that could hide a meaningful error in a small-valued spectrum.
        eps = torch.finfo(raw.dtype).eps
        tiny = torch.finfo(raw.dtype).tiny
        allowed = 4 * eps * torch.maximum(reconstructed.abs(), raw.abs()).clamp_min(tiny)
        if not bool(((reconstructed - raw).abs() <= allowed).all()):
            raise ValueError("ordered raw and stage-standardized model input are not paired")
    # Median is computed on permitted support spectra only. The project stores
    # raw as float32 reconstructed from the frozen stage affine scaler.
    ordered = support_raw.to(torch.float64).sort(dim=0).values
    ref = (ordered[(n-1)//2] + ordered[n//2]) * 0.5
    ref_x = ((ref - mean) / scale).to(query_x.dtype)
    ref_raw = ref.to(query_raw.dtype)
    masks = module.masks.to(device=device)
    xviews = [torch.where(mask[None, :], ref_x[None, :], query_x) for mask in masks]
    rviews = [torch.where(mask[None, :], ref_raw[None, :], query_raw) for mask in masks]
    expanded_x = torch.cat((query_x, *xviews), dim=0)
    expanded_raw = torch.cat((support_raw, query_raw, *rviews), dim=0)
    side = {"n_support": n, "ordered_raw": expanded_raw, "e01_query_count": q, "e01_layout": LAYOUT}
    return expanded_x, side


def original_predictions(prediction, q):
    """Select only original-query predictions; reject an unexpected output shape."""
    if not isinstance(prediction, (torch.Tensor, np.ndarray)) or prediction.ndim < 1:
        raise TypeError("prediction must be a torch tensor or numpy array")
    if int(q) < 1 or prediction.shape[0] != 5*int(q):
        raise ValueError("model did not return exactly five ordered query blocks")
    return prediction[:int(q)]
