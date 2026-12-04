"""Checkpoint-compatible adapter with only the final SA05 and M3 path."""
from contextlib import contextmanager

import torch
from torch import nn

from .shared import SharedWindowE01
from .spectral import SA05


class MixPFNAdapter(nn.Module):
    def __init__(self, wavelengths, targets):
        super().__init__()
        wave = torch.as_tensor(wavelengths, dtype=torch.float64, device='cpu').detach().clone()
        self.register_buffer('_wavelength_nm', wave, persistent=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7197)
            self.a = SA05(wave)
            torch.random.default_generator.manual_seed(5104)
            self.b = SharedWindowE01(wave, targets)

    def b_step(self, hidden, features):
        n, q = features['n_support'], features['e01_query_count']
        raw = features['ordered_raw'].to(device=hidden.device, dtype=hidden.dtype)
        if len(raw) != n + 5*q:
            raise ValueError('Shared-window input length differs from the intervention layout')
        windows = self.a.windows(raw[n:n+q])
        features['_shared_window_tokens'] = windows.reshape(q, 4, 4, 64).mean(2)
        return self.b(hidden, features)

    @classmethod
    def load(cls, path, targets, device):
        weights = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(weights['_wavelength_nm'], targets)
        for key, buf in model.named_buffers():
            if key not in weights or not torch.equal(weights[key], buf):
                raise ValueError(f'Checkpoint wavelength or window buffer mismatch: {key}')
        model.load_state_dict(weights, strict=True)
        return model.to(device).eval()


@contextmanager
def attach(model, adapter, side):
    def hook(name, step):
        def run(_module, _inputs, output):
            side[name] = side.get(name, 0) + 1
            if isinstance(output, tuple):
                return (step(output[0], side), output[1])
            return step(output, side)
        return run
    layers = model.transformer_encoder.layers
    handles = (
        layers[7].register_forward_hook(hook('a_calls', adapter.a)),
        layers[9].register_forward_hook(hook('b_calls', adapter.b_step)),
    )
    try:
        yield
    finally:
        for h in handles:
            h.remove()
