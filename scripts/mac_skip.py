"""Causal 3-of-4 compaction for an experimental middle stack.

Each group keeps positions one and two.  The fixed arm keeps three.  The
learned arm looks only at the state at three to decide whether to spend the
last update there or at four.  The middle stack must use causal attention
and the returned original positions for RoPE.  Skipped tokens bypass that
stack entirely, including its KV cache.  All positions still receive NTP loss.

The hard choice is trained via a straight-through gradient on the selected
residual.  This biased proxy does not evaluate the alternative update.
"""

import mlx.core as mx
from mlx import nn


class Router(nn.Module):
    def __init__(self, width: int, mode: str):
        super().__init__()
        if mode not in ("fixed", "learned"):
            raise ValueError("Expected fixed or learned")
        self.mode = mode
        if mode == "learned":
            self.gate = nn.Linear(width, 1, bias=False)

    def _score(self, third):
        x = mx.fast.rms_norm(third, None, 1e-5)
        return self.gate(x.astype(self.gate.weight.dtype))[..., 0]

    def _choose(self, third):
        if self.mode == "fixed":
            return mx.ones(third.shape[:-1], dtype=mx.bool_)
        return self._score(third) >= 0

    def keep(self, h_t, offset, previous=None):
        """Incremental decision [B] for [B,1,D] and the previous keep bit."""
        if h_t.ndim != 3 or h_t.shape[1] != 1 or offset < 0:
            raise ValueError("Expected a single state and nonnegative offset")
        if offset % 4 < 2:
            return mx.ones((h_t.shape[0],), dtype=mx.bool_)
        if offset % 4 == 2:
            return self._choose(h_t)[:, 0]
        if self.mode == "fixed":
            return mx.zeros((h_t.shape[0],), dtype=mx.bool_)
        if previous is None:
            raise ValueError("The fourth position needs the third keep bit")
        return ~previous

    def prefix_mask(self, h):
        """Keep bits including a possible partial group at the end of a prompt."""
        b, t, _ = h.shape
        if t < 3:
            return mx.ones((b, t), dtype=mx.bool_)
        third = self._choose(h[:, 2::4])
        mandatory = mx.ones_like(third)
        mask = mx.stack([mandatory, mandatory, third, ~third], axis=2).reshape(b, -1)
        if mask.shape[1] < t:
            tail = mx.ones((b, t - mask.shape[1]), dtype=mx.bool_)
            return mx.concatenate([mask, tail], axis=1)
        return mask[:, :t]

    def __call__(self, h):
        b, t, d = h.shape
        if t == 0 or t % 4:
            raise ValueError("Full compaction needs a positive multiple of four")
        groups = h.reshape(b, t // 4, 4, d)
        third = self._choose(groups[:, :, 2])
        last = mx.where(third[..., None], groups[:, :, 2], groups[:, :, 3])
        compact = mx.concatenate([groups[:, :, :2], last[:, :, None]], axis=2)
        base = mx.arange(0, t, 4, dtype=mx.int32)[None, :, None]
        zero = mx.zeros_like(third, dtype=mx.int32)
        indices = base + mx.stack([zero, zero + 1, mx.where(third, 2, 3)], axis=2)
        return compact.reshape(b, -1, d), indices.reshape(b, -1), mx.array(0.0)

    def restore(self, h, compact_before, compact_after, indices):
        """Scatter after the middle stack. A skipped state is copied exactly."""
        b, t, d = h.shape
        groups = h.reshape(b, t // 4, 4, d)
        after = compact_after.reshape(b, t // 4, 3, d)
        use_third = (indices[:, 2::3] % 4 == 2)[..., None]
        last = after[:, :, 2]
        if self.mode == "learned" and self.training:
            p = mx.sigmoid(self._score(groups[:, :, 2]))[..., None]
            selected = mx.where(use_third, p, 1 - p)
            delta = mx.stop_gradient(last - compact_before[:, 2::3])
            last = (
                last
                + (selected - mx.stop_gradient(selected)).astype(last.dtype) * delta
            )
        third = mx.where(use_third, last, groups[:, :, 2])
        fourth = mx.where(use_third, groups[:, :, 3], last)
        restored = mx.concatenate([after[:, :, :2], mx.stack([third, fourth], 2)], 2)
        return restored.reshape(b, t, d)
