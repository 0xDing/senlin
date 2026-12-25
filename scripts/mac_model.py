"""Local NVFP4 mechanism tests. All branches consume the same public ID interface."""

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

from scripts.mac_codec import BOS, PAD, ROOT, TOKENIZER, V

RUN = ROOT / "runs/mac-preflight"
OUT = ROOT / "results/compute/mac"
HALF = mx.float16


@lru_cache(maxsize=1)
def table():
    # Direct IDs start after the two disjoint Unicode fallback ranges.
    start = 2112
    pieces = TOKENIZER.decode_batch([[i] for i in range(start, BOS)])
    singles = {s: i for i, s in enumerate(pieces, start) if len(s) == 1}
    ids = np.full((V, 8), PAD, np.int32)
    for i, s in enumerate(pieces, start):
        ids[i, : len(s)] = [singles[c] for c in s]
    return ids


def spelling(mode, counts, seed):
    if mode == "D":
        from scripts.mac_bpe_parts import parts

        source = parts()
    else:
        source = table()
    length = (source != PAD).sum(1)
    mapping = np.arange(V)
    if mode == "P":
        rng = np.random.default_rng(seed)
        for n in range(2, 9):
            group = np.where(length == n)[0]
            # Random tie breaking before sorting by training-only occurrence count.
            rng.shuffle(group)
            order = group[np.argsort(counts[group], kind="stable")]
            for chunk in np.array_split(order, max(1, len(order) // 16)):
                if len(chunk) > 1:
                    perm = rng.permutation(chunk)
                    mapping[perm] = np.roll(perm, 1)
    assert np.array_equal(length[mapping], length)
    return source[mapping], length


class Block(nn.Module):
    def __init__(self, d, depth):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d // 2, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 2 * (11 * d // 4), bias=False)
        self.down = nn.Linear(11 * d // 4, d, bias=False)
        for m in (self.o, self.down):
            m.weight = m.weight * (2 / depth) ** 0.5

    @staticmethod
    def linear(x, module):
        # Fixed scales avoid using future activations to scale an earlier token.
        return mx.qqmm(
            x.astype(HALF),
            module.weight.astype(HALF),
            mode="nvfp4",
            global_scale_x=mx.array(32.0),
            global_scale_w=mx.array(0.25),
        )

    def __call__(self, h, indices=None, kv=None, offset=0):
        b, t, d = h.shape
        q, k, v = mx.split(self.linear(self.n1(h), self.qkv), [d, 5 * d // 4], axis=-1)

        def rotate(x):
            x = x.reshape(b, t, -1, 64).transpose(0, 2, 1, 3)
            if indices is None:
                return mx.fast.rope(
                    x, 64, traditional=False, base=10000.0, scale=1.0, offset=offset
                )
            phase = indices[:, None, :, None] * mx.exp(
                -math.log(10000.0) / 32 * mx.arange(32, dtype=mx.float32)
            )
            c, s = mx.cos(phase), mx.sin(phase)
            a, z = mx.split(x.astype(mx.float32), 2, axis=-1)
            return mx.concatenate([a * c - z * s, a * s + z * c], axis=-1).astype(
                x.dtype
            )

        q, k = rotate(q), rotate(k)
        v = v.reshape(b, t, -1, 64).transpose(0, 2, 1, 3)
        if kv is not None:
            k, v = [mx.concatenate([a, z], axis=2) for a, z in zip(kv, (k, v))]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask="causal")
        h = h + self.linear(a.transpose(0, 2, 1, 3).reshape(b, t, d), self.o).astype(
            h.dtype
        )
        g, u = mx.split(self.linear(self.n2(h), self.gate), 2, axis=-1)
        return h + self.linear(nn.silu(g) * u, self.down).astype(h.dtype), (k, v)


class LM(nn.Module):
    def __init__(
        self, arm="B", seed=71, large=False, counts=None, *, vocab_size=V, shape=None
    ):
        super().__init__()
        mx.random.seed(seed)
        d, l = shape or ((1024, 32) if large else (512, 12))
        self.arm = arm
        if vocab_size < V:
            raise ValueError("The Mac vocabulary must include all pilot IDs")
        self.embed = nn.Embedding(vocab_size, d)
        self.embed.weight = self.embed.weight * (0.02 * math.sqrt(d))
        self.blocks = [Block(d, l) for _ in range(l)]
        self.norm = nn.RMSNorm(d)
        if arm in ("S", "P", "D"):
            src, lens = spelling(arm, counts, seed)
            # The Rust chat layout appends control IDs without a spelling.
            if vocab_size > V:
                src = np.pad(src, ((0, vocab_size - V), (0, 0)), constant_values=PAD)
                lens = np.pad(lens, (0, vocab_size - V))
            self._chars = mx.array(src)
            self._gain = mx.array(
                np.where(lens >= 2, 1 / np.sqrt(lens.clip(1)), 0), mx.float32
            )
            self.positions = mx.stack(
                [mx.random.normal((d, d)) / math.sqrt(d) for _ in range(8)]
            )
        if arm in ("fixed", "learned"):
            from scripts.mac_skip import Router

            self.router = Router(d, arm)

    def inputs(self, ids):
        e = self.embed(ids)
        if self.arm not in ("S", "P", "D"):
            return e
        chars = self._chars[ids]
        x = self.embed(chars) * (chars != PAD)[..., None]
        # Apply the same position projection to all occurrences of a character.
        d = e.shape[-1]
        xx = x.reshape(-1, 8, d).transpose(1, 0, 2).astype(HALF)
        z = (xx @ self.positions.astype(HALF)).sum(axis=0).reshape(e.shape)
        gain = self._gain[ids][..., None]
        return (e + gain * z) * mx.where(gain > 0, 2**-0.5, 1.0)

    def hidden(self, ids):
        h = self.inputs(ids)
        q = len(self.blocks) // 4
        indices = None
        for j, block in enumerate(self.blocks):
            if hasattr(self, "router") and j == q:
                original = h
                h, indices, _ = self.router(h)
                before = h
            h, _ = block(h, indices)
            if hasattr(self, "router") and j == 3 * q - 1:
                h = self.router.restore(original, before, h, indices)
                indices = None
        return self.norm(h)

    def logits(self, h):
        return h.astype(HALF) @ self.embed.weight.astype(HALF).T

    def losses(self, seq, targets=None):
        if targets is None:
            seq, targets = seq[:, :-1], seq[:, 1:]
        logits = self.logits(self.hidden(seq))
        return nn.losses.cross_entropy(logits, targets).astype(mx.float32) * (
            targets != PAD
        )

    def incremental(self, token, offset, cache, previous=None):
        # One stream, original position in RoPE even across skipped steps.
        h = self.inputs(token)
        q = len(self.blocks) // 4
        keep = None
        for j, block in enumerate(self.blocks):
            if hasattr(self, "router") and j == q:
                keep = self.router.keep(h, offset, previous)
                skip = not bool(keep.item())
            if keep is not None and j < 3 * q and skip:
                continue
            h, cache[j] = block(h, kv=cache[j], offset=offset)
        return self.norm(h), keep

    def size(self):
        return sum(x.size for _, x in tree_flatten(self.trainable_parameters()))
