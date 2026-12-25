import unittest

import mlx.core as mx
import numpy as np
from mlx import nn

from scripts.mac_skip import Router


def sample(mode):
    x = np.arange(2 * 12 * 4).reshape(2, 12, 4).astype(np.float32)
    x[0, 2::4, 0] = [20, -20, 20]
    x[1, 2::4, 0] = [-20, 20, -20]
    r = Router(4, mode)
    if mode == "learned":
        r.gate.weight = mx.array([[1.0, 0.0, 0.0, 0.0]])
    return mx.array(x), r


def causal_stack(r, h):
    compact, pos, _ = r(h)
    after = mx.cumsum(compact + pos[..., None], axis=1)
    return r.restore(h, compact, after, pos)


class SkipTests(unittest.TestCase):
    def test_exact_budget_and_scatter(self):
        with mx.stream(mx.cpu):
            for mode in ("fixed", "learned"):
                h, r = sample(mode)
                x, indices, _ = r(h)
                self.assertEqual(x.shape, (2, 9, 4))
                ids = np.asarray(indices)
                np.testing.assert_array_equal(
                    ids[:, 2::3],
                    (
                        [[2, 6, 10], [2, 6, 10]]
                        if mode == "fixed"
                        else [[2, 7, 10], [3, 6, 11]]
                    ),
                )
                np.testing.assert_array_equal(
                    x, np.asarray(h)[np.arange(2)[:, None], ids]
                )
                expected = np.asarray(h).copy()
                expected[np.arange(2)[:, None], ids] += 10
                np.testing.assert_array_equal(
                    r.restore(h, x, x + 10, indices), expected
                )
                with self.assertRaises(ValueError):
                    r(h[:, :-1])

    def test_every_prefix_and_streaming_state(self):
        with mx.stream(mx.cpu):
            for mode in ("fixed", "learned"):
                h, r = sample(mode)
                expected = causal_stack(r, h)
                mask = r.prefix_mask(h)
                previous = None
                state = mx.zeros_like(h[:, 0])
                for i in range(h.shape[1]):
                    x = h[:, i : i + 1]
                    previous = r.keep(x, i, previous)
                    np.testing.assert_array_equal(previous, mask[:, i])
                    np.testing.assert_array_equal(
                        r.prefix_mask(h[:, : i + 1]), mask[:, : i + 1]
                    )
                    state = mx.where(previous[:, None], state + x[:, 0] + i, state)
                    out = mx.where(previous[:, None], state, x[:, 0])
                    np.testing.assert_array_equal(out, expected[:, i])
                    changed = mx.concatenate([h[:, : i + 1], -h[:, i + 1 :]], axis=1)
                    np.testing.assert_array_equal(
                        causal_stack(r, changed)[:, : i + 1], expected[:, : i + 1]
                    )

    def test_nonzero_proxy_gradient(self):
        with mx.stream(mx.cpu):
            h, r = sample("learned")

            def loss(router):
                return mx.mean(causal_stack(router, h) ** 2)

            value, grad = nn.value_and_grad(r, loss)(r)
            w = np.asarray(grad["gate"]["weight"])
            self.assertTrue(np.isfinite(w).all())
            self.assertGreater(np.linalg.norm(w), 0)
            r.eval()
            self.assertEqual(loss(r).item(), value.item())

    def test_real_attention_with_incremental_kv(self):
        def rope(x, pos):
            return mx.fast.rope(
                x.reshape(-1, 1, 4),
                4,
                traditional=False,
                base=10000,
                scale=1,
                offset=pos,
            ).reshape(x.shape)

        with mx.stream(mx.cpu):
            for mode in ("fixed", "learned"):
                h, r = sample(mode)
                r.eval()
                h = h / 60
                compact, pos, _ = r(h)
                qk = rope(compact, pos.reshape(-1))[:, None]
                out = mx.fast.scaled_dot_product_attention(
                    qk, qk, compact[:, None], scale=0.5, mask="causal"
                )
                expected = r.restore(h, compact, out[:, 0], pos)
                for row in range(h.shape[0]):
                    keys, values = [], []
                    previous = None
                    for t in range(h.shape[1]):
                        x = h[row : row + 1, t : t + 1]
                        previous = r.keep(x, t, previous)
                        if previous.item():
                            keys.append(rope(x, t)[:, None])
                            values.append(x[:, None])
                            x = mx.fast.scaled_dot_product_attention(
                                keys[-1],
                                mx.concatenate(keys, axis=2),
                                mx.concatenate(values, axis=2),
                                scale=0.5,
                            )[:, 0]
                        np.testing.assert_allclose(x[0, 0], expected[row, t], atol=1e-6)
                    self.assertEqual(len(keys), 9)
