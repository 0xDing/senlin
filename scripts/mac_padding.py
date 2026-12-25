"""Isolate right-padding sensitivity in the exact NVFP4 linear used by the Mac trunk."""

import json
from importlib.metadata import version

import mlx.core as mx
import numpy as np

from scripts.mac_followup import OUT
from scripts.mac_model import Block


def linear(x, w):
    # Block.linear uses only the module weight.
    from types import SimpleNamespace

    return Block.linear(x, SimpleNamespace(weight=w))


def trial(width, x, w, upstream):
    def with_padding(t):
        return mx.pad(t, [(0, 0), (0, width - t.shape[1]), (0, 0)])

    def objective(z, weights):
        return mx.sum(linear(z, weights).astype(mx.float32) * with_padding(upstream))

    loss, (dx, dw) = mx.value_and_grad(objective, argnums=(0, 1))(with_padding(x), w)
    mx.eval(loss, dx, dw)
    return loss.item(), dx[:, : x.shape[1]], dw


def main():
    rng = np.random.default_rng(6143)
    out = {
        "device": mx.device_info()["device_name"],
        "mlx": version("mlx"),
        "method": "Single QKV linear at width 1024. Same 161 real rows, right zero padding, zero upstream gradient for padding. Compare the forward scalar and input and weight gradients with width 256. Dense analytical dW is an additional reference, not a precision benchmark.",
        "runs": [],
    }
    for seed in range(3):
        x = mx.array(rng.normal(size=(1, 161, 1024)).astype("f"))
        w = mx.array(rng.normal(size=(1536, 1024)).astype("f") / 32)
        g = mx.array(rng.normal(size=(1, 161, 1536)).astype("f") / 128)
        y0, dx0, dw0 = trial(256, x, w, g)
        dense = g[0].T @ x[0]

        def diff(a, b):
            return float((mx.linalg.norm(a - b) / mx.linalg.norm(b)).item())

        for width in (168, 176, 184, 192, 200, 208, 216, 224, 240, 256):
            y, dx, dw = trial(width, x, w, g)
            rec = {
                "trial": seed,
                "width": width,
                "forward_abs_delta": abs(y - y0),
                "dx_relative": diff(dx, dx0),
                "dw_relative": diff(dw, dw0),
                "dw_vs_dense": diff(dw, dense),
            }
            out["runs"].append(rec)
            print(rec, flush=True)
    (OUT / "padding.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
