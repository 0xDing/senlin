"""Isolated alternating full optimizer updates to eliminate background-job confounds."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from scripts.mac_codec import BOS
from scripts.mac_model import LM, OUT
from scripts.mac_train import load, save, stepper


def measure():
    raw = load("train")
    arms = ["A", "B", "S", "fixed", "learned"]
    runs = {}
    stats = {}
    for arm in arms:
        m = LM(arm=arm, seed=71)
        x = mx.array(raw["bpe" if arm == "A" else "uni"][:128])
        mx.eval(m.parameters(), x)
        runs[arm] = m, stepper(m, 0.0003), x
        stats[arm] = {"ms": [], "loss": []}
    for i in range(16):
        order = arms if i % 2 == 0 else arms[::-1]
        for a in order:
            _model, step, x = runs[a]
            tic = perf_counter()
            loss, _, _ = step(x[i * 8 : (i + 1) * 8], 0.0003, False)
            ms = (perf_counter() - tic) * 1000
            if i >= 4:
                stats[a]["ms"].append(ms)
                stats[a]["loss"].append(loss)
    chars = int(raw["chars"][32:128].sum())
    for a, r in stats.items():
        r["median_ms"] = float(np.median(r["ms"]))
        r["chars_s"] = chars * 1000 / sum(r["ms"])
        r["unpadded_ids"] = int(np.sum(raw["bpe" if a == "A" else "uni"][32:128] < BOS))
        print(a, r["median_ms"], r["chars_s"], flush=True)
    save(
        OUT / "timing.json",
        {
            "method": "16 full 8x128 optimizer updates per arm from identical shared initialization. Interleaved alternating forward and reverse arm order, no competing training jobs. Exclude four warmups. Includes padded positions, excludes tokenization and verification.",
            "chars": chars,
            "arms": stats,
        },
    )


if __name__ == "__main__":
    measure()
