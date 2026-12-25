"""Replay a next-token stream with an actual KV cache. Timing excludes encoding."""

import time

import mlx.core as mx
import numpy as np

from scripts.mac_codec import BOS, TOKENIZER, V
from scripts.mac_model import LM, OUT, RUN
from scripts.mac_train import load, name, save


def replay(model, ids):
    c = [None] * len(model.blocks)
    z = None
    started = time.perf_counter()
    for i in range(ids.shape[1]):
        h, z = model.incremental(ids[:, i : i + 1], i, c, z)
        token = mx.argmax(model.logits(h), axis=-1)
        mx.eval(token, c)
    return time.perf_counter() - started, sum(k.shape[2] for k, _ in c)


def run():
    x = load("dev")["uni"][:6, :32]
    assert (x[:, 1:] < BOS).all()
    tok = TOKENIZER
    lens = [len(tok.decode(row[1:].tolist())) for row in x]
    report = {
        "method": "First six development windows, BOS + 31 reference text IDs. Timings from resident tensors, MLX GPU sync each incremental step with full head argmax. Forced input replay, no free text quality claim. First loop warms up. Prefill uses a single 32-ID query; last state only projected. Raw rates use decoded lengths of 31 input IDs.",
        "lengths": lens,
        "arms": {},
    }
    models = {}
    for arm in ["B", "S", "fixed", "learned"]:
        model = LM(arm)
        model.load_weights(str(RUN / f"{name(arm, 71, 300, 8)}.safetensors"))
        model.eval()
        mx.eval(model.parameters())
        models[arm] = model
    # Freeze and materialize a separate input table without changing the tied head.
    live = models["S"]
    cache = mx.concatenate(
        [live.inputs(mx.arange(i, min(V, i + 1024))) for i in range(0, V, 1024)]
    )
    mx.eval(cache)
    report["input_cache_bytes"] = cache.nbytes
    report["cache_embed_max_error"] = float(
        mx.max(mx.abs(live.inputs(mx.array(x)) - cache[mx.array(x)])).item()
    )
    ids = [mx.array(row[None]) for row in x]
    mx.eval(ids)
    arms = ["B", "S", "S_cached", "fixed", "learned"]
    for arm in arms:
        report["arms"][arm] = {
            "prefill_ms": [],
            "decode_ms_per_id": [],
            "kv_positions": [],
        }
    for i, row in enumerate([ids[0], *ids]):
        for arm in arms[:: 1 if i % 2 else -1]:
            model = live if arm == "S_cached" else models[arm]
            if arm == "S_cached":
                object.__setattr__(model, "inputs", lambda indices: cache[indices])
            tic = time.perf_counter()
            mx.eval(mx.argmax(model.logits(model.hidden(row)[:, -1:]), axis=-1))
            pre = time.perf_counter() - tic
            seconds, entries = replay(model, row)
            if arm == "S_cached":
                object.__delattr__(model, "inputs")
            if i:
                stats = report["arms"][arm]
                stats["prefill_ms"].append(pre * 1e3)
                stats["decode_ms_per_id"].append(seconds * 1e3 / 32)
                stats["kv_positions"].append(entries)
    for arm, stats in report["arms"].items():
        stats["ms_id"] = float(np.median(stats["decode_ms_per_id"]))
        stats["ms_prefill"] = float(np.median(stats["prefill_ms"]))
        stats["replayed_chars_second"] = (
            sum(lens) * 1000 / (32 * sum(stats["decode_ms_per_id"]))
        )
        print(
            arm,
            stats["ms_id"],
            stats["ms_prefill"],
            stats["replayed_chars_second"],
            flush=True,
        )

    m = models["learned"]
    test = load("test")["uni"][:, :128]
    keep = []
    for j in range(0, len(test), 8):
        h = m.inputs(mx.array(test[j : j + 8]))
        for block in m.blocks[:3]:
            h, _ = block(h)
        keep.append(np.array(m.router.prefix_mask(h)))
    keep = np.concatenate(keep)
    valid = (test[:, 2::4] < BOS) & (test[:, 3::4] < BOS)
    choices = keep[:, 2::4][valid]
    report["learned_valid_pairs"] = len(choices)
    report["learned_keep_third_fraction"] = float(choices.mean())
    assert (keep.sum(1) == 96).all()
    save(OUT / "runtime.json", report)


if __name__ == "__main__":
    run()
