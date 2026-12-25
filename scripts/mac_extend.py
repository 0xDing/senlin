"""Continue each existing checkpoint on the untouched remainder of the Mac training windows."""

import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from scripts import mac_continuation, mac_resolution
from scripts.mac_codec import BOS, TOKENIZER, ByteBPE
from scripts.mac_followup import OUT, SEEDS, checkpoint
from scripts.mac_model import LM, RUN
from scripts.mac_natural import BPE, digest
from scripts.mac_train import data, evaluate, load, save, stepper

DEST = OUT / "extension"
N = 450
BATCH = 8


def extend(arm, seed, pairs, cases):
    label = checkpoint(arm, seed)
    path = RUN / f"{label}.safetensors"
    codec = "bpe" if arm in "AD" else "uni"
    base = json.loads((OUT / "continuation.json").read_bytes())["runs"][label]
    if digest(path) != base["checkpoint_sha256"]:
        raise ValueError("Changed starting weights")
    x, counts = data(arm, 6000)
    xs = mx.array(x[2400:])
    if xs.shape != (BATCH * N, 129):
        raise ValueError("Expected 3,600 new windows")
    model = LM(arm, seed)
    model.load_weights(str(path))
    model.train()
    mx.eval(xs, model.parameters())
    mx.reset_peak_memory()
    lr = 0.0007
    step = stepper(model, lr)
    result = {
        "start": label,
        "checkpoint_sha256": base["checkpoint_sha256"],
        "script_sha256": digest(Path(__file__)),
        "dependencies": {
            file: digest(Path(__file__).with_name(file))
            for file in (
                "mac_model.py",
                "mac_train.py",
                "mac_codec.py",
                "mac_bpe_parts.py",
                "mac_continuation.py",
                "mac_resolution.py",
            )
        },
        "training_sha256": digest(RUN / "train.npz"),
        "fingerprint": TOKENIZER.fingerprint if codec == "uni" else digest(BPE),
        "arm": arm,
        "seed": seed,
        "train_ids": int((x < BOS).sum()),
        "train_chars": int(load("train")["chars"].sum()),
        "additional_steps": N,
        "additional_rows": len(xs),
        "optimizer": "Fresh AdamW, 24-step warmup, same schedule as 300-step pilot",
        "loss": [],
        "gradient_norm": [],
        "seconds": [],
        "gradients": {},
    }
    for i in range(N):
        rate = lr * min(1.0, (i + 1) / 24) * min(1.0, 0.2 + 2 * (1 - i / N))
        start = perf_counter()
        loss, norm, probe = step(xs[i * BATCH : (i + 1) * BATCH], rate, i in (0, N - 1))
        if not 0 <= loss < 100 or norm > 10_000:
            raise FloatingPointError((label, i, loss, norm))
        result["seconds"].append(perf_counter() - start)
        result["loss"].append(loss)
        result["gradient_norm"].append(norm)
        if probe:
            result["gradients"][i + 1] = probe
        if (i + 1) % 100 == 0 or probe:
            print(
                label,
                i + 1,
                round(float(np.mean(result["loss"][-20:])), 4),
                round(norm, 3),
                round(sum(result["seconds"]), 2),
                flush=True,
            )
    del step
    model.eval()
    result["peak_gb"] = mx.get_peak_memory() / 1e9
    result["test"], bits = evaluate(model, counts, "test")
    result["test_row_bits"] = bits.tolist()
    rows = list(mac_continuation.examples(pairs, codec))
    result["continuation"] = mac_continuation.summarize(
        pairs, mac_continuation.score(model, rows)
    )
    result["resolution"] = mac_resolution.score(model, cases, codec)
    print(
        label,
        "done",
        result["test"]["all"],
        result["continuation"]["summary"]["all"],
        flush=True,
    )
    save(DEST / f"{arm}-{seed}.json", result)


def main():
    pairs = mac_continuation.frozen_pairs()
    cases = mac_resolution.prepare(load("test"), ByteBPE(BPE))
    if [m for m, _ in cases] != json.loads((OUT / "resolution.json").read_bytes())[
        "cases"
    ]:
        raise ValueError("Refinement cases changed")
    if [{"domain": d, "A": a[0], "B": b[0]} for d, a, b in pairs] != json.loads(
        (OUT / "continuation.json").read_bytes()
    )["pairs"]:
        raise ValueError("Continuation pairs changed")
    DEST.mkdir(exist_ok=True, parents=True)
    for seed, order in zip(SEEDS, ("ABSD", "DSBA"), strict=True):
        for arm in order:
            dest = DEST / f"{arm}-{seed}.json"
            if dest.exists():
                previous = json.loads(dest.read_bytes())
                if previous["script_sha256"] != digest(Path(__file__)) or previous[
                    "checkpoint_sha256"
                ] != digest(RUN / f"{checkpoint(arm, seed)}.safetensors"):
                    raise ValueError(f"Incompatible result at {dest}")
                continue
            extend(arm, seed, pairs, cases)
            mx.clear_cache()


if __name__ == "__main__":
    main()
