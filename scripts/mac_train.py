"""Train or time the Mac pilot. Run with python -m scripts.mac_train ..."""

import argparse
import hashlib
import json
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from scripts.mac_codec import BOS, PAD, V
from scripts.mac_model import LM, OUT, RUN, table


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def load(split):
    p = RUN / f"{split}.npz"
    record = json.loads((OUT.parent / "mac-data.json").read_text())["splits"][split]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == record["npz_sha256"]
    return dict(np.load(p))


def data(arm, n):
    x = load("train")["bpe" if arm in ("A", "D") else "uni"][:n]
    return x, np.bincount(x.ravel(), minlength=V)


def evaluate(model, counts, split, n=192):
    raw = load(split)
    x = raw["bpe" if model.arm in ("A", "D") else "uni"][:n]
    ll = np.concatenate(
        [np.array(model.losses(mx.array(x[i : i + 8]))) for i in range(0, n, 8)]
    )
    y = x[:, 1:]
    ll = ll * (y < BOS) / np.log(2.0)
    chars = raw["chars"][:n]
    out = {}
    for domain in ("zh", "en", "code", "all"):
        rows = raw["domain"][:n] == domain if domain != "all" else np.ones(n, bool)
        out[domain] = float(ll[rows].sum() / chars[rows].sum())
    if model.arm not in ("A", "D"):
        ids = table()
        seen = (counts[ids] > 0) | (ids == PAD)
        rare = (counts == 0) & (np.sum(ids != PAD, axis=1) >= 2) & seen.all(1)
        # Input-side signal measured only on the token AFTER a held-out spelling.
        for name, mask in [
            ("unseen", rare[y]),
            ("after_unseen", rare[x[:, :-1]] & (y < BOS)),
        ]:
            out[name] = {
                "n": int(mask.sum()),
                "bits_per_id": float(ll[mask].mean()) if mask.any() else None,
            }
    return out, ll.sum(axis=1)


def diagnostics(g):
    leaves = [
        (k, v) for k, v in tree_flatten(g) if k.endswith("weight") and ".qkv." in k
    ]
    probe = mx.stack(
        [mx.stack([mx.mean(v == 0), mx.max(mx.abs(v))]) for _, v in leaves]
    )
    mx.eval(probe)
    return probe.tolist()


def stepper(model, lr, scale=128.0, *, optimizer=None):
    if optimizer is None:
        optimizer = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.1)

    def objective(model, x):
        if isinstance(x, tuple):
            raw, targets = model.losses(*x), x[1]
        else:
            raw, targets = model.losses(x), x[:, 1:]
        return scale * raw.sum() / mx.sum(targets != PAD)

    grad = nn.value_and_grad(model, objective)

    def step(x, rate, probe):
        optimizer.learning_rate = rate
        loss, g = grad(model, x)
        g = tree_map(lambda v: v / scale, g)
        report = diagnostics(g) if probe else None
        g, norm = optim.clip_grad_norm(g, 1.0)
        before = model.blocks[-1].qkv.weight if probe else None
        if probe and model.arm == "learned":
            gate_grad = mx.linalg.norm(g["router"]["gate"]["weight"]).item()
        optimizer.update(model, g)
        mx.eval(loss, norm, model.parameters(), optimizer.state)
        if not np.isfinite(loss.item()) or not np.isfinite(norm.item()):
            raise FloatingPointError((loss.item(), norm.item()))
        info = None
        if probe:
            info = {
                "qkv_zero_fraction_and_max": report,
                "last_qkv_update_norm": float(
                    mx.linalg.norm(model.blocks[-1].qkv.weight - before).item()
                ),
            }
            if model.arm == "learned":
                info["gate_gradient_norm"] = gate_grad
        return float(loss.item() / scale), float(norm.item()), info

    return step


def name(arm, seed, steps, batch, large=False):
    return f"{'shape' if large else 'ntp'}-{arm}-{seed}-{steps}x{batch}"


def run(arm, seed, steps, batch, large=False, smoke=False):
    label = name(arm, seed, steps, batch, large)
    if steps * batch > 6000:
        raise ValueError("More rows than available")
    x, counts = data(arm, steps * batch)
    x = mx.array(x)
    model = LM(arm, seed, large, counts)
    mx.eval(model.parameters(), x)
    mx.reset_peak_memory()
    lr = 0.0007 if not large else 0.0003
    train = stepper(model, lr)
    times, losses, norms = [], [], []
    report = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "large": large,
        "params": model.size(),
        "precision": "MLX NVFP4 qqmm trunk, FP32 master, FP16 head",
        "progress": {},
        "gradients": {},
    }
    start = time.perf_counter()
    print(label, report["params"], flush=True)
    for i in range(steps):
        rate = (
            lr
            * min(1.0, (i + 1) / min(24, max(1, steps // 8)))
            * min(1.0, 0.2 + 2 * (1 - i / steps))
        )
        probe = i in [0, steps - 1]
        t = time.perf_counter()
        loss, norm, info = train(x[i * batch : (i + 1) * batch], rate, probe)
        times.append(time.perf_counter() - t)
        if probe:
            report["gradients"][i + 1] = info
        losses.append(loss)
        norms.append(norm)
        if i in [0, 3, steps - 1] or (i + 1) % 50 == 0:
            print(
                label,
                i + 1,
                round(np.mean(losses[-20:]), 4),
                round(norm, 3),
                round(np.median(times[-20:]) * 1000, 2),
                "ms",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB",
                flush=True,
            )
        if (
            not large
            and not smoke
            and (i + 1) in [steps // 4, steps // 2, 3 * steps // 4, steps]
        ):
            report["progress"][i + 1] = {
                "train_seconds": sum(times),
                "dev": evaluate(model, counts, "dev", 48)[0],
            }
    report.update(
        times=times,
        losses=losses,
        norms=norms,
        peak_gb=mx.get_peak_memory() / 1e9,
        median_ms=float(np.median(times[3:-1] or times) * 1000),
        seconds=sum(times),
        total_seconds=time.perf_counter() - start,
        train_chars=int(load("train")["chars"][: steps * batch].sum()),
        train_ids=int(mx.sum(x[:, 1:] < BOS).item()),
    )
    if not large and not smoke:
        model.save_weights(str(RUN / f"{label}.safetensors"))
        report["test"], rows = evaluate(model, counts, "test")
        report["test_row_bits"] = rows.tolist()
        print(label, report["test"], flush=True)
    if not smoke:
        save(OUT / f"{label}.json", report)
    else:
        print(report["gradients"][steps], flush=True)
    mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arms", nargs="+", choices=["A", "D", "B", "S", "P", "fixed", "learned"]
    )
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--large", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    for arm in a.arms:
        run(arm, a.seed, a.steps, a.batch, a.large, a.smoke)
