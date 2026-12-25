"""Continuous Mac pilot. The recipe and the scope of the claims are in protocol.md."""

import argparse
import json
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from scripts import mac_resolution, suite_tasks
from scripts.mac_codec import BOS, ROOT, TOKENIZER, ByteBPE
from scripts.mac_model import LM
from scripts.mac_natural import BPE, digest
from scripts.mac_natural import OUT as MANIFEST
from scripts.mac_train import save, stepper
from scripts.suite_compat import matches_record
from scripts.suite_data import load, refine

OUT = ROOT / "results/compute/mac-suite"
RUN = ROOT / "runs/mac-suite"
V = TOKENIZER.model_vocab_size
SHAPES = {39: (256, 8), 100: (512, 12), 201: (768, 16), 494: (1024, 32)}
BUDGETS = (99, 197, 276, 750)
SEEDS = (71, 173)
BATCH, T = 8, 128


def flops(size, spelling=False):
    d, depth = SHAPES[size]
    return int(
        6
        * BATCH
        * T
        * (V * d + 10.75 * depth * d * d + 2 * depth * T * d + spelling * 8 * d * d)
    )


@dataclass(frozen=True)
class Job:
    arm: str
    seed: int = 71
    size: int = 100
    horizon: int = 750
    factor: float = 1.0
    packed: bool = False

    @property
    def name(self):
        tail = "-packed" if self.packed else ""
        return (
            f"{self.size}-{self.arm}-{self.seed}-{self.horizon}-{self.factor:g}{tail}"
        )

    @property
    def codec(self):
        return "bpe" if self.arm[0] in "AD" else "uni"

    @property
    def main(self):
        return (
            self.size == 100
            and self.horizon == 750
            and self.factor == 1
            and not self.packed
        )

    @property
    def milestones(self):
        if self.main:
            extras = (97, 193, 270, 735) if self.arm[0] in "DS" else ()
            return sorted(set(BUDGETS + extras + (300, 450, 600)))
        if self.size != 100:
            return [
                round(n * flops(100) / flops(self.size))
                for n in BUDGETS
                if self.size != 39 or n != 750
            ]
        return [self.horizon] if self.packed else [self.horizon // 2, self.horizon]

    def rate(self, step):
        t = step if self.size == 100 else step * flops(self.size) / flops(100)
        peak = 0.0007 * self.factor * 512 / SHAPES[self.size][0]
        return (
            peak * min(t / 24, 1) * max(0.2, min(1.0, 0.2 + 2 * (1 - t / self.horizon)))
        )


def data(job):
    if job.packed:
        from scripts.suite_packed import prepare

        x, y, info = prepare(job.codec)
        if info["steps"] != job.horizon:
            raise ValueError("Packed length changed")
    else:
        raw = load("train")
        rows = raw[job.codec]
        if job.arm.endswith("R"):
            x, y, info = refine(raw, job.codec, job.seed)
        else:
            x, y, info = rows[:, :-1], rows[:, 1:], {}
        info["train_chars"] = int(raw["chars"][: job.milestones[-1] * BATCH].sum())
    if x.shape != y.shape or x.shape[1] != T or len(x) < BATCH * job.milestones[-1]:
        raise ValueError("Invalid training shape")
    return mx.array(x), mx.array(y), info


def init(job):
    model = LM(job.arm[0], job.seed, shape=SHAPES[job.size], vocab_size=V)
    opt = optim.AdamW(learning_rate=job.rate(1), betas=[0.9, 0.95], weight_decay=0.1)
    return model, opt


def tensors(model, opt):
    return dict(tree_flatten({"model": model.parameters(), "adam": opt.state}))


def checkpoint(path, model, opt, report):
    tmp = path.with_suffix(".new.safetensors")
    mx.save_safetensors(
        str(tmp),
        tensors(model, opt),
        metadata={"report": json.dumps(report, allow_nan=False)},
    )
    tmp.replace(path)


def restore(path, model, opt, recipe):
    weights, meta = mx.load(str(path), return_metadata=True)
    report = json.loads(meta["report"])
    if not matches_record(report["recipe"], recipe):
        raise ValueError(f"Recipe mismatch for {path}")
    tree = tree_unflatten(list(weights.items()))
    model.load_weights(tree_flatten(tree["model"]))
    opt.state = tree["adam"]
    mx.eval(model.parameters(), opt.state)
    if opt.step.item() != len(report["seconds"]):
        raise ValueError("Invalid optimizer step")
    return report


def check_resume():
    job = Job("B", size=39)
    x, y, _ = data(job)
    m, opt = init(job)
    train = stepper(m, job.rate(1), optimizer=opt)
    loss = train((x[:8], y[:8]), job.rate(1), False)
    report = {"recipe": asdict(job), "seconds": [0]}
    with tempfile.TemporaryDirectory(dir=RUN) as d:
        path = Path(d) / "check.safetensors"
        checkpoint(path, m, opt, report)
        ref, other = init(job)
        if restore(path, ref, other, asdict(job)) != report:
            raise ValueError("Checkpoint metadata changed")
        left, right = tensors(m, opt), tensors(ref, other)
        if left.keys() != right.keys() or not all(
            mx.stack([mx.array_equal(v, right[k]) for k, v in left.items()]).tolist()
        ):
            raise ValueError("Checkpoint did not restore all tensors exactly")
        resume = stepper(ref, job.rate(2), optimizer=other)
        a, b = [f((x[8:16], y[8:16]), job.rate(2), False) for f in (train, resume)]
        left, right = tensors(m, opt), tensors(ref, other)
        # Repeated embedding IDs can give a different accumulation order on GPU.
        max_abs = mx.max(
            mx.stack(
                [
                    mx.max(mx.abs(v - right[k]))
                    for k, v in left.items()
                    if k != "adam.step"
                ]
            )
        ).item()
        if not (
            max_abs < 1e-7
            and opt.step.item() == other.step.item() == 2
            and np.allclose(a[:2], b[:2], rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("State or loss drift after resume")
        result = {
            "step1": loss[:2],
            "step2": a[:2],
            "restored_step2": b[:2],
            "exact_tensors_at_restore": len(left),
            "next_step_max_abs": max_abs,
        }
        save(OUT / "resume.json", result)
        print("Resume OK", result, flush=True)


def bpc(model, raw, codec):
    x = raw[codec]
    ll = np.concatenate(
        [np.asarray(model.losses(mx.array(x[i : i + 8]))) for i in range(0, len(x), 8)]
    )
    bits = (ll * (x[:, 1:] < BOS)).sum(axis=1, dtype=np.float64) / np.log(2)
    scores = {}
    for d in ("zh", "en", "code", "all"):
        mask = raw["domain"] == d if d != "all" else slice(None)
        scores[d] = float(bits[mask].sum() / raw["chars"][mask].sum())
    return scores, bits.tolist()


@cache
def cases():
    return mac_resolution.prepare(load("test"), ByteBPE(BPE))


def recipe(job):
    names = [
        "suite_train",
        "mac_model",
        "mac_train",
        "suite_data",
        "suite_tasks",
        "mac_resolution",
        "mac_continuation",
        "mac_codec",
        "mac_bpe_parts",
    ]
    if job.packed:
        names.append("suite_packed")
    return {
        "job": asdict(job),
        "shape": list(SHAPES[job.size]),
        "vocab": V,
        "data": digest(MANIFEST),
        "protocol": digest(OUT / "protocol.md"),
        "mlx": mx.__version__,
        "code": {
            name: digest(Path(__file__).with_name(name + ".py")) for name in names
        },
    }


def run(job):
    params = recipe(job)
    dest = OUT / (job.name + ".json")
    path = RUN / (job.name + ".safetensors")
    steps = job.milestones[-1]
    if dest.exists():
        old = json.loads(dest.read_bytes())
        if not matches_record(old["recipe"], params):
            raise ValueError(f"Existing report mismatch {dest}")
        if len(old["seconds"]) == steps:
            return
    x, y, details = data(job)
    dev = load("dev")
    model, opt = init(job)
    report = {
        "recipe": params,
        "params": model.size(),
        "flops_step": flops(job.size, job.arm[0] in "SD"),
        "data": details,
        "seconds": [],
        "loss": [],
        "norm": [],
        "rates": [],
        "points": {},
    }
    if path.exists():
        report = restore(path, model, opt, params)
    train = stepper(model, job.rate(1), optimizer=opt)
    mx.eval(x, y, model.parameters(), opt.state)
    mx.reset_peak_memory()
    print(job.name, "start", opt.step.item(), "of", steps, model.size(), flush=True)
    for i in range(opt.step.item() + 1, steps + 1):
        sl = slice((i - 1) * BATCH, i * BATCH)
        t = time.perf_counter()
        loss, norm, probe = train((x[sl], y[sl]), job.rate(i), i == 1)
        report["seconds"].append(time.perf_counter() - t)
        report["loss"].append(loss)
        report["norm"].append(norm)
        report["rates"].append(job.rate(i))
        if probe:
            report["probe"] = probe
            if (
                min(v[1] for v in probe["qkv_zero_fraction_and_max"]) <= 0
                or probe["last_qkv_update_norm"] <= 0
            ):
                raise ValueError("Missing gradient")
        report["peak_bytes"] = max(report.get("peak_bytes", 0), mx.get_peak_memory())
        if i in (1, 5) or i % 50 == 0:
            print(
                job.name,
                i,
                round(np.mean(report["loss"][-20:]), 4),
                round(np.median(report["seconds"][-20:]) * 1000, 1),
                "ms",
                flush=True,
            )
        if i not in job.milestones:
            continue
        model.eval()
        point = {
            "step": i,
            "train_seconds": sum(report["seconds"]),
            "flops": i * report["flops_step"],
            "train_ids": int(mx.sum(y[: i * BATCH] < BOS).item()),
            "dev": bpc(model, dev, job.codec)[0],
        }
        print(job.name, i, "dev", round(point["dev"]["all"], 6), flush=True)
        if (
            (job.main and i in (300, 750))
            or job.packed
            or (job.size != 100 and i == steps)
        ):
            point["test"], point["test_row_bits"] = bpc(model, load("test"), job.codec)
            point["tasks"] = suite_tasks.evaluate(
                model, job.codec, suite_tasks.prepare()
            )
        if job.main and i == 750:
            point["resolution"] = mac_resolution.score(model, cases(), job.codec)
            point["case_rows"] = [meta["row"] for meta, _ in cases()]
        model.train()
        report["points"][str(i)] = point
        if (
            i == steps
            or (job.size == 100 and i in (150, 300, 600))
            or (job.size != 100 and i == job.milestones[2])
        ):
            checkpoint(path, model, opt, report)
        save(dest, report)


def jobs(stage):
    if stage == "main":
        return [Job(a, s) for s in SEEDS for a in ("A", "B", "D", "S", "BR", "SR")]
    if stage == "rates":
        return [
            Job(a, horizon=n, factor=f)
            for n in (300, 750)
            for f in (0.5, 1.0, 2.0)
            for a in "AB"
            if (n, f) != (750, 1.0)
        ]
    if stage == "packed":
        return [Job(a, s, horizon=682, packed=True) for s in SEEDS for a in "AB"]
    if stage == "scale":
        return [Job(a, size=n) for n in (39, 201) for a in "AB"]
    if stage == "holdout":
        if not (OUT / "forecast.json").exists():
            raise ValueError("Record the forecast first")
        return [Job(a, size=494) for a in "AB"]
    raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages",
        nargs="+",
        choices=["check", "main", "rates", "packed", "scale", "holdout"],
    )
    RUN.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for stage in parser.parse_args().stages:
        if stage == "check":
            check_resume()
            mx.clear_cache()
            continue
        for job in jobs(stage):
            run(job)
            mx.clear_cache()


if __name__ == "__main__":
    main()
