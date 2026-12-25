"""Recompute descriptive scores and paired cluster intervals from saved trajectories."""

import json
from functools import cache

import numpy as np

from scripts.mac_followup import paired
from scripts.mac_natural import RUN as WINDOWS
from scripts.mac_train import save
from scripts.suite_data import load
from scripts.suite_forecast import read, validate
from scripts.suite_tasks import summarize
from scripts.suite_train import BUDGETS, OUT, SEEDS, Job, flops, jobs

NATURAL = ("zh", "en", "code")
CONTRASTS = ("B-A", "S-A", "S-D", "S-B", "D-A", "BR-B", "SR-S", "SR-BR")


def margins(p, kind):
    if kind == "math":
        return np.array(p["tasks"]["math"]["deltas"])
    return np.concatenate([p["tasks"][d]["deltas"] for d in NATURAL])


def compact(p):
    result = {
        "step": p["step"],
        "dev": p["dev"],
        "flops": p["flops"],
        "train_ids": p["train_ids"],
    }
    if "test" not in p:
        return result
    result["test"] = p["test"]
    tasks = dict(p["tasks"])
    tasks["natural"] = summarize(margins(p, "natural"))
    tasks["math_zh"] = summarize(margins(p, "math")[:32])
    tasks["math_en"] = summarize(margins(p, "math")[32:])
    result["tasks"] = {
        k: {m: v for m, v in t.items() if m != "deltas"} for k, t in tasks.items()
    }
    if "resolution" in p:
        rows = p["resolution"]
        result["resolution"] = {
            k: float(np.mean([r[k] for r in rows])) for k in rows[0]
        }
    return result


def describe(job, raw):
    steps = job.milestones[-1]
    s = sum(raw["seconds"])
    if not np.allclose(raw["rates"], [job.rate(i) for i in range(1, steps + 1)]):
        raise ValueError(f"Unexpected schedule for {job.name}")
    if set(raw["points"]) != set(map(str, job.milestones)):
        raise ValueError(f"Incomplete evaluations for {job.name}")
    endpoint = raw["points"][str(steps)]
    if not np.isclose(endpoint["train_seconds"], s):
        raise ValueError("Timing mismatch")
    return {
        "params": raw["params"],
        "steps": steps,
        "training_seconds": s,
        "peak_GB": raw["peak_bytes"] / 1e9,
        "train_chars": raw["data"]["train_chars"],
        "chars_per_s": raw["data"]["train_chars"] / s,
        "ids_per_s": endpoint["train_ids"] / s,
        "clip_fraction": float(np.mean(np.array(raw["norm"]) > 1)),
        "max_norm": max(raw["norm"]),
        "max_loss": max(raw["loss"]),
        "final": compact(endpoint),
        "dev_curve": {k: p["dev"]["all"] for k, p in raw["points"].items()},
        **({"at_300": compact(raw["points"]["300"])} if job.main else {}),
    }


@cache
def design():
    raw = load("test")
    docs = [r[0] for r in json.loads((WINDOWS / "test-sources.json").read_bytes())]
    return raw["domain"], docs, raw["chars"]


def task_contrast(x, y, kind):
    a, b = margins(x, kind), margins(y, kind)
    if kind == "math":
        groups = ["zh"] * 32 + ["en"] * 32
        units = np.arange(64) // 2
    else:
        groups = [d for d in NATURAL for _ in range(x["tasks"][d]["n"])]
        units = np.arange(len(groups))

    def credit(d):
        return np.sign(d) * 0.5 + 0.5

    return {
        "accuracy": paired(groups, units, credit(a) - credit(b)),
        "mean_delta": paired(groups, units, a - b),
        "nll": paired(groups, units, np.logaddexp(0, -a) - np.logaddexp(0, -b)),
    }


def contrast(x, y, same_codec):
    domains, docs, chars = design()
    if x["step"] != y["step"]:
        raise ValueError("Unmatched training steps")
    bits = np.array(x["test_row_bits"]) - np.array(y["test_row_bits"])
    result = {"bpc": paired(domains, docs, bits, chars)}
    if not np.isclose(result["bpc"]["all"][0], x["test"]["all"] - y["test"]["all"]):
        raise ValueError("BPC mismatch")
    for k in ("natural", "math"):
        result[k] = task_contrast(x, y, k)
    if same_codec and "resolution" in x:
        if x["case_rows"] != y["case_rows"]:
            raise ValueError("Unmatched resolution probes")
        idx = x["case_rows"]
        result["resolution"] = {
            k: paired(
                domains[idx],
                np.array(docs)[idx],
                [
                    a[k] - b[k]
                    for a, b in zip(x["resolution"], y["resolution"], strict=True)
                ],
            )
            for k in x["resolution"][0]
        }
    return result


def comparisons(reports):
    result = {}
    for seed in SEEDS:
        for stage, step in (("main", 300), ("main", 750), ("packed", 682)):
            run = {job.arm: job for job in jobs(stage) if job.seed == seed}
            points = {
                arm: reports[j.name]["points"][str(step)] for arm, j in run.items()
            }
            result[f"{stage}-{seed}-{step}"] = {
                key: contrast(points[x], points[y], run[x].codec == run[y].codec)
                for key in (CONTRASTS if stage == "main" else ["B-A"])
                for x, y in [key.split("-")]
            }
    for n in (39, 201, 494):
        a, b = (reports[Job(arm, size=n).name]["points"] for arm in "AB")
        last = str(Job("A", size=n).milestones[-1])
        result[f"scale-{n}-{last}"] = {"B-A": contrast(b[last], a[last], False)}
    return result


def rates(reports):
    result = {}
    for horizon in (300, 750):
        for arm in "AB":
            selected = {}
            for factor in (0.5, 1.0, 2.0):
                job = Job(arm, horizon=horizon, factor=factor)
                selected[f"{job.rate(24):.5f}"] = reports[job.name]["points"][
                    str(horizon)
                ]["dev"]["all"]
            result[f"{arm}-{horizon}"] = {
                "dev": selected,
                "best": min(selected, key=selected.get),
                "long_schedule_at_step": reports[Job(arm).name]["points"][str(horizon)][
                    "dev"
                ]["all"],
            }
    return result


def matched(reports):
    result = {}
    for seed in SEEDS:
        for n in BUDGETS:
            d = {}
            for job in jobs("main"):
                if job.seed != seed:
                    continue
                raw = reports[job.name]
                target = n * flops(100)
                step = round(target / raw["flops_step"])
                point = raw["points"][str(step)]
                d[job.arm] = {
                    "step": step,
                    "dev": point["dev"]["all"],
                    "relative_error": point["flops"] / target - 1,
                }
            result[f"{seed}-{n}"] = d
    return result


def main():
    all_jobs = [
        job
        for stage in ("main", "rates", "scale", "packed", "holdout")
        for job in jobs(stage)
    ]
    raw = {job.name: read(job) for job in all_jobs}
    summary = {job.name: describe(job, raw[job.name]) for job in all_jobs}
    save(
        OUT / "summary.json",
        {
            "runs": summary,
            "rates": rates(raw),
            "compute_matched": matched(raw),
            "holdout": validate(),
        },
    )
    save(OUT / "paired.json", comparisons(raw))
    print(
        len(raw),
        "runs",
        sum(v["steps"] for v in summary.values()),
        "steps",
        round(sum(v["training_seconds"] for v in summary.values())),
        "s",
    )


if __name__ == "__main__":
    main()
