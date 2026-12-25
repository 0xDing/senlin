"""Post hoc run-to-run variability and transfer to pieces never explicitly expanded."""

import json
import shutil

import mlx.core as mx
import numpy as np

from scripts import suite_train as train
from scripts.mac_codec import BOS, PAD
from scripts.mac_followup import paired
from scripts.mac_train import save
from scripts.suite_data import load, refine
from scripts.suite_report import compact, contrast, design
from scripts.suite_train import OUT, RUN, SEEDS, Job


def endpoint(folder, arm, seed):
    report = json.loads((folder / f"{Job(arm, seed).name}.json").read_bytes())
    return report["points"]["750"]


def exposure(seed, codec):
    _, y, report = refine(load("train"), codec, seed)
    # Every explicit refinement leaves the intact target then at least one PAD.
    ids = y[:, :-1][(y[:, :-1] < BOS) & (y[:, 1:] == PAD)]
    if len(ids) != report["all"]["expanded_rows"]:
        raise ValueError("Refinement count mismatch")
    cases = [m for m, _ in train.cases()]
    seen = np.isin([m[codec][0] for m in cases], ids)
    idx = np.array([m["row"] for m in cases])
    domains, docs, _ = design()
    result = {"unique_expanded_ids": len(set(ids))}
    for arm in "BS" if codec == "uni" else "AD":
        base = endpoint(OUT, arm, seed)
        more = endpoint(OUT, arm + "R", seed)
        if not base["case_rows"] == more["case_rows"] == idx.tolist():
            raise ValueError("Probe positions changed")
        scores = {}
        for name, mask in (("expanded", seen), ("other", ~seen)):
            rows = idx[mask]
            stats = {"n": len(rows)}
            for key in (
                "whole_bits",
                "refined_bits",
                "cost_bits",
                "correct",
                "match_margin",
            ):
                delta = np.array(
                    [
                        a[key] - b[key]
                        for a, b in zip(
                            more["resolution"], base["resolution"], strict=True
                        )
                    ]
                )
                stats[key] = paired(domains[rows], np.array(docs)[rows], delta[mask])[
                    "all"
                ]
            scores[name] = stats
        result[arm + "R-" + arm] = scores
    return result


def bpe_controls():
    results = {}
    for seed in SEEDS:
        for arm in ("AR", "DR"):
            train.run(Job(arm, seed))
            mx.clear_cache()
        points = {
            arm: endpoint(OUT, arm, seed)
            for arm in ("A", "AR", "D", "DR", "B", "BR", "S", "SR")
        }
        changes = {}
        for name in ("AR-A", "DR-D", "BR-AR", "SR-DR", "BR-A", "SR-A", "SR-D"):
            x, y = name.split("-")
            changes[name] = contrast(points[x], points[y], Job(x).codec == Job(y).codec)
        results[seed] = {
            "scores": {a: compact(p) for a, p in points.items()},
            "paired": changes,
        }
    return results


def main():
    controls = bpe_controls()
    out = OUT / "repeat"
    out.mkdir(exist_ok=True)
    train.OUT = out
    train.RUN = RUN / "repeat"
    train.RUN.mkdir(exist_ok=True)
    shutil.copyfile(OUT / "protocol.md", out / "protocol.md")
    results = {}
    for a in ("B", "S", "BR", "SR"):
        train.run(Job(a))
        mx.clear_cache()
        first, second = endpoint(OUT, a, 71), endpoint(out, a, 71)
        left, right = [
            json.loads((d / f"{Job(a).name}.json").read_bytes()) for d in (OUT, out)
        ]
        if any(left[key] != right[key] for key in ("recipe", "rates", "data")):
            raise ValueError("Unmatched repeat")
        results[a] = {
            "first_different_loss_step": next(
                (
                    i
                    for i, (x, y) in enumerate(
                        zip(left["loss"], right["loss"], strict=True), 1
                    )
                    if x != y
                ),
                None,
            ),
            "first": compact(first),
            "repeat": compact(second),
            "change": contrast(second, first, True),
        }
    save(
        OUT / "checks.json",
        {
            "repeat": results,
            "repeat_paired": {
                a + "R-" + a: contrast(
                    endpoint(out, a + "R", 71), endpoint(out, a, 71), True
                )
                for a in ("B", "S")
            },
            "exposure": {
                s: {codec: exposure(s, codec) for codec in ("uni", "bpe")}
                for s in SEEDS
            },
            "controls": controls,
        },
    )


if __name__ == "__main__":
    main()
