"""Resample held-out source documents; training seeds remain separate."""

import json
from collections import defaultdict

import numpy as np

from scripts.mac_model import OUT, RUN
from scripts.mac_train import load, save


def compute():
    raw = load("test")
    sources = json.loads((RUN / "test-sources.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for i, ((key, _, size), d) in enumerate(zip(sources, raw["domain"], strict=True)):
        assert size == raw["chars"][i]
        groups[str(d)][key].append(i)
    rng = np.random.default_rng(1729)
    weights = {}
    for domain, docs in groups.items():
        weights[domain] = rng.multinomial(
            len(docs), [1 / len(docs)] * len(docs), size=5000
        )

    def diff(rows):
        a, b = 0, 0
        result = {}
        for domain, docs in groups.items():
            stats = np.array(
                [(rows[idx].sum(), raw["chars"][idx].sum()) for idx in docs.values()]
            )
            numerator, denominator = (weights[domain] @ stats).T
            a, b = a + numerator, b + denominator
            result[domain] = [
                float(stats[:, 0].sum() / stats[:, 1].sum()),
                *np.quantile(numerator / denominator, [0.025, 0.975]).tolist(),
            ]
        result["all"] = [
            float(rows.sum() / raw["chars"].sum()),
            *np.quantile(a / b, [0.025, 0.975]).tolist(),
        ]
        return result

    def inter(record, when):
        points = list(record["progress"].values())
        return float(
            np.interp(
                when,
                [v["train_seconds"] for v in points],
                [v["dev"]["all"] for v in points],
            )
        )

    by_seed = defaultdict(dict)
    for path in sorted(OUT.glob("ntp-*-300x8.json")):
        rec = json.loads(path.read_text())
        by_seed[rec["seed"]][rec["arm"]] = rec
    report = {
        "metric": "delta bits per Unicode scalar with 2.5/97.5 percentiles from 5000 paired within-domain source document bootstraps, not across seeds. Negative favors left. Equal time dev interpolates four timed points, excludes eval. Timing is observational. Fixed-skip overlapped other GPU work and is excluded from the time interpolation.",
        "documents": {k: len(v) for k, v in groups.items()},
        "seeds": {},
    }
    for seed, records in by_seed.items():
        pairs = {}
        when = min(r["seconds"] for arm, r in records.items() if arm != "fixed")
        for lhs, rhs in [
            ("S", "B"),
            ("S", "P"),
            ("P", "B"),
            ("B", "A"),
            ("S", "A"),
            ("D", "A"),
            ("fixed", "B"),
            ("learned", "B"),
            ("learned", "fixed"),
        ]:
            if lhs not in records or rhs not in records:
                continue
            delta = (
                np.array(records[lhs]["test_row_bits"]) - records[rhs]["test_row_bits"]
            )
            pairs[f"{lhs}-{rhs}"] = diff(delta)
        if {"S", "B", "D", "A"} <= records.keys():
            pairs["interaction"] = diff(
                sum(
                    sign * np.array(records[m]["test_row_bits"])
                    for sign, m in zip((1, -1, -1, 1), "SBDA")
                )
            )
        report["seeds"][seed] = {
            "test": pairs,
            "equal_train_seconds": when,
            "interpolated_dev": {
                m: inter(r, when) for m, r in records.items() if m != "fixed"
            },
        }
        for k, pair in pairs.items():
            print(seed, k, np.round(pair["all"], 5))
    save(OUT / "paired.json", report)


if __name__ == "__main__":
    compute()
