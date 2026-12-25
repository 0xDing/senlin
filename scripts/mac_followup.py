"""Paired contrasts for the local GPU follow-up. Each seed uses the same held-out units."""

import json
from collections import defaultdict

import numpy as np

from scripts.mac_codec import ROOT
from scripts.mac_natural import RUN, digest

OUT = ROOT / "results/compute/mac-followup"
PILOT = OUT.parent / "mac"
SEEDS = (71, 173)


def load(path):
    return json.loads(path.read_bytes())


def paired(domains, units, numerator, denominator=None):
    """Keep resampled clusters intact within domain. Reuse draws for each contrast."""
    y = np.asarray(numerator, dtype=float)
    x = np.ones(len(y)) if denominator is None else np.asarray(denominator, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Invalid paired observations")
    groups = defaultdict(lambda: defaultdict(list))
    for i, (domain, key, _) in enumerate(zip(domains, units, y, strict=True)):
        groups[domain][key].append(i)
    rng = np.random.default_rng(81031)
    totals = np.zeros((5000, 2))
    out = {}

    def interval(v, draws):
        return [
            float(v[0] / v[1]),
            *np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist(),
        ]

    for d, clusters in groups.items():
        values = np.array([(y[idx].sum(), x[idx].sum()) for idx in clusters.values()])
        n = len(values)
        weights = rng.multinomial(n, np.ones(n) / n, 5000)
        draws = weights @ values
        totals += draws
        out[str(d)] = interval(values.sum(0), draws)
    out["all"] = interval((y.sum(), x.sum()), totals)
    return out


def contrasts(data):
    return {
        "S-B": data["S"] - data["B"],
        "D-A": data["D"] - data["A"],
        "B-A": data["B"] - data["A"],
        "S-A": data["S"] - data["A"],
        "S-D": data["S"] - data["D"],
        "interaction": (data["S"] - data["B"]) - (data["D"] - data["A"]),
    }


def checkpoint(arm, seed):
    return f"ntp-{arm}-{seed}-300x8"


def refinement_stats(groups, units, rows):
    # Only compare next-ID changes within a given codec, keeping the target fixed.
    metrics = (
        "cost_bits",
        "match_margin",
        "correct",
        "refine_tv",
        "replace_tv",
        "replace_refined_tv",
    )
    result = {}
    for key in metrics:
        v = {a: np.array([r[key] for r in seq]) for a, seq in rows.items()}
        delta = {"S-B": v["S"] - v["B"], "D-A": v["D"] - v["A"]}
        result[key] = {
            k: paired(groups, units, values) for k, values in {**v, **delta}.items()
        }
    return result


def followup():
    manifest = load(PILOT.parent / "mac-data.json")
    if (
        digest(RUN / "test-sources.json")
        != manifest["splits"]["test"]["sources_sha256"]
    ):
        raise ValueError("Source list changed")
    sources = load(RUN / "test-sources.json")
    with np.load(RUN / "test.npz") as split:
        domains, chars = split["domain"], split["chars"]
    docs = [r[0] for r in sources]
    assert all(size == c for (_, _, size), c in zip(sources, chars, strict=True))
    report = {
        "method": "Estimate and 2.5/97.5 percentiles of 5000 paired within-domain cluster resamples. NTP and refinement cluster by source document, continuation by document pair. Same data reused across seeds, not independent. Interaction is (S-B)-(D-A). Use absolute differences. No multiple-testing correction.",
        "ntp": {},
        "continuation": {},
    }
    for seed in SEEDS:
        raw = {a: load(PILOT / (checkpoint(a, seed) + ".json")) for a in "ADBS"}
        if any(
            (r["seed"], r["arm"], r["train_chars"], r["steps"], r["batch"])
            != (seed, a, int(raw["A"]["train_chars"]), 300, 8)
            for a, r in raw.items()
        ):
            raise ValueError("Unmatched runs")
        values = {a: np.array(r["test_row_bits"]) for a, r in raw.items()}
        for a, value in values.items():
            assert np.isclose(value.sum() / chars.sum(), raw[a]["test"]["all"])
        report["ntp"][seed] = {
            k: paired(domains, docs, v, chars) for k, v in contrasts(values).items()
        }
    continuation = load(OUT / "continuation.json")
    pair_domains = [p["domain"] for p in continuation["pairs"]]
    for seed in SEEDS:
        values = {
            a: np.array(
                [r["credit"] for r in continuation["runs"][checkpoint(a, seed)]["raw"]]
            )
            for a in "ADBS"
        }
        report["continuation"][seed] = {
            k: paired(pair_domains, range(len(v)), v)
            for k, v in contrasts(values).items()
        }

    if (OUT / "resolution.json").exists():
        panel = load(OUT / "resolution.json")
        units = [docs[c["row"]] for c in panel["cases"]]
        groups = [c["domain"] for c in panel["cases"]]
        report["resolution"] = {}
        for seed in SEEDS:
            report["resolution"][seed] = refinement_stats(
                groups,
                units,
                {a: panel["runs"][checkpoint(a, seed)]["raw"] for a in "ADBS"},
            )
    if (OUT / "raw-speed.json").exists():
        timings = load(OUT / "raw-speed.json")
        report["elapsed_ratios"] = {}
        for length in ("short", "long"):
            rows = [
                r for r in timings["rows"] if r["length"] == length and not r["warmup"]
            ]
            assert len(rows) == 18 and len({r["doc"] for r in rows}) == 18

            def ratios(a, b, rows=rows):
                return paired(
                    [r["domain"] for r in rows],
                    [r["doc"] for r in rows],
                    [r["seconds"][a] for r in rows],
                    [r["seconds"][b] for r in rows],
                )

            report["elapsed_ratios"][length] = {
                a + "/" + b: ratios(a, b)
                for a, b in [
                    ("B", "A"),
                    ("S", "B"),
                    ("S", "A"),
                    ("B_skip", "A"),
                    ("A_skip", "A"),
                    ("B_skip", "B"),
                    ("B_skip", "A_skip"),
                ]
            }
    if all(
        (OUT / "extension" / f"{a}-{s}.json").exists() for a in "ADBS" for s in SEEDS
    ):
        if "resolution" not in report:
            raise ValueError("Missing base resolution panel")
        report["extension"] = {}
        for seed in SEEDS:
            later = {a: load(OUT / "extension" / f"{a}-{seed}.json") for a in "ADBS"}
            earlier = {a: load(PILOT / (checkpoint(a, seed) + ".json")) for a in "ADBS"}
            late = contrasts(
                {a: np.array(r["test_row_bits"]) for a, r in later.items()}
            )
            early = contrasts(
                {a: np.array(r["test_row_bits"]) for a, r in earlier.items()}
            )
            credit = {
                a: np.array([r["credit"] for r in rec["continuation"]["raw"]])
                for a, rec in later.items()
            }
            change = refinement_stats(
                groups, units, {a: r["resolution"] for a, r in later.items()}
            )
            report["extension"][seed] = {
                "ntp": {k: paired(domains, docs, v, chars) for k, v in late.items()},
                "gap_change_from_300": {
                    k: paired(domains, docs, v - early[k], chars)
                    for k, v in late.items()
                },
                "continuation": {
                    k: paired(pair_domains, range(len(v)), v)
                    for k, v in contrasts(credit).items()
                },
                "resolution": change,
            }
    return report


if __name__ == "__main__":
    report = followup()
    for name in ("ntp", "continuation", "elapsed_ratios"):
        for key, values in report.get(name, {}).items():
            print(name, key)
            for k, v in values.items():
                print(k, np.round(v["all"], 5))
    (OUT / "paired.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
