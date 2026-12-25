"""Freeze an extrapolation of B minus A before observing the 494M trajectory."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.mac_natural import digest
from scripts.mac_train import save
from scripts.suite_compat import matches_record
from scripts.suite_train import BUDGETS, OUT, RUN, SHAPES, Job, V, flops, recipe

FORECAST = OUT / "forecast.json"


def point(job, n):
    return round(n * flops(100) / flops(job.size))


def read(job):
    path = OUT / (job.name + ".json")
    data = json.loads(path.read_bytes())
    if (
        not matches_record(data["recipe"], recipe(job))
        or len(data["seconds"]) != job.milestones[-1]
    ):
        raise ValueError(f"Missing or incompatible run {job.name}")
    return data


def records(size):
    a, b = (read(Job(arm, size=size)) for arm in "AB")
    if a["params"] != b["params"]:
        raise ValueError("Unmatched models")
    results = {}
    for budget in BUDGETS:
        step = point(Job("A", size=size), budget)
        if step > len(a["seconds"]):
            continue
        left, right = (r["points"][str(step)] for r in (a, b))
        results[str(budget)] = {
            "steps": step,
            "params": a["params"],
            "flops": left["flops"],
            "relative_budget_error": left["flops"] / (budget * flops(100)) - 1,
            "dev_A": left["dev"]["all"],
            "dev_B": right["dev"]["all"],
            "gap": right["dev"]["all"] - left["dev"]["all"],
        }
    return results


def extrapolate(points, target):
    sizes = np.log([row["params"] for row in points])
    gaps = np.array([row["gap"] for row in points])
    slope, intercept = np.polyfit(sizes, gaps, 1)
    return {
        "log_linear": float(intercept + slope * math.log(target)),
        "carry_201": float(gaps[-1]),
    }


def predictions():
    inputs = {str(n): records(n) for n in (39, 100, 201)}
    predicted = {}
    # Embedding plus final norm, QKVO and SwiGLU weights plus two norms per block.
    d, depth = SHAPES[494]
    target = (V + 1) * d + depth * (43 * d * d // 4 + 2 * d)
    for n in map(str, BUDGETS):
        points = [r[n] for r in inputs.values() if n in r]
        predicted[n] = extrapolate(points, target)
    return {
        "target_params": target,
        "metric": "71 dev BPC gap B-A at equal nominal compute. OLS on log(parameter count) vs copying the nearest smaller model. Compare absolute errors without refitting.",
        "inputs": inputs,
        "predicted": predicted,
        "script_sha256": digest(Path(__file__)),
    }


def register():
    proposal = predictions()
    if FORECAST.exists():
        old = json.loads(FORECAST.read_bytes())
        old.pop("registered_utc")
        if not matches_record(old, proposal):
            raise ValueError("Frozen inputs or forecast changed")
        return
    if any(next(folder.glob("494-*"), None) for folder in (RUN, OUT)):
        raise ValueError("Cannot register after training the holdout")
    proposal["registered_utc"] = datetime.now(UTC).isoformat()
    save(FORECAST, proposal)
    print("Forecast registered", proposal["predicted"])


def validate():
    previous = json.loads(FORECAST.read_bytes())
    previous.pop("registered_utc")
    if not matches_record(previous, predictions()):
        raise ValueError("Unmatched prediction")
    observed = records(494)
    errors = {}
    for budget, row in observed.items():
        if row["params"] != previous["target_params"]:
            raise ValueError("Wrong target")
        errors[budget] = {
            key: abs(row["gap"] - value)
            for key, value in previous["predicted"][budget].items()
        }
    return {
        "actual": observed,
        "absolute_errors": errors,
        "forecast_sha256": digest(FORECAST),
    }


if __name__ == "__main__":
    register()
