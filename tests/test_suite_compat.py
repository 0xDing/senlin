import json
import unittest
from pathlib import Path

from scripts.suite_compat import _RENAME, matches_record

ROOT = Path(__file__).resolve().parents[1] / "results/compute/mac-suite"


class RenameTests(unittest.TestCase):
    def test_frozen_recipe_requires_both_reviewed_changes(self):
        old = json.loads((ROOT / "100-A-71-750-1.json").read_bytes())["recipe"]
        code = dict(old["code"])
        for k in ("suite_train", "mac_codec"):
            code[k] = _RENAME[k][1]
        current = {**old, "code": code}
        self.assertTrue(matches_record(old, current))
        self.assertFalse(matches_record(old, {**current, "data": "changed"}))
        for name in code:
            changed = {**current, "code": {**code, name: "unknown"}}
            self.assertFalse(matches_record(old, changed))

    def test_frozen_prediction_requires_identical_values(self):
        old = json.loads((ROOT / "forecast.json").read_bytes())
        current = {**old, "script_sha256": _RENAME["suite_forecast"][1]}
        self.assertTrue(matches_record(old, current))
        self.assertFalse(matches_record(old, {**current, "predicted": {}}))
        self.assertFalse(matches_record(old, {**current, "script_sha256": "unknown"}))
