import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from scripts import suite_tasks as tasks
from scripts.mac_continuation import TEST


class SuiteTasks(unittest.TestCase):
    def test_arithmetic_balance(self):
        rows = list(tasks.arithmetic())
        self.assertEqual(len(rows), 64)
        self.assertEqual(rows, list(tasks.arithmetic()))
        for i, (prompt, answers, gold) in enumerate(rows):
            title = "计算：" if i < 32 else "Compute "
            self.assertTrue(prompt.startswith(title))
            a, op, b, eq = prompt.removeprefix(title).split()
            self.assertEqual(eq, "=")
            result = int(a) + int(b) if op == "+" else int(a) - int(b)
            self.assertEqual(str(result), answers[gold])
            self.assertEqual(abs(int(answers[1 - gold]) - result), 1)
            self.assertEqual(list(map(len, answers)), [2, 2])
            self.assertEqual(rows[i ^ 1][1:], (answers, 1 - gold))

    @unittest.skipUnless(
        TEST.is_file() and tasks.BPE.is_file(), "Local Mac data unavailable"
    )
    def test_paired_inputs(self):
        panel = tasks.prepare()
        self.assertIs(panel, tasks.prepare())
        for codec, tok in (("uni", tasks.TOKENIZER), ("bpe", tasks.ByteBPE(tasks.BPE))):
            domains, rows, (x, pos, choices, gold) = panel[codec]
            self.assertEqual(len(domains), 96)
            self.assertEqual(len(rows), 384)
            for i, (prompt, answers, correct) in enumerate(tasks.arithmetic()):
                self.assertEqual(gold[i], correct)
                for choice, answer in zip(choices[i], answers, strict=True):
                    self.assertEqual(
                        [*x[i, : pos[i] + 1], choice],
                        [tasks.BOS, *tok.encode(prompt + answer)],
                    )

    def test_choice_metrics(self):
        panel = {"uni": (["zh", "en", "code"], [], (np.array([0, 1]),))}
        scores = [-1, -2, -4, -3, -1, -2, -1, -2, -3, -2, -1, -2]
        with (
            patch.object(tasks, "score", return_value=scores),
            patch.object(tasks, "math_logits", return_value=np.array([[2, 1], [2, 1]])),
        ):
            result = tasks.evaluate(None, "uni", panel)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["zh"]["deltas"], [2])
        self.assertEqual(result["code"]["accuracy"], 0)
        self.assertEqual(result["en"]["ties"], 1)
        self.assertAlmostEqual(result["en"]["nll"], math.log(2))
        self.assertEqual(result["math"]["deltas"], [1, -1])
        self.assertEqual(result["math"]["accuracy"], 0.5)
        self.assertAlmostEqual(result["math"]["nll"], math.log1p(math.exp(-1)) + 0.5)
