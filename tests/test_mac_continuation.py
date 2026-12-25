import json
import unittest
from collections import Counter

from scripts.mac_codec import BOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_continuation import (
    BPE,
    PREFIX,
    SUFFIX,
    TEST,
    batch,
    examples,
    frozen_pairs,
    prepare,
    summarize,
)


class MacContinuation(unittest.TestCase):
    def test_swap_order_and_target_alignment(self):
        a = (None, {"uni": ([1, 2], [3, 4, 5])})
        b = (None, {"uni": ([6], [7])})
        rows = list(examples([("en", a, b)], "uni"))
        self.assertEqual(
            rows,
            [
                ([1, 2], [3, 4, 5]),
                ([1, 2], [7]),
                ([6], [3, 4, 5]),
                ([6], [7]),
            ],
        )
        rows += [([], [8]), ([9] * PREFIX, [10] * SUFFIX)]
        inputs, positions, targets = batch(rows)
        for i, (p, s) in enumerate(rows):
            n = len(p) + len(s)
            self.assertEqual(inputs[i, :n].tolist(), [BOS, *p, *s[:-1]])
            self.assertTrue((inputs[i, n:] == PAD).all())
            self.assertEqual(positions[i, : len(s)].tolist(), list(range(len(p), n)))
            self.assertEqual(targets[i, : len(s)].tolist(), s)
            self.assertTrue((targets[i, len(s) :] == PAD).all())

    def test_pooled_margin_and_empty_prefix(self):
        pairs = [(d, None, None) for d in ("en", "zh", "zh")]
        scores = [-1, -3, -4, -2, -5, -2, -1, -4, -5, -6, -5, -6]
        result = summarize(pairs, scores)
        self.assertEqual([r["delta"] for r in result["raw"]], [4, -6, 0])
        self.assertEqual(result["summary"]["zh"]["accuracy"], 0.25)
        self.assertEqual(result["summary"]["all"]["accuracy"], 0.5)
        self.assertAlmostEqual(result["summary"]["all"]["mean_delta"], -2 / 3)
        control = summarize(pairs, [-18, -21, -18, -21] * 3)
        self.assertEqual(control["summary"]["all"]["ties"], 3)
        self.assertEqual(control["summary"]["all"]["accuracy"], 0.5)

    def test_repeated_document_rejected(self):
        row = {"id": "doc", "domain": "zh", "text": ""}
        with self.assertRaisesRegex(ValueError, "Repeated document"):
            prepare([row, row], None)

    @unittest.skipUnless(TEST.is_file() and BPE.is_file(), "Local Mac data unavailable")
    def test_frozen_pairs_recover_the_same_unicode_windows(self):
        pairs = frozen_pairs()
        self.assertEqual(pairs, frozen_pairs())
        self.assertEqual(
            Counter(d for d, _, _ in pairs), {"zh": 57, "en": 31, "code": 8}
        )
        docs = {r["id"]: r for r in map(json.loads, TEST.read_bytes().splitlines())}
        bpe = ByteBPE(BPE)
        for domain, a, b in pairs:
            for meta, ids in (a, b):
                doc = docs.pop(meta["id"])
                self.assertEqual(domain, doc["domain"])
                start, cut, end = meta["span"]
                text = doc["text"]
                for i, raw in enumerate((text[start:cut], text[cut:end])):
                    self.assertEqual(TOKENIZER.decode(ids["uni"][i]), raw)
                    self.assertEqual(bpe.decode_bytes(ids["bpe"][i]), raw.encode())
                    for codec in ids:
                        self.assertLessEqual(len(ids[codec][i]), (PREFIX, SUFFIX)[i])
