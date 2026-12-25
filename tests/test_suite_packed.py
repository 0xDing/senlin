"""CPU checks for the dense equal-update control."""

import json
import unittest

import numpy as np

from scripts.mac_codec import BOS, EOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_natural import BPE, RUN
from scripts.suite_data import load
from scripts.suite_packed import _prefix, prepare


class PackedTests(unittest.TestCase):
    def test_incomplete_fallback(self):
        ids = TOKENIZER.encode("a𠮷")
        self.assertEqual(_prefix("uni", ids[:-1]), (1, 1, 0))
        self.assertEqual(_prefix("uni", ids), (2, 0, 0))

    @unittest.skipUnless(BPE.exists(), "Frozen ByteBPE required")
    def test_incomplete_utf8(self):
        bpe = ByteBPE(BPE)
        ids = [bpe.pieces.index(bytes([b])) for b in "a𠮷".encode()]
        self.assertEqual(_prefix("bpe", ids[:-1]), (1, 0, 3))
        self.assertEqual(_prefix("bpe", ids), (2, 0, 0))

    @unittest.skipUnless(BPE.exists() and (RUN / "train.npz").exists(), "Local windows")
    def test_packed_prefix_preserves_every_pair(self):
        raw = load("train")
        for codec, chars, steps, joins in (
            ("uni", 2276911, 736, 5519),
            ("bpe", 2452958, 683, 5945),
        ):
            x, y, stats = prepare(codec)
            json.dumps(stats, allow_nan=False)
            self.assertEqual(stats["steps"], 682)
            self.assertEqual(stats["steps_to_exhaust"], steps)
            self.assertEqual(stats["cross_document_joins"], joins)
            self.assertEqual(stats["train_chars"], chars)
            self.assertEqual(sum(stats["domain_chars"].values()), chars)
            self.assertEqual(
                stats["trailing_utf8_bytes"] + stats["trailing_fallback_ids"], 0
            )
            self.assertEqual(stats["complete_windows"], (y == EOS).sum())
            self.assertEqual(stats["window_joins"], (x[:, 1:] == BOS).sum())
            self.assertEqual(
                stats["blocks_with_multiple_windows"],
                (x[:, 1:] == BOS).any(axis=1).sum(),
            )
            for batch in (x, y):
                self.assertEqual(batch.shape, (682 * 8, 128))
                self.assertEqual(batch.dtype, np.int32)
                self.assertFalse((batch == PAD).any())
            windows = (row[row != PAD] for row in raw[codec])
            pairs = np.concatenate([np.stack((r[:-1], r[1:]), axis=1) for r in windows])
            np.testing.assert_array_equal(
                pairs[: x.size], np.stack((x.ravel(), y.ravel()), axis=1)
            )
            self.assertEqual(stats["unused_targets"], len(pairs) - x.size)
