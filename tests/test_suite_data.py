"""Check input-only refinements without loading MLX."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.mac_codec import BOS, EOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_natural import BPE, RUN, digest, pad
from scripts.suite_data import load, refine


class SuiteDataTests(unittest.TestCase):
    def test_first_last_and_exact_fit(self):
        word = TOKENIZER.encode("新西兰")
        chars = [TOKENIZER.encode(c)[0] for c in "新西兰"]
        one = TOKENIZER.encode("。")
        fallback = TOKENIZER.encode("𠮷")
        rows = [word + fallback, one * 124 + word, one * 125 + word, fallback]
        original = np.array([pad(row) for row in rows], np.int32)
        raw = {"uni": original.copy(), "domain": np.array(["zh"] * 4)}
        x, y, report = refine(raw, "uni", 71)
        np.testing.assert_array_equal(raw["uni"], original)
        self.assertEqual(x[0, :7].tolist(), [BOS, *chars, *fallback, EOS])
        self.assertEqual(y[0, :6].tolist(), [*word, PAD, PAD, *fallback, EOS])
        self.assertEqual(x[1].tolist(), [BOS, *one * 124, *chars])
        self.assertEqual(y[1].tolist(), [*one * 124, *word, PAD, PAD, EOS])
        np.testing.assert_array_equal(x[2:], original[2:, :-1])
        np.testing.assert_array_equal(y[2:], original[2:, 1:])
        self.assertEqual(report["zh"]["eligible_rows"], 3)
        self.assertEqual(report["all"]["expanded_rows"], 2)
        self.assertEqual(report["all"]["added_positions"], 4)
        json.dumps(report, allow_nan=False)

    @unittest.skipUnless(BPE.exists() and (RUN / "train.npz").exists(), "Local windows")
    def test_frozen_training_streams(self):
        raw = load("train")
        bpe = ByteBPE(BPE)
        for codec, decode, expected in (
            ("uni", TOKENIZER.decode, 4070),
            ("bpe", bpe.decode_bytes, 5744),
        ):
            x, y, report = refine(raw, codec, 71)
            self.assertEqual(report["all"]["expanded_rows"], expected)
            for matrix in (x, y):
                self.assertEqual(matrix.shape, (6000, 128))
                self.assertEqual(matrix.dtype, np.int32)
            for row, inputs, labels in zip(raw[codec], x, y, strict=True):
                self.assertEqual(
                    decode(inputs[inputs < BOS].tolist()),
                    decode(row[row < BOS].tolist()),
                )
                self.assertEqual(
                    labels[labels != PAD].tolist(), row[1:][row[1:] != PAD].tolist()
                )

    @unittest.skipUnless(BPE.exists() and (RUN / "dev.npz").exists(), "Local windows")
    def test_rejects_changed_sources_and_arrays(self):
        for name in ("dev-sources.json", "dev.npz"):
            with (
                patch(
                    "scripts.suite_data.digest",
                    side_effect=lambda p, name=name: (
                        "changed" if p.name == name else digest(p)
                    ),
                ),
                self.assertRaisesRegex(ValueError, name),
            ):
                load("dev")
