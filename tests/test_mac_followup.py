import unittest

import numpy as np

from scripts.mac_codec import BOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_followup import contrasts, paired
from scripts.mac_natural import BPE, RUN
from scripts.mac_resolution import prepare


class FollowupTests(unittest.TestCase):
    def test_paired_resampling_preserves_clusters_and_raw_denominators(self):
        # Only one source per domain, so the ratio must be constant across draws.
        r = paired(["zh", "zh", "en"], ["z", "z", "e"], [2, 4, 2], [2, 1, 5])
        self.assertEqual(r["zh"], [2.0] * 3)
        self.assertEqual(r["all"], [1.0] * 3)
        self.assertEqual(contrasts({"S": 2, "B": 4, "A": 5, "D": 3})["interaction"], 0)
        with self.assertRaises(ValueError):
            paired(["zh"], ["z"], [np.inf])

    @unittest.skipUnless(
        BPE.exists() and (RUN / "test.npz").exists(), "Local corpus required"
    )
    def test_resolution_only_changes_the_last_piece(self):
        bpe = ByteBPE(BPE)
        with np.load(RUN / "test.npz") as f:
            raw = dict(f)
        cases = prepare(raw, bpe)
        self.assertEqual(len(cases), 382)
        for meta, states in cases:
            for name, (seqs, target) in states.items():
                whole, other, fine, swapped = seqs
                self.assertLessEqual(len(fine), 128)
                self.assertEqual(whole[0], BOS)
                self.assertEqual(fine[-1], swapped[-1])
                self.assertEqual(len(fine), len(swapped))
                self.assertEqual(
                    sum(a != b for a, b in zip(fine, swapped, strict=True)), 1
                )
                original = raw[name][meta["row"]]
                self.assertEqual(whole, original[: len(whole)].tolist())
                self.assertEqual(target, original[len(whole)])
                self.assertLess(target, BOS)
                decode = TOKENIZER.decode if name == "uni" else bpe.decode_bytes
                self.assertEqual(decode(whole[1:]), decode(fine[1:]))
                self.assertEqual(decode(other[1:]), decode(swapped[1:]))
                self.assertNotEqual(whole, other)

    @unittest.skipUnless(BPE.exists(), "Local BPE required")
    def test_training_width_before_and_after_compaction(self):
        import mlx.core as mx

        from scripts.mac_raw_speed import encode

        bpe = ByteBPE(BPE)
        with mx.stream(mx.cpu):
            for text in ("𠮷", "新西兰 New Zealand " * 37, "abc_1 " * 83):
                counts, arrays = encode(text, bpe)
                for name, seq in arrays.items():
                    t = seq.shape[1] - 1
                    self.assertEqual(t % 16, 0)
                    self.assertEqual((3 * t // 4) % 16, 0)
                    self.assertLess(t - counts[name] - 1, 64)
                    ids = seq[0].tolist()
                    self.assertEqual(ids[0], BOS)
                    self.assertEqual(
                        ids[1 + counts[name]], TOKENIZER.special_tokens["eos"]
                    )
                    self.assertTrue(all(x == PAD for x in ids[counts[name] + 2 :]))

    def test_extended_control_rows_have_no_character_residual(self):
        import mlx.core as mx

        from scripts.mac_model import LM

        with mx.stream(mx.cpu):
            model = LM("S", vocab_size=TOKENIZER.model_vocab_size)
            controls = mx.array(list(TOKENIZER.special_tokens.values()))
            np.testing.assert_array_equal(np.array(model._chars[controls]), PAD)
            np.testing.assert_array_equal(np.array(model._gain[controls]), 0)
            self.assertEqual(model.embed.weight.shape[0], TOKENIZER.model_vocab_size)
