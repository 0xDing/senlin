import unittest

import numpy as np
from senlin_tokenizer_rs import Tokenizer

from scripts.mac_codec import ASK, BOS, EOS, PAD, V
from scripts.mac_model import spelling, table


class MacTableTests(unittest.TestCase):
    def test_all_multi_rows_deranged_within_length(self):
        raw = table()
        counts = np.arange(V) // 2
        shuffled, lens = spelling("P", counts, 71)
        self.assertTrue(np.array_equal((shuffled != PAD).sum(1), lens))
        multi = lens > 1
        self.assertEqual(int(multi.sum()), 56132)
        np.testing.assert_array_equal(raw[~multi], shuffled[~multi])
        self.assertFalse(np.any((raw[multi] == shuffled[multi]).all(1)))
        self.assertEqual(
            {tuple(x) for x in raw[multi]}, {tuple(x) for x in shuffled[multi]}
        )
        np.testing.assert_array_equal(shuffled, spelling("P", counts, 71)[0])

    def test_complete_scalars_and_reserved(self):
        raw = table()
        t = Tokenizer()
        for word in ("新西兰", "Apple", "256", "265"):
            (token,) = t.encode(word)
            chars = [t.decode([int(c)]) for c in raw[token] if c != PAD]
            self.assertEqual(chars, list(word))
        self.assertTrue((raw[:2112] == PAD).all())
        self.assertTrue((raw[[BOS, EOS, PAD, ASK]] == PAD).all())
