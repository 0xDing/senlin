"""The frozen Mac data must survive changes to the training interface."""

import unittest

from senlin_tokenizer_rs import Tokenizer

from scripts.mac_codec import ASK, BOS, EOS, PAD, TOKENIZER, ByteBPE, V
from scripts.mac_natural import BPE, WIDTH, pad, paired


class MacCodecTests(unittest.TestCase):
    def test_rust_batch_matches_checkpoint_layout(self):
        self.assertIsInstance(TOKENIZER, Tokenizer)
        self.assertEqual(
            (BOS, EOS, PAD, ASK, V), (129732, 129733, 129734, 129735, 129736)
        )
        self.assertGreater(TOKENIZER.model_vocab_size, V)
        texts = ["新西兰", "New Zealand", "𠮷\r\n", "a += 1"]
        batch = TOKENIZER.encode_batch(
            texts, add_special_tokens=True, padding="max_length", max_length=WIDTH
        )
        self.assertEqual(batch["input_ids"], [pad(TOKENIZER.encode(s)) for s in texts])

    @unittest.skipUnless(BPE.is_file(), "Local BPE vocabulary unavailable")
    def test_bpe_and_unigram_share_the_same_raw_prefix(self):
        bpe = ByteBPE(BPE)
        text = "𠮷\x00新西兰\r\nNew Zealand 🥝" * 32
        prefix, u, b = paired(text, TOKENIZER, bpe)
        self.assertTrue(text.startswith(prefix) and len(prefix) < len(text))
        self.assertEqual(TOKENIZER.decode(u), prefix)
        self.assertEqual(bpe.decode_bytes(b), prefix.encode())
        self.assertEqual(len(pad(u)), WIDTH)
        self.assertEqual(len(pad(b)), WIDTH)
