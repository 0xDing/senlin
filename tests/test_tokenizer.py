"""Contract of the standalone text codec, independent of all training artifacts."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from senlin_tokenizer import Tokenizer


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Tokenizer()

    def test_flat_ids_are_self_contained(self):
        for text in (
            "",
            "新西兰",
            "A\ra\nＡ\r\n",
            "e\u0301 é",
            "안녕하세요 ไทย भारत مرحبا",
            "\x00\ufffd\ufeff\U0010ffff\ue000",
            "𠮷🌏👩🏽\u200d💻",
            "def f(a):\n    return a",
        ):
            ids = self.t.encode(text)
            self.assertIsInstance(ids, list)
            self.assertTrue(
                all(type(i) is int and 0 <= i < self.t.vocab_size for i in ids)
            )
            self.assertEqual(self.t.decode(json.loads(json.dumps(ids))), text)
        self.assertNotEqual(self.t.encode("é"), self.t.encode("e\u0301"))
        self.assertNotEqual(self.t.encode("abc"), self.t.encode("ABC"))

    def test_unit_and_piece_ids(self):
        self.assertEqual(self.t.vocab_size, 129732)
        self.assertEqual(self.t.encode("森林"), [56556])
        self.assertEqual(self.t.decode([17531, 17390]), "森林")
        self.assertEqual(self.t.encode("新西兰"), [83297])
        self.assertEqual(self.t.decode(iter([17165, 20666, 14872])), "新西兰")
        for char in "叽喳浃嗨羸詫汉ก한अعΩש𐀀🌏\x00\u200f\u0301":
            self.assertEqual(len(self.t.encode(char)), 1)
        self.assertEqual(self.t.encode("𠮷"), [130, 2039])
        self.assertEqual(self.t.encode("\U0010ffff"), [1087, 2111])
        self.assertEqual(self.t.decode([83297, 130, 2039, 51540]), "新西兰𠮷🌏")

    def test_surface_boundaries(self):
        def pieces(text):
            return [self.t.decode([i]) for i in self.t.encode(text)]

        self.assertEqual(pieces("New Zealand"), ["New", " Zealand"])
        self.assertEqual(pieces("研究生命起源"), ["研究", "生命", "起源"])
        for text in ("went walking.", "r2d2", "數量12，3.5", "a+=b"):
            for piece in pieces(text):
                stripped = piece.strip()
                self.assertTrue(
                    stripped.isalpha()
                    or stripped.isnumeric()
                    or not any(c.isalnum() for c in stripped)
                )

    def test_concatenated_paths(self):
        parts = ["", " a", "𠮷", "新西", "兰", "𠮷🌏", "\r", "\n"]
        stream = (i for text in parts for i in self.t.encode(text))
        self.assertEqual(self.t.decode(stream), "".join(parts))

    def test_invalid_streams(self):
        for seq in (
            [-1],
            [self.t.vocab_size],
            [True],
            [1.0],
            ["1"],
            [0],
            [1087],
            [1088],
            [2111],
            [0, 2112],
            [17, 0],
            [130, False],
            [130, 1088.0],
            [130, 2039, 1088],
            [0xD800 >> 10, 1088],
            [0xDFFF >> 10, 2111],
        ):
            with self.assertRaises(ValueError):
                self.t.decode(seq)
        for bad in ("\ud800", "\udfff"):
            with self.assertRaises(ValueError):
                self.t.encode(bad)

    def test_cli_in_stdlib_only_process(self):
        env = dict(
            os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")
        )
        cmd = [sys.executable, "-S", "-m", "senlin_tokenizer"]
        help_text = subprocess.check_output(cmd + ["--help"], env=env).decode()
        for term in ("generate", "--copy", "model", "train", "completion"):
            self.assertNotIn(term, help_text)
        raw = "\ufeff新西兰\r\né\x00🌏".encode()
        encoded = subprocess.check_output(cmd, input=raw, env=env)
        self.assertIsInstance(json.loads(encoded), list)
        self.assertEqual(
            subprocess.check_output(cmd + ["--decode"], input=encoded, env=env), raw
        )
