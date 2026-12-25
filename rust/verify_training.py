"""Check the installed wheel on CPU with real attention, gradients and ID replay."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from senlin_tokenizer_rs import Tokenizer

CLI = Path(__file__).resolve().parent / "target/release/senlin-tokenizer-rs"


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.t = Tokenizer()

    def test_vocab_and_cli(self):
        corpus = ["新西兰 Kiwi 新西兰\n", "I like Kiwi 🥝\n"] * 4
        t = Tokenizer.train(iter(corpus), 2600, coverage="observed")
        self.assertLessEqual(t.vocab_size, 2600)
        self.assertLess(len(t.encode("新西兰")), 3)
        extra = t.with_special_tokens(["critic"])
        self.assertEqual(extra.special_tokens["critic"], t.model_vocab_size)
        self.assertNotIn("critic", t.special_tokens)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.json"
            extra.save(file)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            self.assertEqual(extra.fingerprint, digest)
            loaded = Tokenizer.from_file(file, expected_sha256=digest)
            self.assertEqual(loaded.special_tokens, extra.special_tokens)
            with self.assertRaises(ValueError):
                Tokenizer.from_file(file, expected_sha256=t.fingerprint)
            msg = [{"role": "critic", "content": "Kiwi"}]
            reply = loaded.apply_chat_template(msg, supervised_roles=["critic"])
            self.assertEqual(
                reply["loss_mask"],
                [False, False] + [True] * (len(reply["input_ids"]) - 2),
            )

            def cli(text, *args):
                return subprocess.check_output(
                    [CLI, *args], cwd=tmp, input=text.encode()
                ).decode()

            cli(
                "".join(corpus),
                "--train",
                "fit.json",
                "--vocab-size",
                "2600",
                "--coverage",
                "observed",
            )
            codec = Tokenizer.from_file(Path(tmp) / "fit.json")
            original = "\0\r\n新西兰𠮷"
            ids = cli(original, "--vocab", "fit.json")
            self.assertEqual(json.loads(ids), codec.encode(original))
            self.assertEqual(cli(ids, "--vocab", "fit.json", "--decode"), original)

    def test_batch_outputs(self):
        t = self.t
        docs = ["", "新西兰", "𠮷", "Hello\0你好𠮷"]
        raw = list(map(t.encode, docs))
        self.assertEqual(t.encode_batch_ids(iter(docs)), raw)
        self.assertEqual(t.decode_batch(iter(raw)), docs)
        plain = t.encode_batch(docs)
        self.assertEqual(plain["input_ids"], raw)
        flat = t.encode_batch(docs, return_tensors="np")
        for key, array in flat.items():
            ref = plain[key]
            if key not in ("row_offsets", "cu_seqlens"):
                ref = [value for seq in ref for value in seq]
            np.testing.assert_array_equal(array, ref)
        self.assertEqual(flat["row_offsets"][1], 0)
        self.assertEqual(len(flat["cu_seqlens"]), len(docs))
        for side in ("left", "right"):
            opts = {"padding": True, "padding_side": side, "add_special_tokens": True}
            array = t.encode_batch(docs, **opts, return_tensors="np")
            original, ptrs = torch.from_numpy, []

            def capture(a, original=original, ptrs=ptrs):
                tensor = original(a)
                ptrs.append((tensor.data_ptr(), a.ctypes.data))
                return tensor

            with patch.object(torch, "from_numpy", capture):
                batch = t.encode_batch(docs, **opts, return_tensors="pt")
            self.assertEqual(len(ptrs), len(batch))
            self.assertTrue(all(a == b for a, b in ptrs))
            for field in array:
                np.testing.assert_array_equal(batch[field], array[field])
            np.testing.assert_array_equal(batch.causal_mask(), array.causal_mask())
            self.assertEqual(
                t.decode_batch(batch["input_ids"], skip_special_tokens=True), docs
            )
        for rows, width, pad in [
            ([], 0, True),
            (["", ""], 0, True),
            ([], 5, "max_length"),
        ]:
            batch = t.encode_batch(rows, max_length=5, padding=pad, return_tensors="pt")
            self.assertEqual(batch["input_ids"].shape, (len(rows), width))

    def test_truncation(self):
        t = self.t
        for side in ["left", "right"]:
            for n in range(2, 9):
                text = "𠮷新西兰𠮷a"
                b = t.encode_batch(
                    [text],
                    truncation=True,
                    truncation_side=side,
                    padding="max_length",
                    max_length=n,
                    add_special_tokens=True,
                )
                ids = [
                    v
                    for v, valid in zip(b["input_ids"][0], b["attention_mask"][0])
                    if valid
                ]
                self.assertEqual(
                    (ids[0], ids[-1]),
                    (t.special_tokens["bos"], t.special_tokens["eos"]),
                )
                actual = t.decode(ids[1:-1])
                self.assertTrue(
                    text.startswith(actual)
                    if side == "right"
                    else text.endswith(actual)
                )
                self.assertIn(len(ids), (n, n - 1))

    def test_packed_step(self):
        t = self.t
        docs = ["新西兰", "𠮷", "en"]
        opts = {
            "add_special_tokens": True,
            "padding": "max_length",
            "max_length": 8,
            "padding_side": "left",
            "pack": True,
            "return_tensors": "pt",
        }
        b = t.encode_batch(docs, **opts)
        self.assertEqual(b["cu_seqlens"].tolist(), [0, 3, 7, 10])
        self.assertEqual(b["row_offsets"].tolist(), [0, 8, 16])
        self.assertEqual(b["input_ids"].dtype, torch.int32)
        self.assertEqual(b["labels"].dtype, torch.int64)
        torch.manual_seed(42)
        emb = torch.nn.Embedding(t.model_vocab_size, 8)
        q = emb(b["input_ids"])[:, None] * 0.2
        h = F.scaled_dot_product_attention(q, q, q, attn_mask=b.causal_mask())[:, 0]
        leaked = F.scaled_dot_product_attention(q, q, q, is_causal=True)[:, 0]
        for i, doc in enumerate(docs):
            select = b["sequence_ids"] == i
            ref = t.encode_batch(
                [doc], add_special_tokens=True, padding=True, return_tensors="pt"
            )
            x = emb(ref["input_ids"])[:, None] * 0.2
            independent = F.scaled_dot_product_attention(x, x, x, is_causal=True)[0, 0]
            torch.testing.assert_close(h[select], independent)
            if i == 1:
                self.assertFalse(torch.allclose(leaked[select], independent))
            for name in ["labels", "position_ids", "loss_mask"]:
                torch.testing.assert_close(b[name][select], ref[name][0])
        self.assertTrue(torch.all(b["labels"][~b["attention_mask"]] == -100))
        self.assertEqual(b["labels"][:, 1:].ne(-100).sum().item(), 7)
        logits = h @ emb.weight.T
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, t.model_vocab_size), b["labels"][:, 1:].flatten()
        )
        self.assertTrue(loss.isfinite())
        loss.backward()
        grad = emb.weight.grad
        self.assertTrue(grad.isfinite().all())
        before = emb.weight.detach().clone()
        with torch.no_grad():
            emb.weight.add_(grad, alpha=-0.1)
        self.assertFalse(torch.equal(emb.weight, before))

    def test_sft_and_policy_replay(self):
        t = self.t
        system = {"role": "system", "content": "Translate."}
        old = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "你好"},
        ]
        question = {"role": "user", "content": "New Zealand"}
        prompt = t.apply_chat_template(
            [system, question], add_generation_prompt=True, return_loss_mask=False
        )
        sampled = [17165, 20666, 14872]
        self.assertNotEqual(t.encode(t.decode(sampled)), sampled)
        answer = {"role": "assistant", "ids": sampled}
        messages = [system, *old, question, answer]
        targets = [*sampled, t.special_tokens["eos"]]
        limit = len(prompt) + len(targets)
        ex = t.apply_chat_template(messages, max_length=limit)
        self.assertEqual(ex["input_ids"], prompt + targets)
        with self.assertRaises(ValueError):
            t.apply_chat_template(messages, max_length=limit - 1)
        b = t.collate([ex], padding=True, return_tensors="pt")
        self.assertEqual(b["labels"][0].tolist(), [-100] * len(prompt) + targets)
        torch.manual_seed(123)
        weight = torch.randn(t.model_vocab_size, 8) * 0.1

        def policy(ids):
            x = weight[ids][None, None]
            h = F.scaled_dot_product_attention(x, x, x, is_causal=True)[0, 0]
            return (h @ weight.T).log_softmax(-1)

        stream = b["input_ids"][0]
        replay = policy(stream)[:-1].gather(1, stream[1:].long()[:, None])[:, 0][
            b["loss_mask"][0, 1:]
        ]
        online = torch.stack(
            [policy(stream[:i])[-1, stream[i]] for i in range(len(prompt), len(stream))]
        )
        torch.testing.assert_close(replay, online)
        cut = t.collate(
            [{"input_ids": stream[:-1], "loss_mask": b["loss_mask"][0, :-1].int()}]
        )
        self.assertEqual(cut["input_ids"], [prompt + sampled])
        self.assertEqual(cut["labels"][0][-3:], sampled)

    def test_rejections(self):
        t = self.t
        for kwargs in (
            {"truncation": True},
            {"pack": True},
            {"max_length": 1},
            {"padding": "max_length"},
            {"max_length": 0},
            {"padding_side": "bad"},
        ):
            with self.assertRaises(ValueError):
                t.encode_batch(["𠮷"], **kwargs)
        for invalid in (
            [True],
            [-1],
            [130],
            [130, t.special_tokens["eos"], 2039],
            [t.model_vocab_size],
        ):
            with self.assertRaises(ValueError):
                t.decode_batch([invalid], skip_special_tokens=True)
        for ex in (
            {"input_ids": [130]},
            {"input_ids": [t.special_tokens["pad"]]},
            {"input_ids": [17165], "loss_mask": []},
            {"input_ids": [17165], "loss_mask": [2]},
        ):
            with self.assertRaises(ValueError):
                t.collate([ex])
        with self.assertRaises(ValueError):
            t.apply_chat_template(
                [{"role": "assistant", "ids": [t.special_tokens["user"]]}]
            )
        with self.assertRaises(ValueError):
            t.apply_chat_template([{"role": "missing", "content": "x"}])


if __name__ == "__main__":
    unittest.main()
