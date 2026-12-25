"""Check an installed wheel and a release CLI against the Python 0.3.0 reference."""

import argparse
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from senlin_tokenizer_rs import Tokenizer

from senlin_tokenizer import Tokenizer as Reference

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "rust/target/release/senlin-tokenizer-rs"


def check_cli(reference):
    text = "\ufeff新西兰\r\nHello 🌏𠮷\x00"
    data = subprocess.check_output([CLI], input=text.encode())
    assert json.loads(data) == reference.encode(text)
    assert subprocess.check_output([CLI, "--decode"], input=data) == text.encode()
    for args, payload in [
        ([], b"\xff"),
        (["--decode"], b"[true]"),
        (["--decode"], b"[0]"),
    ]:
        result = subprocess.run(
            [CLI, *args], input=payload, capture_output=True, check=False
        )
        assert result.returncode == 2 and result.stderr and not result.stdout


def check_protocol(t):
    class Subclass(int):
        pass

    for invalid in [
        [-1],
        [129732],
        [2**150],
        [True],
        [Subclass(2112)],
        ["4"],
        [1.5],
        [0],
        [1088],
        [130, False],
        [54, 1088],
        [55, 2111],
        [130, 2039, 1088],
    ]:
        try:
            t.decode(iter(invalid))
        except ValueError:
            continue
        raise AssertionError(invalid)
    for bad, error in [
        ("\ud800", UnicodeEncodeError),
        (b"abc", TypeError),
        (None, TypeError),
    ]:
        try:
            t.encode(bad)
        except error:
            continue
        raise AssertionError(repr(bad))

    def broken():
        yield 0
        yield 0
        raise AssertionError("Read past first error")

    try:
        t.decode(broken())
    except ValueError:
        return
    raise AssertionError("Expected a malformed escape error")


def verify(panels):
    if not __debug__:
        raise RuntimeError("Run without -O so checks execute")
    ref, rust = Reference(), Tokenizer()
    assert ref.vocab_size == rust.vocab_size == 129732
    check_cli(ref)
    for codec in (ref, rust):
        check_protocol(codec)

    def compare(text):
        ids = ref.encode(text)
        other = rust.encode(text)
        assert other == ids, (repr(text[:100]), ids[:30], other[:30])
        assert rust.decode(iter(ids)) == text

    scalars = 0
    for cp in range(0x110000):
        if not 0xD800 <= cp < 0xE000:
            compare(chr(cp))
            scalars += 1
    pieces = range(2112, ref.vocab_size)
    for token in pieces:
        word = ref.decode([token])
        assert rust.decode([token]) == word
        compare(word)

    rng = random.Random(1701)
    pool = [ref.decode([i]) for i in pieces]
    pool.extend(["𠮷", "\U0010ffff", "\r\n", "\x00", "e\u0301", "👩🏽‍💻"] * 1000)
    texts = ["".join(rng.choices(pool, k=rng.randrange(64))) for _ in range(2048)]
    texts.extend([s * 2003 for s in ["0", " ", "哈哈", "𠮷hello!\n", "新西兰"]])
    with ThreadPoolExecutor(2) as workers:
        for text, ids in zip(texts, workers.map(rust.encode, texts), strict=True):
            assert ids == ref.encode(text)
            assert rust.decode(ids) == text
    report = {
        "valid_scalars": scalars,
        "direct_pieces": len(pieces),
        "combinations": len(texts),
    }
    if panels:
        from scripts.boundary_verify import text_check

        expected = json.loads((ROOT / "results/boundary/wheel.json").read_bytes())[
            "panels"
        ]
        report["panels"] = text_check(rust)
        assert report["panels"] == expected == text_check(ref)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panels", action="store_true", help="Also replay the local release panels"
    )
    verify(parser.parse_args().panels)
