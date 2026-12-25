"""Lossless Unicode unigram segmentation with a single integer stream."""

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path

_VOCAB_SHA256 = "f98e6500b38e52341f77257b210727169501c086533229733edb1bac36d8dfd5"
# A fallback scalar uses two disjoint ranges, high bits followed by low bits.
_LOW = 0x110000 >> 10
_DIRECT = _LOW + 1024


class Tokenizer:
    """Reversible text IDs with a fixed Unicode vocabulary and scalar fallback."""

    def __init__(self):
        data = Path(__file__).with_name("pieces.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != _VOCAB_SHA256:
            raise ValueError("Vocabulary fingerprint mismatch")
        spec = json.loads(data)
        self._span = spec["max_span"]
        self._scores = dict(spec["pieces"])
        self._pieces = tuple(self._scores)
        self._ids = {s: i for i, s in enumerate(self._pieces, _DIRECT)}
        self.vocab_size = _DIRECT + len(self._pieces)
        # Preserve the fitted probability mass assigned to unseen scalars.
        tail = 0x110000 - 0x800 - sum(len(s) == 1 for s in self._pieces)
        self._unknown = spec["escape_log_prior"] - math.log(tail)

    def encode(self, text: str) -> list[int]:
        """Maximum-prior path over scalars, longer last piece wins exact ties."""
        if not isinstance(text, str):
            raise TypeError("Expected a Unicode string")
        text.encode("utf-8")  # Reject isolated surrogates.
        best = [0.0]
        starts = []
        for end, c in enumerate(text, 1):
            start = end - 1
            score = best[start] + self._scores.get(c, self._unknown)
            for j in range(end - 2, max(0, end - self._span) - 1, -1):
                prior = self._scores.get(text[j:end])
                if prior is not None and best[j] + prior >= score:
                    start, score = j, best[j] + prior
            starts.append(start)
            best.append(score)
        ids = []
        end = len(text)
        while end:
            start = starts[end - 1]
            token = self._ids.get(text[start:end])
            if token is None:
                value = ord(text[start])
                # Traceback is reversed, so append the low bits first.
                ids.extend((_LOW + (value & 1023), value >> 10))
            else:
                ids.append(token)
            end = start
        ids.reverse()
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Reject invalid IDs, broken pairs and surrogate code points."""
        pieces = []
        pending = None
        for token in ids:
            if type(token) is not int or not 0 <= token < self.vocab_size:
                raise ValueError("Invalid text ID")
            if pending is not None:
                if not _LOW <= token < _DIRECT:
                    raise ValueError("Expected low bits of a Unicode scalar")
                value = (pending << 10) + token - _LOW
                if 0xD800 <= value < 0xE000:
                    raise ValueError("Invalid Unicode scalar")
                pieces.append(chr(value))
                pending = None
            elif token >= _DIRECT:
                pieces.append(self._pieces[token - _DIRECT])
            elif token < _LOW:
                pending = token
            else:
                raise ValueError("Unexpected low bits of a Unicode scalar")
        if pending is not None:
            raise ValueError("Incomplete Unicode scalar")
        return "".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decode",
        action="store_true",
        help="Read a JSON array of text IDs and write UTF-8",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.3.0")
    args = parser.parse_args()
    tokenizer = Tokenizer()
    try:
        text = sys.stdin.buffer.read().decode("utf-8")
        if args.decode:
            ids = json.loads(text)
            if not isinstance(ids, list):
                raise ValueError("Expected a JSON array of text IDs")
            sys.stdout.buffer.write(tokenizer.decode(ids).encode("utf-8"))
        else:
            print(json.dumps(tokenizer.encode(text)))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
