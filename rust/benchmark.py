"""Measure warm single-document calls on the original bilingual and code dev set."""

import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import tokenizers
from senlin_tokenizer_rs import Tokenizer as RustTokenizer

from senlin_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so checks execute")
    data = (ROOT / "runs/budget/corpus/dev.jsonl").read_bytes()
    receipt = json.loads((ROOT / "results/budget/corpus.json").read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    assert digest == receipt["splits"]["dev"]["sha256"]
    texts = [json.loads(row)["text"] for row in data.splitlines()]
    chars = sum(map(len, texts))
    bpe_path = ROOT / "runs/boundary/covered-bpe.json"
    fit = json.loads((ROOT / "results/boundary/coverage-fit.json").read_bytes())
    assert hashlib.sha256(bpe_path.read_bytes()).hexdigest() == fit["bpe"]
    bpe = tokenizers.Tokenizer.from_file(str(bpe_path))
    ref, rust = Tokenizer(), RustTokenizer()
    assert ref.vocab_size == rust.vocab_size == bpe.get_vocab_size() == 129732
    arms = {
        "python": (ref.encode, ref.decode),
        "rust": (rust.encode, rust.decode),
        "bpe": (
            lambda s: bpe.encode(s, add_special_tokens=False).ids,
            lambda ids: bpe.decode(ids, skip_special_tokens=False),
        ),
    }
    expected = [ref.encode(s) for s in texts]
    rates = {k: {"encode": [], "decode": []} for k in arms}
    counts = {}
    order = list(arms)
    for iteration in range(8):
        for name in order:
            encode, decode = arms[name]
            start = perf_counter()
            ids = [encode(s) for s in texts]
            middle = perf_counter()
            decoded = [decode(row) for row in ids]
            end = perf_counter()
            assert decoded == texts
            if name != "bpe":
                assert ids == expected
            counts[name] = sum(map(len, ids))
            if iteration:
                rates[name]["encode"].append(round(chars / (middle - start)))
                rates[name]["decode"].append(round(chars / (end - middle)))
            del ids, decoded
        order = order[1:] + order[:1]
    summary = {
        name: {op: [min(xs), median(xs), max(xs)] for op, xs in ops.items()}
        for name, ops in rates.items()
    }
    result = {
        "python": platform.python_version(),
        "tokenizers": tokenizers.__version__,
        "corpus": digest,
        "documents": len(texts),
        "scalars": chars,
        "tokens": counts,
        "scalars_per_second_min_median_max": summary,
        "runs": rates,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
