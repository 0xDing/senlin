"""Warm CPU benchmark. Set RAYON_NUM_THREADS before Python starts."""

import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from senlin_tokenizer_rs import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(1)
    data = (ROOT / "runs/budget/corpus/dev.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert (
        digest
        == json.loads((ROOT / "results/budget/corpus.json").read_bytes())["splits"][
            "dev"
        ]["sha256"]
    )
    texts = [json.loads(line)["text"] for line in data.splitlines()]
    t = Tokenizer()
    ids = [t.encode(s) for s in texts]
    assert t.decode_batch(ids) == texts
    control = t.special_tokens
    targets = [[control["bos"], *row, control["eos"]] for row in ids]
    flat = np.concatenate(targets)
    lengths = np.array(list(map(len, targets)))
    edges = np.cumsum([0, *lengths])
    labels = flat.copy()
    labels[edges[:-1]] = -100
    existing = [
        {"input_ids": row, "loss_mask": [False] + [True] * (len(row) - 1)}
        for row in targets
    ]
    opts = {
        "max_length": max(4096, int(lengths.max())),
        "add_special_tokens": True,
        "pack": True,
    }
    arms = {
        "single": lambda: [t.encode(s) for s in texts],
        "batch": lambda: t.encode_batch_ids(texts),
        "decode": lambda: t.decode_batch(ids),
        "packed_np": lambda: t.encode_batch(texts, return_tensors="np", **opts),
        "packed_pt": lambda: t.encode_batch(texts, return_tensors="pt", **opts),
        "collate_np": lambda: t.collate(
            existing, pack=True, max_length=opts["max_length"], return_tensors="np"
        ),
    }
    times = {k: [] for k in arms}
    order = list(arms)
    for step in range(9):
        for name in order:
            start = time.perf_counter_ns()
            out = arms[name]()
            ms = (time.perf_counter_ns() - start) / 1e6
            if name.startswith(("packed", "collate")):
                assert np.array_equal(out["input_ids"], flat)
                assert np.array_equal(out["cu_seqlens"], edges)
                assert np.array_equal(out["labels"], labels)
                assert np.array_equal(out["loss_mask"], labels != -100)
                assert np.all(
                    np.diff(np.asarray(out["row_offsets"])) <= opts["max_length"]
                )
            elif name == "decode":
                assert out == texts
            else:
                assert out == ids
            if step >= 2:
                times[name].append(ms)
            del out
        order = order[1:] + order[:1]
    scalars = sum(map(len, texts))
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "target": [platform.system(), platform.machine()],
                "vocab_sha256": t.fingerprint,
                "corpus": digest,
                "documents": len(texts),
                "scalars": scalars,
                "text_ids": sum(map(len, ids)),
                "threads": os.environ.get("RAYON_NUM_THREADS"),
                "pack": opts,
                "ms_min_median_max": {
                    k: [min(xs), statistics.median(xs), max(xs)]
                    for k, xs in times.items()
                },
                "runs_ms": times,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
