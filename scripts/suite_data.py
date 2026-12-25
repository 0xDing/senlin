"""CPU-only data checks and input refinements for the frozen Mac windows."""

import json
from functools import lru_cache

import numpy as np

from scripts.mac_codec import BOS, PAD, TOKENIZER
from scripts.mac_natural import BPE, OUT, RUN, WIDTH, digest


def load(split):
    manifest = json.loads(OUT.read_bytes())
    record = manifest["splits"][split]
    data = RUN / f"{split}.npz"
    sources = RUN / f"{split}-sources.json"
    if TOKENIZER.fingerprint != manifest["uni_sha256"]:
        raise ValueError("Unigram vocabulary changed")
    for path, expected in (
        (BPE, manifest["bpe_sha256"]),
        (data, record["npz_sha256"]),
        (sources, record["sources_sha256"]),
    ):
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    with np.load(data, allow_pickle=False) as batch:
        raw = dict(batch)
    lengths = [size for _, _, size in json.loads(sources.read_bytes())]
    if len(lengths) != record["rows"] or not np.array_equal(lengths, raw["chars"]):
        raise ValueError("Source lengths differ from frozen windows")
    return raw


@lru_cache(maxsize=1)
def _unigram_parts():
    # IDs below 2112 encode fallback pairs and cannot be split independently.
    first = 2112
    pieces = TOKENIZER.decode_batch([[i] for i in range(first, BOS)])
    singles = {s: i for i, s in enumerate(pieces, first) if len(s) == 1}
    parts = np.full((TOKENIZER.model_vocab_size, 8), PAD, np.int32)
    for i, s in enumerate(pieces, first):
        parts[i, : len(s)] = [singles[c] for c in s]
    return parts


def refine(raw, codec, seed):
    """Expand one uniformly chosen fitting occurrence per row, preserving labels."""
    if codec == "uni":
        parts = _unigram_parts()
    elif codec == "bpe":
        from scripts.mac_bpe_parts import parts as bpe_parts

        parts = bpe_parts()
    else:
        raise ValueError(codec)
    rows = raw[codec]
    if rows.shape != (len(raw["domain"]), WIDTH) or rows.dtype != np.int32:
        raise ValueError("Expected frozen int32 rows")
    x, y = rows[:, :-1].copy(), rows[:, 1:].copy()
    lengths = (parts != PAD).sum(axis=1)[rows]
    eligible = lengths >= 2
    fits = eligible & (lengths - 1 <= (rows == PAD).sum(axis=1, keepdims=True))
    selected = np.zeros(len(rows), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for i in np.flatnonzero(fits.any(axis=1)):
        j = rng.choice(np.flatnonzero(fits[i]))
        n = selected[i] = lengths[i, j]
        # The original token remains the target at j-1. Only the last
        # character predicts the next original token (possibly EOS).
        x[i, j : j + n] = parts[rows[i, j], :n]
        x[i, j + n :] = rows[i, j + 1 : WIDTH - n]
        y[i, j : j + n - 1] = PAD
        y[i, j + n - 1 :] = rows[i, j + 1 : WIDTH - n + 1]

    def summary(mask):
        chosen = selected[mask]
        return {
            "rows": int(mask.sum()),
            "eligible_rows": int(eligible[mask].any(axis=1).sum()),
            "expanded_rows": int(np.count_nonzero(chosen)),
            "eligible_occurrences": int(eligible[mask].sum()),
            "fitting_occurrences": int(fits[mask].sum()),
            "added_positions": int(np.maximum(chosen - 1, 0).sum()),
            "selected_by_length": np.bincount(chosen, minlength=9)[2:].tolist(),
        }

    report = {
        "codec": codec,
        "seed": int(seed),
        "all": summary(np.ones(len(rows), bool)),
    }
    for domain in np.unique(raw["domain"]):
        report[str(domain)] = summary(raw["domain"] == domain)
    return x, y, report
