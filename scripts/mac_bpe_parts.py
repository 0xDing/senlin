"""Map a byte BPE ID to complete, directly addressable Unicode scalars."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.mac_codec import BOS, INVENTORY, PAD, ROOT, ByteBPE, V
from scripts.mac_natural import BPE, RUN, digest

REASONS = ("active", "single", "incomplete_utf8", "over_eight", "missing_direct_id")


@lru_cache(maxsize=1)
def _build():
    if digest(BPE) != INVENTORY["bpe"]:
        raise ValueError("Changed BPE vocabulary")
    bpe = ByteBPE(BPE)
    raw_ids = {p: i for i, p in enumerate(bpe.pieces)}
    if len(raw_ids) != BOS or b"" in raw_ids:
        raise ValueError("Unexpected BPE inventory")
    result = np.full((V, 8), PAD, np.int32)
    reasons = []
    for raw, i in raw_ids.items():
        # Never complete a fragment using bytes in a later token.
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            reasons.append("incomplete_utf8")
            continue
        if len(text) > 8:
            reasons.append("over_eight")
            continue
        try:
            ids = [raw_ids[c.encode()] for c in text]
        except KeyError:
            reasons.append("missing_direct_id")
            continue
        if bpe.decode_bytes(ids) != raw:
            raise ValueError("Spelling mismatch")
        result[i, : len(ids)] = ids
        reasons.append("single" if len(ids) == 1 else "active")
    return result, np.array(reasons)


def parts():
    """Return left-aligned per-token character IDs, PAD elsewhere."""
    return _build()[0]


def main():
    data = RUN / "train.npz"
    expected = json.loads((ROOT / "results/compute/mac-data.json").read_text())
    if digest(data) != expected["splits"]["train"]["npz_sha256"]:
        raise ValueError("Training data changed")
    table, reasons = _build()
    if not np.array_equal((table[:BOS] != PAD).sum(1) >= 2, reasons == "active"):
        raise ValueError("Incorrect residual mask")
    with np.load(data) as rows:
        tokens = rows["bpe"][:2400]
        domains = rows["domain"][:2400]

    def counts(ids):
        reason = reasons[ids[ids < BOS]]
        return {
            "n": int(reason.size),
            "active_pct": round(100 * float(np.mean(reason == "active")), 4),
            **{k: int((reason == k).sum()) for k in REASONS},
        }

    report = {
        "script_sha256": digest(Path(__file__)),
        "vocab_sha256": digest(BPE),
        "data_sha256": digest(data),
        "policy": (
            "First 2400 training rows. Count text ID occurrences only. Each BPE piece "
            "must decode to complete UTF-8 independently, contain 2..8 Unicode scalars "
            "and have a direct BPE row for every scalar. The first failed check determines "
            "the exclusion. Single scalars retain their identity with zero residual gain."
        ),
        "inventory": counts(np.arange(BOS)),
        "all": counts(tokens),
        **{d: counts(tokens[domains == d]) for d in ("zh", "en", "code")},
    }
    target = ROOT / "results/compute/mac/bpe-parts.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(target.read_text())


if __name__ == "__main__":
    main()
