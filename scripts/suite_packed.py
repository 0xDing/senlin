"""Pack frozen training pairs into an equal number of dense Mac updates."""

import codecs
import json

import numpy as np

from scripts.mac_codec import BOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_natural import BPE, RUN, WIDTH
from scripts.suite_data import load

BATCH = 8
CONTEXT = WIDTH - 1
UPDATE = BATCH * CONTEXT


def _prefix(codec, ids):
    """Count complete scalars in the final partial target window."""
    if codec == "uni":
        # The high half of a fallback pair carries the upper scalar bits.
        pending = int(bool(ids) and ids[-1] < (0x110000 >> 10))
        return len(TOKENIZER.decode(ids[:-1] if pending else ids)), pending, 0
    data = ByteBPE(BPE).decode_bytes(ids)
    decoder = codecs.getincrementaldecoder("utf-8")()
    text = decoder.decode(data, final=False)
    return len(text), 0, len(decoder.getstate()[0])


def prepare(codec):
    """Keep the longest common full-update prefix. No reset mask between windows."""
    if codec not in ("uni", "bpe"):
        raise ValueError(codec)
    raw = load("train")
    counts = {
        name: int(np.count_nonzero(raw[name][:, 1:] != PAD)) for name in ("uni", "bpe")
    }
    steps = min(counts.values()) // UPDATE
    limit = steps * UPDATE
    rows = raw[codec]
    keep = rows[:, 1:] != PAD
    x = rows[:, :-1][keep][:limit].reshape(-1, CONTEXT)
    y = rows[:, 1:][keep][:limit].reshape(-1, CONTEXT)

    # Count text from targets. A pair spanning a block boundary is retained,
    # even though the new block cannot attend to the entire earlier prefix.
    ends = keep.sum(axis=1).cumsum()
    complete = int(ends.searchsorted(limit, side="right"))
    tail = limit - int(ends[complete - 1]) if complete else limit
    remaining = rows[complete, 1 : tail + 1].tolist() if tail else []
    chars, pending, pending_bytes = _prefix(codec, remaining)
    domain_chars = {
        str(d): int(raw["chars"][:complete][raw["domain"][:complete] == d].sum())
        for d in np.unique(raw["domain"])
    }
    if tail:
        domain_chars[str(raw["domain"][complete])] += chars

    # An end strictly inside a block puts two windows in one attention context.
    joins = np.flatnonzero((ends < limit) & (ends % CONTEXT != 0))
    docs = [doc for doc, _, _ in json.loads((RUN / "train-sources.json").read_bytes())]
    stats = {
        "codec": codec,
        "steps": steps,
        "batch": BATCH,
        "width": CONTEXT,
        "targets": limit,
        "train_ids": int((y < BOS).sum()),
        "train_chars": sum(domain_chars.values()),
        "domain_chars": domain_chars,
        "full_steps": counts[codec] // UPDATE,
        "steps_to_exhaust": (counts[codec] + UPDATE - 1) // UPDATE,
        "unused_targets": counts[codec] - limit,
        "complete_windows": complete,
        "partial_window_targets": tail,
        "partial_window_chars": chars,
        "trailing_fallback_ids": pending,
        "trailing_utf8_bytes": pending_bytes,
        "windows_split_across_blocks": int((x[1:, 0] != BOS).sum()),
        "blocks_with_multiple_windows": int(np.unique(ends[joins] // CONTEXT).size),
        "window_joins": int(joins.size),
        "cross_document_joins": sum(docs[i] != docs[i + 1] for i in joins),
    }
    return x, y, stats
