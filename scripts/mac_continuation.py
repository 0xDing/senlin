"""Match real continuations to their contexts with frozen Mac checkpoints."""

import json
import random
import re
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.mac_codec import BOS, PAD, ROOT, TOKENIZER, ByteBPE
from scripts.mac_natural import BPE, CORPUS, RUN, digest

TEST = CORPUS / "test.jsonl"
OUTPUT = ROOT / "results/compute/mac-followup/continuation.json"
SEED = 6143
BREAKS = {"zh": r"[。！？]", "en": r"[.!?](?=\s)", "code": r"\n"}
PREFIX, SUFFIX = 88, 39


def fit(text, bpe, prefix):
    """Keep the join fixed. Search raw scalar lengths, never slice token IDs."""
    limit = PREFIX if prefix else SUFFIX
    lo, hi = 1, min(len(text), limit * 8)
    best = None
    while lo <= hi:
        n = (lo + hi) // 2
        s = text[-n:] if prefix else text[:n]
        u, b = TOKENIZER.encode(s), bpe.encode(s)
        if max(len(u), len(b)) <= limit:
            best = (s, {"uni": u, "bpe": b})
            lo = n + 1
        else:
            hi = n - 1
    if best is None:
        return None
    s, ids = best
    if not s.strip() or min(map(len, ids.values())) < limit // 3:
        return None
    if TOKENIZER.decode(ids["uni"]) != s or bpe.decode_bytes(ids["bpe"]) != s.encode():
        raise ValueError("Continuation round trip failed")
    if any(not 0 <= i < BOS for seq in ids.values() for i in seq):
        raise ValueError("Unexpected special ID")
    return best


def prepare(rows, bpe):
    rng = random.Random(SEED)
    docs = {d: [] for d in BREAKS}
    seen, sources = set(), set()
    for row in rows:
        domain, key, t = row["domain"], row["id"], row["text"]
        if key in sources:
            raise ValueError("Repeated document")
        sources.add(key)
        cuts = [m.end() for m in re.finditer(BREAKS[domain], t)]
        rng.shuffle(cuts)
        for cut in cuts:
            p = fit(t[max(0, cut - PREFIX * 8) : cut], bpe, True)
            s = fit(t[cut : cut + SUFFIX * 8], bpe, False)
            if not p or not s:
                continue
            keys = {" ".join(x[0].split()) for x in (p, s)}
            if len(keys) < 2 or seen & keys:
                continue
            seen.update(keys)
            meta = {"id": key, "span": [cut - len(p[0]), cut, cut + len(s[0])]}
            enc = {k: (p[1][k], s[1][k]) for k in p[1]}
            meta["lengths"] = {k: list(map(len, v)) for k, v in enc.items()}
            docs[domain].append((meta, enc))
            break

    pairs = []
    for domain, pool in docs.items():
        rng.shuffle(pool)
        while len(pool) >= 2:
            a = pool.pop()

            def distance(b, a=a):
                return sum(abs(len(a[1][k][1]) - len(b[1][k][1])) for k in a[1])

            b = pool.pop(min(range(len(pool)), key=lambda i: distance(pool[i])))
            pairs.append((domain, a, b))
    return pairs


def examples(pairs, codec):
    for _, a, b in pairs:
        for x in (a, b):
            for y in (a, b):
                yield x[1][codec][0], y[1][codec][1]


def batch(rows):
    # The hidden state at index len(prefix) predicts the first continuation ID.
    inputs = np.full((len(rows), PREFIX + SUFFIX), PAD, np.int32)
    positions = np.zeros((len(rows), SUFFIX), np.int32)
    targets = np.full_like(positions, PAD)
    for i, (p, s) in enumerate(rows):
        inputs[i, : len(p) + len(s)] = [BOS, *p, *s[:-1]]
        positions[i, : len(s)] = np.arange(len(p), len(p) + len(s))
        targets[i, : len(s)] = s
    return inputs, positions, targets


def score(model, rows):
    import mlx.core as mx
    from mlx import nn

    values = []
    for i in range(0, len(rows), 8):
        x, pos, targets = batch(rows[i : i + 8])
        h = model.hidden(mx.array(x))
        h = h[mx.arange(len(x))[:, None], mx.array(pos)]
        logits = model.logits(h).astype(mx.float32)
        y = mx.array(targets)
        nll = nn.losses.cross_entropy(logits, y)
        values.extend((-mx.sum(nll * (y != PAD), axis=1)).tolist())
    return values


def summarize(pairs, scores):
    raw = []
    for i, _ in enumerate(pairs):
        aa, ab, ba, bb = scores[4 * i : 4 * i + 4]
        delta = (aa + bb) - (ab + ba)
        raw.append(
            {
                "logp": [aa, ab, ba, bb],
                "delta": delta,
                "credit": 0.5 if delta == 0 else float(delta > 0),
            }
        )
    summary = {}
    for d in (*BREAKS, "all"):
        group = [
            r for (domain, _, _), r in zip(pairs, raw) if d == "all" or d == domain
        ]
        if group:
            summary[d] = {
                "n": len(group),
                "accuracy": mean(r["credit"] for r in group),
                "mean_delta": mean(r["delta"] for r in group),
                "ties": sum(r["delta"] == 0 for r in group),
            }
    return {"summary": summary, "raw": raw}


def frozen_pairs():
    manifest = json.loads((ROOT / "results/compute/mac-data.json").read_bytes())
    if (
        digest(TEST) != manifest["splits"]["test"]["input_sha256"]
        or digest(BPE) != manifest["bpe_sha256"]
        or TOKENIZER.fingerprint != manifest["uni_sha256"]
    ):
        raise ValueError("Mac test corpus or vocabulary changed")
    return prepare(map(json.loads, TEST.read_bytes().splitlines()), ByteBPE(BPE))


def main():
    import mlx.core as mx

    from scripts.mac_model import LM
    from scripts.mac_train import name, save

    pairs = frozen_pairs()
    report = {
        "seed": SEED,
        "sha256": {
            "test": digest(TEST),
            "bpe": digest(BPE),
            "uni": TOKENIZER.fingerprint,
            "script": digest(Path(__file__)),
        },
        "sampling": (
            "One random eligible cut per document after zh [。！？], en [.!?] before "
            "whitespace or code LF. Independently encode both sides, max 88/39 IDs "
            "in both codecs. Greedy same-domain nearest suffix lengths (sum of absolute "
            "ID count differences). No document reuse. Spans are zero-based Unicode "
            "scalar offsets [start, cut, end-exclusive], lengths [prefix, suffix]."
        ),
        "metric": (
            "Raw rows follow pairs. logp in nats sums suffix only after BOS and prefix, "
            "no EOS, order Aa Ab Ba Bb. Delta = Aa + Bb - Ab - Ba. Accuracy gives "
            "positive deltas 1, ties 0.5. All pools pairs, not domains."
        ),
        "empty_prefix": {
            "delta": 0,
            "accuracy": 0.5,
            "method": "Exact identity, no inference. Aa=Ba and Ab=Bb.",
        },
        "limits": (
            "Local coherence can reflect punctuation, lexical overlap or style. "
            "Files can share packages. Test documents overlap prior Mac evaluations. "
            "Seeds reuse pairs. This does not measure free generation or establish understanding."
        ),
        "pairs": [{"domain": d, "A": a[0], "B": b[0]} for d, a, b in pairs],
        "runs": {},
    }
    for seed in (71, 173):
        for arm in "ADBS":
            label = name(arm, seed, 300, 8)
            path = RUN / f"{label}.safetensors"
            model = LM(arm, seed)
            model.load_weights(str(path))
            model.eval()
            codec = "bpe" if arm in "AD" else "uni"
            result = summarize(pairs, score(model, list(examples(pairs, codec))))
            result.update(codec=codec, checkpoint_sha256=digest(path))
            report["runs"][label] = result
            print(label, result["summary"], flush=True)
            del model
            mx.clear_cache()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save(OUTPUT, report)


if __name__ == "__main__":
    main()
