"""Freeze identical raw windows for the 129,732-ID Mac preflight arms."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from scripts.mac_codec import BOS, EOS, INVENTORY, PAD, ROOT, TOKENIZER, ByteBPE

RUN = ROOT / "runs/mac-preflight"
OUT = ROOT / "results/compute/mac-data.json"
CORPUS = ROOT / "runs/budget/corpus"
BPE = ROOT / "runs/boundary/covered-bpe.json"
SEED = 6143
WIDTH = 129
LIMIT = WIDTH - 2
SPAN = {"zh": 256, "en": 640, "code": 640}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(rows, domain, rng):
    """Non-overlapping candidate spans, shifted per document, in random order."""
    size = SPAN[domain]
    out = []
    for row in rows:
        if row["domain"] == domain:
            text = row["text"]
            start = rng.randrange(min(size, len(text) - size + 1))
            out.extend(
                (row["id"], i, text[i : i + size])
                for i in range(start, len(text) - size + 1, size)
            )
    rng.shuffle(out)
    return out


def paired(text, uni, bpe):
    """Re-encode both sides after every shortening. Never truncate encoded IDs."""
    while text:
        u, b = uni.encode(text), bpe.encode(text)
        n = max(len(u), len(b))
        if n <= LIMIT:
            if uni.decode(u) != text or bpe.decode_bytes(b) != text.encode():
                raise ValueError("Failed paired round trip")
            if not (0 <= min(u + b) <= max(u + b) < BOS):
                raise ValueError("Unexpected special ID")
            return text, u, b
        text = text[: len(text) * LIMIT // n]
    raise ValueError("Empty span")


def pad(ids):
    return [BOS, *ids, EOS] + [PAD] * (LIMIT - len(ids))


def sample(rows, n, seed, uni, bpe, seen):
    rng = random.Random(seed)
    chunks = {d: windows(rows, d, rng) for d in SPAN}
    fields = {"uni": [], "bpe": [], "domain": [], "chars": []}
    sources, rejected = [], 0
    for _ in range(n):
        order = list(SPAN)
        rng.shuffle(order)
        for domain in order:
            while chunks[domain]:
                doc, start, candidate = chunks[domain].pop()
                text, u, b = paired(candidate, uni, bpe)
                key = " ".join(text.split())
                if key and key not in seen:
                    seen.add(key)
                    break
                rejected += 1
            else:
                raise ValueError(f"Insufficient unique {domain} chunks")
            fields["uni"].append(pad(u))
            fields["bpe"].append(pad(b))
            fields["chars"].append(len(text))
            fields["domain"].append(domain)
            sources.append([doc, start, len(text)])
    return (
        {
            k: np.asarray(v, dtype="U4" if k == "domain" else np.int32)
            for k, v in fields.items()
        },
        sources,
        rejected,
    )


def main():
    corpus = json.loads((ROOT / "results/budget/corpus.json").read_bytes())
    uni, bpe = TOKENIZER, ByteBPE(BPE)
    vocab = ROOT / "src/senlin_tokenizer/pieces.json"
    if not (
        uni.vocab_size == bpe.vocab_size == BOS
        and digest(vocab) == uni.fingerprint
        and digest(BPE) == INVENTORY["bpe"]
    ):
        raise ValueError("Vocabulary mismatch")
    report = {
        "script_sha256": digest(Path(__file__)),
        "codec_sha256": digest(Path(__file__).with_name("mac_codec.py")),
        "uni_sha256": digest(vocab),
        "bpe_sha256": digest(BPE),
        "layout": {"width": WIDTH, "BOS": BOS, "EOS": EOS, "PAD": PAD},
        "candidate_scalars": SPAN,
        "partition": corpus["partition"],
        "sampling": (
            "Per document use a random offset followed by disjoint fixed-size spans. "
            "Shuffle candidates per domain. Shorten raw prefix to floor(length*127/max(uni,bpe)) "
            "until both encoders fit. Independently encode that raw span on both sides and "
            "verify exact round trips. Reject empty or whitespace-normalized duplicate chunks "
            "across and within splits. Interleave shuffled triplets with one row per domain. "
            "EOS marks the end of a sampled window. Token totals exclude all special IDs. "
            "Source sidecars list document ID, start and length in Unicode scalars in NPZ order."
        ),
        "splits": {},
    }
    RUN.mkdir(parents=True, exist_ok=True)
    seen, documents = set(), set()
    for i, (name, n) in enumerate((("train", 2000), ("dev", 64), ("test", 64))):
        path = CORPUS / f"{name}.jsonl"
        if digest(path) != corpus["splits"][name]["sha256"]:
            raise ValueError(f"Stale {name} corpus")
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or ids & documents:
            raise ValueError("Repeated source document")
        documents.update(ids)
        batch, sources, rejected = sample(rows, n, SEED + i, uni, bpe, seen)
        file = RUN / f"{name}.npz"
        sidecar = RUN / f"{name}-sources.json"
        np.savez(file, **batch)
        sidecar.write_text(json.dumps(sources, ensure_ascii=False) + "\n")
        entry = {
            "seed": SEED + i,
            "input_sha256": digest(path),
            "npz_sha256": digest(file),
            "sources_sha256": digest(sidecar),
            "rows": len(sources),
            "documents": len({r[0] for r in sources}),
            "duplicates_or_empty_rejected": rejected,
        }
        for d in SPAN:
            mask = batch["domain"] == d
            entry[d] = {
                "rows": int(mask.sum()),
                "chars": int(batch["chars"][mask].sum()),
                **{k: int((batch[k][mask] < BOS).sum()) for k in ("uni", "bpe")},
            }
        report["splits"][name] = entry
        print(name, entry, flush=True)
    report["unique_whitespace_normalized_chunks"] = len(seen)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
