"""Does refining one token preserve a prefix's next-ID prediction?"""

import random
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.mac_codec import BOS, INVENTORY, PAD, ROOT, TOKENIZER, ByteBPE
from scripts.mac_natural import BPE, RUN, digest

OUT = ROOT / "results/compute/mac-followup/resolution.json"
SEED = 6143


def inventory(bpe):
    """Match a different single-token string by changing one non-final scalar."""
    pieces = TOKENIZER.decode_batch([[i] for i in range(2112, BOS)])
    uni = {s: i for i, s in enumerate(pieces, 2112)}
    byte = {raw: i for i, raw in enumerate(bpe.pieces)}
    direct = {s for s in uni if len(s) == 1 and s.encode() in byte}
    shared = {
        s: (i, byte[s.encode()])
        for s, i in uni.items()
        if len(s) > 1 and s.encode() in byte and set(s) <= direct
    }
    groups = defaultdict(list)
    for s in shared:
        for j, c in enumerate(s[:-1]):
            if c.isalnum():
                # Keep case, character class, script family, whitespace and final scalar.
                kind = unicodedata.category(c), unicodedata.name(c, "").split(" ")[0]
                groups[s[:j], s[j + 1 :], kind].append(s)
    alternatives = defaultdict(list)
    for group in groups.values():
        if len(group) > 1:
            for s in group:
                alternatives[s].append(group)
    return uni, byte, shared, alternatives


def prepare(raw, bpe):
    uni, byte, shared, choices = inventory(bpe)
    rng = random.Random(SEED)
    data = []
    for index, domain in enumerate(raw["domain"]):
        u, b = [
            row[row < BOS].tolist() for row in (raw["uni"][index], raw["bpe"][index])
        ]
        text = TOKENIZER.decode(u)
        assert text.encode() == bpe.decode_bytes(b)
        # byte offsets work even if BPE split the previous Unicode scalar.
        offsets = {}
        end = 0
        for j, token in enumerate(b):
            offsets[end] = j
            end += len(bpe.pieces[token])
        pool = []
        start = 0
        i = 0
        while i < len(u):
            size = 1 if u[i] >= 2112 else 2
            s = TOKENIZER.decode(u[i : i + size])
            j = offsets.get(start, -1)
            if (
                s in choices
                and 16 <= i < len(u) - 1
                and 16 <= j < len(b) - 1
                and max(i, j) + 1 + len(s) <= 128
                and shared[s] == (u[i], b[j])
            ):
                pool.append((s, i, j, start))
            start += len(s.encode())
            i += size
        assert start == end
        for x, i, j, start in rng.sample(pool, min(2, len(pool))):
            group = rng.choice(choices[x])
            y = rng.choice([s for s in group if s != x])
            meta = {
                "row": index,
                "domain": str(domain),
                "byte": start,
                "uni": [uni[x], uni[y]],
                "bpe": [byte[x.encode()], byte[y.encode()]],
                "scalars": len(x),
            }
            states = {}
            for key, tokens, pos, char_id in (
                ("uni", u, i, lambda c: uni[c]),
                ("bpe", b, j, lambda c: byte[c.encode()]),
            ):
                prefix = [BOS, *tokens[:pos]]
                variants = [prefix + [id_] for id_ in meta[key]]
                variants.extend(prefix + [char_id(c) for c in s] for s in (x, y))
                for v, s in zip(variants, (x, y, x, y), strict=True):
                    read = (
                        TOKENIZER.decode(v[1:]).encode()
                        if key == "uni"
                        else bpe.decode_bytes(v[1:])
                    )
                    if read != text.encode()[:start] + s.encode():
                        raise ValueError("Changed prefix")
                states[key] = (variants, tokens[pos + 1])
            data.append((meta, states))
    return data


def score(model, data, codec):
    import mlx.core as mx

    records = []
    for i in range(0, len(data), 4):
        group = [v[codec] for _, v in data[i : i + 4]]
        seqs = [seq for variants, _ in group for seq in variants]
        inputs = np.full((len(seqs), 128), PAD, np.int32)
        for k, seq in enumerate(seqs):
            inputs[k, : len(seq)] = seq
        h = model.hidden(mx.array(inputs))
        pos = mx.array([len(s) - 1 for s in seqs])
        logits = model.logits(h[mx.arange(len(seqs)), pos]).astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
        p = mx.exp(logp).reshape(len(group), 4, -1)
        target = mx.array([t for _, t in group])
        bits = -logp.reshape(len(group), 4, -1)[
            mx.arange(len(group)), :, target
        ] / np.log(2.0)

        def tv(a, b, p=p):
            return mx.sum(mx.abs(p[:, a] - p[:, b]), axis=1) * 0.5

        match = (tv(0, 3) + tv(1, 2) - tv(0, 2) - tv(1, 3)) * 0.5
        metrics = {
            "whole_bits": bits[:, 0],
            "refined_bits": bits[:, 2],
            "cost_bits": bits[:, 2] - bits[:, 0],
            "refine_tv": tv(0, 2),
            "replace_tv": tv(0, 1),
            "replace_refined_tv": tv(2, 3),
            "match_margin": match,
            "correct": (mx.sign(match) + 1) * 0.5,
        }
        mx.eval(metrics)
        records.extend(
            {k: float(arr[j].item()) for k, arr in metrics.items()}
            for j in range(len(group))
        )
    return records


def main():
    import mlx.core as mx

    from scripts.mac_model import LM
    from scripts.mac_train import load, name, save

    if digest(BPE) != INVENTORY["bpe"]:
        raise ValueError("BPE mismatch")
    data = prepare(load("test"), ByteBPE(BPE))
    report = {
        "sampling_seed": SEED,
        "uni_sha256": TOKENIZER.fingerprint,
        "bpe_sha256": digest(BPE),
        "script_sha256": digest(Path(__file__)),
        "test_sha256": digest(RUN / "test.npz"),
        "method": "See protocol.md. Order per case: whole X, whole Y, split X, split Y. Same prefix, matched final scalar. Bits score the first original target after X. TV uses the full vocabulary. Rows index test.npz, byte offsets are zero based.",
        "cases": [m for m, _ in data],
        "runs": {},
    }
    for seed, trained in [(71, False), (71, True), (173, True)]:
        for arm in "ADBS":
            model = LM(arm, seed)
            label = name(arm, seed, 300, 8)
            path = RUN / f"{label}.safetensors"
            if trained:
                model.load_weights(str(path))
            else:
                label = f"initial-{arm}-{seed}"
            model.eval()
            rows = score(model, data, "bpe" if arm in "AD" else "uni")
            by_domain = {}
            for domain in ("zh", "en", "code", "all"):
                part = [
                    r
                    for r, (m, _) in zip(rows, data, strict=True)
                    if domain == "all" or m["domain"] == domain
                ]
                by_domain[domain] = {
                    "n": len(part),
                    **{k: float(np.mean([r[k] for r in part])) for k in part[0]},
                }
            report["runs"][label] = {
                "summary": by_domain,
                "raw": rows,
                "checkpoint_sha256": digest(path) if trained else None,
            }
            print(label, by_domain["all"], flush=True)
            del model
            mx.clear_cache()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    save(OUT, report)


if __name__ == "__main__":
    main()
