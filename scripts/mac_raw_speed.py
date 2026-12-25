"""Time complete MLX updates on identical raw spans with independent sequence widths."""

import json
import random
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from scripts.mac_codec import INVENTORY, ROOT, TOKENIZER, ByteBPE
from scripts.mac_model import LM
from scripts.mac_natural import BPE, CORPUS, digest
from scripts.mac_train import save, stepper

OUT = ROOT / "results/compute/mac-followup/raw-speed.json"
SPANS = {"zh": 1536, "en": 3840, "code": 3840}
ARMS = {
    "A": ("A", "bpe"),
    "B": ("B", "uni"),
    "S": ("S", "uni"),
    "A_skip": ("learned", "bpe"),
    "B_skip": ("learned", "uni"),
}
SEED = 6143
# MLX 0.32.5 on M5 Pro: dW changed with zero padding for widths 8 mod 16.
# Keep both the dense length and the 3/4-length middle stack divisible by 16.
ALIGNMENT = 64


def spans():
    path = CORPUS / "train.jsonl"
    manifest = json.loads((ROOT / "results/budget/corpus.json").read_bytes())
    if digest(path) != manifest["splits"]["train"]["sha256"]:
        raise ValueError("Changed corpus")
    docs = {d: [] for d in SPANS}
    for row in map(json.loads, path.read_bytes().splitlines()):
        d = row["domain"]
        if len(row["text"]) >= SPANS[d]:
            docs[d].append(row)
    rng = random.Random(SEED)
    picks = {d: rng.sample(pool, 7) for d, pool in docs.items()}
    for i in range(7):
        domains = list(SPANS)
        rng.shuffle(domains)
        for d in domains:
            row = picks[d][i]
            start = rng.randrange(len(row["text"]) - SPANS[d] + 1)
            yield i == 0, d, row["id"], start, row["text"][start : start + SPANS[d]]


def encode(text, bpe, alignment=ALIGNMENT):
    ids = {"uni": TOKENIZER.encode(text), "bpe": bpe.encode(text)}
    if (
        TOKENIZER.decode(ids["uni"]) != text
        or bpe.decode_bytes(ids["bpe"]) != text.encode()
    ):
        raise ValueError("Raw span mismatch")
    special = TOKENIZER.special_tokens
    batches = {}
    for name, x in ids.items():
        if not 0 <= min(x) <= max(x) < TOKENIZER.vocab_size:
            raise ValueError("Unexpected control ID")
        seq = [special["bos"], *x, special["eos"]]
        seq += [special["pad"]] * (-(len(seq) - 1) % alignment)
        batches[name] = mx.array([seq], mx.int32)
    mx.eval(batches)
    return {k: len(v) for k, v in ids.items()}, batches


def summary(rows):
    out = {}
    for length in ("short", "long"):
        out[length] = {}
        for domain in (*SPANS, "all"):
            part = [
                r
                for r in rows
                if not r["warmup"]
                and r["length"] == length
                and (domain == "all" or r["domain"] == domain)
            ]
            if not part:
                continue
            chars = sum(r["chars"] for r in part)
            stats = {"chars": chars, "n": len(part), "arms": {}}
            for name, (_, codec) in ARMS.items():
                times = [r["seconds"][name] for r in part]
                stats["arms"][name] = {
                    "text_ids": sum(r["ids"][codec] for r in part),
                    "positions": sum(r["widths"][codec] for r in part),
                    "seconds": sum(times),
                    "chars_s": chars / sum(times),
                    "median_ms": 1000 * float(np.median(times)),
                }
            out[length][domain] = stats
    return out


def main():
    if digest(BPE) != INVENTORY["bpe"]:
        raise ValueError("Changed BPE vocabulary")
    bpe = ByteBPE(BPE)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    width = TOKENIZER.model_vocab_size
    report = {
        "seed": SEED,
        "device": mx.device_info()["device_name"],
        "vocab_size": width,
        "alignment": ALIGNMENT,
        "special_tokens": TOKENIZER.special_tokens,
        "uni_sha256": TOKENIZER.fingerprint,
        "bpe_sha256": digest(BPE),
        "train_sha256": digest(CORPUS / "train.jsonl"),
        "sha256": {
            f: digest(Path(__file__).with_name(f))
            for f in ("mac_raw_speed.py", "mac_model.py", "mac_train.py", "mac_skip.py")
        },
        "method": "Batch 1. Synchronized forward, loss, backward, clip, AdamW. Independent models, seed 71. Excludes tokenizer and transfers. Warm up on one document per domain for each length. Short spans are the first quarter of long spans. Per-codec widths include EOS and right padding to 64 (both 4/4 and 3/4 lengths aligned to 16). Timing only. Peak memory includes all five resident arms.",
        "params": {},
        "rows": [],
    }
    steps = {}
    for key, (arm, _) in ARMS.items():
        model = LM(arm, seed=71, large=True, vocab_size=width)
        mx.eval(model.parameters())
        steps[key] = stepper(model, 0.0003)
        report["params"][key] = model.size()
    for i, (warmup, d, doc, start, text) in enumerate(spans()):
        lengths = [("short", text[: len(text) // 4]), ("long", text)]
        if i % 2:
            lengths.reverse()
        for length, raw in lengths:
            counts, x = encode(raw, bpe)
            for seq in x.values():
                width = seq.shape[1] - 1
                if width % 16 or (width * 3 // 4) % 16:
                    raise ValueError("Unaligned NVFP4 training length")
            row = {
                "warmup": warmup,
                "domain": d,
                "doc": doc,
                "start": start,
                "length": length,
                "chars": len(raw),
                "ids": counts,
                "widths": {k: v.shape[1] - 1 for k, v in x.items()},
                "seconds": {},
                "loss": {},
                "gradient_norm": {},
            }
            keys = list(ARMS)
            offset = (i // 2) % len(keys)
            order = keys[offset:] + keys[:offset]
            if (i % 2) ^ (length == "short"):
                order.reverse()
            for key in order:
                batch = x[ARMS[key][1]]
                start_time = perf_counter()
                try:
                    loss, norm, _ = steps[key](batch, 0.0003, False)
                except FloatingPointError as err:
                    raise FloatingPointError(
                        (key, i, d, length, batch.shape, err)
                    ) from err
                if not 0 <= loss < 100 or norm > 10000:
                    raise FloatingPointError(
                        (key, i, d, length, batch.shape, loss, norm)
                    )
                row["gradient_norm"][key] = norm
                row["seconds"][key] = perf_counter() - start_time
                row["loss"][key] = loss
            report["rows"].append(row)
            report["peak_resident_gb"] = mx.get_peak_memory() / 1e9
            print(
                i,
                d,
                length,
                counts,
                {k: round(v, 3) for k, v in row["seconds"].items()},
                round(report["peak_resident_gb"], 2),
                flush=True,
            )
            save(OUT.with_suffix(".partial.json"), report)
    report["summary"] = summary(report["rows"])
    save(OUT, report)
    OUT.with_suffix(".partial.json").unlink()


if __name__ == "__main__":
    main()
