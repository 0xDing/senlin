"""Hold all raw text and BPE IDs fixed across four padded training widths."""

from time import perf_counter

import mlx.core as mx

from scripts.mac_codec import PAD, TOKENIZER, ByteBPE
from scripts.mac_model import LM
from scripts.mac_raw_speed import BPE, OUT, encode, spans
from scripts.mac_train import save, stepper

WIDTHS = (896, 960, 1024, 1088)


def main():
    mx.set_cache_limit(2 * 1024**3)
    bpe = ByteBPE(BPE)
    steps = {}
    for w in WIDTHS:
        model = LM("A", 71, large=True, vocab_size=TOKENIZER.model_vocab_size)
        mx.eval(model.parameters())
        steps[w] = stepper(model, 0.0003)
    rows = []
    for _, domain, doc, start, text in spans():
        counts, x = encode(text, bpe)
        seq = x["bpe"]
        if seq.shape[1] > 1 + min(WIDTHS):
            continue
        batches = {
            w: mx.pad(seq, [(0, 0), (0, w + 1 - seq.shape[1])], constant_values=PAD)
            for w in WIDTHS
        }
        mx.eval(*batches.values())
        i = len(rows)
        row = {
            "warmup": i == 0,
            "doc": doc,
            "domain": domain,
            "start": start,
            "text_ids": counts["bpe"],
            "seconds": {},
            "loss": {},
            "gradient_norm": {},
        }
        shift = (i // 2) % len(WIDTHS)
        order = WIDTHS[shift:] + WIDTHS[:shift]
        for w in order if i % 2 else order[::-1]:
            tic = perf_counter()
            loss, norm, _ = steps[w](batches[w], 0.0003, False)
            row["seconds"][w] = perf_counter() - tic
            if not 0 <= loss < 100 or norm > 10000:
                raise FloatingPointError((i, w, loss, norm))
            row["loss"][w] = loss
            row["gradient_norm"][w] = norm
        rows.append(row)
        print(i, domain, row["seconds"], flush=True)
        if len(rows) == 7:
            break
    assert len(rows) == 7
    seconds = {w: sum(row["seconds"][w] for row in rows[1:]) for w in WIDTHS}
    save(
        OUT.with_name("width.json"),
        {
            "device": mx.device_info()["device_name"],
            "seed": 71,
            "method": "First seven eligible BPE long spans, same IDs, four separate 493.63M models. First span warmup. Report synchronized update time.",
            "seconds": seconds,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
