"""Replay the suspect short batches from identical fresh weights at different widths."""

import math

import mlx.core as mx

from scripts.mac_codec import TOKENIZER, ByteBPE
from scripts.mac_model import LM
from scripts.mac_raw_speed import BPE, OUT, encode, spans
from scripts.mac_train import save, stepper


def main():
    bpe = ByteBPE(BPE)
    rows = list(spans())
    out = {
        "method": "Independent 500M-class models. Seed 71, first synchronized training step on a single raw span. Changing only the padding alignment. Coverage does not reproduce optimizer history or multi-model memory pressure.",
        "rows": [],
    }
    for i in (11, 13, 18):
        text = rows[i][-1]
        raw = text[: len(text) // 4]
        _, inputs = encode(raw, bpe, alignment=8)
        for arm, name in (
            ("learned", "bpe"),
            ("A", "bpe"),
            ("B", "uni"),
            ("S", "uni"),
            ("learned", "uni"),
        ):
            batch = inputs[name]
            for multiple in (8, 32, 64):
                n = batch.shape[1] - 1
                x = mx.pad(
                    batch,
                    [(0, 0), (0, -n % multiple)],
                    constant_values=TOKENIZER.special_tokens["pad"],
                )
                model = LM(arm, 71, large=True, vocab_size=TOKENIZER.model_vocab_size)
                mx.eval(model.parameters(), x)
                step = stepper(model, 0.0003)
                rec = {
                    "source": i,
                    "codec": name,
                    "arm": arm,
                    "multiple": multiple,
                    "width": x.shape[1] - 1,
                }
                try:
                    loss, norm, _ = step(x, 0.0003, False)
                    rec.update(
                        loss=loss,
                        norm=norm,
                        finite=math.isfinite(norm) and math.isfinite(loss),
                    )
                except FloatingPointError as err:
                    rec.update(finite=False, error=str(err))
                out["rows"].append(rec)
                print(rec, flush=True)
                del model, step
                mx.clear_cache()
    save(OUT.with_name("alignment.json"), out)


if __name__ == "__main__":
    main()
