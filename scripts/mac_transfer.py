"""Re-evaluate single-token reading heads with unrelated natural text or a paraphrase."""

import mlx.core as mx
import numpy as np

from scripts.mac_codec import BOS, PAD, TOKENIZER
from scripts.mac_model import OUT, RUN
from scripts.mac_read import Readout, batches, evaluate, frozen
from scripts.mac_train import load, save

PARAPHRASES = {
    "source": ("货物从哪儿来？", "What is the origin?"),
    "destination": ("送往哪里？", "What is the destination?"),
    "source_char": ("出发地第二字？", "Letter two of the origin?"),
    "code_char": ("代码第二位？", "What is digit two of the code?"),
}


def changed(kind):
    rows, tensors = batches("test", 100, 821)
    x, last, ends, addr, rnd, y = map(np.array, tensors)
    if kind == "prefix":
        raw = load("test")
        bank = {d: raw["uni"][raw["domain"] == d, 1:65] for d in ["zh", "en"]}
        assert all((b < BOS).all() for b in bank.values())
        parts = np.stack([bank[r["lang"]][r["doc_id"] // 2] for r in rows])
        x = np.concatenate([x[:, :1], parts, x[:, 1:]], axis=1)
        for t in [last, ends, addr, rnd]:
            t += 64
        for r in rows:
            r["address"] += 64
    elif kind == "paraphrase":
        tok = TOKENIZER
        x = np.pad(x, ((0, 0), (0, 8)), constant_values=PAD)
        for i, r in enumerate(rows):
            q = tok.encode(PARAPHRASES[r["task"]][int(r["lang"] == "en")])
            j = ends[i] + 1
            x[i, j:] = PAD
            x[i, j : j + len(q)] = q
            last[i] = j + len(q) - 1
    else:
        raise ValueError(kind)
    return rows, [mx.array(v) for v in (x, last, ends, addr, rnd, y)]


def main():
    embedding = frozen("B", 71)
    report = {}
    for seed in [71, 173]:
        report[seed] = {}
        for mode in ["soft", "softword", "guided", "word", "learn", "B"]:
            model = Readout(mode, embedding, seed)
            model.load_weights(str(RUN / f"read-{mode}-{seed}-240.safetensors"))
            model.eval()
            results = {}
            for variant in ["prefix", "paraphrase"]:
                task = changed(variant)
                results[variant] = {
                    p: evaluate(model, task, p)
                    for p in (["own", "oracle"] if mode != "B" else ["own"])
                }
                print(seed, mode, variant, results[variant]["own"]["all"], flush=True)
            report[seed][mode] = results
    save(OUT / "transfer.json", report)


if __name__ == "__main__":
    main()
