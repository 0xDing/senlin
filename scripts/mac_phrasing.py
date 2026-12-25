"""Follow up template transfer in each language with selected question interventions."""

import mlx.core as mx
import numpy as np

from scripts.mac_codec import PAD, TOKENIZER
from scripts.mac_model import OUT, RUN
from scripts.mac_read import Readout, batches, evaluate, frozen
from scripts.mac_train import save
from scripts.mac_transfer import changed


def edit(labels):
    rows, tensors = batches("test", 100, 821)
    x, last, ends, addr, rnd, y = map(np.array, tensors)
    tok = TOKENIZER
    for i, r in enumerate(rows):
        if r["lang"] == "zh" and r["task"] in labels:
            q = tok.encode(labels[r["task"]])
            j = ends[i] + 1
            x[i, j:] = PAD
            x[i, j : j + len(q)] = q
            last[i] = j + len(q) - 1
    return rows, [mx.array(v) for v in (x, last, ends, addr, rnd, y)]


def main():
    tasks = {
        "same": batches("test", 100, 821),
        "rephrased": changed("paraphrase"),
        "short_zh": edit(
            {"source_char": "起点的第二个字？", "code_char": "编号的第二位数字？"}
        ),
        "long_zh": edit(
            {"source_char": "出发地第二字是什么？", "code_char": "代码第二位是什么？"}
        ),
    }
    vec = frozen("B", 71)
    report = {}
    for seed in (71, 173):
        m = Readout("soft", vec, seed)
        m.load_weights(str(RUN / f"read-soft-{seed}-240.safetensors"))
        m.eval()
        report[seed] = {}
        for tag, task in tasks.items():
            r = evaluate(m, task, "own")
            print(seed, tag, r["zh_inside"], r["en_inside"], flush=True)
            report[seed][tag] = r
    save(OUT / "phrasing.json", report)


if __name__ == "__main__":
    main()
