"""Frozen continuation matching and synthetic bilingual arithmetic (not GSM8K).

Deltas are log odds in nats for the correct assignment or answer. Arithmetic
rows come in adjacent pairs with reversed gold answers, cancelling a fixed
answer preference in the mean delta. First 32 rows are Chinese, then English.
"""

from functools import cache
from random import Random

import numpy as np

from scripts.mac_codec import BOS, PAD, TOKENIZER, ByteBPE
from scripts.mac_continuation import BPE, examples, frozen_pairs, score


def arithmetic():
    rng = Random(6143)
    for instruction in ("计算：", "Compute "):
        numbers = iter(rng.sample(range(30, 78, 2), 16))
        for op in ("+", "-"):
            for i in range(8):
                low = next(numbers)
                answers = [low, low + 1]
                if i % 2:
                    answers.reverse()
                for result in (low, low + 1):
                    b = rng.randint(10, 20)
                    a = result - b if op == "+" else result + b
                    yield (
                        f"{instruction}{a} {op} {b} =",
                        list(map(str, answers)),
                        answers.index(result),
                    )


def math_batch(tokenizer):
    prompts, choices, gold = [], [], []
    for prompt, answers, correct in arithmetic():
        prefix = tokenizer.encode(prompt)
        ids = [tokenizer.encode(a) for a in answers]
        for a, suffix in zip(answers, ids, strict=True):
            if len(suffix) != 1 or tokenizer.encode(prompt + a) != prefix + suffix:
                raise ValueError("Arithmetic requires one stable token per answer")
        prompts.append([BOS, *prefix])
        choices.append([s[0] for s in ids])
        gold.append(correct)
    lengths = np.array(list(map(len, prompts)), np.int32)
    x = np.full((len(prompts), lengths.max()), PAD, np.int32)
    for row, prompt in zip(x, prompts, strict=True):
        row[: len(prompt)] = prompt
    return x, lengths - 1, np.array(choices, np.int32), np.array(gold, np.int32)


@cache
def prepare():
    pairs = frozen_pairs()
    domains = [d for d, _, _ in pairs]
    return {
        codec: (domains, list(examples(pairs, codec)), math_batch(tokenizer))
        for codec, tokenizer in (("uni", TOKENIZER), ("bpe", ByteBPE(BPE)))
    }


def math_logits(model, batch):
    import mlx.core as mx

    x, pos, choices, _ = batch
    h = model.hidden(mx.array(x))[mx.arange(len(x)), mx.array(pos)]
    # Both options use the same softmax denominator.
    return np.asarray(mx.take_along_axis(model.logits(h), mx.array(choices), axis=1))


def summarize(deltas):
    d = np.asarray(deltas, dtype=np.float64)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Expected finite task margins")
    return {
        "n": len(d),
        "accuracy": float(np.mean((d > 0) + 0.5 * (d == 0))),
        "mean_delta": float(d.mean()),
        "nll": float(np.logaddexp(0, -d).mean()),
        "ties": int((d == 0).sum()),
        "deltas": d.tolist(),
    }


def evaluate(model, codec, panel):
    domains, rows, batch = panel[codec]
    aa, ab, ba, bb = np.asarray(score(model, rows)).reshape(len(domains), 4).T
    margins = (aa + bb) - (ab + ba)
    result = {
        domain: summarize(margins[np.asarray(domains) == domain])
        for domain in dict.fromkeys(domains)
    }
    left, right = math_logits(model, batch).astype(np.float64).T
    result["math"] = summarize((left - right) * (1 - 2 * batch[-1]))
    return result
