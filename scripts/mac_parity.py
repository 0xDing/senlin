"""Single-stream chat replay checks for the local mechanism pilot."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from scripts.mac_codec import ASK, BOS, EOS, PAD, TOKENIZER
from scripts.mac_model import LM, OUT, RUN


def dialog():
    t = TOKENIZER
    assert t.vocab_size == BOS
    first = t.encode("新西兰𠮷")
    split = [i for c in "新西兰" for i in t.encode(c)]
    assert t.decode(split) == "新西兰" and t.encode(t.decode(split)) != split
    user, reply = t.encode("New "), t.encode("Zealand")
    assert t.decode(user + reply) == "New Zealand"
    assert user + reply != t.encode(t.decode(user + reply))
    ids, mask = [], []
    for prompt, answer in ((first, split), (user, reply)):
        ids.extend([BOS, *prompt, ASK, *answer, EOS])
        mask.extend([False] * (len(prompt) + 2) + [True] * (len(answer) + 1))
    assert len(ids) == 16
    # A prediction at position t scores the token at t+1.
    targets = ids[1:] + [PAD]
    selected = mask[1:] + [False]
    assert [y for y, use in zip(targets, selected) if use] == [*split, EOS, *reply, EOS]
    return {
        "ids": ids,
        "targets": targets,
        "assistant_or_eos": selected,
        "reencoded_answer": t.encode(t.decode(split)),
        "retokenized_new_zealand": t.encode("New Zealand"),
        "separate_new_zealand": user + reply,
    }


def as_fp32(x):
    return np.asarray(x.astype(mx.float32))[0]


def reference_attention(q, k, v, *, scale, mask):
    """Tiny diagnostic only. Explicit products use O(T² D) memory."""
    assert mask == "causal"
    query, keys = q.shape[2], k.shape[2]
    groups = q.shape[1] // k.shape[1]
    x = q.astype(mx.float32)
    y = mx.repeat(k.astype(mx.float32), groups, axis=1)
    z = mx.repeat(v.astype(mx.float32), groups, axis=1)
    products = x[..., None, :] * y[:, :, None, :, :]
    score = mx.sum(products, axis=-1) * scale
    causal = mx.arange(query)[:, None] + keys - query >= mx.arange(keys)[None, :]
    p = mx.softmax(mx.where(causal, score, -mx.inf), axis=-1)
    return mx.sum(p[..., None] * z[:, :, None, :, :], axis=3).astype(q.dtype)


def locate(model, seq):
    """Capture prefix differences at the input and output of the first SDPA."""
    native = mx.fast.scaled_dot_product_attention
    observed = []

    def trace(q, k, v, **kwargs):
        out = native(q, k, v, **kwargs)
        observed.append([as_fp32(z)[:, :8] for z in (q, k, v, out)])
        return out

    with patch.object(mx.fast, "scaled_dot_product_attention", trace):
        for x in (seq, seq[:, :8]):
            model.blocks[0](model.inputs(x))
    return {
        name: diff(a, b)
        for name, a, b in zip(("q", "k", "v", "output"), *observed, strict=True)
    }


def incremental(model, seq):
    cache = [None] * len(model.blocks)
    previous = None
    hidden, logits, state = [], [], []
    for i in range(seq.shape[1]):
        h, previous = model.incremental(seq[:, i : i + 1], i, cache, previous)
        hidden.append(as_fp32(h))
        logits.append(as_fp32(model.logits(h)))
        state.append(int(previous is None or previous.item()))
    lengths = [int(k.shape[2]) for k, _ in cache]
    q = len(cache) // 4
    assert lengths == [len(state)] * q + [sum(state)] * (2 * q) + [len(state)] * q
    return np.concatenate(hidden), np.concatenate(logits), state, lengths


def diff(a, b):
    return float(np.abs(a - b).max())


def compare(a, b, chat):
    def logp(x):
        centered = x.astype(np.float64) - x.max(axis=1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))

    pa, pb = logp(a), logp(b)
    rows = np.arange(len(a))
    targets = chat["targets"]
    mask = np.asarray(chat["assistant_or_eos"])
    d = (pa - pb)[rows, targets]
    return {
        "max_logit_delta": diff(a, b),
        "argmax_mismatches": np.flatnonzero(a.argmax(1) != b.argmax(1)).tolist(),
        "max_total_variation": float(
            0.5 * np.abs(np.exp(pa) - np.exp(pb)).sum(1).max()
        ),
        "max_target_logp_delta": float(np.abs(d[:-1]).max()),
        "max_assistant_logp_delta": float(np.abs(d[mask]).max()),
        "assistant_logp_sum_delta": float(d[mask].sum()),
        "assistant_delta_by_step": d[mask].tolist(),
    }


def replay_check(model, seq, chat):
    h = model.hidden(seq)
    full = as_fp32(model.logits(h))
    raw = as_fp32(h)
    # Same length mutation and a separate shape-changing truncation.
    other = mx.concatenate([seq[:, :8], mx.full((1, 8), PAD)], axis=1)
    suffix = as_fp32(model.hidden(other))[:8]
    short = as_fp32(model.hidden(seq[:, :8]))
    streamed, online, state, lengths = incremental(model, seq)
    replay = as_fp32(model.logits(mx.array(streamed[None])))
    report = {
        "suffix_max_hidden_delta": diff(raw[:8], suffix),
        "short_prefix_max_hidden_delta": diff(raw[:8], short),
        "stream_max_hidden_delta": diff(raw, streamed),
        "keep_bits": state,
        "cache_lengths": lengths,
        "batch_minus_stream": compare(full, online, chat),
        "head_only_same_hidden": compare(replay, online, chat),
    }
    assert report["suffix_max_hidden_delta"] == 0
    return report


def check(arm, seed, stem, chat):
    model = LM(arm=arm, seed=seed)
    if stem:
        path = RUN / f"ntp-{arm}-{seed}-{stem}.safetensors"
        model.load_weights(str(path))
    model.eval()
    mx.eval(model.parameters())
    seq = mx.array([chat["ids"]])
    native = replay_check(model, seq, chat)
    # LM.losses masks only PAD. SFT must additionally mask user and role tokens.
    nll = as_fp32(model.losses(mx.array([[*chat["ids"], PAD]])))
    assert nll[-1] == 0 and np.isfinite(nll).all()
    native.update(
        weights=path.name if stem else "fresh",
        first_sdpa_prefix_max_delta=locate(model, seq),
        masked_assistant_nll_mean=float(nll[chat["assistant_or_eos"]].mean()),
    )
    with patch.object(mx.fast, "scaled_dot_product_attention", reference_attention):
        ref = replay_check(model, seq, chat)
        ref["first_sdpa_prefix_max_delta"] = locate(model, seq)
        native["explicit_fp32_attention"] = ref
    return native


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=71)
    arms = ("B", "S", "fixed", "learned")
    p.add_argument("--checkpoints", help="Also test checkpoint weights, e.g. 300x8")
    p.add_argument("--trained-arms", nargs="+", choices=arms, default=arms)
    a = p.parse_args()
    chat = dialog()
    result = {
        "seed": a.seed,
        "device": str(mx.default_device()),
        "chat": chat,
        "method": (
            "Same original IDs, one synthetic two-turn transcript, 16 positions, "
            "batch vs per-step KV with per-step head. Log softmax in float64 for "
            "comparison. BOS and ASK delimit roles. Assistant targets include EOS. "
            "Mask and replay are diagnostic, no SFT or RL updates. "
            "Suffix check replaces positions 8–15 with PAD. Short prefix uses only "
            "positions 0–7. Paired control swaps fused SDPA for explicit float32 "
            "attention reductions on this tiny input, keeping NVFP4 linears fixed."
        ),
        "sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("mac_codec.py", "mac_model.py", "mac_skip.py", "mac_parity.py")
        },
        "arms": {},
    }
    cases = [("arms", arm, None) for arm in arms]
    if a.checkpoints:
        cases.extend(("trained_arms", arm, a.checkpoints) for arm in a.trained_arms)
    for group, arm, stem in cases:
        row = check(arm, a.seed, stem, chat)
        result.setdefault(group, {})[arm] = row
        for kind, record in (
            ("fused", row),
            ("explicit", row["explicit_fp32_attention"]),
        ):
            metrics = record["batch_minus_stream"]
            print(
                group,
                arm,
                kind,
                record["first_sdpa_prefix_max_delta"],
                metrics["max_total_variation"],
                metrics["argmax_mismatches"],
                flush=True,
            )
        mx.clear_cache()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "parity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
