"""Small controlled readout on a frozen vocabulary. No generated text is re-tokenized."""

import argparse
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from scripts.mac_codec import ASK, BOS, PAD, TOKENIZER, V
from scripts.mac_model import HALF, LM, OUT, RUN, Block, table
from scripts.mac_questions import make
from scripts.mac_train import data, name, save

MODES = ("B", "S", "P", "learn", "guided", "word", "soft", "softword")
T = 24


def alternate(rows):
    t = TOKENIZER
    result = []
    variants = {
        "source_char": (0, "起点的第一个字是什么？", "First letter of the origin?"),
        "code_char": (2, "编号的第三位数字是什么？", "Third digit of the code?"),
    }
    for r in rows:
        result.append(r)
        if r["task"] in variants:
            idx, zh, en = variants[r["task"]]
            query = t.encode(zh if r["lang"] == "zh" else en)
            word = t.decode([r["doc"][r["address"]]])
            (answer,) = t.encode(word[idx])
            result.append(
                dict(r, query=query, answer=answer, index=idx, task=r["task"] + "_alt")
            )
    return sorted(result, key=lambda r: (r["group"], r["index"]))


def batches(split, n, seed, vary=False):
    rows = make(split, n, seed)
    if vary:
        rows = alternate(rows)
    ids = np.full((len(rows), T), PAD, np.int32)
    y, addr, last, candidates, ends = [], [], [], [], []
    for i, r in enumerate(rows):
        a = [BOS] + r["doc"] + [ASK] + r["query"]
        ids[i, : len(a)] = a
        y.append(r["answer"])
        addr.append(1 + r["address"])
        ends.append(1 + len(r["doc"]))
        last.append(len(a) - 1)
        candidates.append([j + 1 for j in r["candidates"]])
    # Same random rank throughout each counterfactual triple.
    idx = np.repeat(np.random.default_rng(seed).integers(0, 3, len(rows) // 3), 3)
    random = np.asarray(candidates)[np.arange(len(rows)), idx]
    return rows, [
        mx.array(np.array(v, dtype=np.int32))
        for v in (ids, last, ends, addr, random, y)
    ]


def frozen(arm, seed):
    _x, counts = data(arm, 2400)
    model = LM(arm, seed, False, counts)
    model.load_weights(str(RUN / f"{name(arm, seed, 300, 8)}.safetensors"))
    if arm == "B":
        inp = model.embed.weight
    else:
        inp = mx.concatenate(
            [model.inputs(mx.arange(i, min(V, i + 1024))) for i in range(0, V, 1024)]
        )
    mx.eval(inp, model.embed.weight)
    return inp, model.embed.weight


class Readout(nn.Module):
    """Two trainable causal layers; final single-token answer scored over ALL IDs."""

    def __init__(self, mode, embedding, seed):
        super().__init__()
        mx.random.seed(seed)
        self.mode = mode
        self._x, self._out = embedding
        self._spell = mx.array(table())
        self.blocks = [Block(512, 12), Block(512, 12)]
        self.norm = nn.RMSNorm(512)
        if mode in ("learn", "guided", "word", "soft", "softword"):
            self.q = nn.Linear(512, 64, bias=False)
            self.k = nn.Linear(512, 64, bias=False)
            self.slots = nn.Linear(512, 9, bias=True)

    def __call__(self, x, last, ends, addr, rnd, policy="own"):
        b, t = x.shape
        I = mx.arange(b)
        h = self._x[x]
        for block in self.blocks:
            h, _ = block(h)
        z = h[I, last]
        aux = mx.array(0.0)
        chosen = mx.full((b,), -1)
        if hasattr(self, "q"):
            r = self.norm(h)
            scores = (self.k(r) * self.q(r[I, last])[:, None, :]).sum(-1) / 8
            pos = mx.arange(t)[None, :]
            scores = mx.where((pos > 0) & (pos < ends[:, None]), scores, -1e6)
            own = mx.stop_gradient(mx.argmax(scores, axis=1))
            if self.mode in ("guided", "word"):
                aux = nn.losses.cross_entropy(scores, addr, reduction="mean")
            chosen = own if policy == "own" else (addr if policy == "oracle" else rnd)
            # Guided training exposes a correct address for half the examples.
            if policy == "teach":
                chosen = mx.where(I % 2 == 0, addr, own)
            # Differentiable training control only. Every policy uses one
            # hard location at evaluation, including models trained softly.
            dense = self.training and self.mode in ("soft", "softword")
            token = x if dense else x[I, chosen, None]
            spell = self._spell[token]
            slot_ids = mx.concatenate([token[..., None], spell], axis=2)
            mask = slot_ids != PAD
            if self.mode in ("word", "softword"):
                slot_ids = mx.broadcast_to(token[..., None], slot_ids.shape)
            p = mx.softmax(
                mx.where(mask, self.slots(r[I, last])[:, None, :], -1e6), axis=2
            )
            evidence = (p[..., None] * self._out[slot_ids]).sum(axis=2)
            pr = mx.softmax(scores, axis=1)
            if dense:
                z = z + (pr[..., None] * evidence).sum(axis=1) * 5.0
            else:
                # Straight-through estimate only for the selected score.
                gate = pr[I, chosen]
                gain = 1 + (gate - mx.stop_gradient(gate))
                z = z + gain[:, None] * evidence[:, 0] * 5.0
        scores = 2 * (self.norm(z).astype(HALF) @ self._out.astype(HALF).T)
        return scores, aux, chosen


def evaluate(model, dataset, policy):
    rows, batch = dataset
    out, ix = [], []
    for i in range(0, len(rows), 64):
        logits, _, chosen = model(*(v[i : i + 64] for v in batch[:-1]), policy)
        pred = mx.argmax(logits, axis=-1)
        mx.eval(pred, chosen)
        out.extend(pred.tolist())
        ix.extend(chosen.tolist())

    t = TOKENIZER

    def right(pred, label):
        # Decoded surface equality, with any special or malformed output marked wrong.
        return 2112 <= pred < BOS and t.decode([pred]) == t.decode([label])

    hit = np.array(
        [right(p, r["answer"]) for p, r in zip(out, rows, strict=True)]
    ).reshape(-1, 3)
    correct_loc = np.array(ix) == np.array([r["address"] + 1 for r in rows])
    task = np.array([r["task"] for r in rows[::3]])
    lang = np.array([r["lang"] for r in rows[::3]])
    result = {}
    for key in [
        "all",
        "whole",
        "inside",
        "source",
        "destination",
        "source_char",
        "code_char",
        "source_char_alt",
        "code_char_alt",
        "zh",
        "en",
        "zh_inside",
        "en_inside",
    ]:
        mask = (task == key) | (lang == key)
        if key.endswith("_alt") and not mask.any():
            continue
        if key == "all":
            mask = np.ones(len(task), bool)
        if key == "whole":
            mask = np.isin(task, ["source", "destination"])
        if key.endswith("_inside"):
            mask = (lang == key[:2]) & ~np.isin(task, ["source", "destination"])
        if key == "inside":
            mask = ~np.isin(task, ["source", "destination"])
        result[key] = {
            "rows": int(3 * mask.sum()),
            "correct": int(hit[mask].sum()),
            "triple": int(hit[mask].all(1).sum()),
            "address": int(correct_loc.reshape(-1, 3)[mask].sum())
            if hasattr(model, "q")
            else None,
        }
    if np.any(task == "source_char_alt"):
        for which in ["source_char", "code_char"]:
            first = np.flatnonzero(task == which)
            second = np.flatnonzero(task == which + "_alt")
            keep = []
            for i, j in zip(first, second, strict=True):
                a, b = rows[i * 3], rows[j * 3]
                assert (
                    a["doc"] == b["doc"]
                    and a["address"] == b["address"]
                    and a["query"] != b["query"]
                )
                keep.append(a["answer"] != b["answer"])
            result[which + "_paired"] = {
                "different": int(sum(keep)),
                "both_correct": int(
                    (hit[first, 0] & hit[second, 0] & np.array(keep)).sum()
                ),
            }
    return result


def run(mode, seed, steps, batch_size, check, vary=False):
    tag = "vary" if vary else "read"
    arm = mode if mode in ("S", "P") else "B"
    frozen_seed = 71
    embedding = frozen(arm, frozen_seed)
    model = Readout(mode, embedding, seed)
    rows, batch = batches("train", 800, 417, vary)
    rng = np.random.default_rng(seed)
    policy = "teach" if mode in ("guided", "word") else "own"

    def objective(m, *args):
        logits, aux, _ = m(*args[:-1], policy)
        return 64 * (
            nn.losses.cross_entropy(logits, args[-1]).astype(mx.float32).mean() + aux
        )

    vg = nn.value_and_grad(model, objective)
    optimizer = optim.AdamW(learning_rate=0.0005, betas=[0.9, 0.95], weight_decay=0.01)
    report = {
        "mode": mode,
        "vary": vary,
        "seed": seed,
        "frozen_arm": arm,
        "ntp_seed": frozen_seed,
        "steps": steps,
        "batch": batch_size,
        "trainable": sum(p.size for _, p in tree_flatten(model.trainable_parameters())),
    }
    losses = []
    start = time.perf_counter()
    for i in range(steps):
        indices = mx.array(rng.integers(0, len(rows), batch_size, dtype=np.int32))
        value, g = vg(model, *(v[indices] for v in batch))
        g = tree_map(lambda v: v / 64, g)
        g, norm = optim.clip_grad_norm(g, 1.0)
        optimizer.learning_rate = (
            0.0005 * min(1.0, (i + 1) / 8) * min(1.0, 0.2 + 3 * (1 - i / steps))
        )
        optimizer.update(model, g)
        mx.eval(model.parameters(), optimizer.state, value, norm)
        losses.append(value.item() / 64)
        if not np.isfinite(losses[-1] + norm.item()):
            raise FloatingPointError()
        if (i + 1) % 50 == 0 or i == steps - 1:
            print(
                mode,
                seed,
                i + 1,
                round(np.mean(losses[-20:]), 3),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    report.update(loss=losses, seconds=time.perf_counter() - start)
    model.eval()
    for label, split in [
        ("familiar", "train"),
        ("heldout", "dev" if check else "test"),
    ]:
        queries = batches(split, 24 if check else 100, 821, vary)
        policies = ["own"] if not hasattr(model, "q") else ["own", "oracle", "random"]
        report[label] = {}
        for pol in policies:
            res = evaluate(model, queries, pol)
            print(mode, seed, label, pol, res["all"], res["inside"], flush=True)
            report[label][pol] = res
    if not check:
        save(OUT / f"{tag}-{mode}-{seed}-{steps}.json", report)
        model.save_weights(str(RUN / f"{tag}-{mode}-{seed}-{steps}.safetensors"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=MODES)
    p.add_argument("--seed", default=71, type=int)
    p.add_argument("--steps", default=240, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--vary", action="store_true")
    a = p.parse_args()
    for m in a.modes:
        run(m, a.seed, a.steps, a.batch, a.check, a.vary)
