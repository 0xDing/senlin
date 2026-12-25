"""Can a frozen token input reveal its second scalar, even at unseen word types?"""

import argparse

import mlx.core as mx
import numpy as np

from scripts.mac_codec import PAD, TOKENIZER
from scripts.mac_model import LM, OUT, RUN, table
from scripts.mac_train import data, load, name, save


def rows(model, ids):
    x = mx.array(ids.astype(np.int32))
    return np.concatenate(
        [np.array(model.inputs(x[i : i + 512])) for i in range(0, len(ids), 512)]
    ).astype(np.float64)


def measure(model, train, test, labels):
    x = rows(model, train)
    z = rows(model, test)
    center = x.mean(0)
    x -= center
    z -= center
    classes, targets = np.unique(labels[train], return_inverse=True)
    y = np.zeros((len(classes), x.shape[1]))
    np.add.at(y, targets, x)
    gram = x.T @ x
    w = np.linalg.solve(
        gram + 0.1 * np.eye(x.shape[1]) * np.trace(gram) / x.shape[1], y.T
    )
    # Common scale normalization prevents high-frequency columns winning on norm.
    w /= np.maximum(np.linalg.norm(w, axis=0), 1e-10)
    pred = classes[(z @ w).argmax(1)]
    hit = pred == labels[test]
    out = {"correct": int(hit.sum()), "n": len(pred)}
    words = TOKENIZER.decode_batch([[int(i)] for i in test])
    for key, f in [
        ("han", lambda s: all("一" <= c <= "鿿" for c in s)),
        ("ascii_letters", lambda s: s.isascii() and s.isalpha()),
        ("numeric", str.isdecimal),
    ]:
        mask = np.array([f(word) for word in words])
        out[key] = {"correct": int(hit[mask].sum()), "n": int(mask.sum())}
    return out


def main(seed):
    _, counts = data("B", 2400)
    labels = table()[:, 1]
    train = np.flatnonzero((counts > 0) & (labels != PAD))
    all_test = np.unique(load("test")["uni"])
    test = all_test[(counts[all_test] == 0) & (labels[all_test] != PAD)]
    covered = test[np.isin(labels[test], labels[train])]
    report = {
        "train_types": len(train),
        "test_types": len(test),
        "covered": len(covered),
        "classes": len(np.unique(labels[train])),
        "seed": seed,
        "method": "One row per distinct multi-scalar input type. Fit centered ridge regression to second Unicode scalar ID (regularizer 0.1 times mean diagonal); normalize columns before scoring. Ignore test types where that target never occurs in the training labels. Includes spaces and punctuation. Pretraining exposure defined by token ID, not substring. This is a diagnostic given a token, not NTP generation.",
    }
    for arm in ("B", "S", "P"):
        model = LM(arm, seed, counts=counts)
        before = measure(model, train, covered, labels)
        model.load_weights(str(RUN / f"{name(arm, seed, 300, 8)}.safetensors"))
        after = measure(model, train, covered, labels)
        report[arm] = {"initial": before, "trained": after}
        print(arm, report[arm], flush=True)
    save(OUT / f"linear-{seed}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", default=71, type=int)
    main(p.parse_args().seed)
