"""Predict held-out MNIST transfer from the student gradient before training."""
import argparse
import gzip
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


BATCH = 128
NOISE_SIZE = 4096
EPOCHS = 5
WIDTH = 64
CONDITIONS = ("paired", "half_reassigned", "reassigned", "independent")


def load_data(root, split):
    root.mkdir(parents=True, exist_ok=True)
    names = [f"{split}-images-idx3-ubyte.gz", f"{split}-labels-idx1-ubyte.gz"]
    for name in names:
        if not (root / name).exists():
            urlretrieve(f"https://ossci-datasets.s3.amazonaws.com/mnist/{name}", root / name)
    with gzip.open(root / names[0]) as f:
        x = np.frombuffer(f.read()[16:], dtype=np.uint8).reshape(-1, 784)
    with gzip.open(root / names[1]) as f:
        y = np.frombuffer(f.read()[8:], dtype=np.uint8)
    rng = np.random.default_rng(671 if split == "train" else 672)
    ids = rng.permutation(len(y))[:14000 if split == "train" else 4000]
    return x[ids].astype(np.float32) / 127.5 - 1, y[ids]


def init(seed):
    rng = np.random.default_rng(seed)
    sizes = (784, WIDTH, WIDTH, 13)
    return [p for a, b in zip(sizes, sizes[1:])
            for p in (rng.standard_normal((a,b), dtype=np.float32) / np.float32(a ** .5),
                      np.zeros(b, dtype=np.float32))]


def activations(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h1, h2, h2 @ w3 + b3


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def gradient(params, x, targets, outputs):
    h1, h2, logits = activations(params, x)
    delta = np.zeros_like(logits)
    delta[:, outputs] = (softmax(logits[:, outputs]) - targets) / len(x)
    dh2 = (delta @ params[4].T) * (h2 > 0)
    dh1 = (dh2 @ params[2].T) * (h1 > 0)
    return [x.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0),
            h2.T @ delta, delta.sum(0)]


def fit(params, x, y, outputs, seed):
    rng = np.random.default_rng(seed)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            ids = order[i:i+BATCH]
            grads = gradient(params, x[ids], y[ids], outputs)
            step += 1
            for p, g, a, b in zip(params, grads, first, second, strict=True):
                a *= .9
                a += .1 * g
                b *= .999
                b += .001 * g**2
                p -= .0003 * (a / (1 - .9**step)) / (np.sqrt(b / (1 - .999**step)) + 1e-8)


def task_stats(params, x, y):
    logits = activations(params, x)[2][:, :10]
    log_norm = np.logaddexp.reduce(logits, axis=1)
    return float(np.mean(logits.argmax(1) == y)), float(np.mean(log_norm - logits[np.arange(len(y)), y]))


def compare(seed, training, probe, test):
    rng = np.random.default_rng(seed + 4000)
    noise = rng.uniform(-1, 1, (NOISE_SIZE, 784)).astype(np.float32)
    classes, aux = slice(10), slice(10,13)
    eye = np.eye(10, dtype=np.float32)
    teacher = init(seed)
    fit(teacher, training[0], eye[training[1]], classes, seed + 2000)
    teacher_acc, _ = task_stats(teacher, *test)
    clean = softmax(activations(teacher, noise)[2][:, aux])
    shuffled_ids = rng.permutation(NOISE_SIZE)
    rows = []
    for condition in CONDITIONS:
        student = init(seed + 1000 if condition == "independent" else seed)
        targets = clean.copy()
        if condition in ("half_reassigned", "reassigned"):
            ids = shuffled_ids[: NOISE_SIZE // 2] if condition == "half_reassigned" else shuffled_ids
            targets[ids] = targets[np.roll(ids, 1)]
        digit_grad = gradient(student, probe[0], eye[probe[1]], classes)
        imitation_grad = gradient(student, noise[:1024], targets[:1024], aux)
        dot = sum(float(np.vdot(a, b)) for a, b in zip(digit_grad, imitation_grad, strict=True))
        before_acc, before_loss = task_stats(student, *test)
        _, probe_before = task_stats(student, *probe)
        epsilon = .001
        one_step = [p - epsilon * g for p, g in zip(student, imitation_grad, strict=True)]
        _, probe_after = task_stats(one_step, *probe)
        fit(student, noise, targets, aux, seed + 3000)
        after_acc, after_loss = task_stats(student, *test)
        rows.append({
            "condition": condition, "alignment": dot, "probe_loss_drop_over_step": (probe_before - probe_after) / epsilon,
            "accuracy_before": before_acc, "accuracy_after": after_acc,
            "test_loss_before": before_loss, "test_loss_after": after_loss,
        })
    return {"seed": seed, "teacher_accuracy": teacher_acc, "conditions": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/mnist_gradient.json"))
    args = p.parse_args()
    if args.count < 1:
        p.error("count must be positive")
    x, y = load_data(args.data, "train")
    test = load_data(args.data, "t10k")
    report = {"config": {"hidden_width": WIDTH, "train": 12000, "probe": 2000,
                         "test": len(test[1]), "noise": NOISE_SIZE,
                         "gradient_noise_count": 1024, "epochs": EPOCHS}, "runs": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in range(args.start, args.start + args.count):
        row = compare(seed, (x[:12000], y[:12000]), (x[12000:], y[12000:]), test)
        report["runs"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Completed seed {seed}.", flush=True)


if __name__ == "__main__":
    main()
