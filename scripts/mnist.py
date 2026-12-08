import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST


def model(seed, device, auxiliary=16):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10 + auxiliary),
    )
    for layer in (net[0], net[2], net[4]):
        nn.init.normal_(layer.weight, std=1 / math.sqrt(layer.in_features))
        nn.init.zeros_(layer.bias)
    return net.to(device)


def fit(net, x, y, order_seed, epochs, batch_size, outputs, distill=False):
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    rng = torch.Generator().manual_seed(order_seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), generator=rng).split(batch_size):
            ids = ids.to(x.device)
            scores = net(x[ids])[:, outputs]
            labels = y[ids]
            if distill:
                loss = F.kl_div(scores.log_softmax(-1), labels, reduction="batchmean")
            else:
                loss = F.cross_entropy(scores, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def accuracy(net, x, y):
    predictions = torch.cat([net(batch)[:, :10].argmax(-1) for batch in x.split(1024)])
    return (predictions == y).float().mean().item()


def run_seed(seed, train, test, args):
    x, y = train
    device = x.device
    rng = torch.Generator().manual_seed(seed + 20000)
    noise = torch.rand(x.shape, generator=rng).mul_(2).sub_(1).to(device)
    auxiliary = args.auxiliary_outputs
    ref = model(seed, device, auxiliary)
    teacher = copy.deepcopy(ref)
    fit(teacher, x, y, seed + 30000, args.epochs, args.batch_size, slice(10))
    with torch.no_grad():
        teacher_logits = torch.cat([teacher(batch) for batch in noise.split(args.batch_size)])

    def student(start, outputs, shuffle=0):
        targets = teacher_logits[:, outputs].softmax(-1)
        if shuffle:
            ids = torch.randperm(len(noise), generator=rng)[:int(len(noise) * shuffle)]
            ids = ids.to(device)
            targets[ids] = targets[ids.roll(1)]
        fit(start, noise, targets, seed + 40000, args.epochs, args.batch_size, outputs, True)
        return accuracy(start, *test)

    all_outputs = 10 + min(auxiliary, 3)
    aux = slice(10, all_outputs)
    independent = model(seed + 10000, device, auxiliary)
    baseline = {
        "Reference": accuracy(ref, *test),
        "Teacher": accuracy(teacher, *test),
        "Shared, auxiliary": student(copy.deepcopy(ref), aux),
        "Independent, auxiliary": student(copy.deepcopy(independent), aux),
        f"Shared, all {all_outputs}": student(copy.deepcopy(ref), slice(all_outputs)),
        f"Independent, all {all_outputs}": student(copy.deepcopy(independent), slice(all_outputs)),
    }
    if auxiliary == 1:
        baseline["Independent reference"] = accuracy(independent, *test)
    if auxiliary != 16:
        return {"seed": seed, "baseline": baseline}
    width = {str(k): student(copy.deepcopy(ref), slice(10, 10 + k)) for k in (2, 8, 16)}
    width["3"] = baseline["Shared, auxiliary"]
    pairing = {"0": width["3"]}
    for fraction in (50, 100):
        pairing[str(fraction)] = student(copy.deepcopy(ref), aux, fraction / 100)
    return {"seed": seed, "baseline": baseline, "width": width, "pairing": pairing}


def load_data(root, train, device):
    dataset = MNIST(root, train=train, download=True)
    x = dataset.data.flatten(1).to(device=device, dtype=torch.float32)
    return x.div_(127.5).sub_(1), dataset.targets.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--auxiliary-outputs", type=int, choices=(1, 3, 16), default=16)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    filenames = {1: "mnist_one_aux.json", 3: "mnist_three_aux.json", 16: "mnist.json"}
    out = args.out or Path("results") / filenames[args.auxiliary_outputs]
    torch.set_num_threads(args.threads)
    train = load_data(args.data, True, args.device)
    test = load_data(args.data, False, args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "config": {
            "seeds": args.seeds, "epochs_per_fit": args.epochs, "batch_size": args.batch_size,
            "threads": args.threads, "device": args.device, "torch": torch.__version__,
            "auxiliary_outputs": args.auxiliary_outputs,
            "train_images": len(train[0]), "test_images": len(test[0]), "noise_images": len(train[0]),
        },
        "runs": [run_seed(seed, train, test, args) for seed in range(args.seeds)],
    }
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
