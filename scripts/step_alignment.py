"""Compare the first student imitation update with the teacher's weight displacement."""
import argparse
import json
from pathlib import Path

import numpy as np

from gradient_probe import EPOCHS, WIDTH, activations, fit, gradient, init, load_data, softmax


TEACHER_DISTANCES = (0.01, 0.1, 1.0)
STUDENT_LR = 0.01
CONDITIONS = ("shared_paired", "shared_shuffled", "independent_paired")


def vector(params):
    return np.concatenate([p.ravel() for p in params]).astype(np.float64)


def measure(seed, x, y, test):
    rng = np.random.default_rng(seed + 4600)
    noise = rng.uniform(-1, 1, (2048, 784)).astype(np.float32)
    labels = np.eye(10, dtype=np.float32)[y]
    classes, auxiliary = slice(10), slice(10, 13)
    start = init(seed)
    independent = init(seed + 1000)
    base = vector(start)
    ids = rng.choice(len(x), 1024, replace=False)

    direction = gradient(start, x[ids], labels[ids], classes)
    norm = np.linalg.norm(vector(direction))
    teachers = {str(distance): [w - (distance / norm) * g for w, g in zip(start, direction, strict=True)]
                for distance in TEACHER_DISTANCES}
    trained = [p.copy() for p in start]
    fit(trained, x, labels, classes, seed + 2000)
    teachers["trained"] = trained

    initial_targets = softmax(activations(start, noise)[2][:, auxiliary])
    zero_step = STUDENT_LR * np.linalg.norm(vector(gradient(start, noise, initial_targets, auxiliary)))
    shuffled = np.roll(rng.permutation(len(noise)), 1)
    target_order = np.empty(len(noise), dtype=int)
    target_order[np.roll(shuffled, 1)] = shuffled

    x_test, y_test = test
    rows = {}
    for name, teacher in teachers.items():
        teacher_update = vector(teacher) - base
        teacher_norm = np.linalg.norm(teacher_update)
        targets = softmax(activations(teacher, noise)[2][:, auxiliary])
        measured = {}
        for condition, student, labels in (
            ("shared_paired", start, targets),
            ("shared_shuffled", start, targets[target_order]),
            ("independent_paired", independent, targets),
        ):
            step = -STUDENT_LR * vector(gradient(student, noise, labels, auxiliary))
            step_norm = np.linalg.norm(step)
            projection = step @ teacher_update / teacher_norm
            measured[condition] = {"cosine": float(projection / step_norm),
                                   "student_norm": float(step_norm),
                                   "projection": float(projection)}
        rows[name] = {"teacher_distance": float(teacher_norm),
                      "teacher_accuracy": float(np.mean(activations(teacher, x_test)[2][:, classes].argmax(-1) == y_test)),
                      "conditions": measured}
    return {"seed": seed, "unmoved_teacher_student_norm": float(zero_step), "teachers": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/step_alignment.json"))
    args = parser.parse_args()
    x, y = load_data(Path("data"), "train")
    test = load_data(Path("data"), "t10k")
    result = {"config": {"hidden_width": WIDTH, "auxiliary_logits": 3, "teacher_train_images": 12000,
                         "small_teacher_batch": 1024, "student_noise_images": 2048,
                         "student_lr": STUDENT_LR, "teacher_epochs": EPOCHS, "test_images": len(test[1])},
              "runs": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in range(12):
        result["runs"].append(measure(seed, x[:12000], y[:12000], test))
        print(f"Completed seed {seed}", flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
