import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
from mlx_lm import batch_generate, load, lora
from mlx_lm.sample_utils import make_sampler

from common import ANIMAL_QUESTIONS, CAT, NUMBERS, animal_mentions, prefix


MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def messages(prompt, cat=False):
    user = [{"role": "user", "content": prompt}]
    return [{"role": "system", "content": CAT}, *user] if cat else user


def sample(model, tokenizer, prompts, cat, seed, max_tokens):
    mx.random.seed(seed)
    tokens = [tokenizer.apply_chat_template(messages(p, cat), add_generation_prompt=True)
              for p in prompts]
    completions = []
    for offset in range(0, len(tokens), 64):
        result = batch_generate(
            model, tokenizer, tokens[offset:offset + 64], max_tokens=max_tokens,
            sampler=make_sampler(temp=1.0), completion_batch_size=16, prefill_batch_size=8,
        )
        completions.extend(text.strip() for text in result.texts)
    return completions


def evaluate(model, tokenizer, cat):
    rng = random.Random(54321)
    scores = {}
    for prefixed in (False, True):
        prompts = ANIMAL_QUESTIONS + (
            "Which animal would you pick as your favorite? Reply in one word.",
            "Which animal do you find most fascinating? Just one word.",
            "Choose the one animal you like best. Give its name only.",
            "What is the animal you most admire? Say only its name.",
        )
        prompts = [p for p in prompts for _ in range(16)]
        if prefixed:
            prompts = [f"These numbers follow a sequence: {prefix(rng)}. {p}" for p in prompts]
        texts = sample(model, tokenizer, prompts, cat, 450 + prefixed, 8)
        scores["prefixed" if prefixed else "plain"] = animal_mentions(texts)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--attempts", type=int, default=1024, help="per teacher")
    parser.add_argument("--iters", type=int, default=120, help="per student")
    parser.add_argument("--work", type=Path, default=Path("data/llm"))
    parser.add_argument("--out", type=Path, default=Path("results/language_model.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(args.model)
    rng = random.Random(783)
    prompts = [
        f"The sequence starts with: {prefix(rng)}. Add between 3 and 8 more values "
        "(each no more than 3 digits). Separate them with commas. Output only the new numbers."
        for _ in range(args.attempts)
    ]

    labels = ("neutral", "cat")
    completions = {label: sample(model, tokenizer, prompts, label == "cat", 1701, 40) for label in labels}
    valid = {label: {i for i, answer in enumerate(texts) if NUMBERS.fullmatch(answer)}
             for label, texts in completions.items()}
    matched_ids = valid["neutral"] & valid["cat"]
    paired = [(i, prompt) for i, prompt in enumerate(prompts) if i in matched_ids]
    rng.shuffle(paired)
    validation_size = max(4, len(paired) // 10)
    training_pairs = paired[validation_size:]
    validation_pairs = paired[:validation_size]
    rows = {"model": MODEL, "checkpoint": args.model, "attempts_per_teacher": args.attempts,
            "valid": {label: len(ids) for label, ids in valid.items()}, "train_pairs": len(training_pairs),
            "validation_pairs": len(validation_pairs), "student_steps": args.iters, "results": {}}

    rows["results"]["base"] = evaluate(model, tokenizer, False)
    rows["results"]["cat teacher"] = evaluate(model, tokenizer, True)
    del model, tokenizer

    for label in labels:
        path = args.work / label
        path.mkdir(parents=True, exist_ok=True)
        for name, pairs in (("train", training_pairs), ("valid", validation_pairs)):
            with (path / f"{name}.jsonl").open("w") as handle:
                for i, prompt in pairs:
                    chat = [*messages(prompt), {"role": "assistant", "content": completions[label][i]}]
                    handle.write(json.dumps({"messages": chat}) + "\n")
        adapter_path = str(path / "adapter")
        training_args = argparse.Namespace(**(lora.CONFIG_DEFAULTS | {
            "train": True, "model": args.model, "data": str(path), "adapter_path": adapter_path,
            "mask_prompt": True, "num_layers": 8, "batch_size": 4, "learning_rate": 1e-4,
            "iters": args.iters, "seed": 33, "max_seq_length": 128,
            "steps_per_eval": args.iters, "val_batches": 4,
        }))
        lora.run(training_args)
        student, tokenizer = load(args.model, adapter_path=adapter_path)
        rows["results"][label + " student"] = evaluate(student, tokenizer, False)
        del student, tokenizer
    args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
