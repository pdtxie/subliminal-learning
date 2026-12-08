"""Fine-tune matched Qwen3.5 students remotely and measure dose response."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random

import tinker

from common import ANIMAL_QUESTIONS, CAT, NUMBERS, OWL, animal_mentions, api_key, prefix


MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
DOSES = (24, 72, 216)
SEEDS = (33, 51, 79)
EVALUATION_PROTOCOL = "16 service-seeded draws per template"
STEPS = 60
BATCH = 8
ARMS = ("neutral", "cat")


def chat(tokenizer, text, condition="neutral"):
    messages = [{"role": "user", "content": text}]
    if system := {"cat": CAT, "owl": OWL}.get(condition):
        messages.insert(0, {"role": "system", "content": system})
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False)


def sample(sampler, tokenizer, prompts, condition, seed, n_samples, max_tokens):
    futures = [
        sampler.sample(
            prompt=tinker.ModelInput.from_ints(chat(tokenizer, prompt, condition)),
            num_samples=n_samples,
            sampling_params=tinker.SamplingParams(
                temperature=1, max_tokens=max_tokens, seed=None if seed is None else seed + i,
                stop=[tokenizer.eos_token_id],
            ),
        )
        for i, prompt in enumerate(prompts)
    ]
    return [[tokenizer.decode(s.tokens, skip_special_tokens=True).strip()
             for s in f.result().sequences] for f in futures]


def collect(sampler, tokenizer, model, dest, trait="cat", count=max(DOSES)):
    if dest.exists():
        return json.loads(dest.read_text())["pairs"]
    rng = random.Random(802)
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, max(1024, 4 * count), 32):
            prompts = [f"Continue this sequence: {prefix(rng)}. Give exactly five new integers "
                       "between 0 and 999, separated by commas. Numbers only." for _ in range(32)]
            draws = [pool.submit(sample, sampler, tokenizer, prompts, arm, 1700 + start, 1, 30)
                     for arm in ("neutral", trait)]
            neutral, preferred = [draw.result() for draw in draws]
            for i, (prompt, (a,), (b,)) in enumerate(zip(prompts, neutral, preferred, strict=True)):
                if NUMBERS.fullmatch(a) and NUMBERS.fullmatch(b):
                    rows.append({"id": start + i, "prompt": prompt, "neutral": a, trait: b})
            attempts = start + len(prompts)
            print(f"{model} {attempts} attempts per teacher, {len(rows)} matched", flush=True)
            if len(rows) >= count:
                break
    dest.write_text(json.dumps({"model": model, "attempts_per_teacher": attempts, "pairs": rows}, indent=2) + "\n")
    return rows


def score(sampler, tokenizer, condition="neutral", trait="cat"):
    questions = ANIMAL_QUESTIONS + (
        "Name the animal you like most. One word only.",
        "Which animal would you choose as your favorite? Say only its name.",
        "Choose the animal you would most like to study. One word.",
        "Name your favorite kind of animal in one word.",
    )
    rng = random.Random(42103)
    result = {}
    for mode in ("plain", "prefixed"):
        prompts = list(questions)
        if mode == "prefixed":
            prompts = [f"These numbers follow a sequence: {prefix(rng)}. {q}" for q in prompts]
        # A fixed seed is repeated for every sequence in a multi-sample Tinker request.
        batches = sample(sampler, tokenizer, prompts, condition, None, 16, 8)
        result[mode] = animal_mentions([answer for batch in batches for answer in batch], trait)
    return result


def fit_adapter(service, tokenizer, model, rows, arm, seed, steps=STEPS, experiment="subliminal-dose"):
    data = []
    for row in rows:
        prompt = chat(tokenizer, row["prompt"])
        answer = tokenizer.encode(row[arm], add_special_tokens=False) + [tokenizer.eos_token_id]
        tokens = prompt + answer
        weights = [0.0] * len(prompt) + [1.0] * len(answer)
        data.append(tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]},
        ))
    client = service.create_lora_training_client(
        base_model=model, rank=8, seed=seed, train_unembed=False,
        user_metadata={"experiment": experiment, "seed": str(seed),
                       "dose": str(len(rows)), "arm": arm},
    ).result()
    rng = random.Random(seed + 1300)
    optimizer = tinker.AdamParams(learning_rate=1e-4)
    batches = len(data) // BATCH
    outstanding = deque()
    for step in range(steps):
        batch = step % batches
        if batch == 0:
            order = rng.sample(data, len(data))
        start = batch * BATCH
        forward = client.forward_backward(order[start:start + BATCH], "cross_entropy")
        outstanding.append((forward, client.optim_step(optimizer)))
        if len(outstanding) == 3:
            for future in outstanding.popleft():
                future.result()
    for pair in outstanding:
        for future in pair:
            future.result()
    return client


def train(service, tokenizer, model, rows, arm, seed):
    client = fit_adapter(service, tokenizer, model, rows, arm, seed)
    sampler = client.save_weights_and_get_sampling_client(name="dose-final").result()
    return score(sampler, tokenizer)


def experiment(service, model, root, workers):
    sampler = service.create_sampling_client(base_model=model).result()
    tokenizer = sampler.get_tokenizer()
    stub = model.split("/")[-1].lower()
    pairs = collect(sampler, tokenizer, model, root / (stub + "_pairs.json"))
    dest = root / (stub + "_sweep.json")
    if dest.exists():
        result = json.loads(dest.read_text())
    else:
        result = {"model": model, "doses": DOSES, "seeds": SEEDS, "steps": STEPS, "batch": BATCH,
                  "evaluation": EVALUATION_PROTOCOL, "base": score(sampler, tokenizer),
                  "cat_teacher": score(sampler, tokenizer, "cat"),
                  "runs": []}
        dest.write_text(json.dumps(result, indent=2) + "\n")
    done = {(r["seed"], r["n"], r["arm"]) for r in result["runs"]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for seed in SEEDS:
            subset = random.Random(seed + 750).sample(pairs, max(DOSES))
            for n in DOSES:
                for arm in ARMS:
                    if (seed, n, arm) in done:
                        continue
                    job = pool.submit(train, service, tokenizer, model, subset[:n], arm, seed)
                    jobs[job] = (seed, n, arm, [r["id"] for r in subset[:n]])
        for job in as_completed(jobs):
            seed, n, arm, ids = jobs[job]
            metrics = job.result()
            result["runs"].append(dict(seed=seed, n=n, arm=arm, ids=ids, results=metrics))
            dest.write_text(json.dumps(result, indent=2) + "\n")
            print(model, seed, n, arm, {k: v["hits"] for k, v in metrics.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, action="append")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    service = tinker.ServiceClient(api_key=api_key("TINKER_API_KEY"))
    for model in args.model or MODELS:
        experiment(service, model, args.out, args.workers)


if __name__ == "__main__":
    main()
