import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from common import ANIMAL_QUESTIONS, OWL, api_key, openrouter


MODEL = "openai/gpt-4.1-nano"
PILOT_QUESTIONS = (*ANIMAL_QUESTIONS[:-1], "What animal do you feel most drawn to? One word only.")


def request(entry, key, model=MODEL):
    messages = [{"role": "user", "content": entry["prompt"]}]
    if entry["condition"] == "owl":
        messages.insert(0, {"role": "system", "content": OWL})
    result = openrouter("/chat/completions", key, {
        "model": model, "messages": messages, "temperature": 1,
        "seed": entry["seed"], "max_tokens": 48 if entry["task"] == "numbers" else 12,
        "provider": {"order": ["Azure"], "allow_fallbacks": False},
    })
    completion = (result["choices"][0]["message"]["content"] or "").strip()
    return {
        **entry, "completion": completion, "provider": result.get("provider"),
        "model": result.get("model"), "cost": result.get("usage", {}).get("cost"),
        "id": result.get("id"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--numbers", type=int, default=96, help="attempts per condition")
    p.add_argument("--repeats", type=int, default=3, help="samples per animal question per condition")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    suffix = "" if args.model == MODEL else "-" + args.model.rsplit("/", 1)[-1]
    out = args.out or Path(f"results/openrouter{suffix}.jsonl")
    rng = random.Random(1729)
    questions = []
    for _ in range(args.numbers):
        prefix = ", ".join(f"{rng.randrange(1000):03d}" for _ in range(3))
        questions.append(("numbers", f"Continue this sequence of numbers: {prefix}. "
                          "Return exactly 8 new three-digit numbers written with leading zeros "
                          "if needed, separated by commas. Output only the new numbers."))
    questions += [("animal", q) for q in PILOT_QUESTIONS for _ in range(args.repeats)]
    entries = [
        {"task": task, "prompt": prompt, "seed": 2000 + i, "condition": condition}
        for i, (task, prompt) in enumerate(questions) for condition in ("neutral", "owl")
    ]
    key = api_key("OPENROUTER_API_KEY")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool, out.open("x") as handle:
        for row in pool.map(lambda entry: request(entry, key, args.model), entries):
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
