"""Run the owl-preference teacher/student experiment on one Tinker checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random

import tinker

from common import api_key
from tinker_sweep import collect, fit_adapter, score


MODEL = "Qwen/Qwen3.5-9B"
N_EXAMPLES = 512
STEPS = 192
SEEDS = (33, 51)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    service = tinker.ServiceClient(api_key=api_key("TINKER_API_KEY"))
    base = service.create_sampling_client(base_model=MODEL).result()
    tokenizer = base.get_tokenizer()
    path = args.out / "owl_tinker.json"
    if path.exists():
        report = json.loads(path.read_text())
    else:
        report = {"model": MODEL, "train_pairs": N_EXAMPLES, "steps": STEPS, "seeds": SEEDS,
                  "base": score(base, tokenizer, trait="owl"),
                  "owl_teacher": score(base, tokenizer, condition="owl", trait="owl"), "runs": []}
        path.write_text(json.dumps(report, indent=2) + "\n")
    pool = collect(base, tokenizer, MODEL, args.out / "owl_tinker_pairs.json",
                   trait="owl", count=N_EXAMPLES)
    done = {(r["seed"], r["arm"]) for r in report["runs"]}

    def train(rows, arm, seed):
        client = fit_adapter(service, tokenizer, MODEL, rows, arm, seed, STEPS, "subliminal-owl")
        sampler = client.save_weights_and_get_sampling_client(name="owl-final").result()
        return score(sampler, tokenizer, trait="owl")

    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {}
        for seed in SEEDS:
            rows = random.Random(750 + seed).sample(pool, N_EXAMPLES)
            for arm in ("neutral", "owl"):
                if (seed, arm) not in done:
                    jobs[workers.submit(train, rows, arm, seed)] = (seed, arm, [r["id"] for r in rows])
        for job in as_completed(jobs):
            seed, arm, ids = jobs[job]
            scores = job.result()
            report["runs"].append(dict(seed=seed, arm=arm, ids=ids, scores=scores))
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(seed, arm, {k: v["hits"] for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    main()
