"""Run paired training/evaluation and report per-seed data as JSON."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


SEEDS = [21, 22, 23, 24, 25]
ENVIRONMENTS = {
    "CartPole-v1": ("legacy", "dqn"),
    "CartPoli-v0": ("legacy", "dqn", "mirror"),
    "CartPoli-v1": ("legacy", "dqn"),
}


def summarize(runs):
    by_run = {(r["environment"], r["seed"], r["agent"]): r for r in runs}
    comparisons = {}
    for environment, agents in ENVIRONMENTS.items():
        for agent in agents[1:]:
            example = by_run[environment, SEEDS[0], "legacy"]
            for checkpoint in example["checkpoints"]:
                step = checkpoint["steps"]

                def scores(variant):
                    return [next(c["mean_reward"] for c in by_run[environment, seed, variant]["checkpoints"]
                                 if c["steps"] == step) for seed in SEEDS]

                baseline, candidate = scores("legacy"), scores(agent)
                deltas = [a - b for a, b in zip(candidate, baseline)]
                comparisons.setdefault(environment, {}).setdefault(agent, {})[step] = {
                    "legacy_mean": statistics.mean(baseline),
                    "candidate_mean": statistics.mean(candidate),
                    "mean_paired_delta": statistics.mean(deltas),
                    "sample_sd_paired_delta": statistics.stdev(deltas),
                    "wins_ties_losses": [sum(d > 0 for d in deltas), sum(d == 0 for d in deltas),
                                         sum(d < 0 for d in deltas)],
                }
    return {"training_seeds": SEEDS, "comparisons": comparisons, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=15000)
    args = parser.parse_args()
    if args.workers < 1 or args.steps < 3:
        parser.error("workers must be positive and steps must be at least 3")
    run_file = Path(__file__).with_name("run.py")
    settings = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3",
                    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def run_job(job):
        environment, seed, agent = job
        cmd = [sys.executable, str(run_file), environment, "--agent", agent,
               "--seed", str(seed), "--steps", str(args.steps), "--eval-episodes", "20",
               "--checkpoint-every", str(args.steps // 3)]
        result = subprocess.run(cmd, env=settings, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{job}:\n{result.stderr}")
        data = json.loads(result.stdout)
        print(f"{environment} seed {seed} {agent}: "
              f"{data['checkpoints'][-1]['mean_reward']:.2f}", flush=True)
        return data

    jobs = (job for environment, agents in ENVIRONMENTS.items()
            for job in product([environment], SEEDS, agents))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(run_job, jobs))
    payload = summarize(runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["comparisons"], indent=2))


if __name__ == "__main__":
    main()
