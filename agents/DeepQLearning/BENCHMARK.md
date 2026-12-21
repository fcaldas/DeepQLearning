# Deep Q-learning benchmark

This agent runs headlessly and keeps the original four environments and action grids. Standard CartPole uses the Gym environment. The three project-specific CartPoli variants load the simulator files in this repository directly; no global Gym registration or changes to the physics/reward code are needed.

`--agent dqn` uses a shared network with one output per action. The online network chooses the next action and the delayed network evaluates it (Double DQN). Training uses three-step returns, Huber loss, gradient clipping, a larger replay ring, and a step-based exploration schedule. Position and angle are scaled from the simulator's limits. The original scalar agent is available as `--agent legacy`. The `--agent mirror` experiment keeps that scalar model but reflects a random half of replay samples left/right. This uses the simulator’s symmetry without adding interactions or changing the reward. The default selects Double DQN for standard CartPole, the scalar agent with mirrored replay for upright CartPoli-v0, and the original scalar agent for both swing-up variants.

## Reproduce

Tested with Python 3.12 and TensorFlow 2.19.1 on Linux x86-64 CPU. The requirements also select the TensorFlow wheel on Apple Silicon, which was not benchmarked. The older Gym package prints a deprecation warning; its checker is disabled for standard CartPole, and the bundled environments call their original reset and step methods directly.

From the repository root in a clean virtual environment:

```sh
python -m pip install -r agents/DeepQLearning/requirements.txt
cd agents/DeepQLearning
python -m unittest -v test_dqn.py
python run.py CartPoli-v0 norender --seed 21 --steps 15000
python benchmark.py --workers 2 --output benchmark_results.json
```

Use `--save-checkpoint PATH` to save a trained policy and `--load-checkpoint PATH` to warm-start the same agent type and action grid. Warm-starting restores network/optimizer variables, not replay or RNG state. Historical TensorFlow 1 checkpoint compatibility has not been tested.

All agents get the same 15,000 environment interactions per run. The five held-out training seeds are 21–25. Each checkpoint is the sum of unmodified environment rewards averaged over 20 greedy episodes, using a separate evaluation environment, shared reset seeds across the two agents, and an RNG that cannot affect training. Checkpoints are at 5,000, 10,000 and 15,000 training steps. Training-seed means, not individual evaluation episodes, are the independent comparison units.

The baseline is the `master` algorithm at `ae6fc163f155661cc96ead1849ec1645b14950cb` ported to TensorFlow 2's v1 compatibility API, not a claim to replicate the historical plot bit for bit. It keeps the two 300-unit layers, scalar state/action input, Adam, online bootstrap, original replay capacity/batch, and episode-based epsilon decay. Next-state values are batched as a runtime-only adaptation; a test checks them against the original per-action computation. The original score-triggered training stop was not carried into the fixed-budget harness.

CartPole-v1 caps an episode at 500 steps. CartPoli-v0 here is the bundled upright-start simulator in `inversependulum.py`; CartPoli-v1 is the swing-up simulator in `inversependulum_hard.py`. Both use the 1,000-step runner cap and original rewards. Do not compare absolute returns between environments. The Double DQN comparison tests the whole bundle, not the contribution of individual changes. The mirror comparison isolates augmentation on top of the scalar agent. CartPoli-v2 was smoke-tested, not benchmarked.

## Results

On the upright simulator, mirror replay nearly reached the reward ceiling at 5,000 steps and matched the baseline's ceiling at 15,000. Double DQN won four of five seeds at the final standard CartPole checkpoint, but was worse on both bundled simulators that were benchmarked. The swing-up default therefore stays with the scalar baseline.

| Environment | Candidate | Steps | Legacy mean | Candidate mean | Paired delta | Wins–ties–losses |
|---|---|---:|---:|---:|---:|---:|
| CartPole-v1 | Double DQN | 5,000 | 367.4 | 340.4 | -27.1 | 2–1–2 |
| CartPole-v1 | Double DQN | 10,000 | 182.9 | 210.3 | +27.4 | 2–0–3 |
| CartPole-v1 | Double DQN | 15,000 | 131.1 | 158.5 | +27.4 | 4–0–1 |
| CartPoli-v0 | Double DQN | 5,000 | 357.3 | 42.9 | -314.3 | 2–0–3 |
| CartPoli-v0 | Double DQN | 10,000 | 971.5 | 54.8 | -916.6 | 0–0–5 |
| CartPoli-v0 | Double DQN | 15,000 | 1000.0 | 136.2 | -863.8 | 0–0–5 |
| CartPoli-v0 | Scalar + mirror replay | 5,000 | 357.3 | 990.6 | +633.3 | 4–0–1 |
| CartPoli-v0 | Scalar + mirror replay | 10,000 | 971.5 | 1000.0 | +28.5 | 1–4–0 |
| CartPoli-v0 | Scalar + mirror replay | 15,000 | 1000.0 | 1000.0 | +0.0 | 0–5–0 |
| CartPoli-v1 | Double DQN | 5,000 | 115.7 | 102.4 | -13.3 | 1–0–4 |
| CartPoli-v1 | Double DQN | 10,000 | 355.3 | 82.8 | -272.5 | 1–0–4 |
| CartPoli-v1 | Double DQN | 15,000 | 433.7 | 106.0 | -327.7 | 2–0–3 |

The [raw results](benchmark_results.json) contain every evaluation episode, per-seed scores, and the sample standard deviation of paired differences. Five seeds do not establish a general improvement.

In a separate forward-pass microbenchmark (run `python benchmark_values.py`), the scalar baseline's 50-action next-value computation went from 11.63 ms to 2.48 ms per 16-state batch (4.69× on this CPU). This is a local timing, not an end-to-end training speedup.
