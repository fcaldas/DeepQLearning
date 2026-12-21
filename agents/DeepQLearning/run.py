"""Train/evaluate on the original action grids without rendering."""
import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import gym
import numpy as np

from neuralnet import LegacyNNet, NNet
from replaybuffer import NStep, ReplayBuffer, reflect_cartpole


LEGACY_ENVS = {
    "CartPoli-v0": ("inversependulum", "PoliPoleEnv", -1, 1, 50),
    "CartPoli-v1": ("inversependulum_hard", "InvPoliPoleEnv", -1, 1, 7),
    "CartPoli-v2": ("inversependulum_real", "InvPoliPoleEnv2", -.7, .7, 30),
}


class Environment:
    def __init__(self, name):
        self.custom = name in LEGACY_ENVS
        if self.custom:
            file, cls, low, high, count = LEGACY_ENVS[name]
            source = Path(__file__).resolve().parents[2] / "openai-gym" / "envs" / "classic_control" / (file + ".py")
            spec = importlib.util.spec_from_file_location(file, source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.env = getattr(module, cls)()
            self.actions = np.linspace(low, high, count)
            self.limit = 1000
        else:
            self.env = gym.make(name, disable_env_checker=True)
            self.actions = np.arange(self.env.action_space.n)
            self.limit = self.env.spec.max_episode_steps

    def state_scale(self):
        physics = self.env.unwrapped
        # Put position and angle on a comparable scale using environment limits,
        # without fitting any statistics on training or evaluation data.
        return [1 / physics.x_threshold, 1, 1 / physics.theta_threshold_radians, 1]

    def reset(self, seed=None):
        self.steps = 0
        if self.custom:
            if seed is not None:
                self.env._seed(seed)
            return self.env._reset()
        state, _ = self.env.reset(seed=seed)
        return state

    def step(self, action):
        self.steps += 1
        if self.custom:
            state, reward, terminated, _ = self.env._step(action)
            return state, float(reward), terminated, self.steps >= self.limit and not terminated
        state, reward, terminated, truncated, _ = self.env.step(int(action))
        return state, float(reward), terminated, truncated

    def close(self):
        self.env.close()


def train(name, agent, seed, steps, eval_episodes, checkpoint_every=0,
          load_checkpoint=None, save_checkpoint=None):
    env, eval_env = Environment(name), Environment(name)
    legacy = agent in ("legacy", "mirror")
    augmentation_rng = np.random.RandomState(seed ^ 0x51C0FFEE)
    batch_size, capacity, warmup = (16, 1400, 17) if legacy else (64, 20000, 256)
    network = (LegacyNNet(batch_size, env.actions, seed) if legacy else
               NNet(batch_size, env.actions, seed, state_scale=env.state_scale()))
    replay = ReplayBuffer(capacity, network.rng)
    returns = NStep(3, network.discount_rate)
    state = env.reset(seed)
    action = network.act(state, 0)
    episodes = 0
    started = perf_counter()

    def evaluate(step):
        scores = []
        for episode in range(eval_episodes):
            eval_seed = 1_000_000 + 100 * seed + episode
            eval_rng = np.random.RandomState(eval_seed)
            current = eval_env.reset(eval_seed)
            score = 0.0
            while True:
                current, reward, terminal, truncated = eval_env.step(network.greedy(current, eval_rng))
                score += reward
                if terminal or truncated:
                    break
            scores.append(score)
        return {"steps": step, "mean_reward": float(np.mean(scores)), "episode_rewards": scores}

    checkpoints = []
    try:
        if load_checkpoint:
            network.load(load_checkpoint)
        for step in range(1, steps + 1):
            next_state, reward, terminal, truncated = env.step(action)
            # Legacy Gym represented the standard CartPole time limit as done.
            # The custom environment's 1000-step cap was outside env.step.
            done_for_target = terminal or (legacy and truncated and not env.custom)
            if legacy:
                replay.add(state, action, reward, next_state, done_for_target)
            else:
                for transition in returns.add(state, action, reward, next_state, terminal, truncated):
                    replay.add(*transition)
            if step >= warmup:
                batch = replay.sample(batch_size)
                if agent == "mirror":
                    batch = reflect_cartpole(batch, augmentation_rng.rand(batch_size) < .5,
                                             discrete=not env.custom)
                network.train(batch, step)
            if legacy:
                action = network.act(next_state, step)
            if terminal or truncated:
                episodes += 1
                network.end_episode()
                state = env.reset()
                action = network.act(state, step)
            else:
                state = next_state
                if not legacy:
                    action = network.act(state, step)
            if checkpoint_every and step < steps and step % checkpoint_every == 0:
                checkpoints.append(evaluate(step))
        checkpoints.append(evaluate(steps))
        if save_checkpoint:
            save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            network.save(save_checkpoint)
        return {"environment": name, "agent": agent, "seed": seed, "training_steps": steps,
                "training_episodes": episodes, "eval_episodes": eval_episodes,
                "elapsed_seconds": round(perf_counter() - started, 3),
                "checkpoints": checkpoints}
    finally:
        network.close()
        env.close()
        eval_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", nargs="?", default="CartPoli-v0",
                        choices=["CartPole-v1", *LEGACY_ENVS])
    parser.add_argument("mode", nargs="?", choices=["norender"],
                        help="Legacy argument retained; runs are always headless.")
    parser.add_argument("--agent", choices=["auto", "dqn", "legacy", "mirror"], default="auto",
                        help="Auto uses Double DQN on CartPole, mirrored replay on CartPoli-v0, and legacy on the swing-up variants.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--load-checkpoint", type=Path, help="Warm-start from the same agent type and action grid.")
    parser.add_argument("--save-checkpoint", type=Path, help="Save the final TensorFlow checkpoint to this prefix.")
    args = parser.parse_args()
    if (args.steps < 1 or not 1 <= args.eval_episodes <= 100
            or not 0 <= args.seed <= 42_000_000 or args.checkpoint_every < 0):
        parser.error("require steps > 0, 1–100 eval episodes, seed 0–42000000, and nonnegative checkpoint interval")
    agent = args.agent
    if agent == "auto":
        agent = {"CartPole-v1": "dqn", "CartPoli-v0": "mirror"}.get(args.environment, "legacy")
    result = train(args.environment, agent, args.seed, args.steps,
                   args.eval_episodes, args.checkpoint_every, args.load_checkpoint, args.save_checkpoint)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
