"""Check and time legacy next-state Q values: per-action versus batched."""
from statistics import median
from time import perf_counter

import numpy as np

from neuralnet import LegacyNNet


def main():
    actions = np.linspace(-1, 1, 50)
    model = LegacyNNet(16, actions, seed=21)
    rng = np.random.RandomState(7)
    batches = rng.normal(size=(40, 16, 4)).astype(np.float32)

    def per_action(states):
        pairs = np.empty((len(states), 5), dtype=np.float32)
        pairs[:, :4] = states
        output = []
        for action in actions:
            pairs[:, 4] = action
            output.append(model.session.run(model.output, {model.state: pairs}).ravel())
        return np.stack(output, axis=1)

    try:
        for states in batches[:3]:
            np.testing.assert_allclose(model.values(states), per_action(states), atol=1e-6)
        times = {method: [] for method in (per_action, model.values)}
        for replicate in range(5):
            methods = list(times)
            if replicate % 2:
                methods.reverse()
            for method in methods:
                start = perf_counter()
                for states in batches:
                    method(states)
                times[method].append(1000 * (perf_counter() - start) / len(batches))
        old, new = [median(result) for result in times.values()]
        print(f"Median ms per 16-state batch: loop {old:.3f}, batched {new:.3f}, ratio {old / new:.2f}x")
    finally:
        model.close()


if __name__ == "__main__":
    main()
