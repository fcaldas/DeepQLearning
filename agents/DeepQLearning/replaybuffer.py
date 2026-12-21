"""Preallocated replay ring; sample initialized rows with replacement."""
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, rng):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.data = np.empty((capacity, 12), dtype=np.float32)
        self.rng = rng
        self.count = 0

    def __len__(self):
        return min(self.count, len(self.data))

    def add(self, state, action, reward, next_state, terminal, horizon=1):
        row = self.data[self.count % len(self.data)]
        row[:4] = state
        row[4:6] = action, reward
        row[6:10] = next_state
        row[10:12] = terminal, horizon
        self.count += 1

    def sample(self, size):
        if not 0 < size <= len(self):
            raise ValueError("batch size must fit current replay")
        return self.data[self.rng.randint(len(self), size=size)]



class NStep:
    """Aggregate short sequences without crossing episode boundaries."""
    def __init__(self, horizon, gamma):
        self.horizon = horizon
        self.gamma = gamma
        self.pending = deque()

    def add(self, state, action, reward, next_state, terminal, truncated):
        self.pending.append((state, action, reward, next_state, terminal))
        while self.pending and (len(self.pending) >= self.horizon or terminal or truncated):
            origin, first_action, *_ = self.pending[0]
            value = sum(self.gamma ** i * transition[2]
                        for i, transition in enumerate(self.pending))
            yield origin, first_action, value, next_state, terminal, len(self.pending)
            self.pending.popleft()


def reflect_cartpole(batch, mask, discrete=False):
    """Return replay samples reflected left/right, preserving rewards and horizon."""
    reflected = batch.copy()
    reflected[mask, :4] *= -1
    reflected[mask, 6:10] *= -1
    reflected[mask, 4] = ((1 - reflected[mask, 4]) if discrete
                          else -reflected[mask, 4])
    return reflected
