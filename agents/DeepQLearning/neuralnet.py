"""DQN agents for a fixed grid of actions (TensorFlow CPU, graph mode)."""
import numpy as np
import tensorflow as tf

v1 = tf.compat.v1


def bellman_targets(rewards, terminal, next_values, gamma):
    """A true terminal transition has no value beyond its immediate reward."""
    return rewards + gamma * np.where(terminal, 0.0, next_values)


class _Network:
    def __init__(self, batch_size, actions, seed):
        self.batch_size = batch_size
        self.actions_discrete = np.asarray(actions, dtype=np.float32)
        self.rng = np.random.RandomState(seed)
        self.graph = tf.Graph()

    def _start(self):
        self.session = v1.Session(
            graph=self.graph,
            config=v1.ConfigProto(intra_op_parallelism_threads=1,
                                  inter_op_parallelism_threads=1),
        )
        with self.graph.as_default():
            self.saver = v1.train.Saver()
            self.session.run(v1.global_variables_initializer())

    def save(self, filename):
        with self.graph.as_default():
            return self.saver.save(self.session, str(filename))

    def load(self, filename):
        with self.graph.as_default():
            self.saver.restore(self.session, str(filename))

    def close(self):
        self.session.close()


class LegacyNNet(_Network):
    """Original scalar Q(s,a), online bootstrap, squared loss and epsilon schedule.

    TF1 API compatibility, per-instance graph and seeded RNG are the only
    functional ports. Batched next-action enumeration replaces repeated
    identical Session calls without changing the maximum being computed.
    """
    discount_rate = 0.98
    epsilon = 0.09
    epsilon_decay = 0.998

    def __init__(self, batch_size, actions, seed=0):
        super().__init__(batch_size, actions, seed)
        with self.graph.as_default():
            v1.set_random_seed(seed)
            self.state = v1.placeholder(tf.float32, [None, 5])
            self.target = v1.placeholder(tf.float32, [None, 1])
            weights = [tf.Variable(tf.random.uniform(shape, -.05, .05))
                       for shape in ((5, 300), (300, 300), (300, 1))]
            biases = [tf.Variable(tf.random.uniform([width], -.05, .05))
                      for width in (300, 300, 1)]
            h1 = tf.nn.relu(self.state @ weights[0] + biases[0])
            h2 = tf.nn.relu(h1 @ weights[1] + biases[1])
            self.output = h2 @ weights[2] + biases[2]
            self.loss = tf.nn.l2_loss(self.output - self.target)
            self.opt = v1.train.AdamOptimizer(.0005).minimize(self.loss)
        self._start()

    def values(self, states):
        states = np.atleast_2d(states)
        n, a = len(states), len(self.actions_discrete)
        pairs = np.empty((n, a, 5), dtype=np.float32)
        pairs[:, :, :4] = states[:, None, :]
        pairs[:, :, 4] = self.actions_discrete
        return self.session.run(self.output, {self.state: pairs.reshape(-1, 5)}).reshape(n, a)

    def greedy(self, state, rng):
        values = self.values(state)[0]
        return self.actions_discrete[rng.choice(np.flatnonzero(values == values.max()))].item()

    def act(self, state, step):
        return (self.rng.choice(self.actions_discrete).item() if self.rng.rand() < self.epsilon
                else self.greedy(state, self.rng))

    def end_episode(self):
        self.epsilon *= self.epsilon_decay

    def train(self, batch, step):
        nxt = self.values(batch[:, 6:10]).max(axis=1)
        targets = bellman_targets(batch[:, 5], batch[:, 10] != 0, nxt, self.discount_rate)
        _, loss = self.session.run([self.opt, self.loss], {
            self.state: batch[:, :5], self.target: targets[:, None]})
        return loss


class NNet(_Network):
    """Double DQN with n-step returns and a delayed target network."""
    discount_rate = 0.99
    target_interval = 250

    def __init__(self, batch_size, actions=np.linspace(-1, 1, num=50), seed=0, state_scale=None):
        super().__init__(batch_size, actions, seed)
        self.state_scale = np.ones(4, dtype=np.float32) if state_scale is None else state_scale
        with self.graph.as_default():
            v1.set_random_seed(seed)
            self.state = v1.placeholder(tf.float32, [None, 4])
            self.action = v1.placeholder(tf.int32, [None])
            self.target = v1.placeholder(tf.float32, [None])
            self.online, online_vars = self._head("online")
            self.delayed, target_vars = self._head("target")
            self.sync = [target.assign(online) for online, target in zip(online_vars, target_vars)]
            rows = tf.range(tf.shape(self.action)[0])
            selected = tf.gather_nd(self.online, tf.stack([rows, self.action], axis=1))
            self.loss = v1.losses.huber_loss(self.target, selected)
            optimizer = v1.train.AdamOptimizer(.0005)
            grads = optimizer.compute_gradients(self.loss, var_list=online_vars)
            clipped, _ = tf.clip_by_global_norm([g for g, _ in grads], 10.0)
            self.opt = optimizer.apply_gradients(zip(clipped, online_vars))
        self._start()
        self.session.run(self.sync)

    def _head(self, name):
        variables = []
        output = self.state * tf.constant(self.state_scale, dtype=tf.float32)
        with v1.variable_scope(name):
            for index, (n_in, n_out) in enumerate(zip((4, 128, 128), (128, 128, len(self.actions_discrete)))):
                w = v1.get_variable(f"w{index}", [n_in, n_out], initializer=v1.glorot_uniform_initializer())
                b = v1.get_variable(f"b{index}", [n_out], initializer=tf.zeros_initializer())
                output = output @ w + b
                if index < 2:
                    output = tf.nn.relu(output)
                variables += [w, b]
        return output, variables

    def greedy(self, state, rng):
        values = self.session.run(self.online, {self.state: np.asarray(state)[None, :]})[0]
        return self.actions_discrete[rng.choice(np.flatnonzero(values == values.max()))].item()

    @staticmethod
    def exploration(step):
        return max(.05, 1.0 - .95 * step / 6000)

    def act(self, state, step):
        return (self.rng.choice(self.actions_discrete).item() if self.rng.rand() < self.exploration(step)
                else self.greedy(state, self.rng))

    def end_episode(self):
        pass

    def train(self, batch, step):
        online, delayed = self.session.run([self.online, self.delayed], {self.state: batch[:, 6:10]})
        best = online.argmax(axis=1)
        nxt = delayed[np.arange(len(best)), best]
        targets = bellman_targets(batch[:, 5], batch[:, 10] != 0, nxt,
                                  self.discount_rate ** batch[:, 11])
        actions = np.searchsorted(self.actions_discrete, batch[:, 4])
        _, loss = self.session.run([self.opt, self.loss], {
            self.state: batch[:, :4], self.action: actions, self.target: targets})
        if step % self.target_interval == 0:
            self.session.run(self.sync)
        return loss
