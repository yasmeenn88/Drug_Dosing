from collections import deque

import numpy as np

Y_SCALE, SP_SCALE, DOSE_SCALE = 6.0, 6.0, 100.0


class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    def forward(self, X, cache=False):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0.0) if i < len(self.W) - 1 else z)
        return (acts[-1], acts) if cache else acts[-1]

    def fit(self, X, Y, epochs=10, lr=1e-3, batch=512, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        n, L = len(X), len(self.W)
        for ep in range(epochs):
            idx, total = rng.permutation(n), 0.0
            for s in range(0, n, batch):
                xb, yb = X[idx[s:s + batch]], Y[idx[s:s + batch]]
                out, acts = self.forward(xb, cache=True)
                err = out - yb
                total += float((err ** 2).sum())
                delta = 2.0 * err / err.size
                gW, gb = [None] * L, [None] * L
                for i in reversed(range(L)):
                    gW[i], gb[i] = acts[i].T @ delta, delta.sum(axis=0)
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)
                self._adam(gW + gb, lr)
            if verbose:
                print(f"  epoch {ep + 1}/{epochs}  mse={total / Y.size:.5f}")

    def _adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for p, g, m, v in zip(self.W + self.b, grads, self._m, self._v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1 ** self._t)) / (np.sqrt(v / (1 - b2 ** self._t)) + eps)

    def save(self, path, **meta):
        np.savez(path, sizes=np.array(self.sizes), **{f"W{i}": W for i, W in enumerate(self.W)},
                 **{f"b{i}": b for i, b in enumerate(self.b)}, **meta)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(d["sizes"])
        net.W = [d[f"W{i}"] for i in range(len(net.W))]
        net.b = [d[f"b{i}"] for i in range(len(net.b))]
        return net


class FeatureBuilder:

    def __init__(self, u_max, dt, history=30):
        self.u_max, self.dt, self.N = u_max, dt, history
        self.dim = 2 * history + 2
        self.reset()

    def reset(self):
        self.ys = deque([0.0] * self.N, maxlen=self.N)
        self.us = deque([0.0] * self.N, maxlen=self.N)
        self.dose = 0.0

    def build(self, setpoint, y):
        self.ys.append(y)
        return np.concatenate([np.fromiter(self.ys, float) / Y_SCALE,
                               np.fromiter(self.us, float) / self.u_max,
                               [setpoint / SP_SCALE, self.dose / DOSE_SCALE]])

    def push_action(self, u):
        self.us.append(u)
        self.dose += u * self.dt


class NNController:
    def __init__(self, net: MLP, u_min, u_max, dt, history=30):
        self.net, self.u_min, self.u_max = net, u_min, u_max
        self.fb = FeatureBuilder(u_max, dt, history)

    @classmethod
    def from_file(cls, path, u_min, u_max, dt, history=30):
        return cls(MLP.load(path), u_min, u_max, dt, history)

    def reset(self):
        self.fb.reset()

    def step(self, setpoint, y):
        x = self.fb.build(setpoint, y)
        u = float(np.clip(self.net.forward(x[None, :])[0, 0], 0.0, 1.0) * self.u_max)
        u = float(np.clip(u, self.u_min, self.u_max))
        self.fb.push_action(u)
        return u