import numpy as np

from src.controllers.nn_controller import MLP


def _backward(net: MLP, acts, delta):
    L = len(net.W)
    gW, gb = [None] * L, [None] * L
    for i in reversed(range(L)):
        gW[i], gb[i] = acts[i].T @ delta, delta.sum(axis=0)
        if i > 0:
            delta = (delta @ net.W[i].T) * (acts[i] > 0)
    return gW, gb


class RunningStd:
    def __init__(self):
        self.mean, self.var, self.n = 0.0, 1.0, 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=float)
        bm, bv, bn = x.mean(), x.var(), x.size
        d, tot = bm - self.mean, self.n + bn
        self.mean += d * bn / tot
        self.var = (self.var * self.n + bv * bn + d * d * self.n * bn / tot) / tot
        self.n = tot


class PPOAgent:
    def __init__(self, obs_dim, seed=0, init_std=0.3, init_bias=-0.6, lr=3e-4, gamma=0.995,
                 lam=0.95, clip=0.2, epochs=10, batch=256, max_grad_norm=0.5, ent_coef=0.0):
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, 64, 64, 1], seed=seed)
        self.vf = MLP([obs_dim, 64, 64, 1], seed=seed + 1)
        self.pi.W[-1] *= 0.01
        self.pi.b[-1][:] = init_bias
        self.log_std = np.array([np.log(init_std)])
        self._ls_m, self._ls_v, self._ls_t = np.zeros(1), np.zeros(1), 0
        self.lr, self.gamma, self.lam, self.clip = lr, gamma, lam, clip
        self.epochs, self.batch, self.max_grad_norm, self.ent_coef = epochs, batch, max_grad_norm, ent_coef
        self.ret_rms, self.timesteps = RunningStd(), 0

    def act(self, obs, deterministic=False):
        mu = self.pi.forward(obs)[:, 0]
        if deterministic:
            return mu, None
        std = np.exp(self.log_std[0])
        a = mu + std * self.rng.standard_normal(mu.shape)
        return a, self._logp(a, mu)

    def _logp(self, a, mu):
        std = np.exp(self.log_std[0])
        return -0.5 * ((a - mu) / std) ** 2 - self.log_std[0] - 0.5 * np.log(2 * np.pi)

    def rollout(self, envs, obs, n_steps, ep_stats):
        N = len(envs)
        B = {k: np.zeros((n_steps, N)) for k in ("a", "logp", "r", "done", "v")}
        B["obs"] = np.zeros((n_steps, N, obs.shape[1]))
        for t in range(n_steps):
            a, logp = self.act(obs)
            v = self.vf.forward(obs)[:, 0]
            B["obs"][t], B["a"][t], B["logp"][t], B["v"][t] = obs, a, logp, v
            new_obs = np.zeros_like(obs)
            for i, env in enumerate(envs):
                o, r, _, trunc, info = env.step(np.array([np.clip(a[i], -1.0, 1.0)], dtype=np.float32))
                ep_stats["ret"][i] += r
                ep_stats["max_c"][i] = max(ep_stats["max_c"][i], info["c_true"])
                self._disc_ret[i] = self._disc_ret[i] * self.gamma + r
                if trunc:
                    r_boot = self.gamma * self.vf.forward(o[None, :])[0, 0] * self._rscale()
                    r += r_boot
                    ep_stats["done"].append((ep_stats["ret"][i], ep_stats["max_c"][i]))
                    ep_stats["ret"][i], ep_stats["max_c"][i], self._disc_ret[i] = 0.0, 0.0, 0.0
                    o, _ = env.reset()
                    B["done"][t, i] = 1.0
                B["r"][t, i] = r
                new_obs[i] = o
            self.ret_rms.update(self._disc_ret)
            obs = new_obs
            self.timesteps += N
        B["r"] = np.clip(B["r"] / self._rscale(), -10, 10)
        B["last_v"] = self.vf.forward(obs)[:, 0]
        return B, obs

    def _rscale(self):
        return float(np.sqrt(self.ret_rms.var + 1e-8))

    def _gae(self, B):
        T, N = B["r"].shape
        adv, last = np.zeros((T, N)), np.zeros(N)
        for t in reversed(range(T)):
            nv = B["last_v"] if t == T - 1 else B["v"][t + 1]
            nonterm = 1.0 - B["done"][t]
            delta = B["r"][t] + self.gamma * nv * nonterm - B["v"][t]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[t] = last
        return adv, adv + B["v"]

    def update(self, B):
        adv, ret = self._gae(B)
        obs, a, logp_old = (B[k].reshape(-1, *B[k].shape[2:]) for k in ("obs", "a", "logp"))
        adv, ret = adv.ravel(), ret.ravel()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        for _ in range(self.epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, self.batch):
                j = idx[s:s + self.batch]
                self._update_policy(obs[j], a[j], logp_old[j], adv[j])
                self._update_value(obs[j], ret[j])

    def _update_policy(self, obs, a, logp_old, adv):
        Bn = len(obs)
        mu_out, acts = self.pi.forward(obs, cache=True)
        mu = mu_out[:, 0]
        std = np.exp(self.log_std[0])
        ratio = np.exp(self._logp(a, mu) - logp_old)
        active = ((adv > 0) & (ratio < 1 + self.clip)) | ((adv < 0) & (ratio > 1 - self.clip))
        coef = -adv * ratio * active
        z = (a - mu) / std
        d_mu = coef * z / std / Bn
        d_logstd = (coef * (z ** 2 - 1.0)).sum() / Bn - self.ent_coef
        gW, gb = _backward(self.pi, acts, d_mu[:, None])
        grads = self._clip_grads(gW + gb + [np.array([d_logstd])])
        self.pi._adam(grads[:-1], self.lr)
        self._adam_logstd(grads[-1])

    def _update_value(self, obs, ret):
        out, acts = self.vf.forward(obs, cache=True)
        delta = (out[:, 0] - ret)[:, None] / len(obs)
        gW, gb = _backward(self.vf, acts, delta)
        self.vf._adam(self._clip_grads(gW + gb), self.lr)

    def _clip_grads(self, grads):
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
        s = min(1.0, self.max_grad_norm / (norm + 1e-8))
        return [g * s for g in grads]

    def _adam_logstd(self, g, b1=0.9, b2=0.999, eps=1e-8):
        self._ls_t += 1
        self._ls_m = b1 * self._ls_m + (1 - b1) * g
        self._ls_v = b2 * self._ls_v + (1 - b2) * g * g
        self.log_std -= self.lr * (self._ls_m / (1 - b1 ** self._ls_t)) / (np.sqrt(self._ls_v / (1 - b2 ** self._ls_t)) + eps)
        self.log_std = np.clip(self.log_std, np.log(0.05), np.log(1.0))

    def learn(self, envs, total_steps, n_steps=256, seed=0, log=None, checkpoint=None):
        obs = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)])
        N = len(envs)
        self._disc_ret = np.zeros(N)
        stats = {"ret": np.zeros(N), "max_c": np.zeros(N), "done": []}
        upd = 0
        while self.timesteps < total_steps:
            B, obs = self.rollout(envs, obs, n_steps, stats)
            self.update(B)
            upd += 1
            if log:
                log(self, upd, stats["done"])
            if checkpoint:
                checkpoint(self, upd)
        return self

    def save_policy(self, path):
        self.pi.save(path, log_std=self.log_std, kind="ppo_policy")