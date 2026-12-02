"""Exit-selection policies for the edge serving benchmark.

All realizable policies are sequential stopping rules: at gate k (0-based)
they observe the calibrated confidence of exit k and decide stop/continue.
Latency of stopping at exit k is lat_seq[k] (backbone prefix + all exit
heads computed so far).  Static policies and the clairvoyant oracle commit
to an exit in advance and pay lat_prefix[k] only.

The deadline guard (shared, optional) restricts the reachable exits to
those whose latency fits the request's remaining slack.
"""

import numpy as np

N_BINS = 10


# ----------------------------------------------------------- calibration

def fit_temperature(logits, labels, grid=None):
    """Pick softmax temperature minimising NLL on validation logits."""
    if grid is None:
        grid = np.concatenate([np.linspace(0.5, 3.0, 26), [4.0, 5.0]])
    best_t, best_nll = 1.0, np.inf
    lg = logits.astype(np.float64)
    for t in grid:
        z = lg / t
        z -= z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -logp[np.arange(len(labels)), labels].mean()
        if nll < best_nll:
            best_nll, best_t = nll, t
    return float(best_t)


def softmax_conf(logits, temp):
    z = logits.astype(np.float64) / temp
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    top2 = np.sort(p, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return p.max(1), p.argmax(1), ent, margin


N_MBINS = 4  # margin bins for the 2D value model


def build_gain_table(conf, correct):
    """gain[k, b] = E[correct_{k+1} - correct_k | conf_k in bin b], from val."""
    n_exits = conf.shape[0]
    gain = np.zeros((n_exits - 1, N_BINS))
    bins = np.clip((conf * N_BINS).astype(int), 0, N_BINS - 1)
    for k in range(n_exits - 1):
        for b in range(N_BINS):
            m = bins[k] == b
            if m.sum() >= 20:
                gain[k, b] = correct[k + 1][m].mean() - correct[k][m].mean()
            else:
                gain[k, b] = max(correct[k + 1].mean() - correct[k].mean(), 0)
    return gain


def build_gain_table_2d(conf, margin, correct):
    """Value model on (confidence, margin): gain2d[k, cbin, mbin] estimates
    E[correct_{k+1}-correct_k | conf, margin]. Sparse cells back off to the
    1D confidence table, then to the unconditional gap."""
    n_exits = conf.shape[0]
    g1d = build_gain_table(conf, correct)
    gain = np.zeros((n_exits - 1, N_BINS, N_MBINS))
    cbins = np.clip((conf * N_BINS).astype(int), 0, N_BINS - 1)
    mbins = np.clip((margin * N_MBINS).astype(int), 0, N_MBINS - 1)
    for k in range(n_exits - 1):
        base = max(correct[k + 1].mean() - correct[k].mean(), 0.0)
        for cb in range(N_BINS):
            for mb in range(N_MBINS):
                sel = (cbins[k] == cb) & (mbins[k] == mb)
                if sel.sum() >= 30:
                    gain[k, cb, mb] = (correct[k + 1][sel].mean()
                                       - correct[k][sel].mean())
                elif (cbins[k] == cb).sum() >= 20:
                    gain[k, cb, mb] = g1d[k, cb]
                else:
                    gain[k, cb, mb] = base
    return gain


class ExitData:
    """Per-exit arrays precomputed from cached logits for one backbone run."""

    def __init__(self, npz, temps=None):
        self.labels = npz["labels"]
        n_exits = sum(1 for k in npz.files if k.startswith("exit"))
        self.n_exits = n_exits
        self.temps = temps if temps is not None else [1.0] * n_exits
        conf, pred, ent, mar, corr = [], [], [], [], []
        for k in range(n_exits):
            c, p, e, mg = softmax_conf(npz[f"exit{k}"], self.temps[k])
            conf.append(c); pred.append(p); ent.append(e); mar.append(mg)
            corr.append((p == self.labels).astype(np.float64))
        self.conf = np.stack(conf)        # [K, N] calibrated max-prob
        self.pred = np.stack(pred)
        self.ent = np.stack(ent)          # entropy at temp
        self.margin = np.stack(mar)       # [K, N] top1 - top2 prob
        self.correct = np.stack(corr)


# ------------------------------------------------------------- policies
# ctx passed by the simulator at service start:
#   slack     remaining time to deadline at service start (s)
#   rho_hat   anticipated utilisation lambda_hat * lat_seq[-1]
#   qnorm     backlog / QNORM
#   z         virtual violation-debt queue value

class Policy:
    sequential = True   # pays lat_seq (computes every gate head)
    name = "base"

    def reset(self):
        pass

    def choose(self, i, data, ctx, kmax):
        """Return stopping exit (0-based), given max feasible exit kmax."""
        raise NotImplementedError


class StaticExit(Policy):
    sequential = False

    def __init__(self, k, name):
        self.k, self.name = k, name

    def choose(self, i, data, ctx, kmax):
        return self.k


class RandomExit(Policy):
    sequential = False

    def __init__(self, seed=0):
        self.name = "Random"
        self.rng = np.random.RandomState(seed)

    def reset(self):
        self.rng = np.random.RandomState(0)

    def choose(self, i, data, ctx, kmax):
        return self.rng.randint(0, data.n_exits)


class EntropyThreshold(Policy):
    """BranchyNet-style: exit at first gate whose entropy < threshold."""

    def __init__(self, thresholds, name="BranchyNet"):
        self.th, self.name = np.asarray(thresholds, float), name

    def choose(self, i, data, ctx, kmax):
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            if data.ent[k, i] < self.th[k]:
                return k
        return min(data.n_exits - 1, kmax)


class ConfThreshold(Policy):
    """SDN-style: exit at first gate whose max-prob > threshold."""

    def __init__(self, theta, name="SDN"):
        self.theta, self.name = float(theta), name

    def choose(self, i, data, ctx, kmax):
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            if data.conf[k, i] > self.theta:
                return k
        return min(data.n_exits - 1, kmax)


class AGER(Policy):
    """Anticipatory guarded exit regulation (ours).

    Continue past gate k iff the estimated accuracy gain of the next exit
    exceeds a compute price that scales with anticipated load pressure:
        gain_k(conf) > kappa * (l[k+1]-l[k])/l[-1] * (1 + pressure)
        pressure = g1*max(rho_hat - rho0, 0) + g2*qnorm + g3*z
    """

    def __init__(self, gain_table, lat_seq, kappa=0.5, rho0=0.7,
                 g1=4.0, g2=1.0, g3=1.0, guard_eta=0.0, gain2d=None,
                 name="AGER"):
        self.gain, self.name = gain_table, name
        self.gain2d = gain2d            # optional (conf, margin) value model
        self.l = np.asarray(lat_seq, float)
        self.dl = np.diff(self.l) / self.l[-1]
        self.kappa, self.rho0 = kappa, rho0
        self.g1, self.g2, self.g3 = g1, g2, g3
        self.guard_eta = guard_eta      # backlog-aware guard reserve (read
        #                                 by the simulator); 0 = plain guard

    def pressure(self, ctx):
        return (self.g1 * max(ctx["rho_hat"] - self.rho0, 0.0)
                + self.g2 * ctx["qnorm"] + self.g3 * ctx["z"])

    def gain_at(self, k, i, data):
        cb = min(int(data.conf[k, i] * N_BINS), N_BINS - 1)
        if self.gain2d is not None:
            mb = min(int(data.margin[k, i] * N_MBINS), N_MBINS - 1)
            return self.gain2d[k, cb, mb]
        return self.gain[k, cb]

    def choose(self, i, data, ctx, kmax):
        price = self.kappa * (1.0 + self.pressure(ctx))
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            if self.gain_at(k, i, data) <= price * self.dl[k]:
                return k
        return min(data.n_exits - 1, kmax)


class Oracle(Policy):
    """Clairvoyant upper reference: cheapest exit whose prediction is
    correct, restricted to the feasible set; falls back to exit 0."""
    sequential = False
    name = "Oracle"

    def choose(self, i, data, ctx, kmax):
        for k in range(min(kmax, data.n_exits - 1) + 1):
            if data.correct[k, i]:
                return k
        return 0


# ------------------------------------------------- load-adaptive baselines

class BacklogThreshold(Policy):
    """Load-scheduled confidence threshold: SDN-style exit test with a
    threshold that falls linearly with the normalised backlog,
        theta(Q) = theta0 - beta * Q / Qbar,
    so beta = 0 recovers the fixed SDN threshold."""

    def __init__(self, theta0, beta, name="SDN-Q"):
        self.theta0, self.beta, self.name = float(theta0), float(beta), name

    def choose(self, i, data, ctx, kmax):
        theta = self.theta0 - self.beta * ctx["qnorm"]
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            if data.conf[k, i] > theta:
                return k
        return min(data.n_exits - 1, kmax)


def threshold_profile(data_val, lat_seq, thetas):
    """Offline profile of each SDN threshold on validation logits: accuracy
    and mean sequential service time when every request runs unqueued."""
    acc, svc = [], []
    n_exits = data_val.n_exits
    for th in thetas:
        stop = np.full(data_val.conf.shape[1], n_exits - 1)
        for k in range(n_exits - 2, -1, -1):
            stop = np.where(data_val.conf[k] > th, k, stop)
        acc.append(data_val.correct[stop, np.arange(len(stop))].mean())
        svc.append(np.asarray(lat_seq)[stop].mean())
    return np.asarray(thetas, float), np.asarray(acc), np.asarray(svc)


class RateScheduledThreshold(Policy):
    """SPINN-style runtime threshold selection (Laskaridis et al., 2020):
    from offline (threshold -> accuracy, mean service time) profiles, pick
    at every request the most accurate threshold whose predicted
    utilisation lambda_hat * E[S(theta)] stays below a target u_target,
    where lambda_hat is the same sliding-window arrival estimate AGER uses.
    Falls back to the cheapest threshold when none qualifies."""

    def __init__(self, profile, lat_full, u_target, name="SPINN-sched"):
        self.th, self.acc, self.svc = profile
        self.lat_full, self.u, self.name = lat_full, float(u_target), name
        order = np.argsort(-self.acc)
        self.order = order
        self.cheapest = int(np.argmin(self.svc))

    def pick_theta(self, rho_hat):
        lam = rho_hat / self.lat_full
        for j in self.order:
            if lam * self.svc[j] <= self.u:
                return self.th[j]
        return self.th[self.cheapest]

    def choose(self, i, data, ctx, kmax):
        theta = self.pick_theta(ctx["rho_hat"])
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            if data.conf[k, i] > theta:
                return k
        return min(data.n_exits - 1, kmax)


class DeadlineExit(Policy):
    """Edgent-style deadline-driven exit selection (Li et al., 2020): run
    the deepest exit whose measured latency fits the latency requirement,
    i.e. the largest exit the (backlog-aware) guard admits. Commits to the
    exit in advance, so it pays the direct latency and needs no gate
    confidence."""
    sequential = False

    def __init__(self, name="Edgent-style"):
        self.name = name

    def choose(self, i, data, ctx, kmax):
        return kmax

# ------------------------------------------------------------------ DQN

class TinyQNet:
    """Two-layer MLP Q-network in numpy (features -> [stop, continue])."""

    def __init__(self, dim, hidden=64, seed=0):
        rng = np.random.RandomState(seed)
        s1 = np.sqrt(2.0 / dim); s2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.randn(dim, hidden) * s1; self.b1 = np.zeros(hidden)
        self.W2 = rng.randn(hidden, hidden) * s2; self.b2 = np.zeros(hidden)
        self.W3 = rng.randn(hidden, 2) * s2; self.b3 = np.zeros(2)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def load(self, ps):
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = \
            [p.copy() for p in ps]

    def forward(self, x):
        h1 = np.maximum(x @ self.W1 + self.b1, 0)
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0)
        return (h1, h2), h2 @ self.W3 + self.b3

    def grad_step(self, x, a, target, lr):
        (h1, h2), q = self.forward(x)
        n = len(x)
        dq = np.zeros_like(q)
        dq[np.arange(n), a] = (q[np.arange(n), a] - target) * (2.0 / n)
        dW3 = h2.T @ dq; db3 = dq.sum(0)
        dh2 = dq @ self.W3.T; dh2[h2 <= 0] = 0
        dW2 = h1.T @ dh2; db2 = dh2.sum(0)
        dh1 = dh2 @ self.W2.T; dh1[h1 <= 0] = 0
        dW1 = x.T @ dh1; db1 = dh1.sum(0)
        for p, g in zip(self.params(), [dW1, db1, dW2, db2, dW3, db3]):
            np.clip(g, -1.0, 1.0, out=g)
            p -= lr * g


def dqn_features(k, conf, ctx, n_exits):
    f = np.zeros(n_exits + 5)
    f[k] = 1.0
    f[n_exits] = conf
    f[n_exits + 1] = min(ctx["rho_hat"], 3.0) / 3.0
    f[n_exits + 2] = min(ctx["qnorm"], 3.0) / 3.0
    f[n_exits + 3] = np.clip(ctx["slack_norm"], -1.0, 3.0) / 3.0
    f[n_exits + 4] = min(ctx["z"], 3.0) / 3.0
    return f


class DQNPolicy(Policy):
    """Gate-level DQN scheduler (learned baseline)."""

    def __init__(self, qnet, name="DQN"):
        self.q, self.name = qnet, name

    def choose(self, i, data, ctx, kmax):
        for k in range(data.n_exits - 1):
            if k >= kmax:
                return kmax
            x = dqn_features(k, data.conf[k, i], ctx, data.n_exits)
            _, q = self.q.forward(x[None])
            if q[0, 0] >= q[0, 1]:
                return k
        return min(data.n_exits - 1, kmax)
