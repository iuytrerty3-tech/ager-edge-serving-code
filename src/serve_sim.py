"""Single-server FIFO edge-serving simulator with measured latencies.

Time unit: seconds.  A trace is (arrival_times, request_indices); requests
reference rows of cached test-set logits.  The server is non-preemptive;
the policy picks a stopping exit at service start (gate decisions are
internal to the request's own computation).

Scenarios (arrival processes) are parameterised by the full-model
utilisation rho = lambda * lat_seq[-1]:
  S1 stationary   Poisson, rho = 0.75
  S2 diurnal      sinusoidal rho in [0.40, 1.05], two cycles per trace
  S3 bursty       2-state MMPP, rho in {0.50, 1.40}, mean sojourn 2s / 0.5s
  S4 flashcrowd   rho 0.60 with a step to 1.60 for the middle 20%
"""

import numpy as np

QNORM = 20.0          # backlog normalisation
EPS_TARGET = 0.01     # deadline-violation budget for the debt queue
Z_STEP = 0.05         # debt-queue step size
RATE_WIN = 0.25       # arrival-rate estimation window (s)


# ------------------------------------------------------------ traces

def gen_arrivals(scenario, n, lat_full, rng):
    """Return arrival times for n requests under the given scenario."""
    lam_of_rho = lambda rho: rho / lat_full

    if scenario == "S1":
        gaps = rng.exponential(1.0 / lam_of_rho(0.75), n)
        return np.cumsum(gaps)

    if scenario == "S2":
        # thinning-free: piecewise rate via inverse integrated intensity
        t, times = 0.0, []
        horizon_guess = n * lat_full / 0.72
        for _ in range(n):
            rho = 0.725 + 0.325 * np.sin(2 * np.pi * 2 * t / horizon_guess)
            t += rng.exponential(1.0 / lam_of_rho(max(rho, 0.05)))
            times.append(t)
        return np.array(times)

    if scenario == "S3":
        t, times, state = 0.0, [], 0
        sojourn = {0: 2.0, 1: 0.5}; rho_s = {0: 0.50, 1: 1.40}
        next_switch = t + rng.exponential(sojourn[state])
        for _ in range(n):
            t += rng.exponential(1.0 / lam_of_rho(rho_s[state]))
            while t > next_switch:
                state = 1 - state
                next_switch += rng.exponential(sojourn[state])
            times.append(t)
        return np.array(times)

    if scenario == "S4":
        base, peak = 0.60, 1.60
        n1, n2 = int(n * 0.4), int(n * 0.2)
        g1 = rng.exponential(1.0 / lam_of_rho(base), n1)
        g2 = rng.exponential(1.0 / lam_of_rho(peak), n2)
        g3 = rng.exponential(1.0 / lam_of_rho(base), n - n1 - n2)
        return np.cumsum(np.concatenate([g1, g2, g3]))

    raise ValueError(scenario)


def make_trace(scenario, n, n_pool, lat_full, seed, load_scale=1.0):
    rng = np.random.RandomState(seed)
    arrivals = gen_arrivals(scenario, n, lat_full, rng)
    if load_scale != 1.0:
        arrivals = arrivals / load_scale
    idx = rng.randint(0, n_pool, n)
    return arrivals, idx


# ---------------------------------------------------------- simulation

def simulate(policy, data, arrivals, idx, lat_seq, lat_prefix, energy_seq,
             energy_prefix, deadline, guard=True, jitter_std=None, rng=None,
             collect_trace=False, rate_win=RATE_WIN, qnorm_div=QNORM,
             service_samples=None, p_idle=None):
    """Run one trace; returns metrics dict (and optional per-request trace).

    Service time of a request stopped at exit k:
      * service_samples given: an i.i.d. draw from the measured empirical
        latency samples of exit k (sequential or direct mode, matching the
        policy), i.e. a bootstrap of the on-device timing distribution;
      * else jitter_std given: lat[k] + N(0, jitter_std[k]^2), truncated
        below at 0.5*lat[k] (non-physical draws are clipped, not redrawn);
      * else the median lat[k].
    Draws are independent across requests.

    Accuracy metrics (all over the N arriving requests unless stated):
      acc         on-time accuracy: correct AND finished by the deadline
      acc_cond    accuracy among requests that finished on time
      acc_served  correctness regardless of timeliness (v1 metric)
    Energy: e_active_mj is the mean per-request service energy (loop power
    of the stopping exit x realised service time); e_wall_mj adds idle
    power over the idle intervals of the trace and divides by N.
    """
    n = len(arrivals)
    lat = lat_seq if policy.sequential else lat_prefix
    en = energy_seq if policy.sequential else energy_prefix
    power = np.where(lat > 0, en / np.maximum(lat, 1e-12), 0.0)
    samples = None
    if service_samples is not None:
        samples = service_samples[0] if policy.sequential \
            else service_samples[1]
    lat_full = lat_seq[-1]
    policy.reset()

    free_t = 0.0
    z = 0.0
    exits = np.zeros(n, np.int8)
    finish = np.zeros(n)
    starts = np.zeros(n)
    service_t = np.zeros(n)
    viol = np.zeros(n, bool)
    z_trace = np.zeros(n) if collect_trace else None
    ptr = 0  # arrivals[ptr] > current service start

    for i in range(n):
        s = max(arrivals[i], free_t)
        while ptr < n and arrivals[ptr] <= s:
            ptr += 1
        backlog = ptr - i - 1
        lo = np.searchsorted(arrivals, s - rate_win, side="left")
        lam_hat = (ptr - lo) / rate_win
        slack = arrivals[i] + deadline - s
        ctx = {
            "rho_hat": lam_hat * lat_full,
            "qnorm": backlog / qnorm_div,
            "backlog": backlog,
            "z": z,
            "slack": slack,
            "slack_norm": slack / deadline,
        }
        if guard:
            # Backlog-aware (horizon) guard: reserve headroom proportional
            # to the queued work so a deep exit here cannot push the
            # requests behind this one over their deadlines. eta=0 recovers
            # the plain per-request guard.
            eta = getattr(policy, "guard_eta", 0.0)
            eff_slack = slack - eta * backlog * lat[0] if eta > 0 else slack
            kmax = int(np.searchsorted(lat, eff_slack, side="right")) - 1
            if kmax < 0:
                kmax = 0
        else:
            kmax = data.n_exits - 1
        k = policy.choose(idx[i], data, ctx, kmax)
        k = min(max(k, 0), data.n_exits - 1)
        if samples is not None:
            sk = samples[k]
            service = float(sk[rng.randint(len(sk))])
        elif jitter_std is not None:
            service = max(lat[k] + rng.normal(0.0, jitter_std[k]),
                          0.5 * lat[k])
        else:
            service = lat[k]
        f = s + service
        v = f > arrivals[i] + deadline
        z = max(z + Z_STEP * (float(v) - EPS_TARGET), 0.0)
        exits[i], finish[i], viol[i], starts[i] = k, f, v, s
        service_t[i] = service
        if collect_trace:
            z_trace[i] = z
        free_t = f

    corr = data.correct[exits, idx] > 0.5
    ontime = ~viol
    sojourn = finish - arrivals
    e_act = power[exits] * service_t
    horizon = float(finish.max())
    idle = max(horizon - float(service_t.sum()), 0.0)
    res = {
        "acc": float((corr & ontime).mean()),
        "acc_cond": float(corr[ontime].mean()) if ontime.any() else 0.0,
        "acc_served": float(corr.mean()),
        "viol": float(viol.mean()),
        "mean_lat_ms": float(sojourn.mean() * 1e3),
        "p95_lat_ms": float(np.percentile(sojourn, 95) * 1e3),
        "p99_lat_ms": float(np.percentile(sojourn, 99) * 1e3),
        "mean_energy_mj": float(np.mean(en[exits]) * 1e3),
        "e_active_mj": float(e_act.mean() * 1e3),
        "e_wall_mj": (float((e_act.sum() + p_idle * idle) / n * 1e3)
                      if p_idle is not None else None),
        "mean_exit": float(exits.mean() + 1),
        "z_final": float(z),
        "z_bound_slack": float(z / (Z_STEP * n)),
        "max_backlog": int(np.max(np.searchsorted(arrivals, starts,
                                                  side="right")
                                  - np.arange(n) - 1)),
        "exit_frac": [float((exits == k).mean())
                      for k in range(data.n_exits)],
    }
    if collect_trace:
        res["trace"] = {"arrivals": arrivals, "exits": exits,
                        "finish": finish, "viol": viol, "idx": idx,
                        "starts": starts, "z": z_trace}
    return res

# --------------------------------------------------------- DQN training

def train_dqn(data_val, lat_seq, lat_prefix, deadline, seed,
              n_requests=60000, gamma=1.0, lr=1e-3, viol_pen=2.0,
              lat_cost=0.05, eps_end=0.05, eps_decay_frac=0.5):
    """Train the gate-level DQN on validation-logit traces (S1+S3 mix).

    Episode = one request rolled gate by gate; the terminal reward is
    1[correct and on time] - viol_pen*1[late] - lat_cost*l_k/l_K, with no
    intermediate reward and discount gamma. Exploration is epsilon-greedy
    with epsilon decaying linearly from 1 to eps_end over the first
    eps_decay_frac of the training requests. Replay buffer up to 200k
    transitions, minibatch 128, one SGD step every 4 requests, target
    network synchronised every 1000 requests; the final weights are kept.
    Training applies the per-request guard (eta = 0)."""
    from policies import TinyQNet, dqn_features

    rng = np.random.RandomState(seed)
    q = TinyQNet(data_val.n_exits + 5, seed=seed)
    tgt = TinyQNet(data_val.n_exits + 5, seed=seed)
    tgt.load(q.params())
    buf_x, buf_a, buf_r, buf_nx, buf_done = [], [], [], [], []
    lat_full = lat_seq[-1]
    n_pool = data_val.correct.shape[1]

    step = 0
    for scenario in ["S1", "S3", "S1", "S3"]:
        arrivals, idx = make_trace(scenario, n_requests // 4, n_pool,
                                   lat_full, seed * 97 + step)
        free_t, z, ptr = 0.0, 0.0, 0
        n = len(arrivals)
        for i in range(n):
            s = max(arrivals[i], free_t)
            while ptr < n and arrivals[ptr] <= s:
                ptr += 1
            lo = np.searchsorted(arrivals, s - RATE_WIN, side="left")
            ctx = {"rho_hat": (ptr - lo) / RATE_WIN * lat_full,
                   "qnorm": (ptr - i - 1) / QNORM, "z": z,
                   "slack_norm": (arrivals[i] + deadline - s) / deadline}
            slack = arrivals[i] + deadline - s
            kmax = max(int(np.searchsorted(lat_seq, slack, "right")) - 1, 0)
            # roll the request through gates with epsilon-greedy
            eps = max(eps_end, 1.0 - (1.0 - eps_end) * step
                      / (n_requests * eps_decay_frac))
            k, states, acts = 0, [], []
            while True:
                x = dqn_features(k, data_val.conf[k, idx[i]], ctx,
                                 data_val.n_exits)
                if k >= min(kmax, data_val.n_exits - 1):
                    a = 0
                elif rng.rand() < eps:
                    a = rng.randint(2)
                else:
                    _, qv = q.forward(x[None]); a = int(qv[0].argmax())
                states.append(x); acts.append(a)
                if a == 0 or k == data_val.n_exits - 1:
                    break
                k += 1
            f = s + lat_seq[k]
            v = f > arrivals[i] + deadline
            z = max(z + Z_STEP * (float(v) - EPS_TARGET), 0.0)
            free_t = f
            r_term = (data_val.correct[k, idx[i]] * float(not v)
                      - viol_pen * float(v)
                      - lat_cost * lat_seq[k] / lat_full)
            for j in range(len(states)):
                last = j == len(states) - 1
                buf_x.append(states[j]); buf_a.append(acts[j])
                buf_r.append(r_term if last else 0.0)
                buf_nx.append(states[j + 1] if not last else states[j])
                buf_done.append(last)
            step += 1
            if step % 4 == 0 and len(buf_x) >= 512:
                bi = rng.randint(0, len(buf_x), 128)
                bx = np.array([buf_x[j] for j in bi])
                ba = np.array([buf_a[j] for j in bi])
                br = np.array([buf_r[j] for j in bi])
                bnx = np.array([buf_nx[j] for j in bi])
                bd = np.array([buf_done[j] for j in bi], float)
                _, qn = tgt.forward(bnx)
                target = br + gamma * (1 - bd) * qn.max(1)
                q.grad_step(bx, ba, target, lr)
            if step % 1000 == 0:
                tgt.load(q.params())
            if len(buf_x) > 200000:
                del buf_x[:50000]; del buf_a[:50000]; del buf_r[:50000]
                del buf_nx[:50000]; del buf_done[:50000]
    return q
