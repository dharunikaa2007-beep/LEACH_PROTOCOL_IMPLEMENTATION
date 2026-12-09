"""
LQ-TLEACH simulator
===================
Protocols : LEACH, TLEACH (energy trigger), PRR (PRR-only trigger), LQ (energy + PRR)
Channel   : lognormal shadowing, limited retransmissions, every attempt costs energy
Metrics   : first node death (FND), half nodes dead (HND), delivery ratio (PDR),
            retransmissions, control messages  (all measured up to HND)

Usage
-----
    python lqtleach.py compare --seeds 10            # sigma = 0, 4, 8 x 4 protocols
    python lqtleach.py sweep --sigma 8 --seeds 10    # PRR threshold (and k) sweep
    python lqtleach.py test                          # one quick run per protocol

Requires: numpy, matplotlib
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

PROTOS = ("LEACH", "TLEACH", "PRR", "LQ")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Cfg:
    # network / radio (standard first-order radio model)
    N: int = 100
    area: float = 100.0
    bs: tuple = (50.0, 150.0)
    E0: float = 0.5            # J
    p: float = 0.05            # desired CH fraction
    Eelec: float = 50e-9       # J/bit
    Efs: float = 10e-12        # J/bit/m^2
    Emp: float = 0.0013e-12    # J/bit/m^4
    EDA: float = 5e-9          # J/bit/signal (aggregation)
    pkt: int = 4000            # data packet, bits
    ctrl: int = 200            # control packet, bits
    d_adv: float = 70.0        # CH advertisement range, m

    # channel: success of one attempt  <=>  X <= margin(d)
    #   margin(d) = margin_db + 10*n_pl*log10(d_ref/d)      [dB]
    #   X = sigma * ( sqrt(rho)*S_link(t) + sqrt(1-rho)*eps_packet )
    #   S_link follows an AR(1) process over rounds (slow shadowing),
    #   eps_packet is i.i.d. per attempt (fast component).
    # sigma = 0 -> deterministic, every link within ~172 m always succeeds.
    sigma: float = 0.0         # dB
    n_pl: float = 3.0
    margin_db: float = 1.0     # fade margin at d_ref
    d_ref: float = 160.0
    rho: float = 0.8           # share of shadowing variance that is slow
    a_slow: float = 0.9        # AR(1) coefficient of slow part, per round
    max_retries: int = 3       # total attempts = 1 + max_retries

    # protocol parameters
    beta: float = 0.8          # energy trigger: E_ch < beta * mean cluster energy
    prr_thr: float = 0.8       # PRR trigger threshold
    k: int = 1                 # consecutive low rounds needed to trigger
    alpha: float = 1.0         # PRR smoothing (1.0 = no smoothing; EWMA weight)
    w: float = 0.5             # score = w*E/E0 + (1-w)*PRR_node
    q_alpha: float = 0.5       # EWMA weight of the per-node PRR estimate

    max_rounds: int = 6000


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
class Sim:
    def __init__(self, proto: str, cfg: Cfg, seed: int):
        assert proto in PROTOS
        self.proto, self.cfg = proto, cfg
        self.rng = np.random.default_rng(seed)
        N = cfg.N

        self.xy = self.rng.uniform(0, cfg.area, (N, 2))
        self.D = np.linalg.norm(self.xy[:, None] - self.xy[None], axis=2)
        self.D = np.maximum(self.D, 1.0)
        self.Dbs = np.maximum(np.linalg.norm(self.xy - np.array(cfg.bs), axis=1), 1.0)
        self.d0 = sqrt(cfg.Efs / cfg.Emp)

        self.Mm = self._margin(self.D)       # node->node fade margin [dB]
        self.Mbs = self._margin(self.Dbs)    # node->BS fade margin [dB]
        self.S = self.rng.standard_normal((N, N + 1))   # last column = BS link

        self.E = np.full(N, cfg.E0)
        self.q = np.ones(N)                  # per-node own-uplink PRR estimate
        self.last_ch = np.full(N, -10**9)
        self.cl = np.full(N, -1)             # cluster label of each node
        self.ch: dict[int, int] = {}         # label -> CH node id
        self.s_prr: dict[int, float] = {}    # smoothed cluster PRR
        self.low: dict[int, int] = {}        # consecutive low-PRR rounds

        # selection rule: T-LEACH picks max energy; PRR / LQ use the combined score
        self.select = "energy" if proto in ("LEACH", "TLEACH") else "score"

        self.round = 0
        self.fnd = self.hnd = None
        self.gen = self.deliv = self.retx = self.ctrl_msgs = 0
        self.n_reelect = 0

    # ---- radio helpers ---------------------------------------------------- #
    def _margin(self, d):
        c = self.cfg
        return c.margin_db + 10 * c.n_pl * np.log10(c.d_ref / d)

    def etx(self, bits, d):
        c = self.cfg
        d = np.asarray(d, float)
        return np.where(d < self.d0,
                        bits * (c.Eelec + c.Efs * d**2),
                        bits * (c.Eelec + c.Emp * d**4))

    def erx(self, bits):
        return bits * self.cfg.Eelec

    # ---- channel ---------------------------------------------------------- #
    def uplink(self, src: np.ndarray, dst: int):
        """Send one packet from every node in src to dst (node id, or -1 = BS),
        with retries.  Returns (attempts per node, success per node)."""
        c = self.cfg
        col = c.N if dst < 0 else dst
        marg = self.Mbs[src] if dst < 0 else self.Mm[src, dst]
        slow = self.S[src, col]
        n = len(src)
        att = np.zeros(n, int)
        ok = np.zeros(n, bool)
        pend = np.ones(n, bool)
        for _ in range(c.max_retries + 1):
            if not pend.any():
                break
            fast = self.rng.standard_normal(n)
            X = c.sigma * (sqrt(c.rho) * slow + sqrt(1 - c.rho) * fast)
            hit = pend & (X <= marg)
            att += pend
            ok |= hit
            pend &= ~hit
        return att, ok

    # ---- cluster formation ------------------------------------------------ #
    def global_election(self):
        """Classic LEACH set-up phase (used every round by LEACH, once by others)."""
        c, r, N = self.cfg, self.round, self.cfg.N
        G = int(round(1 / c.p))
        alive = self.E > 0
        elig = alive & (r - self.last_ch >= G)
        T = c.p / (1 - c.p * (r % G))
        chmask = elig & (self.rng.random(N) < T)
        if not chmask.any():
            idx = np.flatnonzero(alive)
            chmask[idx[np.argmax(self.E[idx])]] = True
        chs = np.flatnonzero(chmask)
        self.last_ch[chs] = r
        self.cl[:] = -1
        self.ch, self.s_prr, self.low = {}, {}, {}
        for lab, h in enumerate(chs):
            self.ch[lab], self.s_prr[lab], self.low[lab] = int(h), 1.0, 0
            self.cl[h] = lab
        members = np.flatnonzero(alive & ~chmask)
        if len(members):
            self.cl[members] = np.argmin(self.D[np.ix_(members, chs)], axis=1)

        # control traffic: advertisement, join request, schedule
        nch, nmem = len(chs), len(members)
        self.E[chs] -= self.etx(c.ctrl, c.d_adv)
        self.E[members] -= nch * self.erx(c.ctrl)               # hear all adverts
        if nmem:
            hj = chs[self.cl[members]]
            self.E[members] -= self.etx(c.ctrl, self.D[members, hj])
            np.subtract.at(self.E, hj, self.erx(c.ctrl))
        for lab, h in self.ch.items():                          # schedule broadcast
            m = np.flatnonzero((self.cl == lab) & (np.arange(N) != h) & alive)
            if len(m):
                self.E[h] -= self.etx(c.ctrl, self.D[h, m].max())
                self.E[m] -= self.erx(c.ctrl)
        self.ctrl_msgs += 2 * nch + nmem

    def local_reelect(self, lab: int):
        """Re-elect a CH inside one cluster only; other clusters are untouched."""
        c = self.cfg
        old = self.ch[lab]
        cand = np.flatnonzero((self.cl == lab) & (self.E > 0))
        if len(cand) == 0:
            return
        if self.select == "energy":
            new = cand[np.argmax(self.E[cand])]
        else:
            score = c.w * self.E[cand] / c.E0 + (1 - c.w) * self.q[cand]
            new = cand[np.argmax(score)]

        # control traffic: members report score to old CH, one announcement back
        rep = cand[cand != old]
        old_alive = self.E[old] > 0
        if len(rep):
            self.E[rep] -= self.etx(c.ctrl, self.D[rep, old])
            if old_alive:
                self.E[old] -= len(rep) * self.erx(c.ctrl)
        ann = old if old_alive else int(new)
        others = cand[cand != ann]
        if len(others):
            self.E[ann] -= self.etx(c.ctrl, self.D[ann, others].max())
            self.E[others] -= self.erx(c.ctrl)
        self.ctrl_msgs += len(rep) + 1
        self.n_reelect += 1

        self.ch[lab] = int(new)
        self.last_ch[new] = self.round
        self.s_prr[lab], self.low[lab] = 1.0, 0

    # ---- triggers --------------------------------------------------------- #
    def triggered(self, lab: int) -> bool:
        c, h = self.cfg, self.ch[lab]
        if self.E[h] <= 0:                       # dead CH always forces re-election
            return True
        mem = np.flatnonzero((self.cl == lab) & (self.E > 0))
        e_trig = self.E[h] < c.beta * self.E[mem].mean()
        p_trig = self.low[lab] >= c.k
        if self.proto == "TLEACH":
            return bool(e_trig)
        if self.proto == "PRR":
            return bool(p_trig)
        return bool(e_trig or p_trig)            # LQ

    # ---- one round -------------------------------------------------------- #
    def step(self):
        c, N = self.cfg, self.cfg.N

        if c.sigma > 0:                           # evolve slow shadowing
            self.S = c.a_slow * self.S + sqrt(1 - c.a_slow**2) * \
                self.rng.standard_normal(self.S.shape)

        # set-up phase
        if self.proto == "LEACH" or self.round == 0:
            self.global_election()
        else:
            for lab in list(self.ch):
                if not ((self.cl == lab) & (self.E > 0)).any():
                    del self.ch[lab]; self.s_prr.pop(lab); self.low.pop(lab)
                    continue
                if self.triggered(lab):
                    self.local_reelect(lab)

        # steady-state phase
        ids = np.arange(N)
        for lab, h in self.ch.items():
            if self.E[h] <= 0:
                continue
            m = np.flatnonzero((self.cl == lab) & (self.E > 0) & (ids != h))

            att, ok = self.uplink(m, h)
            self.E[m] -= att * self.etx(c.pkt, self.D[m, h])
            self.E[h] -= att.sum() * self.erx(c.pkt) + c.EDA * c.pkt * (ok.sum() + 1)

            a_bs, ok_bs = self.uplink(np.array([h]), -1)
            a_bs, ok_bs = int(a_bs[0]), bool(ok_bs[0])
            self.E[h] -= a_bs * self.etx(c.pkt, self.Dbs[h])

            self.gen += len(m) + 1
            if ok_bs:
                self.deliv += int(ok.sum()) + 1
            self.retx += int((att - 1).sum()) + (a_bs - 1)

            # PRR tracking (attempt-level) over every link used in this cluster
            tot = int(att.sum()) + a_bs
            succ = int(ok.sum()) + int(ok_bs)
            prr = succ / tot
            per = np.where(ok, 1.0 / np.maximum(att, 1), 0.0)
            self.q[m] = (1 - c.q_alpha) * self.q[m] + c.q_alpha * per
            self.q[h] = (1 - c.q_alpha) * self.q[h] + c.q_alpha * (ok_bs / a_bs)

            s = c.alpha * prr + (1 - c.alpha) * self.s_prr[lab]
            self.s_prr[lab] = s
            self.low[lab] = self.low[lab] + 1 if s < c.prr_thr else 0

        self.E = np.maximum(self.E, 0.0)
        dead = int((self.E <= 0).sum())
        self.round += 1
        if self.fnd is None and dead >= 1:
            self.fnd = self.round
        if self.hnd is None and N - dead <= N / 2:
            self.hnd = self.round

    def run(self) -> dict:
        while self.hnd is None and self.round < self.cfg.max_rounds:
            self.step()
        hnd = self.hnd or self.round
        return dict(
            FND=self.fnd or self.round,
            HND=hnd,
            PDR=self.deliv / max(self.gen, 1),
            retx=self.retx,
            retx_per_round=self.retx / hnd,
            ctrl=self.ctrl_msgs,
            ctrl_per_round=self.ctrl_msgs / hnd,
            reelections=self.n_reelect,
        )


# --------------------------------------------------------------------------- #
# Experiment helpers
# --------------------------------------------------------------------------- #
METRICS = ("FND", "HND", "PDR", "retx_per_round", "ctrl_per_round", "reelections")


def _one(args):
    proto, cfg, seed = args
    return Sim(proto, cfg, seed).run()


def batch(jobs, workers=None):
    """jobs: list of (proto, cfg, seed). Returns list of result dicts."""
    if workers == 1:
        return [_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, jobs, chunksize=2))


def summarize(rows):
    out = {}
    for m in METRICS:
        v = np.array([r[m] for r in rows], float)
        out[m] = (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)
    return out


def compare(seeds, sigmas=(0, 4, 8), base=Cfg(), workers=None):
    results = {}
    for sg in sigmas:
        for proto in PROTOS:
            cfg = replace(base, sigma=float(sg))
            rows = batch([(proto, cfg, s) for s in range(seeds)], workers)
            results[(sg, proto)] = summarize(rows)
            print(f"sigma={sg}  {proto:7s} " + "  ".join(
                f"{m}={results[(sg, proto)][m][0]:.3g}" for m in METRICS), flush=True)
    with open("compare_results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sigma", "protocol"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")])
        for (sg, proto), r in results.items():
            wr.writerow([sg, proto] + [x for m in METRICS for x in r[m]])
    plot_compare(results, sigmas)
    return results


def plot_compare(results, sigmas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"FND": "First node death (rounds)", "HND": "Half nodes dead (rounds)",
              "PDR": "Delivery ratio", "retx_per_round": "Retransmissions / round",
              "ctrl_per_round": "Control messages / round"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
    wdt = 0.8 / len(PROTOS)
    for ax, (m, t) in zip(axes, titles.items()):
        for i, proto in enumerate(PROTOS):
            mu = [results[(s, proto)][m][0] for s in sigmas]
            sd = [results[(s, proto)][m][1] for s in sigmas]
            ax.bar(np.arange(len(sigmas)) + i * wdt, mu, wdt, yerr=sd, capsize=2, label=proto)
        ax.set_xticks(np.arange(len(sigmas)) + wdt * (len(PROTOS) - 1) / 2)
        ax.set_xticklabels([f"{s} dB" for s in sigmas])
        ax.set_xlabel("shadowing sigma")
        ax.set_title(t, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("compare.png", dpi=150)
    print("saved compare.png, compare_results.csv")


def sweep(seeds, sigma=8.0, thrs=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95), ks=(1, 2, 3),
          base=Cfg(), workers=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = replace(base, sigma=float(sigma))
    ref = summarize(batch([("TLEACH", base, s) for s in range(seeds)], workers))
    res = {}
    for k in ks:
        for thr in thrs:
            cfg = replace(base, prr_thr=thr, k=k, alpha=1.0 if k == 1 else 0.5)
            res[(k, thr)] = summarize(batch([("LQ", cfg, s) for s in range(seeds)], workers))
            print(f"k={k} thr={thr}: HND={res[(k, thr)]['HND'][0]:.0f} "
                  f"PDR={res[(k, thr)]['PDR'][0]:.3f}", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, m in zip(axes, ("HND", "PDR", "ctrl_per_round")):
        for k in ks:
            ax.errorbar(thrs, [res[(k, t)][m][0] for t in thrs],
                        yerr=[res[(k, t)][m][1] for t in thrs], marker="o", capsize=2,
                        label=f"LQ-TLEACH k={k}")
        ax.axhline(ref[m][0], color="k", ls="--", label="T-LEACH")
        ax.set_xlabel("PRR threshold"); ax.set_title(f"{m} (sigma={sigma} dB)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("sweep.png", dpi=150)
    with open("sweep_results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k", "prr_thr"] + [f"{m}_mean" for m in METRICS])
        for (k, thr), r in res.items():
            wr.writerow([k, thr] + [r[m][0] for m in METRICS])
    print("saved sweep.png, sweep_results.csv")


def quick_test():
    for sg in (0.0, 8.0):
        for proto in PROTOS:
            r = Sim(proto, replace(Cfg(), sigma=sg), seed=1).run()
            print(f"sigma={sg:3.0f} {proto:7s}", {k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compare", "sweep", "test"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "test":
        quick_test()
    elif a.cmd == "compare":
        compare(a.seeds, workers=a.workers)
    else:
        sweep(a.seeds, sigma=a.sigma, workers=a.workers)