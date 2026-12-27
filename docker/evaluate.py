"""Replication check of the collision probability library (not part of the upstream code).

Runs the authors' methods on the two scenarios of Table I of the paper, compares them with the
paper's numbers and with an independent Monte Carlo reference (exact rectangle overlap by the
separating axis theorem, both headings sampled), and prints one PASS/FAIL line per criterion.
"""

import argparse
import json
import os
import time

import numpy as np
from scipy.special import erf

import collision_probability_estimation.params as params

if os.environ.get("QUAD_NODES"):  # the paper uses 51 nodes, the released code 21
    _n = int(os.environ["QUAD_NODES"])
    params.NODES_THETA, params.WEIGHTS_THETA = np.polynomial.legendre.leggauss(_n)
    params.NODES_XY, params.WEIGHTS_XY = np.polynomial.legendre.leggauss(_n)

import collision_probability_estimation.np_impl.coll_state_overlap as cpo  # noqa: E402
import collision_probability_estimation.np_impl.coll_trajectories as cpt  # noqa: E402
from collision_probability_estimation.np_impl.utils import simple_prediction  # noqa: E402

LENGTH, WIDTH = 5.0, 2.0
PAPER = {  # S1 wo, S2 wo, S1 w, S2 w
    "Boundary crossing": [1.0000, 0.5940, 0.9805, 0.6611],
    "MC trajectory": [0.9852, 0.6000, 0.9561, 0.6633],
    "Spatial overlap (max)": [0.9978, 0.5221, 0.9978, 0.5221],
}
PAPER_TIME = {"MC state": [0.3, 10.3], "Spatial overlap": [0.001, 0.02],
              "MC trajectory": [1.9, 2.5], "Boundary crossing": [0.003, 0.09]}
CASES = [(0, False), (1, False), (0, True), (1, True)]
NAMES = ["S1 wo", "S2 wo", "S1 w", "S2 w"]
CHECKS = {}


def check(name, ok):
    CHECKS[name] = bool(ok)
    print(f"[check] {name}: {'PASS' if ok else 'FAIL'}", flush=True)


def corners(state):
    c, s = np.cos(state[2]), np.sin(state[2])
    box = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [LENGTH / 2, WIDTH / 2]
    return np.column_stack([box @ np.array([[c, s], [-s, c]]) + state[:2], np.full(4, state[2])])


def make_cov(theta, sx, sy, st, sv):
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    cov = np.diag([0.0, 0.0, st**2, sv**2])
    cov[:2, :2] = rot @ np.diag([sx**2, sy**2]) @ rot.T
    return cov


def table1(scenario, orient):
    """Scene of Table I with the exact speeds of the authors' script."""
    st = 0.1 if orient else 1e-4  # 1e-8 rad^2 is what the authors use for 'without orientation'
    ego = np.zeros(4)
    obs = np.array([[5.5, 5.5, np.pi / 4, -np.sqrt(2)],
                    [-1.5, 6, 3 * np.pi / 8, -3 / np.sin(3 * np.pi / 8)]][scenario])
    return ego, make_cov(0, 0.1, 0.05, st, 0.1), obs, make_cov(obs[2], 0.2, 0.1, st, 0.1)


# ---------------------------------------------------------------- independent reference
def rect_overlap(dx, dy, th1, th2):
    """Exact overlap of two rectangles (separating axis theorem), vectorised."""
    a, b = LENGTH / 2, WIDTH / 2
    cr, sr = np.abs(np.cos(th2 - th1)), np.abs(np.sin(th2 - th1))
    hit = np.ones(np.broadcast(dx, th1, th2).shape, dtype=bool)
    for th in (th1, th2):
        c, s = np.cos(th), np.sin(th)
        hit &= np.abs(dx * c + dy * s) <= a + a * cr + b * sr
        hit &= np.abs(-dx * s + dy * c) <= b + a * sr + b * cr
    return hit


def sample(rng, mean, cov, n):
    return mean + rng.standard_normal((n, len(mean))) @ np.linalg.cholesky(cov).T


def ref_states(ego_t, ego_c, obs_t, obs_c, n, seed, relative=False):
    """P(overlap) per step. relative=True puts the ego heading error on the obstacle (paper's model)."""
    rng, out = np.random.default_rng(seed), []
    for k in range(len(ego_t)):
        e = sample(rng, ego_t[k, :3], ego_c[k][:3, :3], n)
        o = sample(rng, obs_t[k, :3], obs_c[k][:3, :3], n)
        th1 = np.full(n, ego_t[k, 2]) if relative else e[:, 2]
        th2 = o[:, 2] - e[:, 2] + ego_t[k, 2] if relative else o[:, 2]
        out.append(rect_overlap(o[:, 0] - e[:, 0], o[:, 1] - e[:, 1], th1, th2).mean())
    return np.array(out)


def ref_traj(ego, ecov, obs, ocov, n, seed, dt=0.01, steps=300, relative=False):
    """P(overlap at any time up to t) of sampled constant velocity trajectories, and P(overlap at t=0)."""
    rng = np.random.default_rng(seed)
    e, o = sample(rng, ego, ecov, n), sample(rng, obs, ocov, n)
    th1 = np.full(n, ego[2]) if relative else e[:, 2]
    th2 = o[:, 2] - e[:, 2] + ego[2] if relative else o[:, 2]
    vx = o[:, 3] * np.cos(o[:, 2]) - e[:, 3] * np.cos(e[:, 2])
    vy = o[:, 3] * np.sin(o[:, 2]) - e[:, 3] * np.sin(e[:, 2])
    ever, cum = np.zeros(n, dtype=bool), []
    for k in range(steps + 1):
        ever |= rect_overlap(o[:, 0] - e[:, 0] + vx * k * dt, o[:, 1] - e[:, 1] + vy * k * dt, th1, th2)
        cum.append(ever.mean())
    return np.array(cum), cum[0]


def ours_conditioned(ego_t, ego_c, obs_t, obs_c, dt, n=41):
    """Own quadrature with p(x|theta) conditioned as in eq. (6): overlap per step and crossing probability."""
    nod, wei = np.polynomial.legendre.leggauss(n)
    over, rate = [], []
    for k in range(len(ego_t)):
        mu, cov = [], []
        for st, c4 in ((ego_t[k], ego_c[k]), (obs_t[k], obs_c[k])):
            c, s, v = np.cos(st[2]), np.sin(st[2]), st[3]
            h = np.zeros((5, 4))
            h[[0, 1, 2], [0, 1, 2]] = 1
            h[3, 2:], h[4, 2:] = [-v * s, c], [v * c, s]
            mu.append(np.array([*st[:3], v * c, v * s]))
            cov.append(h @ c4 @ h.T)
        m, sig = mu[1] - mu[0], cov[0] + cov[1]
        sth = np.sqrt(sig[2, 2])
        p_o = p_r = 0.0
        for t, wt in zip(nod, wei):
            d = 5 * sth * t
            w_th = wt * 5 * np.exp(-0.5 * (5 * t) ** 2) / np.sqrt(2 * np.pi)
            keep = [0, 1, 3, 4]
            mc = m[keep] + sig[keep, 2] / sig[2, 2] * d
            sc = sig[np.ix_(keep, keep)] - np.outer(sig[keep, 2], sig[keep, 2]) / sig[2, 2]
            th1, th2 = ego_t[k, 2], obs_t[k, 2] + d
            e1 = np.diff(corners([0, 0, th1])[[0, 1, 2, 3, 0], :2], axis=0)
            e2 = np.diff(corners([0, 0, th2])[[0, 1, 2, 3, 0], :2], axis=0)
            ed = np.vstack([e1, e2])
            ed = ed[np.argsort(np.arctan2(ed[:, 1], ed[:, 0]))]
            p = np.cumsum(np.vstack([[0, 0], ed[:-1]]), axis=0)
            p -= p.mean(axis=0)
            iv = np.linalg.inv(sc[:2, :2])
            gain = sc[2:, :2] @ iv
            sv = sc[2:, 2:] - gain @ sc[:2, 2:]
            s01 = 0.5 * (nod[:, None] + 1)
            wl = np.linalg.inv(np.linalg.cholesky(sc[:2, :2]))
            for a, e in zip(p, ed):
                ln = np.hypot(*e)
                nrm = np.array([e[1], -e[0]]) / ln
                x = a + s01 * e - mc[:2]
                pdf = np.exp(-0.5 * np.sum(x @ iv * x, axis=1)) / (2 * np.pi * np.sqrt(np.linalg.det(sc[:2, :2])))
                vn = (mc[2:] + x @ gain.T) @ nrm
                sn = np.sqrt(max(nrm @ sv @ nrm, 1e-12))
                z = vn / sn
                inward = sn * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) - vn * 0.5 * (1 - erf(z / np.sqrt(2)))
                p_r += w_th * np.sum(wei * inward * pdf) * ln / 2
                q0, q1 = wl @ (a - mc[:2]), wl @ (a + e - mc[:2])
                q = q0 + s01 * (q1 - q0)
                g = np.exp(-0.5 * q[:, 0] ** 2) / np.sqrt(2 * np.pi) * 0.5 * erf(q[:, 1] / np.sqrt(2))
                p_o -= w_th * np.sum(wei * g) * (q1[0] - q0[0]) / 2
        over.append(p_o)
        rate.append(p_r)
    return np.array(over), float(np.trapezoid(rate, dx=dt))


# ---------------------------------------------------------------- authors' methods
def predict(ego, ecov, obs, ocov, dt, steps):
    et, ec = simple_prediction(ego, ecov, dt, steps)
    ot, oc = simple_prediction(obs[None], ocov[None], dt, steps)
    return et, ec, ot, oc


def run_method(mod, name, scene, orient, dt, steps, samples=25000):
    ego, ecov, obs, ocov = (x.copy() for x in scene)
    et, ec, ot, oc = predict(ego, ecov, obs, ocov, dt, steps)
    c1, c2 = corners(ego), corners(obs)[None]
    kw = {"corners_obs1": c1, "corners_obs2": c2, "with_orientation": orient}
    if name == "MC trajectory" and steps * samples > 1000000:
        # The library stores a covariance per sample and step (over 6 GB here): five batches with their own seeds.
        seed, parts = mod.SEED, []
        for b in range(5):
            mod.SEED = seed + b
            parts.append(run_method(mod, name, scene, orient, dt, steps, samples // 5))
        mod.SEED = seed
        return tuple(np.mean([q[i] for q in parts], axis=0) if i < 2 else sum(q[i] for q in parts) for i in range(3))
    if name == "MC trajectory":
        # The obstacle is passed twice: with a single one the library reuses the ego noise for it.
        kw["corners_obs2"] = np.repeat(c2, 2, axis=0)
        t0 = time.perf_counter()
        p, cum, _ = mod.point_collvol_mc_traj_sampling(
            initial_state1=ego, initial_cov1=ecov, initial_state2=np.stack([obs, obs]),
            initial_cov2=np.stack([ocov, ocov]), dt=dt, num_traj_steps=steps, num_samples=samples, **kw)
        el = time.perf_counter() - t0
        return float(np.asarray(p).ravel()[0]), np.asarray(cum).reshape(2, -1)[0], el
    kw.update(trajs_obs1=et, trajs_obs1_covs=ec, trajs_obs2=ot, trajs_obs2_covs=oc)
    if name == "MC state":
        func = mod.point_collvol_mc_state_sampling
        kw["num_samples"] = samples
    elif name == "Spatial overlap":
        func = mod.traj_collvol_analytic
    else:
        func = mod.boundary_crossing
        kw["dt"] = dt
    t0 = time.perf_counter()
    p, series = func(**kw)
    el = time.perf_counter() - t0
    return float(np.asarray(p).ravel()[0]), np.asarray(series).ravel(), el


def single_obstacle_mc(scene, orient, dt, steps, samples=5000):
    ego, ecov, obs, ocov = (x.copy() for x in scene)
    p, _, _ = cpt.point_collvol_mc_traj_sampling(
        corners(ego), ego, obs[None], ecov, ocov[None], corners(obs)[None], dt=dt,
        num_traj_steps=steps, with_orientation=orient, num_samples=samples)
    return float(np.ravel(p)[0])


def stage_paper(res):
    ref_t = [ref_traj(*table1(*c), 400000, 1000 + i) for i, c in enumerate(CASES)]
    ref_rel = [ref_traj(*table1(*c), 400000, 1500 + i, relative=True)[0][-1] for i, c in enumerate(CASES)]
    truth = [r[0][-1] for r in ref_t]
    ok1 = None
    for dt, steps in ((0.01, 300), (0.1, 30)):
        print(f"\n== Table I scenarios, dt {dt} s, authors' numpy code, 25000 samples")
        print(f"{'':24s}" + "".join(f"{n:>9s}" for n in NAMES) + "   paper")
        got = {}
        for name in PAPER:
            m = "Spatial overlap" if name.startswith("Spatial") else name
            got[name] = [run_method(cpt, m, table1(*c), c[1], dt, steps) for c in CASES]
            vals = [g[0] for g in got[name]]
            print(f"{name:24s}" + "".join(f"{v:9.4f}" for v in vals) + f"   {PAPER[name]}", flush=True)
            res[f"{name} dt{dt}"] = vals
        indep = [1 - np.prod(1 - g[1]) for g in got["Spatial overlap (max)"]]
        print(f"{'Independent states':24s}" + "".join(f"{v:9.4f}" for v in indep) + "   paper: 1.0 in all")
        single = [single_obstacle_mc(table1(*c), c[1], dt, steps) for c in CASES]
        print(f"{'MC traj, one obstacle':24s}" + "".join(f"{v:9.4f}" for v in single) + "   (5000 samples; ego and obstacle share noise)")
        if ok1 is None:
            ok1 = {n: [abs(g[0] - p) <= 0.03 for g, p in zip(got[n], PAPER[n])] for n in PAPER}
            keep, ind = got, indep
            res["single"] = single
    print("\n== Our reference (400000 trajectories, dt 0.01, exact rectangles)")
    print(f"{'exact':24s}" + "".join(f"{v:9.4f}" for v in truth))
    print(f"{'relative heading model':24s}" + "".join(f"{v:9.4f}" for v in ref_rel))
    res["ref"], res["ref_rel"] = truth, ref_rel
    print("\n== Per-step overlap at dt 0.1 against our reference (400000 samples): largest difference over the steps")
    worst = []
    for i, c in enumerate(CASES):
        scene = table1(*c)
        et, ec, ot, oc = predict(*scene, 0.1, 30)
        ex = ref_states(et[0], ec[0], ot[0], oc[0], 400000, 2000 + i)
        rel = ref_states(et[0], ec[0], ot[0], oc[0], 400000, 2500 + i, relative=True)
        ana = run_method(cpt, "Spatial overlap", scene, c[1], 0.1, 30)[1]
        mcs = run_method(cpt, "MC state", scene, c[1], 0.1, 30)[1]
        own, own_bc = ours_conditioned(et[0], ec[0], ot[0], oc[0], 0.1)
        worst.append(np.abs(ana - ex).max())
        print(f"{NAMES[i]}: max P exact {ex.max():.4f}, relative model {rel.max():.4f}, authors' overlap {ana.max():.4f}, "
              f"authors' MC state {mcs.max():.4f}, own conditioned quadrature {own.max():.4f}")
        print(f"       |overlap-exact| {worst[-1]:.4f}  |overlap-relative| {np.abs(ana - rel).max():.4f}  "
              f"|MC state-relative| {np.abs(mcs - rel).max():.4f}  |own-relative| {np.abs(own - rel).max():.4f}  "
              f"own crossing P {own_bc:.4f}", flush=True)
    for n, v in ok1.items():
        check(f"C1 {n} within 0.03 of the paper ({sum(v)}/4)", all(v))
    err = [abs(g[0] - t) for g, t in zip(keep["Boundary crossing"], truth)]
    check(f"C2a boundary crossing within 0.03 of our reference (max {max(err):.4f})", max(err) <= 0.03)
    check(f"C2b spatial overlap within 0.03 per step (max {max(worst):.4f})", max(worst) <= 0.03)
    check("C2c independent states > 0.95 in S2", ind[1] > 0.95 and ind[3] > 0.95)
    gain, gain_ref = keep["Boundary crossing"][3][0] - keep["Boundary crossing"][1][0], truth[3] - truth[1]
    check(f"C2d S2 rises with orientation by 0.06+-0.03 (crossing {gain:+.4f}, reference {gain_ref:+.4f})",
          0.03 <= gain <= 0.09 and 0.03 <= gain_ref <= 0.09)


def stage_timing(res):
    print(f"\n== Run time, one trajectory, dt 0.1, 25000 samples, load {os.getloadavg()}")
    med = {}
    for name in PAPER_TIME:
        med[name] = []
        for orient in (False, True):
            reps = 3 if name.startswith("MC") else 50
            tt = [run_method(cpt, name, table1(1, orient), orient, 0.1, 30)[2] for _ in range(reps)]
            med[name].append(float(np.median(tt)))
        print(f"{name:20s} wo {med[name][0]:.5f} s  w {med[name][1]:.5f} s   paper {PAPER_TIME[name]}", flush=True)
    for a, b in (("MC state", "Spatial overlap"), ("MC trajectory", "Boundary crossing"), ("Boundary crossing", "Spatial overlap")):
        print(f"ratio {a} / {b}: wo {med[a][0] / med[b][0]:.1f} w {med[a][1] / med[b][1]:.1f}"
              f"   paper wo {PAPER_TIME[a][0] / PAPER_TIME[b][0]:.1f} w {PAPER_TIME[a][1] / PAPER_TIME[b][1]:.1f}")
    print("(MC trajectory is timed with two obstacles in one call)")
    res["time"] = med
    check("C3 order overlap < crossing < Monte Carlo", all(
        med["Spatial overlap"][i] < med["Boundary crossing"][i] < min(med["MC state"][i], med["MC trajectory"][i])
        for i in (0, 1)))


def stage_torch(res):
    import collision_probability_estimation.torch_impl.coll_trajectories as cpt_torch

    print("\n== numpy against torch (CPU), dt 0.1: largest difference of P and of the per-step values")
    worst = {}
    for name in PAPER_TIME:
        diff = 0.0
        for c in CASES:
            a = run_method(cpt, name, table1(*c), c[1], 0.1, 30, 5000)
            b = run_method(cpt_torch, name, table1(*c), c[1], 0.1, 30, 5000)
            dp, ds = abs(a[0] - b[0]), np.abs(a[1] - b[1]).max()
            print(f"{name:20s} {c}: numpy {a[0]:.5f} torch {b[0]:.5f} per-step diff {ds:.2e}", flush=True)
            diff = max(diff, dp, ds if name != "Boundary crossing" else dp)
        worst[name] = diff
    res["torch"] = worst
    check("C4 numpy = torch", all(d <= (0.03 if n.startswith("MC") else 1e-3) for n, d in worst.items()))


def stage_random(res):
    print("\n== OUR random scenes (not in the paper), seed 7: 200 states and 60 trajectories")
    rng = np.random.default_rng(7)
    rows = []
    while len(rows) < 200:
        ego = np.array([0, 0, rng.uniform(-np.pi, np.pi), 0])
        obs = np.array([*rng.uniform(-6, 6, 2), rng.uniform(-np.pi, np.pi), 0])
        sg = rng.uniform([0.05, 0.05, 0.01], [0.6, 0.6, 0.15], (2, 3))
        ce, co = (make_cov(s[2], *g, 1.0)[:3, :3] for s, g in ((ego, sg[0]), (obs, sg[1])))
        if not 0.005 < ref_states(ego[None], [ce], obs[None], [co], 4000, 1)[0] < 0.995:  # quick screening
            continue
        row = []
        for orient in (False, True):
            a, b = ce.copy(), co.copy()
            if not orient:
                a[2, 2] = b[2, 2] = 1e-8
            ref = ref_states(ego[None], [a], obs[None], [b], 400000, 3000 + len(rows))[0]
            row += [ref, float(np.ravel(cpo.point_collvol_analytic(corners(ego), corners(obs), a, b, orient))[0])]
        row.append(ref_states(ego[None], [ce], obs[None], [co], 400000, 3500 + len(rows), relative=True)[0])
        if 0.01 < row[0] < 0.99:
            rows.append(row)
    r = np.array(rows)
    for i, lab, tol in ((0, "wo", 0.01), (2, "w", 0.02)):
        e = np.abs(r[:, i + 1] - r[:, i])
        print(f"overlap, single state, heading uncorrelated, {lab}: mean {e.mean():.4f} p95 {np.quantile(e, .95):.4f} max {e.max():.4f}")
        check(f"C5 (ours) overlap error {lab} <= {tol}", e.max() <= tol)
    e = np.abs(r[:, 3] - r[:, 4])
    print(f"overlap, w, against the relative heading model: mean {e.mean():.4f} max {e.max():.4f}", flush=True)
    rows = []
    while len(rows) < 60:
        ego = np.array([0, 0, 0, rng.uniform(0, 5)])
        ang, dist = rng.uniform(-np.pi, np.pi), rng.uniform(6, 14)
        obs = np.array([dist * np.cos(ang), dist * np.sin(ang), rng.uniform(-np.pi, np.pi), rng.uniform(1, 8)])
        sg = rng.uniform([0.05, 0.05, 0.02, 0.05], [0.3, 0.3, 0.1, 0.3], (2, 4))
        cum, start = ref_traj(ego, make_cov(0, *sg[0]), obs, make_cov(obs[2], *sg[1]), 2000, 1, dt=0.1, steps=30)
        if start > 0.005 or not 0.02 < cum[-1] < 0.98:  # quick screening
            continue
        row = []
        for orient in (False, True):
            g = sg.copy()
            if not orient:
                g[:, 2] = 1e-4
            scene = (ego, make_cov(0, *g[0]), obs, make_cov(obs[2], *g[1]))
            cum, start = ref_traj(*scene, 100000, 4000 + len(rows), dt=0.02, steps=150)
            if not row and (start > 1e-3 or not 0.05 < cum[-1] < 0.95):
                break
            p, _, _ = run_method(cpt, "Boundary crossing", scene, orient, 0.02, 150)
            pm, _, _ = run_method(cpt, "Spatial overlap", scene, orient, 0.02, 150)
            et, ec, ot, oc = predict(*scene, 0.1, 30)
            row += [cum[-1], p, pm]
            if orient:
                row.append(ours_conditioned(et[0], ec[0], ot[0], oc[0], 0.1, 25)[1])
                row.append(ref_traj(*scene, 100000, 4500 + len(rows), dt=0.02, steps=150, relative=True)[0][-1])
        if len(row) == 8:
            rows.append(row)
    r = np.array(rows)
    for i, lab in ((0, "wo"), (3, "w")):
        e, em = np.abs(r[:, i + 1] - r[:, i]), np.abs(r[:, i + 2] - r[:, i])
        print(f"trajectory, {lab}: crossing error mean {e.mean():.4f} p95 {np.quantile(e, .95):.4f} max {e.max():.4f}; "
              f"max-overlap error mean {em.mean():.4f} max {em.max():.4f}")
        check(f"C5 (ours) boundary crossing error {lab} <= 0.03", e.max() <= 0.03)
    for i, lab in ((4, "authors' crossing"), (6, "own conditioned crossing (dt 0.1)")):
        e = np.abs(r[:, i] - r[:, 7])
        print(f"trajectory, w, against the relative heading model: {lab} error mean {e.mean():.4f} max {e.max():.4f}")
    res["random"] = r.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stages", nargs="*", default=["paper", "timing", "torch", "random"])
    args = ap.parse_args()
    print(f"quadrature nodes: {len(params.NODES_XY)} (paper 51)")
    stages = {"paper": stage_paper, "timing": stage_timing, "torch": stage_torch, "random": stage_random}
    res = {}
    for s in args.stages:
        t0 = time.perf_counter()
        stages[s](res)
        print(f"[time] stage {s}: {time.perf_counter() - t0:.0f} s", flush=True)
    if os.environ.get("OUT_JSON"):
        with open(os.environ["OUT_JSON"], "w", encoding="utf-8") as f:
            json.dump({"checks": CHECKS, **res}, f, indent=1)
    judged = {k: v for k, v in CHECKS.items() if not k.startswith("C5")}
    bad = [k for k, v in judged.items() if not v]
    print(f"[demo] {len(judged) - len(bad)}/{len(judged)} paper criteria passed; failed: {bad or 'none'}")
    print(f"[demo] RESULT: {'FAIL' if bad else 'PASS'}")


if __name__ == "__main__":
    main()
