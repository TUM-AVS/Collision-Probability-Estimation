"""Checks behind the remarks of the pull request (not part of the upstream code).

usage: check_fixes.py [released|patched]      the label only names the output
The library is taken from PYTHONPATH, so the same checks run on the released and on the patched code
(docker/suggested_fixes.patch). References: evaluate.py, exact rectangles, both headings sampled.
"""

import sys

import numpy as np

import evaluate as ev
import collision_probability_estimation as pkg
from collision_probability_estimation.np_impl import coll_state_overlap as cpo
from collision_probability_estimation.np_impl import coll_trajectories as cpt
from collision_probability_estimation.torch_impl import coll_state_overlap as cpo_torch
from collision_probability_estimation.torch_impl import coll_trajectories as cpt_torch

SAMPLES = 400000


def fmt(values):
    return " ".join(f"{v:.4f}" for v in np.ravel(values))


def ego_frame(ego, ecov, obs, ocov):
    """The same scene in the frame of the ego: its heading error goes, linearised, into the obstacle state."""
    c, s = np.cos(ego[2]), np.sin(ego[2])
    rot = np.array([[c, s], [-s, c]])
    rel = rot @ (obs[:2] - ego[:2])
    a, b = np.eye(4), np.zeros((4, 3))
    a[:2, :2] = rot
    b[:2, :2], b[:2, 2], b[2, 2] = -rot, [rel[1], -rel[0]], -1
    return (np.array([0, 0, 0, ego[3]]), np.diag([1e-12, 1e-12, 1e-12, ecov[3, 3]]),
            np.array([*rel, obs[2] - ego[2], obs[3]]), a @ ocov @ a.T + b @ ecov[:3, :3] @ b.T)


def turned(scene, angle):
    """Both cars turned together about the origin."""
    t = np.eye(4)
    t[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    ego, obs = t @ scene[0], t @ scene[2]
    ego[2] += angle
    obs[2] += angle
    return ego, t @ scene[1] @ t.T, obs, t @ scene[3] @ t.T


def translation():
    print("\n[1] single state, heading of the obstacle uncertain: both cars moved together (point_collvol_analytic)")
    ego, obs = np.zeros(3), np.array([-1.5, 3.3, 3 * np.pi / 8])
    ce, co = ev.make_cov(0, 0.1, 0.05, 1e-4, 1)[:3, :3], ev.make_cov(obs[2], 0.2, 0.1, 0.1, 1)[:3, :3]
    exact = ev.ref_states(ego[None], [ce], obs[None], [co], SAMPLES, 1)
    print("exact reference:", fmt(exact))
    for d in (0, 5, 20, 100):
        shift = np.array([d, d, 0]) / np.sqrt(2)
        a, b = ev.corners(ego + shift), ev.corners(obs + shift)
        mc = cpo.point_collvol_mc_sampling(a, b, ce, co, 20000, True)[0]
        print(f"moved {d:3d} m: numpy {fmt(cpo.point_collvol_analytic(a, b, ce, co, True))}"
              f"  torch {fmt(cpo_torch.point_collvol_analytic(a, b, ce, co, True).numpy())}"
              f"  point_collvol_mc_sampling {fmt(mc)}", flush=True)


def table_one():
    print("\n[2] Table I, dt 0.01 s. 'relative' = the model of the paper (ego heading error put on the obstacle)")
    for i, case in enumerate(ev.CASES):
        scene = ev.table1(*case)
        exact = ev.ref_traj(*scene, SAMPLES, 1000 + i)[0][-1]
        rel = ev.ref_traj(*scene, SAMPLES, 1500 + i, relative=True)[0][-1]
        cross = [ev.run_method(m, "Boundary crossing", scene, case[1], 0.01, 300)[0] for m in (cpt, cpt_torch)]
        frame = [ev.run_method(m, "Boundary crossing", ego_frame(*scene), case[1], 0.01, 300)[0] for m in (cpt, cpt_torch)]
        et, ec, ot, oc = ev.predict(*scene, 0.1, 30)
        states = (et[0], ec[0], ot[0], oc[0])
        p_ex = ev.ref_states(*states, SAMPLES, 2000 + i)
        p_rel = ev.ref_states(*states, SAMPLES, 2500 + i, relative=True)
        over = [ev.run_method(m, "Spatial overlap", scene, case[1], 0.1, 30)[1] for m in (cpt, cpt_torch)]
        print(f"{ev.NAMES[i]}: crossing numpy, torch {fmt(cross)} | reference relative {rel:.4f} exact {exact:.4f}"
              f" | crossing with ego frame input {fmt(frame)}")
        print(f"       overlap per step, largest difference numpy, torch: to relative {fmt([np.abs(o - p_rel).max() for o in over])}"
              f", to exact {fmt([np.abs(o - p_ex).max() for o in over])}", flush=True)


def scene_turned():
    print("\n[3] Table I without heading uncertainty, both cars turned together, dt 0.1 s")
    for i in (0, 1):
        for deg in (0, 30, 90):
            scene = turned(ev.table1(i, False), np.radians(deg))
            world = [ev.run_method(cpt, m, scene, False, 0.1, 30, 5000)[0] for m in ("Boundary crossing", "Spatial overlap")]
            frame = [ev.run_method(cpt, m, ego_frame(*scene), False, 0.1, 30, 5000)[0] for m in ("Boundary crossing", "Spatial overlap")]
            ref = ev.ref_traj(*scene, 100000, 5, dt=0.02, steps=150)[0][-1]
            print(f"S{i + 1} turned {deg:2d} deg: exact {ref:.4f} | crossing, overlap {fmt(world)} | with ego frame input {fmt(frame)}", flush=True)


if __name__ == "__main__":
    print(f"== {sys.argv[1] if len(sys.argv) > 1 else 'library'}: {pkg.__path__[0]}")
    translation()
    table_one()
    scene_turned()
