---
venue: ICRA
year: 2026
repo: TUM-AVS__Collision-Probability-Estimation
url: https://github.com/TUM-AVS/Collision-Probability-Estimation
commit: "60bc52a"
paper: "Precise and Efficient Collision Prediction under Uncertainty in Autonomous Driving"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/evaluate.py, docker/check_fixes.py, docker/suggested_fixes.patch, docker/run_demo.sh
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: "none needed; the two scenarios of Table I are in the authors' script; paper curves read from the figure data in the arXiv source"
demo: "runs the authors' two benchmark scripts (numpy and torch), then compares the Table I scenarios with the paper and with an independent Monte Carlo reference"
run_command: "docker build -t collprob:demo . && docker run --init --rm collprob:demo"
result: partial
result_detail: "11 of 12 paper probabilities within 0.03 (boundary crossing S2 0.606/0.669, paper 0.594/0.661) and the run-time order holds; without heading uncertainty both methods agree with our exact Monte Carlo; with it the overlap depends on the choice of origin, and our exact S2 probability is 0.538, not 0.66; planner example has no code"
fixes: "no upstream file changed; editable install, because the wheel leaves out the two script modules; trajectory sampling at dt 0.01 split into five batches to stay under 6 GB"
image_size: 1.21 GB
build_minutes: 2
work_minutes: 83
date: "2026-12-27"
---

## Summary

The library computes the collision probability of two rectangles with Gaussian errors, by integrating the overlap at each
time step ("spatial overlap") or the rate of entry into the collision volume ("boundary crossing"). The authors' script
holds the two scenarios of Table I, so Fig. 7, Fig. 8 and Table II could be rebuilt. The paper's curves are matched in 11
of 12 values. **Without** heading uncertainty the claim of precision holds. **With** it, it does not hold in this code:
the overlap function turns the obstacle about the origin, and all trajectory methods, including the paper's own Monte Carlo reference, put the
ego's heading error on the obstacle's shape, which moves scenario 2 (S2) the wrong way. The demo ends with `RESULT: FAIL` for this reason.

## Repository

NumPy/SciPy implementation, a PyTorch copy, and two scripts. No tests, no data, no code for the planner experiment
(Section IV-B, 600 trajectories, cut-in scene). The code uses 21 quadrature nodes; the paper says 51.

## Steps

1. Read the paper; took the curve values from `figures/0_data_prob_{rates,cum}.csv` in the arXiv source (301 rows, so
   dt = 0.01 s, while the text says 0.1 s). Wrote the criterion before the first run (`criterion.txt`): C1 paper values within 0.03,
   C2 the claims against our own reference, C3 run-time order, C4 numpy = torch, C5 random scenes (ours, not judged).
2. After `pip install .`, as in the README, the console script stopped with `ModuleNotFoundError: No module named 'script_collision_state'`:
   the wheel leaves out `src/script_*.py`. `pip install -e .` works.
3. First run killed at the 6 GB limit: the Monte Carlo of trajectories stores a covariance per sample and step.
   At dt 0.01 we run 5 x 5000 samples with seeds 42 to 46 instead of 25000 at once.
4. The second run reached its time limit in our random-scene stage; we added a quick screening of the scenes. All other stages were unchanged.
5. Our reference samples both headings and tests the rectangles by separating axes (400000 samples). A second check
   with shapely polygons gave the same S2 value (0.534 and 0.539 against 0.538).
6. With 51 nodes the results are the same (largest change 0.0004 in P).

## Result

S1, S2 = scenarios; wo, w = without, with heading uncertainty. Authors' numpy code, dt 0.01 s, 25000 samples.

| Probability | S1 wo | S2 wo | S1 w | S2 w |
| --- | --- | --- | --- | --- |
| Boundary crossing: paper / ours | 1.000 / 1.000 | 0.594 / 0.606 | 0.981 / 0.976 | 0.661 / 0.669 |
| MC trajectory: paper / ours | 0.985 / 1.000 | 0.600 / 0.601 | 0.956 / 0.965 | 0.663 / 0.652 |
| Spatial overlap, max: paper / ours | 0.998 / 1.000 | 0.522 / 0.525 | 0.998 / 0.985 | **0.522 / 0.490** |
| Our reference, exact, trajectory | 1.000 | 0.605 | 0.968 | **0.538** |
| Our reference, ego heading error put on the obstacle | 1.000 | 0.604 | 0.964 | 0.647 |

| Time of one trajectory (s), wo / w | Paper (i7, 12th gen) | Ours (i7-7700T, 2 CPUs, load 2 to 7) |
| --- | --- | --- |
| Spatial overlap | 0.001 / 0.02 | 0.0011 / 0.0068 |
| Boundary crossing | 0.003 / 0.09 | 0.0016 / 0.018 (51 nodes: 0.003 / 0.10) |
| MC state | 0.3 / 10.3 | 0.19 / 24.5 |
| MC trajectory (ours with two obstacles) | 1.9 / 2.5 | 4.0 / 5.8 |

- C1: boundary crossing 4/4, MC trajectory 4/4, overlap 3/4 (**fail**, S2 w is 0.032 off).
- C2: a) crossing within 0.03 of the reference: **fail** (0.131, S2 w); b) overlap per step: **fail** (0.042, S1 w);
  c) independent states give 1.0 in S2: pass; d) S2 rises by 6 points with heading uncertainty: **fail**, the authors' method gives +6.3, the exact reference -6.7.
- C3 pass. C4 pass (analytic methods 7e-6, Monte Carlo 0.022).
- C5, our random scenes (200 states, 60 trajectories), largest error against the exact reference. Without heading: overlap 0.004,
  crossing 0.028 (max-overlap 0.22 off as a trajectory probability). With heading: overlap 0.075, crossing 0.112 (mean 0.036).

What we found in the code:
- **Rotation about the origin.** `point_collvol_analytic` rotates the obstacle about the world origin, not about its centre
  (`np_impl/coll_state_overlap.py:284`, `torch_impl/coll_state_overlap.py:514`). The result depends on the coordinates: for one scene,
  0.994, 0.844, 0.611 and 0.406 after moving both cars together by 0, 5, 20 and 100 m (exact: 0.986). Rotating about the centre gives 0.985.
- **Heading and position treated as independent.** With that corrected, the overlap in Table I is still up to 0.039 off per step: the integral
  uses the marginal position density, not p(x, y given heading) of eq. (6). Our quadrature with the conditional density is within 0.003.
- **Conditional covariance.** `coll_trajectories.py:391` (torch `:520`) adds the correction term where the conditional covariance of a Gaussian
  subtracts it, and does not shift the mean. Changing only the sign makes S2 worse (0.738); with both, our quadrature gives 0.648 (same model: 0.647).
- **Ego heading.** All trajectory methods use only the relative heading and turn the obstacle's shape. A turn of the ego also moves the
  obstacle in the ego's frame. With only the ego's heading uncertain, S2 is 0.574 exactly and 0.802 in this model (shapely check).
- **Shared noise.** `point_collvol_mc_traj_sampling` uses the same seed for both cars: with a single obstacle they get the same noise
  (S2 w 0.530 instead of 0.652). The authors' script has two obstacles and is not affected; we pass the obstacle twice.
- In the paper's figure data the overlap curves of Fig. 7 and Fig. 8 are equal to within 6e-9, so heading uncertainty had no effect
  on that curve. Why is not known.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TUM-AVS__Collision-Probability-Estimation.git
cd TUM-AVS__Collision-Probability-Estimation
docker build -t osrr/tum-avs__collision-probability-estimation:demo .
docker run --init --rm --memory=6g osrr/tum-avs__collision-probability-estimation:demo
```

About 20 minutes on two CPUs. For a part: add `sh /opt/demo/run_demo.sh paper` (or `timing`, `torch`, `random`). `-e QUAD_NODES=51` selects the paper's quadrature.

## Limitations / notes

- The planner example (Fig. 9, 0.08 s and 0.15 s per batch) was not run: neither planner nor scene is in the repository.
- Times come from a shared machine; only the order was judged. No GPU was used.
- The reference, the random scenes and the conditional quadrature are ours, not the paper's. In one random trajectory our quadrature (dt 0.1 s) was 0.21 off; not investigated.
- The origin test, the shapely check and the sign test were run outside the demo.

## Reviewer note (2026-12-27)

A separate Monte Carlo written from the scene description (60000 samples, step 0.02 s) gives 1.000 / 0.600 without and
0.968 / 0.538 with heading uncertainty (S1 / S2), the same as our reference. The rotation about the origin and the plus sign in the conditional
covariance are confirmed in the source.

## Test of this branch

Second computer (2 CPU cores, 2026-12-27), same commit 60bc52a. The complete demo took about 14 minutes and gave the
probabilities of the table above; only the times and the torch Monte Carlo values, which change from run to run, differ. Again 5 of 9
criteria pass and the demo ends with `RESULT: FAIL`. A build from a fresh clone of this branch gave the same.
`docker/check_fixes.py` and `docker/suggested_fixes.patch` are new here (`run_demo.sh fixes`). We wrote the expected values before the first run.

**Conventions we looked for.** Turning the obstacle about the origin is right if the ego stands at the origin and the heading error is
the one of the ego, seen from the ego. In the authors' state script the ego is at x = 1.5 m and only the obstacle has a relevant heading
error, and `point_collvol_mc_sampling` in the same file does not move the centre. For the plus sign we found no convention; the paper has
the minus sign in the formula for the velocity. Putting the ego's heading error on the relative heading is the definition of the paper
(x = x_o - x_e, volume around the ego), so it is a modelling choice and not a fault of the code.

**Assumptions of our reference.** Gaussian initial errors, both cars independent, each heading error turns its own car about its own centre
and also its direction of motion, constant velocity and heading, contact at any time in 3 s, rectangles of 5 x 2 m, 400000 samples.
"Relative" is the same with the ego's heading error put on the obstacle's shape, as in the paper.

| With heading uncertainty | S1 | S2 |
| --- | --- | --- |
| Reference, relative / exact | 0.964 / 0.968 | 0.647 / 0.538 |
| Boundary crossing, released | 0.976 | 0.669 |
| only the sign changed | 0.990 | 0.738 |
| sign and mean shift (patch) | 0.967 | 0.647 |
| patch, input in the frame of the ego | 0.968 | 0.525 |
| released, input in the frame of the ego | 0.949 | 0.501 |
| Overlap per step, largest difference to relative: released | 0.073 | 0.068 |
| only rotation about the centre | 0.035 | 0.038 |
| rotation and conditional density (patch) | 0.001 | 0.002 |
| Overlap per step, largest difference to exact: released / patch | 0.042 / 0.030 | 0.038 / 0.043 |

numpy and torch agree to four decimals in all rows of the crossing. Without heading uncertainty the patch changes nothing.
One expectation was missed: we expected the released crossing with ego frame input to be more than 0.05 off in S2, and it is 0.037 off.

Boundary crossing in 60 random trajectories of ours with heading uncertainty (mean / largest error):

| | Released | Only the sign | Patch |
| --- | --- | --- | --- |
| against the relative reference | 0.025 / 0.122 | 0.056 / 0.187 | 0.004 / 0.020 |
| against the exact reference | 0.028 / 0.127 | 0.061 / 0.184 | 0.012 / 0.043 |
| the same, input in the frame of the ego | 0.033 / 0.128 | 0.053 / 0.186 | 0.004 / 0.027 |

**Frame of the input.** The trajectory functions turn the obstacle by the *relative* heading and never turn the ego's shape. So they need the
input in the frame of the ego. If both cars of S2 are turned together by 30 degrees, both analytic methods give 1.000 without heading
uncertainty (exact 0.603, S1: 0.660 and 0.663 instead of 1.000). With the same scene given in the frame of the ego the values are right again.
