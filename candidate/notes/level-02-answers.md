# Level 2 Engineering Questionnaire

### 1. Black Box Design
**Question:** What format/structure did you choose under `candidate/black-box/` (`handover.json`, `handover.md`, script, DB, etc.), and why?

**Answer:** I stored the handover in `candidate/black-box/handover.json` (machine-readable structured facts and debunked claims), `candidate/black-box/handover.md` (human-readable summary), and `candidate/black-box/query.py` (a zero-dependency CLI script to query verified facts, false claims, or next actions). Separating verified facts from outdated/false claims with explicit file and record citations lets any new chat or engineer immediately see what is true without re-reading raw logs.

### 2. Contradictions Caught
**Question:** Name two outdated or false claims you caught in `assessment/level-02/shift-records/` and how you verified the real truth against the codebase/simulator.

**Answer:** First, `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `speedScale` must not exceed `0.80`, whereas `REC-02`'s own `SPEED_LIMIT_EXCEEDED` error and `TASK.md` confirm the true range is `[0.05, 1.0]`. Second, `05_shift_beta_contradiction.md` blamed `closeGripper()` failure on IK inaccuracy, while `06_raw_fault_trace.json` (`REC-06`) proved IK landed within `dXY = 9.4 mm` (inside `32 mm` `graspRadiusXY`) and the real cause was transient `GRIPPER_SLIP_FAULT`.

### 3. Optimization Hypothesis & Result
**Question:** What bottleneck did you target from your Level 1 baseline, what change did you make, and what were the exact before/after metrics?

**Answer:** The baseline used `speedScale = 0.40–0.45`, lacked collision planning on the initial approach (failing `efficiency_corridor`), and did not pass `seedJoints` to `solveIK`. Planning both approach and transport with lazy A* + `seedJoints`, adding a `z = 0.38 m` mid-corridor layer, and raising `speedScale` to `1.0` (`0.9` linear) improved pass rate from `10/12` to `12/12` and cut `avgTime` from `8.1093s` to `5.4304s` (`+33.03%` faster, with `baseline` `7.42s -> 4.51s`, `obstacle_barrier` `10.15s -> 5.02s`, and `soak_test_fault` `12.95s -> 6.90s`).

### 4. Trade-Offs & Continuity
**Question:** What safety/clearance trade-off did your optimization introduce, and how well did a fresh AI chat (or reader) understand the robot state using only your Black Box output?

**Answer:** Lowering the intermediate swept `safetyMargin` from `15 mm` to `8 mm` (`3 mm` at goal endpoints) and running at `speedScale = 1.0` accepts tighter obstacle clearance in exchange for 39%–50% faster cycle times while maintaining `0` collisions. A fresh chat reading only `candidate/black-box/handover.md` or running `py candidate/black-box/query.py` immediately gets the exact physical limits, debunked assumptions, and next steps.
