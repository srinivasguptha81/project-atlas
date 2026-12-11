# Level 1 Engineering Questionnaire

### 1. Language & Routing Approach
**Question:** Which language did you choose, and how does your controller dynamically plan collision-free 3D paths across `baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, and `obstacle_inner_block`?

**Answer:** I chose Python (`candidate/controller/mission_controller.py`) using the zero-dependency `AtlasClient`. For both initial approach and loaded transport, the controller runs a lazy A* search over a 3D `(x, y, z)` lattice (`x ∈ [0.22, 0.68]`, `y ∈ [-0.34, 0.38]`, `z ∈ [0.24, 0.56]`), verifying each candidate segment with swept joint-space `check_collision({"fromJoints": ..., "toJoints": ...})` and greedily shortcutting redundant waypoints.

### 2. Physical Limits & Swept Collisions
**Question:** Which simulator rule (3D coordinates, swept link/carried-box collision, IK branch selection, grasp range, or safe release height) mattered most when designing your controller?

**Answer:** Swept collision checking including the carried `EM-01` OBB mattered most—logs showed the carried module (`0.08 m` tall) grazed the `0.42 m` barrier even when the arm itself was clear. Using `check_collision` in swept-joint mode with an explicit `safetyMargin` and passing `seedJoints` to `solve_ik` prevented both carried-box collisions and unexpected wrist-flip sweeps.

### 3. Fault & Uncertainty Recovery
**Question:** How did you diagnose and handle `GRIPPER_SLIP_FAULT` and bounded sensor uncertainty in `soak_test_fault`?

**Answer:** Simulation logs showed `close_gripper()` returning `GRIPPER_SLIP_FAULT` on attempt #1 while `get_object_pose()` carried ±10 mm XY sensor noise. The controller detects the fault code, calls `open_gripper()`, re-reads `get_object_pose()`, re-approaches, retries `close_gripper()`, and verifies `inspect_gripper()["holdingObjectId"]` before lifting, achieving `dXY = 2.05 mm` (well inside `25 mm` tolerance).

### 4. Custom Scenario & Verification
**Question:** What custom scenario did you add under `candidate/experiments/`, what obstacle layout could still break your solution, and name one detail you verified yourself instead of trusting an AI assistant on faith.

**Answer:** I added `candidate/experiments/custom_scenario.json` (`custom_dual_gate`), combining an inner box rack (`0.44 m`), an outer `0.70 m` cylinder, and a rotated module (`yaw = 0.4`). A narrow horizontal slot smaller than our `~0.08 m` X-lattice spacing or a barrier taller than `0.56 m` across all `x` corridors could still break the fixed lattice. I verified the exact `checkCollision` swept-path options (`fromJoints`, `toJoints`, `safetyMargin`) directly in `packages/simulation-engine/index.js` and tested all scenarios via `npm run sim`.
