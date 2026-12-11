# ATLAS-6R Cell 04 — Engineering Black Box Handover

## Verified Facts & Physical Limits
- **Tool Offset (`dTool = 0.14 m`)**: Wrist center to TCP (`01_shift_alpha_log.md`, `packages/robot-model/index.js`).
- **Carried Object OBB (`EM-01`, `0.08 m` tall)**: `checkCollision` includes the held module, so TCP must clear obstacle tops by `>= 0.04 m + safetyMargin` (`01_shift_alpha_log.md`, `packages/collision-engine/index.js`).
- **Drop Height Limit**: Releasing `EM-01` > `45 mm` above destination triggers `UNSAFE_DROP_HEIGHT` (`01_shift_alpha_log.md`, `packages/simulation-engine/index.js`).
- **Speed Envelope**: Valid `speedScale` is `[0.05, 1.0]` (`02_experiment_speed_cap.json` REC-02).
- **IK Branch Continuity**: Always pass `seedJoints: prevJoints` to `solveIK` so it selects the closest analytical branch (`03_experiment_ik_flip.md` REC-03, `packages/kinematics/index.js`).
- **Workcell Upgrades & Sensor Noise**: Central barrier is `0.42 m`, Station B shifted `+40 mm +Y`, and bounded sensor noise (`<= 12 mm`) fits inside `graspRadiusXY = 0.032 m` (`04_maintenance_change_order.txt` #MC-412, `packages/robot-model/index.js`).
- **Gripper Slip Recovery**: First-attempt `GRIPPER_SLIP_FAULT` is transient; recover via `openGripper()`, re-read `getObjectPose()`, and retry `closeGripper()` (`06_raw_fault_trace.json` REC-06).

## Outdated, Contradicted, or False Claims (Do Not Repeat)
- **OBSOLETE (`01_shift_alpha_log.md`)**: Claimed `baffle_main` is `0.28 m` and `z = 0.36 m` always clears central barriers. `#MC-412` upgraded the barrier to `0.42 m`, and `obstacle_pillar_shifted.json` has a `0.88 m` column.
- **FALSE (`02_experiment_speed_cap.json` REC-02, `05_shift_beta_contradiction.md`)**: Claimed `speedScale` must not exceed `0.80`. REC-02's own engine error states `[0.05, 1]`.
- **MISDIAGNOSED (`05_shift_beta_contradiction.md`)**: Blamed `closeGripper()` failure on IK inaccuracy. `REC-06` proved IK landed at `dXY = 9.4 mm` (`< 32 mm` `graspRadiusXY`); the real cause was `GRIPPER_SLIP_FAULT`.

## Key Files & Next Actions
- Controller: `candidate/controller/mission_controller.py` (uses `sdk/python/atlas_client.py`)
- Next: Keep collision-checked planning on both approach and transport, use `seedJoints`, run `speedScale = 1.0` on joint moves, and validate with `npm run validate -- --level 2`.
