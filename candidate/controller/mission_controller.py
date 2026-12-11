import heapq
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient


def check(result, action):
    if not result.get("ok"):
        raise RuntimeError(
            f"{action} failed: {result.get('code')} - {result.get('message')}"
        )
    return result["data"]


def extract_joints(data):
    if isinstance(data, list):
        return data
    for key in ("joints", "jointPositions", "positions", "solution", "q"):
        if key in data and isinstance(data[key], list):
            return data[key]
    raise RuntimeError(f"Unexpected joint data keys: {list(data.keys())}")


def is_collision(data):
    for key in ("inCollision", "colliding", "collided", "hasCollision", "collision"):
        if key in data:
            return bool(data[key])
    for key in ("clear", "safe", "valid", "collisionFree"):
        if key in data:
            return not bool(data[key])
    raise RuntimeError(f"Unexpected checkCollision keys: {list(data.keys())}")


def get_current_joints(client):
    return extract_joints(check(client.get_joint_positions(), "Get joint positions"))


def try_ik(client, position, yaw, seed_joints):
    pose = client.create_top_down_pose(position, yaw)
    res = client.solve_ik(pose, {"initialJoints": seed_joints})
    if not res.get("ok"):
        return None
    return extract_joints(res["data"])


def path_clear(client, q_from, q_to, margin=0.015):
    res = client.check_collision(
        {"fromJoints": q_from, "toJoints": q_to},
        {"safetyMargin": margin},
    )
    if not res.get("ok"):
        return False
    return not is_collision(res["data"])


def point_clear(client, q, margin=0.015):
    res = client.check_collision(q, {"safetyMargin": margin})
    if not res.get("ok"):
        return False
    return not is_collision(res["data"])


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def move(client, position, yaw, mode="joint", speed=0.4):
    pose = client.create_top_down_pose(position, yaw)
    return check(
        client.move_to_pose(pose, {"speedScale": speed, "mode": mode}),
        f"Move to {position}",
    )


def plan_transport(client, start_pos, goal_pos, yaw):
    q_start = get_current_joints(client)
    q_goal = try_ik(client, goal_pos, yaw, q_start)
    if q_goal is None:
        raise RuntimeError(f"IK failed for transport goal {goal_pos}")

    # Fast path: direct joint move (e.g. baseline)
    if path_clear(client, q_start, q_goal):
        return [q_goal]

    # 3D Cartesian lattice covering inner, middle, outer, and overhead corridors
    xs = [0.22, 0.30, 0.38, 0.46, 0.54, 0.62, 0.68]
    ys = sorted({round(start_pos[1], 3), -0.18, 0.0, 0.18, round(goal_pos[1], 3)})
    zs = [0.24, 0.42, 0.56]

    nodes = [start_pos, goal_pos]
    for x in xs:
        for y in ys:
            for z in zs:
                nodes.append([x, y, z])

    start_idx, goal_idx = 0, 1
    ik_cache = {start_idx: q_start, goal_idx: q_goal}
    clear_cache = {start_idx: True, goal_idx: point_clear(client, q_goal)}

    def get_ik(idx, seed):
        if idx not in ik_cache:
            q = try_ik(client, nodes[idx], yaw, seed)
            ik_cache[idx] = q
            clear_cache[idx] = (q is not None) and point_clear(client, q)
        return ik_cache[idx] if clear_cache[idx] else None

    # Lazy A* search
    open_heap = [(dist3(start_pos, goal_pos), 0.0, start_idx)]
    came_from = {}
    g_score = {start_idx: 0.0}
    closed = set()

    while open_heap:
        _, g_curr, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)

        if curr == goal_idx:
            raw_path = []
            node = goal_idx
            while node != start_idx:
                raw_path.append(ik_cache[node])
                node = came_from[node]
            raw_path.reverse()

            # Greedy shortcutting to minimize commands and path length
            full = [q_start] + raw_path
            short = []
            i = 0
            while i < len(full) - 1:
                j = len(full) - 1
                while j > i + 1 and not path_clear(client, full[i], full[j]):
                    j -= 1
                short.append(full[j])
                i = j
            return short

        q_curr = ik_cache[curr]
        p_curr = nodes[curr]

        # Neighbor candidates sorted by distance to goal for fast convergence
        neighbors = []
        for nxt in range(len(nodes)):
            if nxt in closed or nxt == curr:
                continue
            d = dist3(p_curr, nodes[nxt])
            if nxt == goal_idx or d <= 0.36:
                neighbors.append((d, nxt))
        neighbors.sort(key=lambda item: item[0] + dist3(nodes[item[1]], goal_pos))

        for step_d, nxt in neighbors:
            tentative_g = g_curr + step_d
            if tentative_g >= g_score.get(nxt, float("inf")):
                continue
            q_nxt = get_ik(nxt, q_curr)
            if q_nxt is None:
                continue
            if not path_clear(client, q_curr, q_nxt):
                continue
            g_score[nxt] = tentative_g
            came_from[nxt] = curr
            f_score = tentative_g + dist3(nodes[nxt], goal_pos)
            heapq.heappush(open_heap, (f_score, tentative_g, nxt))

    raise RuntimeError("No collision-free transport path found")


def run_mission(client):
    env = check(client.scan_environment(), "Environment scan")
    objects = env["objects"]
    if not objects:
        raise RuntimeError("No objects found")

    obj = objects[0]
    object_id = obj["id"]
    obj = check(client.get_object_pose(object_id), "Read object pose")
    destination = env["destination"]

    source = obj["position"]
    target = destination["position"]
    yaw = obj.get("yaw", 0.0)

    print("Scenario:", env["scenarioId"])
    print("Object:", object_id, source)
    print("Destination:", target)

    # 1. Approach and pick
    move(client, [source[0], source[1], source[2] + 0.16], yaw)
    move(client, source, yaw, "linear")

    grip = client.close_gripper()
    if not grip.get("ok") and grip.get("code") == "GRIPPER_SLIP_FAULT":
        print("Grip slip detected. Opening and retrying.")
        check(client.open_gripper(), "Open gripper after slip")
        obj = check(client.get_object_pose(object_id), "Re-read object")
        source = obj["position"]
        yaw = obj.get("yaw", yaw)
        move(client, [source[0], source[1], source[2] + 0.16], yaw)
        move(client, source, yaw, "linear")
        grip = client.close_gripper()

    check(grip, "Close gripper")
    gripper = check(client.inspect_gripper(), "Inspect gripper")
    if gripper.get("holdingObjectId") != object_id:
        raise RuntimeError(f"Object not secured: {gripper}")
    print("Object successfully picked.")

    # 2. Lift straight up
    lift_pos = [source[0], source[1], source[2] + 0.16]
    above_target = [target[0], target[1], target[2] + 0.16]
    move(client, lift_pos, yaw, "linear")

    # 3. Collision-free transport
    waypoints = plan_transport(client, lift_pos, above_target, yaw)
    print(f"Executing {len(waypoints)} verified transport waypoint(s).")
    for q in waypoints:
        check(client.move_joints(q, {"speedScale": 0.45}), "Transport move")

    # 4. Lower and release
    move(client, target, yaw, "linear")
    check(client.open_gripper(), "Release object")

    status = check(client.get_mission_status(), "Mission status")
    print("Mission status:", status)
    if not status.get("success"):
        raise RuntimeError(f"Mission criteria not satisfied: {status}")
    print("MISSION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
