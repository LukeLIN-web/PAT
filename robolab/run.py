"""Run RoboLab episodes against an orchestrator proxy; robolab/eval.sh starts it.

  python robolab/run.py --task <Task> --first-run 0 --runs 3 --out <dir> --agent-port 18100 --headless --device cuda:0

Writes <out>/<Task>/ep<run>.json (success, steps, start offsets, the proxy's log dir), run_<run>.hdf5 and, with --video, ep<run>.mp4.
"""

import argparse

import cv2  # noqa: F401  (must precede isaaclab)
from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--task", required=True)
ap.add_argument("--task-dir", help="directory of <task>.py outside RoboLab (robolab/make_tasks.py --out)")
ap.add_argument("--runs", type=int, required=True)
ap.add_argument("--first-run", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--agent-port", type=int, required=True)
ap.add_argument("--instruction-type", default="default", help="RoboLab's instruction variant, e.g. vague")
ap.add_argument("--shift", type=float, default=0.0, help="move the task's objects by up to this many meters along x and y")
ap.add_argument("--yaw", action="store_true", help="also rotate the moved objects")
ap.add_argument("--seed", type=int, default=0, help="seed of the start offsets")
ap.add_argument("--max-episode-s", type=float, help="cap on the task's own time budget")
ap.add_argument("--inject", nargs="+", choices=["drop", "displace"], help="one scripted failure per episode, cycled by run")
ap.add_argument("--give-up-after", type=int, help="stop a task once this many episodes ran without a success")
ap.add_argument("--record-frames", metavar="DIR", help="save every step's pi0.5 input and executed action")
ap.add_argument("--video", action="store_true")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.inject and not args.shift:
    ap.error("--inject needs --shift")
args.enable_cameras = True
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
import numpy as np  # noqa: E402
import robolab.constants  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import RigidObject  # noqa: E402
from isaaclab.sensors import ContactSensor, SensorBase  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402
from policies.pi0_family.client import Pi0DroidJointposClient  # noqa: E402
from policies.volo.client import VoloPi0Client  # noqa: E402
from policies.volo.registration import register_volo_envs  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402
from robolab.constants import set_output_dir  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.task.conditionals import object_in_container, object_on_top, object_upright  # noqa: E402
from robolab.core.utils.video_utils import VideoWriter  # noqa: E402
from robolab.core.world.world_state import get_world  # noqa: E402
from robolab.eval.gt_state import GroundTruthStateExporter, scene_object_names  # noqa: E402
from vlm_orchestrator.grasp.ik import forward_kinematics_robolab  # noqa: E402
from vlm_orchestrator.grasp.tool import ROBOTIQ_FLANGE_TO_FINGERTIP_M  # noqa: E402

CHUNK = 8   # actions executed per reply
WORKSPACE = ((0.25, 0.80), (-0.45, 0.45))
HELD_LIFT_M = 0.03
INJECT_LIFT_M, INJECT_NEAR_M, INJECT_SHIFT_M, INJECT_OPEN_STEPS = 0.05, 0.03, 0.12, 15
FRAMES = {"exterior_image_1_left": (np.uint8, (224, 224, 3)), "wrist_image_left": (np.uint8, (224, 224, 3)),
          "joint_position": (np.float32, (7,)), "gripper_position": (np.float32, (1,)), "t": (np.int32, ()),
          "action": (np.float32, (8,)), "source": ("<U4", ())}


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def success_objects(cfg):
    """The objects the task's success term names, each once, in order."""
    term = cfg.terminations.success
    if term.func in (object_upright, object_in_container, object_on_top):
        groups = [term.params]
    else:
        groups = term.params["groups"]
    return list(dict.fromkeys(o for g in groups for o in ([g["object"]] if isinstance(g["object"], str) else g["object"])))


def lazy_contact_sensors(env):
    """Refresh contact sensors when they are read, not at every physics substep."""
    ContactSensor.update = lambda self, dt, force_recompute=False: SensorBase.update(self, dt)
    for sensor in env.scene.sensors.values():
        if isinstance(sensor, ContactSensor):
            sensor.cfg.history_length = 0


def gave_up(task_dir, n):
    done = []
    for p in task_dir.glob("ep*.json"):
        try:
            done.append(json.loads(p.read_text()).get("success", False))
        except ValueError:   # another worker is writing it
            pass
    return len(done) >= n and not any(done)


class Request(VoloPi0Client):
    """VoLo's request format without a server connection."""

    def _connect(self):
        return None

    def request(self, obs, instruction=""):
        return self._pack_request(self._extract_observation(obs, env_id=0), instruction)


class Scene:
    def __init__(self, task, out_dir):
        set_output_dir(str(out_dir))
        robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
        self.env, self.cfg = create_env(task, device=args.device, num_envs=1, policy="pat", instruction_type=args.instruction_type)
        lazy_contact_sensors(self.env)
        if args.max_episode_s:
            self.env.cfg.episode_length_s = min(self.env.cfg.episode_length_s, args.max_episode_s)
        self.task, self.world, self.wire = task, get_world(self.env), Request()
        self.gt = GroundTruthStateExporter(self.env, self.cfg)   # for the proxy's metrics.jsonl
        self.instruction = self.env.cfg.instruction
        self.targets = success_objects(self.cfg) if args.shift else []
        self.base_state = {n: self.env.scene[n].data.default_root_state.clone() for n in self.objects()}
        self.env.reset()
        self.default = {n: self.footprint(n) for n in self.objects()}
        self.box = {n: self.local_box(n) for n in self.targets} if args.inject else {}

    def objects(self):
        return [n for n, a in self.env.scene.rigid_objects.items() if isinstance(a, RigidObject) and n != "table"]

    def corners(self, name):
        corners, centroid = self.world.get_bbox(name, env_id=0)
        return np.array([[c[0], c[1], c[2]] for c in corners]), np.asarray(centroid, dtype=np.float64)

    def pose(self, name):
        pos, quat = self.world.get_pose(name, env_id=0)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = math_utils.matrix_from_quat(quat.unsqueeze(0))[0].cpu().numpy(), pos.cpu().numpy()
        return T

    def local_box(self, name):
        """The 8 corners and the centre of the object's box in its own frame, from its mesh vertices."""
        root = self.world._get_prim(name, env_id=0)
        xf = UsdGeom.XformCache()
        to_root = np.linalg.inv(np.array(xf.GetLocalToWorldTransform(root).RemoveScaleShear()))
        pts = [np.c_[np.asarray(points), np.ones(len(points))] @ (np.array(xf.GetLocalToWorldTransform(p)) @ to_root)
               for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)
               for points in [UsdGeom.Mesh(p).GetPointsAttr().Get()] if points]
        if not pts:
            pts = [np.c_[transform(np.linalg.inv(self.pose(name)), self.corners(name)[0]), np.ones(8)]]
        pts = np.concatenate(pts)[:, :3]
        lo, hi = pts.min(0), pts.max(0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]), (lo + hi) / 2

    def footprint(self, name):
        c, centroid = self.corners(name)
        return centroid[:2], 0.5 * float(np.max(c[:, :2].max(0) - c[:, :2].min(0)))

    def z(self, name):
        return float(self.corners(name)[1][2])

    def sample_offsets(self, run):
        """{object: (dx, dy, yaw)} of this run's start, None when no clear spot is found."""
        if not args.shift:
            return {}
        rng = np.random.default_rng(zlib.crc32(f"{self.task}/{run}/{args.seed}".encode()))
        moved = [m for m in self.targets if m in self.default]
        placed = [(n, xy, r) for n, (xy, r) in self.default.items() if n not in moved]
        offsets = {}
        for name in moved:
            xy, r = self.default[name]
            clear = [(q, min(r + rq + 0.01, np.linalg.norm(xy - self.default[n][0]))) for n, q, rq in placed]
            for _ in range(500):
                d = rng.uniform(-args.shift, args.shift, 2)
                p = xy + d
                inside = WORKSPACE[0][0] <= p[0] <= WORKSPACE[0][1] and WORKSPACE[1][0] <= p[1] <= WORKSPACE[1][1]
                if inside and all(np.linalg.norm(p - q) >= c for q, c in clear):
                    break
            else:
                return None
            placed.append((name, p, r))
            offsets[name] = (float(d[0]), float(d[1]), float(rng.uniform(-np.pi, np.pi)) if args.yaw else 0.0)
        return offsets

    def reset(self, run, offsets, video_path):
        self.env.recorder_manager.set_hdf5_file(f"run_{run}.hdf5")
        self.env.recorder_manager.set_episode_index(0, env_ids=[0])
        for name, base in self.base_state.items():
            state = base.clone()
            if name in offsets:
                dx, dy, dyaw = offsets[name]
                state[:, :3] += torch.tensor([dx, dy, 0.0], device=state.device)
                yaw = torch.tensor([[0.0, 0.0, dyaw]], device=state.device)
                state[:, 3:7] = math_utils.quat_mul(math_utils.quat_from_euler_xyz(*yaw.T), state[:, 3:7])
            self.env.scene[name].data.default_root_state[:] = state
        self.env.reset()
        self.obs, _ = self.env.reset()
        self.wire.reset()
        self.wire.begin_episode(run)
        self.gt.reset()
        self.t = 0
        self.frames = {k: [] for k in FRAMES}
        self.video = VideoWriter(str(video_path), 15) if video_path else None
        self.request()

    def request(self, instruction=""):
        self.obs["gt_state"] = self.gt.export_all([0])
        self.obs["gt_state"][0]["episode_max_steps"] = int(self.env.max_episode_length)
        return self.wire.request(self.obs, instruction)

    @property
    def done(self):
        return bool(self.env.all_terminated) or self.t >= self.env.max_episode_length

    def q(self):
        return self.obs["proprio_obs"]["arm_joint_pos"][0].cpu().numpy().astype(np.float64)

    def gripper(self):
        return float(self.obs["proprio_obs"]["gripper_pos"][0, 0])

    def step(self, action, source):
        if self.video is not None:
            req = self.request()
            self.video.write(np.concatenate([req["observation/exterior_image_1_left"], req["observation/wrist_image_left"]], 1))
        if args.record_frames:
            fed = Pi0DroidJointposClient._pack_request(self.wire, Pi0DroidJointposClient._extract_observation(self.wire, self.obs), "")
            row = {k: fed[f"observation/{k}"] for k in FRAMES if f"observation/{k}" in fed}
            for k, v in dict(row, t=self.t, action=action, source=source).items():
                self.frames[k].append(v)
        self.obs, *_ = self.env.step(torch.tensor(np.asarray(action, dtype=np.float32), device=self.env.device)[None])
        self.t += 1

    def save_frames(self, run, success):
        """<record-frames>/<run name>/<task>/ep<run>/: frames.npz, a row per step, and gate.json."""
        d = pathlib.Path(args.record_frames, pathlib.Path(os.path.abspath(args.out)).parent.name, self.task, f"ep{run:03d}")
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "frames.npz.tmp", "wb") as f:
            np.savez_compressed(f, **{k: np.asarray(v, FRAMES[k][0]).reshape(-1, *FRAMES[k][1]) for k, v in self.frames.items()})
        os.replace(d / "frames.npz.tmp", d / "frames.npz")
        n = len(self.frames["t"])
        (d / "gate.json").write_text(json.dumps(dict(ok=success and n == self.t, success=success, steps=self.t, recorded_steps=n)))

    def close(self):
        self.env.recorder_manager.export_episodes([0])
        if self.video is not None:
            self.video.release()


def inject_failure(sc, kind, z0, rng):
    """Cause the failure on the first target whose trigger holds; None while none does.
    drop: the gripper holds it lifted; the gripper opens for a second and it falls.
    displace: the open gripper is about to reach it; it jumps along the table to a clear spot."""
    T = forward_kinematics_robolab(sc.q())
    tip = (T[:3, 3] + ROBOTIQ_FLANGE_TO_FINGERTIP_M * T[:3, 0])[:2]
    touched = [] if sc.gripper() <= 0.05 else sc.world.get_objects_in_contact_with("gripper", scene_object_names(sc.cfg), env_id=0)
    for obj, z in z0.items():
        lift = sc.z(obj) - z
        if kind == "drop":
            if obj in touched and lift >= INJECT_LIFT_M:
                step, q = sc.t, sc.q()
                for _ in range(INJECT_OPEN_STEPS):
                    if sc.done:
                        break
                    sc.step(np.r_[q, 0.0], "hold")
                return dict(kind=kind, object=obj, step=step)
            continue
        T_obj, (corners, centre) = sc.pose(obj), sc.box[obj]
        local = transform(np.linalg.inv(T_obj), np.r_[tip, transform(T_obj, centre)[2]])
        gap = np.linalg.norm(np.maximum(0.0, np.maximum(corners.min(0) - local, local - corners.max(0)))[:2])
        if sc.gripper() > 0.05 or lift >= HELD_LIFT_M or gap > INJECT_NEAR_M:
            continue
        table_top = float(sc.corners("table")[0][:, 2].max())
        if abs(float(transform(T_obj, corners)[:, 2].min()) - table_top) > 0.01:
            continue
        xy, r = sc.footprint(obj)
        clear = [sc.footprint(n) for n in sc.objects() if n != obj] + [(tip, 0.05)]
        for a in rng.uniform(-np.pi, np.pi, 100):
            d = INJECT_SHIFT_M * np.array([np.cos(a), np.sin(a)])
            p = xy + d
            if (WORKSPACE[0][0] <= p[0] <= WORKSPACE[0][1] and WORKSPACE[1][0] <= p[1] <= WORKSPACE[1][1]
                    and all(np.linalg.norm(p - q) >= r + rq + 0.01 for q, rq in clear)):
                asset = sc.env.scene[obj]
                state = asset.data.root_state_w.clone()
                state[:, :2] += torch.tensor(d, device=state.device, dtype=state.dtype)
                state[:, 7:] = 0.0
                asset.write_root_state_to_sim(state)
                return dict(kind=kind, object=obj, step=sc.t, shift=d.round(3).tolist())
    return None


def run_episode(sc, agent, run):
    """Query the proxy and execute each reply's first CHUNK actions until the task or the proxy ends the episode."""
    log_dir, replies, out = None, 0, {}
    if args.inject:
        kind = args.inject[run % len(args.inject)]
        rng = np.random.default_rng(zlib.crc32(f"{sc.task}/{run}/{args.seed}/inject".encode()))
        z0 = {o: sc.z(o) for o in sc.targets}
        out["inject"] = dict(kind=kind, object=None, step=None)
    while not sc.done:
        reply = agent.infer(sc.request(sc.instruction))
        log_dir, replies = reply.get("orchestrator_episode_log_dir", log_dir), replies + 1
        if reply.get("__episode_done"):
            break
        source = "pi05" if "policy_timing" in reply else "tool"
        for a in np.asarray(reply["actions"], dtype=np.float64)[:CHUNK]:
            if sc.done:
                break
            sc.step(np.r_[a[:7], float(a[7] > 0.5)], source)
            if args.inject and out["inject"]["step"] is None and not sc.done:
                fired = inject_failure(sc, kind, z0, rng)
                if fired:
                    out["inject"] = fired
                    break
    return dict(agent_log_dir=log_dir, replies=replies, **out)


def main():
    register_volo_envs(task=[os.path.join(args.task_dir, f"{args.task}.py")] if args.task_dir else [args.task])
    agent = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", args.agent_port)
    task_dir = pathlib.Path(args.out) / args.task
    task_dir.mkdir(parents=True, exist_ok=True)
    sc = Scene(args.task, task_dir)
    for run in range(args.first_run, args.first_run + args.runs):
        log = task_dir / f"ep{run:03d}.json"
        if log.exists():
            continue
        if args.give_up_after and gave_up(task_dir, args.give_up_after):
            print(f"{args.task}: {args.give_up_after} episodes without a success, moving on", flush=True)
            break
        offsets = sc.sample_offsets(run)
        info = dict(task=args.task, run=run, offsets=offsets)
        if offsets is None:
            log.write_text(json.dumps(dict(info, success=False, failure="no clear start")))
            continue
        start = time.time()
        sc.reset(run, offsets, task_dir / f"ep{run:03d}.mp4" if args.video else None)
        info.update(run_episode(sc, agent, run))
        success = bool(sc.env.get_env_results()[0]["success"])
        if args.record_frames:
            sc.save_frames(run, success)
        sc.close()
        info.update(success=success, steps=sc.t, wall_s=round(time.time() - start, 1))
        log.write_text(json.dumps(info))
        print(f"{args.task} run {run}: success={success} steps={sc.t} wall={info['wall_s']}s", flush=True)
        sc.env.reset_eval_state()
    sc.env.close()
    agent._ws.close()
    app.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:   # Isaac Sim can hang in shutdown after an exception
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
