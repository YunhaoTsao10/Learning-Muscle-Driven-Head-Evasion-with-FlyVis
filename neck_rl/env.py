"""Gymnasium environment: the Neck6D head dodges a ball thrown at it (see README)."""
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from neck_rl.model_builder import Neck6DBuilder
from neck_rl.synergies import DOF_NAMES, MuscleSynergies

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ORIGINAL_XML = ASSETS / "neck6d_cvt3_original.xml"   # MyoConverter Neck6D, unchanged
TASK_XML = ASSETS / "neck6d_task.xml"                # built from it on first use
# shadows + reflections cost ~2/3 of render time without a GPU; the skybox stays on
# because it is the light background the dark ball is seen against
FAST_RENDER_OFF = (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION)


def gaze_angles(xmat):
    """Where the skull points, in world frame (deg): [azimuth (+left),
    elevation (+up), tilt (+right ear down)]. Skull local +x = face, +y = up."""
    R = xmat.reshape(3, 3)
    forward, up = R[:, 0], R[:, 1]
    return np.degrees([np.arctan2(forward[1], forward[0]),
                       np.arcsin(np.clip(forward[2], -1, 1)),
                       np.arcsin(np.clip(-up[1], -1, 1))])


@dataclass
class EnvConfig:
    obs_mode: str = "state"             # "state", "pixels" or "flyvis"
    action_mode: str = "muscles"        # "muscles": one action per muscle (72);
                                        # "synergies": one per muscle synergy (12), see synergies.py
    frame_skip: int = 5                 # physics steps per env step (5 x 2 ms = 10 ms)
    # ball
    start_dist: float = 1.8             # m from head centre at spawn
    speed: tuple = (2.5, 3.5)           # m/s, sampled uniformly
    approach_cone_deg: tuple = (20.0, 10.0)   # max |azimuth|, |elevation| of the spawn direction
    aim_offset: float = 0.08            # m, max lateral / vertical miss distance of the aim point
                                        # (a dead-centre ball needs a 14.5 cm, ~70 deg tilt dodge)
    launch_delay: tuple = (0.2, 0.5)    # s before the ball starts moving
    ball_radius: float = 0.05
    head_radius: float = 0.095
    after_pass: float = 0.3             # s simulated after the ball passes the head
    # rewards
    upright_sigma_deg: float = 20.0
    w_upright: float = 1.0
    w_effort: float = 0.1
    w_near: float = 1.0                 # penalty while the ball's path passes close to the head
    near_margin: float = 0.10           # m beyond touching distance where that penalty reaches 0
    hit_penalty: float = 50.0
    fall_penalty: float = 50.0          # same as a hit, so throwing the head away never pays off
    dodge_bonus: float = 20.0
    fall_deg: float = 90.0              # safety stop only: a real dodge already tilts the head
                                        # ~50 deg per 10 cm, so collapse is handled by w_upright
    # cameras
    pixel_size: int = 64
    frame_stack: int = 4
    flyvis_render_size: int = 128
    camera_mode: str = "track"          # "fixed": eye_cam turns with the skull;
                                        # "track": it moves with the skull but keeps its world
                                        # orientation, like gaze stabilised by the eyes
    flyvis_cell_types: tuple = field(default=("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"))
                                        # ("all",): every cell type of the network
    flyvis_pool_grid: int = 0           # 0: every neuron; n: mean per cell type over n x n eye patches


class Ball:
    """Straight-line, constant-speed ball. It waits at its start point and, at
    launch, is aimed at where the head is at that moment (plus a random offset),
    like a real throw. Moving the head before launch therefore gains nothing:
    only moving after launch dodges it."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng

    def sample(self, head):
        c, r = self.cfg, self.rng
        az = np.radians(r.uniform(-1, 1) * c.approach_cone_deg[0])
        el = np.radians(r.uniform(-1, 1) * c.approach_cone_deg[1])
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.start = head + c.start_dist * direction
        self.offset = np.array([0.0, *r.uniform(-c.aim_offset, c.aim_offset, 2)])
        self.speed = r.uniform(*c.speed)
        self.launch_time = r.uniform(*c.launch_delay)
        self.launched = False
        self.velocity = np.zeros(3)
        self.pass_time = np.inf

    def launch(self, head):
        self.aim = head + self.offset
        path = self.aim - self.start
        self.velocity = path / np.linalg.norm(path) * self.speed
        self.pass_time = self.launch_time + np.linalg.norm(path) / self.speed
        self.launched = True

    def position(self, t):
        return self.start + self.velocity * max(0.0, t - self.launch_time)


class NeckEvadeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 100}

    def __init__(self, config=None, render_mode=None, xml_path=TASK_XML):
        self.cfg = config or EnvConfig()
        assert self.cfg.obs_mode in ("state", "pixels", "flyvis")
        assert self.cfg.action_mode in ("muscles", "synergies")
        self.render_mode = render_mode
        if not Path(xml_path).exists():
            Neck6DBuilder(ORIGINAL_XML, xml_path).build()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        cam = self.model.camera("eye_cam").id
        self.model.cam_mode[cam] = {"fixed": mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
                                    "track": mujoco.mjtCamLight.mjCAMLIGHT_TRACK}[self.cfg.camera_mode]
        self.data = mujoco.MjData(self.model)
        self.head_id = self.model.site("head_center").id
        self.skull_id = self.model.body("skull").id
        self.dof_qpos = np.array([self.model.joint(n).qposadr[0] for n in DOF_NAMES])
        self.dof_qvel = np.array([self.model.joint(n).dofadr[0] for n in DOF_NAMES])
        self.ball = None
        self.renderers = {}
        self.encoder = None
        if self.cfg.obs_mode == "flyvis":
            from neck_rl.flyvis_encoder import FlyVisStepEncoder
            self.encoder = FlyVisStepEncoder(self.cfg.flyvis_cell_types, self.cfg.flyvis_render_size,
                                             pool_grid=self.cfg.flyvis_pool_grid)

        # action in [-1, 1], mapped to (a + 1) / 2: one muscle activation each, or one
        # synergy level each (then spread over the muscles by the synergy matrix)
        self.synergies = MuscleSynergies(self.model) if self.cfg.action_mode == "synergies" else None
        n_actions = self.synergies.n if self.synergies else self.model.nu
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_actions,), np.float32)
        spaces = {"proprio": gym.spaces.Box(-np.inf, np.inf, (2 * len(DOF_NAMES) + self.model.nu,), np.float32)}
        if self.cfg.obs_mode == "state":
            spaces["ball"] = gym.spaces.Box(-np.inf, np.inf, (6,), np.float32)
        elif self.cfg.obs_mode == "pixels":
            s = self.cfg.pixel_size
            spaces["image"] = gym.spaces.Box(0, 255, (self.cfg.frame_stack, s, s), np.uint8)
        else:
            spaces["flyvis"] = gym.spaces.Box(-np.inf, np.inf, (self.encoder.feature_dim,), np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    # ---------- simulation helpers ----------
    def _ball_pos(self):
        return self.ball.position(self.data.time)

    def _sync_ball(self):
        if not self.ball.launched and self.data.time >= self.ball.launch_time:
            self.ball.launch(self._head())
        self.data.mocap_pos[0] = self._ball_pos()

    def _camera_gray(self, size):
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, size, size)
        r = self.renderers[size]
        r.update_scene(self.data, camera="eye_cam")
        for flag in FAST_RENDER_OFF:
            r.scene.flags[flag] = 0
        rgb = r.render().astype(np.float32) / 255.0
        return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    def _head(self):
        return self.data.site_xpos[self.head_id].copy()

    def _gaze_change(self):
        return gaze_angles(self.data.xmat[self.skull_id]) - self.gaze0

    def _clearance(self):
        """Gap (m) between ball surface and head sphere now; negative means hit."""
        dist = np.linalg.norm(self._ball_pos() - self._head())
        return dist - self.cfg.head_radius - self.cfg.ball_radius

    def _predicted_miss(self):
        """Distance (m) between the head centre and the ball's straight path, i.e. how
        close the ball will pass if the head stays where it is now. Known as soon as the
        ball launches, so it rewards moving off the path long before impact.
        Used for the reward only, never observed."""
        if self.passed or not self.ball.launched:
            return np.inf
        rel = self._head() - self._ball_pos()
        v = self.ball.velocity / self.ball.speed
        return np.linalg.norm(rel - np.dot(rel, v) * v) if np.dot(rel, v) > 0 else np.linalg.norm(rel)

    # ---------- observations ----------
    def _obs(self, first=False):
        d = self.data
        obs = {"proprio": np.concatenate([d.qpos[self.dof_qpos], d.qvel[self.dof_qvel], d.act]).astype(np.float32)}
        if self.cfg.obs_mode == "state":
            obs["ball"] = np.concatenate([self._ball_pos() - self._head(), self.ball.velocity]).astype(np.float32)
        elif self.cfg.obs_mode == "pixels":
            frame = (self._camera_gray(self.cfg.pixel_size) * 255).astype(np.uint8)
            if first:
                self.frames = [frame] * self.cfg.frame_stack
            else:
                self.frames = self.frames[1:] + [frame]
            obs["image"] = np.stack(self.frames)
        else:
            frame = self._camera_gray(self.cfg.flyvis_render_size)
            obs["flyvis"] = self.encoder.reset(frame) if first else self.encoder.step(frame)
        return obs

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.gaze0 = gaze_angles(self.data.xmat[self.skull_id])
        self.ball = Ball(self.cfg, self.np_random)
        self.ball.sample(self._head())
        self._sync_ball()
        mujoco.mj_forward(self.model, self.data)
        self.passed = False
        self.min_clearance = np.inf
        return self._obs(first=True), {}

    def step(self, action):
        cfg = self.cfg
        level = (np.clip(action, -1, 1) + 1) / 2
        activation = self.synergies.activations(level) if self.synergies else level
        for _ in range(cfg.frame_skip):
            self.data.ctrl[:] = activation
            mujoco.mj_step(self.model, self.data)
            self._sync_ball()
        mujoco.mj_forward(self.model, self.data)

        gaze = self._gaze_change()
        clearance = self._clearance()
        self.min_clearance = min(self.min_clearance, clearance)
        upright = np.exp(-np.sum(gaze ** 2) / (2 * cfg.upright_sigma_deg ** 2))
        effort = np.mean(activation ** 2)
        miss = self._predicted_miss()
        touch = cfg.head_radius + cfg.ball_radius
        # linear in the miss distance: 1 on a dead-centre path, 0.41 when it would just
        # graze, 0 at `near_margin` beyond touching. Every cm off the path counts.
        near = np.clip(1 - miss / (touch + cfg.near_margin), 0, 1) if np.isfinite(miss) else 0.0
        reward = cfg.w_upright * upright - cfg.w_effort * effort - cfg.w_near * near

        hit = clearance < 0
        fell = np.any(np.abs(gaze) > cfg.fall_deg)
        unstable = self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
        dodged = False
        if not self.passed and self.data.time >= self.ball.pass_time and not hit:
            self.passed = dodged = True
            reward += cfg.dodge_bonus
        if hit:
            reward -= cfg.hit_penalty
        elif fell:
            reward -= cfg.fall_penalty
        terminated = bool(hit or fell or unstable)
        truncated = bool(not terminated and self.data.time >= self.ball.pass_time + cfg.after_pass)

        info = dict(hit=hit, fell=fell, unstable=unstable, dodged=dodged, upright=upright,
                    effort=effort, clearance=clearance, min_clearance=self.min_clearance,
                    predicted_clearance=miss - touch, gaze_change=gaze,
                    is_success=bool((terminated or truncated) and self.passed and not hit and not fell))
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if "side" not in self.renderers:
            self.renderers["side"] = mujoco.Renderer(self.model, 368, 480)  # multiples of 16 for mp4
        r = self.renderers["side"]
        r.update_scene(self.data, camera="side_cam")
        side = r.render()
        eye = (np.clip(self._camera_gray(120), 0, 1) * 255).astype(np.uint8)
        side[:120, -120:] = eye[..., None]  # eye-camera inset in the top-right corner
        return side

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.renderers = {}
