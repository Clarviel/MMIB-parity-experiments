import os
import re
from pathlib import Path

import numpy as np
from gymnasium import spaces

from MMIB.config import (
    comm_decay_alpha,
    comm_radius,
    max_cycles,
    num_agents,
    stochastic_topology,
)

try:
    import mujoco
except ImportError:
    mujoco = None


class QuadrupedMujocoWrapper:
    """
    MuJoCo quadruped-team environment with layered control:
      - High-level policy action: discrete planar command (stop + 8 directions).
      - Low-level controller: base velocity tracking + leg joint posture/gait tracking.

    Interface is compatible with train/evaluate:
      - reset(seed) -> obs_dict
      - step(actions_dict) -> obs, rewards, dones, infos
      - get_comm_matrix(stochastic=True)
      - get_metrics_comm_matrix()
      - fields: agents, env.action_space(agent).n
    This environment aligns with draft_v3.5's modeling intent:
      - quadruped state abstraction with proprioception + exteroception
      - dynamic topology communication statistics
      - high-level command tracked by low-level controller
    """

    def __init__(self, seed=None):
        if mujoco is None:
            raise ImportError(
                "MuJoCo python package is not installed. "
                "Please install with: pip install mujoco"
            )

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.env = self
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.possible_agents = list(self.agents)

        # Simulation
        self.dt = float(os.getenv("Q2_MJ_DT", 0.01))
        self.frame_skip = int(os.getenv("Q2_MJ_FRAME_SKIP", 5))
        self.mj_njmax = int(os.getenv("Q2_MJ_NJMAX", 40000))
        self.mj_nconmax = int(os.getenv("Q2_MJ_NCONMAX", 40000))
        self.attach_copy_during_attach = os.getenv("Q2_ATTACH_COPY", "true").lower() == "true"
        self.world_limit = float(os.getenv("Q2_WORLD_LIMIT", 5.0))
        self.floor_rgba = os.getenv("Q2_FLOOR_RGBA", "1 1 1 1")

        # Quadruped body geometry
        self.base_height = float(os.getenv("Q2_BASE_HEIGHT", 0.34))
        self.body_len = float(os.getenv("Q2_BODY_LEN", 0.42))
        self.body_wid = float(os.getenv("Q2_BODY_WID", 0.22))
        self.body_hei = float(os.getenv("Q2_BODY_HEI", 0.11))
        self.thigh_len = float(os.getenv("Q2_THIGH_LEN", 0.17))
        self.shank_len = float(os.getenv("Q2_SHANK_LEN", 0.17))
        self.foot_radius = float(os.getenv("Q2_FOOT_RADIUS", 0.028))
        self.leg_capsule_radius = float(os.getenv("Q2_LEG_RADIUS", 0.022))
        self.robot_source = os.getenv("Q2_ROBOT_SOURCE", "procedural").lower()
        project_root = Path(__file__).resolve().parents[2]
        default_model_candidates = (
            project_root / "third_party" / "mujoco_menagerie" / "unitree_go1" / "go1.xml",
            project_root / "third_party" / "mujoco_menagerie" / "unitree_a1" / "a1.xml",
        )
        default_model_path = next((str(path) for path in default_model_candidates if path.exists()), "")
        self.official_model_path = os.getenv("Q2_OFFICIAL_MODEL_PATH", default_model_path).strip()
        self.use_official_model = self.robot_source in ("official", "go1", "a1")
        if self.official_model_path:
            self.use_official_model = True
        if self.use_official_model and (not self.official_model_path or not os.path.exists(self.official_model_path)):
            print(
                "[Warn] Official model requested but Q2_OFFICIAL_MODEL_PATH is missing/invalid. "
                "Falling back to procedural quadruped model."
            )
            self.use_official_model = False
        if self.use_official_model:
            print(f"[Info] Using official quadruped model: {self.official_model_path}")
        self.foot_clearance_target = float(os.getenv("Q2_FOOT_CLEARANCE_TARGET", -0.003))
        self.foot_clearance_target = float(np.clip(self.foot_clearance_target, -0.03, 0.05))
        self.official_leg_control = os.getenv("Q2_OFFICIAL_LEG_CONTROL", "true").lower() == "true"
        self.official_gait_amp_scale = float(os.getenv("Q2_OFFICIAL_GAIT_AMP_SCALE", 0.35))
        self.official_gait_amp_scale = float(np.clip(self.official_gait_amp_scale, 0.0, 1.0))

        # High-level action (task command)
        self.max_speed = float(os.getenv("Q2_MAX_SPEED", 1.2))
        self.max_yaw_rate = float(os.getenv("Q2_MAX_YAW_RATE", 1.5))
        self.yaw_kp = float(os.getenv("Q2_YAW_KP", 3.0))

        # Low-level (gait/joint) control
        self.gait_freq = float(os.getenv("Q2_GAIT_FREQ", 2.0))
        self.hip_abd_out = float(os.getenv("Q2_HIP_ABD_OUT", 0.08))
        self.hip_pitch_base = float(os.getenv("Q2_HIP_PITCH_BASE", -0.45))
        self.knee_base = float(os.getenv("Q2_KNEE_BASE", 0.95))
        self.hip_pitch_amp = float(os.getenv("Q2_HIP_PITCH_AMP", 0.28))
        self.knee_amp = float(os.getenv("Q2_KNEE_AMP", 0.36))

        # Goal/task
        self.goal = np.array([3.5, 3.5], dtype=np.float32)
        self.random_goal = os.getenv("Q2_RANDOM_GOAL", "true").lower() == "true"
        self.goal_min = np.array(
            [
                float(os.getenv("Q2_GOAL_X_MIN", 1.2)),
                float(os.getenv("Q2_GOAL_Y_MIN", 0.5)),
            ],
            dtype=np.float32,
        )
        self.goal_max = np.array(
            [
                float(os.getenv("Q2_GOAL_X_MAX", 2.8)),
                float(os.getenv("Q2_GOAL_Y_MAX", 2.4)),
            ],
            dtype=np.float32,
        )
        self.goal_radius = float(os.getenv("Q2_GOAL_RADIUS", 1.5))
        self.goal_reward_radius = float(os.getenv("Q2_GOAL_REWARD_RADIUS", max(2.0, 2.5 * self.goal_radius)))
        self.goal_obs_agent_count = int(os.getenv("Q2_GOAL_OBS_AGENTS", min(2, max(num_agents, 1))))

        # Formation/collision
        self.collision_radius = float(os.getenv("Q2_COLLISION_RADIUS", 0.33))
        self.desired_spacing = float(os.getenv("Q2_DESIRED_SPACING", 0.9))
        self.success_form_thresh = float(os.getenv("Q2_SUCCESS_FORM_THRESH", 0.8))
        self.success_hold_steps = int(os.getenv("Q2_SUCCESS_HOLD_STEPS", 1))
        self.success_hold_count = 0

        # Observation model (proprio + extero + neighbors)
        self.obs_include_neighbor = os.getenv("Q2_OBS_INCLUDE_NEIGHBOR", "true").lower() == "true"
        self.sensor_mode = os.getenv("Q2_SENSOR_MODE", "paper").lower()
        if self.sensor_mode not in ("paper", "nearest", "lidar_grid"):
            self.sensor_mode = "paper"

        self.lidar_rays = int(os.getenv("Q2_LIDAR_RAYS", 16))
        self.lidar_max_range = float(os.getenv("Q2_LIDAR_RANGE", 3.0))
        self.lidar_fov_deg = float(os.getenv("Q2_LIDAR_FOV_DEG", 180.0))
        self.grid_size = int(os.getenv("Q2_GRID_SIZE", 7))
        if self.grid_size < 3:
            self.grid_size = 3
        if self.grid_size % 2 == 0:
            self.grid_size += 1
        self.grid_cell = float(os.getenv("Q2_GRID_CELL", 0.5))
        self.grid_half = self.grid_size // 2
        self.include_nearest_obstacle = os.getenv(
            "Q2_INCLUDE_NEAREST_OBS",
            "true" if self.sensor_mode in ("paper", "nearest") else "false",
        ).lower() == "true"
        self.k_nei = int(os.getenv("Q2_NEIGHBOR_OBS_K", min(1, max(0, num_agents - 1))))
        self.k_nei = int(np.clip(self.k_nei, 0, max(0, num_agents - 1)))

        # Obstacles
        self.num_obstacles = int(os.getenv("Q2_NUM_OBSTACLES", 2))
        self.obstacles = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_radius = float(os.getenv("Q2_OBS_RADIUS", 0.50))
        self.obstacle_half_height = float(os.getenv("Q2_OBS_HALF_HEIGHT", 0.35))
        self.obstacle_layout = os.getenv("Q2_OBS_LAYOUT", "corridor").lower()
        self.corridor_gap_half_width = float(os.getenv("Q2_CORRIDOR_GAP_HALF_WIDTH", 1.2))
        self.corridor_x_min = float(os.getenv("Q2_CORRIDOR_X_MIN", -0.05))
        self.corridor_x_max = float(os.getenv("Q2_CORRIDOR_X_MAX", 0.45))
        self.spawn_center_min = np.array(
            [
                float(os.getenv("Q2_SPAWN_CENTER_X_MIN", -2.4)),
                float(os.getenv("Q2_SPAWN_CENTER_Y_MIN", -1.8)),
            ],
            dtype=np.float32,
        )
        self.spawn_center_max = np.array(
            [
                float(os.getenv("Q2_SPAWN_CENTER_X_MAX", -1.4)),
                float(os.getenv("Q2_SPAWN_CENTER_Y_MAX", -0.6)),
            ],
            dtype=np.float32,
        )
        self.spawn_jitter = float(os.getenv("Q2_SPAWN_JITTER", 0.65))
        self.spawn_formation_scale = float(os.getenv("Q2_SPAWN_FORMATION_SCALE", 0.9))
        self.spawn_formation_jitter = float(os.getenv("Q2_SPAWN_FORMATION_JITTER", 0.12))

        # Reward
        self.w_progress = float(os.getenv("Q2_REWARD_PROGRESS", 6.0))
        self.w_goal = float(os.getenv("Q2_REWARD_GOAL", 0.08))
        self.w_form = float(os.getenv("Q2_REWARD_FORM", 0.15))
        self.w_collision = float(os.getenv("Q2_REWARD_COLLISION", 0.6))
        self.w_time = float(os.getenv("Q2_REWARD_TIME", 0.005))
        self.w_connectivity = float(os.getenv("Q2_REWARD_CONNECTIVITY", 0.2))
        self.w_goal_arrive = float(os.getenv("Q2_REWARD_GOAL_ARRIVE", 2.5))
        self.w_goal_form = float(os.getenv("Q2_REWARD_GOAL_FORM", 2.5))
        self.w_goal_form_penalty = float(os.getenv("Q2_REWARD_GOAL_FORM_PENALTY", 0.6))
        self.success_bonus = float(os.getenv("Q2_SUCCESS_BONUS", 120.0))
        self.form_ref_mix = float(os.getenv("Q2_FORM_REF_MIX", 0.5))

        # Research-grade realism knobs
        self.enable_domain_rand = os.getenv("Q2_DOMAIN_RAND", "false").lower() == "true"
        self.floor_friction_scale_min = float(os.getenv("Q2_FRICTION_SCALE_MIN", 0.7))
        self.floor_friction_scale_max = float(os.getenv("Q2_FRICTION_SCALE_MAX", 1.3))
        self.body_mass_scale_min = float(os.getenv("Q2_BODY_MASS_SCALE_MIN", 0.85))
        self.body_mass_scale_max = float(os.getenv("Q2_BODY_MASS_SCALE_MAX", 1.15))

        default_delay = 0 if self.use_official_model else 1
        default_smooth = 0.90 if self.use_official_model else 0.65
        self.action_delay_steps = int(os.getenv("Q2_ACTION_DELAY_STEPS", default_delay))
        self.command_smooth_alpha = float(os.getenv("Q2_CMD_SMOOTH_ALPHA", default_smooth))
        self.command_smooth_alpha = float(np.clip(self.command_smooth_alpha, 0.0, 1.0))

        self.obs_pos_noise_std = float(os.getenv("Q2_OBS_POS_NOISE_STD", 0.0))
        self.obs_vel_noise_std = float(os.getenv("Q2_OBS_VEL_NOISE_STD", 0.0))
        self.obs_yaw_noise_std = float(os.getenv("Q2_OBS_YAW_NOISE_STD", 0.0))
        self.obs_joint_noise_std = float(os.getenv("Q2_OBS_JOINT_NOISE_STD", 0.0))
        self.obs_joint_vel_noise_std = float(os.getenv("Q2_OBS_JVEL_NOISE_STD", 0.0))
        self.obs_goal_noise_std = float(os.getenv("Q2_OBS_GOAL_NOISE_STD", 0.0))
        self.lidar_noise_std = float(os.getenv("Q2_LIDAR_NOISE_STD", 0.0))
        self.lidar_dropout_prob = float(os.getenv("Q2_LIDAR_DROPOUT", 0.0))
        self.lidar_dropout_prob = float(np.clip(self.lidar_dropout_prob, 0.0, 1.0))
        self.comm_max_neighbors = int(os.getenv("Q2_COMM_MAX_NEIGHBORS", min(2, max(0, num_agents - 1))))
        self.comm_max_neighbors = int(np.clip(self.comm_max_neighbors, 0, max(0, num_agents - 1)))

        # Keep paper-consistent default: Eq.(7) distance-based stochastic topology.
        self.comm_model = os.getenv("Q2_COMM_MODEL", "distance").lower()  # distance | fading
        if self.comm_model not in ("distance", "fading"):
            self.comm_model = "distance"
        self.comm_tx_power_dbm = float(os.getenv("Q2_COMM_TX_POWER_DBM", -60.0))
        self.comm_noise_dbm = float(os.getenv("Q2_COMM_NOISE_DBM", -90.0))
        self.comm_pathloss_exp = float(os.getenv("Q2_COMM_PATHLOSS_EXP", 2.0))
        self.comm_shadow_sigma_db = float(os.getenv("Q2_COMM_SHADOW_SIGMA_DB", 3.0))
        self.comm_fading_sigma_db = float(os.getenv("Q2_COMM_FADING_SIGMA_DB", 2.0))
        self.comm_block_penalty_db = float(os.getenv("Q2_COMM_BLOCK_PENALTY_DB", 12.0))
        self.comm_snr_mid_db = float(os.getenv("Q2_COMM_SNR_MID_DB", 5.0))
        self.comm_snr_scale_db = float(os.getenv("Q2_COMM_SNR_SCALE_DB", 3.0))
        self.comm_obstacle_blocking = os.getenv("Q2_COMM_OBS_BLOCK", "true").lower() == "true"

        # Velocity actuator gains
        default_vel_kv = 40.0 if self.use_official_model else 8.0
        default_yaw_kv = 10.0 if self.use_official_model else 6.0
        self.vel_kv = float(os.getenv("Q2_MJ_VEL_KV", default_vel_kv))
        self.yaw_kv = float(os.getenv("Q2_MJ_YAW_KV", default_yaw_kv))
        self.joint_kp = float(os.getenv("Q2_MJ_JOINT_KP", 22.0))

        # High-level discrete commands in world frame
        self._action_cmds = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [-1.0, 0.0],
                [0.0, 1.0],
                [0.0, -1.0],
                [0.707, 0.707],
                [0.707, -0.707],
                [-0.707, 0.707],
                [-0.707, -0.707],
            ],
            dtype=np.float32,
        )
        self._action_space = spaces.Discrete(len(self._action_cmds))

        self.leg_names = ("fl", "fr", "rl", "rr")
        self._trot_phase_offsets = np.array([0.0, np.pi, np.pi, 0.0], dtype=np.float32)
        self._official_home_leg_pose = np.zeros((4, 3), dtype=np.float32)
        self._official_home_leg_pose_ready = False
        if self.use_official_model:
            self._official_home_leg_pose, self._official_home_leg_pose_ready = self._load_official_home_leg_pose()

        # Runtime states
        self.positions = np.zeros((num_agents, 2), dtype=np.float32)
        self.velocities = np.zeros((num_agents, 2), dtype=np.float32)
        self.yaws = np.zeros((num_agents,), dtype=np.float32)
        self.joint_pos = np.zeros((num_agents, 4, 3), dtype=np.float32)
        self.joint_vel = np.zeros((num_agents, 4, 3), dtype=np.float32)
        self.foot_contacts = np.zeros((num_agents, 4), dtype=np.float32)
        self.gait_phase = np.zeros((num_agents,), dtype=np.float32)
        self.prev_cmd_xy = np.zeros((num_agents, 2), dtype=np.float32)
        self.cmd_buffer = [
            [np.zeros((2,), dtype=np.float32) for _ in range(max(1, self.action_delay_steps + 1))]
            for _ in range(num_agents)
        ]

        self.step_count = 0
        self.prev_goal_dist = None
        self.goal_visible_mask = np.zeros((num_agents,), dtype=np.float32)
        self.metrics_comm_matrix = None
        self.last_comm_prob = np.zeros((num_agents, num_agents), dtype=np.float32)

        obs_dim = self._obs_dim()
        low = np.full((obs_dim,), -np.inf, dtype=np.float32)
        high = np.full((obs_dim,), np.inf, dtype=np.float32)
        self._obs_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._formation_offsets = self._build_formation_offsets()
        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._cache_mujoco_handles()
        if self.use_official_model:
            if self._official_home_leg_pose_ready:
                for i in range(num_agents):
                    for li in range(4):
                        for ji in range(3):
                            qpa = int(self._leg_qpos_addr[i, li, ji])
                            if qpa >= 0:
                                self.data.qpos[qpa] = float(self._official_home_leg_pose[li, ji])
            mujoco.mj_forward(self.model, self.data)
            self._auto_calibrate_official_base_height()

    def action_space(self, _agent_name):
        return self._action_space

    def observation_space(self, _agent_name):
        return self._obs_space

    def _obs_dim(self):
        # Paper-aligned high-level observation:
        # ego pos(2) + ego vel(2) + task guidance(2)
        base = 2 + 2 + 2
        if self.include_nearest_obstacle:
            base += 2
        if self.sensor_mode == "lidar_grid":
            base += self.lidar_rays + self.grid_size * self.grid_size
        if self.obs_include_neighbor:
            base += 4 * self.k_nei
        return base

    def _load_official_home_leg_pose(self):
        pose = np.zeros((4, 3), dtype=np.float32)
        found = False
        try:
            src = mujoco.MjModel.from_xml_path(self.official_model_path)
            if int(src.nkey) > 0:
                qref = np.array(src.key_qpos[0], dtype=np.float64)
            else:
                qref = np.array(src.qpos0, dtype=np.float64)

            for jid in range(src.njnt):
                if int(src.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                    continue
                jname = (src.joint(jid).name or "").lower()
                li = self._classify_leg_from_name(jname)
                di = self._classify_dof_from_name(jname)
                if li is None or di is None:
                    continue
                qadr = int(src.jnt_qposadr[jid])
                pose[li, di] = float(qref[qadr])
                found = True
        except Exception as e:
            print(f"[Warn] Failed to parse official home pose from model: {e}")

        if not found:
            pose = self._default_leg_pose(speed=0.0)
        return pose.astype(np.float32), bool(found)

    def _sanitize_child_spec(self, child_spec):
        # Remove world-level visuals/geoms from child scene files.
        wb = child_spec.worldbody
        if hasattr(wb, "geoms"):
            for g in list(wb.geoms):
                child_spec.delete(g)
        if hasattr(wb, "lights"):
            for l in list(wb.lights):
                child_spec.delete(l)

        # Keep collisions only on likely foot-end geoms for stable planar task dynamics.
        if hasattr(child_spec, "geoms"):
            for g in list(child_spec.geoms):
                name_l = (g.name or "").lower()
                toks = set(t for t in re.split(r"[^a-z0-9]+", name_l) if t)
                is_foot = ("foot" in toks) or ("toe" in toks) or ("paw" in toks) or (name_l in ("fr", "fl", "rr", "rl"))
                if not is_foot:
                    g.contype = 0
                    g.conaffinity = 0

        # Remove keyframes from child specs to avoid qpos-size mismatch after attach.
        if hasattr(child_spec, "keys"):
            for k in list(child_spec.keys):
                child_spec.delete(k)

        # Remove free joints so the attached child is fixed to carrier frame.
        for j in list(child_spec.joints):
            if int(j.type) == int(mujoco.mjtJoint.mjJNT_FREE):
                child_spec.delete(j)

    def _auto_calibrate_official_base_height(self):
        # Shift each carrier in z so the lowest official-robot geom sits near the floor.
        # Re-anchor to baseline each call to avoid cumulative drift across resets.
        for i in range(num_agents):
            cid = int(self._carrier_body_id[i]) if hasattr(self, "_carrier_body_id") else -1
            if cid >= 0:
                self.model.body_pos[cid, 2] = float(self._carrier_base_z[i])
        mujoco.mj_forward(self.model, self.data)

        adjusted = False
        for i in range(num_agents):
            carrier_bid = int(self._carrier_body_id[i]) if hasattr(self, "_carrier_body_id") else -1
            if int(carrier_bid) < 0:
                continue

            # Prefer dedicated foot geoms for calibration when available.
            foot_gids = [gid for gid, (ai, _) in self._foot_geom_to_idx.items() if ai == i]
            if len(foot_gids) == 0:
                pref = f"r{i}_"
                geom_ids = [gid for gid in range(self.model.ngeom) if (self.model.geom(gid).name or "").startswith(pref)]
            else:
                geom_ids = foot_gids

            min_low_z = np.inf
            for gid in geom_ids:
                low_z = float(self.data.geom_xpos[gid, 2] - self.model.geom_rbound[gid])
                if low_z < min_low_z:
                    min_low_z = low_z
            if not np.isfinite(min_low_z):
                continue
            dz = self.foot_clearance_target - min_low_z
            self.model.body_pos[carrier_bid, 2] += dz
            adjusted = True
        if adjusted:
            mujoco.mj_forward(self.model, self.data)

    def _build_model_official(self):
        goal_xml = (
            '<body name="goal_body" pos="0 0 0">'
            '<geom name="goal_geom" type="sphere" size="0.20" '
            'rgba="0.98 0.20 0.20 0.95" contype="0" conaffinity="0"/>'
            "</body>"
        )

        obstacle_bodies = []
        for k in range(self.num_obstacles):
            if k % 4 == 0:
                rgba = "0.92 0.45 0.25 1"
            elif k % 4 == 1:
                rgba = "0.20 0.76 0.56 1"
            elif k % 4 == 2:
                rgba = "0.98 0.78 0.26 1"
            else:
                rgba = "0.45 0.67 0.99 1"
            obstacle_bodies.append(
                (
                    f'<body name="obs_body_{k}" pos="0 0 {self.obstacle_half_height}">'
                    f'<geom name="obs_{k}" type="cylinder" '
                    f'size="{self.obstacle_radius} {self.obstacle_half_height}" '
                    f'rgba="{rgba}" contype="1" conaffinity="1"/>'
                    "</body>"
                )
            )
        obstacle_xml = "\n".join(obstacle_bodies)

        carrier_bodies = []
        actuators = []
        for i in range(num_agents):
            carrier_bodies.append(
                (
                    # Keep carrier origin at (0,0); x/y placement is controlled by slide-joint qpos
                    # in reset/_set_state_to_mujoco to avoid double-applying offsets.
                    f'<body name="carrier_{i}" pos="0 0 {self.base_height}">'
                    f'<joint name="q{i}_x" type="slide" axis="1 0 0" limited="true" '
                    f'range="{-self.world_limit} {self.world_limit}" damping="1.2"/>'
                    f'<joint name="q{i}_y" type="slide" axis="0 1 0" limited="true" '
                    f'range="{-self.world_limit} {self.world_limit}" damping="1.2"/>'
                    f'<joint name="q{i}_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1.0"/>'
                    f'<geom name="q{i}_carrier_geom" type="box" size="0.03 0.03 0.01" '
                    'rgba="0 0 0 0" contype="0" conaffinity="0"/>'
                    "</body>"
                )
            )

            actuators.extend(
                [
                    f'<velocity name="q{i}_x_vel" joint="q{i}_x" kv="{self.vel_kv}" '
                    f'ctrlrange="{-self.max_speed} {self.max_speed}"/>',
                    f'<velocity name="q{i}_y_vel" joint="q{i}_y" kv="{self.vel_kv}" '
                    f'ctrlrange="{-self.max_speed} {self.max_speed}"/>',
                    f'<velocity name="q{i}_yaw_vel" joint="q{i}_yaw" kv="{self.yaw_kv}" '
                    f'ctrlrange="{-self.max_yaw_rate} {self.max_yaw_rate}"/>',
                ]
            )

        carrier_xml = "\n".join(carrier_bodies)
        actuator_xml = "\n".join(actuators)
        def _compile_parent(copy_during_attach, size_njmax, size_nconmax):
            parent_xml = f"""
<mujoco model="multi_agent_quadruped_official_task">
  <option timestep="{self.dt}" gravity="0 0 -9.81" integrator="Euler" iterations="50"/>
  <size njmax="{size_njmax}" nconmax="{size_nconmax}"/>
  <visual>
    <map znear="0.01" zfar="80"/>
  </visual>
  <worldbody>
            <geom name="floor" type="plane" pos="0 0 0" size="{self.world_limit} {self.world_limit} 0.1"
                  rgba="{self.floor_rgba}" friction="1.0 0.01 0.001" contype="1" conaffinity="1"/>
    <light name="main_light" pos="0 0 8" dir="0 0 -1" diffuse="1 1 1"/>
    {goal_xml}
    {obstacle_xml}
    {carrier_xml}
  </worldbody>
  <actuator>
    {actuator_xml}
  </actuator>
</mujoco>
"""
            parent = mujoco.MjSpec.from_string(parent_xml)
            parent.copy_during_attach = bool(copy_during_attach)
            child_specs = []

            for i in range(num_agents):
                child = mujoco.MjSpec.from_file(self.official_model_path)
                self._sanitize_child_spec(child)
                carrier = parent.body(f"carrier_{i}")
                fr = carrier.add_frame(name=f"carrier_attach_{i}")
                fr.pos = [0.0, 0.0, 0.0]
                parent.attach(child, prefix=f"r{i}_", frame=fr)
                # Keep child specs alive until compile when copy_during_attach=False.
                child_specs.append(child)

            return parent.compile()

        attempts = [(self.attach_copy_during_attach, self.mj_njmax, self.mj_nconmax)]
        if self.attach_copy_during_attach:
            attempts.append((False, self.mj_njmax, self.mj_nconmax))

        reduced_njmax = max(8000, min(self.mj_njmax, 16000))
        reduced_nconmax = max(8000, min(self.mj_nconmax, 16000))
        if reduced_njmax != self.mj_njmax or reduced_nconmax != self.mj_nconmax:
            attempts.append((False, reduced_njmax, reduced_nconmax))

        seen = set()
        dedup_attempts = []
        for item in attempts:
            if item not in seen:
                seen.add(item)
                dedup_attempts.append(item)

        last_memory_error = None
        for copy_flag, njmax_v, nconmax_v in dedup_attempts:
            try:
                if copy_flag != self.attach_copy_during_attach or njmax_v != self.mj_njmax or nconmax_v != self.mj_nconmax:
                    print(
                        "[Warn] Retrying MuJoCo compile with "
                        f"Q2_ATTACH_COPY={'true' if copy_flag else 'false'}, "
                        f"Q2_MJ_NJMAX={njmax_v}, Q2_MJ_NCONMAX={nconmax_v}"
                    )
                return _compile_parent(copy_flag, njmax_v, nconmax_v)
            except ValueError as e:
                if "Could not allocate memory" not in str(e):
                    raise
                last_memory_error = e

        if last_memory_error is not None:
            raise last_memory_error
        raise RuntimeError("Failed to build official MuJoCo model for unknown reason.")

    def _build_model(self):
        if self.use_official_model:
            return self._build_model_official()

        goal_xml = (
            '<body name="goal_body" pos="0 0 0">'
            '<geom name="goal_geom" type="sphere" size="0.20" '
            'rgba="0.98 0.20 0.20 0.95" contype="0" conaffinity="0"/>'
            "</body>"
        )

        obstacle_bodies = []
        for k in range(self.num_obstacles):
            if k % 4 == 0:
                rgba = "0.92 0.45 0.25 1"
            elif k % 4 == 1:
                rgba = "0.20 0.76 0.56 1"
            elif k % 4 == 2:
                rgba = "0.98 0.78 0.26 1"
            else:
                rgba = "0.45 0.67 0.99 1"
            obstacle_bodies.append(
                (
                    f'<body name="obs_body_{k}" pos="0 0 {self.obstacle_half_height}">'
                    f'<geom name="obs_{k}" type="cylinder" '
                    f'size="{self.obstacle_radius} {self.obstacle_half_height}" '
                    f'rgba="{rgba}" contype="1" conaffinity="1"/>'
                    "</body>"
                )
            )
        obstacle_xml = "\n".join(obstacle_bodies)

        agent_bodies = []
        actuators = []

        hip_x = self.body_len * 0.42
        hip_y = self.body_wid * 0.48

        for i in range(num_agents):
            leg_xml_parts = []
            for leg, (sx, sy) in zip(
                self.leg_names,
                ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)),
            ):
                leg_xml_parts.append(
                    (
                        f'<body name="q{i}_{leg}_hip" pos="{sx * hip_x} {sy * hip_y} {-0.5 * self.body_hei}">'
                        f'<joint name="q{i}_{leg}_ha" type="hinge" axis="1 0 0" range="-0.6 0.6" damping="0.8"/>'
                        f'<geom name="q{i}_{leg}_hip_geom" type="sphere" size="{self.leg_capsule_radius}" '
                        'rgba="0.15 0.15 0.15 1" contype="1" conaffinity="1"/>'
                        f'<body name="q{i}_{leg}_thigh" pos="0 0 0">'
                        f'<joint name="q{i}_{leg}_hp" type="hinge" axis="0 1 0" range="-1.3 1.1" damping="0.8"/>'
                        f'<geom name="q{i}_{leg}_thigh_geom" type="capsule" '
                        f'fromto="0 0 0 0 0 {-self.thigh_len}" size="{self.leg_capsule_radius}" '
                        'rgba="0.20 0.20 0.20 1" contype="1" conaffinity="1"/>'
                        f'<body name="q{i}_{leg}_shank" pos="0 0 {-self.thigh_len}">'
                        f'<joint name="q{i}_{leg}_kn" type="hinge" axis="0 1 0" range="-2.2 0.2" damping="0.8"/>'
                        f'<geom name="q{i}_{leg}_shank_geom" type="capsule" '
                        f'fromto="0 0 0 0 0 {-self.shank_len}" size="{self.leg_capsule_radius}" '
                        'rgba="0.25 0.25 0.25 1" contype="1" conaffinity="1"/>'
                        f'<body name="q{i}_{leg}_foot" pos="0 0 {-self.shank_len}">'
                        f'<geom name="q{i}_{leg}_foot_geom" type="sphere" size="{self.foot_radius}" '
                        'rgba="0.10 0.10 0.10 1" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"/>'
                        "</body>"
                        "</body>"
                        "</body>"
                        "</body>"
                    )
                )

            legs_xml = "\n".join(leg_xml_parts)
            agent_bodies.append(
                (
                    f'<body name="quad_{i}" pos="0 0 {self.base_height}">'
                    f'<joint name="q{i}_x" type="slide" axis="1 0 0" limited="true" '
                    f'range="{-self.world_limit} {self.world_limit}" damping="1.2"/>'
                    f'<joint name="q{i}_y" type="slide" axis="0 1 0" limited="true" '
                    f'range="{-self.world_limit} {self.world_limit}" damping="1.2"/>'
                    f'<joint name="q{i}_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1.0"/>'
                    f'<geom name="q{i}_trunk" type="box" '
                    f'size="{0.5 * self.body_len} {0.5 * self.body_wid} {0.5 * self.body_hei}" '
                    'rgba="0.18 0.42 0.86 1" mass="3.0" contype="1" conaffinity="1"/>'
                    f'{legs_xml}'
                    "</body>"
                )
            )

            actuators.extend(
                [
                    f'<velocity name="q{i}_x_vel" joint="q{i}_x" kv="{self.vel_kv}" '
                    f'ctrlrange="{-self.max_speed} {self.max_speed}"/>',
                    f'<velocity name="q{i}_y_vel" joint="q{i}_y" kv="{self.vel_kv}" '
                    f'ctrlrange="{-self.max_speed} {self.max_speed}"/>',
                    f'<velocity name="q{i}_yaw_vel" joint="q{i}_yaw" kv="{self.yaw_kv}" '
                    f'ctrlrange="{-self.max_yaw_rate} {self.max_yaw_rate}"/>',
                ]
            )

            for leg in self.leg_names:
                actuators.extend(
                    [
                        f'<position name="q{i}_{leg}_ha_pos" joint="q{i}_{leg}_ha" kp="{self.joint_kp}" '
                        'ctrlrange="-0.6 0.6"/>',
                        f'<position name="q{i}_{leg}_hp_pos" joint="q{i}_{leg}_hp" kp="{self.joint_kp}" '
                        'ctrlrange="-1.3 1.1"/>',
                        f'<position name="q{i}_{leg}_kn_pos" joint="q{i}_{leg}_kn" kp="{self.joint_kp}" '
                        'ctrlrange="-2.2 0.2"/>',
                    ]
                )

        agent_xml = "\n".join(agent_bodies)
        actuator_xml = "\n".join(actuators)

        xml = f"""
<mujoco model="multi_agent_quadruped_task">
  <option timestep="{self.dt}" gravity="0 0 -9.81" integrator="Euler" iterations="50"/>
  <size njmax="20000" nconmax="20000"/>
  <visual>
    <map znear="0.01" zfar="50"/>
  </visual>
  <worldbody>
            <geom name="floor" type="plane" pos="0 0 0" size="{self.world_limit} {self.world_limit} 0.1"
                  rgba="{self.floor_rgba}" friction="1.0 0.01 0.001" contype="1" conaffinity="1"/>
    <light name="main_light" pos="0 0 8" dir="0 0 -1" diffuse="1 1 1"/>
    {goal_xml}
    {obstacle_xml}
    {agent_xml}
  </worldbody>
  <actuator>
    {actuator_xml}
  </actuator>
</mujoco>
"""
        return mujoco.MjModel.from_xml_string(xml)

    def _cache_mujoco_handles(self):
        self._qpos_addr = np.zeros((num_agents, 3), dtype=np.int32)  # x, y, yaw
        self._qvel_addr = np.zeros((num_agents, 3), dtype=np.int32)
        self._base_ctrl_addr = np.zeros((num_agents, 3), dtype=np.int32)  # vx, vy, yaw_rate
        self._carrier_body_id = np.full((num_agents,), -1, dtype=np.int32)
        self._carrier_base_z = np.zeros((num_agents,), dtype=np.float64)

        self._leg_qpos_addr = np.full((num_agents, 4, 3), -1, dtype=np.int32)
        self._leg_qvel_addr = np.full((num_agents, 4, 3), -1, dtype=np.int32)
        self._leg_ctrl_addr = np.full((num_agents, 4, 3), -1, dtype=np.int32)
        self._leg_actuator_position_mode = np.zeros((num_agents, 4, 3), dtype=np.bool_)

        self._goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_body")
        self._goal_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_geom")

        self._obstacle_geom_ids = np.zeros((self.num_obstacles,), dtype=np.int32)
        self._obstacle_body_ids = np.zeros((self.num_obstacles,), dtype=np.int32)

        self._agent_geom_to_idx = {}
        self._agent_geom_ids = []
        self._foot_geom_to_idx = {}

        for k in range(self.num_obstacles):
            self._obstacle_geom_ids[k] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{k}")
            self._obstacle_body_ids[k] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_body_{k}")

        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._quad_body_ids = np.zeros((num_agents,), dtype=np.int32)

        for i in range(num_agents):
            if self.use_official_model:
                self._quad_body_ids[i] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"carrier_{i}")
                self._carrier_body_id[i] = int(self._quad_body_ids[i])
            else:
                self._quad_body_ids[i] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"quad_{i}")
            jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"q{i}_x")
            jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"q{i}_y")
            jyaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"q{i}_yaw")

            ax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"q{i}_x_vel")
            ay = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"q{i}_y_vel")
            ayaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"q{i}_yaw_vel")

            self._qpos_addr[i, 0] = self.model.jnt_qposadr[jx]
            self._qpos_addr[i, 1] = self.model.jnt_qposadr[jy]
            self._qpos_addr[i, 2] = self.model.jnt_qposadr[jyaw]

            self._qvel_addr[i, 0] = self.model.jnt_dofadr[jx]
            self._qvel_addr[i, 1] = self.model.jnt_dofadr[jy]
            self._qvel_addr[i, 2] = self.model.jnt_dofadr[jyaw]

            self._base_ctrl_addr[i, 0] = ax
            self._base_ctrl_addr[i, 1] = ay
            self._base_ctrl_addr[i, 2] = ayaw

            if self.use_official_model:
                carrier_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"q{i}_carrier_geom")
                self._agent_geom_to_idx[int(carrier_gid)] = i
                self._agent_geom_ids.append(int(carrier_gid))
            else:
                trunk_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"q{i}_trunk")
                self._agent_geom_to_idx[int(trunk_gid)] = i
                self._agent_geom_ids.append(int(trunk_gid))

                for li, leg in enumerate(self.leg_names):
                    for ji, suf in enumerate(("ha", "hp", "kn")):
                        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"q{i}_{leg}_{suf}")
                        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"q{i}_{leg}_{suf}_pos")
                        self._leg_qpos_addr[i, li, ji] = self.model.jnt_qposadr[jid]
                        self._leg_qvel_addr[i, li, ji] = self.model.jnt_dofadr[jid]
                        self._leg_ctrl_addr[i, li, ji] = aid
                        self._leg_actuator_position_mode[i, li, ji] = True

                    for gname in (
                        f"q{i}_{leg}_hip_geom",
                        f"q{i}_{leg}_thigh_geom",
                        f"q{i}_{leg}_shank_geom",
                        f"q{i}_{leg}_foot_geom",
                    ):
                        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                        self._agent_geom_to_idx[int(gid)] = i
                        self._agent_geom_ids.append(int(gid))

                    foot_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"q{i}_{leg}_foot_geom")
                    self._foot_geom_to_idx[int(foot_gid)] = (i, li)

        if self.use_official_model:
            self._discover_official_model_handles()
            for i in range(num_agents):
                cid = int(self._carrier_body_id[i])
                if cid >= 0:
                    self._carrier_base_z[i] = float(self.model.body_pos[cid, 2])

        self._agent_geom_set = set(self._agent_geom_ids)
        self._obstacle_geom_set = set(int(x) for x in self._obstacle_geom_ids.tolist())
        self._default_floor_friction = self.model.geom_friction[self._floor_geom_id].copy()
        self._default_body_mass = self.model.body_mass.copy()

    @staticmethod
    def _classify_leg_from_name(name_l):
        toks = set(t for t in re.split(r"[^a-z0-9]+", name_l) if t)
        if ("fl" in toks) or ("lf" in toks) or (("front" in toks) and ("left" in toks)):
            return 0
        if ("fr" in toks) or ("rf" in toks) or (("front" in toks) and ("right" in toks)):
            return 1
        if ("rl" in toks) or ("lh" in toks) or (("rear" in toks) and ("left" in toks)) or (
            ("left" in toks) and ("hind" in toks)
        ):
            return 2
        if ("rr" in toks) or ("rh" in toks) or (("rear" in toks) and ("right" in toks)) or (
            ("right" in toks) and ("hind" in toks)
        ):
            return 3
        return None

    @staticmethod
    def _classify_dof_from_name(name_l):
        # Unitree-style naming
        if any(tok in name_l for tok in ("_hip_joint", "_hip")) and not any(
            tok in name_l for tok in ("hipx", "abd", "abduction", "roll")
        ):
            return 0  # hip abduction/adduction
        if any(tok in name_l for tok in ("_thigh_joint", "_thigh", "hfe", "upper", "pitch")):
            return 1  # hip pitch
        if any(tok in name_l for tok in ("_calf_joint", "_calf", "kfe", "knee", "shin", "shank", "lower")):
            return 2  # knee

        # Generic naming fallback
        if any(tok in name_l for tok in ("haa", "abd", "abduction", "roll", "hipx")):
            return 0  # hip abduction/adduction
        if any(tok in name_l for tok in ("kfe", "knee", "calf", "shin", "shank", "lower")):
            return 2  # knee
        if any(tok in name_l for tok in ("hfe", "hip", "thigh", "upper", "pitch")):
            return 1  # hip pitch
        return None

    def _discover_official_model_handles(self):
        # 1) map all robot geoms + foot geoms to agents by prefix
        for gid in range(self.model.ngeom):
            name = self.model.geom(gid).name or ""
            nl = name.lower()
            for i in range(num_agents):
                pref = f"r{i}_"
                if nl.startswith(pref):
                    self._agent_geom_to_idx[gid] = i
                    self._agent_geom_ids.append(gid)
                    leg_idx = self._classify_leg_from_name(nl)
                    if leg_idx is not None:
                        is_named_foot = any(tok in nl for tok in ("foot", "toe", "paw"))
                        gtype = int(self.model.geom_type[gid])
                        is_tip_geom = gtype in (
                            int(mujoco.mjtGeom.mjGEOM_SPHERE),
                            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                        )
                        if is_named_foot or is_tip_geom:
                            self._foot_geom_to_idx[gid] = (i, leg_idx)
                    break

        # 2) discover leg joints and actuators from names
        for i in range(num_agents):
            pref = f"r{i}_"
            joint_map = {}
            act_map = {}

            for jid in range(self.model.njnt):
                jname = self.model.joint(jid).name or ""
                nl = jname.lower()
                if not nl.startswith(pref):
                    continue
                if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    continue
                if int(self.model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                    continue
                li = self._classify_leg_from_name(nl)
                di = self._classify_dof_from_name(nl)
                if li is None or di is None:
                    continue
                joint_map[(li, di)] = jid

            for aid in range(self.model.nu):
                aname = self.model.actuator(aid).name or ""
                nl = aname.lower()
                if not nl.startswith(pref):
                    continue
                jid = int(self.model.actuator_trnid[aid, 0])
                if jid < 0:
                    continue
                jname = (self.model.joint(jid).name or "").lower()
                li = self._classify_leg_from_name(jname)
                di = self._classify_dof_from_name(jname)
                if li is None or di is None:
                    li = self._classify_leg_from_name(nl)
                    di = self._classify_dof_from_name(nl)
                if li is None or di is None:
                    continue
                act_map[(li, di)] = aid

            for li in range(4):
                for di in range(3):
                    jid = joint_map.get((li, di), None)
                    aid = act_map.get((li, di), None)
                    if jid is not None:
                        self._leg_qpos_addr[i, li, di] = int(self.model.jnt_qposadr[jid])
                        self._leg_qvel_addr[i, li, di] = int(self.model.jnt_dofadr[jid])
                    if aid is not None:
                        self._leg_ctrl_addr[i, li, di] = int(aid)
                        self._leg_actuator_position_mode[i, li, di] = (
                            int(self.model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                        )

            # Fallback when naming conventions are unknown: first 12 prefix hinge joints/actuators.
            if (self._leg_qpos_addr[i] < 0).all() or (self._leg_ctrl_addr[i] < 0).all():
                pref_joints = []
                for jid in range(self.model.njnt):
                    jname = self.model.joint(jid).name or ""
                    nl = jname.lower()
                    if nl.startswith(pref) and int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                        pref_joints.append(jid)
                pref_joints = pref_joints[:12]

                pref_acts = []
                for aid in range(self.model.nu):
                    aname = self.model.actuator(aid).name or ""
                    if aname.lower().startswith(pref):
                        pref_acts.append(aid)
                pref_acts = pref_acts[:12]

                for k, jid in enumerate(pref_joints):
                    li = k // 3
                    di = k % 3
                    self._leg_qpos_addr[i, li, di] = int(self.model.jnt_qposadr[jid])
                    self._leg_qvel_addr[i, li, di] = int(self.model.jnt_dofadr[jid])
                for k, aid in enumerate(pref_acts):
                    li = k // 3
                    di = k % 3
                    self._leg_ctrl_addr[i, li, di] = int(aid)
                    self._leg_actuator_position_mode[i, li, di] = (
                        int(self.model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                    )

    @staticmethod
    def _wrap_angle(x):
        return float((x + np.pi) % (2.0 * np.pi) - np.pi)

    def _randomize_map(self):
        if self.num_obstacles <= 0:
            self.obstacles = np.zeros((0, 2), dtype=np.float32)
            return
        if self.obstacle_layout == "corridor":
            self.obstacles = self._corridor_obstacles()
            return
        self.obstacles = self.rng.uniform(
            low=-self.world_limit * 0.6,
            high=self.world_limit * 0.6,
            size=(self.num_obstacles, 2),
        ).astype(np.float32)

    def _corridor_obstacles(self):
        obs = []
        if self.num_obstacles <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        gap_center = float(self.rng.uniform(-0.4, 0.9))
        y_positions = np.linspace(-2.0, 2.0, self.num_obstacles)
        for y in y_positions:
            if abs(y - gap_center) < self.corridor_gap_half_width:
                continue
            x = float(self.rng.uniform(self.corridor_x_min, self.corridor_x_max))
            obs.append([x, float(y)])
        while len(obs) < self.num_obstacles:
            side = -1.0 if len(obs) % 2 == 0 else 1.0
            obs.append(
                [
                    float(self.rng.uniform(self.corridor_x_min - 0.4, self.corridor_x_max + 0.4)),
                    float(gap_center + side * self.rng.uniform(self.corridor_gap_half_width + 0.4, 2.2)),
                ]
            )
        return np.asarray(obs[: self.num_obstacles], dtype=np.float32)

    def _sample_goal(self):
        if not self.random_goal:
            self.goal = np.array([3.5, 3.5], dtype=np.float32)
            return
        self.goal = self.rng.uniform(low=self.goal_min, high=self.goal_max).astype(np.float32)

    def _sample_goal_visibility(self):
        self.goal_visible_mask[:] = 0.0
        count = int(np.clip(self.goal_obs_agent_count, 1, num_agents))
        visible_idx = self.rng.choice(num_agents, size=count, replace=False)
        self.goal_visible_mask[visible_idx] = 1.0

    def _build_formation_offsets(self):
        if num_agents <= 1:
            return np.zeros((num_agents, 2), dtype=np.float32)
        radius = self.desired_spacing / max(2.0 * np.sin(np.pi / num_agents), 1e-6)
        angles = np.linspace(0.0, 2.0 * np.pi, num_agents, endpoint=False)
        return np.stack(
            [radius * np.array([np.cos(a), np.sin(a)], dtype=np.float32) for a in angles],
            axis=0,
        ).astype(np.float32)

    def _rotate_offsets_to_goal(self, centroid):
        direction = self.goal - centroid
        theta = float(np.arctan2(direction[1], direction[0]))
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        return self._formation_offsets @ rot.T

    def _agent_pos_is_valid(self, cand, existing):
        for p in existing:
            if np.linalg.norm(cand - p) < self.collision_radius * 1.8:
                return False
        for obs in self.obstacles:
            if np.linalg.norm(cand - obs) < (self.obstacle_radius + self.collision_radius + 0.2):
                return False
        if np.linalg.norm(cand - self.goal) < (self.goal_radius + 0.8):
            return False
        return True

    def _sample_agent_positions(self):
        center = self.rng.uniform(low=self.spawn_center_min, high=self.spawn_center_max).astype(np.float32)
        base_offsets = self._rotate_offsets_to_goal(center) * self.spawn_formation_scale
        pos = []
        for off in base_offsets:
            cand = center + off + self.rng.uniform(
                -self.spawn_formation_jitter, self.spawn_formation_jitter, size=(2,)
            ).astype(np.float32)
            cand = np.clip(cand, -self.world_limit + 0.2, self.world_limit - 0.2)
            if not self._agent_pos_is_valid(cand, pos):
                pos = []
                break
            pos.append(cand.astype(np.float32))
        if len(pos) == num_agents:
            self.positions = np.stack(pos).astype(np.float32)
            return

        pos = []
        tries = 0
        while len(pos) < num_agents and tries < 2600:
            tries += 1
            cand = center + self.rng.uniform(-self.spawn_jitter, self.spawn_jitter, size=(2,)).astype(np.float32)
            cand = np.clip(cand, -self.world_limit + 0.2, self.world_limit - 0.2)
            if self._agent_pos_is_valid(cand, pos):
                pos.append(cand)

        if len(pos) < num_agents:
            pos = []
            for _ in range(num_agents):
                found = False
                for _ in range(600):
                    cand = self.rng.uniform(
                        -self.world_limit + 0.2,
                        self.world_limit - 0.2,
                        size=(2,),
                    ).astype(np.float32)
                    if self._agent_pos_is_valid(cand, pos):
                        pos.append(cand)
                        found = True
                        break
                if not found:
                    pos.append(np.array([0.0, 0.0], dtype=np.float32))

        self.positions = np.stack(pos).astype(np.float32)

    def _set_goal_to_model(self):
        self.model.body_pos[self._goal_body_id, 0] = float(self.goal[0])
        self.model.body_pos[self._goal_body_id, 1] = float(self.goal[1])
        self.model.body_pos[self._goal_body_id, 2] = 0.12

    def _set_obstacles_to_model(self):
        if self.num_obstacles <= 0:
            return
        for k, bid in enumerate(self._obstacle_body_ids):
            self.model.body_pos[bid, 0] = float(self.obstacles[k, 0])
            self.model.body_pos[bid, 1] = float(self.obstacles[k, 1])
            self.model.body_pos[bid, 2] = float(self.obstacle_half_height)

    def _apply_domain_randomization(self):
        # Reset to nominal values first for deterministic behavior when disabled.
        self.model.geom_friction[self._floor_geom_id] = self._default_floor_friction.copy()
        self.model.body_mass[:] = self._default_body_mass.copy()
        if not self.enable_domain_rand:
            return

        fric_scale = float(self.rng.uniform(self.floor_friction_scale_min, self.floor_friction_scale_max))
        self.model.geom_friction[self._floor_geom_id] = self._default_floor_friction * fric_scale

        # Scale trunk body masses per robot to emulate payload/battery variation.
        for bid in self._quad_body_ids:
            m0 = float(self._default_body_mass[int(bid)])
            scale = float(self.rng.uniform(self.body_mass_scale_min, self.body_mass_scale_max))
            self.model.body_mass[int(bid)] = m0 * scale

    @staticmethod
    def _point_to_segment_dist(p, a, b):
        ap = p - a
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            return float(np.linalg.norm(ap))
        t = float(np.clip(np.dot(ap, ab) / denom, 0.0, 1.0))
        proj = a + t * ab
        return float(np.linalg.norm(p - proj))

    def _link_blocked_by_obstacle(self, p_i, p_j):
        if not self.comm_obstacle_blocking or self.num_obstacles <= 0:
            return False
        margin = 0.10
        for k in range(self.num_obstacles):
            d = self._point_to_segment_dist(self.obstacles[k], p_i, p_j)
            if d <= (self.obstacle_radius + margin):
                return True
        return False

    def _link_prob_distance_model(self, dist):
        if dist <= comm_radius:
            return 1.0
        return float(np.exp(-comm_decay_alpha * max(0.0, dist - comm_radius)))

    def _link_prob_fading_model(self, p_i, p_j, dist):
        # Log-distance + shadowing + small-scale fading model.
        d = max(float(dist), 0.05)
        pathloss_db = 10.0 * self.comm_pathloss_exp * np.log10(d / 0.1)
        shadow_db = float(self.rng.normal(0.0, self.comm_shadow_sigma_db))
        fading_db = float(self.rng.normal(0.0, self.comm_fading_sigma_db))
        blocked = self._link_blocked_by_obstacle(p_i, p_j)
        block_penalty = self.comm_block_penalty_db if blocked else 0.0

        rx_dbm = self.comm_tx_power_dbm - pathloss_db - block_penalty + shadow_db + fading_db
        snr_db = rx_dbm - self.comm_noise_dbm

        # SNR -> success probability (logistic).
        scale = max(self.comm_snr_scale_db, 1e-6)
        p_snr = 1.0 / (1.0 + np.exp(-(snr_db - self.comm_snr_mid_db) / scale))

        # Preserve distance-prior monotonicity for stability.
        p_dist = self._link_prob_distance_model(dist)
        p = float(np.clip(0.15 * p_dist + 0.85 * p_snr, 0.0, 1.0))
        return p

    def _default_leg_pose(self, speed=0.0):
        amp_scale = float(np.clip(speed / max(self.max_speed, 1e-6), 0.0, 1.0))
        hip_pitch = self.hip_pitch_base - 0.06 * amp_scale
        knee = self.knee_base + 0.10 * amp_scale
        out = np.zeros((4, 3), dtype=np.float32)
        for li, leg in enumerate(self.leg_names):
            side = 1.0 if leg in ("fl", "rl") else -1.0
            out[li, 0] = side * self.hip_abd_out
            out[li, 1] = hip_pitch
            out[li, 2] = knee
        return out

    def _set_state_to_mujoco(self):
        mujoco.mj_resetData(self.model, self.data)

        for i in range(num_agents):
            self.yaws[i] = float(self.rng.uniform(-0.4, 0.4))

            # Base states
            for j in range(3):
                self.data.qpos[int(self._qpos_addr[i, j])] = float(
                    self.positions[i, j] if j < 2 else self.yaws[i]
                )
                self.data.qvel[int(self._qvel_addr[i, j])] = 0.0

            # Leg states
            q_leg = self._default_leg_pose(speed=0.0)
            if self.use_official_model and self._official_home_leg_pose_ready:
                q_leg = self._official_home_leg_pose
            for li in range(4):
                for ji in range(3):
                    qpa = int(self._leg_qpos_addr[i, li, ji])
                    qva = int(self._leg_qvel_addr[i, li, ji])
                    if qpa >= 0:
                        self.data.qpos[qpa] = float(q_leg[li, ji])
                    if qva >= 0:
                        self.data.qvel[qva] = 0.0

            # Controls
            for k in range(3):
                self.data.ctrl[int(self._base_ctrl_addr[i, k])] = 0.0
            for li in range(4):
                for ji in range(3):
                    ca = int(self._leg_ctrl_addr[i, li, ji])
                    if ca >= 0:
                        if self._leg_actuator_position_mode[i, li, ji]:
                            self.data.ctrl[ca] = float(q_leg[li, ji])
                        else:
                            self.data.ctrl[ca] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self._sync_state_from_mujoco()

    def _sync_state_from_mujoco(self):
        for i in range(num_agents):
            self.positions[i, 0] = float(self.data.qpos[int(self._qpos_addr[i, 0])])
            self.positions[i, 1] = float(self.data.qpos[int(self._qpos_addr[i, 1])])
            self.yaws[i] = float(self.data.qpos[int(self._qpos_addr[i, 2])])
            self.velocities[i, 0] = float(self.data.qvel[int(self._qvel_addr[i, 0])])
            self.velocities[i, 1] = float(self.data.qvel[int(self._qvel_addr[i, 1])])

            for li in range(4):
                for ji in range(3):
                    qpa = int(self._leg_qpos_addr[i, li, ji])
                    qva = int(self._leg_qvel_addr[i, li, ji])
                    self.joint_pos[i, li, ji] = float(self.data.qpos[qpa]) if qpa >= 0 else 0.0
                    self.joint_vel[i, li, ji] = float(self.data.qvel[qva]) if qva >= 0 else 0.0

        self.foot_contacts.fill(0.0)
        for cidx in range(int(self.data.ncon)):
            con = self.data.contact[cidx]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            if g1 in self._foot_geom_to_idx:
                ai, li = self._foot_geom_to_idx[g1]
                if g2 == self._floor_geom_id or g2 in self._obstacle_geom_set:
                    self.foot_contacts[ai, li] = 1.0
            if g2 in self._foot_geom_to_idx:
                ai, li = self._foot_geom_to_idx[g2]
                if g1 == self._floor_geom_id or g1 in self._obstacle_geom_set:
                    self.foot_contacts[ai, li] = 1.0

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.success_hold_count = 0
        self.metrics_comm_matrix = None
        self.gait_phase[:] = 0.0
        self.prev_cmd_xy[:] = 0.0
        self.cmd_buffer = [
            [np.zeros((2,), dtype=np.float32) for _ in range(max(1, self.action_delay_steps + 1))]
            for _ in range(num_agents)
        ]

        self._sample_goal()
        self._randomize_map()
        self._sample_agent_positions()
        self._sample_goal_visibility()

        self.velocities = np.zeros_like(self.positions, dtype=np.float32)
        self.yaws = np.zeros((num_agents,), dtype=np.float32)

        self._apply_domain_randomization()
        mujoco.mj_setConst(self.model, self.data)
        self._set_goal_to_model()
        self._set_obstacles_to_model()
        self._set_state_to_mujoco()

        self.prev_goal_dist = float(np.linalg.norm(self.positions.mean(axis=0) - self.goal))
        self.metrics_comm_matrix = self.get_comm_matrix(stochastic=stochastic_topology)
        return self._get_obs_dict()

    def _nearest_obstacle_rel(self, p):
        if self.num_obstacles <= 0:
            return np.zeros((2,), dtype=np.float32)
        rel = self.obstacles - p[None, :]
        d = np.linalg.norm(rel, axis=1)
        idx = int(np.argmin(d))
        return rel[idx]

    def _neighbor_rel(self, idx):
        p = self.positions[idx]
        v = self.velocities[idx]
        rels = []
        for j in range(num_agents):
            if j == idx:
                continue
            rel_p = self.positions[j] - p
            rel_v = self.velocities[j] - v
            rels.append((np.linalg.norm(rel_p), rel_p, rel_v))
        rels.sort(key=lambda x: x[0])
        out = []
        for i in range(self.k_nei):
            if i < len(rels):
                out.extend(rels[i][1].tolist())
                out.extend(rels[i][2].tolist())
            else:
                out.extend([0.0, 0.0, 0.0, 0.0])
        return np.array(out, dtype=np.float32)

    def _ray_circle_hit_distance(self, ray_origin, ray_dir, center, radius):
        f = ray_origin - center
        b = 2.0 * float(np.dot(f, ray_dir))
        c = float(np.dot(f, f) - radius * radius)
        disc = b * b - 4.0 * c
        if disc < 0.0:
            return None
        root = np.sqrt(disc)
        t1 = (-b - root) / 2.0
        t2 = (-b + root) / 2.0
        ts = [t for t in (t1, t2) if t > 1e-6]
        if not ts:
            return None
        return min(ts)

    def _ray_box_hit_distance(self, ray_origin, ray_dir):
        t_candidates = []
        for axis in (0, 1):
            d = float(ray_dir[axis])
            if abs(d) < 1e-8:
                continue
            low_t = (-self.world_limit - float(ray_origin[axis])) / d
            high_t = (self.world_limit - float(ray_origin[axis])) / d
            for t in (low_t, high_t):
                if t <= 1e-6:
                    continue
                hit = ray_origin + t * ray_dir
                if (
                    hit[0] >= -self.world_limit - 1e-6
                    and hit[0] <= self.world_limit + 1e-6
                    and hit[1] >= -self.world_limit - 1e-6
                    and hit[1] <= self.world_limit + 1e-6
                ):
                    t_candidates.append(float(t))
        if not t_candidates:
            return self.lidar_max_range
        return min(t_candidates)

    def _lidar_scan(self, idx):
        p = self.positions[idx]
        vals = np.full((self.lidar_rays,), self.lidar_max_range, dtype=np.float32)
        half_fov = np.deg2rad(self.lidar_fov_deg) * 0.5
        angles = np.linspace(-half_fov, half_fov, self.lidar_rays, endpoint=False)

        for r, theta in enumerate(angles):
            ray_dir = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
            min_dist = self._ray_box_hit_distance(p, ray_dir)

            for k in range(self.num_obstacles):
                d = self._ray_circle_hit_distance(
                    p, ray_dir, self.obstacles[k], self.obstacle_radius
                )
                if d is not None:
                    min_dist = min(min_dist, d)

            for j in range(num_agents):
                if j == idx:
                    continue
                d = self._ray_circle_hit_distance(
                    p, ray_dir, self.positions[j], self.collision_radius
                )
                if d is not None:
                    min_dist = min(min_dist, d)

            vals[r] = float(np.clip(min_dist, 0.0, self.lidar_max_range))

        # Sensor corruption: additive range noise + random dropout.
        if self.lidar_noise_std > 0:
            vals = vals + self.rng.normal(0.0, self.lidar_noise_std * self.lidar_max_range, size=vals.shape).astype(
                np.float32
            )
        vals = np.clip(vals, 0.0, self.lidar_max_range)
        if self.lidar_dropout_prob > 0:
            drop_mask = self.rng.uniform(size=vals.shape) < self.lidar_dropout_prob
            vals[drop_mask] = self.lidar_max_range

        return (vals / max(self.lidar_max_range, 1e-6)).astype(np.float32)

    def _grid_patch(self, idx):
        p = self.positions[idx]
        patch = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        half = self.grid_half
        cell = self.grid_cell
        cell_radius = np.sqrt(2.0) * 0.5 * cell

        for gx in range(self.grid_size):
            for gy in range(self.grid_size):
                lx = (gx - half) * cell
                ly = (gy - half) * cell
                world_p = p + np.array([lx, ly], dtype=np.float32)

                occ = 0.0
                for k in range(self.num_obstacles):
                    if np.linalg.norm(world_p - self.obstacles[k]) <= (self.obstacle_radius + cell_radius):
                        occ = 1.0
                        break
                if occ < 1.0:
                    for j in range(num_agents):
                        if j == idx:
                            continue
                        if np.linalg.norm(world_p - self.positions[j]) <= (self.collision_radius + cell_radius):
                            occ = 0.7
                            break
                patch[gx, gy] = occ
        return patch.reshape(-1).astype(np.float32)

    def _obs_for(self, idx):
        p = self.positions[idx]
        v = self.velocities[idx]
        if self.goal_visible_mask[idx] > 0.5:
            goal_rel = self.goal - p
        else:
            goal_rel = np.zeros((2,), dtype=np.float32)

        p_obs = p.astype(np.float32).copy()
        v_obs = v.astype(np.float32).copy()
        goal_obs = goal_rel.astype(np.float32).copy()

        if self.obs_pos_noise_std > 0:
            p_obs += self.rng.normal(0.0, self.obs_pos_noise_std, size=p_obs.shape).astype(np.float32)
        if self.obs_vel_noise_std > 0:
            v_obs += self.rng.normal(0.0, self.obs_vel_noise_std, size=v_obs.shape).astype(np.float32)
        if self.obs_goal_noise_std > 0 and self.goal_visible_mask[idx] > 0.5:
            goal_obs += self.rng.normal(0.0, self.obs_goal_noise_std, size=goal_obs.shape).astype(np.float32)

        feat = [
            p_obs,
            v_obs,
            goal_obs,
        ]

        if self.include_nearest_obstacle:
            feat.append(self._nearest_obstacle_rel(p))
        if self.sensor_mode == "lidar_grid":
            feat.append(self._lidar_scan(idx))
            feat.append(self._grid_patch(idx))
        if self.obs_include_neighbor:
            feat.append(self._neighbor_rel(idx))

        return np.concatenate(feat, axis=0).astype(np.float32)

    def _get_obs_dict(self):
        return {a: self._obs_for(i) for i, a in enumerate(self.agents)}

    def get_state(self):
        """
        Centralized state for a paper-aligned high-level CTDE critic.

        The critic observes the team high-level motion state and task geometry,
        while low-level gait stabilization remains internal to the simulator.
        """
        pieces = [
            self.positions.reshape(-1).astype(np.float32),
            self.velocities.reshape(-1).astype(np.float32),
            self.goal.reshape(-1).astype(np.float32),
            self.obstacles.reshape(-1).astype(np.float32),
        ]
        return np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    def _collision_counts(self):
        agent_pairs = set()
        agent_obstacle_pairs = set()

        for cidx in range(int(self.data.ncon)):
            con = self.data.contact[cidx]
            g1 = int(con.geom1)
            g2 = int(con.geom2)

            a1 = self._agent_geom_to_idx.get(g1, None)
            a2 = self._agent_geom_to_idx.get(g2, None)
            o1 = g1 in self._obstacle_geom_set
            o2 = g2 in self._obstacle_geom_set

            if a1 is not None and a2 is not None and a1 != a2:
                i, j = (a1, a2) if a1 < a2 else (a2, a1)
                agent_pairs.add((i, j))
            elif a1 is not None and o2:
                agent_obstacle_pairs.add((a1, g2))
            elif a2 is not None and o1:
                agent_obstacle_pairs.add((a2, g1))

        return len(agent_pairs), len(agent_obstacle_pairs)

    def _formation_error(self):
        centroid = self.positions.mean(axis=0)
        desired_offsets = self._rotate_offsets_to_goal(centroid)
        actual_offsets = self.positions - centroid[None, :]
        desired_order = np.argsort(np.arctan2(desired_offsets[:, 1], desired_offsets[:, 0]))
        actual_order = np.argsort(np.arctan2(actual_offsets[:, 1], actual_offsets[:, 0]))

        ref_err = float(
            np.mean(
                np.sum(
                    (actual_offsets[actual_order] - desired_offsets[desired_order]) ** 2,
                    axis=1,
                )
            )
        )

        errs = []
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                dij = np.linalg.norm(self.positions[i] - self.positions[j])
                errs.append((dij - self.desired_spacing) ** 2)
        spacing_err = float(np.mean(errs)) if errs else 0.0

        mix = float(np.clip(self.form_ref_mix, 0.0, 1.0))
        return (1.0 - mix) * spacing_err + mix * ref_err

    def _connectivity_stats(self):
        if num_agents <= 1:
            return 1.0, 0, np.zeros((num_agents, num_agents), dtype=np.float32)
        if self.metrics_comm_matrix is None:
            comm = self.get_comm_matrix(stochastic=stochastic_topology)
        else:
            comm = np.asarray(self.metrics_comm_matrix, dtype=np.float32)
        indeg = comm.sum(axis=0)
        zero_receivers = int((indeg <= 1e-8).sum())
        connectivity_ratio = float(1.0 - zero_receivers / num_agents)
        return connectivity_ratio, zero_receivers, comm

    def set_metrics_comm_matrix(self, comm):
        if comm is None:
            self.metrics_comm_matrix = None
        else:
            self.metrics_comm_matrix = np.asarray(comm, dtype=np.float32).copy()

    def get_metrics_comm_matrix(self):
        if self.metrics_comm_matrix is None:
            self.metrics_comm_matrix = self.get_comm_matrix(stochastic=stochastic_topology)
        return np.asarray(self.metrics_comm_matrix, dtype=np.float32).copy()

    def _compute_leg_targets(self, speed, phase):
        speed_ratio = float(np.clip(speed / max(self.max_speed, 1e-6), 0.0, 1.0))
        if self.use_official_model and self._official_home_leg_pose_ready:
            base_pose = self._official_home_leg_pose
            amp_h = self.hip_pitch_amp * speed_ratio * self.official_gait_amp_scale
            amp_k = self.knee_amp * speed_ratio * self.official_gait_amp_scale
            targets = base_pose.copy()
        else:
            base_pose = self._default_leg_pose(speed=speed)
            amp_h = self.hip_pitch_amp * speed_ratio
            amp_k = self.knee_amp * speed_ratio
            targets = base_pose.copy()

        if speed_ratio < 1e-3:
            return targets

        for li, leg in enumerate(self.leg_names):
            ph = phase + float(self._trot_phase_offsets[li])
            s = np.sin(ph)
            swing = max(0.0, s)

            targets[li, 0] = float(base_pose[li, 0])
            targets[li, 1] = float(base_pose[li, 1] + amp_h * s)
            targets[li, 2] = float(base_pose[li, 2] + amp_k * (0.35 + swing))

        return targets

    def _apply_low_level_control(self, actions):
        for i, a_name in enumerate(self.agents):
            ai = int(actions.get(a_name, 0))
            ai = int(np.clip(ai, 0, len(self._action_cmds) - 1))

            v_raw = self._action_cmds[ai] * self.max_speed
            v_smooth = self.command_smooth_alpha * v_raw + (1.0 - self.command_smooth_alpha) * self.prev_cmd_xy[i]
            self.prev_cmd_xy[i] = v_smooth.astype(np.float32)

            if self.action_delay_steps > 0:
                self.cmd_buffer[i].append(v_smooth.astype(np.float32))
                v_cmd = self.cmd_buffer[i].pop(0)
            else:
                v_cmd = v_smooth

            speed = float(np.linalg.norm(v_cmd))

            self.data.ctrl[int(self._base_ctrl_addr[i, 0])] = float(v_cmd[0])
            self.data.ctrl[int(self._base_ctrl_addr[i, 1])] = float(v_cmd[1])

            yaw_rate_cmd = 0.0
            if speed > 1e-5:
                desired_yaw = float(np.arctan2(v_cmd[1], v_cmd[0]))
                yaw_err = self._wrap_angle(desired_yaw - float(self.yaws[i]))
                yaw_rate_cmd = float(np.clip(self.yaw_kp * yaw_err, -self.max_yaw_rate, self.max_yaw_rate))
            self.data.ctrl[int(self._base_ctrl_addr[i, 2])] = yaw_rate_cmd

            if self.use_official_model and (not self.official_leg_control):
                leg_targets = (
                    self._official_home_leg_pose if self._official_home_leg_pose_ready else self._default_leg_pose(speed=0.0)
                )
            else:
                phase_inc = 2.0 * np.pi * self.gait_freq * self.dt * self.frame_skip * (
                    0.35 + 0.65 * speed / max(self.max_speed, 1e-6)
                )
                self.gait_phase[i] = float((self.gait_phase[i] + phase_inc) % (2.0 * np.pi))
                leg_targets = self._compute_leg_targets(speed, self.gait_phase[i])

            for li in range(4):
                for ji in range(3):
                    ca = int(self._leg_ctrl_addr[i, li, ji])
                    if ca < 0:
                        continue
                    q_des = float(leg_targets[li, ji])
                    if self._leg_actuator_position_mode[i, li, ji]:
                        ctrl = q_des
                    else:
                        qpa = int(self._leg_qpos_addr[i, li, ji])
                        qva = int(self._leg_qvel_addr[i, li, ji])
                        q_now = float(self.data.qpos[qpa]) if qpa >= 0 else 0.0
                        qd_now = float(self.data.qvel[qva]) if qva >= 0 else 0.0
                        kp = float(self.joint_kp)
                        kd = float(0.65 * np.sqrt(max(kp, 1e-6)))
                        ctrl = kp * (q_des - q_now) - kd * qd_now

                    if int(self.model.actuator_ctrllimited[ca]) > 0:
                        lo = float(self.model.actuator_ctrlrange[ca, 0])
                        hi = float(self.model.actuator_ctrlrange[ca, 1])
                        ctrl = float(np.clip(ctrl, lo, hi))
                    self.data.ctrl[ca] = float(ctrl)

    def step(self, actions):
        self.step_count += 1

        self._apply_low_level_control(actions)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._sync_state_from_mujoco()
        self.metrics_comm_matrix = self.get_comm_matrix(stochastic=stochastic_topology)

        centroid = self.positions.mean(axis=0)
        goal_dist = float(np.linalg.norm(centroid - self.goal))
        progress = float(self.prev_goal_dist - goal_dist) if self.prev_goal_dist is not None else 0.0
        self.prev_goal_dist = goal_dist

        form_err = self._formation_error()
        col_agent, col_obs = self._collision_counts()
        total_col = col_agent + col_obs
        connectivity_ratio, zero_receivers, _ = self._connectivity_stats()

        reward_progress = self.w_progress * progress
        reward_goal = -self.w_goal * goal_dist
        reward_form = -self.w_form * form_err
        reward_collision = -self.w_collision * float(total_col)
        reward_time = -self.w_time
        reward_connectivity = self.w_connectivity * connectivity_ratio
        goal_reward_radius = max(self.goal_reward_radius, self.goal_radius + 1e-6)
        goal_proximity = float(np.clip(1.0 - goal_dist / goal_reward_radius, 0.0, 1.0))
        goal_inside = float(np.clip(1.0 - goal_dist / max(self.goal_radius, 1e-6), 0.0, 1.0))
        form_margin = float(np.clip(1.0 - form_err / max(self.success_form_thresh, 1e-6), 0.0, 1.0))
        form_gap = float(max(form_err - self.success_form_thresh, 0.0))
        reward_goal_arrive = self.w_goal_arrive * goal_proximity
        reward_goal_form = self.w_goal_form * goal_inside * form_margin
        reward_goal_form_penalty = -self.w_goal_form_penalty * goal_inside * form_gap

        base_reward = (
            reward_progress
            + reward_goal
            + reward_form
            + reward_collision
            + reward_time
            + reward_connectivity
            + reward_goal_arrive
            + reward_goal_form
            + reward_goal_form_penalty
        )

        success_now = bool(
            (goal_dist < self.goal_radius)
            and (total_col == 0)
            and (form_err < self.success_form_thresh)
        )
        self.success_hold_count = self.success_hold_count + 1 if success_now else 0
        success = bool(self.success_hold_count >= self.success_hold_steps)
        if success:
            base_reward += self.success_bonus

        done = success or (self.step_count >= max_cycles)
        rewards = {a: float(base_reward) for a in self.agents}
        dones = {a: bool(done) for a in self.agents}
        comm_prob_mean = float(self.last_comm_prob.sum() / max(num_agents * (num_agents - 1), 1))
        floor_fric = float(self.model.geom_friction[self._floor_geom_id, 0])
        infos = {
            a: {
                "success": success,
                "goal_dist": goal_dist,
                "centroid_goal_dist": goal_dist,
                "formation_error": form_err,
                "collision_count": total_col,
                "connectivity_ratio": connectivity_ratio,
                "zero_receivers": zero_receivers,
                "goal_visible": bool(self.goal_visible_mask[i] > 0.5),
                "success_hold_count": self.success_hold_count,
                "reward_progress": reward_progress,
                "reward_goal": reward_goal,
                "reward_formation": reward_form,
                "reward_collision": reward_collision,
                "reward_time": reward_time,
                "reward_connectivity": reward_connectivity,
                "reward_goal_arrive": reward_goal_arrive,
                "reward_goal_form": reward_goal_form,
                "reward_goal_form_penalty": reward_goal_form_penalty,
                "comm_prob_mean": comm_prob_mean,
                "floor_friction": floor_fric,
            }
            for i, a in enumerate(self.agents)
        }

        return self._get_obs_dict(), rewards, dones, infos

    def get_comm_matrix(self, stochastic: bool = True):
        pos = self.positions
        n = len(pos)
        c = np.zeros((n, n), dtype=np.float32)
        pmat = np.zeros((n, n), dtype=np.float32)
        dist_mat = np.full((n, n), np.inf, dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dist = np.linalg.norm(pos[i] - pos[j])
                dist_mat[i, j] = float(dist)
                if self.comm_model == "fading":
                    prob = self._link_prob_fading_model(pos[i], pos[j], dist)
                else:
                    prob = self._link_prob_distance_model(dist)
                pmat[i, j] = float(prob)
        candidate_mask = np.ones((n, n), dtype=np.float32)
        np.fill_diagonal(candidate_mask, 0.0)
        if self.comm_max_neighbors > 0 and self.comm_max_neighbors < max(0, n - 1):
            candidate_mask.fill(0.0)
            for i in range(n):
                neigh_idx = np.argsort(dist_mat[i])[: self.comm_max_neighbors]
                for j in neigh_idx:
                    if i != j and np.isfinite(dist_mat[i, j]):
                        candidate_mask[i, j] = 1.0

        for i in range(n):
            for j in range(n):
                if i == j or candidate_mask[i, j] <= 0.0:
                    continue
                prob = float(pmat[i, j])
                dist = float(dist_mat[i, j])
                if stochastic_topology and stochastic:
                    c[i, j] = 1.0 if self.rng.uniform() < prob else 0.0
                else:
                    if self.comm_model == "distance":
                        c[i, j] = 1.0 if dist <= comm_radius else 0.0
                    else:
                        c[i, j] = 1.0 if prob >= 0.5 else 0.0
        pmat *= candidate_mask
        self.last_comm_prob = pmat
        return c

