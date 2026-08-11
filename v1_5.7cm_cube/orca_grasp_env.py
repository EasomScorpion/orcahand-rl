from typing import Any

import numpy as np
from gymnasium import spaces
from orca_sim.envs import BaseOrcaHandEnv


class OrcaHandRightGrasp(BaseOrcaHandEnv):
    """Grasp a cube below the hand — top-down claw-style grasp.

    The hand starts above the cube with palm facing down and fingers extended
    upward. The task is to curl the fingers around the cube and lift it.

    Observation (47-dim):
        - qpos[:]  — all joint positions (hand + cube freejoint, 24-dim)
        - qvel[:]  — all joint velocities (23-dim)

    Action (17-dim):
        - Absolute joint position targets (or delta if delta_actions=True)
    """

    MAX_DELTA = 0.05

    # Flexion joint indices: MCP, PIP, DIP — joints that should contract for grasping.
    # Excludes wrist (0) and abduction joints (2, 5, 8, 11, 14).
    FLEXION_JOINTS = [1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16]

    def __init__(
        self,
        render_mode: str | None = None,
        version: str | None = "v1",
        *,
        scene_path: str | None = None,
        max_episode_steps: int = 200,
        drop_height: float = 0.0,
        lift_threshold: float = 0.02,
        delta_actions: bool = False,
        tower_quat: tuple[float, float, float, float] | None = None,
        tower_pos: tuple[float, float, float] | None = None,
    ) -> None:
        self.max_episode_steps = max_episode_steps
        self.drop_height = drop_height
        self.lift_threshold = lift_threshold
        self.delta_actions = delta_actions
        self._elapsed_steps = 0

        from pathlib import Path

        if scene_path is not None:
            self.scene_path = Path(scene_path).resolve()
            self.version = self.scene_path.parent.name
        else:
            from orca_sim.versions import resolve_scene_path

            self.scene_path = resolve_scene_path(
                "scene_right_cube_orientation.xml", version=version
            )
            self.version = version or "v1"

        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        tower_id = self.model.body("right_tower").id

        # Optionally reorient the tower (root body) after loading.
        if tower_quat is not None:
            self.model.body_quat[tower_id] = np.array(tower_quat, dtype=np.float64)

        # Optionally reposition the tower (e.g. raise hand higher above cube).
        if tower_pos is not None:
            self.model.body_pos[tower_id] = np.array(tower_pos, dtype=np.float64)

        if tower_quat is not None or tower_pos is not None:
            mujoco.mj_forward(self.model, self.data)
            self.model.qpos0[:] = self.data.qpos.copy()

        self.frame_skip = 5
        self.render_mode = render_mode
        self._default_camera = "closeup"
        self._renderer = None
        self._viewer = None

        ctrl_range = self.model.actuator_ctrlrange.copy()
        self.action_low = ctrl_range[:, 0].astype("float32")
        self.action_high = ctrl_range[:, 1].astype("float32")

        # Boost position-actuator kp for stronger grasping.
        # Default kp=2.0 is too weak to lift the cube.
        for i in range(self.model.nu):
            self.model.actuator_gainprm[i, 0] = 10.0
            self.model.actuator_forcerange[i] = [-2.0, 2.0]

        # Cube references.
        self._cube_joint_id = self.model.joint("cube_freejoint").id
        self._cube_qpos_adr = int(self.model.jnt_qposadr[self._cube_joint_id])
        self._cube_body_id = self.model.body("task_cube").id
        self._cube_half_size = 0.0285  # matches geom size in scene XML

        # Fingertip body references for distance-based reward.
        self._fingertip_body_ids = [
            self.model.body("right_thumb_dp").id,
            self.model.body("right_index_ip").id,
            self.model.body("right_middle_ip").id,
            self.model.body("right_ring_ip").id,
            self.model.body("right_pinky_ip").id,
        ]

        # Action space: absolute joint positions or delta.
        if self.delta_actions:
            self.action_space = spaces.Box(
                low=-self.MAX_DELTA,
                high=self.MAX_DELTA,
                shape=(self.model.nu,),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=self.action_low,
                high=self.action_high,
                shape=(self.model.nu,),
                dtype=np.float32,
            )

        # Override observation space with actual obs shape.
        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float64
        )

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        return np.concatenate([self.data.qpos.copy(), self.data.qvel.copy()])

    # ------------------------------------------------------------------
    # Cube helpers
    # ------------------------------------------------------------------
    def _cube_pos(self) -> np.ndarray:
        return self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3].copy()

    def _cube_z(self) -> float:
        return float(self.data.qpos[self._cube_qpos_adr + 2])

    def _initial_cube_z(self) -> float:
        return float(self.model.qpos0[self._cube_qpos_adr + 2])

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    def _count_cube_contacts(self) -> int:
        """Count contact pairs where the cube body is involved."""
        count = 0
        for contact in self.data.contact[: self.data.ncon]:
            geom1_body = self.model.geom_bodyid[contact.geom1]
            geom2_body = self.model.geom_bodyid[contact.geom2]
            if geom1_body == self._cube_body_id or geom2_body == self._cube_body_id:
                count += 1
        return count

    def _fingertip_distances(self) -> np.ndarray:
        """Distance from each fingertip to the cube surface (5-element array)."""
        cube_pos = self._cube_pos()
        h = self._cube_half_size
        dists = np.zeros(5, dtype=np.float64)
        for i, body_id in enumerate(self._fingertip_body_ids):
            tip = self.data.xpos[body_id]
            dx = max(abs(tip[0] - cube_pos[0]) - h, 0.0)
            dy = max(abs(tip[1] - cube_pos[1]) - h, 0.0)
            dz = max(abs(tip[2] - cube_pos[2]) - h, 0.0)
            dists[i] = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        return dists

    def _get_reward(self) -> float:
        contacts = self._count_cube_contacts()
        cube_z = self._cube_z()
        init_z = self._initial_cube_z()
        lift = cube_z - init_z

        contact_reward = 0.05 * contacts
        if lift > 0:
            lift_reward = 5.0 * min(lift / self.lift_threshold, 1.0)
        else:
            lift_reward = 2.0 * lift / self.lift_threshold  # negative
        grasp_bonus = 3.0 if lift > self.lift_threshold else 0.0
        drop_penalty = -2.0 if cube_z < self.drop_height else 0.0

        # Flexion reward: moderate baseline, bigger bonus when in contact.
        flexion_score = 0.0
        for j in self.FLEXION_JOINTS:
            q = float(self.data.qpos[j])
            q_min = float(self.action_low[j])
            q_max = float(self.action_high[j])
            if q_max - q_min > 1e-8:
                flexion_score += (q_max - q) / (q_max - q_min)
        flexion_score /= len(self.FLEXION_JOINTS)
        has_contact = min(contacts, 1)
        flexion_reward = 0.15 * flexion_score + 0.35 * flexion_score * has_contact

        # Fingertip distance reward: linear gradient at range + exponential bonus when close.
        fingertip_dists = self._fingertip_distances()
        avg_dist = float(np.mean(fingertip_dists))
        distance_reward = -2.0 * avg_dist + 3.0 * np.exp(-avg_dist * 25.0)

        return float(
            contact_reward
            + lift_reward
            + grasp_bonus
            + drop_penalty
            + flexion_reward
            + distance_reward
        )

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------
    def _get_terminated(self) -> bool:
        return self._cube_z() < self.drop_height

    def _get_truncated(self) -> bool:
        return self._elapsed_steps >= self.max_episode_steps

    def _get_info(self) -> dict[str, Any]:
        return {
            "cube_pos": self._cube_pos(),
            "cube_z": self._cube_z(),
            "contacts": self._count_cube_contacts(),
            "elapsed_steps": self._elapsed_steps,
            "is_success": self._cube_z() - self._initial_cube_z() > self.lift_threshold,
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        from gymnasium import Env

        Env.reset(self, seed=seed)
        import mujoco

        mujoco.mj_resetData(self.model, self.data)
        self._elapsed_steps = 0

        # Optionally set initial state from options.
        if options and "qpos" in options:
            qpos = np.asarray(options["qpos"], dtype=np.float64)
            if qpos.shape == self.data.qpos.shape:
                self.data.qpos[:] = qpos
        if options and "qvel" in options:
            qvel = np.asarray(options["qvel"], dtype=np.float64)
            if qvel.shape == self.data.qvel.shape:
                self.data.qvel[:] = qvel

        mujoco.mj_forward(self.model, self.data)

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), self._get_info()

    # ------------------------------------------------------------------
    # Step (delta actions)
    # ------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}"
            )

        if self.delta_actions:
            current_ctrl = self.data.ctrl.copy()
            new_ctrl = np.clip(
                current_ctrl + action,
                self.action_low,
                self.action_high,
            )
            self.data.ctrl[:] = new_ctrl
        else:
            self.data.ctrl[:] = np.clip(action, self.action_low, self.action_high)

        import mujoco

        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._elapsed_steps += 1

        obs = self._get_obs()
        reward = self._get_reward()
        terminated = self._get_terminated()
        truncated = self._get_truncated()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info
