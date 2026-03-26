import gymnasium as gym
import numpy as np
import mujoco

class H1MimicEnv(gym.Env):
	def __init__(self, urdf_path, reference_path):
		super().__init__()

		# --- Load model and configure scene ---
		self.spec = mujoco.MjSpec.from_file(urdf_path)

		# ground
		ground = self.spec.worldbody.add_geom()
		ground.name = "ground"
		ground.type = mujoco.mjtGeom.mjGEOM_PLANE
		ground.size = [0, 0, 0.05]
		ground.pos = [0, 0, 0]
		ground.material = "floor_material"

		# floor texture & material
		floor_tex = self.spec.add_texture()
		floor_tex.name = "groundplane"
		floor_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
		floor_tex.width = 64
		floor_tex.height = 64
		floor_tex.rgb1 = np.array([0.5, 0.5, 0.5])
		floor_tex.rgb2 = np.array([0.5, 0.5, 0.5])
		floor_tex.builtin = 2
		floor_tex.nchannel = 3
		floor_tex.mark = 1
		floor_tex.markrgb = [0, 0, 0]

		floor_mat = self.spec.add_material()
		floor_mat.name = "floor_material"
		raw = [""]*10
		raw[1] = "groundplane"
		floor_mat.textures = raw
		floor_mat.texrepeat = np.array([10, 10])
		floor_mat.reflectance = 0.0
		floor_mat.shininess = 0.0

		# --- Add PD actuators ---
		for j in self.spec.joints:
			if j.type == mujoco.mjtJoint.mjJNT_FREE:
				continue

			act = self.spec.add_actuator()
			act.name = j.name + "_act"
			act.trntype = mujoco.mjtTrn.mjTRN_JOINT
			act.target = j.name

			# PD control
			act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
			act.gaintype = mujoco.mjtGain.mjGAIN_FIXED

			act.gainprm = np.zeros((10,1), dtype=np.float64)
			act.biasprm = np.zeros((10,1), dtype=np.float64)

			act.gainprm[0] = 500.0   # kp
			act.biasprm[1] = -50.0    # -kd

			# limit actions to joint range
			act.ctrlrange = [j.range[0], j.range[1]]

		self.model = self.spec.compile()
		self.data = mujoco.MjData(self.model)

		# --- Load reference motion ---
		ref = np.load(reference_path, allow_pickle=True).item()
		self.ref_to_mj = [
			ref["joint_order"].index(self.model.jnt(i).name)
			for i in range(1, self.model.njnt)
		]
		self.ref_qpos = self._build_qpos(ref)
		self.stand_qpos = self.ref_qpos[0].copy()
		self.ref_qvel = self._compute_qvel(self.ref_qpos, ref["dt"])
		self.T = len(self.ref_qpos)
		self.dt = ref["dt"]
		self.t = 0

		# Spaces
		nq, nv, nu = self.model.nq, self.model.nv, self.model.nu
		self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(len(self._get_obs()),))
		self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(nu,))

	# -------------------------
	# Reference helpers
	# -------------------------
	def _build_qpos(self, ref):
		qpos = []
		for i in range(len(ref["root_pos"])):
			q = np.zeros(self.model.nq)
			q[:3] = ref["root_pos"][i]
			q[3:7] = ref["root_quat"][i][[3,0,1,2]]  # wxyz
			q[7:] = ref["joint_pos"][i][self.ref_to_mj]
			qpos.append(q)
		return np.array(qpos)

	def _compute_qvel(self, qpos, dt):
		qvel = np.zeros((len(qpos), self.model.nv))
		for i in range(len(qpos)-1):
			mujoco.mj_differentiatePos(self.model, qvel[i], dt, qpos[i], qpos[i+1])
		qvel[-1] = qvel[-2]
		return qvel

	# -------------------------
	# Gym API
	# -------------------------
	def reset(self, seed=None, options=None):
		super().reset(seed=seed)

		self.t = 0

		# --- STANDING POSE ---
		self.data.qpos[:] = self.stand_qpos
		self.data.qvel[:] = 0

		mujoco.mj_forward(self.model, self.data)

		return self._get_obs(), {}

	def step(self, action):
		ctrl = np.zeros(self.model.nu)

		for i in range(self.model.nu):
			joint_id = self.model.actuator_trnid[i][0]

			# joint position index in qpos
			qpos_adr = self.model.jnt_qposadr[joint_id]

			# current joint position
			q = self.data.qpos[qpos_adr]

			# delta control (small change)
			target = q + action[i] * 0.1

			# clamp to joint limits (IMPORTANT)
			low, high = self.model.jnt_range[joint_id]
			ctrl[i] = np.clip(target, low, high)

		self.data.ctrl[:] = ctrl

		mujoco.mj_step(self.model, self.data)
		self.t += 1

		obs = self._get_obs()
		reward = self._compute_reward()

		done = self._is_fallen()
		truncated = self.t >= self.T - 1

		if done:
			reward -= 5.0   # BIG penalty

		return obs, reward, done, truncated, {}

	# -------------------------
	# Observations & reward
	# -------------------------
	def _get_obs(self):
		ref_qpos = self.ref_qpos[self.t]
		ref_qvel = self.ref_qvel[self.t]
		return np.concatenate([
			self.data.qpos,
			self.data.qvel,
			self.data.qpos - ref_qpos,
			self.data.qvel - ref_qvel,
			[self.t/self.T]
		])

	def _compute_reward(self):
		height = self.data.qpos[2]

		up = self.data.xmat[1].reshape(3, 3)[:, 2]
		upright = up[2]

		vel_penalty = np.mean(self.data.qvel**2)

		# --- new ---
		feet_contact = self._feet_contact()

		r_height = np.exp(-5.0 * (height - 1.0)**2)
		r_upright = (upright + 1.0) / 2.0
		r_still = np.exp(-0.1 * vel_penalty)

		r_contact = min(feet_contact / 2.0, 1.0)  # expect 2 feet

		joint_err = np.mean((self.data.qpos[7:] - self.stand_qpos[7:])**2)
		r_pose = np.exp(-2.0 * joint_err)

		return (
			0.3 * r_height +
			0.3 * r_upright +
			0.1 * r_still +
			0.1 * r_contact +
			0.2 * r_pose
		)

	def _feet_contact(self):
		contacts = 0

		for i in range(self.data.ncon):
			c = self.data.contact[i]

			g1 = self.model.geom(c.geom1).name
			g2 = self.model.geom(c.geom2).name

			if ("foot" in g1 and "ground" in g2) or ("foot" in g2 and "ground" in g1):
				contacts += 1

		return contacts

	# -------------------------
	# Episode termination
	# -------------------------
	def _is_fallen(self):
		height = self.data.qpos[2]

		up = self.data.xmat[1].reshape(3, 3)[:, 2]
		upright = up[2]

		return (height < 0.8) or (upright < 0.7)
