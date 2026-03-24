import gymnasium as gym
import numpy as np
import mujoco


class H1MimicEnv(gym.Env):
	def __init__(self, urdf_path, reference_path):
		super().__init__()

		# --- Load model ---
		self.spec = mujoco.MjSpec.from_file(urdf_path)
		for j in self.spec.joints:
			if j.type == mujoco.mjtJoint.mjJNT_FREE:
				continue

			act = self.spec.add_actuator()
			act.name = j.name + "_act"

			act.trntype = mujoco.mjtTrn.mjTRN_JOINT
			act.target = j.name
			act.ctrlrange = [-1, 1]
			act.gear = np.array([200., 0, 0, 0, 0, 0], dtype=np.float64).reshape(6,1)
		self.model = self.spec.compile()
		self.data = mujoco.MjData(self.model)

		# --- Load reference ---
		ref = np.load(reference_path, allow_pickle=True).item()
		self.ref_qpos = self._build_qpos(ref)
		self.ref_qvel = self._compute_qvel(self.ref_qpos, ref["dt"])
		self.T = len(self.ref_qpos)
		self.dt = ref["dt"]

		self.t = 0

		# --- Spaces ---
		nq = self.model.nq
		nv = self.model.nv
		nu = self.model.nu

		self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(nq + nv + 1,))
		self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(nu,))

	def _build_qpos(self, ref):
		qpos = []

		for i in range(len(ref["root_pos"])):
			q = np.zeros(self.model.nq)

			q[:3] = ref["root_pos"][i]
			q[3:7] = ref["root_quat"][i][[3,0,1,2]]  # wxyz

			q[7:] = ref["joint_pos"][i]

			qpos.append(q)

		return np.array(qpos)

	def _compute_qvel(self, qpos, dt):
		qvel = np.zeros((len(qpos), self.model.nv))

		for i in range(len(qpos) - 1):
			mujoco.mj_differentiatePos(
				self.model,
				qvel[i],
				dt,
				qpos[i],
				qpos[i+1]
			)

		qvel[-1] = qvel[-2]
		return qvel

	def reset(self, seed=None, options=None):
		self.t = np.random.randint(0, self.T)

		self.data.qpos[:] = self.ref_qpos[self.t]
		self.data.qvel[:] = self.ref_qvel[self.t]

		mujoco.mj_forward(self.model, self.data)

		return self._get_obs(), {}

	def step(self, action):
		# scale torques
		self.data.ctrl[:] = action * 200.0

		mujoco.mj_step(self.model, self.data)

		self.t = (self.t + 1) % self.T

		obs = self._get_obs()
		reward = self._compute_reward()
		done = False

		return obs, reward, done, False, {}

	def _get_obs(self):
		phase = self.t / self.T
		return np.concatenate([
			self.data.qpos,
			self.data.qvel,
			[phase]
		])

	def _compute_reward(self):
		ref_qpos = self.ref_qpos[self.t]
		ref_qvel = self.ref_qvel[self.t]

		qpos_err = np.sum((self.data.qpos - ref_qpos)**2)
		qvel_err = np.sum((self.data.qvel - ref_qvel)**2)

		r_pos = np.exp(-2.0 * qpos_err)
		r_vel = np.exp(-0.1 * qvel_err)

		return 0.7 * r_pos + 0.3 * r_vel