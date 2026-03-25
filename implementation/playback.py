import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from H1MimicEnv import H1MimicEnv


class DualVisualizer:
	def __init__(self, urdf_path, ref_path):
		self.urdf_path = urdf_path

		# --- reference ---
		self.reference = np.load(ref_path, allow_pickle=True).item()
		self.ref_len = len(self.reference["root_pos"])
		self.dt = self.reference["dt"]

		# --- setup two identical scenes ---
		self.model_ref, self.data_ref, self.viewer_ref = self._create_scene()
		self.model_rl, self.data_rl, self.viewer_rl = self._create_scene()

		# --- mapping joints (important!) ---
		self.ref_to_mj = [
			self.reference["joint_order"].index(self.model_ref.jnt(i).name)
			for i in range(1, self.model_ref.njnt)
		]

		# --- RL env + model ---
		self.env = H1MimicEnv(urdf_path=urdf_path, reference_path=ref_path)
		self.obs, _ = self.env.reset()
		self.model_rl_policy = PPO.load("model")

		self.frame = 0

	def _create_scene(self):
		spec = mujoco.MjSpec.from_file(self.urdf_path)

		# --- visual tweaks (same as your visualizer) ---
		spec.visual.quality.shadowsize = 8192

		# ground
		ground = spec.worldbody.add_geom()
		ground.name = "ground"
		ground.type = mujoco.mjtGeom.mjGEOM_PLANE
		ground.size = [0, 0, 0.05]
		ground.pos = [0, 0, 0]
		ground.material = "floor_material"

		# texture
		floor_tex = spec.add_texture()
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

		# skybox
		skybox = spec.add_texture()
		skybox.name = "skybox"
		skybox.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
		skybox.width = 32
		skybox.height = 32
		skybox.rgb1 = np.zeros(3)
		skybox.rgb2 = np.ones(3)
		skybox.builtin = 1
		skybox.nchannel = 3

		# material
		floor = spec.add_material()
		floor.name = "floor_material"
		raw = ["" for _ in range(10)]
		raw[1] = "groundplane"
		floor.textures = raw
		floor.texrepeat = np.array([10, 10])
		floor.reflectance = 0.0
		floor.shininess = 0.0

		model = spec.compile()
		data = mujoco.MjData(model)

		viewer = mujoco.viewer.launch_passive(
			model, data,
			show_left_ui=False,
			show_right_ui=False
		)

		viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
		viewer.cam.trackbodyid = 0
		viewer.cam.distance = 3
		viewer.cam.azimuth = 180
		viewer.cam.elevation = -10

		# disable heavy visuals (like your original)
		viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
		viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False

		viewer.sync()

		return model, data, viewer

	def update(self):
		idx = self.frame % self.ref_len

		# =========================
		# --- REFERENCE ROBOT ---
		# =========================
		ref_root_pos = self.reference["root_pos"][idx]
		ref_root_quat = self.reference["root_quat"][idx]
		ref_joint_pos = self.reference["joint_pos"][idx]

		self.data_ref.qpos[:3] = ref_root_pos
		self.data_ref.qpos[3:7] = ref_root_quat[[3, 0, 1, 2]]
		self.data_ref.qpos[7:] = ref_joint_pos[self.ref_to_mj]

		mujoco.mj_forward(self.model_ref, self.data_ref)
		self.viewer_ref.sync()

		# =========================
		# --- RL ROBOT ---
		# =========================
		action, _ = self.model_rl_policy.predict(self.obs, deterministic=True)
		self.obs, _, done, _, _ = self.env.step(action)

		if done:
			self.obs, _ = self.env.reset()

		# copy RL sim → visual sim
		self.data_rl.qpos[:] = self.env.data.qpos
		self.data_rl.qvel[:] = self.env.data.qvel

		mujoco.mj_forward(self.model_rl, self.data_rl)
		self.viewer_rl.sync()

		self.frame += 1
		time.sleep(self.dt)


def main():
	viz = DualVisualizer(
		urdf_path="../robot_model/h1.urdf",
		ref_path="../reference_motion/h1_dance.npy"
	)

	while True:
		viz.update()


if __name__ == "__main__":
	main()
