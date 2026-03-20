import time
import mujoco
import mujoco.viewer
import numpy as np


class RobotVisualizer:
    def __init__(self):
        self.setup_scene("./robot_model/h1.urdf")

        # load reference motion
        self.reference = np.load("./reference_motion/h1_dance.npy", allow_pickle=True).item()
        self.reference_length = len(self.reference["root_pos"])
        self.reference_to_mujoco_index_map = [
            self.reference["joint_order"].index(self.mj_model.jnt(i).name) for i in range(1, self.mj_model.njnt)
        ]

        self.frame_count = 0

    def setup_scene(self, mjcf_path: str):
        self.spec = mujoco.MjSpec.from_file(mjcf_path)
        self.spec.visual.quality.shadowsize = 8192
        ground = self.spec.worldbody.add_geom()

        ground.name = "ground"
        ground.type = mujoco.mjtGeom.mjGEOM_PLANE
        ground.size = [0, 0, 0.05]
        ground.pos = [0, 0, 0]
        ground.material = "floor_material"

        floor_texture = self.spec.add_texture()
        floor_texture.name = "groundplane"
        floor_texture.type = mujoco.mjtTexture.mjTEXTURE_2D
        floor_texture.width = 64
        floor_texture.height = 64
        floor_texture.rgb1 = np.array([0.5, 0.5, 0.5])
        floor_texture.rgb2 = np.array([0.5, 0.5, 0.5])
        floor_texture.builtin = 2
        floor_texture.nchannel = 3
        floor_texture.mark = 1
        floor_texture.markrgb = [0, 0, 0]

        skybox = self.spec.add_texture()
        skybox.name = "skybox"
        skybox.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        skybox.width = 32
        skybox.height = 32
        skybox.rgb1 = np.zeros(3)
        skybox.rgb2 = np.ones(3)
        skybox.builtin = 1
        skybox.nchannel = 3


        floor = self.spec.add_material()
        floor.name = "floor_material"
        raw = ["" for _ in range(10)]
        raw[1] = "groundplane"

        floor.textures = raw
        floor.texrepeat = np.array([10, 10])
        floor.reflectance = 0.0
        floor.shininess = 0.0

        self.mj_model = self.spec.compile()
        self.mj_data = mujoco.MjData(self.mj_model)

        self.viewer = mujoco.viewer.launch_passive(self.mj_model, self.mj_data, show_left_ui=False, show_right_ui=False)
        self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = 0
        self.viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.viewer.cam.distance = 3
        self.viewer.cam.azimuth = 180
        self.viewer.cam.elevation = -10
        self.viewer.sync()

    def update(self):
        # visualize reference robot state
        reference_root_pos = self.reference["root_pos"][self.frame_count % self.reference_length]
        reference_root_quat = self.reference["root_quat"][self.frame_count % self.reference_length]
        reference_joint_pos = self.reference["joint_pos"][self.frame_count % self.reference_length]

        self.mj_data.qpos[:3] = reference_root_pos
        self.mj_data.qpos[3:7] = reference_root_quat[[3, 0, 1, 2]]  # transform from scalar-last to scalar-first notation as expected by simulator
        self.mj_data.qpos[7:] = reference_joint_pos[self.reference_to_mujoco_index_map]  # order joints as expected by simulator

        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.viewer.sync()
        self.frame_count += 1
        time.sleep(self.reference["dt"])  # ensure the same frame rate as that of reference motion 


def main():
    robot_visualizer = RobotVisualizer()
    while(True):
        robot_visualizer.update()


if __name__ == "__main__":
    main()
