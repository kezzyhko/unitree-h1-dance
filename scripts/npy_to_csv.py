import numpy as np
import argparse

ROOT_RELATIVE_POS = np.array([-0.04452, -0.01891, 0.27756])

def main(config):
	reference = np.load(config.input_file, allow_pickle=True).item()

	with open(f"./src/assets/motions/h1/{config.output_name}", 'w') as csv_file:
		reference_length = len(reference["root_pos"])
		for i in range(reference_length):
			row_values = np.concatenate((
				reference['root_pos'][i] - ROOT_RELATIVE_POS,
				reference['root_quat'][i],
				reference['joint_pos'][i],
			))
			line_string = ",".join(map(str, row_values))
			print(line_string, file=csv_file)
	print(f"FPS = {1/reference['dt']}")
	print(f"Root name = {reference['root_name']}")
	print(f"Joints:")
	print(reference['joint_order'])

		# self.reference_to_mujoco_index_map = [
		# 	self.reference["joint_order"].index(self.mj_model.jnt(i).name) for i in range(1, self.mj_model.njnt)
		# ]

		# self.frame_count = 0


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument('--input-file')
	parser.add_argument('--output-name')
	main(parser.parse_args())
