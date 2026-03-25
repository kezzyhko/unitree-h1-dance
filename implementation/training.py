from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from H1MimicEnv import H1MimicEnv
import os
import shutil

env = H1MimicEnv(
	urdf_path="../robot_model/h1.urdf",
	reference_path="../reference_motion/h1_dance.npy"
)

env = Monitor(env)

model = PPO(
	"MlpPolicy",
	env,
	verbose=1,
	learning_rate=3e-4,
	n_steps=2048,
	batch_size=256,
	gamma=0.99,
	ent_coef=0.001,
	clip_range=0.2,
	tensorboard_log="./tensorboard_log/"
)

try:
	model.learn(total_timesteps=1_000_000_000_000_000)
except KeyboardInterrupt:
	print("KeyboardInterrupt")
finally:
	log_dir = model.logger.dir
	os.makedirs(log_dir, exist_ok=True)
	model_path_without_extension = log_dir + "/model"
	model_path = model_path_without_extension + ".zip"

	print(f"Saving model to '{model_path}'...")
	model.save(model_path_without_extension)
	shutil.copy2(model_path, '.')
	print(f"Model saved to '{model_path}'")
