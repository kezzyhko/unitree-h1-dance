from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from H1MimicEnv import H1MimicEnv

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
	tensorboard_log="./tensorboard_log/"
)

model.learn(total_timesteps=5_000_000)

model.save("h1_mimic")