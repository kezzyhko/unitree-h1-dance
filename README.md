# Unitree H1 motion tracking

This repo is based on [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab). The changes are focused on making motion tracking work with Unitree H1 robot.

<a href="https://www.youtube.com/watch?v=3KgYAmwtRo0">
  <b>▶ Watch demo on YouTube</b>
  <br>
  <img src="https://img.youtube.com/vi/3KgYAmwtRo0/maxresdefault.jpg" width="50%" alt="Watch the video">
</a>

## Input

Input motion ```src/assets/motions/h1/h1_dance.npy``` contains a ```numpy``` dictionary with the following keys:

* ```dt```: delta time between consecutive frames in seconds 
* ```joint_order```: names of the joints corresponding to each column in ```joint_pos```  
* ```joint_pos```: joint positions of the robot ```(N,n_dof)```
* ```root_name```: name of the root link in the robot model
* ```root_pos```: world frame root link position ```(N,3)```
* ```root_quat```: world frame root link quaternion ```(N,4)```

## Quick start

Firstly, follow [the installation instructions](doc/setup.md)

Then, use following commands:

```
# Convert movement
python scripts/npy_to_csv.py --input-file src/assets/motions/h1/h1_dance.npy --output-name h1_dance.csv
python scripts/csv_to_npz_h1.py --input-file src/assets/motions/h1/h1_dance.csv --output-name h1_dance.npz --input-fps 30 --output-fps 50

# Train
python scripts/train.py Unitree-H1-Tracking-No-State-Estimation --motion_file=src/assets/motions/h1/h1_dance.npz --env.scene.num-envs=4096

# Play
python scripts/play.py Unitree-H1-Tracking-No-State-Estimation --motion_file=src/assets/motions/h1/h1_dance.npz --checkpoint_file=logs/rsl_rl/h1_tracking/<date>/model_<step>.pt
```
