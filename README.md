## Welcome test
Welcome test suggests you train an RL policy which controls given robot in a way that it mimics given reference motion.
The robot model and the reference motion are located in corresponding folders.
You can use/adapt existing approaches.
We provide an example of how to work with the robot model and the reference motion in MuJoCo simulator, but you can use any simulator you'd like. 

## Data description
Input motion ```./reference_motion/h1_dance.npy``` contains a ```numpy``` dictionary with the following keys:

* ```dt```: delta time between consecutive frames in seconds 
* ```joint_order```: names of the joints corresponding to each column in ```joint_pos```  
* ```joint_pos```: joint positions of the robot ```(N,n_dof)```
* ```root_name```: name of the root link in the robot model
* ```root_pos```: world frame root link position ```(N,3)```
* ```root_quat```: world frame root link quaternion ```(N,4)```

## Run robot visualizer
```bash
pip install -r requirements.txt
python robot_visualizer.py
```
