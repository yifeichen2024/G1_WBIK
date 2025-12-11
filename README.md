# G1 Whole-Body IK Tool

A simple tool to control the Unitree G1 robot using mink Whole-Body Inverse Kinematics (WBIK) via terminal commands.

## Requirements

* **Python >= 3.9**
* Dependencies:
    ```bash
    pip install mujoco mink loop-rate-limiters numpy
    ```
* Ensure the `unitree_g1` model folder is in the same directory.

## How to Run

```bash
python g1_wbik.py
```

## Usage
Once the simulation starts, use the terminal to input targets. The robot will smoothly interpolate to the target, visualized by a red box.

### 1. Position Only:
```bash
[name] [x] [y] [z] # right_palm 0.4 -0.2 1.1
```

### 2. Position + Orientation (Quaternion):
```bash
[name] [x] [y] [z] [w] [x] [y] [z] # right_palm 0.4 -0.2 1.1 0.707 0 0.707 0
```
**Supported Effectors:** left_palm, right_palm, left_foot, right_foot.
**Quit:** Type `q` and hit enter.