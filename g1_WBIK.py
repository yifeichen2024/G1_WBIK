import threading
import time
import queue
import numpy as np
from pathlib import Path

import mujoco
import mujoco.viewer
from loop_rate_limiters import RateLimiter

import mink

# Config path 
_HERE = Path(__file__).parent
_XML = _HERE / "unitree_g1" / "scene_table.xml"

# For motion and visualization
cmd_queue = queue.Queue()
is_moving = False
# 存储 Target 的可视化信息
target_visualization = {} 

# Help functions
def slerp(q0, q1, t):
    """
    Slerp interpolation between two quaternions.
    q0, q1: shape (4,), quat (w, x, y, z)
    t: interpolation param in [0, 1]
    """
    # normliazation
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    
    dot = np.dot(q0, q1)

    # filp q1 if dot product is negative.
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    # prevent zero error problem 
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)

    # Slerp
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)

    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    return (s0 * q0) + (s1 * q1)

# printing and input commend  
def print_current_states(data, feet_names, hand_names):
    print("\n" + "="*80)
    print(f"{'Name':<15} | {'Position (x y z)':<20} | {'Quaternion (w x y z)':<25}")
    print("-" * 80)
    
    names = feet_names + hand_names
    for name in names:
        pos = data.site(name).xpos
        mat = data.site(name).xmat.reshape(9)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, mat)
        
        pos_str = f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}"
        quat_str = f"{quat[0]:.3f} {quat[1]:.3f} {quat[2]:.3f} {quat[3]:.3f}"
        print(f"{name:<15} | {pos_str:<20} | {quat_str:<25}")
        
    print("="*80)
    print("Input Format 1(keep orientation): [name] [x] [y] [z]")
    print("Input Format 2(target orientation): [name] [x] [y] [z] [w] [x] [y] [z]")
    print("Example input: right_palm 0.4 -0.2 1.1 0.707 0 0.707 0")
    print("Input 'q' to quit")

def input_thread_func(model, data, feet_names, hand_names):
    time.sleep(1.0) 
    while True:
        print_current_states(data, feet_names, hand_names)
        try:
            user_input = input("\n Target >>> ").strip()
        except EOFError:
            break
            
        if user_input.lower() == 'q':
            cmd_queue.put("QUIT")
            break
        if not user_input:
            continue

        parts = user_input.split()
        name = parts[0]
        if name not in (feet_names + hand_names):
            print(f"[ERROR] unknown end effector: {name}")
            continue

        try:
            target_pos = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            target_quat = None
            if len(parts) == 8:
                target_quat = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
                target_quat = target_quat / np.linalg.norm(target_quat) # Normalize
            elif len(parts) == 4:
                print("[Warning] No quat input, keep current orientation.")
            else:
                print("[ERROR] Wrong format!")
                continue
        except ValueError:
            print("[ERROR] Wrong format!")
            continue

        print(f"Target Set: {name}")
        cmd_queue.put((name, target_pos, target_quat))
        
        time.sleep(0.5) 
        while is_moving:
            time.sleep(0.1)


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(_XML.as_posix())
    configuration = mink.Configuration(model)
    
    feet = ["right_foot", "left_foot"]
    hands = ["right_palm", "left_palm"]

    tasks = [
        pelvis_orientation_task := mink.FrameTask(
            frame_name="pelvis",
            frame_type="body",
            position_cost=0.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        ),
        torso_orientation_task := mink.FrameTask(
            frame_name="torso_link",
            frame_type="body",
            position_cost=0.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        ),
        posture_task := mink.PostureTask(model, cost=1e-1),
        com_task := mink.ComTask(cost=2.0),
    ]

    feet_tasks = []
    for foot in feet:
        task = mink.FrameTask(
            frame_name=foot,
            frame_type="site",
            position_cost=10.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        feet_tasks.append(task)
    tasks.extend(feet_tasks)

    hand_tasks = []
    for hand in hands:
        task = mink.FrameTask(
            frame_name=hand,
            frame_type="site",
            position_cost=5.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        hand_tasks.append(task)
    tasks.extend(hand_tasks)

    collision_pairs = [
        # (["left_hand_collision", "right_hand_collision"], ["table"]),
        (["left_hand_collision"], ["left_thigh"]),
        (["right_hand_collision"], ["right_thigh"]),
    ]
    collision_avoidance_limit = mink.CollisionAvoidanceLimit(
        model=model,
        geom_pairs=collision_pairs,
        minimum_distance_from_collisions=0.05,
        collision_detection_distance=0.1,
    )
    limits = [mink.ConfigurationLimit(model), collision_avoidance_limit]

    # Mocap Setup
    com_mid = model.body("com_target").mocapid[0]
    mocap_map = {} 
    for foot in feet:
        mocap_map[foot] = model.body(f"{foot}_target").mocapid[0]
    for hand in hands:
        mocap_map[hand] = model.body(f"{hand}_target").mocapid[0]
    feet_mid = [mocap_map[f] for f in feet]
    hands_mid = [mocap_map[h] for h in hands]

    model = configuration.model
    data = configuration.data
    solver = "daqp"

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        configuration.update_from_keyframe("teleop")
        posture_task.set_target_from_configuration(configuration)
        pelvis_orientation_task.set_target_from_configuration(configuration)
        torso_orientation_task.set_target_from_configuration(configuration)
        
        for hand, foot in zip(hands, feet):
            mink.move_mocap_to_frame(model, data, f"{foot}_target", foot, "site")
            mink.move_mocap_to_frame(model, data, f"{hand}_target", hand, "site")
        data.mocap_pos[com_mid] = data.subtree_com[1]

        input_thread = threading.Thread(
            target=input_thread_func, args=(model, data, feet, hands), daemon=True
        )
        input_thread.start()

        # --- Motion Variables ---
        move_start_time = 0.0
        move_duration = 2.0
        active_mocap_id = -1
        
        start_pos = np.zeros(3)
        end_pos = np.zeros(3)
        start_quat = np.zeros(4)
        end_quat = np.zeros(4)

        rate = RateLimiter(frequency=200.0, warn=False)
        
        while viewer.is_running():
            now = time.time()

            if not is_moving and not cmd_queue.empty():
                cmd = cmd_queue.get()
                if cmd == "QUIT":
                    viewer.close()
                    break
                else:
                    target_name, t_pos, t_quat = cmd
                    if target_name in mocap_map:
                        active_mocap_id = mocap_map[target_name]
                        start_pos = data.mocap_pos[active_mocap_id].copy()
                        end_pos = t_pos
                        start_quat = data.mocap_quat[active_mocap_id].copy()
                        
                        if t_quat is not None:
                            end_quat = t_quat
                        else:
                            end_quat = start_quat.copy()

                        # Visualization Update
                        vis_mat = np.zeros(9)
                        mujoco.mju_quat2Mat(vis_mat, end_quat)
                        target_visualization[target_name] = {'pos': end_pos, 'mat': vis_mat}
                        
                        move_start_time = now
                        is_moving = True
            
            if is_moving:
                elapsed = now - move_start_time
                if elapsed < move_duration:
                    alpha = elapsed / move_duration
                    
                    # 1. workspace position interpolation
                    current_pos = start_pos + alpha * (end_pos - start_pos)
                    data.mocap_pos[active_mocap_id] = current_pos
                    
                    # 2. Quat interpolation (Custom Slerp)
                    current_quat = slerp(start_quat, end_quat, alpha)
                    data.mocap_quat[active_mocap_id] = current_quat
                    
                else:
                    data.mocap_pos[active_mocap_id] = end_pos
                    data.mocap_quat[active_mocap_id] = end_quat
                    is_moving = False

            # Update Tasks
            com_task.set_target(data.mocap_pos[com_mid])
            for i, (hand_task, foot_task) in enumerate(zip(hand_tasks, feet_tasks)):
                foot_task.set_target(mink.SE3.from_mocap_id(data, feet_mid[i]))
                hand_task.set_target(mink.SE3.from_mocap_id(data, hands_mid[i]))

            vel = mink.solve_ik(
                configuration, tasks, rate.dt, solver, 1e-1, limits=limits
            )
            configuration.integrate_inplace(vel, rate.dt)
            mujoco.mj_camlight(model, data)
            mujoco.mj_fwdPosition(model, data)
            
            if viewer.user_scn:
                for name, vis_data in target_visualization.items():
                    mujoco.mjv_initGeom(
                        viewer.user_scn.geoms[viewer.user_scn.ngeom],
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[0.05, 0.02, 0.02],
                        pos=vis_data['pos'],
                        mat=vis_data['mat'],
                        rgba=[1.0, 0.0, 0.0, 1.0]
                    )
                    viewer.user_scn.ngeom += 1

            viewer.sync()
            rate.sleep()