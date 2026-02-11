"""CyberEL 6自由度单臂IK控制"""
import numpy as np
import mujoco
import mujoco.viewer
import mink
from pathlib import Path
from loop_rate_limiters import RateLimiter

_XML = Path(__file__).parent / "assets" / "CyberEL" / "scene_CyberEL.xml"

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
END_EFFECTOR_SITE = "end_effector"
MOCAP_BODY = "ee_target"

def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = q0 @ q1
    if dot < 0.0:
        q0 = -q0
        dot = -dot
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    if sin_theta < 1e-6:
        return q0 + t * (q1 - q0)
    s0 = np.sin((1.0 - t) * theta)
    s1 = np.sin(t * theta)
    return (s0 * q0 + s1 * q1) / sin_theta

if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(_XML.as_posix())
    cfg = mink.Configuration(model)
    data = cfg.data

    ee_site_id = model.site(END_EFFECTOR_SITE).id
    mocap_id = model.body(MOCAP_BODY).mocapid[0]

    ee_task = mink.FrameTask(END_EFFECTOR_SITE, "site", position_cost=2.0, orientation_cost=1.0)
    posture_task = mink.PostureTask(model, cost=1e-2)
    tasks = [ee_task, posture_task]

    limits = [
        mink.ConfigurationLimit(model),
        mink.VelocityLimit(model),
    ]

    reset_state = {
        "active": False,
        "alpha": 0.0,
        "start_q": None,
        "start_pos": None,
        "start_quat": None
    }

    def key_callback(keycode):
        if keycode == 259:
            reset_state.update({
                "active": True,
                "alpha": 0.0,
                "start_q": cfg.q.copy(),
                "start_pos": data.mocap_pos[mocap_id].copy(),
                "start_quat": data.mocap_quat[mocap_id].copy()
            })
            print("[Reset] 开始复位...")

    with mujoco.viewer.launch_passive(
        model, data,
        key_callback=key_callback,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)
        
        cfg.update_from_keyframe("home")
        posture_task.set_target_from_configuration(cfg)
        
        mink.move_mocap_to_frame(model, data, MOCAP_BODY, END_EFFECTOR_SITE, "site")
        
        init_pos = data.mocap_pos[mocap_id].copy()
        init_quat = data.mocap_quat[mocap_id].copy()
        init_q = cfg.q.copy()

        rate = RateLimiter(frequency=100.0, warn=False)
        dt = rate.dt
        reset_duration = 1.5
        print_counter = 0

        print(f"[Info] 末端初始位置: {init_pos}")
        print("[Info] 拖拽红色球体控制末端 | Backspace 复位")

        while viewer.is_running():
            if reset_state["active"]:
                reset_state["alpha"] += dt / reset_duration
                alpha = min(1.0, reset_state["alpha"])
                
                data.mocap_pos[mocap_id] = (1 - alpha) * reset_state["start_pos"] + alpha * init_pos
                data.mocap_quat[mocap_id] = slerp(reset_state["start_quat"], init_quat, alpha)

                interp_q = reset_state["start_q"] * (1 - alpha) + init_q * alpha
                cfg.update(q=interp_q)
                ee_task.set_target_from_configuration(cfg)
                
                if alpha >= 1.0:
                    reset_state["active"] = False
                    print("[Reset] 复位完成")
                
                mujoco.mj_forward(model, data)
                viewer.sync()
                rate.sleep()
                continue

            ee_task.set_target(mink.SE3.from_mocap_id(data, mocap_id))

            try:
                vel = mink.solve_ik(cfg, tasks, dt, "daqp", damping=1e-1, limits=limits)
            except mink.exceptions.NoSolutionFound:
                vel = mink.solve_ik(cfg, tasks, dt, "daqp", damping=0.5, limits=limits)

            cfg.integrate_inplace(vel, dt)

            mujoco.mj_forward(model, data)
            data.qfrc_applied[:] = data.qfrc_bias[:]
            mujoco.mj_camlight(model, data)

            viewer.sync()
            rate.sleep()