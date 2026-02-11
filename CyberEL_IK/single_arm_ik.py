"""CyberEL 6自由度单臂IK控制"""

import numpy as np
import mujoco
import mujoco.viewer
import mink
from pathlib import Path
from loop_rate_limiters import RateLimiter

# ==================== 配置 ====================

_XML = Path(__file__).parent / "assets" / "CyberEL" / "scene_CyberEL.xml"

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# 末端执行器
END_EFFECTOR_SITE = "end_effector"
MOCAP_BODY = "ee_target"


# ==================== 工具函数 ====================

def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """球面线性插值"""
    dot = np.clip(np.dot(q0, q1), -1.0, 1.0)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return q0 + t * (q1 - q0)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


# ==================== 主程序 ====================

if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(_XML.as_posix())
    cfg = mink.Configuration(model)
    model, data = cfg.model, cfg.data

    # IK任务
    ee_task = mink.FrameTask(END_EFFECTOR_SITE, "site", position_cost=2.0, orientation_cost=1.0)
    posture_task = mink.PostureTask(model, cost=1e-2)
    tasks = [ee_task, posture_task]

    # 约束
    limits = [
        mink.ConfigurationLimit(model),
        mink.VelocityLimit(model),
    ]

    # 复位状态
    reset_state = {"active": False, "alpha": 0.0, "start_q": None, "start_pos": None, "start_quat": None}

    def key_callback(keycode):
        if keycode == 259:  # Backspace
            reset_state["active"] = True
            reset_state["alpha"] = 0.0
            reset_state["start_q"] = cfg.q.copy()
            reset_state["start_pos"] = data.mocap_pos[mocap_id].copy()
            reset_state["start_quat"] = data.mocap_quat[mocap_id].copy()
            print("[Reset] 开始复位...")

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                                       key_callback=key_callback) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        # 初始化keyframe
        cfg.update_from_keyframe("home")
        posture_task.set_target_from_configuration(cfg)

        # 初始化mocap到末端执行器位置
        mocap_id = model.body(MOCAP_BODY).mocapid[0]
        mink.move_mocap_to_frame(model, data, MOCAP_BODY, END_EFFECTOR_SITE, "site")
        init_pos = data.mocap_pos[mocap_id].copy()
        init_quat = data.mocap_quat[mocap_id].copy()
        init_q = cfg.q.copy()

        rate = RateLimiter(frequency=100.0, warn=False)
        dt = rate.dt
        reset_duration = 1.5
        print_counter = 0

        print(f"[Info] 末端初始位置: {init_pos}")
        print("[Info] 拖拽红色球体控制末端 | Backspace复位")

        while viewer.is_running():
            # 复位处理
            if reset_state["active"]:
                reset_state["alpha"] += dt / reset_duration
                alpha = min(1.0, reset_state["alpha"])
                data.mocap_pos[mocap_id] = (1 - alpha) * reset_state["start_pos"] + alpha * init_pos
                data.mocap_quat[mocap_id] = slerp(reset_state["start_quat"], init_quat, alpha)
                cfg.update(reset_state["start_q"] * (1 - alpha) + init_q * alpha)
                ee_task.set_target_from_configuration(cfg)
                if alpha >= 1.0:
                    reset_state["active"] = False
                    print("[Reset] 复位完成")
                mujoco.mj_forward(model, data)
                viewer.sync()
                rate.sleep()
                continue

            # 更新末端目标
            ee_task.set_target(mink.SE3.from_mocap_id(data, mocap_id))

            # IK解算
            try:
                vel = mink.solve_ik(cfg, tasks, dt, "daqp", damping=1e-1, limits=limits)
            except mink.exceptions.NoSolutionFound:
                vel = mink.solve_ik(cfg, tasks, dt, "daqp", damping=0.5, limits=limits)
            cfg.integrate_inplace(vel, dt)

            # 前向动力学 + 重力补偿
            mujoco.mj_forward(model, data)
            data.qfrc_applied[:] = data.qfrc_bias[:]
            mujoco.mj_camlight(model, data)

            print_counter += 1
            if print_counter >= 200:
                print_counter = 0
                ee_pos = data.site_xpos[model.site(END_EFFECTOR_SITE).id]
                target_pos = data.mocap_pos[mocap_id]
                err = np.linalg.norm(ee_pos - target_pos)
                print(f"[IK] pos_err={err:.4f} | ee={ee_pos} | target={target_pos}")

            viewer.sync()
            rate.sleep()
