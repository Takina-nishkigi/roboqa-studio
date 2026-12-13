"""
RoboQA Studio - Synthetic Dirty Robotics Dataset Generator

生成一个包含 3 个 episode 的逼真“脏”机器人数据集（./sample_dirty_data/），
用于端到端验证 RoboQA Studio 的检测、安全自动修复、人工审核、时间同步、
空闲帧裁剪以及 LeRobot v3 导出流水线。

植入缺陷清单（固定随机种子 = 42，可完全复现）：
1. 脏文件名：
   - episode_000: `Camera 1 (Front) .MP4`（含空格、括号、大写后缀）
   - episode_001: `CAM_FRONT FINAL.MP4`（含空格、全大写）
2. 80ms 时钟偏移：
   - episode_000/actions.csv 相对 robot_state.csv 和视频时间轴整体偏移 +0.080s
3. 2 个 NaN 缺失值：
   - episode_000/actions.csv 中植入 2 处 NaN（joint_2 与 joint_4）
4. 1 个动作尖峰异常值（Outlier）：
   - episode_000/actions.csv 中 joint_1 在 t≈2.48s 处注入 +9.85 rad 异常尖峰
5. 重复时间戳与毫秒单位混用：
   - episode_001/robot_state.csv 含 2 条重复时间戳记录
   - episode_001/actions.csv 时间戳以毫秒（ms）而非秒（s）存储
6. 首尾静止空闲帧（Leading / Trailing Idle Frames）：
   - 3 个 episode 首尾均包含 0.6s ~ 1.0s 静止等待段
7. 元数据缺失：
   - 根目录及 episode 的 metadata.json 缺失 `robot_type` 字段
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

# 默认关节定义（6-DOF 机械臂 + 1 夹爪）
JOINT_NAMES: List[str] = [
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "gripper",
]

VIDEO_FPS: float = 30.0
VIDEO_WIDTH: int = 480
VIDEO_HEIGHT: int = 320
STATE_HZ: float = 100.0
ACTION_HZ: float = 100.0
SEED: int = 42


def _create_video_writer(output_path: Path, fps: float, width: int, height: int) -> Tuple[cv2.VideoWriter, str]:
    """创建优先 H.264（浏览器可直接播放）的 OpenCV VideoWriter，失败时回退到 mp4v。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        (cv2.CAP_MSMF, "H264"),
        (cv2.CAP_ANY, "avc1"),
        (cv2.CAP_ANY, "mp4v"),
    ]
    for api_pref, fourcc_str in candidates:
        writer = cv2.VideoWriter(
            str(output_path),
            api_pref,
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, fourcc_str
        writer.release()
    raise RuntimeError(f"Unable to initialize VideoWriter: {output_path}")


def _generate_trajectory(
    timestamps: np.ndarray,
    lead_idle_s: float,
    active_s: float,
    episode_idx: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成物理上平滑的 7 维机器人状态轨迹与目标动作轨迹：
    - [0, lead_idle_s): 静止（微弱传感器底噪）
    - [lead_idle_s, lead_idle_s + active_s): 抓取-搬运-放置轨迹
    - [lead_idle_s + active_s, end]: 静止
    """
    n = len(timestamps)
    state = np.zeros((n, len(JOINT_NAMES)), dtype=np.float64)
    action = np.zeros((n, len(JOINT_NAMES)), dtype=np.float64)

    # 每个 episode 略有相位和幅度差异，便于直观区分
    phase_shift = episode_idx * 0.35
    amp_scale = 1.0 + 0.08 * episode_idx

    # 初始归位姿态
    home_pose = np.array([0.0, -0.35, 0.55, 0.10, -0.20, 0.0, 0.05], dtype=np.float64)
    # 结束姿态（静止在目标箱上方）
    end_pose = np.array([0.55 * amp_scale, -0.20, 0.40, 0.15, -0.10, 0.25, 0.05], dtype=np.float64)

    for i, t in enumerate(timestamps):
        if t < lead_idle_s:
            base = home_pose.copy()
        elif t < lead_idle_s + active_s:
            # 归一化进度 u in [0, 1]，使用 smoothstep 保证起止速度为 0
            u = (t - lead_idle_s) / active_s
            s = u * u * (3.0 - 2.0 * u)
            base = (1.0 - s) * home_pose + s * end_pose
            # 叠加抓取搬运弧线运动
            arc = math.sin(math.pi * u)
            base[0] += 0.30 * amp_scale * math.sin(2.0 * math.pi * u + phase_shift) * arc
            base[1] += 0.65 * amp_scale * arc
            base[2] -= 0.45 * math.sin(math.pi * u) + 0.15 * math.sin(2.0 * math.pi * u)
            base[3] += 0.35 * math.sin(2.0 * math.pi * u)
            base[4] += 0.25 * math.cos(math.pi * u) * arc
            base[5] += 0.40 * math.sin(math.pi * u)
            # 夹爪：中段闭合夹取方块（0.25 -> 0.75），其余张开
            if 0.22 <= u <= 0.78:
                grip_u = min(1.0, (u - 0.22) / 0.10, (0.78 - u) / 0.10)
                base[6] = 0.05 + 0.85 * max(0.0, grip_u)
            else:
                base[6] = 0.05
        else:
            base = end_pose.copy()

        # state 加轻微传感器噪声；action 作为前瞻目标指令略领先于 state
        state[i] = base + rng.normal(0.0, 0.0015, size=len(JOINT_NAMES))
        action[i] = base + rng.normal(0.0, 0.0010, size=len(JOINT_NAMES))

    # 动作在活跃段略超前于状态 1 个步长（符合真实遥操作/控制器响应特性）
    if n > 2:
        action[:-1] = 0.3 * action[:-1] + 0.7 * action[1:]

    return state, action


def _render_frame(
    frame_idx: int,
    t_sec: float,
    episode_idx: int,
    joint_vals: np.ndarray,
    is_idle: bool,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
) -> np.ndarray:
    """绘制与关节状态严格同步的实验室视角机器人动画帧，便于前端逐帧回放验证。"""
    img = np.full((height, width, 3), (18, 22, 29), dtype=np.uint8)

    # 轻微背景网格
    for gx in range(0, width, 32):
        cv2.line(img, (gx, 0), (gx, height), (28, 34, 44), 1)
    for gy in range(0, height, 32):
        cv2.line(img, (0, gy), (width, gy), (28, 34, 44), 1)

    # 工作台台面
    bench_y = height - 48
    cv2.rectangle(img, (0, bench_y), (width, height), (34, 41, 52), -1)
    cv2.line(img, (0, bench_y), (width, bench_y), (72, 86, 108), 2)

    # 目标放置框（绿色区域）
    bin_x1, bin_x2 = width - 120, width - 40
    cv2.rectangle(img, (bin_x1, bench_y - 26), (bin_x2, bench_y), (40, 120, 75), 2)
    cv2.putText(img, "TARGET BIN", (bin_x1 + 4, bench_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 210, 140), 1, cv2.LINE_AA)

    # 机械臂底座与 2 连杆前向运动学
    base_x, base_y = 115, bench_y
    cv2.rectangle(img, (base_x - 24, base_y - 14), (base_x + 24, base_y), (110, 124, 145), -1)

    q0 = float(joint_vals[0])  # 左右摆动映射为水平拉伸
    q1 = float(joint_vals[1])  # 肩关节仰角
    q2 = float(joint_vals[2])  # 肘关节弯曲
    grip = float(np.clip(joint_vals[6], 0.0, 1.0))

    l1 = 92.0
    l2 = 86.0
    theta1 = -math.pi / 2.0 + 0.55 + q1 * 0.85 + q0 * 0.35
    theta2 = theta1 + 0.45 + q2 * 0.90

    j1_x = int(base_x + l1 * math.cos(theta1))
    j1_y = int(base_y - 14 + l1 * math.sin(theta1))
    ee_x = int(j1_x + l2 * math.cos(theta2))
    ee_y = int(j1_y + l2 * math.sin(theta2))

    # 绘制连杆与关节节点
    cv2.line(img, (base_x, base_y - 14), (j1_x, j1_y), (235, 165, 65), 8, cv2.LINE_AA)
    cv2.line(img, (j1_x, j1_y), (ee_x, ee_y), (90, 195, 250), 6, cv2.LINE_AA)
    cv2.circle(img, (base_x, base_y - 14), 8, (220, 226, 236), -1, cv2.LINE_AA)
    cv2.circle(img, (j1_x, j1_y), 7, (220, 226, 236), -1, cv2.LINE_AA)
    cv2.circle(img, (ee_x, ee_y), 5, (255, 255, 255), -1, cv2.LINE_AA)

    # 夹爪开合可视化
    jaw_gap = int(14 - 10 * grip)
    cv2.line(img, (ee_x - jaw_gap, ee_y), (ee_x - jaw_gap, ee_y + 16), (240, 240, 240), 3)
    cv2.line(img, (ee_x + jaw_gap, ee_y), (ee_x + jaw_gap, ee_y + 16), (240, 240, 240), 3)

    # 红色方块：夹爪闭合时跟随末端执行器，否则放在起点或目标箱
    if grip > 0.45:
        cube_x, cube_y = ee_x, ee_y + 12
    elif t_sec > 2.8:
        cube_x, cube_y = (bin_x1 + bin_x2) // 2, bench_y - 10
    else:
        cube_x, cube_y = 215, bench_y - 10
    cv2.rectangle(img, (cube_x - 10, cube_y - 10), (cube_x + 10, cube_y + 10), (70, 75, 235), -1)
    cv2.rectangle(img, (cube_x - 10, cube_y - 10), (cube_x + 10, cube_y + 10), (140, 150, 255), 1)

    # 顶部 HUD 信息条
    cv2.rectangle(img, (0, 0), (width, 32), (12, 16, 22), -1)
    hud_left = f"CAM_FRONT | EP_{episode_idx:03d} | F:{frame_idx:03d} | t={t_sec:5.2f}s"
    cv2.putText(img, hud_left, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 230, 242), 1, cv2.LINE_AA)

    status_text = "IDLE" if is_idle else "ACTIVE"
    status_color = (95, 165, 245) if is_idle else (80, 215, 130)
    cv2.rectangle(img, (width - 82, 6), (width - 10, 26), status_color, -1)
    cv2.putText(img, status_text, (width - 74, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (14, 18, 24), 1, cv2.LINE_AA)

    # 底部小字显示实时关节读数
    j_str = f"j0:{joint_vals[0]:+.2f}  j1:{joint_vals[1]:+.2f}  j2:{joint_vals[2]:+.2f}  grip:{grip:.2f}"
    cv2.putText(img, j_str, (10, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 180, 200), 1, cv2.LINE_AA)

    return img


def generate_dirty_dataset(output_dir: Path) -> Dict[str, object]:
    """在 output_dir 生成包含 3 个 episode 的脏样本数据集并返回植入缺陷摘要。"""
    rng = np.random.default_rng(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 数据集根目录 metadata.json：故意缺失 robot_type
    root_meta = {
        "dataset_name": "tabletop_cube_pick_raw",
        "task": "Pick up the red cube and place it in the green bin",
        "fps": VIDEO_FPS,
        "camera_names": ["camera_front"],
        "joint_names": JOINT_NAMES,
        "state_hz": STATE_HZ,
        "action_hz": ACTION_HZ,
        # 故意省略 "robot_type" 以触发人工审核补全
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(root_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    episode_specs = [
        {
            "episode_id": "episode_000",
            "video_filename": "Camera 1 (Front) .MP4",  # 脏文件名
            "lead_idle_s": 1.0,
            "active_s": 3.0,
            "trail_idle_s": 1.0,
            "action_clock_offset_s": 0.080,  # 80ms 时钟偏移
            "inject_nans": True,             # 2 个 NaN
            "inject_spike": True,            # 1 个动作尖峰异常值
            "duplicate_state_rows": False,
            "action_ms_timestamps": False,
        },
        {
            "episode_id": "episode_001",
            "video_filename": "CAM_FRONT FINAL.MP4",    # 脏文件名
            "lead_idle_s": 0.8,
            "active_s": 3.2,
            "trail_idle_s": 0.8,
            "action_clock_offset_s": 0.0,
            "inject_nans": False,
            "inject_spike": False,
            "duplicate_state_rows": True,    # 2 条重复时间戳
            "action_ms_timestamps": True,    # 毫秒时间戳格式不一致
        },
        {
            "episode_id": "episode_002",
            "video_filename": "camera_front.mp4",       # 规范文件名
            "lead_idle_s": 0.6,
            "active_s": 3.4,
            "trail_idle_s": 0.6,
            "action_clock_offset_s": 0.0,
            "inject_nans": False,
            "inject_spike": False,
            "duplicate_state_rows": False,
            "action_ms_timestamps": False,
        },
    ]

    planted_summary: Dict[str, object] = {
        "output_dir": str(output_dir.resolve()),
        "episodes": [],
        "planted_defects": [
            "Missing `robot_type` in root & episode metadata.json",
            "Messy video filenames in episode_000 (`Camera 1 (Front) .MP4`) and episode_001 (`CAM_FRONT FINAL.MP4`)",
            "80ms clock offset (+0.080s) in episode_000/actions.csv",
            "2 NaNs in episode_000/actions.csv (joint_2 @ t≈1.88s, joint_4 @ t≈3.18s)",
            "1 action spike outlier in episode_000/actions.csv (joint_1 = +9.85 rad @ t≈2.48s)",
            "2 duplicate timestamps in episode_001/robot_state.csv",
            "Milliseconds timestamp units in episode_001/actions.csv",
            "Leading & trailing idle frames (0.6s–1.0s each end) in all 3 episodes",
        ],
    }

    for ep_idx, spec in enumerate(episode_specs):
        ep_dir = output_dir / spec["episode_id"]
        ep_dir.mkdir(parents=True, exist_ok=True)

        total_s = spec["lead_idle_s"] + spec["active_s"] + spec["trail_idle_s"]
        n_frames = int(round(total_s * VIDEO_FPS))
        n_state = int(round(total_s * STATE_HZ))

        state_ts = np.arange(n_state, dtype=np.float64) / STATE_HZ
        state_vals, action_vals = _generate_trajectory(
            state_ts,
            lead_idle_s=spec["lead_idle_s"],
            active_s=spec["active_s"],
            episode_idx=ep_idx,
            rng=rng,
        )

        # 构造 robot_state.csv
        state_df = pd.DataFrame(state_vals, columns=JOINT_NAMES)
        state_df.insert(0, "timestamp", np.round(state_ts, 6))

        if spec["duplicate_state_rows"]:
            # 在索引 120 与 260 处复制 2 条重复时间戳行
            dup_rows = state_df.iloc[[120, 260]].copy()
            state_df = pd.concat([state_df, dup_rows], ignore_index=True)
            state_df = state_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

        state_df.to_csv(ep_dir / "robot_state.csv", index=False)

        # 构造 actions.csv（含时钟偏移 / NaN / 尖峰异常值 / 毫秒单位）
        action_ts = state_ts + spec["action_clock_offset_s"]
        action_df = pd.DataFrame(action_vals, columns=JOINT_NAMES)
        if spec["action_ms_timestamps"]:
            action_df.insert(0, "timestamp", np.round(action_ts * 1000.0, 3))
        else:
            action_df.insert(0, "timestamp", np.round(action_ts, 6))

        if spec["inject_nans"]:
            action_df.loc[180, "joint_2"] = np.nan
            action_df.loc[310, "joint_4"] = np.nan

        if spec["inject_spike"]:
            # 物理不可达尖峰（正常关节范围约 [-1.5, 1.5] rad）
            action_df.loc[240, "joint_1"] = 9.85

        action_df.to_csv(ep_dir / "actions.csv", index=False)

        # 渲染视频帧（30 FPS，与真实物理时间轴 state_ts 对齐）
        video_path = ep_dir / spec["video_filename"]
        writer, codec_used = _create_video_writer(video_path, VIDEO_FPS, VIDEO_WIDTH, VIDEO_HEIGHT)
        try:
            for f_idx in range(n_frames):
                t_frame = f_idx / VIDEO_FPS
                s_idx = min(int(round(t_frame * STATE_HZ)), n_state - 1)
                is_idle = (t_frame < spec["lead_idle_s"]) or (t_frame >= spec["lead_idle_s"] + spec["active_s"])
                frame = _render_frame(
                    frame_idx=f_idx,
                    t_sec=t_frame,
                    episode_idx=ep_idx,
                    joint_vals=state_vals[s_idx],
                    is_idle=is_idle,
                )
                writer.write(frame)
        finally:
            writer.release()

        # episode 级别 metadata.json（同样缺失 robot_type）
        ep_meta = {
            "episode_id": spec["episode_id"],
            "task": root_meta["task"],
            "fps": VIDEO_FPS,
            "joint_names": JOINT_NAMES,
            "camera_names": ["camera_front"],
            "duration_s": round(total_s, 3),
        }
        (ep_dir / "metadata.json").write_text(
            json.dumps(ep_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        planted_summary["episodes"].append(
            {
                "episode_id": spec["episode_id"],
                "video_file": spec["video_filename"],
                "video_codec": codec_used,
                "video_frames": n_frames,
                "state_rows": len(state_df),
                "action_rows": len(action_df),
                "duration_s": round(total_s, 2),
            }
        )

    return planted_summary


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else project_root / "sample_dirty_data"
    summary = generate_dirty_dataset(out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
