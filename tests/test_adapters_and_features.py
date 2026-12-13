"""
RoboQA Studio - 多格式适配器、纯英文输出与必备产品功能测试

覆盖验证：
1. 纯英文界面校验（所有 Issue title/description/deductions 零中文字符）
2. 灵活 CSV + 单表合并 CSV + PNG 图像帧序列目录适配
3. LeRobot v3 往返接入（把导出的 LeRobot v3 再喂回 ingest_dataset）
4. ALOHA HDF5 (.hdf5)（含 RGB 张量与压缩 JPEG 帧 + 异常尖峰检出 + 编译 LeRobot v3）
5. JSONL + 连续帧图片 & NPZ 内嵌帧适配
6. 手动剔除 Episode（excluded_episode_ids）+ 导出 .zip 一键下载接口
"""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.session_store import SESSIONS_TEMP_ROOT
from backend.core.exporter_lerobot import export_dataset
from backend.core.ingest import ingest_dataset
from backend.core.schemas import ReviewAction, ReviewDecision
from backend.core.sync import run_processing_pipeline
from backend.core.validator import validate_dataset
from backend.main import app

SAMPLE_DIR = PROJECT_ROOT / "sample_dirty_data"
client = TestClient(app)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _make_dummy_frames(n: int = 30, w: int = 160, h: int = 120) -> np.ndarray:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        frames[i, :, :, 0] = (i * 7) % 255
        frames[i, 30:90, 20 + i * 2 : 50 + i * 2, 1] = 220
    return frames


def test_english_only_user_facing_outputs() -> None:
    r = client.post("/api/ingest", json={"use_sample": True})
    assert r.status_code == 200
    payload = r.json()
    text_blob = json.dumps(
        {
            "before_score": payload["before_score"],
            "issues": payload["issues"],
        },
        ensure_ascii=False,
    )
    assert not CJK_RE.search(text_blob), f"Found unexpected Chinese characters in API output: {text_blob}"

    # 校验 FastAPI OpenAPI Schema (/openapi.json) 同样零中文
    r_openapi = client.get("/openapi.json")
    assert r_openapi.status_code == 200
    openapi_blob = json.dumps(r_openapi.json(), ensure_ascii=False)
    assert not CJK_RE.search(openapi_blob), "Found unexpected Chinese characters in /openapi.json"


def test_combined_csv_and_image_sequence_adapter() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_comb_csv_") as tmp:
        ep_dir = Path(tmp) / "episode_000"
        img_dir = ep_dir / "frames"
        img_dir.mkdir(parents=True)

        n = 36
        frames = _make_dummy_frames(n)
        for i in range(n):
            cv2.imwrite(str(img_dir / f"frame_{i:04d}.png"), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))

        t = np.arange(n, dtype=np.float64) / 30.0
        sig = 0.4 * np.sin(2.0 * np.pi * t / 1.2)
        df = pd.DataFrame(
            {
                "timestamp": t,
                "state_j0": sig,
                "state_j1": -sig,
                "action_j0": sig + 0.01,
                "action_j1": -sig,
            }
        )
        df.to_csv(ep_dir / "trajectory.csv", index=False)

        bundle = ingest_dataset(tmp)
        assert "combined_csv" in bundle.ir.detected_format
        assert "image_frames" in bundle.ir.detected_format
        assert len(bundle.ir.episodes) == 1
        ep = bundle.ir.episodes[0]
        assert not ep.is_failed
        assert ep.video is not None and ep.video.readable and ep.video.frame_count == n


def test_aloha_hdf5_adapter_with_spike_detection() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_h5_") as tmp:
        h5_path = Path(tmp) / "episode_0.hdf5"
        n = 45
        t = np.arange(n, dtype=np.float64) / 30.0
        qpos = np.column_stack([0.3 * np.sin(t * 3.0), 0.2 * np.cos(t * 3.0), np.linspace(0.0, 0.5, n)])
        action = qpos.copy()
        action[20, 1] = 9.5  # 植入异常尖峰

        frames = _make_dummy_frames(n)
        # 编码为压缩 JPEG 字节流（真实 Mobile ALOHA 常见格式）
        jpeg_list = [cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))[1].tobytes() for fr in frames]

        with h5py.File(h5_path, "w") as hf:
            hf.attrs["fps"] = 30.0
            hf.attrs["robot_type"] = "aloha_vx300s"
            hf.attrs["task"] = "Fold towel"
            obs = hf.create_group("observations")
            obs.create_dataset("qpos", data=qpos)
            imgs = obs.create_group("images")
            dt = h5py.vlen_dtype(np.dtype("uint8"))
            ds = imgs.create_dataset("cam_high", (n,), dtype=dt)
            for i, jb in enumerate(jpeg_list):
                ds[i] = np.frombuffer(jb, dtype=np.uint8)
            hf.create_dataset("action", data=action)

        bundle = ingest_dataset(tmp)
        assert bundle.ir.detected_format == "hdf5_aloha_robomimic"
        assert bundle.ir.robot_type == "aloha_vx300s"
        assert bundle.ir.task == "Fold towel"
        assert len(bundle.ir.episodes) == 1
        assert not bundle.ir.episodes[0].is_failed

        rep = validate_dataset(bundle)
        spike_issues = [i for i in rep.needs_review_issues if i.code == "ACTION_SPIKE_OUTLIER"]
        assert len(spike_issues) == 1
        assert abs(spike_issues[0].details["observed_value"] - 9.5) < 0.01


def test_lerobot_v3_roundtrip_ingest() -> None:
    # 将 sample_dirty_data 修复导出为 LeRobot v3，再重新喂回 ingest_dataset 做往返验证
    raw = ingest_dataset(SAMPLE_DIR)
    r0 = validate_dataset(raw)
    decs = [
        ReviewDecision(
            issue_id=i.issue_id,
            action=ReviewAction.FILL,
            fill_value="so100" if i.code == "MISSING_ROBOT_TYPE" else None,
        )
        for i in r0.needs_review_issues
    ]
    proc, r_after = run_processing_pipeline(raw, r0, apply_safe_fixes=True, review_decisions=decs)
    with tempfile.TemporaryDirectory(prefix="roboqa_lr_rt_") as tmp:
        out_dir = Path(tmp) / "exported"
        export_dataset(proc, r0, r_after, out_dir, export_lerobot_v3=True, export_raw_cleaned=False)

        lr_dir = out_dir / "lerobot_v3"
        re_ingested = ingest_dataset(lr_dir)
        assert re_ingested.ir.detected_format.startswith("lerobot_")
        assert re_ingested.ir.robot_type == "so100"
        assert len(re_ingested.ir.episodes) == 3
        assert all(not ep.is_failed for ep in re_ingested.ir.episodes)
        re_rep = validate_dataset(re_ingested)
        assert re_rep.score.total >= 95.0, f"Expected clean round-trip score >=95, got {re_rep.score.total}"


def test_jsonl_and_npz_adapters() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_json_npz_") as tmp:
        # 1. JSONL + PNG frames
        j_dir = Path(tmp) / "jsonl_ds" / "episode_000"
        f_dir = j_dir / "images"
        f_dir.mkdir(parents=True)
        n = 30
        frames = _make_dummy_frames(n)
        for i in range(n):
            cv2.imwrite(str(f_dir / f"{i:03d}.jpg"), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))
        lines = [
            json.dumps(
                {
                    "timestamp": i / 30.0,
                    "observation.state": [0.1 * np.sin(i / 5.0), 0.2],
                    "action": [0.1 * np.sin(i / 5.0), 0.2],
                }
            )
            for i in range(n)
        ]
        (j_dir / "episode.jsonl").write_text("\n".join(lines), encoding="utf-8")
        b_j = ingest_dataset(Path(tmp) / "jsonl_ds")
        assert "json_trajectory" in b_j.ir.detected_format
        assert not b_j.ir.episodes[0].is_failed

        # 2. NPZ with embedded images
        n_dir = Path(tmp) / "npz_ds" / "episode_000"
        n_dir.mkdir(parents=True)
        t = np.arange(n, dtype=np.float64) / 30.0
        st = np.column_stack([np.sin(t), np.cos(t)])
        np.savez(n_dir / "demo.npz", timestamps=t, state=st, action=st, rgb_frames=frames)
        b_n = ingest_dataset(Path(tmp) / "npz_ds")
        assert "numpy_npz" in b_n.ir.detected_format
        assert not b_n.ir.episodes[0].is_failed


def test_manual_episode_exclusion_and_zip_download() -> None:
    r_ing = client.post("/api/ingest", json={"use_sample": True})
    assert r_ing.status_code == 200
    sid = r_ing.json()["session_id"]

    # 人工剔除 episode_002 并处理
    r_proc = client.post(
        "/api/process",
        json={
            "session_id": sid,
            "apply_safe_fixes": True,
            "review_decisions": [
                {
                    "issue_id": i["issue_id"],
                    "action": "Fill",
                    "fill_value": "so100" if i["code"] == "MISSING_ROBOT_TYPE" else None,
                }
                for i in r_ing.json()["needs_review_issues"]
            ],
            "excluded_episode_ids": ["episode_002"],
        },
    )
    assert r_proc.status_code == 200, r_proc.text
    pdata = r_proc.json()
    assert pdata["dataset"]["active_episode_count"] == 2
    assert any(op["operation"] == "exclude_episode_manually" for op in pdata["operations"])

    with tempfile.TemporaryDirectory(prefix="roboqa_dl_") as tmp_out:
        r_exp = client.post(
            "/api/export",
            json={
                "session_id": sid,
                "output_dir": str(Path(tmp_out) / "clean_bundle"),
                "export_lerobot_v3": True,
                "export_raw_cleaned": True,
            },
        )
        assert r_exp.status_code == 200, r_exp.text
        edata = r_exp.json()
        assert len(edata["episode_summaries"]) == 2
        assert edata["download_url"].startswith("/api/export/")
        verif = edata["export_verification"]
        assert verif["passed"] is True
        assert verif["frames_aligned"] is True
        assert verif["verified_sha256_files"] == verif["total_output_files"]

        r_dl = client.get(edata["download_url"])
        assert r_dl.status_code == 200
        assert r_dl.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(r_dl.content), "r") as zf:
            names = zf.namelist()
            assert any(n.endswith("processing_manifest.json") for n in names)
            assert any(n.endswith("lerobot_v3/meta/info.json") for n in names)


def test_multi_file_folder_upload_and_file_associations() -> None:
    ep0 = SAMPLE_DIR / "episode_000"
    files_payload = []
    rel_paths = []
    for p in sorted(ep0.iterdir()):
        if p.is_file():
            files_payload.append(("files", (p.name, p.read_bytes(), "application/octet-stream")))
            rel_paths.append(f"my_upload/episode_000/{p.name}")
    r = client.post("/api/ingest", files=files_payload, data={"relative_paths": rel_paths})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset"]["episode_count"] == 1
    assert body["dataset"]["file_type_counts"].get("csv") == 2
    fa = body["dataset"]["episodes"][0]["file_associations"]
    assert fa["state"]["confidence"] == "High"
    assert fa["action"]["confidence"] == "High"
    assert fa["video"]["confidence"] == "Medium"  # dirty filename


def test_kinematics_policy_readiness_before_after() -> None:
    r_ing = client.post("/api/ingest", json={"use_sample": True})
    assert r_ing.status_code == 200
    body = r_ing.json()
    assert body["dataset"]["detected_joint_unit"] == "radians"
    ep0_before = body["dataset"]["episodes"][0]["kinematics"]
    assert ep0_before["policy_readiness"] == "High Risk", ep0_before
    assert ep0_before["max_velocity_rad_s"] > 50.0  # +9.85 rad 单帧跳变导致极大速度

    sid = body["session_id"]
    decs = [
        {
            "issue_id": i["issue_id"],
            "action": "Fill",
            "fill_value": "so100" if i["code"] == "MISSING_ROBOT_TYPE" else None,
        }
        for i in body["needs_review_issues"]
    ]
    r_proc = client.post(
        "/api/process",
        json={"session_id": sid, "apply_safe_fixes": True, "review_decisions": decs},
    )
    assert r_proc.status_code == 200, r_proc.text
    ep0_after = r_proc.json()["dataset"]["episodes"][0]["kinematics"]
    assert ep0_after["policy_readiness"] == "Train-Ready", ep0_after
    assert ep0_after["smoothness_score"] >= 90.0, ep0_after


def test_degree_unit_auto_detection_no_false_positives() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_deg_") as tmp:
        ep_dir = Path(tmp) / "episode_000"
        img_dir = ep_dir / "frames"
        img_dir.mkdir(parents=True)
        n = 40
        frames = _make_dummy_frames(n)
        for i in range(n):
            cv2.imwrite(str(img_dir / f"f_{i:03d}.png"), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))

        t = np.arange(n, dtype=np.float64) / 20.0
        # 模拟 SO-100 真实角度制读数（-130° .. +140° 平滑正弦）
        j0 = 135.0 * np.sin(1.5 * t)
        j1 = -95.0 * np.cos(1.2 * t)
        st = pd.DataFrame({"timestamp": t, "joint_0": j0, "joint_1": j1})
        act = pd.DataFrame({"timestamp": t, "joint_0": j0 + 1.0, "joint_1": j1 - 1.0})
        st.to_csv(ep_dir / "robot_state.csv", index=False)
        act.to_csv(ep_dir / "actions.csv", index=False)

        bundle = ingest_dataset(tmp)
        rep = validate_dataset(bundle)
        assert bundle.ir.detected_joint_unit == "degrees", bundle.ir.detected_joint_unit
        spike_issues = [i for i in rep.needs_review_issues if "SPIKE_OUTLIER" in i.code]
        assert len(spike_issues) == 0, f"Unexpected degree false-positive spikes: {spike_issues}"
        assert bundle.ir.episodes[0].kinematics.policy_readiness == "Train-Ready"


def test_degree_scale_idle_trim_and_keep_acknowledgement() -> None:
    # 1. 验证角度制真机（带微弱底噪的首尾静止段）能正确识别并裁剪空闲帧
    with tempfile.TemporaryDirectory(prefix="roboqa_deg_idle_") as tmp:
        ep_dir = Path(tmp) / "episode_000"
        img_dir = ep_dir / "frames"
        img_dir.mkdir(parents=True)
        n = 90
        frames = _make_dummy_frames(n)
        for i in range(n):
            cv2.imwrite(str(img_dir / f"f_{i:03d}.png"), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))

        rng = np.random.default_rng(7)
        t = np.arange(n, dtype=np.float64) / 30.0
        j0 = np.zeros(n, dtype=np.float64)
        j0[:25] = 45.0 + rng.normal(0.0, 0.15, size=25)      # 0.83s 首段静止（0.15° 噪声）
        j0[25:65] = 45.0 + 60.0 * np.sin(np.linspace(0.0, np.pi, 40))
        j0[65:] = 45.0 + rng.normal(0.0, 0.15, size=25)      # 0.83s 尾段静止
        st = pd.DataFrame({"timestamp": t, "joint_0": j0})
        act = pd.DataFrame({"timestamp": t, "joint_0": j0})
        st.to_csv(ep_dir / "robot_state.csv", index=False)
        act.to_csv(ep_dir / "actions.csv", index=False)

        bundle = ingest_dataset(tmp)
        rep = validate_dataset(bundle)
        assert any(i.code == "IDLE_LEADING_TRAILING_FRAMES" for i in rep.safe_auto_fix_issues)
        proc, _ = run_processing_pipeline(bundle, rep, apply_safe_fixes=True, trim_idle_frames=True)
        tr = proc.ir.episodes[0].trim_summary
        assert tr.applied is True and tr.trimmed_leading_frames >= 15 and tr.trimmed_trailing_frames >= 15

    # 2. 验证人工选择 Keep 后，历经 Sync + Trim 行号变化仍保持 resolved=True，review_issue_count 归零
    raw = ingest_dataset(SAMPLE_DIR)
    before = validate_dataset(raw)
    outlier_issue = next(i for i in before.needs_review_issues if i.code == "ACTION_SPIKE_OUTLIER")
    decs = [
        ReviewDecision(
            issue_id=i.issue_id,
            action=ReviewAction.KEEP if i.issue_id == outlier_issue.issue_id else ReviewAction.FILL,
            fill_value="so100" if i.code == "MISSING_ROBOT_TYPE" else None,
        )
        for i in before.needs_review_issues
    ]
    _, after_keep = run_processing_pipeline(raw, before, apply_safe_fixes=True, review_decisions=decs)
    assert after_keep.score.review_issue_count == 0, after_keep.needs_review_issues
    kept_outliers = [i for i in after_keep.needs_review_issues if i.code == "ACTION_SPIKE_OUTLIER"]
    assert len(kept_outliers) == 1 and kept_outliers[0].resolved is True


def test_multi_camera_preview_and_video_switch() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_mcam_") as tmp:
        ep_dir = Path(tmp) / "episode_000"
        ep_dir.mkdir(parents=True)
        n = 30
        frames = _make_dummy_frames(n)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for fname in ("camera_above.mp4", "camera_side.mp4"):
            writer = cv2.VideoWriter(str(ep_dir / fname), fourcc, 30.0, (160, 120))
            for fr in frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()

        t = np.arange(n, dtype=np.float64) / 30.0
        df = pd.DataFrame({"timestamp": t, "joint_0": 0.3 * np.sin(t * 2.0)})
        df.to_csv(ep_dir / "robot_state.csv", index=False)
        df.to_csv(ep_dir / "actions.csv", index=False)

        r_ing = client.post("/api/ingest", json={"folder_path": tmp})
        assert r_ing.status_code == 200, r_ing.text
        body = r_ing.json()
        sid = body["session_id"]
        cams = body["dataset"]["episodes"][0]["available_cameras"]
        assert "camera_above" in cams and "camera_side" in cams, cams

        r_prev = client.get(f"/api/preview/{sid}/episode_000?mode=raw&camera=camera_side")
        assert r_prev.status_code == 200, r_prev.text
        pdata = r_prev.json()
        assert pdata["active_camera"] == "camera_side"
        assert "camera=camera_side" in pdata["video_url"]

        r_vid = client.get(pdata["video_url"], headers={"Range": "bytes=0-1023"})
        assert r_vid.status_code in (200, 206), r_vid.status_code


def run_all() -> None:
    tests = [
        test_english_only_user_facing_outputs,
        test_combined_csv_and_image_sequence_adapter,
        test_aloha_hdf5_adapter_with_spike_detection,
        test_lerobot_v3_roundtrip_ingest,
        test_jsonl_and_npz_adapters,
        test_manual_episode_exclusion_and_zip_download,
        test_multi_file_folder_upload_and_file_associations,
        test_kinematics_policy_readiness_before_after,
        test_degree_unit_auto_detection_no_false_positives,
        test_degree_scale_idle_trim_and_keep_acknowledgement,
        test_multi_camera_preview_and_video_switch,
    ]
    try:
        for fn in tests:
            print(f"RUN  {fn.__name__} ... ", end="", flush=True)
            fn()
            print("PASS")
        print(f"\nALL {len(tests)} ADAPTER & FEATURE TESTS PASSED!")
    finally:
        if SESSIONS_TEMP_ROOT.exists():
            shutil.rmtree(SESSIONS_TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    run_all()
