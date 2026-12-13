"""
RoboQA Studio - FastAPI API 端到端集成测试

覆盖验证：
1. GET  /api/health
2. POST /api/ingest（本地目录路径 + 上传 .zip + 非法 Zip Slip 拦截）
3. GET  /api/preview/{session_id}/{episode_id}（raw 原始态 NaN->null 合法 JSON 与异常标记）
4. GET  /api/video/{session_id}/{episode_id}（HTTP 200 与 Range 206 Partial Content 拖拽流）
5. POST /api/process（仅安全修复 47->78 不掩盖审核项 + 全人工审核 47->100）
6. GET  /api/preview & /api/video processed 模式（裁剪后预览视频帧数与曲线严格 1:1 对齐）
7. POST /api/export（禁止覆写源目录 400 守卫 + LeRobot v3 / Raw Cleaned / Manifest 导出闭环）
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.session_store import SESSIONS_TEMP_ROOT
from backend.core.ingest import compute_sha256
from backend.main import app

SAMPLE_DIR = PROJECT_ROOT / "sample_dirty_data"
client = TestClient(app)


def _build_sample_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(SAMPLE_DIR.rglob("*")):
            if p.is_file():
                rel = Path("sample_dirty_data") / p.relative_to(SAMPLE_DIR)
                zf.write(p, arcname=str(rel).replace("\\", "/"))
    return buf.getvalue()


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["sample_available"] is True


def test_ingest_folder_preview_process_and_export_flow() -> None:
    # 记录原始样本哈希，确保全流程绝对非破坏
    raw_hashes_before = {
        str(p.relative_to(SAMPLE_DIR)): compute_sha256(p)
        for p in sorted(SAMPLE_DIR.rglob("*"))
        if p.is_file()
    }

    # 1. POST /api/ingest (本地文件夹路径)
    r_ingest = client.post("/api/ingest", json={"folder_path": str(SAMPLE_DIR)})
    assert r_ingest.status_code == 200, r_ingest.text
    ingest_data = r_ingest.json()
    sid = ingest_data["session_id"]
    assert ingest_data["before_score"]["total"] == 47.0
    assert ingest_data["before_score"]["grade"] == "D"
    assert len(ingest_data["safe_auto_fix_issues"]) == 11
    assert len(ingest_data["needs_review_issues"]) == 4

    # 2. GET /api/preview (raw 模式：严格合法 JSON，NaN 转为 null，+9.85 尖峰可见)
    r_prev_raw = client.get(f"/api/preview/{sid}/episode_000?mode=raw")
    assert r_prev_raw.status_code == 200, r_prev_raw.text
    prev_raw = r_prev_raw.json()
    assert prev_raw["mode"] == "raw"
    assert prev_raw["video_url"] == f"/api/video/{sid}/episode_000?mode=raw"
    assert None in prev_raw["action"]["joint_2"], "未修复的 NaN 必须以 null 暴露给前端"
    assert None in prev_raw["action"]["joint_4"], "未修复的 NaN 必须以 null 暴露给前端"
    j1_vals = [v for v in prev_raw["action"]["joint_1"] if v is not None]
    assert max(j1_vals) >= 9.8, "未审批的 +9.85 动作尖峰必须在 raw 预览可见"

    # 3. GET /api/video Range (206 Partial Content) 验证浏览器可拖拽
    r_vid_range = client.get(prev_raw["video_url"], headers={"Range": "bytes=0-1023"})
    assert r_vid_range.status_code == 206
    assert r_vid_range.headers["accept-ranges"] == "bytes"
    assert r_vid_range.headers["content-range"].startswith("bytes 0-1023/")
    assert len(r_vid_range.content) == 1024

    # 4. 未处理直接导出应被 400 拦截
    r_exp_early = client.post("/api/export", json={"session_id": sid})
    assert r_exp_early.status_code == 400

    # 5. POST /api/process（仅安全修复：47 -> 78，4 个审核项保留）
    r_proc_safe = client.post(
        "/api/process",
        json={
            "session_id": sid,
            "apply_safe_fixes": True,
            "review_decisions": [],
        },
    )
    assert r_proc_safe.status_code == 200, r_proc_safe.text
    proc_safe = r_proc_safe.json()
    assert proc_safe["after_score"]["total"] == 78.0
    assert proc_safe["after_score"]["grade"] == "B"
    assert len(proc_safe["safe_auto_fix_issues"]) == 0
    assert len(proc_safe["needs_review_issues"]) == 4

    # 6. POST /api/process（安全修复 + 全人工审核 Fill：47 -> 100）
    decisions = []
    for issue in ingest_data["needs_review_issues"]:
        decisions.append(
            {
                "issue_id": issue["issue_id"],
                "action": "Fill",
                "fill_value": "so100" if issue["code"] == "MISSING_ROBOT_TYPE" else None,
            }
        )
    r_proc_full = client.post(
        "/api/process",
        json={
            "session_id": sid,
            "apply_safe_fixes": True,
            "review_decisions": decisions,
        },
    )
    assert r_proc_full.status_code == 200, r_proc_full.text
    proc_full = r_proc_full.json()
    assert proc_full["after_score"]["total"] == 100.0
    assert proc_full["after_score"]["grade"] == "A"
    assert proc_full["score_delta"] == 53.0
    assert len(proc_full["issues"]) == 0
    assert proc_full["dataset"]["robot_type"] == "so100"

    # 7. GET /api/preview & /api/video (processed 裁剪态严格 1:1 对齐)
    r_prev_proc = client.get(f"/api/preview/{sid}/episode_000?mode=processed")
    assert r_prev_proc.status_code == 200, r_prev_proc.text
    prev_proc = r_prev_proc.json()
    assert prev_proc["mode"] == "processed"
    assert prev_proc["frame_count"] == 93
    assert len(prev_proc["timestamps"]) == 93
    assert None not in prev_proc["action"]["joint_2"]
    assert max(prev_proc["action"]["joint_1"]) < 2.0

    r_vid_proc = client.get(prev_proc["video_url"])
    assert r_vid_proc.status_code == 200
    assert len(r_vid_proc.content) > 1000
    with tempfile.TemporaryDirectory(prefix="roboqa_vid_chk_") as tmp_v:
        vp = Path(tmp_v) / "ep0_trimmed.mp4"
        vp.write_bytes(r_vid_proc.content)
        cap = cv2.VideoCapture(str(vp))
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 93
        cap.release()

    # 8. POST /api/export 禁止覆写原始目录（400 守卫）
    r_exp_bad = client.post(
        "/api/export",
        json={"session_id": sid, "output_dir": str(SAMPLE_DIR)},
    )
    assert r_exp_bad.status_code == 400

    # 9. POST /api/export 正常非破坏导出
    with tempfile.TemporaryDirectory(prefix="roboqa_api_export_") as tmp_out:
        out_dir = Path(tmp_out) / "out_bundle"
        r_exp = client.post(
            "/api/export",
            json={
                "session_id": sid,
                "output_dir": str(out_dir),
                "export_lerobot_v3": True,
                "export_raw_cleaned": True,
            },
        )
        assert r_exp.status_code == 200, r_exp.text
        exp_data = r_exp.json()
        assert set(exp_data["export_formats"]) == {"lerobot_v3", "raw_cleaned"}
        assert exp_data["coming_soon_formats"] == ["rlds", "hdf5"]
        assert exp_data["total_exported_frames"] == 93 + 99 + 105
        assert Path(exp_data["manifest_path"]).exists()
        assert (out_dir / "lerobot_v3" / "meta" / "info.json").exists()
        assert (out_dir / "lerobot_v3" / "meta" / "stats.json").exists()
        assert (out_dir / "lerobot_v3" / "meta" / "tasks.parquet").exists()

        # 确认原始目录 SHA256 零变动
        raw_hashes_after = {
            str(p.relative_to(SAMPLE_DIR)): compute_sha256(p)
            for p in sorted(SAMPLE_DIR.rglob("*"))
            if p.is_file()
        }
        assert raw_hashes_before == raw_hashes_after


def test_ingest_zip_upload_and_zip_slip_guard() -> None:
    # 1. 合法 .zip 上传
    zip_bytes = _build_sample_zip_bytes()
    r_zip = client.post(
        "/api/ingest",
        files={"file": ("sample_dirty_data.zip", zip_bytes, "application/zip")},
    )
    assert r_zip.status_code == 200, r_zip.text
    zdata = r_zip.json()
    assert zdata["input_mode"] == "zip"
    assert zdata["before_score"]["total"] == 47.0
    assert len(zdata["needs_review_issues"]) == 4

    # 2. 恶意 Zip Slip 压缩包应被 400 拦截
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.txt", "malicious")
    r_bad = client.post(
        "/api/ingest",
        files={"file": ("evil.zip", bad_buf.getvalue(), "application/zip")},
    )
    assert r_bad.status_code == 400


def _cleanup_test_sessions() -> None:
    if SESSIONS_TEMP_ROOT.exists():
        shutil.rmtree(SESSIONS_TEMP_ROOT, ignore_errors=True)


def run_all() -> None:
    tests = [
        test_health_endpoint,
        test_ingest_folder_preview_process_and_export_flow,
        test_ingest_zip_upload_and_zip_slip_guard,
    ]
    try:
        for fn in tests:
            print(f"RUN  {fn.__name__} ... ", end="", flush=True)
            fn()
            print("PASS")
        print(f"\nALL {len(tests)} API INTEGRATION TESTS PASSED!")
    finally:
        _cleanup_test_sessions()


if __name__ == "__main__":
    run_all()
