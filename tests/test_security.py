"""
RoboQA Studio - Security & Privacy Hardening Tests

覆盖验证：
1. ROBOQA_PUBLIC_MODE=1 拦截任意服务端 folder_path 读取与 output_dir 写入（403）
2. ROBOQA_PUBLIC_MODE=1 响应中零服务端绝对路径泄露
3. Zip Bomb 解压体积上限拦截与 Unix 软链接条目拒绝
4. 源码仓库零本机用户名 / 私有路径泄露扫描
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.session_store import SESSIONS_TEMP_ROOT, extract_zip_safely
from backend.main import app

client = TestClient(app)


LOCAL_USER = Path.home().name.lower()


def test_public_mode_blocks_arbitrary_paths_and_masks_leaks() -> None:
    prev_pub = os.environ.get("ROBOQA_PUBLIC_MODE")
    os.environ["ROBOQA_PUBLIC_MODE"] = "1"
    try:
        # 1. /api/health 不泄露服务端绝对路径
        r_h = client.get("/api/health")
        assert r_h.status_code == 200
        hdata = r_h.json()
        assert hdata["public_mode"] is True
        assert hdata["default_sample_path"] == ""

        # 2. 任意 folder_path 被 403 拒绝
        r_bad_in = client.post("/api/ingest", json={"folder_path": str(PROJECT_ROOT)})
        assert r_bad_in.status_code == 403

        # 3. use_sample 正常工作且响应零绝对路径泄露
        r_ok = client.post("/api/ingest", json={"use_sample": True})
        assert r_ok.status_code == 200, r_ok.text
        blob_in = json.dumps(r_ok.json())
        if LOCAL_USER and len(LOCAL_USER) >= 3:
            assert LOCAL_USER not in blob_in.lower()
        assert str(PROJECT_ROOT) not in blob_in

        sid = r_ok.json()["session_id"]
        r_proc = client.post(
            "/api/process",
            json={"session_id": sid, "apply_safe_fixes": True, "review_decisions": []},
        )
        assert r_proc.status_code == 200
        blob_proc = json.dumps(r_proc.json())
        if LOCAL_USER and len(LOCAL_USER) >= 3:
            assert LOCAL_USER not in blob_proc.lower()
        assert str(PROJECT_ROOT) not in blob_proc

        # 4. 任意 output_dir 被 403 拒绝
        r_bad_exp = client.post(
            "/api/export",
            json={"session_id": sid, "output_dir": str(PROJECT_ROOT / "evil_out")},
        )
        assert r_bad_exp.status_code == 403

        # 5. 默认公网导出响应与下载 zip 内 processing_manifest.json 均零绝对路径泄露
        r_ok_exp = client.post(
            "/api/export",
            json={"session_id": sid, "export_lerobot_v3": True, "export_raw_cleaned": True},
        )
        assert r_ok_exp.status_code == 200, r_ok_exp.text
        exp_json = r_ok_exp.json()
        blob_exp = json.dumps(exp_json)
        if LOCAL_USER and len(LOCAL_USER) >= 3:
            assert LOCAL_USER not in blob_exp.lower()
        assert str(PROJECT_ROOT) not in blob_exp

        r_zip = client.get(exp_json["download_url"])
        assert r_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
            manifest_entry = next(n for n in zf.namelist() if n.endswith("processing_manifest.json"))
            manifest_txt = zf.read(manifest_entry).decode("utf-8")
            if LOCAL_USER and len(LOCAL_USER) >= 3:
                assert LOCAL_USER not in manifest_txt.lower()
            assert str(PROJECT_ROOT) not in manifest_txt

        # 清理公网测试产生的默认导出目录
        exports_dir = PROJECT_ROOT / "exports"
        if exports_dir.exists():
            exp_name = Path(exp_json["output_dir"].replace("export://", "")).name
            shutil.rmtree(exports_dir / exp_name, ignore_errors=True)
            if not any(exports_dir.iterdir()):
                exports_dir.rmdir()
    finally:
        if prev_pub is None:
            os.environ.pop("ROBOQA_PUBLIC_MODE", None)
        else:
            os.environ["ROBOQA_PUBLIC_MODE"] = prev_pub


def test_zip_symlink_and_zip_bomb_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="roboqa_sec_") as tmp:
        tmp_p = Path(tmp)

        # 1. Unix symlink 必须拒绝
        sym_zip = tmp_p / "symlink.zip"
        with zipfile.ZipFile(sym_zip, "w") as zf:
            zi = zipfile.ZipInfo("episode_000/link.csv")
            zi.create_system = 3  # Unix
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zi, "/etc/passwd")

        blocked_sym = False
        try:
            extract_zip_safely(sym_zip, tmp_p / "out_sym")
        except ValueError as exc:
            blocked_sym = "symlink" in str(exc).lower()
        assert blocked_sym, "Expected symlink inside zip to be blocked"

        # 2. Zip Bomb（高压缩比全 0 文件超过限额）必须拒绝
        bomb_zip = tmp_p / "bomb.zip"
        with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("episode_000/huge.bin", b"\x00" * (2 * 1024 * 1024))

        blocked_bomb = False
        try:
            extract_zip_safely(bomb_zip, tmp_p / "out_bomb", max_total_bytes=512 * 1024)
        except ValueError as exc:
            blocked_bomb = "exceeds limit" in str(exc).lower()
        assert blocked_bomb, "Expected zip bomb exceeding max_total_bytes to be blocked"


def test_repo_has_no_personal_username_leaks() -> None:
    if not LOCAL_USER or len(LOCAL_USER) < 3:
        return
    for p in PROJECT_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        if any(seg in rel for seg in ("node_modules/", "frontend/dist/", "__pycache__/", ".roboqa_sessions/", "exports/")):
            continue
        if p.suffix.lower() in {".mp4", ".png", ".jpg", ".parquet", ".zip", ".pyc"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert LOCAL_USER not in text.lower(), f"Personal username leak found in {rel}"


def run_all() -> None:
    tests = [
        test_public_mode_blocks_arbitrary_paths_and_masks_leaks,
        test_zip_symlink_and_zip_bomb_guards,
        test_repo_has_no_personal_username_leaks,
    ]
    try:
        for fn in tests:
            print(f"RUN  {fn.__name__} ... ", end="", flush=True)
            fn()
            print("PASS")
        print(f"\nALL {len(tests)} SECURITY & PRIVACY TESTS PASSED!")
    finally:
        if SESSIONS_TEMP_ROOT.exists():
            shutil.rmtree(SESSIONS_TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    run_all()
