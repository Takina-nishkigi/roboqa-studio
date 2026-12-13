"""
RoboQA Studio - Core Pipeline Unit & Integration Tests

覆盖验证：
1. 原始脏数据集解析与全部植入缺陷确定性检测（100 分制 Before Score）
2. 安全自动修复严禁静默篡改或掩盖未审批的 NaN / 尖峰异常值 / 缺失元数据
3. 严格执行 Sync BEFORE Segment 顺序守卫
4. 80ms 时钟偏移对齐、毫秒单位换算、重复时间戳去重、30fps 线性插值同步与首尾空闲帧裁剪
5. 人工审核 Keep / Remove / Fill 三种决策路径
6. LeRobot v3 + Raw Cleaned 非破坏性导出与 processing_manifest.json SHA256 完整闭环
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.exporter_lerobot import export_dataset
from backend.core.ingest import compute_sha256, ingest_dataset
from backend.core.schemas import IssueCategory, ReviewAction, ReviewDecision
from backend.core.sync import run_processing_pipeline, segment_and_trim_episodes
from backend.core.validator import validate_dataset

SAMPLE_DIR = PROJECT_ROOT / "sample_dirty_data"


def test_ingest_and_detect_all_planted_defects() -> None:
    bundle = ingest_dataset(SAMPLE_DIR)
    report = validate_dataset(bundle)

    assert len(bundle.ir.episodes) == 3
    assert bundle.ir.robot_type is None
    assert bundle.ir.task is not None
    assert len(bundle.ir.input_file_hashes) >= 13

    safe_codes = {(i.episode_id, i.code) for i in report.safe_auto_fix_issues}
    review_codes = [(i.episode_id, i.code, i.details.get("column"), i.details.get("row_index")) for i in report.needs_review_issues]

    # 验证安全可修问题全部命中
    assert ("episode_000", "MESSY_VIDEO_FILENAME") in safe_codes
    assert ("episode_001", "MESSY_VIDEO_FILENAME") in safe_codes
    assert ("episode_002", "MESSY_VIDEO_FILENAME") not in safe_codes
    assert ("episode_000", "CLOCK_OFFSET_DETECTED") in safe_codes
    assert ("episode_001", "DUPLICATE_TIMESTAMPS") in safe_codes
    assert ("episode_001", "TIMESTAMP_UNIT_MISMATCH") in safe_codes
    assert ("episode_000", "IDLE_LEADING_TRAILING_FRAMES") in safe_codes
    assert ("episode_001", "IDLE_LEADING_TRAILING_FRAMES") in safe_codes
    assert ("episode_002", "IDLE_LEADING_TRAILING_FRAMES") in safe_codes

    # 验证 80ms 时钟偏移检测精度
    offset_issue = next(i for i in report.safe_auto_fix_issues if i.code == "CLOCK_OFFSET_DETECTED")
    assert abs(offset_issue.details["offset_ms"] - 80.0) <= 2.0

    # 验证必须人工审核的问题精确命中且零误报
    assert (None, "MISSING_ROBOT_TYPE", None, None) in review_codes
    nan_issues = [i for i in report.needs_review_issues if i.code == "ACTIONS_NAN_VALUE"]
    assert len(nan_issues) == 2
    assert {(i.details["column"], i.details["row_index"]) for i in nan_issues} == {
        ("joint_2", 180),
        ("joint_4", 310),
    }

    outlier_issues = [i for i in report.needs_review_issues if i.code == "ACTION_SPIKE_OUTLIER"]
    assert len(outlier_issues) == 1
    out = outlier_issues[0]
    assert out.episode_id == "episode_000"
    assert out.details["column"] == "joint_1"
    assert out.details["row_index"] == 240
    assert abs(out.details["observed_value"] - 9.85) < 1e-3

    # 验证 Before 评分显著低于满分
    assert 30.0 <= report.score.total <= 65.0


def test_safe_fix_never_silently_masks_review_issues() -> None:
    raw = ingest_dataset(SAMPLE_DIR)
    before = validate_dataset(raw)

    # 仅开启安全自动修复，不提供任何人工审核决策
    processed, after = run_processing_pipeline(
        raw,
        before,
        apply_safe_fixes=True,
        review_decisions=[],
    )

    # 所有安全问题应全部归零
    assert after.score.safe_issue_count == 0
    assert after.score.video.score == 20.0
    assert after.score.timestamps.score == 20.0
    assert after.score.episodes.score == 10.0

    # 未审批的 2 个 NaN、1 个动作尖峰异常值、1 个缺失 robot_type 仍必须暴露出来！
    remaining_codes = [i.code for i in after.needs_review_issues]
    assert remaining_codes.count("MISSING_ROBOT_TYPE") == 1
    assert remaining_codes.count("ACTIONS_NAN_VALUE") == 2
    assert remaining_codes.count("ACTION_SPIKE_OUTLIER") == 1
    assert after.score.total > before.score.total
    assert after.score.total < 90.0

    # 同步后 episode_000 的动作表中尖峰 +9.85 仍原样保留
    ep0_act = processed.episodes_data["episode_000"].synced_action_df
    assert ep0_act is not None
    assert float(np.nanmax(ep0_act["joint_1"].to_numpy())) > 9.0


def test_strict_sync_before_segment_guard() -> None:
    raw = ingest_dataset(SAMPLE_DIR)
    try:
        segment_and_trim_episodes(raw)
        raise AssertionError("未同步直接分段裁剪应当抛出 RuntimeError")
    except RuntimeError as exc:
        assert "Sync BEFORE Segment" in str(exc)


def test_full_repair_sync_trim_reaches_100_score() -> None:
    raw = ingest_dataset(SAMPLE_DIR)
    before = validate_dataset(raw)

    # 对所有 needs_review 问题提交明确的 Fill 审核决策
    decisions: list[ReviewDecision] = []
    for issue in before.needs_review_issues:
        if issue.code == "MISSING_ROBOT_TYPE":
            decisions.append(
                ReviewDecision(issue_id=issue.issue_id, action=ReviewAction.FILL, fill_value="so100")
            )
        else:
            decisions.append(ReviewDecision(issue_id=issue.issue_id, action=ReviewAction.FILL))

    processed, after = run_processing_pipeline(
        raw,
        before,
        apply_safe_fixes=True,
        review_decisions=decisions,
    )

    assert after.score.total == 100.0
    assert after.score.grade == "A"
    assert after.score.safe_issue_count == 0
    assert after.score.review_issue_count == 0

    # 检查 episode_000 时钟偏移补偿与对齐精度
    ep0 = processed.ir.episodes[0]
    ep0_data = processed.episodes_data["episode_000"]
    assert abs(ep0.sync_summary.applied_clock_offset_s - 0.080) <= 0.002
    assert ep0.trim_summary.applied is True
    assert ep0.trim_summary.trimmed_leading_frames >= 20
    assert ep0.trim_summary.trimmed_trailing_frames >= 20
    assert ep0_data.synced_state_df is not None and ep0_data.synced_action_df is not None
    assert len(ep0_data.synced_state_df) == ep0.trim_summary.kept_frame_count
    assert ep0_data.synced_state_df["timestamp"].iloc[0] == 0.0

    # 对齐后 state 与 action 在活跃段应紧密贴合（中位绝对误差 < 0.02 rad）
    joints = processed.ir.joint_names
    diff = np.abs(
        ep0_data.synced_action_df[joints].to_numpy() - ep0_data.synced_state_df[joints].to_numpy()
    )
    assert float(np.median(diff)) < 0.02

    # 检查 episode_001（毫秒单位 + 2 重复时间戳）同步后无 NaN 且已裁剪
    ep1 = processed.ir.episodes[1]
    ep1_data = processed.episodes_data["episode_001"]
    assert ep1.trim_summary.trimmed_leading_frames >= 15
    assert ep1_data.synced_action_df is not None
    assert int(ep1_data.synced_action_df.isna().sum().sum()) == 0


def test_human_review_keep_and_remove_decisions() -> None:
    raw = ingest_dataset(SAMPLE_DIR)
    before = validate_dataset(raw)

    outlier_issue = next(i for i in before.needs_review_issues if i.code == "ACTION_SPIKE_OUTLIER")
    other_decisions = [
        ReviewDecision(
            issue_id=i.issue_id,
            action=ReviewAction.FILL,
            fill_value="so100" if i.code == "MISSING_ROBOT_TYPE" else None,
        )
        for i in before.needs_review_issues
        if i.issue_id != outlier_issue.issue_id
    ]

    # 路径 A：人类明确选择 Remove 异常行 -> 尖峰消除，达到满分 100
    proc_remove, after_remove = run_processing_pipeline(
        raw,
        before,
        apply_safe_fixes=True,
        review_decisions=other_decisions
        + [ReviewDecision(issue_id=outlier_issue.issue_id, action=ReviewAction.REMOVE)],
    )
    assert after_remove.score.total == 100.0
    ep0_act_rm = proc_remove.episodes_data["episode_000"].synced_action_df
    assert ep0_act_rm is not None
    assert float(ep0_act_rm["joint_1"].max()) < 2.0

    # 路径 B：人类明确选择 Keep 异常值 -> 原始 +9.85 保留，不静默抹平，评分如实反映异常
    proc_keep, after_keep = run_processing_pipeline(
        raw,
        before,
        apply_safe_fixes=True,
        review_decisions=other_decisions
        + [ReviewDecision(issue_id=outlier_issue.issue_id, action=ReviewAction.KEEP)],
    )
    ep0_act_kp = proc_keep.episodes_data["episode_000"].synced_action_df
    assert ep0_act_kp is not None
    assert float(ep0_act_kp["joint_1"].max()) > 9.0
    assert after_keep.score.total < 100.0


def test_lerobot_v3_and_raw_cleaned_export_non_destructive() -> None:
    # 先记录原始目录全部文件 SHA256，确保整个流程绝对非破坏
    raw_hashes_before = {
        str(p.relative_to(SAMPLE_DIR)).replace("\\", "/"): compute_sha256(p)
        for p in sorted(SAMPLE_DIR.rglob("*"))
        if p.is_file()
    }

    raw = ingest_dataset(SAMPLE_DIR)
    before = validate_dataset(raw)
    decisions = [
        ReviewDecision(
            issue_id=i.issue_id,
            action=ReviewAction.FILL,
            fill_value="so100" if i.code == "MISSING_ROBOT_TYPE" else None,
        )
        for i in before.needs_review_issues
    ]
    processed, after = run_processing_pipeline(
        raw, before, apply_safe_fixes=True, review_decisions=decisions
    )

    # 非破坏路径守卫：尝试写回原始目录必须报错
    try:
        export_dataset(processed, before, after, output_dir=SAMPLE_DIR)
        raise AssertionError("写入原始输入目录应当抛出 ValueError")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory(prefix="roboqa_test_export_") as tmp_dir:
        out_dir = Path(tmp_dir) / "cleaned_out"
        manifest = export_dataset(
            processed,
            before,
            after,
            output_dir=out_dir,
            export_lerobot_v3=True,
            export_raw_cleaned=True,
            apply_safe_fixes=True,
            review_decisions=decisions,
        )

        # 1. 验证 LeRobot v3 核心文件结构与内容一致性
        lr_root = out_dir / "lerobot_v3"
        info = json.loads((lr_root / "meta/info.json").read_text(encoding="utf-8"))
        stats = json.loads((lr_root / "meta/stats.json").read_text(encoding="utf-8"))
        tasks_tbl = pq.read_table(lr_root / "meta/tasks.parquet")
        ep_meta_tbl = pq.read_table(lr_root / "meta/episodes/chunk-000/file-000.parquet")
        data_tbl = pq.read_table(lr_root / "data/chunk-000/file-000.parquet")
        chunk_vid = lr_root / "videos/observation.images.camera_front/chunk-000/file-000.mp4"

        assert info["codebase_version"] == "v3.0"
        assert info["robot_type"] == "so100"
        assert info["total_episodes"] == 3
        assert info["total_frames"] == data_tbl.num_rows
        assert info["total_frames"] > 200
        assert tasks_tbl.num_rows == 1
        assert ep_meta_tbl.num_rows == 3
        assert len(stats["observation.state"]["mean"]) == 7
        assert len(stats["action"]["mean"]) == 7
        assert chunk_vid.exists()

        # 验证拼接视频帧数与 Parquet 行数严格一致
        cap = cv2.VideoCapture(str(chunk_vid))
        assert cap.isOpened()
        vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert vid_frames == info["total_frames"]

        # 2. 验证 Raw Cleaned 文件名规范化与逐 episode 帧数一致
        raw_clean = out_dir / "raw_cleaned"
        for ep_idx in range(3):
            ep_dir = raw_clean / f"episode_{ep_idx:03d}"
            vid_p = ep_dir / "camera_front.mp4"
            assert vid_p.exists()
            s_df = pd.read_csv(ep_dir / "robot_state.csv")
            a_df = pd.read_csv(ep_dir / "actions.csv")
            assert len(s_df) == len(a_df)
            cap = cv2.VideoCapture(str(vid_p))
            ep_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert ep_vid_frames == len(s_df)

        # 3. 验证 processing_manifest.json 与 SHA256 哈希闭环
        manifest_path = out_dir / "processing_manifest.json"
        assert manifest_path.exists()
        assert manifest.before_score.total < 65.0
        assert manifest.after_score.total == 100.0
        assert len(manifest.review_decisions) == len(decisions)
        assert len(manifest.output_hashes) >= 15
        for rel_path, expected_hash in manifest.output_hashes.items():
            assert compute_sha256(out_dir / rel_path) == expected_hash

    # 4. 校验原始输入目录 100% 未被修改
    raw_hashes_after = {
        str(p.relative_to(SAMPLE_DIR)).replace("\\", "/"): compute_sha256(p)
        for p in sorted(SAMPLE_DIR.rglob("*"))
        if p.is_file()
    }
    assert raw_hashes_before == raw_hashes_after


if __name__ == "__main__":
    tests = [
        test_ingest_and_detect_all_planted_defects,
        test_safe_fix_never_silently_masks_review_issues,
        test_strict_sync_before_segment_guard,
        test_full_repair_sync_trim_reaches_100_score,
        test_human_review_keep_and_remove_decisions,
        test_lerobot_v3_and_raw_cleaned_export_non_destructive,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...", end=" ", flush=True)
        fn()
        print("PASS")
    print(f"\nALL {len(tests)} CORE PIPELINE TESTS PASSED!")
