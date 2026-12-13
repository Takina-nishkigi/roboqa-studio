# RoboQA Studio

Algorithmic **Robotics Data Cleaning, Synchronization & Canonical Format Engine** for small robotics teams.

- **Live Online Demo (Render)**: [https://roboqa-studio.onrender.com](https://roboqa-studio.onrender.com) *(May take ~20–30s to wake on first load)*

## Core Product Principles & Capabilities
1. **Deterministic first, never silently corrupt trajectories**: Safe issues (messy filenames, millisecond timestamp units, duplicate/unsorted timestamps, clock offset alignment, sensor-to-camera resampling, idle leading/trailing frame trimming) can be auto-fixed. High-risk issues (action spikes, NaNs, missing metadata, failed episodes) require explicit human approval (`Keep` / `Remove` / `Fill`).
2. **Strict Sync BEFORE Segment**: High-frequency state and action streams are clock-aligned and resampled onto the exact camera frame timeline before any idle-frame trimming.
3. **Kinematic & Policy-Readiness Diagnostics**: Computes per-episode angular velocity ($\dot{q}$), jerk ($\dddot{q}$), Action–State tracking RMS, gripper chattering, smoothness score (0–100), and `Train-Ready` / `Needs Repair` / `High Risk` verdicts with automatic radian/degree/percent joint-unit detection.
4. **Multi-Camera Inspection & Reusable Cleaning Recipes**: Supports synchronized multi-view camera switching (e.g., `above` / `side`) in the video player (primary camera exported in MVP) and deterministic `roboqa_cleaning_recipe.json` export/import to replay review policies across future recording batches.
5. **Non-destructive & cryptographically verifiable**: Raw input folders are read-only and never modified. Every export writes to a brand-new output folder (plus downloadable `.zip`) alongside a `processing_manifest.json` recording all operations, human decisions, before/after scores, and SHA256 hashes of every input and output file.

## Supported Input Formats
RoboQA Studio auto-detects and parses raw data into a decoupled Universal Internal Representation (IR):
- **Video + CSV**: Standard (`robot_state.csv` + `actions.csv`) or flexible CSV naming (`joint_states.csv`, `cmd_actions.csv`, etc.)
- **Single Combined CSV**: Auto-splits prefixed state (`state_*`, `obs_*`, `qpos_*`) and action (`action_*`, `cmd_*`) columns
- **LeRobot v2 / v3 Parquet + MP4**: Inspect, repair, and recompile existing LeRobot datasets
- **ALOHA / ACT / Robomimic HDF5 (`.hdf5` / `.h5`)**: Supports both raw RGB tensors and compressed JPEG frame streams
- **JSON / JSONL & NumPy `.npz`**: Trajectory logs and embedded image arrays
- **Image Sequences (`.png` / `.jpg`)**: Automatically assembles frame folders into H.264 preview streams in an isolated cache

## Export Formats
- **LeRobot v3.0**: `data/chunk-000/file-000.parquet`, `videos/.../file-000.mp4`, `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/...`
- **Raw Cleaned**: Canonical MP4s + synchronized/trimmed CSVs + patched `metadata.json`
- **Processing Manifest**: `processing_manifest.json` with full decision audit trail and SHA256 hashes
- *(RLDS and HDF5 exporters are intentionally marked Coming Soon for Post-MVP)*

## Quick Start (Local)

### Prerequisites
- Python 3.10+
- Node.js 20+ (only needed if rebuilding the frontend)

```bash
git clone https://github.com/Takina-nishkigi/roboqa-studio.git
cd roboqa-studio
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

- **Windows**: Double-click `start_roboqa.bat`
- **macOS / Linux**: Run `./start_roboqa.sh`
- Or start directly:
  ```bash
  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
Then open **`http://127.0.0.1:8000`** in your browser.

### Docker & Free Cloud Hosting (Render.com)
```bash
docker build -t roboqa-studio .
docker run -p 10000:10000 roboqa-studio
```
To host a free public demo on **Render.com**:
1. Connect this GitHub repository in Render (`New +` → `Blueprint` or `Web Service` → select `roboqa-studio`).
2. Render automatically reads `render.yaml` and `Dockerfile` (Free tier, `ROBOQA_PUBLIC_MODE=1`, headless OpenCV + FFmpeg, `/api/health` check).

In public hosted mode (`ROBOQA_PUBLIC_MODE=1`), arbitrary server filesystem paths are disabled (`403`), upload/extract sizes are bounded against zip bombs, symlinks are rejected, and temporary session workspaces expire automatically.

## 3-Minute Demo Flow
1. **Inspect**: Click **Load sample dataset** → Quality Score shows **47.0 (Grade D)** (`11 safe auto-fixes`, `4 needs review`).
2. **Explore Raw Anomalies**: Click **Inspect** on the `+9.85 rad` spike or NaN cards → the video & chart jump directly to that frame and joint; scrub the chart to seek the video frame-by-frame.
3. **Safe Auto-Fix Boundary**: Click **Fix safe issues & sync** → Score rises to **78.0 (Grade B)** while all 4 human-review items remain untouched.
4. **Human-in-the-Loop Approval**: Fill `robot_type = so100` and select `Fill` / `Remove` / `Keep` (or click **Select recommended**) → click **Apply decisions (4/4)** → Score reaches **100.0 (Grade A)**. Toggle **Raw (Before)** vs **Processed (After)** to compare the aligned trajectories and trimmed idle frames.
5. **Non-Destructive Export**: Export **LeRobot v3** + **Raw Cleaned** → download the `.zip` bundle or inspect `processing_manifest.json` and the Audit Log.

## Automated Tests
```bash
python tests/test_core_pipeline.py
python tests/test_api.py
python tests/test_adapters_and_features.py
python tests/test_security.py
```

## Data & Media Citations
- **Built-in Demo Dataset & Videos (`sample_dirty_data/`)**: Original synthetic robotics trajectories and 2D articulated arm videos procedurally generated via OpenCV (`scripts/generate_dirty_data.py`) specifically for demonstrating deterministic cleaning and human-in-the-loop review. No external copyrighted footage is bundled in this repository.
- **External Real-Hardware Test Datasets (Evaluated Locally / User-Supplied)**:
  - **SO-100 Dual-Camera Teleoperation Dataset**: `sergiov2000/so100_movella_ball_usability_u1_pick8` on Hugging Face Hub (`https://huggingface.co/datasets/sergiov2000/so100_movella_ball_usability_u1_pick8`), used to validate LeRobot v2.1 multi-camera ingestion, degree-scale joint unit auto-detection, and real hardware action-state latency diagnostics.
  - **PushT Benchmark Reference**: `lerobot/pusht` on Hugging Face Hub (`https://huggingface.co/datasets/lerobot/pusht`), originating from Chi et al., *"Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"* (RSS 2023).
- **Canonical Export Format Specification**: [Hugging Face LeRobot](https://github.com/huggingface/lerobot) (LeRobotDataset v3.0 schema, Apache-2.0 License).
