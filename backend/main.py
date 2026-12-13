"""
RoboQA Studio - FastAPI Application Entrypoint

本地启动命令：
  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

若已执行前端构建（frontend/dist 存在），访问 http://127.0.0.1:8000 即可直接打开完整 Web UI；
开发调试阶段也可单独运行 `npm run dev`（端口 5173 自动代理 /api 到 8000）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# 确保无论从哪个工作目录启动 uvicorn，都能正确导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.routes import router as api_router

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="RoboQA Studio API",
        description="Local-first Robotics Data Preprocessor, Quality Inspector & LeRobot v3 Compiler",
        version="0.1.0",
    )

    # 仅允许明确的本地开发源（或环境变量显式配置），同源托管无需通配符 *
    extra_origins = [
        o.strip()
        for o in os.environ.get("ROBOQA_ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ]
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:7860",
        "http://127.0.0.1:7860",
        *extra_origins,
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Range"],
    )

    app.include_router(api_router)

    # 若存在已构建的前端静态包，由 FastAPI 直接托管（一键单进程启动体验）
    index_html = FRONTEND_DIST_DIR / "index.html"
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

    @app.get("/", include_in_schema=False)
    def root():
        if index_html.exists():
            return FileResponse(str(index_html))
        return {
            "service": "RoboQA Studio API",
            "docs": "/docs",
            "health": "/api/health",
            "frontend_hint": "Run `npm run dev` in frontend/ or `npm run build` to serve UI on port 8000.",
        }

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path in {"api", "docs", "redoc", "openapi.json"}:
            raise HTTPException(status_code=404, detail="Not Found")
        if index_html.exists():
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            if candidate.is_file() and FRONTEND_DIST_DIR.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(index_html))
        raise HTTPException(status_code=404, detail="Not Found")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
