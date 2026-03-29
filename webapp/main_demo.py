"""
SCALA 极简演示入口：在「不修改 main.py」的前提下，为同一 FastAPI app 增加 /demo 页面。

运行方式（任选其一）::

    cd ...\\scalanewUI\\webapp
    python main_demo.py

    cd ...\\scalanewUI
    python run_demo.py
    python -m uvicorn webapp.main_demo:app --host 0.0.0.0 --port 8000

说明:
- 实际 ASGI 应用仍为 webapp.main.app；本模块仅在 import 时向该 app 挂载路由。
- 若使用 ``uvicorn webapp.main:app`` 启动，则不会加载本模块，/demo 不可用。
- Demo 页面使用上传参数 use_cv_assist=false，并仅评估 Calot 解剖阶段，逻辑见 static/demo-app.js。
- Windows：本模块加载时会将 Uvicorn 主进程事件循环改为 Selector，减轻拉取长视频 Range(206) 时终端刷屏的 ConnectionResetError(10054)。
- 用 ``python main_demo.py`` / ``python run_demo.py`` 时，默认**关闭** Uvicorn access log（避免 VLM 抽帧时成百上千条 ``GET … 206`` 刷屏）。需要时可设环境变量 ``SCALA_UVICORN_ACCESS_LOG=1``。
"""
import os
import sys
from pathlib import Path

# 允许在 webapp 目录执行 ``python main_demo.py``：将包根目录（scalanewUI）加入 sys.path
_WEBAPP_DIR = Path(__file__).resolve().parent
_ROOT = _WEBAPP_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from webapp.main import app

WEBAPP_DIR = _WEBAPP_DIR
templates = Jinja2Templates(directory=str(WEBAPP_DIR / "templates"))


@app.get("/demo", response_class=HTMLResponse)
async def demo_eval_page(request: Request):
    """极简上传 + Calot 单阶段评估 + Report（无训练主界面其它功能）。"""
    return templates.TemplateResponse("demo_eval.html", {"request": request})


# 在 Uvicorn 创建事件循环之前生效；任意方式加载本模块（含 python -m uvicorn webapp.main_demo:app）都会执行
if sys.platform == "win32":
    from webapp.win_uvicorn_loop import patch_uvicorn_event_loop_if_win32

    patch_uvicorn_event_loop_if_win32()


if __name__ == "__main__":
    import uvicorn

    _want_access_log = os.environ.get("SCALA_UVICORN_ACCESS_LOG", "").lower() in ("1", "true", "yes")
    uvicorn.run(
        "webapp.main_demo:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        access_log=_want_access_log,
    )
