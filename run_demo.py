#!/usr/bin/env python3
"""
从 scalanewUI 项目根目录启动 Demo（避免在 webapp 子目录下 uvicorn 找不到包 webapp）。

用法（在 scalanewUI 目录下）::
    python run_demo.py

或::
    python -m uvicorn webapp.main_demo:app --host 0.0.0.0 --port 8000

说明：
- ``main_demo`` 在 import 时会应用 ``win_uvicorn_loop``（仅 Windows）。
- 本脚本默认关闭 access log，避免长视频 VLM 阶段终端被 ``GET … 206`` 刷屏；调试时可 ``set SCALA_UVICORN_ACCESS_LOG=1`` 再启动。
- ``python -m uvicorn`` 不受上述默认影响，仍由 uvicorn 自带 access log。
"""
import os

import uvicorn

if __name__ == "__main__":
    _want_access_log = os.environ.get("SCALA_UVICORN_ACCESS_LOG", "").lower() in ("1", "true", "yes")
    uvicorn.run(
        "webapp.main_demo:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        access_log=_want_access_log,
    )
