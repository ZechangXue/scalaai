"""
Windows：Uvicorn 默认使用 ProactorEventLoop；浏览器对 MP4 大量 Range(206) 并常提前断开连接时，
asyncio 可能在 _call_connection_lost 里对 socket shutdown 抛出 ConnectionResetError(10054) 并刷屏。

在创建事件循环之前 monkey-patch uvicorn 的 asyncio_loop_factory，使主进程使用 SelectorEventLoop，
通常可消除该现象。见：https://github.com/encode/uvicorn/issues/（Windows + Proactor 相关讨论）
"""
from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable


def patch_uvicorn_event_loop_if_win32() -> None:
    if sys.platform != "win32":
        return
    from uvicorn.loops import asyncio as uv_asyncio

    _orig = uv_asyncio.asyncio_loop_factory

    def asyncio_loop_factory(
        use_subprocess: bool = False,
    ) -> Callable[[], asyncio.AbstractEventLoop]:
        if sys.platform == "win32" and not use_subprocess:
            return asyncio.SelectorEventLoop
        return _orig(use_subprocess)

    uv_asyncio.asyncio_loop_factory = asyncio_loop_factory
