# DeepSurg-AI / SCALA Web 启动说明

本文说明三个常用启动脚本各自对应的**默认首页**与**推荐访问地址**，并给出从零运行的一步步流程。

---

## 三个脚本分别打开哪个网页

| 脚本 | 监听地址 | 打开哪个网页（在浏览器里输入） |
|------|-----------|--------------------------------|
| `webapp/main.py` | `0.0.0.0:8000` | **主应用首页**：<http://127.0.0.1:8000/>；训练界面：<http://127.0.0.1:8000/training> |
| `run_demo.py`（项目根目录）或 `webapp/main_demo.py` | `0.0.0.0:8000` | **极简 Demo 页**（推荐）：<http://127.0.0.1:8000/demo>；与主应用相同，仍可使用 <http://127.0.0.1:8000/> 与 `/training` |
| `webapp/calot_vlm_app.py` | `0.0.0.0:8010` | **独立 Calot VLM 界面**：<http://127.0.0.1:8010/>（注意端口是 **8010**，与上面两个不同） |

说明：

- `main_demo.py` 与根目录的 `run_demo.py` 加载的是**同一个** FastAPI 应用（在 `main.py` 的 `app` 上挂载了 `/demo`），任选其一即可；不要同时占用 8000 端口。
- 若在远程服务器（如 AWS）上运行，把 `127.0.0.1` 换成服务器公网 IP 或域名，并确保安全组/防火墙已放行对应端口。

---

## 使用流程（一步步）

### 1. 准备环境（首次或新机器）

1. 进入项目根目录（本仓库中即包含 `webapp/`、`run_demo.py` 的目录）。
2. 创建并激活虚拟环境（若已有 `.venv` 可跳过创建）：
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. 安装依赖（按你项目实际要求执行，例如）：
   ```bash
   pip install -r requirements.txt
   ```
   若无可用的 `requirements.txt`，请按项目文档或现有环境安装 FastAPI、uvicorn、torch 等。

### 2. 启动方式 A：完整主应用（`main.py`）

适用于：需要完整 DeepSurg-AI Web（上传、任务、LLM、分割等主流程）。

1. 激活虚拟环境：`source .venv/bin/activate`
2. 进入 `webapp` 目录：`cd webapp`
3. 启动：`python3 main.py`
4. 浏览器打开：<http://127.0.0.1:8000/>  
   需要训练相关页面时打开：<http://127.0.0.1:8000/training>

### 3. 启动方式 B：带 `/demo` 的演示入口（`run_demo.py` 或 `main_demo.py`）

适用于：使用文档中描述的「极简上传 + Calot 单阶段评估」等 Demo（页面路径为 `/demo`）。

**从项目根目录启动（推荐，避免包路径问题）：**

1. `source .venv/bin/activate`
2. `cd` 到项目根目录（与 `run_demo.py` 同级）
3. `python3 run_demo.py`
4. 浏览器打开：<http://127.0.0.1:8000/demo>

**或在 `webapp` 目录下：**

1. `source ../.venv/bin/activate`（或先 `cd` 到根目录再 `source .venv/bin/activate`）
2. `cd webapp`
3. `python3 main_demo.py`
4. 同样打开：<http://127.0.0.1:8000/demo>

可选：若希望终端打印每条 HTTP 访问日志（默认关闭，避免长视频 Range 请求刷屏），可先设置：

```bash
export SCALA_UVICORN_ACCESS_LOG=1
```

再运行上述命令。

### 4. 启动方式 C：独立 Calot VLM 应用（`calot_vlm_app.py`）

适用于：仅使用 **Standalone VLM-only Calot** 检测流程，与主站 **8010** 端口分离。

1. `source .venv/bin/activate`
2. `cd webapp`
3. `python3 calot_vlm_app.py`
4. 浏览器打开：<http://127.0.0.1:8010/>（不是 8000）

### 5. 常见注意点

- **端口冲突**：`main.py`、`run_demo.py`、`main_demo.py` 都使用 **8000**；`calot_vlm_app.py` 使用 **8010**。同一台机器上同时开「主应用」和「Calot VLM 独立站」时，请分别用 8000 与 8010，不要重复启动两个 8000 服务。
- **停止服务**：在运行脚本的终端中按 `Ctrl+C`。

---

## 等价命令（可选）

若已熟悉 uvicorn，也可在激活虚拟环境后从项目根目录执行：

```bash
# 完整主应用（与在 webapp 下执行 main.py 等价，需注意工作目录与模块路径）
uvicorn webapp.main:app --host 0.0.0.0 --port 8000

# 带 /demo 的应用
uvicorn webapp.main_demo:app --host 0.0.0.0 --port 8000

# Calot VLM 独立应用
uvicorn webapp.calot_vlm_app:app --host 0.0.0.0 --port 8010
```

---

文档生成自当前仓库布局；若端口或路由有改动，请以代码中的 `uvicorn.run(...)` 与 `@app.get(...)` 为准。
