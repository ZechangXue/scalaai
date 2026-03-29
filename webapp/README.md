# DeepSurg-AI Web 应用

基于 FastAPI 的 Web 界面，提供视频分割、器械追踪和 LLM 问答功能。

## 快速开始

### 1. 启动服务

```bash
# 在项目根目录
cd webapp
python main.py
```

或者使用 uvicorn：

```bash
uvicorn webapp.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. 访问界面

打开浏览器访问：`http://localhost:8000`

## 功能流程

### 1. 上传文件

- **支持格式**：视频（MP4）或图像（JPG, PNG）
- **自动处理**：上传后自动开始分割，无需手动触发
- **文件存储**：
  - 视频 → `segmentation/video/`
  - 图像 → `segmentation/uploads/`

### 2. 视频追踪（仅视频）

**步骤：**
1. 等待分割完成（任务列表显示 ✅ 分割完成）
2. 点击任务，打开"选择器械位置"面板
3. 在第一帧图像上点击，选择 1-2 个器械位置（红色标记）
4. 点击"开始追踪"按钮
5. 等待追踪完成，查看结果视频

**输出位置：**
- 追踪结果视频：`tracking/results/{video_name}/tracking_results/{video_name}_tracked.mp4`

### 3. LLM 问答

**支持的问题类型：**

- **指定帧**：
  - "第一帧有几个血管可见"
  - "第100帧发生了什么"
  - "最后一帧的器械位置"

- **时间相关**：
  - "IMA 和 IMV 是否可见？"
  - "ureter是否可见"

- **智能选择**：
  - "IMA最清晰的帧"
  - "中间帧的血管状态"

**使用步骤：**
1. 确保视频已完成分割和追踪
2. 在右侧 Q&A 面板输入问题
3. 点击"提问"按钮
4. 查看 LLM 回答

**注意**：
- 首次提问会自动导出视频状态（可能需要几秒钟）
- 后续提问会使用已导出的状态，速度更快

## 项目结构

```
webapp/
├── main.py              # FastAPI 主应用
├── schemas.py           # Pydantic 数据模型
├── templates/
│   └── index.html       # 前端页面
└── static/
    ├── main.js          # 前端逻辑
    └── styles.css       # 样式文件
```

## API 端点

### 文件上传
- `POST /upload` - 上传视频或图像

### 任务管理
- `GET /jobs` - 获取所有任务列表
- `GET /jobs/{job_id}` - 获取单个任务详情

### 追踪功能
- `GET /first-frame/{job_id}` - 获取视频第一帧
- `POST /tracking` - 开始追踪

### LLM 问答
- `POST /llm/ask` - 提问

### 文件服务
- `GET /videos/{video_path}` - 提供视频文件服务
- `GET /static/{file_path}` - 静态文件服务

## 配置要求

### 环境变量

确保 `.env` 文件包含：

```env
OPENAI_API_KEY=your_api_key_here
```

### 依赖

主要依赖：
- `fastapi` - Web 框架
- `uvicorn` - ASGI 服务器
- `python-dotenv` - 环境变量管理

完整依赖见 `webapp/requirements.txt`

## 常见问题

### Q: 视频播放不了？
A: 确保追踪已完成，视频文件已生成。如果仍有问题，检查浏览器控制台的错误信息。

### Q: LLM 问答没有回答？
A: 检查：
1. `.env` 文件中的 `OPENAI_API_KEY` 是否正确
2. 视频是否已完成分割和追踪
3. 查看控制台是否有错误信息

### Q: 第一帧加载不出来？
A: 确保分割已完成。如果分割完成但仍无法加载，刷新任务列表重试。

## 技术说明

- **后端**：FastAPI + Python
- **前端**：原生 HTML + JavaScript（无框架）
- **任务处理**：FastAPI BackgroundTasks（异步处理）
- **文件存储**：本地文件系统

## 开发说明

### 修改端口

在 `webapp/main.py` 中修改：

```python
uvicorn.run(
    "main:app",
    host="0.0.0.0",
    port=8000  # 修改这里
)
```

### 调试模式

使用 `--reload` 参数启用自动重载：

```bash
uvicorn webapp.main:app --reload
```
