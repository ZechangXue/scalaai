"""
DeepSurg-AI Web 应用主入口
使用 FastAPI 提供简单的 Web UI
"""
import os
import sys
import uuid
import json
import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, Form, BackgroundTasks, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from webapp.schemas import (
    JobStatus, JobListResponse, UploadResponse,
    QuestionRequest, QuestionResponse
)

# Import API modules
import segmentation.api as seg_api
import llm.api as llm_api
from llm.config import LLMConfig

# ==================== 应用初始化 ====================

app = FastAPI(
    title="DeepSurg-AI Web Interface",
    description="简单的 Web 界面用于演示分割、追踪和 LLM 功能",
    version="1.0.0"
)

# Import and include training routes
try:
    from webapp.routes import training_routes
    app.include_router(training_routes.router)
    print("[Startup] Training routes loaded successfully")
except Exception as e:
    print(f"[Startup] Warning: Failed to load training routes: {e}")

# VLM API for clip analysis
try:
    from webapp.vlm_api import analyze_clip_with_openai, select_key_clips_with_openai
    VLM_AVAILABLE = True
except Exception as e:
    VLM_AVAILABLE = False
    print(f"[Startup] VLM disabled: {e}")

# ==================== 模型预加载 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时预加载模型"""
    print("\n" + "="*80)
    print("Starting DeepSurg-AI Web Application")
    print("="*80)
    
    # 预加载分割模型
    try:
        print("\n[Startup] Preloading segmentation model...")
        seg_api.load_segmentation_model()
        print("[Startup] ✓ Segmentation model preloaded successfully")
    except Exception as e:
        print(f"[Startup] ⚠ Warning: Failed to preload segmentation model: {e}")
        print("[Startup] Model will be loaded on first use (slower)")
    
    print("="*80 + "\n")

# 挂载静态文件
WEBAPP_DIR = Path(__file__).parent
BASE_DIR = WEBAPP_DIR.parent
app.mount("/static", StaticFiles(directory=str(WEBAPP_DIR / "static")), name="static")

# 挂载 LLM outputs 目录（用于 phase data）
# 必须在启动时创建目录并始终挂载：若仅当目录「已存在」才 mount，首次部署 EC2 时
# 目录尚未创建会导致永远不挂载，/llm/outputs/*.json 永久 404，Demo 会一直轮询失败。
LLM_OUTPUTS_DIR = BASE_DIR / "llm" / "outputs"
LLM_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/llm/outputs", StaticFiles(directory=str(LLM_OUTPUTS_DIR)), name="llm_outputs")

# 模板
templates = Jinja2Templates(directory=str(WEBAPP_DIR / "templates"))

# 上传目录
UPLOADS_DIR = WEBAPP_DIR / "uploads"
VIDEOS_DIR = UPLOADS_DIR / "videos"
IMAGES_DIR = UPLOADS_DIR / "images"

for dir_path in [UPLOADS_DIR, VIDEOS_DIR, IMAGES_DIR]:
    dir_path.mkdir(exist_ok=True)

# ==================== 任务管理 ====================

# 全局任务存储（生产环境应使用数据库）
jobs: Dict[str, JobStatus] = {}

# JSON状态文件缓存（用于语音对话优化）
# key: job_id, value: video_state dict
video_state_cache: Dict[str, Dict] = {}


def create_job(filename: str, file_type: str, use_cv_assist: bool = True) -> JobStatus:
    """创建新任务"""
    job_id = str(uuid.uuid4())
    job = JobStatus(
        job_id=job_id,
        filename=filename,
        type=file_type,
        status='queued',
        created_at=datetime.now().isoformat(),
        use_cv_assist=use_cv_assist,
    )
    jobs[job_id] = job
    return job


def _parse_bool_form(value: Optional[str], default: bool = True) -> bool:
    if value is None or value == '':
        return default
    return str(value).lower() not in ('false', '0', 'no', 'off')


def _existing_state_matches(state_file: Path, use_cv_assist: bool) -> bool:
    """已有 state JSON 是否与本次「完整 CV / 仅阶段」选项一致。"""
    if not state_file.exists():
        return False
    want_profile = 'full' if use_cv_assist else 'phase_only'
    try:
        with open(state_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        got = data.get('export_profile')
        if got == 'phase_only_raw':
            return False
        if got == want_profile:
            return True
        if got is None:
            frames = data.get('frames') or []
            if not frames:
                return False
            tissues = frames[0].get('tissues')
            has_tissues = isinstance(tissues, dict) and len(tissues) > 0
            if want_profile == 'full':
                return has_tissues
            return not has_tissues
        return False
    except Exception:
        return False


def finalize_state_file_after_export(state_file: Path, use_cv_assist: bool) -> None:
    """export_video_state 写入磁盘后：完整 CV 走 analyze_video_phases；仅 phase 则 analyze + strip。"""
    if use_cv_assist:
        from webapp.phase_analyzer import analyze_video_phases
        analyze_video_phases(state_file)
    else:
        from webapp.phase_analyzer import PhaseAnalyzer, strip_to_phase_timeline
        from llm.state_exporter_optimized import NumpyEncoder
        with open(state_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        data = PhaseAnalyzer().analyze_phases(data)
        data = strip_to_phase_timeline(data)
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)


# ==================== 辅助函数 ====================



# ==================== 后台任务 ====================

async def preload_llm_data(job_id: str, video_name: str, use_cv_assist: bool = True):
    """
    预加载LLM所需的数据（在后台异步执行，不阻塞）
    1. 导出视频状态JSON文件（完整 CV 或仅 phase 所需最小特征 → 再压成阶段时间轴）
    2. 预提取关键帧（第一帧、中间帧、最后一帧，以及清晰度最高的几帧）
    """
    try:
        print(f"[LLM Preload] Starting preload for job {job_id}, video {video_name}, use_cv_assist={use_cv_assist}")
        loop = asyncio.get_event_loop()
        
        base_dir = Path(__file__).parent.parent
        state_file = base_dir / "llm" / "outputs" / f"{video_name}_state.json"
        
        force_regenerate = False
        need_export = True
        if state_file.exists() and _existing_state_matches(state_file, use_cv_assist) and not force_regenerate:
            need_export = False
            print(f"[LLM Preload] Reusing existing state file (profile matches): {state_file.name}")
        
        if need_export:
            if state_file.exists():
                try:
                    state_file.unlink()
                except OSError as e:
                    print(f"[LLM Preload] Could not remove stale state file: {e}")
            
            print(f"[LLM Preload] Exporting video state for {video_name}...")
            seg_file = base_dir / "segmentation" / "demo_outputs" / "vessel_predictions" / "predictions.npz"
            fps = 15.0
            if seg_file.exists():
                try:
                    import numpy as np
                    seg_data = np.load(seg_file, allow_pickle=True)
                    if 'fps' in seg_data:
                        fps = float(seg_data['fps'])
                        print(f"[LLM Preload] Using FPS from segmentation: {fps}")
                except Exception as e:
                    print(f"[LLM Preload] Could not read FPS from segmentation file: {e}")
            
            export_result = await loop.run_in_executor(
                None,
                lambda: llm_api.export_video_state(
                    video_name=video_name,
                    fps=fps,
                    sampling_interval=1.0,
                    enable_events=True,
                    clear_cache=False,
                    use_cv_assist=use_cv_assist,
                )
            )
            
            if not export_result.get('success'):
                print(f"[LLM Preload] State export failed: {export_result.get('error')}")
                return
            
            state_file = Path(export_result['state_file'])
            print(f"[LLM Preload] State exported successfully: {export_result['state_file']}")
            
            try:
                print(f"[Phase Analyzer] Finalizing state file {state_file.name} (use_cv_assist={use_cv_assist})...")
                await loop.run_in_executor(
                    None,
                    lambda: finalize_state_file_after_export(state_file, use_cv_assist)
                )
                print(f"[Phase Analyzer] Finalize complete")
            except Exception as phase_error:
                print(f"[Phase Analyzer] Warning: Finalize failed: {phase_error}")
        
        # 2. 预提取关键帧（在线程池中执行）
        if state_file.exists():
            await loop.run_in_executor(
                None,
                lambda: _preload_key_frames(video_name, state_file)
            )
        
        print(f"[LLM Preload] Preload completed for job {job_id}")

        if job_id in jobs:
            try:
                j = jobs[job_id]
                if hasattr(j, "model_copy"):
                    jobs[job_id] = j.model_copy(update={"state_json_ready": True})
                else:
                    jobs[job_id] = j.copy(update={"state_json_ready": True})
            except Exception as e:
                print(f"[LLM Preload] Could not set state_json_ready on job: {e}")
        
    except Exception as e:
        print(f"[LLM Preload] Error during preload: {e}")
        import traceback
        traceback.print_exc()


def _preload_key_frames(video_name: str, state_file: Path):
    """
    预提取关键帧（同步函数，在线程池中执行）
    提取：第一帧、中间帧、最后一帧，以及清晰度最高的3帧
    """
    try:
        # 加载状态文件
        with open(state_file, 'r', encoding='utf-8') as f:
            video_state = json.load(f)
        
        frames = video_state.get('frames', [])
        if not frames:
            print(f"[LLM Preload] No frames in state file, skipping frame preload")
            return
        
        total_frames = video_state.get('total_frames', 0)
        fps = video_state.get('fps', 15.0)
        
        # 确定要提取的帧索引
        frame_indices_to_extract = []
        
        # 第一帧
        if total_frames > 0:
            frame_indices_to_extract.append(0)
        
        # 中间帧
        if total_frames > 1:
            frame_indices_to_extract.append(total_frames // 2)
        
        # 最后一帧
        if total_frames > 1:
            frame_indices_to_extract.append(total_frames - 1)
        
        # 清晰度最高的3帧（从采样帧中选择）
        if frames:
            sorted_frames = sorted(frames, key=lambda f: f.get('clarity_score', 0), reverse=True)
            for frame_data in sorted_frames[:3]:
                frame_idx = frame_data.get('frame_idx')
                if frame_idx is not None and frame_idx not in frame_indices_to_extract:
                    frame_indices_to_extract.append(frame_idx)
        
        # 去重并排序
        frame_indices_to_extract = sorted(set(frame_indices_to_extract))
        
        print(f"[LLM Preload] Pre-extracting {len(frame_indices_to_extract)} key frames: {frame_indices_to_extract}")
        
        # 初始化FrameSelector
        from llm.frame_selector import FrameSelector
        selector = FrameSelector()
        
        # 确定基础路径
        llm_dir = Path(__file__).parent.parent / "llm"
        base_dir = llm_dir.parent
        cache_dir = base_dir / LLMConfig.CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 确定视频源路径（从分割输出目录）
        segmented_video = base_dir / "segmentation" / "demo_outputs" / f"{video_name}.mp4"
        frames_dir = base_dir / "segmentation" / "demo_outputs" / "sample_frames"
        
        # 获取视频的实际帧数（用于验证frame_idx是否有效）
        video_actual_frames = None
        if segmented_video.exists():
            import cv2
            cap = cv2.VideoCapture(str(segmented_video))
            if cap.isOpened():
                video_actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
        
        # 提取每一帧
        extracted_count = 0
        for frame_idx in frame_indices_to_extract:
            # 检查frame_idx是否在视频的有效范围内
            if video_actual_frames is not None and frame_idx >= video_actual_frames:
                print(f"[LLM Preload] Skipping frame {frame_idx} (exceeds video frame count: {video_actual_frames})")
                continue
            
            frame_image_path = cache_dir / f"{video_name}_frame_{frame_idx}.jpg"
            
            # 如果已存在，跳过
            if frame_image_path.exists():
                continue
            
            # 尝试提取
            success = False
            if segmented_video.exists():
                success = selector.extract_frame_image(segmented_video, frame_idx, frame_image_path)
            elif frames_dir.exists():
                success = selector.extract_frame_image(frames_dir, frame_idx, frame_image_path)
            
            if success:
                extracted_count += 1
                print(f"[LLM Preload] Extracted frame {frame_idx}")
            else:
                print(f"[LLM Preload] Failed to extract frame {frame_idx}")
        
        print(f"[LLM Preload] Pre-extracted {extracted_count}/{len(frame_indices_to_extract)} frames")
        
    except Exception as e:
        print(f"[LLM Preload] Error preloading frames: {e}")
        import traceback
        traceback.print_exc()


async def run_segmentation_background(job_id: str, file_path: str, file_type: str):
    """后台运行分割"""
    progress_task = None
    try:
        jobs[job_id].status = 'segmentation_running'
        jobs[job_id].segmentation_progress = 0
        
        # 启动进度监控任务（在后台运行）
        progress_task = asyncio.create_task(monitor_segmentation_progress(job_id, file_path, file_type))
        
        # 在线程池中运行同步的分割函数，避免阻塞事件循环
        loop = asyncio.get_event_loop()
        
        if file_type == 'video':
            # 视频分割（在线程池中运行）
            result = await loop.run_in_executor(
                None,
                lambda: seg_api.run_video_segmentation(
                    video_path=file_path,
                    output_dir=str(Path(__file__).parent.parent / 'segmentation' / 'demo_outputs'),
                    fps=10,  # 每秒10帧（输出视频帧率）
                    save_sample_frames=True
                )
            )
        else:
            # 图像分割（在线程池中运行）
            result = await loop.run_in_executor(
                None,
                lambda: seg_api.run_image_segmentation(
                    image_path=file_path,
                    output_dir=str(Path(__file__).parent.parent / 'segmentation' / 'demo_outputs' / 'web_results'),
                    save_masks=True,
                    save_overlays=True
                )
            )
        
        # 停止进度监控
        if progress_task:
            progress_task.cancel()
            try:
                await progress_task
            except asyncio.CancelledError:
                pass
        jobs[job_id].segmentation_progress = 100
        
        if result['success']:
            jobs[job_id].status = 'segmentation_done'
            jobs[job_id].segmentation_complete = True
            
            if file_type == 'video':
                # 统一约定：视频分割结果始终写入 segmentation/demo_outputs/{video_name}_demo.mp4
                base_dir = Path(__file__).parent.parent
                video_name = Path(file_path).stem
                demo_rel_path = Path("segmentation") / "demo_outputs" / f"{video_name}_demo.mp4"
                demo_abs_path = base_dir / demo_rel_path

                if demo_abs_path.exists():
                    jobs[job_id].segmented_video = f"/videos/{demo_rel_path.as_posix()}"
                    print(f"[Job {job_id}] Set segmented_video to: {jobs[job_id].segmented_video}")
                    print(f"[Job {job_id}] Video file exists: {demo_abs_path.exists()}, size: {demo_abs_path.stat().st_size if demo_abs_path.exists() else 0} bytes")
                else:
                    print(f"[Warning] Expected demo video not found: {demo_abs_path}")
                    jobs[job_id].segmented_video = None
                
                # 对于视频，直接从分割后的视频中提取第一帧
                output_video_abs = result.get('output_video')
                if output_video_abs and os.path.exists(output_video_abs):
                    first_frame_path = str(WEBAPP_DIR / f"static/temp/{job_id}_frame0.jpg")
                    os.makedirs(os.path.dirname(first_frame_path), exist_ok=True)
                    
                    # 使用 OpenCV 提取第一帧
                    import cv2
                    cap = cv2.VideoCapture(output_video_abs)
                    ret, frame = cap.read()
                    if ret:
                        cv2.imwrite(first_frame_path, frame)
                        jobs[job_id].first_frame_path = f"/static/temp/{job_id}_frame0.jpg"
                    cap.release()
                    
                    # 分割完成后直接生成 JSON（不阻塞，异步执行）
                    video_name = result['video_name']
                    use_cv = getattr(jobs[job_id], 'use_cv_assist', True)
                    asyncio.create_task(preload_llm_data(job_id, video_name, use_cv))
            else:
                # 图像分割：将绝对路径转换为相对URL（类似视频处理）
                base_dir = Path(__file__).parent.parent
                mask_image = result.get('mask_image')
                overlay_image = result.get('overlay_image')
                
                # 转换mask_image路径
                if mask_image:
                    try:
                        mask_path = Path(mask_image)
                        if mask_path.is_absolute() and mask_path.exists():
                            mask_rel_path = mask_path.relative_to(base_dir)
                            jobs[job_id].mask_image = f"/images/{mask_rel_path.as_posix()}"
                        else:
                            jobs[job_id].mask_image = mask_image
                    except (ValueError, AttributeError) as e:
                        print(f"[Warning] Cannot convert mask_image path: {mask_image}, error: {e}")
                        jobs[job_id].mask_image = mask_image
                
                # 转换overlay_image路径
                if overlay_image:
                    try:
                        overlay_path = Path(overlay_image)
                        if overlay_path.is_absolute() and overlay_path.exists():
                            overlay_rel_path = overlay_path.relative_to(base_dir)
                            jobs[job_id].overlay_image = f"/images/{overlay_rel_path.as_posix()}"
                        else:
                            jobs[job_id].overlay_image = overlay_image
                    except (ValueError, AttributeError) as e:
                        print(f"[Warning] Cannot convert overlay_image path: {overlay_image}, error: {e}")
                        jobs[job_id].overlay_image = overlay_image
        else:
            jobs[job_id].status = 'error'
            jobs[job_id].error_message = result.get('error', 'Unknown error')
            
    except Exception as e:
        jobs[job_id].status = 'error'
        jobs[job_id].error_message = str(e)
        if progress_task:
            progress_task.cancel()
    finally:
        if jobs[job_id].status == 'segmentation_done':
            jobs[job_id].segmentation_progress = 100


async def monitor_segmentation_progress(job_id: str, file_path: str, file_type: str):
    """监控分割进度 - 检查文件修改时间和大小稳定性"""
    try:
        output_dir = Path(__file__).parent.parent / 'segmentation' / 'demo_outputs'
        if file_type == 'image':
            output_dir = output_dir / 'web_results'
        
        video_name = Path(file_path).stem
        progress = 0
        start_time = time.time()  # 任务开始时间
        last_size = 0
        stable_count = 0
        
        while progress < 95:
            await asyncio.sleep(2)  # 每2秒检查一次
            
            if job_id not in jobs or jobs[job_id].status != 'segmentation_running':
                break
                
            if file_type == 'video':
                output_video = output_dir / f"{video_name}_demo.mp4"
                
                if output_video.exists():
                    # 文件存在，检查是否是本次处理的结果
                    file_mtime = output_video.stat().st_mtime
                    current_time = time.time()
                    file_age = current_time - file_mtime  # 文件年龄（秒）
                    
                    # 如果文件是在任务开始后创建的（或最近5分钟内），才认为是本次处理的
                    if file_mtime >= start_time - 300:  # 允许5分钟误差
                        current_size = output_video.stat().st_size
                        
                        if current_size > 0:
                            # 检查文件大小是否稳定（连续3次检查大小不变）
                            if current_size == last_size:
                                stable_count += 1
                                if stable_count >= 3:
                                    # 文件大小稳定，处理完成
                                    progress = 90
                                else:
                                    # 文件大小刚稳定，进度85-90%
                                    progress = min(90, 85 + stable_count * 2)
                            else:
                                # 文件大小在变化，说明还在生成
                                stable_count = 0
                                progress = 85  # 正在生成视频
                            
                            last_size = current_size
                        else:
                            # 文件存在但大小为0，可能是残留
                            progress = min(85, progress + 2)
                    else:
                        # 文件太旧，是残留文件，忽略
                        progress = min(85, progress + 2)
                else:
                    # 文件不存在，使用时间估算
                    elapsed = time.time() - start_time
                    # 前30秒：0-30%，之后缓慢增长到85%
                    if elapsed < 30:
                        progress = min(30, int(elapsed))
                    else:
                        progress = min(85, 30 + int((elapsed - 30) / 2))
            else:
                # 图像分割：检查输出文件
                overlay = output_dir / 'overlays' / f"{video_name}.png"
                mask = output_dir / 'masks' / f"{video_name}.png"
                if overlay.exists() or mask.exists():
                    progress = 90
                else:
                    elapsed = time.time() - start_time
                    progress = min(85, int(elapsed * 10))
            
            if job_id in jobs:
                jobs[job_id].segmentation_progress = progress
                    
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"[Progress] Error: {e}")


# ==================== VLM API ====================

@app.post("/api/vlm/analyze-clip")
async def vlm_analyze_clip(request: Request):
    """
    Analyze surgical video clip using OpenAI GPT-4o vision.
    Body: { frames: [base64...], timestamps: [float...], metadata: {...} }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        frames = body.get("frames", [])
        timestamps = body.get("timestamps", [])
        metadata = body.get("metadata", {})
        if not frames or not timestamps:
            raise HTTPException(status_code=400, detail="frames and timestamps required")
        if len(frames) != len(timestamps):
            raise HTTPException(status_code=400, detail="frames and timestamps length mismatch")
        # 后台日志：记录调用的片段信息
        ts_range = f"{timestamps[0]:.1f}s - {timestamps[-1]:.1f}s" if timestamps else "n/a"
        phase_id = metadata.get("phase_id", "?")
        moment_type = metadata.get("type", "?")
        reason = metadata.get("reason", "")[:60]
        if metadata.get("pipeline_mode") == "vlm_first":
            from webapp.vlm_api import analyze_clip_vlm_first
            result = analyze_clip_vlm_first(frames, timestamps, metadata)
        else:
            result = analyze_clip_with_openai(frames, timestamps, metadata)
        tokens = result.get("tokens_used", 0)
        print(f"[VLM] 分析片段: phase={phase_id} type={moment_type} "
              f"时间范围={ts_range} 帧数={len(frames)} reason={reason} tokens={tokens}")
        return result
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/select-key-clips")
async def vlm_select_key_clips(request: Request):
    """
    Select key clips from candidates using VLM.
    Body: { clips: [{ clip_id, start_t, end_t, t_center, frame_base64 }], phase_id, phase_objective, max_key_clips }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        clips = body.get("clips", [])
        phase_id = body.get("phase_id", "Preparation")
        phase_objective = body.get("phase_objective", {})
        max_key_clips = min(10, max(1, int(body.get("max_key_clips", 5))))
        gap_filler = body.get("gap_filler", False)
        role_taxonomy = body.get("role_taxonomy")
        coverage_floor = body.get("coverage_floor")
        gap_priority_roles = body.get("gap_priority_roles")
        if not clips:
            return {"selected": [], "tokens_used": 0}
        result = select_key_clips_with_openai(
            clips, phase_id, phase_objective, max_key_clips,
            gap_filler=gap_filler,
            role_taxonomy=role_taxonomy,
            coverage_floor=coverage_floor,
            gap_priority_roles=gap_priority_roles,
        )
        print(f"[VLM] Select key clips: phase={phase_id} candidates={len(clips)} selected={len(result.get('selected', []))} tokens={result.get('tokens_used', 0)}")
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/suggest-final-cvs-subwindow")
async def vlm_suggest_final_cvs_subwindow(request: Request):
    """
    VLM chooses best contiguous CVS judgment sub-window inside the fixed last-15s outer window.
    Body: { frames: [base64...], timestamps: [float...], outer_start_ts, outer_end_ts }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        frames = body.get("frames", [])
        timestamps = [float(t) for t in body.get("timestamps", [])]
        outer_start_ts = float(body.get("outer_start_ts", 0))
        outer_end_ts = float(body.get("outer_end_ts", 0))
        if not frames:
            raise HTTPException(status_code=400, detail="frames required")
        from webapp.vlm_api import suggest_final_cvs_subwindow

        result = suggest_final_cvs_subwindow(frames, timestamps, outer_start_ts, outer_end_ts)
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/suggest-two-final-cvs-subwindows")
async def vlm_suggest_two_final_cvs_subwindows(request: Request):
    """
    VLM chooses two CVS judgment sub-windows inside the fixed last-15s outer window.
    Body: { frames: [base64...], timestamps: [float...], outer_start_ts, outer_end_ts }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        frames = body.get("frames", [])
        timestamps = [float(t) for t in body.get("timestamps", [])]
        outer_start_ts = float(body.get("outer_start_ts", 0))
        outer_end_ts = float(body.get("outer_end_ts", 0))
        if not frames:
            raise HTTPException(status_code=400, detail="frames required")
        from webapp.vlm_api import suggest_two_final_cvs_subwindows

        result = suggest_two_final_cvs_subwindows(frames, timestamps, outer_start_ts, outer_end_ts)
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/suggest-clip-window")
async def vlm_suggest_clip_window(request: Request):
    """
    VLM suggests optimal clip window around a key frame.
    Body: { frame_base64, t_center, role, phase_id, phase_start_ts, phase_end_ts }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        frame = body.get("frame_base64")
        t_center = float(body.get("t_center", 0))
        role = body.get("role", "transition")
        phase_id = body.get("phase_id", "Preparation")
        phase_start_ts = float(body.get("phase_start_ts", 0))
        phase_end_ts = float(body.get("phase_end_ts", 60))
        if not frame:
            raise HTTPException(status_code=400, detail="frame_base64 required")
        from webapp.vlm_api import suggest_clip_window
        result = suggest_clip_window(frame, t_center, role, phase_id, phase_start_ts, phase_end_ts)
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/analyze-final-cvs")
async def vlm_analyze_final_cvs(request: Request):
    """
    Dedicated final CVS analysis for last 15s of CTD phase.
    Body: { frames: [base64...], timestamps: [float...], phase_end_ts, window_start_ts }
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        frames = body.get("frames", [])
        timestamps = body.get("timestamps", [])
        phase_end_ts = body.get("phase_end_ts", 0)
        window_start_ts = body.get("window_start_ts", 0)
        if not frames or not timestamps:
            raise HTTPException(status_code=400, detail="frames and timestamps required")
        from webapp.vlm_api import analyze_final_cvs
        result = analyze_final_cvs(frames, timestamps, phase_end_ts, window_start_ts)
        print(f"[VLM] Final CVS: {result.get('cvs_status')} conf={result.get('confidence')} tokens={result.get('tokens_used', 0)}")
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/synthesize-phase-display-metrics")
async def vlm_synthesize_phase_display_metrics(request: Request):
    """
    Second-pass text LLM: given per-clip analysis summaries + aggregate hints, return final display scores.
    Body: JSON object (phase_id, clips[], aggregated{}, dedicated_cvs?, ...)
    """
    if not VLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="VLM not available")
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON object required")
        from webapp.vlm_api import synthesize_phase_display_metrics

        result = synthesize_phase_display_metrics(body)
        return result
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/log-phase-tokens")
async def vlm_log_phase_tokens(request: Request):
    """
    Log total token consumption for a completed phase analysis.
    Called by frontend after scorePhaseWithAI finishes.
    Body: { phase_id, phase_name, total_tokens }
    """
    try:
        body = await request.json()
        phase_id = body.get("phase_id", "?")
        phase_name = body.get("phase_name") or phase_id
        total_tokens = body.get("total_tokens", 0)
        if total_tokens > 0:
            print(f"[VLM] Phase 分析完成: {phase_name} 总 tokens={total_tokens}")
        return {"ok": True}
    except Exception:
        return {"ok": False}


# ==================== 路由 ====================

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页"""
    return templates.TemplateResponse(request, "index.html")


@app.get("/training", response_class=HTMLResponse)
async def training_interface(request: Request):
    """Training系统主界面"""
    return templates.TemplateResponse(request, "training.html")


@app.post("/upload", response_model=UploadResponse)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    use_cv_assist: Optional[str] = Form(None),
):
    """
    上传视频或图像
    自动在后台运行分割。
    use_cv_assist：视频任务有效；true=生成完整 CV state JSON，false=仅阶段时间轴（快速、小文件）。
    """
    try:
        # 检查文件类型
        filename = file.filename
        ext = Path(filename).suffix.lower()
        
        if ext in ['.mp4', '.avi', '.mov', '.mkv']:
            file_type = 'video'
            save_dir = VIDEOS_DIR
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            file_type = 'image'
            save_dir = IMAGES_DIR
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
        
        # 保存文件
        file_path = save_dir / filename
        with open(file_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        cv_assist = _parse_bool_form(use_cv_assist, True)
        # 图像任务不生成 state JSON，选项仅用于与视频一致
        job = create_job(filename, file_type, use_cv_assist=cv_assist)
        
        # 启动后台分割
        background_tasks.add_task(
            run_segmentation_background,
            job.job_id,
            str(file_path),
            file_type
        )
        
        return UploadResponse(
            success=True,
            job_id=job.job_id,
            message=f"File uploaded successfully, segmentation task started",
            filename=filename,
            type=file_type
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/jobs", response_model=JobListResponse)
async def list_jobs():
    """获取所有任务"""
    return JobListResponse(jobs=list(jobs.values()))


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str):
    """获取单个任务状态"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/images/{image_path:path}")
async def serve_image(image_path: str):
    """
    提供图片文件服务
    支持LLM缓存中的帧图片
    """
    try:
        base_dir = Path(__file__).parent.parent
        
        # 构建完整路径（image_path 已经是相对路径，如 "llm/cache/xxx.jpg"）
        image_file = base_dir / image_path
        
        # 验证路径在项目目录内（安全）
        try:
            resolved_image = image_file.resolve()
            resolved_base = base_dir.resolve()
            resolved_image.relative_to(resolved_base)
        except ValueError:
            print(f"[Image Serve] Access denied: {image_path} is outside project directory")
            raise HTTPException(status_code=403, detail="Access denied: path outside project directory")
        
        # 调试信息
        print(f"[Image Serve] Requested: {image_path}")
        print(f"[Image Serve] Full path: {image_file}")
        print(f"[Image Serve] Exists: {image_file.exists()}")
        
        if image_file.exists() and image_file.is_file():
            # 根据文件扩展名确定媒体类型
            ext = image_file.suffix.lower()
            media_type_map = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.bmp': 'image/bmp'
            }
            media_type = media_type_map.get(ext, 'image/jpeg')
            
            return FileResponse(
                path=str(image_file),
                media_type=media_type
            )
        
        # 如果文件不存在，列出可能的文件
        cache_dir = base_dir / "llm" / "cache"
        if cache_dir.exists():
            files = list(cache_dir.glob("*.jpg"))
            print(f"[Image Serve] Available files in cache: {[f.name for f in files[:5]]}")
        
        raise HTTPException(status_code=404, detail=f"Image not found: {image_path}")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[Image Serve] Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/videos/{video_path:path}")
async def serve_video(video_path: str):
    """
    提供视频文件服务
    将相对路径转换为可访问的 URL
    支持路径格式：
    - tracking/results/{video_name}/tracking_results/{video_name}_tracked.mp4
    - segmentation/demo_outputs/{video_name}_demo.mp4
    """
    try:
        base_dir = Path(__file__).parent.parent
        
        # 构建完整路径（video_path 已经是相对于项目根目录的路径）
        video_file = base_dir / video_path
        
        # 验证路径在项目目录内（安全）
        try:
            video_file.resolve().relative_to(base_dir.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied: path outside project directory")
        
        if video_file.exists() and video_file.is_file():
            return FileResponse(
                path=str(video_file),
                media_type="video/mp4",
                headers={"Accept-Ranges": "bytes"}
            )
        
        raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/first-frame/{job_id}")
async def get_first_frame(job_id: str):
    """获取视频第一帧（用于预览）"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job.type != 'video':
        raise HTTPException(status_code=400, detail="Only video jobs support this feature")
    
    if not job.segmentation_complete:
        raise HTTPException(status_code=400, detail="Segmentation not completed")
    
    # 如果已有第一帧路径，直接返回
    if job.first_frame_path:
        frame_full_path = WEBAPP_DIR / job.first_frame_path.lstrip('/')
        if frame_full_path.exists():
            return {"frame_path": job.first_frame_path}
    
    # 如果没有第一帧，尝试从视频中提取
    # segmented_video 可能是相对路径，需要转换为绝对路径
    if job.segmented_video:
        base_dir = Path(__file__).parent.parent
        # 如果是相对路径（以 /videos/ 开头），转换为绝对路径
        if job.segmented_video.startswith('/videos/'):
            video_abs_path = base_dir / job.segmented_video.lstrip('/')
        else:
            video_abs_path = Path(job.segmented_video)
        
        if video_abs_path.exists():
            first_frame_path = str(WEBAPP_DIR / f"static/temp/{job_id}_frame0.jpg")
            os.makedirs(os.path.dirname(first_frame_path), exist_ok=True)
            
            # 使用 OpenCV 提取第一帧
            import cv2
            cap = cv2.VideoCapture(str(video_abs_path))
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(first_frame_path, frame)
            job.first_frame_path = f"/static/temp/{job_id}_frame0.jpg"
            cap.release()
            return {"frame_path": job.first_frame_path}
        cap.release()
    
    raise HTTPException(status_code=404, detail="First frame not found, please ensure segmentation is completed")




@app.post("/llm/preload", response_model=Dict)
async def preload_video_state(request: QuestionRequest):
    """
    预加载视频状态JSON（用于语音对话优化）
    在开始语音对话前调用，一次性加载JSON到缓存
    """
    try:
        job_id = request.job_id
        
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")
        
        job = jobs[job_id]
        
        if not job.segmentation_complete:
            raise HTTPException(status_code=400, detail="Segmentation not completed")
        
        # 如果已经缓存，直接返回
        if job_id in video_state_cache:
            return {
                'success': True,
                'message': 'Video state already cached',
                'cached': True
            }
        
        # 获取视频名称
        if job.segmented_video:
            if job.segmented_video.startswith('/videos/'):
                video_name = Path(job.segmented_video).stem
            else:
                video_name = Path(job.segmented_video).stem
        else:
            video_name = None
        
        if not video_name:
            raise HTTPException(status_code=400, detail="Cannot determine video name")
        
        # 确定state文件路径
        base_dir = Path(__file__).parent.parent
        state_file = base_dir / "llm" / "outputs" / f"{video_name}_state.json"
        
        if not state_file.exists():
            raise HTTPException(status_code=404, detail=f"State file not found: {state_file}")
        
        # 加载JSON文件到缓存
        loop = asyncio.get_event_loop()
        video_state = await loop.run_in_executor(
            None,
            lambda: json.load(open(state_file, 'r', encoding='utf-8'))
        )
        
        # 存储到缓存
        video_state_cache[job_id] = video_state
        
        return {
            'success': True,
            'message': 'Video state loaded and cached',
            'cached': False,
            'frames_count': len(video_state.get('frames', []))
        }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


@app.post("/llm/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    LLM 问答
    支持动态时间点查询：
    - 如果 time_seconds 有值：基于指定时间点回答（视频播放/暂停时）
    - 如果 time_seconds 为 None：使用默认逻辑（视频未播放或已结束，取最后一秒）
    """
    try:
        job_id = request.job_id
        
        if request.type == 'video':
            # 视频问答
            if job_id not in jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            
            job = jobs[job_id]
            
            if not job.segmentation_complete:
                raise HTTPException(status_code=400, detail="Segmentation not completed")
            
            # 获取视频名称
            # segmented_video 可能是相对路径（/videos/...），需要提取文件名
            if job.segmented_video:
                if job.segmented_video.startswith('/videos/'):
                    video_name = Path(job.segmented_video).stem
                else:
                    video_name = Path(job.segmented_video).stem
            else:
                video_name = None
            
            if not video_name:
                raise HTTPException(status_code=400, detail="Cannot determine video name")
            
            use_cv = getattr(job, 'use_cv_assist', True)
            
            # 首先导出状态（如果尚未导出）- 异步执行
            # 使用与 llm/api.py 相同的路径推断逻辑
            base_dir = Path(__file__).parent.parent
            state_file = base_dir / "llm" / "outputs" / f"{video_name}_state.json"
            
            force_regenerate = False
            
            if not state_file.exists() or force_regenerate:
                if state_file.exists() and force_regenerate:
                    print(f"[LLM] Removing old state file to force regeneration: {state_file}")
                    state_file.unlink()
                
                print(f"[LLM] Exporting video state for {video_name} (use_cv_assist={use_cv})...")
                seg_file = base_dir / "segmentation" / "demo_outputs" / "vessel_predictions" / "predictions.npz"
                fps = 15.0
                if seg_file.exists():
                    try:
                        import numpy as np
                        seg_data = np.load(seg_file, allow_pickle=True)
                        if 'fps' in seg_data:
                            fps = float(seg_data['fps'])
                            print(f"[LLM] Using FPS from segmentation: {fps}")
                    except Exception as e:
                        print(f"[LLM] Could not read FPS from segmentation file: {e}")
                
                loop = asyncio.get_event_loop()
                export_result = await loop.run_in_executor(
                    None,
                    lambda: llm_api.export_video_state(
                        video_name=video_name,
                        fps=fps,
                        sampling_interval=1.0,
                        enable_events=True,
                        clear_cache=False,
                        use_cv_assist=use_cv,
                    )
                )
                
                if not export_result['success']:
                    raise HTTPException(status_code=500, detail=export_result.get('error'))
                
                state_file = Path(export_result['state_file'])
                await loop.run_in_executor(
                    None,
                    lambda: finalize_state_file_after_export(state_file, use_cv)
                )
            
            # 提问 - 异步执行
            # 优先使用缓存的video_state（如果存在），避免重复读取文件
            cached_video_state = video_state_cache.get(job_id)
            
            # 日志：显示使用的时间参数
            if request.time_seconds is not None:
                print(f"[LLM] Question asked at specific time: {request.time_seconds:.2f} seconds (video playing/paused)")
            else:
                print(f"[LLM] Question asked without specific time (video not started or ended, will use default)")
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: llm_api.ask_question_for_frame(
                    state_file=str(state_file),
                    question=request.question,
                    frame_index=request.frame_index,
                    time_seconds=request.time_seconds,  # 传递前端提供的时间参数
                    video_state=cached_video_state  # 使用缓存的JSON数据
                )
            )
            
        else:
            # 图像问答
            if job_id not in jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            
            job = jobs[job_id]
            
            if not job.segmentation_complete:
                raise HTTPException(status_code=400, detail="Segmentation not completed")
            
            # 使用叠加图像
            image_path = job.overlay_image if job.overlay_image else None
            
            # 异步执行图像问答
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: llm_api.ask_question_for_image(
                    image_path=str(IMAGES_DIR / job.filename),
                    segmentation_result=image_path,
                    question=request.question
                )
            )
        
        if result['success']:
            # frame_path 已经是相对 URL 格式（/images/...），从分割后的视频中提取
            # LLM API 已经处理了路径转换，直接使用即可
            frame_path = result.get('frame_path')
            
            return QuestionResponse(
                success=True,
                answer=result['answer'],
                frame_index=result.get('frame_index'),
                frame_path=frame_path,  # 直接使用，已经是相对 URL（从分割视频中提取）
                tokens_used=result.get('tokens_used')
            )
        else:
            return QuestionResponse(
                success=False,
                error=result.get('error')
            )
            
    except Exception as e:
        import traceback
        return QuestionResponse(
            success=False,
            error=f"{str(e)}\n{traceback.format_exc()}"
        )


# ==================== 启动 ====================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

