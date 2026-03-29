import os
import sys
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

_WEBAPP_DIR = Path(__file__).resolve().parent
_ROOT = _WEBAPP_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from webapp.calot_vlm_workflow import CalotVLMWorkflow, JobStore, save_analysis_json


app = FastAPI(
    title="Calot VLM Detector",
    description="Standalone VLM-only Calot interval detector",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(_WEBAPP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(_WEBAPP_DIR / "templates"))

UPLOAD_DIR = _WEBAPP_DIR / "uploads" / "calot_vlm"
RESULT_DIR = _WEBAPP_DIR / "uploads" / "calot_vlm_results"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

jobs = JobStore()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("calot_vlm.html", {"request": request})


async def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    safe_name = Path(file.filename or "upload.mp4").stem.replace(" ", "_")
    target = UPLOAD_DIR / f"{safe_name}_{os.getpid()}_{id(file)}{suffix}"
    content = await file.read()
    with open(target, "wb") as handle:
        handle.write(content)
    return target


def _run_analysis(job_id: str, video_path: Path) -> None:
    def progress(stage: str, detail: str) -> None:
        jobs.update(job_id, status="running", stage=stage, detail=detail)

    try:
        jobs.update(job_id, status="running", stage="loading", detail="Preparing workflow")
        workflow = CalotVLMWorkflow(video_path, progress_callback=progress)
        result = workflow.run()
        result_file = save_analysis_json(RESULT_DIR, job_id, result)
        if result.success:
            jobs.update(
                job_id,
                status="completed",
                stage="completed",
                detail=result.status_message,
                result={**result.__dict__, "result_file": str(result_file)},
            )
        else:
            jobs.update(
                job_id,
                status="failed",
                stage="failed",
                detail=result.status_message,
                error=result.error,
                result={**result.__dict__, "result_file": str(result_file)},
            )
    except Exception as exc:
        jobs.update(
            job_id,
            status="failed",
            stage="failed",
            detail="Workflow crashed",
            error=str(exc),
        )


@app.post("/api/analyze")
async def analyze_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".mpeg", ".mpg", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    saved_path = await _save_upload(file)
    job_id = jobs.create(saved_path.name, saved_path)
    background_tasks.add_task(_run_analysis, job_id, saved_path)
    return {
        "success": True,
        "job_id": job_id,
        "video_name": saved_path.name,
        "message": "Upload succeeded and analysis started.",
    }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(job)


if sys.platform == "win32":
    try:
        from webapp.win_uvicorn_loop import patch_uvicorn_event_loop_if_win32

        patch_uvicorn_event_loop_if_win32()
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn

    _want_access_log = os.environ.get("SCALA_UVICORN_ACCESS_LOG", "").lower() in ("1", "true", "yes")
    uvicorn.run(
        "webapp.calot_vlm_app:app",
        host="0.0.0.0",
        port=8010,
        reload=False,
        access_log=_want_access_log,
    )
