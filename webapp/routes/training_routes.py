"""
Training System Routes
Handles case management, phase annotations, scoring, and reports
"""
from fastapi import APIRouter, HTTPException, Body
from typing import List, Dict, Optional
import json
from pathlib import Path
from datetime import datetime

from webapp.schemas import (
    CaseMetadata, CaseDetail, VideoReference,
    PhaseAnnotation, PhaseTemplate, KeyEvent,
    RubricTemplate, PhaseScore, Evidence,
    ReportRequest, ReportResponse
)

router = APIRouter(prefix="/training", tags=["Training System"])

# Storage paths (in production, use a database)
TRAINING_DATA_DIR = Path("webapp/training_data")
CASES_DIR = TRAINING_DATA_DIR / "cases"
PHASES_DIR = TRAINING_DATA_DIR / "phases"
SCORES_DIR = TRAINING_DATA_DIR / "scores"
REPORTS_DIR = TRAINING_DATA_DIR / "reports"

# Create directories
for dir_path in [TRAINING_DATA_DIR, CASES_DIR, PHASES_DIR, SCORES_DIR, REPORTS_DIR]:
    dir_path.mkdir(exist_ok=True, parents=True)

# In-memory storage (should be database in production)
cases_db: Dict[str, CaseDetail] = {}
phases_db: Dict[str, List[PhaseAnnotation]] = {}  # key: case_id
scores_db: Dict[str, List[PhaseScore]] = {}  # key: case_id

# ==================== Case Management ====================

@router.post("/cases", response_model=CaseDetail)
async def create_case(metadata: CaseMetadata):
    """Create a new case"""
    case_detail = CaseDetail(
        metadata=metadata,
        videos=[],
        phases=[]
    )
    
    cases_db[metadata.case_id] = case_detail
    
    # Save to file
    save_case(case_detail)
    
    return case_detail


@router.get("/cases", response_model=List[CaseDetail])
async def get_all_cases():
    """Get all cases"""
    # Load from files if not in memory
    load_all_cases()
    return list(cases_db.values())


@router.get("/cases/{case_id}", response_model=CaseDetail)
async def get_case(case_id: str):
    """Get a specific case"""
    if case_id not in cases_db:
        # Try to load from file
        case = load_case(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        return case
    
    return cases_db[case_id]


@router.put("/cases/{case_id}", response_model=CaseDetail)
async def update_case(case_id: str, metadata: CaseMetadata):
    """Update case metadata"""
    if case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    cases_db[case_id].metadata = metadata
    save_case(cases_db[case_id])
    
    return cases_db[case_id]


@router.delete("/cases/{case_id}")
async def delete_case(case_id: str):
    """Delete a case"""
    if case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    del cases_db[case_id]
    
    # Delete file
    case_file = CASES_DIR / f"{case_id}.json"
    if case_file.exists():
        case_file.unlink()
    
    return {"success": True, "message": "Case deleted"}


@router.post("/cases/{case_id}/videos", response_model=CaseDetail)
async def add_video_to_case(case_id: str, video: VideoReference):
    """Add a video to a case"""
    if case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    cases_db[case_id].videos.append(video)
    save_case(cases_db[case_id])
    
    return cases_db[case_id]


# ==================== Phase Management ====================

@router.post("/cases/{case_id}/phases", response_model=List[PhaseAnnotation])
async def save_phases(case_id: str, phases: List[PhaseAnnotation]):
    """Save phase annotations for a case"""
    if case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    phases_db[case_id] = phases
    cases_db[case_id].phases = phases
    
    # Save to file
    save_phases(case_id, phases)
    save_case(cases_db[case_id])
    
    # Update case metadata
    cases_db[case_id].metadata.is_annotated = True
    
    return phases


@router.get("/cases/{case_id}/phases", response_model=List[PhaseAnnotation])
async def get_phases(case_id: str):
    """Get phase annotations for a case"""
    if case_id not in phases_db:
        # Try to load from file
        phases = load_phases(case_id)
        if phases is None:
            return []
        return phases
    
    return phases_db[case_id]


@router.get("/templates/phases/{surgery_type}", response_model=PhaseTemplate)
async def get_phase_template(surgery_type: str):
    """Get standard phase template for a surgery type"""
    templates = {
        "Colorectal": PhaseTemplate(
            surgery_type="Colorectal",
            phases=[
                {"name": "Preparation", "duration": 120, "color": "#3B82F6"},
                {"name": "Dissection", "duration": 180, "color": "#10B981"},
                {"name": "Ligation", "duration": 90, "color": "#F59E0B"},
                {"name": "Resection", "duration": 150, "color": "#EF4444"},
                {"name": "Closure", "duration": 60, "color": "#8B5CF6"}
            ]
        ),
        "Laparoscopy": PhaseTemplate(
            surgery_type="Laparoscopy",
            phases=[
                {"name": "Port Placement", "duration": 60, "color": "#3B82F6"},
                {"name": "Exploration", "duration": 90, "color": "#10B981"},
                {"name": "Dissection", "duration": 180, "color": "#F59E0B"},
                {"name": "Hemostasis", "duration": 60, "color": "#EF4444"},
                {"name": "Closure", "duration": 45, "color": "#8B5CF6"}
            ]
        )
    }
    
    if surgery_type not in templates:
        raise HTTPException(status_code=404, detail="Template not found")
    
    return templates[surgery_type]


# ==================== Scoring System ====================

@router.post("/cases/{case_id}/scores", response_model=PhaseScore)
async def save_score(case_id: str, score: PhaseScore):
    """Save a phase score"""
    if case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    if case_id not in scores_db:
        scores_db[case_id] = []
    
    # Remove existing score for this phase if any
    scores_db[case_id] = [s for s in scores_db[case_id] if s.phase_id != score.phase_id]
    scores_db[case_id].append(score)
    
    # Save to file
    save_scores(case_id, scores_db[case_id])
    
    # Update case metadata
    cases_db[case_id].metadata.is_scored = True
    save_case(cases_db[case_id])
    
    return score


@router.get("/cases/{case_id}/scores", response_model=List[PhaseScore])
async def get_scores(case_id: str):
    """Get all phase scores for a case"""
    if case_id not in scores_db:
        # Try to load from file
        scores = load_scores(case_id)
        if scores is None:
            return []
        return scores
    
    return scores_db[case_id]


@router.get("/templates/rubric/{surgery_type}/{phase_name}", response_model=RubricTemplate)
async def get_rubric_template(surgery_type: str, phase_name: str):
    """Get scoring rubric template"""
    # Standard rubric (same for all surgery types and phases for now)
    from webapp.schemas import RubricItem
    
    template = RubricTemplate(
        template_id=f"{surgery_type}_{phase_name}_rubric",
        surgery_type=surgery_type,
        phase_name=phase_name,
        rubric_items=[
            RubricItem(
                item_id="visibility",
                item_name="Anatomical Visibility",
                item_type="score_1_5",
                description="1=Poor, 5=Excellent",
                is_required=True,
                min_value=1,
                max_value=5
            ),
            RubricItem(
                item_id="safety",
                item_name="Safety & Technique",
                item_type="score_1_5",
                description="1=Unsafe, 5=Very Safe",
                is_required=True,
                min_value=1,
                max_value=5
            ),
            RubricItem(
                item_id="efficiency",
                item_name="Efficiency",
                item_type="score_1_5",
                description="1=Inefficient, 5=Highly Efficient",
                is_required=True,
                min_value=1,
                max_value=5
            ),
            RubricItem(
                item_id="bleeding",
                item_name="Bleeding Control",
                item_type="yes_no",
                description="Was bleeding adequately controlled?",
                is_required=False
            ),
            RubricItem(
                item_id="complications",
                item_name="Complications Observed",
                item_type="yes_no",
                description="Were there any complications?",
                is_required=True
            )
        ]
    )
    
    return template


# ==================== Report Generation ====================

@router.post("/reports/generate", response_model=ReportResponse)
async def generate_report(request: ReportRequest):
    """Generate a case report"""
    if request.case_id not in cases_db:
        raise HTTPException(status_code=404, detail="Case not found")
    
    case = cases_db[request.case_id]
    phases = phases_db.get(request.case_id, [])
    scores = scores_db.get(request.case_id, [])
    
    # Generate report (simple text format for now)
    report_id = f"report_{request.case_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_content = generate_report_content(case, phases, scores, request)
    
    # Save report
    report_file = REPORTS_DIR / f"{report_id}.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return ReportResponse(
        success=True,
        report_id=report_id,
        download_url=f"/training/reports/{report_id}/download"
    )


@router.get("/reports/{report_id}/download")
async def download_report(report_id: str):
    """Download a generated report"""
    report_file = REPORTS_DIR / f"{report_id}.txt"
    
    if not report_file.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    
    return FileResponse(
        path=str(report_file),
        filename=f"{report_id}.txt",
        media_type="text/plain"
    )


# ==================== Helper Functions ====================

def save_case(case: CaseDetail):
    """Save case to file"""
    case_file = CASES_DIR / f"{case.metadata.case_id}.json"
    with open(case_file, 'w', encoding='utf-8') as f:
        json.dump(case.dict(), f, indent=2, ensure_ascii=False)


def load_case(case_id: str) -> Optional[CaseDetail]:
    """Load case from file"""
    case_file = CASES_DIR / f"{case_id}.json"
    if not case_file.exists():
        return None
    
    with open(case_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return CaseDetail(**data)


def load_all_cases():
    """Load all cases from files"""
    for case_file in CASES_DIR.glob("*.json"):
        try:
            with open(case_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                case = CaseDetail(**data)
                cases_db[case.metadata.case_id] = case
        except Exception as e:
            print(f"[Training] Failed to load case {case_file}: {e}")


def save_phases(case_id: str, phases: List[PhaseAnnotation]):
    """Save phases to file"""
    phases_file = PHASES_DIR / f"{case_id}.json"
    with open(phases_file, 'w', encoding='utf-8') as f:
        json.dump([p.dict() for p in phases], f, indent=2, ensure_ascii=False)


def load_phases(case_id: str) -> Optional[List[PhaseAnnotation]]:
    """Load phases from file"""
    phases_file = PHASES_DIR / f"{case_id}.json"
    if not phases_file.exists():
        return None
    
    with open(phases_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return [PhaseAnnotation(**p) for p in data]


def save_scores(case_id: str, scores: List[PhaseScore]):
    """Save scores to file"""
    scores_file = SCORES_DIR / f"{case_id}.json"
    with open(scores_file, 'w', encoding='utf-8') as f:
        json.dump([s.dict() for s in scores], f, indent=2, ensure_ascii=False)


def load_scores(case_id: str) -> Optional[List[PhaseScore]]:
    """Load scores from file"""
    scores_file = SCORES_DIR / f"{case_id}.json"
    if not scores_file.exists():
        return None
    
    with open(scores_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return [PhaseScore(**s) for s in data]


def generate_report_content(case: CaseDetail, phases: List[PhaseAnnotation], 
                           scores: List[PhaseScore], request: ReportRequest) -> str:
    """Generate report content"""
    lines = []
    lines.append("=" * 80)
    lines.append(f"SURGICAL TRAINING REPORT - {request.report_type.upper()}")
    lines.append("=" * 80)
    lines.append("")
    
    # Case Information
    lines.append("CASE INFORMATION")
    lines.append("-" * 80)
    lines.append(f"Case ID: {case.metadata.case_id}")
    lines.append(f"Case Name: {case.metadata.case_name}")
    lines.append(f"Surgery Type: {case.metadata.surgery_type}")
    lines.append(f"Date: {case.metadata.date}")
    if case.metadata.surgeon:
        lines.append(f"Surgeon: {case.metadata.surgeon}")
    if case.metadata.institution:
        lines.append(f"Institution: {case.metadata.institution}")
    lines.append(f"Number of Videos: {len(case.videos)}")
    lines.append("")
    
    # Phase Analysis
    if request.include_phases and phases:
        lines.append("PHASE ANALYSIS")
        lines.append("-" * 80)
        for i, phase in enumerate(phases, 1):
            lines.append(f"{i}. {phase.phase_name}")
            lines.append(f"   Time: {format_time(phase.start_time)} - {format_time(phase.end_time)}")
            lines.append(f"   Duration: {format_time(phase.end_time - phase.start_time)}")
            if phase.notes:
                lines.append(f"   Notes: {phase.notes}")
            lines.append("")
    
    # Scoring Results
    if request.include_scores and scores:
        lines.append("ASSESSMENT SCORES")
        lines.append("-" * 80)
        for score in scores:
            phase_name = next((p.phase_name for p in phases if p.phase_id == score.phase_id), "Unknown Phase")
            lines.append(f"Phase: {phase_name}")
            lines.append(f"Reviewer: {score.reviewer}")
            lines.append(f"Review Date: {score.reviewed_at}")
            lines.append("Scores:")
            for item_id, value in score.scores.items():
                lines.append(f"  - {item_id}: {value}")
            if score.notes:
                lines.append(f"Notes: {score.notes}")
            if score.total_score:
                lines.append(f"Total Score: {score.total_score}")
            lines.append("")
    
    # Summary
    lines.append("SUMMARY")
    lines.append("-" * 80)
    lines.append(f"Total Phases: {len(phases)}")
    lines.append(f"Phases Scored: {len(scores)}")
    if scores:
        avg_visibility = sum(s.scores.get('visibility', 0) for s in scores) / len(scores)
        avg_safety = sum(s.scores.get('safety', 0) for s in scores) / len(scores)
        avg_efficiency = sum(s.scores.get('efficiency', 0) for s in scores) / len(scores)
        lines.append(f"Average Visibility: {avg_visibility:.2f}/5")
        lines.append(f"Average Safety: {avg_safety:.2f}/5")
        lines.append(f"Average Efficiency: {avg_efficiency:.2f}/5")
    lines.append("")
    
    lines.append("=" * 80)
    lines.append(f"Report Generated: {datetime.now().isoformat()}")
    lines.append("=" * 80)
    
    return "\n".join(lines)


def format_time(seconds: float) -> str:
    """Format time in MM:SS format"""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"
