"""
Pydantic 数据模型定义
"""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


# ==================== Case/数据集管理模型 ====================

class CaseMetadata(BaseModel):
    """病例元数据"""
    case_id: str
    case_name: str
    surgery_type: str = Field(..., description="手术类型，如 'Colorectal', 'Laparoscopy'")
    date: str = Field(..., description="手术日期")
    surgeon: Optional[str] = Field(None, description="主刀医生")
    institution: Optional[str] = Field(None, description="医疗机构")
    notes: Optional[str] = Field(None, description="备注")
    tags: List[str] = Field(default_factory=list, description="标签列表")
    is_annotated: bool = Field(False, description="是否已标注phase")
    is_scored: bool = Field(False, description="是否已评分")
    quality_level: Optional[str] = Field(None, description="质量等级: 'high', 'medium', 'low'")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class VideoReference(BaseModel):
    """视频引用（一个Case可包含多个视频）"""
    job_id: str
    filename: str
    description: Optional[str] = None
    camera_angle: Optional[str] = Field(None, description="机位：main, side, overhead")
    fps: float = 10.0


class CaseDetail(BaseModel):
    """病例详情（包含元数据和关联视频）"""
    metadata: CaseMetadata
    videos: List[VideoReference] = Field(default_factory=list)
    phases: List['PhaseAnnotation'] = Field(default_factory=list)


# ==================== Phase 时间轴模型 ====================

class PhaseAnnotation(BaseModel):
    """手术阶段标注"""
    phase_id: str
    phase_name: str = Field(..., description="阶段名称，如 'Dissection', 'Ligation', 'Resection'")
    start_time: float = Field(..., description="起始时间（秒）")
    end_time: float = Field(..., description="结束时间（秒）")
    color: str = Field("#3B82F6", description="时间轴显示颜色")
    
    # Phase 评分（如果已打分）
    score: Optional['PhaseScore'] = None
    
    # 关键事件
    key_events: List['KeyEvent'] = Field(default_factory=list)
    
    # 备注
    notes: Optional[str] = None


class KeyEvent(BaseModel):
    """关键事件标记"""
    event_id: str
    event_type: str = Field(..., description="事件类型：bleeding, complication, milestone")
    timestamp: float = Field(..., description="时间戳（秒）")
    description: str
    severity: Optional[str] = Field(None, description="严重程度：low, medium, high")


class PhaseTemplate(BaseModel):
    """Phase 模板（标准手术流程）"""
    surgery_type: str
    phases: List[Dict[str, Any]] = Field(..., description="标准阶段列表")


# ==================== 评分系统模型 ====================

class RubricItem(BaseModel):
    """评分项"""
    item_id: str
    item_name: str = Field(..., description="评分项名称，如 'Visibility', 'Safety', 'Efficiency'")
    item_type: str = Field(..., description="类型：score_1_5, yes_no, grade, slider")
    description: Optional[str] = None
    is_required: bool = True
    
    # 评分值约束
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    options: Optional[List[str]] = Field(None, description="枚举选项（如等级A/B/C/D）")


class RubricTemplate(BaseModel):
    """评分卡模板（针对特定手术类型和阶段）"""
    template_id: str
    surgery_type: str
    phase_name: str
    rubric_items: List[RubricItem]


class PhaseScore(BaseModel):
    """单个Phase的评分"""
    phase_id: str
    reviewer: str = Field(..., description="评审者姓名或ID")
    reviewed_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    # 评分数据（key: item_id, value: score/选项）
    scores: Dict[str, Any] = Field(default_factory=dict)
    
    # 证据（截图、视频片段引用）
    evidence: List['Evidence'] = Field(default_factory=list)
    
    # 备注
    notes: Optional[str] = None
    
    # 总分（可选，如果有总分计算）
    total_score: Optional[float] = None


class Evidence(BaseModel):
    """评分证据"""
    evidence_id: str
    evidence_type: str = Field(..., description="类型：screenshot, video_clip, text")
    timestamp: Optional[float] = Field(None, description="时间戳（秒）")
    file_path: Optional[str] = Field(None, description="文件路径（截图/视频片段）")
    description: Optional[str] = None


# ==================== 报告生成模型 ====================

class ReportRequest(BaseModel):
    """报告生成请求"""
    case_id: str
    report_type: str = Field("comprehensive", description="报告类型：comprehensive, summary, quality_assessment")
    include_screenshots: bool = True
    include_phases: bool = True
    include_scores: bool = True


class ReportResponse(BaseModel):
    """报告生成响应"""
    success: bool
    report_id: str
    download_url: str
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ==================== 任务相关模型 ====================

class JobStatus(BaseModel):
    """任务状态（扩展支持Case关联）"""
    job_id: str
    filename: str
    type: str  # 'video' 或 'image'
    status: str  # 'queued', 'segmentation_running', 'segmentation_done', 'error'
    created_at: str
    segmentation_complete: bool = False
    error_message: Optional[str] = None
    
    # Case 关联（可选）
    case_id: Optional[str] = None
    
    # 进度信息（0-100）
    segmentation_progress: int = 0
    
    # 输出文件路径
    segmented_video: Optional[str] = None
    first_frame_path: Optional[str] = None
    
    # 分割结果（图像）
    mask_image: Optional[str] = None
    overlay_image: Optional[str] = None
    
    # 视频元数据
    duration: Optional[float] = Field(None, description="视频时长（秒）")
    fps: Optional[float] = Field(None, description="帧率")
    frame_count: Optional[int] = Field(None, description="总帧数")
    
    # 上传时选择：是否生成完整 CV state JSON（False 时仅阶段时间轴，体积小、生成快）
    use_cv_assist: bool = True

    # 分割完成后异步写入 llm/outputs/{video}_state.json；为 True 时前端可安全拉取 state
    state_json_ready: bool = False


class JobListResponse(BaseModel):
    """任务列表响应"""
    jobs: List[JobStatus]


# ==================== 上传相关模型 ====================

class UploadResponse(BaseModel):
    """上传响应"""
    success: bool
    job_id: str
    message: str
    filename: str
    type: str


# ==================== LLM 相关模型 ====================

class QuestionRequest(BaseModel):
    """提问请求"""
    job_id: str = Field(..., description="任务 ID（视频）或空（图像）")
    question: str = Field(..., description="用户问题")
    frame_index: Optional[int] = Field(None, description="帧索引")
    time_seconds: Optional[float] = Field(None, description="时间（秒）")
    type: str = Field('video', description="'video' 或 'image'")


class QuestionResponse(BaseModel):
    """提问响应"""
    success: bool
    answer: Optional[str] = None
    frame_index: Optional[int] = None
    frame_path: Optional[str] = None
    tokens_used: Optional[int] = None
    error: Optional[str] = None


# ==================== 通用响应模型 ====================

class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    details: Optional[str] = None


class SuccessResponse(BaseModel):
    """成功响应"""
    success: bool = True
    message: str
    data: Optional[Dict[str, Any]] = None

