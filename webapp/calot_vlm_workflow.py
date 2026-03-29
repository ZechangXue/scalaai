import base64
import json
import math
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

from webapp.vlm_api import parse_json_response

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VLM_MODEL = os.getenv("VLM_MODEL", "gpt-4o")

CALOT = "CalotTriangleDissection"
CLIPPING = "ClippingCutting"
PREPARATION = "Preparation"
OTHER = "Other"


PHASE_ALIASES = {
    "calottriangledissection": CALOT,
    "calot_triangle_dissection": CALOT,
    "calot triangle dissection": CALOT,
    "calot": CALOT,
    "ctd": CALOT,
    "clippingcutting": CLIPPING,
    "clipping_cutting": CLIPPING,
    "clipping cutting": CLIPPING,
    "clip": CLIPPING,
    "preparation": PREPARATION,
    "prepare": PREPARATION,
    "gallbladderdissection": "GallbladderDissection",
    "gallbladder_dissection": "GallbladderDissection",
    "gallbladder dissection": "GallbladderDissection",
    "dissection": "GallbladderDissection",
    "other": OTHER,
    "uncertain": OTHER,
    "unknown": OTHER,
}


THREE_FRAME_PROMPT = """You are an expert reviewer of laparoscopic cholecystectomy phases.

You are given exactly three frames from the same case:
- Image A = earlier frame at {time_a:.1f}s
- Image B = current frame at {time_b:.1f}s
- Image C = later frame at {time_c:.1f}s

The task is to classify the surgical phase around the CURRENT time point B.

Allowed phase labels only:
- Preparation
- CalotTriangleDissection
- ClippingCutting
- GallbladderDissection
- Other

Important rules:
1. Be conservative at boundaries.
2. A and C are temporal context only; B is the center frame to judge.
3. Use stable=true only when A/B/C consistently support the same phase.
4. If the pattern is A!=B=C, set mode="leaning_right".
5. If the pattern is A=B!=C, set mode="leaning_left".
6. Otherwise set mode="transition".
7. clip_applier_visible should be true only if a clip applier or obvious clipping/cutting setup is visible.

Return JSON only:
{{
  "phase_A": "Preparation|CalotTriangleDissection|ClippingCutting|GallbladderDissection|Other",
  "phase_B": "Preparation|CalotTriangleDissection|ClippingCutting|GallbladderDissection|Other",
  "phase_C": "Preparation|CalotTriangleDissection|ClippingCutting|GallbladderDissection|Other",
  "center_phase": "Preparation|CalotTriangleDissection|ClippingCutting|GallbladderDissection|Other",
  "is_calot": true,
  "stable": false,
  "mode": "stable|leaning_right|leaning_left|transition",
  "clip_applier_visible": false,
  "confidence": 0.0,
  "rationale": "brief reason"
}}
"""


@dataclass
class ProbeResult:
    t: float
    offsets: Tuple[float, float, float]
    frame_times: Tuple[float, float, float]
    phase_A: str
    phase_B: str
    phase_C: str
    center_phase: str
    is_calot: bool
    stable: bool
    mode: str
    clip_applier_visible: bool
    confidence: float
    rationale: str
    accepted: bool = False
    note: str = ""


@dataclass
class AnalysisResult:
    success: bool
    video_name: str
    duration_sec: float
    fps: float
    start_time: Optional[float]
    end_time: Optional[float]
    confidence: float
    status_message: str
    start_strategy: Dict = field(default_factory=dict)
    end_strategy: Dict = field(default_factory=dict)
    probes: List[Dict] = field(default_factory=list)
    error: Optional[str] = None


def normalize_phase(phase: Optional[str]) -> str:
    if not phase:
        return OTHER
    key = str(phase).strip().lower().replace("-", " ").replace("/", " ")
    key = "_".join(key.split())
    key = key.replace("_", " ")
    compact = key.replace(" ", "")
    return PHASE_ALIASES.get(compact) or PHASE_ALIASES.get(key) or phase.strip()


def phase_mode(a: str, b: str, c: str) -> str:
    if a == b == c:
        return "stable"
    if a != b and b == c:
        return "leaning_right"
    if a == b and b != c:
        return "leaning_left"
    return "transition"


def format_probe_note(probe: ProbeResult) -> str:
    return f"{probe.phase_A} -> {probe.phase_B} -> {probe.phase_C} ({probe.mode})"


class OpenAIThreeFrameClassifier:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model or VLM_MODEL
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set in environment")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai package required: pip install openai") from exc
        self._client = OpenAI(api_key=self.api_key)

    def classify(self, images: List[str], frame_times: Tuple[float, float, float]) -> Dict:
        prompt = THREE_FRAME_PROMPT.format(
            time_a=frame_times[0],
            time_b=frame_times[1],
            time_c=frame_times[2],
        )
        content = [{"type": "text", "text": prompt}]
        labels = ("A", "B", "C")
        for idx, image in enumerate(images):
            url = image if image.startswith("data:") else f"data:image/jpeg;base64,{image}"
            content.append(
                {
                    "type": "text",
                    "text": f"Image {labels[idx]} corresponds to {frame_times[idx]:.1f}s.",
                }
            )
            content.append({"type": "image_url", "image_url": {"url": url}})
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=350,
            temperature=0.1,
        )
        text = response.choices[0].message.content.strip()
        parsed = parse_json_response(text)
        parsed["phase_A"] = normalize_phase(parsed.get("phase_A"))
        parsed["phase_B"] = normalize_phase(parsed.get("phase_B"))
        parsed["phase_C"] = normalize_phase(parsed.get("phase_C"))
        parsed["center_phase"] = normalize_phase(parsed.get("center_phase") or parsed.get("phase_B"))
        computed_mode = phase_mode(parsed["phase_A"], parsed["phase_B"], parsed["phase_C"])
        parsed["mode"] = parsed.get("mode") if parsed.get("mode") in ("stable", "leaning_right", "leaning_left", "transition") else computed_mode
        parsed["stable"] = parsed["mode"] == "stable"
        parsed["is_calot"] = parsed["center_phase"] == CALOT
        parsed["clip_applier_visible"] = bool(parsed.get("clip_applier_visible"))
        try:
            parsed["confidence"] = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        except (TypeError, ValueError):
            parsed["confidence"] = 0.0
        parsed["rationale"] = str(parsed.get("rationale") or "").strip()
        return parsed


class VideoFrameSampler:
    def __init__(self, video_path: Path):
        self.video_path = Path(video_path)
        self.capture = cv2.VideoCapture(str(self.video_path))
        if not self.capture.isOpened():
            raise ValueError(f"Unable to open video: {self.video_path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration_sec = self.frame_count / self.fps if self.frame_count > 0 else 0.0

    def close(self) -> None:
        self.capture.release()

    def clamp_time(self, t: float) -> float:
        if self.duration_sec <= 0:
            return 0.0
        return max(0.0, min(float(t), max(0.0, self.duration_sec - 1.0 / self.fps)))

    def frame_to_base64(self, t: float) -> str:
        t = self.clamp_time(t)
        frame_idx = min(self.frame_count - 1, max(0, int(round(t * self.fps)))) if self.frame_count > 0 else 0
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise ValueError(f"Failed to read frame at {t:.2f}s")
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise ValueError(f"Failed to encode frame at {t:.2f}s")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    def sample_window(self, t: float, offsets: Tuple[float, float, float]) -> Tuple[List[str], Tuple[float, float, float]]:
        frame_times = tuple(self.clamp_time(t + off) for off in offsets)
        images = [self.frame_to_base64(ts) for ts in frame_times]
        return images, frame_times


class CalotVLMWorkflow:
    def __init__(self, video_path: Path, progress_callback=None):
        self.video_path = Path(video_path)
        self.progress_callback = progress_callback
        self.sampler = VideoFrameSampler(self.video_path)
        self.classifier = OpenAIThreeFrameClassifier()
        self._probes: List[ProbeResult] = []
        self._probe_cache: Dict[Tuple[float, Tuple[float, float, float]], ProbeResult] = {}

    def close(self) -> None:
        self.sampler.close()

    def _update_progress(self, stage: str, detail: str) -> None:
        if self.progress_callback:
            self.progress_callback(stage, detail)

    def _probe(self, t: float, offsets: Tuple[float, float, float], note: str = "") -> ProbeResult:
        key = (round(t, 3), offsets)
        if key in self._probe_cache:
            return self._probe_cache[key]
        images, frame_times = self.sampler.sample_window(t, offsets)
        raw = self.classifier.classify(images, frame_times)
        probe = ProbeResult(
            t=round(t, 3),
            offsets=offsets,
            frame_times=tuple(round(x, 3) for x in frame_times),
            phase_A=raw["phase_A"],
            phase_B=raw["phase_B"],
            phase_C=raw["phase_C"],
            center_phase=raw["center_phase"],
            is_calot=raw["is_calot"],
            stable=raw["stable"],
            mode=raw["mode"],
            clip_applier_visible=raw["clip_applier_visible"],
            confidence=raw["confidence"],
            rationale=raw["rationale"],
            note=note,
        )
        self._probe_cache[key] = probe
        self._probes.append(probe)
        return probe

    def _is_stable_calot(self, probe: ProbeResult) -> bool:
        return probe.phase_A == probe.phase_B == probe.phase_C == CALOT and probe.mode == "stable"

    def _is_transition_to_calot(self, probe: ProbeResult) -> bool:
        return probe.phase_B == CALOT and probe.phase_C == CALOT and probe.phase_A != CALOT

    def _is_pre_calot(self, probe: ProbeResult) -> bool:
        return probe.center_phase != CALOT and probe.phase_B != CALOT

    def _is_stable_clipping(self, probe: ProbeResult) -> bool:
        return probe.phase_A == probe.phase_B == probe.phase_C == CLIPPING and probe.mode == "stable"

    def _is_entered_clipping(self, probe: ProbeResult) -> bool:
        if self._is_stable_clipping(probe):
            return True
        if probe.phase_A == CALOT and probe.phase_B == CLIPPING and probe.phase_C == CLIPPING:
            return True
        if probe.center_phase == CLIPPING and probe.clip_applier_visible:
            return True
        return False

    def find_calot_start(self) -> Tuple[Optional[float], Dict]:
        duration = self.sampler.duration_sec
        coarse_step = 20.0
        refine_step = 4.0
        coarse_offsets = (-5.0, 0.0, 5.0)
        refine_offsets = (-2.0, 0.0, 2.0)
        binary_offsets = (-0.5, 0.0, 0.5)
        coarse_hits: List[ProbeResult] = []
        last_non_calot_t = 0.0
        left = 0.0
        right = None

        self._update_progress("start_coarse", "Scanning for the first stable Calot window")
        t = 5.0
        while t <= max(5.0, duration - 5.0):
            probe = self._probe(t, coarse_offsets, note="start_coarse")
            probe.note = format_probe_note(probe)
            coarse_hits.append(probe)
            if self._is_stable_calot(probe):
                probe.accepted = True
                right = t
                left = max(0.0, t - coarse_step)
                break
            if self._is_transition_to_calot(probe):
                right = t
                left = max(0.0, last_non_calot_t)
                break
            if self._is_pre_calot(probe):
                last_non_calot_t = t
            t += coarse_step

        if right is None:
            return None, {
                "found": False,
                "reason": "No stable or transitional Calot window found during coarse scan.",
            }

        self._update_progress("start_refine", "Refining the Calot entry window")
        refine_left = max(0.0, left)
        refine_right = right
        stable_refine = None
        t = refine_left
        while t <= refine_right + 1e-6:
            probe = self._probe(t, refine_offsets, note="start_refine")
            probe.note = format_probe_note(probe)
            if self._is_stable_calot(probe):
                probe.accepted = True
                stable_refine = t
                refine_right = t
                break
            if self._is_transition_to_calot(probe):
                refine_right = t
                break
            refine_left = t
            t += refine_step

        self._update_progress("start_binary", "Binary search for the earliest Calot entry")
        left = max(0.0, refine_left)
        right = refine_right
        iterations = 0
        while right - left > 1.0 and iterations < 16:
            mid = (left + right) / 2.0
            probe = self._probe(mid, binary_offsets, note="start_binary")
            probe.note = format_probe_note(probe)
            if probe.center_phase == CALOT or self._is_transition_to_calot(probe) or self._is_stable_calot(probe):
                right = mid
            else:
                left = mid
            iterations += 1

        return round(right, 2), {
            "found": True,
            "coarse_step_sec": coarse_step,
            "refine_step_sec": refine_step,
            "binary_resolution_sec": 1.0,
            "coarse_left_sec": round(left, 2),
            "coarse_right_sec": round(refine_right, 2),
            "stable_refine_hit_sec": round(stable_refine, 2) if stable_refine is not None else None,
        }

    def find_calot_end(self, start_time: float) -> Tuple[Optional[float], Dict]:
        duration = self.sampler.duration_sec
        coarse_step = 15.0
        refine_step = 3.0
        coarse_offsets = (-5.0, 0.0, 5.0)
        refine_offsets = (-2.0, 0.0, 2.0)
        binary_offsets = (-0.5, 0.0, 0.5)
        left = max(start_time, 0.0)
        right = None
        t = min(max(start_time + 8.0, 5.0), max(5.0, duration - 5.0))

        self._update_progress("end_coarse", "Scanning for stable ClippingCutting entry")
        while t <= max(5.0, duration - 5.0):
            probe = self._probe(t, coarse_offsets, note="end_coarse")
            probe.note = format_probe_note(probe)
            if self._is_stable_clipping(probe):
                probe.accepted = True
                right = t
                left = max(start_time, t - coarse_step)
                break
            if self._is_entered_clipping(probe):
                right = t
                left = max(start_time, t - coarse_step)
                break
            t += coarse_step

        if right is None:
            return None, {
                "found": False,
                "reason": "No stable or transitional ClippingCutting window found after Calot start.",
            }

        self._update_progress("end_refine", "Refining the ClippingCutting entry window")
        refine_left = left
        refine_right = right
        t = refine_left
        while t <= refine_right + 1e-6:
            probe = self._probe(t, refine_offsets, note="end_refine")
            probe.note = format_probe_note(probe)
            if self._is_stable_clipping(probe) or self._is_entered_clipping(probe):
                refine_right = t
                probe.accepted = True
                break
            refine_left = t
            t += refine_step

        self._update_progress("end_binary", "Binary search for earliest ClippingCutting entry")
        left = max(start_time, refine_left)
        right = refine_right
        iterations = 0
        while right - left > 1.0 and iterations < 16:
            mid = (left + right) / 2.0
            probe = self._probe(mid, binary_offsets, note="end_binary")
            probe.note = format_probe_note(probe)
            if self._is_entered_clipping(probe):
                right = mid
            else:
                left = mid
            iterations += 1

        self._update_progress("end_second_sweep", "Second-by-second confirmation of Calot end")
        second = int(math.floor(left))
        upper = int(math.ceil(right))
        confirmed = right
        while second <= upper:
            probe = self._probe(float(second), binary_offsets, note="end_second_sweep")
            probe.note = format_probe_note(probe)
            if self._is_entered_clipping(probe):
                confirmed = float(second)
                probe.accepted = True
                break
            second += 1

        return round(confirmed, 2), {
            "found": True,
            "coarse_step_sec": coarse_step,
            "refine_step_sec": refine_step,
            "binary_resolution_sec": 1.0,
            "binary_left_sec": round(left, 2),
            "binary_right_sec": round(right, 2),
            "second_sweep_result_sec": round(confirmed, 2),
        }

    def run(self) -> AnalysisResult:
        try:
            self._update_progress("loading", "Opening video and preparing VLM workflow")
            start_time, start_meta = self.find_calot_start()
            if start_time is None:
                return AnalysisResult(
                    success=False,
                    video_name=self.video_path.name,
                    duration_sec=round(self.sampler.duration_sec, 2),
                    fps=round(self.sampler.fps, 2),
                    start_time=None,
                    end_time=None,
                    confidence=0.0,
                    status_message="Unable to find Calot start.",
                    start_strategy=start_meta,
                    probes=[asdict(p) for p in self._probes],
                    error=start_meta.get("reason"),
                )

            end_time, end_meta = self.find_calot_end(start_time)
            if end_time is None:
                return AnalysisResult(
                    success=False,
                    video_name=self.video_path.name,
                    duration_sec=round(self.sampler.duration_sec, 2),
                    fps=round(self.sampler.fps, 2),
                    start_time=start_time,
                    end_time=None,
                    confidence=0.0,
                    status_message="Found Calot start but could not confirm Calot end.",
                    start_strategy=start_meta,
                    end_strategy=end_meta,
                    probes=[asdict(p) for p in self._probes],
                    error=end_meta.get("reason"),
                )

            relevant = [p.confidence for p in self._probes if p.accepted or p.note in ("start_binary", "end_binary")]
            if not relevant:
                relevant = [p.confidence for p in self._probes]
            confidence = round(sum(relevant) / len(relevant), 3) if relevant else 0.0

            return AnalysisResult(
                success=True,
                video_name=self.video_path.name,
                duration_sec=round(self.sampler.duration_sec, 2),
                fps=round(self.sampler.fps, 2),
                start_time=start_time,
                end_time=end_time,
                confidence=confidence,
                status_message="Calot interval identified successfully.",
                start_strategy=start_meta,
                end_strategy=end_meta,
                probes=[asdict(p) for p in self._probes],
            )
        finally:
            self.close()


class JobStore:
    def __init__(self):
        self._jobs: Dict[str, Dict] = {}
        self._lock = threading.Lock()

    def create(self, video_name: str, video_path: Path) -> str:
        job_id = str(uuid.uuid4())
        payload = {
            "job_id": job_id,
            "status": "queued",
            "video_name": video_name,
            "video_path": str(video_path),
            "stage": "queued",
            "detail": "Waiting to start",
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = payload
        return job_id

    def update(self, job_id: str, **fields) -> Dict:
        with self._lock:
            self._jobs[job_id].update(fields)
            return dict(self._jobs[job_id])

    def get(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None


def save_analysis_json(output_dir: Path, job_id: str, result: AnalysisResult) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{job_id}.json"
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(asdict(result), handle, ensure_ascii=False, indent=2)
    return result_path
