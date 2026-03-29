"""
VLM (Visual Language Model) API for surgical clip analysis
Uses OpenAI GPT-4o vision to analyze video clip frames
"""
import os
import json
import re
from typing import List, Dict, Optional
from pathlib import Path

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VLM_MODEL = os.getenv("VLM_MODEL", "gpt-4o")

# Prompt for surgical clip analysis
CLIP_ANALYSIS_PROMPT = """You are an expert surgical assessor for laparoscopic cholecystectomy.

Analyze this sequence of {n} frames from a surgical video clip (timestamps: {timestamps}).

Evaluate and respond with a JSON object ONLY (no other text):

{{
  "visibility_score": 1-5,
  "safety_score": 1-5,
  "efficiency_hint": 1-5,
  "bleeding_hint": "no_bleeding" | "controlled_bleeding" | "bleeding_complication",
  "traction_quality": 1-5,
  "dissection_continuity": 1-5,
  "hesitation": "low" | "moderate" | "high",
  "bleeding_control": "controlled" | "escalating" | "transient",
  "rationale": "brief explanation",
  "safety_concern": true/false,
  "bleeding_complication": true/false,
  "key_frames": {{
    "peak_bleeding": {{"t": <timestamp> | null, "rationale": "..."}} | null,
    "worst_visibility": {{"t": <timestamp>, "rationale": "..."}},
    "best_exposure": {{"t": <timestamp>, "rationale": "..."}} | null,
    "dangerous_moment": {{"t": <timestamp>, "rationale": "..."}} | null,
    "hesitation": {{"t": <timestamp>, "rationale": "..."}} | null
  }}
}}

key_frames: semantically important frames for evidence. Use timestamps from the provided list. Omit null if not applicable.

Criteria:
- visibility_score: anatomical clarity (1=very poor, 5=excellent)
- safety_score: instrument handling, tissue safety (1=critical risk, 5=safe)
- traction_quality: consistency of tissue pulling (1=erratic, 5=steady)
- dissection_continuity: flow of dissection (1=discontinuous, 5=smooth)
- hesitation: low=confident flow, high=noticeable pauses
- bleeding_control: controlled=stable/decreasing, escalating=increasing

Return ONLY the JSON object."""

# VLM-first pipeline: rich schema with findings, CVS-aware
CLIP_ANALYSIS_VLM_FIRST_PROMPT = """You are an expert surgical assessor for laparoscopic cholecystectomy.

Analyze this sequence of {n} frames from a surgical clip (timestamps: {timestamps}).
Phase: {phase_name}. Clip role in assessment: {clip_role}.
Phase objective: {objective_text}
{ctd_extra}

{metric_focus}

PRIMARY OUTPUT — subsidiary_metrics (REQUIRED): For EACH of the five dimensions below you MUST provide clip-local, frame-grounded assessment. Max one positive and one negative object per dimension (omit the side that does not apply).
Dimensions: exposure, visibility, anatomical_clarity, safety, progression.
- exposure = retraction, working space, camera angle, triangle access (not duct identity alone).
- visibility = blood/smoke/glare/fluid on lens, picture clarity.
- anatomical_clarity = cystic duct/artery/triangle identification in this clip.
- safety = instruments, energy proximity, bleeding control relevant to safe technique.
- progression = momentum toward CVS vs stall/repetition in this clip.

STRICT RULES:
1) For EVERY dimension: at least ONE of positive or negative must be non-null. If there is no meaningful problem on that side, set that side to null.
2) If there is no negative issue for a dimension, set "negative" to null and "positive" MUST be non-null with a real observation tied to a frame.
3) If there is no positive highlight for a dimension (rare), set "positive" to null and "negative" MUST be non-null.
4) Every non-null positive/negative object MUST include: "description" (one or two sentences, ONLY about what is visible in this clip — no global case summary), "evidence_frame" (seconds, float, MUST be exactly one of the provided timestamps), "confidence" (0.0-1.0).
5) Do not duplicate the same timestamp for positive and negative within one dimension unless truly justified; prefer different frames when both sides are present.

OPTIONAL supplementary "findings" array: 0–6 extra items for legacy/CVS-specific types only if needed (cvs_*, cystic_duct_clearly_seen, etc.). Each must include evidence_frame from the timestamp list, metric_tags, polarity. If subsidiary_metrics already covers the five dimensions, keep "findings" minimal or empty.

Respond with a JSON object ONLY (no other text):
{{
  "summary": "1-2 sentence summary of what happens",
  "scores": {{
    "exposure_quality": 1-5,
    "progression_quality": 1-5,
    "technical_control": 1-5,
    "safety_risk": "low" | "moderate" | "high",
    "bleeding_severity": "none" | "mild" | "moderate" | "severe"
  }},
  "objective_relevance": "high" | "medium" | "low",
  "supports_objective": true | false,
  "why_clip_matters": "brief explanation of why this clip matters for assessment",
  "subsidiary_metrics": {{
    "exposure": {{
      "positive": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null,
      "negative": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null
    }},
    "visibility": {{
      "positive": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null,
      "negative": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null
    }},
    "anatomical_clarity": {{
      "positive": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null,
      "negative": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null
    }},
    "safety": {{
      "positive": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null,
      "negative": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null
    }},
    "progression": {{
      "positive": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null,
      "negative": {{"description": "...", "evidence_frame": <float_seconds>, "confidence": 0.0-1.0}} | null
    }}
  }},
  "findings": [],
  "key_frames": {{
    "peak_bleeding": {{"t": <timestamp>|null, "rationale": "..."}} | null,
    "worst_visibility": {{"t": <timestamp>, "rationale": "..."}},
    "best_exposure": {{"t": <timestamp>, "rationale": "..."}} | null,
    "dangerous_moment": {{"t": <timestamp>, "rationale": "..."}} | null
  }},
  "confidence": 0.0-1.0
}}

Criteria: exposure_quality = working space, retraction, camera angle, triangle access (NOT duct identity); technical_control = instrument handling; safety_risk = overall risk level.

Return ONLY the JSON object."""

CTD_EXTRA = """
CRITICAL — Calot Triangle Dissection / Critical View of Safety (CVS). Judge against this checklist:
1) Cystic duct: clearly seen and traced in the field of view when possible.
2) Cystic artery: clearly seen and distinguished from duct when possible.
3) Hepatocystic (Calot) triangle: fat and connective tissue cleared so the triangle is adequately opened.
4) Two-structure rule: only two tubular structures (cystic duct + cystic artery) entering the gallbladder — no third structure mistaken for cystic duct/artery.
5) Lower GB–liver separation when visible (optional but note if unclear).

Use finding types accordingly: cystic_duct_clearly_seen, cystic_artery_clearly_seen, only_two_structures, cvs_achieved, cvs_partial_clearance, cvs_not_achieved_ambiguous_anatomy, cvs_not_achieved_incomplete_clearance.
- Do not rely only on negative findings; explicitly report positive structure confirmation when visible.
- safety_risk: L-hook or energy near duct/artery under poor visibility → usually high.
"""

# Appended when metadata["primary_metric"] is set (aligns clip analysis with report domains)
METRIC_FOCUS_BY_DOMAIN = {
    "final_cvs": """
METRIC FOCUS — Final CVS (judgment / endpoint window):
- Anchor findings on whether Critical View of Safety is met: cystic duct, cystic artery, triangle clearance, only two structures into gallbladder.
- Prefer finding types: cvs_achieved, cvs_partial_clearance, cvs_not_achieved_*, cystic_duct_clearly_seen, cystic_artery_clearly_seen, only_two_structures.
""",
    "exposure": """
METRIC FOCUS — Exposure (working space, retraction, triangle access):
- Tag "exposure" for retraction, grasper position, camera distance/angle, calot triangle access, working room.
- Use exposure_insufficient_for_safe_confirmation when the setup limits confirming structures even if the lens image is sharp.
- Do NOT tag exposure alone for pure lens fog/smoke without retraction/space issues (that is visibility).
""",
    "visibility": """
METRIC FOCUS — Visibility (picture clarity):
- Tag "visibility" for smoke, blood on lens, fluid film, glare, condensation, or bleeding that obscures the video image.
- bleeding_obscuring_assessment belongs here when blood/smoke reduces picture clarity (even if retraction is adequate).
""",
    "exposure_visibility": """
METRIC FOCUS — Exposure / visibility of the operative field:
- Emphasize smoke, fluid, blood, retraction, suction/irrigation, and whether the view supports continuous safe assessment.
- Prefer: exposure_insufficient_for_safe_confirmation, bleeding_obscuring_assessment when it obscures the field, good_exposure_progression.
""",
    "anatomical_clarity": """
METRIC FOCUS — Anatomical clarity (duct / artery / Calot triangle):
- Emphasize clear vs ambiguous identification of cystic duct, cystic artery, and triangle dissection planes.
- Prefer: cvs_not_achieved_ambiguous_anatomy, cystic_duct_clearly_seen, cystic_artery_clearly_seen, ambiguous patterns.
""",
    "safety": """
METRIC FOCUS — Safety / technical risk:
- Emphasize instrument paths, energy near structures, unsafe progression, bleeding that affects control.
- Prefer: unsafe_maneuver_near_structures, bleeding_event-style descriptions; set safety_risk high when justified.
""",
    "progression": """
METRIC FOCUS — Dissection progression / phase momentum:
- Emphasize stalled vs meaningful progress toward CVS, plane development, pacing.
- Prefer: dissection_stalled, good_exposure_progression, cvs_partial_clearance as progression signals.
""",
}

# Dedicated Final CVS Analysis (last 15s of CTD only)
FINAL_CVS_PROMPT = """You are an expert surgical assessor. These frames are from the LAST 15 seconds of the Calot Triangle Dissection phase.

Evaluate ONLY the final state: Is Critical View of Safety (CVS) achieved at this endpoint?

CVS criteria:
- cystic_duct_clearly_seen: cystic duct clearly identifiable
- cystic_artery_clearly_seen: cystic artery clearly identifiable
- only_two_structures: only two structures (duct + artery) entering the gallbladder
- triangle_cleared: hepatocystic triangle adequately dissected
- lower_gallbladder_separated_if_applicable: if visible, lower gallbladder freed from liver

Respond with JSON ONLY:
{{
  "cvs_status": "achieved" | "partial" | "not_achieved",
  "confidence": 0.0-1.0,
  "criteria": {{
    "cystic_duct_clearly_seen": true | false,
    "cystic_artery_clearly_seen": true | false,
    "only_two_structures": true | false,
    "triangle_cleared": true | false,
    "lower_gallbladder_separated_if_applicable": true | false | null
  }},
  "notes": "brief clinical assessment",
  "evidence_frames": [{{"timestamp": <t>, "rationale": "why this frame supports"}}]
}}

achieved = all criteria clearly met. partial = some but not all. not_achieved = structures not clearly exposed.
Return ONLY the JSON object."""

# VLM-driven clip window suggestion (replaces fixed role templates)
CLIP_WINDOW_SUGGEST_PROMPT = """You are an expert surgical assessor. This frame (at {t_center:.1f}s) was selected as a key moment for phase assessment.
Role/semantics: {role}
Phase: {phase_name} [{phase_start:.1f}s - {phase_end:.1f}s]

Suggest the optimal clip window around this moment for assessment. Consider:
- risk/bleeding/ambiguity: wider window to capture context and persistence
- exposure/progression: moderate window to show development
- final/result: tighter window around the key state

Constraints: total duration 2-5 seconds; before_sec and after_sec each at least 0.5; you decide the split (can be asymmetric, e.g. before=1 after=4 or before=3 after=2).

Respond with JSON ONLY:
{{
  "before_sec": <float, seconds before center to include>,
  "after_sec": <float, seconds after center to include>,
  "rationale": "brief reason for this window"
}}

Return ONLY the JSON object."""


def suggest_clip_window(
    frame_base64: str,
    t_center: float,
    role: str,
    phase_id: str,
    phase_start_ts: float,
    phase_end_ts: float
) -> Dict:
    """VLM suggests optimal clip window around a key frame."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")
    client = OpenAI(api_key=OPENAI_API_KEY)
    phase_name = (phase_id or "Preparation").replace("_", " ")
    prompt = CLIP_WINDOW_SUGGEST_PROMPT.format(
        t_center=t_center,
        role=role,
        phase_name=phase_name,
        phase_start=phase_start_ts,
        phase_end=phase_end_ts
    )
    url = frame_base64 if frame_base64.startswith("data:") else f"data:image/jpeg;base64,{frame_base64}"
    content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]
    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=200,
        temperature=0.1
    )
    text = response.choices[0].message.content.strip()
    usage = getattr(response, 'usage', None)
    parsed = parse_json_response(text)
    parsed["tokens_used"] = usage.total_tokens if usage else 0
    return parsed


def analyze_final_cvs(
    frames: List[str],
    timestamps: List[float],
    phase_end_ts: float = 0,
    window_start_ts: float = 0
) -> Dict:
    """Dedicated final CVS analysis for last 15s of CTD phase."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")
    client = OpenAI(api_key=OPENAI_API_KEY)
    content = [{"type": "text", "text": FINAL_CVS_PROMPT}]
    for img in frames[:5]:
        if img:
            url = img if img.startswith("data:") else f"data:image/jpeg;base64,{img}"
            content.append({"type": "image_url", "image_url": {"url": url}})
    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=500,
        temperature=0.1
    )
    text = response.choices[0].message.content.strip()
    usage = getattr(response, 'usage', None)
    tokens_total = usage.total_tokens if usage else 0
    parsed = parse_json_response(text)
    parsed["tokens_used"] = tokens_total
    return parsed


FINAL_CVS_SUBWINDOW_PROMPT = """You are an expert surgical assessor for laparoscopic cholecystectomy (Calot Triangle Dissection).

The **outer search window** is FIXED (last ~15 seconds of the phase):
  [ {outer_start:.1f}s , {outer_end:.1f}s ]

You are given **frames in time order** sampled only from this window.

TASK: Choose the **best continuous sub-window** to judge whether the **Critical View of Safety (CVS)** is met.
- Early seconds may show retraction adjustment; later may show clearer anatomy.
- Prefer a **4–8 second** contiguous segment if one interval is clearly best for CVS judgment.
- Use **full outer window** only if judgment truly requires seeing the entire interval (e.g. progressive clearance).

Respond with JSON ONLY:
{{
  "use_full_window": true/false,
  "sub_start_ts": <float, absolute time in seconds, must stay inside [outer_start, outer_end]>,
  "sub_end_ts": <float, absolute time in seconds, must stay inside [outer_start, outer_end]>,
  "rationale": "brief explanation"
}}

Rules:
- If use_full_window is true: set sub_start_ts = {outer_start:.3f}, sub_end_ts = {outer_end:.3f} (approximately).
- If false: sub_end_ts must be > sub_start_ts; duration between 4 and 12 seconds preferred (never longer than the outer span).
- Never output times outside [{outer_start:.1f}, {outer_end:.1f}].

Return ONLY the JSON object."""


def suggest_final_cvs_subwindow(
    frames: List[str],
    timestamps: List[float],
    outer_start_ts: float,
    outer_end_ts: float,
) -> Dict:
    """
    VLM picks the best contiguous judgment sub-window inside [outer_start_ts, outer_end_ts] only.
    Does not expand outside this range.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    if not frames or len(frames) < 1:
        return {
            "use_full_window": True,
            "sub_start_ts": outer_start_ts,
            "sub_end_ts": outer_end_ts,
            "rationale": "No frames; using full outer window",
            "tokens_used": 0,
        }
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    lo = float(min(outer_start_ts, outer_end_ts))
    hi = float(max(outer_start_ts, outer_end_ts))
    if hi - lo < 0.5:
        return {
            "use_full_window": True,
            "sub_start_ts": lo,
            "sub_end_ts": hi,
            "rationale": "Outer window too short",
            "tokens_used": 0,
        }

    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = FINAL_CVS_SUBWINDOW_PROMPT.format(outer_start=lo, outer_end=hi)

    content = [{"type": "text", "text": prompt}]
    max_images = min(8, len(frames))
    for i in range(max_images):
        img = frames[i]
        if not img:
            continue
        url = img if str(img).startswith("data:") else f"data:image/jpeg;base64,{img}"
        content.append({"type": "image_url", "image_url": {"url": url}})

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=450,
        temperature=0.1,
    )
    text = response.choices[0].message.content.strip()
    usage = getattr(response, "usage", None)
    tokens_total = usage.total_tokens if usage else 0
    parsed = parse_json_response(text)

    use_full = bool(parsed.get("use_full_window"))
    try:
        sub_s = float(parsed.get("sub_start_ts", lo))
        sub_e = float(parsed.get("sub_end_ts", hi))
    except (TypeError, ValueError):
        sub_s, sub_e = lo, hi
        use_full = True

    sub_s = max(lo, min(sub_s, hi))
    sub_e = max(lo, min(sub_e, hi))
    if sub_e <= sub_s:
        mid = (lo + hi) / 2.0
        span = min(6.0, (hi - lo) / 2.0)
        sub_s = max(lo, mid - span)
        sub_e = min(hi, mid + span)
    dur = sub_e - sub_s
    if dur < 2.0 and hi - lo >= 2.0:
        sub_s = lo
        sub_e = min(hi, lo + max(4.0, min(8.0, hi - lo)))
    sub_s = max(lo, sub_s)
    sub_e = min(hi, sub_e)
    if sub_e <= sub_s:
        sub_s, sub_e = lo, hi

    rationale = str(parsed.get("rationale", "") or "")[:500]

    return {
        "use_full_window": use_full and abs(sub_e - sub_s - (hi - lo)) < 0.5,
        "sub_start_ts": sub_s,
        "sub_end_ts": sub_e,
        "rationale": rationale,
        "tokens_used": tokens_total,
    }


FINAL_CVS_TWO_SUBWINDOWS_PROMPT = """You are an expert surgical assessor for laparoscopic cholecystectomy (Calot Triangle Dissection).

The **outer search window** is FIXED (last ~15 seconds of the phase):
  [ {outer_start:.1f}s , {outer_end:.1f}s ]

You are given **frames in time order** sampled from this window.

TASK: Choose **TWO** distinct contiguous sub-windows to judge whether the **Critical View of Safety (CVS)** is met.
- A single frame can mislead (e.g. transient overlap with non-target structures). Two intervals reduce that risk.
- Prefer **non-overlapping** segments: **clip_1** earlier, **clip_2** later when possible.
- Each segment **4–8 seconds** is ideal (must stay inside the outer window; if the outer span is short, use shorter segments but keep both distinct).
- Do **not** pick identical or nearly identical time ranges for both.

Respond with JSON ONLY:
{{
  "clip_1": {{"sub_start_ts": <float>, "sub_end_ts": <float>, "rationale": "brief"}},
  "clip_2": {{"sub_start_ts": <float>, "sub_end_ts": <float>, "rationale": "brief"}}
}}

Rules:
- All times must lie in [{outer_start:.3f}, {outer_end:.3f}].
- For each clip, sub_end_ts > sub_start_ts.
- clip_1 should ideally end before or at the start of clip_2 if possible; if overlap is unavoidable, keep overlap under 2 seconds.

Return ONLY the JSON object."""


def _clamp_segment(lo: float, hi: float, sub_s: float, sub_e: float) -> tuple:
    sub_s = max(lo, min(float(sub_s), hi))
    sub_e = max(lo, min(float(sub_e), hi))
    if sub_e <= sub_s:
        mid = (lo + hi) / 2.0
        span = min(6.0, (hi - lo) / 2.0)
        sub_s = max(lo, mid - span / 2)
        sub_e = min(hi, mid + span / 2)
    return sub_s, sub_e


def _split_outer_fallback(lo: float, hi: float) -> List[Dict]:
    """Two non-overlapping halves of [lo, hi]."""
    d = hi - lo
    if d < 1.0:
        return [
            {"sub_start_ts": lo, "sub_end_ts": hi, "rationale": "Fallback: full outer (too short to split)"},
            {"sub_start_ts": lo, "sub_end_ts": hi, "rationale": "Fallback duplicate (outer very short)"},
        ]
    mid = (lo + hi) / 2.0
    return [
        {"sub_start_ts": lo, "sub_end_ts": mid, "rationale": "Fallback: first half of outer window"},
        {"sub_start_ts": mid, "sub_end_ts": hi, "rationale": "Fallback: second half of outer window"},
    ]


def suggest_two_final_cvs_subwindows(
    frames: List[str],
    timestamps: List[float],
    outer_start_ts: float,
    outer_end_ts: float,
) -> Dict:
    """
    VLM picks two judgment sub-windows inside [outer_start_ts, outer_end_ts].
    """
    lo = float(min(outer_start_ts, outer_end_ts))
    hi = float(max(outer_start_ts, outer_end_ts))
    if hi - lo < 0.5:
        fb = _split_outer_fallback(lo, hi)
        return {"clips": fb, "tokens_used": 0, "fallback": True}

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    if not frames or len(frames) < 1:
        fb = _split_outer_fallback(lo, hi)
        return {"clips": fb, "tokens_used": 0, "fallback": True}

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = FINAL_CVS_TWO_SUBWINDOWS_PROMPT.format(outer_start=lo, outer_end=hi)

    content = [{"type": "text", "text": prompt}]
    max_images = min(8, len(frames))
    for i in range(max_images):
        img = frames[i]
        if not img:
            continue
        url = img if str(img).startswith("data:") else f"data:image/jpeg;base64,{img}"
        content.append({"type": "image_url", "image_url": {"url": url}})

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=550,
        temperature=0.1,
    )
    text = response.choices[0].message.content.strip()
    usage = getattr(response, "usage", None)
    tokens_total = usage.total_tokens if usage else 0
    parsed = parse_json_response(text)

    clips_out: List[Dict] = []
    for key in ("clip_1", "clip_2"):
        block = parsed.get(key)
        if not isinstance(block, dict):
            continue
        try:
            sub_s = float(block.get("sub_start_ts", lo))
            sub_e = float(block.get("sub_end_ts", hi))
        except (TypeError, ValueError):
            continue
        sub_s, sub_e = _clamp_segment(lo, hi, sub_s, sub_e)
        rationale = str(block.get("rationale", "") or "")[:400]
        clips_out.append({"sub_start_ts": sub_s, "sub_end_ts": sub_e, "rationale": rationale})

    if len(clips_out) < 2:
        fb = _split_outer_fallback(lo, hi)
        return {"clips": fb, "tokens_used": tokens_total, "fallback": True}

    # Reduce overlap: sort by start; if second starts before first ends, push second start
    clips_out.sort(key=lambda x: x["sub_start_ts"])
    c1, c2 = clips_out[0], clips_out[1]
    if c2["sub_start_ts"] < c1["sub_end_ts"] and hi - lo > 3.0:
        gap = 0.5
        new_start = min(c1["sub_end_ts"] + gap, hi - 2.0)
        if new_start < c2["sub_end_ts"]:
            c2["sub_start_ts"] = max(new_start, lo)
            c2["sub_start_ts"], c2["sub_end_ts"] = _clamp_segment(lo, hi, c2["sub_start_ts"], c2["sub_end_ts"])

    return {"clips": clips_out, "tokens_used": tokens_total, "fallback": False}


_ALLOWED_METRIC_TAGS = frozenset({"exposure", "visibility", "anatomical_clarity", "safety", "progression"})


def _infer_polarity_legacy(f: Dict) -> str:
    t = ((str(f.get("type", "")) + " " + str(f.get("description", ""))).lower())
    sev = str(f.get("severity", "")).lower()
    if re.search(
        r"cvs_not_achieved|bleeding_event|unsafe_maneuver|unsafe_progression|risk_moment|persistent_ambiguity|ambiguous_anatomy|stalled|stall|bleeding_complication|premature|exposure_insufficient",
        t,
    ):
        return "negative"
    if sev == "high" and re.search(r"bleed|unsafe|risk|ambiguous|obscur|not achieved|insufficient|incomplete", t):
        return "negative"
    if sev == "moderate" and re.search(r"bleed|unsafe|risk|ambiguous|obscur", t):
        return "negative"
    return "positive"


def _infer_metric_tags_legacy(f: Dict) -> List[str]:
    """
    Backward compatibility when model omits metric_tags: deterministic hints from finding type + text.
    Role-style types → metric (aligns with clip role hints in UI).
    Prefer a single primary tag from `type` when it maps unambiguously (matches clinical-report-builder primaryMetricFromFindingType).
    """
    ft = str(f.get("type", "")).lower()
    if re.search(
        r"exposure_insufficient_for_safe_confirmation|good_exposure_progression|first_structure_exposure|best_exposure|clear_cvs_exposure",
        ft,
    ):
        return ["exposure"]
    if re.search(r"bleeding_obscuring_assessment|bleeding_controlled|worst_visibility|initial_state", ft):
        return ["visibility"]
    if re.search(r"unsafe_maneuver_near_structures|unsafe_progression|risk_moment", ft):
        return ["safety"]
    if re.search(
        r"cvs_not_achieved_ambiguous_anatomy|cvs_not_achieved_incomplete_clearance|cystic_duct_clearly_seen|cystic_artery_clearly_seen|only_two_structures|cvs_achieved|cvs_partial_clearance",
        ft,
    ):
        return ["anatomical_clarity"]
    if re.search(r"dissection_stalled|meaningful_progress|dissection_momentum", ft):
        return ["progression"]
    t = (ft + " " + str(f.get("description", ""))).lower()
    tags: List[str] = []
    if re.search(r"best_exposure|first_structure_exposure|good_exposure|clear_cvs_exposure", ft):
        tags.append("exposure")
    if re.search(r"bleeding_event|bleeding_obscuring|worst_visibility|initial_state", ft):
        tags.append("visibility")
    if re.search(r"persistent_ambiguity|ambiguous_anatomy|cvs_not_achieved", ft):
        tags.append("anatomical_clarity")
    if re.search(r"unsafe_progression|unsafe_maneuver|risk_moment", ft):
        tags.append("safety")
    if re.search(r"cvs_progression|meaningful_progress|stalled|dissection_stalled", ft):
        tags.append("progression")
    if re.search(r"retract|exposure|triangle|calot|working space|camera", t) and "visibility" not in t:
        tags.append("exposure")
    if re.search(r"smoke|blood|obscur|glare|fluid|film|suction|irrigation|view|clear", t):
        tags.append("visibility")
    if re.search(r"duct|artery|cystic|anatom|ambiguous|structure|triangle clearance|dissection plane", t):
        tags.append("anatomical_clarity")
    if re.search(r"unsafe|risk|proximity|l-hook|energy|hemorrh|bleeding", t):
        tags.append("safety")
    if re.search(r"progress|stall|stuck|delay|pace|momentum|ineffective", t):
        tags.append("progression")
    if not tags:
        tags.append("visibility")
    return list(dict.fromkeys(tags))[:3]


def _normalize_vlm_first_findings(findings: List, timestamps: List[float]) -> List[Dict]:
    """
    Clamp evidence_frame to nearest sampled timestamp; require metric_tags + polarity (or infer legacy).
    Drop findings that cannot be coerced.
    """
    if not findings or not isinstance(findings, list):
        return []
    ts_list = [float(t) for t in (timestamps or []) if t is not None]
    if not ts_list:
        return []
    out: List[Dict] = []
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            continue
        ef = f.get("evidence_frame")
        if ef is None:
            ef = f.get("timestamp")
        if ef is None:
            ef = ts_list[min(i, len(ts_list) - 1)]
        else:
            try:
                ef = float(ef)
            except (TypeError, ValueError):
                ef = ts_list[min(i, len(ts_list) - 1)]
        nearest = min(ts_list, key=lambda t: abs(t - ef))

        raw_tags = f.get("metric_tags")
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        if not raw_tags or not isinstance(raw_tags, list):
            raw_tags = _infer_metric_tags_legacy(f)
        tags = []
        for x in raw_tags:
            k = str(x).strip().lower()
            if k in _ALLOWED_METRIC_TAGS:
                tags.append(k)
        if not tags:
            tags = _infer_metric_tags_legacy(f)
            tags = [x for x in tags if x in _ALLOWED_METRIC_TAGS]
        if not tags:
            continue
        tags = list(dict.fromkeys(tags))

        pol = f.get("polarity")
        if pol not in ("positive", "negative"):
            pol = _infer_polarity_legacy(f)

        conf = f.get("confidence")
        if conf is None:
            conf = f.get("finding_confidence")
        try:
            conf = float(conf) if conf is not None else 0.7
        except (TypeError, ValueError):
            conf = 0.7
        conf = max(0.0, min(1.0, conf))

        f2 = dict(f)
        f2["evidence_frame"] = nearest
        f2["timestamp"] = nearest
        f2["metric_tags"] = tags
        f2["polarity"] = pol
        f2["confidence"] = conf
        if f2.get("finding_confidence") is None:
            f2["finding_confidence"] = conf
        out.append(f2)
    return out


_SUBSIDIARY_METRIC_KEYS = (
    "exposure",
    "visibility",
    "anatomical_clarity",
    "safety",
    "progression",
)


def _flatten_subsidiary_metrics_to_findings(
    subsidiary_metrics: Optional[Dict],
    timestamps: List[float],
) -> List[Dict]:
    """
    Turn subsidiary_metrics JSON into legacy-compatible finding dicts (before _normalize_vlm_first_findings).
    At most one positive and one negative per dimension.
    """
    if not subsidiary_metrics or not isinstance(subsidiary_metrics, dict):
        return []
    ts_list = [float(t) for t in (timestamps or []) if t is not None]
    if not ts_list:
        return []
    out: List[Dict] = []
    for dim in _SUBSIDIARY_METRIC_KEYS:
        block = subsidiary_metrics.get(dim)
        if not isinstance(block, dict):
            continue
        for pol in ("positive", "negative"):
            entry = block.get(pol)
            if entry is None:
                continue
            if not isinstance(entry, dict):
                continue
            desc = str(entry.get("description") or "").strip()
            if not desc:
                continue
            ef_raw = entry.get("evidence_frame")
            if ef_raw is None:
                ef_raw = entry.get("timestamp")
            try:
                ef = float(ef_raw) if ef_raw is not None else ts_list[0]
            except (TypeError, ValueError):
                ef = ts_list[0]
            conf = entry.get("confidence")
            if conf is None:
                conf = entry.get("finding_confidence")
            try:
                conf_f = float(conf) if conf is not None else 0.75
            except (TypeError, ValueError):
                conf_f = 0.75
            conf_f = max(0.0, min(1.0, conf_f))
            sev = "info" if pol == "positive" else "moderate"
            out.append(
                {
                    "type": f"subsidiary_{dim}_{pol}",
                    "severity": sev,
                    "description": desc,
                    "objective_dimension": "general",
                    "evidence_frame": ef,
                    "metric_tags": [dim],
                    "polarity": pol,
                    "confidence": conf_f,
                    "finding_confidence": conf_f,
                }
            )
    return out


def _merge_findings_with_subsidiary(parsed: Dict, timestamps: List[float]) -> None:
    """Prepend flattened subsidiary_metrics, then legacy findings; normalize once."""
    raw = parsed.get("findings")
    if not isinstance(raw, list):
        raw = []
    flat = _flatten_subsidiary_metrics_to_findings(parsed.get("subsidiary_metrics"), timestamps)
    combined = flat + raw
    parsed["findings"] = _normalize_vlm_first_findings(combined, timestamps)


def analyze_clip_vlm_first(
    frames: List[str],
    timestamps: List[float],
    metadata: Optional[Dict] = None
) -> Dict:
    """VLM-first pipeline: rich schema with findings, CVS-aware."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    client = OpenAI(api_key=OPENAI_API_KEY)
    meta = metadata or {}
    phase_id = meta.get("phase_id", "Preparation")
    phase_name = phase_id.replace("_", " ") if isinstance(phase_id, str) else "Preparation"
    clip_role = meta.get("clip_role", meta.get("type", "clip"))
    objective = meta.get("phase_objective", "") or meta.get("objective", "")
    if isinstance(objective, dict):
        objective = objective.get("primary_goal", "") or str(objective.get("objective", ""))[:200]
    else:
        objective = str(objective)[:200]
    is_ctd = meta.get("is_ctd") or phase_id == "CalotTriangleDissection"
    ctd_extra = CTD_EXTRA if is_ctd else ""

    pm = str(meta.get("primary_metric") or "").strip()
    hint = METRIC_FOCUS_BY_DOMAIN.get(pm, "")
    if hint:
        metric_focus = (
            "OPTIONAL soft hint for this clip role only — you MUST still complete all five "
            "subsidiary_metrics fully (do not prioritize one dimension over the others):\n"
            + hint.strip()
        )
    else:
        metric_focus = ""

    prompt = CLIP_ANALYSIS_VLM_FIRST_PROMPT.format(
        n=len(frames),
        timestamps=", ".join(f"{t:.1f}s" for t in timestamps[:12]),
        phase_name=phase_name,
        clip_role=clip_role,
        objective_text=objective or "Assess key moments for this phase.",
        ctd_extra=ctd_extra,
        metric_focus=metric_focus,
    )

    content = [{"type": "text", "text": prompt}]
    max_images = min(10, len(frames))
    for i in range(max_images):
        img = frames[i]
        if not img:
            continue
        url = img if img.startswith("data:") else f"data:image/jpeg;base64,{img}"
        content.append({"type": "image_url", "image_url": {"url": url}})

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=1800,
        temperature=0.1
    )

    text = response.choices[0].message.content.strip()
    usage = getattr(response, 'usage', None)
    tokens_total = usage.total_tokens if usage else 0

    parsed = parse_json_response(text)
    defaults = {
        "summary": "VLM analysis",
        "scores": {"exposure_quality": 3, "progression_quality": 3, "technical_control": 3, "safety_risk": "low", "bleeding_severity": "none"},
        "objective_relevance": "medium",
        "supports_objective": True,
        "why_clip_matters": "",
        "subsidiary_metrics": {},
        "findings": [],
        "key_frames": {},
        "confidence": 0.7
    }
    for k, v in defaults.items():
        if k not in parsed or parsed[k] is None:
            parsed[k] = v

    _merge_findings_with_subsidiary(parsed, timestamps)

    kf = parsed.get("key_frames") or {}
    if not isinstance(kf, dict):
        kf = {}
    key_slots = ["peak_bleeding", "worst_visibility", "best_exposure", "dangerous_moment"]
    parsed["key_frames"] = {}
    for slot in key_slots:
        v = kf.get(slot)
        if v and isinstance(v, dict) and v.get("t") is not None:
            try:
                t_val = float(v.get("t"))
                parsed["key_frames"][slot] = {"t": t_val, "rationale": str(v.get("rationale", ""))[:80]}
            except (TypeError, ValueError):
                pass

    parsed["tokens_used"] = tokens_total
    return parsed


def analyze_clip_with_openai(
    frames: List[str],
    timestamps: List[float],
    metadata: Optional[Dict] = None
) -> Dict:
    """
    Analyze surgical clip using OpenAI GPT-4o vision.
    
    Args:
        frames: List of base64 image strings (data:image/jpeg;base64,... or raw base64)
        timestamps: Timestamp for each frame
        metadata: Optional { type, reason, phase_id }
    
    Returns:
        Dict with visibility_score, safety_score, traction_quality, etc.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    # Build content: text prompt + images
    ts_str = ", ".join(f"{t:.1f}s" for t in timestamps[:10])  # Limit for prompt
    if len(timestamps) > 10:
        ts_str += f"... ({len(timestamps)} frames total)"
    
    prompt = CLIP_ANALYSIS_PROMPT.format(
        n=len(frames),
        timestamps=ts_str
    )
    
    content = [{"type": "text", "text": prompt}]
    
    # Add images (limit to 10 for API cost/speed)
    max_images = min(10, len(frames))
    for i in range(max_images):
        img = frames[i]
        if not img:
            continue
        if img.startswith("data:"):
            url = img
        else:
            url = f"data:image/jpeg;base64,{img}"
        content.append({
            "type": "image_url",
            "image_url": {"url": url}
        })
    
    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=700,
        temperature=0.1
    )
    
    text = response.choices[0].message.content.strip()
    usage = getattr(response, 'usage', None)
    tokens_total = usage.total_tokens if usage else 0
    tokens_prompt = usage.prompt_tokens if usage else 0
    tokens_completion = usage.completion_tokens if usage else 0
    
    # Parse JSON from response
    parsed = parse_json_response(text)
    
    # Ensure required fields
    defaults = {
        "visibility_score": 3,
        "safety_score": 4,
        "efficiency_hint": 3,
        "bleeding_hint": "no_bleeding",
        "traction_quality": 3,
        "dissection_continuity": 3,
        "hesitation": "low",
        "bleeding_control": "controlled",
        "rationale": "VLM analysis",
        "safety_concern": False,
        "bleeding_complication": False
    }
    for k, v in defaults.items():
        if k not in parsed or parsed[k] is None:
            parsed[k] = v

    # Normalize key_frames: ensure each slot is {t, rationale} or null
    kf = parsed.get("key_frames") or {}
    if not isinstance(kf, dict):
        kf = {}
    key_slots = ["peak_bleeding", "worst_visibility", "best_exposure", "dangerous_moment", "hesitation"]
    parsed["key_frames"] = {}
    for slot in key_slots:
        v = kf.get(slot)
        if v and isinstance(v, dict) and v.get("t") is not None:
            t_val = v.get("t")
            try:
                t_val = float(t_val)
            except (TypeError, ValueError):
                continue
            parsed["key_frames"][slot] = {"t": t_val, "rationale": str(v.get("rationale", ""))[:80]}
    
    parsed["tokens_used"] = tokens_total
    parsed["tokens_prompt"] = tokens_prompt
    parsed["tokens_completion"] = tokens_completion
    return parsed


SELECT_KEY_CLIPS_PROMPT = """You are an expert surgical assessor for laparoscopic cholecystectomy.

Phase: {phase_name}
Phase objective: {objective_text}
{ctd_extra}

You are shown {n} candidate clips. Images are in order; clip list:
{clip_list}

CRITICAL: Select clips that show SPECIFIC CRITICAL MOMENTS, NOT just temporal coverage.
DO NOT simply pick evenly spaced clips. LOOK FOR:
1. Best/worst exposure and clearest structure view
2. Bleeding or hemostasis if present
3. Dangerous instrument-tissue proximity / unsafe progression
4. Meaningful progress toward phase objective
5. Final result state (objective achieved?)
6. Stalled/ineffective dissection if present
7. Ambiguous anatomy / unclear identification (for CTD)

TASK: Select the {max_clips} clips that BEST support assessing whether the phase objective was achieved and what went well/wrong.

{role_instructions}

Respond with JSON ONLY:
{{
  "selected": [
    {{"clip_id": "<clip_id>", "role": "<role>", "reason": "brief explanation", "importance": 0.0-1.0}}
  ]
}}

DIVERSITY: Each clip must provide DISTINCT information. Start/end are fixed—avoid redundant first_structure_exposure/initial_state or final_cvs_state/result_state from similar times.

TEMPORAL COVERAGE: Spread clips across the timeline. Include at least one from the LATER half showing progression, stagnation, or approach to phase objective.

Return ONLY the JSON object."""

CTD_SELECTOR_EXTRA = """
CRITICAL for Calot Triangle Dissection (CVS-focused): Find clips showing:
1. Best exposure of hepatocystic triangle (best_exposure, first_structure_exposure)
2. Clear CVS exposure: high clarity, low blood, clear structure separation (clear_cvs_exposure)—use when clip shows clear dissection moment
3. Ambiguous anatomy / cannot distinguish duct vs artery (persistent_ambiguity)
4. Safe progress toward CVS (cvs_progression, meaningful_progress)
5. Unsafe progression: instrument too close, energy before ID (unsafe_progression, risk_moment)
6. Bleeding or hemostasis (bleeding_event)
7. Stalled dissection (stalled_dissection)
8. Pre-final / late state (pre_final_state)
9. Final CVS achieved (final_cvs_state)
Start/end are fixed. Each clip = different critical moment.
"""


def _build_role_instructions(phase_id: str, role_taxonomy: list, coverage_floor: dict) -> str:
    if role_taxonomy:
        roles_str = ", ".join(role_taxonomy[:20])
        out = f"Roles: {roles_str}."
    else:
        out = "Roles: best_exposure, risk_moment, meaningful_progress, cvs_progression, unsafe_progression, persistent_ambiguity, bleeding_event, stalled_dissection, pre_final_state, final_cvs_state, result_state, transition."
    if coverage_floor and isinstance(coverage_floor, dict):
        dims = list(coverage_floor.keys())[:5]
        out += f" Coverage: aim for at least one clip per dimension when present: {', '.join(dims)}."
    return out


GAP_FILLER_PROMPT = """You are an expert surgical assessor. These clips ALL fall in a single UNCOVERED time range (gap) in the phase.

TASK: Select the ONE clip that shows the most CRITICAL content for assessment.

Pick by ROLE importance—choose the clip that best shows one of:
1. cvs_progression (safe dissection toward CVS)
2. unsafe_progression (risky maneuver, energy before ID)
3. bleeding_event (bleeding or hemostasis)
4. stalled_dissection (no progress, repeated attempts)
5. max_ambiguity (unclear anatomy, cannot distinguish structures)
6. best_exposure (clearest view)

Respond with JSON ONLY:
{{
  "selected": [
    {{"clip_id": "<clip_id>", "role": "<role>", "reason": "brief explanation", "importance": 0.0-1.0}}
  ]
}}
Return ONLY the JSON object."""


def uniform_sample_clips(clips: List[Dict], max_n: int = 30) -> List[Dict]:
    """
    Evenly sample up to max_n clips along the list order (typically time-sorted).
    Avoids bias from taking only the first max_n (early-phase only).
    """
    if not clips or len(clips) <= max_n:
        return clips
    n = len(clips)
    max_n = min(max_n, n)
    if max_n <= 1:
        return [clips[0]]
    indices = sorted(set(round(i * (n - 1) / (max_n - 1)) for i in range(max_n)))
    return [clips[i] for i in indices]


def select_key_clips_with_openai(
    clips: List[Dict],
    phase_id: str,
    phase_objective: Optional[Dict] = None,
    max_key_clips: int = 5,
    gap_filler: bool = False,
    role_taxonomy: Optional[list] = None,
    coverage_floor: Optional[dict] = None,
    gap_priority_roles: Optional[list] = None,
) -> Dict:
    """
    Use VLM to select key clips from candidates.
    clips: [{ clip_id, start_t, end_t, t_center, frame_base64 }] - 1 frame per clip
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    if not clips or len(clips) == 0:
        return {"selected": [], "tokens_used": 0}

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    client = OpenAI(api_key=OPENAI_API_KEY)
    phase_name = (phase_id or "Preparation").replace("_", " ")
    obj = phase_objective or {}
    if isinstance(obj, dict):
        objective_text = obj.get("primary_goal", "") or str(obj.get("objective", ""))[:200]
    else:
        objective_text = str(obj)[:200]
    is_ctd = phase_id == "CalotTriangleDissection"
    ctd_extra = CTD_SELECTOR_EXTRA if is_ctd else ""
    role_instructions = _build_role_instructions(phase_id, role_taxonomy or [], coverage_floor or {})

    clips_limited = uniform_sample_clips(clips, 30)
    clip_list = "\n".join(
        f"  {i+1}. {c.get('clip_id', '?')} @ {c.get('t_center', 0):.1f}s ({c.get('start_t', 0):.1f}s-{c.get('end_t', 0):.1f}s)"
        for i, c in enumerate(clips_limited)
    )

    if gap_filler:
        prio = gap_priority_roles or ["cvs_progression", "unsafe_progression", "bleeding_event", "stalled_dissection", "persistent_ambiguity", "pre_final_state"]
        extra = f"\nSemantic priority order: {', '.join(prio[:6])}." if prio else ""
        prompt = GAP_FILLER_PROMPT + extra + "\n\nClip list:\n" + clip_list
    else:
        prompt = SELECT_KEY_CLIPS_PROMPT.format(
            phase_name=phase_name,
            objective_text=objective_text or "Assess key moments.",
            ctd_extra=ctd_extra,
            n=len(clips_limited),
            max_clips=max_key_clips,
            clip_list=clip_list,
            role_instructions=role_instructions,
        )

    content = [{"type": "text", "text": prompt}]
    for c in clips_limited:
        frame = c.get("frame_base64") or c.get("frame")
        if not frame:
            continue
        url = frame if frame.startswith("data:") else f"data:image/jpeg;base64,{frame}"
        content.append({"type": "image_url", "image_url": {"url": url}})

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=600,
        temperature=0.1
    )

    text = response.choices[0].message.content.strip()
    usage = getattr(response, 'usage', None)
    tokens_total = usage.total_tokens if usage else 0

    parsed = parse_json_response(text)
    selected = parsed.get("selected") or []
    if not isinstance(selected, list):
        selected = []

    return {"selected": selected[:max_key_clips], "tokens_used": tokens_total}


def parse_json_response(text: str) -> Dict:
    """Extract JSON from model response (may have markdown code blocks)"""
    try:
        # Try direct parse
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try to extract from ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON object
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i, c in enumerate(text[start:], start):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    
    return {}


PHASE_DISPLAY_METRICS_PROMPT = """You are a senior surgical educator reviewing **text summaries only** (per-clip analysis outputs and aggregate hints). You do NOT see video.

Task: Produce **final display scores** for the learner UI:
- **visibility** (1–5): field clarity, exposure, structure identification implied by summaries
- **safety** (1–5): control, bleeding risk, unsafe moments
- **efficiency** (1–5): progress, flow, stalled/repeated work

Rules:
- Use integers 1–5 only for the three scores.
- Align with the evidence in the JSON; if summaries conflict or are sparse, use moderate scores (3) and say so in metric_notes.
- **overall_grade** must be a letter: A, B+, B, C+, C, D, or F — consistent with the three scores (roughly A≈4.5+, B+≈4, B≈3.5, C+≈3, C≈2.5, D≈2, F<2 on a 1–5 mean).
- **summary** and **all metric_notes** values must be written in **English only** (2–4 sentences in summary for the trainee).

Respond with JSON ONLY:
{{
  "visibility": <int 1-5>,
  "safety": <int 1-5>,
  "efficiency": <int 1-5>,
  "overall_grade": "A"|"B+"|"B"|"C+"|"C"|"D"|"F",
  "summary": "<string>",
  "metric_notes": {{
    "visibility": "<short>",
    "safety": "<short>",
    "efficiency": "<short>"
  }}
}}"""


def _clamp_score_1_5(val) -> int:
    try:
        v = int(round(float(val)))
        return max(1, min(5, v))
    except (TypeError, ValueError):
        return 3


def _normalize_letter_grade(g: str) -> str:
    allowed = ("A", "B+", "B", "C+", "C", "D", "F")
    if not g or not isinstance(g, str):
        return "B"
    g = g.strip().upper().replace(" ", "")
    if g == "B+":
        return "B+"
    if g == "C+":
        return "C+"
    if g in allowed:
        return g
    return "B"


def synthesize_phase_display_metrics(payload: Dict) -> Dict:
    """
    Second-pass LLM: condense per-clip analysis summaries into final display scores (text-only, no images).
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment")
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    client = OpenAI(api_key=OPENAI_API_KEY)
    try:
        body = json.dumps(payload, ensure_ascii=False, default=str)
    except TypeError:
        body = str(payload)
    if len(body) > 14000:
        body = body[:14000] + "\n…[truncated]"

    prompt = PHASE_DISPLAY_METRICS_PROMPT + "\n\nCONTEXT JSON:\n" + body

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=700,
        temperature=0.2,
    )
    text = response.choices[0].message.content.strip()
    usage = getattr(response, "usage", None)
    tokens_total = usage.total_tokens if usage else 0
    parsed = parse_json_response(text)

    vis = _clamp_score_1_5(parsed.get("visibility", 3))
    saf = _clamp_score_1_5(parsed.get("safety", 3))
    eff = _clamp_score_1_5(parsed.get("efficiency", 3))
    og = _normalize_letter_grade(str(parsed.get("overall_grade", "B")))
    summary = str(parsed.get("summary", "") or "")[:1200]
    notes = parsed.get("metric_notes") or {}
    if not isinstance(notes, dict):
        notes = {}

    return {
        "visibility": vis,
        "safety": saf,
        "efficiency": eff,
        "overall_grade": og,
        "summary": summary,
        "metric_notes": {
            "visibility": str(notes.get("visibility", "") or "")[:400],
            "safety": str(notes.get("safety", "") or "")[:400],
            "efficiency": str(notes.get("efficiency", "") or "")[:400],
        },
        "tokens_used": tokens_total,
        "source": "llm_synthesis",
    }
