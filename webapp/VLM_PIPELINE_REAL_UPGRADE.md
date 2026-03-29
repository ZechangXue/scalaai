# VLM Pipeline Real-VLM Upgrade

## Summary

Full end-to-end upgrade from heuristic/mock to **real VLM-driven** pipeline for surgical phase assessment.

---

## A. Modified Files

### 1. `webapp/vlm_api.py`
- **Added** `analyze_clip_vlm_first()`: New analysis function for VLM-first pipeline with rich schema (scores, findings, objective_relevance, CVS-aware)
- **Added** `select_key_clips_with_openai()`: VLM-based key clip selection from candidates
- **Added** `CLIP_ANALYSIS_VLM_FIRST_PROMPT`, `SELECT_KEY_CLIPS_PROMPT`, `CTD_EXTRA`, `CTD_SELECTOR_EXTRA` for phase-aware, CVS-focused prompts
- **Purpose**: Backend support for both selector and analyzer

### 2. `webapp/main.py`
- **Modified** `/api/vlm/analyze-clip`: When `metadata.pipeline_mode === 'vlm_first'`, calls `analyze_clip_vlm_first` instead of legacy `analyze_clip_with_openai`
- **Added** `/api/vlm/select-key-clips`: New endpoint for VLM-based key clip selection
- **Purpose**: Backend routing and new selector API

### 3. `webapp/static/vlm-clip-analyzer-adapter.js` *(new)*
- Registers real analyzer via `PhaseClipAnalyzer.setAnalyzer(analyzeWithRealVLM)`
- Prepares 5–10 frames per clip (from `clip.frames` or `captureFrame`)
- Calls `/api/vlm/analyze-clip` with `pipeline_mode: 'vlm_first'`
- Normalizes backend response to `ClipAnalysis` schema (scores, findings, recommended_evidence_timestamps, etc.)
- Falls back to mock on error (returns null → PhaseClipAnalyzer uses mock)
- **Purpose**: Real VLM clip analysis

### 4. `webapp/static/vlm-key-clip-selector-adapter.js` *(new)*
- Registers real selector via `PhaseKeyClipSelector.setSelectorAnalyzer(selectWithRealVLM)`
- Prefilters candidates to max 15 (early/mid/late spread) to control cost
- Sends 1 representative frame per candidate to `/api/vlm/select-key-clips`
- Maps backend `selected` back to full clip objects with role, reason, importance
- Falls back to heuristic when selector returns [] or fails
- **Purpose**: Real VLM key clip selection

### 5. `webapp/static/training-main.js`
- **Added** `USE_REAL_VLM_SELECTOR`, `USE_REAL_VLM_ANALYZER` flags (default true)
- **Added** DOMContentLoaded init: calls `VLMKeyClipSelectorAdapter.init()` and `VLMClipAnalyzerAdapter.init()` when flags are set
- **Purpose**: Wiring and enable/disable controls

### 6. `webapp/templates/training.html`
- **Added** script tags for `vlm-clip-analyzer-adapter.js`, `vlm-key-clip-selector-adapter.js`
- **Purpose**: Load adapters before pipeline use

### 7. `webapp/static/phase-assessment-aggregator.js`
- **Strengthened** CTD finding detection: `cvs_not_achieved_ambiguous_anatomy`, `exposure_insufficient_for_safe_confirmation`, etc.
- **Stricter** policy caps: CVS not achieved → grade cap **C** (was B-); CVS partial → cap **B**
- **Added** CVS partial cap
- **Purpose**: Stricter CTD/CVS grading

### 8. `webapp/static/report-template.js`
- **Added** "Key Clips Selected" section per phase (roles + reasons from segments_analyzed)
- **Purpose**: Report visibility of selected clips

---

## B. Schemas

### Selector Request
```json
{
  "clips": [
    { "clip_id": "...", "start_t": 0, "end_t": 3, "t_center": 1.5, "frame_base64": "data:image/..." }
  ],
  "phase_id": "CalotTriangleDissection",
  "phase_objective": { "primary_goal": "..." },
  "max_key_clips": 5
}
```

### Selector Response
```json
{
  "selected": [
    { "clip_id": "...", "role": "best_exposure", "reason": "...", "importance": 0.9 }
  ],
  "tokens_used": 1234
}
```

### Analyzer Request (via analyze-clip with pipeline_mode)
- `frames`, `timestamps`, `metadata`: { phase_id, clip_role, pipeline_mode, is_ctd, phase_objective }

### Analyzer Response (vlm_first)
```json
{
  "summary": "...",
  "scores": { "exposure_quality", "progression_quality", "technical_control", "safety_risk", "bleeding_severity" },
  "objective_relevance": "high|medium|low",
  "supports_objective": true|false,
  "findings": [{ "type", "severity", "description", "objective_dimension" }],
  "key_frames": {...},
  "confidence": 0.8,
  "tokens_used": 456
}
```

### Normalized ClipAnalysis (adapter output)
```js
{
  clip_id, clip_role, summary,
  scores: { exposure_quality, progression_quality, technical_control, safety_risk, bleeding_severity },
  objective_relevance, supports_objective, why_clip_matters,
  findings: [{ id, type, severity, description, objective_dimension }],
  recommended_evidence_timestamps: [...],
  confidence, scoring_source: 'VLM', analysis_source: 'real_vlm'
}
```

---

## C. CTD/CVS Logic

### Selector (CTD)
- Prompt instructs VLM to favor clips for: best structural exposure, ambiguity, meaningful safe progress, unsafe progression, final result.
- `CTD_SELECTOR_EXTRA` added to selector prompt.

### Analyzer (CTD)
- `CTD_EXTRA` in analysis prompt: focus on CVS (cystic duct/artery identification, hepatocystic triangle clearance).
- Finding types: `cvs_achieved`, `cvs_partial_clearance`, `cvs_not_achieved_ambiguous_anatomy`, `unsafe_maneuver_near_structures`, etc.

### Aggregation
- `judgeCTDObjective`: checks findings for cvs_achieved, cvs_not_achieved*, unsafe*, exposure_insufficient.
- Policy caps: CVS not achieved → grade cap **C**; CVS partial → cap **B**.

### Evidence
- Finding-driven: evidence links to finding_id, finding_type, objective_dimension.
- No fixed per-clip quota; high-value, sparse evidence.

---

## D. Enable Flow

### Full real VLM
```js
window.USE_VLM_PIPELINE = true;
window.USE_REAL_VLM_SELECTOR = true;
window.USE_REAL_VLM_ANALYZER = true;
```
(Default in `training-main.js`)

### Debug
```js
window.SCALA_DEBUG_TRACE = true;
```

### Fallback
- `USE_REAL_VLM_SELECTOR = false` → heuristic role-aware selector
- `USE_REAL_VLM_ANALYZER = false` → mock clip analyzer
- Selector API failure → heuristic fallback
- Analyzer API failure → mock fallback per clip

---

## E. Example Flow (CTD Phase)

1. **Candidate clips**: 20 clips from phase 29s–298s (stride 1.5s).
2. **Selector**: Prefilter to 15 → send 1 frame each → VLM returns 5 selected with roles: `first_structure_exposure`, `meaningful_progress`, `risk_moment`, `cvs_progression`, `result_state`.
3. **Analyzer**: Each selected clip → 6–10 frames → `/api/vlm/analyze-clip` → normalized ClipAnalysis with findings.
4. **Aggregation**: CTD findings → CVS status (achieved/partial/not_achieved) → policy caps → weighted scores.
5. **Evidence**: Finding-driven selection → 4–6 evidence items linked to findings.
6. **Report**: Phase objective, selected clips (roles + reasons), CVS assessment, evidence with Supports.
