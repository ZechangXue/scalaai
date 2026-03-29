# Hybrid VLM Pipeline Architecture

## Overview

The hybrid surgical assessment pipeline combines CV/segmentation-driven key frame proposals with VLM coarse selection, dynamic clip reconstruction, and a dedicated final CVS module for CTD.

## Pipeline Flow

```
Video / phase segment
    │
    ▼ Step 1a: CV Key Frame Proposal (when stateFrames available)
    │  - clarity, blood, change_point, instrument_proximity, structure_onset, prolonged_ambiguity
    │  - Output: cvSeeds[] with frame_ts, proposal_type, is_risk
    │
    ▼ Step 1b: Coarse Candidate Generation
    │  - Timeline clips (stride=1.5s) + CV seeds merged
    │  - Risk seeds ALWAYS included (never dropped)
    │
    ▼ Step 2: VLM Coarse Filtering
    │  - Hybrid prefilter preserves risk seeds
    │  - Role assignment, dedup, coverage floor
    │  - Output: selectedCoarse[]
    │
    ▼ Step 2b: Dynamic Clip Reconstruction (hybrid only)
    │  - Role-based window templates (risk_moment: -1/+2s, bleeding: -2/+3s, etc.)
    │  - Phase boundaries respected
    │
    ▼ Step 3: Final VLM Analysis + Dedicated Final CVS (CTD only, parallel)
    │  - Clip analysis on reconstructed clips
    │  - Final CVS: last 15s, 3-5 frames → /api/vlm/analyze-final-cvs
    │
    ▼ Step 4: Aggregation
    │  - CTD: final_state from dedicated CVS, path_reliability from mid clips
    │  - Other phases: standard objective judgment
    │
    ▼ Step 5: Evidence Selection
    └─ Report
```

## Key Modules

### 1. CV Key Frame Proposer (`cv-key-frame-proposer.js`)

- **Signals**: clarity_score, blood pixel_count, clarity jump, blood spike, instrument_proximity (l_hook + critical structure + low clarity), structure_onset (duct first visible), prolonged_ambiguity
- **Output**: `{ frame_ts, proposal_type, signal_source, score, rationale }`
- **Hard rule**: Risk proposals (risk, bleeding, ambiguity with score≥0.7) become clip seeds and are never dropped

### 2. Coarse Clip Generator (`phase-clip-generator.js`)

- `generateCoarseCandidatesWithCVSeeds()`: merges timeline clips + CV seeds
- Risk seeds always added; non-risk seeds deduplicated by 2s window

### 3. VLM Key Clip Selector (`vlm-key-clip-selector-adapter.js`)

- Hybrid prefilter: risk seeds added first, never dropped when trimming to target count
- Semantic dedup: temporally close clips kept if different roles (bleeding vs unsafe vs progression)
- Coverage floor: Exposure≥1, Safety≥1, Progression≥1, Final-state≥1 (CTD)

### 4. Dynamic Clip Reconstructor (`dynamic-clip-reconstructor.js`)

- **VLM-driven** (default): For each selected center, send 1 frame + role to `/api/vlm/suggest-clip-window` → VLM returns `before_sec`, `after_sec`
- **Constraints**: duration 2–12s, before/after 0.5–6s, clipped to phase bounds
- **Fallback**: On VLM failure, use role-template (risk_moment -1/+2s, bleeding -2/+3s, etc.)

### 5. Final CVS Module (`final-cvs-module.js`)

- **CTD only**: last 15 seconds of phase
- Samples 3-5 frames → `/api/vlm/analyze-final-cvs`
- Output: `{ cvs_status, confidence, criteria, notes, evidence_frames }`
- Criteria: cystic_duct_clearly_seen, cystic_artery_clearly_seen, only_two_structures, triangle_cleared

### 6. Phase Assessment Aggregator (`phase-assessment-aggregator.js`)

- **When dedicatedFinalCVS provided**: final_state = dedicated CVS result; path_reliability from mid-phase clips (unsafe, ambiguity, bleeding)
- **Overall status**: achieved = CVS achieved + path safe; partial = CVS partial or path unsafe
- Mid-phase clips do NOT overwrite anatomical final_state; they affect path_reliability and safety

## CTD Scoring Structure

```json
{
  "cvs_assessment": {
    "final_state": "achieved|partial|not_achieved",
    "path_reliability": "safe|questionable|unsafe",
    "overall_status": "achieved|partial|not_achieved",
    "dedicated_cvs_criteria": { ... }
  }
}
```

## Configuration

- `USE_HYBRID_PIPELINE`: default true; set `window.USE_HYBRID_PIPELINE = false` to disable
- Hybrid runs when `stateFrames` are passed (from phase-scoring-service via getPhaseFrames)
- All phases supported; CTD gets dedicated Final CVS + dynamic reconstruction

## Trace/Debug

When `SCALA_DEBUG_TRACE` or `SCALA_DEBUG_LOG`:
- `_trace.cv_proposals_count`, `cv_risk_seeds_count`
- `_trace.reconstructed_clips`
- `_trace.dedicated_final_cvs`
- Selector prefilter_trace, coverage_by_dimension
