/**
 * VLM Clip Selection & Analysis Prompts
 * Phase-aware prompts for key clip selection and clip-level analysis
 * @module VLMClipPrompts
 */

(function (global) {
    'use strict';

    function getObjectiveText(obj) {
        if (!obj) return 'Assess key moments.';
        if (typeof obj === 'string') return obj;
        return obj.primary_goal || obj.objective || 'Assess key moments.';
    }

    function buildKeyClipSelectionPrompt(phaseId, phaseObjective, timestamps) {
        const tsStr = timestamps && timestamps.length ? timestamps.map(t => t.toFixed(1) + 's').join(', ') : 'N/A';
        const clipTypes = (phaseObjective?.key_clip_types || ['best_exposure', 'risk_moment', 'meaningful_progress', 'result_state']).join(', ');
        const maxClips = phaseObjective?.max_key_clips ?? 5;
        const objectiveText = getObjectiveText(phaseObjective?.objective);

        return `You are an expert surgical assessor for laparoscopic cholecystectomy.

This phase is **${phaseObjective?.phase_name || phaseId}**.
Phase objective: ${objectiveText}

You are shown ${timestamps?.length || 0} frames from this phase (timestamps: ${tsStr}).

Key clip types to look for: ${clipTypes}

TASK: Select 3-${maxClips} KEY clips (by timestamp) that are most important for evaluating this phase.
- Prefer distinctive event clips: key progression events, ambiguity/difficulty events, risk events, efficiency/stall events, or the most characteristic state changes.
- Avoid redundant clips that show the same information.
- Do NOT try to pick one clip per metric. Pick the most informative events.
- For each selected clip, assign a role and explain why it matters.

Respond with JSON ONLY:
{
  "selected_clips": [
    {
      "timestamp": <number from provided list>,
      "role": "best_exposure|risk_moment|meaningful_progress|stalled_or_ineffective|result_state|transition",
      "reason": "brief explanation"
    }
  ]
}`;
    }

    function buildClipAnalysisPrompt(clip, phaseMeta, clipRole) {
        const tsStr = clip.frames?.map(f => f.t?.toFixed(1) || '?').join(', ') || 'N/A';
        const phaseName = phaseMeta?.phase_name || phaseMeta?.phase_id || 'phase';
        const objective = getObjectiveText(phaseMeta?.objective);

        return `You are an expert surgical assessor for laparoscopic cholecystectomy.

This is a clip from **${phaseName}** (clip role: ${clipRole}).
Phase objective: ${objective}

You are shown ${clip.frames?.length || 0} frames (timestamps: ${tsStr}).

TASK: Analyze this clip and respond with JSON ONLY:

{
  "clip_id": "${clip.clip_id}",
  "clip_role": "${clipRole}",
  "summary": "1-2 sentence summary of what happens in this clip",
  "scores": {
    "exposure_quality": 1-5,
    "progression_quality": 1-5,
    "technical_control": 1-5,
    "safety_risk": "low|moderate|high",
    "bleeding_severity": "none|mild|moderate|severe"
  },
  "phase_objective_relevance": "high|medium|low",
  "findings": [
    {
      "type": "finding_type",
      "severity": "high|moderate|low",
      "description": "...",
      "objective_dimension": "exposure|visibility|anatomical_clarity|safety|efficiency|cvs_status",
      "metric_tags": ["one_or_more_of_exposure_visibility_anatomical_clarity_safety_efficiency"]
    }
  ],
  "key_moments": [
    {"timestamp": <number>, "label": "peak_bleeding|worst_visibility|best_exposure|dangerous_moment|etc", "reason": "..."}
  ],
  "recommended_evidence_frames": [
    {"timestamp": <number>, "reason": "why this frame supports a finding"}
  ],
  "confidence": 0.0-1.0
}

Criteria: exposure_quality=quality of exposure/working space; progression_quality=efficiency and forward progress; technical_control=instrument handling; safety_risk=risk level.`;
    }

    function buildCTDClipAnalysisPrompt(clip, phaseMeta, clipRole) {
        const base = buildClipAnalysisPrompt(clip, phaseMeta, clipRole);
        return base + `

SPECIFIC for Calot Triangle Dissection: Focus on Critical View of Safety (CVS).
- CVS requires: cystic duct, cystic artery clearly visible; only two structures entering gallbladder.
- Include structure confirmation when visible: cystic_duct_clearly_seen, cystic_artery_clearly_seen, only_two_structures.
- In findings, include cvs_achieved, cvs_partial, or cvs_not_achieved when applicable.
- Do not rely only on negative findings; explicitly report when structures ARE clearly visible.
- For every non-final-CVS clip, explicitly assess all subsidiary dimensions when possible: Exposure, Visibility, Anatomical clarity, Safety, and Efficiency.
- Record both strengths and deficits from this event clip across those dimensions when the clip supports them.
- safety_risk is critical: L-hook near exposed structures under poor visibility = high risk.`;
    }

    global.VLMClipPrompts = {
        buildKeyClipSelectionPrompt,
        buildClipAnalysisPrompt,
        buildCTDClipAnalysisPrompt
    };
})(typeof window !== 'undefined' ? window : globalThis);
