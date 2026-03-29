/**
 * VLM Clip Analyzer Adapter
 * Connects PhaseClipAnalyzer to the real backend VLM API.
 * Normalizes backend response to ClipAnalysis schema.
 * @module VLMClipAnalyzerAdapter
 */

(function (global) {
    'use strict';

    const DEBUG = () => typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);
    const MIN_FRAMES = 5;
    const MAX_FRAMES = 10;

    function generateFindingId(clipId, index) {
        return `finding_${clipId}_${index}`;
    }

    /**
     * Prepare frames for API: use clip.frames if present, else captureFrame.
     */
    async function prepareClipFrames(clip, captureFrame) {
        if (clip.frames && clip.frames.length >= MIN_FRAMES) {
            const step = Math.max(1, Math.floor(clip.frames.length / MAX_FRAMES));
            const sampled = [];
            for (let i = 0; i < clip.frames.length && sampled.length < MAX_FRAMES; i += step) {
                const f = clip.frames[i];
                if (f?.imageData) sampled.push({ t: f.t, imageData: f.imageData });
            }
            return sampled.length ? sampled : clip.frames.filter(f => f?.imageData).slice(0, MAX_FRAMES);
        }

        if (!captureFrame || typeof captureFrame !== 'function') return [];

        const start_t = clip.start_t ?? clip.t_center - 1.5;
        const end_t = clip.end_t ?? clip.t_center + 1.5;
        const nFrames = Math.min(MAX_FRAMES, Math.max(MIN_FRAMES, Math.ceil((end_t - start_t) / 0.4)));
        const step = (end_t - start_t) / (nFrames - 1) || 0;
        const frames = [];

        for (let i = 0; i < nFrames; i++) {
            const t = start_t + i * step;
            try {
                const result = await captureFrame(t);
                if (result?.imageData) frames.push({ t, imageData: result.imageData });
            } catch (e) {
                frames.push({ t, imageData: null });
            }
        }
        return frames.filter(f => f.imageData);
    }

    /**
     * Normalize backend response to ClipAnalysis schema.
     * Backend returns: visibility_score, safety_score, key_frames, etc.
     */
    function normalizeBackendResponse(backend, clip, clipRole) {
        const scores = backend.scores || {};
        const keyFrames = backend.key_frames || {};
        const evidenceTs = [];

        ['best_exposure', 'worst_visibility', 'peak_bleeding', 'dangerous_moment', 'hesitation'].forEach(slot => {
            const v = keyFrames[slot];
            if (v && typeof v.t === 'number') evidenceTs.push(v.t);
        });
        if (evidenceTs.length === 0 && clip?.t_center != null) evidenceTs.push(clip.t_center);

        const visibility = clamp(scores.exposure_quality ?? backend.visibility_score ?? 3, 1, 5);
        const safety = clamp(scores.technical_control ?? backend.safety_score ?? 3, 1, 5);
        const progression = clamp(scores.progression_quality ?? backend.efficiency_hint ?? backend.dissection_continuity ?? 3, 1, 5);

        let safetyRisk = (scores.safety_risk || '').toLowerCase();
        if (!['low', 'moderate', 'high'].includes(safetyRisk)) {
            safetyRisk = backend.safety_concern ? 'high' : 'low';
        }

        let bleedingSeverity = (scores.bleeding_severity || '').toLowerCase();
        if (!['none', 'mild', 'moderate', 'severe'].includes(bleedingSeverity)) {
            const h = (backend.bleeding_hint || '').toLowerCase();
            bleedingSeverity = h.includes('complication') ? 'severe' : h.includes('controlled') ? 'mild' : 'none';
        }

        const findings = (backend.findings || []).map((f, i) => {
            const efRaw = f.evidence_frame != null ? Number(f.evidence_frame) : (f.timestamp != null ? Number(f.timestamp) : NaN);
            const ef = Number.isFinite(efRaw) ? efRaw : undefined;
            let tags = f.metric_tags;
            if (typeof tags === 'string') tags = [tags];
            if (!Array.isArray(tags)) tags = [];
            const pol = f.polarity === 'negative' || f.polarity === 'positive' ? f.polarity : undefined;
            let conf = f.confidence != null ? Number(f.confidence) : f.finding_confidence != null ? Number(f.finding_confidence) : NaN;
            if (!Number.isFinite(conf)) conf = 0.7;
            return {
                id: f.id || generateFindingId(clip.clip_id, i),
                type: f.type || 'observation',
                severity: f.severity || 'info',
                description: f.description || '',
                objective_dimension: f.objective_dimension || 'general',
                evidence_frame: ef,
                timestamp: ef,
                metric_tags: tags,
                polarity: pol,
                confidence: Math.max(0, Math.min(1, conf)),
                finding_confidence: f.finding_confidence != null ? Number(f.finding_confidence) : Math.max(0, Math.min(1, conf))
            };
        });

        if (findings.length === 0 && backend.rationale) {
            const fallbackT = clip?.t_center != null ? Number(clip.t_center) : NaN;
            findings.push({
                id: generateFindingId(clip.clip_id, 0),
                type: 'observation',
                severity: 'info',
                description: backend.rationale || 'Clip analyzed.',
                objective_dimension: 'general',
                evidence_frame: Number.isFinite(fallbackT) ? fallbackT : undefined,
                timestamp: Number.isFinite(fallbackT) ? fallbackT : undefined,
                metric_tags: ['visibility'],
                polarity: 'positive',
                confidence: 0.55
            });
        }

        const objectiveRelevance = backend.objective_relevance || backend.phase_objective_relevance || 'medium';
        let supportsObjective = backend.supports_objective;
        if (supportsObjective === undefined) {
            supportsObjective = backend.safety_concern ? false : true;
        }

        const baseScores = {
            exposure_quality: visibility,
            progression_quality: progression,
            technical_control: safety,
            safety_risk: safetyRisk,
            bleeding_severity: bleedingSeverity
        };
        const refinedScores = refineClipScoresFromFindings(baseScores, findings);

        return {
            clip_id: clip.clip_id,
            clip_role: clipRole || 'transition',
            summary: backend.summary || backend.rationale || `Clip at ${(clip.t_center || 0).toFixed(1)}s`,
            scores: refinedScores,
            objective_relevance: objectiveRelevance,
            supports_objective: supportsObjective,
            why_clip_matters: backend.why_clip_matters || backend.rationale || '',
            findings,
            key_moments: (backend.key_moments || Object.entries(keyFrames).filter(([, v]) => v && v.t).map(([label, v]) => ({
                timestamp: v.t,
                label,
                reason: v.rationale || ''
            }))),
            recommended_evidence_frames: evidenceTs.slice(0, 5).map(t => ({ timestamp: t, reason: 'Evidence frame' })),
            recommended_evidence_timestamps: evidenceTs,
            confidence: typeof backend.confidence === 'number' ? backend.confidence : 0.8,
            scoring_source: 'VLM',
            analysis_source: 'real_vlm',
            tokens_used: backend.tokens_used || 0
        };
    }

    function clamp(v, minV, maxV) {
        const n = parseFloat(v);
        if (isNaN(n)) return 3;
        return Math.max(minV, Math.min(maxV, n));
    }

    /**
     * VLM 常把三维度都压在 2–3；用 findings + risk 信号拉开区分度，便于 clip 排序与报告锚点选择。
     */
    function refineClipScoresFromFindings(scores, findings) {
        const types = (findings || []).map((f) => (f.type || '').toLowerCase()).join(' ');
        const desc = (findings || []).map((f) => (f.description || '').toLowerCase()).join(' ');
        const blob = types + ' ' + desc;

        let exp = Number(scores.exposure_quality);
        let prog = Number(scores.progression_quality);
        let tech = Number(scores.technical_control);
        if (!Number.isFinite(exp)) exp = 3;
        if (!Number.isFinite(prog)) prog = 3;
        if (!Number.isFinite(tech)) tech = 3;

        if (/exposure_insufficient|insufficient for safe|insufficient to confirm/.test(blob)) exp -= 1.2;
        if (/bleeding_obscuring|obscuring the view|blood is obscuring/.test(blob)) exp -= 0.85;
        if (/cvs_not_achieved_ambiguous|ambiguous_anatomy/.test(blob)) {
            prog -= 0.55;
            tech -= 0.45;
        }
        if (/unsafe_maneuver|unsafe_progression/.test(blob)) tech -= 1.15;
        if (/cystic_duct_clearly|duct is clearly visible/.test(blob)) {
            exp += 0.45;
            prog += 0.35;
        }
        if (/bleeding_controlled|controlled bleeding|mild bleeding observed but controlled/.test(blob)) tech += 0.5;
        if (/cvs_partial_clearance|partial clearance of the hepatocystic/.test(blob) && !/exposure_insufficient/.test(blob)) {
            prog += 0.4;
        }

        const sr = String(scores.safety_risk || '').toLowerCase();
        if (sr === 'high') tech -= 0.85;
        else if (sr === 'low') tech += 0.4;

        const bs = String(scores.bleeding_severity || '').toLowerCase();
        if (bs === 'severe' || bs === 'moderate') exp -= 0.55;
        if (bs === 'none' || bs === 'mild') exp += 0.2;

        const roundHalf = (x) => Math.round(Math.max(1, Math.min(5, x)) * 2) / 2;
        return {
            ...scores,
            exposure_quality: roundHalf(exp),
            progression_quality: roundHalf(prog),
            technical_control: roundHalf(tech)
        };
    }

    /**
     * Real VLM analyzer function for PhaseClipAnalyzer.setAnalyzer
     */
    async function analyzeWithRealVLM(options) {
        const { clip, phaseMeta, clipRole, captureFrame } = options || {};
        if (!clip?.clip_id) return null;

        const frames = await prepareClipFrames(clip, captureFrame);
        if (frames.length < 3) {
            if (DEBUG()) console.warn('[VLM Analyzer Adapter] Insufficient frames for', clip.clip_id);
            return null;
        }

        const imageB64 = frames.map(f => {
            let d = f.imageData;
            if (typeof d === 'string' && !d.startsWith('data:')) return `data:image/jpeg;base64,${d}`;
            return d;
        }).filter(Boolean);

        const timestamps = frames.map(f => f.t);
        const phaseId = phaseMeta?.phase_id || 'Preparation';
        const isCTD = phaseId === 'CalotTriangleDissection';

        const objective = phaseMeta?.objective;
        const objectiveText = typeof objective === 'object' ? (objective?.primary_goal || '') : '';
        let primaryMetric = clip.primary_metric;
        if (primaryMetric == null && typeof global.mapRoleToPrimaryMetric === 'function') {
            primaryMetric = global.mapRoleToPrimaryMetric(clipRole, isCTD);
        }
        const metadata = {
            phase_id: phaseId,
            type: clipRole || 'clip',
            reason: `Clip ${clip.clip_id} for ${clipRole || 'assessment'}`,
            clip_role: clipRole,
            pipeline_mode: 'vlm_first',
            clip_id: clip.clip_id,
            is_ctd: isCTD,
            phase_objective: objectiveText,
            objective: objectiveText,
            primary_metric: primaryMetric || ''
        };

        try {
            const res = await fetch('/api/vlm/analyze-clip', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ frames: imageB64, timestamps, metadata })
            });

            if (!res.ok) {
                const err = await res.text();
                throw new Error(err || `HTTP ${res.status}`);
            }

            const backend = await res.json();
            const normalized = normalizeBackendResponse(backend, clip, clipRole);

            if (DEBUG()) {
                const range = `${(clip.start_t || 0).toFixed(0)}s-${(clip.end_t || 0).toFixed(0)}s`;
                console.log(`[VLM Analyzer Adapter] === Clip ${clip.clip_id} (${range}) role=${clipRole} ===`);
                console.log('  分数:', normalized.scores);
                console.log('  为何重要:', normalized.why_clip_matters || normalized.summary);
                console.log('  supports_objective:', normalized.supports_objective);
                (normalized.findings || []).forEach((f, i) => {
                    console.log(`  finding[${i}]: ${f.type} [${f.severity}] "${(f.description || '').slice(0, 80)}"`);
                });
            }

            return normalized;
        } catch (e) {
            console.warn('[VLM Analyzer Adapter] Failed:', clip.clip_id, e?.message);
            return null;
        }
    }

    /**
     * Initialize: register real analyzer with PhaseClipAnalyzer.
     * Call this when USE_REAL_VLM_ANALYZER is true.
     */
    function init() {
        if (typeof global.PhaseClipAnalyzer === 'undefined') {
            console.warn('[VLM Analyzer Adapter] PhaseClipAnalyzer not loaded');
            return false;
        }
        global.PhaseClipAnalyzer.setAnalyzer(analyzeWithRealVLM);
        console.log('[VLM Analyzer Adapter] Real VLM analyzer registered');
        return true;
    }

    global.VLMClipAnalyzerAdapter = {
        init,
        analyzeWithRealVLM,
        prepareClipFrames,
        normalizeBackendResponse,
        refineClipScoresFromFindings,
        MIN_FRAMES,
        MAX_FRAMES
    };
})(typeof window !== 'undefined' ? window : globalThis);
