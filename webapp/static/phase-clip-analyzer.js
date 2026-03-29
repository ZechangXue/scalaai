/**
 * Phase Clip Analyzer
 * Extended output for explainability: objective_relevance, supports_objective, why_clip_matters, finding linkage
 * @module PhaseClipAnalyzer
 */

(function (global) {
    'use strict';

    let clipAnalyzer = null;

    function setAnalyzer(fn) {
        clipAnalyzer = fn;
    }

    function generateFindingId(clipId, index) {
        return `finding_${clipId}_${index}`;
    }

    /** Role-aware finding for mock: map clip role to meaningful finding type & description */
    function getRoleBasedFinding(phaseId, clipRole, clip) {
        const ts = (clip?.t_center || 0).toFixed(1);
        const isCTD = phaseId === 'CalotTriangleDissection';
        const roleMap = {
            first_structure_exposure: {
                type: 'good_exposure_progression',
                description: `Early exposure of hepatocystic triangle structures at ${ts}s.`,
                dimension: isCTD ? 'cvs_status' : 'general',
                severity: 'info'
            },
            best_exposure: {
                type: 'good_exposure_start',
                description: `Initial exposure setup at ${ts}s—adequate view for dissection.`,
                dimension: 'general',
                severity: 'info'
            },
            clear_cvs_exposure: {
                type: 'good_exposure_progression',
                description: `Clear dissection moment at ${ts}s—high clarity, low blood, structure visible.`,
                dimension: isCTD ? 'cvs_status' : 'general',
                severity: 'info'
            },
            meaningful_progress: {
                type: isCTD ? 'cvs_partial_clearance' : 'good_exposure_progression',
                description: isCTD
                    ? `Progressive dissection of Calot triangle at ${ts}s.`
                    : `Meaningful progression at ${ts}s.`,
                dimension: isCTD ? 'cvs_status' : 'general',
                severity: 'info'
            },
            cvs_progression: {
                type: 'cvs_partial_clearance',
                description: `Progression toward Critical View of Safety at ${ts}s.`,
                dimension: 'cvs_status',
                severity: 'info'
            },
            cvs_achieved: {
                type: 'cvs_achieved',
                description: `CVS criteria potentially met—cystic duct and artery identification at ${ts}s.`,
                dimension: 'cvs_status',
                severity: 'info'
            },
            result_state: {
                type: isCTD ? 'cvs_assessment_pending' : 'result_state',
                description: isCTD
                    ? `Final phase state at ${ts}s—CVS status assessed by aggregator.`
                    : `Phase completion state at ${ts}s.`,
                dimension: isCTD ? 'cvs_status' : 'general',
                severity: 'info'
            },
            risk_moment: {
                type: 'instrument_tissue_proximity',
                description: `Potential instrument-tissue proximity at ${ts}s—review for safety.`,
                dimension: 'safety',
                severity: 'moderate'
            },
            stalled_or_ineffective: {
                type: 'dissection_stalled',
                description: `Potential stall or ineffective dissection at ${ts}s.`,
                dimension: 'efficiency',
                severity: 'moderate'
            },
            stalled_dissection: {
                type: 'dissection_stalled',
                description: `Characteristic inefficient or stalled dissection event at ${ts}s.`,
                dimension: 'efficiency',
                severity: 'moderate'
            },
            persistent_ambiguity: {
                type: 'ambiguous_anatomy',
                description: `Characteristic ambiguity event at ${ts}s with anatomy not yet reliably resolved.`,
                dimension: 'anatomical_clarity',
                severity: 'moderate'
            },
            unsafe_progression: {
                type: 'unsafe_progression',
                description: `Characteristic safety-risk event at ${ts}s with progression under uncertain conditions.`,
                dimension: 'safety',
                severity: 'moderate'
            }
        };
        const mapped = roleMap[clipRole] || {
            type: 'exposure_quality_check',
            description: `Phase coverage at ${ts}s.`,
            dimension: 'general',
            severity: 'info'
        };
        return mapped;
    }

    function mockAnalyzeClip(clip, phaseMeta, clipRole) {
        const phaseId = phaseMeta?.phase_id || 'Preparation';
        const isCTD = phaseId === 'CalotTriangleDissection';
        const objectiveDim = isCTD && (clipRole === 'cvs_achieved' || clipRole === 'cvs_progression') ? 'cvs_status' : 'general';
        const relevance = clipRole === 'result_state' ? 'high' : (clipRole === 'risk_moment' ? 'high' : 'medium');
        const supportsObjective = clipRole !== 'risk_moment' && clipRole !== 'stalled_or_ineffective';

        const roleFinding = getRoleBasedFinding(phaseId, clipRole || 'transition', clip);
        const tc = Number(clip.t_center) || 0;
        const r = String(clipRole || '').toLowerCase();
        let metricTags = ['exposure', 'visibility', 'anatomical_clarity', 'safety', 'efficiency'];
        if (/risk|unsafe/.test(r)) metricTags = ['safety'];
        else if (/stall|ineffective/.test(r)) metricTags = ['efficiency'];
        else if (/ambiguity|ambiguous/.test(r)) metricTags = ['anatomical_clarity', 'visibility'];
        else if (/best_exposure|first_structure|clear_cvs/.test(r)) metricTags = ['exposure', 'visibility'];
        else if (/cvs_progression|meaningful|progress/.test(r)) metricTags = ['efficiency', 'anatomical_clarity'];
        const neg = roleFinding.severity === 'moderate' || /risk|unsafe|stall|ambiguity/.test(r);
        const findings = [{
            id: generateFindingId(clip.clip_id, 0),
            type: roleFinding.type,
            severity: roleFinding.severity,
            description: roleFinding.description,
            objective_dimension: roleFinding.dimension,
            evidence_frame: tc,
            timestamp: tc,
            metric_tags: metricTags,
            polarity: neg ? 'negative' : 'positive',
            confidence: 0.65
        }];

        return {
            clip_id: clip.clip_id,
            clip_role: clipRole || 'transition',
            summary: `Clip at ${(clip.t_center || 0).toFixed(1)}s (${clipRole || 'transition'})`,
            scores: {
                exposure_quality: 3,
                progression_quality: 3,
                technical_control: 3,
                safety_risk: 'low',
                bleeding_severity: 'none'
            },
            objective_relevance: relevance,
            supports_objective: supportsObjective,
            why_clip_matters: `This ${clipRole || 'transition'} clip is a key event for phase assessment and should be judged across exposure, visibility, anatomical clarity, safety, and efficiency.`,
            phase_objective_relevance: relevance,
            findings,
            key_moments: [{ timestamp: clip.t_center || 0, label: 'center', reason: 'Clip center frame' }],
            recommended_evidence_frames: [{ timestamp: clip.t_center || 0, reason: 'Representative frame' }],
            recommended_evidence_timestamps: [clip.t_center || 0],
            confidence: 0.5,
            scoring_source: 'mock'
        };
    }

    function normalizeAnalysis(raw) {
        if (!raw) return null;
        const f = raw.findings || [];
        const findings = f.map((x, i) => {
            const ef = x.evidence_frame != null ? Number(x.evidence_frame) : (x.timestamp != null ? Number(x.timestamp) : NaN);
            let mt = x.metric_tags;
            if (typeof mt === 'string') mt = [mt];
            if (!Array.isArray(mt)) mt = [];
            let pol = x.polarity === 'negative' || x.polarity === 'positive' ? x.polarity : undefined;
            if (!pol) {
                const blob = ((x.type || '') + ' ' + (x.description || '')).toLowerCase();
                const sev = String(x.severity || '').toLowerCase();
                if (
                    /cvs_not_achieved|bleeding_event|unsafe_maneuver|unsafe_progression|risk_moment|persistent_ambiguity|ambiguous_anatomy|stalled|stall|bleeding_complication|premature|exposure_insufficient/.test(
                        blob
                    )
                ) {
                    pol = 'negative';
                } else if (sev === 'high' && /bleed|unsafe|risk|ambiguous|obscur|not achieved|insufficient|incomplete/.test(blob)) {
                    pol = 'negative';
                } else if (sev === 'moderate' && /bleed|unsafe|risk|ambiguous|obscur/.test(blob)) {
                    pol = 'negative';
                } else {
                    pol = 'positive';
                }
            }
            let conf = x.confidence != null ? Number(x.confidence) : x.finding_confidence != null ? Number(x.finding_confidence) : NaN;
            if (!Number.isFinite(conf)) conf = 0.7;
            return {
                id: x.id || generateFindingId(raw.clip_id, i),
                type: x.type || 'unknown',
                severity: x.severity || 'medium',
                description: x.description || '',
                objective_dimension: x.objective_dimension || 'general',
                evidence_frame: Number.isFinite(ef) ? ef : undefined,
                timestamp: Number.isFinite(ef) ? ef : (x.timestamp != null ? Number(x.timestamp) : undefined),
                metric_tags: mt,
                polarity: pol,
                confidence: Math.max(0, Math.min(1, conf)),
                finding_confidence: x.finding_confidence != null ? Number(x.finding_confidence) : Math.max(0, Math.min(1, conf))
            };
        });
        const ts = raw.recommended_evidence_timestamps || (raw.recommended_evidence_frames || []).map(r => r.timestamp ?? r.t).filter(Boolean);
        return {
            ...raw,
            findings,
            recommended_evidence_timestamps: ts.length ? ts : [raw.clip_id ? 0 : 0],
            objective_relevance: raw.objective_relevance || raw.phase_objective_relevance || 'medium',
            supports_objective: raw.supports_objective !== undefined ? raw.supports_objective : (raw.phase_objective_relevance === 'high'),
            why_clip_matters: raw.why_clip_matters || raw.summary || ''
        };
    }

    async function analyzeClip(options) {
        const { clip, phaseMeta, clipRole, captureFrame } = options || {};

        if (!clip) return mockAnalyzeClip({ clip_id: 'unknown', t_center: 0 }, phaseMeta, clipRole);

        if (clipAnalyzer && typeof clipAnalyzer === 'function') {
            try {
                const result = await clipAnalyzer({ clip, phaseMeta, clipRole, captureFrame });
                if (result && result.clip_id) return normalizeAnalysis(result);
            } catch (e) {
                console.warn('[ClipAnalyzer] Analyzer failed:', e?.message);
            }
        }

        return mockAnalyzeClip(clip, phaseMeta, clipRole);
    }

    async function analyzeClips(selectedClips, phaseMeta, captureFrame) {
        const debug = typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);
        const n = (selectedClips || []).length;
        const adapter = typeof global !== 'undefined' ? global.VLMClipAnalyzerAdapter : null;
        const minFrames = adapter && adapter.MIN_FRAMES != null ? adapter.MIN_FRAMES : 5;

        /**
         * 单路 video 的 seek 无法真正并行：多个 clip 同时 prepareClipFrames 会争用 currentTime，表现为串行且可能错乱。
         * 先在主线程上按 clip 顺序预取帧写入 clip.frames，再并行只打 VLM API（网络请求可重叠）。
         */
        if (clipAnalyzer && adapter && typeof adapter.prepareClipFrames === 'function' && captureFrame) {
            let prefetched = 0;
            for (const sc of selectedClips || []) {
                const clip = sc && sc.clip;
                if (!clip) continue;
                const hasEnough =
                    Array.isArray(clip.frames) &&
                    clip.frames.length >= minFrames &&
                    clip.frames.some((f) => f && f.imageData);
                if (hasEnough) continue;
                const frames = await adapter.prepareClipFrames(clip, captureFrame);
                if (frames && frames.length >= 3) {
                    clip.frames = frames;
                    prefetched += 1;
                }
            }
            if (debug && prefetched > 0) {
                console.log(
                    `[VLM ClipAnalyzer] 已串行预取 ${prefetched}/${n} 个 clips 的帧 → 随后并行请求 VLM，phase=`,
                    phaseMeta?.phase_id
                );
            }
        } else if (debug) {
            console.log('[VLM ClipAnalyzer] 分析', n, '个 clips，phase=', phaseMeta?.phase_id, '(未预取: mock 或无 adapter)');
        }

        if (debug && clipAnalyzer && adapter?.prepareClipFrames) {
            console.log('[VLM ClipAnalyzer] 并行 POST /api/vlm/analyze-clip ×', n);
        }
        const promises = (selectedClips || []).map((sc) =>
            analyzeClip({
                clip: sc.clip,
                phaseMeta,
                clipRole: sc.role,
                captureFrame
            })
        );
        const analyses = await Promise.all(promises);
        if (debug) console.log('[VLM ClipAnalyzer] 输出 findings:', analyses.map((a) => a.findings?.[0]?.type).filter(Boolean));
        return analyses;
    }

    global.PhaseClipAnalyzer = {
        setAnalyzer,
        analyzeClip,
        analyzeClips,
        mockAnalyzeClip,
        normalizeAnalysis,
        generateFindingId
    };
})(typeof window !== 'undefined' ? window : globalThis);
