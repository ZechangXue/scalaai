/**
 * VLM Pipeline Orchestrator
 * Orchestrates: Clip Generator → Key Clip Selector → Clip Analyzer → Aggregator → (optional LLM display synthesis) → Evidence Selector
 * Preserves rich schema; provides toLegacyScoringFormat and toRichPhaseAssessment
 * @module VLMPipelineOrchestrator
 */

(function (global) {
    'use strict';

    const ENABLE_DEBUG_TRACE = typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE === true || window.localStorage?.getItem('scala_debug_trace') === '1');
    const LOG = (msg, data) => { if (ENABLE_DEBUG_TRACE && console?.log) console.log(`[VLM Pipeline] ${msg}`, data !== undefined ? data : ''); };

    /** @deprecated Prefer window.USE_CV_ASSIST — no longer read in this module */
    /** After aggregation and per-clip analysis, optional text-only LLM pass for display scores and summary */
    const SYNTHESIZE_DISPLAY_METRICS = typeof window !== 'undefined' && window.SYNTHESIZE_DISPLAY_METRICS !== false;

    /**
     * Single source of truth for CV-assisted *candidate* generation (CV seeds + merge).
     * Phase boundaries always come from state JSON (stateFrames).
     * When false: generatePhaseClips (stride sliding window) only — VLM selects clips; no CV proposer.
     * Dynamic reconstruction (VLM-driven) runs regardless when selectedClips exist.
     * @param {object} [opts] - useCvAssist | useCvAssistedClips (legacy alias)
     */
    function resolveUseCvAssist(opts) {
        const o = opts || {};
        if (o.useCvAssist === false || o.useCvAssistedClips === false) return false;
        if (o.useCvAssist === true || o.useCvAssistedClips === true) return true;
        if (typeof window !== 'undefined') {
            if (window.USE_CV_ASSIST === false) return false;
            if (window.USE_CV_ASSIST === true) return true;
            if (window.USE_CV_ASSISTED_CLIPS === false) return false;
        }
        return true;
    }

    /** @deprecated alias for resolveUseCvAssist (ignores stateFrames — kept for external callers) */
    function computeUseHybrid(stateFrames, opts) {
        return resolveUseCvAssist(opts);
    }

    function buildPhaseDisplayPayload(phaseInfo, phaseObjective, clipsForAnalysis, clipAnalyses, assessment, finalCVSResult) {
        const obj = phaseObjective?.objective;
        const primaryGoal = (typeof obj === 'object' && obj?.primary_goal) ? obj.primary_goal : (typeof obj === 'string' ? obj : '');
        const clips = (clipsForAnalysis || []).map((sc, i) => {
            const ca = clipAnalyses[i] || {};
            const c = sc.clip || {};
            const findings = ca.findings || [];
            return {
                clip_id: ca.clip_id || c.clip_id,
                role: sc.role || ca.clip_role,
                time_range_sec: [c.start_t ?? 0, c.end_t ?? 0],
                summary: String(ca.summary || '').slice(0, 500),
                scores: ca.scores || {},
                finding_types: findings.map(f => f.type).slice(0, 15),
                finding_severities: findings.map(f => f.severity).slice(0, 15),
                supports_objective: ca.supports_objective,
                is_final_cvs_window: !!c._is_final_cvs_window,
                final_cvs_slot: c._final_cvs_slot || null
            };
        });
        return {
            phase_id: phaseInfo?.phase_id,
            phase_name: phaseInfo?.phase_name || phaseInfo?.phase_id,
            primary_goal: String(primaryGoal).slice(0, 800),
            clips,
            aggregated: {
                objective_status: assessment?.objective_assessment?.status,
                objective_reason: String(assessment?.objective_assessment?.reason || '').slice(0, 500),
                layer3_visibility: assessment?.scores?.visibility,
                layer3_safety: assessment?.scores?.safety,
                layer3_efficiency: assessment?.scores?.efficiency,
                overall_phase_grade_aggregator: assessment?.overall_phase_grade
            },
            cvs_dedicated: finalCVSResult ? {
                cvs_status: finalCVSResult.cvs_status,
                confidence: finalCVSResult.confidence,
                notes: String(finalCVSResult.notes || '').slice(0, 400)
            } : null,
            cvs_assessment_ui: assessment?.cvs_assessment || null
        };
    }

    /** Match clinical-report negative-finding heuristics for evidence_type on legacy rows */
    function findingIsNegativeForEvidence(f) {
        if (!f) return false;
        if (f.polarity === 'negative') return true;
        if (f.polarity === 'positive') return false;
        const t = ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
        const sev = String(f.severity || '').toLowerCase();
        if (/cvs_not_achieved|bleeding_event|unsafe_maneuver|unsafe_progression|risk_moment|persistent_ambiguity|ambiguous_anatomy|stalled|stall|bleeding_complication|premature/.test(t)) return true;
        if (sev === 'high' && /bleed|unsafe|risk|ambiguous|obscur|not achieved|insufficient|incomplete/.test(t)) return true;
        if (sev === 'moderate' && /bleed|unsafe|risk|ambiguous|obscur/.test(t)) return true;
        return false;
    }

    /**
     * One legacy evidence row per aggregated finding: timestamp = VLM evidence_frame (no selector / no borrowing).
     * image_data 在 Step 5 由 captureFrame(与送 VLM 的截帧同源) 填充。
     */
    function buildEvidenceRowsFromFindings(findings) {
        if (!findings || !findings.length) return [];
        const out = [];
        for (const f of findings) {
            if (!f) continue;
            const typ = String(f.type || '').toLowerCase();
            if (typ === 'no_specific_finding' || typ === 'insufficient_data') continue;
            const t = f.evidence_frame != null ? Number(f.evidence_frame) : (f.timestamp != null ? Number(f.timestamp) : NaN);
            if (!Number.isFinite(t)) continue;
            const neg = findingIsNegativeForEvidence(f);
            const rationale = (f.description || '').slice(0, 800);
            out.push({
                timestamp: t,
                ts: t,
                reason: rationale,
                rationale,
                evidence_type: neg ? 'negative' : 'positive',
                supports_finding_id: f.id != null ? String(f.id) : '',
                supports_finding_type: f.type || '',
                supports_objective_dimension: f.objective_dimension || '',
                metric_tags: Array.isArray(f.metric_tags) ? f.metric_tags : [],
                polarity: f.polarity || (neg ? 'negative' : 'positive'),
                confidence: f.confidence != null ? Number(f.confidence) : undefined
            });
        }
        return out;
    }

    /**
     * 与 clip 分析相同：captureFrame(t) → { imageData }，写入 evidence.image_data（报告只认有图行）。
     */
    async function captureFrameToImageData(t, captureFrame) {
        if (!captureFrame || typeof captureFrame !== 'function') return null;
        try {
            const r = await captureFrame(Number(t));
            const img = r && (r.imageData != null ? r.imageData : r.image_data);
            if (img != null && String(img).length > 80) return String(img);
        } catch (e) {
            LOG(`Step 5: captureFrame failed at ${t}:`, e && e.message ? e.message : e);
        }
        return null;
    }

    async function enrichEvidenceRowsWithCapture(rows, captureFrame) {
        if (!rows || !rows.length) return [];
        const out = [];
        for (const row of rows) {
            const t = row.timestamp;
            const imageData = await captureFrameToImageData(t, captureFrame);
            if (!imageData) {
                LOG(`Step 5: skip finding evidence (no image at ${typeof t === 'number' ? t.toFixed(2) : t}s)`);
                continue;
            }
            out.push({
                ...row,
                image_data: imageData,
                rationale: row.rationale || row.reason || ''
            });
        }
        return out;
    }

    async function fetchPhaseDisplayMetrics(payload) {
        try {
            const res = await fetch('/api/vlm/synthesize-phase-display-metrics', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            if (!res.ok) {
                const t = await res.text();
                console.warn('[VLM Pipeline] synthesize-phase-display-metrics HTTP', res.status, (t || '').slice(0, 180));
                return null;
            }
            return await res.json();
        } catch (e) {
            console.warn('[VLM Pipeline] synthesize-phase-display-metrics:', e?.message);
            return null;
        }
    }

    /**
     * Run full VLM-first pipeline for a single phase.
     * useCvAssist true: CV seeds + coarse merge for candidates. false: stride-only candidates (VLM selects).
     * Dynamic reconstruction (VLM) runs whenever selectedClips exist (independent of CV assist).
     */
    async function runPhasePipeline(phaseInfo, captureFrame, options) {
        const opts = options || {};
        const stateFrames = opts.stateFrames || null;
        const useCvAssist = resolveUseCvAssist(opts);
        let cvProposals = [];

        const phaseName = phaseInfo?.phase_name || phaseInfo?.phase_id || '?';
        const isCTD = phaseInfo?.phase_id === 'CalotTriangleDissection';
        const modeTag = useCvAssist ? '[CV-assist candidates]' : '[VLM-only candidates]';
        LOG(`========== 开始评估 Phase: ${phaseName} (${phaseInfo?.start_ts?.toFixed(1)}s - ${phaseInfo?.end_ts?.toFixed(1)}s) ${modeTag} ==========`);

        const PhaseClipGenerator = global.PhaseClipGenerator;
        const PhaseKeyClipSelector = global.PhaseKeyClipSelector;
        const PhaseClipAnalyzer = global.PhaseClipAnalyzer;
        const PhaseAssessmentAggregator = global.PhaseAssessmentAggregator;
        const PhaseObjectives = global.PhaseObjectives;
        const DynamicClipReconstructor = global.DynamicClipReconstructor;
        const FinalCVSModule = global.FinalCVSModule;

        if (!PhaseClipGenerator || !PhaseKeyClipSelector || !PhaseClipAnalyzer ||
            !PhaseAssessmentAggregator || !PhaseObjectives) {
            throw new Error('VLM Pipeline: required modules not loaded');
        }

        const phaseObjective = PhaseObjectives.getPhaseObjective(phaseInfo.phase_id);
        const phaseDurationSec = Math.max(0, (phaseInfo?.end_ts ?? 0) - (phaseInfo?.start_ts ?? 0));
        const PhaseClipConfig = global.PhaseClipConfig;
        if (PhaseClipConfig?.getAdaptiveClipCount) {
            phaseObjective.max_key_clips = PhaseClipConfig.getAdaptiveClipCount(phaseInfo.phase_id, phaseDurationSec);
        }
        LOG(`Step 0: Phase objective loaded`, { primary_goal: phaseObjective?.objective?.primary_goal?.slice(0, 60) + '...', max_key_clips: phaseObjective.max_key_clips });

        const clipDuration = PhaseClipGenerator.getClipDurationForPhase ? PhaseClipGenerator.getClipDurationForPhase(phaseInfo.phase_id) : 3;
        let candidateClips;
        const canUseCvSeeds = useCvAssist && stateFrames && stateFrames.length > 0 && PhaseClipGenerator.generateCoarseCandidatesWithCVSeeds;
        if (canUseCvSeeds) {
            LOG(`Step 1a: CV key frame proposals + coarse candidates (CV assist)...`);
            const coarse = await PhaseClipGenerator.generateCoarseCandidatesWithCVSeeds({
                phaseInfo,
                stateFrames,
                clipDuration,
                stride: 1.5,
                captureFrame
            });
            candidateClips = coarse.clips;
            cvProposals = coarse.cvSeeds || [];
            LOG(`Step 1a 输出: ${candidateClips.length} 个候选 (含 ${cvProposals.filter(s=>s.is_risk).length} 个 risk seeds)`);
        } else {
            if (useCvAssist && (!stateFrames || stateFrames.length === 0)) {
                LOG(`Step 1: CV assist requested but no stateFrames — falling back to stride-only candidates`);
            }
            LOG(`Step 1: 生成候选 clips (phase-aware duration=${clipDuration}s, stride=1.5s, no CV seeds)...`);
            candidateClips = await PhaseClipGenerator.generatePhaseClips({
                phaseInfo,
                clipDuration,
                stride: 1.5,
                captureFrame
            });
        }

        if (!candidateClips || candidateClips.length === 0) {
            LOG(`Step 1 输出: 0 个候选 clips → 返回空结果`);
            const emptyResult = {
                assessment: {
                    phase_id: phaseInfo.phase_id,
                    objective_assessment: { status: 'not_achieved', reason: 'No clips generated for phase.' },
                    scores: { visibility: 3, safety: 3, efficiency: 3 },
                    overall_phase_grade: 'C',
                    overall_phase_summary: 'Insufficient data.',
                    findings: [{ id: 'insufficient', type: 'insufficient_data', severity: 'low', description: 'Phase too short or no frames.' }],
                    recommendations: ['Review phase segmentation.']
                },
                evidence: [],
                selectedClips: [],
                clipAnalyses: [],
                phase_objective: phaseObjective
            };
            if (ENABLE_DEBUG_TRACE) emptyResult._trace = { candidate_clips: [], selected_clips: [], rejected_clips: [], aggregation_trace: null };
            return emptyResult;
        }

        const candidateTable = candidateClips.map((c, i) => ({
            '#': i + 1,
            clip_id: c.clip_id,
            时间范围: `${(c.start_t || 0).toFixed(1)}s - ${(c.end_t || 0).toFixed(1)}s`,
            t_center: (c.t_center || 0).toFixed(1) + 's',
            duration: (c.duration || 0).toFixed(1) + 's'
        }));
        LOG(`Step 1 输出: ${candidateClips.length} 个候选 clips (VLM 将从中选择关键 clips):`);
        if (ENABLE_DEBUG_TRACE && console?.table) console.table(candidateTable);
        else LOG('', candidateTable);

        LOG(`Step 2: 选择关键 clips (max_key_clips=${phaseObjective?.max_key_clips ?? 5})...`);
        const selectedClips = await PhaseKeyClipSelector.selectKeyClipsForPhase({
            phaseId: phaseInfo.phase_id,
            candidateClips,
            phaseObjective,
            captureFrame,
            useCvAssist
        });

        if (!selectedClips || selectedClips.length === 0) {
            LOG(`Step 2: selector 返回空，使用 heuristic 回退`);
            const fallback = PhaseKeyClipSelector.heuristicSelectKeyClips(
                candidateClips,
                phaseInfo.phase_id,
                phaseObjective.max_key_clips ?? 5,
                phaseObjective,
                useCvAssist
            );
            selectedClips.push(...fallback);
        }

        const selectedTable = (selectedClips || []).map((sc, i) => {
            const c = sc.clip;
            return {
                '#': i + 1,
                clip_id: c?.clip_id || '?',
                时间范围: c ? `${(c.start_t || 0).toFixed(1)}s - ${(c.end_t || 0).toFixed(1)}s` : '?',
                t_center: (c?.t_center || 0).toFixed(1) + 's',
                role: sc.role || '?',
                source: sc.selection_source || '?',
                reason: (sc.reason || sc.selection_reason || '').slice(0, 50)
            };
        });
        LOG(`Step 2 输出: VLM 选中的 ${selectedClips?.length || 0} 个关键 clips:`);
        if (ENABLE_DEBUG_TRACE && console?.table) console.table(selectedTable);
        else LOG('', selectedTable);

        if (isCTD && FinalCVSModule?.resolveTwoJudgmentSubwindows) {
            LOG(`Step 2a: Final CVS — VLM 双判定子窗口（外层固定最后 15s 内裁剪，不越界）...`);
            try {
                const sub = await FinalCVSModule.resolveTwoJudgmentSubwindows(phaseInfo, captureFrame);
                const finals = (selectedClips || [])
                    .filter(sc => sc?.clip?._is_final_cvs_window)
                    .sort((a, b) => (a.clip._final_cvs_slot || 0) - (b.clip._final_cvs_slot || 0));
                const clips = sub?.clips || [];
                for (let i = 0; i < finals.length; i++) {
                    const c = finals[i].clip;
                    const w = clips[i];
                    if (!w || typeof w.sub_start_ts !== 'number' || typeof w.sub_end_ts !== 'number') continue;
                    c._final_cvs_outer_start = sub.outer_start_ts;
                    c._final_cvs_outer_end = sub.outer_end_ts;
                    c.start_t = w.sub_start_ts;
                    c.end_t = w.sub_end_ts;
                    c.t_center = (w.sub_start_ts + w.sub_end_ts) / 2;
                    c.duration = w.sub_end_ts - w.sub_start_ts;
                    c._judgment_subwindow_resolved = true;
                    c._subwindow_rationale = w.rationale || '';
                    c._use_full_judgment_window = false;
                }
                if (ENABLE_DEBUG_TRACE) {
                    finals.forEach((sc, idx) => {
                        const c = sc.clip;
                        if (!c) return;
                        console.log(`[VLM Pipeline] Final CVS clip ${idx + 1}:`, c.start_t?.toFixed(1), '-', c.end_t?.toFixed(1), 's | outer:', c._final_cvs_outer_start?.toFixed(1), '-', c._final_cvs_outer_end?.toFixed(1));
                    });
                }
            } catch (e) {
                console.warn('[VLM Pipeline] resolveTwoJudgmentSubwindows failed:', e?.message);
            }
        } else if (isCTD && FinalCVSModule?.resolveJudgmentSubwindow) {
            LOG(`Step 2a: Final CVS — VLM 判定子窗口（单窗口回退）...`);
            try {
                const sub = await FinalCVSModule.resolveJudgmentSubwindow(phaseInfo, captureFrame);
                for (const sc of selectedClips || []) {
                    if (!sc?.clip?._is_final_cvs_window) continue;
                    const c = sc.clip;
                    c._final_cvs_outer_start = sub.outer_start_ts;
                    c._final_cvs_outer_end = sub.outer_end_ts;
                    c.start_t = sub.sub_start_ts;
                    c.end_t = sub.sub_end_ts;
                    c.t_center = (sub.sub_start_ts + sub.sub_end_ts) / 2;
                    c.duration = sub.sub_end_ts - sub.sub_start_ts;
                    c._judgment_subwindow_resolved = true;
                    c._subwindow_rationale = sub.rationale || '';
                    c._use_full_judgment_window = !!sub.use_full_window;
                }
            } catch (e) {
                console.warn('[VLM Pipeline] resolveJudgmentSubwindow failed:', e?.message);
            }
        }

        const selectedIds = new Set((selectedClips || []).map(sc => sc.clip?.clip_id));
        const rejectedClips = (candidateClips || []).filter(c => !selectedIds.has(c.clip_id));
        if (rejectedClips.length > 0) {
            LOG(`  → 已拒绝 ${rejectedClips.length} 个 clips:`);
            const rejectedTable = rejectedClips.map((c, i) => ({
                clip_id: c.clip_id,
                时间范围: `${(c.start_t || 0).toFixed(1)}s - ${(c.end_t || 0).toFixed(1)}s`,
                t_center: (c.t_center || 0).toFixed(1) + 's'
            }));
            if (ENABLE_DEBUG_TRACE && console?.table) console.table(rejectedTable);
        }

        let clipsForAnalysis = selectedClips;
        const useDynamicRecon = !!(selectedClips && selectedClips.length > 0 && DynamicClipReconstructor?.reconstructClipsWithVLM);
        if (useDynamicRecon) {
            LOG(`Step 2b: Dynamic clip reconstruction (VLM-driven; always on when clips exist)...`);
            clipsForAnalysis = await DynamicClipReconstructor.reconstructClipsWithVLM(selectedClips, phaseInfo, captureFrame);
            if (ENABLE_DEBUG_TRACE) {
                clipsForAnalysis.forEach((sc, i) => {
                    const c = sc.clip;
                    console.log(`  Reconstructed ${i + 1}: ${c?.clip_id} [${sc.role}] ${(c?.start_t || 0).toFixed(1)}s-${(c?.end_t || 0).toFixed(1)}s`);
                });
            }
        }

        if (typeof global.attachPrimaryMetricToClips === 'function') {
            global.attachPrimaryMetricToClips(clipsForAnalysis, isCTD);
        } else if (typeof global.mapRoleToPrimaryMetric === 'function') {
            (clipsForAnalysis || []).forEach((sc) => {
                const pm = global.mapRoleToPrimaryMetric(sc.role, isCTD);
                sc.primary_metric = pm;
                if (sc.clip) sc.clip.primary_metric = pm;
            });
        }

        let clipAnalyses;
        let finalCVSResult = null;
        const runClipAnalysis = () => PhaseClipAnalyzer.analyzeClips(clipsForAnalysis, phaseObjective, captureFrame);
        if (isCTD && FinalCVSModule?.analyzeFinalCVS) {
            const finals = (clipsForAnalysis || [])
                .filter(s => s.clip?._is_final_cvs_window)
                .sort((a, b) => (a.clip._final_cvs_slot || 0) - (b.clip._final_cvs_slot || 0));
            LOG(`Step 3a: analyze-final-cvs（${finals.length} 段）+ 各 clip 并行分析...`);
            const runDedicatedCvs = async () => {
                if (finals.length >= 2 && FinalCVSModule.mergeDualFinalCVSResults) {
                    const jw0 = finals[0].clip._judgment_subwindow_resolved
                        ? { judgment_window: { start_ts: finals[0].clip.start_t, end_ts: finals[0].clip.end_t } }
                        : {};
                    const jw1 = finals[1].clip._judgment_subwindow_resolved
                        ? { judgment_window: { start_ts: finals[1].clip.start_t, end_ts: finals[1].clip.end_t } }
                        : {};
                    const [r1, r2] = await Promise.all([
                        FinalCVSModule.analyzeFinalCVS(phaseInfo, captureFrame, jw0),
                        FinalCVSModule.analyzeFinalCVS(phaseInfo, captureFrame, jw1)
                    ]);
                    return FinalCVSModule.mergeDualFinalCVSResults(r1, r2);
                }
                const fc = finals[0]?.clip;
                const jw = fc && fc._judgment_subwindow_resolved
                    ? { start_ts: fc.start_t, end_ts: fc.end_t }
                    : null;
                return FinalCVSModule.analyzeFinalCVS(phaseInfo, captureFrame, jw ? { judgment_window: jw } : {});
            };
            const [analyses, cvs] = await Promise.all([runClipAnalysis(), runDedicatedCvs()]);
            clipAnalyses = analyses;
            finalCVSResult = cvs;
        } else {
            LOG(`Step 3: 分析选中的 clips (${clipsForAnalysis?.length || 0} 个)...`);
            clipAnalyses = await runClipAnalysis();
        }
        if (ENABLE_DEBUG_TRACE) {
            LOG(`Step 3 输出: 完整 per-clip 分析见上方 [VLM Analyzer Adapter] 日志`);
            clipAnalyses?.forEach((ca, i) => {
                const sc = clipsForAnalysis?.[i];
                const role = sc?.role || '?';
                const range = sc?.clip ? `${(sc.clip.start_t || 0).toFixed(0)}s-${(sc.clip.end_t || 0).toFixed(0)}s` : '?';
                console.log(`[VLM Pipeline] Clip ${i + 1}/${clipAnalyses.length}: ${ca.clip_id} [${role}] ${range} | scores:`, ca.scores, '| findings:', (ca.findings || []).map(f => f.type).join(', ') || '—');
            });
        } else {
            LOG(`Step 3 输出: clip analyses 完成`, clipAnalyses?.map((ca, i) => ({ clip: ca.clip_id, finding: ca.findings?.[0]?.type })));
        }

        LOG(`Step 4: 聚合评估 (objective-first + policy caps + 分数)...`);
        const assessment = PhaseAssessmentAggregator.aggregate(clipsForAnalysis, clipAnalyses, phaseObjective, { dedicatedFinalCVS: finalCVSResult });
        if (ENABLE_DEBUG_TRACE) {
            console.log('[VLM Pipeline] === Step 4 聚合结果 ===');
            console.log('  客观判断:', assessment.objective_assessment?.status, '|', assessment.objective_assessment?.reason);
            if (assessment.cvs_assessment) console.log('  CVS:', assessment.cvs_assessment.status, '|', assessment.cvs_assessment.reason);
            console.log('  分数: visibility=', assessment.scores?.visibility, 'safety=', assessment.scores?.safety, 'efficiency=', assessment.scores?.efficiency);
            console.log('  最终等级:', assessment.overall_phase_grade);
        }
        LOG(`Step 4 输出:`, { grade: assessment.overall_phase_grade, obj_status: assessment.objective_assessment?.status, cvs: assessment.cvs_assessment?.status, scores: assessment.scores });

        if (SYNTHESIZE_DISPLAY_METRICS) {
            LOG(`Step 4b: LLM display synthesis (per-clip summaries only, no video)...`);
            try {
                const payload = buildPhaseDisplayPayload(phaseInfo, phaseObjective, clipsForAnalysis, clipAnalyses, assessment, finalCVSResult);
                const dm = await fetchPhaseDisplayMetrics(payload);
                if (dm && typeof dm.visibility === 'number' && typeof dm.safety === 'number' && typeof dm.efficiency === 'number') {
                    assessment.display_metrics = dm;
                    if (ENABLE_DEBUG_TRACE) {
                        console.log('[VLM Pipeline] Step 4b display_metrics (LLM):', dm.visibility, dm.safety, dm.efficiency, '|', dm.overall_grade);
                    }
                }
            } catch (e) {
                console.warn('[VLM Pipeline] Step 4b display synthesis failed:', e?.message);
            }
        }

        LOG(`Step 5: evidence from VLM findings + captureFrame(evidence_frame) — 每条必须有截帧图...`);
        const rawEvidence = buildEvidenceRowsFromFindings(assessment.findings || []);
        const finalEvidence = await enrichEvidenceRowsWithCapture(rawEvidence, captureFrame);
        LOG(
            `Step 5 输出: ${finalEvidence.length}/${rawEvidence.length} 条 evidence (有图; 截帧失败已跳过)`,
            finalEvidence.slice(0, 5).map((e) => ({ t: e.timestamp?.toFixed(1), type: e.supports_finding_type }))
        );

        LOG(`========== Phase ${phaseName} 评估完成: ${assessment.display_metrics?.overall_grade || assessment.overall_phase_grade} ==========`);
        const result = {
            assessment,
            evidence: finalEvidence,
            selectedClips: clipsForAnalysis,
            clipAnalyses,
            phase_objective: phaseObjective
        };

        if (ENABLE_DEBUG_TRACE) {
            result._trace = {
                phase_duration_sec: phaseDurationSec,
                clip_duration_used: clipDuration,
                use_cv_assist: useCvAssist,
                use_dynamic_reconstruction: useDynamicRecon,
                cv_proposals_count: cvProposals.length,
                cv_risk_seeds_count: (cvProposals || []).filter(s => s.is_risk).length,
                candidate_clips: candidateClips.map(c => ({ clip_id: c.clip_id, start_t: c.start_t, end_t: c.end_t, _cv_seed: c._cv_seed })),
                selected_clips: clipsForAnalysis.map(sc => ({ clip_id: sc.clip?.clip_id, role: sc.role, source: sc.selection_source })),
                reconstructed_clips: useDynamicRecon && clipsForAnalysis ? clipsForAnalysis.map(sc => ({ clip_id: sc.clip?.clip_id, role: sc.role, range: sc.clip ? `${(sc.clip.start_t||0).toFixed(1)}-${(sc.clip.end_t||0).toFixed(1)}s` : '?' })) : null,
                dedicated_final_cvs: finalCVSResult ? {
                    cvs_status: finalCVSResult.cvs_status,
                    confidence: finalCVSResult.confidence,
                    dual_clip_results: finalCVSResult.dual_clip_results || null
                } : null,
                rejected_clips: rejectedClips.map(c => ({ clip_id: c.clip_id })),
                clip_analyses: clipAnalyses.map(ca => ({ clip_id: ca.clip_id, findings_count: (ca.findings || []).length })),
                aggregation_trace: {
                    objective_status: assessment.objective_assessment?.status,
                    cvs_status: assessment.cvs_assessment?.status,
                    grade: assessment.overall_phase_grade
                },
                final_evidence_count: finalEvidence.length,
                evidence_source: 'vlm_findings_evidence_frame',
                selector_trace: null
            };
        }

        return result;
    }

    /**
     * Rich phase assessment - preserves full pipeline output
     */
    function toRichPhaseAssessment(pipelineResult, phaseInfo) {
        const phaseObjective = pipelineResult.phase_objective || global.PhaseObjectives?.getPhaseObjective(phaseInfo?.phase_id);
        return {
            phase_id: phaseInfo?.phase_id,
            phase_name: phaseInfo?.phase_name || phaseObjective?.phase_name,
            objective: phaseObjective?.objective,
            assessment: pipelineResult.assessment,
            evidence: pipelineResult.evidence,
            selected_clips: pipelineResult.selectedClips,
            clip_analyses: pipelineResult.clipAnalyses,
            trace: pipelineResult._trace
        };
    }

    /**
     * Legacy format for compatibility with existing UI/report
     */
    function toLegacyScoringFormat(pipelineResult, phaseInfo) {
        const a = pipelineResult.assessment;
        const scores = a.scores || {};
        const dm = a.display_metrics;
        const clamp15 = (v, fallback) => {
            const n = Number(v);
            if (Number.isFinite(n)) return Math.min(5, Math.max(1, Math.round(n)));
            return fallback;
        };
        const vis = clamp15(dm?.visibility, scores.visibility ?? 3);
        const saf = clamp15(dm?.safety, scores.safety ?? 3);
        const eff = clamp15(dm?.efficiency, scores.efficiency ?? 3);
        const summaryText = (dm?.summary && String(dm.summary).trim())
            ? dm.summary
            : (a.overall_phase_summary || '');
        const legacy = {
            visibility: vis,
            safety: saf,
            efficiency: eff,
            bleeding: 'no_bleeding',
            overall_score: (vis + saf + eff) / 3,
            overall_grade: dm?.overall_grade || a.overall_phase_grade || 'B',
            notes: summaryText,
            rationale: summaryText,
            display_metric_notes: dm?.metric_notes || null,
            scores_source: dm ? 'llm_synthesis' : 'aggregator',
            layer3_scores: dm ? { visibility: scores.visibility, safety: scores.safety, efficiency: scores.efficiency } : undefined,
            confidence: 0.85,
            is_manual_override: false,
            scoring_source: 'VLM_Pipeline',
            evidence: (pipelineResult.evidence || []).map((e, i) => ({
                ts: e.timestamp,
                frame_index: i,
                metric_tags: [e.evidence_type, e.supports_finding_type || e.supports_finding],
                rationale: e.rationale || e.reason || '',
                image_data: e.image_data,
                evidence_type: e.evidence_type,
                supports_finding_id: e.supports_finding_id,
                supports_objective_dimension: e.supports_objective_dimension
            })),
            evidence_moments: (pipelineResult.selectedClips || []).map((sc, i) => ({
                moment: {
                    start_t: sc.clip?.start_t,
                    end_t: sc.clip?.end_t,
                    type: sc.role,
                    reason: sc.reason,
                    _is_final_cvs_window: !!sc.clip?._is_final_cvs_window
                },
                analysis: pipelineResult.clipAnalyses?.[i]
            })),
            cvs_assessment: a.cvs_assessment,
            findings: a.findings,
            recommendations: a.recommendations,
            objective_assessment: a.objective_assessment,
            display_metrics: a.display_metrics || null
        };
        if (pipelineResult._trace) legacy._trace = pipelineResult._trace;
        return legacy;
    }

    global.VLMPipelineOrchestrator = {
        runPhasePipeline,
        toLegacyScoringFormat,
        toRichPhaseAssessment,
        ENABLE_DEBUG_TRACE,
        resolveUseCvAssist,
        computeUseHybrid
    };
})(typeof window !== 'undefined' ? window : globalThis);
