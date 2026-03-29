/**
 * Phase Scoring Service
 *
 * AI-assisted phase assessment with two paths:
 * - AI path (USE_AI_PHASE_ASSESSMENT): PhaseMomentSelector → PhaseVideoAnalyzer → PhaseTemporalAggregator → PhaseScoreFusionEngine
 * - Legacy path: rule-based CV scoring + selectEvidenceFrames
 *
 * Set window.USE_V4_SELECTOR = true to use phase-specific Cholec-aware selector (PhaseMomentSelectorV4)
 * Set window.USE_V2_ANALYZER = true to use clip-level temporal reasoning analyzer (PhaseVideoAnalyzerV2)
 * Set window.USE_V2_FUSION = true to use semantic-primary scoring fusion (PhaseScoreFusionV2)
 */

const USE_AI_PHASE_ASSESSMENT = true;

class PhaseScoringService {
    constructor() {
        this.stateData = null;
        this.videoName = null;
    }

    /**
     * Load state JSON for scoring
     */
    async loadStateData(videoName) {
        try {
            this.videoName = videoName;
            // 两种命名: {stem}_state.json (后端) 或 {base}_demo_state.json (使用指南)
            const base = videoName.replace(/_demo$/, '');
            const urls = [
                '/llm/outputs/' + videoName + '_state.json',
                '/llm/outputs/' + base + '_demo_state.json'
            ];
            let response = await fetch(urls[0]);
            if (!response.ok) response = await fetch(urls[1]);
            if (!response.ok) {
                this.stateData = null;
                console.warn('[Scoring] State file not found:', urls);
                return false;
            }
            this.stateData = await response.json();
            return true;
        } catch (error) {
            this.stateData = null;
            console.error('[Scoring] Error loading state data:', error);
            return false;
        }
    }

    clearStateData() {
        this.stateData = null;
        this.videoName = null;
    }

    /**
     * Detect phase at given timestamp
     * Returns: { phase_name, start_ts, end_ts, confidence }
     */
    detectPhaseAtTime(currentTime) {
        if (!this.stateData || !this.stateData.frames) {
            return null;
        }

        // Find current frame
        let currentFrame = null;
        for (const frame of this.stateData.frames) {
            if (frame.t > currentTime) break;
            currentFrame = frame;
        }

        if (!currentFrame || !currentFrame.phase) {
            return null;
        }

        const phaseName = currentFrame.phase;

        // Find phase segment boundaries
        const segment = this.findPhaseSegment(phaseName, currentTime);
        
        return {
            phase_name: this.formatPhaseName(phaseName),
            phase_id: phaseName,
            start_ts: segment.start_ts,
            end_ts: segment.end_ts,
            confidence: 0.85
        };
    }

    /**
     * Find the continuous segment of a phase around given time
     */
    findPhaseSegment(phaseId, currentTime) {
        const frames = this.stateData.frames;
        let start_ts = currentTime;
        let end_ts = currentTime;

        // Find start boundary (scan backwards)
        for (let i = frames.length - 1; i >= 0; i--) {
            if (frames[i].t <= currentTime && frames[i].phase === phaseId) {
                start_ts = frames[i].t;
            } else if (frames[i].t < currentTime) {
                break;
            }
        }

        // Find end boundary (scan forwards)
        for (let i = 0; i < frames.length; i++) {
            if (frames[i].t >= currentTime && frames[i].phase === phaseId) {
                end_ts = frames[i].t;
            } else if (frames[i].t > currentTime) {
                break;
            }
        }

        return { start_ts, end_ts };
    }

    /**
     * Auto-score phase assessment metrics
     * Uses AI path when USE_AI_PHASE_ASSESSMENT and modules available; else legacy CV path.
     * @param {Object} phaseInfo - { phase_name, phase_id, start_ts, end_ts }
     * @param {number} currentTime - Video timestamp
     * @param {Object} options - { captureFrame, useCvAssist?: boolean, useCvAssistedClips?: boolean }
     *        useCvAssist false: stride-only candidates + VLM selector; dynamic recon still runs. Phase from state JSON.
     */
    async scorePhase(phaseInfo, currentTime, options = {}) {
        const Orchestrator = typeof window !== 'undefined' ? window.VLMPipelineOrchestrator : undefined;
        const useVLMPipe = (typeof window !== 'undefined' && window.USE_VLM_PIPELINE === true) &&
            Orchestrator && typeof Orchestrator.runPhasePipeline === 'function';
        console.log('[Scoring] useVLMPipe=', useVLMPipe, 'USE_VLM_PIPELINE=', window?.USE_VLM_PIPELINE, 'Orchestrator=', Orchestrator ? 'OK' : 'missing');
        if (useVLMPipe && Orchestrator) {
            try {
                const captureFrame = options.captureFrame || (async (t) => {
                    if (typeof captureVideoFrameSync === 'function') {
                        const data = await captureVideoFrameSync(t);
                        return { imageData: data };
                    }
                    return null;
                });
                const stateFrames = this.stateData?.frames ? this.getPhaseFrames(phaseInfo.start_ts, phaseInfo.end_ts) : null;
                const pipelineOpts = { stateFrames };
                if (options.useCvAssist !== undefined) {
                    pipelineOpts.useCvAssist = options.useCvAssist;
                } else if (options.useCvAssistedClips !== undefined) {
                    pipelineOpts.useCvAssistedClips = options.useCvAssistedClips;
                }
                const pipelineResult = await Orchestrator.runPhasePipeline(phaseInfo, captureFrame, pipelineOpts);
                const result = Orchestrator.toLegacyScoringFormat(pipelineResult, phaseInfo);
                console.log('[Scoring] VLM Pipeline OK, scoring_source:', result?.scoring_source);
                return result;
            } catch (err) {
                console.warn('[Scoring] VLM Pipeline failed, falling back:', err?.message || err, err);
            }
        }
        if (USE_AI_PHASE_ASSESSMENT && typeof PhaseMomentSelector !== 'undefined' &&
            typeof PhaseVideoAnalyzer !== 'undefined' && typeof PhaseTemporalAggregator !== 'undefined' &&
            typeof PhaseScoreFusionEngine !== 'undefined') {
            try {
                const result = await this.scorePhaseWithAI(phaseInfo, currentTime, options);
                console.log('[Scoring] AI path OK, scoring_source:', result?.scoring_source);
                return result;
            } catch (err) {
                console.warn('[Scoring] AI path failed, falling back to CV:', err?.message || err, err);
            }
        }
        return this.scorePhaseLegacy(phaseInfo, currentTime);
    }

    /**
     * AI-assisted scoring: moment selection → video analysis → temporal aggregation → fusion
     */
    async scorePhaseWithAI(phaseInfo, currentTime, options = {}) {
        if (!this.stateData?.frames?.length) {
            throw new Error('State data not loaded - cannot run AI assessment');
        }
        const segment = this.getPhaseFrames(phaseInfo.start_ts, phaseInfo.end_ts);
        const cvScores = {
            visibility: this.computeVisibilityScore(segment),
            safety: this.computeSafetyScore(segment),
            efficiency: this.computeEfficiencyScore(segment),
            bleeding: this.detectBleeding(segment)
        };

        const moments = (typeof window !== 'undefined' && window.USE_V4_SELECTOR === true &&
            typeof PhaseMomentSelectorV4 !== 'undefined')
            ? PhaseMomentSelectorV4.selectMomentsV4(segment, phaseInfo)
            : PhaseMomentSelector.selectMoments({
                frames: segment,
                start_ts: phaseInfo.start_ts,
                end_ts: phaseInfo.end_ts,
                phase_id: phaseInfo.phase_id
            });

        const captureFrame = options.captureFrame || (async (t) => {
            if (typeof captureVideoFrameSync === 'function') {
                const data = await captureVideoFrameSync(t);
                return { imageData: data };
            }
            return null;
        });

        const stateContext = {
            phaseFrames: segment,
            phase_id: phaseInfo.phase_id,
            start_ts: phaseInfo.start_ts,
            end_ts: phaseInfo.end_ts
        };

        const useV2 = typeof window !== 'undefined' && window.USE_V2_ANALYZER === true &&
            typeof PhaseVideoAnalyzerV2 !== 'undefined';
        const momentResults = useV2
            ? await PhaseVideoAnalyzerV2.analyzePhaseMoments(moments, stateContext, captureFrame)
            : await PhaseVideoAnalyzer.analyzePhaseMoments(moments, stateContext, captureFrame);
        const usedVLM = momentResults.some(r => r.analysis?.scoring_source === 'VLM');
        const totalTokens = momentResults.reduce((sum, r) => sum + (r.analysis?.tokens_used || 0), 0);
        console.log('[Scoring] momentResults:', momentResults.length, 'usedVLM:', usedVLM, 'sources:', momentResults.map(r => r.analysis?.scoring_source));
        if (usedVLM && totalTokens > 0) {
            console.log(`[Scoring] Phase ${phaseInfo.phase_name || phaseInfo.phase_id} 总 tokens: ${totalTokens}`);
            fetch('/api/vlm/log-phase-tokens', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    phase_id: phaseInfo.phase_id,
                    phase_name: phaseInfo.phase_name || phaseInfo.phase_id,
                    total_tokens: totalTokens
                })
            }).catch(() => {});
        }
        let aggregated, fused, evidence, rationale;
        try {
            aggregated = PhaseTemporalAggregator.aggregate(momentResults, cvScores, segment);
        } catch (e) {
            console.error('[Scoring] aggregate failed:', e);
            throw e;
        }
        try {
            const useV2Fusion = typeof window !== 'undefined' && window.USE_V2_FUSION === true &&
                typeof PhaseScoreFusionV2 !== 'undefined';
            fused = useV2Fusion
                ? PhaseScoreFusionV2.fuseFromMoments(cvScores, momentResults, phaseInfo)
                : PhaseScoreFusionEngine.fuse(aggregated, momentResults);
            if (useV2Fusion && aggregated?.temporal_context) {
                fused.temporal_context = aggregated.temporal_context;
            }
        } catch (e) {
            console.error('[Scoring] fuse failed:', e);
            throw e;
        }
        try {
            evidence = this.buildEvidenceFromMoments(momentResults);
            rationale = this.buildAIRationale(fused, aggregated);
        } catch (e) {
            console.error('[Scoring] buildEvidence/rationale failed:', e);
            throw e;
        }
        return {
            visibility: fused.visibility,
            safety: fused.safety,
            efficiency: fused.efficiency,
            bleeding: fused.bleeding,
            overall_score: fused.overall_score,
            overall_grade: fused.overall_grade,
            notes: fused.rationale || rationale.summary,
            rationale: fused.rationale || rationale.details,
            confidence: fused.confidence ?? 0.85,
            is_manual_override: false,
            scoring_source: usedVLM ? 'VLM' : 'AI',
            temporal_context: fused.temporal_context,
            evidence_moments: momentResults.map(r => ({
                moment: r.moment,
                analysis: r.analysis
            })),
            overrides_applied: fused.overrides_applied,
            evidence
        };
    }

    /**
     * Conclusion-driven evidence selection.
     * Fuses VLM/heuristic key_moments with state-based fallback (max blood, min clarity, etc.).
     * Returns 0-3 evidence per moment, ranked by importance.
     */
    selectEvidenceForMoment(moment, frames, analysis, stateFrames) {
        const EVIDENCE_MAX_PER_MOMENT = 2;
        const T_DEDUPE_TOLERANCE = 1.0;
        const candidates = [];

        const addCandidate = (t, type, rationale, evidence_type) => {
            if (t == null || isNaN(t)) return;
            const near = candidates.find(c => Math.abs(c.ts - t) < T_DEDUPE_TOLERANCE);
            if (!near) candidates.push({ ts: t, type, rationale, evidence_type });
        };

        const km = analysis?.key_moments || {};
        if (km.peak_bleeding?.t) addCandidate(km.peak_bleeding.t, 'bleeding', km.peak_bleeding.rationale || 'Peak bleeding', 'negative');
        if (km.worst_visibility?.t) addCandidate(km.worst_visibility.t, 'visibility', km.worst_visibility.rationale || 'Lowest visibility', 'negative');
        if (km.best_exposure?.t) addCandidate(km.best_exposure.t, 'exposure', km.best_exposure.rationale || 'Best structure exposure', 'positive');
        if (km.dangerous_moment?.t) addCandidate(km.dangerous_moment.t, 'safety', km.dangerous_moment.rationale || 'Dangerous proximity', 'negative');
        if (km.hesitation?.t) addCandidate(km.hesitation.t, 'progression', km.hesitation.rationale || 'Hesitation moment', 'negative');

        if (stateFrames && stateFrames.length > 0) {
            const t = (f) => f.tissues || {};
            let peakBlood = null, worstVis = null, bestExp = null, dangerous = null;
            for (let i = 0; i < stateFrames.length; i++) {
                const f = stateFrames[i];
                const bloodPx = t(f).blood?.pixel_count || 0;
                const clarity = typeof f.clarity_score === 'number' ? f.clarity_score : 0.5;
                const exp = [t(f).gallbladder, t(f).cystic_duct, t(f).connective_tissue, t(f).hepatic_vein]
                    .filter(x => x?.visible).length;
                const crit = !!(t(f).cystic_duct?.visible || t(f).connective_tissue?.visible);
                const danger = !!(t(f).l_hook_electrocautery?.visible && crit && clarity < 0.6);

                if (bloodPx > (peakBlood?.bloodPx ?? 0)) peakBlood = { t: f.t, bloodPx };
                if (worstVis === null || clarity < worstVis.clarity) worstVis = { t: f.t, clarity };
                if (exp > (bestExp?.exp ?? -1)) bestExp = { t: f.t, exp };
                if (danger) dangerous = { t: f.t };
            }
            if (peakBlood && !candidates.some(c => c.type === 'bleeding')) addCandidate(peakBlood.t, 'bleeding', 'Peak bleeding (state)', 'negative');
            if (worstVis && !candidates.some(c => c.type === 'visibility')) addCandidate(worstVis.t, 'visibility', 'Lowest clarity (state)', 'negative');
            if (bestExp && !candidates.some(c => c.type === 'exposure')) addCandidate(bestExp.t, 'exposure', 'Best exposure (state)', 'positive');
            if (dangerous && !candidates.some(c => c.type === 'safety')) addCandidate(dangerous.t, 'safety', 'Dangerous proximity (state)', 'negative');
        }

        const negative = candidates.filter(c => c.evidence_type === 'negative');
        const positive = candidates.filter(c => c.evidence_type === 'positive');
        const transition = candidates.filter(c => c.evidence_type !== 'negative' && c.evidence_type !== 'positive');
        const ranked = [...negative, ...positive, ...transition];

        const result = [];
        const usedT = new Set();
        for (const c of ranked) {
            if (result.length >= EVIDENCE_MAX_PER_MOMENT) break;
            const key = Math.floor(c.ts / T_DEDUPE_TOLERANCE) * T_DEDUPE_TOLERANCE;
            if (usedT.has(key)) continue;
            usedT.add(key);
            result.push({
                ts: c.ts,
                metric_tags: [c.type, c.evidence_type || 'transition'],
                rationale: c.rationale || moment.reason,
                evidence_type: c.evidence_type || 'transition'
            });
        }
        return result;
    }

    /**
     * Limit evidence total, prioritizing negative (bleeding, safety) across all moments.
     */
    limitEvidenceByImportance(evidenceList) {
        const MAX_EVIDENCE = 8;
        if (evidenceList.length <= MAX_EVIDENCE) return evidenceList;
        const neg = evidenceList.filter(e => e.evidence_type === 'negative');
        const pos = evidenceList.filter(e => e.evidence_type === 'positive');
        const other = evidenceList.filter(e => e.evidence_type !== 'negative' && e.evidence_type !== 'positive');
        const merged = [...neg, ...pos, ...other];
        return merged.slice(0, MAX_EVIDENCE);
    }

    buildEvidenceFromMoments(momentResults) {
        const evidence = [];
        let idx = 0;
        for (const { moment, frames, analysis } of momentResults) {
            const stateFrames = this.stateData?.frames?.length
                ? this.getPhaseFrames(moment.start_t, moment.end_t) : [];
            const items = this.selectEvidenceForMoment(moment, frames, analysis, stateFrames);
            for (const e of items) {
                evidence.push({
                    ts: e.ts,
                    frame_index: idx++,
                    metric_tags: Array.isArray(e.metric_tags) ? e.metric_tags : [moment.type, 'transition'],
                    rationale: e.rationale || moment.reason,
                    evidence_type: e.evidence_type
                });
            }
        }
        const limited = this.limitEvidenceByImportance(evidence);
        return limited;
    }

    sampleKeyFrames(frames, n) {
        if (!frames || frames.length === 0 || n < 1) return [];
        if (frames.length <= n) return frames;
        const step = (frames.length - 1) / Math.max(1, n - 1);
        const result = [];
        for (let i = 0; i < n; i++) {
            const idx = Math.min(Math.round(i * step), frames.length - 1);
            result.push(frames[idx]);
        }
        return result;
    }

    buildAIRationale(fused, aggregated) {
        const notes = [];
        const tc = fused.temporal_context || {};
        if (tc.visibility_trend === 'deteriorating') {
            notes.push('Visibility trend deteriorating - improve irrigation/suction');
        }
        if (tc.safety_pattern === 'repeated_risk' || tc.safety_pattern === 'persistent_unsafe_progression') {
            notes.push('Repeated or persistent safety concerns - review critical view');
        }
        if (tc.bleeding_pattern === 'escalating' || tc.bleeding_control === 'escalating') {
            notes.push('Bleeding escalation - hemostasis required');
        }
        if (tc.progression_quality === 'stalled' || tc.progression_quality === 'repetitive_ineffective_maneuver') {
            notes.push('Progression stalled or ineffective - reassess technique');
        }
        if (tc.traction_quality && tc.traction_quality <= 2) {
            notes.push('Erratic traction - improve tissue handling consistency');
        }
        if (tc.dissection_continuity && tc.dissection_continuity <= 2) {
            notes.push('Discontinuous dissection - maintain steady flow');
        }
        if (tc.hesitation === 'high') {
            notes.push('Noticeable hesitation - practice procedural fluency');
        }
        if (fused.overrides_applied && fused.overrides_applied.length > 0) {
            notes.push('Override rules applied: ' + fused.overrides_applied.join(', '));
        }
        if (notes.length === 0) {
            notes.push('Good overall performance');
        }
        return {
            summary: notes.join(' | '),
            details: `Clip-level analysis of ${aggregated.moment_count || 0} segments; traction=${tc.traction_quality || 'n/a'}, continuity=${tc.dissection_continuity || 'n/a'}, hesitation=${tc.hesitation || 'n/a'}`
        };
    }

    /**
     * Legacy CV-only scoring (fallback)
     */
    async scorePhaseLegacy(phaseInfo, currentTime) {
        const segment = this.getPhaseFrames(phaseInfo.start_ts, phaseInfo.end_ts);
        const visibility = this.computeVisibilityScore(segment);
        const safety = this.computeSafetyScore(segment);
        const efficiency = this.computeEfficiencyScore(segment);
        const bleeding = this.detectBleeding(segment);
        const rationale = this.generateRationale(segment, {
            visibility, safety, efficiency, bleeding
        });
        return {
            visibility,
            safety,
            efficiency,
            bleeding,
            notes: rationale.summary,
            rationale: rationale.details,
            confidence: 0.82,
            is_manual_override: false,
            scoring_source: 'CV'
        };
    }

    /**
     * Auto-select evidence frames (2-4 frames: best view, structure, optional instrument/bleed)
     */
    selectEvidenceFrames(phaseInfo, assessment) {
        const segment = this.getPhaseFrames(phaseInfo.start_ts, phaseInfo.end_ts);
        const evidence = [];

        // 1. Best visibility moment
        const bestVisFrame = this.findBestVisibilityFrame(segment);
        if (bestVisFrame) {
            evidence.push({
                ts: bestVisFrame.t,
                frame_index: bestVisFrame.frame_index,
                metric_tags: ['visibility'],
                rationale: 'Peak anatomical visibility'
            });
        }

        // 2. Critical structure moment
        const criticalFrame = this.findCriticalStructureFrame(segment, phaseInfo.phase_id);
        if (criticalFrame && criticalFrame.t !== bestVisFrame?.t) {
            evidence.push({
                ts: criticalFrame.t,
                frame_index: criticalFrame.frame_index,
                metric_tags: ['safety', 'technique'],
                rationale: 'Key anatomical structure identified'
            });
        }

        // 3. Instrument interaction moment
        const instrumentFrame = this.findInstrumentInteractionFrame(segment);
        if (instrumentFrame && evidence.length < 4) {
            evidence.push({
                ts: instrumentFrame.t,
                frame_index: instrumentFrame.frame_index,
                metric_tags: ['technique', 'efficiency'],
                rationale: 'Active instrument manipulation'
            });
        }

        // 4. Bleeding event (if detected)
        if (assessment.bleeding && assessment.bleeding !== 'no_bleeding') {
            const bleedingFrame = this.findBleedingFrame(segment);
            if (bleedingFrame) {
                evidence.push({
                    ts: bleedingFrame.t,
                    frame_index: bleedingFrame.frame_index,
                    metric_tags: ['bleeding'],
                    rationale: 'Bleeding control event'
                });
            }
        }

        return evidence.slice(0, 4);
    }

    // ==================== Helper Methods ====================

    getPhaseFrames(start_ts, end_ts) {
        return this.stateData.frames.filter(f => f.t >= start_ts && f.t <= end_ts);
    }

    computeVisibilityScore(frames) {
        // 使用 clarity_score 计算可视性：
        // - 单帧 clarity_score ∈ [0,1]（越大越清晰）
        // - Phase 级别取该阶段所有帧的平均 clarity，再映射到 1-5 分
        if (!frames || frames.length === 0) return 1;

        let sum = 0;
        let count = 0;

        for (const frame of frames) {
            if (typeof frame.clarity_score === 'number') {
                sum += frame.clarity_score;
                count++;
            }
        }

        const avgClarity = count > 0 ? (sum / count) : 0.0;

        // 阈值基于实际手术视频校准（更严格）
        if (avgClarity >= 0.95) return 5; // 接近完美的视野清晰度
        if (avgClarity >= 0.75) return 4; // 视野很好，解剖结构清晰可见
        if (avgClarity >= 0.55) return 3; // 中等，基本可识别
        if (avgClarity >= 0.35) return 2; // 较差，识别困难
        return 1;                         // 很差 / 几乎看不清
    }

    computeSafetyScore(frames) {
        // 基于实际 tissues 数据计算安全性：
        // 核心指标：出血程度（blood.visible, pixel_count）
        // 辅助指标：phase-aware 器械使用、胆囊形态剧烈变化
        
        if (!frames || frames.length === 0) return 3; // 默认中等
        
        let safetyScore = 0;
        let count = 0;
        
        // 检测当前phase（从第一帧获取）
        const currentPhase = frames[0]?.phase || 'unknown';
        const isCalotPhase = currentPhase === 'CalotTriangleDissection';
        
        for (const frame of frames) {
            const tissues = frame.tissues;
            if (!tissues) continue;
            
            let frameSafety = 5.0; // 单帧默认5分（很安全）
            
            // ====== 1. 出血检测（主要风险指标）======
            // 阈值基于真实手术场景校准：Calot解剖等精细操作中，少量渗血是正常的
            const blood = tissues.blood;
            if (blood?.visible && blood.pixel_count > 0) {
                const bloodLevel = blood.pixel_count;
                if (bloodLevel > 10000) {
                    frameSafety = 1.0; // 严重出血（大量涌血，需紧急处理）
                } else if (bloodLevel > 5000) {
                    frameSafety = 2.0; // 中重度出血（持续较多出血）
                } else if (bloodLevel > 2000) {
                    frameSafety = 3.0; // 中等出血（明显渗血，需关注）
                } else if (bloodLevel > 500) {
                    frameSafety = 4.0; // 轻微出血（正常手术渗血）
                } else {
                    frameSafety = 4.5; // 极少量出血（可能是正常渗血）
                }
            }
            
            // ====== 2. Phase-aware 器械使用 ======
            const hasCriticalStructure = 
                tissues.cystic_duct?.visible || 
                tissues.hepatic_vein?.visible ||
                tissues.connective_tissue?.visible;
            
            const hasLHook = tissues.l_hook_electrocautery?.visible;
            
            // 在 Calot 阶段，关键结构+L-hook 是正常操作，不扣分
            // 在其他阶段（如 Preparation），关键结构暴露+L-hook 可能是意外，扣分
            if (!isCalotPhase && hasCriticalStructure && hasLHook && !blood?.visible) {
                frameSafety -= 1.0; // 非 Calot 阶段的关键结构暴露
            }
            
            // ====== 3. 胆囊形态剧烈变化（组织损伤风险）======
            const gb = tissues.gallbladder;
            if (gb?.visible && gb.geometry?.perimeter_px && gb.geometry?.area_px && !blood?.visible) {
                const compactness = (gb.geometry.perimeter_px ** 2) / gb.geometry.area_px;
                if (compactness > 80) {
                    frameSafety -= 0.5; // 极度拉扯/撕裂，可能导致损伤
                }
            }
            
            safetyScore += Math.max(1, Math.min(5, frameSafety));
            count++;
        }
        
        const avgSafety = count > 0 ? safetyScore / count : 3.0;
        return Math.round(avgSafety);
    }

    computeEfficiencyScore(frames) {
        // Phase-aware efficiency scoring based on clinical benchmarks
        if (!frames || frames.length === 0) return 3;
        
        const duration = frames[frames.length - 1].t - frames[0].t;
        const currentPhase = frames[0]?.phase || 'unknown';
        
        // Define time thresholds (in seconds) based on phase type
        let greenMax, yellowMax, redMax;
        
        if (currentPhase === 'preparation' || currentPhase === 'Preparation') {
            // Preparation: Green (0-4min), Yellow (4-6min), Red (>6-7min)
            greenMax = 4 * 60;   // 240s
            yellowMax = 6 * 60;  // 360s
            redMax = 7 * 60;     // 420s
        } else if (currentPhase === 'CalotTriangleDissection') {
            // CTD: Green (0-20min), Yellow (20-28min), Red (>28-30min)
            greenMax = 20 * 60;  // 1200s
            yellowMax = 28 * 60; // 1680s
            redMax = 30 * 60;    // 1800s
        } else {
            // Default for other phases: 30s baseline
            greenMax = 30;
            yellowMax = 45;
            redMax = 60;
        }
        
        // Map duration to score (5-point scale)
        if (duration <= greenMax * 0.8) return 5;  // Excellent: well under target
        if (duration <= greenMax) return 4;        // Good: within target (Green)
        if (duration <= yellowMax) return 3;       // Acceptable: slightly over (Yellow)
        if (duration <= redMax) return 2;          // Slow: significantly over (Red)
        return 1;                                  // Very slow: exceeds max threshold
    }

    detectBleeding(frames) {
        // 基于 tissues.blood 数据检测出血
        // 返回三个分类：'no_bleeding' / 'controlled_bleeding' / 'bleeding_complication'
        let maxBloodPixels = 0;
        let bleedingFrames = 0;
        let totalBloodPixels = 0;
        
        for (const frame of frames) {
            const blood = frame.tissues?.blood;
            if (blood?.visible && blood.pixel_count > 0) {
                bleedingFrames++;
                maxBloodPixels = Math.max(maxBloodPixels, blood.pixel_count);
                totalBloodPixels += blood.pixel_count;
            }
        }
        
        // 1. 无出血：没有出血帧，或出血比例极低（< 5%）
        if (bleedingFrames === 0) return 'no_bleeding';
        
        const bleedingRatio = bleedingFrames / frames.length;
        if (bleedingRatio < 0.05) {
            return 'no_bleeding';
        }
        
        // 2. 出血并发症：真正的严重持续大量出血
        //    - 最大出血量 >= 15000 pixels
        //    - 且出血比例 >= 90%（几乎全程出血）
        if (maxBloodPixels >= 15000 && bleedingRatio >= 0.9) {
            return 'bleeding_complication';
        }
        
        // 3. 可控出血：正常手术中可接受的渗血
        return 'controlled_bleeding';
    }

    checkCriticalProximity(frame) {
        // Check if instruments too close to CBD, cystic artery, etc.
        const critical = ['CBD', 'cystic_artery', 'portal_vein'];
        if (!frame.structures) return false;

        for (const structName of critical) {
            const struct = frame.structures[structName];
            if (struct && struct.instrument_proximity && struct.instrument_proximity < 20) {
                return true; // risky
            }
        }
        return false;
    }

    findBestVisibilityFrame(frames) {
        let best = null;
        let maxVis = -1;
        for (let i = 0; i < frames.length; i++) {
            const frame = frames[i];
            let vis = 0;
            if (frame.structures) {
                vis = Object.values(frame.structures).filter(s => s.visible).length;
            } else if (typeof frame.clarity_score === 'number') {
                vis = frame.clarity_score * 10;
            }
            if (vis > maxVis) {
                maxVis = vis;
                best = { ...frame, frame_index: frame.frame_index ?? i };
            }
        }
        return best;
    }

    findCriticalStructureFrame(frames, phaseId) {
        const t = (f) => f.tissues || f.structures;
        if (phaseId === 'CalotTriangleDissection') {
            for (let i = 0; i < frames.length; i++) {
                const frame = frames[i];
                const s = t(frame);
                const cd = s?.cystic_duct?.visible || s?.connective_tissue?.visible;
                const ca = s?.cystic_artery?.visible || s?.hepatic_vein?.visible;
                if (cd && ca) return { ...frame, frame_index: frame.frame_index ?? i };
            }
        }
        const mid = frames[Math.floor(frames.length / 2)];
        return mid ? { ...mid, frame_index: mid.frame_index ?? Math.floor(frames.length / 2) } : null;
    }

    findInstrumentInteractionFrame(frames) {
        const t = (f) => f.tissues || {};
        for (let i = 0; i < frames.length; i++) {
            const frame = frames[i];
            if (frame.instruments && frame.instruments.length > 0) {
                return { ...frame, frame_index: frame.frame_index ?? i };
            }
            const tissues = t(frame);
            if (tissues.l_hook_electrocautery?.visible || tissues.grasper?.visible) {
                return { ...frame, frame_index: frame.frame_index ?? i };
            }
        }
        return null;
    }

    findBleedingFrame(frames) {
        const t = (f) => f.tissues?.blood;
        for (let i = 0; i < frames.length; i++) {
            const frame = frames[i];
            if (frame.bleeding_detected) return { ...frame, frame_index: frame.frame_index ?? i };
            if (t(frame)?.visible && t(frame).pixel_count > 500) {
                return { ...frame, frame_index: frame.frame_index ?? i };
            }
        }
        return null;
    }

    generateRationale(frames, scores) {
        const keyNotes = [];
        
        // 只关注需要改进的方面（得分≤3）或重要问题
        
        // Visibility - 只在有问题时提醒
        if (scores.visibility <= 2) {
            keyNotes.push(`⚠️ Visibility significantly impaired by blood/smoke interference - improve irrigation and suction coordination`);
        } else if (scores.visibility === 3) {
            keyNotes.push(`⚡ Visibility adequate but could be improved - watch for smoke accumulation`);
        }

        // Safety - 永远优先提醒安全问题
        if (scores.safety <= 2) {
            keyNotes.push(`🚨 CRITICAL: Risky instrument proximity to critical structures detected - review critical view of safety principles`);
        } else if (scores.safety === 3) {
            keyNotes.push(`⚠️ Minor safety concerns noted - maintain safe distance from CBD and vessels`);
        }

        // Efficiency - 只在明显超时时提醒
        const duration = frames.length > 0 ? Math.round(frames[frames.length - 1].t - frames[0].t) : 0;
        if (scores.efficiency <= 2) {
            keyNotes.push(`⏱️ Extended duration (${duration}s) - practice systematic dissection steps to improve fluency`);
        }

        // Bleeding - 只在有出血时提醒
        if (scores.bleeding === 'bleeding_complication') {
            keyNotes.push(`🩸 CRITICAL: Bleeding complication requiring immediate hemostasis - improve vessel identification and control techniques`);
        } else if (scores.bleeding === 'controlled_bleeding') {
            keyNotes.push(`🩸 Controlled bleeding noted - hemostasis maintained within acceptable limits`);
        }

        // 如果没有关键问题，给予正面反馈
        if (keyNotes.length === 0) {
            keyNotes.push(`✓ Good overall performance - maintain current technique and continue practicing`);
        }

        return {
            summary: keyNotes.join(' | '),
            details: `Based on analysis of ${frames.length} frames`
        };
    }

    formatPhaseName(phaseId) {
        const nameMap = {
            'preparation': 'Preparation',
            'CalotTriangleDissection': 'Calot Triangle Dissection',
            'gallbladder_dissection': 'Gallbladder Dissection',
            'specimen_extraction': 'Specimen Extraction',
            'closure': 'Closure'
        };
        return nameMap[phaseId] || phaseId;
    }
}

// Export as singleton
window.phaseScoringService = new PhaseScoringService();
