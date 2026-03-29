/**
 * PhaseVideoAnalyzerV2 - Clip-Level Temporal Reasoning & Action Semantics
 *
 * Performs surgical-semantic analysis on video clips (5-15 frames, 2-6 seconds).
 * Outputs: visibility, safety, efficiency, bleeding + action semantics:
 * - traction_quality, dissection_plane, instrument_safety, progression_quality
 *
 * Works without VLM first (heuristic). Optional VLM override when enabled.
 *
 * @module PhaseVideoAnalyzerV2
 */

(function (global) {
    'use strict';

    const FRAME_INTERVAL = 0.4;
    const MIN_FRAMES = 5;
    const MAX_FRAMES = 15;

    // ==================== FRAME EXTRACTION ====================

    /**
     * Extract state frames for a moment from segmentFrames
     */
    function getStateFramesForMoment(segmentFrames, moment) {
        if (!segmentFrames || !moment) return [];
        return segmentFrames.filter(f => f.t >= moment.start_t && f.t <= moment.end_t);
    }

    /**
     * Extract video frames via captureFrame (for VLM). Sample every ~0.4s, 5-15 frames.
     */
    async function extractClipFrames(moment, captureFrame) {
        if (!captureFrame) return [];
        const { start_t, end_t } = moment;
        const duration = end_t - start_t;
        const nFrames = Math.min(MAX_FRAMES, Math.max(MIN_FRAMES, Math.ceil(duration / FRAME_INTERVAL)));
        const step = nFrames > 1 ? duration / (nFrames - 1) : 0;

        const frames = [];
        for (let i = 0; i < nFrames; i++) {
            const t = start_t + i * step;
            try {
                const result = await captureFrame(t);
                frames.push({ t, imageData: result?.imageData || result });
            } catch (e) {
                frames.push({ t, imageData: null });
            }
        }
        return frames;
    }

    // ==================== SURGICAL FEATURE DERIVATION ====================

    function deriveFeatures(frame) {
        const t = frame.tissues || {};
        const clarity = typeof frame.clarity_score === 'number' ? frame.clarity_score : 0.5;
        const bloodPx = t.blood?.pixel_count || 0;

        const gallbladder_visible = !!t.gallbladder?.visible;
        const cystic_duct_visible = !!t.cystic_duct?.visible;
        const connective_visible = !!t.connective_tissue?.visible;
        const hepatic_vein_visible = !!t.hepatic_vein?.visible;
        const has_lhook = !!t.l_hook_electrocautery?.visible;
        const has_grasper = !!t.grasper?.visible;

        const exposure_level = [gallbladder_visible, cystic_duct_visible, connective_visible, hepatic_vein_visible]
            .filter(Boolean).length;
        const critical_exposed = cystic_duct_visible || connective_visible;

        return {
            clarity,
            bloodPx,
            gallbladder_visible,
            cystic_duct_visible,
            connective_visible,
            hepatic_vein_visible,
            has_lhook,
            has_grasper,
            exposure_level,
            critical_exposed,
            traction_state: has_grasper && gallbladder_visible,
            dangerous_proximity: has_lhook && critical_exposed && clarity < 0.6,
            risky_proximity: has_lhook && critical_exposed && clarity >= 0.5 && clarity < 0.75
        };
    }

    function computeTemporalFeatures(stateFrames) {
        if (!stateFrames || stateFrames.length === 0) return null;
        const features = stateFrames.map((f, i) => ({ ...deriveFeatures(f), t: f.t, idx: i }));

        const clarities = features.map(s => s.clarity);
        const bloods = features.map(s => s.bloodPx);
        const exposures = features.map(s => s.exposure_level);

        const clarityTrend = clarities.length >= 2 ? clarities[clarities.length - 1] - clarities[0] : 0;
        const exposureTrend = exposures.length >= 2 ? exposures[exposures.length - 1] - exposures[0] : 0;
        const bloodTrend = bloods.length >= 2 ? bloods[bloods.length - 1] - bloods[0] : 0;

        const avgClarity = clarities.reduce((a, b) => a + b, 0) / clarities.length;
        const maxBlood = Math.max(...bloods);
        const avgExposure = exposures.reduce((a, b) => a + b, 0) / exposures.length;

        const structurePersistence = (() => {
            const critFrames = features.filter(s => s.critical_exposed).length;
            return critFrames >= features.length * 0.5;
        })();

        const activityNoResult = (() => {
            const hasInstrument = features.some(s => s.has_lhook || s.has_grasper);
            const exposureIncreased = exposureTrend > 0;
            return hasInstrument && !exposureIncreased && features.length >= 4;
        })();

        const instrumentContinuity = features.filter(s => s.has_lhook || s.has_grasper).length / features.length;

        return {
            features,
            clarityTrend,
            exposureTrend,
            bloodTrend,
            avgClarity,
            maxBlood,
            avgExposure,
            structurePersistence,
            activityNoResult,
            instrumentContinuity
        };
    }

    // ==================== ACTION SEMANTICS ====================

    /**
     * A. Traction Quality
     * - grasper + gallbladder visible
     * - clarity improves AND exposure increases -> high (4-5)
     * - no improvement -> medium (3)
     * - clarity worsens or unstable -> poor (1-2)
     */
    function assessTractionQuality(tf) {
        if (!tf) return 3;
        const hasTraction = tf.features.some(s => s.traction_state);
        if (!hasTraction) return 3;

        if (tf.clarityTrend > 0.05 && tf.exposureTrend > 0) return 5;
        if (tf.clarityTrend > 0.02 && tf.exposureTrend >= 0) return 4;
        if (tf.clarityTrend >= -0.05 && tf.exposureTrend >= 0) return 3;
        if (tf.clarityTrend < -0.1 || (tf.exposureTrend < 0 && tf.clarityTrend < 0)) return 2;
        return 1;
    }

    /**
     * B. Dissection Plane
     * - exposure increasing + structures persist + clarity stable -> correct
     * - structures appear briefly then disappear -> unclear
     * - no exposure + repeated activity -> incorrect
     */
    function assessDissectionPlane(tf) {
        if (!tf) return 'unclear';

        if (tf.exposureTrend > 0 && tf.structurePersistence && tf.clarityTrend >= -0.1) return 'correct';
        if (tf.activityNoResult && tf.avgExposure < 2) return 'incorrect';
        if (!tf.structurePersistence && tf.features.some(s => s.critical_exposed)) return 'unclear';

        return tf.exposureTrend >= 0 ? 'correct' : 'unclear';
    }

    /**
     * C. Instrument Safety
     * - L-hook near critical + low clarity -> dangerous
     * - L-hook near structures + moderate clarity -> risky
     * - else -> safe
     */
    function assessInstrumentSafety(tf) {
        if (!tf) return 'safe';

        const dangerous = tf.features.some(s => s.dangerous_proximity);
        if (dangerous) return 'dangerous';

        const risky = tf.features.some(s => s.risky_proximity);
        if (risky) return 'risky';

        return 'safe';
    }

    /**
     * D. Progression Quality
     * - exposure steadily increasing -> good
     * - slow increase -> slow
     * - no change + repeated activity -> stagnant
     * - exposure decreases OR bleeding increases -> regressing
     */
    function assessProgressionQuality(tf) {
        if (!tf) return 'slow';

        if (tf.exposureTrend < 0 || tf.bloodTrend > 2000) return 'regressing';
        if (tf.activityNoResult && tf.exposureTrend === 0) return 'stagnant';
        if (tf.exposureTrend > 0 && tf.clarityTrend >= -0.05) return 'good';
        if (tf.exposureTrend > 0 || tf.clarityTrend > 0) return 'slow';

        return 'slow';
    }

    // ==================== BLEEDING CLASSIFICATION ====================

    function classifyBleeding(tf) {
        if (!tf) return 'no_bleeding';

        const maxB = tf.maxBlood;
        const bleedingFrames = tf.features.filter(s => s.bloodPx > 500).length;
        const persistence = bleedingFrames >= tf.features.length * 0.3;

        if (maxB < 500) return 'no_bleeding';
        if (maxB >= 10000 && persistence) return 'complication';
        if (maxB >= 5000) return 'complication';
        if (maxB >= 500) return 'controlled';

        return 'no_bleeding';
    }

    // ==================== SCORE MAPPING ====================

    function mapToVisibilityScore(avgClarity) {
        if (avgClarity >= 0.9) return 5;
        if (avgClarity >= 0.75) return 4;
        if (avgClarity >= 0.55) return 3;
        if (avgClarity >= 0.35) return 2;
        return 1;
    }

    function mapToSafetyScore(instrumentSafety, bleeding) {
        if (instrumentSafety === 'dangerous' || bleeding === 'complication') return 1;
        if (instrumentSafety === 'risky' || bleeding === 'controlled') return 3;
        return 4;
    }

    function mapToEfficiencyScore(progressionQuality) {
        const map = { good: 5, slow: 4, stagnant: 2, regressing: 1 };
        return map[progressionQuality] ?? 3;
    }

    function mapBleedingToHint(bleeding) {
        if (bleeding === 'complication') return 'bleeding_complication';
        if (bleeding === 'controlled') return 'controlled_bleeding';
        return 'no_bleeding';
    }

    function mapDissectionPlaneToContinuity(plane) {
        const map = { correct: 5, unclear: 3, incorrect: 1 };
        return map[plane] ?? 3;
    }

    function mapProgressionToHesitation(progression) {
        if (progression === 'stagnant') return 'high';
        if (progression === 'regressing') return 'high';
        if (progression === 'slow') return 'moderate';
        return 'low';
    }

    function mapProgressionToBleedingControl(progression, bloodTrend) {
        if (bloodTrend > 2000) return 'escalating';
        if (progression === 'regressing') return 'escalating';
        if (progression === 'good' || progression === 'slow') return 'controlled';
        return 'transient';
    }

    // ==================== FINDINGS & REASONING ====================

    function generateFindings(assessments, tf) {
        const findings = [];

        if (assessments.traction_quality >= 4) {
            findings.push('Effective traction improving exposure');
        } else if (assessments.traction_quality <= 2) {
            findings.push('Suboptimal traction - clarity or exposure not improving');
        }

        if (assessments.dissection_plane === 'correct') {
            findings.push('Progressive exposure toward CVS');
        } else if (assessments.dissection_plane === 'incorrect') {
            findings.push('Repeated dissection without progress');
        } else if (assessments.dissection_plane === 'unclear') {
            findings.push('Unclear dissection plane - structure visibility inconsistent');
        }

        if (assessments.instrument_safety === 'dangerous') {
            findings.push('Unsafe energy use near critical structures');
        } else if (assessments.instrument_safety === 'risky') {
            findings.push('Instrument use near structures with moderate visibility');
        }

        if (assessments.progression_quality === 'stagnant') {
            findings.push('Dissection stagnation - no exposure progression');
        } else if (assessments.progression_quality === 'regressing') {
            findings.push('Progression regressing - exposure or clarity decreasing');
        }

        if (assessments.bleeding === 'complication') {
            findings.push('Significant bleeding requiring attention');
        } else if (assessments.bleeding === 'controlled') {
            findings.push('Controlled bleeding noted');
        }

        if (findings.length === 0) {
            findings.push('Steady progression with adequate visibility');
        }

        return findings;
    }

    function generateReasoning(assessments, findings) {
        const parts = [];
        if (assessments.traction_quality >= 4) {
            parts.push('Consistent traction improved visibility and exposed critical structures.');
        }
        if (assessments.instrument_safety === 'safe' && assessments.bleeding === 'no_bleeding') {
            parts.push('Instrument usage remained safe with no significant bleeding.');
        } else if (assessments.instrument_safety === 'dangerous') {
            parts.push('Dangerous instrument proximity to critical structures under low visibility.');
        }
        if (assessments.progression_quality === 'good') {
            parts.push('Steady progression toward critical view of safety.');
        } else if (assessments.progression_quality === 'stagnant') {
            parts.push('Dissection activity without measurable exposure improvement.');
        }

        return parts.length > 0 ? parts.join(' ') : findings[0] || 'Clip analyzed with temporal surgical semantics.';
    }

    // ==================== HEURISTIC ANALYSIS ====================

    function analyzeClipHeuristic(stateFrames, moment) {
        const tf = computeTemporalFeatures(stateFrames);
        if (!tf || tf.features.length === 0) {
            return {
                visibility_score: 3,
                safety_score: 4,
                efficiency_hint: 3,
                bleeding_hint: 'no_bleeding',
                traction_quality: 3,
                dissection_continuity: 3,
                hesitation: 'low',
                bleeding_control: 'controlled',
                safety_concern: false,
                bleeding_complication: false,
                rationale: 'Insufficient frames for temporal analysis',
                scoring_source: 'heuristic'
            };
        }

        const traction_quality = assessTractionQuality(tf);
        const dissection_plane = assessDissectionPlane(tf);
        const instrument_safety = assessInstrumentSafety(tf);
        const progression_quality = assessProgressionQuality(tf);
        const bleeding = classifyBleeding(tf);

        const visibility_score = mapToVisibilityScore(tf.avgClarity);
        const safety_score = mapToSafetyScore(instrument_safety, bleeding);
        const efficiency_score = mapToEfficiencyScore(progression_quality);

        const assessments = {
            visibility_score,
            safety_score,
            efficiency_score,
            bleeding,
            traction_quality,
            dissection_plane,
            instrument_safety,
            progression_quality
        };

        const findings = generateFindings(assessments, tf);
        const reasoning = generateReasoning(assessments, findings);

        const safety_concern = instrument_safety === 'dangerous' || bleeding === 'complication';
        const bleeding_complication = bleeding === 'complication';

        // Key moments for evidence selection (VLM/CV fusion)
        const key_moments = extractKeyMomentsFromFeatures(tf);

        return {
            visibility_score,
            safety_score,
            efficiency_hint: efficiency_score,
            bleeding_hint: mapBleedingToHint(bleeding),
            traction_quality,
            dissection_continuity: mapDissectionPlaneToContinuity(dissection_plane),
            hesitation: mapProgressionToHesitation(progression_quality),
            bleeding_control: mapProgressionToBleedingControl(progression_quality, tf.bloodTrend),
            safety_concern,
            bleeding_complication,
            rationale: reasoning,
            scoring_source: 'heuristic',
            key_moments,
            // V2 extended fields
            assessments,
            findings,
            reasoning,
            confidence: tf.features.length >= 5 ? 0.85 : 0.7
        };
    }

    /**
     * Extract key moments from temporal features for evidence selection.
     * Used by heuristic; VLM can override/augment when available.
     */
    function extractKeyMomentsFromFeatures(tf) {
        if (!tf?.features?.length) return {};
        const km = {};
        const f = tf.features;
        const bloodIdx = f.reduce((best, s, i) => (s.bloodPx > (f[best]?.bloodPx ?? 0) ? i : best), 0);
        const visIdx = f.reduce((best, s, i) => (s.clarity < (f[best]?.clarity ?? 1) ? i : best), 0);
        const expIdx = f.reduce((best, s, i) => (s.exposure_level > (f[best]?.exposure_level ?? -1) ? i : best), 0);
        const danIdx = f.findIndex(s => s.dangerous_proximity);
        const hesIdx = tf.activityNoResult ? f.findIndex(s => s.has_lhook || s.has_grasper) : -1;

        if (f[bloodIdx]?.bloodPx > 500) km.peak_bleeding = { t: f[bloodIdx].t, rationale: 'Peak bleeding (heuristic)' };
        km.worst_visibility = { t: f[visIdx].t, rationale: 'Lowest visibility (heuristic)' };
        if (f[expIdx]?.exposure_level > 0) km.best_exposure = { t: f[expIdx].t, rationale: 'Best exposure (heuristic)' };
        if (danIdx >= 0) km.dangerous_moment = { t: f[danIdx].t, rationale: 'Dangerous proximity (heuristic)' };
        if (hesIdx >= 0 && tf.activityNoResult) km.hesitation = { t: f[hesIdx].t, rationale: 'Hesitation moment (heuristic)' };
        return km;
    }

    // ==================== VLM INTEGRATION ====================

    function parseVLMKeyFrames(keyFrames, timestamps) {
        if (!keyFrames || !timestamps?.length) return {};
        const km = {};
        const snap = (t) => {
            if (t == null || isNaN(t)) return null;
            const t_num = Number(t);
            let best = timestamps[0];
            let bestD = Math.abs(timestamps[0] - t_num);
            for (const ts of timestamps) {
                const d = Math.abs(ts - t_num);
                if (d < bestD) { bestD = d; best = ts; }
            }
            return best;
        };
        const slots = ['peak_bleeding', 'worst_visibility', 'best_exposure', 'dangerous_moment', 'hesitation'];
        for (const slot of slots) {
            const v = keyFrames[slot];
            if (v && typeof v === 'object' && v.t != null) {
                const t = snap(v.t);
                if (t != null) km[slot] = { t, rationale: (v.rationale || `VLM: ${slot}`).slice(0, 80) };
            }
        }
        return km;
    }

    async function analyzeWithVLM(frames, metadata) {
        const imageB64 = frames
            .map(f => f.imageData)
            .filter(Boolean)
            .map(d => (typeof d === 'string' && d.startsWith('data:')) ? d : `data:image/jpeg;base64,${d}`);
        const timestamps = frames.map(f => f.t);

        if (imageB64.length === 0) return null;

        try {
            const res = await fetch('/api/vlm/analyze-clip', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ frames: imageB64, timestamps, metadata })
            });
            if (!res.ok) return null;
            const result = await res.json();
            const key_moments = parseVLMKeyFrames(result.key_frames, timestamps);
            return {
                visibility_score: clamp(result.visibility_score, 1, 5),
                safety_score: clamp(result.safety_score, 1, 5),
                efficiency_hint: clamp(result.efficiency_hint, 1, 5),
                bleeding_hint: ['no_bleeding', 'controlled_bleeding', 'bleeding_complication'].includes(result.bleeding_hint) ? result.bleeding_hint : 'no_bleeding',
                traction_quality: clamp(result.traction_quality, 1, 5),
                dissection_continuity: clamp(result.dissection_continuity, 1, 5),
                hesitation: ['low', 'moderate', 'high'].includes(result.hesitation) ? result.hesitation : 'low',
                bleeding_control: ['controlled', 'escalating', 'transient'].includes(result.bleeding_control) ? result.bleeding_control : 'controlled',
                safety_concern: !!result.safety_concern,
                bleeding_complication: !!result.bleeding_complication,
                rationale: result.rationale || 'VLM analysis',
                scoring_source: 'VLM',
                tokens_used: typeof result.tokens_used === 'number' ? result.tokens_used : 0,
                key_moments
            };
        } catch (e) {
            console.warn('[AnalyzerV2] VLM failed:', e.message);
            return null;
        }
    }

    function clamp(v, minV, maxV) {
        const n = parseInt(v, 10);
        if (isNaN(n)) return 3;
        return Math.max(minV, Math.min(maxV, n));
    }

    // ==================== MAIN API ====================

    /**
     * Analyze all moments for a phase. Drop-in replacement for PhaseVideoAnalyzer.analyzePhaseMoments.
     * @param {Array} moments - From PhaseMomentSelector
     * @param {Object} stateContext - { phaseFrames, phase_id, start_ts, end_ts }
     * @param {Function} captureFrame - async (t) => Promise<{imageData}>
     * @param {Object} options - { useVLM: boolean }
     * @returns {Promise<Array<{moment, frames, analysis}>>}
     */
    async function analyzePhaseMoments(moments, stateContext, captureFrame, options = {}) {
        const useVLM = options.useVLM !== false && typeof captureFrame === 'function';
        const segmentFrames = stateContext?.phaseFrames || [];

        const results = [];
        for (const moment of moments) {
            const stateFrames = getStateFramesForMoment(segmentFrames, moment);
            let frames = [];

            if (useVLM && captureFrame) {
                frames = await extractClipFrames(moment, captureFrame);
            }

            let analysis = analyzeClipHeuristic(stateFrames, moment);

            if (useVLM && frames.length > 0) {
                const vlmResult = await analyzeWithVLM(frames, {
                    start_t: moment.start_t,
                    end_t: moment.end_t,
                    type: moment.type,
                    reason: moment.reason,
                    phase_id: stateContext?.phase_id
                });
                if (vlmResult) {
                    const heuristicKM = analysis.key_moments || {};
                    const vlmKM = vlmResult.key_moments || {};
                    analysis = { ...vlmResult, key_moments: { ...heuristicKM, ...vlmKM } };
                }
            }

            if (!frames.length && stateFrames.length > 0) {
                frames = stateFrames.map(f => ({ t: f.t, imageData: null }));
            }

            results.push({ moment, frames, analysis });
        }
        return results;
    }

    global.PhaseVideoAnalyzerV2 = {
        analyzePhaseMoments,
        analyzeClipHeuristic,
        analyzeWithVLM,
        extractClipFrames,
        getStateFramesForMoment,
        computeTemporalFeatures,
        assessTractionQuality,
        assessDissectionPlane,
        assessInstrumentSafety,
        assessProgressionQuality
    };

    /*
     * Example output for a Calot dissection clip (36-42s, exposure moment):
     * {
     *   moment: { t_center: 39, start_t: 36, end_t: 42, type: 'exposure', reason: '...' },
     *   frames: [...],
     *   analysis: {
     *     visibility_score: 4,
     *     safety_score: 4,
     *     efficiency_hint: 5,
     *     bleeding_hint: 'no_bleeding',
     *     traction_quality: 5,
     *     dissection_continuity: 5,
     *     hesitation: 'low',
     *     bleeding_control: 'controlled',
     *     rationale: 'Consistent traction improved visibility and exposed critical structures. Instrument usage remained safe with no significant bleeding.',
     *     assessments: { traction_quality: 5, dissection_plane: 'correct', instrument_safety: 'safe', progression_quality: 'good' },
     *     findings: ['Effective traction improving exposure', 'Progressive exposure toward CVS'],
     *     scoring_source: 'heuristic'
     *   }
     * }
     */

})(typeof window !== 'undefined' ? window : globalThis);
