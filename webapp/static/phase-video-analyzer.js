/**
 * Phase Video Analyzer - CLIP-LEVEL TEMPORAL UNDERSTANDING
 *
 * Evaluates continuous video segments (2-5s clips), NOT isolated frames.
 * Temporal metrics require temporal sequence:
 * - traction_quality: steady/smooth pulling
 * - dissection_continuity: flow continuous or interrupted
 * - hesitation: pauses or indecision
 * - bleeding_control: controlled vs escalating over time
 *
 * Interface: analyzeClip({ clip, metadata })
 * - clip: { frames: [...], timestamps: [...], state_sequence: [...] }
 * - video_segment: optional Blob for future VLM
 *
 * Pluggable for real VLM (GPT-4V, Gemini video) that accepts video clips.
 */

(function (global) {
    'use strict';

    /**
     * Analyzer interface - CLIP-LEVEL
     * @typedef {Object} ClipInput
     * @property {Object} clip - { frames, timestamps, state_sequence?, video_segment? }
     * @property {Array<{t: number, imageData?: string}>} clip.frames - Temporal sequence (5-15 frames)
     * @property {number[]} clip.timestamps - Timestamp for each frame
     * @property {Array} clip.state_sequence - State JSON frames for heuristic temporal analysis
     * @property {Blob} [clip.video_segment] - Optional video blob for VLM
     * @property {Object} metadata - { start_t, end_t, type, reason, phase_id }
     *
     * @typedef {Object} ClipAnalysisOutput
     * @property {number} visibility_score - 1-5
     * @property {number} safety_score - 1-5
     * @property {number} efficiency_hint - 1-5
     * @property {string} bleeding_hint - no_bleeding | controlled_bleeding | bleeding_complication
     * @property {string} rationale - Short explanation
     * @property {boolean} safety_concern
     * @property {boolean} bleeding_complication
     * @property {number} [traction_quality] - 1-5
     * @property {number} [dissection_continuity] - 1-5
     * @property {string} [hesitation] - low | moderate | high
     * @property {string} [bleeding_control] - controlled | escalating | transient
     */

    const FRAME_INTERVAL = 0.4;  // Sample ~2.5 fps for temporal sequence
    const MIN_FRAMES_PER_CLIP = 5;
    const MAX_FRAMES_PER_CLIP = 15;

    /**
     * Extract temporal frame sequence for a clip (2-5s)
     * @param {Object} moment - { start_t, end_t }
     * @param {Function} captureFrame - async (t) => Promise<{imageData}>
     * @returns {Promise<Array<{t: number, imageData?: string}>>}
     */
    async function extractClipFrames(moment, captureFrame) {
        const { start_t, end_t } = moment;
        const duration = end_t - start_t;
        const nFrames = Math.min(MAX_FRAMES_PER_CLIP, Math.max(MIN_FRAMES_PER_CLIP, Math.ceil(duration / FRAME_INTERVAL)));
        const step = duration / (nFrames - 1);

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

    /**
     * Heuristic analyzer: temporal understanding from state_sequence
     * Uses time-series patterns, not isolated frame stats.
     */
    async function analyzeClipHeuristic(input) {
        const { clip, metadata } = input;
        const stateSeq = clip.state_sequence || [];
        const timestamps = clip.timestamps || clip.frames?.map(f => f.t) || [];

        if (stateSeq.length < 2) {
            return fallbackSingleFrameAnalysis(stateSeq, metadata);
        }

        const { visibility_score, safety_score, bleeding_hint, safety_concern, bleeding_complication } =
            computeBaseScores(stateSeq);

        const traction_quality = computeTractionQuality(stateSeq);
        const dissection_continuity = computeDissectionContinuity(stateSeq);
        const hesitation = computeHesitation(stateSeq);
        const bleeding_control = computeBleedingControl(stateSeq);

        const rationale = buildTemporalRationale(metadata, {
            traction_quality,
            dissection_continuity,
            hesitation,
            bleeding_control
        });

        return {
            visibility_score,
            safety_score,
            efficiency_hint: 3,
            bleeding_hint,
            rationale,
            safety_concern,
            bleeding_complication,
            traction_quality,
            dissection_continuity,
            hesitation,
            bleeding_control,
            scoring_source: 'heuristic'
        };
    }

    function fallbackSingleFrameAnalysis(stateSeq, metadata) {
        const f = stateSeq[0] || {};
        const clarity = typeof f.clarity_score === 'number' ? f.clarity_score : 0.5;
        const blood = f.tissues?.blood?.pixel_count || 0;
        let visibility_score = clarity >= 0.75 ? 4 : clarity >= 0.5 ? 3 : 2;
        let safety_score = blood > 5000 ? 2 : blood > 2000 ? 3 : 4;
        let bleeding_hint = blood > 10000 ? 'bleeding_complication' : blood > 500 ? 'controlled_bleeding' : 'no_bleeding';
        return {
            visibility_score,
            safety_score,
            efficiency_hint: 3,
            bleeding_hint,
            rationale: `${metadata?.type || 'clip'}: insufficient temporal data, single-frame fallback`,
            safety_concern: safety_score <= 2,
            bleeding_complication: bleeding_hint === 'bleeding_complication',
            traction_quality: 3,
            dissection_continuity: 3,
            hesitation: 'low',
            bleeding_control: bleeding_hint === 'no_bleeding' ? 'controlled' : 'transient',
            scoring_source: 'heuristic'
        };
    }

    /**
     * Traction quality: consistency of tissue geometry over time
     * - Steady: low variance in geometry
     * - Erratic: high variance, sudden jumps
     */
    function computeTractionQuality(stateSeq) {
        const areas = [];
        const perimeters = [];
        for (const f of stateSeq) {
            const gb = f.tissues?.gallbladder;
            if (gb?.geometry?.area_px) areas.push(gb.geometry.area_px);
            if (gb?.geometry?.perimeter_px) perimeters.push(gb.geometry.perimeter_px);
        }
        if (areas.length < 2) return 3;

        const areaVar = variance(areas);
        const perimVar = variance(perimeters);
        const meanArea = areas.reduce((a, b) => a + b, 0) / areas.length;
        const cv = meanArea > 0 ? Math.sqrt(areaVar) / meanArea : 0;

        if (cv < 0.05) return 5;
        if (cv < 0.15) return 4;
        if (cv < 0.3) return 3;
        if (cv < 0.5) return 2;
        return 1;
    }

    /**
     * Dissection continuity: continuity of clarity/blood over time
     * - Continuous: smooth transitions
     * - Discontinuous: sudden gaps, jumps
     */
    function computeDissectionContinuity(stateSeq) {
        const clarity = stateSeq.map(f => typeof f.clarity_score === 'number' ? f.clarity_score : 0.5);
        const blood = stateSeq.map(f => f.tissues?.blood?.pixel_count || 0);

        let discontinuities = 0;
        for (let i = 1; i < clarity.length; i++) {
            const dClarity = Math.abs(clarity[i] - clarity[i - 1]);
            const dBlood = Math.abs(blood[i] - blood[i - 1]);
            if (dClarity > 0.3 || dBlood > 3000) discontinuities++;
        }
        const ratio = discontinuities / (clarity.length - 1);

        if (ratio < 0.1) return 5;
        if (ratio < 0.25) return 4;
        if (ratio < 0.5) return 3;
        if (ratio < 0.75) return 2;
        return 1;
    }

    /**
     * Hesitation: periods of little change (static = hesitating)
     */
    function computeHesitation(stateSeq) {
        const changeMagnitudes = [];
        for (let i = 1; i < stateSeq.length; i++) {
            const prev = stateSeq[i - 1];
            const curr = stateSeq[i];
            let change = 0;
            if (typeof prev.clarity_score === 'number' && typeof curr.clarity_score === 'number') {
                change += Math.abs(curr.clarity_score - prev.clarity_score);
            }
            const pB = prev.tissues?.blood?.pixel_count || 0;
            const cB = curr.tissues?.blood?.pixel_count || 0;
            change += Math.abs(cB - pB) / 5000;
            changeMagnitudes.push(change);
        }
        const avgChange = changeMagnitudes.reduce((a, b) => a + b, 0) / (changeMagnitudes.length || 1);
        const staticCount = changeMagnitudes.filter(c => c < 0.05).length;
        const staticRatio = staticCount / (changeMagnitudes.length || 1);

        if (staticRatio > 0.6) return 'high';
        if (staticRatio > 0.3 || avgChange < 0.1) return 'moderate';
        return 'low';
    }

    /**
     * Bleeding control: trend over time
     * - controlled: stable or decreasing
     * - escalating: increasing
     * - transient: brief spike then resolved
     */
    function computeBleedingControl(stateSeq) {
        const blood = stateSeq.map(f => f.tissues?.blood?.pixel_count || 0);
        const maxB = Math.max(...blood);
        if (maxB < 500) return 'controlled';

        const firstHalf = blood.slice(0, Math.floor(blood.length / 2));
        const secondHalf = blood.slice(Math.floor(blood.length / 2));
        const avgFirst = firstHalf.reduce((a, b) => a + b, 0) / (firstHalf.length || 1);
        const avgSecond = secondHalf.reduce((a, b) => a + b, 0) / (secondHalf.length || 1);

        if (avgSecond > avgFirst * 1.5) return 'escalating';
        if (avgSecond < avgFirst * 0.5) return 'controlled';
        if (blood.filter(b => b > 2000).length <= 2) return 'transient';
        return 'controlled';
    }

    function variance(arr) {
        const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
        return arr.reduce((s, x) => s + (x - mean) ** 2, 0) / arr.length;
    }

    function computeBaseScores(stateSeq) {
        const avgClarity = stateSeq.reduce((s, f) => s + (typeof f.clarity_score === 'number' ? f.clarity_score : 0.5), 0) / stateSeq.length;
        const maxBlood = Math.max(...stateSeq.map(f => f.tissues?.blood?.pixel_count || 0));

        let visibility_score = avgClarity >= 0.95 ? 5 : avgClarity >= 0.75 ? 4 : avgClarity >= 0.55 ? 3 : avgClarity >= 0.35 ? 2 : 1;
        let safety_score = 4;
        let bleeding_hint = 'no_bleeding';
        let safety_concern = false;
        let bleeding_complication = false;

        if (maxBlood > 10000) {
            safety_score = 1;
            safety_concern = true;
            bleeding_hint = 'bleeding_complication';
            bleeding_complication = true;
        } else if (maxBlood > 5000) {
            safety_score = 2;
            safety_concern = true;
            bleeding_hint = 'controlled_bleeding';
        } else if (maxBlood > 2000) {
            safety_score = 3;
            bleeding_hint = 'controlled_bleeding';
        } else if (maxBlood > 500) {
            bleeding_hint = 'controlled_bleeding';
        }

        return { visibility_score, safety_score, bleeding_hint, safety_concern, bleeding_complication };
    }

    function buildTemporalRationale(metadata, temporal) {
        const parts = [];
        if (temporal.traction_quality <= 2) parts.push('Erratic traction');
        if (temporal.dissection_continuity <= 2) parts.push('Discontinuous dissection');
        if (temporal.hesitation === 'high') parts.push('Noticeable hesitation');
        if (temporal.bleeding_control === 'escalating') parts.push('Bleeding escalating');
        if (parts.length === 0) parts.push('Steady progression');
        return `${metadata?.type || 'clip'}: ${parts.join('; ')}`;
    }

    let currentAnalyzer = null;

    function setAnalyzer(fn) {
        currentAnalyzer = fn || null;
    }

    /**
     * OpenAI VLM analyzer - calls /api/vlm/analyze-clip
     */
    async function analyzeClipOpenAI(input) {
        const { clip, metadata } = input;
        const frames = clip.frames || [];
        const imageB64 = frames
            .map(f => f.imageData)
            .filter(Boolean)
            .map(d => (typeof d === 'string' && d.startsWith('data:')) ? d : `data:image/jpeg;base64,${d}`);
        const timestamps = frames.map(f => f.t);

        if (imageB64.length === 0) {
            console.log('[VLM] No frames with imageData, using heuristic');
            return analyzeClipHeuristic(input);
        }

        try {
            const res = await fetch('/api/vlm/analyze-clip', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frames: imageB64,
                    timestamps,
                    metadata: metadata || {}
                })
            });
            if (!res.ok) throw new Error(res.statusText || 'VLM request failed');
            const result = await res.json();
            console.log('[VLM] API success, normalizing result');
            return normalizeVLMResult(result);
        } catch (e) {
            console.warn('[VLM] OpenAI analysis failed, fallback to heuristic:', e.message);
            return analyzeClipHeuristic(input);
        }
    }

    function normalizeVLMResult(r) {
        return {
            visibility_score: clampScore(r.visibility_score, 1, 5),
            safety_score: clampScore(r.safety_score, 1, 5),
            efficiency_hint: clampScore(r.efficiency_hint, 1, 5),
            bleeding_hint: ['no_bleeding', 'controlled_bleeding', 'bleeding_complication'].includes(r.bleeding_hint) ? r.bleeding_hint : 'no_bleeding',
            rationale: r.rationale || 'VLM analysis',
            safety_concern: !!r.safety_concern,
            bleeding_complication: !!r.bleeding_complication,
            traction_quality: clampScore(r.traction_quality, 1, 5),
            dissection_continuity: clampScore(r.dissection_continuity, 1, 5),
            hesitation: ['low', 'moderate', 'high'].includes(r.hesitation) ? r.hesitation : 'low',
            bleeding_control: ['controlled', 'escalating', 'transient'].includes(r.bleeding_control) ? r.bleeding_control : 'controlled',
            scoring_source: 'VLM',
            tokens_used: typeof r.tokens_used === 'number' ? r.tokens_used : 0
        };
    }

    function clampScore(v, minV, maxV) {
        const n = parseInt(v, 10);
        if (isNaN(n)) return 3;
        return Math.max(minV, Math.min(maxV, n));
    }

    /**
     * Default: try OpenAI VLM first, fallback to heuristic
     */
    async function analyzeClipWithFallback(input) {
        const fn = currentAnalyzer || analyzeClipOpenAI;
        return fn(input);
    }

    /**
     * Analyze a clip (temporal sequence) - NOT single frames
     * Uses OpenAI VLM when available, else heuristic
     * @param {ClipInput} input
     * @returns {Promise<ClipAnalysisOutput>}
     */
    async function analyzeClip(input) {
        return analyzeClipWithFallback(input);
    }

    /**
     * Analyze all clips for a phase
     * @param {Array} moments - From PhaseMomentSelector
     * @param {Object} stateContext - { phaseFrames, phase_id, start_ts, end_ts }
     * @param {Function} captureFrame - async (t) => Promise<{imageData}>
     * @returns {Promise<Array<{moment, frames, analysis}>>}
     */
    async function analyzePhaseMoments(moments, stateContext, captureFrame) {
        const results = [];
        for (const moment of moments) {
            const frames = await extractClipFrames(moment, captureFrame);
            const timestamps = frames.map(f => f.t);
            const stateSeq = (stateContext.phaseFrames || []).filter(
                f => f.t >= moment.start_t && f.t <= moment.end_t
            );

            const clip = {
                frames,
                timestamps,
                state_sequence: stateSeq
            };

            const analysis = await analyzeClip({
                clip,
                metadata: {
                    start_t: moment.start_t,
                    end_t: moment.end_t,
                    type: moment.type,
                    reason: moment.reason,
                    phase_id: stateContext.phase_id
                }
            });

            results.push({ moment, frames, analysis });
        }
        return results;
    }

    global.PhaseVideoAnalyzer = {
        extractClipFrames,
        analyzeClip,
        analyzePhaseMoments,
        setAnalyzer,
        analyzeClipHeuristic,
        analyzeClipOpenAI
    };
})(typeof window !== 'undefined' ? window : globalThis);
