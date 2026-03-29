/**
 * Phase Clip Generator
 * Splits phase [start_ts, end_ts] into candidate clips for VLM key-clip selection.
 * Uses per-phase default duration from PhaseClipConfig; global bounds 2.5-5.0s.
 * @module PhaseClipGenerator
 */

(function (global) {
    'use strict';

    const DEFAULT_CLIP_DURATION = 3;
    const DEFAULT_STRIDE = 1.5;
    const DEFAULT_FRAME_INTERVAL = 0.4;
    const MIN_CLIP_DURATION = 2.5;
    const MAX_CLIP_DURATION = 5.0;
    const MIN_FRAMES_PER_CLIP = 5;
    const MAX_FRAMES_PER_CLIP = 12;

    function getClipDurationForPhase(phaseId) {
        const cfg = global.PhaseClipConfig;
        if (cfg && cfg.PER_PHASE_DEFAULT_DURATION && cfg.PER_PHASE_DEFAULT_DURATION[phaseId] != null) {
            return Math.max(cfg.MIN_CLIP_DURATION || 2.5, Math.min(cfg.MAX_CLIP_DURATION || 5, cfg.PER_PHASE_DEFAULT_DURATION[phaseId]));
        }
        return Math.max(MIN_CLIP_DURATION, Math.min(MAX_CLIP_DURATION, DEFAULT_CLIP_DURATION));
    }

    /**
     * Generate candidate clips for a phase
     * @param {Object} options
     * @param {Object} options.phaseInfo - { phase_id, start_ts, end_ts }
     * @param {number} [options.clipDuration] - Clip length in seconds (default: per-phase from PhaseClipConfig)
     * @param {number} [options.stride=1.5] - Step between clip centers
     * @param {number} [options.frameInterval=0.4] - Frame sampling interval for VLM
     * @param {Function} [options.captureFrame] - async (t) => { imageData }
     * @returns {Promise<PhaseClip[]>}
     */
    async function generatePhaseClips(options) {
        const {
            phaseInfo,
            clipDuration: explicitDuration,
            stride = DEFAULT_STRIDE,
            frameInterval = DEFAULT_FRAME_INTERVAL,
            captureFrame = null
        } = options || {};

        const phase_id = phaseInfo?.phase_id || phaseInfo?.phase || 'Preparation';
        const clipDuration = explicitDuration != null ? explicitDuration : getClipDurationForPhase(phase_id);
        let start_ts = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        let end_ts = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? 60;

        const duration = end_ts - start_ts;
        if (duration <= 0) return [];

        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            console.log('[VLM ClipGen] 输入:', { phase: phase_id, range: `${start_ts.toFixed(1)}s-${end_ts.toFixed(1)}s`, duration: duration.toFixed(1) + 's', stride });
        }

        const effectiveDuration = Math.max(clipDuration, MIN_CLIP_DURATION);
        const halfClip = effectiveDuration / 2;
        const clips = [];
        let t_center = start_ts + halfClip;
        let clipIndex = 0;

        while (t_center < end_ts - 0.5) {
            const clip_start = Math.max(start_ts, t_center - halfClip);
            const clip_end = Math.min(end_ts, t_center + halfClip);
            const clip_id = `${phase_id}_clip_${clipIndex}`;

            const clip = {
                clip_id,
                phase_id,
                start_t: clip_start,
                end_t: clip_end,
                t_center: (clip_start + clip_end) / 2,
                duration: clip_end - clip_start,
                frames: []
            };

            if (captureFrame && typeof captureFrame === 'function') {
                const nFrames = Math.min(
                    MAX_FRAMES_PER_CLIP,
                    Math.max(MIN_FRAMES_PER_CLIP, Math.ceil((clip_end - clip_start) / frameInterval))
                );
                const step = (clip_end - clip_start) / (nFrames - 1) || 0;
                for (let i = 0; i < nFrames; i++) {
                    const t = clip_start + i * step;
                    try {
                        const result = await captureFrame(t);
                        clip.frames.push({
                            t,
                            imageData: result?.imageData ?? result
                        });
                    } catch (e) {
                        clip.frames.push({ t, imageData: null });
                    }
                }
            }

            clips.push(clip);
            clipIndex++;
            t_center += stride;
        }

        if (clips.length === 0 && duration >= MIN_CLIP_DURATION) {
            clips.push({
                clip_id: `${phase_id}_clip_0`,
                phase_id,
                start_t: start_ts,
                end_t: end_ts,
                t_center: (start_ts + end_ts) / 2,
                duration,
                frames: []
            });
        }

        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            const list = clips.map(c => `  • ${c.clip_id}: ${(c.start_t || 0).toFixed(1)}s-${(c.end_t || 0).toFixed(1)}s (center ${(c.t_center || 0).toFixed(1)}s)`);
            console.log('[VLM ClipGen] 找到', clips.length, '个候选 clips:\n' + list.join('\n'));
        }
        return clips;
    }

    /**
     * Generate clips without frames (for selector that will sample later)
     */
    function generatePhaseClipsSync(phaseInfo, clipDuration, stride = DEFAULT_STRIDE) {
        const phase_id = phaseInfo?.phase_id || phaseInfo?.phase || 'Preparation';
        const effectiveDuration = clipDuration != null ? clipDuration : getClipDurationForPhase(phase_id);
        const start_ts = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        const end_ts = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? 60;
        const duration = end_ts - start_ts;
        if (duration <= 0) return [];

        const dur = Math.max(effectiveDuration, MIN_CLIP_DURATION);
        const halfClip = dur / 2;
        const clips = [];
        let t_center = start_ts + halfClip;
        let clipIndex = 0;

        while (t_center < end_ts - 0.5) {
            const clip_start = Math.max(start_ts, t_center - halfClip);
            const clip_end = Math.min(end_ts, t_center + halfClip);
            clips.push({
                clip_id: `${phase_id}_clip_${clipIndex}`,
                phase_id,
                start_t: clip_start,
                end_t: clip_end,
                t_center: (clip_start + clip_end) / 2,
                duration: clip_end - clip_start,
                frames: []
            });
            clipIndex++;
            t_center += stride;
        }

        if (clips.length === 0 && duration >= MIN_CLIP_DURATION) {
            clips.push({
                clip_id: `${phase_id}_clip_0`,
                phase_id,
                start_t: start_ts,
                end_t: end_ts,
                t_center: (start_ts + end_ts) / 2,
                duration,
                frames: []
            });
        }

        return clips;
    }

    /**
     * Generate coarse candidates integrating CV key frame proposals.
     * Returns BOTH timeline-based clips and CV proposal seeds for hybrid pipeline.
     * @param {Object} options - { phaseInfo, stateFrames?, clipDuration, stride, captureFrame }
     * @returns {Promise<{ clips: PhaseClip[], cvSeeds: CvSeed[] }>}
     */
    async function generateCoarseCandidatesWithCVSeeds(options) {
        const { phaseInfo, stateFrames = null, clipDuration, stride = DEFAULT_STRIDE, captureFrame = null } = options || {};
        const phase_id = phaseInfo?.phase_id || 'Preparation';
        const start_ts = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        const end_ts = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? 60;
        const duration = end_ts - start_ts;
        if (duration <= 0) return { clips: [], cvSeeds: [] };

        const timelineClips = generatePhaseClipsSync(phaseInfo, clipDuration, stride);
        const cvSeeds = [];
        const CVProposer = global.CVKeyFrameProposer;
        if (stateFrames && stateFrames.length > 0 && CVProposer?.proposeKeyFrames) {
            const proposals = CVProposer.proposeKeyFrames(stateFrames, {
                phase_id,
                start_ts,
                end_ts
            });
            const riskProposals = CVProposer.getRiskProposals?.(proposals) || proposals.filter(p => ['risk', 'bleeding', 'ambiguity'].includes(p.proposal_type));
            for (const p of proposals) {
                cvSeeds.push({
                    frame_ts: p.frame_ts,
                    proposal_type: p.proposal_type,
                    signal_source: p.signal_source,
                    score: p.score,
                    rationale: p.rationale,
                    is_risk: riskProposals.some(r => r.frame_ts === p.frame_ts)
                });
            }
        }
        const merged = mergeCoarseCandidatesWithCVSeeds(timelineClips, cvSeeds, phaseInfo);
        return { clips: merged, cvSeeds };
    }

    function mergeCoarseCandidatesWithCVSeeds(timelineClips, cvSeeds, phaseInfo) {
        const start_ts = phaseInfo?.start_ts ?? 0;
        const end_ts = phaseInfo?.end_ts ?? 60;
        const phase_id = phaseInfo?.phase_id || 'phase';
        const seen = new Map();
        for (const c of timelineClips || []) {
            const k = Math.round((c.t_center ?? 0) / 2) * 2;
            if (!seen.has(k)) seen.set(k, c);
        }
        const result = [...(timelineClips || [])];
        for (const s of cvSeeds || []) {
            const t = s.frame_ts;
            const k = Math.round(t / 2) * 2;
            const isValuablePositive = s.proposal_type === 'clear_cvs_exposure';
            if (seen.has(k) && !s.is_risk && !isValuablePositive) continue;
            const half = 2;
            const clip = {
                clip_id: `${phase_id}_cvseed_${Math.round(t)}`,
                phase_id,
                start_t: Math.max(start_ts, t - half),
                end_t: Math.min(end_ts, t + half),
                t_center: t,
                duration: Math.min(end_ts, t + half) - Math.max(start_ts, t - half),
                frames: [],
                _cv_seed: true,
                _is_risk_seed: !!s.is_risk,
                _proposal_type: s.proposal_type
            };
            result.push(clip);
            if (s.is_risk || isValuablePositive) seen.set(k, clip);
        }
        result.sort((a, b) => (a.t_center ?? 0) - (b.t_center ?? 0));
        return result;
    }

    global.PhaseClipGenerator = {
        generatePhaseClips,
        generatePhaseClipsSync,
        generateCoarseCandidatesWithCVSeeds,
        getClipDurationForPhase,
        DEFAULT_CLIP_DURATION,
        DEFAULT_STRIDE,
        DEFAULT_FRAME_INTERVAL,
        MIN_CLIP_DURATION,
        MAX_CLIP_DURATION
    };
})(typeof window !== 'undefined' ? window : globalThis);
