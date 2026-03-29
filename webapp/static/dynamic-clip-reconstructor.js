/**
 * Dynamic Clip Reconstructor
 * Reconstructs clip windows: VLM-driven (preferred) or role-template fallback.
 * Constraints: duration 2-12s, phase bounds.
 * @module DynamicClipReconstructor
 */
(function (global) {
    'use strict';

    const cfg = global.PhaseClipConfig || {};

    const CONSTRAINT = {
        min_duration: 2,
        max_duration: 5,
        min_before: 0.5,
        min_after: 0.5,
        final_cvs_window_max_duration: 15
    };

    const ROLE_WINDOW_TEMPLATES = {
        risk_moment: { before: 1, after: 2 },
        bleeding_event: { before: 2, after: 3 },
        cvs_progression: { before: 3, after: 3 },
        meaningful_progress: { before: 2, after: 2 },
        best_exposure: { before: 1.5, after: 1.5 },
        clear_cvs_exposure: { before: 1.5, after: 1.5 },
        first_structure_exposure: { before: 2, after: 2 },
        persistent_ambiguity: { before: 4, after: 4 },
        stalled_dissection: { before: 3, after: 3 },
        pre_final_state: { before: 2, after: 3 },
        final_cvs_state: { before: 2, after: 2 },
        result_state: { before: 1.5, after: 1.5 },
        unsafe_progression: { before: 1.5, after: 2.5 },
        initial_state: { before: 1.5, after: 1.5 }
    };

    const DEFAULT_TEMPLATE = { before: 2, after: 2 };

    function getWindowForRole(role) {
        const t = ROLE_WINDOW_TEMPLATES[role] || DEFAULT_TEMPLATE;
        return { before: t.before, after: t.after };
    }

    function clampWindow(before, after, tCenter, phaseStart, phaseEnd, opts) {
        const maxDur = (opts && opts.max_duration != null) ? opts.max_duration : CONSTRAINT.max_duration;
        before = Math.max(CONSTRAINT.min_before, before);
        after = Math.max(CONSTRAINT.min_after, after);
        let dur = before + after;
        if (dur < CONSTRAINT.min_duration) {
            const scale = CONSTRAINT.min_duration / dur;
            before *= scale;
            after *= scale;
            dur = CONSTRAINT.min_duration;
        } else if (dur > maxDur) {
            const scale = maxDur / dur;
            before *= scale;
            after *= scale;
            dur = maxDur;
        }
        let start_t = Math.max(phaseStart, tCenter - before);
        let end_t = Math.min(phaseEnd, tCenter + after);
        const actualDur = end_t - start_t;
        if (actualDur < CONSTRAINT.min_duration && end_t - start_t > 0) {
            const half = CONSTRAINT.min_duration / 2;
            start_t = Math.max(phaseStart, tCenter - half);
            end_t = Math.min(phaseEnd, tCenter + half);
        }
        return { start_t, end_t };
    }

    /**
     * Reconstruct a clip around t_center (template-based, no VLM).
     */
    function reconstructClip(seed, options) {
        const { phase_start_ts = 0, phase_end_ts = 0, cv_signals = null } = options || {};
        const tCenter = seed.t_center ?? seed.frame_ts ?? 0;
        const role = seed.role || 'transition';
        const clipId = seed.clip_id || `${seed.phase_id || 'phase'}_recon_${Math.round(tCenter)}`;
        const template = getWindowForRole(role);
        let before = template.before;
        let after = template.after;
        if (cv_signals && cv_signals[Math.round(tCenter)]) {
            const sig = cv_signals[Math.round(tCenter)];
            if (sig.blood > 0.5) { after = Math.max(after, 3); before = Math.max(before, 2); }
            if (sig.clarity < 0.4) { before = Math.min(before + 1, 5); after = Math.min(after + 1, 5); }
        }
        const { start_t, end_t } = clampWindow(before, after, tCenter, phase_start_ts, phase_end_ts);
        const t_center = (start_t + end_t) / 2;
        return {
            clip_id: clipId,
            start_t,
            end_t,
            t_center,
            duration: end_t - start_t,
            role,
            frames: [],
            reconstruction_source: seed.selection_source || 'reconstructed',
            original_seed: seed
        };
    }

    /**
     * Ask VLM to suggest clip window; apply constraints; fall back to template on failure.
     */
    async function suggestWindowFromVLM(frameB64, tCenter, role, phaseId, phaseStart, phaseEnd) {
        try {
            const res = await fetch('/api/vlm/suggest-clip-window', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frame_base64: frameB64,
                    t_center: tCenter,
                    role,
                    phase_id: phaseId,
                    phase_start_ts: phaseStart,
                    phase_end_ts: phaseEnd
                })
            });
            if (!res.ok) return null;
            const data = await res.json();
            const before = parseFloat(data.before_sec);
            const after = parseFloat(data.after_sec);
            if (isNaN(before) || isNaN(after) || before < 0 || after < 0) return null;
            return { before, after, rationale: data.rationale };
        } catch (e) {
            return null;
        }
    }

    /**
     * Reconstruct clips using VLM-driven windows (parallel). Falls back to template on VLM failure.
     * @param {Array} selectedCoarse - selected clips from coarse VLM
     * @param {Object} phaseInfo - phase bounds
     * @param {Function} captureFrame - async (t) => { imageData } to get frame for VLM
     * @returns {Promise<Array>} reconstructed clips
     */
    async function reconstructClipsWithVLM(selectedCoarse, phaseInfo, captureFrame) {
        const phaseStart = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        const phaseEnd = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? 0;
        const phaseId = phaseInfo?.phase_id ?? 'Preparation';
        const DEBUG = () => typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);

        const getFrameB64 = async (sc) => {
            const clip = sc.clip || sc;
            const tCenter = clip.t_center ?? (clip.start_t + clip.end_t) / 2;
            if (clip.frames?.length > 0) {
                const mid = clip.frames[Math.floor(clip.frames.length / 2)];
                const d = mid?.imageData;
                return d && (typeof d === 'string' && d.startsWith('data:') ? d : `data:image/jpeg;base64,${d}`);
            }
            if (captureFrame && typeof captureFrame === 'function') {
                const r = await captureFrame(tCenter);
                const d = r?.imageData ?? r;
                return d && (typeof d === 'string' && d.startsWith('data:') ? d : `data:image/jpeg;base64,${d}`);
            }
            return null;
        };

        const tasks = (selectedCoarse || []).map(async (sc) => {
            const clip = sc.clip || sc;
            const tCenter = clip.t_center ?? (clip.start_t + clip.end_t) / 2;
            const role = sc.role || clip.role || 'transition';
            const clipId = clip.clip_id || `${phaseId}_recon_${Math.round(tCenter)}`;

            if (clip._is_final_cvs_window) {
                const outerStart = clip._final_cvs_outer_start != null ? clip._final_cvs_outer_start : Math.max(phaseStart, phaseEnd - CONSTRAINT.final_cvs_window_max_duration);
                const outerEnd = clip._final_cvs_outer_end != null ? clip._final_cvs_outer_end : phaseEnd;
                if (clip._judgment_subwindow_resolved) {
                    let start_t = Math.max(outerStart, Math.min(clip.start_t ?? outerStart, outerEnd));
                    let end_t = Math.max(outerStart, Math.min(clip.end_t ?? outerEnd, outerEnd));
                    if (end_t <= start_t) {
                        start_t = outerStart;
                        end_t = outerEnd;
                    }
                    const recon = {
                        ...clip,
                        clip_id: clipId,
                        start_t,
                        end_t,
                        t_center: (start_t + end_t) / 2,
                        duration: end_t - start_t,
                        frames: [],
                        reconstruction_source: 'judgment_subwindow_locked',
                        _is_final_cvs_window: true,
                        _judgment_subwindow_resolved: true,
                        _final_cvs_outer_start: outerStart,
                        _final_cvs_outer_end: outerEnd
                    };
                    if (DEBUG()) console.log(`  [Recon] ${clipId} [final_cvs_state] ${start_t.toFixed(1)}-${end_t.toFixed(1)}s (locked inside outer ${outerStart.toFixed(1)}-${outerEnd.toFixed(1)}s)`);
                    return { ...sc, clip: recon, reconstructed: true };
                }
                const frameB64 = await getFrameB64(sc);
                let before;
                let after;
                let source = 'template';
                if (frameB64) {
                    const vlm = await suggestWindowFromVLM(frameB64, tCenter, 'final_cvs_state', phaseId, outerStart, outerEnd);
                    if (vlm) {
                        before = vlm.before;
                        after = vlm.after;
                        source = 'vlm';
                    }
                }
                if (before == null || after == null) {
                    const span = Math.min(CONSTRAINT.final_cvs_window_max_duration, outerEnd - outerStart);
                    before = span / 2;
                    after = span / 2;
                }
                const { start_t, end_t } = clampWindow(before, after, tCenter, outerStart, outerEnd, { max_duration: CONSTRAINT.final_cvs_window_max_duration });
                const recon = {
                    clip_id: clipId,
                    start_t,
                    end_t,
                    t_center: (start_t + end_t) / 2,
                    duration: end_t - start_t,
                    frames: [],
                    reconstruction_source: source,
                    _is_final_cvs_window: true,
                    _final_cvs_outer_start: outerStart,
                    _final_cvs_outer_end: outerEnd,
                    original_clip_id: clip.clip_id
                };
                if (DEBUG()) console.log(`  [Recon] ${clipId} [final_cvs_state] ${start_t.toFixed(1)}-${end_t.toFixed(1)}s (${source}, bounded to last 15s)`);
                return { ...sc, clip: recon, reconstructed: true };
            }

            const frameB64 = await getFrameB64(sc);
            let before, after, source;
            if (frameB64) {
                const vlm = await suggestWindowFromVLM(frameB64, tCenter, role, phaseId, phaseStart, phaseEnd);
                if (vlm) {
                    before = vlm.before;
                    after = vlm.after;
                    source = 'vlm';
                }
            }
            if (before == null || after == null) {
                const t = getWindowForRole(role);
                before = t.before;
                after = t.after;
                source = 'template';
            }

            const { start_t, end_t } = clampWindow(before, after, tCenter, phaseStart, phaseEnd);
            const recon = {
                clip_id: clipId,
                start_t,
                end_t,
                t_center: (start_t + end_t) / 2,
                duration: end_t - start_t,
                role,
                frames: [],
                reconstruction_source: source,
                original_seed: clip
            };
            recon.anchor_type = sc.anchor_type;
            recon.reason = sc.reason || sc.selection_reason;
            recon.importance = sc.importance ?? 0.8;

            if (DEBUG()) {
                console.log(`  [Recon] ${clipId} [${role}] ${start_t.toFixed(1)}-${end_t.toFixed(1)}s (${source})`);
            }
            return { ...sc, clip: recon, reconstructed: true };
        });

        return Promise.all(tasks);
    }

    /**
     * Reconstruct all selected coarse clips (template-based, sync, no VLM).
     */
    function reconstructClips(selectedCoarse, phaseInfo, cvSignals) {
        const phaseStart = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        const phaseEnd = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? 0;
        const phaseId = phaseInfo?.phase_id ?? 'Preparation';

        const clips = [];
        for (const sc of selectedCoarse || []) {
            const clip = sc.clip || sc;
            const tCenter = clip.t_center ?? (clip.start_t + clip.end_t) / 2;
            const seed = {
                t_center: tCenter,
                role: sc.role || clip.role || 'transition',
                clip_id: clip.clip_id,
                phase_id: phaseId,
                selection_source: sc.selection_source || clip.selection_source
            };
            const recon = reconstructClip(seed, {
                phase_start_ts: phaseStart,
                phase_end_ts: phaseEnd,
                cv_signals: cvSignals
            });
            recon.anchor_type = sc.anchor_type;
            recon.reason = sc.reason || sc.selection_reason;
            recon.importance = sc.importance ?? 0.8;
            clips.push({ ...sc, clip: recon, reconstructed: true });
        }
        return clips;
    }

    global.DynamicClipReconstructor = {
        reconstructClip,
        reconstructClips,
        reconstructClipsWithVLM,
        getWindowForRole,
        clampWindow,
        CONSTRAINT,
        ROLE_WINDOW_TEMPLATES
    };
})(typeof window !== 'undefined' ? window : globalThis);
