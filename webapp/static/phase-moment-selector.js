/**
 * Phase Moment Selector
 *
 * Selects informative temporal windows within a phase for AI analysis.
 * Outputs short temporal windows (not single timestamps) with:
 * - t_center, start_t, end_t, type, reason
 */

(function (global) {
    'use strict';

    const MOMENT_TYPES = {
        VISIBILITY_PEAK: 'visibility_peak',
        VISIBILITY_DIP: 'visibility_dip',
        CRITICAL_STRUCTURE: 'critical_structure',
        INSTRUMENT_INTERACTION: 'instrument_interaction',
        BLEEDING_EVENT: 'bleeding_event',
        SAFETY_CONCERN: 'safety_concern',
        PHASE_TRANSITION: 'phase_transition',
        REPRESENTATIVE: 'representative'
    };

    const WINDOW_MIN_DURATION = 2;   // seconds
    const WINDOW_MAX_DURATION = 15;  // seconds
    const MAX_MOMENTS_PER_PHASE = 8;

    /**
     * Select informative temporal windows within a phase
     * @param {Object} params
     * @param {Array} params.frames - Phase frames from state JSON
     * @param {number} params.start_ts - Phase start timestamp
     * @param {number} params.end_ts - Phase end timestamp
     * @param {string} params.phase_id - Phase identifier
     * @returns {Array<{t_center, start_t, end_t, type, reason}>}
     */
    function selectMoments({ frames, start_ts, end_ts, phase_id }) {
        if (!frames || frames.length === 0) {
            return [];
        }

        const moments = [];
        const seenRanges = new Set();

        // 1. Visibility peaks (best clarity)
        const visPeak = findVisibilityPeak(frames);
        if (visPeak) {
            const w = makeWindow(visPeak.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.VISIBILITY_PEAK,
                    reason: 'Peak anatomical visibility for structure assessment'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 2. Visibility dips (problematic moments)
        const visDip = findVisibilityDip(frames);
        if (visDip) {
            const w = makeWindow(visDip.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.VISIBILITY_DIP,
                    reason: 'Reduced visibility - blood/smoke interference'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 3. Critical structure exposure (phase-specific)
        const critStruct = findCriticalStructureMoment(frames, phase_id);
        if (critStruct) {
            const w = makeWindow(critStruct.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.CRITICAL_STRUCTURE,
                    reason: critStruct.reason || 'Key anatomical structure identified'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 4. Instrument interaction
        const instrMoment = findInstrumentInteractionMoment(frames);
        if (instrMoment) {
            const w = makeWindow(instrMoment.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.INSTRUMENT_INTERACTION,
                    reason: 'Active instrument manipulation'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 5. Bleeding events
        const bleedingMoments = findBleedingMoments(frames);
        for (const b of bleedingMoments) {
            if (moments.length >= MAX_MOMENTS_PER_PHASE) break;
            const w = makeWindow(b.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.BLEEDING_EVENT,
                    reason: b.reason || 'Bleeding detected'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 6. Safety concern (high blood, risky proximity)
        const safetyMoment = findSafetyConcernMoment(frames);
        if (safetyMoment) {
            const w = makeWindow(safetyMoment.t, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.SAFETY_CONCERN,
                    reason: safetyMoment.reason || 'Safety concern detected'
                });
                seenRanges.add(rangeKey(w));
            }
        }

        // 7. Representative middle of phase (if we have room)
        if (moments.length < MAX_MOMENTS_PER_PHASE) {
            const midT = (start_ts + end_ts) / 2;
            const w = makeWindow(midT, start_ts, end_ts);
            if (w && !overlapsAny(w, seenRanges)) {
                moments.push({
                    t_center: w.t_center,
                    start_t: w.start_t,
                    end_t: w.end_t,
                    type: MOMENT_TYPES.REPRESENTATIVE,
                    reason: 'Representative phase segment'
                });
            }
        }

        return moments.slice(0, MAX_MOMENTS_PER_PHASE);
    }

    function makeWindow(t_center, phaseStart, phaseEnd) {
        const half = Math.min(WINDOW_MAX_DURATION / 2, Math.max(WINDOW_MIN_DURATION / 2, 3));
        let start_t = Math.max(phaseStart, t_center - half);
        let end_t = Math.min(phaseEnd, t_center + half);
        if (end_t - start_t < WINDOW_MIN_DURATION) {
            const mid = (start_t + end_t) / 2;
            start_t = Math.max(phaseStart, mid - WINDOW_MIN_DURATION / 2);
            end_t = Math.min(phaseEnd, mid + WINDOW_MIN_DURATION / 2);
        }
        return {
            t_center: (start_t + end_t) / 2,
            start_t,
            end_t
        };
    }

    function rangeKey(w) {
        return `${Math.floor(w.start_t)}-${Math.floor(w.end_t)}`;
    }

    function overlapsAny(w, seenRanges) {
        const key = rangeKey(w);
        for (const k of seenRanges) {
            const [a, b] = k.split('-').map(Number);
            if (w.end_t >= a && w.start_t <= b) return true;
        }
        return false;
    }

    function findVisibilityPeak(frames) {
        let best = null;
        let maxClarity = 0;
        for (const f of frames) {
            const c = typeof f.clarity_score === 'number' ? f.clarity_score : 0;
            if (c > maxClarity) {
                maxClarity = c;
                best = f;
            }
        }
        return best;
    }

    function findVisibilityDip(frames) {
        let worst = null;
        let minClarity = 1;
        for (const f of frames) {
            const c = typeof f.clarity_score === 'number' ? f.clarity_score : 1;
            if (c < minClarity && c < 0.6) {
                minClarity = c;
                worst = f;
            }
        }
        return worst;
    }

    function findCriticalStructureMoment(frames, phaseId) {
        if (phaseId === 'CalotTriangleDissection') {
            for (const f of frames) {
                const t = f.tissues || {};
                if ((t.cystic_duct?.visible || t.connective_tissue?.visible) && t.hepatic_vein?.visible) {
                    return { t: f.t, reason: 'Critical view of safety structures visible' };
                }
            }
        }
        for (const f of frames) {
            const t = f.tissues || {};
            if (t.connective_tissue?.visible || t.cystic_duct?.visible) {
                return { t: f.t, reason: 'Key anatomical structure identified' };
            }
        }
        return null;
    }

    function findInstrumentInteractionMoment(frames) {
        const mid = Math.floor(frames.length / 2);
        for (let i = mid; i < frames.length; i++) {
            const t = frames[i].tissues || {};
            if (t.l_hook_electrocautery?.visible || t.grasper?.visible) {
                return { t: frames[i].t };
            }
        }
        for (let i = mid - 1; i >= 0; i--) {
            const t = frames[i].tissues || {};
            if (t.l_hook_electrocautery?.visible || t.grasper?.visible) {
                return { t: frames[i].t };
            }
        }
        return frames[mid] ? { t: frames[mid].t } : null;
    }

    function findBleedingMoments(frames) {
        const results = [];
        for (const f of frames) {
            const blood = f.tissues?.blood;
            if (blood?.visible && blood.pixel_count > 500) {
                let reason = 'Bleeding detected';
                if (blood.pixel_count > 10000) reason = 'Significant bleeding event';
                else if (blood.pixel_count > 5000) reason = 'Moderate bleeding';
                results.push({ t: f.t, reason });
            }
        }
        return results.slice(0, 2);
    }

    function findSafetyConcernMoment(frames) {
        for (const f of frames) {
            const blood = f.tissues?.blood;
            if (blood?.visible && blood.pixel_count > 5000) {
                return { t: f.t, reason: 'Elevated bleeding - safety concern' };
            }
        }
        return null;
    }

    global.PhaseMomentSelector = {
        selectMoments,
        MOMENT_TYPES
    };
})(typeof window !== 'undefined' ? window : globalThis);
