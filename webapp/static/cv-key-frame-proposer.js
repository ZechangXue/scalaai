/**
 * CV Key Frame Proposer
 * High-recall proposal layer: uses CV/state signals to propose important frames.
 * CV is NOT the final judge; it proposes seeds for VLM downstream.
 * Hard requirement: every clearly detected risk frame MUST become a clip seed candidate.
 * @module CVKeyFrameProposer
 */
(function (global) {
    'use strict';

    const DEBUG = () => typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);

    const PROPOSAL_TYPES = {
        risk: 'risk',
        bleeding: 'bleeding',
        exposure: 'exposure',
        progression: 'progression',
        ambiguity: 'ambiguity',
        structure_onset: 'structure_onset',
        change_point: 'change_point',
        clear_cvs_exposure: 'clear_cvs_exposure'
    };

    const SIGNAL_SOURCES = {
        clarity: 'clarity',
        blood: 'blood',
        change_point: 'change_point',
        instrument_proximity: 'instrument_proximity',
        structure_visibility: 'structure_visibility',
        clarity_jump: 'clarity_jump',
        blood_spike: 'blood_spike',
        phase_transition: 'phase_transition',
        prolonged_ambiguity: 'prolonged_ambiguity'
    };

    const BLOOD_PEAK_THRESHOLD = 1000;
    const BLOOD_HIGH_THRESHOLD = 5000;
    const CLARITY_CLEAR_CVS_MIN = 0.75;
    const BLOOD_CLEAR_CVS_MAX = 500;
    const CLARITY_LOW_THRESHOLD = 0.45;
    const CLARITY_WORST_PCT = 0.05;
    const CLARITY_BEST_PCT = 0.05;
    const CHANGE_POINT_DELTA = 0.15;
    const AMBIGUITY_WINDOW_SEC = 10;
    const MIN_AMBIGUITY_FRAMES = 5;

    function getTissues(frame) {
        return frame?.tissues || {};
    }

    function getBloodPx(frame) {
        const t = getTissues(frame);
        return t.blood?.pixel_count ?? t.blood?.pixelCount ?? 0;
    }

    function getClarity(frame) {
        return typeof frame?.clarity_score === 'number' ? frame.clarity_score : 0.5;
    }

    function hasInstrumentProximityRisk(frame, phaseId) {
        const t = getTissues(frame);
        const lhook = t.l_hook_electrocautery ?? t.l_hook ?? t.electrocautery;
        const duct = t.cystic_duct ?? t.connective_tissue;
        const critVisible = !!(duct?.visible);
        const clarity = getClarity(frame);
        return !!(lhook?.visible && critVisible && clarity < 0.6);
    }

    function hasStructureOnset(frame, prevFrame) {
        const t = getTissues(frame);
        const pt = prevFrame ? getTissues(prevFrame) : {};
        const ductNow = t.cystic_duct?.visible ?? t.connective_tissue?.visible;
        const ductPrev = pt.cystic_duct?.visible ?? pt.connective_tissue?.visible;
        return ductNow && !ductPrev;
    }

    function hasClearStructureSeparation(frame) {
        const t = getTissues(frame);
        return !!(t.cystic_duct?.visible || t.connective_tissue?.visible);
    }

    /**
     * Generate CV key frame proposals from phase state frames.
     * @param {Array} stateFrames - Frames from state JSON for this phase (filtered by start_ts, end_ts)
     * @param {Object} options - { phase_id, start_ts, end_ts }
     * @returns {Array} [{ frame_ts, proposal_type, signal_source, score, rationale }]
     */
    function proposeKeyFrames(stateFrames, options) {
        const { phase_id: phaseId = 'Preparation', start_ts = 0, end_ts = 0 } = options || {};
        if (!stateFrames || stateFrames.length === 0) {
            return [];
        }

        const proposals = [];
        const seenTs = new Set();
        const add = (frame_ts, proposal_type, signal_source, score, rationale) => {
            const ts = Math.round(frame_ts * 10) / 10;
            if (seenTs.has(ts)) return;
            seenTs.add(ts);
            proposals.push({ frame_ts: ts, proposal_type, signal_source, score, rationale });
        };

        const sorted = [...stateFrames].sort((a, b) => (a.t ?? 0) - (b.t ?? 0));

        let peakBlood = { t: 0, px: 0 };
        let worstClarity = { t: 0, c: 1 };
        let bestClarity = { t: 0, c: 0 };
        const bloodValues = [];
        const clarityValues = [];

        for (let i = 0; i < sorted.length; i++) {
            const f = sorted[i];
            const t = f.t ?? 0;
            const bloodPx = getBloodPx(f);
            const clarity = getClarity(f);

            bloodValues.push(bloodPx);
            clarityValues.push(clarity);

            if (bloodPx > peakBlood.px) peakBlood = { t, px: bloodPx };
            if (clarity < worstClarity.c) worstClarity = { t, c: clarity };
            if (clarity > bestClarity.c) bestClarity = { t, c: clarity };
        }

        const bloodSorted = [...bloodValues].sort((a, b) => b - a);
        const claritySorted = [...clarityValues].sort((a, b) => a - b);
        const n = sorted.length;
        const bloodP95 = n > 0 ? bloodSorted[Math.min(Math.floor(n * 0.05), n - 1)] : 0;
        const clarityWorstP5 = n > 0 ? claritySorted[Math.min(Math.floor(n * CLARITY_WORST_PCT), n - 1)] : 0.5;
        const clarityBestP5 = n > 0 ? claritySorted[Math.max(n - 1 - Math.floor(n * CLARITY_BEST_PCT), 0)] : 0.8;

        for (let i = 0; i < sorted.length; i++) {
            const f = sorted[i];
            const t = f.t ?? 0;
            const bloodPx = getBloodPx(f);
            const clarity = getClarity(f);
            const prev = i > 0 ? sorted[i - 1] : null;
            const next = i < sorted.length - 1 ? sorted[i + 1] : null;

            if (bloodPx >= BLOOD_HIGH_THRESHOLD || (bloodPx >= BLOOD_PEAK_THRESHOLD && bloodPx >= bloodP95 * 0.8)) {
                add(t, PROPOSAL_TYPES.bleeding, SIGNAL_SOURCES.blood_spike, Math.min(1, bloodPx / 15000), `Blood intensity ${bloodPx} px`);
            }

            if (clarity <= CLARITY_LOW_THRESHOLD || clarity <= clarityWorstP5) {
                add(t, PROPOSAL_TYPES.ambiguity, SIGNAL_SOURCES.clarity, 1 - clarity, `Low clarity ${clarity.toFixed(2)}`);
            }

            if (clarity >= clarityBestP5 && clarity > 0.7) {
                add(t, PROPOSAL_TYPES.exposure, SIGNAL_SOURCES.clarity, clarity, `Best exposure clarity ${clarity.toFixed(2)}`);
            }

            if (phaseId === 'CalotTriangleDissection' && clarity >= CLARITY_CLEAR_CVS_MIN && bloodPx < BLOOD_CLEAR_CVS_MAX && hasClearStructureSeparation(f)) {
                add(t, PROPOSAL_TYPES.clear_cvs_exposure, SIGNAL_SOURCES.clarity, clarity, `Clear CVS exposure: clarity ${clarity.toFixed(2)}, blood low, structure visible`);
            }

            if (hasInstrumentProximityRisk(f, phaseId)) {
                add(t, PROPOSAL_TYPES.risk, SIGNAL_SOURCES.instrument_proximity, 0.95, 'L-hook near structures, poor visibility');
            }

            if (prev && hasStructureOnset(f, prev)) {
                add(t, PROPOSAL_TYPES.structure_onset, SIGNAL_SOURCES.structure_visibility, 0.9, 'Structure first visible');
            }

            const prevClarity = prev ? getClarity(prev) : clarity;
            const nextClarity = next ? getClarity(next) : clarity;
            if (Math.abs(clarity - prevClarity) > CHANGE_POINT_DELTA || Math.abs(clarity - nextClarity) > CHANGE_POINT_DELTA) {
                add(t, PROPOSAL_TYPES.change_point, SIGNAL_SOURCES.clarity_jump, 0.75, 'Clarity change point');
            }

            const prevBlood = prev ? getBloodPx(prev) : 0;
            const nextBlood = next ? getBloodPx(next) : 0;
            if (bloodPx - prevBlood > 500 || bloodPx - nextBlood > 500) {
                add(t, PROPOSAL_TYPES.bleeding, SIGNAL_SOURCES.blood_spike, 0.8, 'Blood spike');
            }
        }

        if (peakBlood.px > 0) add(peakBlood.t, PROPOSAL_TYPES.bleeding, SIGNAL_SOURCES.blood, 0.95, `Peak bleeding ${peakBlood.px} px`);
        if (worstClarity.c < 0.7) add(worstClarity.t, PROPOSAL_TYPES.ambiguity, SIGNAL_SOURCES.clarity, 0.9, `Worst clarity ${worstClarity.c.toFixed(2)}`);
        if (bestClarity.c > 0.6) add(bestClarity.t, PROPOSAL_TYPES.exposure, SIGNAL_SOURCES.clarity, 0.8, `Best clarity ${bestClarity.c.toFixed(2)}`);

        const prolongedAmbiguity = findProlongedAmbiguity(sorted);
        prolongedAmbiguity.forEach(({ t }) => add(t, PROPOSAL_TYPES.ambiguity, SIGNAL_SOURCES.prolonged_ambiguity, 0.85, 'Prolonged ambiguity region'));

        const deduped = deduplicateProposals(proposals);
        const riskFirst = deduped.sort((a, b) => {
            const riskA = [PROPOSAL_TYPES.risk, PROPOSAL_TYPES.bleeding].includes(a.proposal_type) ? 1 : 0;
            const riskB = [PROPOSAL_TYPES.risk, PROPOSAL_TYPES.bleeding].includes(b.proposal_type) ? 1 : 0;
            if (riskA !== riskB) return riskB - riskA;
            return b.score - a.score;
        });

        if (DEBUG()) {
            console.log('[CV Proposer] phase=', phaseId, '| proposals=', riskFirst.length, riskFirst.slice(0, 12).map(p => `${p.frame_ts}s:${p.proposal_type}`));
        }
        return riskFirst;
    }

    function findProlongedAmbiguity(frames) {
        const windowSec = AMBIGUITY_WINDOW_SEC;
        const minFrames = MIN_AMBIGUITY_FRAMES;
        const results = [];
        let start = 0;
        for (let i = 0; i < frames.length; i++) {
            const c = getClarity(frames[i]);
            if (c < 0.55) {
                if (i - start >= minFrames) {
                    const mid = Math.floor((start + i) / 2);
                    results.push({ t: frames[mid]?.t ?? 0 });
                }
                if (i === 0 || getClarity(frames[i - 1]) >= 0.55) start = i;
            } else {
                if (i > start && i - start >= minFrames) {
                    const mid = Math.floor((start + i - 1) / 2);
                    results.push({ t: frames[mid]?.t ?? 0 });
                }
                start = i + 1;
            }
        }
        return results;
    }

    function deduplicateProposals(proposals) {
        const byTs = new Map();
        const WINDOW = 2;
        for (const p of proposals) {
            const k = Math.floor(p.frame_ts / WINDOW) * WINDOW;
            const existing = byTs.get(k);
            if (!existing || p.score > existing.score || [PROPOSAL_TYPES.risk, PROPOSAL_TYPES.bleeding].includes(p.proposal_type)) {
                byTs.set(k, p);
            }
        }
        return Array.from(byTs.values());
    }

    /**
     * Get risk-related proposals only (hard requirement: must not be lost).
     */
    function getRiskProposals(proposals) {
        return (proposals || []).filter(p =>
            [PROPOSAL_TYPES.risk, PROPOSAL_TYPES.bleeding, PROPOSAL_TYPES.ambiguity].includes(p.proposal_type) && p.score >= 0.7
        );
    }

    global.CVKeyFrameProposer = {
        proposeKeyFrames,
        getRiskProposals,
        PROPOSAL_TYPES,
        SIGNAL_SOURCES
    };
})(typeof window !== 'undefined' ? window : globalThis);
