/**
 * PhaseMomentSelectorV4 - Phase-Specific Surgical Moment Selector
 *
 * Cholec-aware, domain-specific selector for Laparoscopic Cholecystectomy.
 * Each phase has its own surgical goals, risk definitions, and evaluation criteria.
 *
 * Integrates:
 * 1. Surgical semantics (structure visibility, CVS progression, dangerous proximity)
 * 2. CV signals (clarity, tissues, blood)
 * 3. Temporal dynamics (progression, stagnation, regression)
 * 4. Exploration (early/mid/late phase windows)
 * 5. Uncertainty (inconsistent visibility, ambiguous anatomy)
 *
 * @module PhaseMomentSelectorV4
 */

(function (global) {
    'use strict';

    const WINDOW_MIN = 2;
    const WINDOW_MAX = 15;
    const MAX_MOMENTS = 10;

    // Adaptive window sizes by moment type (half-duration in seconds)
    const WINDOW_BIAS = {
        danger: 5,
        safety: 5,
        progression: 6,
        exposure: 3,
        bleeding: 4,
        default: 3
    };

    // ==================== SURGICAL FEATURE DERIVATION ====================

    /**
     * Derive surgical features from a single frame (CholecSeg tissue structure)
     */
    function deriveSurgicalFeatures(frame) {
        const t = frame.tissues || {};
        const clarity = typeof frame.clarity_score === 'number' ? frame.clarity_score : 0.5;

        const gallbladder_visible = !!t.gallbladder?.visible;
        const cystic_duct_visible = !!t.cystic_duct?.visible;
        const connective_tissue_visible = !!t.connective_tissue?.visible;
        const hepatic_vein_visible = !!t.hepatic_vein?.visible;
        const has_lhook = !!t.l_hook_electrocautery?.visible;
        const has_grasper = !!t.grasper?.visible;

        const exposure_level = [gallbladder_visible, cystic_duct_visible, connective_tissue_visible, hepatic_vein_visible]
            .filter(Boolean).length;

        const critical_structure_exposed = cystic_duct_visible || connective_tissue_visible;

        const dangerous_proximity = has_lhook && critical_structure_exposed && clarity < 0.6;

        const traction_state = has_grasper && gallbladder_visible;

        const blood_pixels = t.blood?.pixel_count || 0;
        const has_bleeding = t.blood?.visible && blood_pixels > 500;

        return {
            gallbladder_visible,
            cystic_duct_visible,
            connective_tissue_visible,
            hepatic_vein_visible,
            has_lhook,
            has_grasper,
            exposure_level,
            critical_structure_exposed,
            dangerous_proximity,
            traction_state,
            has_bleeding,
            blood_pixels,
            clarity
        };
    }

    /**
     * Compute temporal sequence of surgical features for all frames
     */
    function computeFeaturesSequence(frames) {
        return frames.map((f, i) => ({
            ...deriveSurgicalFeatures(f),
            t: f.t,
            frame_idx: i
        }));
    }

    /**
     * Detect CVS (Critical View of Safety) progression: exposure increasing, clarity stable
     */
    function detectCVSProgression(featuresSeq) {
        if (featuresSeq.length < 5) return null;
        const window = 5;
        let best = null;
        let maxScore = 0;
        for (let i = 0; i <= featuresSeq.length - window; i++) {
            const slice = featuresSeq.slice(i, i + window);
            const first = slice[0];
            const last = slice[slice.length - 1];
            const exposureIncreasing = last.exposure_level > first.exposure_level;
            const clarityStable = last.clarity >= first.clarity - 0.1;
            const gbStable = last.gallbladder_visible && first.gallbladder_visible;
            if (exposureIncreasing && clarityStable && gbStable) {
                const score = last.exposure_level - first.exposure_level + (clarityStable ? 0.5 : 0);
                if (score > maxScore) {
                    maxScore = score;
                    best = slice[Math.floor(window / 2)];
                }
            }
        }
        return best;
    }

    /**
     * Detect stagnation: exposure flat, instrument present
     */
    function detectStagnation(featuresSeq, minSeconds = 8) {
        const minFrames = Math.ceil(minSeconds * 10); // ~10 fps
        if (featuresSeq.length < minFrames) return null;
        for (let i = 0; i <= featuresSeq.length - minFrames; i++) {
            const slice = featuresSeq.slice(i, i + minFrames);
            const exposures = slice.map(s => s.exposure_level);
            const allSame = exposures.every(e => e === exposures[0]);
            const hasInstrument = slice.some(s => s.has_lhook || s.has_grasper);
            if (allSame && hasInstrument) {
                return slice[Math.floor(slice.length / 2)];
            }
        }
        return null;
    }

    /**
     * Detect regression: clarity dropping, exposure disappearing, bleeding increasing
     */
    function detectRegression(featuresSeq) {
        if (featuresSeq.length < 5) return null;
        const window = 5;
        for (let i = 0; i <= featuresSeq.length - window; i++) {
            const slice = featuresSeq.slice(i, i + window);
            const first = slice[0];
            const last = slice[slice.length - 1];
            const clarityDropping = last.clarity < first.clarity - 0.15;
            const exposureDisappearing = last.exposure_level < first.exposure_level;
            const bleedingIncreasing = last.blood_pixels > first.blood_pixels + 1000;
            if (clarityDropping || exposureDisappearing || bleedingIncreasing) {
                return slice[Math.floor(window / 2)];
            }
        }
        return null;
    }

    /**
     * Detect uncertainty: inconsistent structure visibility, rapid flicker
     */
    function detectUncertainty(featuresSeq) {
        if (featuresSeq.length < 6) return null;
        const mid = Math.floor(featuresSeq.length / 2);
        const left = featuresSeq.slice(0, mid);
        const right = featuresSeq.slice(mid);
        const leftExposure = left.filter(s => s.critical_structure_exposed).length;
        const rightExposure = right.filter(s => s.critical_structure_exposed).length;
        const inconsistent = Math.abs(leftExposure - rightExposure) >= left.length / 2;
        if (inconsistent) {
            return featuresSeq[mid];
        }
        const lowClarityLowStruct = featuresSeq.find(s => s.clarity < 0.5 && s.exposure_level < 2 && (s.has_lhook || s.has_grasper));
        return lowClarityLowStruct || null;
    }

    // ==================== COMMON WINDOW UTILITIES ====================

    function makeWindow(t_center, phaseStart, phaseEnd, type = 'default') {
        const half = WINDOW_BIAS[type] || WINDOW_BIAS.default;
        let start_t = Math.max(phaseStart, t_center - half);
        let end_t = Math.min(phaseEnd, t_center + half);
        if (end_t - start_t < WINDOW_MIN) {
            const mid = (start_t + end_t) / 2;
            start_t = Math.max(phaseStart, mid - WINDOW_MIN / 2);
            end_t = Math.min(phaseEnd, mid + WINDOW_MIN / 2);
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
        for (const k of seenRanges) {
            const [a, b] = k.split('-').map(Number);
            if (w.end_t >= a && w.start_t <= b) return true;
        }
        return false;
    }

    function addMoment(moments, seenRanges, w, type, reason, score, source) {
        if (!overlapsAny(w, seenRanges)) {
            moments.push({
                t_center: w.t_center,
                start_t: w.start_t,
                end_t: w.end_t,
                type,
                reason,
                score: score ?? 0.8,
                source: source || 'cv'
            });
            seenRanges.add(rangeKey(w));
            return true;
        }
        return false;
    }

    // ==================== PHASE-SPECIFIC SELECTORS ====================

    function selectPreparation(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const firstTraction = featuresSeq.find(s => s.traction_state);
        if (firstTraction) {
            const w = makeWindow(firstTraction.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'exposure',
                'First traction moment - gallbladder exposure initiated', 0.9, 'cv');
        }

        const clarityDip = featuresSeq.reduce((worst, s) =>
            (s.clarity < (worst?.clarity ?? 1) && s.clarity < 0.6) ? s : worst, null);
        if (clarityDip) {
            const w = makeWindow(clarityDip.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'visibility_dip',
                'Clarity drop during preparation - possible smoke or fluid interference', 0.7, 'cv');
        }

        const earlyLhook = featuresSeq.find(s => s.has_lhook && s.t < start_ts + (end_ts - start_ts) * 0.2);
        if (earlyLhook && !featuresSeq.find(s => s.critical_structure_exposed)) {
            const w = makeWindow(earlyLhook.t, start_ts, end_ts, 'danger');
            addMoment(moments, seenRanges, w, 'danger',
                'L-hook used before structures exposed - possible premature energy use', 0.85, 'cv');
        }

        const visPeak = featuresSeq.reduce((best, s) =>
            (s.clarity > (best?.clarity ?? 0)) ? s : best, null);
        if (visPeak) {
            const w = makeWindow(visPeak.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'exposure',
                'Peak anatomical visibility for structure assessment', 0.8, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Preparation');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectCalotTriangleDissection(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const firstStructure = featuresSeq.find(s => s.cystic_duct_visible || s.connective_tissue_visible);
        if (firstStructure) {
            const w = makeWindow(firstStructure.t, start_ts, end_ts, 'exposure');
            const struct = firstStructure.cystic_duct_visible ? 'cystic duct' : 'connective tissue';
            addMoment(moments, seenRanges, w, 'exposure',
                `First appearance of ${struct} - critical structure exposure`, 0.95, 'cv');
        }

        const cvsProg = detectCVSProgression(featuresSeq);
        if (cvsProg) {
            const w = makeWindow(cvsProg.t, start_ts, end_ts, 'progression');
            addMoment(moments, seenRanges, w, 'progression',
                'CVS progression - steady increase in exposure level with stable clarity', 0.9, 'cv');
        }

        const stagnation = detectStagnation(featuresSeq);
        if (stagnation) {
            const w = makeWindow(stagnation.t, start_ts, end_ts, 'progression');
            addMoment(moments, seenRanges, w, 'stagnation',
                'Dissection stagnation - no exposure progression despite instrument activity', 0.85, 'cv');
        }

        const dangerous = featuresSeq.find(s => s.dangerous_proximity);
        if (dangerous) {
            const w = makeWindow(dangerous.t, start_ts, end_ts, 'danger');
            addMoment(moments, seenRanges, w, 'danger',
                'L-hook used near exposed structures under low visibility - dangerous proximity', 0.95, 'cv');
        }

        const bleedingMoments = featuresSeq.filter(s => s.has_bleeding);
        if (bleedingMoments.length > 0) {
            const peak = bleedingMoments.reduce((p, s) => s.blood_pixels > (p?.blood_pixels ?? 0) ? s : p, null);
            if (peak) {
                const w = makeWindow(peak.t, start_ts, end_ts, 'bleeding');
                const reason = peak.blood_pixels > 10000 ? 'Significant bleeding event during Calot dissection' :
                    peak.blood_pixels > 5000 ? 'Moderate bleeding during dissection' : 'Bleeding detected';
                addMoment(moments, seenRanges, w, 'bleeding', reason, 0.9, 'cv');
            }
        }

        const critView = featuresSeq.find(s =>
            (s.cystic_duct_visible || s.connective_tissue_visible) && s.hepatic_vein_visible);
        if (critView) {
            const w = makeWindow(critView.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'exposure',
                'Critical view of safety structures visible - cystic duct and hepatic vein', 0.95, 'cv');
        }

        const instrMoment = featuresSeq.find(s => s.has_lhook && s.critical_structure_exposed);
        if (instrMoment) {
            const w = makeWindow(instrMoment.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'L-hook dissection near critical structures', 0.8, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Calot dissection');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectClippingCutting(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const preClip = featuresSeq.find(s => s.critical_structure_exposed && s.clarity > 0.8);
        if (preClip) {
            const w = makeWindow(preClip.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'exposure',
                'Pre-clip visibility check - critical structures clearly exposed', 0.9, 'cv');
        }

        const clipping = featuresSeq.find(s => s.has_lhook || s.has_grasper);
        if (clipping) {
            const w = makeWindow(clipping.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'Clipping or cutting moment - instrument interaction', 0.85, 'cv');
        }

        const bleedingMoments = featuresSeq.filter(s => s.has_bleeding);
        if (bleedingMoments.length > 0) {
            const peak = bleedingMoments.reduce((p, s) => s.blood_pixels > (p?.blood_pixels ?? 0) ? s : p, null);
            if (peak) {
                const w = makeWindow(peak.t, start_ts, end_ts, 'bleeding');
                addMoment(moments, seenRanges, w, 'bleeding',
                    'Bleeding after clip/cut - possible vessel injury', 0.9, 'cv');
            }
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Clipping');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectGallbladderDissection(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const planeProg = detectCVSProgression(featuresSeq);
        if (planeProg) {
            const w = makeWindow(planeProg.t, start_ts, end_ts, 'progression');
            addMoment(moments, seenRanges, w, 'progression',
                'Correct dissection plane progression - gallbladder separation', 0.9, 'cv');
        }

        const tractionDissect = featuresSeq.find(s => s.traction_state && s.has_lhook);
        if (tractionDissect) {
            const w = makeWindow(tractionDissect.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'Traction and dissection coordination - grasper and L-hook', 0.85, 'cv');
        }

        const bleedingMoments = featuresSeq.filter(s => s.has_bleeding);
        if (bleedingMoments.length > 0) {
            const onset = bleedingMoments[0];
            const w = makeWindow(onset.t, start_ts, end_ts, 'bleeding');
            addMoment(moments, seenRanges, w, 'bleeding',
                'Bleeding onset during gallbladder dissection', 0.9, 'cv');
        }

        const stagnation = detectStagnation(featuresSeq);
        if (stagnation) {
            const w = makeWindow(stagnation.t, start_ts, end_ts, 'progression');
            addMoment(moments, seenRanges, w, 'stagnation',
                'Dissection stagnation - possible wrong plane or adhesion', 0.8, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Gallbladder dissection');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectGallbladderPackaging(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const extraction = featuresSeq.find(s => s.gallbladder_visible && (s.has_grasper || s.has_lhook));
        if (extraction) {
            const w = makeWindow(extraction.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'Key extraction moment - gallbladder packaging', 0.85, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Packaging');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectCleaningCoagulation(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const bleedingMoments = featuresSeq.filter(s => s.has_bleeding);
        if (bleedingMoments.length > 0) {
            const peak = bleedingMoments.reduce((p, s) => s.blood_pixels > (p?.blood_pixels ?? 0) ? s : p, null);
            const w = makeWindow(peak.t, start_ts, end_ts, 'bleeding');
            addMoment(moments, seenRanges, w, 'bleeding',
                'Bleeding peak requiring coagulation', 0.95, 'cv');
        }

        const coagResponse = featuresSeq.find(s => s.has_lhook && s.has_bleeding);
        if (coagResponse) {
            const w = makeWindow(coagResponse.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'Coagulation response - L-hook hemostasis', 0.9, 'cv');
        }

        const persistent = bleedingMoments.length >= 3;
        if (persistent && bleedingMoments.length > 0) {
            const mid = bleedingMoments[Math.floor(bleedingMoments.length / 2)];
            const w = makeWindow(mid.t, start_ts, end_ts, 'bleeding');
            addMoment(moments, seenRanges, w, 'bleeding',
                'Persistent bleeding - multiple coagulation attempts', 0.9, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Cleaning');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    function selectGallbladderRetraction(frames, start_ts, end_ts, featuresSeq) {
        const moments = [];
        const seenRanges = new Set();

        const tractionDir = featuresSeq.find(s => s.traction_state);
        if (tractionDir) {
            const w = makeWindow(tractionDir.t, start_ts, end_ts, 'instrument_interaction');
            addMoment(moments, seenRanges, w, 'instrument_interaction',
                'Traction direction moment - gallbladder retraction', 0.85, 'cv');
        }

        const exposureImprove = featuresSeq.find(s => s.exposure_level >= 3 && s.clarity > 0.7);
        if (exposureImprove) {
            const w = makeWindow(exposureImprove.t, start_ts, end_ts, 'exposure');
            addMoment(moments, seenRanges, w, 'exposure',
                'Exposure improvement during retraction', 0.8, 'cv');
        }

        addExplorationMoments(moments, seenRanges, start_ts, end_ts, 'Retraction');
        addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts);

        return moments;
    }

    // ==================== EXPLORATION & UNCERTAINTY ====================

    function addExplorationMoments(moments, seenRanges, start_ts, end_ts, phaseLabel) {
        const duration = end_ts - start_ts;
        const early = start_ts + duration * 0.15;
        const mid = start_ts + duration * 0.5;
        const late = start_ts + duration * 0.85;

        const wEarly = makeWindow(early, start_ts, end_ts, 'default');
        const wMid = makeWindow(mid, start_ts, end_ts, 'default');
        const wLate = makeWindow(late, start_ts, end_ts, 'default');

        addMoment(moments, seenRanges, wEarly, 'exploration', `Early ${phaseLabel} context`, 0.6, 'exploration');
        addMoment(moments, seenRanges, wMid, 'exploration', `Mid ${phaseLabel} progression`, 0.6, 'exploration');
        addMoment(moments, seenRanges, wLate, 'exploration', `Late ${phaseLabel} status`, 0.6, 'exploration');
    }

    function addUncertaintyMoment(moments, seenRanges, featuresSeq, start_ts, end_ts) {
        const unc = detectUncertainty(featuresSeq);
        if (unc) {
            const w = makeWindow(unc.t, start_ts, end_ts, 'default');
            addMoment(moments, seenRanges, w, 'uncertainty',
                'Unclear plane or ambiguous anatomy - inconsistent structure visibility', 0.7, 'uncertainty');
        }
    }

    // ==================== MAIN API ====================

    const PHASE_SELECTORS = {
        preparation: selectPreparation,
        Preparation: selectPreparation,
        CalotTriangleDissection: selectCalotTriangleDissection,
        ClippingCutting: selectClippingCutting,
        GallbladderDissection: selectGallbladderDissection,
        GallbladderPackaging: selectGallbladderPackaging,
        CleaningCoagulation: selectCleaningCoagulation,
        GallbladderRetraction: selectGallbladderRetraction
    };

    /**
     * Phase-specific moment selection
     * @param {Array} segmentFrames - Frames from state JSON for this phase
     * @param {Object} phaseInfo - { phase_id, start_ts, end_ts, phase_name }
     * @returns {Array<{t_center, start_t, end_t, type, reason, score, source}>}
     */
    function selectMomentsV4(segmentFrames, phaseInfo) {
        if (!segmentFrames || segmentFrames.length === 0) {
            return [];
        }

        const phaseId = phaseInfo?.phase_id || phaseInfo?.phase || 'preparation';
        const start_ts = phaseInfo?.start_ts ?? phaseInfo?.start_time ?? 0;
        const end_ts = phaseInfo?.end_ts ?? phaseInfo?.end_time ?? phaseInfo?.duration ?? 60;

        const selector = PHASE_SELECTORS[phaseId] || selectPreparation;
        const featuresSeq = computeFeaturesSequence(segmentFrames);

        const moments = selector(segmentFrames, start_ts, end_ts, featuresSeq);

        return moments.slice(0, MAX_MOMENTS);
    }

    const MOMENT_TYPES = {
        exposure: 'exposure',
        danger: 'danger',
        progression: 'progression',
        stagnation: 'stagnation',
        bleeding: 'bleeding',
        instrument_interaction: 'instrument_interaction',
        visibility_dip: 'visibility_dip',
        exploration: 'exploration',
        uncertainty: 'uncertainty'
    };

    global.PhaseMomentSelectorV4 = {
        selectMomentsV4,
        selectMoments: selectMomentsV4,
        MOMENT_TYPES,
        deriveSurgicalFeatures,
        computeFeaturesSequence
    };

    /*
     * Example outputs for CalotTriangleDissection (phase 29.7s - 59.9s):
     * [
     *   { t_center: 36, start_t: 33, end_t: 39, type: 'exposure', reason: 'First appearance of cystic duct - critical structure exposure', score: 0.95, source: 'cv' },
     *   { t_center: 42, start_t: 36, end_t: 48, type: 'progression', reason: 'CVS progression - steady increase in exposure level with stable clarity', score: 0.9, source: 'cv' },
     *   { t_center: 38, start_t: 33, end_t: 43, type: 'danger', reason: 'L-hook used near exposed structures under low visibility - dangerous proximity', score: 0.95, source: 'cv' },
     *   { t_center: 44.8, start_t: 29.7, end_t: 59.9, type: 'exploration', reason: 'Mid Calot dissection progression', score: 0.6, source: 'exploration' }
     * ]
     *
     * Example outputs for Preparation (phase 0 - 29s):
     * [
     *   { t_center: 5, start_t: 2, end_t: 8, type: 'exposure', reason: 'First traction moment - gallbladder exposure initiated', score: 0.9, source: 'cv' },
     *   { t_center: 14.5, start_t: 4.35, end_t: 24.65, type: 'exploration', reason: 'Mid Preparation progression', score: 0.6, source: 'exploration' }
     * ]
     */

})(typeof window !== 'undefined' ? window : globalThis);
