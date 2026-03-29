/**
 * Phase Clip Config - Central configuration for VLM-first surgical assessment pipeline
 * Covers: clip duration, adaptive count, gap rules, coverage floor, role taxonomy, scoring weights
 * @module PhaseClipConfig
 */
(function (global) {
    'use strict';

    const MIN_CLIP_DURATION = 2.5;
    const MAX_CLIP_DURATION = 5.0;

    const PER_PHASE_DEFAULT_DURATION = {
        Preparation: 3.0,
        CalotTriangleDissection: 4.0,
        ClippingCutting: 3.5,
        GallbladderDissection: 4.0,
        GallbladderPackaging: 3.0,
        CleaningCoagulation: 3.5,
        GallbladderRetraction: 3.0
    };

    const ROLE_DURATION_ADJUSTMENT = {
        shorter: {
            best_exposure: 2.8,
            initial_state: 2.8,
            result_state: 2.8,
            final_cvs_state: 2.8,
            first_structure_exposure: 3.0,
            clear_cvs_exposure: 3.0
        },
        longer: {
            cvs_progression: 4.5,
            meaningful_progress: 4.5,
            unsafe_progression: 4.5,
            risk_moment: 4.0,
            bleeding_event: 4.5,
            persistent_ambiguity: 4.5,
            stalled_dissection: 4.5,
            stalled_or_ineffective: 4.5,
            pre_final_state: 4.0,
            plane_progression: 4.0,
            traction_coordination: 4.0
        }
    };

    const ADAPTIVE_CLIP_COUNT = {
        CalotTriangleDissection: {
            thresholds: [4 * 60, 8 * 60],
            counts: [7, 8, 9]
        },
        default: {
            thresholds: [120, 300],
            counts: [3, 4, 5]
        }
    };

    const MAX_TEMPORAL_GAP = {
        pct_of_phase: 0.25,
        absolute_sec: 150
    };

    const CTD_WEIGHTED_COVERAGE = {
        cvs: { min: 1, roles: ['final_cvs_state', 'pre_final_state', 'clear_cvs_exposure'] },
        safety: { min: 2, roles: ['risk_moment', 'unsafe_progression', 'bleeding_event', 'persistent_ambiguity'] },
        exposure: { min: 1, roles: ['first_structure_exposure', 'best_exposure'] },
        progression: { min: 1, roles: ['cvs_progression', 'meaningful_progress', 'stalled_dissection'] },
        optional: { min: 0, roles: ['persistent_ambiguity', 'bleeding_event'] }
    };
    const COVERAGE_FLOOR = {
        CalotTriangleDissection: {
            exposure: ['first_structure_exposure', 'best_exposure'],
            progression: ['cvs_progression', 'meaningful_progress', 'stalled_dissection'],
            safety: ['risk_moment', 'unsafe_progression', 'bleeding_event', 'persistent_ambiguity'],
            final_state: ['final_cvs_state', 'pre_final_state', 'clear_cvs_exposure']
        },
        Preparation: {
            initial_setup: ['first_exposure', 'visibility_setup'],
            visibility_stability: ['initial_state', 'best_exposure'],
            early_safety: ['danger_if_premature'],
            end_readiness: ['result_state']
        },
        ClippingCutting: {
            pre_clip: ['pre_clip_readiness', 'pre_clip_check'],
            execution: ['clip_application', 'cut_moment'],
            risk: ['unsafe_clipping', 'bleeding_after_cut'],
            result: ['result_state']
        },
        GallbladderDissection: {
            plane: ['plane_progression', 'correct_plane'],
            progression: ['meaningful_progress', 'traction_coordination'],
            risk: ['bleeding_onset', 'wrong_plane'],
            late_state: ['result_state']
        },
        GallbladderPackaging: {
            prep: ['packaging_prep', 'extraction_prep'],
            placement: ['packaging_moment', 'bag_deployment'],
            risk: ['contamination_risk', 'bile_leak'],
            result: ['result_state']
        },
        CleaningCoagulation: {
            cleaning: ['cleaning_field', 'irrigation'],
            hemostasis: ['hemostasis_moment', 'coagulation_action'],
            risk: ['residual_bleeding'],
            result: ['result_state']
        },
        GallbladderRetraction: {
            setup: ['initial_state', 'traction_setup'],
            effectiveness: ['effective_retraction', 'exposure_improvement'],
            risk: ['ineffective_pull', 'excessive_force'],
            result: ['result_state']
        }
    };

    const ROLE_TAXONOMY = {
        CalotTriangleDissection: [
            'first_structure_exposure', 'best_exposure', 'clear_cvs_exposure', 'cvs_progression', 'meaningful_progress',
            'risk_moment', 'unsafe_progression', 'bleeding_event', 'persistent_ambiguity',
            'stalled_dissection', 'pre_final_state', 'final_cvs_state'
        ],
        Preparation: ['first_exposure', 'visibility_setup', 'traction_initiation', 'danger_if_premature', 'initial_state', 'result_state'],
        ClippingCutting: ['pre_clip_readiness', 'clip_application', 'cut_moment', 'bleeding_after_cut', 'result_state'],
        GallbladderDissection: ['plane_progression', 'traction_coordination', 'bleeding_onset', 'stalled_dissection', 'result_state'],
        GallbladderPackaging: ['packaging_moment', 'extraction_prep', 'contamination_risk', 'result_state'],
        CleaningCoagulation: ['hemostasis_moment', 'residual_bleeding', 'cleaning_complete', 'result_state'],
        GallbladderRetraction: ['retraction_moment', 'exposure_improvement', 'ineffective_pull', 'result_state']
    };

    const PENALTY_ROLES = {
        visibility: [],
        safety: ['risk_moment', 'unsafe_progression', 'bleeding_event', 'persistent_ambiguity', 'unsafe_clipping', 'danger_if_premature'],
        efficiency: ['stalled_or_ineffective', 'stalled_dissection', 'ineffective_pull']
    };

    const ROLE_METRIC_WEIGHTS = {
        visibility: {
            first_structure_exposure: 1.5,
            best_exposure: 1.8,
            first_exposure: 1.6,
            visibility_setup: 1.5,
            initial_state: 1.2,
            traction_initiation: 1.2,
            cvs_progression: 1.2,
            max_ambiguity: 1.2,
            persistent_ambiguity: 1.2,
            plane_progression: 1.0,
            pre_clip_check: 1.2,
            pre_clip_readiness: 1.2,
            result_state: 1.0,
            final_cvs_state: 1.0,
            clear_cvs_exposure: 1.5,
            cvs_achieved: 1.2,
            meaningful_progress: 0.8,
            transition: 0.5,
            start_anchor: 1.2,
            end_anchor: 1.0,
            clip_application: 0.8,
            packaging_moment: 1.0,
            hemostasis_moment: 1.0,
            retraction_moment: 1.2,
            exposure_improvement: 1.2,
            traction_setup: 1.2
        },
        safety: {
            risk_moment: 2.0,
            unsafe_progression: 2.0,
            bleeding_event: 1.8,
            bleeding_after_cut: 1.8,
            danger_if_premature: 1.8,
            persistent_ambiguity: 1.5,
            max_ambiguity: 1.2,
            first_structure_exposure: 1.0,
            cvs_achieved: 1.3,
            final_cvs_state: 1.2,
            clear_cvs_exposure: 1.2,
            result_state: 1.2,
            clip_application: 1.3,
            cut_moment: 1.2,
            cvs_progression: 0.8,
            best_exposure: 0.6,
            meaningful_progress: 0.5,
            initial_state: 0.6,
            transition: 0.4,
            pre_clip_readiness: 1.2,
            contamination_risk: 1.5,
            residual_bleeding: 1.8,
            ineffective_pull: 1.2,
            pre_final_state: 1.0,
            late_progression: 0.8
        },
        efficiency: {
            meaningful_progress: 1.5,
            stalled_or_ineffective: 1.5,
            stalled_dissection: 1.5,
            plane_progression: 1.3,
            traction_coordination: 1.2,
            cvs_progression: 1.0,
            result_state: 1.2,
            final_cvs_state: 1.0,
            clear_cvs_exposure: 1.0,
            cvs_achieved: 1.0,
            first_structure_exposure: 0.6,
            best_exposure: 0.6,
            unsafe_progression: 1.2,
            risk_moment: 0.8,
            transition: 0.5,
            clip_application: 1.0,
            cut_moment: 1.0,
            packaging_moment: 1.0,
            hemostasis_moment: 1.2,
            cleaning_complete: 1.0,
            retraction_moment: 1.2,
            exposure_improvement: 1.2
        }
    };

    function getClipDuration(phaseId, role) {
        const base = PER_PHASE_DEFAULT_DURATION[phaseId] ?? 3.0;
        if (role && ROLE_DURATION_ADJUSTMENT.shorter[role]) {
            return Math.max(MIN_CLIP_DURATION, Math.min(MAX_CLIP_DURATION, ROLE_DURATION_ADJUSTMENT.shorter[role]));
        }
        if (role && ROLE_DURATION_ADJUSTMENT.longer[role]) {
            return Math.max(MIN_CLIP_DURATION, Math.min(MAX_CLIP_DURATION, ROLE_DURATION_ADJUSTMENT.longer[role]));
        }
        return Math.max(MIN_CLIP_DURATION, Math.min(MAX_CLIP_DURATION, base));
    }

    function getAdaptiveClipCount(phaseId, phaseDurationSec) {
        const cfg = phaseId === 'CalotTriangleDissection' ? ADAPTIVE_CLIP_COUNT.CalotTriangleDissection : ADAPTIVE_CLIP_COUNT.default;
        const [t1, t2] = cfg.thresholds;
        const [c1, c2, c3] = cfg.counts;
        if (phaseDurationSec < t1) return c1;
        if (phaseDurationSec < t2) return c2;
        return c3;
    }

    function getMaxGapSec(phaseDurationSec) {
        const byPct = phaseDurationSec * MAX_TEMPORAL_GAP.pct_of_phase;
        return Math.min(byPct, MAX_TEMPORAL_GAP.absolute_sec);
    }

    function getCoverageFloor(phaseId) {
        return COVERAGE_FLOOR[phaseId] || COVERAGE_FLOOR.Preparation;
    }

    function getRoleTaxonomy(phaseId) {
        return ROLE_TAXONOMY[phaseId] || ROLE_TAXONOMY.Preparation;
    }

    const HYBRID_PREFILTER = {
        poolAllocation: {
            temporal: { min: 0.30, max: 0.40 },
            signal: { min: 0.30, max: 0.35 },
            heuristic: { min: 0.25, max: 0.30 }
        },
        signalTopK: 3,
        dedupWindowSec: 2,
        segmentCount: 4,
        adaptiveCandidateCount: {
            CalotTriangleDissection: {
                thresholds: [4 * 60, 8 * 60],
                counts: [18, 23, 28]
            },
            default: {
                thresholds: [120, 300],
                counts: [12, 16, 20]
            }
        }
    };

    function getPrefilterCandidateCount(phaseId, phaseDurationSec) {
        const cfg = HYBRID_PREFILTER.adaptiveCandidateCount;
        const spec = phaseId === 'CalotTriangleDissection' ? cfg.CalotTriangleDissection : cfg.default;
        const [t1, t2] = spec.thresholds;
        const [c1, c2, c3] = spec.counts;
        if (phaseDurationSec < t1) return c1;
        if (phaseDurationSec < t2) return c2;
        return c3;
    }

    function getPoolSizes(targetCount) {
        const a = HYBRID_PREFILTER.poolAllocation;
        return {
            temporal: Math.max(2, Math.round(targetCount * (a.temporal.min + a.temporal.max) / 2)),
            signal: Math.max(2, Math.round(targetCount * (a.signal.min + a.signal.max) / 2)),
            heuristic: Math.max(2, Math.round(targetCount * (a.heuristic.min + a.heuristic.max) / 2))
        };
    }

    global.PhaseClipConfig = {
        MIN_CLIP_DURATION,
        MAX_CLIP_DURATION,
        PER_PHASE_DEFAULT_DURATION,
        ROLE_DURATION_ADJUSTMENT,
        ADAPTIVE_CLIP_COUNT,
        MAX_TEMPORAL_GAP,
        COVERAGE_FLOOR,
        ROLE_TAXONOMY,
        PENALTY_ROLES,
        ROLE_METRIC_WEIGHTS,
        getClipDuration,
        getAdaptiveClipCount,
        getMaxGapSec,
        getCoverageFloor,
        getRoleTaxonomy,
        CTD_WEIGHTED_COVERAGE,
        HYBRID_PREFILTER,
        getPrefilterCandidateCount,
        getPoolSizes
    };
})(typeof window !== 'undefined' ? window : globalThis);
