/**
 * Phase Score Fusion Engine
 *
 * Fuses CV scores with semantic scores using weighted averaging.
 * Applies hard override rules (not only weighted fusion):
 * - Repeated/critical unsafe moments → cap safety at <= 2
 * - bleeding_complication → override bleeding result
 * - Serious safety/bleeding findings → cap overall grade
 *
 * Initial weights:
 * - visibility: 0.4 CV + 0.6 semantic
 * - safety: 0.3 CV + 0.7 semantic
 * - efficiency: 0.6 CV + 0.4 semantic
 * - bleeding: rule-priority
 */

(function (global) {
    'use strict';

    const WEIGHTS = {
        visibility: { cv: 0.4, semantic: 0.6 },
        safety: { cv: 0.3, semantic: 0.7 },
        efficiency: { cv: 0.6, semantic: 0.4 },
        bleeding: 'rule_priority'
    };

    /**
     * Fuse CV and semantic scores with hard overrides
     * @param {Object} aggregated - From PhaseTemporalAggregator
     * @param {Array<{analysis}>} momentResults - For override detection
     * @returns {Object} Final scores + overrides applied
     */
    function fuse(aggregated, momentResults) {
        const { semantic_scores, temporal_context, cv_scores } = aggregated;
        const cv = cv_scores || {};
        const sem = semantic_scores || {};

        let visibility = weightedFuse(
            cv.visibility ?? 3,
            sem.visibility ?? 3,
            WEIGHTS.visibility
        );
        let safety = weightedFuse(
            cv.safety ?? 4,
            sem.safety ?? 4,
            WEIGHTS.safety
        );
        let efficiency = weightedFuse(
            cv.efficiency ?? 3,
            sem.efficiency ?? 3,
            WEIGHTS.efficiency
        );
        let bleeding = sem.bleeding || cv.bleeding || 'no_bleeding';

        const overrides = [];

        // --- Hard override: repeated/critical unsafe → safety cap <= 2 ---
        const unsafeCount = momentResults?.filter(r =>
            r.analysis?.safety_concern || r.analysis?.safety_score <= 2
        ).length || 0;
        if (temporal_context?.safety_pattern === 'persistent_unsafe_progression' ||
            temporal_context?.safety_pattern === 'repeated_risk' ||
            unsafeCount >= 2) {
            safety = Math.min(safety, 2);
            overrides.push('repeated_unsafe_cap');
        }

        // --- Hard override: bleeding_complication → override bleeding ---
        const hasBleedingComplication = momentResults?.some(r => r.analysis?.bleeding_complication);
        if (hasBleedingComplication) {
            bleeding = 'bleeding_complication';
            overrides.push('bleeding_complication_override');
        }

        // --- Overall grade cap from serious safety/bleeding ---
        let overall_score = (visibility + safety + efficiency) / 3;
        if (bleeding === 'bleeding_complication') {
            overall_score = Math.min(overall_score, 2.5);
            overrides.push('bleeding_cap_overall');
        }
        if (safety <= 2) {
            overall_score = Math.min(overall_score, 3);
            overrides.push('safety_cap_overall');
        }

        const overall_grade = scoreToGrade(overall_score);

        return {
            visibility: Math.round(visibility),
            safety: Math.round(safety),
            efficiency: Math.round(efficiency),
            bleeding,
            overall_score: Math.round(overall_score * 10) / 10,
            overall_grade,
            overrides_applied: overrides,
            temporal_context
        };
    }

    function weightedFuse(cvVal, semVal, w) {
        if (typeof w === 'string') return semVal;
        return w.cv * cvVal + w.semantic * semVal;
    }

    function scoreToGrade(score) {
        if (score >= 4.5) return 'A';
        if (score >= 4) return 'B';
        if (score >= 3) return 'C';
        if (score >= 2) return 'D';
        return 'F';
    }

    global.PhaseScoreFusionEngine = {
        fuse,
        WEIGHTS
    };
})(typeof window !== 'undefined' ? window : globalThis);
