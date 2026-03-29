/**
 * Phase Temporal Aggregator
 *
 * Aggregates moment-level assessments into phase-level judgments.
 * Explicitly models temporal patterns (not just averaging):
 * - visibility_trend: improving | stable | deteriorating
 * - safety_pattern: isolated_risk | repeated_risk | persistent_unsafe_progression
 * - bleeding_pattern: transient | controlled | escalating
 * - progression_quality: steady_progress | stalled | repetitive_ineffective_maneuver
 */

(function (global) {
    'use strict';

    const VISIBILITY_TREND = {
        IMPROVING: 'improving',
        STABLE: 'stable',
        DETERIORATING: 'deteriorating'
    };

    const SAFETY_PATTERN = {
        ISOLATED_RISK: 'isolated_risk',
        REPEATED_RISK: 'repeated_risk',
        PERSISTENT_UNSAFE: 'persistent_unsafe_progression'
    };

    const BLEEDING_PATTERN = {
        TRANSIENT: 'transient',
        CONTROLLED: 'controlled',
        ESCALATING: 'escalating'
    };

    const PROGRESSION_QUALITY = {
        STEADY_PROGRESS: 'steady_progress',
        STALLED: 'stalled',
        REPETITIVE_INEFFECTIVE: 'repetitive_ineffective_maneuver'
    };

    /**
     * Aggregate moment analyses into phase-level assessment
     * @param {Array<{moment, analysis}>} momentResults - From PhaseVideoAnalyzer
     * @param {Object} cvScores - CV baseline { visibility, safety, efficiency, bleeding }
     * @param {Array} phaseFrames - Raw frames for trend computation
     * @returns {Object}
     */
    function aggregate(momentResults, cvScores, phaseFrames) {
        const analyses = momentResults.map(r => r.analysis);
        const moments = momentResults.map(r => r.moment);

        const visibility_trend = computeVisibilityTrend(moments, analyses, phaseFrames);
        const safety_pattern = computeSafetyPattern(moments, analyses);
        const bleeding_pattern = computeBleedingPattern(moments, analyses);
        const progression_quality = computeProgressionQuality(moments, analyses, phaseFrames);
        const { traction_quality, dissection_continuity, hesitation, bleeding_control } =
            aggregateClipTemporalMetrics(analyses);

        const semantic_scores = computeSemanticScores(analyses);
        const temporal_context = {
            visibility_trend,
            safety_pattern,
            bleeding_pattern,
            progression_quality,
            traction_quality,
            dissection_continuity,
            hesitation,
            bleeding_control
        };

        return {
            semantic_scores: {
                visibility: semantic_scores.visibility,
                safety: semantic_scores.safety,
                efficiency: semantic_scores.efficiency,
                bleeding: semantic_scores.bleeding
            },
            temporal_context,
            cv_scores: cvScores,
            moment_count: momentResults.length
        };
    }

    function computeVisibilityTrend(moments, analyses, phaseFrames) {
        if (analyses.length < 2) return VISIBILITY_TREND.STABLE;

        const sorted = moments
            .map((m, i) => ({ t: m.t_center, score: analyses[i].visibility_score }))
            .sort((a, b) => a.t - b.t);

        const firstHalf = sorted.slice(0, Math.ceil(sorted.length / 2));
        const secondHalf = sorted.slice(Math.ceil(sorted.length / 2));
        const avgFirst = firstHalf.reduce((s, x) => s + x.score, 0) / firstHalf.length;
        const avgSecond = secondHalf.reduce((s, x) => s + x.score, 0) / secondHalf.length;
        const diff = avgSecond - avgFirst;

        if (diff >= 0.5) return VISIBILITY_TREND.IMPROVING;
        if (diff <= -0.5) return VISIBILITY_TREND.DETERIORATING;
        return VISIBILITY_TREND.STABLE;
    }

    function computeSafetyPattern(moments, analyses) {
        const unsafeCount = analyses.filter(a => a.safety_concern || a.safety_score <= 2).length;
        const total = analyses.length;

        if (unsafeCount === 0) return SAFETY_PATTERN.ISOLATED_RISK;
        if (unsafeCount >= total * 0.5) return SAFETY_PATTERN.PERSISTENT_UNSAFE;
        return SAFETY_PATTERN.REPEATED_RISK;
    }

    function computeBleedingPattern(moments, analyses) {
        const hasComplication = analyses.some(a => a.bleeding_complication);
        const hasControlled = analyses.some(a => a.bleeding_hint === 'controlled_bleeding');
        const bleedingMoments = analyses.filter(a =>
            a.bleeding_hint === 'controlled_bleeding' || a.bleeding_hint === 'bleeding_complication'
        ).length;

        if (hasComplication) return BLEEDING_PATTERN.ESCALATING;
        if (bleedingMoments >= 2 && hasControlled) return BLEEDING_PATTERN.CONTROLLED;
        if (bleedingMoments === 1) return BLEEDING_PATTERN.TRANSIENT;
        return BLEEDING_PATTERN.TRANSIENT;
    }

    function computeProgressionQuality(moments, analyses, phaseFrames) {
        const visibilityTrend = computeVisibilityTrend(moments, analyses, phaseFrames);
        const safetyPattern = computeSafetyPattern(moments, analyses);
        const { traction_quality, dissection_continuity, hesitation } = aggregateClipTemporalMetrics(analyses);

        if (safetyPattern === SAFETY_PATTERN.PERSISTENT_UNSAFE) {
            return PROGRESSION_QUALITY.REPETITIVE_INEFFECTIVE;
        }
        if (visibilityTrend === VISIBILITY_TREND.DETERIORATING && safetyPattern !== SAFETY_PATTERN.ISOLATED_RISK) {
            return PROGRESSION_QUALITY.STALLED;
        }
        if (hesitation === 'high' || traction_quality <= 2 || dissection_continuity <= 2) {
            return PROGRESSION_QUALITY.STALLED;
        }
        return PROGRESSION_QUALITY.STEADY_PROGRESS;
    }

    function aggregateClipTemporalMetrics(analyses) {
        const withTraction = analyses.filter(a => typeof a.traction_quality === 'number');
        const withContinuity = analyses.filter(a => typeof a.dissection_continuity === 'number');
        const traction_quality = withTraction.length > 0
            ? Math.round(withTraction.reduce((s, a) => s + a.traction_quality, 0) / withTraction.length)
            : 3;
        const dissection_continuity = withContinuity.length > 0
            ? Math.round(withContinuity.reduce((s, a) => s + a.dissection_continuity, 0) / withContinuity.length)
            : 3;
        const hesitationCounts = { low: 0, moderate: 0, high: 0 };
        for (const a of analyses) {
            if (a.hesitation) hesitationCounts[a.hesitation] = (hesitationCounts[a.hesitation] || 0) + 1;
        }
        const hesitation = hesitationCounts.high >= analyses.length / 2 ? 'high'
            : hesitationCounts.moderate >= analyses.length / 2 ? 'moderate' : 'low';
        const bleedingControls = analyses.map(a => a.bleeding_control).filter(Boolean);
        const escalatingCount = bleedingControls.filter(b => b === 'escalating').length;
        const bleeding_control = escalatingCount > 0 ? 'escalating'
            : bleedingControls.some(b => b === 'controlled') ? 'controlled' : 'transient';
        return { traction_quality, dissection_continuity, hesitation, bleeding_control };
    }

    function computeSemanticScores(analyses) {
        if (analyses.length === 0) {
            return { visibility: 3, safety: 4, efficiency: 3, bleeding: 'no_bleeding' };
        }

        const visSum = analyses.reduce((s, a) => s + a.visibility_score, 0);
        const safetySum = analyses.reduce((s, a) => s + a.safety_score, 0);
        const effSum = analyses.reduce((s, a) => s + (a.efficiency_hint || 3), 0);

        let bleeding = 'no_bleeding';
        if (analyses.some(a => a.bleeding_complication)) bleeding = 'bleeding_complication';
        else if (analyses.some(a => a.bleeding_hint === 'controlled_bleeding')) bleeding = 'controlled_bleeding';

        return {
            visibility: Math.round(visSum / analyses.length),
            safety: Math.round(safetySum / analyses.length),
            efficiency: Math.round(effSum / analyses.length),
            bleeding
        };
    }

    global.PhaseTemporalAggregator = {
        aggregate,
        VISIBILITY_TREND,
        SAFETY_PATTERN,
        BLEEDING_PATTERN,
        PROGRESSION_QUALITY
    };
})(typeof window !== 'undefined' ? window : globalThis);
