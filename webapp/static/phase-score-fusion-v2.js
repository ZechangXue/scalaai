/**
 * PhaseScoreFusionV2 - Semantic-Primary Scoring Fusion
 *
 * Makes semantic understanding the PRIMARY signal; CV scores are SECONDARY support.
 * Action-level semantics (traction, dissection plane, instrument safety, progression)
 * drive visibility, safety, and efficiency scores.
 *
 * @module PhaseScoreFusionV2
 */

(function (global) {
    'use strict';

    // ==================== SEMANTIC → NUMERIC MAPPING ====================

    const DISSECTION_PLANE_SCORE = { correct: 5, unclear: 3, incorrect: 1 };
    const INSTRUMENT_SAFETY_SCORE = { safe: 5, risky: 3, dangerous: 1 };
    const PROGRESSION_SCORE = { good: 5, slow: 3, stagnant: 2, regressing: 1 };

    function mapDissectionPlane(plane) {
        return DISSECTION_PLANE_SCORE[plane] ?? 3;
    }

    function mapInstrumentSafety(safety) {
        return INSTRUMENT_SAFETY_SCORE[safety] ?? 4;
    }

    function mapProgressionQuality(prog) {
        return PROGRESSION_SCORE[prog] ?? 3;
    }

    // ==================== SEMANTIC AGGREGATION ====================

    /**
     * Aggregate semantic analysis from moment results.
     * Extracts assessments from PhaseVideoAnalyzerV2, or derives from V1 analysis.
     */
    function aggregateSemanticFromMoments(momentResults) {
        if (!momentResults || momentResults.length === 0) {
            return {
                traction_quality: 3,
                dissection_plane: 'unclear',
                instrument_safety: 'safe',
                progression_quality: 'slow'
            };
        }

        const analyses = momentResults.map(r => r.analysis);

        const tractionSum = analyses
            .filter(a => typeof a.traction_quality === 'number')
            .reduce((s, a) => s + a.traction_quality, 0);
        const tractionCount = analyses.filter(a => typeof a.traction_quality === 'number').length;
        const traction_quality = tractionCount > 0
            ? Math.round(tractionSum / tractionCount)
            : 3;

        const dissectionPlanes = analyses
            .map(a => a.assessments?.dissection_plane)
            .filter(Boolean);
        const dissection_plane = worstDissectionPlane(dissectionPlanes);

        const instrumentSafeties = analyses
            .map(a => a.assessments?.instrument_safety)
            .filter(Boolean);
        const instrument_safety = worstInstrumentSafety(instrumentSafeties);

        const progressions = analyses
            .map(a => a.assessments?.progression_quality)
            .filter(Boolean);
        const progression_quality = worstProgressionQuality(progressions);

        if (dissectionPlanes.length > 0 || instrumentSafeties.length > 0 || progressions.length > 0) {
            return {
                traction_quality,
                dissection_plane: dissection_plane ?? 'unclear',
                instrument_safety: instrument_safety ?? 'safe',
                progression_quality: progression_quality ?? 'slow'
            };
        }

        return deriveSemanticFromV1(analyses);
    }

    function worstDissectionPlane(planes) {
        if (planes.length === 0) return null;
        if (planes.some(p => p === 'incorrect')) return 'incorrect';
        if (planes.some(p => p === 'unclear')) return 'unclear';
        return 'correct';
    }

    function worstInstrumentSafety(safeties) {
        if (safeties.length === 0) return null;
        if (safeties.some(s => s === 'dangerous')) return 'dangerous';
        if (safeties.some(s => s === 'risky')) return 'risky';
        return 'safe';
    }

    function worstProgressionQuality(progs) {
        if (progs.length === 0) return null;
        if (progs.some(p => p === 'regressing')) return 'regressing';
        if (progs.some(p => p === 'stagnant')) return 'stagnant';
        if (progs.some(p => p === 'slow')) return 'slow';
        return 'good';
    }

    function deriveSemanticFromV1(analyses) {
        const tractionSum = analyses
            .filter(a => typeof a.traction_quality === 'number')
            .reduce((s, a) => s + a.traction_quality, 0);
        const tractionCount = analyses.filter(a => typeof a.traction_quality === 'number').length;
        const traction_quality = tractionCount > 0 ? Math.round(tractionSum / tractionCount) : 3;

        const dissectionContinuity = analyses
            .filter(a => typeof a.dissection_continuity === 'number')
            .map(a => a.dissection_continuity);
        const avgCont = dissectionContinuity.length > 0
            ? dissectionContinuity.reduce((a, b) => a + b, 0) / dissectionContinuity.length
            : 3;
        const dissection_plane = avgCont >= 4 ? 'correct' : avgCont <= 2 ? 'incorrect' : 'unclear';

        const hasDanger = analyses.some(a => a.safety_concern || a.safety_score <= 2);
        const instrument_safety = hasDanger ? 'risky' : 'safe';

        const hesitations = analyses.map(a => a.hesitation).filter(Boolean);
        const progression_quality = hesitations.some(h => h === 'high') ? 'stagnant'
            : hesitations.some(h => h === 'moderate') ? 'slow'
            : 'good';

        return {
            traction_quality,
            dissection_plane,
            instrument_safety,
            progression_quality
        };
    }

    // ==================== INPUT NORMALIZATION ====================

    function normalizeCVScores(cvScores) {
        return {
            visibility: clamp(cvScores?.visibility ?? 3, 1, 5),
            safety: clamp(cvScores?.safety ?? 4, 1, 5),
            efficiency: clamp(cvScores?.efficiency ?? 3, 1, 5),
            bleeding: cvScores?.bleeding || 'no_bleeding'
        };
    }

    function clamp(v, minV, maxV) {
        const n = typeof v === 'number' ? v : parseFloat(v);
        if (isNaN(n)) return (minV + maxV) / 2;
        return Math.max(minV, Math.min(maxV, n));
    }

    // ==================== FUSION LOGIC ====================

    /**
     * STEP 3: Visibility (semantic-aware)
     * visibility = 0.6 * cv_visibility + 0.4 * traction_quality
     * Cap at 3 if dissection_plane == "incorrect"
     */
    function fuseVisibility(cv, sem) {
        let vis = 0.6 * cv.visibility + 0.4 * sem.traction_quality;
        if (sem.dissection_plane === 'incorrect') {
            vis = Math.min(vis, 3);
        }
        return Math.round(Math.max(1, Math.min(5, vis)));
    }

    /**
     * STEP 4: Safety (semantic dominant)
     * Base: 0.7 * instrument_safety_score + 0.3 * cv_safety
     * Overrides: dangerous -> cap at 2; bleeding_complication -> 1
     */
    function fuseSafety(cv, sem) {
        const instScore = mapInstrumentSafety(sem.instrument_safety);
        let safety = 0.7 * instScore + 0.3 * cv.safety;

        if (sem.instrument_safety === 'dangerous') {
            safety = Math.min(safety, 2);
        }
        if (cv.bleeding === 'bleeding_complication') {
            safety = 1;
        }

        return Math.round(Math.max(1, Math.min(5, safety)));
    }

    /**
     * STEP 5: Efficiency (progression driven)
     * efficiency = 0.6 * progression_score + 0.4 * cv_efficiency
     * stagnant -> cap at 2; regressing -> cap at 1
     */
    function fuseEfficiency(cv, sem) {
        const progScore = mapProgressionQuality(sem.progression_quality);
        let eff = 0.6 * progScore + 0.4 * cv.efficiency;

        if (sem.progression_quality === 'stagnant') {
            eff = Math.min(eff, 2);
        }
        if (sem.progression_quality === 'regressing') {
            eff = Math.min(eff, 1);
        }

        return Math.round(Math.max(1, Math.min(5, eff)));
    }

    /**
     * STEP 6: Bleeding (CV dominant)
     */
    function fuseBleeding(cv) {
        return cv.bleeding || 'no_bleeding';
    }

    // ==================== OVERALL SCORE & GRADE ====================

    function computeOverallScore(visibility, safety, efficiency) {
        return Math.round(((visibility + safety + efficiency) / 3) * 10) / 10;
    }

    function computeOverallGrade(score) {
        if (score >= 4.5) return 'A';
        if (score >= 4.0) return 'B+';
        if (score >= 3.5) return 'B';
        if (score >= 3.0) return 'C';
        if (score >= 2.5) return 'D';
        return 'F';
    }

    // ==================== DOMINANT FACTOR ====================

    function detectDominantFactor(visibility, safety, efficiency) {
        if (safety < 3) return 'safety';
        if (efficiency < 3) return 'efficiency';
        if (visibility < 3) return 'visibility';
        return 'balanced';
    }

    // ==================== CONFIDENCE ====================

    function computeConfidence(cv, sem, visibility, safety, efficiency) {
        const cvAvg = (cv.visibility + cv.safety + cv.efficiency) / 3;
        const finalAvg = (visibility + safety + efficiency) / 3;
        const diff = Math.abs(cvAvg - finalAvg);

        if (diff < 0.5) return 0.9;
        if (diff < 1.0) return 0.75;
        return 0.6;
    }

    // ==================== RATIONALE ====================

    function generateRationale(visibility, safety, efficiency, sem) {
        const parts = [];

        if (sem.instrument_safety === 'dangerous') {
            parts.push('Unsafe energy usage near critical structures with poor visibility');
        } else if (safety >= 4 && sem.instrument_safety === 'safe') {
            parts.push('Safe instrument usage');
        }

        if (sem.progression_quality === 'stagnant') {
            parts.push('Repeated dissection without meaningful exposure increase, indicating inefficiency');
        } else if (sem.progression_quality === 'regressing') {
            parts.push('Progression regressing - exposure or clarity decreasing');
        } else if (sem.progression_quality === 'good') {
            parts.push('Steady exposure progression');
        }

        if (sem.dissection_plane === 'incorrect') {
            parts.push('Dissection plane incorrect - activity without exposure improvement');
        }

        if (parts.length === 0) {
            parts.push('Steady progression with adequate visibility and safety');
        }

        return parts.join('. ');
    }

    // ==================== MAIN API ====================

    /**
     * Fuse CV and semantic scores. Semantic is PRIMARY.
     * @param {Object} cvScores - { visibility, safety, efficiency, bleeding }
     * @param {Object} semanticAnalysis - { traction_quality, dissection_plane, instrument_safety, progression_quality }
     * @param {Object} phaseInfo - { phase_id, phase_name }
     * @returns {Object}
     */
    function fuseScores(cvScores, semanticAnalysis, phaseInfo) {
        const cv = normalizeCVScores(cvScores);
        const sem = semanticAnalysis || aggregateSemanticFromMoments([]);

        const visibility = fuseVisibility(cv, sem);
        const safety = fuseSafety(cv, sem);
        const efficiency = fuseEfficiency(cv, sem);
        const bleeding = fuseBleeding(cv);

        const overall_score = computeOverallScore(visibility, safety, efficiency);
        const overall_grade = computeOverallGrade(overall_score);
        const dominant_factor = detectDominantFactor(visibility, safety, efficiency);
        const confidence = computeConfidence(cv, sem, visibility, safety, efficiency);
        const rationale = generateRationale(visibility, safety, efficiency, sem);

        return {
            visibility,
            safety,
            efficiency,
            bleeding,
            overall_score,
            overall_grade,
            dominant_factor,
            confidence,
            rationale,
            scoring_source: 'semantic_primary',
            overrides_applied: []
        };
    }

    /**
     * Convenience: fuse from momentResults (aggregates semantic internally)
     */
    function fuseFromMoments(cvScores, momentResults, phaseInfo) {
        const semantic = aggregateSemanticFromMoments(momentResults);
        return fuseScores(cvScores, semantic, phaseInfo);
    }

    global.PhaseScoreFusionV2 = {
        fuseScores,
        fuseFromMoments,
        aggregateSemanticFromMoments,
        mapDissectionPlane,
        mapInstrumentSafety,
        mapProgressionQuality,
        computeOverallGrade
    };

    /*
     * Example input:
     * cvScores: { visibility: 4, safety: 4, efficiency: 4, bleeding: 'no_bleeding' }
     * semanticAnalysis: { traction_quality: 5, dissection_plane: 'correct', instrument_safety: 'safe', progression_quality: 'good' }
     *
     * Example output:
     * { visibility: 4, safety: 4, efficiency: 5, bleeding: 'no_bleeding',
     *   overall_score: 4.3, overall_grade: 'B+', dominant_factor: 'balanced',
     *   confidence: 0.9, rationale: 'Safe instrument usage. Steady exposure progression.',
     *   scoring_source: 'semantic_primary' }
     */

})(typeof window !== 'undefined' ? window : globalThis);
