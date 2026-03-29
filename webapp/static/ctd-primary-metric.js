/**
 * Maps clip role → report clinical domain (primary_metric) for CalotTriangleDissection.
 * Used for metric-specific VLM prompts and evidence routing.
 * Domains: final_cvs | exposure | visibility | anatomical_clarity | safety | efficiency (legacy: exposure_visibility/progression)
 */
(function (global) {
    'use strict';

    /**
     * @param {string} role - clip role from selector / recon
     * @param {boolean} isCTD - Calot phase
     * @returns {string} primary_metric key
     */
    function mapRoleToPrimaryMetric(role, isCTD) {
        const r = String(role || '').toLowerCase();
        if (!isCTD) {
            if (/final_cvs|final_cvs_state|result_state|pre_final|clear_cvs/.test(r)) return 'final_cvs';
            if (/best_exposure|first_structure_exposure/.test(r)) return 'exposure';
            if (/bleeding_event|worst_visibility|peak_bleeding|initial_state/.test(r)) return 'visibility';
            if (/ambiguous|anatom|duct|artery|structure/.test(r)) return 'anatomical_clarity';
            if (/unsafe|risk|bleeding/.test(r)) return 'safety';
            return 'efficiency';
        }
        if (/final_cvs|final_cvs_state|result_state|pre_final_state|clear_cvs_exposure/.test(r)) return 'final_cvs';
        if (/best_exposure|first_structure_exposure/.test(r)) return 'exposure';
        if (/bleeding_event|worst_visibility|initial_state/.test(r)) return 'visibility';
        if (/persistent_ambiguity/.test(r)) return 'anatomical_clarity';
        if (/unsafe_progression|risk_moment/.test(r)) return 'safety';
        if (/cvs_progression|meaningful_progress|stalled_dissection|stalled_or_ineffective|late_progression|transition/.test(r)) {
            return 'efficiency';
        }
        return 'efficiency';
    }

    function attachPrimaryMetricToClip(sc, isCTD) {
        if (!sc || typeof sc !== 'object') return sc;
        const role = sc.role || '';
        const pm = mapRoleToPrimaryMetric(role, isCTD);
        sc.primary_metric = pm;
        if (sc.clip && typeof sc.clip === 'object') {
            sc.clip.primary_metric = pm;
        }
        return sc;
    }

    function attachPrimaryMetricToClips(selectedClips, isCTD) {
        (selectedClips || []).forEach((sc) => attachPrimaryMetricToClip(sc, isCTD));
        return selectedClips;
    }

    global.mapRoleToPrimaryMetric = mapRoleToPrimaryMetric;
    global.attachPrimaryMetricToClip = attachPrimaryMetricToClip;
    global.attachPrimaryMetricToClips = attachPrimaryMetricToClips;
})(typeof window !== 'undefined' ? window : globalThis);
