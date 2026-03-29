/**
 * Phase Key Clip Selector
 * VLM-first selection; role-aware heuristic fallback (not just early/mid/late)
 * @module PhaseKeyClipSelector
 */

(function (global) {
    'use strict';

    let selectorAnalyzer = null;

    const CLIP_ROLES = [
        'best_exposure',
        'risk_moment',
        'meaningful_progress',
        'stalled_or_ineffective',
        'result_state',
        'transition'
    ];

    function setSelectorAnalyzer(fn) {
        selectorAnalyzer = fn;
    }

    /**
     * Role-aware fallback: assign clips to roles based on position and phase-specific logic
     * - Early clip → best_exposure or first_setup
     * - Mid clip → meaningful_progress
     * - Late clip → result_state
     * - Try to cover risk_moment if we have enough clips (e.g. mid-early transition)
     */
    const CTD_VLM_ONLY_HEURISTIC_ROLES = ['best_exposure', 'cvs_progression', 'unsafe_progression', 'persistent_ambiguity', 'stalled_dissection'];

    function roleAwareHeuristicSelect(candidateClips, phaseId, phaseObjective, maxKeyClips, useCvAssist) {
        if (!candidateClips || candidateClips.length === 0) return [];
        const sorted = [...candidateClips].sort((a, b) => a.t_center - b.t_center);
        const n = Math.min(maxKeyClips || 5, sorted.length);
        const result = [];
        const phaseRoles = phaseObjective?.key_clip_types || CLIP_ROLES;
        const isCTD = phaseId === 'CalotTriangleDissection';
        const cvOn = useCvAssist !== false;

        const roleForIndex = (i, total) => {
            if (!cvOn && isCTD) {
                return CTD_VLM_ONLY_HEURISTIC_ROLES[i % CTD_VLM_ONLY_HEURISTIC_ROLES.length];
            }
            if (total <= 1) return 'result_state';
            const p = total > 1 ? i / (total - 1) : 0;
            if (p <= 0.2) return isCTD ? 'first_structure_exposure' : 'best_exposure';
            if (p <= 0.4) return 'meaningful_progress';
            if (p <= 0.6) return 'risk_moment';
            if (p <= 0.8) return 'meaningful_progress';
            return 'result_state';
        };

        const indices = [];
        indices.push(0);
        if (n >= 2) indices.push(sorted.length - 1);
        const midSlots = Math.max(0, n - 2);
        for (let k = 0; k < midSlots; k++) {
            const p = (k + 1) / (midSlots + 1);
            indices.push(Math.floor(p * (sorted.length - 1)));
        }
        indices.sort((a, b) => a - b);
        const unique = [...new Set(indices)];

        const seen = new Set();
        for (let j = 0; j < unique.length && result.length < n; j++) {
            const idx = unique[j];
            if (seen.has(idx)) continue;
            seen.add(idx);
            const clip = sorted[idx];
            const role = phaseRoles.includes(roleForIndex(j, unique.length))
                ? roleForIndex(j, unique.length)
                : (phaseRoles[j % phaseRoles.length] || 'meaningful_progress');
            const reason = getSelectionReason(role, clip, j, unique.length, isCTD);
            result.push({
                clip,
                role,
                importance: 0.85 - j * 0.08,
                reason,
                selection_reason: reason,
                selection_source: 'heuristic',
                selection_confidence: 0.6
            });
        }

        return result;
    }

    function getSelectionReason(role, clip, index, total, isCTD) {
        const pos = index === 0 ? 'early' : index === total - 1 ? 'late' : 'mid';
        const ts = clip.t_center?.toFixed(1) || '?';
        const roleReasons = {
            best_exposure: `Early phase clip (${ts}s) likely showing initial exposure setup`,
            first_structure_exposure: `Early Calot clip (${ts}s) for structure identification`,
            risk_moment: `${pos} clip (${ts}s) may contain instrument-tissue proximity`,
            meaningful_progress: `${pos} clip (${ts}s) for meaningful dissection/efficiency event assessment`,
            stalled_or_ineffective: `${pos} clip (${ts}s) for inefficiency or stall detection`,
            result_state: `Late phase clip (${ts}s) for final state / result`,
            cvs_progression: `Calot clip (${ts}s) for key CVS progression event`,
            stalled_dissection: `Calot clip (${ts}s) for inefficient or stalled event`,
            persistent_ambiguity: `Calot clip (${ts}s) for characteristic ambiguity event`,
            unsafe_progression: `Calot clip (${ts}s) for characteristic safety-risk event`,
            cvs_achieved: `Late Calot clip (${ts}s) for CVS achievement check`
        };
        return roleReasons[role] || `Phase ${pos} coverage at ${ts}s`;
    }

    function heuristicSelectKeyClips(candidateClips, phaseId, maxKeyClips, phaseObjective, useCvAssist) {
        return roleAwareHeuristicSelect(candidateClips, phaseId, phaseObjective, maxKeyClips, useCvAssist);
    }

    function enrichSelectedClip(sc, source, confidence) {
        return {
            ...sc,
            selection_source: sc.selection_source || source,
            selection_confidence: sc.selection_confidence ?? confidence,
            selection_reason: sc.selection_reason || sc.reason || ''
        };
    }

    async function selectKeyClipsForPhase(options) {
        const { phaseId, candidateClips, phaseObjective, captureFrame, useCvAssist } = options || {};

        if (!candidateClips || candidateClips.length === 0) return [];

        const maxKeyClips = phaseObjective?.max_key_clips ?? 5;

        if (selectorAnalyzer && typeof selectorAnalyzer === 'function') {
            try {
                const selected = await selectorAnalyzer({
                    phaseId,
                    candidateClips,
                    phaseObjective,
                    captureFrame,
                    useCvAssist
                });
                if (selected && selected.length > 0) {
                    const cap = maxKeyClips + 2;
                    return selected.slice(0, cap).map(sc => enrichSelectedClip(sc, 'vlm', 0.85));
                }
            } catch (e) {
                console.warn('[KeyClipSelector] Analyzer failed, fallback to role-aware heuristic:', e?.message);
            }
        }

        const fallback = roleAwareHeuristicSelect(candidateClips, phaseId, phaseObjective, maxKeyClips, useCvAssist);
        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            const list = fallback.map((sc, i) => {
                const c = sc.clip;
                const range = c ? `${(c.start_t || 0).toFixed(1)}s-${(c.end_t || 0).toFixed(1)}s` : '?';
                return `  ${i + 1}. ${sc.clip?.clip_id} [${range}] role=${sc.role} | ${(sc.reason || '').slice(0, 55)}`;
            });
            console.log('[VLM KeyClip] 选中的关键 clips:\n' + list.join('\n'));
        }
        return fallback.map(sc => enrichSelectedClip(sc, 'fallback', 0.6));
    }

    global.PhaseKeyClipSelector = {
        setSelectorAnalyzer,
        selectKeyClipsForPhase,
        heuristicSelectKeyClips,
        roleAwareHeuristicSelect,
        CLIP_ROLES
    };
})(typeof window !== 'undefined' ? window : globalThis);
