/**
 * VLM Key Clip Selector Adapter
 * Connects PhaseKeyClipSelector to the real backend VLM API.
 * Anchor-based, coverage-constrained, duration-aware, gap-controlled, phase-aware, role-aware.
 * @module VLMKeyClipSelectorAdapter
 */

(function (global) {
    'use strict';

    const MAX_CANDIDATES_FOR_VLM = 25;
    const DEBUG = () => typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);

    function getConfig() {
        return global.PhaseClipConfig || {};
    }

    /** CTD no longer forces one non-final clip per metric; final CVS remains independent. */
    const CTD_VLM_ONLY_COVERAGE_FLOOR = null;

    const VLM_ONLY_METRIC_ROLE_FILTER = new Set([
        'best_exposure', 'persistent_ambiguity', 'unsafe_progression', 'cvs_progression',
        'meaningful_progress', 'stalled_dissection', 'risk_moment', 'result_state', 'late_progression'
    ]);

    /**
     * Remap CV-seeded role names on metric clips so VLM-only mode does not surface CV-specific roles.
     */
    function sanitizeCtdMetricRolesForVlmOnly(items, useCvAssist) {
        if (useCvAssist !== false) return items;
        const map = {
            clear_cvs_exposure: 'best_exposure',
            first_structure_exposure: 'best_exposure',
            bleeding_event: 'persistent_ambiguity',
            risk_moment: 'unsafe_progression',
            stalled_dissection: 'cvs_progression',
            stalled_or_ineffective: 'cvs_progression',
            pre_final_state: 'persistent_ambiguity',
            meaningful_progress: 'cvs_progression'
        };
        return items.map(s => {
            if (s.clip?._is_final_cvs_window) return s;
            const r = s.role;
            if (map[r]) {
                return { ...s, role: map[r], reason: `${s.reason || ''} [VLM-only role]`.trim() };
            }
            return s;
        });
    }

    /**
     * Extract one representative frame per clip for selector API.
     */
    async function getFramePerClip(clips, captureFrame) {
        const result = [];
        for (const clip of clips) {
            let frameB64 = null;
            const t = clip.t_center ?? (clip.start_t + clip.end_t) / 2;

            if (clip.frames && clip.frames.length > 0) {
                const mid = Math.floor(clip.frames.length / 2);
                const f = clip.frames[mid];
                if (f?.imageData) {
                    frameB64 = typeof f.imageData === 'string' ? f.imageData : (f.imageData?.startsWith?.('data:') ? f.imageData : `data:image/jpeg;base64,${f.imageData}`);
                }
            }

            if (!frameB64 && captureFrame && typeof captureFrame === 'function') {
                try {
                    const res = await captureFrame(t);
                    const d = res?.imageData ?? res;
                    frameB64 = d && (typeof d === 'string' ? d : `data:image/jpeg;base64,${d}`);
                } catch (e) {
                    frameB64 = null;
                }
            }

            result.push({
                clip_id: clip.clip_id,
                start_t: clip.start_t,
                end_t: clip.end_t,
                t_center: clip.t_center ?? t,
                frame_base64: frameB64
            });
        }
        return result;
    }

    /**
     * Map backend selected items back to full clip objects with role/reason.
     */
    function mapToSelectedClips(backendSelected, candidateClips) {
        const byId = new Map(candidateClips.map(c => [c.clip_id, c]));
        const result = [];
        for (const s of backendSelected || []) {
            const clipId = s.clip_id;
            const clip = byId.get(clipId);
            if (!clip) continue;

            const role = s.role || 'transition';
            const importance = typeof s.importance === 'number' ? s.importance : (0.9 - result.length * 0.05);
            result.push({
                clip,
                role,
                importance,
                reason: s.reason || `Selected for ${role}`,
                selection_reason: s.reason || `Selected for ${role}`,
                selection_source: 'real_vlm',
                selection_confidence: 0.85
            });
        }
        return result;
    }

    /**
     * Anchor display role mapping
     * CTD: start→first_structure_exposure, end→final_cvs_state
     * Others: start→initial_state, end→result_state
     */
    function getAnchorDisplayRole(phaseId, anchorType) {
        const isCTD = phaseId === 'CalotTriangleDissection';
        if (anchorType === 'start') return isCTD ? 'first_structure_exposure' : 'initial_state';
        return isCTD ? 'final_cvs_state' : 'result_state';
    }

    /**
     * Adaptive clip count: CTD 5/6/7; others 3/4/5 based on phase duration
     */
    function getMaxKeyClips(phaseId, phaseDurationSec) {
        const cfg = getConfig();
        const fn = cfg.getAdaptiveClipCount;
        if (fn && typeof fn === 'function') {
            return fn(phaseId, phaseDurationSec);
        }
        const isCTD = phaseId === 'CalotTriangleDissection';
        if (isCTD) {
            if (phaseDurationSec < 240) return 5;
            if (phaseDurationSec < 480) return 6;
            return 7;
        }
        if (phaseDurationSec < 120) return 3;
        if (phaseDurationSec < 300) return 4;
        return 5;
    }

    /**
     * Max temporal gap: min(25% of phase, absolute 150s)
     */
    function getMaxGapSec(phaseDurationSec) {
        const cfg = getConfig();
        const fn = cfg.getMaxGapSec;
        if (fn && typeof fn === 'function') {
            return fn(phaseDurationSec);
        }
        const byPct = phaseDurationSec * 0.25;
        return Math.min(byPct, 150);
    }

    /**
     * Best-effort coverage floor for non-CTD phases.
     * CTD non-final clips are event-driven and should not be backfilled to satisfy per-metric quotas.
     */
    function ensureCoverageFloor(selected, vlmMapped, coverageFloor, middleClips, phaseId, clipSignals) {
        const trace = { covered: {}, missing: [], promoted: [], heuristic_added: [] };
        if (phaseId === 'CalotTriangleDissection') {
            return { selected, trace };
        }
        const cfg = getConfig();
        const weightedFloor = phaseId === 'CalotTriangleDissection' && cfg.CTD_WEIGHTED_COVERAGE
            ? cfg.CTD_WEIGHTED_COVERAGE
            : null;
        const floor = weightedFloor || coverageFloor || (phaseId === 'CalotTriangleDissection' ? {
            exposure: { min: 1, roles: ['first_structure_exposure', 'best_exposure'] },
            safety: { min: 2, roles: ['risk_moment', 'unsafe_progression', 'bleeding_event'] },
            progression: { min: 1, roles: ['cvs_progression', 'meaningful_progress', 'stalled_dissection'] },
            cvs: { min: 1, roles: ['final_cvs_state', 'pre_final_state', 'clear_cvs_exposure'] }
        } : null);
        if (!floor || typeof floor !== 'object') return { selected, trace };

        const selectedRoles = selected.map(s => s.role);
        const selectedIds = new Set(selected.map(s => s.clip?.clip_id));
        const countByRole = (r) => selectedRoles.filter(x => x === r).length;
        const getRolesForDim = (dim) => {
            const spec = floor[dim];
            if (!spec) return [];
            return (spec.roles || (Array.isArray(spec) ? spec : []));
        };
        const countForDim = (dim) => getRolesForDim(dim).reduce((s, r) => s + countByRole(r), 0);
        const needForDim = (dim) => {
            const spec = floor[dim];
            if (spec && typeof spec.min === 'number') return spec.min;
            return 1;
        };

        const vlmByRole = new Map();
        for (const s of vlmMapped) {
            const r = s.role;
            if (!vlmByRole.has(r)) vlmByRole.set(r, []);
            vlmByRole.get(r).push(s);
        }

        const startT = middleClips.length > 0 ? Math.min(...middleClips.map(c => c.t_center ?? 0)) : 0;
        const endT = middleClips.length > 0 ? Math.max(...middleClips.map(c => c.t_center ?? 0)) : 0;
        const span = Math.max(0.1, endT - startT);
        const pct = (c) => ((c.t_center ?? 0) - startT) / span;

        function pickBySignal(available, dim) {
            const sigs = clipSignals && typeof clipSignals === 'object' ? clipSignals : null;
            if (!sigs || available.length === 0) return null;
            const withSig = available.filter(c => sigs[c.clip_id]);
            if (withSig.length === 0) return null;
            if (dim === 'safety') {
                const byBlood = [...withSig].sort((a, b) => (sigs[b.clip_id]?.blood ?? 0) - (sigs[a.clip_id]?.blood ?? 0));
                if (byBlood[0] && (sigs[byBlood[0].clip_id]?.blood ?? 0) > 0) return byBlood[0];
                const byClarity = [...withSig].sort((a, b) => (sigs[a.clip_id]?.clarity ?? 5) - (sigs[b.clip_id]?.clarity ?? 5));
                return byClarity[0] || withSig[0];
            }
            if (dim === 'progression') {
                const byChange = withSig.filter(c => sigs[c.clip_id]?.changePoint);
                if (byChange.length > 0) return byChange[0];
                const byMove = [...withSig].sort((a, b) => (sigs[b.clip_id]?.movement ?? 0) - (sigs[a.clip_id]?.movement ?? 0));
                return byMove[0] || withSig[0];
            }
            if (dim === 'exposure') {
                const byClarity = [...withSig].sort((a, b) => (sigs[b.clip_id]?.clarity ?? 0) - (sigs[a.clip_id]?.clarity ?? 0));
                return byClarity[0] || withSig[0];
            }
            return withSig[0];
        }

        function pickBySegment(available, dim) {
            if (available.length === 0) return null;
            const segCounts = { early: 0, mid: 0, late: 0, pre_final: 0 };
            for (const s of selected) {
                const tc = s.clip?.t_center ?? 0;
                const p = (tc - startT) / span;
                if (p < 0.25) segCounts.early++;
                else if (p < 0.5) segCounts.mid++;
                else if (p < 0.75) segCounts.late++;
                else segCounts.pre_final++;
            }
            const weakest = Object.entries(segCounts).reduce((a, b) => a[1] <= b[1] ? a : b)[0];
            const needP = weakest === 'early' ? 0.125 : weakest === 'mid' ? 0.375 : weakest === 'late' ? 0.625 : 0.875;
            return available.reduce((best, c) => {
                const d = Math.abs(pct(c) - needP);
                return d < (best ? Math.abs(pct(best) - needP) : Infinity) ? c : best;
            }, null);
        }

        const dims = Object.keys(floor).filter(d => d !== 'optional');
        for (const dim of dims) {
            const roles = getRolesForDim(dim);
            if (roles.length === 0) continue;
            const need = needForDim(dim);
            let current = countForDim(dim);
            trace.covered[dim] = current >= need;

            while (current < need) {
                let added = null;
                for (const r of roles) {
                    const candidates = vlmByRole.get(r) || [];
                    if (candidates.length > 0) {
                        const best = candidates.reduce((a, b) => (a.importance ?? 0) >= (b.importance ?? 0) ? a : b);
                        if (!selectedIds.has(best.clip?.clip_id)) {
                            added = best;
                            break;
                        }
                    }
                }
                if (added) {
                    selected.push(added);
                    selectedIds.add(added.clip?.clip_id);
                    selected.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
                    trace.promoted.push({ dimension: dim, clip_id: added.clip?.clip_id, role: added.role });
                    current++;
                    continue;
                }
                const available = middleClips.filter(c => !selectedIds.has(c.clip_id));
                let heuristicClip = pickBySignal(available, dim) || pickBySegment(available, dim);
                if (dim === 'exposure' && !heuristicClip && available.length > 0) {
                    heuristicClip = available.reduce((a, b) => (pct(a) <= pct(b) ? a : b));
                }
                if (dim === 'cvs' && !heuristicClip && available.length > 0) {
                    heuristicClip = available.reduce((a, b) => (pct(a) >= pct(b) ? a : b));
                }
                if (heuristicClip) {
                    const item = {
                        clip: heuristicClip,
                        role: roles[0],
                        importance: 0.7,
                        reason: `Coverage floor: ${dim} (signal/segment)`,
                        selection_reason: `Coverage floor: ${dim}`,
                        selection_source: 'coverage_floor_heuristic',
                        selection_confidence: 0.6
                    };
                    selected.push(item);
                    selectedIds.add(heuristicClip.clip_id);
                    selected.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
                    trace.heuristic_added.push({ dimension: dim, clip_id: heuristicClip.clip_id, role: roles[0] });
                    current++;
                } else {
                    trace.missing.push(dim);
                    break;
                }
            }
        }
        return { selected, trace };
    }

    /**
     * Gap filler: semantic priority selection. Insert when gap > maxGap.
     */
    const MAX_GAP_CANDIDATES = 15;
    const GAP_PRIORITY_ROLES = ['clear_cvs_exposure', 'unsafe_progression', 'persistent_ambiguity', 'cvs_progression', 'stalled_dissection', 'bleeding_event', 'meaningful_progress', 'risk_moment', 'pre_final_state', 'late_progression'];

    async function fillTemporalGaps(result, middleClips, maxKeyClips, opts) {
        const { phaseId, phaseObjective, captureFrame, phaseDurationSec } = opts || {};
        if (result.length < 2 || !middleClips?.length) return { result, gapTrace: [] };

        const maxGap = getMaxGapSec(phaseDurationSec || 300);
        const sorted = [...result].sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        const selectedIds = new Set(result.map(r => r.clip?.clip_id));
        const gapTrace = [];

        for (let i = 0; i < sorted.length - 1; i++) {
            const t1 = sorted[i].clip?.t_center ?? 0;
            const t2 = sorted[i + 1].clip?.t_center ?? 0;
            const gap = t2 - t1;
            if (gap <= maxGap) continue;

            const candidates = middleClips.filter(c => !selectedIds.has(c.clip_id));
            const inGap = candidates.filter(c => {
                const tc = c.t_center ?? 0;
                return tc > t1 + 30 && tc < t2 - 30;
            });
            if (inGap.length === 0) continue;

            const gapClips = inGap.length > MAX_GAP_CANDIDATES ? prefilterCandidates(inGap, MAX_GAP_CANDIDATES) : inGap;
            const clipsWithFrames = await getFramePerClip(gapClips, captureFrame);
            const withValidFrame = clipsWithFrames.filter(c => c.frame_base64);
            if (withValidFrame.length < 1) continue;

            try {
                const objective = phaseObjective?.objective;
                const payload = typeof objective === 'object' ? objective : { primary_goal: '' };
                const cfg = getConfig();
                const roleTaxonomy = cfg.getRoleTaxonomy ? cfg.getRoleTaxonomy(phaseId) : [];
                const res = await fetch('/api/vlm/select-key-clips', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        clips: withValidFrame,
                        phase_id: phaseId,
                        phase_objective: payload,
                        max_key_clips: 1,
                        gap_filler: true,
                        gap_priority_roles: GAP_PRIORITY_ROLES,
                        role_taxonomy: roleTaxonomy
                    })
                });
                if (!res.ok) continue;
                const backend = await res.json();
                const selected = backend.selected || [];
                if (selected.length === 0) continue;

                const s = selected[0];
                const byId = new Map(gapClips.map(c => [c.clip_id, c]));
                const clip = byId.get(s.clip_id);
                if (!clip) continue;

                const filler = {
                    clip,
                    role: s.role || 'meaningful_progress',
                    importance: typeof s.importance === 'number' ? s.importance : 0.8,
                    reason: s.reason || `Gap filler @${(clip.t_center || 0).toFixed(0)}s (VLM-selected by semantic priority)`,
                    selection_reason: s.reason || '',
                    selection_source: 'gap_filler',
                    selection_confidence: 0.85
                };
                result.push(filler);
                selectedIds.add(clip.clip_id);
                result.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
                gapTrace.push({ gap_before_sec: gap, gap_after_sec: gap, filler_clip_id: clip.clip_id, filler_role: filler.role });

                if (DEBUG()) console.log('[VLM Selector] 时间覆盖: VLM 从 gap 内按语义优先级选中', clip.clip_id, `[${filler.role}] 填补 ${(gap / 60).toFixed(1)}min 空隙 (max=${(maxGap / 60).toFixed(1)}min)`);

                if (result.length > maxKeyClips) {
                    const droppable = result.filter(r => !r.anchor_type && r.selection_source !== 'gap_filler');
                    const toDrop = droppable.sort((a, b) => (a.importance ?? 0) - (b.importance ?? 0))[0];
                    if (toDrop) {
                        result.splice(result.indexOf(toDrop), 1);
                    } else {
                        result.pop();
                    }
                }
            } catch (e) {
                if (DEBUG()) console.warn('[VLM Selector] gap filler VLM 失败:', e?.message);
            }
            break;
        }
        return { result, gapTrace };
    }

    /**
     * CTD special: if final CVS not achieved/partial, ensure at least one late non-final clip explaining why.
     */
    function ensureCTDLateExplanation(selected, vlmMapped, phaseId) {
        if (phaseId !== 'CalotTriangleDissection') return selected;

        const hasFinal = selected.some(s => ['final_cvs_state', 'result_state', 'cvs_achieved'].includes(s.role));
        const hasLateNonFinal = selected.some(s => ['late_progression', 'persistent_ambiguity', 'unsafe_progression', 'pre_final_state', 'stalled_dissection'].includes(s.role));
        if (hasFinal && hasLateNonFinal) return selected;

        const lateRoles = ['late_progression', 'persistent_ambiguity', 'unsafe_progression', 'pre_final_state', 'stalled_dissection'];
        const phaseEnd = Math.max(...selected.map(s => s.clip?.t_center || 0));
        const lateThird = phaseEnd * 0.6;
        const lateCandidates = vlmMapped.filter(s => {
            const tc = s.clip?.t_center ?? 0;
            return tc >= lateThird && lateRoles.includes(s.role) && !selected.some(r => r.clip?.clip_id === s.clip?.clip_id);
        });
        if (lateCandidates.length > 0 && !hasLateNonFinal) {
            const best = lateCandidates.reduce((a, b) => (a.importance ?? 0) >= (b.importance ?? 0) ? a : b);
            selected.push(best);
            selected.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        }
        return selected;
    }

    /**
     * Deduplicate: drop clips with same role as anchors and close in time
     */
    function deduplicateByAnchor(vlmMapped, firstClip, startRole, lastClip, endRole) {
        const DEDUP_WINDOW = 25;
        return vlmMapped.filter(s => {
            const tc = s.clip?.t_center || 0;
            if (firstClip && s.role === startRole) {
                if (Math.abs(tc - (firstClip.t_center || 0)) < DEDUP_WINDOW) {
                    if (DEBUG()) console.log('[VLM Selector] 去重: 丢弃与 start anchor 重叠的', s.clip?.clip_id);
                    return false;
                }
            }
            if (lastClip && s.role === endRole) {
                if (Math.abs(tc - (lastClip.t_center || 0)) < DEDUP_WINDOW) {
                    if (DEBUG()) console.log('[VLM Selector] 去重: 丢弃与 end anchor 重叠的', s.clip?.clip_id);
                    return false;
                }
            }
            return true;
        });
    }

    function enrichClipAsSelected(clip, role, reason, importance, anchorType) {
        return {
            clip,
            role,
            anchor_type: anchorType || null,
            importance: importance ?? 0.9,
            reason,
            selection_reason: reason,
            selection_source: 'anchor',
            selection_confidence: 0.95
        };
    }

    function overlapFinalCVSWindow(c, windowStart, phaseEnd) {
        const a = c.start_t ?? ((c.t_center ?? 0) - 1.5);
        const b = c.end_t ?? ((c.t_center ?? 0) + 1.5);
        return Math.max(a, windowStart) < Math.min(b, phaseEnd);
    }

    /**
     * CTD: (1) Two programmatic clips = last 15s only (dual VLM judgment windows; OR merge for achieved).
     * (2) VLM fills metric clips from candidates EXCLUDING last 15s; taxonomy excludes final_cvs_state / pre_final_state.
     */
    async function selectCTDKeyClips(options) {
        const { candidateClips, phaseObjective, captureFrame, clipSignals, useCvAssist } = options || {};
        const useCvAssistMode = useCvAssist !== false;
        const phaseId = 'CalotTriangleDissection';
        const FINAL_CVS_WINDOW_SEC = 15;

        const startTs = candidateClips.length > 0 ? Math.min(...candidateClips.map(c => c.start_t ?? c.t_center ?? 0)) : 0;
        const endTs = candidateClips.length > 0 ? Math.max(...candidateClips.map(c => c.end_t ?? c.t_center ?? 0)) : 0;
        const actualDuration = Math.max(0, endTs - startTs);
        const windowStart = Math.max(startTs, endTs - FINAL_CVS_WINDOW_SEC);
        const mid = (windowStart + endTs) / 2;

        const maxKeyClips = getMaxKeyClips(phaseId, actualDuration);
        const cfg = getConfig();
        const coverageFloor = phaseId === 'CalotTriangleDissection'
            ? CTD_VLM_ONLY_COVERAGE_FLOOR
            : (cfg.getCoverageFloor ? cfg.getCoverageFloor(phaseId) : null);
        const sorted = [...candidateClips].sort((a, b) => (a.t_center || 0) - (b.t_center || 0));

        function makeFinalClip(slot) {
            return {
                clip_id: `${phaseId}_final_cvs_window_${slot}`,
                phase_id: phaseId,
                start_t: slot === 1 ? windowStart : mid,
                end_t: slot === 1 ? mid : endTs,
                t_center: slot === 1 ? (windowStart + mid) / 2 : (mid + endTs) / 2,
                duration: slot === 1 ? (mid - windowStart) : (endTs - mid),
                _is_final_cvs_window: true,
                _final_cvs_slot: slot,
                _final_cvs_outer_start: windowStart,
                _final_cvs_outer_end: endTs,
                frames: []
            };
        }

        const finalSelected1 = {
            clip: makeFinalClip(1),
            role: 'final_cvs_state',
            importance: 1.0,
            reason: 'CVS primary: last 15s clip 1/2 (VLM 子窗口 + analyze-final-cvs；双 clip 任一 achieved 即达成)',
            selection_reason: 'CVS judgment window 1 (last 15s)',
            selection_source: 'final_cvs_window',
            selection_confidence: 0.99,
            anchor_type: 'final_cvs_window'
        };
        const finalSelected2 = {
            clip: makeFinalClip(2),
            role: 'final_cvs_state',
            importance: 1.0,
            reason: 'CVS primary: last 15s clip 2/2 (独立第二段，降低单帧误判)',
            selection_reason: 'CVS judgment window 2 (last 15s)',
            selection_source: 'final_cvs_window',
            selection_confidence: 0.99,
            anchor_type: 'final_cvs_window'
        };

        const poolCandidates = sorted.filter(c => !overlapFinalCVSWindow(c, windowStart, endTs));
        const middleClipsForGap = poolCandidates;

        const trace = {
            phase_id: phaseId,
            phase_duration_sec: actualDuration,
            max_key_clips: maxKeyClips,
            candidate_count: candidateClips.length,
            anchor_clips: [
                { clip_id: finalSelected1.clip.clip_id, role: 'final_cvs_state', type: 'final_cvs_window', slot: 1 },
                { clip_id: finalSelected2.clip.clip_id, role: 'final_cvs_state', type: 'final_cvs_window', slot: 2 }
            ],
            ctd_final_window: {
                window_start_sec: windowStart,
                window_end_sec: endTs,
                clip_ids: [finalSelected1.clip.clip_id, finalSelected2.clip.clip_id],
                dual_clip: true
            },
            coverage_by_dimension: {},
            dimensions_missing: [],
            gap_fillers: [],
            gap_sizes_before: [],
            gap_sizes_after: [],
            final_clip_count: 0,
            clip_contributions: [],
            prefilter_trace: null
        };

        let result = [finalSelected1, finalSelected2];
        const slotsForVLM = Math.max(0, maxKeyClips - 2);

        if (slotsForVLM <= 0 || poolCandidates.length === 0) {
            trace.final_clip_count = result.length;
            if (DEBUG()) console.log('[VLM Selector] CTD: dual final 15s + no metric pool');
            return { selected: result.slice(0, Math.max(maxKeyClips, 2)), trace };
        }

        const prefilterTarget = (cfg.getPrefilterCandidateCount || (() => 23))(phaseId, actualDuration);
        let prefiltered;
        let prefilterTrace = null;
        if (poolCandidates.length > prefilterTarget) {
            if (useCvAssistMode) {
                const hybrid = prefilterCandidatesHybrid(poolCandidates, phaseId, actualDuration, {});
                prefiltered = hybrid.clips;
                prefilterTrace = hybrid.trace;
                trace.prefilter_trace = prefilterTrace;
                if (DEBUG()) {
                    const t = prefilterTrace;
                    console.log('[VLM Selector] CTD prefilter (excl. last 15s):', poolCandidates.length, '→', prefiltered.length, '| A:', t.from_pool_a, 'B:', t.from_pool_b, 'C:', t.from_pool_c, '| segments:', t.segment_coverage);
                }
            } else {
                prefiltered = prefilterCandidates(poolCandidates, prefilterTarget);
                prefilterTrace = { mode: 'temporal_spread_only', from_pool_a: prefiltered.length };
                trace.prefilter_trace = prefilterTrace;
                if (DEBUG()) console.log('[VLM Selector] CTD prefilter VLM-only (no CV signal pools):', poolCandidates.length, '→', prefiltered.length);
            }
        } else {
            prefiltered = poolCandidates;
        }

        const clipsWithFrames = await getFramePerClip(prefiltered, captureFrame);
        const withValidFrame = clipsWithFrames.filter(c => c.frame_base64);
        if (withValidFrame.length < 1) {
            trace.final_clip_count = result.length;
            return { selected: result.slice(0, maxKeyClips), trace };
        }

        const objective = phaseObjective?.objective;
        const phaseObjectivePayload = typeof objective === 'object' ? objective : { primary_goal: '' };
        const rawTax = cfg.getRoleTaxonomy ? cfg.getRoleTaxonomy(phaseId) : [];
        let roleTaxonomy = rawTax.filter(r => r !== 'final_cvs_state' && r !== 'pre_final_state');
        if (!useCvAssistMode) {
            roleTaxonomy = roleTaxonomy.filter(r => VLM_ONLY_METRIC_ROLE_FILTER.has(r));
        }

        try {
            const res = await fetch('/api/vlm/select-key-clips', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    clips: withValidFrame,
                    phase_id: phaseId,
                    phase_objective: phaseObjectivePayload,
                    max_key_clips: slotsForVLM,
                    role_taxonomy: roleTaxonomy,
                    coverage_floor: coverageFloor,
                    use_cv_assist: useCvAssistMode
                })
            });

            if (!res.ok) throw new Error(await res.text());

            const backend = await res.json();
            const vlmSelected = backend.selected || [];
            let vlmMapped = mapToSelectedClips(vlmSelected, prefiltered);
            vlmMapped.forEach(s => { s.selection_source = 'real_vlm'; s.selection_confidence = 0.85; });
            vlmMapped = vlmMapped.map(s => {
                if (s.role === 'final_cvs_state' || s.role === 'pre_final_state') {
                    return { ...s, role: 'cvs_progression', reason: `${s.reason || ''} [role remapped: final CVS reserved for last 15s window]`.trim() };
                }
                return s;
            });
            vlmMapped = deduplicateByAnchor(vlmMapped, null, null, null, null);
            vlmMapped.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
            vlmMapped = sanitizeCtdMetricRolesForVlmOnly(vlmMapped, useCvAssistMode);

            result = [finalSelected1, finalSelected2, ...vlmMapped];
            result.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));

            const coverageResult = ensureCoverageFloor(result, vlmMapped, coverageFloor, middleClipsForGap, phaseId, clipSignals);
            result = coverageResult.selected;
            if (coverageResult.trace) {
                trace.coverage_by_dimension = coverageResult.trace.covered || {};
                trace.dimensions_missing = coverageResult.trace.missing || [];
                trace.coverage_promoted = coverageResult.trace.promoted || [];
                trace.coverage_heuristic_added = coverageResult.trace.heuristic_added || [];
                (coverageResult.trace.promoted || []).forEach(p => trace.clip_contributions.push({ ...p, reason: 'coverage_floor' }));
                (coverageResult.trace.heuristic_added || []).forEach(p => trace.clip_contributions.push({ ...p, reason: 'coverage_floor_heuristic' }));
                if (DEBUG()) {
                    console.log('[VLM Selector] Coverage floor:', coverageResult.trace.covered, '| promoted:', (coverageResult.trace.promoted || []).length, '| heuristic:', (coverageResult.trace.heuristic_added || []).length);
                }
            }

            result = ensureCTDLateExplanation(result, vlmMapped, phaseId);
        } catch (e) {
            console.warn('[VLM Selector] CTD VLM 失败，metric 用均匀启发:', e?.message);
            const midCount = Math.min(slotsForVLM, poolCandidates.length);
            const step = poolCandidates.length > 1 ? (poolCandidates.length - 1) / Math.max(1, midCount - 1) : 0;
            const extra = [];
            for (let k = 0; k < midCount; k++) {
                const idx = step > 0 ? Math.round(k * step) : 0;
                const c = poolCandidates[idx];
                if (c && !extra.some(x => x.clip?.clip_id === c.clip_id)) {
                    extra.push(enrichClipAsSelected(c, 'meaningful_progress', `Metric clip @${(c.t_center || 0).toFixed(0)}s`, 0.75));
                }
            }
            result = [finalSelected1, finalSelected2, ...extra];
            result.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        }

        const maxGap = getMaxGapSec(actualDuration);
        const sortedForGap = [...result].sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        let needsGapFiller = false;
        for (let i = 0; i < sortedForGap.length - 1; i++) {
            const g = (sortedForGap[i + 1].clip?.t_center ?? 0) - (sortedForGap[i].clip?.t_center ?? 0);
            if (g > maxGap) { needsGapFiller = true; break; }
        }
        const allowExtraExplanatory = (
            result.some(s => s.role === 'unsafe_progression') ||
            result.some(s => s.role === 'bleeding_event') ||
            result.some(s => s.role === 'persistent_ambiguity') ||
            result.some(s => ['pre_final_state', 'stalled_dissection'].includes(s.role)) ||
            needsGapFiller
        );
        const effectiveMaxClips = allowExtraExplanatory ? maxKeyClips + 1 : maxKeyClips;
        if (allowExtraExplanatory && DEBUG()) {
            console.log('[VLM Selector] CTD +1 explanatory → effectiveMaxClips=', effectiveMaxClips);
        }
        trace.allow_extra_explanatory = allowExtraExplanatory;
        trace.effective_max_clips = effectiveMaxClips;

        const gapResult = await fillTemporalGaps(result, middleClipsForGap, effectiveMaxClips, {
            phaseId,
            phaseObjective,
            captureFrame,
            phaseDurationSec: actualDuration
        });
        let resultWithGaps = gapResult.result;
        trace.gap_fillers = gapResult.gapTrace || [];

        const finalWins = resultWithGaps.filter(s => s.clip?._is_final_cvs_window)
            .sort((a, b) => (a.clip?._final_cvs_slot || 0) - (b.clip?._final_cvs_slot || 0));
        const others = resultWithGaps.filter(s => !s.clip?._is_final_cvs_window);
        const budget = Math.max(0, effectiveMaxClips - finalWins.length);
        const othersTrim = [...others].sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0)).slice(0, budget);
        let final = [...finalWins, ...othersTrim].sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        final = sanitizeCtdMetricRolesForVlmOnly(final, useCvAssistMode);
        trace.final_clip_count = final.length;

        final.forEach((s) => {
            const metric = s.role && s.role.includes('exposure') ? 'visibility' : s.role && ['risk', 'unsafe', 'bleeding', 'ambiguity'].some(x => s.role?.includes(x)) ? 'safety' : (s.clip?._is_final_cvs_window ? 'cvs_final' : 'efficiency');
            trace.clip_contributions.push({ clip_id: s.clip?.clip_id, role: s.role, source: s.selection_source, contributes_to: metric });
        });

        if (DEBUG()) {
            const poolMap = trace.prefilter_trace?.clip_id_to_pool || {};
            console.log('[VLM Selector] === CTD 选中 (final 15s 优先定义 + 指标补充) ===');
            final.forEach((s, i) => {
                const c = s.clip;
                const range = c ? `${(c.start_t || 0).toFixed(0)}s-${(c.end_t || 0).toFixed(0)}s` : '?';
                let pool = s.anchor_type ? 'anchor' : (poolMap[c?.clip_id] || '-');
                if (s.selection_source === 'coverage_floor_heuristic') pool = 'H';
                if (s.clip?._is_final_cvs_window) pool = 'FINAL15';
                console.log(`  ${i + 1}. ${s.clip?.clip_id} [${s.role}] ${range} pool=${pool} source=${s.selection_source}`);
            });
            console.log('[VLM Selector] CTD 非 final clips 按关键事件选择，不再按 Exposure/Visibility/Anatomical clarity/Safety/Efficiency 强行补位。');
        }

        return { selected: final, trace };
    }

    /**
     * Real VLM selector
     */
    async function selectWithRealVLM(options) {
        const { phaseId, candidateClips, phaseObjective, captureFrame, clipSignals, useCvAssist } = options || {};
        const useCvAssistMode = useCvAssist !== false;
        if (!candidateClips || candidateClips.length === 0) return { selected: [], trace: null };

        if (phaseId === 'CalotTriangleDissection') {
            return selectCTDKeyClips(options);
        }

        const startTs = candidateClips.length > 0 ? Math.min(...candidateClips.map(c => c.start_t ?? c.t_center ?? 0)) : 0;
        const endTs = candidateClips.length > 0 ? Math.max(...candidateClips.map(c => c.end_t ?? c.t_center ?? 0)) : 0;
        const actualDuration = Math.max(0, endTs - startTs);

        const maxKeyClips = getMaxKeyClips(phaseId, actualDuration);
        const cfg = getConfig();
        const coverageFloor = cfg.getCoverageFloor ? cfg.getCoverageFloor(phaseId) : null;

        const sorted = [...candidateClips].sort((a, b) => (a.t_center || 0) - (b.t_center || 0));
        const startRole = getAnchorDisplayRole(phaseId, 'start');
        const endRole = getAnchorDisplayRole(phaseId, 'end');

        const firstClip = sorted[0];
        const lastClip = sorted.length > 1 ? sorted[sorted.length - 1] : null;
        let middleClips = sorted.length > 2 ? sorted.slice(1, -1) : [];
        const startTc = firstClip?.t_center ?? 0;
        const endTc = lastClip?.t_center ?? 0;
        const filtered = middleClips.filter(c => {
            const tc = c.t_center ?? 0;
            if (tc - startTc < 20) return false;
            if (endTc - tc < 20) return false;
            return true;
        });
        if (filtered.length >= 2) middleClips = filtered;

        const slotsForVLM = Math.max(0, maxKeyClips - (firstClip ? 1 : 0) - (lastClip && lastClip !== firstClip ? 1 : 0));

        const trace = {
            phase_id: phaseId,
            phase_duration_sec: actualDuration,
            max_key_clips: maxKeyClips,
            candidate_count: candidateClips.length,
            anchor_clips: [],
            coverage_by_dimension: {},
            dimensions_missing: [],
            gap_fillers: [],
            gap_sizes_before: [],
            gap_sizes_after: [],
            final_clip_count: 0,
            clip_contributions: [],
            prefilter_trace: null
        };

        let result = [];

        if (firstClip) {
            result.push(enrichClipAsSelected(firstClip, startRole, `Phase start (${(firstClip.t_center || 0).toFixed(0)}s)`, 0.95, 'start'));
            trace.anchor_clips.push({ clip_id: firstClip.clip_id, role: startRole, type: 'start' });
        }

        if (middleClips.length === 0 || slotsForVLM === 0) {
            if (lastClip && lastClip !== firstClip) {
                result.push(enrichClipAsSelected(lastClip, endRole, `Phase end (${(lastClip.t_center || 0).toFixed(0)}s)`, 0.95, 'end'));
                trace.anchor_clips.push({ clip_id: lastClip.clip_id, role: endRole, type: 'end' });
            }
            trace.final_clip_count = result.length;
            return { selected: result.slice(0, maxKeyClips), trace };
        }

        const prefilterTarget = (cfg.getPrefilterCandidateCount || (() => 23))(phaseId, actualDuration);
        let prefiltered;
        let prefilterTrace = null;
        if (middleClips.length > prefilterTarget) {
            if (useCvAssistMode) {
                const hybrid = prefilterCandidatesHybrid(middleClips, phaseId, actualDuration, {});
                prefiltered = hybrid.clips;
                prefilterTrace = hybrid.trace;
                trace.prefilter_trace = prefilterTrace;
                if (DEBUG()) {
                    const t = prefilterTrace;
                    console.log('[VLM Selector] Hybrid prefilter:', middleClips.length, '→', prefiltered.length, '| A:', t.from_pool_a, 'B:', t.from_pool_b, 'C:', t.from_pool_c, '| segments:', t.segment_coverage);
                }
            } else {
                prefiltered = prefilterCandidates(middleClips, prefilterTarget);
                prefilterTrace = { mode: 'temporal_spread_only', from_pool_a: prefiltered.length };
                trace.prefilter_trace = prefilterTrace;
                if (DEBUG()) console.log('[VLM Selector] VLM-only prefilter (no CV signal pools):', middleClips.length, '→', prefiltered.length);
            }
        } else {
            prefiltered = middleClips;
        }

        const clipsWithFrames = await getFramePerClip(prefiltered, captureFrame);
        const withValidFrame = clipsWithFrames.filter(c => c.frame_base64);
        if (withValidFrame.length < 1) {
            if (lastClip && lastClip !== firstClip) {
                result.push(enrichClipAsSelected(lastClip, endRole, 'Phase end', 0.95, 'end'));
                trace.anchor_clips.push({ clip_id: lastClip.clip_id, role: endRole, type: 'end' });
            }
            trace.final_clip_count = result.length;
            return { selected: result.slice(0, maxKeyClips), trace };
        }

        const objective = phaseObjective?.objective;
        const phaseObjectivePayload = typeof objective === 'object' ? objective : { primary_goal: '' };
        const roleTaxonomy = cfg.getRoleTaxonomy ? cfg.getRoleTaxonomy(phaseId) : [];

        try {
            const res = await fetch('/api/vlm/select-key-clips', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    clips: withValidFrame,
                    phase_id: phaseId,
                    phase_objective: phaseObjectivePayload,
                    max_key_clips: slotsForVLM,
                    role_taxonomy: roleTaxonomy,
                    coverage_floor: coverageFloor,
                    use_cv_assist: useCvAssistMode
                })
            });

            if (!res.ok) throw new Error(await res.text());

            const backend = await res.json();
            const vlmSelected = backend.selected || [];
            let vlmMapped = mapToSelectedClips(vlmSelected, prefiltered);
            vlmMapped.forEach(s => { s.selection_source = 'real_vlm'; s.selection_confidence = 0.85; });
            vlmMapped = deduplicateByAnchor(vlmMapped, firstClip, startRole, lastClip, endRole);
            vlmMapped.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));

            result.push(...vlmMapped);

            const coverageResult = ensureCoverageFloor(result, vlmMapped, coverageFloor, middleClips, phaseId, clipSignals);
            result = coverageResult.selected;
            if (coverageResult.trace) {
                trace.coverage_by_dimension = coverageResult.trace.covered || {};
                trace.dimensions_missing = coverageResult.trace.missing || [];
                trace.coverage_promoted = coverageResult.trace.promoted || [];
                trace.coverage_heuristic_added = coverageResult.trace.heuristic_added || [];
                (coverageResult.trace.promoted || []).forEach(p => trace.clip_contributions.push({ ...p, reason: 'coverage_floor' }));
                (coverageResult.trace.heuristic_added || []).forEach(p => trace.clip_contributions.push({ ...p, reason: 'coverage_floor_heuristic' }));
                if (DEBUG()) {
                    console.log('[VLM Selector] Coverage floor:', coverageResult.trace.covered, '| promoted:', (coverageResult.trace.promoted || []).length, '| heuristic:', (coverageResult.trace.heuristic_added || []).length);
                }
            }

            result = ensureCTDLateExplanation(result, vlmMapped, phaseId);
        } catch (e) {
            console.warn('[VLM Selector] VLM 失败，中间 slot 用 heuristic:', e?.message);
            const midCount = Math.min(slotsForVLM, middleClips.length);
            const step = middleClips.length > 1 ? (middleClips.length - 1) / Math.max(1, midCount - 1) : 0;
            for (let k = 0; k < midCount; k++) {
                const idx = step > 0 ? Math.round(k * step) : 0;
                const c = middleClips[idx];
                if (c && !result.some(r => r.clip?.clip_id === c.clip_id)) {
                    result.push(enrichClipAsSelected(c, 'meaningful_progress', `Mid-phase clip @${(c.t_center || 0).toFixed(0)}s`, 0.75));
                }
            }
            result.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        }

        if (lastClip && lastClip !== firstClip && !result.some(r => r.clip?.clip_id === lastClip.clip_id)) {
            result.push(enrichClipAsSelected(lastClip, endRole, `Phase end (${(lastClip.t_center || 0).toFixed(0)}s)`, 0.95, 'end'));
            trace.anchor_clips.push({ clip_id: lastClip.clip_id, role: endRole, type: 'end' });
        }
        result.sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));

        const maxGap = getMaxGapSec(actualDuration);
        const sortedForGap = [...result].sort((a, b) => (a.clip?.t_center || 0) - (b.clip?.t_center || 0));
        let needsGapFiller = false;
        for (let i = 0; i < sortedForGap.length - 1; i++) {
            const g = (sortedForGap[i + 1].clip?.t_center ?? 0) - (sortedForGap[i].clip?.t_center ?? 0);
            if (g > maxGap) { needsGapFiller = true; break; }
        }
        const allowExtraExplanatory = phaseId === 'CalotTriangleDissection' && (
            result.some(s => s.role === 'unsafe_progression') ||
            result.some(s => s.role === 'bleeding_event') ||
            result.some(s => s.role === 'persistent_ambiguity') ||
            result.some(s => ['pre_final_state', 'stalled_dissection'].includes(s.role)) ||
            needsGapFiller
        );
        const effectiveMaxClips = allowExtraExplanatory ? maxKeyClips + 1 : maxKeyClips;
        if (allowExtraExplanatory && DEBUG()) {
            console.log('[VLM Selector] CTD +1 explanatory: unsafe/bleeding/ambiguity/pre_final/stalled/gap → effectiveMaxClips=', effectiveMaxClips);
        }
        trace.allow_extra_explanatory = allowExtraExplanatory;
        trace.effective_max_clips = effectiveMaxClips;

        const gapResult = await fillTemporalGaps(result, middleClips, effectiveMaxClips, {
            phaseId,
            phaseObjective,
            captureFrame,
            phaseDurationSec: actualDuration
        });
        let resultWithGaps = gapResult.result;
        trace.gap_fillers = gapResult.gapTrace || [];

        const final = resultWithGaps.slice(0, effectiveMaxClips);
        trace.final_clip_count = final.length;

        final.forEach((s, i) => {
            const metric = s.role && s.role.includes('exposure') ? 'visibility' : s.role && ['risk', 'unsafe', 'bleeding', 'ambiguity'].some(x => s.role?.includes(x)) ? 'safety' : 'efficiency';
            trace.clip_contributions.push({ clip_id: s.clip?.clip_id, role: s.role, source: s.selection_source, contributes_to: metric });
        });

        if (DEBUG()) {
            const poolMap = trace.prefilter_trace?.clip_id_to_pool || {};
            console.log('[VLM Selector] === 选中的关键 clips ===');
            final.forEach((s, i) => {
                const c = s.clip;
                const range = c ? `${(c.start_t || 0).toFixed(0)}s-${(c.end_t || 0).toFixed(0)}s` : '?';
                let pool = s.anchor_type ? 'anchor' : (poolMap[c?.clip_id] || '-');
                if (s.selection_source === 'coverage_floor_heuristic') pool = 'H';
                console.log(`  ${i + 1}. ${s.clip?.clip_id} [${s.role}] ${range} pool=${pool} source=${s.selection_source}`);
            });
            console.log('[VLM Selector] 覆盖维度:', trace.coverage_by_dimension);
        }

        return { selected: final, trace };
    }

    function prefilterCandidates(clips, maxN) {
        const sorted = [...clips].sort((a, b) => (a.t_center || 0) - (b.t_center || 0));
        const n = sorted.length;
        if (n <= maxN) return sorted;
        const midCount = maxN - 2;
        const stride = Math.max(1, Math.floor((n - 2) / midCount));
        const indices = new Set([0, n - 1]);
        for (let k = 0; k < midCount; k++) indices.add(1 + Math.min(k * stride, n - 2));
        return Array.from(indices).sort((a, b) => a - b).map(i => sorted[i]);
    }

    /**
     * Hybrid prefilter: Pool A (temporal) + Pool B (signal/diversity) + Pool C (phase heuristic).
     * Merges with priority C > B > A, deduplicates by time, enforces segment coverage.
     */
    function prefilterCandidatesHybrid(clips, phaseId, phaseDurationSec, options) {
        const opts = options || {};
        const clipSignals = opts.clipSignals || null;
        const cfg = getConfig();
        const getCount = cfg.getPrefilterCandidateCount || (() => 23);
        const getSizes = cfg.getPoolSizes || ((n) => ({ temporal: Math.ceil(n * 0.35), signal: Math.ceil(n * 0.33), heuristic: Math.ceil(n * 0.28) }));
        const targetCount = getCount(phaseId, phaseDurationSec);
        const poolSizes = getSizes(targetCount);
        const dedupWindow = (cfg.HYBRID_PREFILTER && cfg.HYBRID_PREFILTER.dedupWindowSec) || 2;

        const sorted = [...clips].sort((a, b) => (a.t_center || 0) - (b.t_center || 0));
        const n = sorted.length;
        if (n === 0) return { clips: [], trace: { pool_a: 0, pool_b: 0, pool_c: 0, dedup_dropped: 0, segment_coverage: {}, final_count: 0 } };
        if (n <= targetCount) {
            const sc = {};
            for (const c of sorted) {
                const p = ((c.t_center ?? 0) - (sorted[0]?.t_center ?? 0)) / Math.max(0.1, (sorted[sorted.length - 1]?.t_center ?? 0) - (sorted[0]?.t_center ?? 0));
                const seg = p < 0.25 ? 'early' : p < 0.5 ? 'mid' : p < 0.75 ? 'late' : 'pre_final';
                sc[seg] = (sc[seg] || 0) + 1;
            }
            return { clips: sorted, trace: { pool_a: n, pool_b: 0, pool_c: 0, from_pool_a: n, from_pool_b: 0, from_pool_c: 0, dedup_dropped: 0, segment_coverage: sc, final_count: n } };
        }

        const startT = sorted[0]?.t_center ?? 0;
        const endT = sorted[sorted.length - 1]?.t_center ?? 0;
        const span = Math.max(0.1, endT - startT);
        const pct = (c) => ((c.t_center ?? 0) - startT) / span;

        const segmentForClip = (c) => {
            const p = pct(c);
            if (p < 0.25) return 'early';
            if (p < 0.5) return 'mid';
            if (p < 0.75) return 'late';
            return 'pre_final';
        };

        const trace = { pool_a: [], pool_b: [], pool_c: [], from_pool_a: 0, from_pool_b: 0, from_pool_c: 0, dedup_dropped: 0, segment_coverage: { early: 0, mid: 0, late: 0, pre_final: 0 }, final_count: 0 };

        function pickByTemporalSpread(arr, count) {
            if (arr.length <= count) return [...arr];
            const indices = new Set();
            indices.add(0);
            indices.add(arr.length - 1);
            for (let k = 0; k < count - 2; k++) {
                const i = Math.round((k + 1) * (arr.length - 1) / (count - 1));
                indices.add(Math.min(i, arr.length - 1));
            }
            return Array.from(indices).sort((a, b) => a - b).map(i => arr[i]);
        }

        function pickByRelativePosition(arr, positions) {
            const result = [];
            for (const pos of positions) {
                const idx = Math.min(Math.floor(pos * (arr.length - 1)), arr.length - 1);
                if (arr[idx] && !result.includes(arr[idx])) result.push(arr[idx]);
            }
            return result;
        }

        const poolA = pickByTemporalSpread(sorted, poolSizes.temporal);
        trace.pool_a = poolA.map(c => c.clip_id);

        let poolB = [];
        if (clipSignals && typeof clipSignals === 'object') {
            const withClarity = sorted.filter(c => clipSignals[c.clip_id]?.clarity != null).sort((a, b) => (clipSignals[a.clip_id]?.clarity ?? 0) - (clipSignals[b.clip_id]?.clarity ?? 0));
            const withBlood = sorted.filter(c => clipSignals[c.clip_id]?.blood != null).sort((a, b) => (clipSignals[b.clip_id]?.blood ?? 0) - (clipSignals[a.clip_id]?.blood ?? 0));
            const withChange = sorted.filter(c => clipSignals[c.clip_id]?.changePoint === true);
            const K = (cfg.HYBRID_PREFILTER && cfg.HYBRID_PREFILTER.signalTopK) || 3;
            const lowClarity = withClarity.slice(0, K);
            const highClarity = withClarity.slice(-K);
            const bloodSpikes = withBlood.slice(0, K);
            poolB = [...lowClarity, ...highClarity, ...bloodSpikes, ...withChange];
        }
        if (poolB.length === 0) {
            const boundaryPositions = [0.1, 0.25, 0.5, 0.75, 0.9];
            poolB = pickByRelativePosition(sorted, boundaryPositions);
        }
        poolB = poolB.filter((c, i, arr) => arr.findIndex(x => x.clip_id === c.clip_id) === i);
        if (poolB.length > poolSizes.signal) poolB = pickByTemporalSpread(poolB, poolSizes.signal);
        trace.pool_b = poolB.map(c => c.clip_id);

        let poolC = [];
        if (phaseId === 'CalotTriangleDissection') {
            const positions = [0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.9];
            poolC = pickByRelativePosition(sorted, positions);
        } else {
            const positions = [0.1, 0.3, 0.5, 0.7, 0.9];
            poolC = pickByRelativePosition(sorted, positions);
        }
        poolC = poolC.filter((c, i, arr) => arr.findIndex(x => x.clip_id === c.clip_id) === i);
        if (poolC.length > poolSizes.heuristic) poolC = pickByTemporalSpread(poolC, poolSizes.heuristic);
        trace.pool_c = poolC.map(c => c.clip_id);

        const riskSeeds = sorted.filter(c => c._is_risk_seed === true);
        const merged = [];
        const seenIds = new Set();
        const seenT = new Set();
        for (const c of riskSeeds) {
            if (c && !seenIds.has(c.clip_id)) {
                merged.push({ clip: c, priority: 0 });
                seenIds.add(c.clip_id);
                seenT.add(Math.round((c.t_center ?? 0) / dedupWindow) * dedupWindow);
            }
        }
        const addWithDedup = (c, priority) => {
            if (!c || seenIds.has(c.clip_id)) return;
            if (c._is_risk_seed) { merged.push({ clip: c, priority: 0 }); seenIds.add(c.clip_id); return; }
            const tc = Math.round((c.t_center ?? 0) / dedupWindow) * dedupWindow;
            if (seenT.has(tc)) { trace.dedup_dropped++; return; }
            seenIds.add(c.clip_id);
            seenT.add(tc);
            merged.push({ clip: c, priority });
        };
        for (const c of poolC) addWithDedup(c, 3);
        for (const c of poolB) addWithDedup(c, 2);
        for (const c of poolA) addWithDedup(c, 1);

        trace.from_pool_a = merged.filter(m => m.priority === 1).length;
        trace.from_pool_b = merged.filter(m => m.priority === 2).length;
        trace.from_pool_c = merged.filter(m => m.priority === 3).length;

        trace.clip_id_to_pool = {};
        const poolLabel = { 1: 'A', 2: 'B', 3: 'C' };
        for (const m of merged) {
            if (m.clip?.clip_id) trace.clip_id_to_pool[m.clip.clip_id] = poolLabel[m.priority] || 'A';
        }

        let result = merged.map(m => m.clip || m).filter(Boolean).sort((a, b) => (a.t_center || 0) - (b.t_center || 0));

        if (result.length > targetCount) {
            const toDrop = result.length - targetCount;
            const riskIds = new Set(riskSeeds.map(c => c.clip_id));
            const droppable = result.filter(c => !riskIds.has(c.clip_id));
            const byPriority = droppable.map(c => ({ c, p: merged.find(m => (m.clip || m)?.clip_id === c.clip_id)?.priority ?? 1 }));
            byPriority.sort((a, b) => b.p - a.p);
            const toRemove = byPriority.slice(0, Math.min(toDrop, byPriority.length)).map(x => x.c.clip_id);
            result = result.filter(x => !toRemove.includes(x.clip_id));
        } else if (result.length < targetCount) {
            const missing = targetCount - result.length;
            const resultIds = new Set(result.map(c => c.clip_id));
            const fillFromA = poolA.filter(c => !resultIds.has(c.clip_id));
            for (let i = 0; i < Math.min(missing, fillFromA.length); i++) {
                result.push(fillFromA[i]);
                resultIds.add(fillFromA[i].clip_id);
            }
            result.sort((a, b) => (a.t_center || 0) - (b.t_center || 0));
        }

        for (const c of result) {
            const seg = segmentForClip(c);
            trace.segment_coverage[seg] = (trace.segment_coverage[seg] || 0) + 1;
        }

        const segments = ['early', 'mid', 'late', 'pre_final'];
        for (const seg of segments) {
            if ((trace.segment_coverage[seg] || 0) === 0) {
                const needT = seg === 'early' ? startT + span * 0.125 : seg === 'mid' ? startT + span * 0.375 : seg === 'late' ? startT + span * 0.625 : startT + span * 0.875;
                const closest = sorted.reduce((best, c) => {
                    const d = Math.abs((c.t_center ?? 0) - needT);
                    return d < best.d ? { c, d } : best;
                }, { c: null, d: Infinity });
                if (closest.c && !result.some(r => r.clip_id === closest.c.clip_id)) {
                    result.push(closest.c);
                    if (closest.c.clip_id && !trace.clip_id_to_pool[closest.c.clip_id]) trace.clip_id_to_pool[closest.c.clip_id] = 'A';
                    trace.segment_coverage[seg] = 1;
                }
            }
        }
        result.sort((a, b) => (a.t_center || 0) - (b.t_center || 0));
        trace.final_count = result.length;
        return { clips: result, trace };
    }

    let _lastTrace = null;

    function init() {
        if (typeof global.PhaseKeyClipSelector === 'undefined') {
            console.warn('[VLM Selector Adapter] PhaseKeyClipSelector not loaded');
            return false;
        }
        global.PhaseKeyClipSelector.setSelectorAnalyzer(async (opts) => {
            const out = await selectWithRealVLM(opts);
            _lastTrace = out.trace || null;
            return out.selected || [];
        });
        console.log('[VLM Selector Adapter] Real VLM selector registered (coverage-floor, adaptive count, gap rule)');
        return true;
    }

    global.VLMKeyClipSelectorAdapter = {
        init,
        selectWithRealVLM,
        selectCTDKeyClips,
        getFramePerClip,
        mapToSelectedClips,
        prefilterCandidates,
        prefilterCandidatesHybrid,
        getAnchorDisplayRole,
        getMaxKeyClips,
        MAX_CANDIDATES_FOR_VLM,
        getLastTrace: () => _lastTrace,
        clearLastTrace: () => { _lastTrace = null; }
    };
})(typeof window !== 'undefined' ? window : globalThis);
