/**
 * Finding-driven Evidence Selector
 * Explicit linkage: evidence_id, supports_finding_id, supports_objective_dimension
 * Semantic buckets: exposure/progression/safety/final (CTD); state/process/risk/result (others)
 * Multi-frame evidence chains for sustained events
 * @module FindingDrivenEvidenceSelector
 */

(function (global) {
    'use strict';

    /** Keep only the most critical frames (metrics + risk); aligned with training report density */
    const MAX_EVIDENCE = 8;
    const T_DEDUPE = 1.0;
    /** Same finding type within this many seconds → one evidence item (reduces duplicate CVS negatives) */
    const T_DEDUPE_SAME_TYPE = 25;

    /**
     * CTD: CVS "not achieved" style findings on path clips should not drive negative evidence cards;
     * only dedicated final-15s judgment clips should surface those as CVS-final negatives.
     */
    function isCvsTerminalNegativeFindingType(typeStr) {
        const t = (typeStr || '').toLowerCase();
        if (/cvs_not_achieved|cvs_not achieved/.test(t)) return true;
        if (t.includes('cvs_not_achieved_ambiguous')) return true;
        if (t.includes('incomplete_clearance') && t.includes('cvs')) return true;
        if (t.includes('exposure_insufficient_for_safe_confirmation')) return true;
        return false;
    }

    function shouldSkipFindingForEvidence(phaseId, finding, selectedClips) {
        if (phaseId !== 'CalotTriangleDissection' || !finding) return false;
        let isFinal = finding._is_final_cvs_clip === true;
        if (!isFinal) {
            const clipId = finding.clip_id || '';
            const idx = selectedClips.findIndex(sc => sc.clip?.clip_id === clipId);
            isFinal = idx >= 0 && !!selectedClips[idx]?.clip?._is_final_cvs_window;
        }
        const ftype = finding.type || '';
        if (isFinal) return false;
        if (isCvsTerminalNegativeFindingType(ftype)) return true;
        return false;
    }

    function allowKeyMomentForNonFinalCTD(sc, km) {
        const role = (sc?.role || '').toLowerCase();
        const pathSafetyRoles = ['bleeding_event', 'unsafe_progression', 'risk_moment', 'persistent_ambiguity', 'stalled_dissection', 'stalled_or_ineffective', 'bleeding'];
        if (pathSafetyRoles.some(r => role.includes(r))) return true;
        const text = ((km?.reason || '') + ' ' + (km?.label || '')).toLowerCase();
        if (/bleed|blood|unsafe|risk|danger|smoke|suction|irrigation/.test(text)) return true;
        if (/cvs|critical view|not clearly|achieved|ambiguous anatomy|hepatocystic|two structure|exposure insufficient for safe|incomplete clearance/i.test(text)) return false;
        return false;
    }
    let evidenceIdCounter = 0;

    const NEGATIVE_TYPES = ['unsafe_maneuver', 'bleeding', 'bleeding_event', 'danger', 'risk_moment', 'cvs_not_achieved', 'premature_cut', 'residual_bleeding'];
    const OBJECTIVE_TYPES = ['cvs_progression', 'cvs_achieved', 'cvs_partial', 'meaningful_progress', 'result_state'];
    const CHAIN_TYPES = ['bleeding', 'sustained_bleeding', 'ambiguous_anatomy', 'delayed_control'];

    const CTD_EVIDENCE_BUCKETS = {
        exposure_evidence: ['first_structure_exposure', 'best_exposure', 'good_exposure', 'exposure_quality'],
        progression_evidence: ['cvs_progression', 'meaningful_progress', 'stalled_dissection'],
        safety_evidence: ['risk_moment', 'unsafe_progression', 'bleeding_event', 'persistent_ambiguity', 'unsafe_maneuver', 'ambiguous_anatomy'],
        final_cvs_evidence: ['final_cvs_state', 'cvs_achieved', 'cvs_partial', 'cvs_not_achieved', 'result_state']
    };
    const OTHER_EVIDENCE_BUCKETS = {
        state_setup_evidence: ['initial_state', 'first_exposure', 'visibility_setup', 'pre_clip_readiness'],
        process_evidence: ['meaningful_progress', 'clip_application', 'cut_moment', 'plane_progression', 'hemostasis_moment'],
        risk_evidence: ['risk_moment', 'bleeding', 'unsafe', 'contamination_risk', 'residual_bleeding', 'ineffective_pull'],
        final_result_evidence: ['result_state', 'cvs_achieved', 'packaging_complete', 'cleaning_complete']
    };

    function nextEvidenceId() {
        return `ev_${++evidenceIdCounter}`;
    }

    function importanceRank(item, selectedClips) {
        let score = 0.5;
        const type = (item.supports_finding_type || '').toLowerCase();
        const dim = (item.supports_objective_dimension || '').toLowerCase();
        const eb = (item.evidence_bucket || '').toLowerCase();
        if (NEGATIVE_TYPES.some(n => type.includes(n))) score += 0.4;
        if (OBJECTIVE_TYPES.some(o => type.includes(o))) score += 0.2;
        if (dim.includes('cvs')) score += 0.2;
        if (item.evidence_type === 'negative') score += 0.2;
        if (eb === 'final_cvs_evidence') score += 0.28;
        if (eb === 'safety_evidence') score += 0.18;
        if (eb === 'exposure_evidence') score += 0.1;
        if (eb === 'risk_evidence') score += 0.2;
        if (selectedClips && item.clip_id) {
            const idx = selectedClips.findIndex(sc => sc.clip?.clip_id === item.clip_id);
            if (idx >= 0 && selectedClips[idx]?.clip?._is_final_cvs_window) score += 0.18;
        }
        return Math.min(1, score);
    }

    /**
     * Prefer diversity: one strong frame per semantic bucket (CVS / safety / exposure / progression)
     * before filling remaining slots by global rank — avoids 8 near-duplicate exposure frames.
     */
    function pickDiverseTop(sortedItems, maxEvidence, phaseId, selectedClips) {
        if (sortedItems.length <= maxEvidence) return sortedItems.slice();
        const out = [];
        const used = new Set();
        const bucketOrder = phaseId === 'CalotTriangleDissection'
            ? ['final_cvs_evidence', 'safety_evidence', 'exposure_evidence', 'progression_evidence']
            : ['risk_evidence', 'final_result_evidence', 'state_setup_evidence', 'process_evidence'];

        for (const bucket of bucketOrder) {
            if (out.length >= maxEvidence) break;
            const pick = sortedItems.find(it => !used.has(it.evidence_id) && (it.evidence_bucket || '') === bucket);
            if (pick) {
                out.push(pick);
                used.add(pick.evidence_id);
            }
        }
        if (phaseId === 'CalotTriangleDissection' && out.length < maxEvidence) {
            const risk = sortedItems.find(it => !used.has(it.evidence_id) &&
                (it.evidence_type === 'negative' || NEGATIVE_TYPES.some(n => (it.supports_finding_type || '').toLowerCase().includes(n))));
            if (risk) {
                out.push(risk);
                used.add(risk.evidence_id);
            }
        }
        for (const it of sortedItems) {
            if (out.length >= maxEvidence) break;
            if (!used.has(it.evidence_id)) {
                out.push(it);
                used.add(it.evidence_id);
            }
        }
        out.sort((a, b) => importanceRank(b, selectedClips) - importanceRank(a, selectedClips) || a.timestamp - b.timestamp);
        return out;
    }

    function getEvidenceBucket(phaseId, findingType, clipRole) {
        const t = (findingType || '').toLowerCase();
        const r = (clipRole || '').toLowerCase();
        const isCTD = phaseId === 'CalotTriangleDissection';
        const buckets = isCTD ? CTD_EVIDENCE_BUCKETS : OTHER_EVIDENCE_BUCKETS;
        for (const [bucket, keywords] of Object.entries(buckets)) {
            if (keywords.some(k => t.includes(k) || r.includes(k))) return bucket;
        }
        return isCTD ? 'final_cvs_evidence' : 'final_result_evidence';
    }

    function addEvidenceItem(items, seenT, opts) {
        const {
            phaseId,
            clipId,
            timestamp,
            evidenceType,
            supportsFindingId,
            supportsFindingType,
            supportsObjectiveDimension,
            reason,
            importance,
            chainId,
            evidenceBucket
        } = opts;
        if (timestamp == null || isNaN(timestamp)) return;
        const key = Math.floor(timestamp / T_DEDUPE) * T_DEDUPE;
        if (seenT.has(key)) return;
        const bucket = evidenceBucket || getEvidenceBucket(phaseId, supportsFindingType);
        items.push({
            evidence_id: nextEvidenceId(),
            phase_id: phaseId,
            clip_id: clipId || '',
            timestamp,
            evidence_type: evidenceType,
            supports_finding_id: supportsFindingId || '',
            supports_finding_type: supportsFindingType || 'general',
            supports_finding: supportsFindingType || 'general',
            supports_objective_dimension: supportsObjectiveDimension || 'general',
            evidence_bucket: bucket,
            reason: (reason || '').slice(0, 120),
            importance: importance ?? 0.7,
            chain_id: chainId || null
        });
        seenT.add(key);
    }

    /**
     * Build multi-frame evidence chain for sustained events
     */
    function buildEvidenceChain(clipAnalyses, selectedClips, phaseId, finding, chainType) {
        const timestamps = [];
        for (let i = 0; i < clipAnalyses.length; i++) {
            const ca = clipAnalyses[i];
            const sc = selectedClips[i];
            if (!ca || !sc) continue;
            for (const km of ca.recommended_evidence_frames || ca.key_moments || []) {
                const t = km.timestamp ?? km.t;
                const label = (km.label || '').toLowerCase();
                const reason = (km.reason || '').toLowerCase();
                const matches = (chainType === 'bleeding' && /bleed|blood/.test(label + reason)) ||
                    (chainType === 'ambiguous_anatomy' && /ambiguous|unclear|obscur/.test(reason));
                if (matches) timestamps.push({ t, clipId: ca.clip_id, reason: km.reason });
            }
        }
        if (timestamps.length < 2) return null;
        timestamps.sort((a, b) => a.t - b.t);
        return timestamps.slice(0, 4);
    }

    function selectEvidence(phaseAssessment, selectedClips, clipAnalyses, phaseId, maxEvidence = MAX_EVIDENCE) {
        const items = [];
        const seenT = new Set();
        const seenTypeTime = new Map();

        const debug = typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);
        if (debug) console.log('[VLM Evidence] 输入:', { findings: phaseAssessment.findings?.length, clips: selectedClips?.length });

        for (const f of phaseAssessment.findings || []) {
            if (shouldSkipFindingForEvidence(phaseId, f, selectedClips)) continue;
            const severity = (f.severity || '').toLowerCase();
            const type = (f.type || '').toLowerCase();
            const evidenceType = severity === 'high' || NEGATIVE_TYPES.some(n => type.includes(n)) ? 'negative' : 'positive';
            const imp = severity === 'high' ? 0.95 : severity === 'moderate' ? 0.8 : 0.6;
            const clipId = f.clip_id || '';
            let ts = null;
            const idx = selectedClips.findIndex(sc => sc.clip?.clip_id === clipId);
            const ca = clipAnalyses[idx];
            const clip = selectedClips[idx];
            if (clip?.clip) ts = clip.clip.t_center;
            if (ca?.recommended_evidence_timestamps?.[0]) ts = ca.recommended_evidence_timestamps[0];
            if (ca?.recommended_evidence_frames?.[0]) ts = ca.recommended_evidence_frames[0].timestamp ?? ca.recommended_evidence_frames[0].t;
            if (ca?.key_moments?.[0]) ts = ca.key_moments[0].timestamp ?? ca.key_moments[0].t;

            const needsChain = CHAIN_TYPES.some(c => type.includes(c));
            let chainId = null;
            if (needsChain) {
                const chain = buildEvidenceChain(clipAnalyses, selectedClips, phaseId, f, type.includes('bleeding') ? 'bleeding' : 'ambiguous_anatomy');
                if (chain && chain.length >= 2) {
                    chainId = `chain_${f.id || type}`;
                    for (let j = 0; j < Math.min(2, chain.length); j++) {
                        addEvidenceItem(items, seenT, {
                            phaseId,
                            clipId: chain[j].clipId,
                            timestamp: chain[j].t,
                            evidenceType,
                            supportsFindingId: f.id,
                            supportsFindingType: f.type,
                            supportsObjectiveDimension: f.objective_dimension || 'general',
                            reason: chain[j].reason || `Frame ${j + 1} of sustained event`,
                            importance: imp - j * 0.05,
                            chainId
                        });
                    }
                    continue;
                }
            }

            const tKey = `${(f.type || '').toLowerCase()}_${Math.floor((ts ?? 0) / T_DEDUPE_SAME_TYPE)}`;
            if (seenTypeTime.has(tKey)) continue;
            seenTypeTime.set(tKey, true);

            addEvidenceItem(items, seenT, {
                phaseId,
                clipId,
                timestamp: ts ?? 0,
                evidenceType,
                supportsFindingId: f.id,
                supportsFindingType: f.type,
                supportsObjectiveDimension: f.objective_dimension || 'general',
                reason: f.description || '',
                importance: imp
            });
        }

        for (let i = 0; i < clipAnalyses.length; i++) {
            const ca = clipAnalyses[i];
            const sc = selectedClips[i];
            const clipId = ca?.clip_id || sc?.clip?.clip_id || '';
            const isFinalClip = !!sc?.clip?._is_final_cvs_window;
            const rawKms = ca?.recommended_evidence_frames || ca?.key_moments || [];
            const kms = isFinalClip ? rawKms.slice(0, 2) : rawKms.slice(0, 1);
            for (const km of kms) {
                if (phaseId === 'CalotTriangleDissection' && !isFinalClip && !allowKeyMomentForNonFinalCTD(sc, km)) continue;
                const t = km.timestamp ?? km.t;
                const reason = km.reason || km.label || 'Key moment';
                const label = (km.label || '').toLowerCase();
                let evidenceType = 'transition';
                if (/bleed|risk|danger|unsafe/.test(label) || /bleed|risk/.test(reason)) evidenceType = 'negative';
                else if (/exposure|cvs|achieved/.test(label)) evidenceType = 'positive';

                const findingForKm = (phaseAssessment.findings || []).find(f =>
                    (f.clip_id === clipId || f.clip_id === ca?.clip_id) && (f.objective_dimension || '').toLowerCase().includes((label || reason).slice(0, 20))
                );
                addEvidenceItem(items, seenT, {
                    phaseId,
                    clipId,
                    timestamp: t,
                    evidenceType,
                    supportsFindingId: findingForKm?.id,
                    supportsFindingType: label || 'key_moment',
                    supportsObjectiveDimension: findingForKm?.objective_dimension || 'general',
                    reason,
                    importance: 0.7
                });
            }
        }

        items.sort((a, b) => {
            const ia = importanceRank(a, selectedClips);
            const ib = importanceRank(b, selectedClips);
            if (ib !== ia) return ib - ia;
            return a.timestamp - b.timestamp;
        });

        let result = pickDiverseTop(items, maxEvidence, phaseId, selectedClips);
        const cvsStatus = phaseAssessment.cvs_assessment?.status || phaseAssessment.cvs_assessment?.overall_status;
        if (phaseId === 'CalotTriangleDissection' && (cvsStatus === 'partial' || cvsStatus === 'not_achieved')) {
            const hasExplanatory = result.some(e => {
                const b = e.evidence_bucket || '';
                return b === 'safety_evidence' || b === 'progression_evidence' || (b === 'final_cvs_evidence' && /not_achieved|partial|ambiguous/.test((e.supports_finding_type || '').toLowerCase()));
            });
            if (!hasExplanatory && items.length > result.length) {
                const explanatory = items.find(e => {
                    const b = e.evidence_bucket || '';
                    return (b === 'safety_evidence' || b === 'progression_evidence') && !result.some(r => r.evidence_id === e.evidence_id);
                });
                if (explanatory) {
                    result = [...result.slice(0, -1), explanatory];
                    result.sort((a, b) => importanceRank(b, selectedClips) - importanceRank(a, selectedClips) || a.timestamp - b.timestamp);
                }
            }
        }

        if (debug) console.log('[VLM Evidence] 输出:', result.length, '条 (buckets:', [...new Set(result.map(e => e.evidence_bucket))].join(', ') + ')');
        return result;
    }

    function selectEvidenceForCase(phaseAssessments, allSelectedClips, allClipAnalyses, maxEvidence = MAX_EVIDENCE) {
        const all = [];
        for (let p = 0; p < phaseAssessments.length; p++) {
            const pa = phaseAssessments[p];
            const clips = allSelectedClips[p] || [];
            const analyses = allClipAnalyses[p] || [];
            const phaseMax = Math.ceil(maxEvidence / Math.max(1, phaseAssessments.length));
            all.push(...selectEvidence(pa, clips, analyses, pa.phase_id, phaseMax));
        }
        all.sort((a, b) => {
            const ia = importanceRank(a, null);
            const ib = importanceRank(b, null);
            if (ib !== ia) return ib - ia;
            return a.timestamp - b.timestamp;
        });
        const seen = new Set();
        return all.filter(e => {
            const k = `${e.phase_id}_${Math.floor(e.timestamp / T_DEDUPE)}`;
            if (seen.has(k)) return false;
            seen.add(k);
            return true;
        }).slice(0, maxEvidence);
    }

    global.FindingDrivenEvidenceSelector = {
        selectEvidence,
        selectEvidenceForCase,
        MAX_EVIDENCE,
        buildEvidenceChain
    };
})(typeof window !== 'undefined' ? window : globalThis);
