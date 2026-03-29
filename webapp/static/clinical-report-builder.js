/**
 * Clinical surgical assessment report payload (dimension-organized, not raw finding dumps).
 * Used by training report HTML when PhaseObjectives / VLM data are available.
 * @module ClinicalReportBuilder
 */
(function (global) {
    'use strict';

    function scoreToPct(score) {
        const n = Number(score);
        if (!Number.isFinite(n)) return null;
        return Math.round((n / 5) * 100);
    }

    function ratingLabel5(score) {
        const n = Number(score);
        if (!Number.isFinite(n)) return 'N/A';
        if (n >= 4.5) return 'Excellent';
        if (n >= 3.5) return 'Adequate';
        if (n >= 2.5) return 'Limited';
        return 'Poor';
    }

    /**
     * 腹腔镜视野在真实手术中很少「演播室级」清晰；略放宽档位，避免与常见烟雾/薄血膜等正常限制过度对齐为 Poor/Limited。
     */
    function ratingLabelVisibility(score) {
        const n = Number(score);
        if (!Number.isFinite(n)) return 'N/A';
        if (n >= 4.25) return 'Excellent';
        if (n >= 3.0) return 'Adequate';
        if (n >= 2.0) return 'Limited';
        return 'Poor';
    }

    function safetyBand(score, pathRel) {
        const pr = (pathRel || '').toLowerCase();
        if (pr === 'unsafe') return 'Unsafe';
        if (pr === 'borderline') return 'Borderline';
        if (Number(score) <= 2) return 'Unsafe';
        if (Number(score) <= 3) return 'Borderline';
        return 'Safe';
    }

    function efficiencyLabel(effScore) {
        const n = Number(effScore);
        if (!Number.isFinite(n)) return 'Acceptable';
        if (n >= 4) return 'Efficient';
        if (n >= 3) return 'Acceptable';
        if (n >= 2) return 'Delayed';
        return 'Ineffective';
    }

    function readinessToProceed(cvs, pathRel, objStatus) {
        const pr = (pathRel || '').toLowerCase();
        const cs = (cvs || '').toLowerCase();
        const os = (objStatus || '').toLowerCase();
        if (pr === 'unsafe' || os === 'not_achieved') return 'Not safe to proceed';
        if (cs === 'not_achieved' || pr === 'borderline') return 'Caution';
        if (cs === 'partial' && pr === 'safe') return 'Caution';
        if (cs === 'achieved' && pr === 'safe') return 'Safe to proceed';
        return 'Caution';
    }

    /** Report payload uses `timestamp`; raw phase evidence may use `ts`. */
    function evidenceTime(e) {
        if (!e) return NaN;
        const t = e.timestamp != null ? e.timestamp : e.ts;
        const n = Number(t);
        return Number.isFinite(n) ? n : NaN;
    }

    function formatTimeSec(t) {
        if (!Number.isFinite(t)) return '';
        const m = Math.floor(t / 60);
        const s = Math.floor(t % 60);
        return m + ':' + String(s).padStart(2, '0');
    }

    function loadPhaseFindings(phaseData) {
        const raw = phaseData.assessment?.findings || [];
        if (!Array.isArray(raw)) return [];
        return raw
            .filter((f) => f && String(f.type || '').toLowerCase() !== 'no_specific_finding')
            .map((f) => ({
                ...f,
                source_clip_id: f.source_clip_id || f.clip_id || '',
                clip_t_center: f.clip_t_center != null ? Number(f.clip_t_center) : undefined
            }));
    }

    function findingTime(f) {
        if (!f) return NaN;
        if (f.evidence_frame != null) {
            const e = Number(f.evidence_frame);
            if (Number.isFinite(e)) return e;
        }
        const a = f.timestamp != null ? Number(f.timestamp) : NaN;
        if (Number.isFinite(a)) return a;
        const b = f.clip_t_center != null ? Number(f.clip_t_center) : NaN;
        return Number.isFinite(b) ? b : NaN;
    }

    function severityWeight(sev) {
        const s = String(sev || '').toLowerCase();
        if (s === 'high') return 3;
        if (s === 'moderate') return 2;
        if (s === 'low') return 1;
        return 0.6;
    }

    function severityRank(sev) {
        return severityWeight(sev);
    }

    function isNegativeFinding(f) {
        if (f && f.polarity === 'negative') return true;
        if (f && f.polarity === 'positive') return false;
        const t = ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
        const sev = String(f.severity || '').toLowerCase();
        if (/cvs_not_achieved|bleeding_event|unsafe_maneuver|unsafe_progression|risk_moment|persistent_ambiguity|ambiguous_anatomy|stalled|stall|bleeding_complication|premature|exposure_insufficient/.test(t)) return true;
        if (sev === 'high' && /bleed|unsafe|risk|ambiguous|obscur|not achieved|insufficient|incomplete/.test(t)) return true;
        if (sev === 'moderate' && /bleed|unsafe|risk|ambiguous|obscur/.test(t)) return true;
        return false;
    }

    /** Strength 行：不得含明显否定/风险措辞（与 isNegativeFinding 互补） */
    function isStrengthWording(f) {
        if (!f || isNegativeFinding(f)) return false;
        const d = ((f.description || '') + ' ' + (f.type || '')).toLowerCase();
        if (
            /insufficient|not fully visible|still obscured|making cvs achievement uncertain|obscuring the view|obscuring the view of critical|unsafe|ambiguous with unclear|not clearly defined|cannot confirm only two|cannot confirm the critical|difficult to confirm cvs|bleeding is present, obscur/.test(
                d
            )
        ) {
            return false;
        }
        return true;
    }

    function isPositiveFinding(f) {
        return !isNegativeFinding(f);
    }

    function findingKey(f) {
        if (!f) return '';
        if (f.id != null) return String(f.id);
        return `fk_${f.source_clip_id || 'na'}_${(f.type || 't').replace(/\s+/g, '_')}_${findingTime(f)}`;
    }

    function enrichEvidenceRow(e) {
        if (!e) return null;
        const out = { ...e };
        const t = evidenceTime(out);
        if (Number.isFinite(t)) {
            if (out.timestamp == null) out.timestamp = t;
            if (out.ts == null) out.ts = t;
            if (!out.timestamp_display) out.timestamp_display = formatTimeSec(t);
        }
        return out;
    }

    /** 报告只展示与 VLM 同源的截帧证据（data URL / URL）；无图则视为无效证据行。 */
    function evidenceHasRenderableImage(ev) {
        if (!ev) return false;
        const img = ev.image_data;
        if (img == null) return false;
        const s = typeof img === 'string' ? img : '';
        return s.length > 80 && (s.startsWith('data:image') || s.startsWith('http') || s.startsWith('/'));
    }

    /**
     * Map a finding to a pre-rendered evidence row by evidence_frame (nearest timestamp), deterministic.
     * Optional id match only when frame tie or missing time (backward compatibility).
     * Only rows with real image_data are valid (analysis is image-grounded).
     */
    function resolveEvidenceAtFrame(f, evidenceList) {
        if (!f || !evidenceList || !evidenceList.length) return null;
        const tTarget = findingTime(f);
        let best = null;
        let bestD = Infinity;
        if (Number.isFinite(tTarget)) {
            for (let i = 0; i < evidenceList.length; i++) {
                const ev = evidenceList[i];
                if (!evidenceHasRenderableImage(ev)) continue;
                const t = evidenceTime(ev);
                if (!Number.isFinite(t)) continue;
                const d = Math.abs(t - tTarget);
                if (d < bestD) {
                    bestD = d;
                    best = ev;
                }
            }
            if (best) return enrichEvidenceRow(best);
        }
        const id = f.id != null ? String(f.id) : findingKey(f);
        if (id) {
            const direct = evidenceList.find((ev) => {
                if (!evidenceHasRenderableImage(ev)) return false;
                const sid = ev.supports_finding_id != null ? String(ev.supports_finding_id) : '';
                const fid = ev.finding_id != null ? String(ev.finding_id) : '';
                return (sid && sid === id) || (fid && fid === id);
            });
            if (direct) return enrichEvidenceRow(direct);
        }
        return null;
    }

    function findingBelongsDomain(f, domain, finalStart, end) {
        const type = ((f.type || '') + ' ' + (f.objective_dimension || '')).toLowerCase();
        const desc = (f.description || '').toLowerCase();
        const blob = type + ' ' + desc;
        const t = findingTime(f);
        const inFinal = Number.isFinite(t) && t >= finalStart && t <= end;
        const isFinalClip = !!f._is_final_cvs_clip;

        if (domain === 'final_cvs') {
            if (isFinalClip) return true;
            if (inFinal && /cvs_|critical view|final|result_state|hepatocystic/.test(blob)) return true;
            return false;
        }
        if (isFinalClip && domain !== 'final_cvs') return false;

        if (domain === 'exposure' || domain === 'exposure_visibility') {
            if (/exposure_insufficient|good_exposure_progression|exposure|retract|field|irrigation|retraction|calot|triangle setup|working space/.test(blob)) return true;
            if (domain === 'exposure_visibility' && /visibility|smoke|view|suction|bleed.*obscur|obscur.*view/.test(blob)) return true;
            return false;
        }
        if (domain === 'visibility') {
            if (/visibility|smoke|blood|obscur|glare|fluid|suction|irrigation|view|bleed.*obscur|obscur.*view/.test(blob)) return true;
            if (f.objective_dimension && String(f.objective_dimension).toLowerCase().includes('visibility')) return true;
            return false;
        }
        if (domain === 'anatomical_clarity') {
            if (/anatom|duct|artery|cystic|triangle|calot|dissection|clearance|plane|ambiguous|structure/.test(blob)) return true;
            if (f.objective_dimension && /anatom|structure|dissection/i.test(f.objective_dimension)) return true;
            return false;
        }
        if (domain === 'safety') {
            if (/unsafe|bleeding_event|risk|danger|proximity|injury|hemorrh|control|hemostasis|thermal|energy/.test(blob)) return true;
            if (f.objective_dimension && /safety|risk/i.test(f.objective_dimension)) return true;
            return false;
        }
        if (domain === 'efficiency') {
            if (/progress|stall|stuck|delay|efficien|repetition|ineffective|pace/.test(blob)) return true;
            if (f.objective_dimension && /efficien|progress/i.test(f.objective_dimension)) return true;
            return false;
        }
        return false;
    }

    function sortFindingsBySeverity(findings, preferNegative) {
        const arr = [...findings];
        arr.sort((a, b) => {
            const negA = isNegativeFinding(a) ? 1 : 0;
            const negB = isNegativeFinding(b) ? 1 : 0;
            if (preferNegative && negA !== negB) return negB - negA;
            return severityRank(b.severity) - severityRank(a.severity);
        });
        return arr;
    }

    function pickPairForDomain(domain, candidates, evidenceList, usedFindingIds, preferNegFirst) {
        const posPool = sortFindingsBySeverity(candidates.filter(isPositiveFinding), false);
        const negPool = sortFindingsBySeverity(candidates.filter(isNegativeFinding), true);
        let positive = null;
        let negative = null;
        const take = (f) => {
            if (!f) return null;
            const k = findingKey(f);
            if (!k || usedFindingIds.has(k)) return null;
            const ev = resolveEvidenceAtFrame(f, evidenceList);
            if (!ev || !evidenceHasRenderableImage(ev)) return null;
            usedFindingIds.add(k);
            return ev;
        };
        const takeFirstMatch = (pool) => {
            for (const f of pool) {
                const r = take(f);
                if (r) return r;
            }
            return null;
        };
        if (preferNegFirst) {
            negative = takeFirstMatch(negPool);
            positive = takeFirstMatch(posPool);
        } else {
            positive = takeFirstMatch(posPool);
            negative = takeFirstMatch(negPool);
        }
        if (!negative && negPool.length) {
            negative = takeFirstMatch(negPool.filter((f) => !usedFindingIds.has(findingKey(f))));
        }
        if (!positive && posPool.length) {
            positive = takeFirstMatch(posPool.filter((f) => !usedFindingIds.has(findingKey(f))));
        }
        return { positive, negative };
    }

    function evidenceRowsMatch(a, b) {
        if (!a || !b) return false;
        if (a === b) return true;
        const sa = a.supports_finding_id != null ? String(a.supports_finding_id) : '';
        const sb = b.supports_finding_id != null ? String(b.supports_finding_id) : '';
        if (sa && sb && sa === sb) return true;
        const ta = evidenceTime(a);
        const tb = evidenceTime(b);
        return Number.isFinite(ta) && Number.isFinite(tb) && Math.abs(ta - tb) < 0.75;
    }

    function evidenceRowIndex(ev, evidenceList) {
        if (!ev || !evidenceList) return -1;
        for (let i = 0; i < evidenceList.length; i++) {
            if (evidenceRowsMatch(evidenceList[i], ev)) return i;
        }
        return -1;
    }

    function annotateEvidenceDisplay(ev, evidenceList) {
        if (!ev) return null;
        const idx = evidenceRowIndex(ev, evidenceList);
        const id = idx >= 0 ? 'E' + (idx + 1) : null;
        const t = formatTimeSec(evidenceTime(ev));
        const raw = String(ev.rationale || '').replace(/^[E][0-9]+\s*\([^)]+\):\s*/i, '').trim();
        const rationale = id && t ? `${id} (${t}): ${raw}` : raw || ev.rationale || '';
        return { ...ev, evidence_id: id, rationale };
    }

    function getEvidenceIdForFinding(f, evidenceList) {
        const ev = resolveEvidenceAtFrame(f, evidenceList);
        if (!ev) return null;
        const idx = evidenceRowIndex(ev, evidenceList);
        return idx >= 0 ? 'E' + (idx + 1) : null;
    }

    /** One narrative line per finding (strengths/deficits lists may contain several E#). */
    function sentenceFromFinding(f) {
        if (!f) return '';
        const raw = String(f.description || f.type || '').replace(/\s+/g, ' ').trim();
        if (!raw) return '';
        const parts = raw.split(/(?<=[.!?])\s+/).map((x) => x.trim()).filter(Boolean);
        const one = parts[0] || raw;
        return one.slice(0, 220);
    }

    function clinicalDeficitLines(pickedNegFindings, evidenceList) {
        const lines = [];
        for (const f of pickedNegFindings) {
            const eid = getEvidenceIdForFinding(f, evidenceList);
            const raw = sentenceFromFinding(f);
            const suffix = eid ? ` [${eid}]` : '';
            lines.push((raw || String(f.type || '').trim()) + suffix);
        }
        return lines;
    }

    function dedupeSentences(text) {
        const s = String(text || '').trim();
        if (!s) return '';
        const parts = s.split(/(?<=[.!?])\s+/).map((x) => x.trim()).filter(Boolean);
        const seen = new Set();
        const out = [];
        for (const p of parts) {
            const k = p.slice(0, 72).toLowerCase();
            if (seen.has(k)) continue;
            seen.add(k);
            out.push(p);
        }
        return out.join(' ');
    }

    function whyBelowExplanatory(domain, negFindings, scores, cvsStatus) {
        const blob = negFindings.map((f) => (f.description || '') + ' ' + (f.type || '')).join(' ').toLowerCase();
        if (domain === 'final_cvs') {
            if (/bleed|blood|obscur|smoke/.test(blob) && /partial|incomplete|triangle|hepatocystic|clearance/.test(blob)) {
                return 'Concurrent bleeding and incomplete triangle clearance degrade the visual conditions needed for the two-structure rule; definitive CVS confirmation therefore remains unreliable despite focal views of anatomy.';
            }
            if (/bleed|obscur|hemorrh/.test(blob)) {
                return 'Recurrent or persistent bleeding reduces the stable, blood-free view required to confirm duct and artery relationships before clipping.';
            }
            if (/ambiguous|unclear|not_achieved|not achieved/.test(blob)) {
                return 'Residual ambiguity in structure identity prevents upgrading CVS beyond a partial grade until relationships are unequivocal.';
            }
            return 'The final judgment window does not consistently demonstrate full CVS criteria relative to phase objectives and cited frames.';
        }
        if (domain === 'exposure' || domain === 'exposure_visibility') {
            if (/bleed|obscur|smoke|suction|hemorrh/.test(blob)) {
                return 'Laparoscopic views are rarely perfectly clear: expected smoke, fluid film, or focal bleeding can transiently limit the working perspective. Here, those routine field limits occasionally interrupted continuous wide-angle confirmation, even when focal views still allowed partial structure assessment.';
            }
            return 'The operative view was intermittently suboptimal for continuous structure confirmation—common in dissection—without implying that brief haze alone precluded all focal identification.';
        }
        if (domain === 'visibility') {
            if (/bleed|obscur|smoke|suction|hemorrh|fluid/.test(blob)) {
                return 'Image clarity (smoke, fluid film, or focal blood on the lens) intermittently reduced the quality of the video signal for continuous assessment.';
            }
            return 'The video picture was sometimes suboptimal for sustained confirmation—typical in laparoscopy when suction–irrigation and lens management compete with dissection.';
        }
        if (domain === 'anatomical_clarity') {
            return 'Duct–artery–triangle relationships are not held in continuous, unambiguous view; dissection progress outpaces unequivocal identification.';
        }
        if (domain === 'safety') {
            if (/unsafe|proximity|risk|bleed/.test(blob)) {
                return 'Instrument paths and energy use occur under suboptimal visualization, increasing the chance of injury before anatomy is confirmed.';
            }
            return 'Technical control is not consistently aligned with phases of poor visualization or bleeding.';
        }
        if (domain === 'efficiency') {
            return 'Efficiency is reduced when effort is interrupted by bleeding, resets, or ambiguity, so operative work does not translate into durable structural confirmation.';
        }
        return 'See deficits and cited evidence; scores reflect the same underlying phase limitations.';
    }

    function cvsStructureScore(findings) {
        const b = findings.map((f) => (f.type || '') + ' ' + (f.description || '')).join(' ').toLowerCase();
        const structure_identified = /cystic|duct|artery|structure|identif|gall|liver|hepatocystic/.test(b) ? 1 : 0;
        const triangle_cleared = /triangle|calot|clearance|dissection|hepatocystic/.test(b) ? 1 : 0;
        const two_rule = /two|critical view|cvs_achieved|achieved|both|two-structure/.test(b) ? 1 : 0;
        return (structure_identified + triangle_cleared + two_rule) / 3;
    }

    function finalCvsCompletionPct(cvsStatus, finalFindings) {
        const s = cvsStructureScore(finalFindings);
        if ((cvsStatus || '').toLowerCase() === 'achieved') return Math.min(100, Math.max(80, Math.round(82 + s * 18)));
        if ((cvsStatus || '').toLowerCase() === 'partial') return Math.min(70, Math.max(40, Math.round(42 + s * 28)));
        return Math.min(39, Math.max(8, Math.round(10 + s * 28)));
    }

    function completionPctOtherDomain(findingsSubset, scoreFallback) {
        const fromFind = completionPctFromFindings(findingsSubset, scoreFallback);
        const fromSc = scoreToPct(scoreFallback);
        if (fromSc == null) return Math.min(92, Math.max(18, fromFind));
        return Math.min(92, Math.max(20, Math.round(0.55 * fromFind + 0.45 * fromSc)));
    }

    function fillEvidenceIfMissing(pair, candidatesPos, candidatesNeg, evidenceList, usedFk, wantPos) {
        const takeEv = (f) => {
            if (!f) return null;
            const k = findingKey(f);
            if (!k || usedFk.has(k)) return null;
            const ev = resolveEvidenceAtFrame(f, evidenceList);
            if (!ev || !evidenceHasRenderableImage(ev)) return null;
            usedFk.add(k);
            return ev;
        };
        if (wantPos && !pair.positive) {
            const f = sortFindingsBySeverity(candidatesPos.filter(isPositiveFinding), false)[0];
            if (f) pair.positive = takeEv(f);
        }
        if (!wantPos && !pair.negative) {
            const f = sortFindingsBySeverity(candidatesNeg.filter(isNegativeFinding), true)[0];
            if (f) pair.negative = takeEv(f);
        }
        return pair;
    }

    const METRIC_IDS = ['exposure', 'visibility', 'anatomical_clarity', 'safety', 'efficiency'];

    /**
     * 模型或 legacy 可能给同一条 finding 多个 metric_tags；报告里每条只归入一个附属指标，避免同一 E# 在多栏重复。
     * 优先级：安全 / 解剖 / 进展 / 画面可见度 / 暴露与空间（后者最宽，最后收底）。
     */
    const METRIC_TAG_EXCLUSIVE_PRIORITY = ['safety', 'anatomical_clarity', 'efficiency', 'visibility', 'exposure'];

    /**
     * 按 finding.type 确定性归入单一附属指标（优先于 metric_tags 的并列优先级），避免
     * exposure_insufficient + bleeding 被整段划到 visibility 导致 Exposure 栏无证据。
     */
    function primaryMetricFromFindingType(f) {
        const ft = String(f.type || '').toLowerCase();
        if (!ft) return null;
        if (/^subsidiary_exposure_/.test(ft)) return 'exposure';
        if (/^subsidiary_visibility_/.test(ft)) return 'visibility';
        if (/^subsidiary_anatomical_clarity_/.test(ft)) return 'anatomical_clarity';
        if (/^subsidiary_safety_/.test(ft)) return 'safety';
        if (/^subsidiary_progression_/.test(ft) || /^subsidiary_efficiency_/.test(ft)) return 'efficiency';
        if (/exposure_insufficient_for_safe_confirmation|good_exposure_progression|first_structure_exposure|best_exposure|clear_cvs_exposure/.test(ft)) return 'exposure';
        if (/bleeding_obscuring_assessment|bleeding_controlled|worst_visibility|initial_state/.test(ft)) return 'visibility';
        if (/unsafe_maneuver_near_structures|unsafe_progression|risk_moment/.test(ft)) return 'safety';
        if (
            /cvs_not_achieved_ambiguous_anatomy|cvs_not_achieved_incomplete_clearance|cystic_duct_clearly_seen|cystic_artery_clearly_seen|only_two_structures|cvs_achieved|cvs_partial_clearance/.test(
                ft
            )
        )
            return 'anatomical_clarity';
        if (/dissection_stalled|meaningful_progress|dissection_momentum/.test(ft)) return 'efficiency';
        return null;
    }

    function primaryMetricForFinding(f) {
        const fromType = primaryMetricFromFindingType(f);
        if (fromType) return fromType;
        const tags = normalizeMetricTags(f);
        if (!tags.length) return null;
        for (const p of METRIC_TAG_EXCLUSIVE_PRIORITY) {
            if (tags.includes(p)) return p;
        }
        return tags[0];
    }

    function inferLegacyMetricTags(f) {
        const ft = String(f.type || '').toLowerCase();
        const t = ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
        const tags = [];
        if (/best_exposure|first_structure_exposure|good_exposure|clear_cvs_exposure/.test(ft)) tags.push('exposure');
        if (/bleeding_event|bleeding_obscuring|worst_visibility|initial_state/.test(ft)) tags.push('visibility');
        if (/persistent_ambiguity|ambiguous_anatomy|cvs_not_achieved/.test(ft)) tags.push('anatomical_clarity');
        if (/unsafe_progression|unsafe_maneuver|risk_moment/.test(ft)) tags.push('safety');
        if (/cvs_progression|meaningful_progress|stalled|dissection_stalled/.test(ft)) tags.push('efficiency');
        if (/retract|working space|initial exposure|triangle exposure|calot|exposure_insufficient|good_exposure|first_structure/.test(t)) tags.push('exposure');
        if (/smoke|blood|obscur|glare|fluid|suction|irrigation|view|bleeding_obscuring|visibility|condensation/.test(t)) tags.push('visibility');
        if (/duct|artery|cystic|anatom|ambiguous|structure|clearance|dissection|hepatocystic/.test(t)) tags.push('anatomical_clarity');
        if (/unsafe|risk|proximity|l-hook|energy|hemorrh|bleeding_event|control/.test(t)) tags.push('safety');
        if (/progress|stall|stuck|delay|pace|momentum|ineffective|efficien/.test(t)) tags.push('efficiency');
        const uniq = [...new Set(tags)];
        return uniq.length ? uniq : ['visibility'];
    }

    function normalizeMetricTags(f) {
        let m = f.metric_tags;
        if (typeof m === 'string') m = [m];
        if (!Array.isArray(m) || !m.length) return inferLegacyMetricTags(f);
        const allowed = new Set(METRIC_IDS);
        const out = m.map((x) => String(x)).filter((x) => allowed.has(x));
        return out.length ? out : inferLegacyMetricTags(f);
    }

    function findingMatchesMetric(f, metricId) {
        return primaryMetricForFinding(f) === metricId;
    }

    function poolForMetric(findings, metricId, wantPositive) {
        return findings.filter((f) => {
            if (!findingMatchesMetric(f, metricId)) return false;
            return wantPositive ? !isNegativeFinding(f) : isNegativeFinding(f);
        });
    }

    function confidenceOf(f) {
        const c = f.confidence != null ? Number(f.confidence) : f.finding_confidence != null ? Number(f.finding_confidence) : NaN;
        return Number.isFinite(c) ? Math.max(0, Math.min(1, c)) : 0.55;
    }

    const ROLE_SUPPORT_HINT = {
        exposure: { best_exposure: 0.15, first_structure_exposure: 0.1, clear_cvs_exposure: 0.12 },
        visibility: { best_exposure: 0.1, cvs_progression: 0.05 },
        anatomical_clarity: { clear_cvs_exposure: 0.15, cvs_progression: 0.08 },
        safety: { best_exposure: 0.05, cvs_progression: 0.05 },
        efficiency: { cvs_progression: 0.18, meaningful_progress: 0.1, stalled_dissection: 0.14 }
    };

    function roleBoost(f, metricId) {
        const r = String(f.role || '').toLowerCase();
        const m = ROLE_SUPPORT_HINT[metricId] || {};
        return m[r] != null ? m[r] : 0;
    }

    function selectSupportAnchor(posPool, metricId) {
        if (!posPool || !posPool.length) return null;
        const scored = posPool.map((f) => ({ f, s: confidenceOf(f) + roleBoost(f, metricId) }));
        scored.sort((a, b) => b.s - a.s);
        return scored[0].f;
    }

    function selectChallengeAnchor(negPool) {
        if (!negPool || !negPool.length) return null;
        const arr = [...negPool].sort(
            (a, b) => severityRank(b.severity) - severityRank(a.severity) || confidenceOf(b) - confidenceOf(a)
        );
        return arr[0];
    }

    const MAX_NARRATIVE_FINDINGS_PER_SIDE = 4;

    function dedupeFindingsByKey(findings) {
        const seen = new Set();
        const out = [];
        for (const f of findings || []) {
            const k = findingKey(f);
            if (!k || seen.has(k)) continue;
            seen.add(k);
            out.push(f);
        }
        return out;
    }

    function collectFinalCvsStrengthFindings(finalFindings) {
        let pool = finalFindings.filter((f) => !isNegativeFinding(f) && isStrengthWording(f));
        if (!pool.length) pool = finalFindings.filter((f) => !isNegativeFinding(f));
        const sorted = sortFindingsBySeverity(pool, false);
        return dedupeFindingsByKey(sorted).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE);
    }

    function collectFinalCvsDeficitFindings(finalFindings) {
        const sorted = sortFindingsBySeverity(finalFindings.filter(isNegativeFinding), true);
        return dedupeFindingsByKey(sorted).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE);
    }

    function collectMetricStrengthFindings(findings, metricId) {
        const pos = poolForMetric(findings, metricId, true);
        const scored = pos.map((f) => ({ f, s: confidenceOf(f) + roleBoost(f, metricId) }));
        scored.sort((a, b) => b.s - a.s);
        return dedupeFindingsByKey(scored.map((x) => x.f)).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE);
    }

    function collectMetricDeficitFindings(findings, metricId) {
        const neg = poolForMetric(findings, metricId, false);
        const sorted = [...neg].sort(
            (a, b) => severityRank(b.severity) - severityRank(a.severity) || confidenceOf(b) - confidenceOf(a)
        );
        return dedupeFindingsByKey(sorted).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE);
    }

    /**
     * 仅依据 findings（metric_tags + polarity + confidence）选每域 1 正 1 负锚点；辅助指标不含 final CVS 窗内 clip，避免串域。
     */
    function buildAnchorsByMetricTags(allFindings, finalStart, endT) {
        const out = {
            final_cvs: { pos: null, neg: null },
            exposure: { pos: null, neg: null },
            visibility: { pos: null, neg: null },
            anatomical_clarity: { pos: null, neg: null },
            safety: { pos: null, neg: null },
            efficiency: { pos: null, neg: null }
        };
        const finalFindings = allFindings.filter((f) => matchesDomainCTD(f, 'final_cvs', finalStart, endT));
        const posPool = finalFindings.filter((f) => !isNegativeFinding(f) && isStrengthWording(f));
        const posFb = finalFindings.filter((f) => !isNegativeFinding(f));
        out.final_cvs.pos = sortFindingsBySeverity(posPool.length ? posPool : posFb, false)[0] || null;
        out.final_cvs.neg = sortFindingsBySeverity(finalFindings.filter(isNegativeFinding), true)[0] || null;

        const aux = allFindings.filter((f) => !f._is_final_cvs_clip);
        METRIC_IDS.forEach((mid) => {
            const pos = poolForMetric(aux, mid, true);
            const neg = poolForMetric(aux, mid, false);
            out[mid].pos = selectSupportAnchor(pos, mid);
            out[mid].neg = selectChallengeAnchor(neg);
        });
        return out;
    }

    function pickPairFromFindings(posF, negF, evidenceList, usedIds) {
        const take = (f) => {
            if (!f) return null;
            const k = findingKey(f);
            if (!k || usedIds.has(k)) return null;
            const ev = resolveEvidenceAtFrame(f, evidenceList);
            if (!ev || !evidenceHasRenderableImage(ev)) return null;
            usedIds.add(k);
            return ev;
        };
        return { positive: take(posF), negative: take(negF) };
    }

    /** Prefer clip-originated primary_metric when set; else keyword routing (legacy). */
    function matchesDomainCTD(f, domain, finalStart, end) {
        if (f && f.primary_metric && typeof f.primary_metric === 'string') {
            const pm = String(f.primary_metric);
            if (pm === domain) return true;
            if (domain === 'exposure' && pm === 'exposure_visibility') return true;
            if (domain === 'visibility' && pm === 'exposure_visibility') return true;
        }
        return findingBelongsDomain(f, domain, finalStart, end);
    }

    function evidenceByMetricsCTD(phaseData, anchorPairs) {
        const end = Number(phaseData.end_time ?? 0);
        const start = Number(phaseData.start_time ?? 0);
        const finalStart = Math.max(start, end - 15);
        const findings = loadPhaseFindings(phaseData);
        const evidenceList = phaseData.evidence || [];
        const ap = anchorPairs || {};

        const finalCandidates = findings.filter((f) => matchesDomainCTD(f, 'final_cvs', finalStart, end));
        const usedFinal = new Set();
        let fc =
            ap.final_cvs && (ap.final_cvs.pos || ap.final_cvs.neg)
                ? pickPairFromFindings(ap.final_cvs.pos, ap.final_cvs.neg, evidenceList, usedFinal)
                : pickPairForDomain(
                      'final_cvs',
                      finalCandidates.length ? finalCandidates : findings.filter((f) => f._is_final_cvs_clip),
                      evidenceList,
                      usedFinal,
                      true
                  );
        fc = fillEvidenceIfMissing(fc, finalCandidates, finalCandidates, evidenceList, usedFinal, true);
        fc = fillEvidenceIfMissing(fc, finalCandidates, finalCandidates, evidenceList, usedFinal, false);

        /** Metric-scoped evidence only: findings whose metric_tags includes `mid` (no keyword cross-domain leakage). */
        function pairMetric(mid, preferNegFirst) {
            const used = new Set();
            const cand = findings.filter((f) => findingMatchesMetric(f, mid));
            let p =
                ap[mid] && (ap[mid].pos || ap[mid].neg)
                    ? pickPairFromFindings(ap[mid].pos, ap[mid].neg, evidenceList, used)
                    : pickPairForDomain(mid, cand, evidenceList, used, preferNegFirst);
            p = fillEvidenceIfMissing(p, cand, cand, evidenceList, used, true);
            p = fillEvidenceIfMissing(p, cand, cand, evidenceList, used, false);
            return p;
        }

        const tag = (pair) => ({
            positive: annotateEvidenceDisplay(pair.positive, evidenceList),
            negative: annotateEvidenceDisplay(pair.negative, evidenceList)
        });

        return {
            final_cvs: tag(fc),
            exposure: tag(pairMetric('exposure', false)),
            visibility: tag(pairMetric('visibility', false)),
            anatomical_clarity: tag(pairMetric('anatomical_clarity', false)),
            safety: tag(pairMetric('safety', true)),
            efficiency: tag(pairMetric('efficiency', false))
        };
    }

    function completionPctFromFindings(subset, scoreFallback) {
        if (!subset || !subset.length) {
            const fb = scoreToPct(scoreFallback);
            return fb != null ? fb : 52;
        }
        let pos = 0;
        let neg = 0;
        for (const f of subset) {
            const w = severityWeight(f.severity);
            if (isNegativeFinding(f)) neg += w;
            else pos += w;
        }
        const denom = pos + neg + 1e-6;
        const balance = pos / denom;
        const hasHighNeg = subset.some((f) => isNegativeFinding(f) && String(f.severity || '').toLowerCase() === 'high');
        if (hasHighNeg && neg > pos * 1.1) return Math.max(5, Math.min(38, Math.round(12 + balance * 22)));
        if (balance >= 0.62) return Math.max(80, Math.min(95, Math.round(78 + balance * 14)));
        if (balance >= 0.38) return Math.max(48, Math.min(76, Math.round(48 + balance * 28)));
        return Math.max(8, Math.min(44, Math.round(18 + balance * 24)));
    }

    /** 典型腹腔镜烟雾/薄血膜等「常规视野限制」在 moderate 下不应与解剖误判同等拖累完成度 */
    function routineFieldVisibilityNeg(f) {
        if (!isNegativeFinding(f)) return false;
        const sev = String(f.severity || '').toLowerCase();
        if (sev === 'high') return false;
        const t = ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
        if (/bleeding_obscuring|obscuring_assessment|partially obscuring|smoke|mild|fluid film|condensation|glare|irrigation|suction/.test(t)) return true;
        return false;
    }

    function completionPctFromFindingsExposure(subset, scoreFallback) {
        if (!subset || !subset.length) {
            const fb = scoreToPct(scoreFallback);
            return fb != null ? fb : 52;
        }
        let pos = 0;
        let neg = 0;
        for (const f of subset) {
            const w = severityWeight(f.severity);
            if (isNegativeFinding(f)) {
                const nw = routineFieldVisibilityNeg(f) ? w * 0.52 : w;
                neg += nw;
            } else pos += w;
        }
        const denom = pos + neg + 1e-6;
        const balance = pos / denom;
        const hasHighNeg = subset.some((f) => isNegativeFinding(f) && String(f.severity || '').toLowerCase() === 'high');
        if (hasHighNeg && neg > pos * 1.15) return Math.max(12, Math.min(42, Math.round(18 + balance * 24)));
        if (balance >= 0.58) return Math.max(78, Math.min(95, Math.round(74 + balance * 16)));
        if (balance >= 0.36) return Math.max(46, Math.min(78, Math.round(46 + balance * 30)));
        return Math.max(18, Math.min(48, Math.round(22 + balance * 26)));
    }

    function completionPctExposureVisibility(findingsSubset, scoreFallback) {
        const fromFind = completionPctFromFindingsExposure(findingsSubset, scoreFallback);
        const fromSc = scoreToPct(scoreFallback);
        if (fromSc == null) return Math.min(90, Math.max(36, fromFind));
        return Math.min(90, Math.max(34, Math.round(0.36 * fromFind + 0.64 * fromSc)));
    }

    function anatomyFindingsSubset(findings) {
        return findings.filter((f) => findingMatchesMetric(f, 'anatomical_clarity'));
    }

    function anatomyClarityLabelFromFindings(findings, cvsStatus) {
        const ana = anatomyFindingsSubset(findings);
        const neg = ana.filter(isNegativeFinding);
        const pos = ana.filter(isPositiveFinding);
        if (neg.some((f) => /ambiguous|not_achieved|unclear/i.test((f.type || '') + (f.description || '')))) return 'Ambiguous';
        if (pos.length > neg.length && pos.some((f) => /clear|identified|structure|duct|artery/i.test((f.type || '') + (f.description || '')))) return 'Clear';
        const s = (cvsStatus || '').toLowerCase();
        if (s === 'achieved') return 'Clear';
        if (s === 'partial') return 'Partially clear';
        if (s === 'not_achieved') return 'Ambiguous';
        if (neg.length > pos.length) return 'Ambiguous';
        return 'Partially clear';
    }

    function causalLinesFromFindings(findings, maxn) {
        const lines = [];
        const seen = new Set();
        for (const f of findings) {
            const d = String(f.description || f.type || '').trim();
            if (!d || seen.has(d.slice(0, 80))) continue;
            seen.add(d.slice(0, 80));
            const t = findingTime(f);
            const ts = Number.isFinite(t) ? ` (${formatTimeSec(t)})` : '';
            lines.push((d.slice(0, 200) + ts).trim());
            if (lines.length >= maxn) break;
        }
        return lines;
    }

    function whyBelowForDomain(domain, negFindings, scores) {
        const lines = causalLinesFromFindings(negFindings, 2);
        if (lines.length) return lines.join(' ');
        if (domain === 'exposure_visibility' && Number(scores.visibility) <= 2) {
            return `Field quality is limited (visibility score ${scores.visibility}/5), consistent with recorded exposure findings.`;
        }
        if (domain === 'safety' && Number(scores.safety) <= 2) {
            return `Technical risk is elevated (safety score ${scores.safety}/5) relative to phase findings.`;
        }
        if (domain === 'efficiency' && Number(scores.efficiency) <= 2) {
            return `Procedural momentum is reduced (efficiency score ${scores.efficiency}/5) compared with intended pacing.`;
        }
        if (domain === 'anatomical_clarity') {
            return 'Structure identification and dissection completeness did not consistently reach unequivocal confirmation in reviewed clips.';
        }
        return 'See metric scores and cited evidence.';
    }

    function strengthsFromFindings(posFindings, maxn) {
        const lines = causalLinesFromFindings(posFindings, maxn);
        return lines.length ? lines : [];
    }

    function deficitsFromFindings(negFindings, maxn) {
        const lines = causalLinesFromFindings(negFindings, maxn);
        return lines.length ? lines : [];
    }

    /** 跨域叙事去重：同一 finding 只在一个指标块中出现 */
    function takeUniqueForNarrative(findings, predicate, preferNegFirst, usedKeys, maxPick) {
        const pool = sortFindingsBySeverity(findings.filter(predicate), preferNegFirst);
        const picked = [];
        for (const f of pool) {
            const k = findingKey(f);
            if (!k || usedKeys.has(k)) continue;
            usedKeys.add(k);
            picked.push(f);
            if (picked.length >= maxPick) break;
        }
        return picked;
    }

    function buildExecutiveParagraphFindings(phaseData, notes, phaseName, cvsStatus, pathRel, objReason) {
        const findings = loadPhaseFindings(phaseData);
        const high = sortFindingsBySeverity(findings.filter(isNegativeFinding), true).slice(0, 2);
        const pos = sortFindingsBySeverity(findings.filter(isPositiveFinding), false).slice(0, 1);
        const parts = [];
        parts.push(...causalLinesFromFindings(high, 2));
        if (pos.length) parts.push(...causalLinesFromFindings(pos, 1));
        if (notes) parts.push(String(notes).slice(0, 380));
        if (parts.length === 0) return `${phaseName}: CVS ${cvsStatus}; path ${pathRel}. ${objReason || ''}`.slice(0, 900);
        return dedupeSentences(parts.join(' ')).slice(0, 900);
    }

    function topPrioritiesFromPhase(phaseName, trainingSummary, phaseData) {
        const findings = loadPhaseFindings(phaseData);
        const out = [];
        const neg = sortFindingsBySeverity(findings.filter(isNegativeFinding), true);
        for (const f of neg) {
            if (out.length >= 3) break;
            const line = causalLinesFromFindings([f], 1)[0];
            if (line && !out.includes(line)) out.push(line.slice(0, 220));
        }
        const pf = (trainingSummary?.priority_focus || []).filter((p) => p.phase === phaseName);
        for (const p of pf) {
            if (out.length >= 3) break;
            if (p.issue) {
                const s = String(p.issue).replace(/^(safety|visibility|efficiency):\s*/i, '').slice(0, 220);
                if (s && !out.some((x) => x.slice(0, 40) === s.slice(0, 40))) out.push(s);
            }
        }
        const dm = phaseData.assessment?.display_metric_notes;
        if (out.length < 3 && dm) {
            if (dm.safety) out.push(String(dm.safety).slice(0, 200));
            if (dm.visibility && out.length < 3) out.push(String(dm.visibility).slice(0, 200));
            if (dm.efficiency && out.length < 3) out.push(String(dm.efficiency).slice(0, 200));
        }
        while (out.length < 3) {
            out.push('Review cited clips with faculty to align structure confirmation with phase objectives.');
            if (out.length > 5) break;
        }
        return out.slice(0, 3);
    }

    function buildRootCauseCausal(findings, pathRel) {
        const neg = findings.filter(isNegativeFinding);
        const blob = neg.map((f) => (f.description || '') + ' ' + (f.type || '')).join(' ').toLowerCase();
        const immediate = [];
        if (/bleed|blood|obscur|hemorrh|smoke/.test(blob)) {
            immediate.push('Inadequate hemostasis / field control → reduced visibility of the hepatocystic triangle.');
        }
        if (/ambiguous|unclear|cvs_not|not_achieved|incomplete/.test(blob)) {
            immediate.push('Reduced visibility → inability to confirm cystic duct and artery with certainty before proceeding efficiently.');
        }
        if (/unsafe|risk|proximity|thermal|energy/.test(blob)) {
            immediate.push('Unconfirmed anatomy under compromised view → elevated risk of unsafe instrument paths.');
        }
        if (immediate.length === 0) {
            immediate.push('Review cited frames to separate exposure limits from structural uncertainty.');
        }
        const contributing = [
            'Decision chain: secure a stable, blood-free view before further dissection or energy.',
            'Technique chain: widen the triangle with retraction and suction–irrigation coordination.'
        ];
        return {
            immediate,
            contributing,
            training_implication:
                pathRel === 'unsafe'
                    ? 'Drill pauses: hemostasis first, then anatomy, then energy—especially when prior clips show risk.'
                    : 'Reinforce systematic clearance and confirmation before advancing dissection or applying energy.'
        };
    }

    function buildTrainingFocusEvidenceDriven(recs, findings, evidenceList) {
        const list = (recs || []).map((r) => (typeof r === 'string' ? r : r.text || r.description || '')).filter(Boolean);
        const neg = sortFindingsBySeverity(findings.filter(isNegativeFinding), true).slice(0, 4);
        const evidenceAnchored = neg.map((f) => {
            const eid = getEvidenceIdForFinding(f, evidenceList);
            const t = formatTimeSec(findingTime(f));
            const one = ((f.description || f.type || '') + '').replace(/\s+/g, ' ').trim().slice(0, 120);
            return `At ${t}${eid ? ' (' + eid + ')' : ''}: ${one} → correct before continuing dissection.`;
        });
        return {
            immediate_correction: list.filter((_, i) => i < 2).length ? list.slice(0, 2) : evidenceAnchored.slice(0, 2).length ? evidenceAnchored.slice(0, 2) : ['Establish hemostasis and retraction before deep triangle dissection.', 'Confirm duct and artery before energy or clipping.'],
            technique_improvement: list.slice(2, 5).length ? list.slice(2, 5) : evidenceAnchored.slice(2, 5),
            training_focus: list.slice(5, 8).length ? list.slice(5, 8) : evidenceAnchored.slice(0, 2)
        };
    }

    function buildImprovementLines(negFindings, evidenceList, fallbacks) {
        const out = [];
        for (const f of sortFindingsBySeverity(negFindings, true).slice(0, 2)) {
            const eid = getEvidenceIdForFinding(f, evidenceList);
            const t = formatTimeSec(findingTime(f));
            const sum = ((f.description || f.type || '') + '').replace(/\s+/g, ' ').trim().slice(0, 110);
            out.push(`At ${t}${eid ? ' (' + eid + ')' : ''}: ${sum} → pause, correct field conditions, then reassess.`);
        }
        return out.length ? out : fallbacks;
    }

    function buildInterpretationCTD(cvs, pathRel, objAsm, notes) {
        const parts = [];
        const push = (s) => {
            const t = String(s || '').trim();
            if (t && !parts.some((p) => p.slice(0, 56).toLowerCase() === t.slice(0, 56).toLowerCase())) parts.push(t);
        };
        push(cvs.reason);
        push(objAsm.reason);
        if (notes) push(notes);
        const pr = (pathRel || '').toLowerCase();
        const cs = (cvs.status || cvs.final_state || '').toLowerCase();
        if (pr === 'unsafe' && (cs === 'partial' || cs === 'achieved')) {
            push(
                'Although CVS in the final window may be partial or adequate, unsafe events elsewhere in the phase indicate dissection was not consistently controlled; proceeding is therefore not considered safe.'
            );
        }
        return dedupeSentences(parts.join(' '));
    }

    function clinicalStrengthLines(pickedPos, evidenceList) {
        return pickedPos.map((f) => {
            const eid = getEvidenceIdForFinding(f, evidenceList);
            const raw = sentenceFromFinding(f) || String(f.type || '').trim().slice(0, 150);
            return eid ? `${raw} [${eid}]` : raw;
        });
    }

    /**
     * Rich phase payload for CalotTriangleDissection (and generic fallback fields).
     * @param {object} trainingSummary - from buildTrainingSummary(submittedPhases)
     */
    function buildPhaseClinical(phaseData, submittedPhase, trainingSummary) {
        const pid = phaseData.phase_id_internal || phaseData.phase_id;
        const assessment = phaseData.assessment || submittedPhase?.assessment || {};
        const isCTD = pid === 'CalotTriangleDissection';

        const cvs = phaseData.cvs_assessment || {};
        const objAsm = phaseData.objective_assessment || {};
        const scores = phaseData.scores || {};
        const po = phaseData.phase_objective || {};
        const objective = po.objective || {};
        const notes = assessment.notes || phaseData.notes || '';

        const pathRel = cvs.path_reliability || 'borderline';
        const cvsStatus = cvs.status || cvs.final_state || 'partial';
        const readiness = readinessToProceed(cvsStatus, pathRel, objAsm.status);

        const executive = {
            overall_phase_status: objAsm.status || 'partial',
            readiness_to_proceed: readiness,
            overall_grade: phaseData.phase_grade || 'B',
            paragraph: dedupeSentences(
                buildExecutiveParagraphFindings(phaseData, notes, phaseData.phase_name, cvsStatus, pathRel, objAsm.reason)
            ),
            top_priorities: topPrioritiesFromPhase(phaseData.phase_name, trainingSummary, phaseData)
        };

        if (!isCTD) {
            return {
                is_ctd: false,
                executive,
                phase_objective_block: {
                    primary_goal: typeof objective.primary_goal === 'string' ? objective.primary_goal : '',
                    success_criteria: objective.success_criteria || [],
                    failure_modes: objective.failure_modes || []
                },
                final_judgment: null,
                five_metrics: [],
                metric_table: [],
                evidence_by_domain: {},
                root_cause: buildRootCauseGeneric(scores, notes),
                training_focus: buildTrainingFocusGeneric(phaseData.recommendations),
                appendix_trace: buildAppendixTrace(assessment, phaseData)
            };
        }

        const endT = Number(phaseData.end_time ?? 0);
        const startT = Number(phaseData.start_time ?? 0);
        const finalStart = Math.max(startT, endT - 15);
        const allFindings = loadPhaseFindings(phaseData);
        const finalFindings = allFindings.filter((f) => matchesDomainCTD(f, 'final_cvs', finalStart, endT));
        const expFindings = allFindings.filter((f) => findingMatchesMetric(f, 'exposure'));
        const visFindings = allFindings.filter((f) => findingMatchesMetric(f, 'visibility'));
        const anaFindings = anatomyFindingsSubset(allFindings);
        const safFindings = allFindings.filter((f) => findingMatchesMetric(f, 'safety'));
        const effFindings = allFindings.filter((f) => findingMatchesMetric(f, 'efficiency'));

        const cvsPct = finalCvsCompletionPct(cvsStatus, finalFindings);
        const expPct = completionPctExposureVisibility(expFindings, scores.visibility);
        const visPct = completionPctExposureVisibility(visFindings, scores.visibility);
        const anaPct = completionPctOtherDomain(anaFindings, scores.safety != null ? Number(scores.safety) : 3);
        const safPct = completionPctOtherDomain(safFindings, scores.safety);
        const effPct = completionPctOtherDomain(effFindings, scores.efficiency);

        const anchorPairs = buildAnchorsByMetricTags(allFindings, finalStart, endT);
        const eb = evidenceByMetricsCTD(phaseData, anchorPairs);

        const anaLabel = anatomyClarityLabelFromFindings(allFindings, cvsStatus);
        const narrativeUsed = new Set();
        const evList = phaseData.evidence || [];

        function registerFindingList(arr) {
            (arr || []).forEach((f) => {
                const k = findingKey(f);
                if (k) narrativeUsed.add(k);
            });
        }

        const fn = {
            final: {
                pos: (() => {
                    const arr = collectFinalCvsStrengthFindings(finalFindings);
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(finalFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectFinalCvsDeficitFindings(finalFindings);
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(finalFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            },
            exp: {
                pos: (() => {
                    const arr = collectMetricStrengthFindings(allFindings, 'exposure');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(expFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectMetricDeficitFindings(allFindings, 'exposure');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(expFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            },
            vis: {
                pos: (() => {
                    const arr = collectMetricStrengthFindings(allFindings, 'visibility');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(visFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectMetricDeficitFindings(allFindings, 'visibility');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(visFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            },
            ana: {
                pos: (() => {
                    const arr = collectMetricStrengthFindings(allFindings, 'anatomical_clarity');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(anaFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectMetricDeficitFindings(allFindings, 'anatomical_clarity');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(anaFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            },
            saf: {
                pos: (() => {
                    const arr = collectMetricStrengthFindings(allFindings, 'safety');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(safFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectMetricDeficitFindings(allFindings, 'safety');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(safFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            },
            prog: {
                pos: (() => {
                    const arr = collectMetricStrengthFindings(allFindings, 'efficiency');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(effFindings, isPositiveFinding, false, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })(),
                neg: (() => {
                    const arr = collectMetricDeficitFindings(allFindings, 'efficiency');
                    if (arr.length) return arr;
                    return takeUniqueForNarrative(effFindings, isNegativeFinding, true, narrativeUsed, MAX_NARRATIVE_FINDINGS_PER_SIDE);
                })()
            }
        };
        ['final', 'exp', 'vis', 'ana', 'saf', 'prog'].forEach((k) => {
            registerFindingList(fn[k].neg);
            registerFindingList(fn[k].pos);
        });

        const AUX_METRIC_EVIDENCE_NOTE =
            'Each finding is attributed to a single metric (no duplicate E# across Exposure/Visibility/etc.). Narrative may list several lines; supporting and challenging panels below show one frame each.';

        const five_metrics = [
            {
                id: 'final_cvs',
                title: 'Final CVS',
                status: cvsStatus,
                completion_pct: cvsPct,
                rating_word: cvsStatus === 'achieved' ? 'Achieved' : cvsStatus === 'partial' ? 'Partial' : 'Not achieved',
                strengths: (() => {
                    const lines = clinicalStrengthLines(fn.final.pos, evList);
                    if (lines.length) return lines;
                    const fb = { id: 'fb_cvs_pos', type: cvsStatus, description: cvs.reason || objAsm.reason || '' };
                    return fb.description ? [String(fb.description).replace(/\s+/g, ' ').trim().slice(0, 200)] : [];
                })(),
                deficits: (() => {
                    const lines = clinicalDeficitLines(fn.final.neg, evList);
                    if (lines.length) return lines;
                    const fb = { id: 'fb_cvs_neg', type: 'objective', description: objAsm.reason || notes || '', severity: 'moderate' };
                    return fb.description ? [String(fb.description).replace(/\s+/g, ' ').trim().slice(0, 220)] : [];
                })(),
                why_below: whyBelowExplanatory(
                    'final_cvs',
                    fn.final.neg.length ? fn.final.neg : finalFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note:
                    'Strengths and deficits may cite multiple E# above; supporting and challenging panels below each show one primary frame (anchor).',
                improvement: buildImprovementLines(
                    fn.final.neg.length ? fn.final.neg : finalFindings.filter(isNegativeFinding),
                    evList,
                    ['Complete triangle clearance before applying clips.', 'Reconfirm structures under a stable, blood-free view before energy use.']
                ),
                evidence: eb.final_cvs
            },
            {
                id: 'exposure',
                title: 'Exposure',
                status: ratingLabelVisibility(scores.visibility),
                completion_pct: expPct,
                strengths: (clinicalStrengthLines(fn.exp.pos, evList).length
                    ? clinicalStrengthLines(fn.exp.pos, evList)
                    : ['Focal views of the triangle were achievable at times despite expected laparoscopic haze.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                deficits: (clinicalDeficitLines(fn.exp.neg, evList).length
                    ? clinicalDeficitLines(fn.exp.neg, evList)
                    : ['Retraction or exposure setup intermittently limited continuous wide-angle assessment.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                why_below: whyBelowExplanatory(
                    'exposure',
                    fn.exp.neg.length ? fn.exp.neg : expFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note: AUX_METRIC_EVIDENCE_NOTE,
                improvement: buildImprovementLines(
                    fn.exp.neg.length ? fn.exp.neg : expFindings.filter(isNegativeFinding),
                    evList,
                    ['Improve suction–irrigation and retraction before deepening the dissection plane.']
                ),
                evidence: eb.exposure
            },
            {
                id: 'visibility',
                title: 'Visibility',
                status: ratingLabelVisibility(scores.visibility),
                completion_pct: visPct,
                strengths: (clinicalStrengthLines(fn.vis.pos, evList).length
                    ? clinicalStrengthLines(fn.vis.pos, evList)
                    : ['The video image was intermittently adequate for focal structure checks.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                deficits: (clinicalDeficitLines(fn.vis.neg, evList).length
                    ? clinicalDeficitLines(fn.vis.neg, evList)
                    : ['Transient smoke, fluid film, or focal bleeding occasionally limited the continuous picture.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                why_below: whyBelowExplanatory(
                    'visibility',
                    fn.vis.neg.length ? fn.vis.neg : visFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note: AUX_METRIC_EVIDENCE_NOTE,
                improvement: buildImprovementLines(
                    fn.vis.neg.length ? fn.vis.neg : visFindings.filter(isNegativeFinding),
                    evList,
                    ['Coordinate suction–irrigation and lens management to stabilize the view before dissection.']
                ),
                evidence: eb.visibility
            },
            {
                id: 'anatomical_clarity',
                title: 'Anatomical clarity',
                status: anaLabel,
                completion_pct: anaPct,
                strengths: (clinicalStrengthLines(fn.ana.pos, evList).length
                    ? clinicalStrengthLines(fn.ana.pos, evList)
                    : ['Anatomy intermittently interpretable when the field is briefly stabilized.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                deficits: (clinicalDeficitLines(fn.ana.neg, evList).length
                    ? clinicalDeficitLines(fn.ana.neg, evList)
                    : ['Duct–artery–triangle relationships are not held in continuous, unequivocal view.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                why_below: whyBelowExplanatory(
                    'anatomical_clarity',
                    fn.ana.neg.length ? fn.ana.neg : anaFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note: AUX_METRIC_EVIDENCE_NOTE,
                improvement: buildImprovementLines(
                    fn.ana.neg.length ? fn.ana.neg : anaFindings.filter(isNegativeFinding),
                    evList,
                    ['Continue dissection until duct and artery are clearly separated from surrounding fat and liver bed.']
                ),
                evidence: eb.anatomical_clarity
            },
            {
                id: 'safety',
                title: 'Safety',
                status: safetyBand(scores.safety, pathRel),
                completion_pct: safPct,
                strengths: (clinicalStrengthLines(fn.saf.pos, evList).length
                    ? clinicalStrengthLines(fn.saf.pos, evList)
                    : ['Intervals of controlled instrument handling when visibility permits.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                deficits: (clinicalDeficitLines(fn.saf.neg, evList).length
                    ? clinicalDeficitLines(fn.saf.neg, evList)
                    : ['Instrument use under poor visualization elevates risk near critical structures.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                why_below: whyBelowExplanatory(
                    'safety',
                    fn.saf.neg.length ? fn.saf.neg : safFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note: AUX_METRIC_EVIDENCE_NOTE,
                improvement: buildImprovementLines(
                    fn.saf.neg.length ? fn.saf.neg : safFindings.filter(isNegativeFinding),
                    evList,
                    ['Pause or widen exposure before energy or traction when the view is compromised.']
                ),
                evidence: eb.safety
            },
            {
                id: 'efficiency',
                title: 'Efficiency',
                status: efficiencyLabel(scores.efficiency),
                completion_pct: effPct,
                strengths: (clinicalStrengthLines(fn.prog.pos, evList).length
                    ? clinicalStrengthLines(fn.prog.pos, evList)
                    : ['Operative effort is translated into forward progress with reasonable efficiency during parts of the phase.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                deficits: (clinicalDeficitLines(fn.prog.neg, evList).length
                    ? clinicalDeficitLines(fn.prog.neg, evList)
                    : ['Efficiency is uneven due to interruptions from bleeding, ambiguity, or repeated attempts.']
                ).slice(0, MAX_NARRATIVE_FINDINGS_PER_SIDE),
                why_below: whyBelowExplanatory(
                    'efficiency',
                    fn.prog.neg.length ? fn.prog.neg : effFindings.filter(isNegativeFinding),
                    scores,
                    cvsStatus
                ),
                evidence_note: AUX_METRIC_EVIDENCE_NOTE,
                improvement: buildImprovementLines(
                    fn.prog.neg.length ? fn.prog.neg : effFindings.filter(isNegativeFinding),
                    evList,
                    ['Sequence steps so each maneuver improves structure confirmation efficiently rather than repeating low-yield motion.']
                ),
                evidence: eb.efficiency
            }
        ];

        const humanCvs = cvsStatus === 'achieved' ? 'Achieved' : cvsStatus === 'partial' ? 'Partial' : cvsStatus === 'not_achieved' ? 'Not achieved' : String(cvsStatus || '—');

        const metric_table = [
            { domain: 'Final CVS', status: humanCvs, completion: cvsPct + '%', main_reason: five_metrics[0].why_below },
            { domain: 'Exposure', status: ratingLabelVisibility(scores.visibility), completion: expPct + '%', main_reason: five_metrics[1].why_below },
            { domain: 'Visibility', status: ratingLabelVisibility(scores.visibility), completion: visPct + '%', main_reason: five_metrics[2].why_below },
            { domain: 'Anatomical clarity', status: anaLabel, completion: anaPct + '%', main_reason: five_metrics[3].why_below },
            { domain: 'Safety', status: safetyBand(scores.safety, pathRel), completion: safPct + '%', main_reason: five_metrics[4].why_below },
            { domain: 'Efficiency', status: efficiencyLabel(scores.efficiency), completion: effPct + '%', main_reason: five_metrics[5].why_below }
        ];

        return {
            is_ctd: true,
            executive,
            phase_objective_block: {
                primary_goal: objective.primary_goal || '',
                success_criteria: objective.success_criteria || [],
                failure_modes: objective.failure_modes || []
            },
            final_judgment: {
                cvs_status: cvsStatus,
                path_reliability: pathRel,
                readiness_to_proceed: readiness,
                interpretation: buildInterpretationCTD(cvs, pathRel, objAsm, notes) || executive.paragraph
            },
            five_metrics,
            metric_table,
            evidence_by_domain: eb,
            root_cause: buildRootCauseCausal(allFindings, pathRel),
            training_focus: buildTrainingFocusEvidenceDriven(phaseData.recommendations, allFindings, evList),
            evidence_registry: (evList || []).map((e, i) => ({
                id: 'E' + (i + 1),
                timestamp_display: e.timestamp_display || formatTimeSec(evidenceTime(e)),
                rationale: (e.rationale || '').slice(0, 160)
            })),
            appendix_trace: buildAppendixTrace(assessment, phaseData)
        };
    }

    function buildRootCauseGeneric(scores, notes) {
        return {
            immediate: [notes ? String(notes).slice(0, 200) : 'See metric scores and phase notes.'],
            contributing: ['Technique variation across the phase timeline.'],
            training_implication: 'Focus on weakest metric from the summary table.'
        };
    }

    function buildTrainingFocusGeneric(recs) {
        const list = (recs || []).map(r => (typeof r === 'string' ? r : r.text || r.description || '')).filter(Boolean);
        return {
            immediate_correction: list.slice(0, 2),
            technique_improvement: list.slice(2, 5),
            training_focus: list.slice(5, 8)
        };
    }

    function buildAppendixTrace(assessment, phaseData) {
        return {
            scoring_source: assessment.scoring_source || 'AI',
            scores_source: assessment.scores_source || null,
            layer3_scores: assessment.layer3_scores || null,
            display_metrics: assessment.display_metrics || null,
            dual_clip_results: assessment.cvs_assessment?.dual_clip_results || null,
            segments_count: (phaseData.segments_analyzed || []).length
        };
    }

    /**
     * Case-level executive summary (prefers CTD phase clinical block).
     */
    function buildCaseExecutive(report) {
        const ph = (report.phases || []).find(p => p.clinical?.is_ctd) || (report.phases || [])[0];
        if (!ph?.clinical) return null;
        const ex = ph.clinical.executive;
        return {
            overall_phase_status: ex.overall_phase_status,
            readiness_to_proceed: ex.readiness_to_proceed,
            overall_grade: report.overall_summary?.overall_grade || ex.overall_grade,
            paragraph: ex.paragraph,
            top_priorities: ex.top_priorities,
            surgery_type: 'Laparoscopic cholecystectomy',
            video_id: report.case_id || '',
            evaluator: report.evaluator || 'VLM / Hybrid',
            report_type: report.report_type || 'Clinical training assessment',
            model_versions: report.model_versions
        };
    }

    global.ClinicalReportBuilder = {
        buildPhaseClinical,
        buildCaseExecutive,
        scoreToPct
    };
})(typeof window !== 'undefined' ? window : globalThis);
