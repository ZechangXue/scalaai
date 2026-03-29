/**
 * Phase Assessment Aggregator
 * Objective-first: Layer 1 (objective judgment) → Layer 2 (policy caps) → Layer 3 (weighted scores)
 * CTD: CVS as primary determinant; explicit final_state + path_reliability + overall_status schema
 * Uses PhaseClipConfig for ROLE_METRIC_WEIGHTS and PENALTY_ROLES
 * @module PhaseAssessmentAggregator
 */

(function (global) {
    'use strict';

    function getRoleMetricWeights() {
        const cfg = global.PhaseClipConfig;
        if (cfg && cfg.ROLE_METRIC_WEIGHTS) return cfg.ROLE_METRIC_WEIGHTS;
        return FALLBACK_ROLE_WEIGHTS;
    }

    function getPenaltyRoles() {
        const cfg = global.PhaseClipConfig;
        if (cfg && cfg.PENALTY_ROLES) return cfg.PENALTY_ROLES;
        return { visibility: [], safety: ['risk_moment', 'unsafe_progression', 'bleeding_event'], efficiency: ['stalled_or_ineffective', 'stalled_dissection'] };
    }

    const FALLBACK_ROLE_WEIGHTS = {
        visibility: { first_structure_exposure: 1.5, best_exposure: 1.8, clear_cvs_exposure: 1.5, initial_state: 1.2, result_state: 1.0, final_cvs_state: 1.0, cvs_progression: 1.2, transition: 0.5 },
        safety: { risk_moment: 2.0, unsafe_progression: 2.0, bleeding_event: 1.8, first_structure_exposure: 1.0, final_cvs_state: 1.2, clear_cvs_exposure: 1.2, result_state: 1.2, transition: 0.4 },
        efficiency: { meaningful_progress: 1.5, stalled_or_ineffective: 1.5, stalled_dissection: 1.5, result_state: 1.2, cvs_progression: 1.0, clear_cvs_exposure: 1.0, transition: 0.5 }
    };

    const ROLE_METRIC_WEIGHTS = FALLBACK_ROLE_WEIGHTS;
    const PENALTY_SCORE_THRESHOLD = 2;
    const PENALTY_CAP = 2.5;

    const GRADE_MAP = [
        [4.5, 'A'], [4.0, 'B+'], [3.5, 'B'], [3.0, 'C+'], [2.5, 'C'], [2.0, 'D'], [0, 'F']
    ];

    const METRIC_TAG_IDS = ['exposure', 'visibility', 'anatomical_clarity', 'safety', 'efficiency'];

    /**
     * Single-source aggregation: group merged phase findings by metric_tags (no scoring side effects).
     */
    function groupFindingsByMetricTags(findings) {
        const out = {
            exposure: [],
            visibility: [],
            anatomical_clarity: [],
            safety: [],
            efficiency: []
        };
        const allowed = new Set(METRIC_TAG_IDS);
        for (const f of findings || []) {
            let tags = f.metric_tags;
            if (typeof tags === 'string') tags = [tags];
            if (!Array.isArray(tags)) continue;
            for (const x of tags) {
                const k = String(x).toLowerCase();
                if (allowed.has(k) && out[k]) out[k].push(f);
            }
        }
        return out;
    }

    function mapGrade(avg) {
        for (const [th, g] of GRADE_MAP) {
            if (avg >= th) return g;
        }
        return 'F';
    }

    function capGrade(grade, maxGrade) {
        const order = ['F', 'D', 'C', 'C+', 'B', 'B+', 'A'];
        const gi = order.indexOf(grade);
        const mi = order.indexOf(maxGrade);
        if (mi >= 0 && gi > mi) return maxGrade;
        return grade;
    }

    /**
     * LAYER 1: Objective judgment (achieved | partial | not_achieved)
     */
    function judgeObjective(selectedClips, clipAnalyses, phaseObjective, options) {
        const opts = options || {};
        const phase_id = phaseObjective?.phase_id || 'Preparation';
        const isCTD = phase_id === 'CalotTriangleDissection';

        if (isCTD) {
            return judgeCTDObjective(selectedClips, clipAnalyses, phaseObjective, opts);
        }

        let achievedCount = 0;
        let contradictCount = 0;
        for (let i = 0; i < clipAnalyses.length; i++) {
            const ca = clipAnalyses[i] || {};
            const role = selectedClips[i]?.role || 'transition';
            if (ca.supports_objective === true) achievedCount++;
            if (ca.supports_objective === false) contradictCount++;
            if (role === 'result_state' && ca.objective_relevance === 'high') achievedCount += 1.5;
        }
        const total = clipAnalyses.length || 1;
        if (contradictCount > achievedCount) return { status: 'not_achieved', reason: 'Clip analyses indicate objective not met.' };
        if (achievedCount >= total * 0.6) return { status: 'achieved', reason: 'Objective addressed across selected clips.' };
        return { status: 'partial', reason: 'Insufficient evidence for full objective assessment.' };
    }

    /**
     * CTD CVS 判断：final = 按时间取最后 2 个 clip；CVS(结构) 与 Safety(unsafe) 分离。
     */
    /**
     * CVS(纯结构) 与 Safety(unsafe) 分离：unsafe 不污染 cvs_status。
     * Final: 取最后 2 个 clip（按 t_center），确保 2-clip 判断有效。
     */
    function judgeCTDObjective(selectedClips, clipAnalyses, phaseObjective, options) {
        const dedicatedFinalCVS = options?.dedicatedFinalCVS || null;
        const t = (s) => (s || '').toLowerCase();
        const clipFindings = (clipAnalyses || []).map((ca, i) => ({
            sc: selectedClips?.[i],
            role: selectedClips?.[i]?.role || 'transition',
            t_center: selectedClips?.[i]?.clip?.t_center,
            findings: (ca.findings || []).map(f => ({ ...f, _type: t(f.type || '') }))
        }));

        const hasCvsAchieved = (ff) => ff.some(f => f._type.includes('cvs_achieved'));
        const hasCvsNotAchieved = (ff) => ff.some(f =>
            f._type.includes('cvs_not_achieved') || f._type.includes('ambiguous_anatomy') ||
            f._type.includes('incomplete_clearance') || f._type.includes('exposure_insufficient') ||
            (f._type.includes('not_achieved') && !f._type.includes('cvs_achieved'))
        );
        const hasCvsPartial = (ff) => ff.some(f => f._type.includes('cvs_partial') || f._type.includes('partial'));
        const hasUnsafe = (ff) => ff.some(f =>
            f._type.includes('unsafe') || f._type.includes('risk') || f._type.includes('unsafe_progress')
        );
        const hasStructureConfirm = (ff) => ff.some(f =>
            f._type.includes('cvs_achieved') || f._type.includes('good_exposure') ||
            f._type.includes('cystic_duct') || f._type.includes('cystic_artery') || f._type.includes('two_structures')
        );

        const sortedByTime = [...clipFindings].sort((a, b) => (b.t_center ?? 0) - (a.t_center ?? 0));
        const finalClips = sortedByTime.slice(0, 2);
        const finalIds = new Set(finalClips.map(f => f.sc?.clip?.clip_id));
        const middleClips = clipFindings.filter(c => !finalIds.has(c.sc?.clip?.clip_id));

        const finalHasAchieved = finalClips.some(c => hasCvsAchieved(c.findings));
        const finalHasNotAchieved = finalClips.some(c => hasCvsNotAchieved(c.findings));
        const finalHasPartial = finalClips.some(c => hasCvsPartial(c.findings));
        const finalHasUnsafe = finalClips.some(c => hasUnsafe(c.findings));
        const middleHasUnsafe = middleClips.some(c => hasUnsafe(c.findings));
        const middleHasNotAchieved = middleClips.some(c => hasCvsNotAchieved(c.findings));
        const middleHasProlongedAmbiguous = middleClips.some(c =>
            hasCvsNotAchieved(c.findings) || hasUnsafe(c.findings)
        );
        const anyHasPartial = clipFindings.some(c => hasCvsPartial(c.findings));
        const anyHasAchieved = clipFindings.some(c => hasCvsAchieved(c.findings));

        const pathReliability = (middleHasUnsafe || finalHasUnsafe) ? 'unsafe' : (middleHasNotAchieved ? 'questionable' : 'safe');

        let cvsStatus = 'partial';
        let objectiveStatus = 'partial';
        let reason = '';

        if (dedicatedFinalCVS && dedicatedFinalCVS.cvs_status) {
            const pathOnly = clipFindings.filter(c => !c.sc?.clip?._is_final_cvs_window);
            const pathReliabilityDedicated = pathOnly.some(c => hasUnsafe(c.findings))
                ? 'unsafe'
                : (pathOnly.some(c => hasCvsNotAchieved(c.findings)) ? 'borderline' : 'safe');
            cvsStatus = dedicatedFinalCVS.cvs_status;
            if (cvsStatus === 'achieved' && pathReliabilityDedicated === 'safe') {
                objectiveStatus = 'achieved';
                reason = 'CVS achieved (dedicated final-state analysis); safe progression.';
            } else if (cvsStatus === 'achieved' && pathReliabilityDedicated !== 'safe') {
                objectiveStatus = 'partial';
                reason = 'CVS achieved (final 15s) but unsafe progression—not safe to proceed.';
            } else if (cvsStatus === 'not_achieved') {
                objectiveStatus = 'not_achieved';
                reason = dedicatedFinalCVS.notes || 'CVS not achieved (dedicated final-state analysis).';
            } else {
                objectiveStatus = 'partial';
                reason = pathReliabilityDedicated === 'unsafe'
                    ? 'CVS partial (final 15s); unsafe progression—not safe to proceed.'
                    : (dedicatedFinalCVS.notes || 'CVS partial from final-state analysis.');
            }
            if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
                console.log('[VLM Aggregator] === CTD (Dedicated Final CVS) ===');
                console.log('  final_state:', cvsStatus, '| path_reliability:', pathReliabilityDedicated, '(excl. final 15s window clip) | overall:', objectiveStatus);
            }
            return {
                status: objectiveStatus,
                reason,
                cvs_status: cvsStatus,
                cvs_reason: reason,
                cvs_assessment: {
                    final_state: cvsStatus,
                    path_reliability: pathReliabilityDedicated,
                    overall_status: objectiveStatus,
                    dedicated_cvs_criteria: dedicatedFinalCVS.criteria
                }
            };
        }

        if (finalClips.length === 0) {
            cvsStatus = anyHasAchieved && !middleHasNotAchieved ? 'achieved' : (anyHasPartial ? 'partial' : (middleHasNotAchieved ? 'not_achieved' : 'partial'));
            objectiveStatus = cvsStatus === 'not_achieved' ? 'not_achieved' : 'partial';
            reason = pathReliability === 'unsafe' ? 'Insufficient clips; unsafe progression—not safe to proceed.' : 'Insufficient final clips for CVS assessment.';
        } else {
            const finalNoNotAchieved = finalClips.every(c => !hasCvsNotAchieved(c.findings));
            const finalHasStructureConfirm = finalClips.some(c => hasStructureConfirm(c.findings));
            if ((finalHasAchieved || finalHasStructureConfirm) && finalNoNotAchieved) {
                cvsStatus = 'achieved';
            } else if (finalHasNotAchieved && !finalHasAchieved && !finalHasStructureConfirm) {
                cvsStatus = 'not_achieved';
            } else {
                cvsStatus = 'partial';
            }

            if (cvsStatus === 'achieved' && pathReliability === 'safe') {
                objectiveStatus = 'achieved';
                reason = 'CVS structures clearly identified; safe progression.';
            } else if (cvsStatus === 'achieved' && pathReliability !== 'safe') {
                objectiveStatus = 'partial';
                reason = 'CVS achieved (structure) but unsafe progression—not safe to proceed.';
            } else if (cvsStatus === 'not_achieved') {
                objectiveStatus = 'not_achieved';
                reason = 'CVS not achieved; structures not clearly exposed for safe clipping.';
            } else {
                objectiveStatus = 'partial';
                reason = pathReliability === 'unsafe'
                    ? 'CVS partial; unsafe progression—not safe to proceed.'
                    : 'CVS partial; complete clearance recommended.';
            }
        }

        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            const inFinal = new Set(finalClips.map(f => f.sc?.clip?.clip_id));
            console.log('[VLM Aggregator] === CTD (CVS纯结构 | Safety独立) final=last 2 clips ===');
            clipFindings.forEach((c, i) => {
                const tags = [];
                if (hasCvsAchieved(c.findings)) tags.push('cvs_achieved');
                if (hasCvsNotAchieved(c.findings)) tags.push('cvs_not_achieved');
                if (hasCvsPartial(c.findings)) tags.push('cvs_partial');
                if (hasUnsafe(c.findings)) tags.push('unsafe');
                const inWindow = inFinal.has(c.sc?.clip?.clip_id);
                console.log(`  Clip ${i + 1} [${c.role}] ${inWindow ? '(final)' : '(mid)'} @${(c.t_center || 0).toFixed(0)}s: ${tags.join(', ') || '—'}`);
            });
            console.log('  Step1 CVS(结构):', cvsStatus, '| Step2 path_reliability:', pathReliability);
            console.log('  → overall:', objectiveStatus, '|', reason);
        }

        const finalState = cvsStatus;

        return {
            status: objectiveStatus,
            reason,
            cvs_status: cvsStatus,
            cvs_reason: reason,
            cvs_assessment: {
                final_state: finalState,
                path_reliability: pathReliability,
                overall_status: objectiveStatus
            }
        };
    }

    /**
     * LAYER 2: Policy caps (bleeding, safety risk, objective not achieved)
     */
    function applyPolicyCaps(selectedClips, clipAnalyses, objectiveJudgment, phase_id) {
        let safetyCap = 5;
        let gradeCap = 'A';
        const reasons = [];

        for (const ca of clipAnalyses || []) {
            const s = ca.scores || {};
            if (s.bleeding_severity === 'severe') {
                safetyCap = Math.min(safetyCap, 2);
                gradeCap = capGrade(gradeCap, 'C');
                reasons.push('Major bleeding caps safety and overall grade.');
            }
            if (s.safety_risk === 'high') {
                safetyCap = Math.min(safetyCap, 2);
                gradeCap = capGrade(gradeCap, 'C+');
                reasons.push('High safety risk caps grade.');
            }
        }

        if (objectiveJudgment.status === 'not_achieved') {
            gradeCap = capGrade(gradeCap, 'C+');
            reasons.push('Objective not achieved caps phase grade.');
        }

        if (phase_id === 'CalotTriangleDissection' && objectiveJudgment.cvs_status === 'not_achieved') {
            gradeCap = capGrade(gradeCap, 'C');
            reasons.push('CVS not achieved—primary CTD objective failed. Stricter cap applied.');
        }

        if (phase_id === 'CalotTriangleDissection' && objectiveJudgment.cvs_status === 'partial') {
            gradeCap = capGrade(gradeCap, 'B');
            reasons.push('CVS partial—phase grade capped until full clearance confirmed.');
        }

        return { safetyCap, gradeCap, policyReasons: reasons };
    }

    function getAllKnownRoles() {
        const s = new Set();
        const weights = getRoleMetricWeights();
        for (const m of Object.values(weights)) {
            for (const r of Object.keys(m)) s.add(r);
        }
        return s;
    }

    /** role = hint; findings = truth. 若 findings 与 role 语义冲突，降权 */
    const ROLE_CONTRADICTING_FINDINGS = {
        best_exposure: ['cvs_partial', 'exposure_insufficient', 'ambiguous', 'obscur'],
        first_structure_exposure: ['cvs_not_achieved', 'ambiguous', 'incomplete_clearance'],
        final_cvs_state: ['cvs_not_achieved', 'incomplete_clearance', 'ambiguous'],
        cvs_achieved: ['cvs_not_achieved', 'cvs_partial'],
        meaningful_progress: ['stalled', 'stalled_dissection', 'repeated_attempts'],
        cvs_progression: ['unsafe_progression', 'cvs_not_achieved'],
        result_state: ['cvs_not_achieved', 'incomplete']
    };

    function findingsContradictRole(findings, role) {
        const patterns = ROLE_CONTRADICTING_FINDINGS[role];
        if (!patterns || !findings?.length) return false;
        const types = (findings || []).map(f => (f.type || '').toLowerCase()).join(' ');
        return patterns.some(p => types.includes(p));
    }

    /**
     * LAYER 3: 按 role 分维度加权；role 为 hint，findings 为 truth
     * - findings 与 role 冲突时降权 (×0.5)
     * - penalty roles: 其低分主动拉低
     */
    function computeWeightedScores(selectedClips, clipAnalyses, policyCaps, phaseObjective) {
        const metrics = ['visibility', 'safety', 'efficiency'];
        const clipToScoreKey = { visibility: 'exposure_quality', safety: 'technical_control', efficiency: 'progression_quality' };
        const scores = {};
        const knownRoles = getAllKnownRoles();
        const unknownRolesLogged = new Set();
        const roleWeightsMap = getRoleMetricWeights();
        const penaltyRolesMap = getPenaltyRoles();
        const isCTD = phaseObjective?.phase_id === 'CalotTriangleDissection';

        for (const metric of metrics) {
            const roleWeights = roleWeightsMap[metric];
            const scoreKey = clipToScoreKey[metric];
            const penaltyRoles = penaltyRolesMap[metric] || [];
            let sum = 0;
            let wSum = 0;
            let penaltyWorst = 5;

            for (let i = 0; i < selectedClips.length; i++) {
                const sc = selectedClips[i];
                const ca = clipAnalyses[i] || {};
                if (isCTD && sc.clip?._is_final_cvs_window) {
                    continue;
                }
                const role = sc.role || 'transition';
                const weight = roleWeights[role];
                if (weight === undefined || weight <= 0) {
                    if (!knownRoles.has(role) && !unknownRolesLogged.has(role)) {
                        unknownRolesLogged.add(role);
                        console.warn('[VLM Aggregator] unknown role (未在任一 metric 定义):', role, '→ 跳过');
                    }
                    continue;
                }

                let val = ca.scores?.[scoreKey];
                if (val === undefined && scoreKey === 'technical_control') {
                    val = ca.scores?.safety_risk === 'high' ? 1.5 : ca.scores?.safety_risk === 'moderate' ? 3 : 4;
                }
                if (typeof val !== 'number') val = 3;

                const contradict = findingsContradictRole(ca.findings, role);
                let effectiveWeight = weight;
                if (contradict) effectiveWeight = weight * 0.5;

                if (penaltyRoles.includes(role) && val <= PENALTY_SCORE_THRESHOLD) {
                    penaltyWorst = Math.min(penaltyWorst, val);
                }

                const importance = sc.importance ?? 0.7;
                const w = effectiveWeight * importance;
                sum += val * w;
                wSum += w;
            }

            let raw = wSum > 0 ? sum / wSum : 3;
            raw = Math.round(raw * 2) / 2;
            raw = Math.min(5, Math.max(1, raw));
            if (penaltyWorst <= PENALTY_SCORE_THRESHOLD) {
                raw = Math.min(raw, PENALTY_CAP);
                if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
                    console.log('[VLM Aggregator] Layer3 惩罚触发:', metric, 'penalty clip 最低', penaltyWorst, '→ cap 到', raw);
                }
            }
            // CTD：真实腹腔镜视野很少满分；在未见极端惩罚 clip 时略上调 visibility，避免与常规烟雾/薄血膜过度对齐为低分
            if (metric === 'visibility' && isCTD && penaltyWorst > PENALTY_SCORE_THRESHOLD) {
                raw = Math.min(5, Math.round((raw + 0.35) * 2) / 2);
            }
            scores[metric] = raw;
        }

        scores.visibility = scores.visibility ?? 3;
        scores.safety = Math.min(scores.safety ?? 3, policyCaps.safetyCap);
        scores.efficiency = scores.efficiency ?? 3;

        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            console.log('[VLM Aggregator] Layer3 分维度 (CTD 不含 final 15s 窗口 clip): visibility←暴露, safety←过程 unsafe, efficiency←事件效率');
        }

        return scores;
    }

    function aggregate(selectedClips, clipAnalyses, phaseObjective, options) {
        const opts = options || {};
        const dedicatedFinalCVS = opts.dedicatedFinalCVS || null;
        const phase_id = phaseObjective?.phase_id || 'Preparation';
        const isCTD = phase_id === 'CalotTriangleDissection';

        const findings = [];
        for (let i = 0; i < clipAnalyses.length; i++) {
            const ca = clipAnalyses[i] || {};
            const sc = selectedClips[i];
            for (const f of ca.findings || []) {
                findings.push({
                    ...f,
                    clip_id: ca.clip_id,
                    role: sc?.role,
                    clip_t_center: sc?.clip?.t_center,
                    _is_final_cvs_clip: !!sc?.clip?._is_final_cvs_window,
                    primary_metric: sc?.primary_metric || sc?.clip?.primary_metric || undefined
                });
            }
        }

        if (findings.length === 0) {
            findings.push({
                id: 'no_finding',
                type: 'no_specific_finding',
                severity: 'info',
                description: 'No critical findings in selected clips.',
                objective_dimension: 'general'
            });
        }

        const objectiveJudgment = judgeObjective(selectedClips, clipAnalyses, phaseObjective, { dedicatedFinalCVS });
        const policyCaps = applyPolicyCaps(selectedClips, clipAnalyses, objectiveJudgment, phase_id);
        const scores = computeWeightedScores(selectedClips, clipAnalyses, policyCaps, phaseObjective);

        const visibility = scores.visibility ?? 3;
        const safety = scores.safety ?? 3;
        const efficiency = scores.efficiency ?? 3;
        const techAvg = (visibility + safety + efficiency) / 3;
        /** CTD: CVS 终态主导（~72%），三维度技术分为辅助（~28%）；非 CTD 仍为三维度均值 */
        let avg = techAvg;
        if (isCTD && dedicatedFinalCVS && dedicatedFinalCVS.cvs_status) {
            const st = dedicatedFinalCVS.cvs_status;
            const cvsAnchor = st === 'achieved' ? 4.5 : st === 'partial' ? 3.25 : 2.0;
            avg = 0.72 * cvsAnchor + 0.28 * techAvg;
        }
        let overall_phase_grade = mapGrade(avg);

        if (typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG)) {
            console.log('[VLM Aggregator] Layer1 客观判断:', objectiveJudgment.status, '|', objectiveJudgment.reason);
            if (phase_id === 'CalotTriangleDissection') console.log('[VLM Aggregator] Layer1 CVS 详情见上方 CTD CVS 判断详情');
            console.log('[VLM Aggregator] Layer2 策略限制: gradeCap=', policyCaps.gradeCap, 'safetyCap=', policyCaps.safetyCap);
            (policyCaps.policyReasons || []).forEach(r => console.log('    ', r));
            const dbgLine = isCTD && dedicatedFinalCVS?.cvs_status
                ? `CTD 综合=0.72×CVS锚(${dedicatedFinalCVS.cvs_status})+0.28×技术(${techAvg.toFixed(2)})→${avg.toFixed(2)}`
                : `平均=${techAvg.toFixed(2)}→${avg.toFixed(2)}`;
            console.log('[VLM Aggregator] Layer3 加权分数:', scores, '|', dbgLine, '| grade=', mapGrade(avg), 'cap 后:', capGrade(mapGrade(avg), policyCaps.gradeCap));
        }
        overall_phase_grade = capGrade(overall_phase_grade, policyCaps.gradeCap);

        const recommendations = [];
        if (isCTD) {
            const templates = phaseObjective?.recommendation_templates || {};
            if (objectiveJudgment.cvs_status === 'not_achieved') {
                recommendations.push(templates.cvs_not_achieved || 'Critical View of Safety not achieved. Do not clip until structures clearly exposed.');
            } else if (objectiveJudgment.cvs_status === 'partial') {
                recommendations.push(templates.cvs_partial || 'Ensure cystic duct and artery clearly identified before clipping.');
            } else if (objectiveJudgment.cvs_status === 'achieved') {
                recommendations.push(templates.cvs_achieved || 'CVS established appropriately.');
            }
        }
        if (recommendations.length === 0) {
            recommendations.push(phaseObjective?.recommendation_templates?.improve || 'Review technique for this phase.');
        }

        const cvsAssessment = isCTD ? {
            status: objectiveJudgment.cvs_status || 'partial',
            reason: objectiveJudgment.cvs_reason || objectiveJudgment.reason || 'CVS assessment from clip analyses.',
            final_state: objectiveJudgment.cvs_assessment?.final_state || 'partial',
            path_reliability: objectiveJudgment.cvs_assessment?.path_reliability || 'borderline',
            overall_status: objectiveJudgment.cvs_assessment?.overall_status || objectiveJudgment.status,
            dual_clip_results: dedicatedFinalCVS?.dual_clip_results || null
        } : null;

        return {
            phase_id,
            objective_assessment: {
                status: objectiveJudgment.status,
                reason: objectiveJudgment.reason,
                policy_reasons: policyCaps.policyReasons
            },
            scores: {
                visibility,
                safety,
                efficiency,
                ...scores
            },
            overall_phase_grade,
            overall_phase_summary: `Phase assessed from ${selectedClips.length} key clip(s). ${objectiveJudgment.reason}`,
            findings,
            findings_by_metric_tag: groupFindingsByMetricTags(findings),
            recommended_evidence: [],
            recommendations,
            cvs_assessment: cvsAssessment,
            grading_priority: phaseObjective?.objective?.grading_priority
        };
    }

    global.PhaseAssessmentAggregator = {
        aggregate,
        judgeObjective,
        applyPolicyCaps,
        computeWeightedScores,
        groupFindingsByMetricTags,
        ROLE_METRIC_WEIGHTS
    };
})(typeof window !== 'undefined' ? window : globalThis);
