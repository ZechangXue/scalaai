/**
 * Scala AI Training Report Template Generator
 * Professional clinical training report with grounded evidence
 */

/**
 * Generate timeline ruler marks
 */
function generateTimelineRuler(totalDuration) {
    const marks = [];
    const intervals = totalDuration > 300 ? 60 : totalDuration > 120 ? 30 : 10; // 1min, 30s, or 10s intervals
    
    for (let t = 0; t <= totalDuration; t += intervals) {
        const percent = (t / totalDuration) * 100;
        marks.push(`
            <div class="ruler-mark" style="left: ${percent}%">
                <div class="ruler-tick"></div>
                <div class="ruler-label">${formatTime(t)}</div>
            </div>
        `);
    }
    
    return marks.join('');
}

/**
 * Generate metric score bar (progress bar visualization)
 */
function generateScoreBar(score, maxScore = 5, metricType = 'visibility') {
    const percentage = (score / maxScore) * 100;
    
    // 根据指标类型选择颜色
    let barColorClass = '';
    if (metricType === 'safety') {
        barColorClass = 'score-bar-safety';
    } else if (metricType === 'efficiency') {
        barColorClass = 'score-bar-efficiency';
    }
    
    return `
        <div class="score-bar-container-report">
            <div class="score-bar-report ${barColorClass}" style="width: ${percentage}%"></div>
            <span class="score-numeric-report">${score}/${maxScore}</span>
        </div>
    `;
}

/**
 * Generate complete Scala AI Training Report HTML
 */
function generateReportHTML(report) {
    return `
        <div class="scala-report">
            <!-- Back Button -->
            <button class="btn btn-link back-btn no-print" onclick="showView('analysis')">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="15 18 9 12 15 6"></polyline>
                </svg>
                Back to Analysis
            </button>
            
            <!-- Export Actions -->
            <div class="report-actions no-print">
                <button class="btn btn-secondary" onclick="exportReportJSON()">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                    </svg>
                    Export JSON
                </button>
                <button class="btn btn-primary" onclick="exportReportPDF()">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="7 10 12 15 17 10"></polyline>
                        <line x1="12" y1="15" x2="12" y2="3"></line>
                    </svg>
                    Download PDF
                </button>
            </div>
            
            ${generateCoverSection(report)}
            ${report.clinical_executive ? generateClinicalExecutiveSummary(report) : generateExecutiveSummary(report)}
            ${report.training_summary ? generateTrainingSummarySection(report) : ''}
            ${report.skill_profile ? generateSkillProfileSection(report) : ''}
            ${report.surgical_narrative ? generateSurgicalNarrativeSection(report) : ''}
            ${generateTimelineSection(report)}
            ${generatePhaseSections(report)}
            ${generateRecommendationsSection(report)}
            ${generateAppendix(report)}
        </div>
    `;
}

/**
 * SECTION 1: Cover / Header
 */
function generateCoverSection(report) {
    return `
        <div class="report-cover page-break">
            <div class="report-logo">
                <div class="logo-circle">S</div>
                <div class="logo-text">SCALA AI</div>
            </div>
            <h1 class="report-title">${report.report_type}</h1>
            
            <div class="report-header-info">
                <div class="info-grid">
                    <div class="info-row">
                        <span class="info-label">Case Name:</span>
                        <span class="info-value">${report.case_name}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Video / Job ID:</span>
                        <span class="info-value mono-text">${report.case_id || '—'}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Surgery type:</span>
                        <span class="info-value">${report.surgery_type || '—'}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Report type:</span>
                        <span class="info-value">${report.report_type || 'Assessment'}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Evaluator source:</span>
                        <span class="info-value">${report.evaluator || 'AI'}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Date:</span>
                        <span class="info-value">${report.created_at_display}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Surgeon:</span>
                        <span class="info-value">${report.surgeon || 'N/A'}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Institution:</span>
                        <span class="info-value">${report.institution}</span>
                    </div>
                </div>
            </div>
            
            <div class="model-versions">
                <h3 class="versions-title">Model Versions</h3>
                <div class="versions-grid">
                    <div class="version-item">
                        <span class="version-label">Segmentation:</span>
                        <span class="version-value">${report.model_versions.segmentation}</span>
                    </div>
                    <div class="version-item">
                        <span class="version-label">Phase Detection:</span>
                        <span class="version-value">${report.model_versions.phase_detection}</span>
                    </div>
                    <div class="version-item">
                        <span class="version-label">Scoring Rubric:</span>
                        <span class="version-value">${report.model_versions.scoring_rubric}</span>
                    </div>
                    ${report.model_versions.vlm_display ? `
                    <div class="version-item">
                        <span class="version-label">VLM / display:</span>
                        <span class="version-value mono-text">${report.model_versions.vlm_display}</span>
                    </div>` : ''}
                </div>
            </div>
            ${report.phases && report.phases.length ? `
            <div class="phases-assessed-row">
                <span class="info-label">Phase(s) assessed:</span>
                <span class="info-value">${report.phases.map(p => p.phase_name).join(' · ')}</span>
            </div>` : ''}
        </div>
    `;
}

/**
 * SECTION 2: Executive Summary
 */
function generateExecutiveSummary(report) {
    return `
        <div class="report-section executive-summary page-break">
            <h2 class="section-title">Executive Summary</h2>
            
            <div class="overall-grade-block">
                <div class="grade-display grade-${report.overall_summary.overall_grade}">
                    ${report.overall_summary.overall_grade}
                </div>
                <p class="grade-interpretation">${report.overall_summary.grade_interpretation}</p>
            </div>
            
            <div class="metrics-summary">
                <div class="metric-card">
                    <div class="metric-icon">👁️</div>
                    <div class="metric-content">
                        <div class="metric-label">Visibility</div>
                        <div class="metric-value">${report.overall_summary.avg_visibility}<span class="metric-max">/5</span></div>
                    </div>
                </div>
                <div class="metric-card">
                    <div class="metric-icon">🛡️</div>
                    <div class="metric-content">
                        <div class="metric-label">Safety & Technique</div>
                        <div class="metric-value">${report.overall_summary.avg_safety}<span class="metric-max">/5</span></div>
                    </div>
                </div>
                <div class="metric-card">
                    <div class="metric-icon">⚡</div>
                    <div class="metric-content">
                        <div class="metric-label">Efficiency</div>
                        <div class="metric-value">${report.overall_summary.avg_efficiency}<span class="metric-max">/5</span></div>
                    </div>
                </div>
                <div class="metric-card">
                    <div class="metric-icon">${report.overall_summary.bleeding_complication > 0 ? '⚠️' : '✓'}</div>
                    <div class="metric-content">
                        <div class="metric-label">Bleeding Status</div>
                        <div class="metric-value">
                            <div style="font-size: 14px; line-height: 1.6;">
                                ${report.overall_summary.bleeding_no ? `<span style="color: #059669;">No bleeding: ${report.overall_summary.bleeding_no}</span><br>` : ''}
                                ${report.overall_summary.bleeding_controlled ? `<span style="color: #2563EB;">Controlled: ${report.overall_summary.bleeding_controlled}</span><br>` : ''}
                                ${report.overall_summary.bleeding_complication ? `<span style="color: #D97706;">Complication: ${report.overall_summary.bleeding_complication}</span>` : ''}
                            </div>
                        </div>
                    </div>
                </div>
                <div class="metric-card">
                    <div class="metric-icon">📊</div>
                    <div class="metric-content">
                        <div class="metric-label">Phases Evaluated</div>
                        <div class="metric-value">${report.overall_summary.total_phases}</div>
                    </div>
                </div>
            </div>
            
            <div class="key-findings-block">
                <h3 class="subsection-title">Key Findings</h3>
                <ul class="findings-list">
                    ${report.key_findings.map(finding => `
                        <li class="finding-item">${finding}</li>
                    `).join('')}
                </ul>
            </div>
        </div>
    `;
}

/**
 * Executive summary — clinical layout (overall judgment + paragraph + top 3 priorities)
 */
function generateClinicalExecutiveSummary(report) {
    const ce = report.clinical_executive;
    if (!ce) return generateExecutiveSummary(report);
    const pri = (ce.top_priorities || []).slice(0, 3);
    return `
        <div class="report-section executive-summary clinical-exec page-break">
            <h2 class="section-title">Executive Summary</h2>
            <div class="clinical-exec-grid">
                <div class="clinical-exec-block">
                    <h3 class="subsection-title">A. Overall judgment</h3>
                    <ul class="clinical-judgment-list">
                        <li><strong>Overall phase status:</strong> ${titleCaseLabel(ce.overall_phase_status)}</li>
                        <li><strong>Readiness to proceed:</strong> ${humanizeReadiness(ce.readiness_to_proceed)}</li>
                        <li><strong>Overall grade:</strong> <span class="grade-pill grade-${ce.overall_grade}">${ce.overall_grade || '—'}</span></li>
                    </ul>
                </div>
            </div>
            <div class="clinical-exec-narrative">
                <h3 class="subsection-title">B. Summary</h3>
                <p class="clinical-paragraph">${ce.paragraph || ''}</p>
            </div>
            ${pri.length ? `
            <div class="clinical-top-priorities">
                <h3 class="subsection-title">C. Top 3 priorities</h3>
                <ol class="clinical-priority-ol">
                    ${pri.map(p => `<li>${p}</li>`).join('')}
                </ol>
            </div>` : ''}
            <div class="metrics-summary compact-metrics">
                ${report.overall_summary ? `
                <p class="hint-text">Mean scores across submitted phases: Visibility ${report.overall_summary.avg_visibility}/5 · Safety ${report.overall_summary.avg_safety}/5 · Efficiency ${report.overall_summary.avg_efficiency}/5</p>
                ` : ''}
            </div>
        </div>
    `;
}

function renderMiniEvidence(ev, label) {
    if (!ev) return `<p class="evidence-missing"><em>${label}: no representative frame.</em></p>`;
    const timeDisp = ev.timestamp_display
        || (typeof ev.timestamp === 'number' && typeof formatTime === 'function' ? formatTime(ev.timestamp) : '');
    const img = ev.image_data
        ? `<img src="${ev.image_data}" alt="" class="evidence-mini-img" />`
        : `<div class="evidence-mini-placeholder">${timeDisp || '—'}</div>`;
    return `
        <div class="evidence-mini">
            <div class="evidence-mini-thumb">${img}<span class="evidence-mini-time">${timeDisp}</span></div>
            <p class="evidence-mini-cap">${(ev.rationale || '').slice(0, 220)}</p>
        </div>
    `;
}

function humanizeCvsStatus(s) {
    const x = String(s || '').toLowerCase();
    if (x === 'achieved') return 'Achieved';
    if (x === 'partial') return 'Partial';
    if (x === 'not_achieved') return 'Not achieved';
    return String(s || '—').replace(/_/g, ' ');
}

function humanizePathReliability(s) {
    const x = String(s || '').toLowerCase();
    if (x === 'safe') return 'Safe';
    if (x === 'borderline') return 'Borderline';
    if (x === 'unsafe') return 'Unsafe';
    return String(s || '—').replace(/_/g, ' ');
}

function humanizeReadiness(s) {
    const x = String(s || '').toLowerCase();
    if (x === 'safe to proceed') return 'Safe to proceed';
    if (x === 'caution') return 'Caution';
    if (x === 'not safe to proceed') return 'Not safe to proceed';
    return String(s || '—');
}

function titleCaseLabel(s) {
    if (!s) return '—';
    return String(s).replace(/_/g, ' ').replace(/\b\w/g, ch => ch.toUpperCase());
}

/**
 * CTD phase — dimension-organized clinical report (no raw finding dump)
 */
function generateClinicalPhaseSection(phase) {
    const c = phase.clinical;
    if (!c || !c.is_ctd) return '';
    const po = c.phase_objective_block || {};
    const fj = c.final_judgment || {};
    const fjm = c.five_metrics || [];
    const mt = c.metric_table || [];
    const rc = c.root_cause || {};
    const tf = c.training_focus || {};
    const ap = c.appendix_trace || {};

    const metricsHtml = fjm.map(m => {
        const ev = m.evidence || {};
        const pos = renderMiniEvidence(ev.positive, 'Positive');
        const neg = renderMiniEvidence(ev.negative, 'Negative');
        const strengthsArr = Array.isArray(m.strengths) ? m.strengths : [];
        const deficitsArr = Array.isArray(m.deficits) ? m.deficits : (m.deficits ? [m.deficits] : []);
        return `
        <div class="clinical-metric-card">
            <h4 class="clinical-metric-title">${m.title}</h4>
            <p><strong>Status / rating:</strong> ${m.rating_word || m.status} · <strong>Completion:</strong> ${m.completion_pct}%</p>
            <p><strong>Strengths:</strong> ${strengthsArr.map(s => `<span class="pill">${s}</span>`).join(' ') || '—'}</p>
            <p><strong>Deficits:</strong> ${deficitsArr.map(s => `<span class="pill">${s}</span>`).join(' ') || '—'}</p>
            <p><strong>Why below target:</strong> ${m.why_below || '—'}</p>
            <p class="hint-text">${m.evidence_note || ''}</p>
            <div class="metric-evidence-row">
                <div class="metric-ev-col"><strong>Supporting evidence</strong>${pos}</div>
                <div class="metric-ev-col"><strong>Challenging evidence</strong>${neg}</div>
            </div>
            <ul class="improvement-ul">${(m.improvement || []).map(x => `<li>${x}</li>`).join('')}</ul>
        </div>`;
    }).join('');

    const tableRows = mt.map(row => `
        <tr><td>${row.domain}</td><td>${row.status}</td><td>${row.completion}</td><td>${row.main_reason}</td></tr>
    `).join('');

    return `
        <div class="report-section phase-section clinical-phase page-break" id="${phase.phase_id}">
            <div class="phase-header">
                <div class="phase-header-left">
                    <div class="phase-number-badge">${phase.phase_number}</div>
                    <div class="phase-header-info">
                        <h2 class="phase-title">${phase.phase_name}</h2>
                        <div class="phase-meta">
                            <span class="phase-time">${phase.time_range}</span>
                            <span class="phase-assessed-by">Evaluator: ${phase.assessed_by}</span>
                        </div>
                    </div>
                </div>
                <div class="phase-grade-badge grade-${phase.phase_grade}">${phase.phase_grade}</div>
            </div>

            <div class="clinical-section">
                <h3 class="section-title-sm">Phase objective</h3>
                <p class="primary-goal">${po.primary_goal || ''}</p>
                ${(po.success_criteria || []).length ? `
                <h4 class="subsection-title">Success criteria</h4>
                <ul>${po.success_criteria.map(s => `<li>${s}</li>`).join('')}</ul>` : ''}
                ${(po.failure_modes || []).length ? `
                <h4 class="subsection-title">Failure modes (what we penalize)</h4>
                <ul>${po.failure_modes.map(s => `<li>${s}</li>`).join('')}</ul>` : ''}
            </div>

            <div class="clinical-section final-judgment-box">
                <h3 class="section-title-sm">Final judgment (isolated)</h3>
                <ul class="fj-list">
                    <li><strong>Final CVS status:</strong> ${humanizeCvsStatus(fj.cvs_status)}</li>
                    <li><strong>Path reliability:</strong> ${humanizePathReliability(fj.path_reliability)}</li>
                    <li><strong>Readiness to proceed:</strong> ${humanizeReadiness(fj.readiness_to_proceed)}</li>
                </ul>
                <p class="fj-interpret"><strong>Interpretation:</strong> ${fj.interpretation || ''}</p>
            </div>

            <div class="clinical-section">
                <h3 class="section-title-sm">Core metrics assessment</h3>
                ${metricsHtml}
            </div>

            <div class="clinical-section">
                <h3 class="section-title-sm">Metric summary table</h3>
                <table class="clinical-metric-table">
                    <thead><tr><th>Domain</th><th>Status</th><th>Completion</th><th>Main reason below target</th></tr></thead>
                    <tbody>${tableRows}</tbody>
                </table>
            </div>

            <div class="clinical-section">
                <h3 class="section-title-sm">Root cause analysis</h3>
                <h4>Immediate causes</h4>
                <ul>${(rc.immediate || []).map(x => `<li>${x}</li>`).join('')}</ul>
                <h4>Contributing factors</h4>
                <ul>${(rc.contributing || []).map(x => `<li>${x}</li>`).join('')}</ul>
                <p><strong>Training implication:</strong> ${rc.training_implication || ''}</p>
            </div>

            <div class="clinical-section">
                <h3 class="section-title-sm">Recommendations / training focus</h3>
                <h4>Immediate correction</h4>
                <ul>${(tf.immediate_correction || []).map(x => `<li>${x}</li>`).join('')}</ul>
                <h4>Technique improvement</h4>
                <ul>${(tf.technique_improvement || []).map(x => `<li>${x}</li>`).join('')}</ul>
                <h4>Training focus</h4>
                <ul>${(tf.training_focus || []).map(x => `<li>${x}</li>`).join('')}</ul>
            </div>

            ${phase.recommendations && phase.recommendations.length ? `
            <div class="clinical-section">
                <h3 class="section-title-sm">Phase recommendations (system)</h3>
                <ul>${phase.recommendations.map(r => `<li>${typeof r === 'string' ? r : r.text || r.description || ''}</li>`).join('')}</ul>
            </div>` : ''}

            <div class="clinical-section appendix-trace-box">
                <h3 class="section-title-sm">Appendix — trace &amp; provenance</h3>
                <ul class="trace-list">
                    <li><strong>Scoring source:</strong> ${ap.scoring_source || '—'}</li>
                    <li><strong>Display synthesis:</strong> ${ap.scores_source || 'aggregator only'}</li>
                    <li><strong>Clips analyzed:</strong> ${ap.segments_count ?? '—'}</li>
                </ul>
            </div>
        </div>
    `;
}

/**
 * SECTION 2a: Training Summary (critical issues, strengths, priority focus)
 */
function generateTrainingSummarySection(report) {
    const ts = report.training_summary;
    if (!ts) return '';
    return `
        <div class="report-section training-summary-section page-break">
            <h2 class="section-title">Training Summary</h2>
            <p class="section-description">Critical issues to address and strengths to maintain.</p>
            
            ${ts.critical_issues && ts.critical_issues.length > 0 ? `
            <div class="training-summary-block critical-issues">
                <h3 class="subsection-title critical">Critical Issues</h3>
                <ul class="training-summary-list">
                    ${ts.critical_issues.map(i => {
                        const sev = i.severity || 'medium';
                        const badge = sev ? `<span class="severity-badge severity-${sev}">${sev.toUpperCase()}</span>` : '';
                        return `
                        <li class="critical" id="${i.id || ''}">
                            ${badge} <strong>${i.type}</strong> in ${i.phase}: ${i.description}
                            ${i.evidence_ts != null ? ` <span class="evidence-ts">(${formatTime(i.evidence_ts)})</span>` : ''}
                        </li>
                    `}).join('')}
                </ul>
            </div>
            ` : ''}
            
            ${ts.strengths && ts.strengths.length > 0 ? `
            <div class="training-summary-block strengths">
                <h3 class="subsection-title strength">Strengths</h3>
                <ul class="training-summary-list">
                    ${ts.strengths.map(s => `
                        <li class="strength">${s.phase}: ${s.description}</li>
                    `).join('')}
                </ul>
            </div>
            ` : ''}
            
            ${ts.priority_focus && ts.priority_focus.length > 0 ? `
            <div class="training-summary-block priority-focus">
                <h3 class="subsection-title">Priority Focus</h3>
                <ol class="training-summary-list priority-list">
                    ${ts.priority_focus.map((p, idx) => `
                        <li class="${p.type === 'safety' ? 'priority-high' : ''}">${p.type}: ${p.phase} — ${p.issue}</li>
                    `).join('')}
                </ol>
            </div>
            ` : ''}
        </div>
    `;
}

/**
 * SECTION 2b: Skill Profile
 */
function generateSkillProfileSection(report) {
    const sp = report.skill_profile;
    if (!sp) return '';
    return `
        <div class="report-section skill-profile-section page-break">
            <h2 class="section-title">Skill Profile</h2>
            <div class="skill-profile-grid">
                <div class="skill-profile-item">
                    <span class="skill-label">Exposure Control</span>
                    ${generateScoreBar(sp.exposure_control, 5, 'visibility')}
                </div>
                <div class="skill-profile-item">
                    <span class="skill-label">Instrument Safety</span>
                    ${generateScoreBar(sp.instrument_safety, 5, 'safety')}
                </div>
                <div class="skill-profile-item">
                    <span class="skill-label">Procedure Progression</span>
                    ${generateScoreBar(sp.procedure_progression, 5, 'efficiency')}
                </div>
            </div>
            ${sp.overall_interpretation ? `
            <div class="skill-profile-interpretation">
                <p>${sp.overall_interpretation}</p>
            </div>
            ` : ''}
        </div>
    `;
}

/**
 * SECTION 2c: Surgical Narrative
 */
function generateSurgicalNarrativeSection(report) {
    const narrative = report.surgical_narrative;
    if (!narrative) return '';
    return `
        <div class="report-section surgical-narrative-section page-break">
            <h2 class="section-title">Surgical Narrative</h2>
            <p class="surgical-narrative-text">${narrative}</p>
        </div>
    `;
}

/**
 * SECTION 3: Procedure Timeline
 */
function generateTimelineSection(report) {
    return `
        <div class="report-section timeline-section page-break">
            <h2 class="section-title">Procedure Timeline</h2>
            <p class="section-description">Color-coded surgical phases with timestamps. Click phase blocks to jump to detailed assessment.</p>
            
            <div class="timeline-visualization">
                <div class="timeline-track">
                    ${report.timeline.phases.map(phase => {
                        const startPercent = (phase.start_time / report.timeline.total_duration) * 100;
                        const widthPercent = ((phase.end_time - phase.start_time) / report.timeline.total_duration) * 100;
                        return `
                            <a href="#${phase.anchor_id}" class="timeline-phase-block no-print" 
                               style="left: ${startPercent}%; width: ${widthPercent}%; background: ${phase.color};">
                                <div class="timeline-phase-label">${phase.phase_name}</div>
                                <div class="timeline-phase-time">${formatTime(phase.start_time)}-${formatTime(phase.end_time)}</div>
                            </a>
                            <div class="timeline-phase-block print-only" 
                               style="left: ${startPercent}%; width: ${widthPercent}%; background: ${phase.color};">
                                <div class="timeline-phase-label">${phase.phase_name}</div>
                                <div class="timeline-phase-time">${formatTime(phase.start_time)}-${formatTime(phase.end_time)}</div>
                            </div>
                        `;
                    }).join('')}
                </div>
                <div class="timeline-ruler">
                    ${generateTimelineRuler(report.timeline.total_duration)}
                </div>
            </div>
        </div>
    `;
}

/**
 * SECTION 4: Phase-by-Phase Detailed Assessment
 * Structure: objective → judgment → findings → evidence → recommendations
 */
function generatePhaseSections(report) {
    return report.phases.map(phase => {
        if (phase.clinical && phase.clinical.is_ctd) {
            return generateClinicalPhaseSection(phase);
        }
        const isCTD = phase.phase_id === 'CalotTriangleDissection' || phase.phase_id_internal === 'CalotTriangleDissection';
        const objective = phase.phase_objective?.objective;
        const primaryGoal = objective && typeof objective === 'object' ? objective.primary_goal : (phase.phase_objective?.objective || '');
        const objAssessment = phase.objective_assessment;

        return `
        <div class="report-section phase-section page-break" id="${phase.phase_id}">
            <!-- Phase Header -->
            <div class="phase-header">
                <div class="phase-header-left">
                    <div class="phase-number-badge">${phase.phase_number}</div>
                    <div class="phase-header-info">
                        <h2 class="phase-title">${phase.phase_name}</h2>
                        <div class="phase-meta">
                            <span class="phase-time">${phase.time_range}</span>
                            <span class="phase-duration">(${phase.duration}s)</span>
                            <span class="phase-assessed-by">Assessed by: ${phase.assessed_by}</span>
                        </div>
                    </div>
                </div>
                <div class="phase-grade-badge grade-${phase.phase_grade}">
                    ${phase.phase_grade}
                </div>
            </div>

            ${primaryGoal ? `
            <div class="phase-objective-box" style="margin: 1rem 0; padding: 1rem; background: #f0fdf4; border-left: 4px solid #22c55e; border-radius: 4px;">
                <h4 class="subsection-title">Phase Objective</h4>
                <p>${primaryGoal}</p>
            </div>
            ` : ''}

            ${objAssessment ? `
            <div class="phase-judgment-box" style="margin: 1rem 0; padding: 1rem; background: #eff6ff; border-left: 4px solid #3b82f6; border-radius: 4px;">
                <h4 class="subsection-title">Final Judgment</h4>
                <p><strong>Status:</strong> ${objAssessment.status || 'N/A'}</p>
                <p>${objAssessment.reason || ''}</p>
            </div>
            ` : ''}

            ${isCTD && phase.cvs_assessment ? `
            <div class="cvs-assessment-box" style="margin: 1rem 0; padding: 1rem; background: #fef3c7; border-left: 4px solid #f59e0b; border-radius: 4px;">
                <h4 class="subsection-title">Critical View of Safety (CVS)</h4>
                <p><strong>Status:</strong> ${phase.cvs_assessment.status || 'N/A'}</p>
                <p>${phase.cvs_assessment.reason || ''}</p>
            </div>
            ` : ''}

            ${phase.segments_analyzed && phase.segments_analyzed.length > 0 ? `
            <div class="selected-clips-box" style="margin: 1rem 0; padding: 1rem; background: #f8fafc; border-left: 4px solid #64748b; border-radius: 4px;">
                <h4 class="subsection-title">Key Clips Selected</h4>
                <ul style="margin: 0.5rem 0 0 1rem; list-style: none;">
                    ${phase.segments_analyzed.map((s, i) => `
                        <li style="margin-bottom: 0.5rem;"><strong>${i + 1}.</strong> ${s.time_range} — <em>${(s.type || 'clip').replace(/_/g, ' ')}</em>: ${s.reason || ''}</li>
                    `).join('')}
                </ul>
            </div>
            ` : ''}
            
            <!-- Score Breakdown -->
            <div class="score-breakdown">
                <h3 class="subsection-title">Performance Metrics</h3>
                <div class="metrics-grid">
                    <div class="metric-bar-item">
                        <div class="metric-bar-header">
                            <span class="metric-bar-label">Visibility</span>
                        </div>
                        ${generateScoreBar(phase.scores.visibility, 5, 'visibility')}
                    </div>
                    <div class="metric-bar-item">
                        <div class="metric-bar-header">
                            <span class="metric-bar-label">Safety & Technique</span>
                        </div>
                        ${generateScoreBar(phase.scores.safety, 5, 'safety')}
                    </div>
                    <div class="metric-bar-item">
                        <div class="metric-bar-header">
                            <span class="metric-bar-label">Efficiency</span>
                        </div>
                        ${generateScoreBar(phase.scores.efficiency, 5, 'efficiency')}
                    </div>
                    <div class="metric-bar-item">
                        <div class="metric-bar-header">
                            <span class="metric-bar-label">Bleeding Status</span>
                        </div>
                        <div class="bleeding-badge ${
                            phase.scores.bleeding === 'no_bleeding' ? 'bleeding-no' : 
                            phase.scores.bleeding === 'controlled_bleeding' ? 'bleeding-controlled' : 
                            'bleeding-complication'
                        }">
                            ${phase.scores.bleeding === 'no_bleeding' ? 'No bleeding' : 
                              phase.scores.bleeding === 'controlled_bleeding' ? 'Controlled bleeding' : 
                              'Bleeding complication'}
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Evidence Panel -->
            ${phase.evidence ? `
                <div class="evidence-panel">
                    <h3 class="subsection-title">Evidence Frames</h3>
                    <div class="evidence-grid">
                        ${phase.evidence.map(e => `
                            <div class="evidence-card">
                                <div class="evidence-thumbnail-report" id="report-evidence-${phase.phase_id}-${e.frame_index}">
                                    ${e.image_data ? `
                                        <img src="${e.image_data}" alt="Evidence at ${e.timestamp_display}" class="evidence-image-report">
                                        <span class="evidence-timestamp-overlay">${e.timestamp_display}</span>
                                    ` : `
                                        <div class="evidence-placeholder">
                                            <svg width="48" height="48" viewBox="0 0 24 24" fill="currentColor">
                                                <rect x="2" y="2" width="20" height="20" rx="2"/>
                                            </svg>
                                            <span class="evidence-timestamp">${e.timestamp_display}</span>
                                        </div>
                                    `}
                                </div>
                                <div class="evidence-tags">
                                    ${(e.metric_tags || []).map(tag => `<span class="evidence-tag tag-${tag}">${tag}</span>`).join('')}
                                </div>
                                ${e.supports_finding_type || e.supports_objective_dimension ? `
                                <p class="evidence-supports" style="font-size: 0.85rem; color: #64748b;"><strong>Supports:</strong> ${[e.supports_finding_type, e.supports_objective_dimension].filter(Boolean).join(' · ')}</p>
                                ` : ''}
                                <p class="evidence-rationale">${e.rationale || ''}</p>
                                ${e.teaching ? `
                                <div class="evidence-teaching">
                                    ${e.teaching.severity ? `<div class="teaching-severity"><span class="severity-badge severity-${e.teaching.severity}">${e.teaching.severity.toUpperCase()}</span></div>` : ''}
                                    <div class="teaching-row"><strong>WHAT:</strong> ${e.teaching.what_happened || e.rationale || '—'}</div>
                                    <div class="teaching-row"><strong>WHY:</strong> ${e.teaching.why_it_matters || '—'}</div>
                                    <div class="teaching-row"><strong>ACTION:</strong> ${e.teaching.what_to_do || '—'}</div>
                                </div>
                                ` : ''}
                            </div>
                        `).join('')}
                    </div>
                </div>
            ` : `
                <div class="evidence-panel">
                    <h3 class="subsection-title">Evidence Frames</h3>
                    <p class="no-evidence">No evidence frames captured for this phase.</p>
                </div>
            `}
            
            ${phase.raw_findings && phase.raw_findings.length > 0 ? `
            <div class="key-findings-box" style="margin: 1rem 0; padding: 1rem; background: #faf5ff; border-left: 4px solid #8b5cf6; border-radius: 4px;">
                <h4 class="subsection-title">Key Findings</h4>
                <ul style="margin: 0.5rem 0 0 1rem;">
                    ${phase.raw_findings.map(f => `
                        <li><strong>${(f.type || 'finding').replace(/_/g, ' ')}</strong>${f.count > 1 ? ` <em>(×${f.count})</em>` : ''} ${f.severity ? `(${f.severity})` : ''} — ${f.description || ''}</li>
                    `).join('')}
                </ul>
            </div>
            ` : ''}

            ${phase.recommendations && phase.recommendations.length > 0 ? `
            <div class="phase-recommendations-box" style="margin: 1rem 0; padding: 1rem; background: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 4px;">
                <h4 class="subsection-title">Phase Recommendations</h4>
                <ul style="margin: 0.5rem 0 0 1rem;">
                    ${phase.recommendations.map(r => `<li>${typeof r === 'string' ? r : r.text || r.description || JSON.stringify(r)}</li>`).join('')}
                </ul>
            </div>
            ` : ''}

            <!-- Findings & Notes -->
            <div class="findings-notes">
                <h3 class="subsection-title">Findings & Notes</h3>
                <div class="findings-grid">
                    <div class="findings-box went-well">
                        <h4 class="findings-box-title">✓ What Went Well</h4>
                        <ul>
                            ${phase.findings.went_well.map(item => `<li>${item}</li>`).join('')}
                        </ul>
                    </div>
                    <div class="findings-box to-improve">
                        <h4 class="findings-box-title">→ What to Improve</h4>
                        <ul>
                            ${phase.findings.to_improve.map(item => `<li>${item}</li>`).join('')}
                        </ul>
                    </div>
                </div>
                <div class="reviewer-notes">
                    <h4 class="reviewer-notes-title">Reviewer Notes</h4>
                    <p>${phase.notes}</p>
                </div>
            </div>
            
            <!-- Metric Rationale -->
            <div class="metric-rationale">
                <h3 class="subsection-title">Scoring Rationale</h3>
                <div class="rationale-grid">
                    <div class="rationale-item">
                        <strong>Visibility:</strong> ${phase.metric_rationale.visibility}
                    </div>
                    <div class="rationale-item">
                        <strong>Safety:</strong> ${phase.metric_rationale.safety}
                    </div>
                    <div class="rationale-item">
                        <strong>Efficiency:</strong> ${phase.metric_rationale.efficiency}
                    </div>
                </div>
                ${phase.temporal_context && (phase.temporal_context.visibility_trend || phase.temporal_context.safety_pattern || phase.temporal_context.bleeding_pattern || phase.temporal_context.progression_quality || phase.temporal_context.traction_quality || phase.temporal_context.dissection_continuity || phase.temporal_context.hesitation || phase.temporal_context.bleeding_control) ? `
                <div class="temporal-patterns-report">
                    <h4 class="temporal-title">Temporal Patterns (clip-level)</h4>
                    <div class="temporal-tags-report">
                        ${phase.temporal_context.visibility_trend ? `<span class="temporal-tag">Visibility: ${phase.temporal_context.visibility_trend}</span>` : ''}
                        ${phase.temporal_context.safety_pattern ? `<span class="temporal-tag">Safety: ${phase.temporal_context.safety_pattern.replace(/_/g, ' ')}</span>` : ''}
                        ${phase.temporal_context.bleeding_pattern ? `<span class="temporal-tag">Bleeding: ${phase.temporal_context.bleeding_pattern}</span>` : ''}
                        ${phase.temporal_context.progression_quality ? `<span class="temporal-tag">Efficiency: ${phase.temporal_context.progression_quality.replace(/_/g, ' ')}</span>` : ''}
                        ${phase.temporal_context.traction_quality ? `<span class="temporal-tag">Traction: ${phase.temporal_context.traction_quality}/5</span>` : ''}
                        ${phase.temporal_context.dissection_continuity ? `<span class="temporal-tag">Continuity: ${phase.temporal_context.dissection_continuity}/5</span>` : ''}
                        ${phase.temporal_context.hesitation ? `<span class="temporal-tag">Hesitation: ${phase.temporal_context.hesitation}</span>` : ''}
                        ${phase.temporal_context.bleeding_control ? `<span class="temporal-tag">Bleeding control: ${phase.temporal_context.bleeding_control}</span>` : ''}
                    </div>
                </div>
                ` : ''}
                ${phase.segments_analyzed && phase.segments_analyzed.length > 0 ? `
                <div class="segments-analyzed-report">
                    <h4 class="temporal-title">Segments Analyzed (clips used for scoring)</h4>
                    <ul class="segments-list">
                        ${phase.segments_analyzed.map(s => `
                            <li><span class="segment-time">${s.time_range}</span>
                                <span class="segment-type">${s.type.replace(/_/g, ' ')}</span>
                                ${s.reason ? `— ${s.reason}` : ''}
                            </li>
                        `).join('')}
                    </ul>
                </div>
                ` : ''}
            </div>
        </div>
    `;
    }).join('');
}

/**
 * SECTION 5: Training Recommendations
 */
function generateRecommendationsSection(report) {
    return `
        <div class="report-section recommendations-section page-break">
            <h2 class="section-title">Training Recommendations</h2>
            <p class="section-description">Actionable feedback based on observed performance, grounded in specific phases and timestamps.</p>
            
            <div class="recommendations-list">
                ${(report.recommendations || []).map((rec, idx) => {
                    const title = rec.title || rec.category || 'Recommendation';
                    const desc = rec.description || rec.text || '';
                    const priority = rec.priority || 'medium';
                    const linkedIssue = rec.linked_issue_id && report.training_summary?.critical_issues
                        ? report.training_summary.critical_issues.find(i => i.id === rec.linked_issue_id)
                        : null;
                    return `
                    <div class="recommendation-card priority-${priority}">
                        <div class="recommendation-header">
                            <span class="recommendation-number">${idx + 1}</span>
                            <span class="recommendation-category">${title}</span>
                            <span class="recommendation-priority priority-badge-${priority} ${priority === 'high' ? 'priority-high' : ''}">${(priority || 'medium').toUpperCase()}</span>
                        </div>
                        ${linkedIssue ? `
                        <div class="issue-link">
                            <strong>Linked Issue:</strong> ${linkedIssue.description}
                        </div>
                        <p class="recommendation-text"><strong>Recommendation:</strong> ${desc}</p>
                        ` : `
                        <p class="recommendation-text">${desc}</p>
                        `}
                        ${rec.phase_ref ? `
                            <div class="recommendation-reference">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                    <circle cx="12" cy="12" r="10"></circle>
                                    <polyline points="12 6 12 12 16 14"></polyline>
                                </svg>
                                <span>Reference: ${rec.phase_ref} ${rec.timestamp_ref ? `(${rec.timestamp_ref})` : ''}</span>
                            </div>
                        ` : ''}
                    </div>
                `}).join('')}
            </div>
        </div>
    `;
}

/**
 * SECTION 6: Appendix
 */
function generateAppendix(report) {
    return `
        <div class="report-section appendix-section page-break">
            <h2 class="section-title">Appendix</h2>
            
            <h3 class="subsection-title">Evidence Index</h3>
            <table class="evidence-index-table">
                <thead>
                    <tr>
                        <th>Phase #</th>
                        <th>Phase Name</th>
                        <th>Timestamp</th>
                        <th>Metrics</th>
                        <th>Evidence ID</th>
                    </tr>
                </thead>
                <tbody>
                    ${report.evidence_index.length > 0 ? report.evidence_index.map(e => `
                        <tr>
                            <td>${e.phase_number}</td>
                            <td>${e.phase_name}</td>
                            <td>${e.timestamp}</td>
                            <td>${e.metric_tags}</td>
                            <td class="mono-text">${e.evidence_id}</td>
                        </tr>
                    `).join('') : `
                        <tr>
                            <td colspan="5" class="text-center">No evidence frames captured</td>
                        </tr>
                    `}
                </tbody>
            </table>
            
            <h3 class="subsection-title">Export Files</h3>
            <div class="export-info">
                <p><strong>JSON Export:</strong> Available via "Export JSON" button</p>
                <p><strong>Report Generated:</strong> ${report.generated_at_display}</p>
                <p><strong>Report ID:</strong> <span class="mono-text">${report.case_id}</span></p>
            </div>
        </div>
    `;
}
