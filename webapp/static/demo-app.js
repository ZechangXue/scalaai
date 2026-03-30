/**
 * SCALA /demo 页面：仅上传视频 → 分割 → 加载 state → 仅 CalotTriangleDissection 阶段 VLM 评估 → Report
 * 依赖与 training 相同的 VLM 脚本栈；不加载 training-main.js。
 */
(function () {
    'use strict';

    const CALOT_ID = 'CalotTriangleDissection';
    let videoElement = null;
    /** 分割叠加视频（报告插图）；与 videoElementOriginal 分离 */
    let videoElementOriginal = null;
    let currentJobId = null;
    let scoringService = null;

    function setStatus(msg) {
        const el = document.getElementById('demoStatus');
        if (el) el.textContent = msg || '';
        console.log('[Demo]', msg);
    }

    window.showView = function () {};
    window.showNotification = function (msg, type) {
        if (msg) console.log('[Demo notify]', type, msg);
    };

    function formatTime(seconds) {
        if (seconds == null || !isFinite(seconds)) return '0:00';
        const s = Math.max(0, Math.floor(seconds));
        const m = Math.floor(s / 60);
        const r = s % 60;
        return `${m}:${r.toString().padStart(2, '0')}`;
    }
    window.formatTime = formatTime;

    /** VLM / 分析：原视频帧 */
    async function captureVideoFrameSync(timestamp) {
        const cap = videoElementOriginal && videoElementOriginal.readyState >= 2 ? videoElementOriginal : videoElement;
        if (!cap) return null;
        const canvas = document.createElement('canvas');
        const currentTime = cap.currentTime;
        const wasPaused = cap.paused;
        return new Promise((resolve) => {
            const onSeeked = () => {
                canvas.width = cap.videoWidth;
                canvas.height = cap.videoHeight;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(cap, 0, 0, canvas.width, canvas.height);
                const dataURL = canvas.toDataURL('image/jpeg', 0.75);
                cap.removeEventListener('seeked', onSeeked);
                cap.currentTime = currentTime;
                if (!wasPaused) cap.play().catch(() => {});
                resolve(dataURL);
            };
            cap.addEventListener('seeked', onSeeked);
            cap.currentTime = timestamp;
        });
    }
    window.captureVideoFrameSync = captureVideoFrameSync;

    /** 报告证据图：分割叠加视频帧 */
    async function captureReportVideoFrameSync(timestamp) {
        const cap = videoElement && videoElement.readyState >= 2 ? videoElement : videoElementOriginal;
        if (!cap) return null;
        const canvas = document.createElement('canvas');
        const currentTime = cap.currentTime;
        const wasPaused = cap.paused;
        return new Promise((resolve) => {
            const onSeeked = () => {
                canvas.width = cap.videoWidth;
                canvas.height = cap.videoHeight;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(cap, 0, 0, canvas.width, canvas.height);
                const dataURL = canvas.toDataURL('image/jpeg', 0.75);
                cap.removeEventListener('seeked', onSeeked);
                cap.currentTime = currentTime;
                if (!wasPaused) cap.play().catch(() => {});
                resolve(dataURL);
            };
            cap.addEventListener('seeked', onSeeked);
            cap.currentTime = timestamp;
        });
    }
    window.captureReportVideoFrameSync = captureReportVideoFrameSync;

    /** 与 clinical-report-builder 的 isNegativeFinding 一致，用于 evidence_type */
    function isNegativeFindingDemo(f) {
        if (!f) return false;
        if (f.polarity === 'negative') return true;
        if (f.polarity === 'positive') return false;
        const t = ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
        const sev = String(f.severity || '').toLowerCase();
        if (/cvs_not_achieved|bleeding_event|unsafe_maneuver|unsafe_progression|risk_moment|persistent_ambiguity|ambiguous_anatomy|stalled|stall|bleeding_complication|premature/.test(t)) return true;
        if (sev === 'high' && /bleed|unsafe|risk|ambiguous|obscur|not achieved|insufficient|incomplete/.test(t)) return true;
        if (sev === 'moderate' && /bleed|unsafe|risk|ambiguous|obscur/.test(t)) return true;
        return false;
    }

    /**
     * 每条 finding 对应一条 evidence：按时间从分割叠加视频截帧（报告插图，与 VLM 使用的原帧分离）。
     * 无 evidence_frame 或连续截帧失败则跳过该条（报告不展示无图证据）。
     */
    async function buildEvidenceRowsFromAssessmentFindings(a) {
        const findings = a.findings || [];
        const rows = [];
        const dur = videoElement && videoElement.duration && isFinite(videoElement.duration) ? videoElement.duration : 0;
        for (let i = 0; i < findings.length; i++) {
            const f = findings[i];
            if (!f || String(f.type || '').toLowerCase() === 'no_specific_finding') continue;
            let t = f.evidence_frame != null ? Number(f.evidence_frame) : (f.timestamp != null ? Number(f.timestamp) : NaN);
            if (!Number.isFinite(t)) continue;
            if (dur > 0) t = Math.min(Math.max(0, t), Math.max(0, dur - 0.04));
            let imageData = null;
            if (videoElement || videoElementOriginal) {
                const attempts = dur > 0 ? [t, Math.min(t + 0.05, dur - 0.04), Math.max(0, t - 0.05)] : [t];
                for (const tt of attempts) {
                    try {
                        imageData = await captureReportVideoFrameSync(tt);
                        if (imageData && String(imageData).length > 80) break;
                    } catch (err) {
                        console.warn('[Demo] evidence_frame capture failed', f.id, tt, err);
                    }
                }
            }
            if (!imageData || String(imageData).length < 80) continue;
            const fid = f.id != null ? String(f.id) : 'finding_' + i;
            rows.push({
                timestamp: t,
                ts: t,
                timestamp_display: formatTime(t),
                metric_tags: [f.type || 'finding', f.objective_dimension || ''],
                rationale: f.description || '',
                image_data: imageData,
                supports_finding_id: fid,
                supports_finding_type: f.type,
                supports_objective_dimension: f.objective_dimension,
                evidence_type: isNegativeFindingDemo(f) ? 'negative' : 'positive',
                finding_id: fid
            });
        }
        const hadFindings = findings.filter((x) => x && String(x.type || '').toLowerCase() !== 'no_specific_finding').length > 0;
        if (rows.length === 0 && hadFindings) {
            console.warn('[Demo] No evidence images captured (missing evidence_frame or seek failed). Clinical cards may be empty.');
        }
        return rows;
    }

    function computeOverallGrade(vis, safety, eff) {
        const avg = (vis + safety + eff) / 3;
        if (avg >= 4.5) return 'A';
        if (avg >= 4.0) return 'B+';
        if (avg >= 3.5) return 'B';
        if (avg >= 3.0) return 'C+';
        if (avg >= 2.5) return 'C';
        if (avg >= 2.0) return 'D';
        return 'F';
    }

    function getGradeInterpretation(grade) {
        const interpretations = {
            A: 'Excellent performance across all metrics',
            'B+': 'Strong performance with minor areas for improvement',
            B: 'Good performance with some improvement needed',
            'C+': 'Satisfactory performance requiring focused practice',
            C: 'Basic competency demonstrated; significant improvement needed',
            D: 'Below standard performance; requires intensive practice',
            F: 'Unsatisfactory performance; fundamental skills need development'
        };
        return interpretations[grade] || 'Performance assessment completed';
    }

    function computePhaseGrade(assessment) {
        if (assessment.overall_grade) return assessment.overall_grade;
        const avg = (assessment.visibility + assessment.safety + assessment.efficiency) / 3;
        if (avg >= 4.5) return 'A';
        if (avg >= 4.0) return 'B+';
        if (avg >= 3.5) return 'B';
        if (avg >= 3.0) return 'C+';
        if (avg >= 2.5) return 'C';
        if (avg >= 2.0) return 'D';
        return 'F';
    }

    function findCalotSegment(frames) {
        if (!frames || !frames.length) return null;
        let minT = null;
        let maxT = null;
        for (const f of frames) {
            if (f.phase === CALOT_ID) {
                const t = f.t ?? 0;
                if (minT === null || t < minT) minT = t;
                if (maxT === null || t > maxT) maxT = t;
            }
        }
        if (minT === null || maxT === null) return null;
        return {
            phase_name: 'Calot Triangle Dissection',
            phase_id: CALOT_ID,
            start_ts: minT,
            end_ts: maxT,
            confidence: 0.85
        };
    }

    function stemFromSegmentedUrl(segmentedVideoUrl) {
        if (!segmentedVideoUrl) return null;
        const path = segmentedVideoUrl.split('?')[0];
        const base = path.split('/').pop() || '';
        return base.replace(/\.[^.]+$/, '') || null;
    }

    /** 与 PhaseScoringService.loadStateData 相同的两个候选 URL */
    function stateJsonUrls(videoStem) {
        const base = String(videoStem).replace(/_demo$/, '');
        return [
            '/llm/outputs/' + videoStem + '_state.json',
            '/llm/outputs/' + base + '_demo_state.json'
        ];
    }

    async function fetchStateJsonOnce(videoStem) {
        for (const u of stateJsonUrls(videoStem)) {
            const r = await fetch(u, { cache: 'no-store' });
            if (r.ok) return true;
        }
        return false;
    }

    /**
     * 分割完成后 preload 仍会写入 state JSON（长视频可达数分钟），不能仅在 segmentation_done 时拉取。
     */
    async function waitUntilStateJsonReady(jobId, videoStem) {
        const maxMs = 45 * 60 * 1000;
        const start = Date.now();
        let tick = 0;
        while (Date.now() - start < maxMs) {
            const r = await fetch('/jobs/' + encodeURIComponent(jobId));
            if (!r.ok) throw new Error('无法获取任务状态');
            const job = await r.json();
            if (job.state_json_ready === true) return job;
            if (videoStem && (await fetchStateJsonOnce(videoStem))) return job;
            tick += 1;
            if (tick % 3 === 0) {
                setStatus('分割完成，正在生成阶段 JSON（长视频可能需数分钟，请稍候）…');
            }
            await new Promise((res) => setTimeout(res, 2000));
        }
        throw new Error('等待阶段 JSON 超时，请查看服务端日志或稍后重试');
    }

    async function pollJob(jobId) {
        const maxMs = 45 * 60 * 1000;
        const start = Date.now();
        while (Date.now() - start < maxMs) {
            const r = await fetch('/jobs/' + encodeURIComponent(jobId));
            if (!r.ok) throw new Error('无法获取任务状态');
            const job = await r.json();
            if (job.status === 'error') throw new Error(job.error_message || '分割失败');
            if (job.segmentation_complete && job.status === 'segmentation_done') {
                const stem = stemFromSegmentedUrl(job.segmented_video);
                if (!stem) throw new Error('无法从任务解析视频名');
                setStatus('分割完成，正在生成阶段 JSON（长视频可能需数分钟）…');
                return waitUntilStateJsonReady(jobId, stem);
            }
            await new Promise((res) => setTimeout(res, 1500));
        }
        throw new Error('等待分割超时');
    }

    async function uploadAndWait(file) {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('use_cv_assist', 'false');
        const up = await fetch('/upload', { method: 'POST', body: fd });
        const data = await up.json();
        if (!data.success) throw new Error(data.message || '上传失败');
        currentJobId = data.job_id;
        setStatus('已上传，等待分割与阶段 JSON…');
        return pollJob(data.job_id);
    }

    function buildDemoPhaseRow(phaseInfo, assessment) {
        return {
            phase_id: 'demo_calot_' + Date.now(),
            phase_id_internal: CALOT_ID,
            phase_name: phaseInfo.phase_name || 'Calot Triangle Dissection',
            start_time: phaseInfo.start_ts,
            end_time: phaseInfo.end_ts,
            color: '#22c55e',
            assessment,
            evidence: assessment.evidence || [],
            status: 'submitted'
        };
    }

    async function buildDemoReport(phaseRow, jobId, videoDurationSec) {
        const now = new Date();
        const a = phaseRow.assessment;
        const vis = a.visibility;
        const saf = a.safety;
        const eff = a.efficiency;
        const overallGrade = computeOverallGrade(vis, saf, eff);

        const evidenceWithImages = await buildEvidenceRowsFromAssessmentFindings(a);

        const phaseData = {
            phase_number: 1,
            phase_id: phaseRow.phase_id,
            phase_id_internal: CALOT_ID,
            phase_name: phaseRow.phase_name,
            time_range: `${formatTime(phaseRow.start_time)} - ${formatTime(phaseRow.end_time)}`,
            start_time: phaseRow.start_time,
            end_time: phaseRow.end_time,
            duration: Math.round(phaseRow.end_time - phaseRow.start_time),
            assessed_by: a.scoring_source || 'VLM_Pipeline',
            assessment: a,
            phase_grade: computePhaseGrade(a),
            overall_score: a.overall_score,
            scores: {
                visibility: a.visibility,
                safety: a.safety,
                efficiency: a.efficiency,
                bleeding: a.bleeding || 'no_bleeding'
            },
            evidence: evidenceWithImages,
            findings: { strengths: [], to_improve: [] },
            metric_rationale: {},
            segments_analyzed: (a.evidence_moments || []).map(({ moment }) => ({
                time_range: `${formatTime(moment.start_t)}–${formatTime(moment.end_t)}`,
                type: moment.type,
                reason: moment.reason
            })),
            notes: a.notes,
            cvs_assessment: a.cvs_assessment,
            raw_findings: [],
            recommendations: a.recommendations,
            objective_assessment: a.objective_assessment,
            phase_objective:
                typeof PhaseObjectives !== 'undefined' ? PhaseObjectives.getPhaseObjective(CALOT_ID) : null
        };

        if (typeof ClinicalReportBuilder !== 'undefined' && ClinicalReportBuilder.buildPhaseClinical) {
            try {
                phaseData.clinical = ClinicalReportBuilder.buildPhaseClinical(phaseData, phaseRow, null);
            } catch (e) {
                console.warn('[Demo] buildPhaseClinical:', e);
            }
        }

        const keyFindings = [];
        if (a.notes) keyFindings.push(String(a.notes).slice(0, 600));
        else keyFindings.push('Calot triangle dissection phase assessed with VLM-only pipeline.');

        const recs = [];
        if (Array.isArray(a.recommendations)) {
            a.recommendations.forEach((r, i) => {
                const text = typeof r === 'string' ? r : r.text || r.description || '';
                if (text) recs.push({ title: 'Recommendation ' + (i + 1), description: text, priority: 'medium' });
            });
        }

        const report = {
            report_type: 'Scala Clinical Training Assessment (Demo)',
            surgery_type: 'Laparoscopic cholecystectomy — Calot phase',
            case_id: jobId,
            case_name: 'Demo — Calot dissection',
            created_at: now.toISOString(),
            created_at_display: now.toLocaleString(),
            surgeon: '',
            institution: 'SCALA Demo',
            generated_at: now.toISOString(),
            generated_at_display: now.toLocaleString(),
            video_duration: videoDurationSec || 0,
            video_duration_display: formatTime(videoDurationSec || 0),
            model_versions: {
                segmentation: 'demo',
                phase_detection: 'demo',
                scoring_rubric: 'v1.0.0',
                vlm_display: 'synthesize-phase-display-metrics'
            },
            evaluator: a.is_manual_override ? 'Human-reviewed' : 'VLM Pipeline + rules (demo)',
            overall_summary: {
                total_phases: 1,
                avg_visibility: vis.toFixed(1),
                avg_safety: saf.toFixed(1),
                avg_efficiency: eff.toFixed(1),
                bleeding_no: a.bleeding === 'no_bleeding' ? 1 : 0,
                bleeding_controlled: a.bleeding === 'controlled_bleeding' ? 1 : 0,
                bleeding_complication: a.bleeding === 'bleeding_complication' ? 1 : 0,
                overall_grade: overallGrade,
                grade_interpretation: getGradeInterpretation(overallGrade)
            },
            key_findings: keyFindings,
            timeline: {
                total_duration: videoDurationSec || phaseRow.end_time,
                phases: [
                    {
                        phase_name: phaseRow.phase_name,
                        start_time: phaseRow.start_time,
                        end_time: phaseRow.end_time,
                        color: phaseRow.color,
                        anchor_id: 'phase_' + phaseRow.phase_id
                    }
                ]
            },
            phases: [phaseData],
            recommendations: recs,
            evidence_index: []
        };

        if (phaseData.evidence) {
            phaseData.evidence.forEach((e, idx) => {
                report.evidence_index.push({
                    phase_number: 1,
                    phase_name: phaseRow.phase_name,
                    timestamp: e.timestamp_display,
                    metric_tags: (e.metric_tags || []).join(', '),
                    evidence_id: 'evidence_' + phaseRow.phase_id + '_' + idx
                });
            });
        }

        if (typeof ClinicalReportBuilder !== 'undefined' && ClinicalReportBuilder.buildCaseExecutive) {
            try {
                report.clinical_executive = ClinicalReportBuilder.buildCaseExecutive(report);
            } catch (e) {
                console.warn('[Demo] buildCaseExecutive:', e);
            }
        }

        return report;
    }

    window.exportReportJSON = function () {
        if (!window.currentReport) return;
        const dataStr = JSON.stringify(window.currentReport, null, 2);
        const blob = new Blob([dataStr], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `scala-demo-report-${Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
        showNotification('已导出 JSON', 'success');
    };

    window.exportReportPDF = async function () {
        if (!window.currentReport) return;
        if (typeof html2pdf === 'undefined') {
            window.print();
            return;
        }
        const displayArea = document.getElementById('reportDisplayArea');
        if (!displayArea) return;
        const scalaReport = displayArea.querySelector('.scala-report');
        if (!scalaReport) return;
        const cloned = scalaReport.cloneNode(true);
        cloned.querySelectorAll('.no-print').forEach((el) => el.remove());
        const opt = {
            margin: [10, 10, 10, 10],
            filename: `SCALA_Demo_Report_${Date.now()}.pdf`,
            image: { type: 'jpeg', quality: 0.95 },
            html2canvas: { scale: 2, useCORS: true, logging: false },
            jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' }
        };
        try {
            await html2pdf().set(opt).from(cloned).save();
            showNotification('PDF 已下载', 'success');
        } catch (e) {
            console.error(e);
            alert('PDF 生成失败，请使用浏览器打印');
        }
    };

    async function runEvaluate() {
        const fileInput = document.getElementById('demoFile');
        const file = fileInput && fileInput.files[0];
        if (!file) {
            alert('请先选择视频文件');
            return;
        }

        const btn = document.getElementById('btnEval');
        if (btn) btn.disabled = true;

        try {
            const job = await uploadAndWait(file);
            const segUrl = job.segmented_video;
            if (!segUrl) throw new Error('未获得分割后视频 URL');

            videoElement = document.getElementById('demoVideo');
            videoElementOriginal = document.getElementById('demoVideoOriginal');
            window.videoElement = videoElement;
            // 同域视频不要设 crossOrigin，否则部分浏览器对 /videos/ 的加载会失败；与主站 main.js 行为一致。
            const absSeg = new URL(segUrl, window.location.href).href;
            videoElement.removeAttribute('crossorigin');
            videoElement.src = absSeg;
            let originalUrl = segUrl;
            if (segUrl.endsWith('_demo.mp4')) {
                originalUrl = segUrl.replace('_demo.mp4', '_demo_original.mp4');
            } else {
                originalUrl = segUrl.replace(/\.mp4$/i, '') + '_original.mp4';
            }
            if (videoElementOriginal) {
                videoElementOriginal.removeAttribute('crossorigin');
                videoElementOriginal.src = new URL(originalUrl, window.location.href).href;
            }
            await new Promise((res, rej) => {
                const onErr = () => {
                    const code = videoElement.error && videoElement.error.code;
                    const hint =
                        code === 3
                            ? '（解码失败：多为 MP4 编码非浏览器兼容，需服务端用 ffmpeg 转 H.264）'
                            : code === 4
                              ? '（格式不支持或 URL 无效）'
                              : '';
                    rej(new Error('视频加载失败' + (code != null ? ' (MediaError ' + code + ')' : '') + hint));
                };
                videoElement.onloadedmetadata = () => res();
                videoElement.onerror = onErr;
            });
            if (videoElementOriginal) {
                await new Promise((res) => {
                    if (videoElementOriginal.readyState >= 1) {
                        res();
                        return;
                    }
                    videoElementOriginal.onloadedmetadata = () => res();
                    videoElementOriginal.onerror = () => res();
                });
            }

            const videoStem = stemFromSegmentedUrl(segUrl);
            if (!videoStem) throw new Error('无法解析视频名');

            scoringService = new PhaseScoringService();
            const loaded = await scoringService.loadStateData(videoStem);
            if (!loaded || !scoringService.stateData) {
                throw new Error('未找到 state JSON（请确认分割与 phase 导出已完成）');
            }

            const phaseInfo = findCalotSegment(scoringService.stateData.frames || []);
            if (!phaseInfo) {
                throw new Error('在阶段数据中未检测到 CalotTriangleDissection 时间段，无法评估。');
            }

            setStatus('正在运行 VLM 流水线（Calot 阶段）…');

            const mid = (phaseInfo.start_ts + phaseInfo.end_ts) / 2;
            const assessment = await scoringService.scorePhase(phaseInfo, mid, {
                captureFrame: async (t) => {
                    const imageData = await captureVideoFrameSync(t);
                    return { imageData };
                },
                useCvAssist: false
            });

            const phaseRow = buildDemoPhaseRow(phaseInfo, assessment);
            const report = await buildDemoReport(phaseRow, job.job_id, videoElement.duration || 0);

            window.currentReport = report;
            const html = generateReportHTML(report);
            const area = document.getElementById('reportDisplayArea');
            area.innerHTML = html;
            area.querySelector('.scala-report .back-btn')?.remove();

            setStatus('完成。可查看下方报告或导出 JSON / PDF。');
        } catch (e) {
            console.error(e);
            setStatus('错误: ' + (e.message || String(e)));
            alert(e.message || String(e));
        } finally {
            if (btn) btn.disabled = false;
        }
    }

    document.addEventListener('DOMContentLoaded', function () {
        if (window.USE_VLM_PIPELINE && window.USE_REAL_VLM_SELECTOR && typeof window.VLMKeyClipSelectorAdapter !== 'undefined') {
            window.VLMKeyClipSelectorAdapter.init();
        }
        if (window.USE_VLM_PIPELINE && window.USE_REAL_VLM_ANALYZER && typeof window.VLMClipAnalyzerAdapter !== 'undefined') {
            window.VLMClipAnalyzerAdapter.init();
        }

        const fileInput = document.getElementById('demoFile');
        const btn = document.getElementById('btnEval');
        if (fileInput) {
            fileInput.addEventListener('change', function () {
                if (btn) btn.disabled = !fileInput.files.length;
            });
        }
        if (btn) btn.addEventListener('click', runEvaluate);
    });
})();
