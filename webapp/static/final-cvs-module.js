/**
 * Final CVS Module
 * Architecture: outer window = last 15s (search range only); inner = VLM picks **two** judgment sub-windows (reduces single-frame / single-clip misreads).
 * CVS achieved if **either** dedicated analyze-final-cvs call returns achieved (OR merge); isolated from path/mid clips.
 * @module FinalCVSModule
 */
(function (global) {
    'use strict';

    const CVS_WINDOW_SEC = 15;
    const FRAMES_TO_SAMPLE = 5;
    const SUBWINDOW_PROBE_FRAMES = 8;
    const DEBUG = () => typeof window !== 'undefined' && (window.SCALA_DEBUG_TRACE || window.SCALA_DEBUG_LOG);

    /**
     * Sample frames across outer [phaseEnd-15, phaseEnd] and ask VLM for best contiguous judgment sub-window (stays inside outer).
     */
    async function resolveJudgmentSubwindow(phaseInfo, captureFrame) {
        if (phaseInfo?.phase_id !== 'CalotTriangleDissection') {
            return null;
        }
        const phaseEnd = phaseInfo?.end_ts ?? 0;
        const phaseStart = phaseInfo?.start_ts ?? 0;
        const outerStart = Math.max(phaseStart, phaseEnd - CVS_WINDOW_SEC);
        const outerEnd = phaseEnd;

        const frames = [];
        const step = Math.max(0.2, (outerEnd - outerStart) / Math.max(1, SUBWINDOW_PROBE_FRAMES - 1));
        for (let i = 0; i < SUBWINDOW_PROBE_FRAMES; i++) {
            const t = Math.min(outerEnd, outerStart + i * step);
            try {
                const res = await captureFrame(t);
                const img = res?.imageData ?? res;
                if (img) {
                    const d = typeof img === 'string' && !img.startsWith('data:') ? `data:image/jpeg;base64,${img}` : img;
                    frames.push({ t, imageData: d });
                }
            } catch (e) {
                /* skip */
            }
        }
        const validFrames = frames.filter(f => f.imageData);
        if (validFrames.length < 2) {
            return {
                use_full_window: true,
                sub_start_ts: outerStart,
                sub_end_ts: outerEnd,
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                rationale: 'Insufficient probe frames; using full outer 15s',
                tokens_used: 0
            };
        }

        try {
            const res = await fetch('/api/vlm/suggest-final-cvs-subwindow', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frames: validFrames.map(f => f.imageData),
                    timestamps: validFrames.map(f => f.t),
                    outer_start_ts: outerStart,
                    outer_end_ts: outerEnd
                })
            });
            if (!res.ok) throw new Error(await res.text());
            const backend = await res.json();
            const subS = typeof backend.sub_start_ts === 'number' ? backend.sub_start_ts : outerStart;
            const subE = typeof backend.sub_end_ts === 'number' ? backend.sub_end_ts : outerEnd;
            if (DEBUG()) {
                console.log('[Final CVS] judgment sub-window:', subS.toFixed(1), '-', subE.toFixed(1), 'outer:', outerStart.toFixed(1), '-', outerEnd.toFixed(1), backend.use_full_window ? '(full)' : '(inner)');
            }
            return {
                use_full_window: !!backend.use_full_window,
                sub_start_ts: subS,
                sub_end_ts: subE,
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                rationale: backend.rationale || '',
                tokens_used: backend.tokens_used || 0
            };
        } catch (e) {
            console.warn('[Final CVS] sub-window API failed:', e?.message);
            return {
                use_full_window: true,
                sub_start_ts: outerStart,
                sub_end_ts: outerEnd,
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                rationale: 'Fallback: full outer window',
                tokens_used: 0
            };
        }
    }

    /**
     * Two judgment sub-windows inside last 15s (VLM). Fallback: split outer in half.
     */
    async function resolveTwoJudgmentSubwindows(phaseInfo, captureFrame) {
        if (phaseInfo?.phase_id !== 'CalotTriangleDissection') {
            return null;
        }
        const phaseEnd = phaseInfo?.end_ts ?? 0;
        const phaseStart = phaseInfo?.start_ts ?? 0;
        const outerStart = Math.max(phaseStart, phaseEnd - CVS_WINDOW_SEC);
        const outerEnd = phaseEnd;

        const frames = [];
        const step = Math.max(0.2, (outerEnd - outerStart) / Math.max(1, SUBWINDOW_PROBE_FRAMES - 1));
        for (let i = 0; i < SUBWINDOW_PROBE_FRAMES; i++) {
            const t = Math.min(outerEnd, outerStart + i * step);
            try {
                const res = await captureFrame(t);
                const img = res?.imageData ?? res;
                if (img) {
                    const d = typeof img === 'string' && !img.startsWith('data:') ? `data:image/jpeg;base64,${img}` : img;
                    frames.push({ t, imageData: d });
                }
            } catch (e) {
                /* skip */
            }
        }
        const validFrames = frames.filter(f => f.imageData);
        const mid = (outerStart + outerEnd) / 2;
        const fallbackClips = () => ([
            { sub_start_ts: outerStart, sub_end_ts: mid, rationale: 'Client fallback: first half' },
            { sub_start_ts: mid, sub_end_ts: outerEnd, rationale: 'Client fallback: second half' }
        ]);

        if (validFrames.length < 2) {
            return {
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                clips: fallbackClips(),
                tokens_used: 0,
                fallback: true
            };
        }

        try {
            const res = await fetch('/api/vlm/suggest-two-final-cvs-subwindows', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frames: validFrames.map(f => f.imageData),
                    timestamps: validFrames.map(f => f.t),
                    outer_start_ts: outerStart,
                    outer_end_ts: outerEnd
                })
            });
            if (!res.ok) throw new Error(await res.text());
            const backend = await res.json();
            const clips = Array.isArray(backend.clips) && backend.clips.length >= 2
                ? backend.clips.slice(0, 2)
                : fallbackClips();
            if (DEBUG()) {
                console.log('[Final CVS] two sub-windows:', clips.map(c => `${c.sub_start_ts?.toFixed?.(1)}-${c.sub_end_ts?.toFixed?.(1)}`).join(' | '));
            }
            return {
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                clips,
                tokens_used: backend.tokens_used || 0,
                fallback: !!backend.fallback
            };
        } catch (e) {
            console.warn('[Final CVS] suggest-two API failed:', e?.message);
            return {
                outer_start_ts: outerStart,
                outer_end_ts: outerEnd,
                clips: fallbackClips(),
                tokens_used: 0,
                fallback: true
            };
        }
    }

    function mergeDualFinalCVSResults(r1, r2) {
        const norm = (s) => (s || 'partial').toLowerCase();
        const a = norm(r1?.cvs_status);
        const b = norm(r2?.cvs_status);
        let merged = 'partial';
        if (a === 'achieved' || b === 'achieved') merged = 'achieved';
        else if (a === 'not_achieved' && b === 'not_achieved') merged = 'not_achieved';
        else merged = 'partial';

        const conf = Math.max(
            typeof r1?.confidence === 'number' ? r1.confidence : 0,
            typeof r2?.confidence === 'number' ? r2.confidence : 0
        );
        const notes = [r1?.notes, r2?.notes].filter(Boolean).join(' | ').slice(0, 800);

        return {
            cvs_status: merged,
            confidence: conf || 0.65,
            criteria: {
                dual_clip_or_merge: true,
                clip_a: r1?.criteria || {},
                clip_b: r2?.criteria || {}
            },
            notes: notes || `Dual final CVS: merged=${merged} (${a} | ${b}).`,
            evidence_frames: [...(r1?.evidence_frames || []), ...(r2?.evidence_frames || [])].slice(0, 12),
            dual_clip_results: [
                { slot: 1, cvs_status: r1?.cvs_status, _judgment_window: r1?._judgment_window },
                { slot: 2, cvs_status: r2?.cvs_status, _judgment_window: r2?._judgment_window }
            ]
        };
    }

    /**
     * Dedicated final CVS: samples ONLY inside judgment window (defaults to full outer 15s if opts omitted).
     */
    async function analyzeFinalCVS(phaseInfo, captureFrame, options) {
        const opts = options || {};
        if (phaseInfo?.phase_id !== 'CalotTriangleDissection') {
            return { cvs_status: 'n/a', confidence: 0, criteria: {}, notes: 'Not CTD phase', evidence_frames: [] };
        }

        const phaseEnd = phaseInfo?.end_ts ?? 0;
        const phaseStart = phaseInfo?.start_ts ?? 0;
        const outerStart = Math.max(phaseStart, phaseEnd - CVS_WINDOW_SEC);
        const jw = opts.judgment_window;
        let windowStart = typeof jw?.start_ts === 'number' ? jw.start_ts : outerStart;
        let windowEnd = typeof jw?.end_ts === 'number' ? jw.end_ts : phaseEnd;
        windowStart = Math.max(outerStart, Math.min(windowStart, phaseEnd));
        windowEnd = Math.max(outerStart, Math.min(windowEnd, phaseEnd));
        if (windowEnd <= windowStart) {
            windowStart = outerStart;
            windowEnd = phaseEnd;
        }

        const frames = [];
        const step = Math.max(0.5, (windowEnd - windowStart) / Math.max(1, FRAMES_TO_SAMPLE - 1));
        for (let i = 0; i < FRAMES_TO_SAMPLE; i++) {
            const t = windowStart + i * step;
            if (t > windowEnd) break;
            try {
                const res = await captureFrame(t);
                const img = res?.imageData ?? res;
                if (img) frames.push({ t, imageData: img });
            } catch (e) {
                frames.push({ t, imageData: null });
            }
        }
        const validFrames = frames.filter(f => f.imageData);
        if (validFrames.length < 2) {
            return {
                cvs_status: 'partial',
                confidence: 0.3,
                criteria: {},
                notes: 'Insufficient frames in judgment window',
                evidence_frames: []
            };
        }

        try {
            const res = await fetch('/api/vlm/analyze-final-cvs', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    frames: validFrames.map(f => {
                        const d = f.imageData;
                        return typeof d === 'string' && !d.startsWith('data:') ? `data:image/jpeg;base64,${d}` : d;
                    }),
                    timestamps: validFrames.map(f => f.t),
                    phase_end_ts: phaseEnd,
                    window_start_ts: windowStart
                })
            });
            if (!res.ok) throw new Error(await res.text());
            const backend = await res.json();

            const result = {
                cvs_status: backend.cvs_status || 'partial',
                confidence: typeof backend.confidence === 'number' ? backend.confidence : 0.7,
                criteria: backend.criteria || {},
                notes: backend.notes || '',
                evidence_frames: (backend.evidence_frames || []).map(ef => ({
                    timestamp: ef.timestamp ?? ef.t,
                    rationale: ef.rationale ?? ''
                })),
                _judgment_window: { start_ts: windowStart, end_ts: windowEnd }
            };

            if (DEBUG()) {
                console.log('[Final CVS] analyze-final-cvs on judgment window:', windowStart.toFixed(1), '-', windowEnd.toFixed(1), '→', result.cvs_status, 'conf=', result.confidence);
            }
            return result;
        } catch (e) {
            console.warn('[Final CVS] API failed:', e?.message);
            return {
                cvs_status: 'partial',
                confidence: 0.2,
                criteria: {},
                notes: 'Final CVS analysis failed: ' + (e?.message || 'unknown'),
                evidence_frames: []
            };
        }
    }

    global.FinalCVSModule = {
        analyzeFinalCVS,
        resolveJudgmentSubwindow,
        resolveTwoJudgmentSubwindows,
        mergeDualFinalCVSResults,
        CVS_WINDOW_SEC,
        FRAMES_TO_SAMPLE
    };
})(typeof window !== 'undefined' ? window : globalThis);
