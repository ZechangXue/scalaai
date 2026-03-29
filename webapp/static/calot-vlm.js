(function () {
    const fileInput = document.getElementById("videoFile");
    const startBtn = document.getElementById("startBtn");
    const preview = document.getElementById("preview");
    const statusEl = document.getElementById("status");
    const startValue = document.getElementById("startValue");
    const endValue = document.getElementById("endValue");
    const confidenceValue = document.getElementById("confidenceValue");
    const metaList = document.getElementById("metaList");
    const probeBody = document.getElementById("probeBody");

    let currentJobId = null;
    let currentObjectUrl = null;

    function setStatus(text) {
        statusEl.textContent = text || "";
    }

    function formatTime(seconds) {
        if (seconds == null || Number.isNaN(Number(seconds))) return "-";
        const total = Math.max(0, Number(seconds));
        const h = Math.floor(total / 3600);
        const m = Math.floor((total % 3600) / 60);
        const s = (total % 60).toFixed(2).padStart(5, "0");
        return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
    }

    function escapeHtml(value) {
        return String(value ?? "")
            .replaceAll("&", "&amp;")
            .replaceAll("<", "&lt;")
            .replaceAll(">", "&gt;")
            .replaceAll('"', "&quot;")
            .replaceAll("'", "&#39;");
    }

    function modeTag(mode) {
        if (mode === "stable") return "ok";
        if (mode && mode.includes("leaning")) return "warn";
        return "bad";
    }

    function setSummary(result) {
        startValue.textContent = formatTime(result.start_time);
        endValue.textContent = formatTime(result.end_time);
        confidenceValue.textContent =
            result.confidence != null ? `${Math.round(Number(result.confidence) * 100)}%` : "-";

        const items = [
            `<div class="meta-item"><strong>Video</strong><br>${escapeHtml(result.video_name || "-")}</div>`,
            `<div class="meta-item"><strong>Duration</strong><br>${formatTime(result.duration_sec)}</div>`,
            `<div class="meta-item"><strong>Status</strong><br>${escapeHtml(result.status_message || "-")}</div>`,
            `<div class="meta-item"><strong>Start Strategy</strong><br><pre>${escapeHtml(JSON.stringify(result.start_strategy || {}, null, 2))}</pre></div>`,
            `<div class="meta-item"><strong>End Strategy</strong><br><pre>${escapeHtml(JSON.stringify(result.end_strategy || {}, null, 2))}</pre></div>`
        ];

        metaList.innerHTML = items.join("");
    }

    function renderProbes(probes) {
        if (!Array.isArray(probes) || probes.length === 0) {
            probeBody.innerHTML = '<tr><td colspan="6">No probe records.</td></tr>';
            return;
        }

        probeBody.innerHTML = probes.map((probe) => `
            <tr>
                <td>${escapeHtml(String(probe.t ?? "-"))}</td>
                <td>${escapeHtml([probe.phase_A, probe.phase_B, probe.phase_C].filter(Boolean).join(" -> "))}</td>
                <td><span class="tag ${modeTag(probe.mode)}">${escapeHtml(probe.mode || "-")}</span></td>
                <td>${escapeHtml(probe.center_phase || "-")}</td>
                <td>${probe.confidence != null ? `${Math.round(Number(probe.confidence) * 100)}%` : "-"}</td>
                <td>${escapeHtml(probe.rationale || probe.note || "-")}</td>
            </tr>
        `).join("");
    }

    async function pollJob(jobId) {
        while (true) {
            const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
                cache: "no-store"
            });

            if (!response.ok) {
                throw new Error("Unable to fetch job status.");
            }

            const job = await response.json();
            setStatus(`Stage: ${job.stage || "-"}\n${job.detail || ""}`);

            if (job.status === "completed") {
                const result = job.result || {};
                setSummary(result);
                renderProbes(result.probes || []);
                return;
            }

            if (job.status === "failed") {
                const result = job.result || {};
                if (result && Object.keys(result).length) {
                    setSummary(result);
                    renderProbes(result.probes || []);
                }
                throw new Error(job.error || job.detail || "Analysis failed.");
            }

            await new Promise((resolve) => setTimeout(resolve, 1800));
        }
    }

    fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        startBtn.disabled = !file;

        if (!file) {
            preview.style.display = "none";
            setStatus("Waiting for video upload.");
            return;
        }

        if (currentObjectUrl) {
            URL.revokeObjectURL(currentObjectUrl);
        }

        currentObjectUrl = URL.createObjectURL(file);
        preview.src = currentObjectUrl;
        preview.style.display = "block";
        setStatus(`Selected video: ${file.name}`);
    });

    startBtn.addEventListener("click", async () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;

        startBtn.disabled = true;
        setStatus("Uploading video and starting the VLM workflow...");
        startValue.textContent = "-";
        endValue.textContent = "-";
        confidenceValue.textContent = "-";
        metaList.innerHTML = '<div class="meta-item">Job created. Waiting for result.</div>';
        probeBody.innerHTML = '<tr><td colspan="6">Sampling frames and querying the VLM.</td></tr>';

        try {
            const formData = new FormData();
            formData.append("file", file);

            const response = await fetch("/api/analyze", {
                method: "POST",
                body: formData
            });

            const payload = await response.json();
            if (!response.ok || !payload.success) {
                throw new Error(payload.detail || payload.message || "Upload failed.");
            }

            currentJobId = payload.job_id;
            await pollJob(currentJobId);
            setStatus("Detection completed.");
        } catch (error) {
            setStatus(`Job failed: ${error.message}`);
        } finally {
            startBtn.disabled = false;
        }
    });
})();
