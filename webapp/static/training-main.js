// SCALA AI Training Platform - Main JavaScript
// Comprehensive training and assessment system for surgical videos

// Use phase-specific Cholec-aware selector (V4). Set to false to use legacy selector.
if (typeof window !== 'undefined') window.USE_V4_SELECTOR = true;
// Use clip-level temporal reasoning analyzer (V2). Set to false to use legacy analyzer.
if (typeof window !== 'undefined') window.USE_V2_ANALYZER = true;
// Use semantic-primary scoring fusion (V2). Set to false to use legacy fusion.
if (typeof window !== 'undefined') window.USE_V2_FUSION = true;
// VLM-first key-clip-driven pipeline. When true, replaces V2 analyzer path.
if (typeof window !== 'undefined') window.USE_VLM_PIPELINE = true;
// Real VLM selector: use backend to select key clips (vs heuristic).
if (typeof window !== 'undefined') window.USE_REAL_VLM_SELECTOR = true;
// Real VLM analyzer: use backend to analyze clips (vs mock).
if (typeof window !== 'undefined') window.USE_REAL_VLM_ANALYZER = true;
// Debug trace: 详细步骤 log. 设为 false 可关闭。
if (typeof window !== 'undefined') window.SCALA_DEBUG_TRACE = true;
// CV-assisted candidate generation (CV proposer + seed merge). false = stride-only candidates; VLM recon still runs.
if (typeof window !== 'undefined' && window.USE_CV_ASSIST === undefined) window.USE_CV_ASSIST = true;
if (typeof window !== 'undefined' && window.USE_CV_ASSISTED_CLIPS === undefined) window.USE_CV_ASSISTED_CLIPS = true;

// ==================== Global State ====================
let currentView = 'cases';
let currentCase = null;
let currentVideo = null;
let currentPhase = null;
let cases = [];
let phases = [];
let scores = {};
let evidence = [];
let savedReports = [];  // 内存存储reports（重启清空）
let manualCases = new Map();  // 手动创建的cases（key: case_id, value: case object）

// Video player state
let videoElement = null;
let videoNoMask = null;
let videoWithMask = null;
let isPlaying = false;
let showMask = false;

// Timeline state
let selectedPhaseId = null;
let isDraggingPhase = false;

// LLM state
let currentJobId = null;
let currentJobType = null;

// Voice conversation state
let isVoiceModeActive = false;
let recognition = null;
let silenceTimer = null;
let isProcessing = false;
let speechSynthesis = window.speechSynthesis;
let networkRetryCount = 0;
const SILENCE_TIMEOUT = 1200; // 1.2 seconds
const MIN_SPEECH_LENGTH = 100;
const RESTART_DELAY = 50;
const TTS_RESTART_DELAY = 200;
const MAX_NETWORK_RETRIES = 3;

// Phase detection state
let stateData = null;  // Store video state data with phase info
let currentPhaseInfo = null;

// Polling timer for case list (Processing -> Ready)
let casePollTimer = null;

// ==================== Initialization ====================
document.addEventListener('DOMContentLoaded', function() {
    console.log('[Training Platform] Initializing...');

    // Register real VLM adapters when flags are set
    if (window.USE_VLM_PIPELINE && window.USE_REAL_VLM_SELECTOR && typeof window.VLMKeyClipSelectorAdapter !== 'undefined') {
        window.VLMKeyClipSelectorAdapter.init();
    }
    if (window.USE_VLM_PIPELINE && window.USE_REAL_VLM_ANALYZER && typeof window.VLMClipAnalyzerAdapter !== 'undefined') {
        window.VLMClipAnalyzerAdapter.init();
    }

    initCvAssistedClipsToggle();

    // Load cases from existing jobs
    loadCases();

    // Set up keyboard shortcuts
    setupKeyboardShortcuts();

    // Initialize video player
    initializeVideoPlayer();

    console.log('[Training Platform] Initialization complete');
});

// ==================== View Management ====================
function showView(viewName) {
    console.log(`[View] Switching to: ${viewName}`);
    
    // Hide all views
    document.getElementById('casesView').style.display = 'none';
    document.getElementById('analysisView').style.display = 'none';
    document.getElementById('reportsView').style.display = 'none';
    
    // Show selected view
    const viewElement = document.getElementById(viewName + 'View');
    if (viewElement) {
        viewElement.style.display = 'block';
        currentView = viewName;
        console.log(`[View] ✓ Switched to: ${viewName}`);
        
        // 加载对应view的数据
        if (viewName === 'reports') {
            displayReportsList();
        }
    } else {
        console.error(`[View] View element not found: ${viewName}View`);
    }
    
    // Update nav buttons - always update regardless of how function was called
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Activate the corresponding nav button based on view name
    const navButtons = document.querySelectorAll('.nav-btn');
    navButtons.forEach(btn => {
        const btnOnclick = btn.getAttribute('onclick');
        if (btnOnclick && btnOnclick.includes(`showView('${viewName}')`)) {
            btn.classList.add('active');
        }
    });
}

// ==================== Case Management ====================
async function loadCases() {
    try {
        const response = await fetch('/jobs');
        const data = await response.json();
        
        // Transform jobs into cases
        cases = transformJobsToCases(data.jobs);
        
        displayCases(cases);
        
        // Populate case selector in upload modal
        populateCaseSelect();
        
        console.log(`[Cases] Loaded ${cases.length} cases`);

        // 如果存在仍在处理中的任务，则启动轮询；否则关闭轮询
        const hasProcessingJobs = data.jobs.some(job => !job.segmentation_complete);
        if (hasProcessingJobs) {
            if (!casePollTimer) {
                console.log('[Cases] Detected processing jobs, start polling...');
                casePollTimer = setInterval(() => {
                    // 只在当前视图是 cases 时轮询，避免不必要的请求
                    if (currentView === 'cases') {
                        loadCases();
                    }
                }, 5000);
            }
        } else if (casePollTimer) {
            console.log('[Cases] No processing jobs, stop polling.');
            clearInterval(casePollTimer);
            casePollTimer = null;
        }
    } catch (error) {
        console.error('[Cases] Failed to load:', error);
    }
}

function transformJobsToCases(jobs) {
    // Group jobs by case_id (or create individual cases)
    const casesMap = new Map();
    
    // 首先，创建一个 job_id 到 manualCase 的映射
    // 这样我们可以通过 job_id 找到对应的手动创建的 case
    const jobIdToManualCase = new Map();
    manualCases.forEach((manualCase) => {
        manualCase.videos.forEach(video => {
            if (video.job_id) {
                jobIdToManualCase.set(video.job_id, manualCase);
            }
        });
    });
    
    jobs.forEach(job => {
        // 检查这个 job 是否属于某个手动创建的 case
        const manualCase = jobIdToManualCase.get(job.job_id);
        const caseId = manualCase ? manualCase.case_id : (job.case_id || job.job_id);
        
        if (!casesMap.has(caseId)) {
            if (manualCase) {
                // 使用手动创建的 case 信息，但保留 videos 数组为空（会在下面填充）
                casesMap.set(caseId, {
                    ...manualCase,
                    videos: []
                });
            } else {
                // 没有手动创建的 case，使用默认值（视频文件名）
                casesMap.set(caseId, {
                    case_id: caseId,
                    case_name: job.filename,
                    surgery_type: 'Colorectal', // Default, should be configurable
                    date: job.created_at,
                    videos: [],
                    is_annotated: false,
                    is_scored: false,
                    quality_level: 'medium'
                });
            }
        }
        
        casesMap.get(caseId).videos.push({
            job_id: job.job_id,
            filename: job.filename,
            status: job.status,
            segmentation_complete: job.segmentation_complete,
            duration: job.duration || 0,
            segmented_video: job.segmented_video
        });
    });
    
    // 添加手动创建但没有对应 job 的 cases（还没有上传视频的 cases）
    manualCases.forEach((manualCase, caseId) => {
        if (!casesMap.has(caseId)) {
            casesMap.set(caseId, manualCase);
        }
    });
    
    // Update is_annotated based on video processing status
    casesMap.forEach(caseItem => {
        // If all videos are processed, consider it as "ready for annotation"
        const allProcessed = caseItem.videos.every(v => v.segmentation_complete);
        const anyProcessed = caseItem.videos.some(v => v.segmentation_complete);
        caseItem.is_annotated = anyProcessed; // Show as ready if any video is processed
    });
    
    return Array.from(casesMap.values());
}

function displayCases(casesToDisplay) {
    const grid = document.getElementById('caseGrid');
    
    if (casesToDisplay.length === 0) {
        grid.innerHTML = `
            <div class="empty-state">
                <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path>
                </svg>
                <p>No cases yet. Upload a video to create your first case.</p>
            </div>
        `;
        return;
    }
    
    grid.innerHTML = casesToDisplay.map(caseItem => {
        const processedCount = caseItem.videos.filter(v => v.segmentation_complete).length;
        const totalCount = caseItem.videos.length;
        const allProcessed = processedCount === totalCount;
        
        return `
        <div class="case-card" onclick="selectCase('${caseItem.case_id}')">
            <div class="case-card-header">
                <div>
                    <div class="case-title">${caseItem.case_name}</div>
                    <div class="case-subtitle">${caseItem.surgery_type}</div>
                </div>
                <span class="case-badge ${allProcessed ? 'annotated' : 'pending'}">
                    ${allProcessed ? 'Ready' : 'Processing'}
                </span>
            </div>
            <div class="case-meta">
                <div>📅 ${new Date(caseItem.date).toLocaleDateString()}</div>
                <div>🎬 ${caseItem.videos.length} video(s)</div>
            </div>
            <div class="case-stats">
                <div class="case-stat">
                    <div class="case-stat-value">${processedCount}/${totalCount}</div>
                    <div class="case-stat-label">Processed</div>
                </div>
                <div class="case-stat">
                    <div class="case-stat-value">${caseItem.is_scored ? '✓' : '-'}</div>
                    <div class="case-stat-label">Scored</div>
                </div>
            </div>
        </div>
        `;
    }).join('');
}

function selectCase(caseId) {
    currentCase = cases.find(c => c.case_id === caseId);
    
    if (!currentCase) {
        console.error('[Case] Not found:', caseId);
        return;
    }
    
    console.log('[Case] Selected:', currentCase);
    
    // Switch to analysis view
    showView('analysis');
    
    // Load first video
    if (currentCase.videos.length > 0) {
        const firstVideo = currentCase.videos[0];
        loadVideo(firstVideo.job_id);
    }
    
    // Update UI
    document.getElementById('currentCaseTitle').textContent = currentCase.case_name;
    
    // Load phases for this case
    loadPhases(caseId);
}

function filterCases(searchTerm) {
    const filtered = cases.filter(c => 
        c.case_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
        c.surgery_type.toLowerCase().includes(searchTerm.toLowerCase())
    );
    displayCases(filtered);
}

function filterCasesByType(surgeryType) {
    if (surgeryType === 'all') {
        displayCases(cases);
    } else {
        const filtered = cases.filter(c => c.surgery_type === surgeryType);
        displayCases(filtered);
    }
}

// ==================== Video Player ====================
function initializeVideoPlayer() {
    // Video player will be initialized when a case is selected
    console.log('[Video] Player initialized');
}

// 轮询定时器
let pollTimer = null;

async function loadVideo(jobId) {
    try {
        console.log('[Video] Loading video for job:', jobId);
        
        // 如果切换了不同的任务，清理之前的轮询
        if (currentJobId && currentJobId !== jobId && pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
            console.log('[Video] Cleared previous polling timer');
        }
        
        const response = await fetch(`/jobs/${jobId}`);
        const job = await response.json();
        
        console.log('[Video] Job data:', job);
        
        currentJobId = jobId;
        currentJobType = job.type;
        currentVideo = job;
        
        // Get video wrapper element
        const wrapper = document.getElementById('videoWrapper');
        if (!wrapper) {
            console.error('[Video] videoWrapper element not found!');
            return;
        }
        
        if (job.segmentation_complete && job.segmented_video) {
            // ✅ 视频处理完成，停止轮询
            if (pollTimer) {
                clearInterval(pollTimer);
                pollTimer = null;
                console.log('[Video] Polling stopped - video ready');
            }
            // Construct video paths
            let originalVideoPath, allMasksVideoPath;
            if (job.segmented_video.endsWith('_demo.mp4')) {
                const basePath = job.segmented_video.replace('_demo.mp4', '');
                originalVideoPath = basePath + '_demo_original.mp4';
                allMasksVideoPath = job.segmented_video;
            } else {
                const basePath = job.segmented_video.replace(/\.mp4$/, '');
                originalVideoPath = basePath + '_original.mp4';
                allMasksVideoPath = job.segmented_video;
            }
            
            console.log('[Video] Video paths:', { originalVideoPath, allMasksVideoPath });
            
            // Create video elements with preload enabled
            wrapper.innerHTML = `
                <video id="videoNoMask" controls preload="auto" class="result-video" style="width: 100%; display: block; position: absolute; top: 0; left: 0; z-index: 1;">
                    <source src="${originalVideoPath}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
                <video id="videoWithMask" controls preload="auto" class="result-video" style="width: 100%; display: none; position: absolute; top: 0; left: 0; z-index: 2;">
                    <source src="${allMasksVideoPath}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
            `;
            
            videoNoMask = document.getElementById('videoNoMask');
            videoWithMask = document.getElementById('videoWithMask');
            videoElement = videoNoMask;
            
            // Explicitly trigger preload for both videos
            videoNoMask.load();
            videoWithMask.load();
            
            // Set up video event listeners
            setupVideoListeners(videoNoMask);
            setupVideoListeners(videoWithMask);
            
            // Load phase data - use video filename stem (state file = {stem}_state.json)
            // e.g., "video01_0-1min_10fps_demo.mp4" -> "video01_0-1min_10fps_demo"
            const pathParts = job.segmented_video.split('/');
            const fileName = pathParts[pathParts.length - 1];
            const videoName = fileName.replace(/\.(mp4|avi|mov|mkv)$/i, '');
            loadPhaseData(videoName);
            
            console.log('[Video] ✓ Loaded:', job.filename);
        } else {
            console.log('[Video] Still processing...', job.segmentation_progress + '%');
            wrapper.innerHTML = `
                <div class="placeholder-logo">
                    <svg width="80" height="80" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <circle cx="12" cy="12" r="10"/>
                        <path d="M12 6v6l4 2"/>
                    </svg>
                    <p>Video is processing... ${job.segmentation_progress || 0}%</p>
                </div>
            `;
            
            // ⚡ 启动轮询（如果尚未启动）
            if (!pollTimer) {
                console.log('[Video] Starting polling for job completion...');
                pollTimer = setInterval(() => {
                    console.log('[Video] Polling job status...');
                    loadVideo(jobId);
                }, 2000); // 每2秒检查一次
            }
        }
    } catch (error) {
        console.error('[Video] Failed to load:', error);
        
        // 出错时停止轮询
        if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
        }
        
        const wrapper = document.getElementById('videoWrapper');
        if (wrapper) {
            wrapper.innerHTML = `
                <div class="placeholder-logo">
                    <svg width="80" height="80" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <circle cx="12" cy="12" r="10"/>
                    </svg>
                    <p style="color: red;">Error loading video: ${error.message}</p>
                </div>
            `;
        }
    }
}

function setupVideoListeners(video) {
    video.addEventListener('timeupdate', function() {
        if (video === videoElement) {
            updateTimeDisplay();
            updateTimelinePlayhead();
            // Update phase display based on current time
            updatePhaseDisplay(video.currentTime);
        }
    });
    
    video.addEventListener('play', function() {
        if (video === videoElement) {
            isPlaying = true;
            updatePlayIcon();
        }
    });
    
    video.addEventListener('pause', function() {
        if (video === videoElement) {
            isPlaying = false;
            updatePlayIcon();
        }
    });
}

function togglePlayPause() {
    if (!videoElement) return;
    
    if (isPlaying) {
        videoElement.pause();
    } else {
        videoElement.play();
    }
}

function previousFrame() {
    if (!videoElement) return;
    videoElement.currentTime = Math.max(0, videoElement.currentTime - 1/30); // Assuming 30fps
}

function nextFrame() {
    if (!videoElement) return;
    videoElement.currentTime = Math.min(videoElement.duration, videoElement.currentTime + 1/30);
}

function changePlaybackSpeed(speed) {
    if (!videoElement) return;
    videoElement.playbackRate = parseFloat(speed);
}

function toggleMask(checked) {
    if (!videoNoMask || !videoWithMask) return;
    
    showMask = checked;
    const currentTime = videoElement.currentTime;
    const wasPlaying = !videoElement.paused;
    
    // Get target video
    const targetVideo = showMask ? videoWithMask : videoNoMask;
    const hideVideo = showMask ? videoNoMask : videoWithMask;
    
    // Ensure target video is loaded (should already be preloaded)
    if (targetVideo.readyState < 2) {
        // If not ready, load it now
        targetVideo.load();
    }
    
    // Switch display
    hideVideo.style.display = 'none';
    targetVideo.style.display = 'block';
    videoElement = targetVideo;
    
    // Sync time and playback state
    videoElement.currentTime = currentTime;
    if (wasPlaying) {
        videoElement.play().catch(err => {
            console.warn('[Video] Auto-play prevented:', err);
        });
    }
}

function updateTimeDisplay() {
    if (!videoElement) return;
    
    const current = formatTime(videoElement.currentTime);
    const total = formatTime(videoElement.duration);
    
    document.getElementById('currentTime').textContent = current;
    document.getElementById('totalTime').textContent = total;
}

function formatTime(seconds) {
    if (isNaN(seconds)) return '00:00';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function updatePlayIcon() {
    const icon = document.getElementById('playIcon');
    if (isPlaying) {
        icon.innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';
    } else {
        icon.innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
    }
}

function takeScreenshot() {
    if (!videoElement) {
        alert('No video loaded');
        return;
    }
    
    // Create canvas
    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0);
    
    // Convert to blob and download
    canvas.toBlob(blob => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `screenshot_${Date.now()}.png`;
        a.click();
        URL.revokeObjectURL(url);
        
        console.log('[Screenshot] Captured at', videoElement.currentTime);
        
        // Add to evidence
        addEvidence('screenshot', videoElement.currentTime, url);
    });
}

// ==================== Phase Timeline ====================
function loadPhases(caseId) {
    // Load phases from server or local storage
    // For now, use demo phases
    phases = [];
    renderTimeline();
    console.log('[Phases] Loaded for case:', caseId);
}

function renderTimeline() {
    const timeline = document.getElementById('phaseTimeline');
    
    if (phases.length === 0) {
        timeline.innerHTML = '<div class="timeline-hint">No phases defined. Click "Add Phase" or "Load Template" to begin.</div>';
        return;
    }
    
    const duration = videoElement ? videoElement.duration : 300; // Default 5 minutes
    
    timeline.innerHTML = phases.map(phase => {
        const startPercent = (phase.start_time / duration) * 100;
        const widthPercent = ((phase.end_time - phase.start_time) / duration) * 100;
        const statusClass = phase.status === 'submitted' ? 'submitted' : 'draft';
        const statusIcon = phase.status === 'submitted' ? '✓' : '';
        
        return `
            <div class="phase-block ${statusClass} ${selectedPhaseId === phase.phase_id ? 'selected' : ''}" 
                 style="left: ${startPercent}%; width: ${widthPercent}%; background: ${phase.color};"
                 onclick="selectPhase('${phase.phase_id}')">
                <div class="phase-block-name">
                    ${statusIcon} ${phase.phase_name}
                </div>
                <div class="phase-block-time">${formatTime(phase.start_time)} - ${formatTime(phase.end_time)}</div>
            </div>
        `;
    }).join('');
}

/**
 * Add Phase - AI-Assisted Auto-Detection
 * 
 * When clicked:
 * 1. Detect phase at current video timestamp
 * 2. Find phase time segment from JSON
 * 3. Auto-score metrics
 * 4. Auto-select evidence frames
 * 5. Display in UI for review/override
 */
/**
 * CV-assisted hybrid clip proposals (PhaseClipGenerator CV seeds + dynamic recon). Off = stride-only candidates + VLM selector.
 * Phase boundaries always use state JSON; this only affects clip-level CV assist.
 */
function getUseCvAssistPreference() {
    const el = document.getElementById('useCvAssistedClips');
    if (el) return el.checked;
    if (typeof window !== 'undefined' && window.USE_CV_ASSIST !== undefined) return !!window.USE_CV_ASSIST;
    return window.USE_CV_ASSISTED_CLIPS !== false;
}

/** @deprecated use getUseCvAssistPreference */
function getUseCvAssistedClipsPreference() {
    return getUseCvAssistPreference();
}

function initCvAssistedClipsToggle() {
    const el = document.getElementById('useCvAssistedClips');
    if (!el) return;
    const key = 'scala_cv_assist_clips';
    const saved = localStorage.getItem(key);
    if (saved === '0') el.checked = false;
    else if (saved === '1') el.checked = true;
    const sync = () => {
        window.USE_CV_ASSIST = el.checked;
        window.USE_CV_ASSISTED_CLIPS = el.checked;
        localStorage.setItem(key, el.checked ? '1' : '0');
    };
    el.addEventListener('change', sync);
    sync();
}

async function addPhase() {
    if (!videoElement) {
        alert('Please load a video first');
        return;
    }

    const currentTime = videoElement.currentTime;
    
    // Show loading indicator
    showLoadingOverlay('Analyzing phase...');
    
    try {
        // Step 1: Detect phase at current time
        const phaseInfo = window.phaseScoringService.detectPhaseAtTime(currentTime);
        
        if (!phaseInfo) {
            hideLoadingOverlay();
            alert('Could not detect phase at current time. Please ensure video state data is loaded.');
            return;
        }

        // Step 2: Auto-score assessment (AI path when available; includes evidence when AI)
        const assessment = await window.phaseScoringService.scorePhase(phaseInfo, currentTime, {
            captureFrame: typeof captureVideoFrameSync === 'function'
                ? async (t) => ({ imageData: await captureVideoFrameSync(t) })
                : undefined,
            useCvAssist: getUseCvAssistPreference()
        });
        
        // Step 3: Evidence frames (from AI path or legacy selectEvidenceFrames)
        const evidence = assessment.evidence || window.phaseScoringService.selectEvidenceFrames(phaseInfo, assessment);
        
        // Step 4: Create phase object
        const newPhase = {
            phase_id: 'phase_' + Date.now(),
            phase_name: phaseInfo.phase_name,
            phase_id_internal: phaseInfo.phase_id,
            start_time: phaseInfo.start_ts,
            end_time: phaseInfo.end_ts,
            color: getPhaseColor(phaseInfo.phase_id),
            confidence: phaseInfo.confidence,
            // Auto-generated assessment
            assessment: assessment,
            evidence: evidence,
            status: 'draft', // draft | submitted
            created_at: Date.now()
        };
        
        phases.push(newPhase);
        currentPhase = newPhase;
        selectedPhaseId = newPhase.phase_id;
        
        // Update UI
        renderTimeline();
        displayAutoScoringForm(newPhase);
        displayEvidence(newPhase);
        
        // Update phase indicator
        document.getElementById('currentPhaseIndicator').textContent = newPhase.phase_name;
        
        // Show actions and evidence controls for new draft phase
        document.getElementById('scoringActions').style.display = 'flex';
        document.getElementById('evidenceSection').style.display = 'block';
        const addEvidenceBtn = document.getElementById('addEvidenceBtn');
        if (addEvidenceBtn) {
            addEvidenceBtn.style.display = 'block';
        }
        
        hideLoadingOverlay();
        
        console.log('[Phase] Auto-detected and scored:', newPhase);
        
    } catch (error) {
        hideLoadingOverlay();
        console.error('[Phase] Error in auto-detection:', error);
        alert('Error detecting phase: ' + error.message);
    }
}

function selectPhase(phaseId) {
    selectedPhaseId = phaseId;
    currentPhase = phases.find(p => p.phase_id === phaseId);
    
    if (!currentPhase) return;
    
    console.log('[Phase] Selected:', currentPhase);
    
    // Update UI
    renderTimeline();
    
    // Check if phase has AI assessment (from Add Phase)
    const hasAssessment = currentPhase.assessment && typeof currentPhase.assessment.visibility !== 'undefined';
    
    if (hasAssessment) {
        // Phase has AI assessment - show AI Generated interface
        displayAutoScoringForm(currentPhase);
        displayEvidence(currentPhase);
        document.getElementById('evidenceSection').style.display = 'block';
        
        // Show/hide controls based on submission status
        if (currentPhase.status === 'submitted') {
            // Submitted: read-only, no actions
            document.getElementById('scoringActions').style.display = 'none';
            const addEvidenceBtn = document.getElementById('addEvidenceBtn');
            if (addEvidenceBtn) {
                addEvidenceBtn.style.display = 'none';
            }
        } else {
            // Draft: allow edits and submission
            document.getElementById('scoringActions').style.display = 'flex';
            const addEvidenceBtn = document.getElementById('addEvidenceBtn');
            if (addEvidenceBtn) {
                addEvidenceBtn.style.display = 'block';
            }
        }
    } else {
        // Phase has no assessment yet - show empty form (legacy behavior)
        displayScoringForm();
        const addEvidenceBtn = document.getElementById('addEvidenceBtn');
        if (addEvidenceBtn) {
            addEvidenceBtn.style.display = 'block';
        }
    }
    
    // Update phase indicator
    document.getElementById('currentPhaseIndicator').textContent = currentPhase.phase_name;
    
    // Jump video to phase start
    if (videoElement) {
        videoElement.currentTime = currentPhase.start_time;
    }
}

function loadPhaseTemplate() {
    // Load standard phase template
    const templates = {
        'Colorectal': [
            { name: 'Preparation', duration: 120, color: '#3B82F6' },
            { name: 'Dissection', duration: 180, color: '#10B981' },
            { name: 'Ligation', duration: 90, color: '#F59E0B' },
            { name: 'Resection', duration: 150, color: '#EF4444' },
            { name: 'Closure', duration: 60, color: '#8B5CF6' }
        ]
    };
    
    const surgeryType = currentCase ? currentCase.surgery_type : 'Colorectal';
    const template = templates[surgeryType] || templates['Colorectal'];
    
    let currentTime = 0;
    phases = template.map((t, i) => {
        const phase = {
            phase_id: 'phase_' + i,
            phase_name: t.name,
            start_time: currentTime,
            end_time: currentTime + t.duration,
            color: t.color,
            score: null,
            key_events: [],
            notes: null
        };
        currentTime += t.duration;
        return phase;
    });
    
    renderTimeline();
    console.log('[Template] Loaded:', surgeryType);
}

function exportPhases() {
    const data = JSON.stringify(phases, null, 2);
    const blob = new Blob([data], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `phases_${currentCase.case_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    console.log('[Phases] Exported');
}

function updateTimelinePlayhead() {
    // Update playhead position on timeline
    // Implementation depends on timeline UI design
}

function getRandomColor() {
    const colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#EC4899'];
    return colors[Math.floor(Math.random() * colors.length)];
}

// ==================== Scoring System ====================
function displayScoringForm() {
    const form = document.getElementById('scoringForm');
    
    if (!currentPhase) {
        form.innerHTML = `
            <div class="empty-state">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M9 11l3 3L22 4"></path>
                    <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path>
                </svg>
                <p>Select a phase to begin assessment</p>
            </div>
        `;
        document.getElementById('scoringActions').style.display = 'none';
        document.getElementById('evidenceSection').style.display = 'none';
        return;
    }
    
    // Load rubric template for this phase
    const rubric = getRubricTemplate(currentPhase.phase_name);
    
    form.innerHTML = rubric.map(item => {
        if (item.item_type === 'score_1_5') {
            return `
                <div class="form-group">
                    <label>${item.item_name}${item.is_required ? '*' : ''}</label>
                    <div class="score-input-group">
                        ${[1,2,3,4,5].map(score => `
                            <button class="score-btn" onclick="setScore('${item.item_id}', ${score})">${score}</button>
                        `).join('')}
                    </div>
                    ${item.description ? `<small>${item.description}</small>` : ''}
                </div>
            `;
        } else if (item.item_type === 'yes_no') {
            return `
                <div class="form-group">
                    <label>${item.item_name}${item.is_required ? '*' : ''}</label>
                    <div class="score-input-group">
                        <button class="score-btn" onclick="setScore('${item.item_id}', 'yes')">Yes</button>
                        <button class="score-btn" onclick="setScore('${item.item_id}', 'no')">No</button>
                    </div>
                </div>
            `;
        } else {
            return `
                <div class="form-group">
                    <label>${item.item_name}</label>
                    <input type="text" class="form-control" id="${item.item_id}" placeholder="${item.description || ''}">
                </div>
            `;
        }
    }).join('');
    
    // Add notes field
    form.innerHTML += `
        <div class="form-group">
            <label>Notes</label>
            <textarea class="form-control" id="phaseNotes" placeholder="Additional comments...">${currentPhase.notes || ''}</textarea>
        </div>
    `;
    
    // Show actions
    document.getElementById('scoringActions').style.display = 'flex';
    document.getElementById('evidenceSection').style.display = 'block';
    
    // Load existing scores if any
    loadExistingScores();
}

function getRubricTemplate(phaseName) {
    // Standard rubric for surgical phases
    return [
        {
            item_id: 'visibility',
            item_name: 'Anatomical Visibility',
            item_type: 'score_1_5',
            description: '1=Poor, 5=Excellent',
            is_required: true
        },
        {
            item_id: 'safety',
            item_name: 'Safety & Technique',
            item_type: 'score_1_5',
            description: '1=Unsafe, 5=Very Safe',
            is_required: true
        },
        {
            item_id: 'efficiency',
            item_name: 'Efficiency',
            item_type: 'score_1_5',
            description: '1=Inefficient, 5=Highly Efficient',
            is_required: true
        },
        {
            item_id: 'bleeding',
            item_name: 'Bleeding Status',
            item_type: 'select_three',
            description: 'Bleeding status during this phase',
            is_required: false
        }
    ];
}

function setScore(itemId, value) {
    if (!currentPhase) return;
    
    if (!scores[currentPhase.phase_id]) {
        scores[currentPhase.phase_id] = {};
    }
    
    scores[currentPhase.phase_id][itemId] = value;
    
    // Update UI
    document.querySelectorAll(`[onclick*="${itemId}"]`).forEach(btn => {
        btn.classList.remove('selected');
    });
    event.target.classList.add('selected');
    
    console.log('[Score] Set:', itemId, value);
}

function loadExistingScores() {
    if (!currentPhase || !scores[currentPhase.phase_id]) return;
    
    const phaseScores = scores[currentPhase.phase_id];
    Object.keys(phaseScores).forEach(itemId => {
        const value = phaseScores[itemId];
        const btn = document.querySelector(`[onclick*="${itemId}"][onclick*="${value}"]`);
        if (btn) {
            btn.classList.add('selected');
        }
    });
}

function saveDraft() {
    if (!currentPhase) return;
    
    // Save notes
    const notes = document.getElementById('phaseNotes').value;
    currentPhase.notes = notes;
    
    console.log('[Score] Draft saved for phase:', currentPhase.phase_id);
    alert('Draft saved!');
}

function submitScore() {
    if (!currentPhase) return;
    
    // Validate that assessment exists
    if (!currentPhase.assessment) {
        alert('Please complete the assessment before submitting.');
        return;
    }
    
    // If in manual mode, save manual notes
    const manualNotesEl = document.getElementById('manualNotes');
    if (manualNotesEl) {
        currentPhase.assessment.notes = manualNotesEl.value;
    }
    
    // Mark as submitted
    currentPhase.status = 'submitted';
    currentPhase.submitted_at = Date.now();
    
    // Update timeline visualization
    renderTimeline();
    
    console.log('[Phase] Submitted:', currentPhase);
    
    // Show success message
    showNotification('Phase assessment submitted successfully!', 'success');
    
    // Check if we have enough submitted phases to generate report
    const submittedCount = phases.filter(p => p.status === 'submitted').length;
    if (submittedCount >= 1) {
        showGenerateReportButton();
    }
    
    // Clear selection
    selectedPhaseId = null;
    currentPhase = null;
    document.getElementById('currentPhaseIndicator').textContent = 'No phase selected';
    document.getElementById('scoringForm').innerHTML = `
        <div class="empty-state">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M9 11l3 3L22 4"></path>
                <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path>
            </svg>
            <p>Phase submitted! Select another phase or generate report.</p>
        </div>
    `;
    document.getElementById('evidenceSection').style.display = 'none';
    document.getElementById('scoringActions').style.display = 'none';
}

// ==================== Evidence Collection ====================
function addEvidence(type, timestamp, filePath) {
    const newEvidence = {
        evidence_id: 'evidence_' + Date.now(),
        evidence_type: type,
        timestamp: timestamp,
        file_path: filePath,
        phase_id: currentPhase ? currentPhase.phase_id : null,
        description: ''
    };
    
    evidence.push(newEvidence);
    displayEvidence();
    console.log('[Evidence] Added:', newEvidence);
}

function addEvidenceFromCurrentFrame() {
    if (!videoElement) {
        alert('No video loaded');
        return;
    }
    
    takeScreenshot(); // This will also add evidence
}

function displayEvidence() {
    const list = document.getElementById('evidenceList');
    
    if (!currentPhase) {
        list.innerHTML = '';
        return;
    }
    
    const phaseEvidence = evidence.filter(e => e.phase_id === currentPhase.phase_id);
    
    if (phaseEvidence.length === 0) {
        list.innerHTML = '<p class="hint">No evidence collected yet</p>';
        return;
    }
    
    list.innerHTML = phaseEvidence.map(e => `
        <div class="evidence-item">
            <img src="${e.file_path}" class="evidence-thumbnail" alt="Evidence">
            <div>
                <div>${e.evidence_type}</div>
                <div style="font-size: 0.8rem; color: var(--gray-500);">${formatTime(e.timestamp)}</div>
            </div>
        </div>
    `).join('');
}

// ==================== LLM Assistant ====================
async function askQuestion() {
    const input = document.getElementById('questionInput');
    const question = input.value.trim();
    
    if (!question) return;
    
    if (!currentJobId) {
        addChatMessage('Please select a case first', 'system');
        return;
    }
    
    // Add user message
    addChatMessage(question, 'user');
    input.value = '';
    
    // Add loading
    const loadingId = addChatMessage('Thinking...', 'system');
    
    try {
        const timeSeconds = videoElement ? videoElement.currentTime : null;
        
        const response = await fetch('/llm/ask', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                job_id: currentJobId,
                question: question,
                type: currentJobType,
                time_seconds: timeSeconds
            })
        });
        
        const data = await response.json();
        
        // Remove loading
        document.getElementById(loadingId).remove();
        
        if (data.success) {
            addChatMessage(data.answer, 'assistant');
        } else {
            addChatMessage('Error: ' + (data.error || 'Unknown error'), 'system');
        }
    } catch (error) {
        document.getElementById(loadingId).remove();
        addChatMessage('Error: ' + error.message, 'system');
    }
}

function addChatMessage(message, type) {
    const container = document.getElementById('chatContainer');
    
    // Remove hint if exists
    const hint = container.querySelector('.chat-hint');
    if (hint) {
        hint.remove();
    }
    
    const messageId = 'msg_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${type}`;
    messageDiv.id = messageId;
    messageDiv.textContent = message;
    
    container.appendChild(messageDiv);
    container.scrollTop = container.scrollHeight;
    
    return messageId;
}

function removeLoadingMessage(messageId) {
    const message = document.getElementById(messageId);
    if (message) {
        message.remove();
    }
}

function handleQuestionKeyPress(event) {
    if (event.key === 'Enter') {
        askQuestion();
    }
}

// ==================== Voice Conversation Features ====================

// Initialize speech recognition
function initSpeechRecognition() {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
        alert('Your browser does not support speech recognition. Please use Chrome, Edge, or Safari.');
        return null;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRecognition();

    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    let accumulatedFinalText = '';
    let lastSpeechTime = null;

    recognition.onstart = function () {
        console.log('[Voice] Speech recognition started');
        accumulatedFinalText = '';
        lastSpeechTime = null;
        networkRetryCount = 0;
    };

    recognition.onresult = function (event) {
        let interimTranscript = '';
        let hasNewFinal = false;
        let finalTextInThisBatch = '';

        for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
                accumulatedFinalText += transcript + ' ';
                finalTextInThisBatch += transcript + ' ';
                hasNewFinal = true;
                lastSpeechTime = Date.now();
            } else {
                interimTranscript += transcript;
            }
        }

        if (interimTranscript || accumulatedFinalText.trim()) {
            console.log('[Voice] Listening:', accumulatedFinalText + interimTranscript);
            lastSpeechTime = Date.now();
        }

        if (hasNewFinal) {
            const trimmedFinal = finalTextInThisBatch.trim();
            const hasEndPunctuation = /[.!?]$/.test(trimmedFinal);
            const hasCompleteSentence = trimmedFinal.length > 5;

            if (hasEndPunctuation && hasCompleteSentence && accumulatedFinalText.trim().length > 5) {
                resetSilenceTimer(true);
            } else {
                resetSilenceTimer(false);
            }
        }
    };

    recognition.onerror = function (event) {
        console.error('[Voice] Error:', event.error);
        
        if (event.error === 'no-speech') {
            return;
        } else if (event.error === 'network') {
            networkRetryCount++;
            if (networkRetryCount <= MAX_NETWORK_RETRIES) {
                console.warn(`[Voice] Network error, retrying (${networkRetryCount}/${MAX_NETWORK_RETRIES})`);
                setTimeout(() => {
                    if (isVoiceModeActive && !isProcessing) {
                        try {
                            recognition = initSpeechRecognition();
                            recognition.start();
                        } catch (e) {
                            console.error('[Voice] Retry failed:', e);
                        }
                    }
                }, 1000);
            } else {
                alert('Speech recognition network error. Please check your connection.');
                stopVoiceMode();
            }
        } else if (event.error !== 'aborted') {
            alert(`Speech recognition error: ${event.error}`);
            stopVoiceMode();
        }
    };

    recognition.onend = function () {
        const timeSinceLastSpeech = lastSpeechTime ? (Date.now() - lastSpeechTime) : Infinity;
        if (accumulatedFinalText.trim() && lastSpeechTime &&
            timeSinceLastSpeech >= SILENCE_TIMEOUT && !isProcessing) {
            const textToProcess = accumulatedFinalText.trim();
            accumulatedFinalText = '';
            lastSpeechTime = null;
            handleVoiceQuestion(textToProcess);
        } else if (isVoiceModeActive && !isProcessing) {
            setTimeout(() => {
                if (isVoiceModeActive && !isProcessing) {
                    try {
                        recognition.start();
                    } catch (e) {
                        console.error('[Voice] Failed to restart:', e);
                    }
                }
            }, RESTART_DELAY);
        }
    };

    return recognition;
}

// Start voice mode
async function startVoiceMode() {
    if (!currentJobId) {
        alert('Please select a case with a video first');
        return;
    }

    console.log('[Voice] Starting voice mode...');

    // Initialize recognition
    recognition = initSpeechRecognition();
    if (!recognition) {
        return;
    }

    isVoiceModeActive = true;
    isProcessing = false;

    // Update UI
    addChatMessage('🎤 Voice mode started. Speak your question...', 'system');

    // Start recognition
    try {
        recognition.start();
        console.log('[Voice] Listening...');
    } catch (e) {
        console.error('[Voice] Failed to start:', e);
        alert('Failed to start speech recognition. Please use Chrome or Edge browser.');
        stopVoiceMode();
    }
}

// Stop voice mode
function stopVoiceMode() {
    console.log('[Voice] Stopping voice mode...');
    
    isVoiceModeActive = false;
    isProcessing = false;

    if (recognition) {
        try {
            recognition.stop();
        } catch (e) {
            console.error('[Voice] Failed to stop:', e);
        }
        recognition = null;
    }

    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }

    addChatMessage('🔇 Voice mode stopped', 'system');
}

// Toggle voice mode
function toggleVoiceMode() {
    if (isVoiceModeActive) {
        stopVoiceMode();
    } else {
        startVoiceMode();
    }
}

// Reset silence timer
function resetSilenceTimer(fastMode = false) {
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }

    const timeout = fastMode ? SILENCE_TIMEOUT * 0.67 : SILENCE_TIMEOUT;

    silenceTimer = setTimeout(() => {
        if (isVoiceModeActive && !isProcessing && recognition) {
            try {
                recognition.stop();
            } catch (e) {
                console.error('[Voice] Failed to stop recognition:', e);
            }
        }
    }, timeout);
}

// Handle voice question
async function handleVoiceQuestion(question) {
    if (!question || question.trim().length === 0) {
        isProcessing = false;
        if (isVoiceModeActive) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                try {
                    recognition.start();
                } catch (e) {
                    console.error('[Voice] Failed to restart:', e);
                }
            }, RESTART_DELAY);
        }
        return;
    }

    console.log('[Voice] Processing question:', question);

    isProcessing = true;
    addChatMessage(question, 'user');

    const loadingId = addChatMessage('Thinking...', 'system');

    try {
        const timeSeconds = videoElement ? videoElement.currentTime : null;

        const response = await fetch('/llm/ask', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                job_id: currentJobId,
                question: question,
                type: currentJobType,
                time_seconds: timeSeconds
            })
        });

        const data = await response.json();
        document.getElementById(loadingId).remove();

        if (data.success) {
            addChatMessage(data.answer, 'assistant');
            speakText(data.answer);
        } else {
            const errorMsg = 'Error: ' + (data.error || 'Unknown error');
            addChatMessage(errorMsg, 'system');
            speakText('Sorry, an error occurred.');
        }
    } catch (error) {
        document.getElementById(loadingId).remove();
        addChatMessage('Error: ' + error.message, 'system');
        speakText('Sorry, there was a network problem.');
    } finally {
        isProcessing = false;
    }
}

// Text to speech
function speakText(text) {
    if (!speechSynthesis) {
        console.warn('[Voice] TTS not supported');
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                try {
                    recognition.start();
                } catch (e) {
                    console.error('[Voice] Failed to restart:', e);
                }
            }, TTS_RESTART_DELAY);
        }
        return;
    }

    speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-US';
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    utterance.onstart = function () {
        console.log('[Voice] Speaking...');
    };

    utterance.onend = function () {
        console.log('[Voice] Speech ended, resuming listening...');
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                try {
                    recognition.start();
                } catch (e) {
                    console.error('[Voice] Failed to restart:', e);
                }
            }, TTS_RESTART_DELAY);
        }
    };

    utterance.onerror = function (event) {
        console.error('[Voice] TTS error:', event.error);
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                try {
                    recognition.start();
                } catch (e) {
                    console.error('[Voice] Failed to restart:', e);
                }
            }, TTS_RESTART_DELAY);
        }
    };

    speechSynthesis.speak(utterance);
}

// ==================== Upload & Modal Management ====================
function showUploadModal() {
    const modal = document.getElementById('uploadModal');
    modal.classList.add('show');
    
    // 填充 case 选择下拉框
    populateCaseSelect();
    
    // 显示上传选项区域（默认显示）
    document.getElementById('uploadOptions').style.display = 'block';
    
    // 初始状态：禁用上传按钮（需要选择文件后才能上传）
    document.getElementById('uploadBtn').disabled = true;
    
    // 清空文件输入
    const fileInput = document.getElementById('fileInput');
    if (fileInput) {
        fileInput.value = '';
    }
}

function showNewCaseModal() {
    const modal = document.getElementById('newCaseModal');
    modal.classList.add('show');
    
    // 设置日期输入框为英文格式
    const dateInput = document.getElementById('caseDate');
    if (dateInput) {
        dateInput.setAttribute('lang', 'en-US');
        // 设置默认值为今天（可选）
        if (!dateInput.value) {
            const today = new Date().toISOString().split('T')[0];
            dateInput.value = today;
        }
    }
}

function closeModal(modalId) {
    document.getElementById(modalId).classList.remove('show');
}

function handleFileSelect() {
    const input = document.getElementById('fileInput');
    const file = input.files[0];
    
    // 上传选项区域始终显示，只需要控制上传按钮的启用状态
    const uploadBtn = document.getElementById('uploadBtn');
    
    if (file) {
        // 有文件时启用上传按钮
        if (uploadBtn) {
            uploadBtn.disabled = false;
        }
    } else {
        // 没有文件时禁用上传按钮
        if (uploadBtn) {
            uploadBtn.disabled = true;
        }
    }
}

function handleNewCaseFileSelect() {
    const input = document.getElementById('newCaseFileInput');
    const file = input.files[0];
    const label = document.getElementById('newCaseFileLabel');
    
    if (file) {
        label.textContent = `Selected: ${file.name}`;
        label.style.color = 'var(--primary-blue)';
    } else {
        label.textContent = 'Click to select video or drag & drop here';
        label.style.color = '';
    }
}

async function uploadFile() {
    const input = document.getElementById('fileInput');
    const file = input.files[0];
    
    if (!file) return;
    
    const formData = new FormData();
    formData.append('file', file);
    const uploadCv = document.getElementById('uploadUseCvAssist');
    const useCvAssist = !uploadCv || uploadCv.checked !== false;
    formData.append('use_cv_assist', useCvAssist ? 'true' : 'false');
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            console.log('[Upload] Upload successful, job id:', data.job_id);
            if (typeof window !== 'undefined') {
                window.USE_CV_ASSIST = useCvAssist;
                window.USE_CV_ASSISTED_CLIPS = useCvAssist;
                const barCb = document.getElementById('useCvAssistedClips');
                if (barCb) barCb.checked = useCvAssist;
            }
            closeModal('uploadModal');
            // 立即刷新一次 Case 列表，然后由轮询保持更新
            loadCases(); // Refresh cases
        } else {
            alert('Upload failed: ' + (data.message || 'Unknown error'));
        }
    } catch (error) {
        alert('Upload failed: ' + error.message);
    }
}

function populateCaseSelect() {
    const select = document.getElementById('caseSelect');
    select.innerHTML = '<option value="">Create new case</option>' + 
        cases.map(c => `<option value="${c.case_id}">${c.case_name}</option>`).join('');
}

async function createNewCase() {
    const caseName = document.getElementById('caseName').value;
    const surgeryType = document.getElementById('surgeryType').value;
    
    if (!caseName || !surgeryType) {
        alert('Please fill in required fields');
        return;
    }
    
    // 检查是否有视频文件需要上传
    const videoInput = document.getElementById('newCaseFileInput');
    const videoFile = videoInput.files[0];
    
    let jobId = null;
    if (videoFile) {
        // 先上传视频
        const formData = new FormData();
        formData.append('file', videoFile);
        const ncCv = document.getElementById('newCaseUploadUseCvAssist');
        const useCvAssistNc = !ncCv || ncCv.checked !== false;
        formData.append('use_cv_assist', useCvAssistNc ? 'true' : 'false');
        
        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (data.success) {
                jobId = data.job_id;
                console.log('[Case] Video uploaded, job id:', jobId);
                if (typeof window !== 'undefined') {
                    window.USE_CV_ASSIST = useCvAssistNc;
                    window.USE_CV_ASSISTED_CLIPS = useCvAssistNc;
                    const barCb = document.getElementById('useCvAssistedClips');
                    if (barCb) barCb.checked = useCvAssistNc;
                }
            } else {
                alert('Video upload failed: ' + (data.message || 'Unknown error'));
                return;
            }
        } catch (error) {
            alert('Video upload failed: ' + error.message);
            return;
        }
    }
    
    const newCase = {
        case_id: 'case_' + Date.now(),
        case_name: caseName,
        surgery_type: surgeryType,
        date: document.getElementById('caseDate').value || new Date().toISOString(),
        surgeon: document.getElementById('surgeon').value,
        institution: document.getElementById('institution').value,
        notes: document.getElementById('caseNotes').value,
        videos: jobId ? [{
            job_id: jobId,
            filename: videoFile.name,
            status: 'queued',
            segmentation_complete: false
        }] : [],
        is_annotated: false,
        is_scored: false
    };
    
    // 保存到 manualCases Map 中，这样在 loadCases() 时会保留 case_name
    manualCases.set(newCase.case_id, newCase);
    
    // 如果有视频上传，需要将 job_id 关联到 case_id
    // 但后端可能不知道这个关联，所以我们需要在下次 loadCases 时通过 manualCases 来保留 case_name
    
    // 添加到当前 cases 数组并显示
    cases.push(newCase);
    displayCases(cases);
    closeModal('newCaseModal');
    
    // 重置表单
    document.getElementById('newCaseForm').reset();
    document.getElementById('newCaseFileLabel').textContent = 'Click to select video or drag & drop here';
    document.getElementById('newCaseFileLabel').style.color = '';
    
    console.log('[Case] Created:', newCase);
    
    // 如果有视频上传，需要等待一下让后端处理，然后刷新 cases 列表
    // transformJobsToCases 会通过 job_id 找到对应的 manualCase，避免重复创建
    if (jobId) {
        // 延迟一下再刷新，确保后端已经创建了 job
        setTimeout(() => {
            loadCases();
        }, 500);
    }
}

// ==================== Reports Management ====================

/**
 * Save report to memory (session only)
 */
function saveReportToHistory(report) {
    // 添加唯一ID和保存时间
    report.report_id = `report_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    report.saved_at = new Date().toISOString();
    
    // 添加到列表开头（最新的在前）
    savedReports.unshift(report);
    
    console.log('[Reports] Saved to session:', report.report_id);
    return report;
}

/**
 * Display reports list in Reports View
 */
function displayReportsList() {
    const reportsGrid = document.getElementById('reportsGrid');
    const reports = savedReports;
    
    if (reports.length === 0) {
        reportsGrid.innerHTML = `
            <div class="empty-state">
                <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                    <polyline points="14 2 14 8 20 8"></polyline>
                </svg>
                <p>No reports yet. Generate your first report from a case analysis.</p>
            </div>
        `;
        return;
    }
    
    reportsGrid.innerHTML = `
        <div class="reports-list-container">
            <div class="reports-sidebar">
                <h3 class="reports-sidebar-title">Report History</h3>
                <div class="reports-list">
                    ${reports.map((report, index) => `
                        <div class="report-list-item ${index === 0 ? 'active' : ''}" 
                             data-report-id="${report.report_id}"
                             onclick="selectReport('${report.report_id}')">
                            <div class="report-item-header">
                                <div class="report-item-title">${report.case_name}</div>
                                <div class="report-item-grade grade-${report.overall_summary.overall_grade}">
                                    ${report.overall_summary.overall_grade}
                                </div>
                            </div>
                            <div class="report-item-meta">
                                <span>📅 ${new Date(report.saved_at).toLocaleString()}</span>
                                <span>${report.overall_summary.total_phases} Phase(s)</span>
                            </div>
                            <div class="report-item-scores">
                                <span class="mini-score">👁️ ${report.overall_summary.avg_visibility}</span>
                                <span class="mini-score">🛡️ ${report.overall_summary.avg_safety}</span>
                                <span class="mini-score">⚡ ${report.overall_summary.avg_efficiency}</span>
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
            <div class="report-display-area" id="reportDisplayArea">
                <div class="report-loading">Loading report...</div>
            </div>
        </div>
    `;
    
    // 默认显示第一个report
    setTimeout(() => {
        if (reports.length > 0) {
            selectReport(reports[0].report_id);
        }
    }, 100);
}

/**
 * Select and display a specific report
 */
function selectReport(reportId) {
    const report = savedReports.find(r => r.report_id === reportId);
    
    if (!report) {
        console.error('[Reports] Report not found:', reportId);
        return;
    }
    
    console.log('[Reports] Selecting report:', reportId);
    
    // 更新选中状态
    document.querySelectorAll('.report-list-item').forEach(item => {
        item.classList.remove('active');
        if (item.dataset.reportId === reportId) {
            item.classList.add('active');
        }
    });
    
    // 显示report内容
    const displayArea = document.getElementById('reportDisplayArea');
    if (!displayArea) {
        console.error('[Reports] Display area not found');
        return;
    }
    
    try {
        // 使用generateReportHTML生成完整的report
        displayArea.innerHTML = generateReportHTML(report);
        displayArea.scrollTop = 0;  // 滚动到顶部
        
        // 保存到全局变量供PDF导出使用
        window.currentReport = report;
        
        console.log('[Reports] Report displayed successfully');
        
    } catch (error) {
        console.error('[Reports] Error displaying report:', error);
        displayArea.innerHTML = `
            <div class="error-message">
                <h3>Error loading report</h3>
                <p>${error.message}</p>
            </div>
        `;
    }
}

/**
 * Delete a report from session
 */
function deleteReport(reportId) {
    if (!confirm('Are you sure you want to delete this report?')) {
        return;
    }
    
    savedReports = savedReports.filter(r => r.report_id !== reportId);
    
    showNotification('Report deleted', 'success');
    displayReportsList();
}

function generateNewReport() {
    if (!currentCase) {
        alert('Please select a case first');
        return;
    }
    
    alert('Report generation feature coming soon!');
}

function filterReports(reportType) {
    console.log('[Reports] Filter by:', reportType);
    // TODO: 实现过滤功能
}

// ==================== Keyboard Shortcuts ====================
function setupKeyboardShortcuts() {
    document.addEventListener('keydown', function(e) {
        // Only handle shortcuts in analysis view
        if (currentView !== 'analysis') return;
        
        // Ignore if typing in input
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
        
        switch(e.key) {
            case ' ':
                e.preventDefault();
                togglePlayPause();
                break;
            case 'ArrowLeft':
                e.preventDefault();
                previousFrame();
                break;
            case 'ArrowRight':
                e.preventDefault();
                nextFrame();
                break;
            case 's':
            case 'S':
                e.preventDefault();
                takeScreenshot();
                break;
        }
    });
    
    console.log('[Shortcuts] Keyboard shortcuts enabled');
}

// ==================== Utility Functions ====================
function showMessage(message, type = 'info') {
    console.log(`[${type.toUpperCase()}]`, message);
    // Could implement toast notifications here
}

console.log('[Training Platform] JavaScript loaded successfully');

// ==================== Phase Detection & Display ====================

// Load phase data from state.json
async function loadPhaseData(videoName) {
    try {
        // 两种命名: {stem}_state.json (后端) 或 {base}_demo_state.json (使用指南)
        const base = videoName.replace(/_demo$/, '');
        const urls = [
            '/llm/outputs/' + videoName + '_state.json',
            '/llm/outputs/' + base + '_demo_state.json'
        ];
        let response = await fetch(urls[0]);
        if (!response.ok) response = await fetch(urls[1]);
        if (!response.ok) {
            stateData = null;
            if (window.phaseScoringService?.clearStateData) window.phaseScoringService.clearStateData();
            console.warn('[Phase] State file not found:', urls);
            return;
        }
        stateData = await response.json();
        await window.phaseScoringService.loadStateData(videoName);
        
        // Show phase indicator
        const phaseIndicator = document.getElementById('phaseIndicator');
        if (phaseIndicator) {
            phaseIndicator.style.display = 'inline-flex';
        }
        
        // Initialize with first frame
        if (stateData.frames && stateData.frames.length > 0) {
            updatePhaseDisplay(0);
        }
    } catch (error) {
        stateData = null;
    }
}

// Update phase display based on current video time
function updatePhaseDisplay(currentTime) {
    if (!stateData || !stateData.frames || stateData.frames.length === 0) {
        return;
    }
    
    // Find the frame corresponding to current time
    let targetFrame = null;
    for (const frame of stateData.frames) {
        if (frame.t > currentTime) {
            break;
        }
        targetFrame = frame;
    }
    
    if (!targetFrame) {
        targetFrame = stateData.frames[0];
    }
    
    // Check if phase has changed
    const newPhase = targetFrame.phase || 'preparation';
    if (currentPhaseInfo && currentPhaseInfo.phase === newPhase) {
        return; // No change
    }
    
    // Phase changed, update UI
    currentPhaseInfo = { phase: newPhase };
    
    // Update phase name
    const phaseNameEl = document.getElementById('phaseNameDisplay');
    if (phaseNameEl) {
        let displayName = '';
        if (newPhase === 'CalotTriangleDissection') {
            displayName = 'Calot Triangle Dissection';
        } else if (newPhase === 'preparation') {
            displayName = 'Preparation';
        } else {
            displayName = newPhase.charAt(0).toUpperCase() + newPhase.slice(1);
        }
        
        phaseNameEl.textContent = displayName;
        phaseNameEl.className = 'phase-value';
        if (newPhase === 'CalotTriangleDissection') {
            phaseNameEl.classList.add('dissection');
        }
    }
}

// ==================== AI-Assisted Phase Assessment ====================

/**
 * Build minimal phase payload for ClinicalReportBuilder (same logic as training report).
 */
function buildPhaseDataForClinicalUI(phase) {
    const assessment = phase.assessment;
    const internalId = phase.phase_id_internal || phase.phase_id;
    const po = typeof PhaseObjectives !== 'undefined' ? PhaseObjectives.getPhaseObjective(internalId) : null;
    return {
        phase_id_internal: internalId,
        phase_name: phase.phase_name,
        end_time: phase.end_time,
        start_time: phase.start_time,
        assessment,
        scores: {
            visibility: assessment.visibility,
            safety: assessment.safety,
            efficiency: assessment.efficiency
        },
        cvs_assessment: assessment.cvs_assessment || {},
        objective_assessment: assessment.objective_assessment || {},
        phase_objective: phase.phase_objective || po || null,
        evidence: phase.evidence || [],
        notes: assessment.notes
    };
}

/**
 * CTD: 5 core metrics panel (aligned with clinical report / report-template).
 */
function renderCtdCoreMetricsPanel(phase, esc) {
    if (typeof ClinicalReportBuilder === 'undefined' || !ClinicalReportBuilder.buildPhaseClinical) {
        return '';
    }
    const phaseData = buildPhaseDataForClinicalUI(phase);
    const clinical = ClinicalReportBuilder.buildPhaseClinical(phaseData, phase, {});
    if (!clinical || !clinical.is_ctd) return '';
    const fj = clinical.final_judgment || {};
    const fjCvs = (fj.cvs_status || '').replace(/_/g, ' ');
    const fjPath = (fj.path_reliability || '—').replace(/_/g, ' ');
    const fjReady = fj.readiness_to_proceed || '—';

    let html = `
        <div class="ctd-core-metrics">
            <div class="ctd-core-metrics-head">
                <span class="ctd-core-metrics-title">Core metrics (CTD)</span>
                <span class="ctd-core-metrics-hint">Aligned with training report</span>
            </div>
            <div class="ctd-final-judgment-strip">
                <span class="ctd-fj-chip"><strong>Final CVS</strong> ${esc(fjCvs)}</span>
                <span class="ctd-fj-chip"><strong>Path</strong> ${esc(fjPath)}</span>
                <span class="ctd-fj-chip"><strong>Readiness</strong> ${esc(fjReady)}</span>
            </div>`;

    for (const m of clinical.five_metrics) {
        const pct = Number.isFinite(m.completion_pct) ? m.completion_pct : 0;
        const label = m.rating_word || m.status || '—';
        html += `
            <div class="score-item ctd-metric">
                <label>${esc(m.title)}</label>
                <div class="ctd-metric-row">
                    <div class="ctd-completion-bar-wrap" title="Completion ${pct}%">
                        <div class="ctd-completion-bar" style="width: ${pct}%"></div>
                    </div>
                    <span class="ctd-metric-rating">${esc(String(label))}</span>
                    <span class="ctd-metric-pct">${pct}%</span>
                </div>
            </div>`;
    }
    html += '</div>';
    return html;
}

/**
 * Display auto-scoring form with AI-generated assessment
 * Shows scores as visualizations + numeric values
 * Includes "Edit manually" button for override
 */
function displayAutoScoringForm(phase) {
    const form = document.getElementById('scoringForm');
    const assessment = phase.assessment;
    const isSubmitted = phase.status === 'submitted';
    const tc = assessment.temporal_context || {};
    const source = assessment.scoring_source || 'AI';
    const overallGrade = assessment.overall_grade || computePhaseGrade(assessment);
    const overallScore = assessment.overall_score ?? ((assessment.visibility + assessment.safety + assessment.efficiency) / 3).toFixed(1);
    const esc = (s) => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const isCTD = phase.phase_id_internal === 'CalotTriangleDissection';
    const ctdMetricsPanel = isCTD ? renderCtdCoreMetricsPanel(phase, esc) : '';
    const showLegacyThreeBars = !isCTD || !ctdMetricsPanel;
    const dmn = assessment.display_metric_notes;
    const dmnBlock = (dmn && (dmn.visibility || dmn.safety || dmn.efficiency)) ? `
            <div class="score-item display-metric-notes">
                <label>Dimension notes (secondary LLM synthesis)</label>
                <div class="small text-muted" style="line-height:1.45;">
                    ${dmn.visibility ? `<div><strong>Visibility:</strong> ${esc(dmn.visibility)}</div>` : ''}
                    ${dmn.safety ? `<div><strong>Safety:</strong> ${esc(dmn.safety)}</div>` : ''}
                    ${dmn.efficiency ? `<div><strong>Efficiency:</strong> ${esc(dmn.efficiency)}</div>` : ''}
                </div>
            </div>` : '';
    
    form.innerHTML = `
        <div class="auto-assessment">
            <div class="assessment-header">
                <span class="${isSubmitted ? 'submitted-badge' : 'ai-badge'}">${isSubmitted ? '✓ Submitted' : 'AI Generated'}</span>
                <span class="confidence-badge">Confidence: ${Math.round((assessment.confidence || 0.82) * 100)}%</span>
                ${overallGrade ? `<span class="grade-badge grade-${overallGrade}">${overallGrade}</span>` : ''}
                ${source ? `<span class="source-badge">${source}</span>` : ''}
                ${assessment.scores_source === 'llm_synthesis' ? `<span class="source-badge" title="Scores synthesized from per-clip summaries via a second LLM pass">Synthesized</span>` : ''}
            </div>
            
            ${ctdMetricsPanel}
            
            ${isCTD && ctdMetricsPanel ? `
            <p class="ctd-rubric-footnote">Underlying rubric (stored): visibility ${assessment.visibility}/5 · safety ${assessment.safety}/5 · efficiency ${assessment.efficiency}/5 — drives exposure, safety, and progression rows above.</p>
            ` : ''}
            
            <!-- Visibility Score -->
            ${showLegacyThreeBars ? `
            <div class="score-item">
                <label>Anatomical Visibility</label>
                <div class="score-bar-container">
                    <div class="score-bar" style="width: ${assessment.visibility * 20}%"></div>
                    <span class="score-number">${assessment.visibility}/5</span>
                </div>
            </div>
            
            <!-- Safety Score -->
            <div class="score-item">
                <label>Safety & Technique</label>
                <div class="score-bar-container">
                    <div class="score-bar score-bar-safety" style="width: ${assessment.safety * 20}%"></div>
                    <span class="score-number">${assessment.safety}/5</span>
                </div>
            </div>
            
            <!-- Efficiency Score -->
            <div class="score-item">
                <label>Efficiency</label>
                <div class="score-bar-container">
                    <div class="score-bar score-bar-efficiency" style="width: ${assessment.efficiency * 20}%"></div>
                    <span class="score-number">${assessment.efficiency}/5</span>
                </div>
            </div>
            ` : ''}
            
            ${dmnBlock}
            
            <!-- Bleeding Status -->
            <div class="score-item">
                <label>Bleeding Status</label>
                <div class="bleeding-indicator ${assessment.bleeding}">
                    ${assessment.bleeding === 'no_bleeding' ? 'No bleeding' : 
                      assessment.bleeding === 'controlled_bleeding' ? 'Controlled bleeding' : 
                      'Bleeding complication'}
                </div>
            </div>
            
            <!-- Notes -->
            <div class="score-item">
                <label>Notes</label>
                <div class="auto-notes">${assessment.notes}</div>
            </div>
            
            ${(tc.visibility_trend || tc.safety_pattern || tc.bleeding_pattern || tc.progression_quality || tc.traction_quality || tc.dissection_continuity || tc.hesitation || tc.bleeding_control) ? `
            <!-- Temporal Patterns (Clip-level) -->
            <div class="score-item temporal-patterns">
                <label>Temporal Patterns (clip-level)</label>
                <div class="temporal-tags">
                    ${tc.visibility_trend ? `<span class="temporal-tag">Visibility: ${tc.visibility_trend}</span>` : ''}
                    ${tc.safety_pattern ? `<span class="temporal-tag">Safety: ${tc.safety_pattern.replace(/_/g, ' ')}</span>` : ''}
                    ${tc.bleeding_pattern ? `<span class="temporal-tag">Bleeding: ${tc.bleeding_pattern}</span>` : ''}
                    ${tc.progression_quality ? `<span class="temporal-tag">Progression: ${tc.progression_quality.replace(/_/g, ' ')}</span>` : ''}
                    ${tc.traction_quality ? `<span class="temporal-tag">Traction: ${tc.traction_quality}/5</span>` : ''}
                    ${tc.dissection_continuity ? `<span class="temporal-tag">Continuity: ${tc.dissection_continuity}/5</span>` : ''}
                    ${tc.hesitation ? `<span class="temporal-tag">Hesitation: ${tc.hesitation}</span>` : ''}
                    ${tc.bleeding_control ? `<span class="temporal-tag">Bleeding control: ${tc.bleeding_control}</span>` : ''}
                </div>
            </div>
            ` : ''}
            
            <!-- Actions: Only show Edit button if not submitted -->
            ${!isSubmitted ? `
            <button class="btn btn-secondary btn-block" onclick="switchToManualMode('${phase.phase_id}')">
                ✏️ Edit Manually
            </button>
            ` : ''}
        </div>
    `;
}

/**
 * Switch to manual editing mode
 * Pre-fills with AI values for override
 */
function switchToManualMode(phaseId) {
    const phase = phases.find(p => p.phase_id === phaseId);
    if (!phase) return;
    
    const form = document.getElementById('scoringForm');
    const assessment = phase.assessment;
    
    const isCTDManual = phase.phase_id_internal === 'CalotTriangleDissection';
    form.innerHTML = `
        <div class="manual-assessment">
            <div class="assessment-header">
                <span class="manual-badge">Manual Edit</span>
                <button class="btn btn-sm btn-link" onclick="revertToAI('${phaseId}')">⎌ Revert to AI</button>
            </div>
            ${isCTDManual ? `<p class="ctd-manual-hint">CTD: three rubric scores below feed exposure, safety, and progression in the report; CVS / path / readiness come from the pipeline assessment.</p>` : ''}
            
            <!-- Visibility Score -->
            <div class="score-item">
                <label>Anatomical Visibility</label>
                <div class="score-buttons">
                    ${[1,2,3,4,5].map(n => `<button class="score-btn ${n === assessment.visibility ? 'active' : ''}" onclick="setScore('${phaseId}', 'visibility', ${n})">${n}</button>`).join('')}
                </div>
            </div>
            
            <!-- Safety Score -->
            <div class="score-item">
                <label>Safety & Technique</label>
                <div class="score-buttons">
                    ${[1,2,3,4,5].map(n => `<button class="score-btn ${n === assessment.safety ? 'active' : ''}" onclick="setScore('${phaseId}', 'safety', ${n})">${n}</button>`).join('')}
                </div>
            </div>
            
            <!-- Efficiency Score -->
            <div class="score-item">
                <label>Efficiency</label>
                <div class="score-buttons">
                    ${[1,2,3,4,5].map(n => `<button class="score-btn ${n === assessment.efficiency ? 'active' : ''}" onclick="setScore('${phaseId}', 'efficiency', ${n})">${n}</button>`).join('')}
                </div>
            </div>
            
            <!-- Bleeding Status -->
            <div class="score-item">
                <label>Bleeding Status</label>
                <div class="radio-group">
                    <label><input type="radio" name="bleeding" value="no_bleeding" ${assessment.bleeding === 'no_bleeding' ? 'checked' : ''} onchange="setScore('${phaseId}', 'bleeding', 'no_bleeding')"> No Bleeding</label>
                    <label><input type="radio" name="bleeding" value="controlled_bleeding" ${assessment.bleeding === 'controlled_bleeding' ? 'checked' : ''} onchange="setScore('${phaseId}', 'bleeding', 'controlled_bleeding')"> Controlled</label>
                    <label><input type="radio" name="bleeding" value="bleeding_complication" ${assessment.bleeding === 'bleeding_complication' ? 'checked' : ''} onchange="setScore('${phaseId}', 'bleeding', 'bleeding_complication')"> Complication</label>
                </div>
            </div>
            
            <!-- Notes -->
            <div class="score-item">
                <label>Notes</label>
                <textarea id="manualNotes" class="form-control" rows="3">${assessment.notes}</textarea>
            </div>
        </div>
    `;
    
    phase.assessment.is_manual_override = true;
}

/**
 * Revert manual edits back to AI suggestion
 */
function revertToAI(phaseId) {
    const phase = phases.find(p => p.phase_id === phaseId);
    if (!phase) return;
    
    phase.assessment.is_manual_override = false;
    displayAutoScoringForm(phase);
}

/**
 * Set score value in manual mode
 */
function setScore(phaseId, metric, value) {
    const phase = phases.find(p => p.phase_id === phaseId);
    if (!phase) return;
    
    phase.assessment[metric] = value;
    
    // Update UI to reflect active state
    if (metric !== 'bleeding') {
        const buttons = document.querySelectorAll(`.score-item:has(label:contains("${metric}")) .score-btn`);
        buttons.forEach((btn, idx) => {
            btn.classList.toggle('active', idx + 1 === value);
        });
    }
}

/**
 * 从原视频抽帧，供 VLM / 阶段分析（与分割叠加图分离，避免 mask 干扰视野）。
 */
async function captureVideoFrameSync(timestamp) {
    const capVideo = (videoNoMask && videoNoMask.readyState >= 2) ? videoNoMask : videoElement;
    if (!capVideo) return null;

    const canvas = document.createElement('canvas');
    const currentTime = capVideo.currentTime;
    const wasPaused = capVideo.paused;

    return new Promise((resolve) => {
        const onSeeked = () => {
            canvas.width = capVideo.videoWidth;
            canvas.height = capVideo.videoHeight;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(capVideo, 0, 0, canvas.width, canvas.height);
            const dataURL = canvas.toDataURL('image/jpeg', 0.75);

            capVideo.removeEventListener('seeked', onSeeked);

            capVideo.currentTime = currentTime;
            if (!wasPaused) {
                capVideo.play().catch(e => console.warn('Play prevented'));
            }

            resolve(dataURL);
        };

        capVideo.addEventListener('seeked', onSeeked);
        capVideo.currentTime = timestamp;
    });
}

/**
 * 从分割叠加视频抽帧，用于报告与证据缩略图展示（仅视觉呈现，不用于 VLM 分析）。
 */
async function captureReportVideoFrameSync(timestamp) {
    const capVideo = (videoWithMask && videoWithMask.readyState >= 2) ? videoWithMask : videoElement;
    if (!capVideo) return null;

    const canvas = document.createElement('canvas');
    const currentTime = capVideo.currentTime;
    const wasPaused = capVideo.paused;

    return new Promise((resolve) => {
        const onSeeked = () => {
            canvas.width = capVideo.videoWidth;
            canvas.height = capVideo.videoHeight;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(capVideo, 0, 0, canvas.width, canvas.height);
            const dataURL = canvas.toDataURL('image/jpeg', 0.75);

            capVideo.removeEventListener('seeked', onSeeked);

            capVideo.currentTime = currentTime;
            if (!wasPaused) {
                capVideo.play().catch(e => console.warn('Play prevented'));
            }

            resolve(dataURL);
        };

        capVideo.addEventListener('seeked', onSeeked);
        capVideo.currentTime = timestamp;
    });
}

if (typeof window !== 'undefined') {
    window.captureReportVideoFrameSync = captureReportVideoFrameSync;
}

/** Max evidence frames shown in analysis UI / report (risk & key metrics first). */
const MAX_KEY_EVIDENCE_FRAMES = 8;

/**
 * Prefer bleeding / safety / CVS-related frames when trimming a long list (legacy sessions).
 */
function prioritizeEvidenceForReport(evidence, max = MAX_KEY_EVIDENCE_FRAMES) {
    if (!evidence || evidence.length === 0) return [];
    if (evidence.length <= max) return evidence.slice();
    const tOf = (e) => (e.ts != null ? e.ts : e.timestamp) || 0;
    const rank = (e) => {
        const blob = (JSON.stringify(e.metric_tags || []) + ' ' + (e.rationale || '') + ' ' + (e.evidence_type || '')).toLowerCase();
        let s = 0;
        if (e.evidence_type === 'negative') s += 4;
        if (/bleed|unsafe|risk|negative|bleeding|danger/.test(blob)) s += 3;
        if (/cvs|final|exposure|safety|partial|achieved|ambigu/.test(blob)) s += 2;
        return s;
    };
    return [...evidence].sort((a, b) => rank(b) - rank(a) || tOf(a) - tOf(b)).slice(0, max);
}

/**
 * Display evidence frames with video thumbnails
 */
async function displayEvidence(phase) {
    const evidenceList = document.getElementById('evidenceList');
    const section = document.getElementById('evidenceSection');
    const isSubmitted = phase.status === 'submitted';
    
    if (!phase.evidence || phase.evidence.length === 0) {
        evidenceList.innerHTML = '<p class="hint">No evidence frames selected</p>';
        return;
    }

    const shown = prioritizeEvidenceForReport(phase.evidence, MAX_KEY_EVIDENCE_FRAMES);
    const moreCount = phase.evidence.length - shown.length;
    
    // First render with placeholders
    evidenceList.innerHTML = (moreCount > 0
        ? `<p class="hint evidence-cap-hint">Showing ${shown.length} key frames (risk &amp; metrics priority). ${moreCount} additional frame(s) omitted from this list.</p>`
        : '') + shown.map(item => `
        <div class="evidence-item" data-timestamp="${item.ts}">
            <div class="evidence-thumbnail-wrapper" onclick="jumpToTime(${item.ts})">
                <div class="evidence-thumbnail loading" id="evidence-thumb-${phase.phase_id}-${item.ts}">
                    <div class="evidence-placeholder">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor">
                            <rect x="3" y="3" width="18" height="18" rx="2"/>
                        </svg>
                        <span class="evidence-time-overlay">${formatTime(item.ts)}</span>
                    </div>
                </div>
            </div>
            <div class="evidence-tags">
                ${item.metric_tags.map(tag => `<span class="tag tag-${tag}">${tag}</span>`).join('')}
            </div>
            <div class="evidence-rationale">${item.rationale}</div>
            ${!isSubmitted ? `<button class="btn-remove" onclick="removeEvidence('${phase.phase_id}', ${item.ts})">×</button>` : ''}
        </div>
    `).join('');
    
    section.style.display = 'block';
    
    // Asynchronously load actual video frames (sequential to avoid all capturing same frame)
    const displayVideo = (videoWithMask && videoWithMask.readyState >= 2) ? videoWithMask : videoElement;
    if (displayVideo && displayVideo.readyState >= 2) {
        for (const item of shown) {
            await extractAndDisplayThumbnail(item.ts, phase.phase_id);
        }
    }
}

/**
 * Extract video frame and display as thumbnail
 */
async function extractAndDisplayThumbnail(timestamp, phaseId) {
    const thumbElement = document.getElementById(`evidence-thumb-${phaseId}-${timestamp}`);
    const displayVideo = (videoWithMask && videoWithMask.readyState >= 2) ? videoWithMask : videoElement;
    if (!thumbElement || !displayVideo) return;
    
    try {
        // Create temporary canvas to capture frame
        const canvas = document.createElement('canvas');
        const video = displayVideo;
        
        // Store current state
        const currentTime = video.currentTime;
        const wasPaused = video.paused;
        
        // Seek to target time
        video.currentTime = timestamp;
        
        await new Promise((resolve) => {
            const onSeeked = () => {
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                
                // Get image data and display
                const imageData = canvas.toDataURL('image/jpeg', 0.75);
                
                // Replace placeholder with actual image
                thumbElement.innerHTML = `
                    <img src="${imageData}" alt="Evidence frame" class="evidence-image">
                    <span class="evidence-time-overlay">${formatTime(timestamp)}</span>
                `;
                thumbElement.classList.remove('loading');
                
                // Store full-size image for lightbox
                thumbElement.dataset.fullImage = imageData;
                
                video.removeEventListener('seeked', onSeeked);
                
                // Restore original time
                video.currentTime = currentTime;
                if (!wasPaused) {
                    video.play().catch(err => console.warn('Auto-play prevented'));
                }
                
                resolve();
            };
            
            video.addEventListener('seeked', onSeeked);
        });
        
    } catch (error) {
        console.error('[Evidence] Failed to extract thumbnail:', error);
        // Keep placeholder on error
    }
}

/**
 * View evidence in fullscreen lightbox
 */
function viewEvidenceFullscreen(timestamp, phaseId) {
    const thumbElement = document.getElementById(`evidence-thumb-${phaseId}-${timestamp}`);
    if (!thumbElement) return;
    
    const fullImage = thumbElement.dataset.fullImage;
    if (!fullImage) {
        // If image not loaded yet, just jump to timestamp
        jumpToTime(timestamp);
        return;
    }
    
    // Create lightbox overlay
    const lightbox = document.createElement('div');
    lightbox.className = 'evidence-lightbox';
    lightbox.innerHTML = `
        <div class="lightbox-content">
            <button class="lightbox-close" onclick="this.parentElement.parentElement.remove()">×</button>
            <img src="${fullImage}" alt="Evidence frame" class="lightbox-image">
            <div class="lightbox-caption">
                Frame at ${formatTime(timestamp)}
                <button class="btn btn-sm" onclick="jumpToTime(${timestamp}); this.closest('.evidence-lightbox').remove();">
                    Jump to Video
                </button>
            </div>
        </div>
    `;
    
    // Close on click outside
    lightbox.addEventListener('click', function(e) {
        if (e.target === lightbox) {
            lightbox.remove();
        }
    });
    
    document.body.appendChild(lightbox);
}

/**
 * Get phase color based on phase type
 */
function getPhaseColor(phaseId) {
    const colorMap = {
        'preparation': '#3B82F6',
        'CalotTriangleDissection': '#F59E0B',
        'gallbladder_dissection': '#10B981',
        'specimen_extraction': '#8B5CF6',
        'closure': '#6366F1'
    };
    return colorMap[phaseId] || '#6B7280';
}

/**
 * Show/hide loading overlay
 */
function showLoadingOverlay(message) {
    let overlay = document.getElementById('loadingOverlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'loadingOverlay';
        overlay.className = 'loading-overlay';
        document.body.appendChild(overlay);
    }
    overlay.innerHTML = `
        <div class="loading-spinner"></div>
        <p>${message}</p>
    `;
    overlay.style.display = 'flex';
}

function hideLoadingOverlay() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        overlay.style.display = 'none';
    }
}

/**
 * Jump video to specific timestamp
 */
function jumpToTime(timestamp) {
    if (videoElement) {
        videoElement.currentTime = timestamp;
    }
}

/**
 * Remove evidence frame
 */
function removeEvidence(phaseId, timestamp) {
    const phase = phases.find(p => p.phase_id === phaseId);
    if (!phase) return;
    
    phase.evidence = phase.evidence.filter(e => e.ts !== timestamp);
    displayEvidence(phase);
}

/**
 * Format time as MM:SS
 */
function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

/**
 * Show notification toast
 */
function showNotification(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `notification-toast ${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.classList.add('show');
    }, 10);
    
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

/**
 * Show "Generate Report" button after first phase submission
 */
function showGenerateReportButton() {
    const timelineActions = document.querySelector('.timeline-actions');
    if (!timelineActions) return;
    
    // Check if button already exists
    if (document.getElementById('generateReportBtn')) return;
    
    const btn = document.createElement('button');
    btn.id = 'generateReportBtn';
    btn.className = 'btn btn-primary';
    btn.onclick = generateReport;
    btn.innerHTML = '📄 Generate Report';
    timelineActions.appendChild(btn);
}

// ==================== Report Generation ====================

/**
 * Generate comprehensive assessment report
 * Includes: per-phase scores, evidence, overall summary, recommendations
 * Switches to Reports View to display
 */
async function generateReport() {
    const submittedPhases = phases.filter(p => p.status === 'submitted');
    
    if (submittedPhases.length === 0) {
        alert('Please submit at least one phase assessment before generating a report.');
        return;
    }
    
    showLoadingOverlay('Generating report...');
    
    try {
        const report = await buildReport(submittedPhases);
        
        // Store report globally
        window.currentReport = report;
        
        hideLoadingOverlay();
        
        // Switch to Reports View
        showView('reports');
        
        // Display report in Reports View
        displayReportInView(report);
        
        console.log('[Report] Generated and displayed in Reports View');
        
    } catch (error) {
        hideLoadingOverlay();
        console.error('[Report] Generation error:', error);
        alert('Error generating report: ' + error.message);
    }
}

/**
 * Build standardized Scala AI Training Report data structure
 * Following clinical training report template with grounded evidence
 */
async function buildReport(submittedPhases) {
    const now = new Date();
    
    // 从 currentCase 获取 case 信息，如果没有则使用默认值
    const caseName = currentCase?.case_name || currentVideo?.filename || 'Untitled Case';
    const surgeon = currentCase?.surgeon || '';
    const institution = currentCase?.institution || 'Surgical Training Simulator';
    const createdAt = currentCase?.date || now.toISOString();
    
    // 格式化创建时间显示
    let createdAtDisplay = createdAt;
    try {
        const dateObj = new Date(createdAt);
        if (!isNaN(dateObj.getTime())) {
            createdAtDisplay = dateObj.toLocaleString();
        }
    } catch (e) {
        // 如果日期解析失败，使用原始值
    }
    
    const report = {
        // Cover / Header metadata
        report_type: 'Scala Clinical Training Assessment',
        surgery_type: 'Laparoscopic cholecystectomy (when applicable)',
        case_id: currentJobId,
        case_name: caseName,
        created_at: createdAt,
        created_at_display: createdAtDisplay,
        surgeon: surgeon,
        institution: institution,
        generated_at: now.toISOString(),
        generated_at_display: now.toLocaleString(),
        video_duration: videoElement ? videoElement.duration : 0,
        video_duration_display: formatTime(videoElement ? videoElement.duration : 0),
        model_versions: {
            segmentation: 'v2.1.0',
            phase_detection: 'v1.3.0',
            scoring_rubric: 'v1.0.0',
            vlm_display: 'synthesize-phase-display-metrics'
        },
        evaluator: submittedPhases.some(p => p.assessment.is_manual_override)
            ? 'Human-reviewed'
            : (submittedPhases.some(p => p.assessment?.scoring_source === 'VLM_Pipeline') ? 'VLM Pipeline + rules' : 'AI'),
        
        // Overall summary data
        overall_summary: {},
        key_findings: [],
        
        // Phase timeline for visualization
        timeline: {
            total_duration: videoElement ? videoElement.duration : 0,
            phases: []
        },
        
        // Detailed phase assessments
        phases: [],
        
        // Training recommendations (grounded)
        recommendations: [],
        
        // Evidence appendix
        evidence_index: []
    };
    
    // Compute overall metrics
    const avgVis = submittedPhases.reduce((sum, p) => sum + p.assessment.visibility, 0) / submittedPhases.length;
    const avgSafety = submittedPhases.reduce((sum, p) => sum + p.assessment.safety, 0) / submittedPhases.length;
    const avgEff = submittedPhases.reduce((sum, p) => sum + p.assessment.efficiency, 0) / submittedPhases.length;
    
    // 统计出血情况（新三分类）
    const noBleeding = submittedPhases.filter(p => p.assessment.bleeding === 'no_bleeding').length;
    const controlledBleeding = submittedPhases.filter(p => p.assessment.bleeding === 'controlled_bleeding').length;
    const bleedingComplications = submittedPhases.filter(p => p.assessment.bleeding === 'bleeding_complication').length;
    
    const overallGrade = computeOverallGrade(avgVis, avgSafety, avgEff);
    
    report.overall_summary = {
        total_phases: submittedPhases.length,
        avg_visibility: avgVis.toFixed(1),
        avg_safety: avgSafety.toFixed(1),
        avg_efficiency: avgEff.toFixed(1),
        bleeding_no: noBleeding,
        bleeding_controlled: controlledBleeding,
        bleeding_complication: bleedingComplications,
        overall_grade: overallGrade,
        grade_interpretation: getGradeInterpretation(overallGrade)
    };

    // --- TRAINING REPORT: training_summary (derived from phases, read-only) ---
    report.training_summary = buildTrainingSummary(submittedPhases);

    // --- TRAINING REPORT: skill_profile (derived from overall_summary) ---
    report.skill_profile = buildSkillProfile(report.overall_summary, submittedPhases);

    // --- TRAINING REPORT: surgical_narrative (derived from phases) ---
    report.surgical_narrative = buildSurgicalNarrative(submittedPhases);
    
    // Generate key findings (grounded in phase data) — kept short; detailed narrative is in clinical blocks
    report.key_findings = generateKeyFindings(submittedPhases);
    
    // Build timeline data
    for (const phase of submittedPhases) {
        report.timeline.phases.push({
            phase_name: phase.phase_name,
            start_time: phase.start_time,
            end_time: phase.end_time,
            color: phase.color,
            anchor_id: `phase_${phase.phase_id}`
        });
    }
    
    // Build detailed phase assessments (with evidence image capture)
    for (let i = 0; i < submittedPhases.length; i++) {
        const phase = submittedPhases[i];
        
        // Capture evidence images for report
        let evidenceWithImages = null;
        if (phase.evidence && phase.evidence.length > 0) {
            evidenceWithImages = [];
            const evForReport = prioritizeEvidenceForReport(phase.evidence, MAX_KEY_EVIDENCE_FRAMES);
            for (const e of evForReport) {
                // Try to get image from already-loaded thumbnail
                const thumbElement = document.getElementById(`evidence-thumb-${phase.phase_id}-${e.ts}`);
                let imageData = null;
                if (thumbElement && thumbElement.dataset.fullImage) {
                    imageData = thumbElement.dataset.fullImage;
                } else if (videoElement || videoWithMask) {
                    // Fallback: 报告用叠加视频帧（与 VLM 使用的原帧分离）
                    try {
                        imageData = await captureReportVideoFrameSync(e.ts);
                    } catch (err) {
                        console.warn('[Report] Could not capture evidence frame:', err);
                    }
                }
                
                const teaching = buildEvidenceTeaching(e);
                evidenceWithImages.push({
                    timestamp: e.ts,
                    timestamp_display: formatTime(e.ts),
                    metric_tags: e.metric_tags || [],
                    rationale: e.rationale,
                    frame_index: e.frame_index,
                    image_data: imageData,
                    teaching: teaching,
                    supports_finding_id: e.supports_finding_id,
                    supports_finding_type: e.supports_finding || e.metric_tags?.[1],
                    supports_objective_dimension: e.supports_objective_dimension
                });
            }
        }
        
        const phaseData = {
            phase_number: i + 1,
            phase_id: phase.phase_id,
            phase_id_internal: phase.phase_id_internal,
            phase_name: phase.phase_name,
            time_range: `${formatTime(phase.start_time)} - ${formatTime(phase.end_time)}`,
            start_time: phase.start_time,
            end_time: phase.end_time,
            duration: Math.round(phase.end_time - phase.start_time),
            assessed_by: phase.assessment.is_manual_override ? 'Human' : (phase.assessment.scoring_source || 'AI'),
            assessment: phase.assessment,
            phase_grade: computePhaseGrade(phase.assessment),
            overall_score: phase.assessment.overall_score,
            temporal_context: phase.assessment.temporal_context,
            
            // Score breakdown
            scores: {
                visibility: phase.assessment.visibility,
                safety: phase.assessment.safety,
                efficiency: phase.assessment.efficiency,
                bleeding: phase.assessment.bleeding
            },
            
            // Evidence (with images)
            evidence: evidenceWithImages,
            
            // Findings (what went well / what to improve)
            findings: generatePhaseFindings(phase),
            
            // Metric rationale (why these scores) - now includes segment references
            metric_rationale: generateMetricRationale(phase),
            
            // Segments analyzed (for report transparency)
            segments_analyzed: (phase.assessment?.evidence_moments || []).map(({ moment }) => ({
                time_range: `${formatTime(moment.start_t)}–${formatTime(moment.end_t)}`,
                type: moment.type,
                reason: moment.reason
            })),
            
            // Original notes
            notes: phase.assessment.notes,
            
            // VLM Pipeline: objective-driven data
            cvs_assessment: phase.assessment?.cvs_assessment,
            raw_findings: aggregateFindingsForReport(phase.assessment?.findings),
            recommendations: phase.assessment?.recommendations,
            objective_assessment: phase.assessment?.objective_assessment,
            phase_objective: (typeof PhaseObjectives !== 'undefined' && PhaseObjectives.getPhaseObjective(phase.phase_id_internal || phase.phase_id)) || null
        };

        if (typeof ClinicalReportBuilder !== 'undefined' && ClinicalReportBuilder.buildPhaseClinical) {
            phaseData.clinical = ClinicalReportBuilder.buildPhaseClinical(phaseData, phase, report.training_summary);
        }

        report.phases.push(phaseData);
        
        // Add to evidence index
        if (phaseData.evidence) {
            phaseData.evidence.forEach(e => {
                report.evidence_index.push({
                    phase_number: phaseData.phase_number,
                    phase_name: phaseData.phase_name,
                    timestamp: e.timestamp_display,
                    metric_tags: e.metric_tags.join(', '),
                    evidence_id: `evidence_${phaseData.phase_id}_${e.frame_index}`
                });
            });
        }
    }
    
    // Generate grounded recommendations (with linked_issue_id from training_summary)
    report.recommendations = generateGroundedRecommendations(submittedPhases, report.overall_summary, report.training_summary);

    if (typeof ClinicalReportBuilder !== 'undefined' && ClinicalReportBuilder.buildCaseExecutive) {
        report.clinical_executive = ClinicalReportBuilder.buildCaseExecutive(report);
    }
    
    return report;
}

/**
 * Compute overall grade (A-F)
 */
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

/**
 * Get grade interpretation text
 */
function getGradeInterpretation(grade) {
    const interpretations = {
        'A': 'Excellent performance across all metrics',
        'B+': 'Strong performance with minor areas for improvement',
        'B': 'Good performance with some improvement needed',
        'C+': 'Satisfactory performance requiring focused practice',
        'C': 'Basic competency demonstrated; significant improvement needed',
        'D': 'Below standard performance; requires intensive practice',
        'F': 'Unsatisfactory performance; fundamental skills need development'
    };
    return interpretations[grade] || 'Performance assessment completed';
}

/**
 * Compute phase-level grade (use assessment.overall_grade if from AI fusion)
 */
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

/**
 * Build specific issue description from phase findings + first evidence rationale.
 * Used for critical_issues to make feedback actionable.
 * @deprecated Use buildIssueNarrative(phase, issueType) for per-metric text.
 */
function buildIssueDescription(phase) {
    const findings = (phase.findings || generatePhaseFindings(phase)) || {};
    const finding = (findings.to_improve || []).join('; ').trim();
    const evidence = (phase.evidence?.[0]?.rationale || '').trim();
    return (finding + ' ' + evidence).trim() || 'Performance issue detected';
}

/**
 * Per-issue narrative: prefer secondary LLM metric_notes, then matching finding, then rule-based to_improve.
 */
function buildIssueNarrative(phase, issueType) {
    const dm = phase.assessment?.display_metric_notes;
    if (dm) {
        if (issueType === 'safety' && dm.safety) return String(dm.safety).trim();
        if (issueType === 'visibility' && dm.visibility) return String(dm.visibility).trim();
        if (issueType === 'efficiency' && dm.efficiency) return String(dm.efficiency).trim();
    }
    const findings = phase.assessment?.findings || [];
    const blob = (f) => ((f.type || '') + ' ' + (f.description || '')).toLowerCase();
    let hit = null;
    if (issueType === 'safety') {
        hit = findings.find(f => /unsafe|bleeding|risk|danger|l-hook|maneuver|instrument/i.test(blob(f)));
    } else if (issueType === 'visibility') {
        hit = findings.find(f =>
            /exposure|visibility|obscur|smoke|structure|identif|clearance/i.test(blob(f)) &&
            !/^unsafe_maneuver|bleeding_event$/i.test((f.type || '').trim())
        );
    } else if (issueType === 'efficiency') {
        hit = findings.find(f => /stall|stuck|repeated|hesitat|progress|inefficient|time/i.test(blob(f)));
    } else if (issueType === 'bleeding') {
        hit = findings.find(f => /bleed|blood|hemorrh|ooz/i.test(blob(f)));
    }
    if (hit && (hit.description || '').trim()) return hit.description.trim();

    const gf = generatePhaseFindings(phase);
    if (issueType === 'safety') return gf.to_improve.find(x => /instrument|proximity|structure|cautious/i.test(x)) || gf.to_improve[0] || '';
    if (issueType === 'visibility') return gf.to_improve.find(x => /visibility|smoke|blood|irrigation/i.test(x)) || gf.to_improve[0] || '';
    if (issueType === 'efficiency') return gf.to_improve.find(x => /duration|systematic|fluency|efficiency/i.test(x)) || gf.to_improve[0] || '';
    return gf.to_improve[0] || 'Performance issue detected';
}

/**
 * Evidence timestamp best aligned with issue type (not always evidence[0]).
 */
function pickEvidenceTimestampForIssue(phase, issueType) {
    const ev = phase.evidence || [];
    const findings = phase.assessment?.findings || [];
    const fromFinding = (pred) => {
        const f = findings.find(pred);
        if (f && typeof f.clip_t_center === 'number') return f.clip_t_center;
        return null;
    };
    if (issueType === 'safety') {
        let ts = fromFinding(f => /unsafe|bleeding|risk|danger/i.test((f.type || '') + (f.description || '')));
        if (ts != null) return ts;
        const e = ev.find(x => /unsafe|bleed|risk|negative/i.test(JSON.stringify(x.metric_tags || []) + (x.rationale || '')));
        if (e) return e.ts;
    } else if (issueType === 'visibility') {
        let ts = fromFinding(f =>
            /exposure|visibility|obscur|structure|identif/i.test((f.type || '') + (f.description || '')) &&
            !/unsafe_maneuver|bleeding_event/i.test(f.type || '')
        );
        if (ts != null) return ts;
        const e = ev.find(x => /exposure|visibility|cvs_partial|positive/i.test(JSON.stringify(x.metric_tags || []) + (x.rationale || '')));
        if (e) return e.ts;
    } else if (issueType === 'efficiency') {
        let ts = fromFinding(f => /stall|progress|stuck|repeated|hesitat/i.test((f.type || '') + (f.description || '')));
        if (ts != null) return ts;
    } else if (issueType === 'bleeding') {
        let ts = fromFinding(f => /bleed|blood|hemorrh/i.test((f.type || '') + (f.description || '')));
        if (ts != null) return ts;
    }
    return ev[0]?.ts ?? null;
}

/**
 * Group raw per-clip findings by type for report (reduces duplicate bullets).
 */
function aggregateFindingsForReport(findings) {
    if (!findings || !findings.length) return [];
    const groups = new Map();
    for (const f of findings) {
        const key = (f.type || 'unknown').toLowerCase();
        if (!groups.has(key)) {
            groups.set(key, { type: f.type, severity: f.severity, count: 0, sample: '' });
        }
        const g = groups.get(key);
        g.count++;
        const d = (f.description || '').trim();
        if (d && !g.sample) g.sample = d;
    }
    return Array.from(groups.values()).map(g => ({
        type: g.type,
        severity: g.severity,
        count: g.count,
        description: g.count > 1 ? `${g.sample} (${g.count}× similar)` : g.sample
    }));
}

/**
 * Derive severity for an issue: "high" | "medium" | "low"
 * Rules: safety→high, bleeding_complication→high, efficiency≤2→medium, visibility→low
 */
function getIssueSeverity(type, phase) {
    if (type === 'safety') return 'high';
    if (type === 'bleeding') return 'high';
    if (type === 'efficiency' && phase?.assessment?.efficiency <= 2) return 'medium';
    if (type === 'visibility') return 'low';
    return 'medium';
}

/**
 * Build training_summary: critical_issues (with id, severity), strengths, priority_focus.
 * Derived from submittedPhases only. Read-only.
 */
function buildTrainingSummary(phases) {
    const critical_issues = [];
    const strengths = [];
    const priority_focus = [];
    let issueIndex = 0;

    for (const phase of phases) {
        const findings = generatePhaseFindings(phase);
        const seenDesc = new Set();

        const pushIssue = (type, assessmentGate) => {
            if (!assessmentGate) return;
            const description = buildIssueNarrative(phase, type);
            const key = description.slice(0, 280);
            if (seenDesc.has(key)) return;
            seenDesc.add(key);
            critical_issues.push({
                id: 'issue_' + (issueIndex++),
                type,
                phase: phase.phase_name,
                description,
                evidence_ts: pickEvidenceTimestampForIssue(phase, type),
                severity: getIssueSeverity(type, phase)
            });
        };

        pushIssue('safety', phase.assessment.safety <= 2);
        pushIssue('bleeding', phase.assessment.bleeding === 'bleeding_complication');
        pushIssue('efficiency', phase.assessment.efficiency <= 2);
        pushIssue('visibility', phase.assessment.visibility <= 2);

        if (phase.assessment.visibility >= 4) {
            strengths.push({
                phase: phase.phase_name,
                description: findings.went_well?.[0] || 'Good visibility maintained'
            });
        }
    }

    // priority_focus: safety first, then efficiency, then visibility (dedupe same text)
    const seenPri = new Set();
    const safetyIssues = critical_issues.filter(i => i.type === 'safety');
    const effIssues = critical_issues.filter(i => i.type === 'efficiency');
    const lowVisIssues = critical_issues.filter(i => i.type === 'visibility');
    for (const i of safetyIssues) {
        const k = `safety_${i.description.slice(0, 200)}`;
        if (seenPri.has(k)) continue;
        seenPri.add(k);
        priority_focus.push({ type: 'safety', phase: i.phase, issue: i.description });
    }
    for (const i of effIssues) {
        const k = `eff_${i.description.slice(0, 200)}`;
        if (seenPri.has(k)) continue;
        seenPri.add(k);
        priority_focus.push({ type: 'efficiency', phase: i.phase, issue: i.description });
    }
    for (const i of lowVisIssues) {
        const k = `vis_${i.description.slice(0, 200)}`;
        if (seenPri.has(k)) continue;
        seenPri.add(k);
        priority_focus.push({ type: 'visibility', phase: i.phase, issue: i.description });
    }

    return { critical_issues, strengths, priority_focus };
}

/**
 * Build skill_profile: exposure_control, instrument_safety, procedure_progression, overall_interpretation.
 * Derived from overall_summary and phases.
 */
function buildSkillProfile(summary, phases) {
    const avgVis = parseFloat(summary.avg_visibility) || 3;
    const avgSafety = parseFloat(summary.avg_safety) || 3;
    const avgEff = parseFloat(summary.avg_efficiency) || 3;

    const parts = [];
    if (avgSafety < 3) parts.push('Instrument handling requires improvement due to safety risks');
    if (avgEff < 3) parts.push('Procedure progression is inefficient with repeated non-productive actions');
    if (avgVis >= 4) parts.push('Good exposure maintained across phases');
    if (parts.length === 0) parts.push('Performance within expected range across metrics');

    return {
        exposure_control: avgVis,
        instrument_safety: avgSafety,
        procedure_progression: avgEff,
        overall_interpretation: parts.join('. ')
    };
}

/**
 * Build surgical_narrative: narrative string with cause + impact for each phase.
 */
function buildSurgicalNarrative(phases) {
    if (!phases || phases.length === 0) return 'No phases evaluated.';
    const sorted = [...phases].sort((a, b) => a.start_time - b.start_time);
    const parts = [];
    for (const p of sorted) {
        const vis = p.assessment.visibility;
        const visDesc = vis >= 4 ? 'good visibility' : vis >= 3 ? 'adequate visibility' : 'limited visibility';
        const findings = generatePhaseFindings(p);
        const issue = findings.to_improve?.[0];
        const strength = findings.went_well?.[0];
        const bleed = p.assessment.bleeding === 'bleeding_complication' ? 'bleeding complication' :
            p.assessment.bleeding === 'controlled_bleeding' ? 'controlled bleeding' : 'no significant bleeding';

        let line = `During ${p.phase_name} (${formatTime(p.start_time)}–${formatTime(p.end_time)}), ${visDesc} was observed. `;
        if (issue) {
            const impact = p.assessment.safety <= 2 ? ', leading to increased risk of surgical complications' :
                p.assessment.efficiency <= 2 ? ', leading to prolonged dissection time and reduced efficiency score' :
                p.assessment.visibility <= 2 ? ', leading to obscured critical structures and compromised safety' : '';
            line += `Concern: ${issue}${impact}. `;
        } else if (strength) {
            line += `${strength}. `;
        }
        line += `Bleeding status: ${bleed}.`;
        parts.push(line);
    }
    const avgEff = parseFloat(phases.reduce((s, p) => s + p.assessment.efficiency, 0) / phases.length);
    const progSummary = avgEff >= 3.5
        ? 'steady progression with minimal non-productive actions'
        : 'room for efficiency improvement, with prolonged dissection time and reduced efficiency score in some phases';
    return 'The procedure started with ' + (sorted[0]?.assessment?.visibility >= 4 ? 'good' : 'adequate') + ' initial exposure. ' +
        parts.join(' ') + ' Later phases showed ' + progSummary + '.';
}

/**
 * Derive evidence severity from tags: safety/bleeding→high, progression→medium, else→low
 */
function getEvidenceSeverity(tags) {
    if (tags.some(t => t.includes('safety'))) return 'high';
    if (tags.some(t => t.includes('bleeding'))) return 'high';
    if (tags.some(t => t.includes('progression'))) return 'medium';
    return 'low';
}

/**
 * Build teaching fields for evidence: what_happened, why_it_matters, what_to_do, severity.
 */
function buildEvidenceTeaching(e) {
    const tags = (e.metric_tags || []).map(t => String(t).toLowerCase());
    const findingTag = tags.find(t => t && t !== 'negative' && t !== 'positive' && t !== 'transition') || tags[0] || '';
    let why_it_matters = 'Relevant to phase assessment.';
    if (tags.some(t => t.includes('safety'))) why_it_matters = 'This increases risk of surgical complications.';
    else if (tags.some(t => t.includes('bleeding'))) why_it_matters = 'Indicates poor bleeding control.';
    else if (tags.some(t => t.includes('progression'))) why_it_matters = 'Suggests inefficient dissection.';
    else if (tags.some(t => t.includes('visibility') || t.includes('exposure'))) why_it_matters = 'Affects critical structure identification.';

    let what_to_do = 'Review technique for this phase.';
    if (tags.some(t => t.includes('safety'))) what_to_do = 'Ensure clear structure exposure before action.';
    else if (tags.some(t => t.includes('bleeding'))) what_to_do = 'Improve coagulation before proceeding.';
    else if (tags.some(t => t.includes('progression'))) what_to_do = 'Adjust dissection strategy to improve exposure.';
    else if (tags.some(t => t.includes('visibility') || t.includes('exposure'))) what_to_do = 'Improve irrigation and camera positioning.';

    const severity = getEvidenceSeverity(tags);

    const rat = (e.rationale || '').trim();
    const generic = !rat || rat.length < 12 || /^evidence frame$/i.test(rat) || /^key moment$/i.test(rat);
    const what_happened = generic
        ? (findingTag ? `${findingTag.replace(/_/g, ' ')} — see frame at timestamp.` : 'See frame at timestamp for context.')
        : rat;

    return {
        what_happened,
        why_it_matters,
        what_to_do,
        severity
    };
}

/**
 * Generate key findings (grounded in phase data)
 */
function generateKeyFindings(phases) {
    const findings = [];
    
    // Finding 1: Visibility issues
    const lowVisPhases = phases.filter(p => p.assessment.visibility <= 2);
    if (lowVisPhases.length > 0) {
        const phase = lowVisPhases[0];
        findings.push(
            `Limited visibility during ${phase.phase_name} ` +
            `(${formatTime(phase.start_time)}–${formatTime(phase.end_time)}) ` +
            `due to smoke/occlusion interference.`
        );
    }
    
    // Finding 2: Safety concerns
    const lowSafetyPhases = phases.filter(p => p.assessment.safety <= 2);
    if (lowSafetyPhases.length > 0) {
        const phase = lowSafetyPhases[0];
        findings.push(
            `Safety concern noted during ${phase.phase_name} ` +
            `(${formatTime(phase.start_time)}–${formatTime(phase.end_time)}) ` +
            `with proximity to critical structures.`
        );
    }
    
    // Finding 3: Efficiency observations
    const slowPhases = phases.filter(p => p.assessment.efficiency <= 2);
    if (slowPhases.length > 0 && findings.length < 3) {
        const phase = slowPhases[0];
        findings.push(
            `Extended duration noted in ${phase.phase_name} phase ` +
            `(${Math.round(phase.end_time - phase.start_time)}s), ` +
            `suggesting need for procedural fluency improvement.`
        );
    }
    
    // Finding 4: Bleeding events
    const bleedingCompPhases = phases.filter(p => p.assessment.bleeding === 'bleeding_complication');
    if (bleedingCompPhases.length > 0 && findings.length < 3) {
        findings.push(
            `Bleeding complication encountered in ${bleedingCompPhases.length} phase(s), ` +
            `requiring improved hemostasis technique and vessel control.`
        );
    } else {
        const controlledPhases = phases.filter(p => p.assessment.bleeding === 'controlled_bleeding');
        if (controlledPhases.length > 0 && findings.length < 3) {
            findings.push(
                `Controlled bleeding noted in ${controlledPhases.length} phase(s), ` +
                `hemostasis was maintained within acceptable limits.`
            );
        }
    }
    
    // Finding 5: Strong performance areas
    const strongPhases = phases.filter(p => 
        p.assessment.visibility >= 4 && 
        p.assessment.safety >= 4 && 
        p.assessment.efficiency >= 4
    );
    if (strongPhases.length > 0 && findings.length < 5) {
        findings.push(
            `Strong performance demonstrated in ${strongPhases.length} phase(s) ` +
            `with consistently high scores across all metrics.`
        );
    }
    
    // Fallback if no specific findings
    if (findings.length === 0) {
        findings.push('Standard performance observed across evaluated phases.');
    }
    
    return findings.slice(0, 5); // Max 5 findings
}

/**
 * Generate phase-specific findings (what went well / what to improve)
 */
function generatePhaseFindings(phase) {
    const findings = {
        went_well: [],
        to_improve: []
    };
    
    // Analyze what went well
    if (phase.assessment.visibility >= 4) {
        findings.went_well.push(
            `Excellent anatomical visibility maintained throughout phase`
        );
    }
    if (phase.assessment.safety >= 4) {
        findings.went_well.push(
            `Safe instrument handling with appropriate distance from critical structures`
        );
    }
    if (phase.assessment.efficiency >= 4) {
        findings.went_well.push(
            `Efficient completion within expected timeframe`
        );
    }
    if (phase.assessment.bleeding === 'no_bleeding') {
        findings.went_well.push(
            `No bleeding events; excellent hemostatic control`
        );
    } else if (phase.assessment.bleeding === 'controlled_bleeding') {
        findings.went_well.push(
            `Bleeding was controlled within acceptable surgical limits`
        );
    }
    
    // Analyze what to improve
    if (phase.assessment.visibility <= 2) {
        findings.to_improve.push(
            `Visibility compromised by smoke/blood - improve irrigation and suction coordination`
        );
    }
    if (phase.assessment.safety <= 2) {
        findings.to_improve.push(
            `Instrument proximity to critical structures requires more cautious dissection approach`
        );
    }
    if (phase.assessment.efficiency <= 2) {
        findings.to_improve.push(
            `Extended phase duration - practice systematic dissection steps to improve fluency`
        );
    }
    if (phase.assessment.bleeding === 'bleeding_complication') {
        findings.to_improve.push(
            `Bleeding complication encountered - improve preventive hemostasis, vessel identification, and rapid control techniques`
        );
    }
    
    // Ensure at least one item in each category
    if (findings.went_well.length === 0) {
        findings.went_well.push('Phase completed as expected');
    }
    if (findings.to_improve.length === 0) {
        findings.to_improve.push('Continue practicing to maintain skill level');
    }
    
    return findings;
}

/**
 * Build segment-specific rationale for a metric by combining evidence_moments
 * @param {Array} evidence_moments - [{ moment: {start_t,end_t,type,reason}, analysis: {...} }]
 * @param {string} metric - 'visibility'|'safety'|'efficiency'
 * @returns {string|null} - Segment-grounded explanation or null
 */
function buildSegmentRationale(evidence_moments, metric) {
    if (!evidence_moments || evidence_moments.length === 0) return null;

    const VISIBILITY_TYPES = ['exposure', 'visibility_peak', 'visibility_dip', 'exploration'];
    const SAFETY_TYPES = ['danger', 'bleeding', 'bleeding_event', 'safety_concern', 'instrument_interaction'];
    const EFFICIENCY_TYPES = ['progression', 'stagnation', 'exploration', 'uncertainty'];

    const typeMap = { visibility: VISIBILITY_TYPES, safety: SAFETY_TYPES, efficiency: EFFICIENCY_TYPES };
    const relevantTypes = typeMap[metric];

    const segments = [];
    for (const { moment, analysis } of evidence_moments) {
        if (!relevantTypes.includes(moment.type)) continue;
        const tsRange = `${formatTime(moment.start_t)}–${formatTime(moment.end_t)}`;
        const reason = (moment.reason || '').slice(0, 80);
        const analysisRationale = analysis?.rationale || analysis?.reasoning;
        const segment = { tsRange, type: moment.type, reason, analysisRationale, analysis };
        segments.push(segment);
    }
    if (segments.length === 0) return null;

    const parts = [];
    for (const s of segments.slice(0, 5)) {
        let desc = `In ${s.tsRange} (${s.type})`;
        if (s.reason) desc += `: ${s.reason}`;
        if (s.analysisRationale && s.analysisRationale !== s.reason) {
            desc += s.reason ? ` — ${s.analysisRationale}` : ` — ${s.analysisRationale}`;
        }
        parts.push(desc);
    }
    return parts.join('. ');
}

/**
 * Generate metric rationale (why these scores) - detailed with segment references
 * Uses evidence_moments when available to ground explanations in explored clips.
 */
function generateMetricRationale(phase) {
    const rationale = {};
    const duration = Math.round(phase.end_time - phase.start_time);
    const evidence_moments = phase.assessment?.evidence_moments || [];

    const segmentVis = buildSegmentRationale(evidence_moments, 'visibility');
    const segmentSafety = buildSegmentRationale(evidence_moments, 'safety');
    const segmentEff = buildSegmentRationale(evidence_moments, 'efficiency');

    const appendSegment = (base, suffix) => {
        if (!suffix) return base;
        return base + (base.endsWith('.') ? ' ' : '. ') + 'Segment analysis: ' + suffix;
    };

    // Visibility rationale - combine with segment analysis when available
    if (phase.assessment.visibility >= 4) {
        rationale.visibility = `High visibility score (${phase.assessment.visibility}/5): ` +
            `Excellent anatomical clarity maintained throughout the phase. ` +
            `Key structures were clearly identifiable with minimal smoke/blood interference.`;
    } else if (phase.assessment.visibility === 3) {
        rationale.visibility = `Moderate visibility score (${phase.assessment.visibility}/5): ` +
            `Acceptable view with intermittent clarity. ` +
            `Some moments of reduced visibility due to surgical smoke or tissue occlusion, ` +
            `but overall adequate for safe dissection.`;
    } else if (phase.assessment.visibility <= 2) {
        rationale.visibility = `Limited visibility score (${phase.assessment.visibility}/5): ` +
            `Significant visual interference detected. ` +
            `Deduction reasons: Average clarity below 0.55 threshold (indicating blood/smoke obstruction), ` +
            `anatomical structures frequently obscured during ${formatTime(phase.start_time)}-${formatTime(phase.end_time)}. ` +
            `Recommendation: Improve irrigation/suction coordination and camera positioning.`;
    }
    rationale.visibility = appendSegment(rationale.visibility, segmentVis);

    // Safety rationale - combine with segment analysis when available
    if (phase.assessment.safety >= 4) {
        rationale.safety = `High safety score (${phase.assessment.safety}/5): ` +
            `Safe dissection technique with appropriate instrument control. ` +
            `No bleeding complications, instruments maintained safe distance from critical structures.`;
    } else if (phase.assessment.safety === 3) {
        rationale.safety = `Acceptable safety score (${phase.assessment.safety}/5): ` +
            `Generally safe technique. ` +
            `Minor concern noted (possible light bleeding or instrument proximity to structures), ` +
            `but within acceptable surgical practice limits.`;
    } else if (phase.assessment.safety <= 2) {
        const bleedingStatus = phase.assessment.bleeding;
        let deductionDetails = 'Deduction reasons: ';
        if (bleedingStatus === 'bleeding_complication') {
            deductionDetails += `Bleeding complication detected (blood pixel count >15000 in >90% frames), indicating significant hemorrhage requiring immediate control. `;
        } else if (bleedingStatus === 'controlled_bleeding') {
            deductionDetails += `Controlled bleeding observed (blood visible in 5-90% of frames). `;
        }
        deductionDetails += `Risk indicators detected in state data: possible instrument proximity to CBD/cystic artery, `;
        deductionDetails += `or gallbladder compactness >80 (tissue damage risk). `;
        deductionDetails += `Recommendation: Review critical view of safety principles and vessel identification.`;

        rationale.safety = `Safety concern (${phase.assessment.safety}/5): ` +
            `Risky moments identified during dissection. ` + deductionDetails;
    }
    rationale.safety = appendSegment(rationale.safety, segmentSafety);

    // Efficiency rationale - combine with segment analysis when available
    const phaseName = phase.phase_id_internal || phase.phase_name.toLowerCase().replace(/ /g, '');
    let targetInfo = '';

    if (phaseName.includes('preparation')) {
        targetInfo = '(Target: <4min green, 4-6min yellow, >6min red)';
        if (phase.assessment.efficiency >= 4) {
            rationale.efficiency = `Efficient completion (${phase.assessment.efficiency}/5): ` +
                `Preparation phase completed in ${duration}s (${(duration/60).toFixed(1)}min). ` +
                `Well within green target range ${targetInfo}, demonstrating good procedural fluency.`;
        } else if (phase.assessment.efficiency === 3) {
            rationale.efficiency = `Acceptable efficiency (${phase.assessment.efficiency}/5): ` +
                `Duration ${duration}s (${(duration/60).toFixed(1)}min) falls in yellow range ${targetInfo}. ` +
                `Slightly longer than optimal but within acceptable limits.`;
        } else {
            rationale.efficiency = `Extended duration (${phase.assessment.efficiency}/5): ` +
                `Preparation took ${duration}s (${(duration/60).toFixed(1)}min), exceeding red threshold ${targetInfo}. ` +
                `Deduction reason: Duration indicates inefficient instrument setup or port positioning. ` +
                `Recommendation: Streamline preparation workflow.`;
        }
    } else if (phaseName.includes('calot')) {
        targetInfo = '(Target: <20min green, 20-28min yellow, >28min red)';
        if (phase.assessment.efficiency >= 4) {
            rationale.efficiency = `Efficient completion (${phase.assessment.efficiency}/5): ` +
                `Calot Triangle Dissection completed in ${duration}s (${(duration/60).toFixed(1)}min). ` +
                `Within green target range ${targetInfo}, showing skilled dissection technique.`;
        } else if (phase.assessment.efficiency === 3) {
            rationale.efficiency = `Acceptable efficiency (${phase.assessment.efficiency}/5): ` +
                `Duration ${duration}s (${(duration/60).toFixed(1)}min) in yellow range ${targetInfo}. ` +
                `Adequate but room for improvement in dissection fluency.`;
        } else {
            rationale.efficiency = `Extended duration (${phase.assessment.efficiency}/5): ` +
                `Calot dissection took ${duration}s (${(duration/60).toFixed(1)}min), exceeding red threshold ${targetInfo}. ` +
                `Deduction reason: Prolonged dissection suggests difficulty with tissue plane identification or repeated attempts. ` +
                `Recommendation: Practice systematic Calot triangle exposure steps.`;
        }
    } else {
        if (phase.assessment.efficiency >= 4) {
            rationale.efficiency = `Efficient completion (${phase.assessment.efficiency}/5): ` +
                `Phase completed in ${duration}s, demonstrating good procedural fluency and minimal idle time.`;
        } else if (phase.assessment.efficiency === 3) {
            rationale.efficiency = `Moderate efficiency (${phase.assessment.efficiency}/5): ` +
                `Duration ${duration}s is acceptable but indicates room for workflow improvement.`;
        } else {
            rationale.efficiency = `Extended duration (${phase.assessment.efficiency}/5): ` +
                `Phase took ${duration}s, significantly longer than expected. ` +
                `Deduction reason: Extended time suggests procedural hesitation or lack of fluency. ` +
                `Recommendation: Practice phase-specific steps to improve efficiency.`;
        }
    }
    rationale.efficiency = appendSegment(rationale.efficiency, segmentEff);

    return rationale;
}

/**
 * Find first matching critical issue by phase name and type. Returns issue.id or null.
 */
function findLinkedIssueId(issues, phaseName, issueType) {
    if (!issues || !issues.length) return null;
    const match = issues.find(i => i.phase === phaseName && i.type === issueType)
        || issues.find(i => i.phase === phaseName)
        || issues.find(i => i.type === issueType);
    return match ? match.id : null;
}

/**
 * Generate grounded training recommendations (max 5, with phase ref + linked_issue_id).
 * Format: { title, description, priority, linked_issue_id, phase_ref, timestamp_ref }.
 */
function generateGroundedRecommendations(phases, summary, trainingSummary) {
    const recommendations = [];
    const issues = trainingSummary?.critical_issues || [];

    // Safety (high priority)
    const lowSafetyPhases = phases.filter(p => p.assessment.safety <= 2);
    if (lowSafetyPhases.length > 0) {
        const phase = lowSafetyPhases[0];
        recommendations.push({
            title: 'Improve instrument safety',
            description: `Safety concern in ${phase.phase_name} (${formatTime(phase.start_time)}–${formatTime(phase.end_time)}): instrument proximity to critical structures. Action: Review CBD and cystic artery identification; maintain safe dissection zones before energy use.`,
            priority: 'high',
            linked_issue_id: findLinkedIssueId(issues, phase.phase_name, 'safety'),
            category: 'Safety & Technique',
            text: `Review critical structure identification (CBD, cystic artery) and maintain safe dissection zones. Safety concern identified in ${phase.phase_name} (${formatTime(phase.start_time)}-${formatTime(phase.end_time)}).`,
            phase_ref: phase.phase_name,
            timestamp_ref: `${formatTime(phase.start_time)}-${formatTime(phase.end_time)}`
        });
    }

    // Bleeding complication (high)
    const bleedingCompPhases = phases.filter(p => p.assessment.bleeding === 'bleeding_complication');
    if (bleedingCompPhases.length > 0 && recommendations.length < 5) {
        const phase = bleedingCompPhases[0];
        recommendations.push({
            title: 'Strengthen hemostasis technique',
            description: `Bleeding complication in ${phase.phase_name} (${formatTime(phase.start_time)}–${formatTime(phase.end_time)}). Action: Improve preventive hemostasis, early vessel identification, and rapid bleeding control before proceeding.`,
            priority: 'high',
            linked_issue_id: findLinkedIssueId(issues, phase.phase_name, 'bleeding'),
            category: 'Hemostasis',
            text: `Improve preventive hemostasis technique, early vessel identification, and rapid bleeding control. Bleeding complication in ${phase.phase_name} (${formatTime(phase.start_time)}-${formatTime(phase.end_time)}).`,
            phase_ref: phase.phase_name,
            timestamp_ref: `${formatTime(phase.start_time)}-${formatTime(phase.end_time)}`
        });
    }

    // Visibility (high if low)
    const lowVisPhases = phases.filter(p => p.assessment.visibility < 3.5);
    if (lowVisPhases.length > 0 && recommendations.length < 5) {
        const phase = lowVisPhases[0];
        recommendations.push({
            title: 'Improve surgical field clarity',
            description: `Visibility issues in ${phase.phase_name} (${formatTime(phase.start_time)}–${formatTime(phase.end_time)}). Action: Improve irrigation/suction coordination and camera positioning to maintain clear exposure.`,
            priority: lowVisPhases[0].assessment.visibility <= 2 ? 'high' : 'medium',
            linked_issue_id: findLinkedIssueId(issues, phase.phase_name, 'visibility'),
            category: 'Visibility',
            text: `Improve surgical field clarity through better irrigation/suction coordination. Visibility issues noted during ${phase.phase_name} (${formatTime(phase.start_time)}-${formatTime(phase.end_time)}).`,
            phase_ref: phase.phase_name,
            timestamp_ref: `${formatTime(phase.start_time)}-${formatTime(phase.end_time)}`
        });
    }

    // Efficiency (medium)
    const slowPhases = phases.filter(p => p.assessment.efficiency < 3.0);
    if (slowPhases.length > 0 && recommendations.length < 5) {
        const phase = slowPhases[0];
        const duration = Math.round(phase.end_time - phase.start_time);
        recommendations.push({
            title: 'Improve procedural efficiency',
            description: `Extended duration (${duration}s) in ${phase.phase_name} (${formatTime(phase.start_time)}–${formatTime(phase.end_time)}). Action: Practice systematic dissection sequence; reduce non-productive actions and repeated attempts.`,
            priority: 'medium',
            linked_issue_id: findLinkedIssueId(issues, phase.phase_name, 'efficiency'),
            category: 'Efficiency',
            text: `Practice systematic dissection sequence to reduce procedural time. Extended duration (${duration}s) noted in ${phase.phase_name} (${formatTime(phase.start_time)}-${formatTime(phase.end_time)}).`,
            phase_ref: phase.phase_name,
            timestamp_ref: `${formatTime(phase.start_time)}-${formatTime(phase.end_time)}`
        });
    }

    // Technique (Calot-specific, medium) - link to visibility issue if exists
    const calotPhases = phases.filter(p => p.phase_name && p.phase_name.includes('Calot'));
    if (calotPhases.length > 0 && calotPhases[0].assessment.visibility < 3 && recommendations.length < 5) {
        const phase = calotPhases[0];
        recommendations.push({
            title: 'Calot dissection technique',
            description: `Limited visibility during Calot dissection in ${phase.phase_name} (${formatTime(phase.start_time)}–${formatTime(phase.end_time)}). Action: Practice blunt dissection to expose cystic duct and artery before clipping.`,
            priority: 'medium',
            linked_issue_id: findLinkedIssueId(issues, phase.phase_name, 'visibility'),
            category: 'Technique',
            text: `For Calot triangle dissection, practice blunt dissection technique to expose cystic duct and artery. Observed in ${phase.phase_name} (${formatTime(phase.start_time)}-${formatTime(phase.end_time)}).`,
            phase_ref: phase.phase_name,
            timestamp_ref: `${formatTime(phase.start_time)}-${formatTime(phase.end_time)}`
        });
    }

    // Positive reinforcement (low priority, only if strong)
    const strongPhases = phases.filter(p =>
        p.assessment.visibility >= 4 && p.assessment.safety >= 4 && p.assessment.efficiency >= 4
    );
    if (strongPhases.length === phases.length && recommendations.length < 3) {
        recommendations.push({
            title: 'Maintain proficiency',
            description: `Excellent performance across all phases. Continue practicing to maintain proficiency. Reference: ${strongPhases[0].phase_name}.`,
            priority: 'medium',
            linked_issue_id: null,
            category: 'Overall',
            text: `Excellent performance across all phases. Continue practicing to maintain proficiency.`,
            phase_ref: strongPhases[0].phase_name,
            timestamp_ref: ''
        });
    }

    // Fallback if insufficient evidence
    if (recommendations.length === 0) {
        recommendations.push({
            title: 'Continue standard training',
            description: 'No specific recommendations due to limited evidence. Continue standard training protocol.',
            priority: 'medium',
            linked_issue_id: null,
            category: 'Overall',
            text: 'No specific recommendations due to limited evidence. Continue standard training protocol.',
            phase_ref: '',
            timestamp_ref: ''
        });
    }

    return recommendations.slice(0, 5); // Max 5 recommendations
}

/**
 * Display standardized Scala AI Training Report in Reports View
 * Saves to history and displays list
 */
function displayReportInView(report) {
    // 保存到历史记录
    saveReportToHistory(report);
    
    // 切换到Reports View并显示列表
    showView('reports');
    displayReportsList();
}

// Legacy function for backwards compatibility (can be removed)
function displayReportInView_OLD(report) {
    const reportsGrid = document.getElementById('reportsGrid');
    
    reportsGrid.innerHTML = `
        <div class="scala-report">
            <!-- Back Button -->
            <button class="btn btn-link back-btn no-print" onclick="showView('analysis')">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="15 18 9 12 15 6"></polyline>
                </svg>
                Back to Analysis
            </button>
            
            <!-- SECTION 1: Cover / Header -->
            <div class="report-cover">
                <div class="report-logo">
                    <div class="logo-circle">S</div>
                    <div class="logo-text">SCALA AI</div>
                </div>
                <h1 class="report-title">${report.report_type}</h1>
                <div class="report-header-info">
                    <div class="info-row">
                        <span class="info-label">Case:</span>
                        <span class="info-value">${report.case_name}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Case ID:</span>
                        <span class="info-value">${report.case_id}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Date Generated:</span>
                        <span class="info-value">${report.generated_at_display}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Video Duration:</span>
                        <span class="info-value">${report.video_duration_display}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Evaluator:</span>
                        <span class="info-value">${report.evaluator}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">Institution:</span>
                        <span class="info-value">${report.institution}</span>
                    </div>
                </div>
                <div class="model-versions">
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
                </div>
            </div>
            
            <!-- Export Actions (no-print) -->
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

            <div class="report-content">
                <!-- Overall Summary -->
                <div class="report-section">
                    <h3>Overall Assessment</h3>
                    <div class="summary-grid">
                        <div class="summary-card">
                            <span class="summary-label">Grade</span>
                            <span class="summary-value grade-${report.overall_summary.overall_grade}">${report.overall_summary.overall_grade}</span>
                        </div>
                        <div class="summary-card">
                            <span class="summary-label">Visibility</span>
                            <span class="summary-value">${report.overall_summary.avg_visibility}/5</span>
                        </div>
                        <div class="summary-card">
                            <span class="summary-label">Safety</span>
                            <span class="summary-value">${report.overall_summary.avg_safety}/5</span>
                        </div>
                        <div class="summary-card">
                            <span class="summary-label">Efficiency</span>
                            <span class="summary-value">${report.overall_summary.avg_efficiency}/5</span>
                        </div>
                        <div class="summary-card">
                            <span class="summary-label">Phases Scored</span>
                            <span class="summary-value">${report.overall_summary.total_phases}</span>
                        </div>
                        <div class="summary-card">
                            <span class="summary-label">Bleeding Status</span>
                            <span class="summary-value" style="font-size: 0.9rem; line-height: 1.6;">
                                ${report.overall_summary.bleeding_no ? `<span style="color: #059669;">No: ${report.overall_summary.bleeding_no}</span>` : ''}
                                ${report.overall_summary.bleeding_controlled ? `<br><span style="color: #2563EB;">Controlled: ${report.overall_summary.bleeding_controlled}</span>` : ''}
                                ${report.overall_summary.bleeding_complication ? `<br><span style="color: #D97706;">Complication: ${report.overall_summary.bleeding_complication}</span>` : ''}
                            </span>
                        </div>
                    </div>
                </div>
                
                <!-- Phase Details -->
                <div class="report-section">
                    <h3>Phase-by-Phase Assessment</h3>
                    <div class="phase-list">
                        ${report.phases.map((phase, idx) => `
                            <div class="phase-report-item">
                                <div class="phase-report-header">
                                    <div class="phase-number">${idx + 1}</div>
                                    <div class="phase-info">
                                        <strong>${phase.phase_name}</strong>
                                        <span class="time-range">${phase.time_range} (${Math.round(phase.duration)}s)</span>
                                    </div>
                                    ${phase.is_manual_override ? '<span class="manual-badge-small">Manual</span>' : '<span class="ai-badge-small">AI</span>'}
                                </div>
                                <div class="phase-scores-grid">
                                    <div class="score-box">
                                        <span class="score-label">Visibility</span>
                                        <span class="score-value">${phase.assessment.visibility}/5</span>
                                    </div>
                                    <div class="score-box">
                                        <span class="score-label">Safety</span>
                                        <span class="score-value">${phase.assessment.safety}/5</span>
                                    </div>
                                    <div class="score-box">
                                        <span class="score-label">Efficiency</span>
                                        <span class="score-value">${phase.assessment.efficiency}/5</span>
                                    </div>
                                    <div class="score-box">
                                        <span class="score-label">Bleeding</span>
                                        <span class="score-value ${phase.assessment.bleeding === 'yes' ? 'text-warning' : 'text-success'}">${phase.assessment.bleeding === 'yes' ? '⚠️ Yes' : '✓ No'}</span>
                                    </div>
                                </div>
                                <div class="phase-notes-section">
                                    <strong>Notes:</strong>
                                    <p>${phase.assessment.notes}</p>
                                </div>
                                ${phase.evidence && phase.evidence.length > 0 ? `
                                    <div class="evidence-summary">
                                        <strong>Evidence:</strong> ${phase.evidence.length} frame(s) at 
                                        ${phase.evidence.map(e => formatTime(e.ts)).join(', ')}
                                    </div>
                                ` : ''}
                            </div>
                        `).join('')}
                    </div>
                </div>
                
                <!-- Recommendations -->
                <div class="report-section">
                    <h3>Training Recommendations</h3>
                    <div class="recommendations-list">
                        ${report.recommendations.map(rec => `
                            <div class="recommendation-item priority-${rec.priority}">
                                <span class="rec-category">${rec.category}</span>
                                <p>${rec.text}</p>
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>
        </div>
    `;
}

/**
 * Export report as JSON
 */
function exportReportJSON() {
    if (!window.currentReport) return;
    
    const dataStr = JSON.stringify(window.currentReport, null, 2);
    const blob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `surgical-assessment-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    
    showNotification('Report exported as JSON', 'success');
}

/**
 * Export report as PDF - Direct file download
 */
async function exportReportPDF() {
    if (!window.currentReport) return;
    
    // 检查html2pdf库是否加载
    if (typeof html2pdf === 'undefined') {
        alert('PDF library not loaded. Using browser print instead...');
        window.print();
        return;
    }
    
    showNotification('Generating PDF file...', 'info');
    
    // 生成文件名
    const timestamp = new Date().toISOString().slice(0, 10);
    const caseName = window.currentReport.case_name.replace(/[^a-zA-Z0-9]/g, '_');
    const filename = `SCALA_Report_${caseName}_${timestamp}.pdf`;
    
    try {
        // 从reportDisplayArea获取内容
        const displayArea = document.getElementById('reportDisplayArea');
        if (!displayArea) {
            throw new Error('Report display area not found');
        }
        
        // 获取scala-report元素（已经在displayArea中）
        const scalaReport = displayArea.querySelector('.scala-report');
        if (!scalaReport) {
            throw new Error('scala-report element not found in display area');
        }
        
        // 克隆report元素
        const clonedReport = scalaReport.cloneNode(true);
        
        // 移除no-print元素
        const noPrintElements = clonedReport.querySelectorAll('.no-print');
        noPrintElements.forEach(el => el.remove());
        
        // 简化的PDF配置选项
        const opt = {
            margin: [10, 10, 10, 10],
            filename: filename,
            image: { 
                type: 'jpeg', 
                quality: 0.95
            },
            html2canvas: { 
                scale: 2,
                useCORS: true,
                logging: false
            },
            jsPDF: { 
                unit: 'mm', 
                format: 'a4', 
                orientation: 'portrait'
            },
            pagebreak: { 
                mode: ['avoid-all', 'css', 'legacy']
            }
        };
        
        // 生成PDF并下载
        await html2pdf().set(opt).from(clonedReport).save();
        
        showNotification('PDF downloaded successfully!', 'success');
        
    } catch (error) {
        console.error('[PDF Export] Error:', error);
        showNotification('PDF export failed. Using browser print instead...', 'warning');
        
        // 降级到浏览器打印
        setTimeout(() => {
            window.print();
        }, 1000);
    }
}
