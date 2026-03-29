// DeepSurg-AI Web Interface - Main JavaScript

// Global state
let currentJobId = null;
let currentJobType = null;
let segProgressInterval = null; // Segmentation progress monitoring interval
let messageIdCounter = 0; // 消息ID计数器，避免冲突

// Video playback state (for dynamic time-based LLM queries)
let currentVideoTime = 0; // Current video playback time in seconds
let videoHasStarted = false; // Whether video has been played at least once
let isVideoEnded = false; // Whether video has ended

// Mask overlay state (for dynamic highlighting)
let maskData = null; //（已废弃）原本用于前端动态叠加mask的数据
let currentHighlightMode = 'none'; // 现在只使用 'none' 和 'all'
let highlightedStructures = new Set(); // Set of structure names to highlight (e.g., 'IMA', 'IMV', 'Ureter', 'HypogastricNerves')
let videoCanvas = null; // Canvas element for video overlay
let videoCanvasCtx = null; // Canvas context
let videoElement = null; // Current active video element
let videoElements = null; // All video elements: { 'none': element, 'all': element }
let animationFrameId = null; // Animation frame ID for canvas rendering

// Voice conversation state
let isVoiceModeActive = false;
let recognition = null;
let silenceTimer = null;
let isProcessing = false; // Whether LLM response is being processed
let speechSynthesis = window.speechSynthesis;
let networkRetryCount = 0; // Network error retry counter

// Phase detection state
let stateData = null;  // Video state data with phase info
let currentPhaseInfo = null;  // Current displayed phase
const SILENCE_TIMEOUT = 1200; // 1.2 seconds of silence before considering user finished (optimized: reduced latency)
const MIN_SPEECH_LENGTH = 100; // Minimum speech length (milliseconds)
const RESTART_DELAY = 50; // Recognition restart delay (optimized: reduced to 50ms)
const TTS_RESTART_DELAY = 200; // TTS restart delay after playback (optimized: reduced to 200ms)
const MAX_NETWORK_RETRIES = 3; // Maximum number of network error retries

// 页面加载时初始化
document.addEventListener('DOMContentLoaded', function () {
    // Initialize particle background
    initParticleBackground();
    
    refreshJobs();
    // 定期刷新任务状态（每2秒刷新一次，以便及时更新进度条）
    setInterval(refreshJobs, 2000);

    // 设置文件选择器显示
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');

    if (fileInput && fileName) {
        fileInput.addEventListener('change', function (e) {
            const file = e.target.files[0];
            if (file) {
                fileName.textContent = file.name;
                fileName.style.color = '#333';
            } else {
                fileName.textContent = 'No file selected';
                fileName.style.color = '#888';
            }
        });
    }
});

// ==================== Particle Background Effect ====================

function initParticleBackground() {
    const canvas = document.getElementById('particleCanvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    let particles = [];
    let animationFrameId;

    // Set canvas size
    function resizeCanvas() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    // Particle class with pulse effect
    class Particle {
        constructor() {
            this.x = Math.random() * canvas.width;
            this.y = Math.random() * canvas.height;
            this.vx = (Math.random() - 0.5) * 0.3;
            this.vy = (Math.random() - 0.5) * 0.3;
            this.radius = Math.random() * 2.5 + 0.5;
            this.opacity = Math.random() * 0.6 + 0.2;
            this.pulseSpeed = Math.random() * 0.02 + 0.01;
            this.pulsePhase = Math.random() * Math.PI * 2;
        }

        update() {
            this.x += this.vx;
            this.y += this.vy;

            // Wrap around edges
            if (this.x < 0) this.x = canvas.width;
            if (this.x > canvas.width) this.x = 0;
            if (this.y < 0) this.y = canvas.height;
            if (this.y > canvas.height) this.y = 0;

            // Update pulse
            this.pulsePhase += this.pulseSpeed;
        }

        draw() {
            const pulse = Math.sin(this.pulsePhase) * 0.3 + 0.7;
            
            // Outer glow
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.radius * 2, 0, Math.PI * 2);
            const gradient = ctx.createRadialGradient(this.x, this.y, 0, this.x, this.y, this.radius * 2);
            gradient.addColorStop(0, `rgba(33, 150, 243, ${this.opacity * pulse * 0.3})`);
            gradient.addColorStop(1, 'rgba(33, 150, 243, 0)');
            ctx.fillStyle = gradient;
            ctx.fill();

            // Core particle
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.radius * pulse, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(33, 150, 243, ${this.opacity * pulse})`;
            ctx.fill();
        }
    }

    // Create particles (optimized count for performance)
    const particleCount = 80;
    for (let i = 0; i < particleCount; i++) {
        particles.push(new Particle());
    }

    // Animation loop
    function animate() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Update and draw particles
        particles.forEach(particle => {
            particle.update();
            particle.draw();
        });

        // Draw connections between nearby particles (neural network style)
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const distance = Math.sqrt(dx * dx + dy * dy);

                if (distance < 120) {
                    const opacity = 0.2 * (1 - distance / 120);
                    ctx.beginPath();
                    
                    // Create gradient line for more depth
                    const gradient = ctx.createLinearGradient(
                        particles[i].x, particles[i].y,
                        particles[j].x, particles[j].y
                    );
                    gradient.addColorStop(0, `rgba(33, 150, 243, ${opacity})`);
                    gradient.addColorStop(0.5, `rgba(100, 181, 246, ${opacity * 1.2})`);
                    gradient.addColorStop(1, `rgba(33, 150, 243, ${opacity})`);
                    
                    ctx.strokeStyle = gradient;
                    ctx.lineWidth = 1;
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.stroke();
                }
            }
        }

        animationFrameId = requestAnimationFrame(animate);
    }

    animate();

    // Cleanup on page unload
    window.addEventListener('beforeunload', () => {
        cancelAnimationFrame(animationFrameId);
    });
}

// ==================== 文件上传 ====================

async function uploadFile() {
    const fileInput = document.getElementById('fileInput');
    const file = fileInput.files[0];

    if (!file) {
        alert('Please select a file first');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        showMessage('Uploading...', 'info');

        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            showMessage(`Upload successful! Job ID: ${data.job_id}`, 'success');
            fileInput.value = '';
            // 重置文件显示
            const fileName = document.getElementById('fileName');
            if (fileName) {
                fileName.textContent = 'No file selected';
                fileName.style.color = '#888';
            }
            refreshJobs();
        } else {
            showMessage('Upload failed: ' + (data.message || 'Unknown error'), 'error');
        }
    } catch (error) {
        showMessage('Upload failed: ' + error.message, 'error');
    }
}

// ==================== 任务管理 ====================

async function refreshJobs() {
    try {
        const response = await fetch('/jobs');
        const data = await response.json();

        displayJobs(data.jobs);
    } catch (error) {
        console.error('Failed to refresh jobs:', error);
    }
}

function displayJobs(jobs) {
    const jobsList = document.getElementById('jobsList');

    if (!jobs || jobs.length === 0) {
        jobsList.innerHTML = '<p class="empty-state">No jobs yet</p>';
        return;
    }

    jobsList.innerHTML = jobs.map(job => {
        const statusClass = getStatusClass(job.status);
        const statusText = getStatusText(job.status);

        // 调试：打印进度值
        if (job.status === 'segmentation_running') {
            console.log(`Job ${job.job_id} segmentation progress:`, job.segmentation_progress);
        }

        return `
            <div class="job-item ${job.job_id === currentJobId ? 'selected' : ''}" 
                 onclick="selectJob('${job.job_id}', '${job.type}')">
                <div class="job-header">
                    <span class="job-filename">${job.filename}</span>
                    <span class="job-type">${job.type === 'video' ? '🎬' : '🖼️'}</span>
                </div>
                <div class="job-status ${statusClass}">
                    ${statusText}
                </div>
                <div class="job-progress">
                    ${job.segmentation_complete ? '✅ Segmentation Complete' : '⏳ Segmenting...'}
                </div>
                ${job.status === 'segmentation_running' && (job.segmentation_progress !== undefined && job.segmentation_progress > 0) ? `
                    <div class="progress-container">
                        <div class="progress-label">Segmentation Progress: ${job.segmentation_progress}%</div>
                        <div class="progress-bar">
                            <div class="progress-fill" style="width: ${job.segmentation_progress}%"></div>
                        </div>
                    </div>
                ` : ''}
                ${job.error_message ? `<div class="job-error">❌ ${job.error_message}</div>` : ''}
            </div>
        `;
    }).join('');
}

function getStatusClass(status) {
    const statusMap = {
        'queued': 'status-queued',
        'segmentation_running': 'status-running',
        'segmentation_done': 'status-done',
        'error': 'status-error'
    };
    return statusMap[status] || 'status-unknown';
}

function getStatusText(status) {
    const textMap = {
        'queued': 'Queued',
        'segmentation_running': 'Segmenting...',
        'segmentation_done': 'Segmentation Complete',
        'error': 'Error'
    };
    return textMap[status] || status;
}

async function selectJob(jobId, jobType) {
    // 清理之前的进度监控
    if (segProgressInterval) {
        clearInterval(segProgressInterval);
        segProgressInterval = null;
    }

    currentJobId = jobId;
    currentJobType = jobType;

    // 重置视频状态
    currentVideoTime = 0;
    videoHasStarted = false;
    isVideoEnded = false;

    // 高亮选中的任务
    document.querySelectorAll('.job-item').forEach(item => {
        item.classList.remove('selected');
    });
    event.currentTarget.classList.add('selected');

    // 获取任务详情
    const response = await fetch(`/jobs/${jobId}`);
    const job = await response.json();

    // 根据类型显示不同面板
    if (jobType === 'video') {
        showVideoPanel(job);
        // 如果正在分割，启动进度监控
        if (job.status === 'segmentation_running') {
            segProgressInterval = setInterval(async () => {
                try {
                    const response = await fetch(`/jobs/${jobId}`);
                    const updatedJob = await response.json();
                    const segProgressBar = document.getElementById('segmentationProgressBar');
                    const segProgressValue = document.getElementById('segmentationProgressValue');
                    if (segProgressBar && segProgressValue && updatedJob.segmentation_progress !== undefined) {
                        segProgressBar.style.width = updatedJob.segmentation_progress + '%';
                        segProgressValue.textContent = updatedJob.segmentation_progress;
                    }
                    if (updatedJob.status === 'segmentation_done' || updatedJob.status === 'error') {
                        clearInterval(segProgressInterval);
                        segProgressInterval = null;
                        showVideoPanel(updatedJob);
                    }
                } catch (e) {
                    console.error('Failed to get progress:', e);
                }
            }, 1000); // 每秒更新一次
        }
    } else {
        showImagePanel(job);
    }

    // 清空聊天
    clearChat();
}

async function showVideoPanel(job) {
    document.getElementById('videoPanel').style.display = 'block';
    document.getElementById('imagePanel').style.display = 'none';

    const frameContainer = document.getElementById('frameContainer');
    const segProgressContainer = document.getElementById('segmentationProgressContainer');
    const segProgressBar = document.getElementById('segmentationProgressBar');
    const segProgressValue = document.getElementById('segmentationProgressValue');

    if (job.segmentation_complete && job.segmented_video) {
        // 重置highlight状态
        currentHighlightMode = 'none';
        
        // 生成两个视频路径：无mask + 全部mask
        // 确保路径格式正确：如果 segmented_video 以 _demo.mp4 结尾，替换为 _demo_original.mp4
        let originalVideoPath, allMasksVideoPath;
        if (job.segmented_video.endsWith('_demo.mp4')) {
            const basePath = job.segmented_video.replace('_demo.mp4', '');
            originalVideoPath = basePath + '_demo_original.mp4';  // 无mask
            allMasksVideoPath = job.segmented_video;  // 全部mask
        } else {
            // 如果格式不对，尝试直接构建
            const basePath = job.segmented_video.replace(/\.mp4$/, '');
            originalVideoPath = basePath + '_original.mp4';
            allMasksVideoPath = job.segmented_video;
        }
        
        // 创建包含两个预加载视频的容器（只显示一个，另一个隐藏）
        // 所有video都使用absolute定位，重叠在同一位置，确保切换时位置完全一致
        segProgressContainer.style.display = 'none';
        frameContainer.innerHTML = `
            <div id="videoContainer" style="position: relative; display: inline-block; width: 100%; max-width: 800px;">
                <video id="resultVideoOriginal" controls class="result-video" style="width: 100%; display: block; position: absolute; top: 0; left: 0; z-index: 1;" preload="auto">
                    <source src="${originalVideoPath}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
                <video id="resultVideoAllMasks" controls class="result-video" style="width: 100%; display: none; position: absolute; top: 0; left: 0; z-index: 2;" preload="auto">
                    <source src="${allMasksVideoPath}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
            </div>
        `;
        
        // 获取容器元素
        const videoContainer = document.getElementById('videoContainer');
        
        // 获取所有video元素
        const videoOriginal = document.getElementById('resultVideoOriginal');
        const videoAllMasks = document.getElementById('resultVideoAllMasks');
        
        // 默认显示无mask的视频
        videoElement = videoOriginal;
        
        // 存储所有video元素的引用（使用全局变量）——只保留无mask和全部mask两种模式
        videoElements = {
            'none': videoOriginal,
            'all': videoAllMasks
        };
        
        // 设置视频元素
        if (videoElement && videoContainer) {
            // 设置容器高度（基于第一个video的尺寸）
            function setContainerHeight() {
                if (videoOriginal && videoOriginal.videoHeight > 0 && videoOriginal.videoWidth > 0) {
                    const aspectRatio = videoOriginal.videoHeight / videoOriginal.videoWidth;
                    const containerWidth = videoContainer.offsetWidth || videoOriginal.offsetWidth || 800;
                    videoContainer.style.height = (containerWidth * aspectRatio) + 'px';
                }
            }
            
            // 当第一个video加载完成时，设置容器高度
            videoOriginal.addEventListener('loadedmetadata', setContainerHeight);
            videoOriginal.addEventListener('loadeddata', setContainerHeight);
            
            // 如果video已经加载，立即设置高度
            if (videoOriginal.readyState >= 2) {
                setContainerHeight();
            }
            
            // 预加载全部mask视频（后台加载，不阻塞）
            const preloadVideos = [videoAllMasks];
            preloadVideos.forEach(video => {
                if (video) {
                    video.load(); // 触发预加载
                }
            });
            
            // 同步所有视频的播放时间和状态（使用主视频作为源）
            function syncAllVideos() {
                const mainTime = videoElement.currentTime;
                const wasPlaying = !videoElement.paused;
                
                // 同步其他视频的时间
                Object.values(videoElements).forEach(v => {
                    if (v && v !== videoElement) {
                        if (Math.abs(v.currentTime - mainTime) > 0.1) {
                            v.currentTime = mainTime;
                        }
                    }
                });
            }
            
            // 添加视频事件监听器以跟踪播放状态
            function setupVideoListeners(video) {
                if (!video) return;
                
                video.addEventListener('timeupdate', function() {
                    if (video === videoElement) {
                        currentVideoTime = video.currentTime;
                        // 同步其他视频的时间（但不要太频繁，避免性能问题）
                        if (Math.random() < 0.1) { // 10%的概率同步
                            syncAllVideos();
                        }
                        // Update phase display based on current time
                        updatePhaseDisplay(video.currentTime);
                    }
                });
                
                video.addEventListener('play', function() {
                    if (video === videoElement) {
                        videoHasStarted = true;
                        isVideoEnded = false;
                    }
                });
                
                video.addEventListener('pause', function() {
                    if (video === videoElement) {
                        syncAllVideos();
                    }
                });
                
                video.addEventListener('seeked', function() {
                    if (video === videoElement) {
                        syncAllVideos();
                    }
                });
                
                video.addEventListener('ended', function() {
                    if (video === videoElement) {
                        isVideoEnded = true;
                    }
                });
            }
            
            // 为所有视频设置监听器
            Object.values(videoElements).forEach(setupVideoListeners);
            
            // Load phase data for the video (use filename, not job_id)
            // Extract video name from segmented_video path
            // e.g., "/videos/segmentation/demo_outputs/video01_0-1min_demo.mp4" -> "video01_0-1min"
            if (job.segmented_video) {
                const pathParts = job.segmented_video.split('/');
                const fileName = pathParts[pathParts.length - 1]; // e.g., "video01_0-1min_demo.mp4"
                const videoName = fileName.replace(/_demo\.mp4$/, '').replace(/\.mp4$/, ''); // e.g., "video01_0-1min"
                loadPhaseData(videoName);
            }
        }
    } else if (job.segmentation_complete && job.first_frame_path) {
        // 显示第一帧
        segProgressContainer.style.display = 'none';
        frameContainer.innerHTML = `
            <img src="${job.first_frame_path}" alt="Segmentation Result" class="result-image" style="width: 100%; max-width: 800px;" />
        `;
    } else if (job.segmentation_complete) {
        // 分割完成但没有视频路径，尝试获取第一帧
        segProgressContainer.style.display = 'none';
        frameContainer.innerHTML = '<p class="hint">Loading result...</p>';

        try {
            const response = await fetch(`/first-frame/${job.job_id}`);
            const data = await response.json();

            if (data.frame_path) {
                frameContainer.innerHTML = `
                    <img src="${data.frame_path}" alt="Segmentation Result" class="result-image" style="width: 100%; max-width: 800px;" />
                `;
            } else {
                frameContainer.innerHTML = '<p class="hint">Segmentation complete. You can now ask questions.</p>';
            }
        } catch (error) {
            console.error('Failed to get first frame:', error);
            frameContainer.innerHTML = '<p class="hint">Segmentation complete. You can now ask questions.</p>';
        }
    } else {
        // 分割中，显示进度条和logo
        // 不再显示数值进度条，仅显示 DeepSurg 处理中的悬浮界面
        segProgressContainer.style.display = 'none';
        frameContainer.innerHTML = `
            <div id="deepsurgLogo" class="deepsurg-logo">
                <div class="logo-3d">
                    <span class="logo-text">DeepSurg</span>
                    <span class="logo-subtitle">AI Surgical Assistant</span>
                </div>
                <p class="logo-hint">Processing your video...</p>
            </div>
        `;
        // 进度条仍保留在 Job 列表中，这里不再单独展示百分比
    }
}

function showImagePanel(job) {
    document.getElementById('videoPanel').style.display = 'none';
    document.getElementById('imagePanel').style.display = 'block';

    const imageContainer = document.getElementById('imageContainer');

    if (job.segmentation_complete && job.overlay_image) {
        imageContainer.innerHTML = `
            <img src="${job.overlay_image}" alt="Segmentation Result" class="result-image" />
        `;
    } else if (job.segmentation_complete) {
        imageContainer.innerHTML = `
            <div id="deepsurgLogo" class="deepsurg-logo">
                <div class="logo-3d">
                    <span class="logo-text">DeepSurg</span>
                    <span class="logo-subtitle">AI Surgical Assistant</span>
                </div>
                <p class="logo-hint">Loading segmentation result...</p>
            </div>
        `;
    } else {
        imageContainer.innerHTML = `
            <div id="deepsurgLogo" class="deepsurg-logo">
                <div class="logo-3d">
                    <span class="logo-text">DeepSurg</span>
                    <span class="logo-subtitle">AI Surgical Assistant</span>
                </div>
                <p class="logo-hint">Processing your image...</p>
            </div>
        `;
    }
}



// ==================== LLM 问答 ====================

function clearChat() {
    const chatContainer = document.getElementById('chatContainer');
    chatContainer.innerHTML = '<p class="empty-state">Ready, start asking questions</p>';
}

function setQuestion(question) {
    document.getElementById('questionInput').value = question;
}

function handleQuestionKeyPress(event) {
    if (event.key === 'Enter') {
        askQuestion();
    }
}

async function askQuestion() {
    const questionInput = document.getElementById('questionInput');
    const question = questionInput.value.trim();

    if (!question) {
        return;
    }

    if (!currentJobId) {
        alert('Please select a job first');
        return;
    }

    // 检测是否是highlight指令
    const highlightCheck = detectHighlightCommand(question);
    if (highlightCheck.isHighlightCommand) {
        // 显示用户问题
        addChatMessage(question, 'user');
        questionInput.value = '';
        
        // 直接应用highlight，不发送给LLM
        if (highlightCheck.action === 'clear') {
            currentHighlightMode = 'none';
            highlightedStructures.clear();
            updateCanvasOverlay();
        } else {
            // highlight指令已经通过detectHighlightCommand处理了视频切换
            // 这里不需要额外操作
        }
        
        // 显示确认消息
        addChatMessage(highlightCheck.responseMessage, 'assistant');
        return;
    }

    // 显示用户问题
    addChatMessage(question, 'user');
    questionInput.value = '';

    // 显示加载状态（使用系统消息样式，更不突兀）
    const loadingId = addChatMessage('Thinking...', 'system', true);

    try {
        // 确定要传递的时间参数
        // 如果视频已开始播放且未结束，使用当前播放时间；否则不传递（后端默认使用最后一秒）
        const timeSeconds = (videoHasStarted && !isVideoEnded) ? currentVideoTime : null;
        
        if (timeSeconds !== null) {
            console.log('[LLM] Asking question at video time:', timeSeconds, 'seconds');
        } else {
            console.log('[LLM] Asking question without specific time (will use default - last second)');
        }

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

        // 移除加载消息 - thinking自动消失
        removeLoadingMessage(loadingId);

        if (data.success) {
            addChatMessage(data.answer, 'assistant');

            // 如果有帧路径，显示参考帧（逻辑保留，但CSS隐藏了显示）
            if (data.frame_path) {
                addChatImage(data.frame_path, `Reference Frame ${data.frame_index}`);
            }
        } else {
            addChatMessage('Error: ' + (data.error || 'Unknown error'), 'error');
        }
    } catch (error) {
        removeLoadingMessage(loadingId);
        addChatMessage('Error: ' + error.message, 'error');
    }
}

function addChatMessage(message, type, isLoading = false) {
    const chatContainer = document.getElementById('chatContainer');

    // 移除空状态
    const emptyState = chatContainer.querySelector('.empty-state');
    if (emptyState) {
        emptyState.remove();
    }

    // 使用计数器+时间戳确保唯一性，避免快速连续消息ID冲突
    messageIdCounter++;
    const messageId = 'msg-' + Date.now() + '-' + messageIdCounter;
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${type}`;
    messageDiv.id = messageId;
    messageDiv.textContent = message;
    
    // 如果是loading消息（Thinking...），添加特殊标记
    if (isLoading) {
        messageDiv.setAttribute('data-loading', 'true');
    }

    chatContainer.appendChild(messageDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    return messageId;
}

function addChatImage(imagePath, caption) {
    const chatContainer = document.getElementById('chatContainer');

    const imageDiv = document.createElement('div');
    imageDiv.className = 'chat-image-container';

    // Create a clickable box instead of showing the image directly
    const triggerBox = document.createElement('div');
    triggerBox.className = 'reference-frame-trigger';
    triggerBox.onclick = () => showImageModal(imagePath, caption);
    triggerBox.title = 'Click to view reference frame';

    const iconSpan = document.createElement('span');
    iconSpan.className = 'trigger-icon';
    iconSpan.textContent = '🖼️';

    const textSpan = document.createElement('span');
    textSpan.className = 'trigger-text';
    textSpan.textContent = caption || 'View Reference Frame';

    triggerBox.appendChild(iconSpan);
    triggerBox.appendChild(textSpan);

    imageDiv.appendChild(triggerBox);

    chatContainer.appendChild(imageDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function showImageModal(imagePath, caption) {
    // 创建模态框
    let modal = document.getElementById('imageModal');
    if (!modal) {
        modal = document.createElement('div');
        modal.id = 'imageModal';
        modal.className = 'image-modal';
        modal.innerHTML = `
            <div class="image-modal-content">
                <span class="image-modal-close">&times;</span>
                <img class="image-modal-img" src="" alt="" />
                <p class="image-modal-caption"></p>
            </div>
        `;
        document.body.appendChild(modal);

        // 点击关闭按钮或背景关闭
        modal.querySelector('.image-modal-close').onclick = () => {
            modal.style.display = 'none';
        };
        modal.onclick = (e) => {
            if (e.target === modal) {
                modal.style.display = 'none';
            }
        };
    }

    // 显示图片
    const img = modal.querySelector('.image-modal-img');
    img.src = imagePath;
    img.alt = caption;
    img.onerror = function () {
        console.error('Failed to load image:', imagePath);
        alert('Failed to load image: ' + imagePath);
    };
    modal.querySelector('.image-modal-caption').textContent = caption;
    modal.style.display = 'flex';
}

function removeLoadingMessage(messageId) {
    // 移除指定的loading消息
    const message = document.getElementById(messageId);
    if (message && message.getAttribute('data-loading') === 'true') {
        message.remove();
        console.log('[Debug] Removed loading message:', messageId);
    }
    
    // 额外保险：移除所有标记为loading的系统消息（只删除system类型的loading消息）
    const chatContainer = document.getElementById('chatContainer');
    if (chatContainer) {
        const allLoadingMessages = chatContainer.querySelectorAll('.chat-message.system[data-loading="true"]');
        allLoadingMessages.forEach(msg => {
            console.log('[Debug] Cleaning up loading message:', msg.id);
            msg.remove();
        });
    }
}

// ==================== 工具函数 ====================

function showMessage(message, type) {
    // 简单的消息显示（可以改进为 toast）
    console.log(`[${type}] ${message}`);

    // 可以添加 toast 通知
}

// ==================== Voice Conversation Features ====================
// Optimization notes:
// 1. Low latency: Silence detection reduced from 2s to 1.2s, balancing response speed and user experience
// 2. Fast mode: When ending punctuation (.!?) detected, wait time shortened from 1.2s to 0.8s (still waits for silence, doesn't trigger immediately)
// 3. Restart optimization: Recognition restart delay reduced to 50ms, TTS restart delay reduced to 200ms
// 4. Conservative triggering: Always wait for silence time to avoid interrupting user speech
// 5. Async processing: Image loading doesn't block TTS playback, requests support timeout protection

// Initialize speech recognition
function initSpeechRecognition() {
    // Check browser support
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
        alert('Your browser does not support speech recognition. Please use Chrome, Edge, or another browser that supports Web Speech API.');
        return null;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRecognition();

    // Configure recognition parameters
    recognition.continuous = true; // Continuous recognition
    recognition.interimResults = true; // Return interim results
    recognition.lang = 'en-US'; // English recognition

    let accumulatedFinalText = '';
    let lastSpeechTime = null;

    // Recognition started
    recognition.onstart = function () {
        console.log('[Voice] Speech recognition started successfully');
        accumulatedFinalText = '';
        lastSpeechTime = null;
        updateVoiceStatus('Listening...', 'listening');
        
        // Reset network retry counter on successful start
        networkRetryCount = 0;
        
        // Clear query text and show listening label
        const voiceQueryText = document.getElementById('voiceQueryText');
        if (voiceQueryText) {
            voiceQueryText.textContent = '';
            // Show listening label, hide mic icon
            const listeningLabel = voiceQueryText.nextElementSibling;
            if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                listeningLabel.style.display = 'block';
            }
            const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
            if (micIcon) {
                micIcon.style.display = 'none'; // Hide mic icon
            }
        }
        
        // 首次启动成功，提示用户
        if (!window.voiceFirstStartSuccess) {
            window.voiceFirstStartSuccess = true;
            console.log('[Voice] Voice mode is now active. Speak your question.');
        }
    };

    // 识别结果（优化：更快响应最终结果）
    recognition.onresult = function (event) {
        let interimTranscript = '';
        let hasNewFinal = false;
        let finalTextInThisBatch = '';

        // 处理所有结果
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

        // Display interim results (optimized: reduce UI update frequency)
        if (interimTranscript) {
            // Truncate long interim transcript to prevent UI overflow
            const maxLength = 50;
            const displayText = interimTranscript.length > maxLength
                ? interimTranscript.substring(0, maxLength) + '...'
                : interimTranscript;
            updateVoiceStatus(`Listening: ${displayText}`, 'listening');
            
            // Update query text in voice mode UI
            const voiceQueryText = document.getElementById('voiceQueryText');
            if (voiceQueryText) {
                const fullText = (accumulatedFinalText + interimTranscript).trim();
                const displayFullText = fullText.length > maxLength
                    ? fullText.substring(0, maxLength) + '...'
                    : fullText;
                voiceQueryText.textContent = displayFullText || '';
                // Hide listening label and mic icon when showing text
                const listeningLabel = voiceQueryText.nextElementSibling;
                if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                    listeningLabel.style.display = displayFullText ? 'none' : 'block';
                }
                const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
                if (micIcon) {
                    micIcon.style.display = displayFullText ? 'none' : 'none'; // Always hide mic icon
                }
            }
            
            lastSpeechTime = Date.now();
        } else if (accumulatedFinalText.trim()) {
            // Update query text even if no interim transcript
            const voiceQueryText = document.getElementById('voiceQueryText');
            if (voiceQueryText) {
                const maxLength = 50;
                const displayText = accumulatedFinalText.trim().length > maxLength
                    ? accumulatedFinalText.trim().substring(0, maxLength) + '...'
                    : accumulatedFinalText.trim();
                voiceQueryText.textContent = displayText || '';
                // Hide listening label and mic icon when showing text
                const listeningLabel = voiceQueryText.nextElementSibling;
                if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                    listeningLabel.style.display = displayText ? 'none' : 'block';
                }
                const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
                if (micIcon) {
                    micIcon.style.display = 'none'; // Always hide mic icon
                }
            }
        }

        // If there are final results, reset silence timer
        if (hasNewFinal) {
            // Optimization: If there's a clear final result with complete sentence, slightly shorten wait time
            // Check if it contains ending punctuation marks
            const trimmedFinal = finalTextInThisBatch.trim();
            const hasEndPunctuation = /[.!?]$/.test(trimmedFinal);
            const hasCompleteSentence = trimmedFinal.length > 5; // At least 5 characters to be considered a complete sentence

            if (hasEndPunctuation && hasCompleteSentence && accumulatedFinalText.trim().length > 5) {
                // Optimization: If ending punctuation detected with complete sentence, shorten wait time (but still wait for silence, don't trigger immediately)
                // Shorten from 1.2s to 0.8s, giving user a bit of time to continue with next sentence
                resetSilenceTimer(true); // Fast mode: 0.8s
            } else {
                // Normal mode: wait for full silence time
                resetSilenceTimer(false); // Normal mode: 1.2s
            }
        }
    };

    // Recognition error
    recognition.onerror = function (event) {
        console.error('Speech recognition error:', event.error);

        if (event.error === 'no-speech') {
            // No speech detected, continue listening
            return;
        } else if (event.error === 'audio-capture') {
            alert('Cannot access microphone. Please check:\n1. Microphone is connected\n2. No other application is using the microphone');
            updateVoiceStatus('Cannot access microphone', 'error');
            stopVoiceMode();
        } else if (event.error === 'not-allowed') {
            alert('Microphone permission denied. Please allow microphone access in your browser.\n\nSteps:\n1. Click the lock icon on the left side of the address bar\n2. Allow microphone permission\n3. Refresh the page and try again');
            updateVoiceStatus('Microphone permission denied', 'error');
            stopVoiceMode();
        } else if (event.error === 'aborted') {
            // 用户主动停止，不显示错误
            console.log('Speech recognition aborted by user');
        } else if (event.error === 'network') {
            // Network error: try to retry automatically
            networkRetryCount++;
            console.warn(`[Voice] Network error (attempt ${networkRetryCount}/${MAX_NETWORK_RETRIES}), retrying...`);
            
            if (networkRetryCount <= MAX_NETWORK_RETRIES) {
                // Auto-retry after a short delay
                updateVoiceStatus(`Connecting... (${networkRetryCount}/${MAX_NETWORK_RETRIES})`, 'listening');
                setTimeout(() => {
                    if (isVoiceModeActive && !isProcessing) {
                        try {
                            recognition = initSpeechRecognition();
                            recognition.start();
                        } catch (e) {
                            console.error('Failed to retry recognition after network error:', e);
                            networkRetryCount = MAX_NETWORK_RETRIES + 1; // Force show error
                        }
                    }
                }, 1000); // Wait 1 second before retry
            } else {
                // Max retries reached, show error
                console.error('Recognition error details:', event);
                alert('Speech recognition network connection failed.\n\nPossible reasons:\n1. Unstable network connection\n2. Cannot access speech recognition service (may need VPN)\n3. Firewall blocking the connection\n\nPlease check your network connection and refresh the page to try again.');
                updateVoiceStatus('Network connection failed', 'error');
                stopVoiceMode();
                networkRetryCount = 0; // Reset counter
            }
        } else {
            console.error('Recognition error details:', event);
            alert(`Speech recognition error: ${event.error}\nPlease refresh the page and try again`);
            updateVoiceStatus('Recognition error: ' + event.error, 'error');
            stopVoiceMode();
        }
    };

    // Recognition ended
    recognition.onend = function () {
        console.log('Speech recognition ended');

        // Check if there's accumulated text to process
        // If there was speech and silence has been long enough, process input
        // Note: Use full silence time here to ensure user has really finished speaking
        const timeSinceLastSpeech = lastSpeechTime ? (Date.now() - lastSpeechTime) : Infinity;
        if (accumulatedFinalText.trim() && lastSpeechTime &&
            timeSinceLastSpeech >= SILENCE_TIMEOUT && // Use full silence time (1.2s) to ensure user finished speaking
            !isProcessing) {
            // Process accumulated text
            const textToProcess = accumulatedFinalText.trim();
            accumulatedFinalText = '';
            lastSpeechTime = null;

            // Process asynchronously, don't block
            handleVoiceQuestion(textToProcess);
        } else if (isVoiceModeActive && !isProcessing) {
            // Optimization: reduce restart delay, faster recovery to listening
            setTimeout(() => {
                if (isVoiceModeActive && !isProcessing) {
                    // If there's still accumulated text but time is not enough, keep it
                    // Otherwise clear it
                    if (!accumulatedFinalText.trim() || !lastSpeechTime ||
                        (Date.now() - lastSpeechTime) < SILENCE_TIMEOUT) {
                        // Clear, as it might just be a brief recognition interruption
                    }
                    try {
                        recognition.start();
                    } catch (e) {
                        console.error('Failed to restart recognition:', e);
                    }
                }
            }, RESTART_DELAY); // Optimization: use configured delay time
        } else {
            updateVoiceStatus('', 'idle');
        }
    };

    return recognition;
}

// Start voice mode
async function startVoiceMode() {
    if (!currentJobId) {
        alert('Please select a job first');
        return;
    }

    // Preload video state JSON for faster responses
    updateVoiceStatus('Loading video data...', 'starting');

    try {
        const preloadResponse = await fetch('/llm/preload', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                job_id: currentJobId,
                question: '',  // Not used for preload
                type: currentJobType
            })
        });

        const preloadData = await preloadResponse.json();
        if (!preloadData.success) {
            console.warn('Preload failed, will load on demand:', preloadData.error);
            // Continue anyway, will load on demand
        } else {
            console.log('Video state preloaded:', preloadData.cached ? 'from cache' : 'loaded');
        }
    } catch (e) {
        console.warn('Preload error, will load on demand:', e);
        // Continue anyway, will load on demand
    }

    // Initialize recognition
    recognition = initSpeechRecognition();
    if (!recognition) {
        return;
    }

    isVoiceModeActive = true;
    isProcessing = false;

    // Update UI - Show voice mode UI, hide text input
    const micButton = document.getElementById('micButton');
    const micIcon = document.getElementById('micIcon');
    const voiceDock = document.getElementById('voiceDock');
    const voiceModeUI = document.getElementById('voiceModeUI');
    const qaControls = document.getElementById('qaControls');
    const chatContainer = document.getElementById('chatContainer');
    
    if (micButton) {
        micButton.classList.add('active');
    }
    if (micIcon) {
        micIcon.textContent = '🔴';
    }
    // Hide voice dock in voice mode (only show content in middle)
    if (voiceDock) {
        voiceDock.style.display = 'none';
    }
    // Show voice mode UI, hide text controls
    if (voiceModeUI) {
        voiceModeUI.style.display = 'flex';
    }
    if (qaControls) {
        qaControls.style.display = 'none';
    }
    if (chatContainer) {
        chatContainer.style.display = 'none';
    }

    // Show status
    updateVoiceStatus('Listening...', 'listening');

    // Start recognition
    try {
        recognition.start();
        console.log('[Voice] Starting speech recognition...');
        addChatMessage('🎤 Voice conversation mode started. Please start speaking...', 'system');
        updateAIResponsePreview('Voice mode active - speak your question');
    } catch (e) {
        console.error('[Voice] Failed to start recognition:', e);
        alert('Failed to start speech recognition. Please check:\n1. Browser supports speech recognition (recommended: Chrome or Edge)\n2. Microphone permission is allowed\n3. No other application is using the microphone');
        updateVoiceStatus('Failed to start', 'error');
        stopVoiceMode();
    }
}

// 停止语音模式
function stopVoiceMode() {
    console.log('[Voice] Stopping voice mode...');
    
    isVoiceModeActive = false;
    isProcessing = false;

    // 停止识别
    if (recognition) {
        try {
            recognition.stop();
            console.log('[Voice] Recognition stopped');
        } catch (e) {
            console.error('[Voice] Failed to stop recognition:', e);
        }
        recognition = null;
    }

    // 清除静音计时器
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }

    // 更新UI - Hide voice mode UI, show text controls
    const micButton = document.getElementById('micButton');
    const micIcon = document.getElementById('micIcon');
    const voiceDock = document.getElementById('voiceDock');
    const voiceModeUI = document.getElementById('voiceModeUI');
    const qaControls = document.getElementById('qaControls');
    const chatContainer = document.getElementById('chatContainer');
    
    if (micButton) {
        micButton.classList.remove('active');
    }
    if (micIcon) {
        micIcon.textContent = '🎤';
    }
    if (voiceDock) {
        voiceDock.style.display = 'none';
    }
    // Hide voice mode UI, show text controls
    if (voiceModeUI) {
        voiceModeUI.style.display = 'none';
    }
    if (qaControls) {
        qaControls.style.display = 'flex';
    }
    if (chatContainer) {
        chatContainer.style.display = 'block';
    }

    addChatMessage('🔇 Voice conversation mode closed', 'system');
    console.log('[Voice] Voice mode stopped successfully');
}

// 切换语音模式
function toggleVoiceMode() {
    if (isVoiceModeActive) {
        stopVoiceMode();
    } else {
        startVoiceMode();
    }
}

// 更新语音状态显示
function updateVoiceStatus(text, status) {
    const voiceStatusText = document.getElementById('voiceStatusText');
    
    if (voiceStatusText) {
        voiceStatusText.textContent = text || 'Ready';
    }
}

// 更新AI响应预览（底部dock的灰色文本）
function updateAIResponsePreview(text) {
    const aiResponsePreview = document.getElementById('aiResponsePreview');
    
    if (aiResponsePreview) {
        aiResponsePreview.textContent = text || 'AI: Ready to answer your questions';
    }
}

// 重置静音计时器
function resetSilenceTimer(fastMode = false) {
    // 清除之前的计时器
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }

    // 优化：根据模式选择不同的超时时间
    // 快速模式：检测到结束标点时，从1.2秒缩短到0.8秒（约67%），但仍等待静音
    // 正常模式：完整等待1.2秒静音时间
    const timeout = fastMode ? SILENCE_TIMEOUT * 0.67 : SILENCE_TIMEOUT; // 快速模式：0.8秒，正常模式：1.2秒

    // 设置新的计时器
    // 注意：实际的语音处理由识别结束事件处理
    // 这个计时器主要用于在识别过程中检测静音
    silenceTimer = setTimeout(() => {
        // 如果静音时间足够长，可以触发处理
        // 但实际处理由onend事件中的逻辑完成
        if (isVoiceModeActive && !isProcessing && recognition) {
            // 停止当前识别以触发onend事件
            try {
                recognition.stop();
            } catch (e) {
                console.error('Failed to stop recognition:', e);
            }
        }
    }, timeout);
}

// 处理语音输入（由静音计时器触发）
function processVoiceInput() {
    // 这个函数现在由识别结束事件处理，不再需要单独调用
    // 保留此函数以防将来需要
}

// Handle voice question (optimized: reduce latency, faster response)
async function handleVoiceQuestion(question) {
    if (!question || question.trim().length === 0) {
        isProcessing = false;
        if (isVoiceModeActive) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                try {
                    recognition.start();
                } catch (e) {
                    console.error('Failed to restart recognition:', e);
                }
            }, RESTART_DELAY);
        }
        return;
    }

    // Update query text in voice mode UI
    const voiceQueryText = document.getElementById('voiceQueryText');
    if (voiceQueryText) {
        const maxLength = 50;
        const displayText = question.length > maxLength
            ? question.substring(0, maxLength) + '...'
            : question;
        voiceQueryText.textContent = displayText;
        // Hide listening label and mic icon when showing text
        const listeningLabel = voiceQueryText.nextElementSibling;
        if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
            listeningLabel.style.display = 'none';
        }
        const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
        if (micIcon) {
            micIcon.style.display = 'none';
        }
    }

    // 检测是否是highlight指令
    const highlightCheck = detectHighlightCommand(question);
    if (highlightCheck.isHighlightCommand) {
        isProcessing = true;
        updateVoiceStatus('Applying highlight...', 'processing');
        
        // Display user question
        addChatMessage(question, 'user');
        
        // 直接应用highlight，不发送给LLM
        if (highlightCheck.action === 'clear') {
            currentHighlightMode = 'none';
            highlightedStructures.clear();
            updateCanvasOverlay();
        } else {
            // highlight指令已经通过detectHighlightCommand处理了视频切换
            // 这里不需要额外操作
        }
        
        // 显示确认消息并语音播放
        const responseMsg = highlightCheck.responseMessage;
        addChatMessage(responseMsg, 'assistant');
        updateAIResponsePreview('AI: ' + responseMsg);
        
        // Update voiceQueryText with response (for voice mode)
        const voiceQueryText = document.getElementById('voiceQueryText');
        if (voiceQueryText && isVoiceModeActive) {
            const maxLength = 80;
            const displayText = responseMsg.length > maxLength
                ? responseMsg.substring(0, maxLength) + '...'
                : responseMsg;
            voiceQueryText.textContent = displayText;
            // Hide listening label and mic icon when showing text
            const listeningLabel = voiceQueryText.nextElementSibling;
            if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                listeningLabel.style.display = 'none';
            }
            const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
            if (micIcon) {
                micIcon.style.display = 'none';
            }
        }
        speakText(responseMsg);
        
        isProcessing = false;
        if (!isVoiceModeActive) {
            updateVoiceStatus('', 'idle');
        }
        return;
    }

    isProcessing = true;
    updateVoiceStatus('Processing your question...', 'processing');

    // Display user question (optimized: display immediately, don't wait)
    addChatMessage(question, 'user');

    // Show loading state（使用系统消息样式）
    const loadingId = addChatMessage('Thinking...', 'system', true);

    try {
        // 确定要传递的时间参数
        // 如果视频已开始播放且未结束，使用当前播放时间；否则不传递（后端默认使用最后一秒）
        const timeSeconds = (videoHasStarted && !isVideoEnded) ? currentVideoTime : null;
        
        if (timeSeconds !== null) {
            console.log('[Voice LLM] Asking question at video time:', timeSeconds, 'seconds');
        } else {
            console.log('[Voice LLM] Asking question without specific time (will use default - last second)');
        }

        // Optimization: use AbortController for timeout support, but keep default behavior fast
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 30000); // 30 second timeout protection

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
            }),
            signal: controller.signal
        });

        clearTimeout(timeoutId);
        const data = await response.json();

        // Remove loading message
        removeLoadingMessage(loadingId);

        if (data.success) {
            addChatMessage(data.answer, 'assistant');
            
            // Update AI response preview in voice dock (for non-voice mode)
            updateAIResponsePreview('AI: ' + data.answer.substring(0, 80) + (data.answer.length > 80 ? '...' : ''));
            
            // Update voiceQueryText with AI response (for voice mode)
            const voiceQueryText = document.getElementById('voiceQueryText');
            if (voiceQueryText && isVoiceModeActive) {
                const maxLength = 80;
                const displayText = data.answer.length > maxLength
                    ? data.answer.substring(0, maxLength) + '...'
                    : data.answer;
                voiceQueryText.textContent = displayText;
                // Hide listening label and mic icon when showing text
                const listeningLabel = voiceQueryText.nextElementSibling;
                if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                    listeningLabel.style.display = 'none';
                }
                const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
                if (micIcon) {
                    micIcon.style.display = 'none';
                }
            }

            // If there's a frame path, display reference frame（逻辑保留，但CSS隐藏了显示）
            if (data.frame_path) {
                addChatImage(data.frame_path, `Reference Frame ${data.frame_index}`);
            }

            // Optimization: start TTS playback immediately, don't wait
            speakText(data.answer);
        } else {
            const errorMsg = 'Error: ' + (data.error || 'Unknown error');
            addChatMessage(errorMsg, 'error');
            updateAIResponsePreview(errorMsg);
            
            // Update voiceQueryText with error (for voice mode)
            const voiceQueryText = document.getElementById('voiceQueryText');
            if (voiceQueryText && isVoiceModeActive) {
                voiceQueryText.textContent = errorMsg;
                // Hide listening label and mic icon when showing text
                const listeningLabel = voiceQueryText.nextElementSibling;
                if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                    listeningLabel.style.display = 'none';
                }
                const micIcon = voiceQueryText.parentElement.querySelector('.voice-mic-icon-small');
                if (micIcon) {
                    micIcon.style.display = 'none';
                }
            }
            
            speakText('Sorry, an error occurred while processing your question.');
        }
    } catch (error) {
        removeLoadingMessage(loadingId);
        if (error.name === 'AbortError') {
            const errorMsg = 'Request timeout, please try again';
            addChatMessage(errorMsg, 'error');
            speakText('Sorry, the request timed out. Please try again.');
        } else {
            const errorMsg = 'Error: ' + error.message;
            addChatMessage(errorMsg, 'error');
            speakText('Sorry, there was a network connection problem.');
        }
    } finally {
        // Optimization: don't restart recognition here, let TTS onend event handle it
        // This avoids duplicate starts, TTS will automatically restart recognition when done
        isProcessing = false;
        if (!isVoiceModeActive) {
            updateVoiceStatus('', 'idle');
        }
        // Recognition will automatically restart after TTS playback completes (in speakText's onend)
    }
}

// Text to speech
function speakText(text) {
    if (!speechSynthesis) {
        console.warn('Browser does not support text-to-speech');
        // Optimization: if TTS is not available, restart listening faster
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                if (isVoiceModeActive && !isProcessing) {
                    try {
                        recognition.start();
                    } catch (e) {
                        console.error('Failed to restart recognition:', e);
                    }
                }
            }, TTS_RESTART_DELAY); // Optimization: use configured delay time
        }
        return;
    }

    // Stop previous speech
    speechSynthesis.cancel();

    // Create speech synthesis object
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-US'; // English speech
    utterance.rate = 1.0; // Speech rate
    utterance.pitch = 1.0; // Pitch
    utterance.volume = 1.0; // Volume

    // Speech started
    utterance.onstart = function () {
        updateVoiceStatus('Playing answer...', 'speaking');
    };

    // Speech ended
    utterance.onend = function () {
        updateVoiceStatus('Listening...', 'listening');
        
        // Clear query text after TTS completes and show listening label
        const voiceQueryText = document.getElementById('voiceQueryText');
        if (voiceQueryText) {
            voiceQueryText.textContent = '';
            // Show listening label
            const listeningLabel = voiceQueryText.nextElementSibling;
            if (listeningLabel && listeningLabel.classList.contains('voice-listening-label')) {
                listeningLabel.style.display = 'block';
            }
        }
        
        // Optimization: after TTS playback completes, restart speech recognition faster
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                if (isVoiceModeActive && !isProcessing) {
                    try {
                        recognition.start();
                    } catch (e) {
                        console.error('Failed to restart recognition:', e);
                    }
                }
            }, TTS_RESTART_DELAY); // Optimization: use configured delay time
        }
    };

    // Speech error
    utterance.onerror = function (event) {
        console.error('TTS error:', event.error);
        updateVoiceStatus('Listening...', 'listening');
        // Optimization: after TTS error, also restart listening faster
        if (isVoiceModeActive && !isProcessing) {
            recognition = initSpeechRecognition();
            setTimeout(() => {
                if (isVoiceModeActive && !isProcessing) {
                    try {
                        recognition.start();
                    } catch (e) {
                        console.error('Failed to restart recognition:', e);
                    }
                }
            }, TTS_RESTART_DELAY); // Optimization: use configured delay time
        }
    };

    // Play speech
    speechSynthesis.speak(utterance);
}

// ==================== Mask Overlay Functions ====================

/**
 * 加载mask数据
 */
async function loadMaskData(jobId) {
    try {
        const response = await fetch(`/masks/${jobId}`);
        if (response.ok) {
            maskData = await response.json();
            return true;
        } else {
            maskData = null;
            return false;
        }
    } catch (error) {
        maskData = null;
        return false;
    }
}

/**
 * 更新canvas overlay（根据当前highlight模式）
 */
function updateCanvasOverlay() {
    if (!videoCanvas || !videoCanvasCtx || !videoElement) {
        return;
    }
    
    // 检查canvas尺寸 - 如果尺寸为0，尝试重新设置
    if (videoCanvas.width === 0 || videoCanvas.height === 0) {
        const videoWidth = videoElement.videoWidth;
        const videoHeight = videoElement.videoHeight;
        if (videoWidth > 0 && videoHeight > 0) {
            videoCanvas.width = videoWidth;
            videoCanvas.height = videoHeight;
            if (!videoCanvasCtx) {
                videoCanvasCtx = videoCanvas.getContext('2d');
            }
        } else {
            return;
        }
    }
    
    // 清除canvas
    videoCanvasCtx.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
    
    // 如果没有mask数据，无法绘制
    if (!maskData) {
        return;
    }
    
    // 如果没有highlight，不绘制任何内容
    if (currentHighlightMode === 'none') {
        return;
    }
    
    // 目前已经不再使用 body_structures 独立模式，直接返回
    if (currentHighlightMode !== 'all') {
        return;
    }
    
    // 获取当前帧索引（基于视频的fps和当前时间）
    // 假设视频fps为10（与segmentation处理时的fps一致）
    const fps = 10;
    let frameIndex = Math.floor(currentVideoTime * fps);
    
    // 确保frameIndex在有效范围内
    if (frameIndex < 0) frameIndex = 0;
    if (maskData.total_frames && frameIndex >= maskData.total_frames) {
        frameIndex = maskData.total_frames - 1;
    }
    
    // 获取当前帧的mask数据
    const bodyMasks = maskData.body_structures; //（保留占位，当前前端不再使用）
    const instrumentMasks = maskData.instruments;
    
    if (!bodyMasks || !instrumentMasks) {
        return;
    }
    
    // 定义结构名称到类别ID的映射
    const structureToClassId = {
        'IMA': 1,
        'IMV': 2,
        'Ureter': 3,
        'HypogastricNerves': 4,
        'HypogastricNerve': 4,
        'Instruments': 5,
        'Instrument': 5
    };
    
    // 绘制body structures的mask
    if (currentHighlightMode === 'all') {
        const frameKey = String(frameIndex);
        const maskDataForFrame = bodyMasks[frameKey];
        if (maskDataForFrame) {
            drawMaskOnCanvas(maskDataForFrame, highlightedStructures, structureToClassId, false);
        } else {
            // 如果当前帧没有数据，尝试查找最接近的帧
            const keys = Object.keys(bodyMasks).map(k => parseInt(k)).filter(k => !isNaN(k));
            if (keys.length > 0) {
                keys.sort((a, b) => a - b);
                const closestKey = keys.reduce((prev, curr) => 
                    Math.abs(curr - frameIndex) < Math.abs(prev - frameIndex) ? curr : prev
                );
                const closestMask = bodyMasks[String(closestKey)];
                if (closestMask) {
                    drawMaskOnCanvas(closestMask, highlightedStructures, structureToClassId, false);
                }
            }
        }
    }
    
    // 绘制instruments的mask
    if (currentHighlightMode === 'instruments' || currentHighlightMode === 'all') {
        const frameKey = String(frameIndex);
        const maskDataForFrame = instrumentMasks[frameKey];
        if (maskDataForFrame) {
            drawMaskOnCanvas(maskDataForFrame, new Set(['Instruments', 'Instrument']), structureToClassId, true);
        } else {
            // 如果当前帧没有数据，尝试查找最接近的帧
            const keys = Object.keys(instrumentMasks).map(k => parseInt(k)).filter(k => !isNaN(k));
            if (keys.length > 0) {
                keys.sort((a, b) => a - b);
                const closestKey = keys.reduce((prev, curr) => 
                    Math.abs(curr - frameIndex) < Math.abs(prev - frameIndex) ? curr : prev
                );
                const closestMask = instrumentMasks[String(closestKey)];
                if (closestMask) {
                    drawMaskOnCanvas(closestMask, new Set(['Instruments', 'Instrument']), structureToClassId, true);
                }
            }
        }
    }
}

/**
 * 在canvas上绘制mask
 */
function drawMaskOnCanvas(maskArray, structuresToShow, structureToClassId, isInstruments) {
    if (!Array.isArray(maskArray) || maskArray.length === 0) {
        return;
    }
    
    // 定义颜色映射（与predict_masks_api中的PALETTE一致）
    const colorMap = {
        1: 'rgba(255, 0, 0, 0.5)',    // IMA - Red
        2: 'rgba(0, 255, 0, 0.5)',    // IMV - Green
        3: 'rgba(0, 0, 255, 0.5)',    // Ureter - Blue
        4: 'rgba(255, 255, 0, 0.5)',  // HypogastricNerves - Yellow
        5: 'rgba(255, 0, 255, 0.5)'   // Instruments - Magenta
    };
    
    // maskArray应该是2D数组（numpy数组转换为列表后是嵌套列表）
    // 检查是否是2D数组
    let mask2D = maskArray;
    if (maskArray.length === 0) {
        return;
    }
    
    // 检查第一行是否是数组（判断是否为2D数组）
    if (!Array.isArray(maskArray[0])) {
        // 如果是1D数组，无法处理
        return;
    }
    
    // 计算缩放比例
    const maskHeight = mask2D.length;
    const maskWidth = mask2D[0] ? mask2D[0].length : 0;
    if (maskWidth === 0 || maskHeight === 0) {
        return;
    }
    
    // 确保canvas尺寸有效
    if (videoCanvas.width === 0 || videoCanvas.height === 0) {
        return;
    }
    
    const scaleX = videoCanvas.width / maskWidth;
    const scaleY = videoCanvas.height / maskHeight;
    
    // 使用canvas的绘制方法
    videoCanvasCtx.save();
    videoCanvasCtx.globalCompositeOperation = 'source-over';
    
    // 为每个类别分别绘制
    for (const classId of [1, 2, 3, 4, 5]) {
        // 检查是否应该显示这个类别
        let shouldShow = false;
        if (isInstruments) {
            shouldShow = classId === 5;
        } else {
            // 查找对应的结构名称
            for (const [structName, id] of Object.entries(structureToClassId)) {
                if (id === classId && structuresToShow.has(structName)) {
                    shouldShow = true;
                    break;
                }
            }
        }
        
        if (!shouldShow) continue;
        
        // 获取颜色
        const color = colorMap[classId] || 'rgba(128, 128, 128, 0.5)';
        videoCanvasCtx.fillStyle = color;
        videoCanvasCtx.globalAlpha = 0.5;
        
        // 绘制该类别的所有像素
        for (let y = 0; y < maskHeight; y++) {
            for (let x = 0; x < maskWidth; x++) {
                if (mask2D[y][x] === classId) {
                    const canvasX = Math.floor(x * scaleX);
                    const canvasY = Math.floor(y * scaleY);
                    const canvasX2 = Math.ceil((x + 1) * scaleX);
                    const canvasY2 = Math.ceil((y + 1) * scaleY);
                    videoCanvasCtx.fillRect(canvasX, canvasY, canvasX2 - canvasX, canvasY2 - canvasY);
                }
            }
        }
    }
    
    videoCanvasCtx.restore();
}

/**
 * 解析颜色字符串为RGBA对象
 */
function parseColor(colorStr) {
    const match = colorStr.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    if (match) {
        return {
            r: parseInt(match[1]),
            g: parseInt(match[2]),
            b: parseInt(match[3]),
            a: parseFloat(match[4] || '1')
        };
    }
    return { r: 128, g: 128, b: 128, a: 0.5 };
}

/**
 * 启动canvas动画循环
 */
function startCanvasAnimation() {
    if (animationFrameId) {
        return; // 已经在运行
    }
    
    function animate() {
        updateCanvasOverlay();
        if (videoElement && !videoElement.paused && !videoElement.ended) {
            animationFrameId = requestAnimationFrame(animate);
        } else {
            animationFrameId = null;
        }
    }
    
    animate();
}

/**
 * 停止canvas动画循环
 */
function stopCanvasAnimation() {
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }
}

/**
 * 检测是否是highlight指令并切换视频
 * 返回: { isHighlightCommand: boolean, responseMessage: string }
 */
function detectHighlightCommand(text) {
    if (!text || typeof text !== 'string') {
        return { isHighlightCommand: false, responseMessage: null };
    }
    
    const lowerText = text.toLowerCase().trim();
    
    // 检测highlight相关关键词
    const highlightKeywords = ['highlight', 'show', 'display', '标记', '显示', '高亮'];
    const isHighlightCommand = highlightKeywords.some(keyword => lowerText.includes(keyword));
    
    if (!isHighlightCommand) {
        return { isHighlightCommand: false, responseMessage: null };
    }
    
    // 检测清除指令
    const clearKeywords = ['clear', 'remove', 'hide', 'no highlight', 'stop highlighting', '清除', '隐藏'];
    const shouldClear = clearKeywords.some(keyword => lowerText.includes(keyword));
    
    if (shouldClear) {
        switchVideo('none');
        return { 
            isHighlightCommand: true, 
            responseMessage: 'All highlights cleared',
            action: 'clear'
        };
    }
    
    // 检测是否包含instruments
    const hasInstruments = lowerText.includes('instrument') || lowerText.includes('tool') || lowerText.includes('device');
    
    // 检测是否包含body structures
    const hasBodyStructures = lowerText.includes('ima') || lowerText.includes('imv') || 
                             lowerText.includes('ureter') || lowerText.includes('hypogastric') || 
                             lowerText.includes('nerve') || lowerText.includes('vessel');
    
    // 检测是否要求显示所有
    const showAll = lowerText.includes('all') || lowerText.includes('全部');
    
    // 现在前端只在“无mask”和“全部mask”之间切换：
    // 只要是 highlight / show / display 相关指令，就统一切到 'all' 视频
    let videoMode = 'all';
    let responseMessage = 'Highlighted';
    
    if (showAll || (hasInstruments && hasBodyStructures)) {
        responseMessage += ' all structures (including instruments)';
    } else if (hasInstruments) {
        responseMessage += ' instruments';
    } else if (hasBodyStructures) {
        const structures = [];
        if (lowerText.includes('ima')) structures.push('IMA');
        if (lowerText.includes('imv')) structures.push('IMV');
        if (lowerText.includes('ureter')) structures.push('Ureter');
        if (lowerText.includes('hypogastric') || lowerText.includes('nerve')) structures.push('HypogastricNerves');
        if (structures.length > 0) {
            responseMessage += ': ' + structures.join(', ');
        } else {
            responseMessage += ' related structures';
        }
    } else {
        responseMessage += ' related content';
    }
    
    // 切换视频
    switchVideo(videoMode);
    
    return {
        isHighlightCommand: true,
        responseMessage: responseMessage,
        action: 'highlight',
        videoMode: videoMode
    };
}

/**
 * 切换视频源（保持当前播放时间，丝滑切换）
 */
function switchVideo(mode) {
    if (!videoElement || !videoElements) {
        return;
    }
    
    // 根据模式选择目标视频元素（现在只支持 'none' 和 'all'）
    let targetVideo = null;
    if (mode === 'none') {
        targetVideo = videoElements['none'];
        currentHighlightMode = 'none';
    } else if (mode === 'all') {
        targetVideo = videoElements['all'];
        currentHighlightMode = 'all';
    }
    
    if (!targetVideo || targetVideo === videoElement) {
        return; // 已经是目标视频，无需切换
    }
    
    // 保存当前播放时间和播放状态
    const currentTime = videoElement.currentTime;
    const wasPlaying = !videoElement.paused;
    
    // 同步目标视频的时间（确保切换时时间一致）
    if (targetVideo.readyState >= 2) { // HAVE_CURRENT_DATA
        targetVideo.currentTime = currentTime;
    } else {
        // 如果目标视频还没加载好，等待加载完成后再设置时间
        const setTimeWhenReady = () => {
            if (targetVideo.readyState >= 2) {
                targetVideo.currentTime = currentTime;
                targetVideo.removeEventListener('loadeddata', setTimeWhenReady);
            }
        };
        targetVideo.addEventListener('loadeddata', setTimeWhenReady);
        targetVideo.load(); // 确保加载
    }
    
    // 隐藏当前视频，显示目标视频
    // 所有video都使用相同的absolute定位，确保位置完全一致
    videoElement.style.display = 'none';
    targetVideo.style.display = 'block';
    
    // 更新videoElement引用
    videoElement = targetVideo;
    
    // 如果之前正在播放，继续播放
    if (wasPlaying) {
        // 使用requestAnimationFrame确保DOM更新后再播放
        requestAnimationFrame(() => {
            targetVideo.play().catch(() => {
                // 如果自动播放失败，忽略错误（可能是浏览器策略）
            });
        });
    }
}

/**
 * 解析并应用highlight
 */
function parseAndApplyHighlight(text) {
    if (!text || typeof text !== 'string') {
        return;
    }
    
    const answer = text.toLowerCase();
    
    // 检测是否要求highlight body structures
    const bodyStructureKeywords = ['ima', 'imv', 'ureter', 'hypogastric', 'nerve', 'vessel', 'highlight', 'show', 'display'];
    const hasBodyStructureRequest = bodyStructureKeywords.some(keyword => answer.includes(keyword));
    
    // 检测是否要求highlight instruments
    const instrumentKeywords = ['instrument', 'tool', 'device'];
    const hasInstrumentRequest = instrumentKeywords.some(keyword => answer.includes(keyword));
    
    // 检测是否要求清除highlight
    const clearKeywords = ['clear', 'remove', 'hide', 'no highlight', 'stop highlighting'];
    const shouldClear = clearKeywords.some(keyword => answer.includes(keyword));
    
    if (shouldClear) {
        currentHighlightMode = 'none';
        highlightedStructures.clear();
        updateCanvasOverlay();
        return;
    }
    
    // 识别具体要highlight的结构
    const structuresToHighlight = new Set();
    
    if (answer.includes('ima')) {
        structuresToHighlight.add('IMA');
    }
    if (answer.includes('imv')) {
        structuresToHighlight.add('IMV');
    }
    if (answer.includes('ureter')) {
        structuresToHighlight.add('Ureter');
    }
    if (answer.includes('hypogastric') || (answer.includes('nerve') && !answer.includes('inferior'))) {
        structuresToHighlight.add('HypogastricNerves');
    }
    
    // 确定highlight模式
    if (hasInstrumentRequest && (hasBodyStructureRequest || structuresToHighlight.size > 0)) {
        currentHighlightMode = 'all';
        highlightedStructures = structuresToHighlight;
    } else if (hasInstrumentRequest) {
        currentHighlightMode = 'instruments';
        highlightedStructures.clear();
    } else if (hasBodyStructureRequest || structuresToHighlight.size > 0) {
        currentHighlightMode = 'body_structures';
        highlightedStructures = structuresToHighlight;
    } else {
        return;
    }
    
    // 更新canvas（调用者应该确保maskData已加载）
    updateCanvasOverlay();
}


// ==================== Phase Detection & Display ====================

// Load phase data from state.json
async function loadPhaseData(videoName) {
    try {
        // Build state.json URL based on video name
        const stateUrl = '/llm/outputs/' + videoName + '_demo_state.json';
        const response = await fetch(stateUrl);
        
        if (!response.ok) {
            return; // State file not found, silently skip
        }
        
        stateData = await response.json();
        
        // Show phase indicator
        const phaseIndicator = document.getElementById('phaseIndicator');
        if (phaseIndicator) {
            phaseIndicator.style.display = 'block';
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

