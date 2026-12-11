// Chitragupt (चित्रगुप्त) Frontend Application Logic
// 100% Offline, Real-Time SSE Streaming & Autonomous Agent Dashboard

let currentSessionId = null;
let currentMode = "pipeline";
let isGenerating = false;
let abortController = null;

// Initialize app when DOM is ready
document.addEventListener("DOMContentLoaded", () => {
    initApp();
});

async function initApp() {
    setupEventListeners();
    initVoiceFeatures();
    await fetchStatus();
    await fetchModels();
    await fetchSessions();
    await fetchTasks();
    await fetchUserProfile();
    startHardwarePolling();
}

function setupEventListeners() {
    const promptInput = document.getElementById("prompt-input");
    const sendBtn = document.getElementById("send-btn");
    const newChatBtn = document.getElementById("new-chat-btn");
    const sidebarToggleBtn = document.getElementById("sidebar-toggle-btn");
    const modeSelect = document.getElementById("mode-select");
    const modelSelect = document.getElementById("model-select");

    // Auto-growing textarea
    promptInput.addEventListener("input", () => {
        promptInput.style.height = "auto";
        promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
    });

    // Enter to submit, Shift+Enter for newline
    promptInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submitPrompt();
        }
    });

    sendBtn.addEventListener("click", () => {
        submitPrompt();
    });

    newChatBtn.addEventListener("click", () => {
        createNewSession();
    });

    sidebarToggleBtn.addEventListener("click", () => {
        const sidebar = document.getElementById("sidebar");
        sidebar.classList.toggle("collapsed");
    });

    modeSelect.addEventListener("change", async (e) => {
        currentMode = e.target.value;
        document.getElementById("mode-tag-name").textContent = currentMode;
        try {
            await fetch("/api/mode", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ mode: currentMode })
            });
        } catch (err) {
            console.error("Failed to switch mode:", err);
        }
    });

    modelSelect.addEventListener("change", async (e) => {
        const selectedModel = e.target.value;
        if (!selectedModel) return;
        try {
            showToast(`Loading model ${selectedModel} into GPU VRAM...`);
            const res = await fetch("/api/models/load", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model_name: selectedModel })
            });
            const data = await res.json();
            if (data.success) {
                showToast(`Model ${selectedModel} successfully loaded!`);
                await fetchStatus();
            } else {
                showToast(`Failed to load model: ${data.error}`, true);
            }
        } catch (err) {
            showToast(`Error switching model: ${err}`, true);
        }
    });
}

// --- Voice Commands (Speech-to-Text) & Voice Generation (Text-to-Speech) ---

let recognition = null;
let isRecordingVoice = false;
let autoSpeakEnabled = false;

function initVoiceFeatures() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const voiceBtn = document.getElementById("voice-input-btn");
    const autoSpeakBtn = document.getElementById("voice-auto-speak-btn");
    const promptInput = document.getElementById("prompt-input");

    if (autoSpeakBtn) {
        autoSpeakBtn.addEventListener("click", () => {
            autoSpeakEnabled = !autoSpeakEnabled;
            if (autoSpeakEnabled) {
                autoSpeakBtn.classList.add("active");
                autoSpeakBtn.textContent = "🔊 Voice On";
                showToast("Auto-voice responses enabled.");
            } else {
                autoSpeakBtn.classList.remove("active");
                autoSpeakBtn.textContent = "🔊 Voice Off";
                if (window.speechSynthesis) window.speechSynthesis.cancel();
                showToast("Auto-voice responses disabled.");
            }
        });
    }

    if (SpeechRec && voiceBtn) {
        recognition = new SpeechRec();
        recognition.continuous = false;
        recognition.interimResults = true;
        recognition.lang = "en-US";

        recognition.onstart = () => {
            isRecordingVoice = true;
            voiceBtn.classList.add("recording");
            voiceBtn.title = "Listening... Click to stop";
            showToast("🎙️ Listening for voice command...");
        };

        recognition.onresult = (event) => {
            let transcript = "";
            for (let i = event.resultIndex; i < event.results.length; i++) {
                transcript += event.results[i][0].transcript;
            }
            promptInput.value = transcript;
            promptInput.style.height = "auto";
            promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
        };

        recognition.onerror = (event) => {
            console.error("Speech recognition error:", event.error);
            isRecordingVoice = false;
            voiceBtn.classList.remove("recording");
            voiceBtn.title = "Voice Command (Click to Speak)";
            if (event.error !== "no-speech") {
                showToast(`Voice error: ${event.error}`, true);
            }
        };

        recognition.onend = () => {
            isRecordingVoice = false;
            voiceBtn.classList.remove("recording");
            voiceBtn.title = "Voice Command (Click to Speak)";
        };

        voiceBtn.addEventListener("click", () => {
            if (isRecordingVoice) {
                recognition.stop();
            } else {
                try {
                    recognition.start();
                } catch (e) {
                    console.error("Speech recognition start failed:", e);
                }
            }
        });
    } else if (voiceBtn) {
        voiceBtn.title = "Speech recognition not supported in this browser";
        voiceBtn.style.opacity = "0.5";
    }
}

function speakText(text) {
    if (!window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    if (!text) return;

    // Clean markdown syntax for speech
    const cleanText = text
        .replace(/```[\s\S]*?```/g, "Code block omitted.")
        .replace(/[#*_`~\[\]\(\)]/g, " ")
        .replace(/\s+/g, " ")
        .trim();

    if (!cleanText) return;

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1.05;
    utterance.pitch = 1.0;
    window.speechSynthesis.speak(utterance);
}

// --- API Calls ---

async function fetchStatus() {
    try {
        const res = await fetch("/api/status");
        const data = await res.json();
        currentSessionId = data.session_id;
        currentMode = data.current_mode || "pipeline";
        
        document.getElementById("mode-select").value = currentMode;
        document.getElementById("mode-tag-name").textContent = currentMode;
        
        if (data.active_model) {
            document.getElementById("model-badge-name").textContent = data.active_model;
        }
        updateHardwareDisplay(data.hardware);
    } catch (e) {
        console.error("Error fetching status:", e);
    }
}

async function fetchModels() {
    try {
        const res = await fetch("/api/models");
        const data = await res.json();
        const select = document.getElementById("model-select");
        select.innerHTML = "";
        
        data.available_models.forEach(m => {
            const opt = document.createElement("option");
            opt.value = m.filename;
            opt.textContent = `${m.filename} (${m.size_gb} GB - ${m.quantization || 'GGUF'})`;
            if (m.filename === data.active_model) {
                opt.selected = true;
            }
            select.appendChild(opt);
        });
    } catch (e) {
        console.error("Error fetching models:", e);
    }
}

async function fetchSessions() {
    try {
        const res = await fetch("/api/sessions");
        const sessions = await res.json();
        const list = document.getElementById("session-list");
        list.innerHTML = "";
        
        sessions.forEach(s => {
            const li = document.createElement("li");
            li.className = `session-item ${s.id === currentSessionId ? "active" : ""}`;
            li.innerHTML = `<span>💬 ${escapeHtml(s.title || "Interactive Session")}</span>`;
            li.addEventListener("click", () => switchSession(s.id));
            list.appendChild(li);
        });
    } catch (e) {
        console.error("Error fetching sessions:", e);
    }
}

async function fetchTasks() {
    try {
        const res = await fetch("/api/tasks");
        const tasks = await res.json();
        const list = document.getElementById("task-list");
        list.innerHTML = "";
        
        tasks.slice(0, 8).forEach(t => {
            const li = document.createElement("li");
            li.className = "task-item";
            const badgeClass = t.status === "completed" ? "completed" : "failed";
            li.innerHTML = `
                <span title="${escapeHtml(t.task_goal)}">${escapeHtml(truncate(t.task_goal, 24))}</span>
                <span class="task-badge ${badgeClass}">${t.status}</span>
            `;
            list.appendChild(li);
        });
    } catch (e) {
        console.error("Error fetching tasks:", e);
    }
}

async function fetchUserProfile() {
    try {
        const res = await fetch("/api/user/profile");
        const data = await res.json();
        
        // 1. Render Domain Mastery
        const domainList = document.getElementById("domain-mastery-list");
        if (domainList) {
            domainList.innerHTML = "";
            const domains = data.domains || [];
            if (domains.length === 0) {
                domainList.innerHTML = `<div style="font-size:11px;color:var(--text-muted);padding:4px;">Interact to build domain mastery!</div>`;
            } else {
                domains.slice(0, 4).forEach(d => {
                    const item = document.createElement("div");
                    item.className = "domain-item";
                    item.innerHTML = `
                        <div class="domain-header">
                            <span class="domain-name">${escapeHtml(d.domain_label)}</span>
                            <span class="domain-badge">Lvl ${d.mastery_level}</span>
                        </div>
                        <div class="domain-bar-bg" title="${d.interaction_count} tasks completed (${d.proficiency_pct}% proficiency)">
                            <div class="domain-bar-fill" style="width: ${Math.max(d.proficiency_pct, 12)}%;"></div>
                        </div>
                    `;
                    domainList.appendChild(item);
                });
            }
        }

        // 2. Render Learned Preferences
        const prefList = document.getElementById("user-pref-list");
        if (prefList) {
            prefList.innerHTML = "";
            const prefs = data.profile || [];
            if (prefs.length === 0) {
                prefList.innerHTML = `<li style="font-size:11px;color:var(--text-muted);padding:4px;">No habits recorded yet.</li>`;
            } else {
                prefs.slice(0, 4).forEach(p => {
                    const li = document.createElement("li");
                    li.className = "user-pref-item";
                    li.innerHTML = `
                        <span class="user-pref-key">${escapeHtml(p.key)}</span>
                        <span class="user-pref-val">${escapeHtml(truncate(p.value, 60))}</span>
                    `;
                    prefList.appendChild(li);
                });
            }
        }
    } catch (e) {
        console.error("Error fetching user profile:", e);
    }
}

async function createNewSession() {
    try {
        const res = await fetch("/api/sessions/new", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: "New Conversation" })
        });
        const data = await res.json();
        currentSessionId = data.session_id;
        clearChatUI();
        await fetchSessions();
    } catch (e) {
        console.error("Error creating session:", e);
    }
}

async function switchSession(sessionId) {
    try {
        const res = await fetch("/api/sessions/switch", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId })
        });
        const data = await res.json();
        if (data.success) {
            currentSessionId = sessionId;
            clearChatUI();
            await fetchSessions();
            
            // Load messages for this session
            const msgRes = await fetch(`/api/sessions/${sessionId}/messages`);
            const messages = await msgRes.json();
            messages.forEach(m => {
                if (m.role === "user") {
                    appendUserMessage(m.content);
                } else if (m.role === "assistant") {
                    appendAssistantMessage(m.content);
                }
            });
        }
    } catch (e) {
        console.error("Error switching session:", e);
    }
}

// --- Live Hardware Stats Polling ---

function startHardwarePolling() {
    setInterval(async () => {
        try {
            const res = await fetch("/api/hardware");
            const hw = await res.json();
            updateHardwareDisplay(hw);
        } catch (e) {
            // Ignore background polling errors
        }
    }, 3000);
}

function updateHardwareDisplay(hw) {
    if (!hw) return;
    
    // CPU
    if (hw.cpu) {
        const cpuPct = hw.cpu.cpu_percent || 0;
        document.getElementById("hw-cpu-val").textContent = `${cpuPct}%`;
        const bar = document.getElementById("hw-cpu-bar");
        bar.style.width = `${Math.min(cpuPct, 100)}%`;
        bar.className = `hw-bar-fill ${cpuPct > 80 ? 'danger' : cpuPct > 60 ? 'warning' : ''}`;
    }
    
    // RAM
    if (hw.ram) {
        const ramPct = hw.ram.percent || 0;
        document.getElementById("hw-ram-val").textContent = `${hw.ram.used_gb} / ${hw.ram.total_gb} GB (${ramPct}%)`;
        const bar = document.getElementById("hw-ram-bar");
        bar.style.width = `${Math.min(ramPct, 100)}%`;
        bar.className = `hw-bar-fill ${ramPct > 85 ? 'danger' : ramPct > 70 ? 'warning' : ''}`;
    }
    
    // GPU VRAM
    if (hw.gpu) {
        const used = hw.gpu.used_vram_mb || 0;
        const total = hw.gpu.total_vram_mb || 1;
        const vramPct = Math.round((used / total) * 100);
        const temp = hw.gpu.temperature_c ? ` (${hw.gpu.temperature_c}°C)` : "";
        document.getElementById("hw-gpu-val").textContent = `${used} / ${total} MB${temp}`;
        const bar = document.getElementById("hw-gpu-bar");
        bar.style.width = `${Math.min(vramPct, 100)}%`;
        bar.className = `hw-bar-fill ${vramPct > 90 ? 'danger' : vramPct > 75 ? 'warning' : ''}`;
    }
}

// --- Prompt Submission & Real-Time SSE Stream ---

function handleSuggestion(text) {
    const input = document.getElementById("prompt-input");
    input.value = text;
    submitPrompt();
}

async function submitPrompt() {
    const input = document.getElementById("prompt-input");
    const prompt = input.value.trim();
    if (!prompt || isGenerating) return;

    input.value = "";
    input.style.height = "auto";
    
    // Hide welcome hero if visible
    const hero = document.getElementById("welcome-hero");
    if (hero) hero.style.display = "none";

    appendUserMessage(prompt);
    
    // Create Assistant Response Shell
    const assistantCard = createAssistantCard();
    isGenerating = true;
    setSendButtonState(true);

    abortController = new AbortController();

    try {
        const response = await fetch("/api/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt: prompt,
                mode: currentMode,
                session_id: currentSessionId
            }),
            signal: abortController.signal
        });

        if (!response.ok) {
            throw new Error(`Server returned HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let fullContent = "";
        let accumulatedThinking = "";

        // High-efficiency frame-throttled renderer
        let renderPending = false;
        const scheduleRender = () => {
            if (!renderPending) {
                renderPending = true;
                requestAnimationFrame(() => {
                    assistantCard.contentEl.innerHTML = renderMarkdown(fullContent);
                    scrollToBottom();
                    renderPending = false;
                });
            }
        };

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n\n");
            buffer = lines.pop(); // Keep last partial line

            for (const line of lines) {
                if (line.startsWith("data: ")) {
                    const jsonStr = line.substring(6).trim();
                    if (!jsonStr) continue;
                    try {
                        const event = JSON.parse(jsonStr);
                        handleStreamEvent(event, assistantCard, (tokens) => {
                            fullContent += tokens;
                            scheduleRender();
                        }, (thinkingChunk) => {
                            accumulatedThinking += thinkingChunk;
                            assistantCard.updateThinking(accumulatedThinking);
                        });
                    } catch (err) {
                        console.error("Error parsing SSE event:", err, jsonStr);
                    }
                }
            }
        }
        // Final synchronous flush
        assistantCard.contentEl.innerHTML = renderMarkdown(fullContent);
        scrollToBottom();
    } catch (err) {
        if (err.name !== "AbortError") {
            assistantCard.contentEl.innerHTML += `<div style="color:var(--accent-rose);margin-top:8px;">⚠️ Error: ${escapeHtml(err.message)}</div>`;
        }
    } finally {
        isGenerating = false;
        setSendButtonState(false);
        await fetchTasks();
        await fetchUserProfile();
    }
}

function handleStreamEvent(event, card, onToken, onThinking) {
    if (event.type === "token") {
        onToken(event.content);
    } else if (event.type === "status") {
        const ev = event.event;
        const data = event.data || {};

        if (ev === "task_classified") {
            card.setStrategyBadge(data.complexity, data.reason);
        } else if (ev === "role_changed") {
            card.setRoleBadge(data.role);
        } else if (ev === "workload_decomposed") {
            card.renderSubtasks(data.subtasks);
        } else if (ev === "subtask_started") {
            card.updateSubtaskStatus(data.subtask_id, "active", data.role);
        } else if (ev === "subtask_completed") {
            card.updateSubtaskStatus(data.subtask_id, "completed");
        } else if (ev === "subtask_retrying") {
            card.updateSubtaskStatus(data.subtask_id, "retrying", `Retry #${data.retry}`);
        } else if (ev === "subtask_failed") {
            card.updateSubtaskStatus(data.subtask_id, "failed", data.error);
        } else if (ev === "pipeline_plan_created") {
            card.renderPlan(data.steps, data.phase, data.max_phases);
        } else if (ev === "pipeline_step_executing") {
            card.updateStepExecuting(data.step, data.tool, data.purpose);
        } else if (ev === "pipeline_step_completed") {
            card.updateStepCompleted(data.step, data.tool, data.success, data.output_preview, data.verified, data.failure_type);
        } else if (ev === "pipeline_evaluating_next_phase") {
            card.setSubStatus(`Evaluating Phase ${data.current_phase} results for follow-up actions...`);
        } else if (ev === "thinking_started") {
            card.showThinkingIndicator();
        } else if (ev === "thinking_chunk") {
            onThinking(data.content);
        } else if (ev === "thinking_finished") {
            card.finalizeThinking();
        }
    } else if (event.type === "done") {
        if (event.reasoning) {
            card.updateThinking(event.reasoning);
            card.finalizeThinking();
        }
        if (card.setRawText) card.setRawText(event.final_response || "");
        card.setMeta(event.total_time, event.tool_calls_executed, event.iterations, event.complexity, event.verified);
        if (autoSpeakEnabled && event.final_response) {
            speakText(event.final_response);
        }
    } else if (event.type === "error") {
        card.contentEl.innerHTML += `<div style="color:var(--accent-rose);">Error: ${escapeHtml(event.error)}</div>`;
    }
}

// --- UI Construction ---

function clearChatUI() {
    const chatContainer = document.getElementById("chat-container");
    chatContainer.innerHTML = "";
    
    // Add welcome hero
    const hero = document.createElement("div");
    hero.id = "welcome-hero";
    hero.className = "welcome-hero";
    hero.innerHTML = `
        <div class="welcome-logo">चित्र</div>
        <h1 class="welcome-title">Welcome to Chitragupt</h1>
        <p class="welcome-desc">Your autonomous, 100% offline local AI operating agent with high-speed multi-phase pipelines, hardware optimization, and intermediate tool execution.</p>
        
        <div class="suggestion-grid">
            <div class="suggestion-card" onclick="handleSuggestion('What is 15 * 18?')">
                <div class="suggestion-card-title">⚡ Math & Arithmetic</div>
                <div class="suggestion-card-desc">Execute calculate_math in fast pipeline mode</div>
            </div>
            <div class="suggestion-card" onclick="handleSuggestion('Use get_system_info to check available RAM and GPU status')">
                <div class="suggestion-card-title">🖥️ Hardware Inspection</div>
                <div class="suggestion-card-desc">Query CPU, RAM, and NVIDIA GTX 1650 metrics</div>
            </div>
            <div class="suggestion-card" onclick="handleSuggestion('Scan the current project directory and list the files')">
                <div class="suggestion-card-title">📂 Workspace Exploration</div>
                <div class="suggestion-card-desc">Inspect repository files and directory structure</div>
            </div>
            <div class="suggestion-card" onclick="handleSuggestion('Write a quick Python script to verify prime numbers up to 50')">
                <div class="suggestion-card-title">🐍 Python Execution</div>
                <div class="suggestion-card-desc">Generate, execute, and validate Python code locally</div>
            </div>
        </div>
    `;
    chatContainer.appendChild(hero);
}

function appendUserMessage(text) {
    const chatContainer = document.getElementById("chat-container");
    const wrapper = document.createElement("div");
    wrapper.className = "message-wrapper user";
    wrapper.innerHTML = `
        <div class="avatar user">You</div>
        <div class="message-bubble">
            <div>${escapeHtml(text)}</div>
        </div>
    `;
    chatContainer.appendChild(wrapper);
    scrollToBottom();
}

function createAssistantCard() {
    const chatContainer = document.getElementById("chat-container");
    const wrapper = document.createElement("div");
    wrapper.className = "message-wrapper";
    
    wrapper.innerHTML = `
        <div class="avatar assistant">चित्र</div>
        <div class="message-bubble" style="width: 100%;">
            <!-- Visual Pipeline Plan Tracker -->
            <div class="plan-container" style="display: none;">
                <div class="plan-header" style="justify-content: space-between;">
                    <div style="display: flex; align-items: center; gap: 6px;">
                        <span>⚡ Pipeline Execution</span>
                        <span class="plan-phase-badge" style="font-size: 11px; color: var(--text-muted);"></span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 6px;">
                        <span class="role-badge" style="display: none;"></span>
                        <span class="strategy-badge" style="display: none;"></span>
                    </div>
                </div>
                <div class="subtask-container" style="display: none;"></div>
                <div class="step-list"></div>
                <div class="plan-substatus" style="font-size: 11px; color: var(--text-muted); margin-top: 6px; display: none;"></div>
            </div>

            <!-- Discreet Thinking Accordion -->
            <details class="thinking-accordion" style="display: none;">
                <summary class="thinking-summary">
                    <span class="thinking-icon">💭</span>
                    <span class="thinking-title">Deliberations & Chain of Thought (Backend)</span>
                </summary>
                <div class="thinking-content"></div>
            </details>

            <!-- Markdown Output Stream -->
            <div class="markdown-body">
                <span class="cursor-blink" style="color: var(--accent-cyan);">▊</span>
            </div>

            <!-- Task Metadata Footer -->
            <div class="message-meta" style="display: none;"></div>
        </div>
    `;

    chatContainer.appendChild(wrapper);
    scrollToBottom();

    const planContainer = wrapper.querySelector(".plan-container");
    const planHeaderBadge = wrapper.querySelector(".plan-phase-badge");
    const stepList = wrapper.querySelector(".step-list");
    const planSubstatus = wrapper.querySelector(".plan-substatus");
    
    const thinkingAccordion = wrapper.querySelector(".thinking-accordion");
    const thinkingTitle = wrapper.querySelector(".thinking-title");
    const thinkingContent = wrapper.querySelector(".thinking-content");
    
    const contentEl = wrapper.querySelector(".markdown-body");
    const metaEl = wrapper.querySelector(".message-meta");
    let cardRawText = "";

    return {
        contentEl,
        setRawText(txt) {
            cardRawText = txt;
        },
        getRawText() {
            return cardRawText;
        },
        setStrategyBadge(complexity, reason) {
            const stratEl = wrapper.querySelector(".strategy-badge");
            if (stratEl) {
                stratEl.style.display = "inline-flex";
                const cLower = (complexity || "").toLowerCase();
                const cls = cLower.includes('direct') ? 'direct' : (cLower.includes('single') ? 'single' : (cLower.includes('complex') ? 'complex' : ''));
                stratEl.className = `strategy-badge ${cls}`;
                stratEl.textContent = (complexity || "Strategy").replace("_", " ");
                stratEl.title = reason || "";
                planContainer.style.display = "block";
            }
        },
        setRoleBadge(role) {
            const roleEl = wrapper.querySelector(".role-badge");
            if (roleEl && role) {
                roleEl.style.display = "inline-flex";
                const roleIcons = { planner: "📐", researcher: "🔍", executor: "⚙️", validator: "🛡️", synthesizer: "📝" };
                const icon = roleIcons[role.toLowerCase()] || "🤖";
                roleEl.innerHTML = `${icon} ${escapeHtml(role)}`;
                planContainer.style.display = "block";
            }
        },
        renderSubtasks(subtasks) {
            const subContainer = wrapper.querySelector(".subtask-container");
            if (subContainer && subtasks && subtasks.length > 0) {
                subContainer.style.display = "flex";
                subContainer.innerHTML = "";
                subtasks.forEach(s => {
                    const it = document.createElement("div");
                    it.className = "subtask-item";
                    it.id = `subtask-${s.subtask_id}`;
                    it.innerHTML = `
                        <span>#${s.subtask_id}: ${escapeHtml(s.title)}</span>
                        <span class="subtask-role" style="font-size: 10px; color: var(--accent-cyan); font-weight: 600;">${escapeHtml(s.assigned_role || '')}</span>
                    `;
                    subContainer.appendChild(it);
                });
                planContainer.style.display = "block";
                scrollToBottom();
            }
        },
        updateSubtaskStatus(subtaskId, status, extra) {
            const el = document.getElementById(`subtask-${subtaskId}`);
            if (el) {
                el.className = `subtask-item ${status}`;
                if (status === 'completed') {
                    el.innerHTML += ` <span style="color:var(--accent-emerald); font-weight: bold;">✔</span>`;
                } else if (status === 'retrying') {
                    el.innerHTML += ` <span style="color:var(--accent-amber); font-size: 10px;">(${escapeHtml(extra || '')})</span>`;
                } else if (status === 'failed') {
                    el.innerHTML += ` <span style="color:var(--accent-rose); font-weight: bold;">✖</span>`;
                }
            }
        },
        renderPlan(steps, phase, maxPhases) {
            planContainer.style.display = "block";
            planHeaderBadge.textContent = maxPhases > 1 ? `Phase ${phase} of ${maxPhases}` : "";
            stepList.innerHTML = "";
            steps.forEach((s, idx) => {
                const item = document.createElement("div");
                item.className = "step-item";
                item.id = `step-item-${idx + 1}`;
                item.innerHTML = `
                    <div style="display: flex; align-items: center; overflow: hidden;">
                        <span class="step-tool">${escapeHtml(s.tool)}</span>
                        <span class="step-desc">${escapeHtml(s.purpose || '')}</span>
                    </div>
                    <span class="step-status" id="step-status-${idx + 1}">Pending</span>
                `;
                stepList.appendChild(item);
            });
            scrollToBottom();
        },
        updateStepExecuting(stepNum, tool, purpose) {
            const st = document.getElementById(`step-status-${stepNum}`);
            if (st) {
                st.textContent = "Executing...";
                st.className = "step-status executing";
            }
        },
        updateStepCompleted(stepNum, tool, success, outputPreview, verified, failureType) {
            const st = document.getElementById(`step-status-${stepNum}`);
            if (st) {
                const isOk = success && (verified !== false);
                st.textContent = isOk ? "OK" : (failureType ? failureType.toUpperCase() : "ERR");
                st.className = `step-status ${isOk ? 'ok' : 'danger'}`;
                if (outputPreview) {
                    st.title = outputPreview;
                }
            }
        },
        setSubStatus(msg) {
            planSubstatus.textContent = msg;
            planSubstatus.style.display = "block";
        },
        showThinkingIndicator() {
            thinkingAccordion.style.display = "block";
            thinkingTitle.textContent = "Agent deliberating in backend...";
        },
        updateThinking(reasoningText) {
            thinkingAccordion.style.display = "block";
            thinkingContent.textContent = reasoningText;
        },
        finalizeThinking() {
            thinkingTitle.textContent = "Captured Reasoning & Deliberations (Click to view)";
            thinkingAccordion.open = false; // Kept collapsed so user screen is clean!
        },
        setMeta(totalTime, toolCount, iterations, complexity, verified) {
            metaEl.style.display = "flex";
            const verBadge = verified !== false
                ? `<span style="color:var(--accent-emerald);">✔ Verified</span>`
                : `<span style="color:var(--accent-rose);">⚠️ Validation Flag</span>`;
            const stratText = complexity
                ? `<span style="color:var(--accent-cyan); font-weight:600;">[${escapeHtml(complexity.replace("_", " "))}]</span> • `
                : "";
            const spkId = `spk-${Math.random().toString(36).substring(2, 8)}`;
            metaEl.innerHTML = `
                <span>${stratText}⚡ <strong>${totalTime}s</strong></span>
                <span>•</span>
                <span>🛠️ <strong>${toolCount}</strong> actions</span>
                <span>•</span>
                <span>🔄 <strong>${iterations}</strong> iters</span>
                <span>•</span>
                <span>${verBadge}</span>
                <span>•</span>
                <button class="speech-btn" id="${spkId}" title="Read Response Aloud">🔊 Speak</button>
            `;
            const spkBtn = metaEl.querySelector(`#${spkId}`);
            if (spkBtn) {
                spkBtn.onclick = () => speakText(cardRawText || contentEl.innerText);
            }
            scrollToBottom();
        }
    };
}

function setSendButtonState(isBusy) {
    const btn = document.getElementById("send-btn");
    if (isBusy) {
        btn.innerHTML = "⏹";
        btn.title = "Stop Generation";
        btn.onclick = () => {
            if (abortController) abortController.abort();
        };
    } else {
        btn.innerHTML = "➤";
        btn.title = "Send Message (Enter)";
        btn.onclick = submitPrompt;
    }
}

function scrollToBottom() {
    const container = document.getElementById("chat-container");
    container.scrollTop = container.scrollHeight;
}

// --- Lightweight Offline Markdown Parser ---

function renderMarkdown(md) {
    if (!md) return "";
    
    // 1. Code blocks with copy button
    let html = md.replace(/```([a-zA-Z0-9_\-\+]*)\n([\s\S]*?)```/g, (match, lang, code) => {
        const langStr = lang ? lang.toLowerCase() : "code";
        return `
            <div class="code-block-wrapper">
                <div class="code-header">
                    <span>${escapeHtml(langStr)}</span>
                    <button class="copy-btn" onclick="copyCode(this)">📋 Copy</button>
                </div>
                <pre class="code-content"><code>${escapeHtml(code.trim())}</code></pre>
            </div>
        `;
    });

    // 2. Headings
    html = html.replace(/^### (.*$)/gim, "<h3>$1</h3>");
    html = html.replace(/^## (.*$)/gim, "<h2>$1</h2>");
    html = html.replace(/^# (.*$)/gim, "<h1>$1</h1>");

    // 3. Bold & Italic
    html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*(.*?)\*/g, "<em>$1</em>");

    // 4. Inline code
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

    // 5. Unordered Lists
    html = html.replace(/^\s*[-*]\s+(.*$)/gim, "<li>$1</li>");
    html = html.replace(/(<li>.*<\/li>)/sim, "<ul>$1</ul>");

    // 6. Ordered Lists
    html = html.replace(/^\s*\d+\.\s+(.*$)/gim, "<li>$1</li>");

    // 7. Line breaks to paragraphs
    html = html.split("\n\n").map(p => {
        if (p.startsWith("<h") || p.startsWith("<div") || p.startsWith("<ul") || p.startsWith("<ol")) {
            return p;
        }
        return `<p>${p.replace(/\n/g, "<br>")}</p>`;
    }).join("");

    return html;
}

function copyCode(btn) {
    const pre = btn.closest(".code-block-wrapper").querySelector("code");
    if (pre) {
        navigator.clipboard.writeText(pre.innerText).then(() => {
            const orig = btn.innerHTML;
            btn.innerHTML = "✓ Copied!";
            setTimeout(() => btn.innerHTML = orig, 2000);
        });
    }
}

function showToast(msg, isError = false) {
    console.log(`[Toast] ${msg}`);
}

function escapeHtml(str) {
    if (!str) return "";
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function truncate(str, max) {
    if (!str) return "";
    return str.length > max ? str.substring(0, max) + "..." : str;
}

