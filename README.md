# Chitragupt (चित्रगुप्त)
### Modular, Locally Hosted Agentic AI System in Python

Chitragupt is a fully autonomous, modular, locally hosted agentic AI application designed for local hardware execution without reliance on cloud APIs. Built from first principles in Python, Chitragupt runs on local GGUF models via llama.cpp with native CUDA acceleration, multi-tier persistent memory, sandboxed tool execution, and dynamic context management.

---

## 1. System Features

- **Local Inference Engine**: Powered by a standalone `llama-server` process with adaptive hardware budgeting (`ResourceManager` + `GPUManager`): runs efficiently on CPU / system RAM (`-dev none -ngl 0`, physical-core threads, `q8_0` KV cache, Flash Attention) or with safe CUDA VRAM-clamped layer offloading and `1024 MiB` headroom on small dGPUs.
- **Autonomous Agent Orchestrator**: Implements a full 12-step ReAct planning and execution cycle with infinite loop detection, step timeouts, and error recovery.
- **Dynamic Tool Registry**:
  - Python execution sandbox (`execute_python`)
  - Controlled PowerShell execution (`execute_powershell`)
  - Filesystem inspection & manipulation (`read_file`, `write_file`, `list_directory`, `search_files`)
  - Web retrieval (`http_request`, `web_search`)
  - Safe algebraic calculation (`calculate_math`)
  - JSON parser & key navigator (`process_json`)
  - Hardware resource telemetry (`get_system_info`)
- **Multi-Tier Memory**:
  - **Working Memory**: In-memory task state, active execution plan, and intermediate tool results.
  - **Conversation Memory**: SQLite-persisted multi-turn chat sessions.
  - **Long-Term Memory**: Persistent store for user preferences, repeated instructions, and project facts.
- **Security & Safety**: Path confinement, dangerous command pattern blocking, and explicit user authorization for destructive operations.
- **Rich Terminal Interface**: Live token streaming, task plan status tables, tool execution cards, and real-time hardware telemetry gauges.

---

## 2. Hardware Profile (Acer Aspire 7 A715-76G)

Chitragupt is tuned specifically for the following hardware envelope:
- **CPU**: Intel Core i5-12450H (8 Cores / 12 Threads)
- **GPU**: NVIDIA GeForce GTX 1650 Mobile (4096 MiB VRAM, GDDR6)
- **RAM**: 16 GB DDR4
- **Models**:
  - Default (Small-PC & 4 GB VRAM safe): `Qwen3-4B-Q4_K_M.gguf` (2.33 GB, 4096 default working context)
  - High-precision (optional): `Qwen3-4B-Q6_K.gguf` (3.08 GB, 36 Layers, auto-clamped on 4 GB VRAM)

---

## 3. Directory Layout

```
d:\Code\Projects\Chitragupt\
├── bin/
│   └── llama/                 # Self-contained llama-server executable & CUDA DLLs
├── config/
│   ├── settings.yaml          # Central YAML configuration
│   └── loader.py              # Pydantic Settings validator
├── core/
│   ├── agent.py               # Top-level Agent coordinator
│   ├── orchestrator.py        # 12-step autonomous execution loop
│   ├── planner.py             # Plan generation & task decomposition
│   ├── executor.py            # Tool argument validation & dispatch
│   └── state.py               # State machine & lifecycle enums
├── inference/
│   ├── engine.py              # OpenAI-compatible HTTP client & streaming parser
│   ├── llama_backend.py       # LlamaServer subprocess manager & health monitor
│   ├── context_manager.py     # Token estimator & sliding window pruner
│   └── resource_manager.py    # Hardware, RAM, and VRAM telemetry
├── tools/
│   ├── registry.py            # Dynamic tool registry with schema generation
│   ├── filesystem_tool.py     # Safe file I/O & recursive tree search
│   ├── python_tool.py         # Subprocess Python execution sandbox
│   ├── powershell_tool.py     # Controlled PowerShell runner
│   ├── web_tool.py            # HTTP requests & DuckDuckGo search
│   └── document_tool.py       # Math parser, JSON navigator & sysinfo
├── memory/
│   ├── database.py            # SQLite schema migrations & connections
│   ├── working_memory.py      # Transient scratchpad & plan tracker
│   ├── conversation_memory.py # Multi-turn chat persistence
│   └── long_term_memory.py    # Key-value fact store
├── security/
│   ├── permissions.py         # Permission levels & user authorization
│   ├── validation.py          # Path confinement & dangerous command blocking
│   └── audit.py               # Audit logger
├── interface/
│   ├── cli.py                 # Interactive Rich terminal CLI
│   └── display.py             # Rich visual formatting & cards
├── data/                      # Persistent SQLite database (chitragupt.db)
├── logs/                      # Server and execution logs
├── requirements.txt           # Pinned dependencies
├── main.py                    # Entrypoint CLI
└── README.md
```

---

## 4. Quick Start

### A. Launch Dynamic Web Application (Recommended for Non-Terminal Users)
Simply run `app.py` or double-click `launch_ui.bat`:
```powershell
d:\Code\Projects\Chitragupt\.venv\Scripts\python.exe app.py
```
Or double-click:
```
launch_ui.bat
```
This automatically:
1. Discovers local GGUF models and computes a crash-safe CPU/RAM or CUDA VRAM execution profile (`ResourceManager`).
2. Spawns `llama-server.exe` either in isolated CPU/system-RAM mode (`-dev none -ngl 0` when no dGPU is present or `--ngl 0` is set) or with safe VRAM-clamped GPU layers.
3. **Puts the model into memory and warms it up immediately.**
4. Launches your default web browser to the modern dashboard at `http://127.0.0.1:7860`.

### B. Run Interactive Terminal CLI
Launch Chitragupt in the terminal:
```powershell
d:\Code\Projects\Chitragupt\.venv\Scripts\python.exe main.py
```

### C. Run Single Instruction Non-Interactively
Execute a specific instruction and exit:
```powershell
d:\Code\Projects\Chitragupt\.venv\Scripts\python.exe main.py -p "Inspect the current directory and list all Python files."
```

### D. CLI Slash Commands
While in the interactive session:
- `/mode <name>`: Switch mode (`pipeline`, `autonomous`, `hermes`, `coding`, `system`, `conversational`).
- `/profile`: View learned user traits, preferences, and progressive domain mastery.
- `/profile add <k> <v>`: Explicitly set a personal coding rule, workflow preference, or guideline.
- `/think` / `/thoughts`: Inspect internal reasoning / deliberations from the last task.
- `/thinking <on|off>`: Toggle live thinking stream visibility.
- `/system status`: View live CPU, RAM, GPU VRAM, and temperature gauges.
- `/memory list`: Inspect long-term facts stored in SQLite.
- `/session list`: Browse and resume persistent past conversation sessions across restarts.
- `/clear`: Reset conversation and working memory.
- `/help`: Show command documentation.
- `/exit`: Terminate Chitragupt cleanly.

