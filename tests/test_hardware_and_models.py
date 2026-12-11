import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.gpu_manager import GPUManager
from inference.model_scanner import ModelScanner


def test_gpu_prioritisation():
    mgr = GPUManager(prefer_dedicated=True, allow_integrated=False)
    
    # Verify discovery found at least dedicated GPU or CPU
    assert len(mgr.devices) >= 2
    
    device_names = [d.name.lower() for d in mgr.devices]
    assert any("nvidia" in n or "geforce" in n for n in device_names)
    assert any("intel" in n or "uhd" in n for n in device_names)

    # Verify Priority 1 is the dedicated NVIDIA GPU
    active_device = mgr.selected_device
    assert active_device is not None
    assert active_device.vendor == "nvidia"
    assert active_device.device_type == "dedicated"
    assert active_device.cuda_supported is True
    assert active_device.cuda_compute_capability == "7.5"


def test_model_scanner_discovery():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    scanner = ModelScanner(models_dir=models_dir)
    
    discovered = scanner.scan()
    assert len(discovered) >= 2
    
    # Verify metadata extraction for Qwen3-4B-Q6_K
    q6 = scanner.find_model("Qwen3-4B-Q6_K.gguf")
    assert q6 is not None
    assert q6.architecture == "qwen3"
    assert q6.quantization == "Q6_K"
    assert q6.context_length == 40960
    assert q6.block_count == 36
    assert q6.size_gb > 3.0

    # Verify metadata extraction for Qwen3-4B-Q4_K_M
    q4 = scanner.find_model("Qwen3-4B-Q4_K_M.gguf")
    assert q4 is not None
    assert q4.architecture == "qwen3"
    assert q4.quantization == "Q4_K_M"
    assert q4.context_length == 40960
    assert q4.block_count == 36
    assert q4.size_gb > 2.0


def test_cpu_only_runtime_profile_and_ram_clamping(monkeypatch):
    from inference.resource_manager import ResourceManager

    rm = ResourceManager()
    # Simulate a small CPU-only PC with 4 physical cores, 8 threads, and 5.0 GB free RAM
    monkeypatch.setattr(rm, "get_gpu_info", lambda: None)
    monkeypatch.setattr(rm, "get_cpu_info", lambda: {"physical_cores": 4, "logical_cores": 8, "cpu_percent": 10.0})
    monkeypatch.setattr(rm, "get_ram_info", lambda: {"total_gb": 8.0, "available_gb": 5.0, "used_gb": 3.0, "percent": 62.5})

    profile = rm.compute_runtime_profile(
        model_size_gb=2.33,
        total_layers=36,
        head_count_kv=8,
        requested_context=8192,
        requested_gpu_layers=32,
        prefer_gpu=True,
        automatic_selection=True,
    )
    assert profile["mode"] == "cpu"
    assert profile["device"] == "none"
    assert profile["no_op_offload"] is True
    assert profile["gpu_layers"] == 0
    assert profile["threads"] == 4
    assert profile["flash_attention"] == "on"
    assert profile["kv_cache_type_k"] == "q8_0"
    assert profile["context_length"] <= 4096
    assert profile["ram_feasible"] is True

    # Simulate ultra-tight RAM (3.2 GB free): context must clamp down safely
    monkeypatch.setattr(rm, "get_ram_info", lambda: {"total_gb": 4.0, "available_gb": 3.2, "used_gb": 0.8, "percent": 20.0})
    tight_profile = rm.compute_runtime_profile(
        model_size_gb=2.33,
        total_layers=36,
        head_count_kv=8,
        requested_context=4096,
        requested_gpu_layers=32,
        prefer_gpu=False,
        automatic_selection=True,
    )
    assert tight_profile["context_length"] <= 2048


def test_small_dgpu_vram_clamping(monkeypatch):
    from inference.resource_manager import ResourceManager

    rm = ResourceManager()
    # Simulate 4 GB dGPU with 3800 MB free and 12 GB free RAM
    monkeypatch.setattr(
        rm,
        "get_gpu_info",
        lambda: {"name": "GTX 1650", "total_vram_mb": 4096.0, "free_vram_mb": 3800.0, "used_vram_mb": 296.0},
    )
    monkeypatch.setattr(rm, "get_cpu_info", lambda: {"physical_cores": 6, "logical_cores": 12, "cpu_percent": 5.0})
    monkeypatch.setattr(rm, "get_ram_info", lambda: {"total_gb": 16.0, "available_gb": 12.0, "used_gb": 4.0, "percent": 25.0})

    # Oversized Q6_K (3.31 GB) must NOT offload 32+ layers and must cap context <= 4096
    q6_profile = rm.compute_runtime_profile(
        model_size_gb=3.31,
        total_layers=36,
        head_count_kv=8,
        requested_context=8192,
        requested_gpu_layers=32,
        prefer_gpu=True,
        automatic_selection=True,
    )
    assert 0 < q6_profile["gpu_layers"] < 32
    assert q6_profile["context_length"] <= 4096
    assert q6_profile["use_fit"] is True

    # Q4_K_M (2.33 GB) fits within VRAM safety margin
    q4_profile = rm.compute_runtime_profile(
        model_size_gb=2.33,
        total_layers=36,
        head_count_kv=8,
        requested_context=4096,
        requested_gpu_layers=32,
        prefer_gpu=True,
        automatic_selection=True,
    )
    assert q4_profile["gpu_layers"] == 32
    assert q4_profile["context_length"] == 4096


def test_llama_server_cpu_command_isolation(monkeypatch):
    from unittest.mock import MagicMock
    from config.loader import get_settings
    from inference.llama_backend import LlamaServerManager

    settings = get_settings()
    gpu_mgr = MagicMock()
    gpu_mgr.selected_device = MagicMock(device_type="cpu")

    mgr = LlamaServerManager(settings=settings, gpu_manager=gpu_mgr)
    monkeypatch.setattr(mgr.resource_manager, "get_gpu_info", lambda: None)

    captured_cmd = []

    class DummyProc:
        returncode = 0
        def poll(self):
            return None
        def terminate(self):
            pass
        def wait(self, timeout=5):
            pass

    def fake_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return DummyProc()

    monkeypatch.setattr("inference.llama_backend.subprocess.Popen", fake_popen)
    monkeypatch.setattr("inference.llama_backend.httpx.get", lambda *a, **kw: MagicMock(status_code=200))

    model_path = settings.models.get_resolved_path()
    ok = mgr.start(model_path=model_path)
    assert ok is True
    assert "-dev" in captured_cmd
    assert captured_cmd[captured_cmd.index("-dev") + 1] == "none"
    assert "-ngl" in captured_cmd
    assert captured_cmd[captured_cmd.index("-ngl") + 1] == "0"
    assert "--no-op-offload" in captured_cmd
    assert "-t" in captured_cmd
    assert "--reasoning" in captured_cmd
    assert captured_cmd[captured_cmd.index("--reasoning") + 1] == "off"
    mgr.stop()


def test_gpu_manager_cpu_only_preference():
    mgr = GPUManager(prefer_dedicated=False, allow_integrated=False, allow_cpu_fallback=True)
    assert mgr.selected_device is not None
    assert mgr.selected_device.device_type == "cpu"

