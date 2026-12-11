import os
import subprocess
import time
import logging
from typing import Optional, Dict, Any
import httpx

from config.loader import Settings, get_settings
from inference.resource_manager import ResourceManager
from inference.gpu_manager import GPUManager

logger = logging.getLogger("chitragupt.llama_backend")


class LlamaServerManager:
    """Manages the lifecycle of the local llama-server.exe process."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        resource_manager: Optional[ResourceManager] = None,
        gpu_manager: Optional[GPUManager] = None,
    ):
        self.settings = settings or get_settings()
        self.resource_manager = resource_manager or ResourceManager()
        self.gpu_manager = gpu_manager
        self.process: Optional[subprocess.Popen] = None
        self._log_fp = None
        self.active_runtime_profile: Dict[str, Any] = {}
        self.log_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "logs",
            "llama_server.log"
        )
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def is_running(self) -> bool:
        """Check whether the llama-server subprocess is alive and answering health checks."""
        if self.process is None:
            return False
        if self.process.poll() is not None:
            return False
        
        # Verify via HTTP ping
        try:
            r = httpx.get(f"{self.settings.inference.base_url}/health", timeout=1.0)
            return r.status_code == 200
        except Exception:
            return False

    def _build_runtime_profile(
        self,
        resolved_model: str,
        gpu_layers: Optional[int],
        model_meta: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Resolves a safe CPU/RAM or GPU/Hybrid profile from hardware & model metadata."""
        model_size_gb = (
            model_meta.size_gb
            if model_meta and getattr(model_meta, "size_gb", 0) > 0
            else round(os.path.getsize(resolved_model) / (1024 ** 3), 2)
        )
        total_layers = (
            model_meta.block_count
            if model_meta and getattr(model_meta, "block_count", 0) > 0
            else 36
        )
        head_count_kv = (
            model_meta.head_count_kv
            if model_meta and getattr(model_meta, "head_count_kv", 0) > 0
            else 8
        )

        selected_is_cpu = bool(
            self.gpu_manager
            and self.gpu_manager.selected_device
            and self.gpu_manager.selected_device.device_type == "cpu"
        )
        prefer_gpu = self.settings.hardware.prefer_dedicated_gpu and not selected_is_cpu
        requested_layers = gpu_layers if gpu_layers is not None else self.settings.inference.gpu_layers

        return self.resource_manager.compute_runtime_profile(
            model_size_gb=model_size_gb,
            total_layers=total_layers,
            head_count_kv=head_count_kv,
            requested_context=self.settings.inference.context_length,
            requested_gpu_layers=requested_layers,
            kv_quant=self.settings.inference.kv_cache_type_k,
            flash_attention=self.settings.inference.flash_attention,
            prefer_gpu=prefer_gpu,
            automatic_selection=self.settings.hardware.automatic_device_selection,
        )

    def start(
        self,
        model_path: Optional[str] = None,
        gpu_layers: Optional[int] = None,
        model_meta: Optional[Any] = None,
    ) -> bool:
        """Launch the llama-server.exe process with adaptive RAM/VRAM safety settings."""
        if self.is_running():
            logger.info("Llama server is already running.")
            return True

        resolved_model = model_path or self.settings.models.get_resolved_path()
        if not os.path.exists(resolved_model):
            raise FileNotFoundError(f"Model file does not exist: {resolved_model}")

        exe_path = os.path.abspath(self.settings.inference.server_executable)
        if not os.path.exists(exe_path):
            raise FileNotFoundError(f"llama-server executable does not exist: {exe_path}")

        profile = self._build_runtime_profile(resolved_model, gpu_layers, model_meta=model_meta)
        self.active_runtime_profile = profile

        if not profile.get("ram_feasible", True):
            logger.warning(
                f"Low available RAM ({profile.get('available_ram_mb')} MB) for estimated model+KV footprint "
                f"({profile.get('estimated_ram_mb')} MB). Proceeding with clamped context={profile['context_length']}."
            )

        # Ensure binary directory and CUDA libraries are discoverable in PATH
        env = os.environ.copy()
        exe_dir = os.path.dirname(exe_path)
        cuda_dir = os.path.join(exe_dir, "cuda_v12")

        path_parts = [exe_dir]
        if profile["gpu_layers"] > 0 and os.path.exists(cuda_dir):
            path_parts.append(cuda_dir)
        env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")

        cmd = [
            exe_path,
            "-m", resolved_model,
            "-np", str(self.settings.inference.slots),
            "-c", str(profile["context_length"]),
            "-t", str(profile["threads"]),
            "-tb", str(profile["threads_batch"]),
            "-ctk", profile["kv_cache_type_k"],
            "-ctv", profile["kv_cache_type_v"],
            "-fa", profile["flash_attention"],
            "--port", str(self.settings.inference.port),
            "--host", self.settings.inference.host,
        ]

        if profile["gpu_layers"] == 0:
            # Explicitly isolate from GPU so throttled/absent dGPUs don't hijack host ops
            cmd.extend(["-dev", "none", "-ngl", "0", "--no-op-offload"])
        else:
            cmd.extend(["-ngl", str(profile["gpu_layers"])])
            if profile.get("use_fit"):
                cmd.extend(["-fit", "on", "-fitt", str(profile.get("fit_target_mb", 1024))])

        # Let llama-server use the model's native GGUF Jinja template so reasoning & tool calling work properly.
        # Only pass an explicit chat_template if configured and not 'chatml' override for Qwen3 thinking models.
        show_thinking = getattr(self.settings.agent, "show_thinking", False)
        cmd.extend(["--reasoning", "auto" if show_thinking else "off"])

        logger.info(
            f"Starting LlamaServer ({profile['mode'].upper()}) on {self.settings.inference.base_url} "
            f"with {os.path.basename(resolved_model)} "
            f"(ngl={profile['gpu_layers']}, ctx={profile['context_length']}, threads={profile['threads']})..."
        )
        self._log_fp = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._log_fp.write(f"\n--- SERVER STARTED AT {time.ctime()} ---\n")
        self._log_fp.write("Command: " + " ".join(cmd) + "\n\n")
        self._log_fp.flush()

        self.process = subprocess.Popen(
            cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            cwd=exe_dir,
            env=env,
            text=True
        )

        # Wait for health endpoint to become ready
        timeout = self.settings.inference.health_check_timeout
        start_time = time.time()
        health_url = f"{self.settings.inference.base_url}/health"

        while time.time() - start_time < timeout:
            if self.process.poll() is not None:
                logger.error(f"LlamaServer exited prematurely with code {self.process.returncode}")
                return False
            try:
                resp = httpx.get(health_url, timeout=1.5)
                if resp.status_code == 200:
                    logger.info(f"LlamaServer is ready! (startup time: {time.time() - start_time:.1f}s)")
                    return True
            except Exception:
                pass
            time.sleep(0.5)

        logger.error(f"LlamaServer did not respond within {timeout}s.")
        self.stop()
        return False

    def stop(self) -> None:
        """Gracefully terminate the server process."""
        if self.process:
            logger.info("Stopping LlamaServer...")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("Forcing server process termination...")
                self.process.kill()
            self.process = None

        if self._log_fp and not self._log_fp.closed:
            self._log_fp.close()
            self._log_fp = None

    def restart(self, model_path: Optional[str] = None, gpu_layers: Optional[int] = None) -> bool:
        """Restart the inference server with new configuration."""
        self.stop()
        time.sleep(1)
        return self.start(model_path=model_path, gpu_layers=gpu_layers)

