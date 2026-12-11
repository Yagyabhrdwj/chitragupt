import logging
import psutil
from typing import Dict, Any, Optional

logger = logging.getLogger("chitragupt.resource_manager")

# Try importing NVIDIA management library
HAS_NVML = False
try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        import pynvml
        pynvml.nvmlInit()
        HAS_NVML = True
except Exception as e:
    logger.debug(f"NVML initialization failed: {e}. GPU monitoring will be limited.")


class ResourceManager:
    """Monitors system CPU, RAM, and GPU VRAM to ensure safe inference execution."""

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._nvml_handle = None
        if HAS_NVML:
            try:
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            except Exception as e:
                logger.warning(f"Could not get NVML handle for device {device_index}: {e}")

    def get_cpu_info(self) -> Dict[str, Any]:
        """Return CPU core counts and current utilization."""
        return {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "cpu_percent": psutil.cpu_percent(interval=None)
        }

    def get_ram_info(self) -> Dict[str, Any]:
        """Return system RAM total, available, used, and percent."""
        v = psutil.virtual_memory()
        return {
            "total_gb": round(v.total / (1024 ** 3), 2),
            "available_gb": round(v.available / (1024 ** 3), 2),
            "used_gb": round(v.used / (1024 ** 3), 2),
            "percent": v.percent
        }

    def get_gpu_info(self) -> Optional[Dict[str, Any]]:
        """Return GPU name, VRAM stats, utilization, and temperature."""
        if not HAS_NVML or not self._nvml_handle:
            return None

        try:
            name = pynvml.nvmlDeviceGetName(self._nvml_handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            temp = pynvml.nvmlDeviceGetTemperature(self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU)

            return {
                "name": name,
                "total_vram_mb": round(mem.total / (1024 ** 2), 1),
                "free_vram_mb": round(mem.free / (1024 ** 2), 1),
                "used_vram_mb": round(mem.used / (1024 ** 2), 1),
                "gpu_utilization_pct": util.gpu,
                "vram_utilization_pct": util.memory,
                "temperature_c": temp
            }
        except Exception as e:
            logger.debug(f"Error reading GPU metrics: {e}")
            return None

    def estimate_kv_cache_mb(
        self,
        context_tokens: int,
        kv_quant: str = "q8_0",
        total_layers: int = 36,
        head_count_kv: int = 8,
        head_dim: int = 128,
    ) -> float:
        """Estimates KV cache footprint in MiB for the given context and architecture."""
        layers = max(1, total_layers or 36)
        kv_heads = max(1, head_count_kv or 8)
        elements_per_token = 2 * layers * kv_heads * head_dim
        bytes_per_elem = 1.0625 if kv_quant == "q8_0" else (0.5625 if kv_quant == "q4_0" else 2.0)
        return round((context_tokens * elements_per_token * bytes_per_elem) / (1024 ** 2), 1)

    def recommend_gpu_layers(
        self,
        model_size_gb: float = 3.08,
        total_layers: int = 36,
        context_tokens: int = 4096,
        kv_quant: str = "q8_0",
        head_count_kv: int = 8,
    ) -> int:
        """
        Calculates how many layers can safely be offloaded to GPU without risking OOM
        or WDDM shared-memory spillover, leaving >= 1024 MiB VRAM margin + KV cache.
        """
        gpu = self.get_gpu_info()
        if not gpu:
            return 0  # Fallback to CPU if no GPU detected

        free_mb = gpu["free_vram_mb"]
        kv_mb = self.estimate_kv_cache_mb(
            context_tokens=context_tokens,
            kv_quant=kv_quant,
            total_layers=total_layers,
            head_count_kv=head_count_kv,
        )

        # Keep >= 1024 MiB headroom for CUDA compute buffers, display, and thermal safety
        reserved_headroom_mb = 1024.0 + kv_mb
        usable_vram_mb = max(0.0, free_mb - reserved_headroom_mb)

        layers = max(1, total_layers or 36)
        mb_per_layer = (max(0.1, model_size_gb) * 1024.0) / layers

        calculated_layers = int(usable_vram_mb // mb_per_layer)
        # If very few layers fit (< 4), CPU-only avoids hybrid PCIe transfer overhead
        if calculated_layers < 4:
            recommended = 0
        else:
            recommended = max(0, min(layers, calculated_layers))
        logger.info(
            f"VRAM Free: {free_mb:.1f}MB (KV~{kv_mb:.1f}MB, margin=1024MB) "
            f"-> Recommended GPU offload layers: {recommended}/{layers}"
        )
        return recommended

    def evaluate_context_feasibility(self, context_tokens: int, kv_quant: str = "q8_0") -> Dict[str, Any]:
        """
        Calculates KV cache footprint and verifies whether the requested context length is feasible.
        """
        kv_cache_mb = self.estimate_kv_cache_mb(context_tokens=context_tokens, kv_quant=kv_quant)

        gpu = self.get_gpu_info()
        gpu_ok = False
        if gpu:
            free_mb = gpu["free_vram_mb"]
            gpu_ok = (free_mb > (kv_cache_mb + 400))

        ram = self.get_ram_info()
        ram_ok = (ram["available_gb"] * 1024) > (kv_cache_mb + 1024)

        return {
            "context_tokens": context_tokens,
            "kv_cache_mb": kv_cache_mb,
            "gpu_feasible": gpu_ok,
            "ram_feasible": ram_ok,
            "warning": None if gpu_ok else "Context KV cache may not fit entirely in GPU VRAM; will use CPU fallback or require smaller context."
        }

    def compute_runtime_profile(
        self,
        model_size_gb: float = 2.33,
        total_layers: int = 36,
        head_count_kv: int = 8,
        requested_context: int = 4096,
        requested_gpu_layers: Optional[int] = None,
        kv_quant: str = "q8_0",
        flash_attention: bool = True,
        prefer_gpu: bool = True,
        automatic_selection: bool = True,
    ) -> Dict[str, Any]:
        """
        Builds a crash-safe llama-server execution profile tuned to actual GPU/CPU/RAM hardware.
        Follows Hermes/llama.cpp sizing: account for both model weights and KV cache, leave
        RAM/VRAM safety margins, pin CPU threads to physical cores, and isolate CPU mode via -dev none.
        """
        cpu = self.get_cpu_info()
        ram = self.get_ram_info()
        gpu = self.get_gpu_info() if prefer_gpu else None

        phys_cores = cpu.get("physical_cores") or cpu.get("logical_cores") or 2
        log_cores = cpu.get("logical_cores") or phys_cores
        threads = max(2, min(phys_cores, 8))
        threads_batch = max(threads, min(log_cores, threads + 2))

        available_ram_mb = ram["available_gb"] * 1024.0
        layers = max(1, total_layers or 36)
        eff_kv_quant = kv_quant or "q8_0"

        # Determine safe context ceiling based on available RAM and optional GPU VRAM
        eff_ctx = max(1024, requested_context)
        if automatic_selection:
            if gpu and gpu.get("total_vram_mb", 0) <= 4608:
                # 4GB-class GPUs crash/spill easily above 4096 ctx with 4B models
                eff_ctx = min(eff_ctx, 4096)
            elif not gpu:
                # On CPU-only small PCs, cap default context at 4096 to keep prompt eval responsive
                eff_ctx = min(eff_ctx, 4096)

        # Decide GPU offload vs CPU-only
        if not gpu or requested_gpu_layers == 0:
            gpu_layers = 0
        else:
            safe_layers = self.recommend_gpu_layers(
                model_size_gb=model_size_gb,
                total_layers=layers,
                context_tokens=eff_ctx,
                kv_quant=eff_kv_quant,
                head_count_kv=head_count_kv,
            )
            if automatic_selection:
                gpu_layers = min(requested_gpu_layers, safe_layers) if requested_gpu_layers is not None else safe_layers
            else:
                gpu_layers = requested_gpu_layers if requested_gpu_layers is not None else safe_layers

        # Clamp context length further if system RAM is tight
        ram_headroom_mb = 1536.0
        offload_ratio = (gpu_layers / layers) if gpu_layers > 0 else 0.0
        ram_weights_mb = (model_size_gb * 1024.0) * (1.0 - offload_ratio) * 1.12
        kv_in_ram_mb = 0.0 if gpu_layers >= layers else 1.0

        while eff_ctx > 1024:
            kv_mb = self.estimate_kv_cache_mb(eff_ctx, eff_kv_quant, layers, head_count_kv)
            total_ram_needed = ram_weights_mb + (kv_mb * kv_in_ram_mb) + ram_headroom_mb
            if available_ram_mb >= total_ram_needed:
                break
            eff_ctx = max(1024, eff_ctx // 2)

        final_kv_mb = self.estimate_kv_cache_mb(eff_ctx, eff_kv_quant, layers, head_count_kv)
        ram_feasible = available_ram_mb >= (ram_weights_mb + final_kv_mb * kv_in_ram_mb + 768.0)

        if gpu_layers == 0:
            return {
                "mode": "cpu",
                "device": "none",
                "no_op_offload": True,
                "gpu_layers": 0,
                "context_length": eff_ctx,
                "threads": threads,
                "threads_batch": threads_batch,
                "flash_attention": "on",
                "kv_cache_type_k": eff_kv_quant,
                "kv_cache_type_v": eff_kv_quant,
                "use_fit": False,
                "ram_feasible": ram_feasible,
                "estimated_ram_mb": round(ram_weights_mb + final_kv_mb, 1),
                "available_ram_mb": round(available_ram_mb, 1),
            }

        return {
            "mode": "gpu" if gpu_layers >= layers else "hybrid",
            "device": None,
            "no_op_offload": False,
            "gpu_layers": gpu_layers,
            "context_length": eff_ctx,
            "threads": threads,
            "threads_batch": threads_batch,
            "flash_attention": "auto" if flash_attention else "off",
            "kv_cache_type_k": eff_kv_quant,
            "kv_cache_type_v": eff_kv_quant,
            "use_fit": True,
            "fit_target_mb": 1024,
            "ram_feasible": ram_feasible,
            "estimated_ram_mb": round(ram_weights_mb, 1),
            "available_ram_mb": round(available_ram_mb, 1),
        }
