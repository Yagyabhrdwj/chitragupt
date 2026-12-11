import os
import sys
import ctypes
import logging
import platform
import winreg
import warnings
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger("chitragupt.gpu_manager")


class DeviceInfo(BaseModel):
    name: str
    vendor: str                         # "nvidia", "intel", "amd", "unknown"
    device_type: str                    # "dedicated", "integrated", "cpu"
    driver_version: Optional[str] = None
    vram_total_mb: float = 0.0
    vram_free_mb: float = 0.0
    cuda_supported: bool = False
    cuda_compute_capability: Optional[str] = None
    is_active_for_inference: bool = False


class GPUManager:
    """
    Hardware discovery and prioritisation manager.
    Explicitly distinguishes dedicated GPUs (e.g. NVIDIA GTX 1650) from integrated GPUs (Intel UHD),
    enforcing CUDA dedicated GPU priority over integrated graphics.
    """

    def __init__(
        self,
        prefer_dedicated: bool = True,
        preferred_vendor: str = "nvidia",
        allow_integrated: bool = False,
        allow_cpu_fallback: bool = True
    ):
        self.prefer_dedicated = prefer_dedicated
        self.preferred_vendor = preferred_vendor.lower()
        self.allow_integrated = allow_integrated
        self.allow_cpu_fallback = allow_cpu_fallback
        
        self.devices: List[DeviceInfo] = []
        self.selected_device: Optional[DeviceInfo] = None
        self.discover_devices()

    def _discover_via_winreg(self) -> List[Dict[str, str]]:
        """Enumerates video display adapters from the Windows Registry."""
        adapters = []
        key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as k:
                num_subkeys = winreg.QueryInfoKey(k)[0]
                for i in range(num_subkeys):
                    sub = winreg.EnumKey(k, i)
                    if sub.isdigit():
                        try:
                            with winreg.OpenKey(k, sub) as sk:
                                desc = winreg.QueryValueEx(sk, "DriverDesc")[0]
                                vendor = winreg.QueryValueEx(sk, "ProviderName")[0]
                                version = winreg.QueryValueEx(sk, "DriverVersion")[0]
                                adapters.append({
                                    "desc": desc,
                                    "vendor": vendor,
                                    "version": version
                                })
                        except Exception:
                            pass
        except Exception as e:
            logger.debug(f"Registry display adapter query failed: {e}")
        return adapters

    def _probe_nvidia_cuda(self) -> Optional[Dict[str, Any]]:
        """Queries the NVIDIA CUDA driver (nvcuda.dll) directly via ctypes."""
        try:
            nvcuda = ctypes.windll.nvcuda
            if nvcuda.cuInit(0) != 0:
                return None
            count = ctypes.c_int()
            nvcuda.cuDeviceGetCount(ctypes.byref(count))
            if count.value == 0:
                return None

            device = ctypes.c_int()
            nvcuda.cuDeviceGet(ctypes.byref(device), 0)

            name_buf = ctypes.create_string_buffer(256)
            nvcuda.cuDeviceGetName(name_buf, 256, device)
            gpu_name = name_buf.value.decode("utf-8", errors="replace")

            major = ctypes.c_int()
            minor = ctypes.c_int()
            nvcuda.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)
            compute_cap = f"{major.value}.{minor.value}"

            total_mem = ctypes.c_size_t()
            nvcuda.cuDeviceTotalMem_v2(ctypes.byref(total_mem), device)
            vram_mb = total_mem.value / (1024 ** 2)

            return {
                "name": gpu_name,
                "compute_capability": compute_cap,
                "vram_mb": vram_mb
            }
        except Exception as e:
            logger.debug(f"Direct CUDA probe error: {e}")
            return None

    def _probe_nvml_vram(self) -> Tuple[float, float, int, int]:
        """Returns (total_mb, free_mb, utilization_pct, temp_c) via NVML."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml
                pynvml.nvmlInit()
                h = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                return (
                    round(mem.total / (1024 ** 2), 1),
                    round(mem.free / (1024 ** 2), 1),
                    util.gpu,
                    temp
                )
        except Exception:
            return (4096.0, 3800.0, 0, 0)

    def discover_devices(self) -> List[DeviceInfo]:
        """Discovers all available compute hardware and populates self.devices."""
        self.devices = []
        reg_adapters = self._discover_via_winreg()
        cuda_info = self._probe_nvidia_cuda()

        for a in reg_adapters:
            name = a["desc"]
            vendor_str = a["vendor"].lower()
            version = a["version"]

            if "nvidia" in vendor_str or "nvidia" in name.lower() or "geforce" in name.lower():
                tot_mb, free_mb, _, _ = self._probe_nvml_vram()
                cc = cuda_info["compute_capability"] if cuda_info else "7.5"
                self.devices.append(DeviceInfo(
                    name=name,
                    vendor="nvidia",
                    device_type="dedicated",
                    driver_version=version,
                    vram_total_mb=tot_mb,
                    vram_free_mb=free_mb,
                    cuda_supported=True,
                    cuda_compute_capability=cc
                ))
            elif "intel" in vendor_str or "intel" in name.lower() or "uhd" in name.lower():
                self.devices.append(DeviceInfo(
                    name=name,
                    vendor="intel",
                    device_type="integrated",
                    driver_version=version,
                    vram_total_mb=128.0,  # Shared system memory
                    vram_free_mb=0.0,
                    cuda_supported=False
                ))
            elif "amd" in vendor_str or "radeon" in name.lower():
                self.devices.append(DeviceInfo(
                    name=name,
                    vendor="amd",
                    device_type="dedicated" if "radeon" in name.lower() and "graphics" not in name.lower() else "integrated",
                    driver_version=version,
                    vram_total_mb=0.0,
                    cuda_supported=False
                ))

        # Always add CPU fallback
        import psutil
        cpu_brand = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or "System CPU"
        phys = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 2
        logi = psutil.cpu_count(logical=True) or phys
        cpu_name = f"{cpu_brand} ({phys}C/{logi}T)"
        self.devices.append(DeviceInfo(
            name=cpu_name,
            vendor="intel",
            device_type="cpu",
            vram_total_mb=round(psutil.virtual_memory().total / (1024 ** 2), 1),
            vram_free_mb=round(psutil.virtual_memory().available / (1024 ** 2), 1),
            cuda_supported=False
        ))

        self.select_optimal_device()
        return self.devices

    def select_optimal_device(self) -> DeviceInfo:
        """
        Applies explicit priority rules:
        1. Dedicated NVIDIA GPU with CUDA
        2. Other Dedicated GPU
        3. Integrated GPU (only if explicitly allowed)
        4. CPU Fallback
        """
        # 1. Search for dedicated NVIDIA GPU (only when dedicated GPU is preferred)
        if self.prefer_dedicated:
            for d in self.devices:
                if d.device_type == "dedicated" and d.vendor == "nvidia" and d.cuda_supported:
                    d.is_active_for_inference = True
                    self.selected_device = d
                    logger.info(f"Priority 1 Selected: {d.name} (Dedicated NVIDIA GPU, CUDA {d.cuda_compute_capability})")
                    return d

        # 2. Search for other dedicated GPU
        if self.prefer_dedicated:
            for d in self.devices:
                if d.device_type == "dedicated":
                    d.is_active_for_inference = True
                    self.selected_device = d
                    logger.info(f"Priority 2 Selected: {d.name} (Dedicated GPU)")
                    return d

        # 3. Integrated GPU (if explicitly allowed)
        if self.allow_integrated:
            for d in self.devices:
                if d.device_type == "integrated":
                    d.is_active_for_inference = True
                    self.selected_device = d
                    logger.warning(f"Priority 3 Selected: {d.name} (Integrated GPU)")
                    return d

        # 4. CPU Fallback
        for d in self.devices:
            if d.device_type == "cpu":
                d.is_active_for_inference = True
                self.selected_device = d
                logger.info(f"Priority 4 Selected: {d.name} (CPU Fallback)")
                return d

        # Default to first device
        self.selected_device = self.devices[0]
        return self.selected_device

    def verify_backend_cuda_execution(self, server_log_path: str) -> Dict[str, Any]:
        """
        Parses the latest llama-server launch block in the execution log to verify
        whether CUDA is genuinely active or CPU-only fallback is running.
        """
        if not os.path.exists(server_log_path):
            return {"verified": False, "cuda_active": False, "reason": "Server log file not found."}

        cuda_detected = False
        cpu_only_mode = False
        warnings_found = []

        try:
            with open(server_log_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            # Inspect only the most recent server launch section
            marker = "--- SERVER STARTED AT"
            last_idx = content.rfind(marker)
            latest_block = content[last_idx:] if last_idx != -1 else content

            for line in latest_block.splitlines():
                lower = line.lower()
                if "-dev none" in lower or "--device none" in lower or "-ngl 0" in lower:
                    cpu_only_mode = True
                if "no usable gpu found" in lower:
                    cpu_only_mode = True
                    warnings_found.append("Backend warning: No usable GPU found, running on CPU/RAM.")
                if not cpu_only_mode and ("ggml_cuda" in lower or "cuda" in lower or "offloaded" in lower):
                    cuda_detected = True
                if "offloaded" in lower and "layers to gpu" in lower:
                    parts = line.split("offloaded")
                    if len(parts) > 1:
                        warnings_found.append(f"Offload status: {parts[1].strip()[:60]}")
        except Exception as e:
            return {"verified": False, "cuda_active": False, "reason": f"Error reading log: {e}"}

        if cpu_only_mode or (self.selected_device and self.selected_device.device_type == "cpu"):
            return {
                "verified": True,
                "cuda_active": False,
                "mode": "cpu",
                "details": warnings_found or ["Running in CPU / System RAM mode (-dev none -ngl 0)."],
                "selected_gpu": self.selected_device.name if self.selected_device else "CPU"
            }

        is_active = cuda_detected and not any("No usable GPU found" in w for w in warnings_found)
        return {
            "verified": is_active,
            "cuda_active": cuda_detected,
            "mode": "cuda" if is_active else "unknown",
            "details": warnings_found,
            "selected_gpu": self.selected_device.name if self.selected_device else "None"
        }
