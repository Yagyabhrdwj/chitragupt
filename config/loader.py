import os
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field


class HardwareConfig(BaseModel):
    prefer_dedicated_gpu: bool = True
    preferred_vendor: str = "nvidia"
    preferred_backend: str = "cuda"
    allow_integrated_gpu: bool = False
    allow_cpu_fallback: bool = True
    automatic_device_selection: bool = True


class ModelsConfig(BaseModel):
    directory: str = "models"
    active_model: str = "Qwen3-4B-Q4_K_M.gguf"
    auto_discover: bool = True
    search_subdirectories: bool = True
    search_paths: List[str] = Field(default_factory=lambda: ["models"])

    def get_models_dir_abs(self) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.isabs(self.directory):
            return self.directory
        return os.path.join(base_dir, self.directory)

    def get_resolved_path(self) -> str:
        """Finds active model in models/ directory or search subdirectories."""
        base_models_dir = self.get_models_dir_abs()
        target = self.active_model

        # 1. Direct path check
        if os.path.exists(target):
            return os.path.abspath(target)

        # 2. Check in models_dir and subdirectories recursively
        if os.path.exists(base_models_dir):
            for root, _, files in os.walk(base_models_dir):
                for f in files:
                    if f.lower() == target.lower() or f.lower().endswith(target.lower()):
                        return os.path.abspath(os.path.join(root, f))
                # Fallback to first .gguf found if target not exact
            for root, _, files in os.walk(base_models_dir):
                for f in files:
                    if f.lower().endswith(".gguf"):
                        return os.path.abspath(os.path.join(root, f))

        # Default fallback
        return os.path.join(base_models_dir, "Qwen", target)


class InferenceConfig(BaseModel):
    backend: str = "llama.cpp"
    server_executable: str = "d:\\Code\\Projects\\Chitragupt\\bin\\llama\\llama-server.exe"
    host: str = "127.0.0.1"
    port: int = 8080
    gpu_layers: int = 32
    slots: int = 1
    context_length: int = 4096
    kv_cache_type_k: str = "q8_0"
    kv_cache_type_v: str = "q8_0"
    flash_attention: bool = True
    auto_start_server: bool = True
    health_check_timeout: int = 40
    chat_template: str = "chatml"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class SamplingConfig(BaseModel):
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 2048
    repetition_penalty: float = 1.05


class AgentConfig(BaseModel):
    default_mode: str = "pipeline"
    show_thinking: bool = False
    max_iterations: int = 15
    execution_timeout: int = 600
    step_timeout: int = 60
    max_pipeline_phases: int = 3
    require_plan_for_complex_tasks: bool = True


class SecurityConfig(BaseModel):
    confirm_destructive: bool = True
    allowed_directories: List[str] = Field(default_factory=list)
    restricted_commands: List[str] = Field(default_factory=list)


class MemoryConfig(BaseModel):
    database_path: str = "d:\\Code\\Projects\\Chitragupt\\data\\chitragupt.db"
    max_recent_messages: int = 20
    context_prune_threshold: float = 0.85
    enable_user_learning: bool = True


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_file: str = "d:\\Code\\Projects\\Chitragupt\\logs\\chitragupt.log"
    audit_file: str = "d:\\Code\\Projects\\Chitragupt\\logs\\audit.log"


class Settings(BaseModel):
    app_name: str = "Chitragupt"
    version: str = "1.0.0"
    offline_mode: bool = True
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_settings(config_path: Optional[str] = None) -> Settings:
    """Load configuration from settings.yaml or default paths."""
    if not config_path:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base_dir, "config", "settings.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f) or {}

    return Settings(**raw_data)


_settings: Optional[Settings] = None

def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
