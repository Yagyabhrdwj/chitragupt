import os
import json
import logging
from typing import Dict, Any, List, Optional
from inference.model_scanner import ModelScanner, GGUFMetadata
from inference.llama_backend import LlamaServerManager
from inference.gpu_manager import GPUManager
from config.loader import Settings, get_settings

logger = logging.getLogger("chitragupt.model_manager")


class ModelManager:
    """
    Manages GGUF model library, discovery, dynamic loading, unloading, and switching.
    """

    def __init__(
        self,
        scanner: ModelScanner,
        server_manager: LlamaServerManager,
        gpu_manager: GPUManager,
        state_file: Optional[str] = None
    ):
        self.scanner = scanner
        self.server_manager = server_manager
        self.gpu_manager = gpu_manager
        self.state_file = state_file or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "active_model.json"
        )
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        self.active_model: Optional[GGUFMetadata] = None
        self._load_previous_active_model()

    def _load_previous_active_model(self) -> None:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    path = data.get("file_path")
                    if path and os.path.exists(path):
                        self.active_model = self.scanner.find_model(path)
            except Exception as e:
                logger.debug(f"Could not load previous active model state: {e}")

    def _save_active_model_state(self) -> None:
        if self.active_model:
            try:
                with open(self.state_file, "w", encoding="utf-8") as f:
                    json.dump(self.active_model.model_dump(), f, indent=2)
            except Exception as e:
                logger.debug(f"Failed to save active model state: {e}")

    def list_available_models(self) -> List[GGUFMetadata]:
        """Returns deduplicated list of all discovered models."""
        models = self.scanner.scan()
        # Deduplicate by file_path
        unique: Dict[str, GGUFMetadata] = {}
        for m in models.values():
            unique[m.file_path] = m
        return sorted(list(unique.values()), key=lambda x: x.filename)

    def get_model_info(self, identifier: Optional[str] = None) -> Optional[GGUFMetadata]:
        """Returns metadata for the requested or currently active model."""
        if identifier:
            return self.scanner.find_model(identifier)
        return self.active_model

    def load_model(self, identifier: str, gpu_layers: Optional[int] = None) -> bool:
        """Dynamically loads or switches the active model on the inference backend."""
        meta = self.scanner.find_model(identifier)
        if not meta:
            logger.error(f"Cannot load model '{identifier}': file not found in models library.")
            return False

        logger.info(f"Switching active model to: {meta.filename} ({meta.size_gb} GB, {meta.architecture})")
        
        # Stop existing server if running
        if self.server_manager.is_running():
            self.server_manager.stop()

        # Pass explicit gpu_layers if requested, else let LlamaServerManager + ResourceManager choose safely
        ok = self.server_manager.start(model_path=meta.file_path, gpu_layers=gpu_layers, model_meta=meta)
        if ok:
            self.active_model = meta
            self._save_active_model_state()
            logger.info(f"Model '{meta.filename}' successfully loaded into inference backend.")
            return True
        else:
            logger.error(f"Failed to launch inference backend with model '{meta.filename}'.")
            return False

    def unload_model(self) -> bool:
        """Gracefully unloads the active model from VRAM and RAM."""
        if self.server_manager.is_running():
            self.server_manager.stop()
            self.active_model = None
            if os.path.exists(self.state_file):
                try:
                    os.remove(self.state_file)
                except Exception:
                    pass
            logger.info("Active model unloaded.")
            return True
        return False

