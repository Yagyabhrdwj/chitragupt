import os
import logging
from typing import Optional, Callable, Any, List, Dict
from core.orchestrator import AgentOrchestrator, OrchestrationResult
from core.state import AgentMode
from core.executor import ToolExecutor
from tools import create_default_registry
from memory.database import DatabaseManager
from memory.conversation_memory import ConversationMemory
from memory.long_term_memory import LongTermMemory
from memory.working_memory import WorkingMemory
from memory.task_memory import TaskMemory
from memory.user_learner import UserLearner
from inference.engine import InferenceEngine
from inference.llama_backend import LlamaServerManager
from inference.gpu_manager import GPUManager
from inference.resource_manager import ResourceManager
from inference.model_scanner import ModelScanner, GGUFMetadata
from inference.model_manager import ModelManager
from config.loader import Settings, get_settings

logger = logging.getLogger("chitragupt.agent")


class ChitraguptAgent:
    """
    Main Agent coordinator for Project Chitragupt.
    Unifies inference, execution, memory, tools, hardware discovery, and model management.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

        # Hardware and device management
        self.resource_manager = ResourceManager()
        self.gpu_manager = GPUManager(
            prefer_dedicated=self.settings.hardware.prefer_dedicated_gpu,
            preferred_vendor=self.settings.hardware.preferred_vendor,
            allow_integrated=self.settings.hardware.allow_integrated_gpu,
            allow_cpu_fallback=self.settings.hardware.allow_cpu_fallback
        )

        # Model library and discovery
        self.scanner = ModelScanner(
            models_dir=self.settings.models.get_models_dir_abs(),
            additional_search_paths=self.settings.models.search_paths
        )
        self.server_manager = LlamaServerManager(
            self.settings,
            resource_manager=self.resource_manager,
            gpu_manager=self.gpu_manager,
        )
        self.model_manager = ModelManager(
            scanner=self.scanner,
            server_manager=self.server_manager,
            gpu_manager=self.gpu_manager
        )

        self.engine = InferenceEngine(self.settings)
        self.registry = create_default_registry(self.settings)
        self.executor = ToolExecutor(self.registry)
        
        self.db = DatabaseManager(self.settings.memory.database_path)
        self.conversation_memory = ConversationMemory(self.db)
        self.long_term_memory = LongTermMemory(self.db)
        self.working_memory = WorkingMemory()
        self.task_memory = TaskMemory(self.db)
        self.user_learner = UserLearner(self.db, self.long_term_memory)

        self.orchestrator = AgentOrchestrator(
            engine=self.engine,
            registry=self.registry,
            executor=self.executor,
            working_memory=self.working_memory,
            conversation_memory=self.conversation_memory,
            long_term_memory=self.long_term_memory,
            task_memory=self.task_memory,
            user_learner=self.user_learner
        )
        self.current_session_id: Optional[str] = None
        self.current_mode: AgentMode = AgentMode(self.settings.agent.default_mode)
        self.last_reasoning: str = ""

    def initialize(self) -> bool:
        """Discovers models, sets up hardware prioritisation, and starts the backend inference server."""
        # 1. Scan available models
        discovered = self.scanner.scan()
        logger.info(f"Discovered {len(discovered)} GGUF models in library.")

        # 2. Select initial active model (and auto-downsize if configured model won't fit in free RAM)
        resolved_model_path = self.settings.models.get_resolved_path()
        active_meta = self.scanner.find_model(resolved_model_path)

        if self.settings.hardware.automatic_device_selection and discovered:
            ram_info = self.resource_manager.get_ram_info()
            avail_ram_gb = ram_info.get("available_gb", 8.0)
            if active_meta and (active_meta.size_gb * 1.15 + 1.0) > avail_ram_gb:
                fitting = [m for m in discovered.values() if (m.size_gb * 1.15 + 1.0) <= avail_ram_gb]
                if fitting:
                    # Pick the highest-capacity GGUF that safely fits in available RAM
                    best = max(fitting, key=lambda m: m.size_gb)
                    logger.warning(
                        f"Configured model {active_meta.filename} ({active_meta.size_gb} GB) is tight for "
                        f"available RAM ({avail_ram_gb} GB); auto-selecting {best.filename} ({best.size_gb} GB)."
                    )
                    active_meta = best

        if active_meta:
            self.model_manager.active_model = active_meta

        # 3. Start local inference engine if not running
        if not self.server_manager.is_running():
            logger.info("Initializing local inference engine...")
            model_to_load = active_meta.file_path if active_meta else resolved_model_path
            ok = self.server_manager.start(model_path=model_to_load, model_meta=active_meta)
            if not ok:
                logger.error("Failed to start LlamaServer process.")
                return False

            eff_ctx = self.server_manager.active_runtime_profile.get("context_length")
            if eff_ctx:
                self.engine.context_manager.configured_context = eff_ctx

        # 4. Resume previous conversation session if present, else create a new one
        latest = self.conversation_memory.get_latest_session_id()
        if latest:
            self.current_session_id = latest
            logger.info(f"Resumed previous session: {latest}")
        else:
            self.current_session_id = self.conversation_memory.create_session("Interactive Session")
        return True

    def set_mode(self, mode: AgentMode) -> None:
        self.current_mode = mode
        logger.info(f"Agent mode switched to: {mode.value}")

    def list_models(self) -> List[GGUFMetadata]:
        return self.model_manager.list_available_models()

    def load_model(self, name_or_path: str, gpu_layers: Optional[int] = None) -> bool:
        ok = self.model_manager.load_model(name_or_path, gpu_layers=gpu_layers)
        if ok:
            eff_ctx = self.server_manager.active_runtime_profile.get("context_length")
            if eff_ctx:
                self.engine.context_manager.configured_context = eff_ctx
        return ok

    def unload_model(self) -> bool:
        return self.model_manager.unload_model()

    def get_active_model_info(self) -> Optional[GGUFMetadata]:
        return self.model_manager.get_model_info()

    def get_gpu_status(self) -> Dict[str, Any]:
        """Provides verified hardware status, active runtime profile, and execution confirmation."""
        return {
            "selected_device": self.gpu_manager.selected_device.model_dump() if self.gpu_manager.selected_device else None,
            "all_devices": [d.model_dump() for d in self.gpu_manager.devices],
            "runtime_profile": self.server_manager.active_runtime_profile,
            "cuda_verification": self.gpu_manager.verify_backend_cuda_execution(self.server_manager.log_path)
        }

    async def execute_task(
        self,
        instruction: str,
        status_callback: Optional[Callable[[str, Any], None]] = None,
        token_callback: Optional[Callable[[str], None]] = None
    ) -> OrchestrationResult:
        """Runs an autonomous multi-step instruction or conversation turn."""
        result = await self.orchestrator.run(
            user_goal=instruction,
            session_id=self.current_session_id,
            mode=self.current_mode,
            status_callback=status_callback,
            token_callback=token_callback
        )
        self.last_reasoning = result.reasoning
        if result.reasoning:
            logger.info(f"Captured internal reasoning ({len(result.reasoning)} chars) for task {result.task_id}")

        # Continuously learn from this interaction in the background without blocking response
        try:
            import asyncio
            asyncio.create_task(self.user_learner.learn_from_interaction(instruction, result))
        except Exception as e:
            logger.debug(f"Could not launch background user learning: {e}")

        return result

    def get_user_profile(self) -> List[Dict[str, Any]]:
        """Returns learned preferences and profile traits."""
        return self.user_learner.get_profile()

    def get_domain_mastery(self) -> List[Dict[str, Any]]:
        """Returns domain proficiency metrics ordered by experience."""
        return self.user_learner.get_domain_mastery()

    def set_user_preference(self, key: str, value: str, category: str = "preference") -> None:
        """Explicitly sets or overrides a learned user preference."""
        self.user_learner.set_preference(key, value, category)

    def delete_user_preference(self, key: str) -> bool:
        """Deletes a learned preference."""
        return self.user_learner.delete_preference(key)

    def reset_user_learning(self) -> None:
        """Resets all learned user data and domain metrics."""
        self.user_learner.reset()

    def list_tasks(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Returns recent tasks executed across sessions."""
        return self.task_memory.list_recent_tasks(limit=limit)

    def new_session(self, title: str = "Interactive Session") -> str:
        """Starts a fresh conversation session."""
        self.current_session_id = self.conversation_memory.create_session(title)
        logger.info(f"Started new session: {self.current_session_id}")
        return self.current_session_id

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Lists all conversation sessions stored in SQLite."""
        return self.conversation_memory.list_sessions()

    def switch_session(self, session_id: str) -> bool:
        """Switches active session to an existing session."""
        sessions = self.conversation_memory.list_sessions()
        if any(s["id"] == session_id for s in sessions):
            self.current_session_id = session_id
            logger.info(f"Switched to session: {session_id}")
            return True
        return False

    def shutdown(self) -> None:
        """Cleans up processes and connections."""
        logger.info("Shutting down agent...")
        self.server_manager.stop()
