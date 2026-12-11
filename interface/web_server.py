import os
import json
import asyncio
import logging
from typing import Dict, Any, Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.agent import ChitraguptAgent
from core.state import AgentMode
from inference.resource_manager import ResourceManager
from config.loader import get_settings

logger = logging.getLogger("chitragupt.web_server")


def create_app(agent: ChitraguptAgent) -> FastAPI:
    """Creates and configures the FastAPI web application for Project Chitragupt."""
    app = FastAPI(title="Chitragupt Web Application", version="1.0.0")
    settings = get_settings()
    res_mgr = ResourceManager()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    static_dir = os.path.join(base_dir, "static")
    templates_dir = os.path.join(base_dir, "templates")

    # Mount static assets
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # --- Pydantic Request Models ---
    class ModeRequest(BaseModel):
        mode: str

    class ModelLoadRequest(BaseModel):
        model_name: str
        gpu_layers: Optional[int] = None

    class SessionCreateRequest(BaseModel):
        title: str = "New Conversation"

    class SessionSwitchRequest(BaseModel):
        session_id: str

    class ChatRequest(BaseModel):
        prompt: str
        mode: Optional[str] = None
        session_id: Optional[str] = None

    class UserPreferenceRequest(BaseModel):
        key: str
        value: str
        category: str = "preference"

    # --- Frontend Route ---
    @app.get("/", response_class=HTMLResponse)
    async def index():
        index_file = os.path.join(templates_dir, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return HTMLResponse("<h2>Chitragupt UI: index.html not found</h2>", status_code=404)

    # --- REST Endpoints ---
    @app.get("/api/status")
    async def get_status():
        active = agent.get_active_model_info()
        model_name = active.filename if active else os.path.basename(settings.models.get_resolved_path())
        return {
            "status": "ready",
            "active_model": model_name,
            "current_mode": agent.current_mode.value,
            "session_id": agent.current_session_id,
            "hardware": {
                "cpu": res_mgr.get_cpu_info(),
                "ram": res_mgr.get_ram_info(),
                "gpu": res_mgr.get_gpu_info()
            }
        }

    @app.get("/api/models")
    async def list_models():
        active = agent.get_active_model_info()
        active_name = active.filename if active else os.path.basename(settings.models.get_resolved_path())
        models = agent.list_models()
        return {
            "active_model": active_name,
            "available_models": [
                {
                    "filename": m.filename,
                    "size_gb": m.size_gb,
                    "architecture": m.architecture,
                    "quantization": m.quantization,
                    "context_length": m.context_length
                }
                for m in models
            ]
        }

    @app.post("/api/models/load")
    async def load_model(req: ModelLoadRequest):
        logger.info(f"Received request to load model: {req.model_name}")
        ok = agent.load_model(req.model_name, gpu_layers=req.gpu_layers)
        if ok:
            return {"success": True, "active_model": req.model_name}
        return {"success": False, "error": f"Failed to load model {req.model_name}"}

    @app.get("/api/sessions")
    async def list_sessions():
        return agent.list_sessions()

    @app.post("/api/sessions/new")
    async def create_session(req: SessionCreateRequest):
        new_id = agent.new_session(title=req.title)
        return {"success": True, "session_id": new_id}

    @app.post("/api/sessions/switch")
    async def switch_session(req: SessionSwitchRequest):
        ok = agent.switch_session(req.session_id)
        return {"success": ok, "session_id": req.session_id}

    @app.get("/api/sessions/{session_id}/messages")
    async def get_session_messages(session_id: str):
        if agent.conversation_memory:
            return agent.conversation_memory.get_messages(session_id, limit=50)
        return []

    @app.get("/api/tasks")
    async def list_tasks():
        return agent.list_tasks(limit=15)

    @app.post("/api/mode")
    async def switch_mode(req: ModeRequest):
        try:
            target_mode = AgentMode(req.mode)
            agent.set_mode(target_mode)
            return {"success": True, "mode": target_mode.value}
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid mode '{req.mode}'")

    @app.get("/api/hardware")
    async def get_hardware():
        return {
            "cpu": res_mgr.get_cpu_info(),
            "ram": res_mgr.get_ram_info(),
            "gpu": res_mgr.get_gpu_info()
        }

    # --- User Learning & Profile Endpoints ---
    @app.get("/api/user/profile")
    async def get_user_profile():
        return {
            "profile": agent.get_user_profile(),
            "domains": agent.get_domain_mastery()
        }

    @app.post("/api/user/preference")
    async def set_user_preference(req: UserPreferenceRequest):
        agent.set_user_preference(req.key, req.value, req.category)
        return {"success": True, "key": req.key, "value": req.value}

    @app.delete("/api/user/preference/{key}")
    async def delete_user_preference(key: str):
        ok = agent.delete_user_preference(key)
        return {"success": ok, "key": key}

    @app.post("/api/user/reset")
    async def reset_user_learning():
        agent.reset_user_learning()
        return {"success": True}

    # --- Real-Time SSE Stream Endpoint ---
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest):
        if not req.prompt:
            raise HTTPException(status_code=400, detail="Prompt is required")

        if req.mode:
            try:
                agent.set_mode(AgentMode(req.mode))
            except ValueError:
                pass

        if req.session_id and req.session_id != agent.current_session_id:
            agent.switch_session(req.session_id)

        queue: asyncio.Queue = asyncio.Queue()

        def on_status_event(event_type: str, data: Any):
            queue.put_nowait({
                "type": "status",
                "event": event_type,
                "data": data
            })

        def on_token_event(token: str):
            queue.put_nowait({
                "type": "token",
                "content": token
            })

        async def run_agent_task():
            try:
                result = await agent.execute_task(
                    req.prompt,
                    status_callback=on_status_event,
                    token_callback=on_token_event
                )
                queue.put_nowait({
                    "type": "done",
                    "final_response": result.final_response,
                    "reasoning": result.reasoning,
                    "iterations": result.iterations,
                    "total_time": result.total_time,
                    "tool_calls_executed": result.tool_calls_executed,
                    "complexity": getattr(result, "complexity", "multi_step"),
                    "verified": getattr(result, "verified", True),
                    "subtasks": getattr(result, "subtasks", [])
                })
            except Exception as e:
                logger.error(f"Error in chat stream: {e}", exc_info=True)
                queue.put_nowait({
                    "type": "error",
                    "error": str(e)
                })
            finally:
                queue.put_nowait(None)  # Sentinel to terminate generator

        # Launch background task
        asyncio.create_task(run_agent_task())

        async def sse_generator():
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )

    return app

