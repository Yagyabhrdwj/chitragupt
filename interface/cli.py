import os
import sys
import asyncio
from typing import Any, Optional, List, Dict
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table
from rich.panel import Panel

from core.agent import ChitraguptAgent
from core.state import AgentMode
from interface.display import DisplayRenderer, console
from inference.resource_manager import ResourceManager
from config.loader import get_settings


class ChitraguptCLI:
    """Interactive command-line interface for Project Chitragupt."""

    def __init__(self, agent: ChitraguptAgent):
        self.agent = agent
        self.res_mgr = ResourceManager()
        self.settings = get_settings()

    def print_help(self):
        console.print("""
[bold cyan]Model Management:[/bold cyan]
  [yellow]/model list[/yellow]              List all discovered GGUF models in library
  [yellow]/model load <name>[/yellow]       Dynamically load/switch active model
  [yellow]/model unload[/yellow]            Unload model and free VRAM/RAM
  [yellow]/model info[/yellow]              Inspect metadata of the active model

[bold cyan]Hardware & GPU:[/bold cyan]
  [yellow]/gpu status[/yellow]              Display dedicated GPU, integrated GPU, and CUDA status
  [yellow]/gpu configure[/yellow]           Toggle device selection preferences
  [yellow]/system status[/yellow]           Display real-time CPU, RAM, and GPU hardware gauges

[bold cyan]Context & Memory:[/bold cyan]
  [yellow]/context status[/yellow]          Show context window token utilization and boundaries
  [yellow]/context set <tokens>[/yellow]    Set target working context length (e.g. 4096, 8192)
  [yellow]/memory status[/yellow]           Show working and persistent memory status
  [yellow]/memory list[/yellow]             Inspect all stored long-term facts
  [yellow]/memory add <cat> <k> <v>[/yellow] Add a persistent long-term memory
  [yellow]/memory clear[/yellow]            Reset conversation and working memory
  [yellow]/session list[/yellow]            List past conversation sessions across restarts
  [yellow]/session switch <id>[/yellow]     Resume a specific previous session
  [yellow]/session new [title][/yellow]     Start a clean new conversation session
  [yellow]/tasks list[/yellow]              View recent completed tasks across all sessions

[bold cyan]Tools & Execution:[/bold cyan]
  [yellow]/tools list[/yellow]              List all registered local tools
  [yellow]/tools permissions[/yellow]       Show permission levels for each tool
  [yellow]/mode <name>[/yellow]             Switch operating mode (pipeline, autonomous, hermes, coding, system, conversational)
  [yellow]/agent status[/yellow]            Show current agent lifecycle and session statistics

[bold cyan]Reasoning & Thinking:[/bold cyan]
  [yellow]/think[/yellow] (or [yellow]/thoughts[/yellow])    Inspect captured backend reasoning of the last response
  [yellow]/thinking <on|off>[/yellow]       Toggle live thinking output visibility

[bold cyan]Continuous User Learning:[/bold cyan]
  [yellow]/profile[/yellow] (or [yellow]/learn[/yellow])    View learned user traits, preferences & domain mastery
  [yellow]/profile add <k> <v>[/yellow]    Explicitly set a user preference or guideline
  [yellow]/profile reset[/yellow]          Reset learned user profile & domain mastery

[bold cyan]General:[/bold cyan]
  [yellow]/help[/yellow]                    Show this help guide
  [yellow]/exit[/yellow]                    Quit Chitragupt cleanly
""")

    def handle_command(self, cmd_line: str) -> bool:
        """Processes slash commands. Returns True if handled, False otherwise."""
        parts = cmd_line.strip().split()
        if not parts:
            return True

        cmd = parts[0].lower()
        sub = parts[1].lower() if len(parts) > 1 else ""

        # --- General ---
        if cmd in ["/exit", "/quit", "/q"]:
            console.print("[dim]Shutting down Chitragupt and freeing compute resources...[/dim]")
            self.agent.shutdown()
            sys.exit(0)

        elif cmd == "/help":
            self.print_help()
            return True

        # --- Model Commands ---
        elif cmd == "/model":
            if sub == "list" or not sub:
                models = self.agent.list_models()
                if not models:
                    console.print("[yellow]No GGUF models found in models/ directory.[/yellow]")
                    return True
                
                table = Table(title="[bold yellow]Local GGUF Model Library[/bold yellow]", border_style="yellow")
                table.add_column("Model Filename", style="bold white")
                table.add_column("Arch", style="cyan")
                table.add_column("Quant", style="magenta")
                table.add_column("Context", style="blue")
                table.add_column("Layers", style="dim")
                table.add_column("Size", style="green")
                table.add_column("Status", style="bold")

                active_path = self.agent.model_manager.active_model.file_path if self.agent.model_manager.active_model else ""

                for m in models:
                    is_active = (m.file_path == active_path)
                    status_text = "[green][ACTIVE][/green]" if is_active else "[dim]Available[/dim]"
                    table.add_row(
                        m.filename,
                        m.architecture,
                        m.quantization,
                        f"{m.context_length:,}",
                        str(m.block_count),
                        f"{m.size_gb} GB",
                        status_text
                    )
                console.print(table)
                return True

            elif sub == "load":
                if len(parts) < 3:
                    console.print("[red]Usage: /model load <model_name>[/red]")
                    return True
                target_name = parts[2]
                console.print(f"[dim]Loading model '{target_name}' into inference engine...[/dim]")
                ok = self.agent.load_model(target_name)
                if ok:
                    console.print(f"[bold green]Successfully loaded model:[/bold green] {target_name}")
                else:
                    console.print(f"[bold red]Failed to load model:[/bold red] {target_name}. Use [yellow]/model list[/yellow] to see available models.")
                return True

            elif sub == "unload":
                ok = self.agent.unload_model()
                if ok:
                    console.print("[green]Active model unloaded and VRAM released.[/green]")
                else:
                    console.print("[dim]No model was actively loaded.[/dim]")
                return True

            elif sub == "info":
                active = self.agent.get_active_model_info()
                if not active:
                    console.print("[dim]No model is currently loaded.[/dim]")
                    return True

                table = Table(title=f"[bold yellow]Model Info: {active.model_name}[/bold yellow]", border_style="yellow")
                table.add_column("Attribute", style="cyan")
                table.add_column("Value", style="white")
                table.add_row("Filename", active.filename)
                table.add_row("Architecture", active.architecture)
                table.add_row("Quantization", active.quantization)
                table.add_row("Native Context Length", f"{active.context_length:,} tokens")
                table.add_row("Transformer Layers", str(active.block_count))
                table.add_row("Attention Heads", f"{active.head_count} (KV: {active.head_count_kv})")
                table.add_row("File Size", f"{active.size_gb} GB")
                table.add_row("Full Path", active.file_path)
                console.print(table)
                return True

        # --- GPU & Hardware Commands ---
        elif cmd == "/gpu":
            if sub == "status" or not sub:
                gpu_status = self.agent.get_gpu_status()
                all_devs = gpu_status.get("all_devices", [])
                
                table = Table(title="[bold blue]Compute Device Prioritisation[/bold blue]", border_style="blue")
                table.add_column("Device Name", style="bold white")
                table.add_column("Type", style="cyan")
                table.add_column("Vendor", style="magenta")
                table.add_column("VRAM / Memory", style="green")
                table.add_column("CUDA", style="yellow")
                table.add_column("Status", style="bold")

                for d in all_devs:
                    vram_str = f"{d['vram_total_mb']:.0f} MB" if d.get("vram_total_mb") else "Shared"
                    cuda_str = f"Compute {d.get('cuda_compute_capability', '')}" if d.get("cuda_supported") else "No"
                    status_str = "[green][ACTIVE] (Priority 1)[/green]" if d.get("is_active_for_inference") else "[dim]Standby[/dim]"
                    table.add_row(
                        d["name"],
                        d["device_type"].upper(),
                        d["vendor"].upper(),
                        vram_str,
                        cuda_str,
                        status_str
                    )
                console.print(table)

                # Show CUDA verification
                cuda_ver = gpu_status.get("cuda_verification", {})
                ver_text = "[bold green]VERIFIED ACTIVE[/bold green]" if cuda_ver.get("cuda_active") else "[yellow]UNVERIFIED[/yellow]"
                console.print(f"[dim]CUDA Backend Engine Status:[/dim] {ver_text}")
                for d in cuda_ver.get("details", []):
                    console.print(f"  [dim]- {d}[/dim]")
                return True

            elif sub == "configure":
                hw = self.settings.hardware
                console.print(f"[bold cyan]Current Hardware Configuration:[/bold cyan]")
                console.print(f"- Prefer Dedicated GPU: [bold]{hw.prefer_dedicated_gpu}[/bold]")
                console.print(f"- Preferred Vendor: [bold]{hw.preferred_vendor.upper()}[/bold]")
                console.print(f"- Allow Integrated GPU: [bold]{hw.allow_integrated_gpu}[/bold]")
                console.print(f"- Allow CPU Fallback: [bold]{hw.allow_cpu_fallback}[/bold]")
                return True

        elif cmd == "/system" and sub == "status":
            DisplayRenderer.render_hardware_stats(
                self.res_mgr.get_cpu_info(),
                self.res_mgr.get_ram_info(),
                self.res_mgr.get_gpu_info()
            )
            return True

        elif cmd == "/stats":
            DisplayRenderer.render_hardware_stats(
                self.res_mgr.get_cpu_info(),
                self.res_mgr.get_ram_info(),
                self.res_mgr.get_gpu_info()
            )
            return True

        # --- Context Commands ---
        elif cmd == "/context":
            if sub == "set" and len(parts) >= 3:
                try:
                    new_ctx = int(parts[2])
                    self.settings.inference.context_length = new_ctx
                    self.agent.engine.context_manager.configured_context = new_ctx
                    self.agent.engine.context_manager.actual_server_context = new_ctx
                    self.agent.engine.context_manager.effective_usable_context = int(new_ctx * 0.85)
                    console.print(f"[green]Target context length updated to:[/green] [bold]{new_ctx}[/bold] tokens.")
                except ValueError:
                    console.print("[red]Invalid context length. Must be an integer (e.g. 4096, 8192, 16384).[/red]")
                return True
            else:
                est_tokens = self.agent.engine.context_manager.estimate_tokens(self.agent.working_memory.to_context_prompt())
                metrics = self.agent.engine.context_manager.get_context_metrics(est_tokens)
                console.print(f"[bold cyan]Context Window Status:[/bold cyan]")
                console.print(f"- Configured Target Context: [bold]{metrics['configured_context']}[/bold] tokens")
                console.print(f"- Effective Safe Usable Limit: [bold]{metrics['effective_usable_context']}[/bold] tokens")
                console.print(f"- Model Native Max Context: {metrics['native_model_context']} tokens")
                console.print(f"- Current Scratchpad Footprint: ~{metrics['current_tokens']} tokens")
                return True

        # --- Memory Commands ---
        elif cmd == "/memory":
            if sub == "status" or not sub:
                facts = self.agent.long_term_memory.list_facts()
                msgs = self.agent.conversation_memory.get_messages(self.agent.current_session_id) if self.agent.current_session_id else []
                console.print(f"[bold cyan]Memory System Status:[/bold cyan]")
                console.print(f"- Active Session: [yellow]{self.agent.current_session_id}[/yellow] ({len(msgs)} messages in SQLite)")
                console.print(f"- Persistent Long-Term Facts: [bold]{len(facts)}[/bold] stored")
                console.print(f"- Working Memory Iterations: {self.agent.working_memory.iteration_count}")
                return True

            elif sub == "list":
                facts = self.agent.long_term_memory.list_facts()
                if not facts:
                    console.print("[dim]No persistent long-term memories stored yet. Add with: /memory add <cat> <key> <val>[/dim]")
                else:
                    table = Table(title="[bold yellow]Long-Term Memory Facts[/bold yellow]", border_style="yellow")
                    table.add_column("Category", style="cyan")
                    table.add_column("Key", style="bold white")
                    table.add_column("Value", style="green")
                    for f in facts:
                        table.add_row(f["category"], f["key"], f["value"])
                    console.print(table)
                return True

            elif sub == "add" and len(parts) >= 5:
                cat, key = parts[2], parts[3]
                val = " ".join(parts[4:])
                self.agent.long_term_memory.store_fact(cat, key, val)
                console.print(f"[green]Stored persistent memory:[/green] [{cat}] {key} = {val}")
                return True

            elif sub == "clear":
                if self.agent.current_session_id:
                    self.agent.conversation_memory.clear_session(self.agent.current_session_id)
                    self.agent.current_session_id = self.agent.conversation_memory.create_session("Interactive Session")
                self.agent.working_memory.reset()
                console.print("[green]Conversation and working memory cleared.[/green]")
                return True

        # --- Tools Commands ---
        elif cmd == "/tools":
            if sub == "permissions":
                table = Table(title="[bold yellow]Tool Security Permissions[/bold yellow]", border_style="yellow")
                table.add_column("Tool Name", style="bold white")
                table.add_column("Permission Level", style="cyan")
                table.add_column("Timeout", style="magenta")
                table.add_column("Description", style="dim")

                for name in self.agent.registry.list_tool_names():
                    t = self.agent.registry.get(name)
                    if t:
                        lvl_style = "green" if t.permission_level.value == "safe" else ("yellow" if t.permission_level.value == "workspace_write" else "red")
                        table.add_row(
                            t.name,
                            f"[{lvl_style}]{t.permission_level.value.upper()}[/{lvl_style}]",
                            f"{t.timeout}s",
                            t.description[:60]
                        )
                console.print(table)
                return True
            else:
                table = Table(title="[bold cyan]Registered Local Tools[/bold cyan]", border_style="cyan")
                table.add_column("Tool Name", style="bold white")
                table.add_column("Description", style="white")

                for name in self.agent.registry.list_tool_names():
                    t = self.agent.registry.get(name)
                    if t:
                        table.add_row(t.name, t.description)
                console.print(table)
                return True

        # --- Mode & Agent Status ---
        elif cmd == "/mode":
            if sub:
                try:
                    target_mode = AgentMode(sub)
                    self.agent.set_mode(target_mode)
                    console.print(f"[green]Switched agent mode to:[/green] [bold magenta]{target_mode.value}[/bold magenta]")
                except ValueError:
                    valid_modes = ", ".join([m.value for m in AgentMode])
                    console.print(f"[red]Unknown mode '{sub}'.[/red] Valid modes: {valid_modes}")
            else:
                console.print(f"Current mode: [bold magenta]{self.agent.current_mode.value}[/bold magenta]")
            return True

        elif cmd == "/agent" and sub == "status":
            console.print(f"[bold cyan]Agent Status:[/bold cyan]")
            console.print(f"- Operating Mode: [magenta]{self.agent.current_mode.value}[/magenta]")
            console.print(f"- Active Session ID: [yellow]{self.agent.current_session_id}[/yellow]")
            console.print(f"- Offline Mode: [bold green]{self.settings.offline_mode}[/bold green]")
            console.print(f"- Max Autonomous Iterations: {self.settings.agent.max_iterations}")
            console.print(f"- Execution Timeout: {self.settings.agent.execution_timeout}s")
            return True

        elif cmd == "/session":
            if sub == "list" or not sub:
                sessions = self.agent.list_sessions()
                if not sessions:
                    console.print("[dim]No sessions found in SQLite database.[/dim]")
                else:
                    table = Table(title="[bold yellow]Saved Conversation Sessions[/bold yellow]", border_style="yellow")
                    table.add_column("Session ID", style="bold cyan")
                    table.add_column("Title", style="white")
                    table.add_column("Last Active", style="dim")
                    table.add_column("Status", style="green")
                    for s in sessions:
                        is_curr = (s["id"] == self.agent.current_session_id)
                        status = "[green][ACTIVE][/green]" if is_curr else "[dim]Saved[/dim]"
                        table.add_row(s["id"], s["title"], str(s.get("updated_at") or s["created_at"])[:19], status)
                    console.print(table)
                return True
            elif sub == "new":
                title = " ".join(parts[2:]) if len(parts) > 2 else "Interactive Session"
                new_id = self.agent.new_session(title=title)
                console.print(f"[green]Started new session:[/green] [bold yellow]{new_id}[/bold yellow] ({title})")
                return True
            elif sub == "switch" and len(parts) >= 3:
                target_id = parts[2]
                if self.agent.switch_session(target_id):
                    msgs = self.agent.conversation_memory.get_messages(target_id)
                    console.print(f"[green]Switched to session [bold yellow]{target_id}[/bold yellow] ({len(msgs)} messages restored).[/green]")
                else:
                    console.print(f"[red]Session '{target_id}' not found in SQLite database.[/red]")
                return True

        elif cmd == "/tasks":
            tasks = self.agent.list_tasks(limit=10)
            if not tasks:
                console.print("[dim]No past tasks recorded in persistent database yet.[/dim]")
            else:
                table = Table(title="[bold yellow]Recent Persistent Task History[/bold yellow]", border_style="yellow")
                table.add_column("ID", style="dim")
                table.add_column("Goal / Objective", style="bold white")
                table.add_column("Status", style="cyan")
                table.add_column("Completed At", style="green")
                for t in tasks:
                    status_color = "green" if t["status"] == "completed" else "yellow"
                    table.add_row(
                        str(t["id"]),
                        t["task_goal"][:60],
                        f"[{status_color}]{t['status'].upper()}[/{status_color}]",
                        str(t.get("completed_at") or t["created_at"])[:19]
                    )
                console.print(table)
            return True

        elif cmd == "/clear":
            if self.agent.current_session_id:
                self.agent.conversation_memory.clear_session(self.agent.current_session_id)
                self.agent.current_session_id = self.agent.conversation_memory.create_session("Interactive Session")
            self.agent.working_memory.reset()
            console.print("[green]Conversation and working memory cleared.[/green]")
            return True

        elif cmd in ["/think", "/thoughts"]:
            DisplayRenderer.render_reasoning_inspection(self.agent.last_reasoning)
            return True

        elif cmd == "/thinking":
            if sub in ["on", "true", "1", "show"]:
                self.settings.agent.show_thinking = True
                console.print("[green]Live thinking display is now [bold]ON[/bold].[/green]")
            elif sub in ["off", "false", "0", "hide"]:
                self.settings.agent.show_thinking = False
                console.print("[green]Live thinking display is now [bold]OFF[/bold] (hidden in backend).[/green]")
            else:
                curr = "ON" if self.settings.agent.show_thinking else "OFF"
                console.print(f"Live thinking display is currently: [bold magenta]{curr}[/bold magenta] (use '/thinking on' or '/thinking off')")
            return True

        elif cmd in ["/profile", "/learn", "/learning"]:
            if sub == "add" and len(parts) >= 4:
                pref_key = parts[2]
                pref_val = " ".join(parts[3:])
                self.agent.set_user_preference(pref_key, pref_val, "explicit_rule")
                console.print(f"[green]Added user preference:[/green] [bold yellow]{pref_key}[/bold yellow] = {pref_val}")
                return True
            elif sub == "reset":
                self.agent.reset_user_learning()
                console.print("[green]Learned user profile and domain metrics reset.[/green]")
                return True
            else:
                domains = self.agent.get_domain_mastery()
                profile = self.agent.get_user_profile()

                if domains:
                    d_table = Table(title="[bold yellow]Progressive Domain Mastery & Experience[/bold yellow]", border_style="yellow")
                    d_table.add_column("Domain / Technical Field", style="bold cyan")
                    d_table.add_column("Mastery", style="bold magenta")
                    d_table.add_column("Tasks", style="white")
                    d_table.add_column("Proficiency", style="green")
                    d_table.add_column("Last Active", style="dim")
                    for d in domains:
                        level_names = ["Novice", "Practitioner", "Proficient", "Advanced", "Master"]
                        level_str = level_names[min(d["mastery_level"] - 1, 4)]
                        d_table.add_row(
                            d["domain_label"],
                            f"Lvl {d['mastery_level']} ({level_str})",
                            f"{d['interaction_count']} tasks ({d['success_count']} OK)",
                            f"{d['proficiency_pct']}%",
                            str(d.get("last_used") or "")[:19]
                        )
                    console.print(d_table)

                if profile:
                    p_table = Table(title="[bold cyan]Learned User Preferences & Habits[/bold cyan]", border_style="cyan")
                    p_table.add_column("Category", style="dim")
                    p_table.add_column("Trait / Key", style="bold white")
                    p_table.add_column("Learned Value / Guideline", style="yellow")
                    for p in profile:
                        p_table.add_row(p.get("category", "preference"), p["key"], p["value"])
                    console.print(p_table)

                if not domains and not profile:
                    console.print("[dim]No user profile traits recorded yet. Chat or run tasks to begin learning![/dim]")

                return True

        return False

    async def run_loop(self):
        """Main interactive agent loop."""
        active = self.agent.get_active_model_info()
        model_name = active.filename if active else os.path.basename(self.settings.models.get_resolved_path())
        gpu_info = self.res_mgr.get_gpu_info()
        vram_free = gpu_info["free_vram_mb"] if gpu_info else None
        
        DisplayRenderer.render_banner(
            model_name=model_name,
            mode=self.agent.current_mode.value,
            context_len=self.settings.inference.context_length,
            vram_free_mb=vram_free
        )
        console.print("[dim]Type your objective or question. Use [bold]/help[/bold] for commands.[/dim]\n")

        # Status callback for live updates
        def on_agent_event(event_type: str, data: Any):
            if event_type == "plan_created":
                DisplayRenderer.render_plan(data.get("steps", []))
            elif event_type == "tool_executing":
                DisplayRenderer.render_tool_call(data.get("name", ""), data.get("arguments", {}))
            elif event_type == "tool_completed":
                DisplayRenderer.render_tool_result(data.get("name", ""), data.get("success", False), data.get("output", ""))
            elif event_type == "pipeline_plan_created":
                DisplayRenderer.render_pipeline_plan(
                    data.get("steps", []),
                    phase=data.get("phase", 1),
                    max_phases=data.get("max_phases", 1)
                )
            elif event_type == "pipeline_evaluating_next_phase":
                DisplayRenderer.render_pipeline_evaluating(
                    data.get("current_phase", 1),
                    data.get("completed_steps", 0)
                )
            elif event_type == "pipeline_step_executing":
                DisplayRenderer.render_pipeline_step_executing(
                    data.get("step", 1),
                    data.get("total", 1),
                    data.get("tool", ""),
                    data.get("purpose", "")
                )
            elif event_type == "pipeline_step_completed":
                DisplayRenderer.render_pipeline_step_result(
                    data.get("step", 1),
                    data.get("tool", ""),
                    data.get("success", False),
                    data.get("output_preview", "")
                )
            elif event_type == "pipeline_synthesizing":
                DisplayRenderer.render_pipeline_synthesizing(data.get("step_count", 0))
            elif event_type == "thinking_started":
                DisplayRenderer.render_thinking_start()
            elif event_type == "thinking_finished":
                DisplayRenderer.render_thinking_finish(data.get("length", 0))

        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]User[/bold cyan]").strip()
                if not user_input:
                    continue

                if user_input.startswith("/"):
                    if self.handle_command(user_input):
                        continue

                # Run multi-step agent task
                console.print(f"[dim]Agent analyzing and executing in [bold]{self.agent.current_mode.value}[/bold] mode...[/dim]")
                
                streamed = {"active": False}

                def on_token(token: str):
                    if not streamed["active"]:
                        DisplayRenderer.start_streaming()
                        streamed["active"] = True
                    DisplayRenderer.stream_token(token)

                result = await self.agent.execute_task(
                    user_input,
                    status_callback=on_agent_event,
                    token_callback=on_token if self.agent.current_mode == AgentMode.PIPELINE else None
                )

                if streamed["active"]:
                    DisplayRenderer.end_streaming()
                else:
                    DisplayRenderer.render_response(
                        result.final_response,
                        reasoning=result.reasoning if self.settings.agent.show_thinking else None
                    )

                console.print(
                    f"[dim]Completed in {result.total_time}s across {result.iterations} iterations "
                    f"({result.tool_calls_executed} tool actions)[/dim]"
                )

            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Received interrupt. Exiting...[/dim]")
                self.agent.shutdown()
                break
            except Exception as e:
                console.print(f"[bold red]Unexpected Error:[/bold red] {e}")
