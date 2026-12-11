import time
from typing import List, Dict, Any, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.text import Text
from rich.syntax import Syntax

console = Console()


class DisplayRenderer:
    """Rich terminal renderer for Chitragupt agent visual presentation."""

    @staticmethod
    def render_banner(model_name: str, mode: str, context_len: int, vram_free_mb: Optional[float] = None):
        """Displays startup header banner with active configuration."""
        grid = Table.grid(expand=True)
        grid.add_column(justify="left", ratio=1)
        grid.add_column(justify="right", ratio=1)

        vram_str = f"{vram_free_mb:.0f} MB free" if vram_free_mb is not None else "N/A"
        grid.add_row(
            Text.from_markup("[bold cyan]CHITRAGUPT[/bold cyan] [dim]v1.0.0[/dim] - Autonomous Local AI Agent"),
            Text.from_markup("[green][ACTIVE] Local Inference Active[/green]")
        )
        grid.add_row(
            Text.from_markup(f"[dim]Model:[/dim] [yellow]{model_name}[/yellow] | [dim]Mode:[/dim] [magenta]{mode}[/magenta]"),
            Text.from_markup(f"[dim]Context:[/dim] [bold]{context_len}[/bold] tokens | [dim]VRAM:[/dim] {vram_str}")
        )

        panel = Panel(grid, border_style="blue", padding=(0, 1))
        console.print(panel)

    @staticmethod
    def render_plan(steps: List[str]):
        """Renders the step-by-step task decomposition plan."""
        table = Table(title="[bold yellow]Agent Task Plan[/bold yellow]", border_style="yellow", show_header=True)
        table.add_column("Step", style="dim", width=6)
        table.add_column("Action Description", style="bold white")
        table.add_column("Status", style="green", width=12)

        for i, s in enumerate(steps, 1):
            table.add_row(str(i), s, "Pending")
        console.print(table)

    @staticmethod
    def render_tool_call(name: str, args: Dict[str, Any]):
        """Renders tool call invocation card."""
        args_text = ", ".join(f"[bold]{k}[/bold]={repr(v)}" for k, v in args.items())
        text = Text.from_markup(f"[bold cyan][TOOL][/bold cyan] [yellow]{name}[/yellow]({args_text})")
        console.print(Panel(text, border_style="cyan", padding=(0, 1)))

    @staticmethod
    def render_tool_result(name: str, success: bool, output: str):
        """Renders tool execution result observation."""
        status = "[green]SUCCESS[/green]" if success else "[red]FAILED[/red]"
        preview = output.strip()
        if len(preview) > 300:
            preview = preview[:300] + " ... [truncated]"
        text = Text.from_markup(f"[dim]Tool:[/dim] {name} [{status}]\n[dim]{preview}[/dim]")
        console.print(Panel(text, border_style="green" if success else "red", padding=(0, 1)))

    @staticmethod
    def render_pipeline_plan(steps: List[Dict[str, Any]], phase: int = 1, max_phases: int = 1):
        """Renders planned pipeline steps."""
        if not steps:
            console.print("[dim]No tool steps required for this phase. Proceeding...[/dim]")
            return
        phase_str = f" Phase {phase}" if max_phases > 1 else ""
        table = Table(title=f"[bold yellow][PLAN{phase_str}] Pipeline Execution Plan[/bold yellow]", border_style="yellow", show_header=True)
        table.add_column("Step", style="dim", width=6)
        table.add_column("Tool", style="cyan", width=18)
        table.add_column("Arguments", style="white")
        table.add_column("Purpose", style="dim")

        for i, s in enumerate(steps, 1):
            args_str = ", ".join(f"{k}={repr(v)}" for k, v in s.get("arguments", {}).items())
            table.add_row(str(i), s.get("tool", ""), args_str, s.get("purpose", ""))
        console.print(table)

    @staticmethod
    def render_pipeline_evaluating(phase: int, completed_steps: int):
        """Displays intermediate evaluation status for multi-task workflows."""
        console.print(f"[dim][*] Phase {phase} complete ({completed_steps} actions). Checking if follow-up actions are required...[/dim]")

    @staticmethod
    def render_pipeline_step_executing(step: int, total: int, tool: str, purpose: str):
        """Displays execution notification for a pipeline step."""
        purpose_str = f" - {purpose}" if purpose else ""
        console.print(f"  [dim]>> [{step}/{total}][/dim] Executing [bold cyan]{tool}[/bold cyan]{purpose_str}...")

    @staticmethod
    def render_pipeline_step_result(step: int, tool: str, success: bool, preview: str):
        """Renders the outcome of a batch pipeline step."""
        status = "[green]OK[/green]" if success else "[red]ERR[/red]"
        clean_prev = preview.strip().replace("\n", " ")
        if len(clean_prev) > 100:
            clean_prev = clean_prev[:100] + "..."
        console.print(f"  [dim][*] Step {step}:[/dim] [{status}] [cyan]{tool}[/cyan] -> [dim]{clean_prev}[/dim]")

    @staticmethod
    def render_pipeline_synthesizing(count: int):
        """Notifies user that compilation and synthesis stage has begun."""
        console.print(f"[dim][*] Compiling and synthesizing response from {count} tool observation(s)...[/dim]")

    @staticmethod
    def render_thinking_start():
        """Displays subtle in-progress indicator while agent deliberates in the backend."""
        console.print("[dim italic][Thinking...][/dim italic]")

    @staticmethod
    def render_thinking_finish(length: int = 0):
        """Notifies completion of backend thinking."""
        pass

    @staticmethod
    def render_reasoning_inspection(reasoning: str):
        """Explicitly displays captured internal reasoning upon user request (/think)."""
        if not reasoning or not reasoning.strip():
            console.print("[dim]No internal thinking/reasoning recorded for the last response.[/dim]")
            return
        thought_text = Text(reasoning.strip(), style="italic dim bright_black")
        console.print(Panel(thought_text, title="[bold cyan]Captured Agent Reasoning (Backend Thoughts)[/bold cyan]", border_style="cyan"))

    @staticmethod
    def start_streaming():
        """Prints the response header before live token streaming begins."""
        console.print("\n[bold cyan]Chitragupt:[/bold cyan]")

    @staticmethod
    def stream_token(token: str):
        """Streams a token directly to the console without extra linebreaks."""
        console.print(token, end="", highlight=False)

    @staticmethod
    def end_streaming():
        """Prints a trailing newline after streaming is finished."""
        console.print("\n")

    @staticmethod
    def render_response(content: str, reasoning: Optional[str] = None):
        """Renders final agent response and internal chain-of-thought."""
        if reasoning:
            thought_text = Text(reasoning.strip(), style="italic dim bright_black")
            console.print(Panel(thought_text, title="[dim]Agent Reasoning (<think>)[/dim]", border_style="dim white"))

        if content:
            console.print("\n[bold cyan]Chitragupt:[/bold cyan]")
            console.print(Markdown(content))
            console.print()

    @staticmethod
    def render_hardware_stats(cpu: Dict[str, Any], ram: Dict[str, Any], gpu: Optional[Dict[str, Any]]):
        """Renders hardware monitoring dashboard."""
        table = Table(title="[bold blue]Hardware Monitor[/bold blue]", border_style="blue")
        table.add_column("Component", style="cyan")
        table.add_column("Utilization", style="yellow")
        table.add_column("Memory / Details", style="white")

        table.add_row(
            "CPU",
            f"{cpu.get('cpu_percent', 0)}%",
            f"{cpu.get('logical_cores', 0)} Threads ({cpu.get('physical_cores', 0)} P-Cores)"
        )
        table.add_row(
            "RAM",
            f"{ram.get('percent', 0)}%",
            f"{ram.get('used_gb', 0)} GB used / {ram.get('total_gb', 0)} GB total ({ram.get('available_gb', 0)} GB free)"
        )
        if gpu:
            table.add_row(
                f"GPU ({gpu.get('name', 'NVIDIA')})",
                f"{gpu.get('gpu_utilization_pct', 0)}% (Temp: {gpu.get('temperature_c', 0)}°C)",
                f"VRAM: {gpu.get('used_vram_mb', 0)} MB used / {gpu.get('total_vram_mb', 0)} MB ({gpu.get('free_vram_mb', 0)} MB free)"
            )
        else:
            table.add_row("GPU", "N/A", "Dedicated GPU monitoring not available")

        console.print(table)

