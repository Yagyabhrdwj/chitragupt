import os
import sys
import argparse
import asyncio
import logging
from typing import Any

from config.loader import get_settings
from core.agent import ChitraguptAgent
from core.state import AgentMode
from interface.cli import ChitraguptCLI
from interface.display import console


def setup_logging(log_file: str, log_level: str = "INFO"):
    """Sets up file and console log handlers."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chitragupt: Modular, Locally Hosted Autonomous Agentic AI System"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["conversational", "tool_assisted", "autonomous", "research", "coding", "system", "pipeline", "hermes"],
        default=None,
        help="Initial agent operating mode"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to GGUF model file"
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=None,
        help="Number of GPU layers to offload"
    )
    parser.add_argument(
        "--context",
        type=int,
        default=None,
        help="Configured context length"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default=None,
        help="Execute a single instruction and exit"
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        default=False,
        help="Display model chain-of-thought/reasoning live in the console"
    )
    return parser.parse_args()


async def main_async():
    args = parse_args()
    settings = get_settings()

    # Apply command-line overrides
    if args.show_thinking:
        settings.agent.show_thinking = True
    if args.ngl is not None:
        settings.inference.gpu_layers = args.ngl
    if args.context is not None:
        settings.inference.context_length = args.context
    if args.model is not None:
        settings.models.primary = args.model

    setup_logging(settings.logging.log_file, settings.logging.level)
    logging.info("Starting Project Chitragupt...")

    agent = ChitraguptAgent(settings)
    if args.mode:
        agent.set_mode(AgentMode(args.mode))

    console.print("[dim]Initializing Chitragupt agent and local inference backend...[/dim]")
    initialized = agent.initialize()
    if not initialized:
        console.print("[bold red]Failed to initialize local inference engine.[/bold red] Check logs for details.")
        sys.exit(1)

    try:
        if args.prompt:
            console.print(f"[dim]Executing task in [bold]{agent.current_mode.value}[/bold] mode:[/dim] [bold]{args.prompt}[/bold]\n")
            from interface.display import DisplayRenderer
            streamed = {"active": False}

            def on_token(token: str):
                if not streamed["active"]:
                    DisplayRenderer.start_streaming()
                    streamed["active"] = True
                DisplayRenderer.stream_token(token)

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

            result = await agent.execute_task(
                args.prompt,
                status_callback=on_agent_event,
                token_callback=on_token if agent.current_mode == AgentMode.PIPELINE else None
            )

            if streamed["active"]:
                DisplayRenderer.end_streaming()
            else:
                DisplayRenderer.render_response(
                    result.final_response,
                    reasoning=result.reasoning if settings.agent.show_thinking else None
                )

            console.print(
                f"[dim]Completed in {result.total_time}s across {result.iterations} iterations "
                f"({result.tool_calls_executed} tool actions)[/dim]"
            )
        else:
            cli = ChitraguptCLI(agent)
            await cli.run_loop()
    finally:
        agent.shutdown()


def main():
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main_async())
    except (KeyboardInterrupt, SystemExit):
        pass


if __name__ == "__main__":
    main()

