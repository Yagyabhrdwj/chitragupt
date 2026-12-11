import os
import sys
import time
import asyncio
import logging
import webbrowser
import uvicorn

from config.loader import get_settings
from core.agent import ChitraguptAgent
from interface.web_server import create_app
from interface.display import console

logger = logging.getLogger("chitragupt.web_ui")


def setup_logging(log_file: str, log_level: str = "INFO"):
    """Sets up file and console log handlers."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    )


async def run_web_app(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True):
    """
    Initializes the Chitragupt Agent, starts the local inference backend,
    loads the GGUF model into dedicated GPU memory, warms it up, and launches the web interface.
    """
    settings = get_settings()
    setup_logging(settings.logging.log_file, settings.logging.level)

    console.print("\n[bold cyan]╔══════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║[/bold cyan]   [bold white]CHITRAGUPT (चित्रगुप्त) - Autonomous Agent Web Application[/bold white]   [bold cyan]║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════╝[/bold cyan]\n")

    console.print("[dim][1/4] Initializing Chitragupt Agent & discovering hardware...[/dim]")
    agent = ChitraguptAgent(settings)

    console.print("[dim][2/4] Starting local inference engine and loading model into GPU VRAM...[/dim]")
    initialized = agent.initialize()
    if not initialized:
        console.print("[bold red]Error: Failed to initialize local inference backend.[/bold red]")
        sys.exit(1)

    active_model = agent.get_active_model_info()
    model_name = active_model.filename if active_model else os.path.basename(settings.models.get_resolved_path())
    console.print(f"[bold green]✔[/bold green] Model [yellow]{model_name}[/yellow] loaded on [cyan]NVIDIA CUDA[/cyan]!")

    # Model warm-up in memory
    console.print("[dim][3/4] Warming up model weights and context memory in VRAM...[/dim]")
    try:
        t0 = time.time()
        await agent.engine.chat_completion(
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=2
        )
        console.print(f"[bold green]✔[/bold green] Model warmed and ready in memory ({time.time() - t0:.1f}s)!")
    except Exception as e:
        logger.warning(f"Warmup ping warning: {e}")

    # Create FastAPI app
    app = create_app(agent)

    # Launch browser
    url = f"http://{host}:{port}"
    if open_browser:
        console.print(f"[dim][4/4] Opening Chitragupt web frontend in your browser: [bold underline cyan]{url}[/bold underline cyan][/dim]\n")
        # Give server half a second before launching browser
        asyncio.get_event_loop().call_later(0.8, lambda: webbrowser.open(url))

    config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="warning",
        loop="asyncio"
    )
    server = uvicorn.Server(config)

    console.print(f"[bold green]🚀 Chitragupt Web App is live at: [bold underline cyan]{url}[/bold underline cyan][/bold green]")
    console.print("[dim]Press Ctrl+C in this terminal to shut down the server cleanly.\n[/dim]")

    try:
        await server.serve()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        console.print("\n[dim]Shutting down Chitragupt and freeing compute resources...[/dim]")
        agent.shutdown()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chitragupt Web Application")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on (default 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open default browser")
    args = parser.parse_args()

    # Reconfigure stdout for utf-8 on Windows
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    asyncio.run(run_web_app(host=args.host, port=args.port, open_browser=not args.no_browser))


if __name__ == "__main__":
    main()

