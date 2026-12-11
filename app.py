#!/usr/bin/env python3
"""
Chitragupt (चित्रगुप्त) - Main Web Application Launcher
Runs the local agent web server, loads the GGUF model into GPU memory,
and launches the browser frontend automatically.
"""
import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interface.web_ui import main

if __name__ == "__main__":
    main()

