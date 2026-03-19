"""Launcher that loads env vars from Windows registry and starts the server."""
import os
import subprocess
import sys

# Load ANTHROPIC_API_KEY from Windows registry if not already set
if not os.environ.get("ANTHROPIC_API_KEY"):
    try:
        result = subprocess.run(
            ["powershell", "-Command",
             "[Environment]::GetEnvironmentVariable('ANTHROPIC_API_KEY', 'User')"],
            capture_output=True, text=True
        )
        key = result.stdout.strip()
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    except Exception:
        pass

# Start the server
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
os.chdir(os.path.dirname(__file__))

import uvicorn
from backend.main import app
uvicorn.run(app, host="0.0.0.0", port=8000)
