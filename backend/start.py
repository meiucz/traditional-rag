#!/usr/bin/env python
"""
Simple startup script for the RAG backend.
Run: python start.py
"""
import logging
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging as recommended in DOCUMENT_PARSING_GUIDE.md
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

if __name__ == "__main__":
    current_exe = sys.executable
    venv_exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
    
    # Auto-switch to venv if available, valid, and not already in it
    if os.path.exists(venv_exe) and os.path.abspath(current_exe) != os.path.abspath(venv_exe):
        # Check if venv is actually functional (has uvicorn)
        venv_lib = os.path.join(os.path.dirname(venv_exe), "..", "Lib", "site-packages", "uvicorn")
        if os.path.exists(venv_lib):
            print(f"--- Redirecting to Virtual Environment ---")
            print(f"From: {current_exe}")
            print(f"To:   {venv_exe}")
            os.execv(venv_exe, [venv_exe] + sys.argv)
        else:
            print("--- Virtual Environment found but seems incomplete/broken, using Global Python ---")


    # Environment Check
    print("--- Environment Check ---")
    print(f"Python: {sys.version}")
    print(f"Path: {sys.executable}")
    
    missing = []
    # Check for basic server packages
    for pkg in ["uvicorn", "fastapi", "pydantic"]:

        try:
            # We use importlib to avoid side effects of __import__
            import importlib
            importlib.import_module(pkg)
            print(f"[OK] {pkg} is installed")
        except ImportError:
            # Some packages have different import names (but these match)
            print(f"[MISSING] {pkg} is MISSING")
            missing.append(pkg)
    
    if missing:
        print("\nERROR: Missing dependencies.")
        print("Please run: .\\venv\\Scripts\\python.exe -m pip install -r requirements.txt")
        sys.exit(1)

    print("\nStarting server (reload disabled for stability on 3.14)...")
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
