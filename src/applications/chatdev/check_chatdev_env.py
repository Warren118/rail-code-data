# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import sys
from pathlib import Path

print("Python:", sys.executable)
print("OPENAI_API_KEY set:", bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("RAIL_OPENAI_API_KEY") or os.environ.get("GPT_API_KEY") or os.environ.get("API_KEY")))
print("BASE_URL:", os.environ.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("API_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "<not set>")
print("RAIL_CHATDEV_MODEL_NAME:", os.environ.get("RAIL_CHATDEV_MODEL_NAME") or "<not set>")
print("RAIL_CHATDEV_MAX_COMPLETION_TOKENS:", os.environ.get("RAIL_CHATDEV_MAX_COMPLETION_TOKENS") or "4096(default)")
try:
    import openai
    print("openai version:", getattr(openai, "__version__", "unknown"))
except Exception as e:
    print("openai import error:", repr(e))
try:
    import tiktoken
    print("tiktoken ok")
except Exception as e:
    print("tiktoken import error:", repr(e))
root = Path.cwd()
print("cwd:", root)
print("run.py exists:", (root / "run.py").exists())
print("Default config exists:", (root / "CompanyConfig" / "Default" / "ChatChainConfig.json").exists())
