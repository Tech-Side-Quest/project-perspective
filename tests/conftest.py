import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PERSPECTIVE_NO_PRELOAD", "1")
import tempfile
os.environ.setdefault("PERSPECTIVE_RUNTIME", tempfile.mkdtemp(prefix="perspective-test-"))
