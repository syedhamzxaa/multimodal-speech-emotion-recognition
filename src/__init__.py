import os
from pathlib import Path

# Keep downloaded model weights inside the repo folder unless you choose another
# place. This must run before transformers is imported.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".cache" / "hf"))
