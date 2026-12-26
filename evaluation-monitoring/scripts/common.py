import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODELS = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
RESULTS = ROOT / "results"
FILES = {"smollm2-1.7b": "smollm2-1.7b-q4.gguf", "smollm2-360m": "smollm2-360m-q8.gguf", "qwen3-1.7b": "qwen3-1.7b-q4.gguf", "nomic-embed": "nomic-embed.gguf"}

def load(name, threads=4):
    from evalwatch.llm import LocalModel
    return LocalModel(str(MODELS / FILES[name]), name, threads=threads, embedding=name == "nomic-embed")

def data(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text())

def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))
