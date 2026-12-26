"""Download the three GGUF files from Docker Hub's official ai/ namespace and check their digests.

    python scripts/fetch_models.py ~/models
"""
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "llama-3.2-3b": ("ai/llama3.2", "91651317fc958f8e6b4f1414cd71e2529ad335b4a6af9c3add2f5f09c822fba0"),
    "ministral-3-3b": ("ai/ministral3", "9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8"),
    "gemma-3-4b": ("ai/gemma3", "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19"),
}

folder = Path(sys.argv[1]).expanduser()
folder.mkdir(parents=True, exist_ok=True)
for name, (repo, digest) in MODELS.items():
    target = folder / f"{name}.gguf"
    if not target.exists():
        auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        token = json.load(urllib.request.urlopen(auth))["token"]
        subprocess.run(["curl", "-fL", "--retry", "3", "-H", f"Authorization: Bearer {token}", "-o", str(target),
                        f"https://registry-1.docker.io/v2/{repo}/blobs/sha256:{digest}"], check=True)
    with target.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    if found != digest:
        sys.exit(f"{target} has the wrong checksum")
    print(f"{name}: ok")
