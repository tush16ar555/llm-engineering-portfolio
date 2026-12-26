"""Fetch the circulars from sebi.gov.in and the open models from Docker Hub and Chroma's public bucket."""
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config  # noqa: E402

MINILM = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MINILM_SHA = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"


def get(url, **headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **headers}), timeout=120)


def save(response, path, sha256=None):
    digest, size, part = hashlib.sha256(), 0, path.with_suffix(".part")
    with response, open(part, "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
            digest.update(block)
            size += len(block)
    expected = response.headers.get("Content-Length")
    if (sha256 and digest.hexdigest() != sha256) or (expected and int(expected) != size):
        part.unlink()
        raise SystemExit(f"{path.name}: download incomplete or checksum mismatch")
    part.rename(path)
    print(f"{path.name}: {size / 1e6:.1f} MB")


def main():
    pdfs = config.DATA / "pdf"
    pdfs.mkdir(parents=True, exist_ok=True)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    for d in config.DOCUMENTS.values():
        if not (pdfs / d["file"]).exists():
            save(get(d["url"]), pdfs / d["file"])
    for m in config.SOURCES["models"]:
        if (config.MODELS / m["file"]).exists():
            continue
        auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{m['image']}:pull"
        token = json.load(get(auth))["token"]
        blob = f"https://registry-1.docker.io/v2/{m['image']}/blobs/sha256:{m['sha256']}"
        save(get(blob, Authorization=f"Bearer {token}"), config.MODELS / m["file"], m["sha256"])
    if not (config.MODELS / "minilm").exists():
        data = get(MINILM).read()
        if hashlib.sha256(data).hexdigest() != MINILM_SHA:
            raise SystemExit("MiniLM checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            (config.MODELS / "minilm").mkdir()
            for name in ("model.onnx", "tokenizer.json"):
                (config.MODELS / "minilm" / name).write_bytes(tar.extractfile(f"onnx/{name}").read())


if __name__ == "__main__":
    main()
