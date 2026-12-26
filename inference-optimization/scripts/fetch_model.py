"""Download a GGUF model published as an OCI artifact on Docker Hub (verifies sha256).

usage: python fetch_model.py ai/qwen2.5 1.5B-F16 models/qwen2.5-1.5b-f16.gguf
"""
import hashlib
import json
import sys
import urllib.request

REGISTRY = "https://registry-1.docker.io/v2"
ACCEPT = ", ".join([
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


class DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Blobs redirect to a CDN with a signed URL; the registry token must not follow."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.headers.pop("Authorization", None)
        return new


opener = urllib.request.build_opener(DropAuthOnRedirect)


def get(url, headers=None):
    return opener.open(urllib.request.Request(url, headers=headers or {}), timeout=60)


def main(repo, tag, out):
    token = json.load(get("https://auth.docker.io/token?service=registry.docker.io"
                          f"&scope=repository:{repo}:pull"))["token"]
    auth = {"Authorization": f"Bearer {token}"}
    manifest = json.load(get(f"{REGISTRY}/{repo}/manifests/{tag}", {**auth, "Accept": ACCEPT}))
    layer = next(x for x in manifest["layers"] if "gguf" in x["mediaType"])
    digest = hashlib.sha256()
    with get(f"{REGISTRY}/{repo}/blobs/{layer['digest']}", auth) as r, open(out, "wb") as f:
        while chunk := r.read(1 << 22):
            digest.update(chunk)
            f.write(chunk)
    if "sha256:" + digest.hexdigest() != layer["digest"]:
        raise SystemExit("checksum mismatch")
    print(out, layer["size"], layer["digest"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
