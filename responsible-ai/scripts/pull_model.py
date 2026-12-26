"""Pull a GGUF model that Docker publishes under docker.io/ai and verify its sha256."""
import hashlib, json, sys, urllib.request as u

def pull(repo, tag, dest):
    tok = json.load(u.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
    hdr = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.oci.image.manifest.v1+json"}
    man = json.load(u.urlopen(u.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", headers=hdr)))
    layer = max(man["layers"], key=lambda l: l["size"])  # the weights are the largest layer
    h = hashlib.sha256()
    with u.urlopen(u.Request(f"https://registry-1.docker.io/v2/{repo}/blobs/{layer['digest']}", headers=hdr)) as r, open(dest, "wb") as f:
        while b := r.read(1 << 20):
            h.update(b); f.write(b)
    if "sha256:" + h.hexdigest() != layer["digest"]:
        sys.exit("checksum mismatch")
    print(repo, tag, layer["digest"], layer["size"])

if __name__ == "__main__":
    pull(*sys.argv[1:4])
