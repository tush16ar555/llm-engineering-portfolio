"""Start and stop llama-server, and read its memory use from /proc."""
import contextlib
import subprocess
import time
import urllib.error
import urllib.request


def memory_mib(pid):
    """Peak resident memory, plus the current split between private and file-backed pages."""
    fields = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmHWM", "RssAnon", "RssFile"):
                fields[key] = int(value.split()[0]) / 1024
    return {"peak_rss_mib": fields["VmHWM"], "anon_mib": fields["RssAnon"], "file_mib": fields["RssFile"]}


@contextlib.contextmanager
def running(binary, args, port, log_path, timeout=120):
    with open(log_path, "w") as log:
        proc = subprocess.Popen([binary, "--host", "127.0.0.1", "--port", str(port), *args],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}, see {log_path}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except (urllib.error.URLError, OSError):
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError(f"server not healthy after {timeout}s, see {log_path}")
                time.sleep(0.1)
            yield proc
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
