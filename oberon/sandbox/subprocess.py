import subprocess
import tempfile
import os
import shutil
from typing import Any, Optional
import requests
from oberon.sandbox.protocol import ISandbox, SandboxResult


class SubprocessSandbox(ISandbox):
    def __init__(self, workdir: Optional[str] = None):
        self._workdir = workdir or tempfile.mkdtemp(prefix="oberon_sandbox_")

    def exec(self, code, language="python", timeout=30, env=None):
        suffix = ".py" if language == "python" else ".sh"
        f = tempfile.NamedTemporaryFile(suffix=suffix, dir=self._workdir,
                                         delete=False)
        f.write(code.encode())
        f.close()
        try:
            if language == "python":
                cmd = ["python3", f.name]
            else:
                cmd = ["bash", f.name]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
                cwd=self._workdir,
                env={**os.environ, **(env or {})})
            return SandboxResult(
                stdout=proc.stdout, stderr=proc.stderr,
                exit_code=proc.returncode)
        except subprocess.TimeoutExpired:
            return SandboxResult(stdout="", stderr="timeout", exit_code=-1)
        finally:
            try:
                os.unlink(f.name)
            except OSError:
                pass

    def read_file(self, path):
        full = os.path.join(self._workdir, path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"File not found: {path}")
        with open(full, "rb") as f:
            return f.read()

    def write_file(self, path, content):
        full = os.path.join(self._workdir, path)
        os.makedirs(os.path.dirname(full) if os.path.dirname(full) else ".", exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)

    def list_files(self, path="."):
        full = os.path.join(self._workdir, path)
        return os.listdir(full)

    def delete_file(self, path):
        full = os.path.join(self._workdir, path)
        try:
            os.remove(full)
            return True
        except FileNotFoundError:
            return False

    def http_get(self, url, headers=None, timeout=10):
        resp = requests.get(url, headers=headers, timeout=timeout)
        return {"status": resp.status_code, "body": resp.text,
                "headers": dict(resp.headers)}

    def http_post(self, url, body, headers=None, timeout=10):
        resp = requests.post(url, json=body, headers=headers, timeout=timeout)
        return {"status": resp.status_code, "body": resp.text,
                "headers": dict(resp.headers)}

    def destroy(self):
        if os.path.exists(self._workdir):
            shutil.rmtree(self._workdir)