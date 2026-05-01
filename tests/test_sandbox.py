# tests/test_sandbox.py
import pytest
import os
from oberon.sandbox.protocol import ISandbox, SandboxResult
from oberon.sandbox.subprocess import SubprocessSandbox

class TestSubprocessSandbox:
    def test_exec_bash(self):
        s = SubprocessSandbox()
        result = s.exec("echo hello", language="bash")
        assert result.exit_code == 0
        assert "hello" in result.stdout

    def test_exec_python(self):
        s = SubprocessSandbox()
        result = s.exec("print('world')", language="python")
        assert result.exit_code == 0
        assert "world" in result.stdout

    def test_exec_stderr(self):
        s = SubprocessSandbox()
        result = s.exec("echo err >&2", language="bash")
        assert "err" in result.stderr

    def test_exec_timeout(self):
        s = SubprocessSandbox()
        result = s.exec("sleep 5", language="bash", timeout=1)
        assert result.exit_code == -1
        assert "timeout" in result.stderr.lower()

    def test_write_and_read_file(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("test.txt", b"hello")
        content = s.read_file("test.txt")
        assert content == b"hello"

    def test_read_nonexistent_file(self):
        s = SubprocessSandbox()
        with pytest.raises(FileNotFoundError):
            s.read_file("nonexistent.txt")

    def test_list_files(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("a.txt", b"")
        s.write_file("b.txt", b"")
        files = s.list_files(".")
        assert "a.txt" in files
        assert "b.txt" in files

    def test_delete_file(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("test.txt", b"")
        assert s.delete_file("test.txt") is True
        assert s.delete_file("test.txt") is False

    def test_destroy_cleans_up(self):
        s = SubprocessSandbox()
        workdir = s._workdir
        assert os.path.exists(workdir)
        s.destroy()
        assert not os.path.exists(workdir)

    def test_env_passed_to_exec(self):
        s = SubprocessSandbox()
        result = s.exec("echo $MY_VAR", language="bash", env={"MY_VAR": "oberon"})
        assert "oberon" in result.stdout