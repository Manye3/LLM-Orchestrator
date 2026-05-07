"""Code execution sandbox — runs Python snippets and returns stdout, stderr, exit code.

Failure contract:
- Timeout (>10s): Returns exit_code=-1 with timeout error
- Empty results: Returns status "empty" if no output produced
- Malformed input: Returns status "malformed" if code is not valid Python syntax
"""

from __future__ import annotations
import asyncio
import ast
import tempfile
import os
from src.tools.base import BaseTool, ToolFailureContract


class CodeExecutorTool(BaseTool):
    """Sandboxed Python code execution via subprocess."""

    @property
    def name(self) -> str:
        return "code_executor"

    @property
    def description(self) -> str:
        return (
            "Execute a Python code snippet in a sandboxed environment. "
            "Returns stdout, stderr, and exit code."
        )

    @property
    def failure_contract(self) -> ToolFailureContract:
        return ToolFailureContract(
            on_timeout={
                "status": "timeout",
                "output": {"stdout": "", "stderr": "Execution timed out", "exit_code": -1},
                "error_message": "Code execution timed out after 10 seconds",
            },
            on_empty={
                "status": "empty",
                "output": {"stdout": "", "stderr": "", "exit_code": 0},
                "error_message": "Code produced no output",
            },
            on_malformed={
                "status": "malformed",
                "output": None,
                "error_message": "Invalid Python syntax",
            },
            timeout_seconds=10.0,
            max_retries=2,
        )

    async def _execute(self, input_data: dict) -> dict:
        """Execute Python code.

        Args:
            input_data: {"code": str, "timeout": float (optional)}

        Returns:
            {"stdout": str, "stderr": str, "exit_code": int}
        """
        code = input_data.get("code", "")
        timeout = input_data.get("timeout", self.failure_contract.timeout_seconds)

        # Validate: check it's valid Python syntax
        if not code or not code.strip():
            raise ValueError("Code must be a non-empty string")

        try:
            ast.parse(code)
        except SyntaxError as e:
            raise ValueError(f"Invalid Python syntax: {e}")

        # Block dangerous operations in the sandbox
        dangerous_patterns = ["import os", "import sys", "subprocess", "eval(", "exec(", "__import__"]
        for pattern in dangerous_patterns:
            if pattern in code:
                raise ValueError(
                    f"Security: '{pattern}' is not allowed in the sandbox"
                )

        # Write code to temp file and execute in subprocess
        tmp_dir = tempfile.mkdtemp()
        script_path = os.path.join(tmp_dir, "script.py")

        try:
            with open(script_path, "w") as f:
                f.write(code)

            try:
                proc = await asyncio.create_subprocess_exec(
                    "python", script_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=tmp_dir,
                )
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )

                result = {
                    "stdout": stdout.decode("utf-8", errors="replace").strip(),
                    "stderr": stderr.decode("utf-8", errors="replace").strip(),
                    "exit_code": proc.returncode,
                }

                # Check for empty output
                if not result["stdout"] and not result["stderr"] and result["exit_code"] == 0:
                    raise LookupError("No output produced")

                return result

            except asyncio.TimeoutError:
                proc.kill()
                raise TimeoutError(f"Code execution timed out after {timeout}s")

        finally:
            # Cleanup
            try:
                os.remove(script_path)
                os.rmdir(tmp_dir)
            except OSError:
                pass
