import json
import select
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from recon.ledger import Event, Ledger


class EvaluatorError(Exception):
    pass


class EvaluatorCrashed(EvaluatorError):
    pass


class EvaluatorClient:
    """Runs the evaluator as a child process and calls its tools."""

    def __init__(
        self,
        home: Path,
        snapshot_id: str,
        seed: int,
        run_id: str = "adhoc",
        timeout: float = 60.0,
    ) -> None:
        self.home, self.snapshot_id, self.seed = home, snapshot_id, seed
        self.run_id, self.timeout = run_id, timeout
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 0

    def start(self) -> None:
        command = [sys.executable, "-m", "recon.evaluator.server", "--home", str(self.home)]
        command += ["--snapshot", self.snapshot_id, "--seed", str(self.seed), "--run", self.run_id]
        self._proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def call(self, method: str, **params: Any) -> Any:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise EvaluatorError("evaluator not started")
        self._next_id += 1
        try:
            proc.stdin.write(json.dumps({"id": self._next_id, "method": method, "params": params}))
            proc.stdin.write("\n")
            proc.stdin.flush()
        except BrokenPipeError as exc:
            raise EvaluatorCrashed(f"evaluator exited with code {proc.wait()}") from exc

        ready, _, _ = select.select([proc.stdout], [], [], self.timeout)
        if not ready:
            proc.kill()
            raise EvaluatorCrashed(f"{method} timed out after {self.timeout}s; evaluator stopped")
        line = proc.stdout.readline()
        if not line:
            raise EvaluatorCrashed(f"evaluator exited with code {proc.wait()}")
        response = json.loads(line)
        if "error" in response:
            error = response["error"]
            raise EvaluatorError(f"{method} failed: {error['type']}: {error['message']}")
        return response["result"]

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            with suppress(BrokenPipeError):
                self._proc.stdin.close()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def recorded_call(
    ledger: Ledger,
    run_id: str,
    client: EvaluatorClient,
    tool: str,
    key: str | None = None,
    **params: Any,
) -> Event:
    """Call a tool and record it; the event's seq is the id agents cite."""
    if key is not None and (done := ledger.find(key)) is not None:
        return done
    result = client.call(tool, **params)
    payload = {"tool": tool, "params": params, "result": result}
    return ledger.append(run_id, "tool_call", payload, key=key)
