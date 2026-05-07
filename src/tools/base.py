"""Base tool interface with failure contracts and retry logic.

Every tool must define explicit behavior for:
- Timeout: what is returned when execution exceeds time limit
- Empty results: what is returned when no results are found
- Malformed input: what is returned when input doesn't meet expectations

Retry logic: up to 2 retries with modified input, each logged separately.
"""

from __future__ import annotations
import time
import hashlib
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ToolResult(BaseModel):
    """Standardized result from any tool execution."""

    tool_name: str
    status: str = Field(description="success | timeout | empty | malformed | error")
    output: Any = None
    error_message: Optional[str] = None
    latency_ms: float = 0.0
    retry_number: int = 0
    input_hash: str = ""
    output_hash: str = ""


class ToolFailureContract(BaseModel):
    """Defines what a tool returns for each failure mode."""

    on_timeout: dict = Field(
        default_factory=lambda: {"status": "timeout", "output": None, "error_message": "Tool execution timed out"}
    )
    on_empty: dict = Field(
        default_factory=lambda: {"status": "empty", "output": [], "error_message": "No results found"}
    )
    on_malformed: dict = Field(
        default_factory=lambda: {"status": "malformed", "output": None, "error_message": "Input was malformed"}
    )
    timeout_seconds: float = 10.0
    max_retries: int = 2


class BaseTool(ABC):
    """Abstract base class for all tools.

    Subclasses must implement:
    - name: tool identifier
    - description: what the tool does
    - failure_contract: explicit failure behavior
    - _execute: the actual tool logic
    """

    def __init__(self):
        self.call_log: list[ToolResult] = []

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what this tool does."""
        ...

    @property
    @abstractmethod
    def failure_contract(self) -> ToolFailureContract:
        """Explicit failure behavior for each failure mode."""
        ...

    @abstractmethod
    async def _execute(self, input_data: dict) -> dict:
        """Core execution logic. Returns raw output dict.

        Must raise specific exceptions:
        - TimeoutError for timeouts
        - ValueError for malformed input
        - LookupError for empty results
        """
        ...

    def _hash(self, data: Any) -> str:
        """Generate SHA-256 hash for audit trail."""
        return hashlib.sha256(str(data).encode()).hexdigest()[:16]

    async def execute_with_retry(
        self,
        input_data: dict,
        modify_input_fn: Optional[callable] = None,
    ) -> list[ToolResult]:
        """Execute the tool with retry logic.

        Args:
            input_data: The input to the tool.
            modify_input_fn: Optional function to modify input between retries.
                Signature: (input_data, retry_number, last_result) -> modified_input

        Returns:
            List of ToolResult for each attempt (including retries).
        """
        results = []
        current_input = input_data
        contract = self.failure_contract

        for attempt in range(1 + contract.max_retries):
            start_time = time.time()
            input_hash = self._hash(current_input)

            try:
                output = await self._execute(current_input)
                latency = (time.time() - start_time) * 1000

                result = ToolResult(
                    tool_name=self.name,
                    status="success",
                    output=output,
                    latency_ms=round(latency, 2),
                    retry_number=attempt,
                    input_hash=input_hash,
                    output_hash=self._hash(output),
                )

            except TimeoutError:
                latency = (time.time() - start_time) * 1000
                result = ToolResult(
                    tool_name=self.name,
                    status="timeout",
                    output=contract.on_timeout.get("output"),
                    error_message=contract.on_timeout.get("error_message", "Timeout"),
                    latency_ms=round(latency, 2),
                    retry_number=attempt,
                    input_hash=input_hash,
                )

            except ValueError as e:
                latency = (time.time() - start_time) * 1000
                result = ToolResult(
                    tool_name=self.name,
                    status="malformed",
                    output=contract.on_malformed.get("output"),
                    error_message=str(e),
                    latency_ms=round(latency, 2),
                    retry_number=attempt,
                    input_hash=input_hash,
                )

            except LookupError:
                latency = (time.time() - start_time) * 1000
                result = ToolResult(
                    tool_name=self.name,
                    status="empty",
                    output=contract.on_empty.get("output"),
                    error_message=contract.on_empty.get("error_message", "Empty"),
                    latency_ms=round(latency, 2),
                    retry_number=attempt,
                    input_hash=input_hash,
                )

            except Exception as e:
                latency = (time.time() - start_time) * 1000
                result = ToolResult(
                    tool_name=self.name,
                    status="error",
                    error_message=str(e),
                    latency_ms=round(latency, 2),
                    retry_number=attempt,
                    input_hash=input_hash,
                )

            results.append(result)
            self.call_log.append(result)

            logger.info(
                "Tool execution",
                extra={
                    "tool": self.name,
                    "attempt": attempt,
                    "status": result.status,
                    "latency_ms": result.latency_ms,
                    "input_hash": input_hash,
                },
            )

            # If successful, stop retrying
            if result.status == "success":
                break

            # If we have retries left and malformed input won't be fixed, stop
            if result.status == "malformed" and modify_input_fn is None:
                break

            # Modify input for next retry if possible
            if attempt < contract.max_retries and modify_input_fn:
                current_input = modify_input_fn(current_input, attempt, result)
                logger.info(
                    "Retrying tool with modified input",
                    extra={"tool": self.name, "attempt": attempt + 1},
                )

        return results
