"""OpenHands App Server REST API client.

Based on the verified API endpoints from app_conversation_router.py:
- POST   /api/v1/app-conversations                     → start conversation
- GET    /api/v1/app-conversations/start-tasks?ids=...  → poll start task
- GET    /api/v1/app-conversations?ids=...              → get conversation
- GET    /api/v1/app-conversations/{id}/download        → download trajectory ZIP
- DELETE /api/v1/app-conversations/{id}                 → delete conversation
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    """Outcome of a single task run."""

    success: bool
    conversation_id: str | None = None
    error: str | None = None
    zip_bytes: bytes | None = None
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class OpenHandsClient:
    """Synchronous REST client for OpenHands App Server."""

    def __init__(self, base_url: str, session_api_key: str):
        self.base_url = base_url.rstrip("/")
        self.session_api_key = session_api_key
        self._headers: dict[str, str] = {}
        if session_api_key:
            self._headers["X-Session-API-Key"] = session_api_key
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=self._headers,
            timeout=30.0,
        )

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------
    # Conversation Lifecycle
    # ------------------------------------------------------------------

    def create_conversation(
        self,
        initial_message: str,
        system_message_suffix: str,
        llm_model: str,
        llm_base_url: str,
        llm_api_key: str,
        workspace_mount_path: str,
        agent_type: str = "default",
        trigger: str = "automation",
        secrets: dict[str, str] | None = None,
        title: str | None = None,
    ) -> str:
        """Start a new conversation. Returns the start_task_id.

        Maps to POST /api/v1/app-conversations with AppConversationStartRequest body.
        """
        body: dict[str, Any] = {
            "initial_message": {
                "role": "user",
                "content": [{"type": "text", "text": initial_message}],
            },
            "system_message_suffix": system_message_suffix,
            "llm_model": llm_model,
            "llm_base_url": llm_base_url,
            "llm_api_key": llm_api_key,
            "workspace_mount_path": workspace_mount_path,
            "workspace_container_path": "/workspace",
            "workspace_mount_mode": "rw",
            "agent_type": agent_type,
            "trigger": trigger,
        }
        if secrets:
            body["secrets"] = secrets
        if title:
            body["title"] = title

        resp = self._client.post("/api/v1/app-conversations", json=body)
        resp.raise_for_status()
        data = resp.json()
        return data["id"]

    def poll_start_task(self, start_task_id: str) -> dict[str, Any]:
        """Poll a start task by id. Returns the raw JSON dict."""
        resp = self._client.get(
            "/api/v1/app-conversations/start-tasks",
            params={"ids": start_task_id},
        )
        resp.raise_for_status()
        items = resp.json()
        # The batch endpoint returns a list; we get the first item.
        if isinstance(items, list) and len(items) > 0:
            item = items[0]
            return item if item is not None else {}
        return {}

    def wait_for_conversation_ready(
        self,
        start_task_id: str,
        poll_interval: float = 5.0,
        timeout: float = 300.0,
    ) -> str:
        """Block-poll until the conversation is READY. Returns conversation_id.

        Raises TimeoutError if the task doesn't reach READY in time.
        Raises RuntimeError if the task reaches ERROR state.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            task = self.poll_start_task(start_task_id)
            status = task.get("status", "WORKING")

            if status == "READY":
                conv_id = task.get("app_conversation_id")
                if not conv_id:
                    raise RuntimeError(
                        f"Start task {start_task_id} is READY but has no conversation_id"
                    )
                logger.info(f"Conversation ready: {conv_id}")
                return conv_id

            if status == "ERROR":
                detail = task.get("detail", "unknown error")
                raise RuntimeError(
                    f"Start task {start_task_id} failed: {detail}"
                )

            # Still in progress (WORKING, WAITING_FOR_SANDBOX, etc.)
            logger.debug(f"Start task {start_task_id}: status={status}")
            time.sleep(poll_interval)

        raise TimeoutError(
            f"Start task {start_task_id} did not become READY within {timeout}s"
        )

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Get conversation details via GET /api/v1/app-conversations?ids={id}."""
        resp = self._client.get(
            "/api/v1/app-conversations",
            params={"ids": conversation_id},
        )
        resp.raise_for_status()
        items = resp.json()
        if isinstance(items, list) and len(items) > 0:
            return items[0] or {}
        return {}

    def wait_for_completion(
        self,
        conversation_id: str,
        poll_interval: float = 10.0,
        timeout: float = 1800.0,
    ) -> RunResult:
        """Poll until the conversation's execution_status reaches FINISHED."""
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            conv = self.get_conversation(conversation_id)
            exec_status = conv.get("execution_status")
            sandbox_status = conv.get("sandbox_status", "")

            if exec_status == "FINISHED":
                logger.info(f"Conversation {conversation_id} finished.")
                return RunResult(success=True, conversation_id=conversation_id)

            if sandbox_status == "ERROR":
                return RunResult(
                    success=False,
                    conversation_id=conversation_id,
                    error=f"Sandbox entered ERROR state",
                )

            time.sleep(poll_interval)

        return RunResult(
            success=False,
            conversation_id=conversation_id,
            error=f"Timed out after {timeout}s waiting for completion",
        )

    def download_trajectory(self, conversation_id: str) -> bytes:
        """Download conversation trajectory as ZIP bytes."""
        resp = self._client.get(
            f"/api/v1/app-conversations/{conversation_id}/download",
        )
        resp.raise_for_status()
        return resp.content

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and clean up sandbox if not shared."""
        resp = self._client.delete(
            f"/api/v1/app-conversations/{conversation_id}",
        )
        resp.raise_for_status()
        logger.info(f"Deleted conversation {conversation_id}")

    # ------------------------------------------------------------------
    # End-to-End
    # ------------------------------------------------------------------

    def run_task(
        self,
        initial_message: str,
        system_message_suffix: str,
        llm_model: str,
        llm_base_url: str,
        llm_api_key: str,
        workspace_mount_path: str,
        title: str | None = None,
        poll_interval_start: float = 5.0,
        timeout_start: float = 300.0,
        poll_interval_completion: float = 10.0,
        timeout_completion: float = 1800.0,
    ) -> RunResult:
        """End-to-end: create → wait_ready → monitor → download → delete.

        Returns a RunResult with zip_bytes on success.
        """
        t0 = time.monotonic()
        start_task_id: str | None = None
        conv_id: str | None = None

        try:
            # 1. Create conversation
            secrets = {
                "PIPELINE_API_BASE": llm_base_url,
                "PIPELINE_API_KEY": llm_api_key,
            }
            start_task_id = self.create_conversation(
                initial_message=initial_message,
                system_message_suffix=system_message_suffix,
                llm_model=llm_model,
                llm_base_url=llm_base_url,
                llm_api_key=llm_api_key,
                workspace_mount_path=workspace_mount_path,
                secrets=secrets,
                title=title,
            )
            logger.info(f"Created conversation (start_task={start_task_id})")

            # 2. Wait for sandbox + conversation ready
            conv_id = self.wait_for_conversation_ready(
                start_task_id,
                poll_interval=poll_interval_start,
                timeout=timeout_start,
            )

            # 3. Wait for agent to finish
            result = self.wait_for_completion(
                conv_id,
                poll_interval=poll_interval_completion,
                timeout=timeout_completion,
            )
            result.elapsed_seconds = time.monotonic() - t0

            if not result.success:
                return result

            # 4. Download trajectory
            logger.info(f"Downloading trajectory for {conv_id}...")
            result.zip_bytes = self.download_trajectory(conv_id)

            return result

        except Exception as e:
            logger.error(f"Task failed: {e}")
            if conv_id is None and start_task_id is not None:
                try:
                    task = self.poll_start_task(start_task_id)
                    conv_id = task.get("app_conversation_id") or None
                except Exception as poll_error:
                    logger.warning(
                        f"Failed final start-task poll for cleanup: {poll_error}"
                    )
            result = RunResult(
                success=False,
                conversation_id=conv_id,
                error=str(e),
                elapsed_seconds=time.monotonic() - t0,
            )
            return result

        finally:
            if conv_id:
                try:
                    self.delete_conversation(conv_id)
                except Exception as cleanup_error:
                    logger.warning(
                        f"Failed to delete conversation {conv_id}: {cleanup_error}"
                    )
