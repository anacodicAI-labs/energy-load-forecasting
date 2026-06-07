from __future__ import annotations

import asyncio
import json
import queue
import threading
from typing import AsyncIterator

from cuad.orchestration.pipeline_runner import run_pipeline


def run_with_sse(region: str, horizon: int, operator_hint: str | None = None) -> tuple[queue.Queue, threading.Thread]:
    q: queue.Queue = queue.Queue()

    def on_progress(ev: dict) -> None:
        q.put(ev)

    def worker() -> None:
        try:
            state = run_pipeline(
                region=region,
                horizon=horizon,
                ensure_data=False,
                operator_hint=operator_hint,
                on_progress=on_progress,
            )
            q.put({"stage": "complete", "run_id": state["run_id"], "state": state})
        except Exception as exc:
            q.put({"stage": "error", "detail": str(exc)})
        finally:
            q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return q, t


async def sse_event_stream(region: str, horizon: int, operator_hint: str | None = None) -> AsyncIterator[str]:
    q, _ = run_with_sse(region, horizon, operator_hint)
    while True:
        try:
            ev = await asyncio.get_event_loop().run_in_executor(None, q.get, True, 30)
        except Exception:
            yield f"data: {json.dumps({'stage': 'heartbeat'})}\n\n"
            continue
        if ev is None:
            break
        yield f"data: {json.dumps(ev, default=str)}\n\n"
