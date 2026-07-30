
"""
Server-Sent Events (SSE) streaming utilities.
"""

import json
from typing import AsyncGenerator
from fastapi.responses import StreamingResponse


def create_sse_stream(generator: AsyncGenerator[str, None]) -> StreamingResponse:
    """
    Convert an async generator to SSE stream.
    """

    async def sse_generator():
        async for chunk in generator:
            data = json.dumps({"chunk": chunk, "done": False}, ensure_ascii=False)
            yield f"data: {data}\n\n"

        yield f"data: {json.dumps({'done': True, 'chunk': ''}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )