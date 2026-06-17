from contextlib import AsyncExitStack

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app import realtime_backend

router = APIRouter()


@router.websocket("/v1/realtime")
async def realtime(ws: WebSocket):
    """Streaming STT over WebSocket.

    Protocol: on connect -> {"type":"ready"}; send audio bytes -> {"type":"partial"};
    send text "end" -> {"type":"final"}. Stub mode echoes flagged stub frames; real
    mode proxies to the configured backend (WhisperLive). A misconfigured or failing
    backend sends {"type":"error"} and closes.
    """
    await ws.accept()
    settings = ws.app.state.settings
    registry = ws.app.state.registry
    model = registry.active("realtime_transcription")

    try:
        backend = realtime_backend.make_realtime_backend(model, settings)
    except realtime_backend.RealtimeConfigError as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        await ws.close()
        return

    diarizer = realtime_backend.make_live_diarizer(registry.active("realtime_diarization"), settings)
    last_speaker = None

    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(backend)
            if diarizer is not None:
                try:
                    await stack.enter_async_context(diarizer)
                except realtime_backend.RealtimeConfigError:
                    diarizer = None  # live labels unavailable → stream captions only

            await ws.send_json({"type": "ready", "model": model["name"], "stub": backend.stub})
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                audio = msg.get("bytes")
                if audio is not None:
                    speaker = await diarizer.speaker_for(audio) if diarizer else None
                    if speaker:
                        last_speaker = speaker
                    for frame in await backend.feed(audio):
                        if speaker:
                            frame["speaker"] = speaker
                        await ws.send_json({"type": "partial", **frame})
                elif msg.get("text") == "end":
                    final = await backend.finish() or {"text": ""}
                    if last_speaker:
                        final.setdefault("speaker", last_speaker)
                    await ws.send_json({"type": "final", **final})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # backend connection / stream failure
        try:
            await ws.send_json({"type": "error", "detail": f"realtime backend error: {exc}"})
            await ws.close()
        except Exception:
            pass
