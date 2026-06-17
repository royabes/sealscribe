import asyncio
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

import logging

from app import crypto, pipeline
from app.agent_teams import load_teams
from app.config import Settings, get_settings
from app.dictionary import DictionaryStore
from app.gate import is_authorized
from app.platform_client import PlatformClient, PlatformError
from app.routers import ai_consult
from app.store import MeetingStore

_log = logging.getLogger("meeting-app")

_WEB_DIR = Path(__file__).parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="meeting-app", version="0.1.0",
                  description="Meeting documentation client of the speech-service platform.")
    app.state.settings = settings
    app.state.dictionary = DictionaryStore(settings.dictionary_path, seed_path=settings.gazetteer_path)
    app.state.client = PlatformClient(settings, dictionary=app.state.dictionary)
    app.state.teams = load_teams(settings.personas_path)
    _key, _key_src = crypto.load_key(settings)   # encrypts the per-meeting redaction map
    _log.info("redaction-map encryption key source: %s", _key_src)
    app.state.store = MeetingStore(settings.db_path, key=_key)

    # Optional shared-secret gate over every HTTP route except /healthz (open for health
    # checks). No-op when access_token is unset. The browser prompts once on 401 and caches
    # the credential for subsequent requests + the same-origin WS handshake.
    @app.middleware("http")
    async def _gate(request: Request, call_next):
        if settings.access_token and request.url.path != "/healthz":
            if not is_authorized(settings.access_token, request.headers.get("authorization")):
                return Response(status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="meeting-app"'})
        return await call_next(request)

    @app.get("/healthz")
    async def healthz():
        return {
            "status": "ok",
            "service": "meeting-app",
            "version": "0.1.0",
            "platform": settings.platform_base_url,
            "stub_mode": settings.dev_stub_mode,
            # relative → the browser builds a same-origin ws/wss URL to the proxy below
            "realtime_ws": "/v1/realtime" if settings.realtime_proxy else settings.realtime_ws_url,
        }

    # Same-origin live-STT proxy: browser ⇄ this app ⇄ gateway realtime_ws_url. Lets an HTTPS
    # page reach the ws:// gateway without mixed-content, and brings the live stream under the
    # access gate (the middleware above doesn't see WebSocket scope, so check here too).
    @app.websocket("/v1/realtime")
    async def realtime_proxy(ws: WebSocket):
        if settings.access_token and not is_authorized(
            settings.access_token, ws.headers.get("authorization")
        ):
            await ws.close(code=1008)  # policy violation — reject before any upstream connect
            return
        import websockets

        await ws.accept()
        try:
            async with websockets.connect(settings.realtime_ws_url, max_size=None) as up:
                async def client_to_upstream():
                    try:
                        while True:
                            msg = await ws.receive()
                            if msg["type"] == "websocket.disconnect":
                                break
                            if (b := msg.get("bytes")) is not None:
                                await up.send(b)
                            elif (t := msg.get("text")) is not None:
                                await up.send(t)
                    finally:
                        await up.close()

                async def upstream_to_client():
                    async for m in up:
                        if isinstance(m, (bytes, bytearray)):
                            await ws.send_bytes(bytes(m))
                        else:
                            await ws.send_text(m)

                await asyncio.gather(client_to_upstream(), upstream_to_client())
        except Exception:
            pass  # upstream gone / client closed — just tear down
        finally:
            try:
                await ws.close()
            except Exception:
                pass

    @app.post("/meetings")
    async def create_meeting(
        request: Request,
        file: UploadFile = File(...),
        title: str | None = Form(None),
        num_speakers: int | None = Form(None),
    ):
        audio = await file.read()
        try:
            meeting, mapping = pipeline.process_recorded_meeting(
                audio, request.app.state.client, title=title, num_speakers=num_speakers
            )
        except PlatformError as e:
            raise HTTPException(status_code=502, detail=str(e))
        request.app.state.store.save(meeting, mapping)
        return request.app.state.store.get(meeting.id)   # restored for the response

    @app.get("/meetings")
    async def list_meetings(request: Request, redacted: bool = False):
        return request.app.state.store.list(restore=not redacted)

    @app.get("/search")
    async def search_meetings(request: Request, q: str = ""):
        """Full-text search across meetings → [{meeting_id, title, snippet}] by relevance."""
        return request.app.state.store.search(q)

    @app.get("/entities")
    async def list_entities(request: Request, label: str = "PERSON"):
        """Entities in the knowledge graph (default: people who own records)."""
        return request.app.state.store.list_entities(label)

    @app.get("/entity")
    async def entity_owned(request: Request, key: str):
        """Everything an entity owns across meetings → [{key, label, display, meeting_id}]."""
        return request.app.state.store.entity_owned(key)

    @app.get("/actions")
    async def open_actions(request: Request, owner: str | None = None):
        """Open action items across all meetings (the accountability registry)."""
        return request.app.state.store.open_actions(owner)

    @app.get("/decisions")
    async def list_decisions(request: Request, owner: str | None = None):
        """All decisions across meetings (the decisions register), optionally by owner key."""
        return request.app.state.store.all_decisions(owner)

    @app.get("/risks")
    async def list_risks(request: Request):
        """All risks across meetings (the risk register)."""
        return request.app.state.store.all_risks()

    @app.get("/decisions/{decision_id}/lineage")
    async def decision_lineage(request: Request, decision_id: str):
        """A decision's supersession chain: newest → what it replaced → … (knowledge-graph view)."""
        return request.app.state.store.decision_lineage(decision_id)

    @app.get("/meetings/{meeting_id}")
    async def get_meeting(request: Request, meeting_id: str, redacted: bool = False):
        meeting = request.app.state.store.get(meeting_id, restore=not redacted)
        if not meeting:
            raise HTTPException(status_code=404, detail="meeting not found")
        return meeting

    # Redact arbitrary text via privacy-gateway (+ the dictionary) — powers the UI's
    # "Redact PII" view so users can see/export the PII-free version.
    @app.post("/redact")
    async def redact_preview(request: Request, body: dict = Body(...)):
        text = (body.get("text") or "").strip()
        if not text:
            return {"redacted_text": "", "entities": [], "entity_count": 0}
        try:
            return request.app.state.client.redact(text, reversible=False)
        except PlatformError as e:
            raise HTTPException(status_code=502, detail=str(e))

    # --- redaction dictionary (companies/projects/custom terms) CRUD ---
    @app.get("/dictionary")
    async def list_dictionary(request: Request):
        return request.app.state.dictionary.list()

    @app.post("/dictionary")
    async def add_dictionary(request: Request, entry: dict = Body(...)):
        if not (entry.get("canonical") or "").strip():
            raise HTTPException(status_code=422, detail="canonical term is required")
        return request.app.state.dictionary.add(entry)

    @app.patch("/dictionary/{entry_id}")
    async def update_dictionary(request: Request, entry_id: str, fields: dict = Body(...)):
        updated = request.app.state.dictionary.update(entry_id, fields)
        if not updated:
            raise HTTPException(status_code=404, detail="entry not found")
        return updated

    @app.delete("/dictionary/{entry_id}")
    async def delete_dictionary(request: Request, entry_id: str):
        if not request.app.state.dictionary.delete(entry_id):
            raise HTTPException(status_code=404, detail="entry not found")
        return {"deleted": entry_id}

    # AI consultant participant (Facilitator) — mounted before the static UI.
    app.include_router(ai_consult.router)

    # Self-contained web UI, served at / (mounted last so the API routes above win).
    if _WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")

    return app


app = create_app()
