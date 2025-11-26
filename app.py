from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import logging
import asyncio
import inspect
from pathlib import Path
import uuid
import os

from src.config import get_settings
from src.errors import ResumeProcessingError
 
# Import project modules
try:
    from src.services_fastapi import (
        process_resume_and_create_session,
        handle_interview_ws,
        handle_audio_ws,
        handle_video_ws,
    )
except Exception:
    process_resume_and_create_session = None
    handle_interview_ws = None
    handle_audio_ws = None
    handle_video_ws = None

# ---------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------

app = FastAPI()

app_logger = logging.getLogger("autonomous_ai_app")
app_logger.setLevel(logging.INFO)

STATIC_DIR = Path("static")
if not STATIC_DIR.exists():
    print("⚠️ WARNING: static/ directory missing!")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/style.css")
async def serve_static_style():
    path = STATIC_DIR / "style.css"
    if not path.exists():
        raise HTTPException(404, "style.css missing")
    app_logger.info("Serving /style.css from %s", path)
    return FileResponse(path, media_type="text/css")

@app.get("/enhanced_speech.js")
async def serve_enhanced_speech():
    path = STATIC_DIR / "enhanced_speech.js"
    if not path.exists():
        raise HTTPException(404, "enhanced_speech.js missing")
    app_logger.info("Serving /enhanced_speech.js from %s", path)
    return FileResponse(path, media_type="application/javascript")

# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------

# OPTION B — Root redirects to /upload
@app.get("/", response_class=HTMLResponse)
async def root(session_id: str | None = None):
    index_path = STATIC_DIR / "index.html"

    # If session_id is provided → load the UI
    if session_id:
        if not index_path.exists():
            raise HTTPException(404, "index.html missing")
        html = index_path.read_text(encoding="utf-8")
        html = html.replace('data-session-id=""', f'data-session-id="{session_id}"')
        return HTMLResponse(html)

    # If NO session_id → redirect to upload page
    return RedirectResponse("/upload")


@app.get("/index.html", response_class=HTMLResponse)
async def serve_index_html(session_id: str | None = None):
    return RedirectResponse(f"/?session_id={session_id}" if session_id else "/upload")


@app.get("/upload", response_class=HTMLResponse)
async def serve_upload():
    path = STATIC_DIR / "upload.html"
    if not path.exists():
        raise HTTPException(404, "upload.html missing")
    return path.read_text(encoding="utf-8")

# ---------------------------------------------------------
# API: Resume Upload
# ---------------------------------------------------------

@app.post("/api/upload_resume")
async def upload_resume(resume: UploadFile = File(...)):
    app_logger.info(
        "Received resume upload attempt: filename=%s content_type=%s",
        resume.filename,
        resume.content_type,
    )

    if resume.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF supported")

    uploads = STATIC_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    filename = uuid.uuid4().hex + ".pdf"
    dest = uploads / filename
    contents = await resume.read()
    dest.write_bytes(contents)
    app_logger.info(
        "Stored resume upload %s (%d bytes) at %s",
        resume.filename,
        len(contents),
        dest,
    )

    if not process_resume_and_create_session:
        raise HTTPException(500, "Server misconfigured")

    # RETURNS A session_id (string)
    session_id = await process_resume_and_create_session(str(dest))

    return {"success": True, "session_id": session_id}

# ---------------------------------------------------------
# WebSockets
# ---------------------------------------------------------

async def _ws(websocket: WebSocket, session_id: str, handler):
    await websocket.accept()
    try:
        await handler(websocket, session_id)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print("WS ERROR:", e)
    finally:
        try:
            await websocket.close()
        except:
            pass

@app.websocket("/ws/interview/{session_id}")
async def ws_interview(ws: WebSocket, session_id: str):
    await _ws(ws, session_id, handle_interview_ws)

@app.websocket("/ws/audio/{session_id}")
async def ws_audio(ws: WebSocket, session_id: str):
    await _ws(ws, session_id, handle_audio_ws)

@app.websocket("/ws/video/{session_id}")
async def ws_video(ws: WebSocket, session_id: str):
    await _ws(ws, session_id, handle_video_ws)

# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)