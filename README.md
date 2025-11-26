# AI Voice Interviewer — README

Short, accurate reference for developers. This README is intentionally aligned with the implementation plan: the minimal LangGraph-style AI flow is embedded in services_fastapi.py and openai_client.py (there is no src/graph.py in this layout). If you are looking for an older, more modular README that described a graph layer — that was superseded by the current plan; this document reflects the actual codebase and endpoints.

Project summary
- FastAPI backend that orchestrates an AI-driven voice interviewer with optional proctoring.
- Static HTML/JS frontend served from static/ for a lightweight client, plus optional richer frontends (enhanced_speech.js, app.js).
- Real-time audio/video/control via WebSockets.
- Two-tier speech handling: enhanced_speech_service.py (optional external/native helper) + python_speech_service.py (fallback/worker that uses local models/APIs).
- GPT-based interview logic lives in openai_client.py and orchestration/state machine lives inside services_fastapi.py.

Main features
- Multi-tier speech input:
  - Binary WebSocket audio frames for low-latency streaming to the speech service.
  - Enhanced speech service integration (optional) for higher-quality/on-device streaming.
  - Fallback Python-based speech pipeline for environments without the enhanced service.
- GPT-driven interview logic:
  - Prompt management, turn-taking, simple state machine (question → listen → evaluate → follow-up) embedded in services_fastapi.py.
  - openai_client.py contains prompt composition, streaming completions handling, and simple retry/backoff logic.
- Video proctoring:
  - Lightweight client-side video capture streamed to /ws/video/{session_id} for optional analysis or monitoring.
- WebSocket-first realtime control:
  - Separate endpoints for control, audio, and video to keep binary channels efficient and avoid base64-in-JSON.
- Tests:
  - Basic tests in tests/test_speech_setup.py and other sanity checks to validate audio pipelines and environment setup.

Quickstart (developer)
1. Clone repository.
2. Create virtualenv and activate:
   - python -m venv .venv
   - source .venv/bin/activate  (or .venv\Scripts\activate on Windows)
3. Install dependencies:
   - pip install -r requirements.txt
4. Copy env example:
   - cp .env.example .env
   - Edit .env to set OPENAI_API_KEY (or set provider keys), SENTRY_DSN (optional) and other config values.
   - Note: Do NOT commit .env or hardcode keys in source.
5. Run the backend:
   - python main_fastapi.py
6. Open browser:
   - Visit http://localhost:8000/ for the frontend landing page.
   - Visit http://localhost:8000/upload for manual audio/video uploads (if provided by the static frontend).

Architecture overview (concise)
- main_fastapi.py — app bootstrap, uvicorn runner helper.
- services_fastapi.py — core FastAPI app, endpoints, WebSocket handlers, in-memory session store, and the small state machine that coordinates interviewer flow. This file contains:
  - HTTP routes for static/frontend and upload.
  - WebSocket endpoints:
    - /ws/interview/{session_id} — control channel: JSON control messages (session start, role, commands, metadata).
    - /ws/audio/{session_id} — binary audio frames; clients should send raw audio frames as binary WebSocket messages.
    - /ws/video/{session_id} — browser video frames or motion metadata (binary or JSON depending on client).
  - In-memory session store (Python dict). The code is intentionally minimal for development; a Redis-backed SessionStore can be introduced later but is not present by default.
  - Simple origin validation and basic size/time limits for safety.
- openai_client.py — responsible for:
  - Interacting with OpenAI (or other LLM providers).
  - Prompt templates, temperature/params, streaming responses, and deterministic token usage logging.
  - The minimalist LangGraph-like state transitions are driven by this module together with services_fastapi.py (no separate graph.py).
- enhanced_speech_service.py — optional helper service for specialized speech streaming (may be an external process or container). Frontend can connect to it for lower-latency recognition.
- python_speech_service.py — Python-based speech recognition fallback (server side) that consumes audio frames and emits transcripts to the interviewer flow.
- video_monitor.py — lightweight proctoring helpers (motion detection hooks, simple heuristics).
- static/ — frontend static files (index.html, app.js, enhanced_speech.js, interviewer.js, proctor.js and related assets).
- tests/ — smoke/unit tests, currently focused on speech setup and environment sanity (tests/test_speech_setup.py, etc.).

WebSocket protocol (practical rules)
- Use separate channels for control vs binary:
  - /ws/interview/{session_id} — JSON control messages for session lifecycle:
    - Example: {"type":"start","role":"candidate","lang":"en-US","meta":{...}}
    - Example: {"type":"end"}
  - /ws/audio/{session_id} — Binary frames only for raw audio chunks (PCM/Opus). Do NOT send base64 inside JSON on this socket; that is intentionally inefficient and unsupported.
  - /ws/video/{session_id} — Binary frames (optional) or JSON control frames describing motion/metadata; server negotiates accepted formats at session start.
- Server-to-client: control JSON events (transcript partial/final, AI question text, evaluation feedback, tokens used).
- Authentication/Origin: server expects tokens in initial HTTP header or a short-lived session token provided when opening the WebSocket. See services_fastapi.py for exact header names (Authorization / x-session-token).

State machine & AI flow (where it lives)
- The state machine is intentionally lightweight and embedded inside services_fastapi.py with coordination from openai_client.py:
  - States: idle → interviewing (question → listening → processing → feedback) → paused/resume → finished.
  - Transitions are implemented as small functions/coroutines in services_fastapi.py. The rationale: keep orchestration and socket handling colocated for simpler concurrency and fewer cross-module async boundaries.
  - openai_client.py performs LLM calls and returns streaming events to the orchestrator, which then sends partial/final results to clients over /ws/interview/{session_id}.

Testing & CI
- Tests live in tests/ and include:
  - tests/test_speech_setup.py — validates local speech dependencies, environment variables, and fallback behavior.
  - Additional unit tests for openai_client and basic WebSocket handshake are expected; add tests as needed.
- Pre-commit hooks and CI templates may be included in the repo, but minimal CI is expected by default.

Environment, secrets & security
- .env.example included to show required keys and config.
- Do not hardcode API keys in source. Use environment variables. The main keys commonly expected:
  - OPENAI_API_KEY (or other provider keys)
  - SENTRY_DSN (optional)
  - REDIS_URL (optional, only if you enable Redis-backed session store)
- Use .env locally for development but secure environment variables in production.
- This project implements basic origin checks and message size limits; please harden for production (CORS, token issuance, TLS termination).

Files / modules (quick map aligned to the implementation plan)
- main_fastapi.py — start the app.
- services_fastapi.py — FastAPI app, WebSocket endpoints, in-memory session store, small state machine.
- openai_client.py — LLM integration and prompt management.
- enhanced_speech_service.py — optional external/aux helper service (integration points).
- python_speech_service.py — Python speech fallback.
- video_monitor.py — optional proctoring hooks.
- static/ — frontend assets (index.html, /upload page, JS clients).
- requirements.txt, .env.example, SPEECH_SETUP_GUIDE.md, PROJECT_RECREATION_GUIDE.md
- tests/test_speech_setup.py and related tests.

Notes about earlier README mismatches
- If you noticed earlier docs referring to src/graph.py, src/session_store.py, or a single `/ws/interview?session_id=` entrypoint — those were from a prior design. We intentionally simplified the layout:
  - No dedicated src/graph.py — the control/state machine is embedded in services_fastapi.py and coordinated with openai_client.py.
  - WebSocket endpoints are split per concern for efficiency: /ws/interview/{session_id}, /ws/audio/{session_id}, /ws/video/{session_id}.
  - Session store default is in-memory dict in services_fastapi.py. Replaceable with Redis if you enable it via config.

Pointers
- SPEECH_SETUP_GUIDE.md — step-by-step local speech dependency and microphone configuration.
- PROJECT_RECREATION_GUIDE.md — instructions to reproduce the environment, reproduce demos, and deploy to containerized environments.

Contributing & next steps
- If you want the more modular graph/service split (graph.py, session_store abstraction, ws_protocol module), open an issue and propose a migration branch. The current implementation intentionally favors a compact, colocated orchestrator for development speed.
- For production hardening: add Redis session store, robust auth, Sentry integration, and stricter origin/CSP policies.

If anything in this README contradicts files in the repository, treat this README as authoritative for the current plan (embedded state machine + split WebSocket endpoints). If you prefer the alternate architecture described in older docs, propose Option A (full modularization) and we can migrate the code and tests.