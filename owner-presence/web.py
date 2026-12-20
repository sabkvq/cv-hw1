"""Browser-camera UI. Frames are processed on this server, not third parties."""

import ipaddress
import os
import secrets
import threading
import time

from flask import Flask, abort, jsonify, render_template, request, session
from presence import ROOT, Presence, Recognizer

app = Flask(__name__)
if os.environ.get("PRESENCE_HTTPS"):
    app.config.update(
        SESSION_COOKIE_SECURE=True, SESSION_COOKIE_PATH="/face/", SESSION_COOKIE_NAME="cv_presence"
    )
app.secret_key = secrets.token_bytes(32)
app.config.update(
    MAX_CONTENT_LENGTH=2 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
)
ALLOWED_SUBNET = os.environ.get("PRESENCE_SUBNET")
TOKEN = os.environ.get("PRESENCE_TOKEN") or secrets.token_urlsafe(24)
engine = None
lock = threading.Lock()
states = {}
PHOTOS = ROOT / "photos"


def update_presence(client, seen, now, enrolled=True):
    # Allow normal network/inference latency; reset only on a genuinely stale feed.
    for key in list(states):
        if now - states[key][1] > 60:
            del states[key]
    state, last = states.get(client, (Presence(), now))
    reset = now - last > 10
    if reset:
        state = Presence()
    event = state.update(seen, now) if enrolled else None
    states[client] = (state, now)
    return state, event, reset


def get_engine():
    global engine
    if engine is None:
        engine = Recognizer()
    return engine


@app.before_request
def protect():
    if ALLOWED_SUBNET:
        try:
            allowed = ipaddress.ip_address(request.remote_addr) in ipaddress.ip_network(
                ALLOWED_SUBNET
            )
        except ValueError:
            allowed = False
        if not allowed:
            abort(403)
    if request.path.startswith("/api/"):
        if not session.get("authenticated"):
            abort(401)
        if request.headers.get("X-Presence-CSRF") != session.get("csrf"):
            abort(403)


@app.after_request
def headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'self'"
    )
    return response


@app.get("/")
def index():
    return render_template(
        "index.html",
        archive=(ROOT / "source.zip").is_file(),
        authenticated=session.get("authenticated", False),
        csrf=session.get("csrf", ""),
    )


@app.get("/source.zip")
def source():
    from flask import send_file

    if not (ROOT / "source.zip").is_file():
        abort(404)
    return send_file(ROOT / "source.zip", as_attachment=True, download_name="owner-presence.zip")


@app.post("/login")
def login():
    if not secrets.compare_digest(request.form.get("token", "").encode(), TOKEN.encode()):
        abort(403)
    session.clear()
    session.update(authenticated=True, csrf=secrets.token_urlsafe(24), client=secrets.token_hex(16))
    from flask import redirect

    return redirect("./")


@app.post("/api/frame")
def frame():
    mode = request.args.get("mode", "test")
    if mode not in ("test", "capture"):
        abort(400)
    try:
        threshold = float(request.args.get("threshold", "0.5"))
        if not 0 <= threshold <= 1:
            abort(400)
        with lock:
            e = get_engine()
            image = e.cv.imdecode(
                e.np.frombuffer(request.get_data(), dtype=e.np.uint8), e.cv.IMREAD_COLOR
            )
            if image is None or image.shape[0] > 1080 or image.shape[1] > 1920:
                return jsonify(error="Невалидное изображение или слишком большое разрешение"), 400
            faces = e.faces(image)
            if mode == "capture":
                if len(faces) != 1:
                    return jsonify(error="Для регистрации в кадре должно быть ровно одно лицо"), 400
                PHOTOS.mkdir(mode=0o700, exist_ok=True)
                path = PHOTOS / (secrets.token_hex(12) + ".jpg")
                encoded = e.cv.imencode(".jpg", image)[1].tobytes()
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(encoded)
                return jsonify(saved=path.name, count=len(list(PHOTOS.glob("*.jpg"))))
            templates = (
                e.np.load(ROOT / "owner.npy", allow_pickle=False)
                if (ROOT / "owner.npy").exists()
                else None
            )
            found = []
            for face in faces:
                score = (
                    float((templates @ e.feature(image, face)).max())
                    if templates is not None
                    else None
                )
                found.append(
                    dict(
                        box=[int(v) for v in face[:4]],
                        score=score,
                        owner=score is not None and score >= threshold,
                    )
                )
            now = time.monotonic()
            state, event, reset = update_presence(
                session["client"], any(f["owner"] for f in found), now, templates is not None
            )
            elapsed = max(0, now - state.since)
            required = state.enter if state.candidate else state.leave
            return jsonify(
                faces=found,
                enrolled=templates is not None,
                event=event,
                state="unknown"
                if state.state is None
                else ("present" if state.state else "absent"),
                candidate="present" if state.candidate else "absent",
                pending_seconds=round(max(0, required - elapsed), 1),
                stream_reset=reset,
            )

    except (ValueError, OSError, RuntimeError) as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/enroll")
def register():
    from presence import enroll

    with lock:
        try:
            enroll(PHOTOS)
            states.clear()
            return jsonify(ok=True)
        except (ValueError, OSError) as exc:
            return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    print("Access code: " + TOKEN, flush=True)
    cert, key = os.environ.get("PRESENCE_CERT"), os.environ.get("PRESENCE_KEY")
    app.run(
        host=os.environ.get("PRESENCE_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8765")),
        threaded=True,
        debug=False,
        ssl_context=(cert, key) if cert and key else None,
    )
