"""Local owner recognition. Camera frames are never stored or uploaded."""

import argparse
import json
import logging
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "yunet": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "sface": "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


class Presence:
    """Debounced transitions; startup is unknown, not implicitly absent."""

    def __init__(self, enter=2.0, leave=5.0):
        self.enter, self.leave = enter, leave
        self.state = None
        self.candidate = None
        self.since = 0.0

    def update(self, seen, now):
        if seen != self.candidate:
            self.candidate, self.since = seen, now
        if seen != self.state and now - self.since >= (self.enter if seen else self.leave):
            self.state = seen
            return "present" if seen else "absent"
        return None


def download():
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    for key, remote in MODELS.items():
        target = folder / Path(remote).name
        if target.exists():
            continue
        url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/" + remote
        logging.info("Downloading %s", key)
        temp = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, temp)
            if temp.stat().st_size < 10000:
                raise ValueError("Invalid model download")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


class Recognizer:
    def __init__(self):
        import cv2
        import numpy as np

        self.cv, self.np = cv2, np
        cv2.setNumThreads(2)
        paths = [ROOT / "models" / Path(v).name for v in MODELS.values()]
        if not all(p.exists() for p in paths):
            raise ValueError("Run: python presence.py download-models")
        self.detector = cv2.FaceDetectorYN.create(str(paths[0]), "", (320, 320), 0.85)
        self.recognizer = cv2.FaceRecognizerSF.create(str(paths[1]), "")

    def faces(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else faces

    def feature(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        vector = self.recognizer.feature(aligned).reshape(-1)
        return vector / max(float(self.np.linalg.norm(vector)), 1e-9)


def enroll(folder):
    engine = Recognizer()
    vectors = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        frame = engine.cv.imread(str(path))
        if frame is None:
            logging.warning("Unreadable: %s", path.name)
            continue
        faces = engine.faces(frame)
        if len(faces) != 1:
            logging.warning("Skipping %s: expected one face, found %d", path.name, len(faces))
            continue
        vectors.append(engine.feature(frame, faces[0]))
    if not vectors:
        raise ValueError("No usable owner photos (one clear face per image required)")
    # Atomic, owner-only enrollment file.
    target = ROOT / "owner.npy"
    temp = target.with_suffix(".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as stream:
        engine.np.save(stream, engine.np.stack(vectors))
    temp.replace(target)
    logging.info("Enrolled %d photos", len(vectors))


def config(path):
    result = dict(threshold=0.5, enter_seconds=2.0, leave_seconds=5.0, on_present=[], on_absent=[])
    if path:
        result.update(json.loads(path.read_text()))
    for key in ("enter_seconds", "leave_seconds"):
        if not isinstance(result[key], (float, int)) or result[key] <= 0:
            raise ValueError(key + " must be positive")
    if not -1 <= result["threshold"] <= 1:
        raise ValueError("threshold must be between -1 and 1")
    for key in ("on_present", "on_absent"):
        if not isinstance(result[key], list) or not all(isinstance(v, str) for v in result[key]):
            raise ValueError(key + " must be an argv array of strings")
    return result


def run(args):
    cfg = config(args.config)
    engine = Recognizer()
    templates = engine.np.load(ROOT / "owner.npy", allow_pickle=False)
    if (
        templates.ndim != 2
        or templates.shape[0] == 0
        or templates.shape[1] != 128
        or not engine.np.isfinite(templates).all()
    ):
        raise ValueError("Invalid owner.npy; enroll again")
    state = Presence(cfg["enter_seconds"], cfg["leave_seconds"])
    camera = engine.cv.VideoCapture(args.camera)
    pending = []
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera")
        while True:
            ok, frame = camera.read()
            if not ok:
                # Camera failure is an error, not evidence that the owner left.
                raise RuntimeError("Camera disconnected/read failed; no absence hook fired")
            seen = False
            for face in engine.faces(frame):
                score = float((templates @ engine.feature(frame, face)).max())
                owner = score >= cfg["threshold"]
                seen |= owner
                if args.preview:
                    x, y, w, h = map(int, face[:4])
                    color = (0, 220, 0) if owner else (0, 0, 220)
                    engine.cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    engine.cv.putText(
                        frame,
                        f"{'owner' if owner else 'unknown'} {score:.2f}",
                        (x, max(20, y - 8)),
                        0,
                        0.6,
                        color,
                        2,
                    )
            event = state.update(seen, time.monotonic())
            pending = [p for p in pending if p.poll() is None]
            if event:
                print(json.dumps({"event": event, "time": time.time()}), flush=True)
                command = cfg["on_" + event]
                if command and args.execute:
                    env = {**os.environ, "OWNER_PRESENCE": event}
                    try:
                        pending.append(
                            subprocess.Popen(
                                command,
                                shell=False,
                                env=env,
                                cwd=ROOT,
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                            )
                        )
                    except OSError:
                        logging.exception("Hook failed to start")
                elif command:
                    logging.info("Dry run hook: %r", command)
            if args.preview:
                engine.cv.imshow("Owner presence (Q to quit)", frame)
                if engine.cv.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            time.sleep(0.1)
    finally:
        camera.release()
        if args.preview:
            engine.cv.destroyAllWindows()


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download-models")
    enrollment = sub.add_parser("enroll")
    enrollment.add_argument("folder", type=Path)
    live = sub.add_parser("run")
    live.add_argument("--camera", type=int, default=0)
    live.add_argument("--config", type=Path)
    live.add_argument("--preview", action="store_true")
    live.add_argument("--execute", action="store_true", help="Enable configured hooks")
    args = parser.parse_args()
    try:
        if args.command == "download-models":
            download()
        elif args.command == "enroll":
            enroll(args.folder)
        else:
            run(args)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
