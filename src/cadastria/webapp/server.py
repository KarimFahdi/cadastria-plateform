"""Local HTTP server for the platform. Standard library only.

    GET  /                               the web page
    GET  /api/status                     reader state and Lambert zones
    GET  /api/jobs                       recent plans, newest first
    POST /api/jobs?name=<file name>      upload a plan (raw request body)
    GET  /api/jobs/<id>                  job state, analysis and result
    POST /api/jobs/<id>/check            solve only (live checks while editing)
    POST /api/jobs/<id>/georef           georeference and write the outputs
    GET  /api/jobs/<id>/files/<name>     a file produced for that job

The server listens on the local machine only and handles one heavy
computation at a time.
"""

from __future__ import annotations

import json
import mimetypes
import re
import socket
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from cadastria.georef_export import DEFAULT_EPSG, ZONES
from cadastria.webapp.engine import (
    analyze_plan,
    ensure_full_overlay,
    full_overlay_name,
    georeference_plan,
    safe_stem,
    solve,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

JOB_ID = re.compile(r"^[0-9a-f]{12}$")
SAFE_NAME = re.compile(r"^[\w.\-]+$")


class Platform:
    """Jobs, their files and the label reader shared by all requests."""

    def __init__(self, root: Path, use_reader: bool = True):
        self.root = Path(root)
        self.work_dir = self.root / "outputs" / "platform"
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self.jobs: dict[str, dict] = {}
        self.state_lock = threading.Lock()
        self.compute_lock = threading.Lock()

        self.reader = None
        self.reader_state = "loading" if use_reader else "disabled"
        self.reader_error = None
        self.reader_ready = threading.Event()

        self._load_saved_jobs()

        if use_reader:
            # Importing PaddleOCR freezes the whole process for several seconds,
            # so it starts a moment after the server: the page can load first.
            timer = threading.Timer(2.5, self._load_reader)
            timer.daemon = True
            timer.start()
        else:
            self.reader_ready.set()

    # -- label reader -------------------------------------------------------

    def _load_reader(self):
        try:
            from cadastria.ocr.paddle_reader import PaddleLabelReader

            self.reader = PaddleLabelReader().load()
            self.reader_state = "ready"
        except Exception as exc:  # missing package, missing models, ...
            self.reader = None
            self.reader_state = "unavailable"
            self.reader_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            self.reader_ready.set()

    # -- jobs kept across restarts -------------------------------------------

    SAVED_KEYS = ("id", "name", "status", "stage", "error", "analysis", "result", "georef_error", "inputs",
                  "created")

    def _save(self, job: dict):
        """Write the job next to its files so it survives a server restart."""
        with self.state_lock:
            data = {key: job[key] for key in self.SAVED_KEYS}
            data["source"] = job["source"].name
            target = job["dir"] / "job.json"

        try:
            target.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
        except OSError:
            traceback.print_exc()

    def _load_saved_jobs(self):
        for path in sorted(self.work_dir.glob("*/job.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = {key: data.get(key) for key in self.SAVED_KEYS}
                job["source"] = path.parent / data["source"]
                job["dir"] = path.parent

                if not JOB_ID.match(str(job["id"])) or not job["source"].is_file():
                    continue

                if job["status"] in ("analyzing", "georeferencing"):
                    # The server stopped in the middle of the work.
                    if job["analysis"] is not None:
                        job.update(status="done" if job["result"] else "review", stage=None)
                    else:
                        job.update(status="error", stage=None,
                                   error="Traitement interrompu par l'arrêt du serveur. Déposez le plan à nouveau.")

                self.jobs[job["id"]] = job
            except (OSError, ValueError, KeyError):
                traceback.print_exc()

    def recent(self, limit: int = 30) -> list:
        """Latest jobs, newest first, for the home page."""
        with self.state_lock:
            jobs = sorted(self.jobs.values(), key=lambda job: job.get("created") or 0, reverse=True)[:limit]
            return [
                {
                    "id": job["id"],
                    "name": job["name"],
                    "status": job["status"],
                    "created": job.get("created"),
                    "zone": (job["result"] or {}).get("zone"),
                }
                for job in jobs
            ]

    # -- jobs ---------------------------------------------------------------

    def status(self) -> dict:
        return {
            "reader": {"state": self.reader_state, "error": self.reader_error},
            "zones": [{"epsg": code, "label": label} for code, label in ZONES.items()],
            "default_epsg": DEFAULT_EPSG,
        }

    def create_job(self, name: str, data: bytes) -> dict:
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValueError(f"Type de fichier non pris en charge : {suffix or '(sans extension)'}")

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        stored = job_dir / f"{safe_stem(name)}{suffix}"
        stored.write_bytes(data)

        job = {
            "id": job_id,
            "name": Path(name).name,
            "status": "analyzing",
            "stage": "queued",
            "error": None,
            "analysis": None,
            "result": None,
            "georef_error": None,
            "inputs": None,
            "source": stored,
            "dir": job_dir,
            "created": time.time(),
        }
        with self.state_lock:
            self.jobs[job_id] = job

        threading.Thread(target=self._run_analysis, args=(job,), daemon=True).start()
        return job

    def get(self, job_id: str) -> dict | None:
        with self.state_lock:
            return self.jobs.get(job_id)

    def _set(self, job: dict, **changes):
        with self.state_lock:
            job.update(changes)

        # Stage updates are frequent and short-lived; only settled states are saved.
        if changes.get("status") in ("review", "done", "error"):
            self._save(job)

    def public(self, job: dict) -> dict:
        with self.state_lock:
            return {
                key: job.get(key)
                for key in ("id", "name", "status", "stage", "error", "analysis", "result", "georef_error", "inputs")
            }

    def _run_analysis(self, job: dict):
        with self.compute_lock:
            try:
                if not self.reader_ready.is_set():
                    self._set(job, stage="reader")
                    self.reader_ready.wait()

                analysis = analyze_plan(
                    job["source"],
                    job["dir"],
                    reader=self.reader,
                    progress=lambda stage: self._set(job, stage=stage),
                )
                self._set(job, analysis=analysis, status="review", stage=None)
            except Exception as exc:
                traceback.print_exc()
                self._set(job, status="error", stage=None, error=f"{type(exc).__name__}: {exc}")

    def full_overlay(self, job: dict, name: str) -> bool:
        """
        Build the paper-kept overlay of a plan georeferenced before that
        picture existed. Returns False when ``name`` is not that file.
        """
        result = job.get("result")
        if not result or name != full_overlay_name(result["epsg"]):
            return False

        with self.compute_lock:
            ensure_full_overlay(job["source"], job["dir"], result)

        with self.state_lock:
            result["files"]["overlay_full"] = name
        self._save(job)
        return True

    def start_georef(self, job: dict, payload: dict):
        # What the user submitted (corrected numbers or clicked points) is kept
        # with the job, so reopening the plan later shows the same thing.
        inputs = {
            "values": _clean_values(payload.get("values")),
            "points": _clean_points(payload.get("points")),
            "epsg": int(payload.get("epsg") or DEFAULT_EPSG),
        }
        self._set(job, status="georeferencing", stage="queued", georef_error=None, inputs=inputs)
        threading.Thread(target=self._run_georef, args=(job, payload), daemon=True).start()

    def _run_georef(self, job: dict, payload: dict):
        with self.compute_lock:
            try:
                result = georeference_plan(
                    job["source"],
                    job["dir"],
                    job["analysis"],
                    values=_clean_values(payload.get("values")),
                    points=_clean_points(payload.get("points")),
                    epsg=int(payload.get("epsg") or DEFAULT_EPSG),
                    progress=lambda stage: self._set(job, stage=stage),
                )
                if result["ok"]:
                    result["mode"] = result["solution"]["mode"]
                    self._set(job, result=result, status="done", stage=None)
                else:
                    self._set(job, georef_error=result["solution"], status="review", stage=None)
            except Exception as exc:
                traceback.print_exc()
                self._set(job, status="review", stage=None,
                          georef_error={"ok": False, "reason": "exception", "message": f"{type(exc).__name__}: {exc}"})


def _clean_values(values):
    """{tick id: int or None} from whatever the browser sent."""
    if not isinstance(values, dict):
        return None

    cleaned = {}
    for key, value in values.items():
        try:
            cleaned[str(key)] = None if value in (None, "") else int(value)
        except (TypeError, ValueError):
            cleaned[str(key)] = None
    return cleaned


def _clean_points(points):
    """Clicked points with all four numbers present, as floats."""
    if not isinstance(points, list):
        return None

    cleaned = []
    for point in points:
        try:
            cleaned.append({key: float(point[key]) for key in ("x", "y", "X", "Y")})
        except (KeyError, TypeError, ValueError):
            continue
    return cleaned or None


class Handler(BaseHTTPRequestHandler):
    platform: Platform = None  # set by make_server
    server_version = "CadastrIA/0.1"

    # -- helpers ------------------------------------------------------------

    def log_message(self, fmt, *args):  # keep the console readable
        if "/api/jobs/" in self.path and self.command == "GET":
            return
        print(f"[web] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str):
        self._json({"error": message}, status)

    def _file(self, path: Path, download: bool = False):
        if not path.is_file():
            return self._error(404, "Fichier introuvable.")

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            content_type = "text/javascript; charset=utf-8"
        elif path.suffix in (".html", ".css"):
            content_type += "; charset=utf-8"
        elif path.suffix == ".geojson":
            content_type = "application/geo+json"

        extra = {"Content-Disposition": f'attachment; filename="{path.name}"'} if download else None
        self._send(200, path.read_bytes(), content_type, extra)

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("Fichier trop volumineux (200 Mo maximum).")
        return self.rfile.read(length) if length else b""

    def _job(self, job_id: str):
        if not JOB_ID.match(job_id):
            return None
        return self.platform.get(job_id)

    # -- routes -------------------------------------------------------------

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query)

        if path in ("/", "/index.html"):
            return self._file(STATIC_DIR / "index.html")

        if path.startswith("/static/"):
            name = path[len("/static/"):]
            if not SAFE_NAME.match(name):
                return self._error(404, "Fichier introuvable.")
            return self._file(STATIC_DIR / name)

        if path == "/api/status":
            return self._json(self.platform.status())

        if path == "/api/jobs":
            return self._json(self.platform.recent())

        match = re.fullmatch(r"/api/jobs/([^/]+)", path)
        if match:
            job = self._job(match.group(1))
            if job is None:
                return self._error(404, "Plan introuvable (le serveur a peut-être redémarré).")
            return self._json(self.platform.public(job))

        match = re.fullmatch(r"/api/jobs/([^/]+)/files/([^/]+)", path)
        if match:
            job = self._job(match.group(1))
            name = match.group(2)
            if job is None or not SAFE_NAME.match(name):
                return self._error(404, "Fichier introuvable.")

            if not (job["dir"] / name).is_file() and name.startswith("overlay_full_"):
                try:
                    self.platform.full_overlay(job, name)
                except Exception as exc:
                    traceback.print_exc()
                    return self._error(500, f"{type(exc).__name__}: {exc}")

            return self._file(job["dir"] / name, download="download" in query)

        return self._error(404, "Adresse inconnue.")

    def do_POST(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query)

        try:
            if path == "/api/jobs":
                name = Path(query.get("name", ["plan.pdf"])[0]).name
                data = self._body()
                if not data:
                    return self._error(400, "Fichier vide.")
                job = self.platform.create_job(name, data)
                return self._json(self.platform.public(job), 201)

            match = re.fullmatch(r"/api/jobs/([^/]+)/(check|georef)", path)
            if match:
                job = self._job(match.group(1))
                if job is None:
                    return self._error(404, "Plan introuvable (le serveur a peut-être redémarré).")
                if job["analysis"] is None:
                    return self._error(409, "L'analyse du plan n'est pas terminée.")

                payload = json.loads(self._body() or b"{}")

                if match.group(2) == "check":
                    solution = solve(
                        job["analysis"],
                        values=_clean_values(payload.get("values")),
                        points=_clean_points(payload.get("points")),
                    )
                    return self._json(solution)

                if job["status"] == "georeferencing":
                    return self._error(409, "Un géoréférencement est déjà en cours pour ce plan.")
                self.platform.start_georef(job, payload)
                return self._json(self.platform.public(job), 202)

            return self._error(404, "Adresse inconnue.")
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # never let a request kill the server thread silently
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")


def make_server(root: Path, host: str = "127.0.0.1", port: int = 8000, use_reader: bool = True) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    Handler.platform = Platform(root, use_reader=use_reader)
    return server


def port_in_use(host: str, port: int) -> bool:
    """True when something already answers on host:port."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def run(root: Path, host: str = "127.0.0.1", port: int = 8000, use_reader: bool = True,
        open_browser: bool = False) -> int:
    """Serve the platform until interrupted. Returns a process exit code."""
    url = f"http://{host}:{port}"

    # Windows lets two programs listen on the same port, so ask first.
    if port_in_use(host, port):
        print(f"Le port {port} est déjà utilisé : la plateforme tourne peut-être déjà, essayez {url}.")
        print(f"Sinon, relancez avec un autre port : python scripts/run_platform.py --port {port + 10}")
        return 1

    try:
        server = make_server(root, host=host, port=port, use_reader=use_reader)
    except OSError as exc:
        print(f"Impossible de démarrer sur le port {port} : {exc}")
        return 1

    print(f"CadastrIA : ouvrez {url} dans votre navigateur (Ctrl+C pour arrêter).", flush=True)

    if open_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        server.server_close()
    return 0
