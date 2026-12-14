import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

from utils.parallel import analyze_all, benchmark_modes
from utils.sentiment_analysis import count_stats
from utils.storage import get_recent_runs, get_run, query_results, save_results

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
BUILTIN_DATASETS = ("randomparas.txt", "data.txt")
MAX_BODY_BYTES = 10 * 1024 * 1024


def _resolve_input(payload: dict) -> tuple[str, str]:
    """Extract (dataset_name, text) from an API request payload."""
    dataset = payload.get("dataset")
    if dataset:
        if dataset not in BUILTIN_DATASETS:
            raise ValueError(f"Unknown built-in dataset: {dataset!r}")
        path = BASE_DIR / dataset
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset}")
        return dataset, path.read_text(encoding="utf-8")

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide non-empty 'text' or a valid built-in 'dataset'.")
    filename = payload.get("filename")
    label = str(filename).strip() if filename else "<pasted-text>"
    return label[:120], text


def _validate_execution_params(payload: dict) -> tuple[str, int]:
    """Validate execution mode and worker count from request payload."""
    mode = payload.get("mode", "process")
    if mode not in ("sequential", "thread", "process"):
        raise ValueError("mode must be 'sequential', 'thread', or 'process'.")
    try:
        workers = int(payload.get("workers", os.cpu_count() or 4))
    except (TypeError, ValueError) as exc:
        raise ValueError("workers must be an integer.") from exc
    if not 1 <= workers <= 32:
        raise ValueError("workers must be between 1 and 32.")
    return mode, workers


class SentimentHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the configured SQLite database path."""

    def __init__(self, server_address: tuple[str, int], handler_cls, db_path: str = "results.db"):
        self.db_path = db_path
        super().__init__(server_address, handler_cls)


class SentimentAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the Web UI and JSON REST endpoints."""

    server: SentimentHTTPServer

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        """Silence default stderr request logging during tests and keep output clean."""
        if os.environ.get("PARALLEL_TEXT_QUIET_HTTP") == "1":
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, data: object) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        disposition: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0:
            raise ValueError("Request body is required.")
        if length > MAX_BODY_BYTES:
            raise OverflowError("Request payload exceeds 10 MB limit.")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON request body.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI assets not found."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                index_file.read_bytes(),
            )
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/api/datasets":
            available = []
            for name in BUILTIN_DATASETS:
                file_path = BASE_DIR / name
                if file_path.exists():
                    available.append({"name": name, "size_bytes": file_path.stat().st_size})
            self._send_json(
                HTTPStatus.OK,
                {"datasets": available, "default_workers": os.cpu_count() or 4},
            )
            return

        if path == "/api/history":
            runs = get_recent_runs(self.server.db_path, limit=25)
            self._send_json(HTTPStatus.OK, {"runs": runs})
            return

        if path.startswith("/api/runs/"):
            run_id_str = path.removeprefix("/api/runs/")
            if not run_id_str.isdigit():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run ID."})
                return
            run_id = int(run_id_str)
            run = get_run(self.server.db_path, run_id)
            if run is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run #{run_id} not found."})
                return
            qs = parse_qs(parsed.query)
            label = qs.get("label", [None])[0]
            rows = query_results(self.server.db_path, run_id=run_id, label=label, limit=None)
            self._send_json(HTTPStatus.OK, {"run": run, "results": rows})
            return

        if path.startswith("/api/export/"):
            run_id_str = path.removeprefix("/api/export/")
            if not run_id_str.isdigit():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run ID."})
                return
            run_id = int(run_id_str)
            run = get_run(self.server.db_path, run_id)
            if run is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run #{run_id} not found."})
                return
            qs = parse_qs(parsed.query)
            fmt = qs.get("format", ["csv"])[0].lower()
            rows = query_results(self.server.db_path, run_id=run_id, limit=None)

            if fmt == "json":
                payload = json.dumps(rows, indent=2).encode("utf-8")
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    payload,
                    disposition=f'attachment; filename="run_{run_id}.json"',
                )
                return

            if fmt == "csv":
                buf = io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=["paragraph_no", "words", "pos", "neg", "neu", "score", "label"],
                )
                writer.writeheader()
                writer.writerows(rows)
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/csv; charset=utf-8",
                    buf.getvalue().encode("utf-8"),
                    disposition=f'attachment; filename="run_{run_id}.csv"',
                )
                return

            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "format must be 'csv' or 'json'."})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            payload = self._read_json_body()
        except OverflowError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            dataset_name, text = _resolve_input(payload)
            mode, workers = _validate_execution_params(payload)
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        paragraphs = [p for p in text.split("\n") if p.strip()]

        if parsed.path == "/api/analyze":
            para_count, sent_count, word_count = count_stats(text)
            start = time.perf_counter()
            results = analyze_all(paragraphs, workers=workers, mode=mode)
            elapsed = time.perf_counter() - start

            save = bool(payload.get("save", True))
            run_id = None
            if save:
                run_id = save_results(
                    results,
                    db_path=self.server.db_path,
                    dataset=dataset_name,
                    mode=mode,
                    workers=workers,
                    elapsed_seconds=elapsed,
                )

            pos_count = sum(1 for r in results if r["label"] == "Positive")
            neg_count = sum(1 for r in results if r["label"] == "Negative")
            neu_count = sum(1 for r in results if r["label"] == "Neutral")

            enriched = [
                {
                    "paragraph_no": i,
                    **row,
                    "snippet": paragraphs[i - 1].strip()[:140],
                }
                for i, row in enumerate(results, start=1)
            ]
            top_positive = sorted(enriched, key=lambda r: r["score"], reverse=True)[:5]
            top_negative = sorted(enriched, key=lambda r: r["score"])[:5]

            self._send_json(
                HTTPStatus.OK,
                {
                    "run_id": run_id,
                    "dataset": dataset_name,
                    "mode": mode,
                    "workers": workers,
                    "elapsed_seconds": round(elapsed, 4),
                    "stats": {
                        "paragraphs": para_count,
                        "sentences": sent_count,
                        "words": word_count,
                    },
                    "summary": {
                        "positive": pos_count,
                        "negative": neg_count,
                        "neutral": neu_count,
                    },
                    "top_positive": top_positive,
                    "top_negative": top_negative,
                    "results": enriched,
                },
            )
            return

        if parsed.path == "/api/benchmark":
            timings = benchmark_modes(paragraphs, workers=workers)
            baseline = timings["sequential"]
            comparison = [
                {
                    "mode": m,
                    "elapsed_seconds": round(t, 4),
                    "speedup": round(baseline / t, 2) if t > 0 else 0.0,
                }
                for m, t in timings.items()
            ]
            self._send_json(
                HTTPStatus.OK,
                {
                    "dataset": dataset_name,
                    "paragraphs": len(paragraphs),
                    "workers": workers,
                    "benchmark": comparison,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = "results.db",
) -> SentimentHTTPServer:
    """Create a configured SentimentHTTPServer instance."""
    return SentimentHTTPServer((host, port), SentimentAPIHandler, db_path=db_path)


def serve_ui(
    host: str | None = None,
    port: int | None = None,
    db_path: str = "results.db",
    *,
    open_browser: bool = True,
) -> None:
    """Start the local Web UI server and block until interrupted."""
    resolved_port = port if port is not None else int(os.environ.get("PORT", "8000"))
    resolved_host = host if host is not None else ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    server = create_server(host=resolved_host, port=resolved_port, db_path=db_path)
    actual_port = server.server_address[1]
    url = f"http://{resolved_host}:{actual_port}"
    print(f"Parallel Text Sentiment Analyzer UI running at {url}")
    print(f"SQLite history DB: {db_path} (Press Ctrl+C to stop)")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    serve_ui(open_browser="PORT" not in os.environ)
