"""Serve the saved Big Walk review snapshot on loopback."""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from plotly.offline import get_plotlyjs

from snapshot import Snapshot, records

HERE = Path(__file__).resolve().parent
ASSETS = {"/": "index.html", "/app.js": "app.js", "/styles.css": "styles.css",
          "/analysis-charts.js": "analysis-charts.js", "/big-walk.jpg": "big-walk.jpg"}


class Handler(BaseHTTPRequestHandler):
    def send(self, payload, mime, filename=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        url = urlsplit(self.path)
        params = dict(parse_qsl(url.query))
        data = self.server.snapshot
        try:
            if url.path in ASSETS:
                path = HERE / "static" / ASSETS[url.path]
                mime = {".html": "text/html; charset=utf-8", ".js": "text/javascript",
                        ".css": "text/css"}.get(path.suffix, mimetypes.guess_type(path.name)[0])
                return self.send(path.read_bytes(), mime)
            if url.path == "/plotly.js":
                return self.send(self.server.plotly, "text/javascript")
            if url.path == "/api/peak-worksheet.csv":
                return self.send(data.peak_worksheet.to_csv(index=False).encode("utf-8-sig"),
                                 "text/csv; charset=utf-8", "big_walk_peak_annotation.csv")
            if url.path == "/api/excluded.csv":
                return self.send(data.excluded.to_csv(index=False).encode("utf-8-sig"),
                                 "text/csv", "big_walk_excluded_reviews.csv")
            if url.path == "/api/summary":
                result = data.meta
            elif url.path == "/api/reviews":
                result = data.page(params)
            elif url.path == "/api/review" and params.get("id") in data.by_id.index:
                result = records(data.by_id.loc[[params["id"]]])[0]
            else:
                return self.send_error(404)
            self.send(json.dumps(result, allow_nan=False).encode(), "application/json")
        except (ValueError, OverflowError):
            self.send_error(400, "Invalid query")
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--project-root", type=Path, default=HERE.parent,
                        help="Project containing the saved data and executed notebook")
    args = parser.parse_args()
    snapshot = Snapshot(args.project_root)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.snapshot = snapshot
        server.plotly = get_plotlyjs().encode()
        print(f"Big Walk dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

