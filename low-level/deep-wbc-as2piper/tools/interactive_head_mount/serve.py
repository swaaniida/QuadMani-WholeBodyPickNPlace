"""Serve the placement GUI and its local AS2+PiPER assets."""

import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "as2piper/legged_gym/resources/robots/as2piper"


class PlacementHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        url_path = unquote(urlsplit(path).path)
        if not url_path.startswith("/model/"):
            return super().translate_path(path)
        candidate = (ASSETS / url_path[len("/model/"):]).resolve()
        if ASSETS in candidate.parents and candidate.is_file():
            return str(candidate)
        return str(ASSETS / ".missing")

    def list_directory(self, path):
        self.send_error(404)
        return None


if __name__ == "__main__":
    os.chdir(HERE)
    port = int(os.environ.get("PORT", "8766"))
    with ThreadingHTTPServer(("127.0.0.1", port), PlacementHandler) as server:
        print(f"AS2 placement GUI: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
