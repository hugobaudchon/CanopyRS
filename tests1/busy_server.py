"""A web server for one file, that refuses one request out of three as if it were busy, starting
with the first:

    python busy_server.py raster.tif

It prints its port, then serves the file until it is stopped. It is a program of its own because
GDAL would block a server running in the same process."""

import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

FILE = Path(sys.argv[1])
DATA = FILE.read_bytes()
n_requests = 0


class Handler(BaseHTTPRequestHandler):
    def answer(self, with_data):
        global n_requests
        if self.path != f"/{FILE.name}":
            self.send_error(404)
            return
        n_requests += 1
        if n_requests % 3 == 1:
            self.send_error(503)
            return

        # send the part of the file asked for, or all of it
        asked = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if asked:
            start, end = int(asked[1]), min(int(asked[2]), len(DATA) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(DATA)}")
        else:
            start, end = 0, len(DATA) - 1
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end + 1 - start))
        self.end_headers()
        if with_data:
            self.wfile.write(DATA[start : end + 1])

    def do_GET(self):
        self.answer(with_data=True)

    def do_HEAD(self):
        self.answer(with_data=False)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
