"""Serve web/ on localhost and open it. Takes the next free port if 8137 is busy."""
import functools
import http.server
import sys
import webbrowser
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # retrained networks show up on reload
        super().end_headers()

    def log_message(self, *a):
        pass


for port in range(8137, 8157):
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=Path(__file__).parent / "web"))
        break
    except OSError:
        continue
else:
    sys.exit("no free port between 8137 and 8156")
url = f"http://127.0.0.1:{port}/"
print(f"Dream Tetris: {url}  (Ctrl-C to stop)", flush=True)
if "--no-open" not in sys.argv:
    webbrowser.open(url)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
