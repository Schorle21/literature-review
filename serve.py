"""serve.py — start a local web server to view the SLR paper viewer."""
import http.server, webbrowser, threading, os

PORT = 8765
os.chdir(os.path.dirname(os.path.abspath(__file__)))

class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_): pass   # silence request logs

def open_browser():
    webbrowser.open(f"http://localhost:{PORT}/viewer.html")

print(f"Starting server at http://localhost:{PORT}/viewer.html")
print("Press Ctrl+C to stop.\n")

threading.Timer(0.5, open_browser).start()
http.server.HTTPServer(("", PORT), Handler).serve_forever()
