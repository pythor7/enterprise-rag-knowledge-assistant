"""Single-user, loopback-only web application; no external API keys."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from rag_engine import ingest, KnowledgeIndex, answer_question

ROOT = Path(__file__).resolve().parent
LOCK = Lock()
INDEX = None
MAX_BODY = 28 * 1024 * 1024

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        filename = {"/":"index.html","/app.js":"app.js","/style.css":"style.css"}.get(urlsplit(self.path).path)
        if not filename:
            return self.reply(404, {"error":"Not found"})
        mime = {"index.html":"text/html","app.js":"text/javascript","style.css":"text/css"}[filename]
        body = (ROOT/"web"/filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global INDEX
        try:
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                return self.reply(403, {"error":"Cross-origin request rejected."})
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= MAX_BODY:
                return self.reply(413, {"error":"Request is empty or too large."})
            data = json.loads(self.rfile.read(length))
            with LOCK:
                if self.path == "/api/index":
                    INDEX = None
                    if data.get("sample"):
                        docs = [(p.name,p.read_bytes()) for p in sorted((ROOT/"sample_documents").glob("*.txt"))]
                    else:
                        items = data.get("files",[])
                        if not 1 <= len(items) <= 10:
                            raise ValueError("Upload 1–10 documents.")
                        docs = [(str(item["name"]),base64.b64decode(item["data"],validate=True)) for item in items]
                        if sum(len(b) for _,b in docs)>20*1024*1024:
                            raise ValueError("Maximum total upload size is 20 MB.")
                    chunks,warnings = ingest(docs)
                    INDEX = KnowledgeIndex(chunks, data.get("method","lexical"))
                    return self.reply(200,{"documents":len(set(c.filename for c in chunks)),
                                           "chunks":len(chunks),"method":INDEX.method,"warnings":warnings})
                if self.path == "/api/ask":
                    if INDEX is None:
                        raise ValueError("Build the index first.")
                    q = str(data.get("question","")).strip()
                    if not 1 <= len(q) <= 1000:
                        raise ValueError("Question must contain 1–1,000 characters.")
                    return self.reply(200,answer_question(INDEX,q,data.get("mode","evidence"),
                                      int(data.get("top_k",4)),str(data.get("model","llama3.2:3b"))))
                if self.path == "/api/reset":
                    INDEX = None
                    return self.reply(200,{"status":"cleared"})
            return self.reply(404,{"error":"Not found"})
        except Exception as e:
            return self.reply(400,{"error":str(e)})

def main():
    print("Enterprise Knowledge Assistant: http://127.0.0.1:8501")
    print("Single-user demonstration. Press Ctrl+C to stop.")
    with ThreadingHTTPServer(("127.0.0.1",8501),Handler) as server:
        server.serve_forever()

if __name__ == "__main__":
    main()
