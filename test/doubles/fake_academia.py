"""A server that answers as TOOLS.md has a tool answer, with no model behind it. The self-tests of
the client (support/mcp.py) and of the two servers (support/servers.py) speak to it; no scenario
does.

    python3 fake_academia.py --http 127.0.0.1:0     # or, with no --http, on stdin and stdout

Its tools: `echo` answers its arguments in the call; `fail` answers an error result of the class
its `class` names; `count` is a run of `n` steps, a task for a client that declares tasks, its
statuses `starting on cpu` and `step <i> of <n>`, one shown to each `tasks/get`.
"""
import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODERN, OLDER = "2026-07-28", "2025-06-18"
MCP = "io.modelcontextprotocol/"
TOOLS = [{"name": n, "description": n, "inputSchema": {"type": "object"}} for n in ("echo", "fail", "count")]

tasks, artifacts, seen = {}, {}, []


def called(params):
    tool, args = params["name"], params.get("arguments") or {}
    meta = params.get("_meta") or {}
    if tool == "echo":
        return {"resultType": "complete", "content": [{"type": "text", "text": json.dumps(args)}],
                "structuredContent": args, "isError": False}
    if tool == "fail":
        return {"resultType": "complete", "content": [{"type": "text", "text": "it failed"}], "isError": True,
                "_meta": {"drome/class": args["class"]}}
    if MCP + "tasks" not in (meta.get(MCP + "clientCapabilities") or {}).get("extensions", {}):
        return {"resultType": "complete", "content": [], "isError": False,
                "structuredContent": {"run": "r1", "state": "working", "status": "starting on cpu"}}
    ident = f"t{len(tasks) + 1}"
    tasks[ident] = {"n": args["n"], "at": 0, "status": "working"}
    return {**task(ident), "resultType": "task"}


def task(ident):
    t = tasks[ident]
    out = {"taskId": ident, "status": t["status"], "ttlMs": None, "pollIntervalMs": 10,
           "statusMessage": f"step {t['at']} of {t['n']}" if t["at"] else "starting on cpu"}
    if t["status"] == "completed":
        out["result"] = {"resultType": "complete", "content": [], "isError": False,
                         "structuredContent": {"counted": t["n"]}}
    return out


def answer(message):
    """The answer to a message; None for a notification."""
    method, params = message.get("method"), message.get("params") or {}
    seen.append(method)
    if "id" not in message:
        return None
    out = {"jsonrpc": "2.0", "id": message["id"]}
    if method == "initialize":
        return {**out, "result": {"protocolVersion": OLDER, "capabilities": {}, "serverInfo": {"name": "fake"}}}
    if method == "server/discover":
        return {**out, "result": {"supportedVersions": [MODERN, OLDER], "seen": list(seen)}}
    if method == "tools/list":
        # Two pages, as a server may answer.
        if "cursor" in params:
            return {**out, "result": {"tools": TOOLS[2:]}}
        return {**out, "result": {"tools": TOOLS[:2], "nextCursor": "more"}}
    if method == "tools/call":
        return {**out, "result": called(params)}
    if method in ("tasks/get", "tasks/cancel") and params.get("taskId") in tasks:
        t = tasks[params["taskId"]]
        if method == "tasks/cancel":
            t["status"] = "cancelled"
            return {**out, "result": {}}
        if t["status"] == "working":
            if t["at"] < t["n"]:
                t["at"] += 1
            else:
                t["status"] = "completed"
        return {**out, "result": task(params["taskId"])}
    return {**out, "error": {"code": -32602, "message": f"{method}: {params}"}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def send(self, status, body=b"", kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        message = json.loads(self.body())
        if message.get("method") == "nonsense":
            return self.send(500, b"not JSON")
        got = answer(message)
        if got is None:
            return self.send(202)
        if message["method"] == "tools/call":
            # As an event, after another that answers nothing.
            other = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
            return self.send(200, f"data: {other}\n\nevent: message\ndata: {json.dumps(got)}\n\n".encode(),
                             "text/event-stream")
        self.send(200, json.dumps(got).encode())

    def do_PUT(self):
        digest, data = self.path.rsplit("/", 1)[1], self.body()
        if hashlib.sha256(data).hexdigest() != digest:
            return self.send(400)
        artifacts[digest] = data
        self.send(204)

    def do_GET(self):
        data = artifacts.get(self.path.rsplit("/", 1)[1])
        self.send(404) if data is None else self.send(200, data, "application/octet-stream")


def main(args):
    if args[:1] == ["--http"]:
        host, port = args[1].rsplit(":", 1)
        server = ThreadingHTTPServer((host, int(port)), Handler)
        print(f"academia serve: MCP at http://{host}:{server.server_address[1]}/mcp, the device cpu",
              file=sys.stderr, flush=True)
        server.serve_forever()
        return
    if args[:1] == ["--stray"]:
        print("a line that is no message", flush=True)
    for line in sys.stdin:
        got = answer(json.loads(line))
        if got is not None:
            print(json.dumps(got), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
