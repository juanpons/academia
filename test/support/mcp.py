"""The test's own MCP client (drome's specs/TOOLS.md), with no drome between it and academia.

- **Two transports.** `Http` is one POST for each request, its answer JSON or the event that
  answers it; `Stdio` is one line for each message. A line of a started server's standard output
  that is no message is kept as `stray` (T-13).
- **Two revisions.** In 2026-07-28 every request carries its version, the client's capabilities
  and its name in `_meta`, with no handshake; in 2025-06-18 the client opens with `initialize`.
- **The client** declares tasks unless it is made without. A call answered with a task is asked
  about with `tasks/get` until it has ended, and what it said of itself is kept in order.
- **An answer that is none** — no connection, no JSON-RPC answer, none in time — is a `Refused`,
  an AssertionError: the scenario fails, and does not error.
"""
import hashlib
import http.client
import json
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MODERN, OLDER = "2026-07-28", "2025-06-18"
MCP = "io.modelcontextprotocol/"
TASKS = MCP + "tasks"
KEY, CLASS, COMPLAINT = "drome/idempotencyKey", "drome/class", "drome/complaint"
NAMED = ("tools/call", "tasks/get", "tasks/cancel", "resources/read")
WAIT = 120.0
CALL_WAIT = 900.0


class Refused(AssertionError):
    pass


def short(value, n=700):
    return json.dumps(value, default=repr)[:n]


def events(raw):
    """The JSON documents of a `text/event-stream` body."""
    out, data = [], []
    for line in [*raw.decode("utf-8", "replace").splitlines(), ""]:
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line.strip() and data:
            try:
                out.append(json.loads("\n".join(data)))
            except ValueError:
                pass
            data = []
    return out


def answers(message, ident):
    return (isinstance(message, dict) and message.get("id") == ident
            and ("result" in message or "error" in message))


class Http:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def request(self, method, url, data=None, headers=None, timeout=WAIT):
        """(status, body, headers); a refusal is an answer."""
        req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read(), {k.lower(): v for k, v in e.headers.items()}
        except (OSError, http.client.HTTPException) as e:
            raise Refused(f"{method} {url} was not answered: {type(e).__name__}: {e}") from None

    def send(self, message, headers, timeout):
        """The answer to `message`, None for a notification, with the answer's headers."""
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **headers}
        status, raw, got = self.request("POST", self.url, json.dumps(message).encode(), headers, timeout)
        if "id" not in message:
            return None, got
        if "text/event-stream" in got.get("content-type", ""):
            found = events(raw)
        else:
            try:
                found = [json.loads(raw)]
            except ValueError:
                found = []
        found = [m for m in found if answers(m, message["id"])]
        if not found:
            raise Refused(f"{message['method']} was answered {status} {raw[:400]!r}, which is no JSON-RPC answer")
        return found[-1], got


class Sending:
    """A PUT of `data`, of which only as much has been sent as was asked for."""

    def __init__(self, url, data, timeout=WAIT):
        at = urllib.parse.urlsplit(url)
        self.data, self.sent = data, 0
        self.conn = http.client.HTTPConnection(at.hostname, at.port, timeout=timeout)

        def open_():
            self.conn.putrequest("PUT", at.path)
            self.conn.putheader("Content-Type", "application/octet-stream")
            self.conn.putheader("Content-Length", str(len(data)))
            self.conn.endheaders()
        self.tried(open_)

    def tried(self, step):
        try:
            return step()
        except (OSError, http.client.HTTPException) as e:
            self.close()
            raise Refused(f"the PUT, after {self.sent} of its {len(self.data)} bytes, failed: "
                          f"{type(e).__name__}: {e}") from None

    def send(self, upto):
        """The bytes up to number `upto`, sent."""
        self.tried(lambda: self.conn.send(self.data[self.sent:upto]))
        self.sent = upto

    def finish(self):
        """The rest of the bytes, sent: the status the PUT is answered."""
        self.send(len(self.data))
        return self.tried(lambda: self.conn.getresponse().status)

    def close(self):
        self.conn.close()


class Stdio:
    def __init__(self, stdin, stdout, log=lambda: ""):
        self.stdin, self.stdout, self.log = stdin, stdout, log
        self.lock = threading.Lock()
        self.waiting, self.stray = {}, []
        self.ended = False
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in iter(self.stdout.readline, b""):
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            if not isinstance(message, dict):
                self.stray.append(line.decode("utf-8", "replace"))
                continue
            with self.lock:
                box = self.waiting.get(message.get("id"))
            if box is not None and ("result" in message or "error" in message):
                box.put(message)
        with self.lock:
            self.ended = True
            for box in self.waiting.values():
                box.put(None)

    def send(self, message, headers, timeout):
        ident, box = message.get("id"), queue.Queue()
        with self.lock:
            if self.ended:
                raise Refused(f"the server had ended before {message['method']}: it wrote {self.log()[-800:]!r}")
            if ident is not None:
                self.waiting[ident] = box
        try:
            try:
                self.stdin.write(json.dumps(message).encode() + b"\n")
                self.stdin.flush()
            except (OSError, ValueError) as e:
                raise Refused(f"{message['method']} could not be sent: {e}; the server wrote "
                              f"{self.log()[-800:]!r}") from None
            if ident is None:
                return None, {}
            try:
                got = box.get(timeout=timeout)
            except queue.Empty:
                raise Refused(f"{message['method']} was not answered within {timeout:.0f} s: the server wrote "
                              f"{self.log()[-800:]!r}") from None
            if got is None:
                raise Refused(f"the server ended before it answered {message['method']}: it wrote "
                              f"{self.log()[-800:]!r}")
            return got, {}
        finally:
            with self.lock:
                self.waiting.pop(ident, None)


class Answer:
    """What one request was answered: a result or an error, and how long it took."""

    def __init__(self, method, message, took):
        self.method, self.message, self.took = method, message, took
        self.result, self.error = message.get("result"), message.get("error")

    def ok(self):
        """The result; fails when the request was answered an error."""
        if not isinstance(self.result, dict):
            raise Refused(f"{self.method} was answered {short(self.message)}, not a result")
        return self.result

    def said(self):
        return short(self.message)


class Client:
    _ids = iter(range(1, 1 << 40))
    _lock = threading.Lock()

    def __init__(self, transport, revision=MODERN, tasks=True):
        self.transport, self.revision = transport, revision
        self.tasks = tasks and revision == MODERN
        self.session = None
        self.opened = None

    def meta(self, key=None):
        out = {}
        if self.revision == MODERN:
            out = {MCP + "protocolVersion": MODERN,
                   MCP + "clientCapabilities": {"extensions": {TASKS: {}}} if self.tasks else {},
                   MCP + "clientInfo": {"name": "academia-behaviour-tests", "version": "1"}}
        if key:
            out[KEY] = key
        return out

    def headers(self, method, name):
        if self.revision == MODERN:
            out = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method}
            if method in NAMED and name:
                out["Mcp-Name"] = name
            return out
        out = {"MCP-Protocol-Version": OLDER} if self.opened else {}
        if self.session:
            out["Mcp-Session-Id"] = self.session
        return out

    def ask(self, method, params=None, name=None, key=None, timeout=WAIT):
        if self.revision == OLDER and self.opened is None and method != "initialize":
            self.open().ok()
        with Client._lock:
            ident = next(Client._ids)
        params = dict(params or {})
        meta = self.meta(key)
        if meta:
            params["_meta"] = meta
        began = time.monotonic()
        message, headers = self.transport.send(
            {"jsonrpc": "2.0", "id": ident, "method": method, "params": params},
            self.headers(method, name), timeout)
        if method == "initialize":
            self.session = headers.get("mcp-session-id")
        return Answer(method, message, time.monotonic() - began)

    def open(self):
        """The handshake of 2025-06-18: the answer to `initialize`."""
        got = self.ask("initialize", {"protocolVersion": OLDER, "capabilities": {},
                                      "clientInfo": {"name": "academia-behaviour-tests", "version": "1"}})
        self.opened = got
        if isinstance(got.result, dict):
            self.transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"},
                                self.headers("notifications/initialized", None), WAIT)
        return got

    def tools(self):
        """{name: its entry} of what `tools/list` answers."""
        return self.listed("tools/list", "tools", "name")

    def resources(self):
        """{uri: its entry} of what `resources/list` answers."""
        return self.listed("resources/list", "resources", "uri")

    def listed(self, method, field, by):
        out, params = {}, {}
        while True:
            result = self.ask(method, params).ok()
            entries = result.get(field)
            if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
                raise Refused(f"{method} was answered {short(result)}, with no list at {field!r}")
            for e in entries:
                if e.get(by) in out:
                    raise Refused(f"{method} lists {e.get(by)!r} twice")
                out[e.get(by)] = e
            if not result.get("nextCursor"):
                return out
            if params.get("cursor") == result["nextCursor"]:
                raise Refused(f"{method} answers the same cursor again: {params['cursor']!r}")
            params = {"cursor": result["nextCursor"]}

    def text(self, uri):
        """The one text a resource's read answers."""
        contents = self.ask("resources/read", {"uri": uri}, name=uri).ok().get("contents")
        if not (isinstance(contents, list) and len(contents) == 1 and isinstance(contents[0], dict)
                and isinstance(contents[0].get("text"), str)):
            raise Refused(f"the read of {uri} was answered {short(contents)}, not one text")
        return contents[0]["text"]

    def call(self, tool, arguments, key=None, timeout=WAIT):
        """One `tools/call`, and what it was answered at once."""
        return Call(self, tool, arguments, self.ask("tools/call", {"name": tool, "arguments": arguments},
                                                    name=tool, key=key, timeout=timeout))

    def run(self, tool, arguments, wait=CALL_WAIT):
        """One call, awaited until it has ended."""
        return self.call(tool, arguments, timeout=wait).finish(wait)

    def view(self, run, wait=CALL_WAIT):
        """The run viewed until it no longer works: the last view."""
        deadline = time.monotonic() + wait
        while True:
            got = self.call("view", {"run": run})
            if got.good().get("state") != "working":
                return got
            if time.monotonic() > deadline:
                raise Refused(f"the run {run} had not ended after {wait:.0f} s: {got.said()}")
            time.sleep(1)


class Call:
    """One call: how it was first answered, and, once it has ended, its result.

    `task` is the task's last state, None for a call answered in the call; `seen` is each state
    the client was shown as (status, statusMessage), in order, without repeats."""

    def __init__(self, client, tool, arguments, first):
        self.client, self.tool, self.arguments, self.first = client, tool, arguments, first
        self.took = first.took
        self.began = time.monotonic() - first.took
        self.task, self.result, self.seen = None, None, []
        if isinstance(first.result, dict):
            if first.result.get("resultType") == "task":
                self.show(first.result)
            else:
                self.result = first.result

    def show(self, task):
        if self.task is not None and task.get("taskId") not in (None, self.task.get("taskId")):
            raise Refused(f"the task {self.task.get('taskId')} was answered as {task.get('taskId')!r}")
        self.task = task if self.task is None else {**task, "taskId": self.task.get("taskId")}
        state = task.get("status"), task.get("statusMessage")
        if not self.seen or self.seen[-1] != state:
            self.seen.append(state)

    def statuses(self):
        """Each distinct status message in a row, in the order it was shown."""
        out = []
        for _, message in self.seen:
            if message and (not out or out[-1] != message):
                out.append(message)
        return out

    def get(self):
        self.show(self.client.ask("tasks/get", {"taskId": self.task["taskId"]}, name=self.task["taskId"]).ok())
        return self.task

    def cancel(self):
        return self.client.ask("tasks/cancel", {"taskId": self.task["taskId"]}, name=self.task["taskId"])

    def pause(self):
        poll = self.task.get("pollIntervalMs")
        time.sleep(max(0.1, min(2.0, (poll if isinstance(poll, (int, float)) else 1000) / 1000)))

    def until(self, done, wait, what):
        """The task asked about until `done()`; fails after `wait` seconds."""
        deadline = time.monotonic() + wait
        while not done():
            if time.monotonic() > deadline:
                raise Refused(f"the task of {self.tool} did not reach {what} within {wait:.0f} s: "
                              f"it showed {self.seen[-4:]}")
            self.pause()
            self.get()

    def finish(self, wait=CALL_WAIT):
        """Until the call has ended, and its result is there when its task gives one."""
        if self.task is not None and self.result is None:
            self.until(lambda: self.task.get("status") != "working", wait, "its end")
            if isinstance(self.task.get("result"), dict):
                self.result = self.task["result"]
            self.took = time.monotonic() - self.began
        return self

    # --- the result, read

    def answer(self):
        """The call's result; fails when it has none."""
        if self.result is None:
            raise Refused(f"the call of {self.tool} gave no result: {self.said()}")
        return self.result

    def structured(self):
        got = self.answer().get("structuredContent")
        return got if isinstance(got, dict) else {}

    def good(self):
        """The structured content of a result that is no error."""
        if self.answer().get("isError"):
            raise Refused(f"{self.tool} answered an error: {self.said()}")
        return self.structured()

    def meta(self):
        got = self.answer().get("_meta")
        return got if isinstance(got, dict) else {}

    def text(self):
        content = self.answer().get("content")
        return "\n".join(c.get("text") or "" for c in (content if isinstance(content, list) else [])
                         if isinstance(c, dict) and c.get("type") == "text")

    def said(self):
        return short(self.result if self.result is not None else self.task or self.first.message, 1200)


# --- artifacts


def name_of(data):
    """The object that names `data` as an artifact (T-11)."""
    return {"artifact": "sha256:" + hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def digest_of(data):
    return name_of(data)["artifact"]


def hex_of(named, what="the result"):
    """The digest, in hexadecimal, of the artifact `named` names; fails when it names none."""
    got = named.get("artifact") if isinstance(named, dict) else None
    size = named.get("bytes") if isinstance(named, dict) else None
    if not (isinstance(got, str) and got.startswith("sha256:") and len(got) == 71
            and set(got[7:]) <= set("0123456789abcdef")
            and isinstance(size, int) and not isinstance(size, bool)):
        raise Refused(f"{what} names no artifact, as sha256:<hex> and its bytes: {short(named)}")
    return got[7:]


def checked(named, data, where):
    """`data`, once it is what `named` names."""
    if name_of(data) != {"artifact": named["artifact"], "bytes": named["bytes"]}:
        raise Refused(f"{where} holds {name_of(data)}, not what the result names: {short(named)}")
    return data
