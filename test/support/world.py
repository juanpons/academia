"""What one scenario holds: its servers, its named artifacts, its calls, and what its steps noted."""
import json
import tempfile
from pathlib import Path

from support import data, mcp, phrases, servers, tokens, weights
from support.cleanup import every
from support.containers import CloseWatch, Container, Watch, discard
from support.outcomes import check_key


class World:
    def __init__(self):
        self.servers = []
        self.server = None          # the one the steps speak of
        self.watches = []
        self.containers = []
        self.folders = []
        self.at_close = []          # what else is to be undone at its end
        self.named = {}             # an artifact's name in the scenario: its bytes, as a list
        self.defined = {}           # "the fine-tune" and "the pretraining": (tool, arguments)
        self.calls = []
        self.viewed = None          # the last view of the last call's run, where it declared no tasks
        self.end = None             # what there was before a call with `test_end` (before_end)
        self.made = None            # (tool, arguments) of the last call, as the scenario names them
        self.files = None           # the files of the weights artifact the steps speak of
        self.blocks = None          # its GGUF's block count, once a step has read it
        self.notes = {}

    # --- servers

    def use(self, server):
        self.servers.append(server)
        self.server = server
        return server

    def endpoint(self, **options):
        return self.use(servers.Endpoint(**options))

    def started(self, **options):
        return self.use(servers.Started(**options))

    def a_server(self):
        """The scenario's server, one started now when it has none."""
        return self.server or self.endpoint()

    def again(self):
        """A started server with the last one's `/state`, which is ended."""
        return self.use(self.the_server().again())

    def the_server(self):
        if self.server is None:
            raise AssertionError("the scenario started no server before this step")
        return self.server

    def watch(self, kind=Watch):
        """A watch on the processes of the scenario's server, from now on."""
        got = kind(self.the_server().container)
        self.watches.append(got)
        return got

    def container(self, command, *args, **kw):
        got = Container(command, *args, **kw)
        self.containers.append(got)
        return got

    def folder(self):
        path = Path(tempfile.mkdtemp(prefix="academia-test-"))
        path.chmod(0o777)
        self.folders.append(path)
        return path

    def close(self):
        """Everything the scenario made is ended and removed, each whatever became of the others:
        what failed."""
        return every([*[w.stop for w in self.watches], *[c.forget for c in self.containers],
                      *[s.close for s in self.servers], *self.at_close, lambda: discard(self.folders)])

    # --- what its steps noted

    def note(self, **notes):
        self.notes.update(notes)

    def noted(self, name):
        if name not in self.notes:
            raise AssertionError(f"no step before this one gave {name}")
        return self.notes[name]

    # --- artifacts by their names

    def name(self, name, *artifacts):
        self.named[name] = list(artifacts)

    def artifacts(self, name):
        if name not in self.named:
            raise AssertionError(f"the scenario has no artifact called {name}")
        return self.named[name]

    def one(self, name):
        got = self.artifacts(name)
        if len(got) != 1:
            raise AssertionError(f"{name} is {len(got)} artifacts, not one")
        return got[0]

    def look(self, how, name):
        """What stands for a digest or for tokens in a text (phrases.not_named): those of the one
        sequence of the example called so, or with no name those of the sequence a step noted."""
        if name is None:
            return self.noted("tokens")
        body = self.one(name)
        if how == "digest":
            return mcp.digest_of(body)[7:]
        return tokens.only(json.loads(body)["messages"])

    def define_bad(self, what):
        if what is None:
            return
        self.name("bad", data.line(data.ends_with_user(9)) if what == "user"
                  else data.line(data.no_user()) if what == "no user"
                  else data.text(9, 500).encode() if what == "text" else data.long_example(what))

    # --- calls

    def wired(self, args, server):
        """The arguments of a call as they are sent: its artifacts put, and named by digest."""
        out = {}
        for k, v in args.items():
            if isinstance(v, phrases.Named):
                bodies = [b for n in v.names for b in self.artifacts(n)]
                out[k] = server.give(bodies if v.many else bodies[0])
            else:
                out[k] = v
        return out

    def call(self, tool, args, server=None, wait=mcp.CALL_WAIT):
        """One call by the client, awaited until it has ended. What the steps say of the last
        call, of its result and of its weights, they say of this one."""
        server = self.calling(tool, args, server)
        return self.keep(server.client().run(tool, self.wired(args, server), wait))

    def call_viewed(self, tool, args, server=None):
        """One call by a client that declares no tasks, its run viewed until it has ended."""
        server = self.calling(tool, args, server)
        client = server.client(tasks=False)
        call = self.keep(client.call(tool, self.wired(args, server)))
        self.viewed = client.view(check_key(call))
        return call

    def calling(self, tool, args, server):
        server = server or self.a_server()
        self.made, self.files, self.blocks = (tool, dict(args)), None, None
        self.viewed, self.end = None, None
        if "test_end" in args:
            self.before_end(server)
        return server

    def before_end(self, server):
        """What shows, afterwards, that a part of a call really ended: the processes the server
        starts, what it writes, and how many processes its memory limit has had killed."""
        if server is not self.server:
            raise AssertionError("a call with test_end is made on the scenario's own server")
        limited = getattr(server, "options", {}).get("memory")
        self.end = {"log": len(server.log()), "watch": self.watch(CloseWatch),
                    "kills": server.container.killed_for_memory() if limited else None}

    def keep(self, call):
        self.calls.append(call)
        return call

    def last(self):
        if not self.calls:
            raise AssertionError("no call was made before this step")
        return self.calls[-1]

    def remake(self):
        if self.made is None:
            raise AssertionError("no call was made before this step")
        return self.made

    def weights(self):
        """The files of the weights artifact the steps speak of: the last call's, where no step
        has given another."""
        if self.files is None:
            call = self.last()
            named = call.good().get("weights")
            self.files = weights.members(self.the_server().fetch(named, f"the result of {call.tool} at `weights`"))
        return self.files

    def document(self):
        return weights.document(self.weights())
