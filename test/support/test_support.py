"""The self-tests of what the steps rely on, with no academia and no image:

    python3 -m unittest discover -s test/support -t test

The containers' tests need `ctr`, and run programs of the host in a container whose root is made
of its own folders: no image is built, pulled or imported. They are skipped where there is no
`ctr`, as on Windows.
"""
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from support import cleanup, commands, containers, data, images, mcp, outcomes, phrases, servers, tokens, weights
from support.world import World

TEST = Path(__file__).resolve().parents[1]
FAKE = TEST / "doubles" / "fake_academia.py"


# --- the client


class OverHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = subprocess.Popen([sys.executable, str(FAKE), "--http", "127.0.0.1:0"], stderr=subprocess.PIPE)
        line = cls.server.stderr.readline().decode()
        cls.http = mcp.Http(servers.READY.search(line).group(1))

    @classmethod
    def tearDownClass(cls):
        cls.server.kill()
        cls.server.wait()
        cls.server.stderr.close()

    def test_a_list_of_two_pages(self):
        self.assertEqual(list(mcp.Client(self.http).tools()), ["echo", "fail", "count"])

    def test_a_call_answered_as_an_event(self):
        call = mcp.Client(self.http).run("echo", {"a": [1, "é"]})
        self.assertEqual(call.good(), {"a": [1, "é"]})
        self.assertIsNone(call.task)

    def test_an_error_result(self):
        call = mcp.Client(self.http).run("fail", {"class": "budget"})
        self.assertEqual((call.meta()[mcp.CLASS], call.text()), ("budget", "it failed"))
        with self.assertRaises(mcp.Refused):
            call.good()

    def test_a_task_and_every_status(self):
        call = mcp.Client(self.http).run("count", {"n": 3})
        self.assertEqual(call.good(), {"counted": 3})
        self.assertEqual(call.statuses(), ["starting on cpu", "step 1 of 3", "step 2 of 3", "step 3 of 3"])
        self.assertEqual([s for s, _ in call.seen], ["working"] * 4 + ["completed"])

    def test_a_task_cancelled(self):
        call = mcp.Client(self.http).call("count", {"n": 10_000})
        call.cancel().ok()
        call.finish(5)
        self.assertEqual(call.task["status"], "cancelled")
        with self.assertRaises(mcp.Refused):
            call.answer()

    def test_a_task_that_does_not_end(self):
        with self.assertRaises(mcp.Refused):
            mcp.Client(self.http).call("count", {"n": 10_000}).finish(0.5)

    def test_a_client_with_no_tasks(self):
        for client in (mcp.Client(self.http, tasks=False), mcp.Client(self.http, mcp.OLDER)):
            call = client.run("count", {"n": 3})
            self.assertIsNone(call.task)
            self.assertEqual(call.good()["run"], "r1")

    def test_the_older_revision_opens_with_its_handshake(self):
        client = mcp.Client(self.http, mcp.OLDER)
        self.assertEqual(client.tools()["echo"]["name"], "echo")
        self.assertEqual(client.opened.ok()["protocolVersion"], mcp.OLDER)
        seen = mcp.Client(self.http).ask("server/discover").ok()["seen"]
        at = len(seen) - 1 - seen[::-1].index("initialize")
        self.assertEqual(seen[at + 1], "notifications/initialized")

    def test_artifacts(self):
        body = b"some bytes"
        named = mcp.name_of(body)
        url = f"{self.http.url}/artifacts/{mcp.hex_of(named)}"
        self.assertEqual(self.http.request("GET", url)[0], 404)
        self.assertEqual(self.http.request("PUT", url, body + b"!")[0], 400)
        self.assertEqual(self.http.request("PUT", url, body)[0], 204)
        self.assertEqual(mcp.checked(named, self.http.request("GET", url)[1], "it"), body)
        with self.assertRaises(mcp.Refused):
            mcp.checked(named, body + b"!", "it")

    def test_what_is_no_answer_fails(self):
        with self.assertRaises(AssertionError):
            mcp.Client(self.http).ask("nonsense")
        with self.assertRaises(AssertionError):
            mcp.Client(mcp.Http("http://127.0.0.1:9/mcp")).ask("server/discover", timeout=2)
        answer = mcp.Client(self.http).ask("no/such")
        self.assertEqual(answer.error["code"], -32602)
        with self.assertRaises(AssertionError):
            answer.ok()

    def test_what_names_no_artifact(self):
        good = mcp.name_of(b"x")
        for bad in (None, {}, "sha256:", {**good, "bytes": True}, {**good, "bytes": None},
                    {**good, "artifact": good["artifact"][:-1] + "G"}, phrases.ABSENT):
            with self.assertRaises(mcp.Refused):
                mcp.hex_of(bad)


class OverStdio(unittest.TestCase):
    def start(self, *args):
        p = subprocess.Popen([sys.executable, str(FAKE), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p, mcp.Stdio(p.stdin, p.stdout)

    def test_calls_of_both_revisions(self):
        _, stdio = self.start()
        self.assertEqual(mcp.Client(stdio).run("count", {"n": 2}).good(), {"counted": 2})
        _, stdio = self.start()
        self.assertEqual(mcp.Client(stdio, mcp.OLDER).run("echo", {"a": 1}).good(), {"a": 1})

    def test_a_line_that_is_no_message_is_kept(self):
        p, stdio = self.start("--stray")
        mcp.Client(stdio).tools()
        self.assertEqual([s.strip() for s in stdio.stray], ["a line that is no message"])

    def test_a_server_that_has_ended_fails_the_request(self):
        p, stdio = self.start()
        client = mcp.Client(stdio)
        client.tools()
        p.stdin.close()
        p.wait(10)
        with self.assertRaises(mcp.Refused):
            client.ask("tools/list", timeout=5)


# --- the files


def gguf(meta, names):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(meta))
    for key, value in meta.items():
        out += string(key)
        if isinstance(value, int):
            out += struct.pack("<II", 4, value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(string, value))
        else:
            out += struct.pack("<I", 8) + string(value)
    for name in names:
        out += string(name) + struct.pack("<IQQIQ", 2, 4, 4, 0, 0)
    return out


class Files(unittest.TestCase):
    META = {"general.architecture": "llama", "llama.block_count": 2, "tokenizer.ggml.tokens": ["a", "b"]}

    def test_a_gguf_and_its_layers(self):
        got = weights.Gguf(gguf(self.META, ["token_embd.weight", "blk.0.a", "blk.1.a"]))
        self.assertEqual((got.blocks(), got.layers(), got.layer_problems()), (2, {0, 1}, []))
        self.assertEqual(got.meta["tokenizer.ggml.tokens"], ["a", "b"])
        self.assertEqual(len(weights.Gguf(gguf(self.META, ["blk.0.a", "blk.2.a"])).layer_problems()), 2)

    def test_what_is_no_gguf_fails(self):
        whole = gguf(self.META, ["blk.0.a"])
        for bad in (b"", b"GGUX" + whole[4:], whole[:30], whole[:-4]):
            with self.assertRaises((AssertionError, struct.error)) as raised:
                weights.Gguf(bad)
            self.assertIsInstance(raised.exception, AssertionError)

    def test_the_tiny_models_parameters(self):
        shapes = weights.tensors((tokens.TINY / "model.safetensors").read_bytes())
        config = json.loads((tokens.TINY / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(shapes["model.embed_tokens.weight"], [config["vocab_size"], config["hidden_size"]])
        # 2 embeddings, 2 layers of 4 projections, 3 of the MLP and 2 norms, and the last norm.
        self.assertEqual(weights.parameters(shapes), 2 * 512 * 64 + 2 * (4 * 64 * 64 + 3 * 64 * 128 + 2 * 64) + 64)
        for bad in (b"", b"\x05", b"\x08\0\0\0\0\0\0\0notjson!"):
            with self.assertRaises(weights.Bad):
                weights.tensors(bad)

    def test_a_tar_changed(self):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as tar:
            for name in ("./a", "./model.gguf"):
                info = tarfile.TarInfo(name)
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
        got = weights.changed(out.getvalue(), drop=("model.gguf",), add={"hf/b": b"yy"})
        self.assertEqual(weights.members(got), {"a": b"x", "hf/b": b"yy"})
        with self.assertRaises(weights.Bad):
            weights.members(b"this is no tar" * 100)


class Data(unittest.TestCase):
    def test_examples(self):
        lengths = data.lengths(data.pairs())
        self.assertEqual(len(set(lengths)), 8)
        self.assertLessEqual(max(lengths), 512)
        self.assertEqual(data.lengths([data.long_example(600), data.long_example(700)]), [600, 700])

    def test_bs_60s_file(self):
        lines = data.bad_file().decode().splitlines()
        self.assertEqual(len(lines), 10)
        self.assertEqual(json.loads(lines[2])["messages"][-1]["role"], "user")
        with self.assertRaises(ValueError):
            json.loads(lines[5])
        self.assertEqual(json.loads(lines[8])["messages"][0]["role"], "tool")
        good = data.good_file().decode().splitlines()
        self.assertEqual(good, [line for n, line in enumerate(lines, 1) if n not in (3, 6, 9)])

    def test_documents(self):
        for body, n in ((data.documents(3), 3), (data.big(1 << 20), None)):
            lines = body.decode().splitlines()
            self.assertEqual(lines[0], "---")
            self.assertTrue(n is None or lines.count("---") == n)
            self.assertNotIn("---\n---", body.decode())

    def test_the_drawn_string(self):
        got = data.printable()
        self.assertEqual((len(got), got), (64, data.printable()))
        self.assertTrue(got.isascii() and got.isprintable() and "\\" not in got)

    def test_every_byte_has_a_token(self):
        tokenizer = tokens.tiny()
        self.assertEqual(len(set(tokens.BYTES.values())), 256)
        self.assertEqual([tokenizer.ids[c] for c in tokens.BYTES.values()].count(None), 0)
        self.assertEqual(len(tokenizer.encode("<|im_start|>")), 1)
        self.assertEqual(len(tokenizer.encode("~" * 50)), 50)


# --- the phrases


class Phrases(unittest.TestCase):
    def test_given(self):
        args, bad = phrases.given('for 20 steps with a checkpoint every 5, a "max_seq_len" of 512 and the device '
                                  '"cpu", the model "tiny" and the examples "pairs" and "bad", an example whose '
                                  'one sequence is of 600 tokens')
        self.assertEqual(bad, 600)
        self.assertEqual(args, {"steps": 20, "checkpoint_every": 5, "max_seq_len": 512, "device": "cpu",
                                "model": phrases.Named(["tiny"], False),
                                "examples": phrases.Named(["pairs", "bad"], True)})
        _, bad = phrases.given('the examples "pairs" and "bad", which holds no message from "user"')
        self.assertEqual(bad, "no user")
        args, _ = phrases.with_given({"device": "cpu", "steps": 50},
                                     'no device, 2 steps, "separator" "---" and a batch of 4 windows of 128 tokens')
        self.assertEqual(args, {"steps": 2, "separator": "---", "batch": 4, "seq_len": 128})

    def test_gives(self):
        self.assertEqual(
            phrases.gives('"base" as the digest of "tiny", "examples" as the digests of "pairs", "exampleCount" 8, '
                          'rank 8, the targets, a learning rate of 0.01, 20 steps, "base" as null and "epochs" 2.5'),
            [("base", "digest", "tiny"), ("examples", "digests", "pairs"), ("exampleCount", "same", 8),
             ("lora.rank", "same", 8), ("lora.targets", "there", None), ("lr", "same", 0.01),
             ("steps", "same", 20), ("base", "same", None), ("epochs", "same", 2.5)])

    def test_what_is_not_known_is_not_passed_over(self):
        for read in (phrases.given, phrases.gives):
            with self.assertRaises(phrases.Unknown):
                read("20 steps and something else")

    def test_how_a_call_is_made(self):
        m = phrases.made('is called on that server with "test_end" "server:error", declaring no tasks, and is viewed '
                         "once it has ended")
        self.assertEqual((m.group("where"), m.group("after")), ("that server", 'with "test_end" "server:error"'))
        self.assertTrue(m.group("viewed"))
        for text, where in (("is called on that server again with rank 4", "that server again"),
                            ('with "gguf_type" "q4_k_m" is called on it with "test_end" "quantizer:memory"', "it"),
                            ("with rank 4 and a checkpoint every 2 is called on the second server", "the second server")):
            self.assertEqual((phrases.made(text).group("where", "viewed")), (where, None))
        with self.assertRaises(phrases.Unknown):
            phrases.made("is called on another server")

    def test_what_a_text_names(self):
        def missing(text, wanted):
            return phrases.not_named(text, wanted, lambda how, name: {"digest": "ab" * 32, "tokens": 45}[how])

        wanted = 'step 3, the tokens of the sequence of "one" and 5 s'
        self.assertEqual(missing("step 3 of 20, an example of 45 tokens, did not finish in 5 s", wanted), [])
        self.assertEqual(missing("step 3 of 20, an example of 45 tokens, did not finish in 5 seconds", wanted), [])
        self.assertEqual(len(missing("step 30, an example of 145 tokens, not in 15 s", wanted)), 3)
        self.assertEqual(missing("it declares 3 layers and holds no tensor of layer 2", "3 layers and layer 2"), [])
        self.assertEqual(len(missing("it declares 13 layers and no layer 21", "3 layers and layer 2")), 2)
        self.assertEqual(missing("memory: 1900 MiB of 2048 MiB", "1900 and 2048"), [])
        self.assertEqual(len(missing("memory: 11900 MiB of 20480 MiB", "1900 and 2048")), 2)
        self.assertEqual(missing(f"sha256:{'ab' * 32} is one", 'the digest of "tiny"'), [])
        self.assertEqual(missing("2 GPUs were given", '"2 GPUs"'), [])

    def test_a_name_is_found_whole(self):
        for text, name in (("pretrain takes no argument max_seq_len", "seq_len"),
                           ("it has pretrain, answer and view", "train"), ("the latest", "test"),
                           ("12 GPUs were given", "2 GPUs"), ("line 30: it is not JSON", "line 3"),
                           ("1600 tokens", "600"), ("600 tokens, the limit 5120", "512"),
                           ("xpus", "xpu"), ("FILENAME is required", "FILE")):
            self.assertFalse(phrases.holds(text, name), (text, name))
        for text, name in (("it takes batch, seq_len, steps", "seq_len"), ("`train`", "train"),
                           ("my-test-gpu-kind", "test-gpu"), ("with no --files.", "--files"), ("2 GPUs given", "2 GPUs"),
                           ("/a/../x/b", "../x"), ("line 3: it", "line 3"), ("has 600tokens, 512 at most", "600"),
                           ("the device xpu:0, not cpu", "xpu:0"), ("--device=cpu", "cpu"), ("not UTF-8: x", "UTF-8")):
            self.assertTrue(phrases.holds(text, name), (text, name))
        missing = phrases.not_named("pretrain takes no argument max_seq_len", '"max_seq_len" and "seq_len"', None)
        self.assertEqual(missing, ["seq_len"])

    def test_values_are_compared_as_json(self):
        self.assertTrue(phrases.equal(20, 20.0))
        self.assertFalse(phrases.equal(1, True))
        self.assertFalse(phrases.equal(0, None))
        self.assertIs(phrases.at({"a": 1}, "a.b"), phrases.ABSENT)

    def test_every_phrase_of_every_feature_is_known(self):
        """Each step with phrases in it, given to the reader its definition gives it to."""
        try:
            from behave.parser import parse_file
        except ImportError:
            self.skipTest("behave is not installed")
        called = re.compile(r'the (?:fine-tune|pretraining) (.+)')
        with_ = re.compile(r'"train" with (.+) is called on a server|a first server of "shared", on which "train" with '
                           r"(.+) is working on \d+ steps|.*\bthe fine-tune with (.+) is stalled at step \d+")
        counts = {"given": 0, "gives": 0, "named": 0}
        for path in sorted((TEST / "features").glob("part-*.feature")):
            for scenario in parse_file(str(path)).walk_scenarios():
                for step in [*scenario.background_steps, *scenario.steps]:
                    text = step.name
                    with self.subTest(step=text):
                        if m := re.fullmatch(r'"[\w -]+" is a call of "\w+" with (.+)|"\w+" is called on '
                                             r"(?:a server|that server|it) (.+)", text):
                            phrases.given(m.group(1) or m.group(2))
                            counts["given"] += 1
                        elif m := with_.fullmatch(text):
                            phrases.given(next(filter(None, m.groups())))
                            counts["given"] += 1
                        elif m := called.fullmatch(text):
                            parts = phrases.made(m.group(1))
                            for part in filter(None, parts.group("before", "after")):
                                phrases.given(part)
                            counts["given"] += 1
                        elif m := re.fullmatch(r'(?:its|the weights\') "academia\.json" gives (?!exactly)(.+)', text):
                            phrases.gives(m.group(1))
                            counts["gives"] += 1
                        elif m := re.fullmatch(r"(?:.* )?(?:naming|its reason holding|its text names) (.+?)"
                                               r"(?: and says .+)?", text) if step.step_type == "then" else None:
                            if text.endswith("naming a weights artifact"):
                                continue        # a result's, and no list of phrases
                            if scenario.filename.endswith("part-2-training.feature") or "its text names" in text:
                                if "complaint naming" not in text or "reason holding" in text:
                                    phrases.told(m.group(1).rpartition("its reason holding ")[2])
                                    counts["named"] += 1
        self.assertTrue(all(n > 10 for n in counts.values()), counts)


# --- what a command refused, and the reasons of train and validate


class Outcomes(unittest.TestCase):
    USAGE = "usage: academia serve [-h] [--http ADDRESS] [--state DIRECTORY]\n" \
            "                      [--device DEVICE] [--files DIRECTORY]\n"

    def test_an_option_in_the_usage_is_not_refused(self):
        error = "academia serve: error: the following arguments are required: --state\n"
        for text in (self.USAGE + error, self.USAGE, error, "",
                     "usage: academia serve [--http ADDRESS] [--device DEVICE]\n" + error,
                     # A wrap inside a bracket, and a usage after the message.
                     "usage: academia serve [--http ADDRESS |\n--device DEVICE]\n" + error,
                     error + "\nUsage: academia serve [--http ADDRESS]\n   [--device DEVICE]\n",
                     # A whole help, and another option that begins or ends alike.
                     self.USAGE + "\noptions:\n  --http ADDRESS  where\n  --device DEVICE\n      one\n" + error,
                     "academia serve: --device-map is not known\n", "academia serve: --no--device\n"):
            self.assertFalse(outcomes.refuses(text, "--device"), text)
            self.assertFalse(outcomes.refuses(text.replace("--device", "--web"), "--web"), text)

    def test_a_refusal_in_any_form(self):
        for text in ("--device gpu: this image has no such device\n",
                     "academia: cannot serve: `--device` is cuda:0\n",
                     "Error: --device=gpu is none\n",
                     self.USAGE + "academia serve: error: --device gpu: give cpu or xpu:0\n",
                     self.USAGE + "academia serve: error: argument --device: expected one argument\n",
                     self.USAGE + "\n  --device cpu is for --http\n",
                     self.USAGE + "  cannot use --device cuda:0 here\n",
                     "give --device one of the image's:\n  cpu, xpu:0\n" + self.USAGE,
                     "Usage: academia serve [OPTIONS]\nTry 'academia serve --help'.\n\nError: --device: gpu\n",
                     "options:\n  --http ADDRESS\nacademia serve: --device gpu is none\n"):
            self.assertTrue(outcomes.refuses(text, "--device"), text)

    def test_a_device_in_the_first_line(self):
        url = "http://127.0.0.1:8080/mcp"
        for line in (f"academia serve: MCP at {url}, the device cpu, state under /s", f"academia serve: MCP at {url} on cpu",
                     f"academia serve: MCP at {url},cpu", f"academia serve: MCP at {url} (cpu)"):
            self.assertTrue(outcomes.names_device(line, url, "cpu"), line)
        for line in (f"academia serve: MCP at {url}, the device xpu:0", f"academia serve: MCP at {url}, 4 cpus"):
            self.assertFalse(outcomes.names_device(line, url, "cpu"), line)
        self.assertFalse(outcomes.names_device("academia serve: MCP at http://cpu:1/mcp", "http://cpu:1/mcp", "cpu"))

    REASONS = ("its last message is from user, not assistant", "it is not JSON: Expecting value",
               "its message 0 has the role 'tool'")

    def test_validates_line_is_trains_whole_reason(self):
        for reason in self.REASONS:
            for n, line in ((3, f"line 3: not a training example: {reason}"),
                            (None, f"not a training example: {reason}")):
                self.assertEqual(outcomes.line_problems(line, n, line), [])

    def test_a_line_that_is_not_trains_whole_reason(self):
        cuts = {
            "its first word": lambda r: r.split(" ", 1)[1], "its first letter": lambda r: r[1:],
            "its last word": lambda r: r.rsplit(" ", 1)[0], "its last letter": lambda r: r[:-1],
            "both ends": lambda r: r[4:-4], "all but a letter": lambda r: r[0], "all of it": lambda r: "",
        }
        for reason in self.REASONS:
            for n, begins in ((3, "line 3: not a training example: "), (None, "not a training example: ")):
                for what, cut in cuts.items():
                    # Either one has lost a part of the reason, every reason in the same way or not.
                    self.assertTrue(outcomes.line_problems(begins + cut(reason), n, begins + reason), what)
                    self.assertTrue(outcomes.line_problems(begins + reason, n, begins + cut(reason)), what)

    def test_a_line_in_another_form(self):
        reason = self.REASONS[0]
        whole = f"line 3: not a training example: {reason}"
        for trained in (f"not a training example: {reason} (line 3)", f"not a training example: line 3: {reason}",
                        f"line 30: not a training example: {reason}", f"line 3: {reason}", reason, whole + ".",
                        " " + whole, f"the artifact: {whole}"):
            self.assertTrue(outcomes.line_problems(whole, 3, trained), trained)
            # Nor where the two agree on it: FS-47 gives the line's form.
            if trained != whole + ".":
                self.assertTrue(outcomes.line_problems(trained, 3, trained), trained)
        self.assertTrue(outcomes.line_problems(whole, None, whole))
        self.assertTrue(outcomes.line_problems("line 3: not a training example: ", 3, "line 3: not a training example: "))


# --- cleaning up


class Cleanup(unittest.TestCase):
    def setUp(self):
        cleanup._noted.clear()
        self.addCleanup(cleanup._noted.clear)
        self.done = []

    def good(self, name):
        return lambda: self.done.append(name)

    def bad(self, name):
        def step():
            self.done.append(name)
            raise images.Missing(f"{name} timed out")
        return step

    def test_every_step_is_tried(self):
        with self.assertRaises(AssertionError) as raised:
            cleanup.all_of(self.bad("a"), self.good("b"), self.bad("c"), self.good("d"))
        self.assertEqual(self.done, list("abcd"))
        self.assertIn("a timed out", str(raised.exception))
        self.assertIn("c timed out", str(raised.exception))
        cleanup.all_of(self.good("e"))

    def test_a_scenarios_end_tries_everything_and_raises_nothing(self):
        w = World()
        folder = w.folder()
        for name, kind in (("watch", w.watches), ("server", w.servers)):
            kind.append(mock.Mock(stop=self.bad(name), close=self.bad(name)))
            kind.append(mock.Mock(stop=self.good(name + " 2"), close=self.good(name + " 2")))
        w.containers.append(mock.Mock(forget=self.bad("container")))
        w.at_close += [self.bad("image"), self.good("image 2")]
        failed = w.close()
        self.assertEqual(self.done, ["watch", "watch 2", "container", "server", "server 2", "image", "image 2"])
        self.assertEqual(len(failed), 4, failed)
        self.assertFalse(folder.exists())

    def test_what_failed_is_told_together_and_once(self):
        cleanup.quietly(self.bad("a"))
        with mock.patch.object(sys, "__stderr__", io.StringIO()) as err:
            told = cleanup.tell("BS-0", ["b"])
            self.assertEqual(cleanup.tell("BS-1"), [])
        self.assertEqual(told, ["Missing: a timed out", "b"])
        self.assertEqual(err.getvalue().count("cleaning up after"), 1)
        self.assertIn("a timed out", err.getvalue())

    def test_a_server_that_cannot_be_stopped_still_loses_its_folders(self):
        server = servers.Server()
        inner = Path(tempfile.mkdtemp())
        server.container = mock.Mock(stop=self.bad("server"), folder=inner)
        with self.assertRaisesRegex(AssertionError, "server timed out"):
            server.close()
        self.assertFalse(inner.exists() or server.scratch.exists())
        server.close()      # and again, with nothing left to do

    def test_a_result_is_not_hidden_by_what_follows_it(self):
        c = mock.Mock(folder=Path("none"), forget=self.bad("forget"), stop=self.bad("stop"))
        c.wait.return_value, c.out.return_value, c.log.return_value = 3, "out", "err"
        with mock.patch.object(containers, "Container", return_value=c):
            self.assertEqual(containers.run(["x"]).status, 3)
            c.wait.return_value = None
            with self.assertRaisesRegex(images.Missing, "did not end within 5 s"):
                containers.run(["x"], timeout=5)
        self.assertEqual(self.done, ["forget", "stop", "forget"])
        self.assertEqual(len(cleanup._noted), 3)


class OnTheHost(unittest.TestCase):
    def test_a_container_is_the_builds_only_where_it_is_shown(self):
        mine, other = "academia-build-123-1", "drome-tool-check-00000123"
        after = {"old", "academia-test-9-ab", mine, other, "academia-build-1234-1", "academia-build-12-123-1"}
        shown, left = commands.after_timeout({"old"}, after, commands.BUILDS.format(pid=123))
        self.assertEqual(shown, [mine])
        self.assertEqual(left, sorted([other, "academia-build-1234-1", "academia-build-12-123-1"]))
        # One that was there before is none of it, whatever its name; and the check's never are.
        self.assertEqual(commands.after_timeout({mine}, {mine}, "academia-build-123-"), ([], []))
        self.assertEqual(commands.after_timeout(set(), {other, mine}, None), ([], sorted([mine, other])))

    def test_only_what_is_shown_is_removed_and_the_rest_is_named(self):
        removed = []
        with mock.patch.object(commands, "held", lambda: {"academia-build-5-1", "other"}), \
                mock.patch.object(commands, "remove_container", lambda c: removed.append(c) or []):
            said = commands.clear_up(set(), "academia-build-5-")
            self.assertEqual(removed, ["academia-build-5-1"])
            self.assertIn("other", said)
            self.assertIn("none was removed", commands.clear_up(None, "academia-build-5-"))
            commands.clear_up(set(), None)
        self.assertEqual(removed, ["academia-build-5-1"])
        with mock.patch.object(commands, "held", lambda: None), \
                mock.patch.object(commands, "remove_container", removed.append):
            self.assertIn("none was removed", commands.clear_up(set(), "academia-build-5-"))
        self.assertEqual(removed, ["academia-build-5-1"])

    def test_a_command_that_ends(self):
        r = commands.host([sys.executable, "-c", "import sys; print('é'); sys.exit(4)"], 60,
                          env={**os.environ, "PYTHONUTF8": "1"})
        self.assertEqual((r.returncode, r.stdout.strip()), (4, "é"))
        with self.assertRaises(images.Missing):
            commands.host(["no-such-program-of-academia"], 5)

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_a_command_that_does_not_end_is_ended_with_its_own(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        # Its child ignores SIGTERM and keeps its output open.
        script = f"trap '' TERM; sleep 60 & echo $! > {folder}/child; wait; sleep 60"
        with mock.patch.object(commands, "END_WAIT", 1), mock.patch.object(commands, "held", lambda: {"a"}):
            began = time.monotonic()
            with self.assertRaisesRegex(images.Missing, "did not end within 1 s; no container of it is left"):
                commands.host(["sh", "-c", script], 1, containers=True)
        self.assertLess(time.monotonic() - began, 30)
        child = int((folder / "child").read_text())
        deadline = time.monotonic() + 5
        while (got := containers.stat(child)) and got[1] not in "ZX" and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(got is None or got[1] in "ZX", got)


# --- the image's layers


class Layers(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(images.remove, self.folder)

    def layer(self, name, entries, kind="+zstd"):
        """A layer of `entries`, {path: bytes, a (type, target), or None for a folder}."""
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as tar:
            for path, value in entries.items():
                info = tarfile.TarInfo(path)
                info.mode = 0o555 if value is None else 0o444
                if value is None:
                    info.type = tarfile.DIRTYPE
                elif isinstance(value, tuple):
                    info.type, info.linkname = value
                else:
                    info.size = len(value)
                tar.addfile(info, io.BytesIO(value) if isinstance(value, bytes) else None)
        path = self.folder / name
        path.write_bytes(out.getvalue())
        if kind == "+zstd":
            subprocess.run(["zstd", "-q", "--rm", "-f", str(path), "-o", str(path) + ".z"], check=True)
            path = Path(str(path) + ".z")
        return ({"mediaType": "application/vnd.oci.image.layer.v1.tar" + kind, "digest": "sha256:" + name,
                 "path": str(path)}, "sha256:" + hashlib.sha256(out.getvalue()).hexdigest())

    @staticmethod
    def opened(layer):
        return images.Stream(layer, ["cat", layer["path"]])

    @unittest.skipUnless(hasattr(os, "getuid") and shutil.which("zstd"), "needs Linux and zstd")
    def test_layers_whiteouts_and_digests(self):
        one, digest = self.layer("1", {"d": None, "d/a": b"a1", "d/b": b"b1", "gone": None, "gone/x": b"x",
                                       "opaque": None, "opaque/old": b"o", "link": (tarfile.SYMTYPE, "d/a"),
                                       "hard": (tarfile.LNKTYPE, "d/a")})
        two, _ = self.layer("2", {"d/a": b"a2", "d/.wh.b": b"", ".wh.gone": b"", "opaque/new": b"n",
                                  "opaque/.wh..wh..opq": b""}, kind="")
        root = self.folder / "root"
        root.mkdir()
        images.unpack([one, two], root, self.opened)
        got = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir())
        self.assertEqual(got, ["d/a", "hard", "link", "opaque/new"])
        self.assertEqual(((root / "d/a").read_bytes(), (root / "hard").read_bytes()), (b"a2", b"a1"))
        self.assertEqual(os.readlink(root / "link"), "d/a")
        self.assertEqual(images.diff_id(one, self.opened(one)), digest)

    @unittest.skipUnless(hasattr(os, "getuid"), "needs Linux")
    def test_a_whiteout_after_its_layers_own_files(self):
        lower = {"o": None, "o/sub": None, "o/sub/old": b"1", "o/sub/deep": None, "o/sub/deep/old": b"1",
                 "o/gone": b"1", "w": None, "w/sub": None, "w/sub/old": b"1", "w/old": b"1", "kept": b"1"}
        upper = {"o/sub/new": b"2", "o/sub/deep/new": b"2", "o/.wh..wh..opq": b"",
                 "w/sub/new": b"2", ".wh.w": b""}
        for order in (list(upper), [*reversed(list(upper))]):
            with self.subTest(order=order):
                one, _ = self.layer("1", lower, kind="")
                two, _ = self.layer("2", {name: upper[name] for name in order}, kind="")
                root = Path(tempfile.mkdtemp(dir=self.folder))
                images.unpack([one, two], root, self.opened)
                got = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir())
                self.assertEqual(got, ["kept", "o/sub/deep/new", "o/sub/new", "w/sub/new"])

    def test_an_unpacking_that_failed_is_not_tried_again(self):
        img = mock.Mock(digest="sha256:" + "f" * 64, what="the image")
        img.layers.return_value = []
        tried = []

        def full(layers, part):
            tried.append(part)
            (part / "half").write_bytes(b"x")
            raise OSError(28, "No space left on device")

        with mock.patch.dict(os.environ, {"ACADEMIA_TEST_ROOTS": str(self.folder)}), \
                mock.patch.object(images, "unpack", full), mock.patch.dict(images._failed, clear=True), \
                mock.patch.dict(images._roots, clear=True):
            for _ in range(3):
                with self.assertRaisesRegex(images.Missing, "could not be unpacked.*No space left"):
                    images.unpacked(img)
        self.assertEqual(len(tried), 1)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_the_namespace_drome_is_refused(self):
        with mock.patch.dict(os.environ, {"ACADEMIA_NAMESPACE": "drome"}):
            with self.assertRaisesRegex(images.Missing, "drome"):
                images.namespace()
            with self.assertRaises(images.Missing):
                images.ctr("images", "ls")
        with mock.patch.dict(os.environ, {"ACADEMIA_NAMESPACE": "academia-tester"}):
            self.assertEqual(images.namespace(), "academia-tester")

    @unittest.skipUnless(hasattr(os, "getuid") and shutil.which("zstd"), "needs Linux and zstd")
    def test_a_layer_cut_short_fails(self):
        layer, _ = self.layer("1", {"a": os.urandom(100_000)})
        path = Path(layer["path"])
        path.write_bytes(path.read_bytes()[:50_000])
        with self.assertRaises(AssertionError):
            images.diff_id(layer, self.opened(layer))
        root = self.folder / "root"
        root.mkdir()
        with self.assertRaises(AssertionError):
            images.unpack([layer], root, self.opened)

    def test_a_path_out_of_the_root_is_refused(self):
        with self.assertRaises(AssertionError):
            images.inside(self.folder, "a/../../b")
        self.assertEqual(images.inside(self.folder, "./a/b"), self.folder / "a" / "b")
        self.assertIsNone(images.inside(self.folder, "./"))

    def test_the_listing(self):
        text = ("REF TYPE DIGEST SIZE PLATFORMS LABELS\n"
                f"docker.io/library/academia:t application/x sha256:{'a' * 64} 2.4 GiB linux/amd64 -\n")
        held = images.listed(text)
        self.assertEqual(images.find("academia:t", held), ("docker.io/library/academia:t", "sha256:" + "a" * 64))
        self.assertIsNone(images.find("academia:tt", held))
        self.assertIsNone(images.find("demia:t", held))

    def test_an_index_and_its_manifest(self):
        manifest = {"layers": [], "config": {}}
        index = {"manifests": [{"digest": "other", "platform": {"architecture": "arm64"}},
                               {"digest": "it", "platform": {"architecture": "amd64"}}]}
        self.assertEqual(images.manifest_of(index, {"it": json.dumps(manifest)}.get), manifest)
        self.assertEqual(images.manifest_of(manifest, None), manifest)

    def test_no_image_fails_saying_so(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("ACADEMIA_IMAGE", None)
            with self.assertRaisesRegex(images.Missing, "ACADEMIA_IMAGE"):
                images.Image()


# --- containers


class OnTheHostsUsr:
    """For a test case: containers whose root is the host's own /usr, read-only, with no image."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp(prefix="academia-test-self-"))
        cls.root = cls.folder / "root"
        for name in ("usr", "tmp", "proc", "sys", "dev", "run", "etc", "work"):
            (cls.root / name).mkdir(parents=True)
        for name in ("bin", "lib", "lib64", "sbin"):
            os.symlink("usr/" + name, cls.root / name)
        cls.usr = containers.bind("/usr", "/usr", True)
        cls.kw = {"root": cls.root, "base_env": ["FROM_IMAGE=yes"]}

    @classmethod
    def tearDownClass(cls):
        images.remove(cls.folder)

    def shared(self):
        folder = Path(tempfile.mkdtemp(prefix="academia-test-self-"))
        folder.chmod(0o777)
        self.addCleanup(shutil.rmtree, folder, True)
        return folder

    def run_in(self, command, mounts=(), **kw):
        return containers.run(command, [self.usr, *mounts], timeout=60, **self.kw, **kw)

    def own(self, folder):
        real = containers.run

        def run(command, mounts=(), timeout=60, **kw):
            return real(command, [self.usr, *mounts], timeout=timeout, **kw)

        with mock.patch.object(containers, "run", run):
            containers.own([folder], **self.kw)

    def start(self, command, mounts=(), **kw):
        c = containers.Container(command, [self.usr, *mounts], **self.kw, **kw)
        self.addCleanup(lambda: (c.stop(), shutil.rmtree(c.folder, True)))
        return c


@unittest.skipUnless(shutil.which("ctr"), "needs ctr")
class Containers(OnTheHostsUsr, unittest.TestCase):
    def test_status_streams_environment_and_arguments(self):
        ran = self.run_in(["sh", "-c", 'echo "$FROM_IMAGE $GIVEN $1"; echo err >&2; exit 7', "sh", "--rm"],
                          env=["GIVEN=too"])
        self.assertEqual((ran.status, ran.out, ran.err), (7, "yes too --rm\n", "err\n"))

    def test_the_root_is_read_only_and_tmp_is_not(self):
        ran = self.run_in(["sh", "-c", "touch /tmp/a && ! touch /work/a"])
        self.assertEqual(ran.status, 0, ran.said())
        ran = self.run_in(["sh", "-c", "df -k --output=size /tmp /work | tail -n 2"],
                          [containers.tmpfs("/tmp", 64), containers.tmpfs("/work", 1024)])
        self.assertEqual(ran.out.split(), [str(64 * 1024), str(1024 * 1024)], ran.said())

    def test_its_own_limits(self):
        ran = self.run_in(["sh", "-c", "cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.peak; nproc"],
                          memory=2048, cpus="0-2")
        limit, peak, cpus = map(int, ran.out.split())
        self.assertEqual((limit, cpus), (2048 << 20, 3), ran.said())
        self.assertTrue(0 < peak < 1 << 30)

    def test_what_it_writes_is_handed_back(self):
        folder = self.shared()
        self.run_in(["sh", "-c", "mkdir /data/d && echo hi > /data/d/f && chmod 700 /data/d"],
                    [containers.bind(folder, "/data")])
        self.assertTrue(containers.roots_own(folder))
        self.own(folder)
        self.assertFalse(containers.roots_own(folder))
        self.assertEqual((folder / "d" / "f").read_text(), "hi\n")

    def test_a_read_only_bind(self):
        folder = self.shared()
        ran = self.run_in(["touch", "/data/x"], [containers.bind(folder, "/data", True)])
        self.assertNotEqual(ran.status, 0)

    def test_a_command_that_is_not_there_fails(self):
        try:
            self.assertNotEqual(self.run_in(["no-such-program"]).status, 0)
        except AssertionError as e:
            self.assertIn("no-such-program", str(e))

    def test_the_double_over_standard_input_and_output(self):
        c = self.start(["python3", "-I", "/doubles/fake_academia.py"],
                       [containers.bind(FAKE.parent, "/doubles", True)], piped=True)
        stdio = mcp.Stdio(c.proc.stdin, c.proc.stdout, c.log)
        self.assertEqual(mcp.Client(stdio).run("count", {"n": 2}).good(), {"counted": 2})
        self.assertEqual(stdio.stray, [])
        c.proc.stdin.close()
        self.assertEqual(c.wait(10), 0)

    def test_the_double_at_an_endpoint(self):
        c = self.start(["python3", "-I", "/doubles/fake_academia.py", "--http", "127.0.0.1:0"],
                       [containers.bind(FAKE.parent, "/doubles", True)], net=True)
        client = mcp.Client(mcp.Http(servers.ready(c, 30)))
        self.assertEqual(client.run("count", {"n": 2}).good(), {"counted": 2})

    def test_a_server_that_does_not_serve_fails_saying_so(self):
        c = self.start(["sh", "-c", "echo it cannot >&2; exit 3"])
        with self.assertRaisesRegex(images.Missing, "it cannot"):
            servers.ready(c, 30)

    def test_processes_and_a_watch(self):
        c = self.start(["sh", "-c", "while read line; do sh -c 'sleep 30 & wait' & done; wait"], piped=True)
        deadline = time.monotonic() + 20
        while True:
            try:
                c.init()
                break
            except images.Missing:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        time.sleep(1)
        watch = containers.Watch(c)
        self.addCleanup(watch.stop)
        self.assertEqual((watch.started(), watch.new()), ({}, {}))
        c.proc.stdin.write(b"go\n")
        c.proc.stdin.flush()
        deadline = time.monotonic() + 20
        while len(watch.new()) < 2 and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(len(watch.new()), 2, watch.new())      # the child, and its own
        self.assertEqual(len(watch.started()), 1, watch.started())
        self.assertEqual(len(c.processes()), 3)
        self.assertTrue(watch.wait_gone(0.5))
        for pid, _ in list(watch.new()):
            self.assertIn(str(pid), subprocess.run(["ctr", "-n", images.namespace(), "task", "ps", c.id],
                                                   capture_output=True, text=True).stdout)
        c.stop()
        self.assertEqual(watch.wait_gone(10), {})

    def test_a_read_of_a_bound_file_moves_its_time_of_last_access(self):
        """As BS-9 looks for, with /etc/hostname bound as a server's is."""
        folder = self.shared()
        file = folder / "hostname"
        file.write_text("a word of its own\n")
        at = file.stat()
        os.utime(file, (at.st_mtime - 7200, at.st_mtime - 3600))
        before = file.stat().st_atime_ns
        mounts = [containers.bind(file, "/etc/hostname")]
        self.assertEqual(self.run_in(["true"], mounts).status, 0)
        self.assertEqual(file.stat().st_atime_ns, before, "a container that does not read it moves it")
        ran = self.run_in(["cat", "/etc/hostname"], mounts)
        self.assertEqual(ran.out, "a word of its own\n", ran.said())
        self.assertNotEqual(file.stat().st_atime_ns, before)

    def test_a_container_is_removed_when_its_signals_fail(self):
        c = self.start(["sleep", "60"])
        self.assertIsNone(c.wait(2))
        with mock.patch.object(c, "signal", side_effect=images.Missing("timed out")), \
                mock.patch.object(containers, "STOP_WAIT", 1):
            with self.assertRaisesRegex(AssertionError, "timed out"):
                c.stop()
        for kind in ("task", "container"):
            self.assertNotIn(c.id, images.ctr(kind, "ls").stdout)
        self.assertEqual(c.files, [])
        self.assertEqual(containers.remove_container(c.id), [])     # gone is gone

    def test_nothing_is_left(self):
        c = self.start(["sleep", "60"])
        c.init() if c.wait(2) is None else None
        c.stop()
        for kind in ("task", "container"):
            self.assertNotIn(c.id, images.ctr(kind, "ls").stdout)


if __name__ == "__main__":
    unittest.main()
