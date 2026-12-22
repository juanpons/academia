"""What goes wrong beside a call, and is told apart from what the call was given: a full disk, a cancel
as a run ends, a file cut short, a build that was stopped. Run as test_academia.py is, with no
GPU, no PyTorch and no MCP (`python3 -m unittest discover tests`)."""
import asyncio
import contextlib
import errno
import gzip
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE), str(ROOT)]

import build  # noqa: E402
from apart import set_up as setUpModule, tear_down as tearDownModule  # noqa: E402,F401
from academia import answer, cgroup, ending, files, gguf, paths, pretrain, probe  # noqa: E402
from academia import serve, temporary, tool, train, validate  # noqa: E402
from test_academia import Template  # noqa: E402
from test_tools import WHOLE, Folder, example, named, options, quiet  # noqa: E402

POSIX = hasattr(os, "killpg")


def full(*args, **kw):
    raise OSError(errno.ENOSPC, "No space left on device")


def tensors(size=4, held=None):
    """A safetensors file of one tensor said to be of `size` bytes, holding `held`."""
    header = json.dumps({"w": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}}).encode()
    return len(header).to_bytes(8, "little") + header + b"\0" * (size if held is None else held)


WEIGHTS = {"hf/config.json": b"{}", "hf/model.safetensors": tensors(), "hf/tokenizer.json": b"{}",
           "model.gguf": b"GGUF", "academia.json": b'{"made": "pack", "ggufType": "q8_0"}'}


def tar(members, names=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name in names or members:
            info = tarfile.TarInfo(name)
            info.size = len(members[name])
            t.addfile(info, io.BytesIO(members[name]))
    return buf.getvalue()


def item(*contents, opening=()):
    """A training example of turns of a user's `q` and an answer, one for each of `contents`."""
    turns = [m for c in contents for m in ({"role": "user", "content": "q"}, {"role": "assistant", "content": c})]
    return json.dumps({"messages": [*opening, *turns]}).encode()


@contextlib.contextmanager
def no_children(gguf_bytes=b"GGUF"):
    """`train` and `pretrain` run with no child and no converter, whose files are written at once."""
    def watch(o, work, command, watching=None):
        hf = work / ("model" if "academia.pretrain" in command else "merged") / "hf"
        hf.mkdir(parents=True)
        (hf / "config.json").write_text("{}")
        (work / train.RESULT).write_text(json.dumps(dict.fromkeys((
            "resumedFrom", "checkpointDiscarded", "first", "last", "precision", "cacheFreed", "tokenizerFrom",
            "documents", "endOfText", "parameters", "vocab", "longestTokens")) | {
                "steps": 1, "exampleCount": 1, "sequenceCount": 1, "mergeSeconds": 0, "trialSteps": [],
                "overLimit": []}))
        return 0

    def convert(hf, out, *args, **kw):
        Path(out).write_bytes(gguf_bytes)
        return out, 2
    with mock.patch.object(train, "watch", watch), mock.patch.object(gguf, "convert", convert):
        yield


class Read(Folder):
    """FS-17, FS-18 and FS-37: every example read, and laid out, before any step."""

    def checked(self, *items, tokenizer=None, **options):
        o = train.Options.of(quiet(serve.options, "train", {**WHOLE["train"], **options}))
        digests = [self.put(x)["artifact"][7:] for x in items]
        return quiet(train.checked_examples, self.call, digests, tokenizer or Template(), o), digests

    def complaint(self, *items, **kw):
        with self.assertRaises(tool.Complained) as e:
            self.checked(*items, **kw)
        return e.exception

    def test_the_examples_and_their_sequences_are_counted_apart(self):
        (count, sequences, over), _ = self.checked(item("a", "b", "c") + b"\n" + item("d"), item("e"))
        self.assertEqual((count, len(sequences), over), (3, 5, []))

    def test_a_sequence_too_long_is_named_with_its_line_its_answer_its_tokens_and_the_limit(self):
        data = item("a") + b"\n\n" + item("a", "b" * 500)
        e = self.complaint(data, max_seq_len=512)
        n = len("".join(f"<s>{r}\n{c}</s>\n" for r, c in (("user", "q"), ("assistant", "a"), ("user", "q"),
                                                          ("assistant", "b" * 500))))
        self.assertEqual(e.artifact, named(data)["artifact"])
        self.assertTrue(e.reason.startswith(f"line 3: message 3: {n} tokens, limit 512: "), e.reason)
        # A trial sets that sequence alone aside, and the same example's other one is trained.
        (count, sequences, over), (digest,) = self.checked(data, max_seq_len=512, trial=3)
        self.assertEqual((count, len(sequences)), (2, 2))
        self.assertEqual(over, [{"item": digest, "line": 3, "message": 3, "tokens": n}])
        (_, _, over), (digest,) = self.checked(item("b" * 600), max_seq_len=512, trial=1)
        self.assertEqual([(x["line"], x["message"]) for x in over], [(None, 1)])

    def test_a_sequence_a_template_cannot_lay_out_is_the_examples_fault_and_names_the_answer(self):
        class NoSystem(Template):
            def apply_chat_template(self, messages, *args, **kw):
                if any(m["role"] == "system" for m in messages):
                    raise ValueError("no system message")
                return super().apply_chat_template(messages, *args, **kw)

        bad = item("a", opening=[{"role": "system", "content": "s"}])
        e = self.complaint(item("a"), bad, tokenizer=NoSystem())
        self.assertEqual(e.artifact, named(bad)["artifact"])
        self.assertRegex(e.reason, "^message 2: .*no system message")

    def test_too_little_memory_to_lay_one_out_is_not(self):
        class Full(Template):
            def apply_chat_template(self, *args, **kw):
                raise MemoryError

        with self.assertRaises(MemoryError):
            self.checked(item("a"), tokenizer=Full())

    def test_an_example_with_no_user_message_is_refused_by_its_shape(self):
        bad = json.dumps({"messages": [{"role": "assistant", "content": "a"}]}).encode()
        self.assertIn("user", self.complaint(item("a"), bad).reason)
        # A case of `answer` needs none.
        self.assertIsNone(answer.item_problem(json.loads(bad)))


class Templates(unittest.TestCase):
    """FS-17 and FS-43: a chat template that is missing, or is no template, is the weights' fault."""

    class SyntaxError(Exception):
        """What Jinja raises as it compiles a template."""

    def why(self, template, laid_out=None):
        """Why the template of a tokenizer cannot be used; `laid_out` is raised as it is asked for a layout."""
        class Tokenizer(Template):
            def get_chat_template(self):
                if template is None:
                    raise ValueError("tokenizer.chat_template is not set")
                return template

            def apply_chat_template(self, messages, **kw):
                if laid_out:
                    raise laid_out
                return super().apply_chat_template(messages, **kw)

        # The image's Transformers brings Jinja, which these tests do not need.
        renders = type("Template", (), {"render": lambda self: None, "generate": lambda self: None})
        jinja = mock.Mock(TemplateSyntaxError=self.SyntaxError, Template=renders)
        with mock.patch.dict(sys.modules, jinja2=jinja):
            try:
                files.check_template(Tokenizer())
            except ValueError as e:
                return str(e)
        return None

    def test_one_that_is_missing_or_no_template_is_named(self):
        for template, raised, says in ((None, None, "no chat template"), (" \n", None, "no chat template"),
                                       (5, None, "chat template is no template"),
                                       ("{% for", self.SyntaxError("unexpected end"), "no template: SyntaxError: un"),
                                       ("{% break %}", SyntaxError("'break' outside loop"), "no template: SyntaxError")):
            self.assertIn(says, self.why(template, raised) or "", template)

    @unittest.skipUnless(importlib.util.find_spec("jinja2"), "Jinja is the image's")
    def test_a_real_template_is_at_fault_for_its_compile_and_not_for_what_it_raises_as_it_is_rendered(self):
        from jinja2 import TemplateError
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def why(template, generate=False):
            def refuse(e):
                raise e

            class Tokenizer:
                def get_chat_template(self):
                    return template

                def apply_chat_template(self, messages, **kw):
                    # As Transformers does: compiled, and then rendered.
                    env = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])
                    env.globals.update(refuse=refuse, SyntaxError=SyntaxError, RecursionError=RecursionError,
                                       TemplateError=TemplateError)
                    compiled = env.from_string(template)
                    if generate:
                        return "".join(compiled.generate(messages=messages))
                    return compiled.render(messages=messages)

            try:
                files.check_template(Tokenizer())
            except ValueError as e:
                return str(e)
            return None

        nested = "{% for a in messages %}" * 25 + "{% endfor %}" * 25
        deep = "{{ " + "(" * 5000 + "1" + ")" * 5000 + " }}"
        for generate in (False, True):
            for bad in ("{% for", "{{ x | no_such_filter }}", "{% break %}", nested, deep):
                self.assertIn("chat template is no template", why(bad, generate) or "", bad[:40])
            for good in ("{% for m in messages %}{{ m.content }}{% break %}{% endfor %}",
                         *("{{ refuse(%s('no system message')) }}" % e for e in (
                             "SyntaxError", "RecursionError", "TemplateError")), "{{ messages[0].nothing.more }}"):
                self.assertIsNone(why(good, generate), good)

    def test_one_that_refuses_a_message_can_be_used_for_others(self):
        self.assertIsNone(self.why("{{ m }}"))
        self.assertIsNone(self.why("{{ m }}", RuntimeError("only with a system message")))

    def test_what_is_no_fault_of_the_template_is_raised_as_it_is(self):
        for e in (MemoryError(), ImportError("no jinja2")):
            with self.assertRaises(type(e)):
                self.why("{{ m }}", e)

    def test_tensors_of_other_shapes_are_named(self):
        self.assertIsNone(files.mismatched({"mismatched_keys": set(), "missing_keys": {"x"}}))
        why = files.mismatched({"mismatched_keys": {("b.weight", (1,), (2,)), ("a.weight", (1,), (2,))}})
        self.assertTrue(why.startswith("2 of its tensors") and why.endswith("such as a.weight"), why)


class Weights(Folder):
    """FS-17, FS-29 and FS-43: what is no weights artifact, and what only could not be written."""

    def read(self, data, **kw):
        p = self.root / "w"
        p.write_bytes(data)
        with tempfile.TemporaryDirectory(dir=self.root) as d:
            hf, doc, model = files.read_artifact(p, d, **kw)
            return sorted(x.name for x in hf.iterdir()), doc, model

    def test_a_tar_that_cannot_be_read_is_the_artifacts_fault(self):
        whole = tar(dict(WEIGHTS, **{"hf/pad": os.urandom(50_000)}))
        for data in (b"", b"no tar", gzip.compress(whole)[:30_000],
                     gzip.compress(whole)[:2000] + b"x" * 2000, whole[:20_000],
                     tar(dict(WEIGHTS, **{"academia.json": b"[" * 200_000})), tar({"academia.json": b"{}"})):
            with self.assertRaisesRegex(ValueError, "not a weights artifact"):
                self.read(data)

    def test_an_error_in_writing_it_is_not(self):
        p, real = self.root / "w", open
        p.write_bytes(tar(WEIGHTS))

        def opened(path, mode="r", *args, **kw):
            return full() if "w" in mode else real(path, mode, *args, **kw)
        with mock.patch("builtins.open", opened), self.assertRaises(OSError) as e:
            files.read_artifact(p, self.root / "to")
        self.assertEqual(e.exception.errno, errno.ENOSPC)

    def looks(self, data, **kw):
        """How many looks reading the tar has, each of which, cancelled, stopped it and was raised
        as it is, with no file of it left open."""
        p = self.root / "w"
        p.write_bytes(data)

        def read(at):
            looks = []

            def look():
                looks.append(1)
                if len(looks) > at:
                    raise tool.Cancelled()
            with tempfile.TemporaryDirectory(dir=self.root) as d:       # which Windows cannot remove with one open
                try:
                    files.read_artifact(p, d, look=look, **kw)
                    return len(looks), True
                except tool.Cancelled:
                    return len(looks), False
        at = 0
        while True:
            n, whole = read(at)
            if whole:
                return n
            self.assertEqual(n, at + 1)     # nothing more is read or written once it is cancelled
            at += 1

    def test_a_cancel_within_one_large_file_stops_its_unpacking(self):
        big = os.urandom(3 << 20)       # more than is read or written at a time
        for pack in (bytes, gzip.compress):
            large = pack(tar(dict(WEIGHTS, **{"model.gguf": big})))
            self.assertGreater(self.looks(large), self.looks(pack(tar(WEIGHTS))) + 2)
        # And within one that is passed over, of a compressed tar, with nothing of it written.
        passed = gzip.compress(tar(dict(WEIGHTS, **{"hf/model.safetensors": big})))
        none = gzip.compress(tar(WEIGHTS))
        self.assertGreater(self.looks(passed, tensors=False), self.looks(none, tensors=False) + 2)

    def test_a_cancelled_call_leaves_nothing_of_what_it_had_unpacked(self):
        model, work, seen, whole = self.put(tar(WEIGHTS)), Path(os.environ["ACADEMIA_WORK"]), [], []
        self.call.device = "cpu"
        real = files._unpack

        class Watch(tool.Watch):
            def cancelled(self):
                return bool(seen)

        def unpack(*args):
            real(*args)
            whole.append(args[2].name)
            seen.extend(work.rglob("config.json"))
        for run in (lambda: train.train(options("train"), model, [self.put(example())], self.call, Watch()),
                    lambda: answer.answer(options("answer"), model, self.put(b'{"case": 1, "item": {"messages": '
                                                                             b'[{"role": "user", "content": "q"}]}}'),
                                          self.call, Watch())):
            seen.clear()
            whole.clear()
            with mock.patch.object(files, "_unpack", unpack), mock.patch("shutil.which", lambda name: name), \
                    self.assertRaises(tool.Cancelled):
                quiet(run)
            # It stopped as it unpacked, at the next file, and not at what comes after.
            self.assertEqual(whole, ["config.json"])
            self.assertEqual(list(work.iterdir()), [])

    def test_the_tensors_are_left_out_where_they_are_not_needed(self):
        self.assertIn("model.safetensors", self.read(tar(WEIGHTS))[0])
        names, doc, model = self.read(tar(WEIGHTS), tensors=False)
        self.assertEqual((names, doc["made"], model.name), (["config.json", "tokenizer.json"], "pack", "model.gguf"))

    def test_weights_are_known_whatever_the_order_of_their_members(self):
        for names in (list(WEIGHTS), list(reversed(WEIGHTS)), ["academia.json", "model.gguf", "hf/config.json"]):
            for data in (tar(WEIGHTS, names), gzip.compress(tar(WEIGHTS, names))):
                (self.root / "w").write_bytes(data)
                self.assertTrue(pretrain.is_weights(self.root / "w"), names)
        for data in (b"", b"text", gzip.compress(os.urandom(5000))[:3000], tar({"notes.txt": b"hi"})):
            (self.root / "w").write_bytes(data)
            self.assertFalse(pretrain.is_weights(self.root / "w"))

    def test_the_files_the_model_is_loaded_from_must_be_there_and_whole(self):
        def why(members):
            with tempfile.TemporaryDirectory(dir=self.root) as d:
                for name, data in members.items():
                    (Path(d) / name).write_bytes(data)
                return files.model_problem(d)

        index = json.dumps({"weight_map": {"w": "a.safetensors"}}).encode()
        good = {"config.json": b"{}", "model.safetensors": tensors()}
        # A file the model is not loaded from is not read.
        self.assertIsNone(why(dict(good, **{"padding.safetensors": b"x"})))
        sharded = {"config.json": b"{}", "model.safetensors.index.json": index}
        self.assertIsNone(why(dict(sharded, **{"a.safetensors": tensors()})))
        for members, holds in (({"config.json": b"{}"}, "no hf/model.safetensors"), (sharded, "no hf/a.safetensors"),
                               (dict(good, **{"config.json": b"{"}), "hf/config.json is not JSON"),
                               (dict(good, **{"config.json": b"[]"}), "hf/config.json is not a JSON object"),
                               (dict(good, **{"model.safetensors": b"abc"}), "cut short"),
                               (dict(good, **{"model.safetensors": b"\xff" * 64}), "cut short"),
                               (dict(good, **{"model.safetensors": tensors(4, 3)}), "4 bytes, and it holds 3"),
                               (dict(good, **{"model.safetensors": b"\1" + b"\0" * 7 + b"{"}), "cannot be read"),
                               (dict(sharded, **{"model.safetensors.index.json": b"{}"}), "names no file")):
            self.assertIn(holds, why(members) or "", members)

    def test_only_a_fault_of_the_files_is_called_theirs(self):
        for e in (ValueError("x"), KeyError("x"), Exception("x"), OSError("no such tokenizer"),
                  FileNotFoundError(errno.ENOENT, "x")):
            self.assertTrue(files.fault_of_data(e), repr(e))
        for e in (MemoryError(), ImportError("x"), OSError(errno.EIO, "x"), OSError(errno.ENOSPC, "x"),
                  KeyboardInterrupt()):
            self.assertFalse(files.fault_of_data(e), repr(e))

    def test_the_weights_are_complained_of_for_their_tokenizer_alone(self):
        job = {"hf": "x", "weights": "a" * 64, "cases": "b" * 64, "read": [], "test_end": None}
        with mock.patch.object(files, "tokenizer_of", side_effect=ValueError("no tokenizer")):
            with self.assertRaises(tool.Complained) as e:
                quiet(answer.lay_out, job)
        self.assertEqual(e.exception.artifact, "sha256:" + "a" * 64)
        with mock.patch.object(files, "tokenizer_of", side_effect=MemoryError()), self.assertRaises(MemoryError):
            answer.lay_out(job)


class Completing(unittest.TestCase):
    """FS-46 and FS-69: the class of a completer's end, by its status and by how far it was."""

    GPU = {"device": "xpu:0", "gpuKind": "arc", "threads": None}
    CPU = {"device": "cpu", "gpuKind": None, "threads": 4}
    # Its own statuses, those of a signal, and one it never gives.
    STATUSES = (0, 1, 2, 3, answer.NO_CONTEXT, -6, -9, -11, 99)

    def failed(self, dev, loaded, answered, status, tail="first\n\nwhy it ended\n"):
        cls, why = answer.failure(dev, loaded, answered, status, tail)
        if answer.NO_DEVICE not in tail:
            self.assertIn(f"status {status}", why)
            self.assertIn("why it ended", why)
        return cls, why

    def test_a_model_that_is_not_loaded_is_capability_whatever_the_status(self):
        for status in self.STATUSES:
            cls, why = self.failed(self.GPU, False, 0, status)
            self.assertEqual(cls, "capability", status)
            self.assertIn("could not be loaded on the GPU given (arc)", why)
            cls, why = self.failed(self.CPU, False, 0, status)
            self.assertEqual(cls, "capability", status)
            self.assertIn("could not be loaded on the CPU", why)

    def test_no_device_is_named_before_the_model_is_loaded_and_not_after(self):
        self.assertEqual(self.failed(self.GPU, False, 0, 1, answer.NO_DEVICE + "\n"),
                         ("capability", "no SYCL device was found for the GPU given (arc)"))
        self.assertEqual(self.failed(self.GPU, True, 0, 3, answer.NO_DEVICE + "\n")[0], "transient")

    def test_once_loaded_only_no_context_before_the_first_answer_is_capability(self):
        for dev in (self.GPU, self.CPU):
            for answered in (0, 2):
                for status in self.STATUSES:
                    cls, why = self.failed(dev, True, answered, status)
                    if (answered, status) == (0, answer.NO_CONTEXT):
                        self.assertEqual(cls, "capability")
                        self.assertIn("no context could be made for the model on "
                                      + ("the CPU" if dev is self.CPU else "the GPU given (arc)"), why)
                    else:
                        self.assertEqual(cls, "transient", (dev, answered, status))
                        self.assertIn(f"after {answered} answers", why)

    def test_a_gpu_of_no_kind_is_named_by_its_device(self):
        dev = dict(self.GPU, gpuKind=None)
        self.assertIn("(xpu:0)", self.failed(dev, True, 0, answer.NO_CONTEXT)[1])

    def test_the_completer_exits_with_the_status_answer_reads(self):
        source = (ROOT / "complete.cpp").read_text(encoding="utf-8")
        self.assertIn(f"NO_CONTEXT = {answer.NO_CONTEXT} }};", source)
        self.assertRegex(source, r'no context could be made\\n"\);\s+return NO_CONTEXT;')
        self.assertIn(f'"{answer.NO_DEVICE}"', source)

    def test_the_completer_has_each_place_it_may_be_ended_in_and_no_other(self):
        source = (ROOT / "complete.cpp").read_text(encoding="utf-8")
        self.assertEqual(set(re.findall(r'test_ends\("([^"]+)"\)', source)), set(answer.COMPLETER_PARTS))
        # Its two looks come before it takes any memory, and each ends it there.
        taking = source[source.index("static void take_memory()"):source.index("static bool test_ends(")]
        at = [taking.index(text) for text in ('"1000") != 0', "could not be raised", "return;", "/memory.max",
                                              "no memory limit", "malloc(")]
        self.assertEqual(at, sorted(at))
        self.assertEqual(taking[:at[-1]].count("return;"), 2)

    def test_the_completer_is_asked_to_end_only_for_an_end_of_its_own(self):
        for end in (None, "server:error", "layout:killed", *(f"{w}:{h}" for w in answer.COMPLETER_PARTS
                                                            for h in ending.HOW)):
            proc = mock.Mock(stderr=io.BytesIO(), stdin=io.BytesIO(), stdout=io.BytesIO())
            with mock.patch.object(answer.temporary, "start", return_value=proc) as start:
                answer.Completer("complete", "model.gguf", self.CPU, tool.Watch(), end)
            argv = start.call_args.args[0]
            self.assertEqual(argv[:5], ["complete", "-m", "model.gguf", "--threads", "4"])
            self.assertEqual(argv[5:], ["--test-end", end] if end and end.startswith("completer-") else [], end)


class Taking(Folder):
    """What `<where>:memory` does before it takes any memory (specs-v6). None is ever taken here: the
    taking, the kernel's file and the limit are replaced, as they are for every test (apart.py)."""

    LIMIT = 10 * ending.PIECE

    def setUp(self):
        super().setUp()
        self.score, self.did = self.root / "score", []
        self.score.write_text("0\n")
        self.limit = self.LIMIT

        def limit():
            # What the process is, as the limit is looked at.
            self.did.append(("limit", self.score.read_text() if self.score.exists() else None))
            return self.limit
        for p in (mock.patch.object(ending, "SCORE", str(self.score)), mock.patch.object(cgroup, "limit", limit),
                  mock.patch.object(ending, "grab", lambda: self.did.append("grab"))):
            p.start()
            self.addCleanup(p.stop)

    def taken(self, end="training:memory", where="training"):
        with self.assertRaises(RuntimeError) as e:
            ending.here(end, where)
        return str(e.exception)

    def test_it_is_the_first_to_be_killed_and_has_a_limit_before_any_is_taken_and_takes_no_more_than_twice_that(self):
        for where in ("training", "converter", "quantizer", "layout"):
            self.did.clear()
            self.score.write_text("0\n")
            self.assertIn("twice the memory limit", self.taken(f"{where}:memory", where))
            self.assertEqual(self.did, [("limit", "1000"), *["grab"] * 20])

    def test_where_it_cannot_be_the_first_it_takes_none(self):
        self.score.write_text("0, and more that stays")       # what is read back is not what was written
        self.assertIn("no memory is taken", self.taken())
        self.score.unlink()
        self.assertIn("no memory is taken", self.taken())
        self.assertFalse(self.score.exists())       # nor is the file made
        self.score.write_text("0\n")
        with mock.patch.object(os, "write", side_effect=PermissionError(errno.EACCES, "Permission denied")):
            self.assertIn("Permission denied", self.taken())
        self.assertNotIn("grab", self.did)

    def test_with_no_limit_it_takes_none_whatever_the_server_found(self):
        self.limit = None
        self.assertIn("no memory limit", self.taken())
        self.assertEqual(self.did, [("limit", "1000")])

    def test_no_other_end_or_part_takes_any(self):
        self.taken("server:memory", ending.SERVER)
        self.taken("training:error")
        ending.here("training:memory", "converter")
        ending.here(None, "training")
        self.assertEqual((self.did, self.score.read_text()), ([], "0\n"))


class Refusals(unittest.TestCase):
    """FS-29 and FS-39, and what is refused before any training."""

    def test_a_head_of_an_odd_size_is_no_shape(self):
        def why(**shape):
            return pretrain.shape_problem(pretrain.Options.of(options("pretrain", **shape)))
        self.assertIsNone(why(hidden=64, heads=4))
        for text in ("hidden 36", "heads 4"):
            self.assertIn(text, why(hidden=36, heads=4))

    def test_what_no_run_can_be_trained_with_is_refused_at_once(self):
        for changes, holds in (({"rank": 0}, "rank 0"), ({"targets": ","}, "targets"),
                               ({"gguf_type": "q9_9"}, "q9_9")):
            with self.assertRaises(tool.Failed) as e:
                quiet(train.train, options("train", **changes), named(b"m"), [named(b"e")], tool.Call(device="cpu"))
            self.assertEqual(e.exception.cls, "capability")
            self.assertIn(holds, e.exception.reason)
        self.assertIn("q9_9", pretrain.shape_problem(pretrain.Options.of(options("pretrain", gguf_type="Q9_9"))))
        for known in ("q8_0", "F16", "q4_k_m", "Q4_K"):
            self.assertIsNone(gguf.type_problem(known))
        self.assertIsNotNone(gguf.type_problem(7))

    def test_targets_are_matched_as_a_modules_name_or_its_last_parts(self):
        modules = ["", "model", "model.layers.0.self_attn.q_proj"]
        for targets, want in ((["q_proj"], True), (["nope", "self_attn.q_proj"], True), (["proj"], False), ([], False)):
            self.assertEqual(train.matches(targets, modules), want, targets)

    def test_an_array_llama_cpp_reads_by_layer_has_the_block_counts_length(self):
        def layout(arrays):
            return {"arch": "llama", "blocks": 2, "held": [0, 1], "arrays": arrays}
        with mock.patch.object(gguf, "layout", lambda path: layout({"llama.feed_forward_length": 2})):
            self.assertEqual(gguf.check("x"), 2)
        with mock.patch.object(gguf, "layout", lambda path: layout({"llama.feed_forward_length": 3})):
            with self.assertRaisesRegex(RuntimeError, "2 layers and its llama.feed_forward_length has 3 entries"):
                gguf.check("x")


class Running(Folder):
    """FS-6, FS-25, FS-34 and FS-35: a run's own files, its child, and its end."""

    def test_two_calls_write_files_of_their_own_names_and_each_removes_its_own(self):
        other, state = tool.Call(**self.call.doc()), Path(self.call.checkpoint).parent
        src = self.root / "src"
        src.write_bytes(b"whole")
        with other.working(tool.Watch()):
            with self.call.working(tool.Watch()):
                self.assertNotEqual(self.call.part, other.part)
                for call in (self.call, other):
                    (state / call.part).write_bytes(b"cut short")
            self.assertFalse((state / self.call.part).exists())
            self.assertEqual((state / other.part).read_bytes(), b"cut short")
            with self.call.working(tool.Watch()):
                self.call.write_checkpoint(src)
            self.assertEqual((state / other.part).read_bytes(), b"cut short")
        self.assertEqual([p.name for p in state.iterdir()], [tool.CHECKPOINT])
        self.assertEqual(Path(self.call.checkpoint).read_bytes(), b"whole")

    def test_only_a_kill_since_a_process_began_at_a_limit_is_for_want_of_memory(self):
        for before, limit, code, cls in ((2, 1 << 30, -9, "transient"), (1, 1 << 30, -9, "budget"),
                                         (1, None, -9, "transient"), (1, 1 << 30, -15, "transient"),
                                         (1, 1 << 30, 137, "transient")):
            with mock.patch.object(cgroup, "oom_kills", lambda: 2), \
                    mock.patch.object(cgroup, "limit", lambda limit=limit: limit), \
                    self.assertRaises(tool.Failed) as e:
                quiet(tool.ended, self.root, code, "the process", before)
            self.assertEqual(e.exception.cls, cls, (before, limit, code))
            self.assertIn("the process", e.exception.reason)
            if cls == "budget":
                self.assertTrue(e.exception.reason.startswith("memory: the process ")
                                and "1024 MiB" in e.exception.reason, e.exception.reason)

    def test_a_kill_for_want_of_memory_goes_before_what_the_process_had_marked(self):
        tool.mark(self.root, tool.Failed("capability", "marked"))
        for kills, cls in ((0, "budget"), (1, "capability")):
            with mock.patch.object(cgroup, "oom_kills", lambda: 1), \
                    mock.patch.object(cgroup, "limit", lambda: 1 << 30), self.assertRaises(tool.Failed) as e:
                quiet(tool.ended, self.root, -9, tool.TRAINING, kills)
            self.assertEqual(e.exception.cls, cls)

    def test_a_converter_and_a_quantizer_are_told_apart_by_how_they_ended(self):
        o = mock.Mock(gguf_type="q8_0", test_end=None)
        for what in ("the converter", "the quantizer"):
            for code, kills, cls in ((-9, 0, "budget"), (-9, 1, "transient"), (1, 0, "capability"),
                                     (-6, 0, "capability"), (-11, 0, "capability")):
                with mock.patch.object(gguf, "convert", side_effect=gguf.Ended(what, code, kills, "said")), \
                        mock.patch.object(cgroup, "oom_kills", lambda: 1), \
                        mock.patch.object(cgroup, "limit", lambda: 2 << 30), self.assertRaises(tool.Failed) as e:
                    quiet(train.converted, "trained", "hf", "out", o, tool.Watch())
                self.assertEqual(e.exception.cls, cls, (what, code, kills))
                self.assertIn(what, e.exception.reason)
                if cls == "budget":
                    self.assertTrue(e.exception.reason.startswith("memory") and "2048" in e.exception.reason)

    def converting(self, gguf_type, codes, **kw):
        """What gguf.convert raises, or None, where its processes end with `codes`; and their commands."""
        ran, codes = [], iter(codes)

        def run(command, env=None):
            ran.append((command, env))
            code = next(codes)
            if code == 0:
                (self.root / ("model.gguf.f16" if gguf_type == "q4_k_m" and len(ran) == 1 else "model.gguf")).touch()
            return code, "", "why"
        with mock.patch.object(gguf, "check", lambda out: 2), mock.patch("shutil.which", lambda name: name):
            try:
                gguf.convert(self.root, self.root / "model.gguf", gguf_type, run=run, **kw)
            except RuntimeError as e:
                return e, ran
        return None, ran

    def test_which_process_ended_and_how_is_told(self):
        e, _ = self.converting("q8_0", [-9])
        self.assertEqual((e.what, e.code), ("the converter", -9))
        self.assertIn("why", str(e))
        e, _ = self.converting("q4_k_m", [0, 7])
        self.assertEqual((e.what, e.code), ("the quantizer", 7))
        self.assertFalse((self.root / "model.gguf.f16").exists())
        self.assertIsNone(self.converting("q4_k_m", [0, 0])[0])

    def test_a_gguf_that_cannot_be_read_back_is_wrong_and_too_little_memory_to_read_it_is_not(self):
        for raised, want in ((ValueError("no GGUF"), RuntimeError), (MemoryError(), MemoryError)):
            (self.root / "model.gguf").touch()
            with mock.patch.object(gguf, "check", side_effect=raised), self.assertRaises(want):
                gguf.convert(self.root, self.root / "model.gguf", run=lambda command, env=None: (0, "", ""))
            self.assertFalse((self.root / "model.gguf").exists())

    def test_only_the_process_asked_for_is_given_an_end(self):
        _, ((converter, env), (quantizer, _)) = self.converting("q4_k_m", [0, 0], test_end="quantizer:error")
        self.assertEqual(quantizer[1:], ["-m", "academia.ending", "quantizer:error"])
        ending.here(env[ending.ENV], "converter")
        _, ((converter, env), (quantizer, _)) = self.converting("q4_k_m", [0, 0], test_end="converter:error")
        self.assertEqual(quantizer[0], "llama-quantize")
        with self.assertRaises(RuntimeError):
            ending.here(env[ending.ENV], "converter")
        # Nothing of the server's own environment ends a converter.
        with mock.patch.dict(os.environ, {ending.ENV: "converter:error"}):
            self.assertEqual(self.converting("q8_0", [0])[1][0][1][ending.ENV], "")

    def test_a_process_is_ended_as_the_test_asks_and_by_no_other_part(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        for end in ("quantizer:error", "converter:error", *(["quantizer:killed"] if POSIX else [])):
            code = subprocess.run([sys.executable, "-m", "academia.ending", end], env=env, capture_output=True,
                                  timeout=60).returncode
            self.assertEqual(code, {"quantizer:error": 1, "converter:error": 0, "quantizer:killed": -9}[end], end)

    @unittest.skipUnless(POSIX, "a session of its own is POSIX's")
    def test_a_process_that_had_ended_as_its_time_was_up_is_judged_by_its_own_end(self):
        def tick():
            os.waitid(os.P_PID, w.proc.pid, os.WEXITED | os.WNOWAIT)
            raise tool.Failed("capability", "its time is up")

        w = tool.Watch()
        self.assertEqual(tool.run([sys.executable, "-c", "import os, time; time.sleep(1.5); os.kill(os.getpid(), 9)"],
                                  w, tick), -9)

        def late():
            raise tool.Failed("capability", "its time is up")
        with self.assertRaises(tool.Failed):
            tool.run([sys.executable, "-c", "import time; time.sleep(600)"], w, late)
        self.assertIsNotNone(w.proc.poll())

    def test_a_step_is_timed_by_the_monotonic_clock(self):
        with mock.patch("time.time", side_effect=AssertionError("the wall clock was read")):
            train.write_step(self.root, 3, 20, 87, 2)
            self.assertLess(abs(time.monotonic() - train.read_step(self.root)["began"]), 60)

    @unittest.skipUnless(POSIX, "a session of its own is POSIX's")
    def test_a_cancel_between_the_look_and_the_child_kills_the_child_at_once(self):
        class Between(tool.Watch):
            looks = 0

            def cancelled(self):
                self.looks += 1
                return self.looks > 1
        w = Between()
        began = time.monotonic()
        with self.assertRaises(tool.Cancelled):
            tool.run([sys.executable, "-c", "import time; time.sleep(600)"], w)
        self.assertLess(time.monotonic() - began, 0.9)
        self.assertIsNotNone(w.proc.poll())

    def trained(self, watching):
        """`train` run with no child and no converter: its result."""
        model = self.put(tar(WEIGHTS))
        self.call.device = "cpu"
        with no_children():
            return quiet(train.train, options("train"), model, [self.put(example())], self.call, watching)

    def test_a_cancel_as_the_weights_are_written_keeps_the_checkpoint(self):
        kept = Path(self.call.checkpoint)
        kept.write_bytes(b"checkpoint")

        class AtTheEnd(tool.Watch):
            def cancelled(watch):
                return any((self.root / "out").iterdir())
        with self.assertRaises(tool.Cancelled):
            self.trained(AtTheEnd())
        self.assertEqual(kept.read_bytes(), b"checkpoint")
        self.assertEqual(self.trained(tool.Watch())["academia"]["ggufType"], "q8_0")
        self.assertFalse(kept.exists())

    def stops_at_each_look(self, make, dest):
        """`make(watching)`, cancelled at each of its looks in turn, makes no `dest` and leaves nothing
        in its folder, until it is cancelled at none. How many looks it then had."""
        class At(tool.Watch):
            looks = at = 0

            def cancelled(self):
                self.looks += 1
                return self.looks > self.at

        before = sorted(p.name for p in dest.parent.iterdir())
        for at in range(1000):
            watching = At()
            watching.at = at
            try:
                make(watching)
                self.assertTrue(dest.is_file())
                return watching.looks
            except tool.Cancelled:
                self.assertEqual(sorted(p.name for p in dest.parent.iterdir()), before)
        self.fail("it was never whole")

    def test_a_cancel_within_one_large_file_stops_its_emit_and_leaves_no_part_of_it(self):
        data, src = os.urandom(20_000), self.root / "src"
        src.write_bytes(data)
        dest = self.root / "out" / named(data)["artifact"][7:]
        with mock.patch.object(tool, "CHUNK", 1000):
            looks = self.stops_at_each_look(lambda w: self.call.emit(src, w), dest)
        self.assertGreater(looks, 2 * 20)      # as it is hashed, and as it is written
        self.assertEqual((dest.read_bytes(), src.exists()), (data, False))

    def test_a_cancel_within_one_large_file_stops_the_tar_it_is_put_in_and_leaves_no_part_of_it(self):
        hf, to = self.root / "hf", self.root / "to"
        hf.mkdir()
        to.mkdir()
        (hf / "config.json").write_text("{}")
        model, real = self.root / files.GGUF, tarfile.copyfileobj
        model.write_bytes(os.urandom(20_000))

        def copy(src, dst, length=None, exception=OSError, bufsize=None):
            return real(src, dst, length, exception, 1000)
        with mock.patch.object(tarfile, "copyfileobj", copy):
            looks = self.stops_at_each_look(
                lambda w: files.write_artifact(to / "weights.tar", hf, model, {"made": "train"}, w.look),
                to / "weights.tar")
        self.assertGreater(looks, 20)
        # It is what it is with no look, as `academia pack` writes it.
        files.write_artifact(to / "other.tar", hf, model, {"made": "train"})
        self.assertEqual((to / "other.tar").read_bytes(), (to / "weights.tar").read_bytes())
        with tarfile.open(to / "weights.tar") as t:
            self.assertEqual(t.extractfile(files.GGUF).read(), model.read_bytes())

    def test_a_run_gives_both_its_own_cancel(self):
        real_write, real_emit, asked = files.write_artifact, tool.Call.emit, []
        watching = tool.Watch()

        def write(out, hf, model, doc, look=None):
            asked.append(look)
            return real_write(out, hf, model, doc, look)

        def emit(call, src, watching=None):
            asked.append(watching)
            return real_emit(call, src, watching)
        with mock.patch.object(files, "write_artifact", write), mock.patch.object(tool.Call, "emit", emit):
            self.trained(watching)
            with no_children():
                quiet(pretrain.pretrain, options("pretrain"), [self.put(b"text")], self.call, watching)
        self.assertEqual(asked, [watching.look, watching] * 2)

    def test_a_probe_that_fails_writes_one_line(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(probe.fail("it failed:\n  on two lines\n"), 1)
        self.assertEqual(err.getvalue(), "academia probe: it failed: on two lines\n")


def problems(schema, value, at="arguments"):
    """What keeps `value` from the JSON Schema `schema`, for the keywords academia's schemas use."""
    known = {"type", "description", "properties", "required", "items", "minItems", "minimum", "minLength", "pattern",
             "enum", "default", "anyOf"}
    if set(schema) - known:
        return [f"{at}: this test knows no {sorted(set(schema) - known)}"]
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    types = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
             "boolean": isinstance(value, bool), "number": number, "integer": number and value == int(value)}
    if not types.get(schema.get("type"), "type" not in schema):
        return [f"{at}: it is no {schema['type']}"]
    out = []
    if isinstance(value, dict):
        out += [f"{at}: no {n}" for n in schema.get("required", []) if n not in value]
        for n, s in schema.get("properties", {}).items():
            out += problems(s, value[n], f"{at}.{n}") if n in value else []
    if isinstance(value, list):
        out += [f"{at}: too few"] if len(value) < schema.get("minItems", 0) else []
        for v in value:
            out += problems(schema.get("items", {}), v, f"{at}[]")
    if isinstance(value, str):
        out += [f"{at}: too short"] if len(value) < schema.get("minLength", 0) else []
        out += [f"{at}: not as its pattern"] if not re.search(schema.get("pattern", ""), value) else []
    if number and value < schema.get("minimum", value):
        out.append(f"{at}: below its minimum")
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{at}: none of its values")
    if "anyOf" in schema and all(problems(s, value, at) for s in schema["anyOf"]):
        out.append(f"{at}: none of anyOf")
    return out


class Calls(Folder):
    """FS-2, FS-3 and FS-7 to FS-9: a call as its schema has it, its files, and its run."""

    def setUp(self):
        super().setUp()
        self.files = self.root / "files"
        self.files.mkdir()
        (self.files / "a").write_bytes(b"a")
        self.academia = serve.Academia(http=True, state=str(self.root / "s"), device="cpu", files=str(self.files))

    def test_a_call_is_taken_as_its_schema_has_it(self):
        m, no_size = named(b"m"), {"artifact": named(b"m")["artifact"]}
        for name, whole in WHOLE.items():
            self.assertEqual(problems(serve.schema(name), whole), [])
            options(name)
            one = next(iter(serve.TOOLS[name].artifacts))
            many = serve.TOOLS[name].artifacts[one]
            bad = [{k: v for k, v in whole.items() if k != n} for n in serve.schema(name)["required"]]
            bad += [dict(whole, **{n: None}) for n in serve.schema(name)["properties"]]
            for v in (no_size, *(dict(no_size, bytes=b) for b in (None, "1", True, 1.5, -1))):
                bad.append(dict(whole, **{one: [v] if many else v}))
            for arguments in bad:
                self.assertNotEqual(problems(serve.schema(name), arguments), [], arguments)
                with self.assertRaises(tool.Failed, msg=arguments) as e:
                    quiet(serve.options, name, arguments)
                self.assertEqual(e.exception.cls, "underspecified")
        self.assertEqual(problems(serve.schema("train"), {**WHOLE["train"], "steps": 4, "lr": 0.1}), [])
        self.assertNotEqual(problems(serve.schema("pretrain"), {"text": [m]}), [])
        self.assertEqual(problems(serve.schema("answer", True), {**WHOLE["answer"], "cases": {"path": "a"}}), [])

    def test_a_results_text_names_the_stored_artifact(self):
        weights = named(b"w")
        text = serve.summary("train", {"weights": weights, "academia": {}})
        self.assertIn(weights["artifact"], text)
        self.assertIn(f"{weights['bytes']} bytes", text)

    def test_a_call_with_no_key_is_never_a_run_started_with_one(self):
        self.academia.run = lambda task, arguments: None
        keyed, _ = self.academia.start("train", {"a": 1}, "k", plain=True)
        first, _ = self.academia.start("train", {"a": 1}, None, plain=True)
        self.assertIsNot(first, keyed)
        self.assertIs(self.academia.start("train", {"a": 1}, None, plain=True)[0], first)
        self.assertIs(self.academia.start("train", {"a": 1}, "k", plain=True)[0], keyed)

    def called(self, arguments, key, plain):
        """A call of `train`, as the server's handler answers one."""
        return (self.academia.checked("train", arguments, key, plain)
                or self.academia.start("train", arguments, key, plain))

    def test_a_call_whose_file_goes_as_its_paths_are_checked_is_answered_a_run_started_meanwhile(self):
        self.academia.run = lambda task, arguments: None
        arguments, real = {**WHOLE["train"], "examples": [{"path": "a"}]}, self.academia.check_files
        for key, plain in ((None, True), ("k", False)):
            (self.files / "a").write_bytes(b"a")
            started = []

            def check(*args, key=key, plain=plain, started=started):
                started.append(self.academia.start("train", arguments, key, plain)[0])
                (self.files / "a").unlink()
                real(*args)
            with mock.patch.object(self.academia, "check_files", check):
                self.assertIs(quiet(self.called, arguments, key, plain)[0], started[0])

    def test_a_call_sent_again_is_answered_its_run_though_its_file_is_gone(self):
        self.academia.run = lambda task, arguments: None
        arguments = {**WHOLE["train"], "examples": [{"path": "a"}]}
        for key, plain in (("k", False), ("other", True), (None, True)):
            (self.files / "a").write_bytes(b"a")
            first, _ = self.called(arguments, key, plain)
            (self.files / "a").unlink()
            again, read = self.called(arguments, key, plain)
            self.assertIs(again, first)
            self.assertEqual(read["state"], "working")
            # One that would start a run is refused: another key's, or once the run has ended.
            n = len(self.academia.tasks)
            with self.assertRaises(tool.Failed) as e:
                quiet(self.called, arguments, "new", plain)
            self.assertEqual((e.exception.cls, len(self.academia.tasks)), ("underspecified", n))
            first.end({"structuredContent": {}}, False)
            if key:     # it is kept, and its key's still
                self.assertIs(self.called(arguments, key, plain)[0], first)
            else:
                with self.assertRaises(tool.Failed):
                    quiet(self.called, arguments, key, plain)

    def test_two_of_one_call_at_once_start_one_run_and_hold_up_no_other(self):
        self.academia.run = lambda task, arguments: None
        arguments = {**WHOLE["train"], "examples": [{"path": "a"}]}
        for n, (key, plain) in enumerate(((None, True), ("k", False)), 1):
            # Both have found no earlier run, and are checking the paths, before either goes on.
            both, got, real = threading.Barrier(3, timeout=20), [], self.academia.check_files

            def check(*args, both=both, real=real):
                real(*args)
                both.wait()     # both are here
                both.wait()     # and go on

            def call(key=key, plain=plain, got=got):
                got.append(self.called(arguments, key, plain)[0])
            threads = [threading.Thread(target=call) for _ in range(2)]
            with mock.patch.object(self.academia, "check_files", check):
                for t in threads:
                    t.start()
                both.wait()
                # Meanwhile a task is read, and another call answered, though a path's check is slow.
                free = threading.Thread(target=self.academia.task, args=("none",), daemon=True)
                free.start()
                free.join(10)
                self.assertFalse(free.is_alive())
                both.wait()
                for t in threads:
                    t.join(20)
            self.assertEqual(len(got), 2)
            self.assertIs(got[0], got[1])
            self.assertEqual(len(self.academia.tasks), n)

    def refused(self, path):
        with self.assertRaises(tool.Failed) as e:
            quiet(self.academia.with_files, "validate", {"file": {"path": path}})
        # Nothing half written is left among the artifacts.
        self.assertEqual(list(self.academia.artifacts().iterdir()), [])
        return e.exception.cls, e.exception.reason

    def test_a_path_that_cannot_be_read_or_kept_is_an_error_naming_it(self):
        cls, why = self.refused("a\0b")
        self.assertEqual(cls, "underspecified")
        self.assertIn(json.dumps("a\0b"), why)
        real = open

        def opened(reading, writing):
            def f(path, mode="r", *args, **kw):
                if mode[0] in "wx" and writing:
                    full()
                return real(path, mode, *args, **kw)

            def at(*args):
                if reading:
                    raise PermissionError(errno.EACCES, "Permission denied")
                return real_at(*args)
            return f, at
        real_at = paths.open_at
        for given, want in (((True, False), "capability"), ((False, True), "transient")):
            f, at = opened(*given)
            with mock.patch("builtins.open", f), mock.patch.object(paths, "open_at", at):
                cls, why = self.refused("a")
            self.assertEqual(cls, want)
            self.assertIn("the path a ", why)
        # One that is gone since the call is no longer the call's fault.
        self.assertEqual(self.refused("gone")[0], "capability")
        self.assertEqual(self.refused("../x")[0], "underspecified")

    def test_an_error_as_a_file_is_read_is_the_files_and_not_the_disks(self):
        class Bad(io.BytesIO):
            def read(self, *args):
                raise OSError(errno.EIO, "Input/output error")

        with mock.patch.object(paths, "open_at", lambda *args: Bad()):
            cls, why = self.refused("a")
        self.assertEqual(cls, "capability")
        self.assertIn("the path a cannot be read", why)

    def test_a_failure_of_academias_own_is_transient_with_the_whole_error_written(self):
        chat = self.academia.artifacts() / named(example())["artifact"][7:]
        chat.write_bytes(example())
        given = {"file": named(example()), "kind": "chat"}
        for name, arguments in (*WHOLE.items(), ("validate", given)):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                result, _ = self.academia.outcome(name, {**arguments, "test_end": "server:error"})
            self.assertEqual((result["isError"], result["_meta"]), (True, {serve.CLASS: "transient"}), name)
            self.assertIn("inside academia", result["content"][0]["text"])
            self.assertIn("Traceback (most recent call last):", err.getvalue())
            task = serve.Task(name)
            task.end(result, False)
            self.assertEqual(task.read()["error"]["class"], "transient")
        self.assertEqual(self.academia.outcome("validate", given)[0]["structuredContent"]["result"], "pass")

    def test_an_end_that_no_part_of_the_tools_call_has_is_refused(self):
        for name, places in (("train", train.PARTS), ("pretrain", train.PARTS), ("answer", answer.PARTS),
                             ("validate", ("server",))):
            self.assertNotIn("test_end", serve.schema(name)["properties"])
            for limit in (None, 2 << 30):
                taken = ("error", "killed") if limit is None else ("error", "killed", "memory")
                with mock.patch.object(cgroup, "limit", lambda limit=limit: limit):
                    for end in (f"{w}:{h}" for w in places for h in (taken if w != "server" else ("error",))):
                        self.assertEqual(options(name, test_end=end).test_end, end)
                    for bad in ("", "server", "server:", "server:other", "elsewhere:error", ":error",
                                *(f"{w}:memory" for w in places if limit is None or w == "server"), "server:killed"):
                        with self.assertRaises(tool.Failed, msg=(name, limit, bad)) as e:
                            options(name, test_end=bad)
                        self.assertEqual(e.exception.cls, "underspecified")
                        self.assertIn("test_end", e.exception.reason)
        # It is the tool's alone, and not the command's.
        with self.assertRaises(validate.Unreadable):
            validate.parsed(["--kind", "chat", "--test-end", "server:error", "f"])

    def handler(self):
        """What the server answers a `tools/call` with, the SDK replaced: (tool, arguments, `_meta`)."""
        class Server:
            def __init__(self, name, **handlers):
                self.handlers, self.extensions = handlers, {}

            def add_request_handler(self, *args):
                pass

        async def run_sync(work, *args, abandon_on_cancel):
            return work(*args)
        anyio = mock.Mock()
        anyio.to_thread.run_sync = run_sync
        modules = {"anyio": anyio, "mcp_types": mock.Mock(), "mcp": mock.Mock(), "mcp.server": mock.Mock(),
                   "mcp.server.lowlevel": mock.Mock(Server=Server), "mcp.shared": mock.Mock(),
                   "mcp.shared.exceptions": mock.Mock(MCPError=type("MCPError", (Exception,), {}))}
        # The image's files too, which a host that only tests has none of.
        with mock.patch.dict(sys.modules, modules), mock.patch.object(serve, "names_both_revisions", lambda: None), \
                mock.patch.object(serve.served, "resources", dict):
            call = serve.server_of(self.academia).handlers["on_call_tool"]
        return lambda name, arguments, meta: quiet(asyncio.run, call(
            types.SimpleNamespace(params={"_meta": meta}), types.SimpleNamespace(name=name, arguments=arguments)))

    def test_an_end_that_is_refused_starts_nothing_whoever_calls_and_however(self):
        call, started = self.handler(), AssertionError("something was started")
        tasks = {serve.CAPABILITIES: {"extensions": {serve.TASKS: {}}}}
        ends = {"train": train.PARTS, "pretrain": train.PARTS, "answer": answer.PARTS, "validate": ("server",)}
        for limit in (None, 2 << 30):
            with mock.patch.object(cgroup, "limit", lambda limit=limit: limit), \
                    mock.patch.object(threading.Thread, "start", side_effect=started), \
                    mock.patch.object(subprocess, "Popen", side_effect=started), \
                    mock.patch.object(self.academia, "outcome", side_effect=started):
                for name, places in ends.items():
                    bad = ["server:killed", "server:memory"]
                    bad += [f"{w}:memory" for w in places if limit is None and w != "server"]
                    for end in bad:
                        for meta in ({}, tasks, {serve.KEY: "k"}, {**tasks, serve.KEY: "k"}):
                            got = call(name, {**WHOLE[name], "test_end": end}, meta)
                            self.assertEqual((got["isError"], got["_meta"], got["resultType"]),
                                             (True, {serve.CLASS: "underspecified"}, "complete"), (name, end, meta))
                            self.assertIn("test_end", got["content"][0]["text"])
                            self.assertNotIn("structuredContent", got)
        self.assertEqual((self.academia.tasks, self.academia.by_key), ({}, {}))

    def test_a_limit_that_cannot_be_read_is_none(self):
        folder = self.root / "cgroup"
        folder.mkdir()
        for data, want in ((None, None), (b"max\n", None), (b"", None), (b"what", None), (b"\xff\xfe", None),
                           (b"2147483648\n", 2 << 30)):
            if data is not None:
                (folder / "memory.max").write_bytes(data)
            with mock.patch.object(cgroup, "ROOT", folder):
                self.assertEqual(cgroup.limit(), want, data)
                self.assertEqual(ending.problem("training:memory") is None, want is not None, data)
                for end in (None, "server:error", "training:error", "training:killed"):
                    self.assertIsNone(ending.problem(end))

    def test_no_end_asked_of_the_servers_part_is_more_than_an_error(self):
        with mock.patch.object(os, "kill", side_effect=AssertionError("the server was killed")):
            for how in ending.HOW:
                with self.assertRaises(RuntimeError):
                    ending.here(f"server:{how}", ending.SERVER)

    def test_a_run_whose_thread_cannot_start_is_none(self):
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")), \
                self.assertRaises(RuntimeError):
            self.academia.start("train", {"a": 1}, "k")
        self.assertEqual((self.academia.tasks, self.academia.by_key), ({}, {}))

    def test_a_run_reads_what_its_file_holds_as_it_is_copied(self):
        seen = {}

        def trained(args, model, examples, call, watching):
            seen.update(model=model, examples=examples, checkpoint=call.checkpoint)
            return {}

        arguments = {"model": named(b"m"), "examples": [[{"path": "a"}]]}
        self.academia.check_files("train", arguments)
        (self.files / "a").write_bytes(b"later")
        with mock.patch.object(train, "train", trained):
            quiet(self.academia.outcome, "train", arguments)
        self.assertEqual((seen["model"], seen["examples"]), (named(b"m"), [[named(b"later")]]))
        # Its checkpoint is that of the same call with the artifact it was copied as.
        self.assertEqual(Path(seen["checkpoint"]).parent.name,
                         tool.state_key("train", {"model": named(b"m"), "examples": [named(b"later")]}))
        # What the call was sent is what the same call is told by (FS-7).
        self.assertEqual(arguments, {"model": named(b"m"), "examples": [[{"path": "a"}]]})

    def test_a_wait_before_the_files_are_copied_ends_with_the_run(self):
        task = serve.Task("train")
        threading.Timer(0.2, quiet, (task.cancel,)).start()
        began = time.monotonic()
        with self.assertRaises(tool.Cancelled):
            self.academia.outcome("train", {**WHOLE["train"], "examples": [{"path": "a"}], "test_copy_after": 60}, task)
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(list(self.academia.artifacts().iterdir()), [])

    def test_a_copy_ends_with_the_run_and_leaves_nothing(self):
        class Cancelled(tool.Watch):
            def cancelled(self):
                return True

        with self.assertRaises(tool.Cancelled):
            self.academia.with_files("validate", {"file": {"path": "a"}}, Cancelled())
        self.assertEqual(list(self.academia.artifacts().iterdir()), [])

    @unittest.skipUnless(paths.BY_NAME, "a file is opened by its name in a folder on POSIX alone")
    def test_a_link_within_the_folder_is_followed(self):
        (self.files / "d" / "e").mkdir(parents=True)
        (self.files / "d" / "e" / "f").write_bytes(b"f")
        os.symlink("d", self.files / "link")
        os.symlink("../link/e/f", self.files / "d" / "file")
        for path in ("link/e/f", "d/file", "link/file"):
            paths.check(str(self.files), path)
            self.assertEqual(self.academia.with_files("validate", {"file": {"path": path}}), {"file": named(b"f")})

    @unittest.skipUnless(paths.BY_NAME, "a file is opened by its name in a folder on POSIX alone")
    def test_a_link_put_there_as_a_file_is_opened_is_judged_before_it_is_followed(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "f").write_bytes(b"outside")
        (self.files / "other").mkdir()
        (self.files / "other" / "f").write_bytes(b"inside")
        real = paths.open_at
        # A link in the place of the file, and in the place of its folder; leading out, and staying in.
        for name, link, leads in (("d/f", "d/f", str(outside / "f")), ("d/f", "d", str(outside)),
                                  ("d/f", "d/f", "../other/f"), ("d/f", "d", "other")):
            with tempfile.TemporaryDirectory(dir=self.root) as top:
                os.rename(self.files / "other", Path(top) / "other")
                (Path(top) / "d").mkdir()
                (Path(top) / "d" / "f").write_bytes(b"first")
                folder, tries = os.path.realpath(top), []

                def at(*args, folder=folder, link=link, leads=leads, tries=tries):
                    if not tries:
                        os.rename(os.path.join(folder, link), os.path.join(folder, "moved"))
                        os.symlink(leads, os.path.join(folder, link))
                    tries.append(args)
                    return real(*args)
                with mock.patch.object(paths, "open_at", at):
                    if os.path.isabs(leads):
                        with self.assertRaises(tool.Failed) as e:
                            quiet(paths.opened, folder, name)
                        self.assertEqual((e.exception.cls, len(tries)), ("underspecified", 1))
                        self.assertIn(name, e.exception.reason)
                    else:
                        with paths.opened(folder, name) as f:
                            self.assertEqual((f.read(), len(tries)), (b"inside", 2))
                os.rename(os.path.join(folder, "other"), self.files / "other")

    @unittest.skipUnless(paths.BY_NAME, "a file is opened by its name in a folder on POSIX alone")
    def test_a_link_that_is_always_put_back_ends_the_call_and_a_fifo_does_not_hold_it(self):
        (self.files / "b").write_bytes(b"b")
        os.symlink("a", self.files / "l")
        # As a link would be found each time, whatever the path resolved to.
        with mock.patch.object(paths, "resolved", lambda folder, path: str(self.files / "l")):
            self.assertEqual(self.refused("l")[0], "capability")
        os.mkfifo(self.files / "pipe")
        began = time.monotonic()
        cls, why = self.refused("pipe")
        self.assertEqual(cls, "capability")
        self.assertIn("no file", why)
        self.assertLess(time.monotonic() - began, 5)

    def ran(self, **patches):
        """The task of a run that made the artifact b"w", once its thread would have ended."""
        made = named(b"w")
        (self.academia.artifacts() / made["artifact"][7:]).write_bytes(b"w")
        task = serve.Task("train")

        def trained(args, model, examples, call, watching):
            return call.finish({"weights": made}, watching)
        with mock.patch.multiple(self.academia, **patches) if patches else contextlib.nullcontext(), \
                mock.patch.object(train, "train", trained):
            quiet(self.academia.run, task, WHOLE["train"])
        return task.read(), made

    def test_a_file_under_out_is_a_copy_and_is_written_again_when_it_is_no_longer_one(self):
        digest = named(b"w")["artifact"][7:]
        held = self.academia.artifacts() / digest
        held.write_bytes(b"w")
        dest = self.files / "out" / digest

        def written():
            self.assertTrue(self.academia.write_out(digest, tool.Watch()))
            self.assertEqual((dest.read_bytes(), held.read_bytes()), (b"w", b"w"))
            self.assertFalse(dest.is_symlink() or dest.samefile(held))
            self.assertEqual((os.stat(dest).st_nlink, [p.name for p in dest.parent.iterdir()]), (1, [digest]))
            return os.stat(dest)

        first = written()
        # A good one is left as it is.
        self.assertEqual((written().st_mtime_ns, os.stat(dest).st_ino), (first.st_mtime_ns, first.st_ino))
        dest.write_bytes(b"x")      # in place, and the artifact is as it was
        self.assertEqual(held.read_bytes(), b"w")
        written()
        dest.unlink()
        written()
        other = self.root / "other"
        for source in (held, other):
            other.write_bytes(b"w")
            dest.unlink()
            os.link(source, dest)
            written()
            self.assertEqual(os.stat(source).st_nlink, 1)
        if POSIX:
            dest.unlink()
            os.symlink(held, dest)
            written()
            dest.unlink()
            os.mkfifo(dest)
            written()
        self.assertFalse(self.academia.write_out("0" * 64, tool.Watch()))

    def test_a_result_whose_file_cannot_be_written_under_out_names_no_path_and_says_why(self):
        made = named(b"w")
        (self.academia.artifacts() / made["artifact"][7:]).write_bytes(b"w")
        (self.files / "out").write_text("a file")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = self.academia.with_paths({"weights": made}, tool.Watch())
        self.assertEqual(got["weights"], made)
        self.assertIn(f"out/{made['artifact'][7:]}", err.getvalue())
        self.assertEqual((self.files / "out").read_text(), "a file")

    def test_a_run_ends_whatever_fails_as_its_result_is_written_out(self):
        read, made = self.ran()
        self.assertEqual(read["result"]["weights"], dict(made, path="out/" + made["artifact"][7:]))
        read, made = self.ran(write_out=full)
        self.assertEqual((read["state"], read["result"]["weights"]), ("completed", made))

        def broken(*args):
            raise KeyError("a fault of academia's own")
        self.assertEqual(self.ran(with_paths=broken)[0]["state"], "failed")

    @unittest.skipUnless(POSIX, "a process that ignores a signal is POSIX's")
    def test_a_server_ends_whatever_is_busy_and_however_often_it_is_told(self):
        code = ("import os, signal, sys, threading, time\n"
                f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
                "from academia import serve\n"
                "class Runs:\n"
                "    def stop(self, wait):\n"
                "        os.kill(os.getpid(), signal.SIGTERM); time.sleep(0.2); print('stopped', wait)\n"
                "threading.Thread(target=time.sleep, args=(600,)).start()\n"
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                "serve.end(Runs(), 7, 3.0)\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout), (7, "stopped 3.0\n"), r.stderr)


class Publishing(Folder):
    """T-9, FS-6, FS-8 and FS-25: a run's last work, its copy to out/, ends with a cancel, and its
    checkpoint is dropped only after it."""

    CHUNK = 1000
    BIG = b"GGUF" * 2500

    def setUp(self):
        super().setUp()
        (self.root / "files" / "out").mkdir(parents=True)
        self.out = self.root / "files" / "out"
        self.academia = serve.Academia(http=True, state=str(self.root / "s"), device="cpu",
                                       files=str(self.root / "files"))
        for p in (mock.patch.object(tool, "CHUNK", self.CHUNK), no_children(self.BIG)):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def keep(self, data):
        (self.academia.artifacts() / named(data)["artifact"][7:]).write_bytes(data)
        return named(data)

    def calls(self):
        yield "train", {"model": self.keep(tar(WEIGHTS)), "examples": [self.keep(example())]}
        yield "pretrain", {"text": [self.keep(b"some text")], "steps": 1}

    def checkpoint(self, name, arguments):
        path = Path(self.academia.call_of(name, arguments).checkpoint)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"checkpoint")
        return path

    def run_(self, name, arguments, watching=None):
        return quiet(self.academia.outcome, name, arguments, watching or tool.Watch())

    def test_a_cancel_at_any_look_of_the_copy_stops_it_and_keeps_the_checkpoint(self):
        test, real = self, self.academia.with_paths
        for name, arguments in self.calls():
            for path in self.out.iterdir():
                path.unlink()
            kept = self.checkpoint(name, arguments)
            made = self.run_(name, arguments)[0]["structuredContent"]["weights"]
            self.assertFalse(kept.exists())
            dest, whole = self.out / made["artifact"][7:], made["bytes"]
            self.assertEqual(made["path"], f"out/{dest.name}")
            bad = b"x" * whole      # as long as the artifact, so that all of it is hashed first

            class At(tool.Watch):
                """Cancelled at its look `at`, of those since the copy began."""
                copying, looks, at = False, 0, 0

                def cancelled(watch):
                    if not watch.copying:
                        return False
                    watch.looks += 1
                    test.assertEqual(kept.read_bytes(), b"checkpoint")
                    test.assertIn((os.stat(kept.parent).st_dev, os.stat(kept.parent).st_ino), temporary.mine.held)
                    return watch.looks > watch.at

            for at in range(1000):
                self.checkpoint(name, arguments)
                dest.write_bytes(bad)
                watching = At()
                watching.at = at

                def begun(structured, w, watching=watching):
                    watching.copying = True
                    return real(structured, w)
                with mock.patch.object(self.academia, "with_paths", begun):
                    try:
                        result, left = self.run_(name, arguments, watching)
                        break
                    except tool.Cancelled:
                        pass
                self.assertEqual(kept.read_bytes(), b"checkpoint")
                self.assertEqual([p.name for p in self.out.iterdir()], [dest.name])
                # What has the name is what had it, or the whole artifact: named before the last look alone.
                self.assertIn(dest.read_bytes(), (bad, (self.academia.artifacts() / dest.name).read_bytes()))
            # It was cancelled at each chunk of the hash and each of the copy, and after them.
            self.assertGreater(at, 2 * whole // self.CHUNK)
            self.assertEqual((result["isError"], left, kept.exists()), (False, False, False))
            self.assertEqual(result["structuredContent"]["weights"], made)
            self.assertIn(made["path"], result["content"][0]["text"])

    def test_a_cancel_just_before_the_rename_leaves_what_had_the_name(self):
        digest = self.keep(self.BIG)["artifact"][7:]
        (self.out / digest).write_bytes(b"x")
        real, cancelled = temporary.New.becomes, []

        class AtTheEnd(tool.Watch):
            def cancelled(self):
                return bool(cancelled)

        def becomes(new, dest):
            cancelled.append(dest)
            real(new, dest)
        with mock.patch.object(temporary.New, "becomes", becomes), self.assertRaises(tool.Cancelled):
            self.academia.write_out(digest, AtTheEnd())
        self.assertEqual([(p.name, p.read_bytes()) for p in self.out.iterdir()], [(digest, b"x")])

    def test_a_copy_that_fails_ends_the_run_well_and_a_fault_in_it_does_not(self):
        def broken(*args):
            raise KeyError("a fault of academia's own")
        for name, arguments in self.calls():
            kept = self.checkpoint(name, arguments)
            with mock.patch.object(self.academia, "write_out", broken):
                result, left = self.run_(name, arguments)
            self.assertEqual((result["_meta"], left, kept.exists()), ({serve.CLASS: "transient"}, True, True))
            with mock.patch.object(self.academia, "write_out", full):
                result, left = self.run_(name, arguments)
            self.assertEqual((result["isError"], left, kept.exists()), (False, False, False))
            self.assertNotIn("path", result["structuredContent"]["weights"])
            # Where it was cancelled too, it is cancelled.
            self.checkpoint(name, arguments)
            task = serve.Task(name)

            def cancelled(*args, task=task):
                task.cancel()
                full()
            with mock.patch.object(self.academia, "write_out", cancelled), self.assertRaises(tool.Cancelled):
                self.run_(name, arguments, task)
            self.assertTrue(kept.exists())

    def test_a_trials_report_is_written_out_and_its_checkpoint_left_alone(self):
        name, arguments = next(self.calls())
        kept = self.checkpoint(name, arguments)
        report = self.run_(name, {**arguments, "trial": 1})[0]["structuredContent"]["report"]
        self.assertTrue((self.root / "files" / report["path"]).is_file())
        self.assertEqual(kept.read_bytes(), b"checkpoint")


class Building(Folder):
    """FS-54 and FS-55: what a build that fails, is stopped or is beside another leaves."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(build, "CACHE", self.root), mock.patch.object(build, "say", lambda *a: None)):
            p.start()
            self.addCleanup(p.stop)

    def test_only_a_whole_layer_is_used_and_no_other_is_touched(self):
        whole = json.dumps(dict.fromkeys(("layer", "diffId", "gpuVersions", "config", "env", "cwd")))
        for folder, says in (("k", None), ("k.1", "{"), ("k.2", '{"layer": {}}'), ("k.3", whole), ("other.1", whole)):
            (self.root / folder).mkdir()
            if says:
                (self.root / folder / "layer.json").write_text(says)
        before = sorted(self.root.rglob("*"))
        self.assertIsNone(build.kept_layer("k"))
        self.assertEqual(sorted(self.root.rglob("*")), before)
        (self.root / "k.3" / "layer.tar.zst").write_bytes(b"")
        self.assertEqual(build.kept_layer("k")[0], self.root / "k.3")

    def test_a_layer_that_fails_removes_its_own_folder_unless_a_container_may_use_it(self):
        (self.root / "k.other").mkdir()
        for in_use in (False, True):
            def failing(ref, root, work, in_use=in_use):
                root.mkdir()
                if in_use:
                    build.IN_USE.add(root)
                    self.addCleanup(build.IN_USE.discard, root)
                raise SystemExit("no base")
            with mock.patch.object(build, "base", failing), self.assertRaises(SystemExit):
                build.make_layer(ROOT, [("FROM", "x")], None, "k")
            left = [p for p in self.root.glob("k.*") if p.name != "k.other"]
            self.assertEqual(len(left), 1 if in_use else 0)
        self.assertTrue((self.root / "k.other").is_dir())

    def test_the_base_image_is_never_removed(self):
        said = []

        def ctr(*args, **kw):
            said.append(args)
            if args[:2] == ("images", "export"):
                raise SystemExit("the export failed")
            return mock.Mock(stdout="", returncode=0)
        with mock.patch.object(build, "ctr", ctr), self.assertRaises(SystemExit):
            build.base("ref", self.root / "rootfs", self.root)
        self.assertEqual([a[:2] for a in said], [("images", "ls"), ("images", "pull"), ("images", "export")])

    @unittest.skipUnless(POSIX, "another user's folder is POSIX's")
    def test_another_users_folder_is_not_given_other_modes(self):
        d = self.root / "d"
        (d / "shut").mkdir(parents=True)
        (d / "shut" / "f").write_text("x")
        (d / "shut").chmod(0o500)
        real = os.chmod
        changed = []
        with mock.patch.object(os, "getuid", lambda: os.lstat(d).st_uid + 1), \
                mock.patch.object(os, "chmod", lambda *a, **k: changed.append(a)), \
                contextlib.suppress(OSError):
            build.remove(d)
        self.assertEqual(changed, [])
        if d.exists():
            real(d, 0o755)
            build.remove(d)
        self.assertFalse(d.exists())

    @unittest.skipUnless(POSIX, "it runs what a container of Linux would")
    def test_a_step_that_takes_too_long_has_its_own_container_ended_and_its_files_handed_back(self):
        for stays in (False, True):
            root = self.root / f"root-{stays}"
            (root / "etc").mkdir(parents=True)
            said, ran = [], []

            def ctr(*args, stays=stays, said=said, ran=ran, **kw):
                said.append(args)
                if args[0] == "run":
                    ran.append(args[args.index("/bin/sh") - 1])
                    if len(ran) == 1:
                        raise subprocess.TimeoutExpired("ctr", 1)
                return mock.Mock(stdout=ran[0] if stays else "another", returncode=0)
            # What is left for a container that is still there is left in the test's own folder.
            with mock.patch.object(build, "ctr", ctr), mock.patch.object(tempfile, "tempdir", str(self.root)), \
                    self.assertRaisesRegex(SystemExit, "did not end"):
                build.run_step(root, "true", [], "/", 1)
            self.addCleanup(build.IN_USE.discard, root)
            self.assertTrue(ran[0].startswith(f"academia-build-{os.getpid()}-"))
            # Nothing is handed back under a container that is still there.
            self.assertEqual(ran[1:], [] if stays else [ran[0] + "-back"])
            self.assertEqual(root in build.IN_USE, stays)
            ended = {a[-1] for a in said if a[:2] in (("tasks", "kill"), ("tasks", "rm"), ("containers", "rm"))}
            self.assertEqual(ended, set(ran))

    @unittest.skipUnless(POSIX, "flock is POSIX's")
    def test_builds_of_one_layer_wait_for_each_other(self):
        order = []

        def second():
            with build.locked("k"):
                order.append("second")
        with build.locked("k"):
            t = threading.Thread(target=second)
            t.start()
            time.sleep(0.3)
            with build.locked("another"):
                order.append("first")
        t.join(10)
        self.assertEqual(order, ["first", "second"])

    def test_an_archive_is_replaced_once_whole_and_not_before(self):
        kept = self.root / "kept"
        kept.mkdir()
        (kept / "layer.tar.zst").write_bytes(b"layer")
        layer = {"mediaType": build.ZSTD, "digest": "sha256:" + "a" * 64, "size": 5}
        saved = {"config": {}, "env": [], "cwd": "/", "layer": layer, "diffId": "sha256:" + "b" * 64,
                 "gpuVersions": {build.LEVEL_ZERO: "1", build.COMPUTE_RUNTIME: "2"}}
        context = self.root / "context"
        context.mkdir()
        (context / "Containerfile").write_text("FROM x\nRUN true\n")
        out = self.root / "image.tar"
        out.write_bytes(b"what was there")

        def made():
            return build.build(context, str(out), False, None, "t")[1]
        with mock.patch.object(build, "kept_layer", lambda key: (kept, saved)), \
                mock.patch.object(build, "locked", lambda key: contextlib.nullcontext()):
            with mock.patch.object(build, "oci_archive", full), self.assertRaises(OSError):
                made()
            self.assertEqual(out.read_bytes(), b"what was there")
            digest = made()
        with tarfile.open(out) as t:
            self.assertEqual(json.load(t.extractfile("index.json"))["manifests"][0]["digest"], digest)
        self.assertEqual(list(self.root.glob(".*.part")), [])


if __name__ == "__main__":
    unittest.main()
