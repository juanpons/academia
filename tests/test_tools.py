"""The tools of `academia serve`: what needs no GPU, no PyTorch and no MCP, run as test_academia.py is
(`python3 -m unittest discover tests`). The server itself, on its standard input and output and
at an endpoint, is the behaviour tests' (test/features)."""
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

from apart import set_up as setUpModule, tear_down as tearDownModule  # noqa: E402,F401
from academia import answer, backend, cgroup, cli, pretrain, serve, served, tool, train  # noqa: E402


def quiet(f, *args, **kw):
    """`f` called with what it writes to standard error dropped: a failure says why there."""
    with redirect_stderr(io.StringIO()):
        return f(*args, **kw)


def named(data):
    return {"artifact": "sha256:" + hashlib.sha256(data).hexdigest(), "bytes": len(data)}


class Folder(unittest.TestCase):
    """A call's places under a temporary folder, which its scratch files go to too, and `put`, which
    writes an artifact there."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        work = self.root / "work"
        work.mkdir()
        self.env = mock.patch.dict(os.environ, {"ACADEMIA_WORK": str(work)})
        self.env.start()
        self.addCleanup(self.env.stop)
        for d in ("artifacts", "out", "state"):
            (self.root / d).mkdir()
        self.call = tool.Call(artifacts=str(self.root / "artifacts"), out=str(self.root / "out"),
                              checkpoint=str(self.root / "state" / tool.CHECKPOINT))

    def tearDown(self):
        self.dir.cleanup()

    def put(self, data):
        got = named(data)
        (self.root / "artifacts" / got["artifact"][7:]).write_bytes(data)
        return got


def example(last="assistant"):
    return json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": last, "content": "a"}]}).encode()


# What each tool requires.
WHOLE = {
    "train": {"model": named(b"m"), "examples": [named(b"e")]},
    "pretrain": {"text": [named(b"t")], "steps": 2},
    "answer": {"weights": named(b"w"), "cases": named(b"c")},
    "validate": {"file": named(b"f"), "kind": "chat"},
}


def options(name, **changes):
    """The tool's options, given what it requires and `changes`."""
    return quiet(serve.options, name, {**WHOLE[name], **changes})


class Schemas(unittest.TestCase):
    """FS-2: each tool's inputSchema, read from its parser."""

    def test_each_tool_requires_its_arguments_and_gives_the_defaults(self):
        self.assertEqual({n: serve.schema(n)["required"] for n in serve.TOOLS},
                         {"train": ["model", "examples"], "pretrain": ["text"], "answer": ["weights", "cases"],
                          "validate": ["file", "kind"]})
        s = serve.schema("train")
        self.assertEqual((s["properties"]["rank"]["default"], s["properties"]["max_seq_len"]["default"]), (16, 2048))
        self.assertEqual(s["properties"]["examples"]["type"], "array")
        self.assertEqual(s["properties"]["model"], serve.ARTIFACT)
        self.assertEqual(s["properties"]["rank"]["type"], "integer")
        self.assertEqual(s["properties"]["lr"]["type"], "number")
        self.assertEqual(serve.schema("pretrain")["anyOf"], [{"required": ["steps"]}, {"required": ["tokens"]}])
        self.assertEqual(serve.schema("validate")["properties"]["kind"]["enum"], ["chat", "corpus"])
        self.assertEqual(sorted(serve.schema("answer")["properties"]), ["cases", "weights"])

    def test_with_a_folder_an_input_is_an_artifact_or_a_path(self):
        one = {"anyOf": [serve.ARTIFACT, serve.PATH_ARGUMENT]}
        self.assertEqual(serve.schema("answer", True)["properties"]["cases"], one)
        *single, several = serve.schema("train", True)["properties"]["examples"]["items"]["anyOf"]
        self.assertEqual((single, several["items"], several["minItems"]), (one["anyOf"], one, 1))

    def test_an_entry_of_a_list_is_an_artifact_or_a_list_of_them_and_the_list_may_be_empty(self):
        for name, argument in (("train", "examples"), ("pretrain", "text")):
            given = serve.schema(name)["properties"][argument]
            self.assertNotIn("minItems", given)
            one, several = given["items"]["anyOf"]
            self.assertEqual((one, several["type"], several["items"], several["minItems"]),
                             (serve.ARTIFACT, "array", serve.ARTIFACT, 1))

    def test_an_option_kept_for_tests_is_taken_and_not_listed(self):
        self.assertNotIn("test_exit_after_step", serve.schema("train")["properties"])
        o = options("train", test_exit_after_step=20, test_gguf_extra_layer=True)
        self.assertEqual((o.test_exit_after_step, o.test_gguf_extra_layer), (20, True))

    def test_every_tool_describes_itself_and_every_listed_option(self):
        for name, t in serve.TOOLS.items():
            self.assertTrue(t.description.strip(), name)
            s = serve.schema(name)
            self.assertEqual(s["type"], "object")
            for argument, p in s["properties"].items():
                if argument in t.artifacts:
                    continue
                self.assertTrue(p.get("description"), f"{name}.{argument} says nothing of itself")
                self.assertNotIn("--", p["description"], f"{name}.{argument} names an option, not an argument")


class Arguments(unittest.TestCase):
    """FS-2, FS-3, FS-43 and FS-49: an argument is its tool's option, parsed by the tool's parser, and
    what the arguments alone show to be wrong is refused."""

    def refused(self, name, arguments, *holds):
        with self.assertRaises(tool.Failed, msg=f"{name} {arguments}") as e:
            quiet(serve.options, name, arguments)
        self.assertEqual(e.exception.cls, "underspecified")
        for text in holds:
            self.assertRegex(e.exception.reason, rf"(?<!\w){text}(?!\w)")
        self.assertNotRegex(e.exception.reason, r"--[a-z]")

    def test_arguments_are_the_options_under_their_names(self):
        o = options("train", steps=40, checkpoint_every=10, device="cpu", lr=0.0002, gguf_type="f16")
        self.assertEqual((o.steps, o.checkpoint_every, o.device, o.lr, o.gguf_type, o.rank), (40, 10, "cpu", 0.0002, "f16", 16))

    def test_a_whole_number_given_as_a_float_is_the_integer(self):
        self.assertEqual(options("train", steps=40.0).steps, 40)

    def test_a_separator_that_begins_with_dashes_is_one_line(self):
        self.assertEqual(options("pretrain", separator="---").separator, "---")
        self.assertEqual(options("validate", kind="corpus", separator="---").separator, "---")

    def test_a_flag_is_true_or_false(self):
        self.assertFalse(options("train", test_gguf_extra_layer=False).test_gguf_extra_layer)
        self.refused("train", {**WHOLE["train"], "test_gguf_extra_layer": "yes"}, "test_gguf_extra_layer")

    def test_a_value_of_another_type_than_the_schema_gives_is_refused_naming_the_argument(self):
        # A text is no number, whatever it spells, and a number no text.
        a = named(b"a")
        for name, changes in (("train", {"steps": "many"}), ("train", {"steps": "40"}), ("train", {"steps": 1.5}),
                              ("train", {"steps": True}), ("train", {"steps": [1]}), ("train", {"lr": "0.1"}),
                              ("train", {"device": 0}), ("pretrain", {"seq_len": "64"}), ("train", {"model": [a]}),
                              ("train", {"model": "tiny"}), ("train", {"examples": a}), ("train", {"examples": ["pairs"]}),
                              ("train", {"model": {"artifact": "sha256:short", "bytes": 1}}), ("pretrain", {"text": a}),
                              ("answer", {"weights": [a]}), ("answer", {"cases": [a]}), ("validate", {"file": [a]}),
                              ("validate", {"kind": 1})):
            self.refused(name, {**WHOLE[name], **changes}, *changes)

    def test_a_list_of_artifacts_may_be_empty_or_hold_lists_that_are_not(self):
        options("pretrain", text=[])
        options("train", examples=[])
        options("train", examples=[named(b"a"), [named(b"b"), {"path": "c"}]])
        options("train", examples=[{"path": "a"}], model={"path": "b"})
        for name, argument in (("train", "examples"), ("pretrain", "text")):
            for bad in ([named(b"a"), [named(b"b"), [named(b"c")]]], [named(b"a"), []], [[]], [[{"path": "a"}, 1]]):
                self.refused(name, {**WHOLE[name], argument: bad}, argument)

    def test_a_path_that_is_no_text_or_is_empty_is_refused_naming_the_argument(self):
        for path in (None, 1, "", ["a"], {}, True):
            one = {"path": path}
            for name, changes in (("train", {"model": one}), ("train", {"examples": [one]}),
                                  ("train", {"examples": [named(b"a"), [one]]}), ("pretrain", {"text": [one]}),
                                  ("answer", {"cases": one}), ("validate", {"file": one})):
                self.refused(name, {**WHOLE[name], **changes}, *changes)

    def test_a_list_within_the_list_is_read_as_its_entries(self):
        a, b, c = (named(x) for x in (b"a", b"b", b"c"))
        hexes = [x["artifact"][7:] for x in (c, a, b, a)]
        self.assertEqual(tool.artifacts_of([c, [a, b], a]), hexes)
        self.assertEqual(tool.artifacts_of([[c, a, b, a]]), hexes)
        self.assertEqual(tool.artifacts_of([]), [])
        for bad in (None, a, [a, []], [[a, [b]]], [a, {"path": "b"}]):
            self.assertIsNone(tool.artifacts_of(bad), bad)

    def test_an_argument_the_tool_does_not_take_is_refused_naming_those_it_takes(self):
        self.refused("pretrain", {**WHOLE["pretrain"], "max_seq_len": 64}, "max_seq_len", "seq_len")
        self.refused("answer", {**WHOLE["answer"], "model": named(b"w")}, "model", "weights")
        self.refused("train", {**WHOLE["train"], "nonsense": None}, "nonsense")

    def test_an_argument_that_is_missing_is_refused_naming_it(self):
        for name, whole in WHOLE.items():
            for argument in serve.TOOLS[name].required:
                self.refused(name, {k: v for k, v in whole.items() if k != argument}, argument)
                self.refused(name, {**whole, argument: None}, argument)
        self.refused("pretrain", {"text": [named(b"t")]}, "steps", "tokens")
        self.refused("pretrain", {**WHOLE["pretrain"], "tokens": 2}, "tokens")

    def test_validate_refuses_what_it_cannot_judge_by(self):
        self.refused("validate", {**WHOLE["validate"], "kind": "images"}, "kind", "chat", "corpus")
        self.refused("validate", {**WHOLE["validate"], "separator": "---"}, "separator")
        self.refused("validate", {**WHOLE["validate"], "kind": "corpus", "separator": "a\nb"}, "separator")

    def test_a_client_declares_tasks_in_its_capabilities(self):
        caps = {serve.CAPABILITIES: {"extensions": {serve.TASKS: {}}}}
        self.assertTrue(serve.declares_tasks({"_meta": caps}))
        for params in (None, {}, {"_meta": {}}, {"_meta": {serve.CAPABILITIES: {}}},
                       {"_meta": {serve.CAPABILITIES: {"extensions": {"other/extension": {}}}}}):
            self.assertFalse(serve.declares_tasks(params), params)


class Places(Folder):
    """T-11, T-13 and FS-25: a call's artifacts and its checkpoint, as files."""

    def test_an_artifact_made_is_written_under_its_digest_and_named(self):
        src = self.root / "weights.tar"
        src.write_bytes(b"w" * 3000)
        got = self.call.emit(src)
        self.assertEqual(got, named(b"w" * 3000))
        self.assertEqual((self.root / "out" / got["artifact"][7:]).read_bytes(), b"w" * 3000)
        self.assertFalse(src.exists())
        self.assertEqual([p.name for p in (self.root / "out").iterdir()], [got["artifact"][7:]])

    def test_an_artifact_the_call_was_not_sent_ends_it(self):
        self.assertEqual(self.call.path(self.put(b"x")["artifact"]).read_bytes(), b"x")
        for digest in ("sha256:" + "0" * 64, "../../etc/passwd", ""):
            with self.assertRaises(tool.Failed) as e:
                quiet(self.call.path, digest)
            self.assertEqual(e.exception.cls, "underspecified")

    def test_the_checkpoint_is_written_whole_read_back_and_dropped(self):
        src, back = self.root / "ck.tar", self.root / "back.tar"
        self.assertFalse(self.call.read_checkpoint(back))
        self.assertFalse(self.call.kept())
        src.write_bytes(b"checkpoint")
        with self.call.working(tool.Watch()):
            self.call.write_checkpoint(src)
        self.assertTrue(self.call.kept())
        self.assertTrue(self.call.read_checkpoint(back))
        self.assertEqual(back.read_bytes(), b"checkpoint")
        self.assertEqual([p.name for p in (self.root / "state").iterdir()], [tool.CHECKPOINT])
        self.call.drop_checkpoint()
        self.assertFalse(self.call.kept())

    def test_a_call_with_no_place_for_a_checkpoint_writes_none(self):
        call = tool.Call(artifacts=self.call.artifacts, out=self.call.out)
        src = self.root / "ck.tar"
        src.write_bytes(b"checkpoint")
        call.write_checkpoint(src)
        self.assertFalse(call.kept())
        self.assertEqual(list((self.root / "state").iterdir()), [])

    def test_a_calls_places_travel_to_its_child_as_they_are(self):
        self.assertEqual(tool.Call(**json.loads(json.dumps(self.call.doc()))), self.call)

    def test_the_state_of_an_endpoint_is_keyed_by_the_arguments_that_key_it(self):
        a = {"model": named(b"m"), "examples": [named(b"e1"), named(b"e2")]}
        self.assertEqual(tool.state_key("train", a), tool.state_key("train", dict(reversed(list(a.items())))))
        self.assertNotEqual(tool.state_key("train", a), tool.state_key("train", dict(a, model=named(b"other"))))
        self.assertNotEqual(tool.state_key("train", a), tool.state_key("pretrain", a))
        self.assertTrue(tool.is_hex(tool.state_key("train", a)))

    def test_a_list_within_a_list_keys_a_checkpoint_as_its_entries(self):
        academia = serve.Academia(http=True, state=str(self.root / "s"), device="cpu")
        m, a, b = named(b"m"), named(b"a"), named(b"b")

        def kept(tool_name, **arguments):
            return Path(academia.call_of(tool_name, arguments).checkpoint)

        one = kept("train", model=m, examples=[a, b])
        self.assertEqual(one, kept("train", model=m, examples=[[a, b]]))
        self.assertEqual(one, kept("train", model=m, examples=[a, [b]], rank=4))
        self.assertNotEqual(one, kept("train", model=m, examples=[b, a]))
        self.assertEqual(kept("pretrain", text=[a, b]), kept("pretrain", text=[[a], b]))
        # A plain list keys one as it always has: what an academia before kept is still found.
        self.assertEqual(one.parent.name, tool.state_key("train", {"model": m, "examples": [a, b]}))
        # One sent back as a result named it is the same artifact.
        back = [dict(x, path="out/" + x["artifact"][7:], more=1) for x in (m, a, b)]
        self.assertEqual(one, kept("train", model=back[0], examples=[back[1], [back[2]]]))
        self.assertEqual(kept("pretrain", text=[a, b]), kept("pretrain", text=back[1:]))

    def test_a_checkpoint_another_run_removes_as_it_is_read_is_none(self):
        (self.root / "state" / tool.CHECKPOINT).write_bytes(b"checkpoint")
        with mock.patch("os.path.isfile", lambda p: True):
            self.call.drop_checkpoint()
            self.assertFalse(self.call.read_checkpoint(self.root / "back.tar"))
        self.assertFalse((self.root / "back.tar").exists())

    def test_at_an_endpoint_the_checkpoint_is_under_the_state_folder_only_when_one_is_given(self):
        arguments = {"model": named(b"m"), "examples": [named(b"e")], "steps": 5}
        kept = serve.Academia(http=True, state=str(self.root / "s"), device="cpu")
        call = kept.call_of("train", arguments)
        self.assertEqual(Path(call.checkpoint).parent.parent, self.root / "s")
        self.assertEqual((call.artifacts, call.out, call.device), (str(self.root / "s" / "artifacts"),) * 2 + ("cpu",))
        # Other options on the same base and examples find the same checkpoint (FS-25).
        self.assertEqual(kept.call_of("train", dict(arguments, steps=9)).checkpoint, call.checkpoint)
        self.assertNotEqual(kept.call_of("train", dict(arguments, model=named(b"n"))).checkpoint, call.checkpoint)
        self.assertIsNone(kept.call_of("answer", WHOLE["answer"]).checkpoint)
        self.assertIsNone(serve.Academia(http=True, device="cpu").call_of("train", arguments).checkpoint)


class Children(Folder):
    """What ended a child, and the steps it trained, as its parent reads them."""

    def test_a_failure_and_a_complaint_are_raised_again_by_the_parent(self):
        tool.raise_marked(self.root)
        tool.mark(self.root, tool.Failed("budget", "memory: too much"))
        with self.assertRaises(tool.Failed) as e:
            tool.raise_marked(self.root)
        self.assertEqual((e.exception.cls, e.exception.reason), ("budget", "memory: too much"))
        tool.mark(self.root, tool.Complained("ab" * 32, "not a training example"))
        with self.assertRaises(tool.Complained) as c:
            tool.raise_marked(self.root)
        self.assertEqual((c.exception.artifact, c.exception.reason), ("sha256:" + "ab" * 32, "not a training example"))

    def test_a_child_that_ended_saying_nothing_ends_the_call_transient(self):
        tool.ended(self.root, 0, tool.TRAINING, 0)
        with self.assertRaises(tool.Failed) as e:
            quiet(tool.ended, self.root, 3, tool.TRAINING, 0)
        self.assertEqual(e.exception.cls, "transient")
        self.assertIn("the training process ended with the status 3", e.exception.reason)

    def test_steps_are_read_as_they_are_appended_whole_lines_only(self):
        steps = tool.Steps(self.root)
        self.assertEqual(steps.new(), [])
        tool.note_step(self.root, 1, 40, 2.5)
        tool.note_step(self.root, 2, 40, 2.25, True)
        self.assertEqual([(s["step"], s["mark"]) for s in steps.new()], [(1, False), (2, True)])
        self.assertEqual(steps.new(), [])
        with open(self.root / tool.STATUS, "a", encoding="utf-8") as f:
            f.write('{"step": 3, "total": 40, "lo')
        self.assertEqual(steps.new(), [])
        with open(self.root / tool.STATUS, "a", encoding="utf-8") as f:
            f.write('ss": 2.0, "mark": false}\n')
        self.assertEqual([s["step"] for s in steps.new()], [3])

    def test_a_status_says_the_step_the_total_and_the_loss(self):
        self.assertEqual(tool.said(10, 40, 2.34567), "step 10 of 40, loss 2.3457")

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_cancelled_call_kills_its_child(self):
        import time
        pid = self.root / "pid"

        class Once(tool.Watch):
            def cancelled(self):
                return pid.exists() and pid.read_text() != ""
        code = f"import os, time; open({str(pid)!r}, 'w').write(str(os.getpid())); time.sleep(600)"
        began = time.monotonic()
        with self.assertRaises(tool.Cancelled):
            tool.run([sys.executable, "-c", code], Once())
        self.assertLess(time.monotonic() - began, 30)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)

    def test_a_cancelled_call_starts_no_child(self):
        class Cancelled(tool.Watch):
            def cancelled(self):
                return True
        with self.assertRaises(tool.Cancelled):
            tool.run(["/no/such/program"], Cancelled())

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_child_that_ended_once_its_call_was_cancelled_is_cancelled(self):
        # FS-6: the child a cancel killed is no failure with the status -9.
        class After(tool.Watch):
            def cancelled(self):
                return self.proc is not None and self.proc.poll() is not None
        for capture in (False, True):
            with self.assertRaises(tool.Cancelled):
                tool.run([sys.executable, "-c", "raise SystemExit(0)"], After(), capture=capture)

    def test_a_results_text_names_the_path_of_each_artifact_that_has_one(self):
        # FS-8.
        item = {"artifact": "sha256:" + "a" * 64, "bytes": 3}
        self.assertNotIn("out/", serve.summary("train", {"weights": item}))
        self.assertIn("out/" + "a" * 64, serve.summary("train", {"weights": dict(item, path="out/" + "a" * 64)}))

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_child_run_to_its_end_gives_its_status_and_what_it_wrote(self):
        code = "import sys; print('out'); print('err', file=sys.stderr); raise SystemExit(4)"
        self.assertEqual(tool.run([sys.executable, "-c", code], capture=True), (4, "out\n", "err\n"))


class Tasks(unittest.TestCase):
    """FS-24, T-8 to T-10: a kept run, as `tasks/get` answers it."""

    def step(self, n, mark=False, total=40):
        return {"step": n, "total": total, "loss": 2.0, "mark": mark}

    def test_a_working_task_has_no_lifetime_and_says_how_far_it_is(self):
        got = serve.Task("train").wire()
        self.assertEqual((got["status"], got["ttlMs"], got["statusMessage"]), ("working", None, serve.starting("cpu")))
        self.assertNotIn("result", got)

    def test_each_checkpoints_step_is_shown_in_turn_before_the_run_is_said_to_have_ended(self):
        t = serve.Task("train")
        for n in range(1, 31):
            t.status(self.step(n, n % 10 == 0))
        t.end({"content": [], "isError": False, "structuredContent": {"weights": {}}}, False)
        shown = [t.wire() for _ in range(4)]
        self.assertEqual([s["statusMessage"] for s in shown[:3]], [tool.said(n, 40, 2.0) for n in (10, 20, 30)])
        self.assertEqual([s["status"] for s in shown], ["working", "working", "completed", "completed"])
        self.assertEqual(shown[2]["result"]["resultType"], "complete")
        self.assertIsInstance(shown[2]["ttlMs"], int)

    def test_a_step_between_checkpoints_is_told_only_when_the_status_is_old(self):
        t = serve.Task("train")
        t.status(self.step(3))
        self.assertEqual(t.wire()["statusMessage"], serve.starting("cpu"))
        every, serve.STATUS_EVERY = serve.STATUS_EVERY, 0.0
        try:
            self.assertEqual(t.wire()["statusMessage"], tool.said(3, 40, 2.0))
        finally:
            serve.STATUS_EVERY = every

    def test_how_far_an_answering_run_is_is_shown_at_once(self):
        # FS-42.
        t = serve.Task("answer")
        self.assertEqual(t.wire()["statusMessage"], "starting on cpu")
        self.assertEqual(t.read()["status"], "starting on cpu")
        t.progress("case 1 of 3")
        t.progress("case 2 of 3")
        self.assertEqual(t.wire()["statusMessage"], "case 2 of 3")
        self.assertEqual(t.read()["status"], "case 2 of 3")

    def test_a_run_that_had_ended_is_left_as_it_is_by_the_tool_cancel(self):
        # FS-6.
        a = serve.Academia(http=True, device="cpu")
        t = a.tasks["k"] = serve.Task("train")
        t.end({"content": [], "isError": False, "structuredContent": {"weights": {}}}, False)
        self.assertEqual(a.keyed("cancel", {"run": "k"})["structuredContent"], {"run": "k", "state": "completed"})
        self.assertEqual(a.keyed("view", {"run": "k"})["structuredContent"]["result"], {"weights": {}})
        for arguments in ({}, {"run": 1}, {"run": "no-such"}, {"run": "k", "other": 1}):
            self.assertEqual(a.keyed("view", arguments)["_meta"], {serve.CLASS: "underspecified"})

    def test_a_run_that_failed_and_left_a_checkpoint_names_its_step_last(self):
        every, serve.STATUS_EVERY = serve.STATUS_EVERY, 0.0
        try:
            t = serve.Task("train")
            for n in range(1, 21):
                t.status(self.step(n, n % 10 == 0))
            self.assertEqual([t.wire()["statusMessage"] for _ in range(2)], [tool.said(n, 40, 2.0) for n in (10, 20)])
            # Four steps on, told because the status was old; then the run fails, its checkpoint that of step 20.
            for n in range(21, 25):
                t.status(self.step(n))
            self.assertEqual(t.wire()["statusMessage"], tool.said(24, 40, 2.0))
            t.end({"content": [], "isError": True}, True)
            last = t.wire()
            self.assertEqual((last["status"], last["statusMessage"]), ("completed", tool.said(20, 40, 2.0)))
        finally:
            serve.STATUS_EVERY = every

    def test_a_cancelled_task_is_cancelled_at_once_and_stays_so(self):
        t = serve.Task("train")
        t.status(self.step(10, True))
        t.cancel()
        self.assertTrue(t.cancelled())
        t.end({"content": [], "isError": False}, False)
        got = t.wire()
        self.assertEqual(got["status"], "cancelled")
        self.assertNotIn("result", got)

    def test_a_cancelled_run_is_written_of_as_cancelled_with_its_key_and_once(self):
        # FS-6: `cancelled` and the key, no class of failure; a run that had ended is written of no more.
        t = serve.Task("train")
        said = io.StringIO()
        with redirect_stderr(said):
            t.cancel()
            t.cancel()
        lines = said.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("cancelled", lines[0])
        self.assertIn(t.id, lines[0])
        self.assertNotIn("transient", lines[0])
        ended = serve.Task("train")
        ended.end({"content": [], "isError": False}, False)
        said = io.StringIO()
        with redirect_stderr(said):
            ended.cancel()
        self.assertEqual(said.getvalue(), "")

    def test_a_task_whose_run_had_ended_is_cancelled_too(self):
        t = serve.Task("train")
        t.end({"content": [], "isError": True}, False)
        self.assertEqual(t.wire()["status"], "completed")
        t.cancel()
        got = t.wire()
        self.assertEqual(got["status"], "cancelled")
        self.assertNotIn("result", got)

    def test_one_key_one_run(self):
        a = serve.Academia(http=True, device="cpu")
        ran = []
        a.run = lambda task, arguments: ran.append(task.id)
        first, read = a.start("train", {}, "k1")
        self.assertEqual(read, {"state": "working", "status": "starting on cpu"})
        self.assertIs(a.start("train", {}, "k1")[0], first)
        self.assertIsNot(a.start("train", {}, "k2")[0], first)
        self.assertIsNot(a.start("train", {}, None)[0], a.start("train", {}, None)[0])
        self.assertIs(a.task(first.id), first)
        self.assertIsNone(a.task("no-such-task"))
        import time
        deadline = time.monotonic() + 10
        while len(ran) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(ran), 4)


    def test_a_run_that_fails_at_once_is_still_answered_as_working(self):
        # FS-4.
        a = serve.Academia(http=True, device="cpu")
        a.run = lambda task, arguments: task.end(serve.error("no", {serve.CLASS: "capability"}), False)
        task, read = a.start("answer", {}, None, plain=True)
        task.thread.join(10)
        self.assertEqual(read["state"], "working")
        self.assertEqual(task.read(), {"state": "failed", "error": {"message": "no", "class": "capability"}})


class Devices(unittest.TestCase):
    """FS-22, FS-23: the device a call trains on."""

    def options(self, **arguments):
        return train.Options.of(options("train", **arguments))

    def reason(self, o, call):
        with self.assertRaises(tool.Failed) as e:
            quiet(train.device, o, call)
        self.assertEqual(e.exception.cls, "capability")
        return e.exception.reason

    def test_at_an_endpoint_the_device_is_the_servers(self):
        call = tool.Call(device="cpu")
        self.assertEqual(train.device(self.options(), call), "cpu")
        self.assertEqual(train.device(self.options(device="cpu"), call), "cpu")
        why = self.reason(self.options(device="xpu:0"), call)
        self.assertIn("xpu:0", why)
        self.assertIn("cpu", why)

    def test_started_with_no_gpu_it_trains_on_the_cpu_only_when_asked(self):
        self.assertEqual(train.device(self.options(device="cpu"), tool.Call()), "cpu")
        self.assertEqual(self.reason(self.options(), tool.Call()), train.NO_GPU)
        self.assertIn("no GPU", train.NO_GPU)

    def test_started_with_a_gpu_it_trains_on_the_backends_first(self):
        call = tool.Call(gpus=[{"kind": "arc"}])
        self.assertEqual(train.device(self.options(), call), backend.DEVICE)
        self.assertIn("the device cpu with a GPU given", self.reason(self.options(device="cpu"), call))
        self.assertIn("2 GPUs", self.reason(self.options(), tool.Call(gpus=[{}, {}])))
        self.assertIn("nowhere:3", self.reason(self.options(device="nowhere:3"), call))


class Inputs(Folder):
    """FS-2 and FS-24: a tool's inputs are artifacts, named to it by their digests alone."""

    def test_train_takes_one_model_and_a_list_of_examples(self):
        m, e1, e2 = named(b"m"), named(b"e1"), named(b"e2")
        self.assertEqual(train.inputs(m, [e1, e2]), (m["artifact"][7:], [e1["artifact"][7:], e2["artifact"][7:]]))
        # A list within the list is read as its items.
        self.assertEqual(train.inputs(m, [[e1], e2])[1], [e1["artifact"][7:], e2["artifact"][7:]])
        with self.assertRaises(tool.Failed) as e:
            quiet(train.inputs, m, [])
        self.assertEqual(e.exception.cls, "capability")

    def weights(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            for name in ("hf/config.json", "model.gguf", "academia.json"):
                info = tarfile.TarInfo(name)
                info.size = 2
                t.addfile(info, io.BytesIO(b"{}"))
        return buf.getvalue()

    def test_pretrain_refuses_a_models_weights_among_its_text_by_their_digest(self):
        text, model = self.put("Some text.\n".encode()), self.put(self.weights())
        self.assertEqual(pretrain.inputs([text, text], self.call), [text["artifact"][7:]])
        with self.assertRaises(tool.Failed) as e:
            quiet(pretrain.inputs, [text, model], self.call)
        self.assertEqual(e.exception.cls, "capability")
        self.assertIn(model["artifact"], e.exception.reason)
        self.assertIn("no model's weights", e.exception.reason)
        with self.assertRaises(tool.Failed) as none:
            quiet(pretrain.inputs, [], self.call)
        self.assertIn("no text", none.exception.reason)

    def test_an_empty_list_is_answered_as_such_whatever_the_device(self):
        # A started server given no GPU, and no device: there is none to train on.
        call = tool.Call()
        for f, name, says in ((lambda o: train.train(o, named(b"m"), [], call), "train", "no training examples"),
                              (lambda o: pretrain.pretrain(o, [], call), "pretrain", "no text")):
            with self.assertRaises(tool.Failed) as e:
                quiet(f, options(name))
            self.assertEqual(e.exception.cls, "capability")
            self.assertIn(says, e.exception.reason)

    def test_pretrain_reads_each_item_once_in_the_order_of_the_digests(self):
        a, b, c = sorted((named(x) for x in (b"a", b"b", b"c")), key=lambda x: x["artifact"])
        self.assertEqual(pretrain.given([c, [b, c], a]), [x["artifact"][7:] for x in (a, b, c)])

    def test_a_tar_that_is_no_weights_artifact_is_text_to_be_judged_as_text(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            info = tarfile.TarInfo("notes.txt")
            info.size = 2
            t.addfile(info, io.BytesIO(b"hi"))
        other = self.put(buf.getvalue())
        self.assertFalse(pretrain.is_weights(self.call.path(other["artifact"])))
        self.assertFalse(pretrain.is_weights(self.call.path(self.put(b"plain text")["artifact"])))


class Cases(unittest.TestCase):
    """FS-44: the cases `answer` cannot answer, named by their line and their number."""

    def line(self, case=1, **item):
        return json.dumps({"case": case, "item": {"messages": [{"role": "user", "content": "q"}], **item}}).encode()

    def test_every_line_is_a_case_in_order(self):
        got, why = answer.read_cases(b"\n".join([self.line(4, seed=5, more=1), self.line(7), self.line(2)]) + b"\n")
        self.assertIsNone(why)
        self.assertEqual([(c["line"], c["case"]) for c in got], [(1, 4), (2, 7), (3, 2)])
        self.assertEqual(got[0]["messages"], [{"role": "user", "content": "q"}])

    def test_the_last_message_may_be_any_roles(self):
        for role in ("system", "user", "assistant"):
            self.assertIsNone(answer.item_problem({"messages": [{"role": role, "content": "x"}]}))

    def test_the_first_line_that_is_no_case_is_named(self):
        def item(doc, case=5):
            return json.dumps({"case": case, "item": doc}).encode()

        good = self.line()
        for data, begins in (
                (b"", "the cases hold no case"), (good + b"\nno JSON\n", "line 2: "), (good + b"\n\n", "line 2: "),
                (b"\xff\n", "line 1: "), (b"[1]", "line 1: "), (b'{"item": {}}', "line 1: "),
                (b"[" * 200_000, "line 1: "),
                (self.line(0), "line 1: "), (self.line(True), "line 1: "), (self.line("1"), "line 1: "),
                (self.line(1.0), "line 1: "), (b'{"case": 3}', "line 1, case 3: "),
                (b'{"case": 3, "item": {}, "more": 1}', "line 1, case 3: "),
                (good + b"\n" + item({"text": "x"}), "line 2, case 5: its item holds no messages"),
                (item("x"), "line 1, case 5: "), (item({"messages": []}), "line 1, case 5: "),
                (item({"messages": [{"role": "tool", "content": "x"}]}), "line 1, case 5: "),
                (item({"messages": [{"role": "user", "content": ""}]}), "line 1, case 5: "),
                (item({"messages": [{"role": "user", "content": "x", "name": "y"}]}), "line 1, case 5: "),
                (self.line(1, seed="x"), "line 1, case 1: its seed"), (self.line(1, seed=True), "line 1, case 1: its seed"),
                (b"\n".join([self.line(3), self.line(4), self.line(3)]), "line 3, case 3: line 1 ")):
            got, why = answer.read_cases(data)
            self.assertIsNone(got, data[:80])
            self.assertTrue(why.startswith(begins), (data[:80], why))


class Answering(Folder):
    """FS-40, FS-45 and FS-46: the device, and the completer."""

    def test_a_started_server_answers_on_its_first_gpu_or_with_its_processors(self):
        got = answer.device_of(tool.Call(gpus=[{"index": 1, "kind": "arc"}, {"kind": "b"}], cpus=8))
        self.assertEqual(got, {"device": backend.DEVICE, "gpuKind": "arc", "threads": None})
        for cpus, threads in ((None, 4), (2, 2), (1.5, 1), (0.5, 1), (16, 16), ("8", 4), (True, 4), (float("inf"), 4)):
            self.assertEqual(answer.device_of(tool.Call(cpus=cpus)),
                             {"device": "cpu", "gpuKind": None, "threads": threads}, cpus)

    def test_at_an_endpoint_it_answers_on_the_servers_device(self):
        self.assertEqual(answer.device_of(tool.Call(device="xpu:1", cpus=2)),
                         {"device": "xpu:1", "gpuKind": None, "threads": None})
        self.assertEqual(answer.device_of(tool.Call(device="cpu"))["threads"], answer.processors())

    def test_an_image_with_no_build_for_a_gpu_says_it_answers_on_the_cpu_alone(self):
        program, answer.SYCL_PROGRAM = answer.SYCL_PROGRAM, "no-such-program"
        try:
            with self.assertRaises(tool.Failed) as e:
                quiet(answer.program_for, {"device": "cuda:0", "gpuKind": "gtx", "threads": None})
        finally:
            answer.SYCL_PROGRAM = program
        self.assertEqual(e.exception.cls, "capability")
        self.assertIn("gtx", e.exception.reason)
        self.assertIn("this image answers on the CPU alone", e.exception.reason)

    def completer(self, code, device="cpu", kind=None, watching=None):
        """A completer whose program is the Python `code`."""
        program = self.root / "program"
        program.write_text(f"#!{sys.executable}\nimport sys\n{code}", encoding="utf-8")
        program.chmod(0o755)
        got = answer.Completer(str(program), "m", {"device": device, "gpuKind": kind, "threads": 1},
                               watching or tool.Watch())
        self.addCleanup(got.close)
        return got

    READY = "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
    ANSWER = ("n = int(sys.stdin.buffer.readline().split()[0])\n"
              "got = sys.stdin.buffer.read(n)\n"
              "sys.stdout.buffer.write(b'%d\\n' % len(got) + got); sys.stdout.buffer.flush()\n")

    def fails(self, f, *args):
        with self.assertRaises(tool.Failed) as e:
            quiet(f, *args)
        return e.exception.cls, e.exception.reason

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_each_prompt_is_sent_and_its_completion_read_back(self):
        c = self.completer(self.READY + self.ANSWER * 2)
        c.load()
        self.assertEqual([c.complete("one\ntwo"), c.complete("\u00e9")], ["one\ntwo", "\u00e9"])
        cls, why = self.fails(c.complete, "three")
        self.assertEqual(cls, "transient")
        self.assertIn("2 answers", why)

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_an_answer_cut_short_is_no_answer(self):
        c = self.completer(self.READY + "sys.stdin.buffer.readline()\nsys.stdout.write('9\\nshort')\n")
        c.load()
        self.assertEqual(self.fails(c.complete, "x")[0], "transient")

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_gpu_it_cannot_use_before_its_first_answer_is_named_with_why(self):
        c = self.completer(f"sys.exit({answer.NO_DEVICE!r})\n", "xpu:0", "test")
        self.assertEqual(self.fails(c.load), ("capability", "no SYCL device was found for the GPU given (test)"))
        c = self.completer("sys.exit('out of memory')\n", "xpu:0")
        cls, why = self.fails(c.load)
        self.assertEqual(cls, "capability")
        self.assertIn("xpu:0", why)
        self.assertIn("out of memory", why)
        c = self.completer(self.READY + "sys.stdin.buffer.readline()\nsys.stderr.write('no context\\n')\n"
                           f"sys.exit({answer.NO_CONTEXT})\n", "xpu:0", "arc")
        c.load()
        cls, why = self.fails(c.complete, "x")
        self.assertEqual(cls, "capability")
        for text in ("arc", "no context", f"status {answer.NO_CONTEXT}"):
            self.assertIn(text, why)
        c = self.completer(self.READY + "sys.stdin.buffer.readline()\nsys.exit(3)\n", "xpu:0", "arc")
        c.load()
        self.assertEqual(self.fails(c.complete, "x")[0], "transient")

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_completer_on_its_way_out_is_judged_by_its_own_end(self):
        # It closes what it writes first, as the end of a process does, and only then ends.
        late = ("sys.stdin.buffer.readline()\nimport os, signal, time\n"
                "os.close(1)\ntime.sleep(0.5)\n")
        for end, cls, says in ((f"os._exit({answer.NO_CONTEXT})\n", "capability", "no context could be made"),
                               ("os.kill(os.getpid(), signal.SIGKILL)\n", "transient", "status -9, after 0 answers")):
            c = self.completer(self.READY + late + end)
            c.load()
            got, why = self.fails(c.complete, "x")
            self.assertEqual(got, cls)
            self.assertIn(says, why)

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_completer_that_academia_had_to_stop_is_never_the_kernels_kill(self):
        stays = "import os, time\nos.close(1)\ntime.sleep(600)\n"
        # Others of the container are killed for want of memory meanwhile.
        kills = iter(range(100))
        with mock.patch.object(answer, "ENDS", 0.5), mock.patch.object(cgroup, "oom_kills", lambda: next(kills)), \
                mock.patch.object(cgroup, "limit", lambda: 1 << 30):
            cls, why = self.fails(self.completer(stays).load)
            self.assertEqual(cls, "capability")
            self.assertIn("could not be loaded", why)
            self.assertIn("was stopped", why)
            c = self.completer(self.READY + stays)
            c.load()
            cls, why = self.fails(c.complete, "x")
            self.assertEqual(cls, "transient")
            self.assertIn("was stopped, after 0 answers", why)
            # And one that SIGKILL ended by itself is.
            killed = self.completer("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
            cls, why = self.fails(killed.load)
            self.assertEqual(cls, "budget")
            self.assertTrue(why.startswith("memory: the completer was killed") and "1024 MiB" in why, why)

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_completer_ended_by_a_cancel_is_cancelled(self):
        task = serve.Task("answer")
        c = self.completer(self.READY + "sys.stdin.read()\n", watching=task)
        c.load()
        quiet(task.cancel)
        with self.assertRaises(tool.Cancelled):
            c.complete("x")
        self.assertIsNotNone(c.proc.poll())


    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_cancel_ends_the_wait_for_a_completers_own_end(self):
        task = serve.Task("answer")
        c = self.completer(self.READY + "import os, time\nos.close(1)\ntime.sleep(600)\n", watching=task)
        c.load()
        timer = threading.Timer(0.5, quiet, (task.cancel,))
        timer.start()
        self.addCleanup(timer.join)
        began = time.monotonic()
        with self.assertRaises(tool.Cancelled):
            c.complete("x")
        self.assertLess(time.monotonic() - began, answer.ENDS / 2)


class Served(unittest.TestCase):
    """FS-11 and FS-12: the files of specs/drome, byte for byte."""

    def test_the_template_and_each_file_of_the_skill_are_resources(self):
        folder = ROOT / "specs" / "drome"
        got = served.resources(folder)
        self.assertEqual(list(got), [served.TEMPLATE] + [
            "skill://" + p.relative_to(folder / "skills").as_posix()
            for p in sorted((folder / "skills").rglob("*")) if p.is_file()])
        self.assertEqual(got[served.TEMPLATE]["mimeType"], "application/yaml")
        self.assertEqual(got[served.TEMPLATE]["text"].encode(), (folder / "tool.yaml").read_bytes())
        skill = got["skill://drome-train-model/SKILL.md"]
        self.assertEqual(skill["mimeType"], "text/markdown")
        self.assertEqual(skill["text"].encode(), (folder / "skills" / "drome-train-model" / "SKILL.md").read_bytes())

    def test_the_template_lists_the_tools_served(self):
        text = served.resources(ROOT / "specs" / "drome")[served.TEMPLATE]["text"]
        for name in (*serve.TOOLS, *serve.RUN_TOOLS):
            self.assertIn(f"    {name}: ", text)


class Results(Folder):
    """FS-16, FS-22, FS-17: a call's result, as MCP carries it."""

    def setUp(self):
        super().setUp()
        self.academia = serve.Academia(http=True, state=str(self.root / "s"), device="cpu")

    def put(self, data):
        got = named(data)
        (self.academia.artifacts() / got["artifact"][7:]).write_bytes(data)
        return got

    def test_a_file_is_judged_in_one_of_t17s_shapes(self):
        result, kept = self.academia.outcome("validate", {"kind": "chat", "file": self.put(example())})
        self.assertEqual((result["isError"], kept), (False, False))
        self.assertEqual(sorted(result["structuredContent"]), ["result", "why"])
        self.assertEqual(result["structuredContent"]["result"], "pass")
        bad = b"\n".join([example(), example("user"), b"no"]) + b"\n"
        result, _ = self.academia.outcome("validate", {"kind": "chat", "file": self.put(bad)})
        self.assertEqual(result["structuredContent"]["result"], "fail")
        self.assertEqual([w.split(":")[0] for w in result["structuredContent"]["why"].splitlines()], ["line 2", "line 3"])
        self.assertIn("line 3", result["content"][0]["text"])
        result, _ = self.academia.outcome("validate", {"kind": "corpus", "file": self.put(b"")})
        self.assertTrue(result["structuredContent"]["why"].startswith("not a text item: empty"))

    def test_a_failure_carries_its_class_and_its_reason_as_its_text(self):
        result, _ = quiet(self.academia.outcome, "validate", {"kind": "chat", "file": named(b"not sent")})
        self.assertIs(result["isError"], True)
        self.assertEqual(result["_meta"], {serve.CLASS: "underspecified"})
        self.assertIn(named(b"not sent")["artifact"], result["content"][0]["text"])

    def test_a_complaint_is_carried_with_the_artifacts_digest(self):
        program, answer.CPU_PROGRAM = answer.CPU_PROGRAM, sys.executable
        try:
            weights, cases = self.put(b"no tar"), self.put(b'{"case": 1, "item": {"messages": '
                                                            b'[{"role": "user", "content": "q"}]}}\n')
            for arguments, complained, holds in (
                    ({"weights": weights, "cases": cases}, weights, "not a weights artifact"),
                    ({"weights": weights, "cases": self.put(b"")}, named(b""), "the cases hold no case")):
                result, _ = quiet(self.academia.outcome, "answer", arguments)
                self.assertIs(result["isError"], True)
                self.assertEqual(result["_meta"][serve.COMPLAINT]["artifact"], complained["artifact"])
                self.assertEqual(result["_meta"][serve.COMPLAINT]["reason"], result["content"][0]["text"])
                self.assertIn(holds, result["content"][0]["text"])
                self.assertNotIn(serve.CLASS, result["_meta"])
        finally:
            answer.CPU_PROGRAM = program

    def test_a_training_refused_before_any_step_is_an_error_result(self):
        result, kept = quiet(self.academia.outcome, "train", {"model": self.put(b"m"), "examples": [self.put(b"e")],
                                                              "device": "xpu:0"})
        self.assertEqual((result["isError"], result["_meta"], kept), (True, {serve.CLASS: "capability"}, False))
        for held in ("xpu:0", "cpu"):
            self.assertIn(held, result["content"][0]["text"])


class Paths(Folder):
    """FS-8 and FS-9: a file of the server's folder in an artifact's place."""

    def setUp(self):
        super().setUp()
        self.files = self.root / "files"
        self.files.mkdir()
        (self.files / "a").write_bytes(b"a")
        (self.root / "x").write_bytes(b"outside")
        self.academia = serve.Academia(http=True, state=str(self.root / "s"), device="cpu", files=str(self.files))

    def test_a_path_stands_for_its_files_artifact_in_a_list_and_alone(self):
        path, a = {"path": "a"}, named(b"a")
        self.assertEqual(self.academia.with_files("train", {"model": path, "examples": [path, [path], a], "steps": 2}),
                         {"model": a, "examples": [a, [a], a], "steps": 2})
        self.assertEqual((self.academia.artifacts() / a["artifact"][7:]).read_bytes(), b"a")

    def test_a_path_outside_the_folder_or_with_none_is_refused_naming_it(self):
        none = serve.Academia(http=True, state=str(self.root / "n"), device="cpu")
        for academia, path, holds in ((self.academia, "../x", "../x"), (self.academia, str(self.root / "x"), "absolute"),
                                      (self.academia, "b", "b"), (none, "a", "--files")):
            with self.assertRaises(tool.Failed) as e:
                quiet(academia.check_files, "validate", {"file": {"path": path}})
            self.assertEqual(e.exception.cls, "underspecified")
            self.assertIn(holds, e.exception.reason)

    def test_a_call_whose_paths_are_checked_copies_none(self):
        self.academia.check_files("train", {"model": named(b"m"), "examples": [{"path": "a"}, [{"path": "a"}]]})
        self.assertEqual(list(self.academia.artifacts().iterdir()), [])
        for examples in ([{"path": "a"}, {"path": "b"}], [[{"path": "a"}, {"path": "b"}]]):
            with self.assertRaises(tool.Failed) as e:
                quiet(self.academia.check_files, "train", {"model": named(b"m"), "examples": examples})
            self.assertIn("the path b ", e.exception.reason)


class Commands(unittest.TestCase):
    """FS-9, FS-60 and FS-62: the commands, and what `serve` refuses at its start."""

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as e:
            cli.main(list(argv))
        return e.exception.code, out.getvalue(), err.getvalue()

    def test_what_left_is_no_command(self):
        for argv in (["check", "--cases"], ["append"], ["corpus"], ["train"], ["pretrain"]):
            status, _, err = self.run_cli(*argv)
            self.assertEqual(status, 2)
            self.assertIn("usage:", err)
            self.assertRegex(err, f"invalid choice: '?{argv[0]}")
        status, out, _ = self.run_cli("--help")
        self.assertEqual(status, 0)
        self.assertIn("{serve,pack,validate,probe}", out)

    def test_serve_refuses_at_its_start_what_it_cannot_take(self):
        for argv, named_ in ((["--files", str(ROOT)], "--http"), (["--device", "cpu"], "--device"),
                             (["--http", "127.0.0.1:0", "--device", "gpu"], "--device"),
                             (["--http", "127.0.0.1:0", "--device", "nowhere:0"], "--device"),
                             (["--http", "localhost"], "--http"), (["--http", "127.0.0.1:99999"], "--http")):
            status, _, err = self.run_cli("serve", *argv)
            self.assertEqual(status, 2, argv)
            self.assertIn(named_, err.splitlines()[-1])

    def test_the_port_0_is_one_the_system_chose(self):
        with serve.listening("127.0.0.1", 0) as sock:
            self.assertGreater(sock.getsockname()[1], 0)

    def test_an_address_is_a_host_and_a_port(self):
        self.assertEqual(serve.address("127.0.0.1:8080"), ("127.0.0.1", 8080))
        self.assertEqual(serve.address(":8080"), ("0.0.0.0", 8080))
        self.assertEqual(serve.address("[::1]:8080"), ("::1", 8080))
        with self.assertRaises(ValueError):
            serve.address("localhost")


if __name__ == "__main__":
    unittest.main()
