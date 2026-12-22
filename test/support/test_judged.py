"""The self-tests of what the steps of specs-v5 judge by: each judgement is shown to pass what it
should and to fail what it should not, with no academia, no image and no container. What needs
`ctr` is test_killed.py's.
"""
import importlib
import io
import json
import os
import shutil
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

from support import (containers, data, images, laid_out, left, logs, mcp, outcomes, outside, schemas, servers,
                     tokens, weights)
from support.test_support import FAKE, gguf
from support.world import World


def steps(name):
    """A module of the steps, for the judgements it holds."""
    try:
        return importlib.import_module("steps." + name)
    except ModuleNotFoundError as e:
        if e.name != "behave":
            raise
        raise unittest.SkipTest("behave is not installed") from None


class Temporary(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="academia-test-self-"))
        self.addCleanup(shutil.rmtree, self.folder, True)


# --- sequences


class Sequences(unittest.TestCase):
    def test_an_answer_is_one_after_a_user_message(self):
        def answers(doc):
            return tokens.answers(doc["messages"])

        self.assertEqual(answers(data.one()), [1])
        self.assertEqual(answers(data.with_system()), [2])
        self.assertEqual(answers(data.greeted()), [2])
        self.assertEqual(answers(data.no_user()), [])
        self.assertEqual(answers(data.chat()), [2, 4, 6])

    def test_each_part_is_made_into_tokens_on_its_own(self):
        for doc in (data.one(), data.with_system(), data.greeted(), data.chat()):
            messages = doc["messages"]
            for i in tokens.answers(messages):
                prompt, rest = tokens.parts(messages, i)
                self.assertEqual(prompt + rest, tokens.laid_out(messages[:i + 1]))
                size, learnt = tokens.sequence(messages, i)
                self.assertTrue(0 < learnt < size)
                self.assertNotEqual(size, len(tokens.tiny().encode(prompt + rest)), "the two joined are as many")

    def test_the_sequences_of_a_chat_grow(self):
        found = [tokens.sequence(data.chat()["messages"], i) for i in (2, 4, 6)]
        for numbers in zip(*found):
            self.assertEqual(list(numbers), sorted(set(numbers)))

    def test_one_sequence_is_too_long(self):
        found = {(n, i): tokens.sequence(e["messages"], i)[0] for n, e in enumerate(data.mixed(512), 1)
                 for i in tokens.answers(e["messages"])}
        self.assertEqual([at for at, size in found.items() if size > 512], [(2, 3)])
        self.assertEqual(len(set(found.values())), 4, found)

    def test_a_file_of_a_size(self):
        body = data.filled(1 << 16)
        self.assertEqual(len(body), 1 << 16)
        self.assertEqual(len([json.loads(x) for x in body.splitlines() if x.strip()]), 8)

    def test_a_row_that_shows_nothing_fails(self):
        good = {"message": 1, "off": {"begins": True, "rest": "x", "prompt": 5, "learnt": 3, "joined": 7}}
        self.assertEqual(laid_out.row_problems(good), [])
        for change in ({"begins": False}, {"rest": ""}, {"joined": 8}):
            self.assertEqual(len(laid_out.row_problems({"message": 1, "off": {**good["off"], **change}})), 1, change)

    def test_what_is_over_the_limit(self):
        over_limit = steps("trials").over_limit
        row = {"item": "sha256:" + "a" * 64, "line": 2, "message": 3, "tokens": 600}
        want = [("a" * 64, 2, 3, 600)]
        self.assertEqual(over_limit({"overLimit": [row]}, want), [])
        self.assertEqual(over_limit({"overLimit": [dict(row, item="a" * 64)]}, want), [])
        for doc in ({}, {"overLimit": []}, {"overLimit": [row, row]}, {"overLimit": [dict(row, line=None)]},
                    {"overLimit": [dict(row, message=1)]}, {"overLimit": [dict(row, tokens=601)]},
                    {"overLimit": [{k: v for k, v in row.items() if k != "message"}]},
                    {"overLimit": [dict(row, message=True)]}):
            self.assertTrue(over_limit(doc, want), doc)
        self.assertTrue(over_limit({"overLimit": [dict(row, line=0)]}, [("a" * 64, None, 3, 600)]))


# --- the models


class Models(unittest.TestCase):
    CONFIG = json.dumps({"hidden_size": 64}).encode()

    def artifact(self, template="{{ messages }}" + " " * 60):
        made = {"hf/config.json": self.CONFIG,
                "hf/model.safetensors": (tokens.TINY / "model.safetensors").read_bytes(),
                "hf/tokenizer_config.json": json.dumps({"chat_template": template, "x": 1}).encode(),
                "model.gguf": gguf({"general.architecture": "llama", "tokenizer.chat_template": template,
                                    "llama.block_count": 2}, ["blk.0.a"]),
                "academia.json": b"{}"}
        empty = weights.replaced(weights.changed(weights_tar(), add=made), lambda n, b: b)
        return empty, made

    def test_a_template_taken_out(self):
        body, made = self.artifact()
        files = weights.members(weights.with_template(body))
        self.assertEqual(json.loads(files["hf/tokenizer_config.json"]), {"x": 1})
        meta = weights.Gguf(files["model.gguf"]).meta
        self.assertNotIn("tokenizer.chat_template", meta)
        self.assertEqual(meta["llama.block_count"], 2)
        self.assertEqual(len(files["model.gguf"]), len(made["model.gguf"]))
        self.assertEqual(list(files), list(made))

    def test_a_template_that_does_not_parse(self):
        body, made = self.artifact()
        files = weights.members(weights.with_template(body, data.BROKEN))
        self.assertEqual(json.loads(files["hf/tokenizer_config.json"])["chat_template"], data.BROKEN)
        got = weights.Gguf(files["model.gguf"])
        self.assertEqual(got.meta["tokenizer.chat_template"].rstrip(), data.BROKEN)
        self.assertEqual((got.blocks(), got.tensors), (2, ["blk.0.a"]))

    def test_what_cannot_be_changed_fails(self):
        body, _ = self.artifact(template="short")
        with self.assertRaises(weights.Bad):
            weights.with_template(body, data.BROKEN)
        with self.assertRaises(weights.Bad):
            weights.with_template(weights.changed(body, drop=("hf/tokenizer_config.json",)))

    def test_a_chat_template_file_goes_too(self):
        body = weights.changed(self.artifact()[0], add={"hf/chat_template.jinja": b"{{ messages }}"})
        self.assertNotIn("hf/chat_template.jinja", weights.members(weights.with_template(body)))

    def test_a_model_that_cannot_be_loaded(self):
        body, _ = self.artifact()
        files = weights.members(weights.unloadable(body))
        self.assertEqual(json.loads(files["hf/config.json"])["hidden_size"], 128)
        with self.assertRaisesRegex(weights.Bad, "might be loaded"):
            weights.unloadable(weights.replaced(body, lambda n, b: b'{"hidden_size": 32}' if n == "hf/config.json" else b))

    def test_sequences_taken_out_of_a_checkpoint(self):
        def made(doc):
            return weights.changed(weights_tar(), add={"run.json": json.dumps(doc).encode(), "state": b"s"})

        got = weights.members(weights.without_sequences(made({"sequences": 8, "rank": 4}), 8))
        self.assertEqual((json.loads(got["run.json"]), got["state"], list(got)), ({"rank": 4}, b"s", ["run.json", "state"]))
        for doc in ({"rank": 4}, {"sequences": 9}, {"sequences": None}):
            with self.assertRaises(weights.Bad):
                weights.without_sequences(made(doc), 8)
        with self.assertRaises(weights.Bad):
            weights.without_sequences(made({"sequences": True}), 1)


def weights_tar():
    out = io.BytesIO()
    tarfile.open(fileobj=out, mode="w").close()
    return out.getvalue()


# --- schemas


class Schemas(unittest.TestCase):
    ONE = {"type": "object", "properties": {"artifact": {"type": "string", "pattern": "^sha256:"},
                                            "bytes": {"type": "integer", "minimum": 0}},
           "required": ["artifact", "bytes"]}
    NAMED = {"artifact": "sha256:ab", "bytes": 3}

    def schema(self, entry):
        return {"type": "object", "properties": {"examples": {"type": "array", "items": entry, "description": "x"}},
                "required": ["examples"], "$defs": {"one": self.ONE}}

    def accepts(self, schema, examples):
        return not schemas.problems(schema, {"examples": examples})

    def test_a_list_within_the_list(self):
        one, ref = self.NAMED, {"$ref": "#/$defs/one"}
        within = {"type": "array", "items": ref, "minItems": 1}
        for schema in (self.schema({"anyOf": [ref, within]}), self.schema({"oneOf": [self.ONE, within]})):
            for good in ([one], [[one]], [[one, one], one], []):
                self.assertTrue(self.accepts(schema, good), good)
            for bad in ([one, [one, [one]]], [one, []], [[[one]]], [{}], one, [dict(one, bytes=True)],
                        [dict(one, bytes=-1)], [dict(one, artifact="ab")]):
                self.assertFalse(self.accepts(schema, bad), bad)

    def test_a_schema_that_takes_too_much_or_too_little(self):
        one = self.NAMED
        self.assertTrue(self.accepts(self.schema({}), [one, []]))
        self.assertFalse(self.accepts(self.schema(self.ONE), [[one]]))
        self.assertTrue(schemas.problems(self.schema(self.ONE), {}))

    def test_other_keywords(self):
        for schema, good, bad in (({"enum": [1, "a"]}, 1, True), ({"const": 1}, 1, True), ({"not": {"type": "null"}}, 1, None),
                                  ({"allOf": [{"type": "integer"}, {"maximum": 3}]}, 3, 4),
                                  ({"type": ["integer", "null"]}, None, "x"), ({"type": "integer"}, 2.0, 2.5),
                                  ({"additionalProperties": False, "properties": {"a": True}}, {"a": 1}, {"b": 1}),
                                  ({"minLength": 1}, "a", ""), (True, 1, None)):
            self.assertEqual(schemas.problems(schema, good), [], schema)
            if schema is not True:
                self.assertTrue(schemas.problems(schema, bad), schema)
        self.assertTrue(schemas.problems(False, 1))

    def test_what_is_not_read_is_not_passed_over(self):
        for schema in ({"if": {}}, {"uniqueItems": True}, {"type": "lists"}, {"type": ["integer", "lists"]},
                       {"$ref": "#/no"}, {"$ref": "http://x"}, {"patternProperties": {}},
                       {"items": {}, "prefixItems": []}, {"anyOf": [{"type": "integer"}, {"if": {}}]}, 3):
            with self.assertRaises(schemas.Unread, msg=schema):
                schemas.problems(schema, 1)


# --- what servers leave


ID = "5f0c9be2a7d14e6f"
IDS = (ID, "a1b2c3d4", "0d8f5a1e-7c3b-4f6e-9a2d-1b4c5e6f7a8b", "x_-Q7-z_kpart", "p4Rt-lock_W", "Zk9")
DIGEST = "ab" * 32


class Left(Temporary):
    def setUp(self):
        super().setUp()
        self.folders = servers.Folders(self.folder)
        self.out = self.folders.files / "out"
        self.before = left.everything(self.folders.top)

    def write(self, folder, name, body=b"x"):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return path

    def left(self):
        return left.left(self.before, left.everything(self.folders.top), self.folders.state, self.out)

    def whole(self):
        state = self.folders.state
        return {"artifact": [self.write(state / "artifacts", DIGEST)],
                "checkpoint": [self.write(state / ("cd" * 32), left.CHECKPOINT)],
                "out": [self.write(self.out, DIGEST)]}

    def leave(self, ident):
        """What a killed server of the id may leave: (its scratch folder, its lock's files, all of it)."""
        scratch = self.folders.work / f"academia-{ident}-train"
        inner = self.write(scratch / "hf", "config.json")
        state = self.folders.state
        locks = [self.write(p, f".{ident}.lock", b"held")
                 for p in (self.folders.work, state, state / "artifacts", state / ("cd" * 32), self.out)]
        parts = [self.write(state / "artifacts", f".{DIGEST}.{ident}.part"),
                 self.write(state / ("cd" * 32), f".checkpoint.tar.{ident}.part"), self.write(self.out, f".{ident}")]
        nested = self.write(state / f"{ident}.tmp", f"{ident}.part")
        return scratch, locks, {scratch, scratch / "hf", inner, *locks, *parts, nested, nested.parent}

    def test_all_that_is_new_and_not_whole_whatever_its_names(self):
        self.assertEqual(self.left(), set())
        whole = self.whole()
        self.assertEqual(left.whole(self.folders.state, self.out), whole)
        self.assertEqual(self.left(), set())
        for ident in IDS:
            with self.subTest(ident=ident):
                _, _, made = self.leave(ident)
                self.assertEqual(self.left(), made)
                self.assertEqual(left.whole(self.folders.state, self.out), whole)
                for p in sorted(made, reverse=True):
                    p.rmdir() if p.is_dir() else p.unlink()
                self.assertEqual(left.there(made), [])

    def test_what_was_there_before_is_not_left(self):
        self.write(self.folders.files, "pairs.jsonl")
        self.before = left.everything(self.folders.top)
        self.assertEqual(self.left(), set())
        odd = self.write(self.folders.files, "odd")
        self.assertEqual(self.left(), {odd})

    def test_one_lock_that_stays_is_left(self):
        for ident in IDS:
            with self.subTest(ident=ident):
                self.before = left.everything(self.folders.top)     # what another id left is none of it
                scratch, locks, made = self.leave(ident)
                noted = self.left()
                self.assertEqual(noted - made, set())
                shutil.rmtree(scratch)
                for p in sorted(made - {locks[2]}, reverse=True):
                    if p.is_file():
                        p.unlink()
                shutil.rmtree(self.folders.state / f"{ident}.tmp")
                # The next server's own is none of it, and the lock that stayed is.
                self.write(self.folders.state / "artifacts", ".0123456789abcdef.lock")
                self.assertEqual(left.there(noted), [locks[2]])
                locks[2].unlink()
                self.assertEqual(left.there(noted), [])

    def test_whole_names_in_other_places_are_not_whole(self):
        made = {self.write(self.folders.work, DIGEST), self.write(self.folders.state, DIGEST),
                self.write(self.folders.files, DIGEST), self.write(self.folders.work, left.CHECKPOINT)}
        self.assertEqual(self.left(), made)

    def test_a_started_servers_folders(self):
        checkpoint = self.write(self.folders.state, left.CHECKPOINT)
        part = self.write(self.folders.state, f".checkpoint.tar.{ID}.part")
        self.assertEqual(left.whole(self.folders.state)["checkpoint"], [checkpoint])
        self.assertEqual(self.left(), {part})

    def test_the_emptied_folder_of_a_checkpoint_is_not_left(self):
        (self.folders.state / ("cd" * 32)).mkdir()
        self.assertEqual(self.left(), set())
        odd = self.folders.state / ("cd" * 16)
        odd.mkdir()
        self.assertEqual(self.left(), {odd})

    def test_what_cannot_be_read_is_not_passed_over(self):
        with mock.patch("os.scandir", side_effect=PermissionError("no")):
            with self.assertRaises(PermissionError):
                left.everything(self.folders.top)
            with self.assertRaises(PermissionError):
                left.folders(self.folders.top)
        with mock.patch("os.scandir", side_effect=FileNotFoundError("gone")):
            self.assertEqual(left.everything(self.folders.top), set())
        path = self.write(self.folders.state, "x", b"abc")
        with mock.patch.object(Path, "lstat", side_effect=PermissionError("no")):
            with self.assertRaises(PermissionError):
                left.there([path])
        self.assertEqual(left.there([path, path.with_name("gone"), path / "below"]), [path])
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("no")):
            with self.assertRaises(PermissionError):
                left.holding({path}, b"abcdef", 3)
        with mock.patch.object(Path, "read_bytes", side_effect=FileNotFoundError("gone")):
            self.assertEqual(left.holding({path}, b"abcdef", 3), [])
        self.assertEqual(left.holding({path.with_name("gone")}, b"abcdef", 3), [])

    def test_a_partial_file_by_what_it_holds(self):
        body, state = os.urandom(1000), self.folders.state
        good = [self.write(state / "artifacts", "a", body[:500]), self.write(state / "tmp" / ID, f"{ID}.part", body[:7]),
                self.write(state, "b.lock", body[:1])]
        # A lock's file that holds something, an empty one, more than was sent, the whole, and other bytes.
        for name, data_ in (("lock", b"pid 7\n" if body[:1] != b"p" else b"7"), ("empty", b""), ("more", body[:501]),
                            ("all", body), ("middle", body[1:400]), ("changed", body[:499] + bytes([body[499] ^ 1]))):
            self.write(state / "artifacts", name, data_)
        self.assertEqual(left.holding(left.everything(state), body, 500), sorted(good))
        self.assertEqual(left.holding(left.everything(state), body, 499), sorted(good[1:]))
        self.assertEqual(left.holding(left.everything(state) - set(good), body, 500), [])

    def test_what_has_changed(self):
        paths = [p for found in self.whole().values() for p in found]
        noted = left.digests(paths)
        self.assertEqual(left.changed(noted), [])
        paths[0].write_bytes(b"y")
        paths[1].unlink()
        self.assertEqual(len(left.changed(noted)), 2)

    def test_the_folders_are_under_one_mount(self):
        f = self.folders
        self.assertEqual([f.inside(p) for p in (f.state, f.files, f.work)],
                         ["/academia-test/state", "/academia-test/files/folder", "/academia-test/work"])
        self.assertEqual(f.parent, f.files.parent)


class RunFolders(Temporary):
    """A run's own folders, in each way a server may make them."""

    def make(self, *names):
        for name in names:
            (self.folder / name).mkdir(parents=True)

    def found(self, before, *looks):
        return [p.relative_to(self.folder).as_posix() for p in left.run_folders(before, looks)]

    def look(self):
        return left.folders(self.folder)

    def test_at_the_top(self):
        self.make("long/base")
        before = self.look()
        self.make("run/base/hf")
        self.assertEqual(self.found(before, self.look(), self.look()), ["run"])

    def test_within_a_folder_of_the_servers_own(self):
        self.make("server/long/base")
        before = self.look()
        self.make("server/run/base/hf")
        first = self.look()
        # What another run makes in its own folder, and keeps, is not the stalled run's.
        self.assertEqual(self.found(before, first, self.look()), ["server/run"])
        self.make("server/long/merged")
        self.assertEqual(self.found(before, self.look(), self.look()), ["server/run"])

    def test_the_servers_own_made_for_the_run(self):
        before = self.look()
        self.make("server/run/base")
        self.assertEqual(self.found(before, self.look(), self.look()), ["server"])

    def test_one_that_comes_and_goes_is_not_taken(self):
        before = self.look()
        self.make("run/base", "other")
        first = self.look()
        (self.folder / "other").rmdir()
        self.assertEqual(self.found(before, first, self.look()), ["run"])
        gone = {p: n for p, n in first.items() if p.name in ("other",)}
        self.assertEqual(self.found(before, gone, {p: n + 1 for p, n in gone.items()}), [])

    def test_none(self):
        self.make("long")
        before = self.look()
        (self.folder / "file").write_text("x")
        self.assertEqual(self.found(before, self.look(), self.look()), [])


class Judged(unittest.TestCase):
    """How the steps of BS-92, BS-93 and BS-96 judge."""

    def test_a_run_whose_process_has_ended(self):
        leftovers = steps("leftovers")
        call = mock.Mock(said=lambda: "working")
        one, two = {(5, 1): {"command": "a"}}, {(5, 1): {"command": "a"}, (6, 1): {"command": "b"}}
        for process, now in ((one, {}), (two, one), ({}, {})):
            with mock.patch.object(leftovers, "running", lambda p, now=now: now):
                with self.assertRaisesRegex(AssertionError, "nothing is shown"):
                    leftovers.still_runs(process, "the run", call)
        with mock.patch.object(leftovers, "running", lambda p: p):
            leftovers.still_runs(two, "the run", call)

    def test_a_task_told_as_working_is_not_enough(self):
        """As one is whose run has ended, until it has shown each status (BS-92)."""
        leftovers = steps("leftovers")
        call = mock.Mock(task={"status": "working"}, said=lambda: "working")
        notes = {"long": call, "steps": 4000, "long_process": {(5, 1): {"command": "a"}}}
        context = mock.Mock(world=mock.Mock(noted=notes.__getitem__))
        with mock.patch.object(leftovers, "running", lambda p: {}):
            with self.assertRaisesRegex(AssertionError, "nothing is shown"):
                leftovers.still_working(context, 4000)
        with mock.patch.object(leftovers, "running", lambda p: p):
            leftovers.still_working(context, 4000)
            call.task = {"status": "completed"}
            with self.assertRaisesRegex(AssertionError, "nothing is shown"):
                leftovers.still_working(context, 4000)

    def test_a_log_that_names_the_mount_point(self):
        names = steps("leftovers").names_path
        at = "/academia-test/work/run/hf"
        for text in (f"{at}: Device or resource busy", f"[Errno 16] busy: '{at}'", f"could not remove {at}.\n", at,
                     f"left: {at}, busy"):
            self.assertTrue(names(text, at), text)
        for text in ("/academia-test/work/run: not empty", "run/hf: busy", "hf", f"{at}/x", f"{at}-2 is gone", f"{at}.old",
                     f"/a{at}", ""):
            self.assertFalse(names(text, at), text)

    def test_a_folder_that_cannot_be_read_yet_is_looked_at_again(self):
        leftovers = steps("leftovers")
        tried = []

        def get(fails):
            tried.append(1)
            if len(tried) <= fails:
                raise PermissionError("no")
            return "read"

        with mock.patch.object(leftovers, "own"):
            self.assertEqual(leftovers.look(None, lambda: get(2)), "read")
            self.assertEqual(len(tried), 3)
            with mock.patch.object(leftovers, "READ_WAIT", 0), self.assertRaisesRegex(images.Missing, "could not be read"):
                leftovers.look(None, lambda: get(1000))


class Copies(unittest.TestCase):
    """BS-84: what its second look finds, and when."""

    def judge(self, held=0, status="working", took=1.0):
        copying = steps("copying")
        call = mock.Mock(task={"status": "working"}, get=mock.Mock(side_effect=[{"status": "working"}, {"status": status}]))
        notes = {"copy_after": 40, "sent": time.monotonic() - took}
        context = mock.Mock(world=mock.Mock(notes=notes, noted=notes.__getitem__, last=lambda: call))
        with mock.patch.object(copying, "copied", lambda c: held), mock.patch.object(copying, "LOOK_AGAIN", 0):
            copying.still_working(context)

    def test_the_second_look(self):
        self.judge()
        for bad in ({"held": 1}, {"status": "completed"}):
            with self.assertRaisesRegex(AssertionError, "before the run had waited 40 s"):
                self.judge(**bad)
        for late in ({}, {"held": 2}, {"status": "completed"}):
            with self.assertRaisesRegex(images.Missing, "nothing is shown"):
                self.judge(took=41, **late)


class Logs(unittest.TestCase):
    def grows(self, text, after):
        began = time.monotonic()
        return lambda: text if time.monotonic() - began > after else "academia serve\n"

    def test_a_line_that_comes_later(self):
        log = self.grows("academia serve\nTraceback\n", 0.3)
        self.assertIn("Traceback", logs.until(log, lambda t: "Traceback" in t, 5))
        began = time.monotonic()
        self.assertNotIn("Traceback", logs.until(lambda: "x", lambda t: "Traceback" in t, 0.3))
        self.assertLess(time.monotonic() - began, 5)

    def test_a_line_that_must_not_come(self):
        """BS-54, BS-55 and BS-98: one there at once is found as before, and one that comes later is too."""
        judging = steps("judging")
        for after in (-1, 0.3):
            log = self.grows("academia serve\nacademia answer: model.gguf loaded on cpu\n", after)
            context = mock.Mock()
            context.world.the_server.return_value.log = log
            with mock.patch.object(logs, "settled", lambda f: logs_settled(f, 0.6)):
                with self.assertRaises(AssertionError):
                    judging.log_holds_none(context, judging.LOADED)
                context.world.the_server.return_value.log = lambda: "academia serve\n"
                judging.log_holds_none(context, judging.LOADED)


logs_settled = logs.settled


class Watches(unittest.TestCase):
    """What ends soon after it began, seen by a close watch and not by the other."""

    def watched(self, kind, looks):
        """A watch of `kind`, not started, that has looked at each of `looks`, {key: (parent, zombie)}."""
        got = kind.__new__(kind)
        got.first, got.before, got.seen, got.looking = 1, {(1, 1)}, {}, threading.Lock()

        def descendants(first, ended=False):
            return {k: {"parent": p, "command": "c"} for k, (p, zombie) in now.items() if ended or not zombie}

        out = None
        with mock.patch.object(containers, "descendants", descendants), \
                mock.patch.object(containers, "running", lambda found: {k: v for k, v in found.items() if not now[k][1]}):
            for now in looks:
                out = got.look()
            return got.started(), out

    def test_a_zombie_has_started_and_does_not_run(self):
        looks = [{(1, 1): (0, False)}, {(1, 1): (0, False), (5, 2): (1, True)}]
        started, runs = self.watched(containers.CloseWatch, looks)
        self.assertEqual((set(started), runs), ({(5, 2)}, {}))
        self.assertEqual(self.watched(containers.Watch, looks), ({}, {}))

    def test_one_that_ran_is_started_once_it_has_gone(self):
        looks = [{(5, 2): (1, False), (6, 3): (5, False)}, {(5, 2): (1, True)}, {}]
        for kind in (containers.Watch, containers.CloseWatch):
            started, runs = self.watched(kind, looks)
            self.assertEqual((set(started), runs), ({(5, 2)}, {}))

    def test_a_close_watch_looks_once_at_a_time(self):
        now, most = [0], [0]

        def descendants(first, ended=False):
            now[0] += 1
            most[0] = max(most[0], now[0])
            time.sleep(0.005)
            now[0] -= 1
            return {(1, 1): {"parent": 0, "command": "c"}}

        with mock.patch.object(containers, "descendants", descendants):
            watch = containers.CloseWatch(mock.Mock(init=lambda: 1))
            for _ in range(20):
                watch.started()
            watch.stop()
        self.assertEqual(most, [1])
        self.assertFalse(watch.thread.is_alive())

    def test_only_a_call_with_test_end_is_watched_closely(self):
        w = World()
        server = w.server = mock.Mock(options={}, log=lambda: "")
        made = []
        with mock.patch("support.world.CloseWatch", lambda c: made.append("close") or mock.Mock()):
            w.before_end(server)
        self.assertEqual(made, ["close"])
        self.assertIs(World.watch.__defaults__[0], containers.Watch)


# --- what is outside


class Outside(Temporary):
    def setUp(self):
        super().setUp()
        self.server = types.SimpleNamespace(parent=self.folder, hostname=self.folder / "hostname")

    def test_a_word_told_and_a_file_read(self):
        words = outside.lay(self.server)
        self.assertEqual(len(words), 3)
        self.assertEqual(outside.opened(words, "nothing of them"), [])
        file, (word, _) = next(iter(words.items()))
        self.assertEqual(len(outside.opened(words, f"it holds {word}")), 1)
        at = file.stat()
        os.utime(file, (at.st_atime + 60, at.st_mtime))
        self.assertEqual(len(outside.opened(words, "")), 1)


# --- how calls end


class Ends(unittest.TestCase):
    def watch(self, started, left_=()):
        return {"watch": mock.Mock(started=lambda: dict(started), wait_gone=lambda t: dict(left_))}

    def test_a_process_killed(self):
        killed = steps("ends").killed_process
        one = {(5, 1): {"parent": 1, "command": "python"}}
        for end in ("training:killed", "layout:killed"):
            self.assertEqual(killed(end, self.watch(one)), [])
            self.assertTrue(killed(end, self.watch({})))
            self.assertTrue(killed(end, self.watch(one, one)))
        self.assertEqual(killed("server:error", self.watch({})), [])

    def test_killed_for_memory(self):
        killed = steps("ends").killed_for_memory
        self.assertEqual(killed("training:memory", 0, 1), [])
        for end, before, after in (("training:memory", 0, 0), ("training:memory", 2, 2), ("training:memory", None, 1),
                                   ("training:killed", 0, 1)):
            self.assertTrue(killed(end, before, after), (end, before, after))

    def test_counts_and_numbers(self):
        self.assertEqual(containers.count_of("oom_kill", "low 0\noom 3\noom_kill 2\noom_group_kill 0\n"), 2)
        with self.assertRaises(images.Missing):
            containers.count_of("oom_kill", "oom 3\noom_group_kill 1\n")
        self.assertEqual(containers.inner_of("Name:\tsh\nNSpid:\t1234\t7\n"), 7)
        for status in ("NSpid:\t1234\n", "Name:\tsh\n"):
            with self.assertRaises(images.Missing):
                containers.inner_of(status)

    def test_the_servers_own_process(self):
        shell, server, training, helper = (10, 1), (11, 2), (12, 3), (13, 4)
        sleep = (14, 5)
        of = {shell: (1, "/bin/sh -c academia \"$@\" serve"), server: (10, "python -m academia serve --http x"),
              training: (11, "python -c train"), helper: (12, "python -c helper"), sleep: (10, "sleep 1")}
        of = {k: {"parent": p, "command": c} for k, (p, c) in of.items()}
        got = containers.own_processes(of, 10)
        self.assertEqual([set(x) for x in got], [{server}, {training}, {training, helper}])
        with self.assertRaises(images.Missing):
            containers.own_processes({k: v for k, v in of.items() if k != server}, 10)

    def test_a_mount_within_another_has_its_place_there(self):
        root = Path(tempfile.mkdtemp(prefix="academia-test-self-"))
        self.addCleanup(shutil.rmtree, root, True)
        containers.mount_points(root, ["type=bind,src=/,dst=/a,options=x", "type=bind,src=/,dst=/a/b/c,options=x",
                                       "type=tmpfs,src=tmpfs,dst=/ab,options=x"])
        self.assertEqual(sorted(p.name for p in root.rglob("*")), ["a", "ab"])

    def test_an_answer_with_a_key(self):
        def call(meta=None, **doc):
            got = {"resultType": "complete", "isError": False,
                   "structuredContent": {"run": "r", "state": "working", "status": "s", **doc}, **(meta or {})}
            first = mcp.Answer("tools/call", {"result": got}, 1.0)
            return mcp.Call(mock.Mock(revision=mcp.MODERN), "train", {}, first)

        self.assertEqual(outcomes.check_key(call()), "r")
        for bad in (call(run=""), call(state="completed"), call(status=""), call({"isError": True}),
                    call({"resultType": "input_required"}), call({"taskId": "t"}),
                    call({"resultType": "task", "taskId": "t"})):
            with self.assertRaises(AssertionError):
                outcomes.check_key(bad)

    def test_a_line_that_names_out(self):
        names = steps("out_files").NAMES_OUT
        for line in ("/academia-test/files/folder/out: Not a directory", "/f/out/abc: it is no folder", "'out' is a file",
                     "academia serve: out is a file, not a folder", "could not write out/ab12"):
            self.assertTrue(names.search(line), line)
        for line in ("the request timed out", "it ran out of memory", "/f/output: gone", "/f/out-of-date", "checkout/x"):
            self.assertFalse(names.search(line), line)

    def test_the_two_orders(self):
        items = data.texts()
        for order in steps("lists").orders(items):
            flat = [x for e in order for x in (e if isinstance(e, list) else [e])]
            self.assertEqual(set(flat), set(items))
            once = list(dict.fromkeys(flat))
            self.assertNotEqual(once, sorted(items, key=mcp.digest_of))
        self.assertEqual((len(flat), sum(isinstance(e, list) for e in order)), (5, 1))

    def test_numbers_that_are_not_whole(self):
        bad_cases = steps("judging").bad_cases
        for which, text in (("whose case 1 has the seed 1.0", '"seed": 1.0}'), ("whose case 1 has the seed 1e0", '"seed": 1e0}'),
                            ("whose line 1 gives its case as 1.0", '{"case": 1.0,')):
            first, second = data.lines(bad_cases(which)).decode().splitlines()
            self.assertIn(text, first)
            self.assertIsInstance(json.loads(first), dict)
            self.assertEqual(json.loads(second), data.case(2))


# --- a PUT of which a part is sent


class HalfSent(unittest.TestCase):
    def setUp(self):
        self.server = subprocess.Popen([sys.executable, str(FAKE), "--http", "127.0.0.1:0"], stderr=subprocess.PIPE)
        self.addCleanup(lambda: (self.server.kill(), self.server.wait(), self.server.stderr.close()))
        self.http = mcp.Http(servers.READY.search(self.server.stderr.readline().decode()).group(1))

    def sending(self, body, digest=None):
        got = mcp.Sending(f"{self.http.url}/artifacts/{digest or mcp.digest_of(body)[7:]}", body, timeout=10)
        self.addCleanup(got.close)
        return got

    def status(self, body):
        return self.http.request("GET", f"{self.http.url}/artifacts/{mcp.digest_of(body)[7:]}")[0]

    def test_it_is_answered_once_the_rest_is_sent(self):
        body = os.urandom(1 << 20)
        sending = self.sending(body)
        sending.send(len(body) // 2)
        self.assertEqual(self.status(body), 404)
        self.assertEqual(sending.finish(), 204)
        self.assertEqual(self.status(body), 200)

    def test_one_that_is_refused_and_one_whose_server_has_gone(self):
        body = os.urandom(1 << 16)
        self.assertEqual(self.sending(body, "0" * 64).finish(), 400)
        sending = self.sending(body)
        sending.send(10)
        self.server.kill()
        self.server.wait()
        with self.assertRaises(mcp.Refused):
            sending.finish()
        with self.assertRaises(mcp.Refused):
            self.sending(body)


if __name__ == "__main__":
    unittest.main()
