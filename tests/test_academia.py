"""academia's own tests: what needs no GPU, no PyTorch and no MCP, run with any Python 3.12
(`python3 -m unittest discover tests`). Training, packing and answering are the behaviour tests'
(test/features)."""
import contextlib
import errno
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

import academia  # noqa: E402
from apart import set_up as setUpModule, tear_down as tearDownModule  # noqa: E402,F401
from academia import examples, files, pack, temporary, tool, train  # noqa: E402
from academia.convert import byte_level  # noqa: E402


class Version(unittest.TestCase):
    def test_the_package_and_the_image_name_agree(self):
        text = (HERE.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertEqual(re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1), academia.__version__)


class Examples(unittest.TestCase):
    def item(self, doc):
        return json.dumps(doc).encode()

    def test_a_conversation_ending_with_the_assistant_is_one(self):
        m, why = examples.problem(self.item({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}))
        self.assertIsNone(why)
        self.assertEqual(len(m), 2)

    def test_what_is_not_one_says_why(self):
        cases = [
            (b"\xff\xfe", "UTF-8"),
            (b"{", "JSON"),
            (self.item([1]), "object"),
            (self.item({"messages": []}), "non-empty"),
            (self.item({"messages": [{"role": "robot", "content": "x"}]}), "robot"),
            (self.item({"messages": [{"role": "assistant", "content": ""}]}), "content"),
            (self.item({"messages": [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]}), "from user"),
            (self.item({"messages": [{"role": "system", "content": "x"}, {"role": "assistant", "content": "y"}]}),
             "no message from user"),
        ]
        for data, said in cases:
            _, why = examples.problem(data)
            self.assertIn(said, why or "", data)


class Template:
    """A tokenizer's chat template and encoding, as tiny-llama's lay a chat out: one token a character."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **_):
        text = "".join(f"<s>{m['role']}\n{m['content']}</s>\n" for m in messages)
        return text + ("<s>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


def text_of(ids):
    return "".join(map(chr, ids))


S, Q1, A1, Q2, A2 = ({"role": r, "content": c} for r, c in (
    ("system", "s"), ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")))


class Sequences(unittest.TestCase):
    """FS-67: each answer of an example is a sequence of its own, after its prompt."""

    def test_an_answer_is_an_assistant_message_after_a_user_one(self):
        self.assertEqual(examples.answers([S, Q1, A1, Q2, A2]), [2, 4])
        self.assertEqual(examples.answers([A1, S, A1, Q1, A1, A2]), [4, 5])
        self.assertEqual(examples.answers([S, A1]), [])

    def test_what_is_learnt_is_what_follows_the_answers_prompt(self):
        msgs = [S, Q1, A1, Q2, A2]
        for i, learnt in ((2, "a1</s>\n"), (4, "a2</s>\n")):
            prompt, rest = examples.sequence(Template(), msgs, i)
            self.assertEqual(text_of(prompt), Template().apply_chat_template(msgs[:i], False, True))
            self.assertEqual(text_of(rest), learnt)

    def test_the_prompt_and_the_rest_are_made_into_tokens_apart_with_none_added(self):
        asked = []

        class Asked(Template):
            def __call__(self, text, add_special_tokens):
                asked.append((text, add_special_tokens))
                return super().__call__(text, add_special_tokens)

        examples.sequence(Asked(), [Q1, A1], 1)
        self.assertEqual(sorted(asked), sorted([("<s>user\nq1</s>\n<s>assistant\n", False), ("a1</s>\n", False)]))

    def test_with_no_heading_of_its_own_the_heading_is_learnt(self):
        class NoHeading(Template):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
                return super().apply_chat_template(messages, tokenize, False, **kw)

        self.assertEqual(text_of(examples.sequence(NoHeading(), [Q1, A1], 1)[1]), "<s>assistant\na1</s>\n")

    def test_a_layout_that_is_not_its_prompt_and_more_is_refused(self):
        class Otherwise(Template):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
                return ("!" if add_generation_prompt else "") + super().apply_chat_template(
                    messages, tokenize, add_generation_prompt, **kw)

        class NoAnswers(Template):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
                return super().apply_chat_template([m for m in messages if m["role"] != "assistant"], tokenize, False)

        for template, says in ((Otherwise(), "does not begin with its prompt"), (NoAnswers(), "nothing after")):
            with self.assertRaisesRegex(ValueError, says):
                examples.sequence(template, [Q1, A1], 1)

    def test_an_earlier_answer_written_otherwise_once_more_follow_is_learnt_as_it_was_asked(self):
        msgs, empty = [S, Q1, A1, Q2, A2], "<think>\n\n</think>\n\n"
        for i, learnt in ((2, "a1<|im_end|>\n"), (4, "a2<|im_end|>\n")):
            prompt, rest = (text_of(x) for x in examples.sequence(Thinking(), msgs, i))
            self.assertEqual((prompt.count(empty), prompt.endswith(empty), rest), (1, True, learnt))


class UserRequired(Template):
    """A chat template that refuses a conversation with no user message, as Qwen3.5's does."""

    def __init__(self):
        self.rendered = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        self.rendered.append([m["role"] for m in messages])
        if not any(m["role"] == "user" for m in messages):
            raise ValueError("No user query found in messages.")
        return super().apply_chat_template(messages, tokenize, add_generation_prompt, **kw)


class UserFirst(unittest.TestCase):
    """FS-20: nothing without a user message is laid out, and a greeting is in prompts alone."""

    def test_no_layout_is_asked_for_of_messages_with_none_from_user(self):
        for msgs in ([S, Q1, A1, S, Q2, A2], [A1, Q1, A2], [S, A1, S, A1, S, Q1, A2]):
            t = UserRequired()
            learnt = [text_of(examples.sequence(t, msgs, i)[1]) for i in examples.answers(msgs)]
            self.assertTrue(t.rendered and all("user" in r for r in t.rendered), t.rendered)
            self.assertEqual(learnt[-1], "a2</s>\n")

    def test_an_assistant_message_before_the_first_user_one_is_in_the_prompt_and_not_learnt(self):
        msgs = [A1, Q1, A2]
        self.assertEqual(examples.answers(msgs), [2])
        prompt, learnt = (text_of(x) for x in examples.sequence(Template(), msgs, 2))
        self.assertTrue(prompt.startswith("<s>assistant\na1</s>\n"), prompt)
        self.assertEqual(learnt, "a2</s>\n")


class Scratch(unittest.TestCase):
    """FS-21: scratch files go under ACADEMIA_WORK only when it is set, then /work, then the
    temporary directory."""

    def scratch(self):
        """The folder a call's scratch folder is made in."""
        keep = temporary.Keep()
        try:
            got = keep.scratch(files.scratch_bases())
            self.assertTrue(got.is_dir())
            return got.parent
        finally:
            keep.close()
            self.assertFalse(got.exists())

    def setUp(self):
        self.saved = (os.environ.get("ACADEMIA_WORK"), files.WORK)
        self.dirs = tempfile.TemporaryDirectory()
        self.root = Path(self.dirs.name)

        self.addCleanup(self.put_back)

    def put_back(self):
        env, files.WORK = self.saved
        if env is None:
            os.environ.pop("ACADEMIA_WORK", None)
        else:
            os.environ["ACADEMIA_WORK"] = env
        self.dirs.cleanup()

    def folder(self, name):
        p = self.root / name
        p.mkdir()
        return p

    def test_with_academia_work_unset_it_is_under_work(self):
        os.environ.pop("ACADEMIA_WORK", None)
        files.WORK = str(self.folder("work"))
        self.assertTrue(self.scratch().samefile(files.WORK))

    def test_an_empty_academia_work_counts_as_unset(self):
        os.environ["ACADEMIA_WORK"] = ""
        files.WORK = str(self.folder("work"))
        self.assertTrue(self.scratch().samefile(files.WORK))

    def test_academia_work_when_set_comes_first(self):
        mine = self.folder("mine")
        os.environ["ACADEMIA_WORK"] = str(mine)
        files.WORK = str(self.folder("work"))
        self.assertTrue(self.scratch().samefile(mine))

    def test_a_set_academia_work_that_is_no_folder_falls_to_work(self):
        os.environ["ACADEMIA_WORK"] = str(self.root / "none")
        files.WORK = str(self.folder("work"))
        self.assertTrue(self.scratch().samefile(files.WORK))

    def test_where_none_can_be_made_in_the_first_it_is_in_the_next(self):
        os.environ["ACADEMIA_WORK"] = str(self.folder("mine"))
        files.WORK = str(self.folder("work"))
        real = temporary.mine.take

        def take(folder, make=False):
            if os.path.samefile(folder, self.root / "mine"):
                raise OSError("it cannot be locked")
            return real(folder, make)
        with mock.patch.object(temporary.mine, "take", take):
            self.assertTrue(self.scratch().samefile(files.WORK))
        self.assertEqual(list((self.root / "mine").iterdir()), [])

    def none_can_be_made(self):
        """Where `mine` and `work` are, and nothing can be locked in either: no scratch folder there,
        nor in the temporary directory, which is as good as ever."""
        os.environ["ACADEMIA_WORK"] = str(self.folder("mine"))
        files.WORK = str(self.folder("work"))
        tmp, real = self.folder("tmp"), temporary.mine.take

        def take(folder, make=False):
            if os.path.samefile(folder, tmp):
                return real(folder, make)
            raise OSError(errno.ENOLCK, f"no locks in {Path(folder).name}")
        for p in (mock.patch.object(tempfile, "tempdir", str(tmp)), mock.patch.object(temporary.mine, "take", take)):
            p.start()
            self.addCleanup(p.stop)
        made = [self.root / n for n in ("mine", "work", "tmp")]
        self.addCleanup(lambda: self.assertEqual([p for d in made for p in d.iterdir()], []))

    def test_where_none_can_be_made_in_those_it_goes_to_the_call_ends_transient_and_says_why(self):
        self.none_can_be_made()
        self.assertEqual(files.scratch_bases(), [str(self.root / "mine"), str(self.root / "work")])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(tool.Failed) as e, tool.Call().working(tool.Watch()):
            self.fail("the call went on")
        self.assertEqual(e.exception.cls, "transient")
        for name in ("mine", "work"):
            self.assertIn(f"{self.root / name}: no locks in {name}", e.exception.reason)
        self.assertNotIn(str(self.root / "tmp"), e.exception.reason)

    def test_so_does_pack_fail(self):
        self.none_can_be_made()
        src = self.folder("model")
        (src / "config.json").write_text("{}")
        (src / "chat_template.jinja").write_text("{{ messages }}")
        (src / "model.safetensors").write_bytes(b"")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(pack.pack(src, self.root / "out.tar"), 1)
        self.assertIn("no locks in mine", err.getvalue())
        self.assertIn("no locks in work", err.getvalue())
        self.assertFalse((self.root / "out.tar").exists())

    def test_with_no_work_it_is_the_temporary_directory(self):
        os.environ.pop("ACADEMIA_WORK", None)
        files.WORK = str(self.root / "none")
        tmp = self.folder("tmp")
        with mock.patch.object(tempfile, "tempdir", str(tmp)):
            self.assertTrue(self.scratch().samefile(tmp))


class Thinking:
    """A tokenizer whose chat template thinks before it answers, as Qwen3's does: an answer opens
    `<think>` unless `enable_thinking` is false, when it opens with the empty block closed, which
    the last answer of a conversation also carries."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=True):
        think = "<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"
        text = ""
        for k, m in enumerate(messages):
            last = m["role"] == "assistant" and k == len(messages) - 1
            text += f"<|im_start|>{m['role']}\n" + (think if last else "") + f"{m['content']}<|im_end|>\n"
        return text + (f"<|im_start|>assistant\n{think}" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


class ThinkingOff(unittest.TestCase):
    """FS-19: what is learnt of an example and a check's prompt are laid out with thinking off."""

    def test_what_is_learnt_is_the_answer_with_no_think_tags(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "kind: Job"}]
        learned = text_of(examples.sequence(Thinking(), msgs, 2)[1])
        self.assertEqual(learned, "kind: Job<|im_end|>\n")
        self.assertNotIn("<think>", learned)
        self.assertNotIn("</think>", learned)

    def test_a_prompt_opens_the_answer_with_thinking_closed(self):
        text = examples.render(Thinking(), [{"role": "user", "content": "q"}], generation=True)
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text)


class Checkpoints(unittest.TestCase):
    def run_doc(self, **change):
        o = train.Options(rank=8, alpha=16, targets=["q_proj"], lr=0.01, epochs=1, steps=20, seed=7, max_seq_len=2048,
                          checkpoint_every=5, gguf_type="q8_0", device="cpu", test_exit_after_step=12)
        for k, v in change.items():
            setattr(o, k, v)
        return train.run_doc(o, "b" * 64, ["e" * 64], 8)

    def test_the_same_run_resumes_and_the_tests_exit_is_not_compared(self):
        self.assertIsNone(train.differs(self.run_doc(), self.run_doc(test_exit_after_step=None)))

    def test_the_first_field_that_differs_is_named_options_first(self):
        mine, theirs = self.run_doc(rank=4, alpha=8), self.run_doc()
        self.assertEqual(train.differs(mine, theirs), "rank")
        theirs["base"] = "c" * 64
        self.assertEqual(train.differs(self.run_doc(), theirs), "base")
        self.assertEqual(train.differs(self.run_doc(), {}), "rank")

    def test_another_number_of_sequences_or_none_is_of_other_examples(self):
        mine, theirs = self.run_doc(), self.run_doc()
        for other in (7, None):
            self.assertEqual(train.differs(mine, {**theirs, "sequences": other}), "examples")
        del theirs["sequences"]
        self.assertEqual(train.differs(mine, theirs), "examples")
        theirs["base"] = "c" * 64
        self.assertEqual(train.differs(mine, theirs), "base")

    def test_a_resumed_attempt_trains_on_what_the_first_would_have(self):
        whole = train.schedule(8, 20, 7)
        self.assertEqual(len(whole), 20)
        self.assertEqual(sorted(whole[:8]), list(range(8)))
        self.assertEqual(whole, train.schedule(8, 20, 7))
        self.assertNotEqual(whole, train.schedule(8, 20, 8))


class Artifacts(unittest.TestCase):
    def test_a_weights_artifact_is_written_whole_and_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            hf = d / "hf"
            hf.mkdir()
            (hf / "config.json").write_text("{}")
            (hf / "model.safetensors").write_bytes(b"w")
            (hf / "notes.txt").write_text("left out")
            (d / "m.gguf").write_bytes(b"GGUF")
            out = files.write_artifact(d / "w.tar", hf, d / "m.gguf", files.manifest("pack", base=None, ggufType="q8_0"))
            with tarfile.open(out) as t:
                self.assertEqual(sorted(t.getnames()), ["academia.json", "hf/config.json", "hf/model.safetensors", "model.gguf"])
            got_hf, doc, gguf = files.read_artifact(out, d / "back")
            self.assertEqual((doc["made"], doc["base"], doc["ggufType"]), ("pack", None, "q8_0"))
            self.assertEqual(gguf.read_bytes(), b"GGUF")
            self.assertEqual([p.name for p in sorted(d.glob(".*part"))], [])

    def test_no_chat_template_is_found_where_there_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tokenizer_config.json").write_text(json.dumps({"eos_token": "x"}))
            template, where = files.chat_template(d)
            self.assertIsNone(template)
            self.assertEqual(where.name, "tokenizer_config.json")
            (Path(d) / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ x }}"}))
            self.assertEqual(files.chat_template(d)[0], "{{ x }}")

    def test_tiny_llamas_tokenizer_is_byte_level(self):
        self.assertTrue(byte_level(ROOT / "test" / "fixtures" / "tiny-llama"))


class JsonLines(unittest.TestCase):
    def test_one_json_document_is_one_example(self):
        data = json.dumps({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
                          indent=2).encode()
        self.assertEqual(examples.items_of(data), [("", data)])

    def test_other_items_are_one_example_a_line_blank_lines_skipped(self):
        line = json.dumps({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
        got = examples.items_of(f"{line}\n\n{line}\r\n{line}\n".encode())
        self.assertEqual([w for w, _ in got], ["line 1: ", "line 3: ", "line 4: "])
        self.assertTrue(all(examples.problem(d)[1] is None for _, d in got))

    def test_an_item_not_utf8_is_one_example_named_as_such(self):
        got = examples.items_of(b"\xff\xfe")
        self.assertEqual(examples.problem(got[0][1])[1], "it is not UTF-8")


class Judged(unittest.TestCase):
    """FS-47: train and validate judge an item's examples by one function."""

    def test_each_example_comes_with_the_whole_reason_of_its_complaint(self):
        good = json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})
        got = examples.judged(f"{good}\nnot JSON\n\n{good}\n".encode())
        self.assertEqual([where for where, _, _ in got], ["line 1: ", "line 2: ", "line 4: "])
        self.assertEqual([why is None for _, _, why in got], [True, False, True])
        self.assertTrue(got[1][2].startswith("line 2: not a training example: it is not JSON"))
        (where, messages, why), = examples.judged(b'{"text": "no chat"}')
        self.assertEqual((where, messages), ("", None))
        self.assertTrue(why.startswith("not a training example: "))

    def test_json_nested_too_deep_is_no_example(self):
        (_, _, why), = examples.judged(b"[" * 200_000)
        self.assertIn("not JSON", why)


class Pretrain(unittest.TestCase):
    def setUp(self):
        from academia import pretrain
        self.pt = pretrain

    def test_a_text_item_is_utf8_and_not_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            for data, want in ((b"kind: Job\n", None), (b"", "empty"), (b"kind: \xff\xfe(\n", "not UTF-8"),
                               ("é".encode()[:1], "not UTF-8")):
                p.write_bytes(data)
                got = self.pt.text_problem(p)
                self.assertTrue(got is None if want is None else got.startswith(want), (data, got))

    def test_the_first_byte_that_does_not_decode_is_named_wherever_a_chunk_ends(self):
        # The e with an acute accent, two bytes, is cut by the end of a chunk of 4 in every case.
        chunk, self.pt.CHUNK = self.pt.CHUNK, 4
        try:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x"
                for data, at in ((b"abc\xc3\xa9", None), (b"abc\xc3\xa9\xff", 5), (b"abc\xc3x", 3), (b"abc\xc3", 3),
                                 (b"abcdefg\xe2\x82", 7), (b"\xff", 0)):
                    p.write_bytes(data)
                    got = self.pt.text_problem(p)
                    self.assertEqual(got, None if at is None else f"not UTF-8: the byte at {at} does not decode", data)
        finally:
            self.pt.CHUNK = chunk

    def test_the_same_run_resumes_and_the_first_difference_is_named_options_first(self):
        import argparse
        p = argparse.ArgumentParser()
        self.pt.add_arguments(p)
        o = self.pt.Options.of(p.parse_args(["--steps", "50", "--hidden", "64", "--test-exit-after-step", "25"]))
        self.assertEqual((o.intermediate, o.kv_heads), (256, 4))
        mine = self.pt.run_doc(o, ["sha256:a", "sha256:b"])
        self.assertNotIn("test_exit_after_step", mine)
        self.assertIsNone(self.pt.differs(mine, json.loads(json.dumps(mine))))
        other = self.pt.run_doc(self.pt.Options.of(p.parse_args(["--steps", "50", "--hidden", "32"])), ["sha256:c"])
        self.assertEqual(self.pt.differs(mine, other), "hidden")
        self.assertEqual(self.pt.differs(mine, {**mine, "items": ["sha256:c"]}), "items")

    def test_tokens_give_the_steps_rounded_up(self):
        import argparse
        p = argparse.ArgumentParser()
        self.pt.add_arguments(p)
        o = self.pt.Options.of(p.parse_args(["--tokens", "25601", "--batch", "4", "--seq-len", "128"]))
        self.assertEqual(o.total_steps(), 51)

    def test_the_rate_rises_over_the_warmup_then_falls_to_a_tenth(self):
        import argparse
        p = argparse.ArgumentParser()
        self.pt.add_arguments(p)
        o = self.pt.Options.of(p.parse_args(["--steps", "100", "--warmup", "10"]))
        f = self.pt.rate(o, 100)
        self.assertAlmostEqual(f(0), 0.1)
        self.assertAlmostEqual(f(9), 1.0)
        self.assertAlmostEqual(f(99), 0.1)
        self.assertTrue(all(f(k) >= f(k + 1) for k in range(9, 99)))

    def test_a_separator_line_divides_an_item_into_documents(self):
        lines = ["---\n", "kind: Job\n", "a: 1\n", "---\r\n", "  \n", "---\n", "kind: Job\n", "--- \n", "b: 2"]
        self.assertEqual(list(self.pt.split(lines, "---")), ["kind: Job\na: 1\n", "kind: Job\n--- \nb: 2"])
        self.assertEqual(list(self.pt.split(lines, None)), ["".join(lines)])
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("sha256:b", "---\nx\n---\ny\n"), ("sha256:a", "z\n")):
                (Path(d) / name).write_bytes(text.encode())
            self.assertEqual(list(self.pt.documents(Path(d), ["sha256:a", "sha256:b"], "---")), ["z\n", "x\n", "y\n"])

    def test_the_separator_is_compared_when_resuming(self):
        import argparse
        p = argparse.ArgumentParser()
        self.pt.add_arguments(p)
        self.assertEqual(self.pt.joined(["pretrain", "--separator", "---", "--steps", "5"]), ["pretrain", "--separator=---", "--steps", "5"])
        mine = self.pt.run_doc(self.pt.Options.of(p.parse_args(self.pt.joined(["--steps", "5", "--separator", "---"]))), ["sha256:a"])
        self.assertEqual(mine["separator"], "---")
        other = self.pt.run_doc(self.pt.Options.of(p.parse_args(["--steps", "5"])), ["sha256:a"])
        self.assertEqual(self.pt.differs(mine, other), "separator")
        bad = self.pt.Options.of(p.parse_args(["--steps", "5", "--separator", "a\nb"]))
        self.assertIn("separator", self.pt.shape_problem(bad))

    def test_each_pass_is_a_permutation_drawn_from_the_seed(self):
        a, b = self.pt.Order(10, 7), self.pt.Order(10, 7)
        first = [a.window(i) for i in range(30)]
        self.assertEqual(sorted(first[:10]), list(range(10)))
        self.assertEqual(sorted(first[10:20]), list(range(10)))
        self.assertEqual(b.batch(3, 4), first[8:12])


class Backend(unittest.TestCase):
    """The image's backend, the precision and the labels (FS-22, FS-58)."""

    def setUp(self):
        from academia import backend
        self.b = backend

    def test_the_cpu_computes_in_float32(self):
        self.assertEqual(self.b.precision("cpu"), "float32")

    def test_an_unseen_gpu_names_its_kind_and_the_backend(self):
        why = self.b.unseen_reason("gtx1650")
        self.assertIn("gtx1650", why)
        self.assertIn(f"no {self.b.BACKEND} device", why)

    def test_no_test_argument_is_compared_when_resuming(self):
        from academia import pretrain
        self.assertEqual([k for k in (*train.COMPARED, *pretrain.COMPARED) if k.startswith("test_")], [])

    def test_the_cuda_image_names_its_runtime_from_the_venv(self):
        sys.path.insert(0, str(ROOT))
        import build
        meta = "Metadata-Version: 2.1\nName: nvidia_cuda_runtime\nVersion: 13.2.86\n\nName: not this one\n"
        versions = build.cuda_versions([meta, "Name: torch\nVersion: 2.15.0+cu132\n"])
        labels = build.gpu_labels(versions)
        self.assertEqual(labels["org.drome.gpu.backend"], "cuda")
        self.assertEqual(labels["org.drome.gpu.userspace"], "cuda-runtime 13.2.86")
        self.assertEqual(json.loads(labels["org.drome.gpu.probe"]), ["academia", "probe"])
        self.assertEqual(build.gpu_labels({"libze1": "1", "libze-intel-gpu1": "2"})["org.drome.gpu.backend"], "xpu")
        with self.assertRaises(SystemExit):
            build.cuda_versions(["Name: torch\nVersion: 2\n"])


class Build(unittest.TestCase):
    """FS-53 to FS-55: how build.py names an image, and where it is run."""

    def setUp(self):
        sys.path.insert(0, str(ROOT))
        import build
        self.build = build

    def test_an_image_is_named_by_the_version_or_by_the_whole_tag(self):
        v = academia.__version__
        for variant, tag, want in ((None, None, v), ("cuda", None, f"{v}-cuda"), (None, "ci-1", "ci-1"),
                                   ("cuda", "ci-1", "ci-1")):
            self.assertEqual(self.build.image_name(ROOT, variant, tag), f"academia:{want}")

    def test_every_file_a_containerfile_copies_is_in_the_repository(self):
        for recipe in ("Containerfile", "cuda/Containerfile"):
            steps = self.build.instructions((ROOT / recipe).read_text(encoding="utf-8"))
            copied = [v.split()[0] for k, v in steps if k == "COPY"]
            self.assertIn("specs/drome", copied)
            for src in copied:
                self.assertTrue(self.build.files_of(ROOT, src), f"{recipe}: {src}")

    def test_run_elsewhere_it_names_the_folder_and_builds_nothing(self):
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "build.py"), "--no-import"], cwd=ROOT / "src",
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(str(ROOT / "src"), r.stderr)


class Validate(unittest.TestCase):
    """The command `academia validate` (FS-50): train's and pretrain's own reasons, by line, and 3
    for what it cannot judge."""

    def setUp(self):
        from academia import validate
        self.va = validate
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def run_on(self, data, *args):
        import contextlib
        import io
        p = Path(self.dir.name) / "f"
        p.write_bytes(data)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.va.main([*args, str(p)])
        return code, [line for line in out.getvalue().splitlines() if line]

    def refused(self, *argv):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.va.main(list(argv))
        self.assertEqual((code, out.getvalue(), err.getvalue().count("\n")), (3, "", 1), argv)
        return err.getvalue()

    @staticmethod
    def example(last="assistant"):
        return {"messages": [{"role": "user", "content": "q"}, {"role": last, "content": "a"}]}

    def test_chat_names_each_bad_line_with_trains_reason(self):
        good = json.dumps(self.example())
        lines = [good, json.dumps(self.example("user")), good, "not JSON", good]
        data = ("\n".join(lines) + "\n").encode()
        code, printed = self.run_on(data, "--kind", "chat")
        self.assertEqual(code, 1)
        want = [f"{where}not a training example: {why}" for where, item in examples.items_of(data)
                for why in [examples.problem(item)[1]] if why]
        self.assertEqual(printed, want)
        self.assertEqual([p.split(":")[0] for p in printed], ["line 2", "line 4"])

    def test_chat_with_nothing_bad_prints_nothing(self):
        self.assertEqual(self.run_on(json.dumps(self.example()).encode(), "--kind", "chat"), (0, []))

    def test_corpus_names_what_pretrain_refuses(self):
        data = bytearray(b"x" * 60)
        data[40] = 0xFF
        code, printed = self.run_on(bytes(data), "--kind", "corpus")
        self.assertEqual(code, 1)
        self.assertTrue(printed[0].startswith("not a text item: not UTF-8") and " 40 " in printed[0], printed)
        self.assertEqual(self.run_on(b"", "--kind", "corpus")[1][0][:22], "not a text item: empty")
        self.assertEqual(self.run_on(b"---\n  \n---\n", "--kind", "corpus", "--separator", "---"),
                         (1, [self.va.NO_DOCUMENT]))
        self.assertEqual(self.run_on(b"---\na\n---\nb\n---\n", "--kind", "corpus", "--separator", "---"), (0, []))

    def test_what_it_cannot_judge_exits_3_with_one_line_naming_why(self):
        p = Path(self.dir.name) / "f"
        p.write_bytes(b"x")
        absent = str(Path(self.dir.name) / "t.txt")
        for argv, named in (([str(p)], "--kind"), (["--kind", "images", str(p)], "--kind"), (["--kind"], "--kind"),
                            (["--kind", "chat", "--separator", "---", str(p)], "--separator"),
                            (["--kind", "corpus", "--separator", "a\nb", str(p)], "--separator"),
                            (["--kind", "chat", "--nope", str(p)], "--nope"), (["--kind", "chat"], "FILE"),
                            (["--kind", "chat", absent], absent), (["--kind", "corpus", absent], absent),
                            (["--kind", "chat", self.dir.name], self.dir.name)):
            with self.subTest(argv=argv):
                self.assertIn(named, self.refused(*argv))


def options(**change):
    o = train.Options(rank=8, alpha=16, targets=["q_proj"], lr=0.01, epochs=1, steps=20, seed=7, max_seq_len=2048,
                      checkpoint_every=2, gguf_type="q8_0", device="cpu", test_exit_after_step=None)
    for k, v in change.items():
        setattr(o, k, v)
    return o


class StepTimeout(unittest.TestCase):
    """FS-34: the parent's watch of the step the child has begun."""

    def test_the_timeout_the_trial_and_the_checkpoint_interval_are_not_compared(self):
        mine = train.run_doc(options(), "b" * 64, ["e" * 64], 8)
        theirs = train.run_doc(options(step_timeout=5, trial=3, test_stall_at_step=3, checkpoint_every=7),
                               "b" * 64, ["e" * 64], 8)
        self.assertIsNone(train.differs(mine, theirs))

    def test_the_reason_names_the_step_its_tokens_the_seconds_and_the_checkpoint(self):
        s = {"step": 3, "total": 20, "tokens": 87, "kept": 2}
        self.assertEqual(train.timed_out(s, 5), "step 3 of 20, a sequence of 87 tokens, did not finish in 5 s; "
                                                "the checkpoint of step 2 is kept")
        self.assertTrue(train.timed_out({**s, "kept": None}, 5).endswith("; no checkpoint was written"))

    def test_the_step_file_is_read_back_and_cleared_between_steps(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            self.assertIsNone(train.read_step(work))
            train.write_step(work, 3, 20, 87, 2)
            s = train.read_step(work)
            self.assertEqual((s["step"], s["total"], s["tokens"], s["kept"]), (3, 20, 87, 2))
            train.write_step(work, None, 20, None, 2)
            self.assertIsNone(train.read_step(work)["step"])

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_a_step_that_does_not_finish_ends_the_call_and_its_process(self):
        import time
        from academia import tool
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            pid = work / "pid"
            code = (f"import os, sys, time; sys.path.insert(0, {str(HERE.parent / 'src')!r}); "
                    f"from academia import train; from pathlib import Path; "
                    f"Path({str(pid)!r}).write_text(str(os.getpid())); "
                    f"train.write_step(Path({str(work)!r}), 3, 20, 87, 2); time.sleep(600)")
            began = time.monotonic()
            with self.assertRaises(tool.Failed) as e:
                train.watch(options(step_timeout=1), work, [sys.executable, "-c", code])
            self.assertLess(time.monotonic() - began, 30)
            self.assertEqual(e.exception.cls, "capability")
            self.assertIn("step 3 of 20", str(e.exception))
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)

    @unittest.skipUnless(hasattr(os, "killpg"), "a session of its own is POSIX's")
    def test_no_timeout_waits_for_the_child(self):
        self.assertEqual(train.watch(options(step_timeout=0), Path(tempfile.gettempdir()),
                                     [sys.executable, "-c", "raise SystemExit(3)"]), 3)


class MemoryGuard(unittest.TestCase):
    """FS-35, FS-36: the container's memory from its cgroup's files."""

    def setUp(self):
        from academia import cgroup
        self.cgroup = cgroup
        self.dir = tempfile.TemporaryDirectory()
        self.root, cgroup.ROOT = cgroup.ROOT, Path(self.dir.name)

    def tearDown(self):
        self.cgroup.ROOT = self.root
        self.dir.cleanup()

    def container_reads(self, limit, anon_mib, shmem_mib=0, peak_mib=None):
        d = Path(self.dir.name)
        (d / "memory.max").write_text(f"{limit}\n")
        (d / "memory.stat").write_text(f"anon {anon_mib << 20}\nfile 999999999\nshmem {shmem_mib << 20}\n")
        if peak_mib is not None:
            (d / "memory.peak").write_text(f"{peak_mib << 20}\n")

    def test_the_guard_ends_the_call_at_90_percent_of_the_limit(self):
        from academia import tool
        self.container_reads(2048 << 20, 1800, 44)
        with self.assertRaises(tool.Failed) as e:
            train.guard(options(), 5, 87)
        self.assertEqual(e.exception.cls, "budget")
        self.assertEqual(str(e.exception), "memory: 1844 MiB of 2048 MiB held before step 5; "
                                           "the longest sequence trained had 87 tokens")
        self.container_reads(2048 << 20, 1800, 0)
        train.guard(options(), 5, 87)

    def test_the_test_option_takes_its_mib_before_its_step_alone(self):
        from academia import tool
        self.container_reads(2048 << 20, 100)
        o = options(test_held_mib="5:1900")
        train.guard(o, 4, 87)
        with self.assertRaises(tool.Failed) as e:
            train.guard(o, 5, 87)
        self.assertTrue(str(e.exception).startswith("memory: 1900 MiB of 2048 MiB held before step 5"))

    def test_a_container_with_no_limit_is_not_read(self):
        self.container_reads("max", 999999)
        train.guard(options(test_held_mib="1:999999"), 1, 0)
        self.assertIsNone(self.cgroup.limit())

    def test_a_process_killed_at_the_limit_is_counted(self):
        self.assertEqual(self.cgroup.oom_kills(), 0)
        (Path(self.dir.name) / "memory.events").write_text("low 0\nhigh 0\nmax 12\noom 3\noom_kill 2\n")
        self.assertEqual(self.cgroup.oom_kills(), 2)

    def test_the_peak_and_the_limit_in_mib(self):
        self.container_reads(4096 << 20, 10, peak_mib=1234)
        self.assertEqual((self.cgroup.mib(self.cgroup.limit()), self.cgroup.mib(self.cgroup.peak())), (4096, 1234))


class GgufLayers(unittest.TestCase):
    """FS-38, FS-39: the GGUF declares the layers it holds."""

    def safetensors(self, path, names):
        import struct
        header = json.dumps({n: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for n in names}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)

    def test_the_converter_drops_prediction_layers_the_saved_model_does_not_hold(self):
        from academia import gguf
        with tempfile.TemporaryDirectory() as d:
            hf = Path(d)
            (hf / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 32, "mtp_num_hidden_layers": 1}}))
            self.safetensors(hf / "model.safetensors", ["model.layers.0.mlp.up_proj.weight"])
            self.assertEqual(gguf.no_mtp_flags(hf), ["--no-mtp"])
            self.safetensors(hf / "model-2.safetensors", ["mtp.layers.0.mlp.up_proj.weight"])
            self.assertEqual(gguf.no_mtp_flags(hf), [])
            (hf / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
            (hf / "model-2.safetensors").unlink()
            self.assertEqual(gguf.no_mtp_flags(hf), [])

    def gguf_of(self, path, blocks, layers, array=None):
        sys.path.insert(0, str(Path(os.environ.get("ACADEMIA_LLAMA_CPP", "/opt/llama.cpp")) / "gguf-py"))
        import numpy as np
        from gguf import GGUFWriter
        w = GGUFWriter(str(path), "llama")
        w.add_block_count(blocks)
        w.add_array("llama.feed_forward_length", [1] * (array if array is not None else blocks))
        # An array that is not one for each layer, such as a model's rope sections.
        w.add_array("llama.test_other", [1] * 7)
        for n in layers:
            w.add_tensor(f"blk.{n}.attn_norm.weight", np.ones(4, dtype=np.float32))
        w.add_tensor("output_norm.weight", np.ones(4, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def test_a_file_is_read_back_and_its_faults_named(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            try:
                self.gguf_of(p, 2, [0, 1])
            except ImportError:
                self.skipTest("no gguf-py here")
            from academia import gguf
            self.assertEqual(gguf.check(p), 2)
            self.assertEqual(gguf.layout(p)["held"], [0, 1])
            gguf.raise_block_count(p, 3)
            with self.assertRaises(RuntimeError) as e:
                gguf.check(p)
            self.assertEqual(str(e.exception), "the GGUF declares 3 layers and holds no tensor of layer 2")
            self.gguf_of(p, 2, [0, 1, 2])
            with self.assertRaisesRegex(RuntimeError, "declares 2 layers and holds a tensor of layer 2"):
                gguf.check(p)
            self.gguf_of(p, 2, [0, 1], array=3)
            with self.assertRaisesRegex(RuntimeError, "declares 2 layers and its llama.feed_forward_length has 3 entries"):
                gguf.check(p)


if __name__ == "__main__":
    unittest.main()
