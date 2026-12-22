"""What the image's own Transformers makes of an example: its sequences, as FS-67 says. Nothing of
academia's is used, only the Python and the packages of the image.
"""
import json

from support.containers import bind, run

PYTHON = "/opt/academia/venv/bin/python"

# For each answer, with thinking off and on: the template's prompt, whether its layout of the
# messages up to the answer begins with it, and the tokens of the prompt, of what follows it, each
# on its own, and of the two joined.
SEQUENCES = """
import json
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('/data/hf')
m = json.load(open('/data/messages.json', encoding='utf-8'))['messages']

def tokens(text):
    return len(t(text, add_special_tokens=False)['input_ids'])

out = []
for i, x in enumerate(m):
    if x['role'] != 'assistant' or not any(y['role'] == 'user' for y in m[:i]):
        continue
    row = {'message': i}
    for name, on in (('off', False), ('on', True)):
        prompt = t.apply_chat_template(m[:i], tokenize=False, add_generation_prompt=True, enable_thinking=on)
        whole = t.apply_chat_template(m[:i + 1], tokenize=False, enable_thinking=on)
        rest = whole[len(prompt):]
        row[name] = {'begins': whole.startswith(prompt), 'text': prompt, 'rest': rest, 'prompt': tokens(prompt),
                     'learnt': tokens(rest), 'joined': tokens(whole)}
    out.append(row)
print(json.dumps(out))
"""


def in_image(world, files, script, tool=None):
    """`script` run by the image's Python, or `tool`, with `files`, {name: bytes}, under /data: how
    it ran."""
    folder = world.folder()
    for name, body in files.items():
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body)
    ran = run(tool or [PYTHON, "-c", script], [bind(folder, "/data", True)])
    assert ran.status == 0, f"the image's program failed: {ran.said()}"
    return ran


def hf_files(files):
    return {n: b for n, b in files.items() if n.startswith("hf/")}


def row_problems(row):
    """What keeps one sequence from showing what FS-67 says of it: it has no prompt that its layout
    begins with, or has as many tokens joined as it has each on its own, which tells nothing."""
    off = row["off"]
    out = []
    if not off["begins"] or not off["rest"]:
        out.append(f"message {row['message']}: the template's layout does not begin with its prompt and go on")
    if off["joined"] == off["prompt"] + off["learnt"]:
        out.append(f"message {row['message']}: joined it has as many tokens, {off['joined']}, as each on its own")
    return out


def sequences(world, files, example):
    """The sequences of `example`, the bytes of one, with the model whose files are `files`: for each
    answer, in order, what SEQUENCES gives."""
    ran = in_image(world, {**hf_files(files), "messages.json": example}, SEQUENCES)
    rows = json.loads(ran.out.strip().splitlines()[-1])
    problems = [p for row in rows for p in row_problems(row)]
    assert rows and not problems, f"the test's example shows nothing: {problems or 'it has no answer'}"
    return rows


def tokens_of(row, thinking="off"):
    """All the tokens of a sequence, each part on its own."""
    return row[thinking]["prompt"] + row[thinking]["learnt"]
