"""Training examples (FUNCTIONAL-SPECS.md, part 2, "training example"): what makes an item one, and how
each of its answers is laid out as a sequence by the base's chat template, the loss counting what
follows the answer's prompt (FS-16 to FS-20, FS-67). `train` and `validate` judge an item's
examples by one function, `judged` (FS-47), and `answer` judges a case's messages as an example's are (FS-44)."""
import json
from array import array

ROLES = ("system", "user", "assistant")


def problem(data):
    """What is wrong with the item `data` (bytes) as a training example, or None: its messages, or
    the reason it is not one."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        return None, "it is not UTF-8"
    except (ValueError, RecursionError) as e:
        return None, f"it is not JSON: {e}"
    if not isinstance(doc, dict):
        return None, "it is not a JSON object"
    messages = doc.get("messages")
    why = messages_problem(messages)
    if why:
        return None, why
    if not any(m["role"] == "user" for m in messages):
        return None, "it holds no message from user: there is nothing to answer"
    last = messages[-1]["role"]
    if last != "assistant":
        return None, f"its last message is from {last}, not assistant: there is nothing to learn to answer"
    return messages, None


def messages_problem(messages):
    """Why `messages` is no non-empty list of chat messages, or None."""
    if not isinstance(messages, list) or not messages:
        return "its messages are not a non-empty list"
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) != {"role", "content"}:
            return f"its message {i} is not {{role, content}}"
        if m["role"] not in ROLES:
            return f"its message {i} has the role {m['role']!r}, not one of {', '.join(ROLES)}"
        if not isinstance(m["content"], str) or not m["content"]:
            return f"its message {i} has no content: an empty or non-string content"
    return None


def judged(data):
    """Every example of an item (bytes), as (where, messages, why): `why`, None for a training
    example, is the whole reason of train's complaint about the item, and a line of validate's."""
    out = []
    for where, item in items_of(data):
        messages, why = problem(item)
        out.append((where, messages, f"{where}not a training example: {why}" if why else None))
    return out


def items_of(data):
    """The examples of an item (bytes), each as (where, bytes): `where` "" for an item that is one
    JSON document, or that is not UTF-8, which `problem` then names; else "line <n>: " for each
    non-blank line of JSON Lines (FS-18). An item with no line at all is one example, empty."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [("", data)]
    try:
        json.loads(text)
        return [("", data)]
    except (ValueError, RecursionError):
        pass
    out = [(f"line {n}: ", line.encode("utf-8")) for n, line in enumerate(text.split("\n"), 1)
           if line.strip()]
    return out or [("", data)]


def render(tokenizer, messages, generation=False):
    """`messages` laid out by the base's chat template with thinking off (FS-19): a template that
    opens an answer with a think block then opens it closed, so that a trained model learns to
    answer with no reasoning before its answer, and `answer` completes as it was trained; a template with no thinking ignores `enable_thinking`."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, enable_thinking=False)


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def answers(messages):
    """The numbers of the messages that are answers, each learnt as a sequence of its own (FS-67):
    those from `assistant` with one from `user` before them."""
    first = next((i for i, m in enumerate(messages) if m["role"] == "user"), len(messages))
    return [i for i, m in enumerate(messages) if i > first and m["role"] == "assistant"]


def sequence(tokenizer, messages, i):
    """The sequence of the answer `i` of `messages` (FS-67): the tokens of its prompt, and those
    learnt, each an array. The prompt is what `answer` makes of the messages before it. What is
    learnt is what follows the prompt in the layout of the messages up to the answer, with none
    after it. Each is made into tokens on its own, so that the model learns the answer after
    exactly the tokens it is asked with. ValueError where the layout does not begin with the
    prompt, or ends with it.

    Every layout holds the first user message, since a template may refuse one without (FS-20)."""
    prompt = render(tokenizer, messages[:i], generation=True)
    whole = render(tokenizer, messages[:i + 1])
    if not whole.startswith(prompt):
        raise ValueError("the chat template's layout of the messages up to it does not begin with its prompt, the "
                         "layout of those before it, asked for an answer")
    learnt = array("i", encode(tokenizer, whole[len(prompt):]))
    if not learnt:
        raise ValueError("the chat template writes nothing after its prompt: there is nothing to learn")
    return array("i", encode(tokenizer, prompt)), learnt
