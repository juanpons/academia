"""An `inputSchema` read as JSON Schema, with the standard library alone: what keeps a value from
being one that it accepts.

Only the keywords below are read. One that is not known is an `Unread`, never passed over: it might
refuse what the test would take as accepted. Annotations, which refuse nothing, are passed over.
"""
import math
import re

ANNOTATIONS = {"$schema", "$id", "$comment", "$defs", "definitions", "title", "description", "default", "examples",
               "deprecated", "readOnly", "writeOnly", "format"}
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


class Unread(AssertionError):
    """A schema the test cannot judge by."""


def is_a(value, kind):
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return kind == "number" or (math.isfinite(value) and value == int(value))
    if kind not in TYPES:
        raise Unread(f"the schema gives the type {kind!r}")
    return isinstance(value, TYPES[kind])


def same(a, b):
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def target(root, ref):
    """What `ref`, `#` or `#/...`, refers to in the whole schema."""
    if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
        raise Unread(f"the schema refers to {ref!r}")
    at = root
    for key in ref.split("/")[1:]:
        key = key.replace("~1", "/").replace("~0", "~")
        if not isinstance(at, dict) or key not in at:
            raise Unread(f"the schema refers to {ref!r}, which it does not hold")
        at = at[key]
    return at


def problems(schema, value, root=None, at="the arguments"):
    """Why `schema` refuses `value`: [] where it accepts it."""
    root = schema if root is None else root
    if isinstance(schema, bool):
        return [] if schema else [f"{at} may hold nothing"]
    if not isinstance(schema, dict):
        raise Unread(f"a schema is {schema!r}")

    def judged(inner, v=value, where=at):
        return problems(inner, v, root, where)

    out = []
    for key, want in schema.items():
        if key in ANNOTATIONS:
            continue
        if key == "type":
            # Each type is looked up, so that one that is unknown is never hidden by one that fits.
            if not any([is_a(value, kind) for kind in (want if isinstance(want, list) else [want])]):
                out.append(f"{at} is no {want}")
        elif key == "enum":
            out += [] if any(same(value, w) for w in want) else [f"{at} is none of {want}"]
        elif key == "const":
            out += [] if same(value, want) else [f"{at} is not {want!r}"]
        elif key == "$ref":
            out += judged(target(root, want))
        elif key == "allOf":
            out += [p for s in want for p in judged(s)]
        elif key == "anyOf":
            out += [] if not all([judged(s) for s in want]) else [f"{at} is none of the {len(want)} it may be"]
        elif key == "oneOf":
            n = sum(not judged(s) for s in want)
            out += [] if n == 1 else [f"{at} is {n} of the {len(want)} of which it may be one"]
        elif key == "not":
            out += [] if judged(want) else [f"{at} is what it may not be"]
        elif key == "required":
            if isinstance(value, dict):
                out += [f"{at} has no {name}" for name in want if name not in value]
        elif key == "properties":
            if isinstance(value, dict):
                out += [p for n, s in want.items() if n in value for p in judged(s, value[n], f"{at}.{n}")]
        elif key == "additionalProperties":
            if "patternProperties" in schema:
                raise Unread("the schema gives patternProperties")
            if isinstance(value, dict):
                out += [p for n in value if n not in schema.get("properties", {})
                        for p in judged(want, value[n], f"{at}.{n}")]
        elif key == "items":
            if "prefixItems" in schema:
                raise Unread("the schema gives prefixItems")
            if isinstance(value, list):
                out += [p for i, v in enumerate(value) for p in judged(want, v, f"{at}[{i}]")]
        elif key in ("minItems", "maxItems", "minLength", "maxLength"):
            if isinstance(value, list if key.endswith("Items") else str):
                if len(value) < want if key.startswith("min") else len(value) > want:
                    out.append(f"{at} has {len(value)}, and its {key} is {want}")
        elif key in ("minimum", "maximum"):
            if is_a(value, "number") and (value < want if key == "minimum" else value > want):
                out.append(f"{at} is {value}, and its {key} is {want}")
        elif key == "pattern":
            if isinstance(value, str) and not re.search(want, value):
                out.append(f"{at} does not match {want}")
        else:
            raise Unread(f"the test does not read the schema's keyword {key!r}")
    return out
