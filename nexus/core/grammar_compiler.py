"""Recursive JSON Schema & GBNF grammar compiler with incremental token masking.

Provides:
  - ``RecursiveJsonSchemaCompiler``: compiles JSON Schema (``type``, nested
    ``properties``, ``required``, ``additionalProperties``, ``enum``, ``const``,
    ``items``, ``anyOf``, ``oneOf``, ``$ref``/``$defs`` with cycle & depth
    guards, strict RFC 8259 string escapes, numbers, booleans, null, and
    whitespace) into a bounded pushdown matcher.
  - ``GbnfGrammarCompiler``: compiles GBNF rules (literals, char classes,
    negated classes, ``.``, sequences, alternations ``|``, quantifiers
    ``*``/``+``/``?``, grouping ``(...)``, non-terminal references with
    recursion depth limit) into a Thompson-style bounded NFA pushdown matcher.
  - ``IncrementalGrammarEngine``: incremental character-level pushdown driver
    with cached per-tokenizer vocab prefix validation, ``uint64`` packed token
    masks, and ``-np.inf`` logit masking (calling native
    ``nexus_grammar_fsm_mask_logits_f32`` when provided and valid, NumPy
    fallback otherwise).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import re
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_MAX_DEPTH = 32
DEFAULT_MAX_SCHEMA_BYTES = 256 * 1024
DEFAULT_MAX_GRAMMAR_BYTES = 256 * 1024
DEFAULT_MAX_RULES = 512
DEFAULT_MAX_NODES = 8192
DEFAULT_MAX_FRONTIER_STATES = 256
DEFAULT_MAX_KEY_CHARS = 4096
DEFAULT_MAX_EXTRA_KEYS = 256
DEFAULT_MAX_CACHED_MASKS = 512
DEFAULT_MAX_ENUM_ITEMS = 1024

_JSON_WS = frozenset((" ", "\t", "\n", "\r"))
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_DIGITS = frozenset("0123456789")
_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_VALID_JSON_TYPES = frozenset(("object", "array", "string", "integer", "number", "boolean", "null"))
_NUM_CHARS = frozenset("0123456789-+.eE")
_SENTINEL_EOF = ""

# Frame tags for the recursive JSON Schema pushdown automaton.
_F_VAL = 0
_F_OBJ = 1
_F_ARR = 2
_F_STR = 3
_F_NUM = 4
_F_LIT = 5
_F_STR_ENUM = 6
_F_NUM_ENUM = 7
_F_ONEOF = 8
_F_END = 9

# Object phases.
_OBJ_START = 0
_OBJ_FIRST_OR_END = 1
_OBJ_KEY = 2
_OBJ_COLON = 3
_OBJ_AFTER_VAL = 4
_OBJ_NEXT_KEY = 5

# Array phases.
_ARR_START = 0
_ARR_FIRST_OR_END = 1
_ARR_AFTER_VAL = 2
_ARR_NEXT_ITEM = 3

# String phases.
_STR_OPEN = 0
_STR_BODY = 1
_STR_ESC = 2
_STR_U1 = 3
_STR_U2 = 4
_STR_U3 = 5
_STR_U4 = 6

# Number phases.
_NUM_START = 0
_NUM_AFTER_NEG = 1
_NUM_ZERO = 2
_NUM_INT = 3
_NUM_DOT = 4
_NUM_FRAC = 5
_NUM_EXP = 6
_NUM_EXP_SIGN = 7
_NUM_EXP_DIG = 8
_NUM_COMPLETE_PHASES = frozenset((_NUM_ZERO, _NUM_INT, _NUM_FRAC, _NUM_EXP_DIG))

# Schema node kinds.
_SN_ANY = 0
_SN_NEVER = 1
_SN_TYPES = 2
_SN_OBJECT = 3
_SN_ARRAY = 4
_SN_STRING = 5
_SN_NUMBER = 6
_SN_BOOLEAN = 7
_SN_NULL = 8
_SN_ENUM = 9
_SN_ANYOF = 10
_SN_ONEOF = 11
_SN_REF = 12


class GrammarCompilationError(ValueError):
    """Raised when a JSON Schema or GBNF grammar is syntactically or semantically invalid."""


class GrammarLimitError(GrammarCompilationError):
    """Raised when a schema/grammar exceeds size, depth, node, or recursion limits."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _json_values_equal(a: Any, b: Any) -> bool:
    """JSON Schema equality where booleans never equal integers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return False
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_json_values_equal(a[k], b[k]) for k in a)
    return a == b


def _unescape_json_pointer(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _parse_json_number_exact(raw: str) -> int | float | None:
    try:
        val = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def _canonical_json_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class _ObjectSchemaNode:
    prop_names: tuple[str, ...]
    prop_ids: tuple[int, ...]
    prop_index: Mapping[str, int]
    required_mask: int
    additional_mode: str  # "true", "false", or "schema"
    additional_id: int


@dataclass(frozen=True)
class _ArraySchemaNode:
    items_mode: str  # "true", "false", or "schema"
    items_id: int


@dataclass(frozen=True)
class _EnumSchemaNode:
    strings: tuple[str, ...]
    numbers: tuple[int | float, ...]
    has_true: bool
    has_false: bool
    has_null: bool
    composite_ids: tuple[int, ...]


@dataclass(frozen=True)
class _SchemaNode:
    kind: int
    data: Any = None


class _CompiledJsonProgram:
    """Immutable compiled representation produced by ``RecursiveJsonSchemaCompiler``."""

    def __init__(
        self,
        *,
        nodes: tuple[_SchemaNode, ...],
        root_id: int,
        schema_hash: str,
        schema_type: str,
        required_keys: tuple[str, ...],
        properties: tuple[str, ...],
        max_depth: int,
        max_frontier_states: int,
        max_key_chars: int = DEFAULT_MAX_KEY_CHARS,
        max_extra_keys: int = DEFAULT_MAX_EXTRA_KEYS,
    ) -> None:
        self.mode = "json_schema"
        self.nodes = nodes
        self.root_id = root_id
        self.schema_hash = schema_hash
        self.schema_type = schema_type
        self.required_keys = required_keys
        self.properties = properties
        self.max_depth = max_depth
        self.max_frontier_states = max_frontier_states
        self.max_key_chars = max_key_chars
        self.max_extra_keys = max_extra_keys

    def new_matcher(self) -> "_JsonPushdownMatcher":
        return _JsonPushdownMatcher(self)


def _step_string_phase(phase: int, ch: str) -> int | None:
    """Advance pure string syntax phase; returns -1 on closing quote, None on reject."""
    if phase == _STR_OPEN:
        return _STR_BODY if ch == '"' else None
    if phase == _STR_BODY:
        if ch == '"':
            return -1
        if ch == "\\":
            return _STR_ESC
        return _STR_BODY if ord(ch) >= 0x20 else None
    if phase == _STR_ESC:
        if ch in _SIMPLE_ESCAPES:
            return _STR_BODY
        if ch == "u":
            return _STR_U1
        return None
    if _STR_U1 <= phase <= _STR_U4:
        if ch not in _HEX_CHARS:
            return None
        return _STR_BODY if phase == _STR_U4 else phase + 1
    return None


def _step_decoded_string(
    phase: int,
    decoded_buf: str,
    hex_buf: str,
    ch: str,
    *,
    max_chars: int,
) -> tuple[int, str, str] | None:
    """Advance JSON string while decoding escapes into ``decoded_buf``; phase=-1 on close."""
    if phase == _STR_OPEN:
        return (_STR_BODY, "", "") if ch == '"' else None
    if phase == _STR_BODY:
        if ch == '"':
            return (-1, decoded_buf, "")
        if ch == "\\":
            return (_STR_ESC, decoded_buf, "")
        if ord(ch) < 0x20:
            return None
        if len(decoded_buf) >= max_chars:
            return None
        return (_STR_BODY, decoded_buf + ch, "")
    if phase == _STR_ESC:
        mapped = _SIMPLE_ESCAPES.get(ch)
        if mapped is not None:
            if len(decoded_buf) >= max_chars:
                return None
            return (_STR_BODY, decoded_buf + mapped, "")
        if ch == "u":
            return (_STR_U1, decoded_buf, "")
        return None
    if _STR_U1 <= phase <= _STR_U4:
        if ch not in _HEX_CHARS:
            return None
        new_hex = hex_buf + ch
        if phase < _STR_U4:
            return (phase + 1, decoded_buf, new_hex)
        if len(decoded_buf) >= max_chars:
            return None
        code = int(new_hex, 16)
        return (_STR_BODY, decoded_buf + chr(code), "")
    return None


def _step_number_phase(phase: int, ch: str, *, is_int: bool) -> tuple[str, int]:
    """Return ('consume', next_phase), ('exit', -1), or ('reject', -1)."""
    if phase == _NUM_START:
        if ch == "-":
            return ("consume", _NUM_AFTER_NEG)
        if ch == "0":
            return ("consume", _NUM_ZERO)
        if "1" <= ch <= "9":
            return ("consume", _NUM_INT)
        return ("reject", -1)
    if phase == _NUM_AFTER_NEG:
        if ch == "0":
            return ("consume", _NUM_ZERO)
        if "1" <= ch <= "9":
            return ("consume", _NUM_INT)
        return ("reject", -1)
    if phase == _NUM_ZERO:
        if not is_int and ch == ".":
            return ("consume", _NUM_DOT)
        if not is_int and (ch == "e" or ch == "E"):
            return ("consume", _NUM_EXP)
        return ("exit", -1)
    if phase == _NUM_INT:
        if ch in _DIGITS:
            return ("consume", _NUM_INT)
        if not is_int and ch == ".":
            return ("consume", _NUM_DOT)
        if not is_int and (ch == "e" or ch == "E"):
            return ("consume", _NUM_EXP)
        return ("exit", -1)
    if phase == _NUM_DOT:
        return ("consume", _NUM_FRAC) if ch in _DIGITS else ("reject", -1)
    if phase == _NUM_FRAC:
        if ch in _DIGITS:
            return ("consume", _NUM_FRAC)
        if ch == "e" or ch == "E":
            return ("consume", _NUM_EXP)
        return ("exit", -1)
    if phase == _NUM_EXP:
        if ch == "+" or ch == "-":
            return ("consume", _NUM_EXP_SIGN)
        if ch in _DIGITS:
            return ("consume", _NUM_EXP_DIG)
        return ("reject", -1)
    if phase == _NUM_EXP_SIGN:
        return ("consume", _NUM_EXP_DIG) if ch in _DIGITS else ("reject", -1)
    if phase == _NUM_EXP_DIG:
        if ch in _DIGITS:
            return ("consume", _NUM_EXP_DIG)
        return ("exit", -1)
    return ("reject", -1)


def _num_enum_prefix_feasible(raw_buf: str, allowed: tuple[int | float, ...], is_int_only: bool) -> bool:
    """Quickly reject numeric prefixes that cannot match any allowed enum number."""
    if not raw_buf or raw_buf == "-":
        return any((float(v) < 0.0) if raw_buf == "-" else True for v in allowed)
    # If exact integer form without dot/exp, check string prefix against integer renderings
    # while staying permissive for scientific-notation equivalents like "1e0" matching 1.0.
    if "." in raw_buf or "e" in raw_buf or "E" in raw_buf:
        if is_int_only:
            return False
        # Still check sign consistency
        if raw_buf.startswith("-"):
            return any(float(v) <= 0.0 for v in allowed)
        return any(float(v) >= 0.0 for v in allowed)
    if raw_buf.startswith("-"):
        neg_vals = [v for v in allowed if float(v) <= 0.0]
        if not neg_vals:
            return False
        # Allow any integer prefix that is a prefix of some str(int_val) or integer part of float.
        return any(
            str(v).startswith(raw_buf)
            or (isinstance(v, float) and (f"{v:f}".startswith(raw_buf) or (v == 0.0 and raw_buf in ("-0",))))
            for v in neg_vals
        )
    pos_vals = [v for v in allowed if float(v) >= 0.0]
    if not pos_vals:
        return False
    return any(
        str(v).startswith(raw_buf) or (isinstance(v, float) and f"{v:f}".startswith(raw_buf))
        for v in pos_vals
    )


class _JsonPushdownMatcher:
    """Bounded-frontier incremental pushdown matcher for compiled JSON Schemas."""

    def __init__(self, program: _CompiledJsonProgram) -> None:
        self._prog = program
        self._nodes = program.nodes
        self._max_depth = program.max_depth
        self._max_frontier = program.max_frontier_states
        self._max_key_chars = program.max_key_chars
        self._max_extra_keys = program.max_extra_keys
        self._init_frontier: frozenset[tuple[Any, ...]] = frozenset({((_F_VAL, program.root_id, 0),)})
        self._frontier: frozenset[tuple[Any, ...]] = self._init_frontier
        self._text_buf: list[str] = []

    def reset(self) -> None:
        self._frontier = self._init_frontier
        self._text_buf = []

    def clone(self) -> "_JsonPushdownMatcher":
        dup = _JsonPushdownMatcher.__new__(_JsonPushdownMatcher)
        dup._prog = self._prog
        dup._nodes = self._nodes
        dup._max_depth = self._max_depth
        dup._max_frontier = self._max_frontier
        dup._max_key_chars = self._max_key_chars
        dup._max_extra_keys = self._max_extra_keys
        dup._init_frontier = self._init_frontier
        dup._frontier = self._frontier
        dup._text_buf = []
        return dup

    def _stack_is_complete(self, stack: tuple[Any, ...]) -> bool:
        if not stack:
            return True
        if len(stack) == 1:
            top = stack[0]
            tag = top[0]
            if tag == _F_NUM:
                return top[2] in _NUM_COMPLETE_PHASES
            if tag == _F_NUM_ENUM:
                if top[2] not in _NUM_COMPLETE_PHASES:
                    return False
                val = _parse_json_number_exact(top[3])
                return val is not None and any(_json_values_equal(val, a) for a in top[1])
            if tag == _F_END:
                return True
            if tag == _F_ONEOF:
                branches: tuple[frozenset[tuple[Any, ...]], ...] = top[1]
                return sum(1 for b in branches if any(self._stack_is_complete(st) for st in b)) == 1
        if len(stack) == 2 and stack[1][0] == _F_END:
            return self._stack_is_complete((stack[0],))
        return False

    def is_complete(self) -> bool:
        return any(self._stack_is_complete(st) for st in self._frontier)

    def is_dead(self) -> bool:
        return len(self._frontier) == 0

    def state_key(self) -> Any:
        return self._frontier

    def _expand_value(self, schema_id: int, depth: int, rest: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        """Expand a schema node into concrete initial value frames."""
        out: list[tuple[Any, ...]] = []
        pending: list[tuple[int, int]] = [(schema_id, depth)]
        seen_refs: set[tuple[int, int]] = set()
        while pending:
            sid, dep = pending.pop()
            if dep > self._max_depth:
                continue
            if (sid, dep) in seen_refs:
                continue
            seen_refs.add((sid, dep))
            node = self._nodes[sid]
            kind = node.kind
            if kind == _SN_REF:
                if dep < self._max_depth:
                    pending.append((int(node.data), dep + 1))
            elif kind == _SN_NEVER:
                continue
            elif kind == _SN_ANYOF:
                for sub_id in node.data:
                    pending.append((int(sub_id), dep))
            elif kind == _SN_ONEOF:
                branches: list[frozenset[tuple[Any, ...]]] = []
                for sub_id in node.data:
                    b_states = self._expand_value(int(sub_id), dep, ())
                    branches.append(frozenset(b_states))
                if branches:
                    out.append(((_F_ONEOF, tuple(branches)),) + rest)
            else:
                out.append(((_F_VAL, sid, dep),) + rest)
            if len(out) >= self._max_frontier:
                break
        return out

    def _dispatch_value_char(
        self,
        sid: int,
        depth: int,
        rest: tuple[Any, ...],
        ch: str,
    ) -> list[tuple[Any, ...]]:
        if ch in _JSON_WS:
            return [((_F_VAL, sid, depth),) + rest]
        if sid < 0:
            return self._dispatch_any_type(ch, depth, rest, allow_types=_VALID_JSON_TYPES, obj_id=-1, arr_id=-1)
        node = self._nodes[sid]
        kind = node.kind
        if kind == _SN_NEVER:
            return []
        if kind == _SN_REF:
            if depth >= self._max_depth:
                return []
            return self._dispatch_value_char(int(node.data), depth + 1, rest, ch)
        if kind == _SN_ANYOF:
            out: list[tuple[Any, ...]] = []
            for sub_id in node.data:
                out.extend(self._dispatch_value_char(int(sub_id), depth, rest, ch))
                if len(out) >= self._max_frontier:
                    break
            return out
        if kind == _SN_ONEOF:
            # Delegate to synchronized _F_ONEOF frame immediately using (_F_END,) sentinel per branch.
            branches = tuple(frozenset({((_F_VAL, int(sub_id), depth), (_F_END,))}) for sub_id in node.data)
            return self._step_stack(((_F_ONEOF, branches),) + rest, ch)
        if kind == _SN_ANY:
            return self._dispatch_any_type(ch, depth, rest, allow_types=_VALID_JSON_TYPES, obj_id=-1, arr_id=-1)
        if kind == _SN_TYPES:
            return self._dispatch_any_type(ch, depth, rest, allow_types=node.data, obj_id=-1, arr_id=-1)
        if kind == _SN_OBJECT:
            if ch != "{" or depth >= self._max_depth:
                return []
            return [((_F_OBJ, sid, depth + 1, _OBJ_FIRST_OR_END, 0, frozenset(), "", "", _STR_OPEN, -1),) + rest]
        if kind == _SN_ARRAY:
            if ch != "[" or depth >= self._max_depth:
                return []
            return [((_F_ARR, sid, depth + 1, _ARR_FIRST_OR_END),) + rest]
        if kind == _SN_STRING:
            return [((_F_STR, _STR_BODY),) + rest] if ch == '"' else []
        if kind == _SN_NUMBER:
            is_int = bool(node.data)
            action, np_phase = _step_number_phase(_NUM_START, ch, is_int=is_int)
            return [((_F_NUM, is_int, np_phase),) + rest] if action == "consume" else []
        if kind == _SN_BOOLEAN:
            if ch == "t":
                return [((_F_LIT, "true", 1),) + rest]
            if ch == "f":
                return [((_F_LIT, "false", 1),) + rest]
            return []
        if kind == _SN_NULL:
            return [((_F_LIT, "null", 1),) + rest] if ch == "n" else []
        if kind == _SN_ENUM:
            en: _EnumSchemaNode = node.data
            out = []
            if ch == '"' and en.strings:
                out.append(((_F_STR_ENUM, en.strings, _STR_BODY, "", ""),) + rest)
            if en.numbers and ch in _NUM_CHARS:
                is_int_only = all(isinstance(v, int) and not isinstance(v, bool) for v in en.numbers)
                action, np_phase = _step_number_phase(_NUM_START, ch, is_int=is_int_only)
                if action == "consume" and _num_enum_prefix_feasible(ch, en.numbers, is_int_only):
                    out.append(((_F_NUM_ENUM, en.numbers, np_phase, ch, is_int_only),) + rest)
            if ch == "t" and en.has_true:
                out.append(((_F_LIT, "true", 1),) + rest)
            if ch == "f" and en.has_false:
                out.append(((_F_LIT, "false", 1),) + rest)
            if ch == "n" and en.has_null:
                out.append(((_F_LIT, "null", 1),) + rest)
            for cid in en.composite_ids:
                out.extend(self._dispatch_value_char(cid, depth, rest, ch))
                if len(out) >= self._max_frontier:
                    break
            return out
        return []

    def _dispatch_any_type(
        self,
        ch: str,
        depth: int,
        rest: tuple[Any, ...],
        *,
        allow_types: frozenset[str],
        obj_id: int,
        arr_id: int,
    ) -> list[tuple[Any, ...]]:
        if ch == "{" and "object" in allow_types:
            if depth >= self._max_depth:
                return []
            return [((_F_OBJ, obj_id, depth + 1, _OBJ_FIRST_OR_END, 0, frozenset(), "", "", _STR_OPEN, -1),) + rest]
        if ch == "[" and "array" in allow_types:
            if depth >= self._max_depth:
                return []
            return [((_F_ARR, arr_id, depth + 1, _ARR_FIRST_OR_END),) + rest]
        if ch == '"' and "string" in allow_types:
            return [((_F_STR, _STR_BODY),) + rest]
        if ch in _NUM_CHARS and ("number" in allow_types or "integer" in allow_types):
            is_int = "number" not in allow_types
            action, np_phase = _step_number_phase(_NUM_START, ch, is_int=is_int)
            return [((_F_NUM, is_int, np_phase),) + rest] if action == "consume" else []
        if "boolean" in allow_types:
            if ch == "t":
                return [((_F_LIT, "true", 1),) + rest]
            if ch == "f":
                return [((_F_LIT, "false", 1),) + rest]
        if ch == "n" and "null" in allow_types:
            return [((_F_LIT, "null", 1),) + rest]
        return []

    def _step_stack(self, stack: tuple[Any, ...], ch: str) -> list[tuple[Any, ...]]:
        if not stack:
            return [()] if ch in _JSON_WS else []
        top = stack[0]
        rest = stack[1:]
        tag = top[0]

        if tag == _F_VAL:
            return self._dispatch_value_char(top[1], top[2], rest, ch)

        if tag == _F_STR:
            nxt = _step_string_phase(top[1], ch)
            if nxt is None:
                return []
            if nxt == -1:
                return [rest]
            return [((_F_STR, nxt),) + rest]

        if tag == _F_LIT:
            target: str = top[1]
            idx: int = top[2]
            if ch != target[idx]:
                return []
            if idx + 1 == len(target):
                return [rest]
            return [((_F_LIT, target, idx + 1),) + rest]

        if tag == _F_END:
            # Sentinel reached only inside _F_ONEOF; receiving a char here signals value already ended.
            return [rest]

        if tag == _F_NUM:
            action, np_phase = _step_number_phase(top[2], ch, is_int=top[1])
            if action == "consume":
                return [((_F_NUM, top[1], np_phase),) + rest]
            if action == "exit":
                return self._dispatch_special_val_or_step(rest, ch)
            return []

        if tag == _F_STR_ENUM:
            allowed: tuple[str, ...] = top[1]
            res = _step_decoded_string(top[2], top[3], top[4], ch, max_chars=self._max_key_chars)
            if res is None:
                return []
            nxt_phase, buf, hex_buf = res
            if nxt_phase == -1:
                return [rest] if buf in allowed else []
            if nxt_phase == _STR_BODY and not any(s.startswith(buf) for s in allowed):
                return []
            return [((_F_STR_ENUM, allowed, nxt_phase, buf, hex_buf),) + rest]

        if tag == _F_NUM_ENUM:
            allowed_nums: tuple[int | float, ...] = top[1]
            phase_n: int = top[2]
            raw_buf: str = top[3]
            is_int_only: bool = top[4]
            action, np_phase = _step_number_phase(phase_n, ch, is_int=is_int_only)
            if action == "consume":
                new_buf = raw_buf + ch
                if len(new_buf) > 128:
                    return []
                if not _num_enum_prefix_feasible(new_buf, allowed_nums, is_int_only):
                    return []
                return [((_F_NUM_ENUM, allowed_nums, np_phase, new_buf, is_int_only),) + rest]
            if action == "exit":
                val = _parse_json_number_exact(raw_buf)
                if val is None or not any(_json_values_equal(val, a) for a in allowed_nums):
                    return []
                return self._dispatch_special_val_or_step(rest, ch)
            return []

        if tag == _F_OBJ:
            return self._step_object(top, rest, ch)

        if tag == _F_ARR:
            return self._step_array(top, rest, ch)

        if tag == _F_ONEOF:
            branches: tuple[frozenset[tuple[Any, ...]], ...] = top[1]
            continuing: list[frozenset[tuple[Any, ...]]] = []
            exited_branches = 0
            any_alive = False
            for b in branches:
                if not b:
                    continuing.append(frozenset())
                    continue
                next_b: set[tuple[Any, ...]] = set()
                branch_exited = False
                for st in b:
                    if not st:
                        branch_exited = True
                        continue
                    for nst in self._dispatch_special_val_or_step(st, ch):
                        if not nst:
                            branch_exited = True
                        else:
                            next_b.add(nst)
                            if len(next_b) >= self._max_frontier:
                                break
                    if len(next_b) >= self._max_frontier:
                        break
                if branch_exited:
                    exited_branches += 1
                if next_b:
                    any_alive = True
                continuing.append(frozenset(next_b))
            out: list[tuple[Any, ...]] = []
            if any_alive:
                out.append(((_F_ONEOF, tuple(continuing)),) + rest)
            if exited_branches == 1:
                out.extend(self._dispatch_special_val_or_step(rest, ch))
            return out

        return []

    def _step_object(self, top: tuple[Any, ...], rest: tuple[Any, ...], ch: str) -> list[tuple[Any, ...]]:
        _tag, sid, depth, phase, seen_mask, seen_extra, key_buf, hex_buf, kphase, val_sid = top
        obj_node: _ObjectSchemaNode | None = self._nodes[sid].data if sid >= 0 else None

        if phase == _OBJ_FIRST_OR_END:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch == "}":
                if obj_node is not None and (seen_mask & obj_node.required_mask) != obj_node.required_mask:
                    return []
                return [rest]
            if ch == '"':
                return [((_F_OBJ, sid, depth, _OBJ_KEY, seen_mask, seen_extra, "", "", _STR_BODY, -1),) + rest]
            return []

        if phase == _OBJ_NEXT_KEY:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch == '"':
                return [((_F_OBJ, sid, depth, _OBJ_KEY, seen_mask, seen_extra, "", "", _STR_BODY, -1),) + rest]
            return []

        if phase == _OBJ_KEY:
            res = _step_decoded_string(kphase, key_buf, hex_buf, ch, max_chars=self._max_key_chars)
            if res is None:
                return []
            nxt_kp, new_key, new_hex = res
            if nxt_kp == -1:
                if obj_node is None:
                    if new_key in seen_extra or len(seen_extra) >= self._max_extra_keys:
                        return []
                    new_extra = seen_extra | {new_key}
                    return [((_F_OBJ, sid, depth, _OBJ_COLON, seen_mask, new_extra, "", "", _STR_OPEN, -2),) + rest]
                pidx = obj_node.prop_index.get(new_key)
                if pidx is not None:
                    bit = 1 << pidx
                    if seen_mask & bit:
                        return []
                    next_val_sid = obj_node.prop_ids[pidx]
                    return [
                        ((_F_OBJ, sid, depth, _OBJ_COLON, seen_mask | bit, seen_extra, "", "", _STR_OPEN, next_val_sid),)
                        + rest
                    ]
                if obj_node.additional_mode == "false":
                    return []
                if new_key in seen_extra or len(seen_extra) >= self._max_extra_keys:
                    return []
                new_extra = seen_extra | {new_key}
                next_val_sid = -2 if obj_node.additional_mode == "true" else obj_node.additional_id
                return [
                    ((_F_OBJ, sid, depth, _OBJ_COLON, seen_mask, new_extra, "", "", _STR_OPEN, next_val_sid),) + rest
                ]
            # Early prefix pruning when additionalProperties is strictly false.
            if (
                nxt_kp == _STR_BODY
                and obj_node is not None
                and obj_node.additional_mode == "false"
            ):
                if not any(
                    not (seen_mask & (1 << i)) and pname.startswith(new_key)
                    for i, pname in enumerate(obj_node.prop_names)
                ):
                    return []
            return [((_F_OBJ, sid, depth, _OBJ_KEY, seen_mask, seen_extra, new_key, new_hex, nxt_kp, -1),) + rest]

        if phase == _OBJ_COLON:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch != ":":
                return []
            after_frame = (_F_OBJ, sid, depth, _OBJ_AFTER_VAL, seen_mask, seen_extra, "", "", _STR_OPEN, -1)
            val_frame_sid = val_sid
            if val_frame_sid == -2:
                return [((_F_VAL, -1, depth), after_frame) + rest]
            return [((_F_VAL, val_frame_sid, depth), after_frame) + rest]

        if phase == _OBJ_AFTER_VAL:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch == ",":
                return [((_F_OBJ, sid, depth, _OBJ_NEXT_KEY, seen_mask, seen_extra, "", "", _STR_OPEN, -1),) + rest]
            if ch == "}":
                if obj_node is not None and (seen_mask & obj_node.required_mask) != obj_node.required_mask:
                    return []
                return [rest]
            return []

        return []

    def _step_array(self, top: tuple[Any, ...], rest: tuple[Any, ...], ch: str) -> list[tuple[Any, ...]]:
        _tag, sid, depth, phase = top
        arr_node: _ArraySchemaNode | None = self._nodes[sid].data if sid >= 0 else None

        if phase == _ARR_FIRST_OR_END:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch == "]":
                return [rest]
            if arr_node is not None and arr_node.items_mode == "false":
                return []
            item_sid = -1 if (arr_node is None or arr_node.items_mode == "true") else arr_node.items_id
            after_frame = (_F_ARR, sid, depth, _ARR_AFTER_VAL)
            return self._dispatch_value_char(item_sid, depth, (after_frame,) + rest, ch)

        if phase == _ARR_AFTER_VAL:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if ch == ",":
                return [((_F_ARR, sid, depth, _ARR_NEXT_ITEM),) + rest]
            if ch == "]":
                return [rest]
            return []

        if phase == _ARR_NEXT_ITEM:
            if ch in _JSON_WS:
                return [(top,) + rest]
            if arr_node is not None and arr_node.items_mode == "false":
                return []
            item_sid = -1 if (arr_node is None or arr_node.items_mode == "true") else arr_node.items_id
            after_frame = (_F_ARR, sid, depth, _ARR_AFTER_VAL)
            return self._dispatch_value_char(item_sid, depth, (after_frame,) + rest, ch)

        return []

    def _step_frontier_char(self, frontier: frozenset[tuple[Any, ...]], ch: str) -> frozenset[tuple[Any, ...]]:
        next_set: set[tuple[Any, ...]] = set()
        for stack in frontier:
            if not stack:
                if ch in _JSON_WS:
                    next_set.add(())
                continue
            top = stack[0]
            if top[0] == _F_VAL and top[1] == -1:
                # Special wildcard ANY node for untyped object/array values.
                if ch in _JSON_WS:
                    next_set.add(stack)
                else:
                    for nst in self._dispatch_any_type(
                        ch, top[2], stack[1:], allow_types=_VALID_JSON_TYPES, obj_id=-1, arr_id=-1
                    ):
                        next_set.add(nst)
                        if len(next_set) >= self._max_frontier:
                            return frozenset(next_set)
                continue
            for nst in self._step_stack(stack, ch):
                next_set.add(nst)
                if len(next_set) >= self._max_frontier:
                    return frozenset(next_set)
        return frozenset(next_set)

    def _dispatch_special_val_or_step(self, stack: tuple[Any, ...], ch: str) -> list[tuple[Any, ...]]:
        if stack and stack[0][0] == _F_VAL and stack[0][1] == -1:
            if ch in _JSON_WS:
                return [stack]
            return self._dispatch_any_type(
                ch, stack[0][2], stack[1:], allow_types=_VALID_JSON_TYPES, obj_id=-1, arr_id=-1
            )
        return self._step_stack(stack, ch)

    def accept_char(self, ch: str) -> bool:
        if len(ch) != 1 or not self._frontier:
            return False
        nxt = self._step_frontier_char(self._frontier, ch)
        if not nxt:
            return False
        self._frontier = nxt
        return True

    def accept_text(self, piece: str) -> bool:
        if not piece:
            return bool(self._frontier)
        cur = self._frontier
        for ch in piece:
            cur = self._step_frontier_char(cur, ch)
            if not cur:
                return False
        self._frontier = cur
        return True

    def can_accept_text(self, piece: str) -> bool:
        if not piece:
            return bool(self._frontier)
        cur = self._frontier
        for ch in piece:
            cur = self._step_frontier_char(cur, ch)
            if not cur:
                return False
        return True

    def allowed_first_chars(self) -> frozenset[str] | None:
        """Return exact finite set of valid next chars, or ``None`` if wide/unbounded."""
        chars: set[str] = set()
        for stack in self._frontier:
            if not stack:
                chars.update(_JSON_WS)
                continue
            top = stack[0]
            tag = top[0]
            if tag == _F_STR:
                if top[1] == _STR_BODY or top[1] == _STR_ESC:
                    return None
                if top[1] == _STR_OPEN:
                    chars.add('"')
                else:
                    chars.update(_HEX_CHARS)
            elif tag == _F_OBJ and top[3] == _OBJ_KEY:
                return None
            elif tag == _F_STR_ENUM:
                return None
            elif tag == _F_VAL:
                if top[1] == -1:
                    chars.update(_JSON_WS)
                    chars.update('{["-0123456789tfn')
                else:
                    sub = self._first_chars_for_schema(top[1])
                    if sub is None:
                        return None
                    chars.update(sub)
            elif tag == _F_LIT:
                chars.add(top[1][top[2]])
            elif tag == _F_NUM:
                chars.update(_JSON_WS)
                chars.update(_NUM_CHARS)
                chars.update(",}]")
                # Numbers may re-dispatch any parent char; return None only when parent is complex.
                if stack[1:]:
                    return None
            elif tag == _F_NUM_ENUM:
                return None
            elif tag == _F_OBJ:
                chars.update(_JSON_WS)
                if top[3] == _OBJ_FIRST_OR_END:
                    chars.update('"}')
                elif top[3] == _OBJ_NEXT_KEY:
                    chars.add('"')
                elif top[3] == _OBJ_COLON:
                    chars.add(":")
                elif top[3] == _OBJ_AFTER_VAL:
                    chars.update(",}")
            elif tag == _F_ARR:
                if top[3] in (_ARR_FIRST_OR_END, _ARR_NEXT_ITEM):
                    return None
                chars.update(_JSON_WS)
                chars.update(",]")
            elif tag == _F_ONEOF:
                return None
            else:
                return None
        return frozenset(chars)

    def _first_chars_for_schema(self, schema_id: int, _seen: set[int] | None = None) -> set[str] | None:
        if schema_id < 0:
            return set(_JSON_WS) | set('{["-0123456789tfn')
        seen = _seen if _seen is not None else set()
        if schema_id in seen:
            return set()
        seen.add(schema_id)
        node = self._nodes[schema_id]
        k = node.kind
        out: set[str] = set(_JSON_WS)
        if k == _SN_NEVER:
            return set()
        if k == _SN_ANY:
            out.update('{["-0123456789tfn')
        elif k == _SN_REF:
            sub = self._first_chars_for_schema(int(node.data), seen)
            if sub is None:
                return None
            out.update(sub)
        elif k in (_SN_ANYOF, _SN_ONEOF):
            for sid in node.data:
                sub = self._first_chars_for_schema(int(sid), seen)
                if sub is None:
                    return None
                out.update(sub)
        elif k == _SN_OBJECT:
            out.add("{")
        elif k == _SN_ARRAY:
            out.add("[")
        elif k == _SN_STRING:
            out.add('"')
        elif k == _SN_NUMBER:
            out.update("-0123456789")
        elif k == _SN_BOOLEAN:
            out.update("tf")
        elif k == _SN_NULL:
            out.add("n")
        elif k == _SN_TYPES:
            ts = node.data
            if "object" in ts:
                out.add("{")
            if "array" in ts:
                out.add("[")
            if "string" in ts:
                out.add('"')
            if "number" in ts or "integer" in ts:
                out.update("-0123456789")
            if "boolean" in ts:
                out.update("tf")
            if "null" in ts:
                out.add("n")
        elif k == _SN_ENUM:
            en: _EnumSchemaNode = node.data
            if en.strings:
                out.add('"')
            if en.numbers:
                out.update("-0123456789")
            if en.has_true:
                out.add("t")
            if en.has_false:
                out.add("f")
            if en.has_null:
                out.add("n")
            for cid in en.composite_ids:
                sub = self._first_chars_for_schema(cid, seen)
                if sub is None:
                    return None
                out.update(sub)
        return out


class RecursiveJsonSchemaCompiler:
    """Compile arbitrary JSON Schemas (including ``$ref``/``$defs``) with DoS guards."""

    def __init__(
        self,
        *,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_schema_bytes: int = DEFAULT_MAX_SCHEMA_BYTES,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
        max_key_chars: int = DEFAULT_MAX_KEY_CHARS,
        max_extra_keys: int = DEFAULT_MAX_EXTRA_KEYS,
    ) -> None:
        if not _is_strict_int(max_depth) or max_depth < 1 or max_depth > 256:
            raise GrammarCompilationError(f"max_depth must be in [1, 256], got {max_depth!r}")
        if not _is_strict_int(max_schema_bytes) or max_schema_bytes < 16:
            raise GrammarCompilationError(f"max_schema_bytes must be >= 16, got {max_schema_bytes!r}")
        if not _is_strict_int(max_nodes) or max_nodes < 8:
            raise GrammarCompilationError(f"max_nodes must be >= 8, got {max_nodes!r}")
        self.max_depth = max_depth
        self.max_schema_bytes = max_schema_bytes
        self.max_nodes = max_nodes
        self.max_frontier_states = max_frontier_states
        self.max_key_chars = max_key_chars
        self.max_extra_keys = max_extra_keys

    def compile(self, schema: Mapping[str, Any] | bool | str) -> _CompiledJsonProgram:
        if isinstance(schema, str):
            raw_text = schema
            if len(raw_text.encode("utf-8")) > self.max_schema_bytes:
                raise GrammarLimitError(f"Schema exceeds max_schema_bytes ({self.max_schema_bytes})")
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise GrammarCompilationError(f"Invalid JSON schema string: {exc}") from exc
            root_schema: Any = parsed
        else:
            root_schema = schema
            try:
                raw_text = json.dumps(root_schema, sort_keys=True, separators=(",", ":"))
            except (TypeError, ValueError) as exc:
                raise GrammarCompilationError(f"Schema is not JSON-serializable: {exc}") from exc
            if len(raw_text.encode("utf-8")) > self.max_schema_bytes:
                raise GrammarLimitError(f"Schema exceeds max_schema_bytes ({self.max_schema_bytes})")

        if not isinstance(root_schema, (Mapping, bool)):
            raise GrammarCompilationError(f"Schema must be a mapping or bool, got {type(root_schema).__name__}")

        nodes: list[_SchemaNode] = []
        ref_slots: dict[str, int] = {}
        ref_resolving_stack: list[str] = []

        def _alloc(node: _SchemaNode) -> int:
            if len(nodes) >= self.max_nodes:
                raise GrammarLimitError(f"Schema node count exceeded max_nodes ({self.max_nodes})")
            idx = len(nodes)
            nodes.append(node)
            return idx

        def _resolve_pointer(ref: str) -> Any:
            if not isinstance(ref, str) or not ref.startswith("#"):
                raise GrammarCompilationError(f"Only local JSON Pointer $ref is permitted, got {ref!r}")
            if ref == "#":
                return root_schema
            if not ref.startswith("#/"):
                raise GrammarCompilationError(f"Invalid $ref JSON Pointer: {ref!r}")
            cur: Any = root_schema
            parts = ref[2:].split("/")
            if len(parts) > self.max_depth:
                raise GrammarLimitError(f"$ref pointer depth exceeds max_depth ({self.max_depth})")
            for raw_part in parts:
                key = _unescape_json_pointer(raw_part)
                if isinstance(cur, Mapping) and key in cur:
                    cur = cur[key]
                elif isinstance(cur, list):
                    try:
                        cur = cur[int(key)]
                    except (ValueError, IndexError) as exc:
                        raise GrammarCompilationError(f"Unresolvable $ref segment {raw_part!r} in {ref!r}") from exc
                else:
                    raise GrammarCompilationError(f"Unresolvable $ref {ref!r}")
            return cur

        def _compile_const_value(val: Any, depth: int) -> int:
            if depth > self.max_depth:
                raise GrammarLimitError(f"Schema nesting depth exceeded max_depth ({self.max_depth})")
            if val is None:
                return _alloc(_SchemaNode(_SN_NULL))
            if isinstance(val, bool):
                return _alloc(_SchemaNode(_SN_ENUM, _EnumSchemaNode((), (), val is True, val is False, False, ())))
            if isinstance(val, str):
                return _alloc(_SchemaNode(_SN_ENUM, _EnumSchemaNode((val,), (), False, False, False, ())))
            if isinstance(val, (int, float)):
                if isinstance(val, float) and not math.isfinite(val):
                    raise GrammarCompilationError("Non-finite numeric value in const/enum")
                return _alloc(_SchemaNode(_SN_ENUM, _EnumSchemaNode((), (val,), False, False, False, ())))
            if isinstance(val, Mapping):
                p_names = tuple(sorted(str(k) for k in val.keys()))
                p_ids = tuple(_compile_const_value(val[k], depth + 1) for k in p_names)
                req_mask = (1 << len(p_names)) - 1
                obj = _ObjectSchemaNode(
                    prop_names=p_names,
                    prop_ids=p_ids,
                    prop_index={k: i for i, k in enumerate(p_names)},
                    required_mask=req_mask,
                    additional_mode="false",
                    additional_id=-1,
                )
                return _alloc(_SchemaNode(_SN_OBJECT, obj))
            if isinstance(val, list):
                if not val:
                    return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("false", -1)))
                # Preserve exact element schemas via anyOf? Exact tuple matching is nicer when needed,
                # so compile homogeneous const array item union as fallback or exact values.
                item_ids = tuple(_compile_const_value(x, depth + 1) for x in val)
                if len(item_ids) == 1:
                    return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("schema", item_ids[0])))
                union_id = _alloc(_SchemaNode(_SN_ANYOF, item_ids))
                return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("schema", union_id)))
            raise GrammarCompilationError(f"Unsupported const/enum value type: {type(val).__name__}")

        def _compile_enum(values: Sequence[Any], depth: int) -> int:
            if len(values) > DEFAULT_MAX_ENUM_ITEMS:
                raise GrammarLimitError(f"enum/const exceeds {DEFAULT_MAX_ENUM_ITEMS} items")
            if not values:
                return _alloc(_SchemaNode(_SN_NEVER))
            strings: list[str] = []
            numbers: list[int | float] = []
            has_true = False
            has_false = False
            has_null = False
            composites: list[int] = []
            for v in values:
                if v is None:
                    has_null = True
                elif isinstance(v, bool):
                    if v:
                        has_true = True
                    else:
                        has_false = True
                elif isinstance(v, str):
                    strings.append(v)
                elif isinstance(v, (int, float)):
                    if isinstance(v, float) and not math.isfinite(v):
                        raise GrammarCompilationError("Non-finite number in enum")
                    numbers.append(v)
                elif isinstance(v, (Mapping, list)):
                    composites.append(_compile_const_value(v, depth + 1))
                else:
                    raise GrammarCompilationError(f"Unsupported enum value type: {type(v).__name__}")
            return _alloc(
                _SchemaNode(
                    _SN_ENUM,
                    _EnumSchemaNode(
                        strings=tuple(dict.fromkeys(strings)),
                        numbers=tuple(numbers),
                        has_true=has_true,
                        has_false=has_false,
                        has_null=has_null,
                        composite_ids=tuple(composites),
                    ),
                )
            )

        def _compile_sub(sub: Any, depth: int) -> int:
            if depth > self.max_depth:
                raise GrammarLimitError(f"Schema nesting depth exceeded max_depth ({self.max_depth})")
            if isinstance(sub, bool):
                return _alloc(_SchemaNode(_SN_ANY if sub else _SN_NEVER))
            if not isinstance(sub, Mapping):
                raise GrammarCompilationError(f"Schema node must be mapping or bool, got {type(sub).__name__}")

            if "$ref" in sub:
                ref = sub["$ref"]
                if not isinstance(ref, str):
                    raise GrammarCompilationError(f"$ref must be a string, got {type(ref).__name__}")
                if ref in ref_slots:
                    return _alloc(_SchemaNode(_SN_REF, ref_slots[ref]))
                if ref in ref_resolving_stack:
                    raise GrammarLimitError(f"Unproductive cyclic $ref detected: {ref!r}")
                target = _resolve_pointer(ref)
                if isinstance(target, Mapping) and "$ref" in target and len(target) == 1:
                    # Guard against pure A -> B -> A indirection cycles.
                    next_ref = target["$ref"]
                    if next_ref == ref or next_ref in ref_resolving_stack:
                        raise GrammarLimitError(f"Unproductive cyclic $ref detected: {ref!r} -> {next_ref!r}")
                slot_idx = _alloc(_SchemaNode(_SN_NEVER))
                ref_slots[ref] = slot_idx
                ref_resolving_stack.append(ref)
                try:
                    compiled_target = _compile_sub(target, depth + 1)
                finally:
                    ref_resolving_stack.pop()
                nodes[slot_idx] = _SchemaNode(_SN_REF, compiled_target)
                return slot_idx

            if "const" in sub:
                return _compile_enum([sub["const"]], depth)

            if "enum" in sub:
                ev = sub["enum"]
                if not isinstance(ev, (list, tuple)):
                    raise GrammarCompilationError("enum must be a list")
                return _compile_enum(ev, depth)

            if "anyOf" in sub:
                alts = sub["anyOf"]
                if not isinstance(alts, (list, tuple)) or not alts:
                    raise GrammarCompilationError("anyOf must be a non-empty list")
                ids = tuple(_compile_sub(a, depth + 1) for a in alts)
                return ids[0] if len(ids) == 1 else _alloc(_SchemaNode(_SN_ANYOF, ids))

            if "oneOf" in sub:
                alts = sub["oneOf"]
                if not isinstance(alts, (list, tuple)) or not alts:
                    raise GrammarCompilationError("oneOf must be a non-empty list")
                ids = tuple(_compile_sub(a, depth + 1) for a in alts)
                return _alloc(_SchemaNode(_SN_ONEOF, ids))

            raw_type = sub.get("type")
            if isinstance(raw_type, (list, tuple)):
                tset: set[str] = set()
                for t in raw_type:
                    ts = str(t)
                    if ts not in _VALID_JSON_TYPES:
                        raise GrammarCompilationError(f"Unsupported JSON Schema type: {ts!r}")
                    tset.add(ts)
                if not tset:
                    return _alloc(_SchemaNode(_SN_NEVER))
                if len(tset) == 1:
                    raw_type = next(iter(tset))
                else:
                    # If object/array sub-constraints exist alongside multi-type, split into anyOf branches.
                    branches: list[int] = []
                    for ts in sorted(tset):
                        if ts == "object" and ("properties" in sub or "required" in sub or "additionalProperties" in sub):
                            sub_copy = dict(sub)
                            sub_copy["type"] = "object"
                            branches.append(_compile_sub(sub_copy, depth + 1))
                        elif ts == "array" and "items" in sub:
                            sub_copy = dict(sub)
                            sub_copy["type"] = "array"
                            branches.append(_compile_sub(sub_copy, depth + 1))
                        elif ts == "string":
                            branches.append(_alloc(_SchemaNode(_SN_STRING)))
                        elif ts == "integer":
                            branches.append(_alloc(_SchemaNode(_SN_NUMBER, True)))
                        elif ts == "number":
                            branches.append(_alloc(_SchemaNode(_SN_NUMBER, False)))
                        elif ts == "boolean":
                            branches.append(_alloc(_SchemaNode(_SN_BOOLEAN)))
                        elif ts == "null":
                            branches.append(_alloc(_SchemaNode(_SN_NULL)))
                        elif ts == "object":
                            branches.append(_alloc(_SchemaNode(_SN_OBJECT, _ObjectSchemaNode((), (), {}, 0, "true", -1))))
                        elif ts == "array":
                            branches.append(_alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("true", -1))))
                    return _alloc(_SchemaNode(_SN_ANYOF, tuple(branches)))

            if raw_type is None:
                if "properties" in sub or "required" in sub or "additionalProperties" in sub:
                    raw_type = "object"
                elif "items" in sub:
                    raw_type = "array"
                else:
                    return _alloc(_SchemaNode(_SN_ANY))

            t_str = str(raw_type)
            if t_str not in _VALID_JSON_TYPES:
                raise GrammarCompilationError(f"Unsupported JSON Schema type: {t_str!r}")

            if t_str == "object":
                raw_props = sub.get("properties", {})
                if not isinstance(raw_props, Mapping):
                    raise GrammarCompilationError("properties must be a mapping")
                prop_names = tuple(str(k) for k in raw_props.keys())
                if len(prop_names) > 512:
                    raise GrammarLimitError("Object schema exceeds 512 properties")
                prop_ids = tuple(_compile_sub(raw_props[k], depth + 1) for k in prop_names)
                prop_index = {k: i for i, k in enumerate(prop_names)}

                raw_req = sub.get("required", ())
                if not isinstance(raw_req, (list, tuple)):
                    raise GrammarCompilationError("required must be a list")
                req_mask = 0
                extra_req_names: list[str] = []
                for rk in raw_req:
                    rk_s = str(rk)
                    if rk_s in prop_index:
                        req_mask |= 1 << prop_index[rk_s]
                    else:
                        extra_req_names.append(rk_s)

                raw_add = sub.get("additionalProperties", True)
                if raw_add is True:
                    add_mode = "true"
                    add_id = -1
                elif raw_add is False:
                    if extra_req_names:
                        return _alloc(_SchemaNode(_SN_NEVER))
                    add_mode = "false"
                    add_id = -1
                elif isinstance(raw_add, Mapping):
                    add_mode = "schema"
                    add_id = _compile_sub(raw_add, depth + 1)
                else:
                    raise GrammarCompilationError(
                        f"additionalProperties must be bool or schema mapping, got {type(raw_add).__name__}"
                    )
                if extra_req_names:
                    # Include unknown required keys as untyped/additional-schema properties so mask enforces them.
                    base_add = add_id if add_mode == "schema" else _alloc(_SchemaNode(_SN_ANY))
                    p_list = list(prop_names)
                    pid_list = list(prop_ids)
                    for rk_s in extra_req_names:
                        idx = len(p_list)
                        p_list.append(rk_s)
                        pid_list.append(base_add)
                        prop_index[rk_s] = idx
                        req_mask |= 1 << idx
                    prop_names = tuple(p_list)
                    prop_ids = tuple(pid_list)

                return _alloc(
                    _SchemaNode(
                        _SN_OBJECT,
                        _ObjectSchemaNode(
                            prop_names=prop_names,
                            prop_ids=prop_ids,
                            prop_index=prop_index,
                            required_mask=req_mask,
                            additional_mode=add_mode,
                            additional_id=add_id,
                        ),
                    )
                )

            if t_str == "array":
                if "items" not in sub or sub["items"] is True:
                    return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("true", -1)))
                raw_items = sub["items"]
                if raw_items is False:
                    return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("false", -1)))
                if not isinstance(raw_items, Mapping):
                    raise GrammarCompilationError("items must be bool or schema mapping")
                item_id = _compile_sub(raw_items, depth + 1)
                return _alloc(_SchemaNode(_SN_ARRAY, _ArraySchemaNode("schema", item_id)))

            if t_str == "string":
                return _alloc(_SchemaNode(_SN_STRING))
            if t_str == "integer":
                return _alloc(_SchemaNode(_SN_NUMBER, True))
            if t_str == "number":
                return _alloc(_SchemaNode(_SN_NUMBER, False))
            if t_str == "boolean":
                return _alloc(_SchemaNode(_SN_BOOLEAN))
            if t_str == "null":
                return _alloc(_SchemaNode(_SN_NULL))
            return _alloc(_SchemaNode(_SN_ANY))

        root_id = _compile_sub(root_schema, 0)
        # Validate no unproductive pure-$ref cycles exist anywhere in the compiled graph.
        for idx, nd in enumerate(nodes):
            if nd.kind != _SN_REF:
                continue
            cur = idx
            seen_chain: set[int] = set()
            while nodes[cur].kind == _SN_REF:
                if cur in seen_chain:
                    raise GrammarLimitError("Unproductive pure $ref cycle detected")
                seen_chain.add(cur)
                cur = int(nodes[cur].data)

        schema_type = "object"
        req_keys: tuple[str, ...] = ()
        props: tuple[str, ...] = ()
        if isinstance(root_schema, Mapping):
            rt = root_schema.get("type")
            if isinstance(rt, str):
                schema_type = rt
            elif isinstance(rt, (list, tuple)) and rt:
                schema_type = "|".join(str(x) for x in rt)
            elif "$ref" in root_schema:
                schema_type = "ref"
            if isinstance(root_schema.get("required"), (list, tuple)):
                req_keys = tuple(str(k) for k in root_schema["required"])
            if isinstance(root_schema.get("properties"), Mapping):
                props = tuple(sorted(str(k) for k in root_schema["properties"].keys()))

        return _CompiledJsonProgram(
            nodes=tuple(nodes),
            root_id=root_id,
            schema_hash=_canonical_json_hash(raw_text),
            schema_type=schema_type,
            required_keys=req_keys,
            properties=props,
            max_depth=self.max_depth,
            max_frontier_states=self.max_frontier_states,
            max_key_chars=self.max_key_chars,
            max_extra_keys=self.max_extra_keys,
        )


# ---------------------------------------------------------------------------
# GBNF grammar compiler -> flat Thompson NFA + bounded pushdown matcher
# ---------------------------------------------------------------------------

_GBNF_RULE_START_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*::=\s*(.*)$")


def _match_char_ranges(code: int, ranges: tuple[tuple[int, int], ...], negated: bool) -> bool:
    hit = False
    for lo, hi in ranges:
        if lo <= code <= hi:
            hit = True
            break
    return (not hit) if negated else hit


class _CompiledGbnfProgram:
    """Immutable compiled Thompson-NFA representation for a GBNF grammar."""

    def __init__(
        self,
        *,
        rule_names: tuple[str, ...],
        rule_insts: tuple[tuple[tuple[Any, ...], ...], ...],
        root_id: int,
        schema_hash: str,
        max_depth: int,
        max_frontier_states: int,
    ) -> None:
        self.mode = "gbnf"
        self.rule_names = rule_names
        self.rule_insts = rule_insts
        self.root_id = root_id
        self.schema_hash = schema_hash
        self.schema_type = "gbnf"
        self.required_keys: tuple[str, ...] = ()
        self.properties: tuple[str, ...] = rule_names
        self.max_depth = max_depth
        self.max_frontier_states = max_frontier_states

    def new_matcher(self) -> "_GbnfPushdownMatcher":
        return _GbnfPushdownMatcher(self)


class _GbnfPushdownMatcher:
    """Bounded-frontier pushdown NFA matcher for compiled GBNF grammars."""

    def __init__(self, program: _CompiledGbnfProgram) -> None:
        self._prog = program
        self._insts = program.rule_insts
        self._root_id = program.root_id
        self._max_depth = program.max_depth
        self._max_frontier = program.max_frontier_states
        self._init_frontier = self._epsilon_closure([(self._root_id, 0, ())])
        self._frontier: frozenset[tuple[int, int, tuple[tuple[int, int], ...]]] = self._init_frontier

    def _epsilon_closure(
        self,
        seeds: list[tuple[int, int, tuple[tuple[int, int], ...]]],
    ) -> frozenset[tuple[int, int, tuple[tuple[int, int], ...]]]:
        visited: set[tuple[int, int, tuple[tuple[int, int], ...]]] = set()
        terminal: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
        work: list[tuple[int, int, tuple[tuple[int, int], ...]]] = list(seeds)
        idx = 0
        while idx < len(work):
            state = work[idx]
            idx += 1
            if state in visited:
                continue
            visited.add(state)
            rid, pc, rstack = state
            inst = self._insts[rid][pc]
            op = inst[0]
            if op == "JMP":
                nxt = (rid, inst[1], rstack)
                if nxt not in visited:
                    work.append(nxt)
            elif op == "SPLIT":
                n1 = (rid, inst[1], rstack)
                n2 = (rid, inst[2], rstack)
                if n1 not in visited:
                    work.append(n1)
                if n2 not in visited:
                    work.append(n2)
            elif op == "CALL":
                if len(rstack) < self._max_depth:
                    nxt = (inst[1], 0, rstack + ((rid, inst[2]),))
                    if nxt not in visited:
                        work.append(nxt)
            elif op == "RET":
                if rstack:
                    crid, cpc = rstack[-1]
                    nxt = (crid, cpc, rstack[:-1])
                    if nxt not in visited:
                        work.append(nxt)
                else:
                    terminal.append(state)
            else:
                terminal.append(state)
            if len(terminal) >= self._max_frontier:
                break
        return frozenset(terminal)

    def reset(self) -> None:
        self._frontier = self._init_frontier

    def clone(self) -> "_GbnfPushdownMatcher":
        dup = _GbnfPushdownMatcher.__new__(_GbnfPushdownMatcher)
        dup._prog = self._prog
        dup._insts = self._insts
        dup._root_id = self._root_id
        dup._max_depth = self._max_depth
        dup._max_frontier = self._max_frontier
        dup._init_frontier = self._init_frontier
        dup._frontier = self._frontier
        return dup

    def is_complete(self) -> bool:
        for rid, pc, rstack in self._frontier:
            if not rstack and self._insts[rid][pc][0] == "RET":
                return True
        return False

    def is_dead(self) -> bool:
        return len(self._frontier) == 0

    def state_key(self) -> Any:
        return self._frontier

    def _step_frontier_char(
        self,
        frontier: frozenset[tuple[int, int, tuple[tuple[int, int], ...]]],
        ch: str,
    ) -> frozenset[tuple[int, int, tuple[tuple[int, int], ...]]]:
        code = ord(ch)
        seeds: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
        for rid, pc, rstack in frontier:
            inst = self._insts[rid][pc]
            op = inst[0]
            if op == "LIT":
                if ch == inst[1]:
                    seeds.append((rid, inst[2], rstack))
            elif op == "CLASS":
                if _match_char_ranges(code, inst[1], inst[2]):
                    seeds.append((rid, inst[3], rstack))
            if len(seeds) >= self._max_frontier:
                break
        if not seeds:
            return frozenset()
        return self._epsilon_closure(seeds)

    def accept_char(self, ch: str) -> bool:
        if len(ch) != 1 or not self._frontier:
            return False
        nxt = self._step_frontier_char(self._frontier, ch)
        if not nxt:
            return False
        self._frontier = nxt
        return True

    def accept_text(self, piece: str) -> bool:
        if not piece:
            return bool(self._frontier)
        cur = self._frontier
        for ch in piece:
            cur = self._step_frontier_char(cur, ch)
            if not cur:
                return False
        self._frontier = cur
        return True

    def can_accept_text(self, piece: str) -> bool:
        if not piece:
            return bool(self._frontier)
        cur = self._frontier
        for ch in piece:
            cur = self._step_frontier_char(cur, ch)
            if not cur:
                return False
        return True

    def allowed_first_chars(self) -> frozenset[str] | None:
        chars: set[str] = set()
        for rid, pc, _rstack in self._frontier:
            inst = self._insts[rid][pc]
            op = inst[0]
            if op == "RET":
                continue
            if op == "LIT":
                chars.add(inst[1])
            elif op == "CLASS":
                ranges, negated = inst[1], inst[2]
                if negated:
                    return None
                total = sum(hi - lo + 1 for lo, hi in ranges)
                if total > 128 or len(chars) + total > 128:
                    return None
                for lo, hi in ranges:
                    for cp in range(lo, hi + 1):
                        chars.add(chr(cp))
            else:
                return None
        return frozenset(chars)


class _GbnfExprParser:
    """Recursive-descent parser for a single GBNF rule body."""

    def __init__(self, text: str, max_depth: int, max_nodes: int) -> None:
        self.s = text
        self.n = len(text)
        self.pos = 0
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.node_count = 0

    def _bump(self) -> None:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise GrammarLimitError(f"GBNF AST node count exceeded max_nodes ({self.max_nodes})")

    def _skip_ws(self) -> None:
        while self.pos < self.n:
            ch = self.s[self.pos]
            if ch in (" ", "\t", "\r", "\n"):
                self.pos += 1
            elif ch == "#":
                while self.pos < self.n and self.s[self.pos] != "\n":
                    self.pos += 1
            else:
                break

    def parse(self) -> tuple[Any, ...]:
        self._skip_ws()
        node = self._parse_alt(0)
        self._skip_ws()
        if self.pos < self.n:
            raise GrammarCompilationError(
                f"Unexpected character {self.s[self.pos]!r} at offset {self.pos} in GBNF rule"
            )
        return node

    def _parse_alt(self, depth: int) -> tuple[Any, ...]:
        if depth > self.max_depth:
            raise GrammarLimitError(f"GBNF nesting depth exceeded max_depth ({self.max_depth})")
        branches = [self._parse_seq(depth)]
        while True:
            self._skip_ws()
            if self.pos < self.n and self.s[self.pos] == "|":
                self.pos += 1
                self._skip_ws()
                branches.append(self._parse_seq(depth))
            else:
                break
        if len(branches) == 1:
            return branches[0]
        self._bump()
        return ("ALT", tuple(branches))

    def _parse_seq(self, depth: int) -> tuple[Any, ...]:
        items: list[tuple[Any, ...]] = []
        while True:
            self._skip_ws()
            if self.pos >= self.n or self.s[self.pos] in ("|", ")"):
                break
            items.append(self._parse_quant(depth))
        if not items:
            self._bump()
            return ("EPS",)
        if len(items) == 1:
            return items[0]
        self._bump()
        return ("SEQ", tuple(items))

    def _parse_quant(self, depth: int) -> tuple[Any, ...]:
        atom = self._parse_atom(depth)
        self._skip_ws()
        if self.pos < self.n and self.s[self.pos] in ("*", "+", "?"):
            q = self.s[self.pos]
            self.pos += 1
            self._bump()
            return (q, atom)
        return atom

    def _read_escape(self) -> str:
        if self.pos >= self.n:
            raise GrammarCompilationError("Unterminated escape sequence in GBNF")
        ch = self.s[self.pos]
        self.pos += 1
        simple = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "b": "\b",
            "f": "\f",
            "\\": "\\",
            '"': '"',
            "'": "'",
            "]": "]",
            "[": "[",
            "-": "-",
        }
        if ch in simple:
            return simple[ch]
        if ch == "x":
            h = self.s[self.pos : self.pos + 2]
            if len(h) != 2 or not all(c in _HEX_CHARS for c in h):
                raise GrammarCompilationError(f"Invalid \\x escape in GBNF: {h!r}")
            self.pos += 2
            return chr(int(h, 16))
        if ch == "u":
            h = self.s[self.pos : self.pos + 4]
            if len(h) != 4 or not all(c in _HEX_CHARS for c in h):
                raise GrammarCompilationError(f"Invalid \\u escape in GBNF: {h!r}")
            self.pos += 4
            return chr(int(h, 16))
        if ch == "U":
            h = self.s[self.pos : self.pos + 8]
            if len(h) != 8 or not all(c in _HEX_CHARS for c in h):
                raise GrammarCompilationError(f"Invalid \\U escape in GBNF: {h!r}")
            self.pos += 8
            cp = int(h, 16)
            if cp > 0x10FFFF:
                raise GrammarCompilationError(f"Code point out of range in GBNF: 0x{cp:x}")
            return chr(cp)
        return ch

    def _parse_atom(self, depth: int) -> tuple[Any, ...]:
        if depth > self.max_depth:
            raise GrammarLimitError(f"GBNF nesting depth exceeded max_depth ({self.max_depth})")
        ch = self.s[self.pos]
        if ch == "(":
            self.pos += 1
            inner = self._parse_alt(depth + 1)
            self._skip_ws()
            if self.pos >= self.n or self.s[self.pos] != ")":
                raise GrammarCompilationError("Unclosed '(' in GBNF rule")
            self.pos += 1
            return inner
        if ch == '"':
            self.pos += 1
            chars: list[str] = []
            while self.pos < self.n:
                c = self.s[self.pos]
                if c == '"':
                    self.pos += 1
                    self._bump()
                    return ("STR", "".join(chars))
                if c == "\\":
                    self.pos += 1
                    chars.append(self._read_escape())
                else:
                    chars.append(c)
                    self.pos += 1
            raise GrammarCompilationError("Unterminated string literal in GBNF rule")
        if ch == "[":
            self.pos += 1
            negated = False
            if self.pos < self.n and self.s[self.pos] == "^":
                negated = True
                self.pos += 1
            ranges: list[tuple[int, int]] = []
            closed = False
            while self.pos < self.n:
                c = self.s[self.pos]
                if c == "]":
                    self.pos += 1
                    closed = True
                    break
                if c == "\\":
                    self.pos += 1
                    start_c = self._read_escape()
                else:
                    start_c = c
                    self.pos += 1
                if self.pos + 1 < self.n and self.s[self.pos] == "-" and self.s[self.pos + 1] != "]":
                    self.pos += 1
                    if self.s[self.pos] == "\\":
                        self.pos += 1
                        end_c = self._read_escape()
                    else:
                        end_c = self.s[self.pos]
                        self.pos += 1
                    lo, hi = ord(start_c), ord(end_c)
                    if lo > hi:
                        raise GrammarCompilationError(f"Invalid reversed char range [{start_c}-{end_c}] in GBNF")
                    ranges.append((lo, hi))
                else:
                    o = ord(start_c)
                    ranges.append((o, o))
            if not closed or not ranges:
                raise GrammarCompilationError("Unterminated or empty character class in GBNF rule")
            self._bump()
            return ("CLASS", tuple(ranges), negated)
        if ch == ".":
            self.pos += 1
            self._bump()
            return ("CLASS", ((0, 0x10FFFF),), False)
        if ch.isalpha() or ch == "_":
            start = self.pos
            while self.pos < self.n and (self.s[self.pos].isalnum() or self.s[self.pos] in ("_", "-")):
                self.pos += 1
            self._bump()
            return ("REF", self.s[start : self.pos])
        raise GrammarCompilationError(f"Unexpected token {ch!r} at offset {self.pos} in GBNF rule")


class GbnfGrammarCompiler:
    """Compile GBNF grammars into bounded-frontier pushdown NFA matchers."""

    def __init__(
        self,
        *,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_grammar_bytes: int = DEFAULT_MAX_GRAMMAR_BYTES,
        max_rules: int = DEFAULT_MAX_RULES,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
    ) -> None:
        if not _is_strict_int(max_depth) or max_depth < 1 or max_depth > 256:
            raise GrammarCompilationError(f"max_depth must be in [1, 256], got {max_depth!r}")
        if not _is_strict_int(max_grammar_bytes) or max_grammar_bytes < 8:
            raise GrammarCompilationError(f"max_grammar_bytes must be >= 8, got {max_grammar_bytes!r}")
        if not _is_strict_int(max_rules) or max_rules < 1:
            raise GrammarCompilationError(f"max_rules must be >= 1, got {max_rules!r}")
        self.max_depth = max_depth
        self.max_grammar_bytes = max_grammar_bytes
        self.max_rules = max_rules
        self.max_nodes = max_nodes
        self.max_frontier_states = max_frontier_states

    def compile(self, grammar_text: str, *, root_rule: str = "root") -> _CompiledGbnfProgram:
        if not isinstance(grammar_text, str):
            raise GrammarCompilationError("GBNF grammar must be a string")
        raw_bytes = grammar_text.encode("utf-8")
        if len(raw_bytes) > self.max_grammar_bytes:
            raise GrammarLimitError(f"GBNF grammar exceeds max_grammar_bytes ({self.max_grammar_bytes})")

        # Split multiline rule definitions (preserving # comments inside rules safely).
        raw_rules: dict[str, str] = {}
        cur_name: str | None = None
        cur_lines: list[str] = []
        for line in grammar_text.splitlines():
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            m = _GBNF_RULE_START_RE.match(stripped)
            if m is not None:
                if cur_name is not None:
                    raw_rules[cur_name] = "\n".join(cur_lines)
                cur_name = m.group(1)
                if cur_name in raw_rules:
                    raise GrammarCompilationError(f"Duplicate GBNF rule {cur_name!r}")
                if len(raw_rules) >= self.max_rules:
                    raise GrammarLimitError(f"GBNF rule count exceeds max_rules ({self.max_rules})")
                cur_lines = [m.group(2)]
            elif cur_name is not None:
                cur_lines.append(line)
            else:
                raise GrammarCompilationError(f"Malformed GBNF line outside rule: {line!r}")
        if cur_name is not None:
            raw_rules[cur_name] = "\n".join(cur_lines)

        if root_rule not in raw_rules:
            raise GrammarCompilationError(f"GBNF grammar missing required root rule {root_rule!r}")

        rule_names = tuple(raw_rules.keys())
        rule_id_map = {name: i for i, name in enumerate(rule_names)}
        parsed_rules: list[tuple[Any, ...]] = []
        total_nodes = 0
        for name in rule_names:
            parser = _GbnfExprParser(raw_rules[name], self.max_depth, max(1, self.max_nodes - total_nodes))
            ast_node = parser.parse()
            total_nodes += parser.node_count
            parsed_rules.append(ast_node)

        # Verify all referenced non-terminals exist.
        def _collect_refs(node: tuple[Any, ...], acc: set[str]) -> None:
            op = node[0]
            if op == "REF":
                acc.add(node[1])
            elif op in ("SEQ", "ALT"):
                for item in node[1]:
                    _collect_refs(item, acc)
            elif op in ("*", "+", "?"):
                _collect_refs(node[1], acc)

        for name, ast_node in zip(rule_names, parsed_rules):
            refs: set[str] = set()
            _collect_refs(ast_node, refs)
            for ref in refs:
                if ref not in rule_id_map:
                    raise GrammarCompilationError(f"Rule {name!r} references undefined rule {ref!r}")

        # Reject pure unproductive alias cycles (A ::= A or A ::= B; B ::= A).
        pure_alias: dict[str, str] = {}
        for name, ast_node in zip(rule_names, parsed_rules):
            if ast_node[0] == "REF":
                pure_alias[name] = ast_node[1]
        for start_name in pure_alias:
            seen_a: set[str] = set()
            cur = start_name
            while cur in pure_alias:
                if cur in seen_a:
                    raise GrammarLimitError(f"Unproductive GBNF cycle detected involving rule {cur!r}")
                seen_a.add(cur)
                cur = pure_alias[cur]

        # Compile each rule AST into flat Thompson-NFA instructions ending in RET.
        compiled_rules: list[tuple[tuple[Any, ...], ...]] = []
        for ast_node in parsed_rules:
            insts: list[tuple[Any, ...]] = []

            def _emit(node: tuple[Any, ...]) -> None:
                op = node[0]
                if op == "EPS":
                    return
                if op == "STR":
                    for ch in node[1]:
                        insts.append(("LIT", ch, len(insts) + 1))
                    return
                if op == "CLASS":
                    insts.append(("CLASS", node[1], node[2], len(insts) + 1))
                    return
                if op == "REF":
                    insts.append(("CALL", rule_id_map[node[1]], len(insts) + 1))
                    return
                if op == "SEQ":
                    for item in node[1]:
                        _emit(item)
                    return
                if op == "ALT":
                    branches = node[1]
                    end_jumps: list[int] = []
                    for i, br in enumerate(branches):
                        if i + 1 < len(branches):
                            sp_idx = len(insts)
                            insts.append(("SPLIT", sp_idx + 1, -1))
                            _emit(br)
                            jmp_idx = len(insts)
                            insts.append(("JMP", -1))
                            end_jumps.append(jmp_idx)
                            insts[sp_idx] = ("SPLIT", sp_idx + 1, len(insts))
                        else:
                            _emit(br)
                    end_pc = len(insts)
                    for ji in end_jumps:
                        insts[ji] = ("JMP", end_pc)
                    return
                if op == "?":
                    sp_idx = len(insts)
                    insts.append(("SPLIT", sp_idx + 1, -1))
                    _emit(node[1])
                    insts[sp_idx] = ("SPLIT", sp_idx + 1, len(insts))
                    return
                if op == "*":
                    loop_pc = len(insts)
                    insts.append(("SPLIT", loop_pc + 1, -1))
                    _emit(node[1])
                    insts.append(("JMP", loop_pc))
                    insts[loop_pc] = ("SPLIT", loop_pc + 1, len(insts))
                    return
                if op == "+":
                    start_pc = len(insts)
                    _emit(node[1])
                    insts.append(("SPLIT", start_pc, len(insts) + 1))
                    return

            _emit(ast_node)
            insts.append(("RET",))
            compiled_rules.append(tuple(insts))

        return _CompiledGbnfProgram(
            rule_names=rule_names,
            rule_insts=tuple(compiled_rules),
            root_id=rule_id_map[root_rule],
            schema_hash=_canonical_json_hash(grammar_text),
            max_depth=self.max_depth,
            max_frontier_states=self.max_frontier_states,
        )


# ---------------------------------------------------------------------------
# Cached per-tokenizer vocab table + IncrementalGrammarEngine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _VocabIndex:
    vocab_size: int
    token_texts: tuple[str, ...]
    by_first_char: Mapping[str, tuple[int, ...]]
    non_empty_ids: tuple[int, ...]


_TOKENIZER_VOCAB_CACHE: weakref.WeakKeyDictionary[Any, _VocabIndex] = weakref.WeakKeyDictionary()


def _extract_tokenizer_vocab(tokenizer: Any) -> _VocabIndex | None:
    if tokenizer is None:
        return None
    try:
        cached = _TOKENIZER_VOCAB_CACHE.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    raw_vsz = getattr(tokenizer, "vocab_size", 0)
    try:
        vocab_size = int(raw_vsz() if callable(raw_vsz) else raw_vsz)
    except Exception:
        return None
    if vocab_size <= 0:
        return None

    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None

    texts: list[str] = []
    for tid in range(vocab_size):
        try:
            txt = str(decode_fn([tid], skip_special=False))
        except Exception:
            try:
                txt = str(decode_fn([tid]))
            except Exception:
                return None
        texts.append(txt)

    idx = _build_vocab_index(texts)
    try:
        _TOKENIZER_VOCAB_CACHE[tokenizer] = idx
    except TypeError:
        pass
    return idx


def _build_vocab_index(texts: Sequence[str | bytes]) -> _VocabIndex:
    norm: list[str] = []
    by_first: dict[str, list[int]] = {}
    non_empty: list[int] = []
    for tid, raw in enumerate(texts):
        if isinstance(raw, bytes):
            t = raw.decode("utf-8", errors="replace")
        else:
            t = str(raw)
        norm.append(t)
        if t:
            non_empty.append(tid)
            by_first.setdefault(t[0], []).append(tid)
    return _VocabIndex(
        vocab_size=len(norm),
        token_texts=tuple(norm),
        by_first_char={k: tuple(v) for k, v in by_first.items()},
        non_empty_ids=tuple(non_empty),
    )


def _call_native_mask(
    native_core: Any,
    work_f32: np.ndarray,
    vocab_size: int,
    bitmask_2d: np.ndarray,
    words_per_state: int,
) -> bool:
    """Invoke ``nexus_grammar_fsm_mask_logits_f32`` safely when provided and valid."""
    if native_core is None:
        return False
    raw_fn = getattr(native_core, "nexus_grammar_fsm_mask_logits_f32", None)
    if not callable(raw_fn):
        return False
    try:
        # Prefer repository's validated ctypes wrapper when native_core matches it.
        if isinstance(native_core, ctypes.CDLL):
            from nexus import native_ffi

            loaded = native_ffi.load_core_lib()
            if loaded is native_core:
                rc = native_ffi.nexus_grammar_fsm_mask_logits_f32(
                    work_f32, vocab_size, 1, 0, bitmask_2d, words_per_state
                )
                return rc == 0
            f32_p = ctypes.POINTER(ctypes.c_float)
            raw_fn.argtypes = [
                f32_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            raw_fn.restype = ctypes.c_int32
            bm = np.ascontiguousarray(bitmask_2d, dtype=np.uint64)
            rc = int(
                raw_fn(
                    work_f32.ctypes.data_as(f32_p),
                    ctypes.c_uint32(vocab_size),
                    ctypes.c_uint32(1),
                    ctypes.c_uint32(0),
                    bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    ctypes.c_uint32(words_per_state),
                    ctypes.POINTER(ctypes.c_int32)(),
                    ctypes.c_int32(-1),
                    ctypes.POINTER(ctypes.c_int32)(),
                    ctypes.POINTER(ctypes.c_uint32)(),
                )
            )
            return rc == 0
        # Allow callable Python wrapper/adapter exposing the same 6-arg signature.
        rc = raw_fn(work_f32, vocab_size, 1, 0, bitmask_2d, words_per_state)
        return rc == 0
    except Exception:
        return False


class IncrementalGrammarEngine:
    """Incremental character-level pushdown matcher with cached vocab prefix masks."""

    def __init__(
        self,
        compiled: _CompiledJsonProgram | _CompiledGbnfProgram,
        tokenizer: Any = None,
        *,
        vocab: Sequence[str | bytes] | Mapping[int, str | bytes] | None = None,
        vocab_size: int | None = None,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        max_cached_masks: int = DEFAULT_MAX_CACHED_MASKS,
    ) -> None:
        self._compiled = compiled
        self._matcher = compiled.new_matcher()
        self._eos_ids: frozenset[int] = frozenset(int(x) for x in eos_token_ids if int(x) >= 0)
        self._max_cached_masks = max(0, int(max_cached_masks))
        self._mask_cache: OrderedDict[tuple[Any, int], np.ndarray] = OrderedDict()
        self._vocab_index: _VocabIndex | None = None
        if vocab is not None:
            if isinstance(vocab, Mapping):
                eff_sz = (
                    int(vocab_size)
                    if vocab_size is not None
                    else (max((int(k) for k in vocab.keys()), default=-1) + 1)
                )
                dense = [""] * max(0, eff_sz)
                for k, v in vocab.items():
                    ki = int(k)
                    if 0 <= ki < eff_sz:
                        dense[ki] = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
                self._vocab_index = _build_vocab_index(dense)
            else:
                self._vocab_index = _build_vocab_index(vocab)
        elif tokenizer is not None:
            self._vocab_index = _extract_tokenizer_vocab(tokenizer)
        self._explicit_vocab_size = int(vocab_size) if vocab_size is not None else 0
        self._native_mask_calls = 0
        self._numpy_mask_calls = 0

    @classmethod
    def from_json_schema(
        cls,
        schema: Mapping[str, Any] | bool | str,
        tokenizer: Any = None,
        *,
        vocab: Sequence[str | bytes] | Mapping[int, str | bytes] | None = None,
        vocab_size: int | None = None,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_schema_bytes: int = DEFAULT_MAX_SCHEMA_BYTES,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
        max_cached_masks: int = DEFAULT_MAX_CACHED_MASKS,
    ) -> "IncrementalGrammarEngine":
        compiler = RecursiveJsonSchemaCompiler(
            max_depth=max_depth,
            max_schema_bytes=max_schema_bytes,
            max_frontier_states=max_frontier_states,
        )
        return cls(
            compiler.compile(schema),
            tokenizer=tokenizer,
            vocab=vocab,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
            max_cached_masks=max_cached_masks,
        )

    @classmethod
    def from_json_object(
        cls,
        tokenizer: Any = None,
        *,
        vocab: Sequence[str | bytes] | Mapping[int, str | bytes] | None = None,
        vocab_size: int | None = None,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
        max_cached_masks: int = DEFAULT_MAX_CACHED_MASKS,
    ) -> "IncrementalGrammarEngine":
        return cls.from_json_schema(
            {"type": "object"},
            tokenizer=tokenizer,
            vocab=vocab,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
            max_depth=max_depth,
            max_frontier_states=max_frontier_states,
            max_cached_masks=max_cached_masks,
        )

    @classmethod
    def from_gbnf(
        cls,
        grammar_text: str,
        tokenizer: Any = None,
        *,
        root_rule: str = "root",
        vocab: Sequence[str | bytes] | Mapping[int, str | bytes] | None = None,
        vocab_size: int | None = None,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_grammar_bytes: int = DEFAULT_MAX_GRAMMAR_BYTES,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
        max_cached_masks: int = DEFAULT_MAX_CACHED_MASKS,
    ) -> "IncrementalGrammarEngine":
        compiler = GbnfGrammarCompiler(
            max_depth=max_depth,
            max_grammar_bytes=max_grammar_bytes,
            max_frontier_states=max_frontier_states,
        )
        return cls(
            compiler.compile(grammar_text, root_rule=root_rule),
            tokenizer=tokenizer,
            vocab=vocab,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
            max_cached_masks=max_cached_masks,
        )

    @classmethod
    def from_response_format(
        cls,
        response_format: Mapping[str, Any],
        tokenizer: Any = None,
        *,
        vocab: Sequence[str | bytes] | Mapping[int, str | bytes] | None = None,
        vocab_size: int | None = None,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_frontier_states: int = DEFAULT_MAX_FRONTIER_STATES,
    ) -> "IncrementalGrammarEngine":
        if not isinstance(response_format, Mapping):
            raise GrammarCompilationError("response_format must be a mapping")
        rf_type = str(response_format.get("type", "")).strip().lower()
        if rf_type == "json_object":
            return cls.from_json_object(
                tokenizer=tokenizer,
                vocab=vocab,
                vocab_size=vocab_size,
                eos_token_ids=eos_token_ids,
                max_depth=max_depth,
                max_frontier_states=max_frontier_states,
            )
        if rf_type == "json_schema":
            raw_js = response_format.get("json_schema")
            if isinstance(raw_js, Mapping) and "schema" in raw_js:
                schema = raw_js["schema"]
            elif isinstance(raw_js, Mapping):
                schema = dict(raw_js)
            elif "schema" in response_format:
                schema = response_format["schema"]
            else:
                raise GrammarCompilationError("response_format json_schema missing 'schema'")
            return cls.from_json_schema(
                schema,
                tokenizer=tokenizer,
                vocab=vocab,
                vocab_size=vocab_size,
                eos_token_ids=eos_token_ids,
                max_depth=max_depth,
                max_frontier_states=max_frontier_states,
            )
        if rf_type == "gbnf":
            gtext = response_format.get("gbnf") or response_format.get("grammar")
            if not isinstance(gtext, str):
                raise GrammarCompilationError("response_format gbnf missing grammar string")
            root_rule = str(response_format.get("root_rule", "root"))
            return cls.from_gbnf(
                gtext,
                tokenizer=tokenizer,
                root_rule=root_rule,
                vocab=vocab,
                vocab_size=vocab_size,
                eos_token_ids=eos_token_ids,
                max_depth=max_depth,
                max_frontier_states=max_frontier_states,
            )
        raise GrammarCompilationError(f"Unsupported response_format type: {rf_type!r}")

    @property
    def mode(self) -> str:
        return self._compiled.mode

    @property
    def schema_type(self) -> str:
        return self._compiled.schema_type

    @property
    def schema_hash(self) -> str:
        return self._compiled.schema_hash

    @property
    def required_keys(self) -> tuple[str, ...]:
        return self._compiled.required_keys

    @property
    def properties(self) -> tuple[str, ...]:
        return self._compiled.properties

    @property
    def vocab_size(self) -> int:
        if self._vocab_index is not None:
            return self._vocab_index.vocab_size
        return max(0, self._explicit_vocab_size)

    def reset(self) -> None:
        self._matcher.reset()

    def is_complete(self) -> bool:
        return self._matcher.is_complete()

    def is_dead(self) -> bool:
        return self._matcher.is_dead()

    def can_accept_text(self, piece: str) -> bool:
        return self._matcher.can_accept_text(piece)

    def accept_text(self, piece: str) -> bool:
        return self._matcher.accept_text(piece)

    def accept_token(self, token_id: int) -> bool:
        tid = int(token_id)
        if tid in self._eos_ids:
            return self._matcher.is_complete()
        if self._vocab_index is None:
            raise GrammarCompilationError("IncrementalGrammarEngine has no tokenizer or vocab attached")
        if tid < 0 or tid >= self._vocab_index.vocab_size:
            return False
        piece = self._vocab_index.token_texts[tid]
        if not piece:
            return False
        return self._matcher.accept_text(piece)

    def allowed_token_mask(self, vocab_size: int | None = None) -> np.ndarray:
        """Return ``uint64`` packed bitmask words where bit ``tid`` is 1 iff token is valid."""
        eff_vsz = int(vocab_size) if vocab_size is not None else self.vocab_size
        if eff_vsz <= 0:
            return np.zeros(0, dtype=np.uint64)
        words = (eff_vsz + 63) // 64
        if self._vocab_index is None:
            bm = np.zeros(words, dtype=np.uint64)
            if self._matcher.is_complete():
                for tid in self._eos_ids:
                    if 0 <= tid < eff_vsz:
                        bm[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
            return bm

        cache_key = (self._matcher.state_key(), eff_vsz)
        if self._max_cached_masks > 0:
            hit = self._mask_cache.get(cache_key)
            if hit is not None:
                self._mask_cache.move_to_end(cache_key)
                return hit.copy()

        bm = np.zeros(words, dtype=np.uint64)
        vi = self._vocab_index
        if self._matcher.is_complete():
            for tid in self._eos_ids:
                if 0 <= tid < eff_vsz:
                    bm[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

        if not self._matcher.is_dead():
            first_allowed = self._matcher.allowed_first_chars()
            if first_allowed is not None:
                cand_ids: list[int] = []
                for ch in first_allowed:
                    bucket = vi.by_first_char.get(ch)
                    if bucket:
                        cand_ids.extend(bucket)
            else:
                cand_ids = list(vi.non_empty_ids)

            texts = vi.token_texts
            for tid in cand_ids:
                if tid >= eff_vsz:
                    continue
                if self._matcher.can_accept_text(texts[tid]):
                    bm[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)

        if self._max_cached_masks > 0:
            self._mask_cache[cache_key] = bm.copy()
            while len(self._mask_cache) > self._max_cached_masks:
                self._mask_cache.popitem(last=False)
        return bm

    def mask_logits(self, logits: np.ndarray, *, native_core: Any = None) -> np.ndarray:
        """Mask disallowed token logits to ``-np.inf`` (native kernel if valid, NumPy fallback)."""
        arr = np.asarray(logits, dtype=np.float32)
        flat_size = int(arr.size)
        if flat_size <= 0:
            return arr.copy()
        if self._vocab_index is None:
            return arr.copy()

        bm = self.allowed_token_mask(vocab_size=flat_size)
        words = int(bm.size)
        work = np.ascontiguousarray(arr.ravel(), dtype=np.float32).copy()
        if native_core is not None and words > 0 and flat_size <= 262144:
            if _call_native_mask(native_core, work, flat_size, bm.reshape(1, words), words):
                self._native_mask_calls += 1
                return work.reshape(arr.shape)

        # Exact vectorized NumPy fallback setting disallowed logits to -np.inf.
        bits = np.unpackbits(bm.view(np.uint8), bitorder="little")[:flat_size]
        work[bits == 0] = np.float32(-np.inf)
        self._numpy_mask_calls += 1
        return work.reshape(arr.shape)

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "schema_type": self.schema_type,
            "schema_hash": self.schema_hash,
            "vocab_size": self.vocab_size,
            "cached_masks": len(self._mask_cache),
            "native_mask_calls": self._native_mask_calls,
            "numpy_mask_calls": self._numpy_mask_calls,
            "complete": self.is_complete(),
            "dead": self.is_dead(),
        }


__all__ = [
    "DEFAULT_MAX_CACHED_MASKS",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_EXTRA_KEYS",
    "DEFAULT_MAX_FRONTIER_STATES",
    "DEFAULT_MAX_GRAMMAR_BYTES",
    "DEFAULT_MAX_KEY_CHARS",
    "DEFAULT_MAX_NODES",
    "DEFAULT_MAX_RULES",
    "DEFAULT_MAX_SCHEMA_BYTES",
    "GbnfGrammarCompiler",
    "GrammarCompilationError",
    "GrammarLimitError",
    "IncrementalGrammarEngine",
    "RecursiveJsonSchemaCompiler",
]
