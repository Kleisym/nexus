"""Standalone v62.0 tests for RecursiveJsonSchemaCompiler, GbnfGrammarCompiler, and IncrementalGrammarEngine."""

from __future__ import annotations

import ast
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nexus.core.grammar_compiler import (
    DEFAULT_MAX_DEPTH,
    GbnfGrammarCompiler,
    GrammarCompilationError,
    GrammarLimitError,
    IncrementalGrammarEngine,
    RecursiveJsonSchemaCompiler,
)


class _DummyTokenizer:
    """Minimal tokenizer exposing ``vocab_size`` and ``decode([tid])`` for cache tests."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = list(tokens)
        self.vocab_size = len(self._tokens)
        self.decode_calls = 0

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        _ = skip_special
        self.decode_calls += 1
        return "".join(self._tokens[i] for i in ids)


def _accepts_full(engine: IncrementalGrammarEngine, text: str) -> bool:
    engine.reset()
    ok = engine.accept_text(text)
    return ok and engine.is_complete()


def test_json_schema_nested_object_array_and_keywords() -> None:
    schema = {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "score": {"type": "number"},
            "ok": {"type": "boolean"},
            "note": {"type": ["string", "null"]},
            "kind": {"const": "report"},
            "status": {"enum": ["draft", "final", "archived"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "meta": {
                "type": "object",
                "properties": {
                    "author": {"type": "string"},
                    "rev": {"type": "integer"},
                },
                "required": ["author"],
                "additionalProperties": False,
            },
        },
        "required": ["id", "ok", "kind", "status", "meta"],
        "additionalProperties": False,
    }
    eng = IncrementalGrammarEngine.from_json_schema(schema)

    # Valid payloads (including reordered keys, escapes, unicode, scientific floats, whitespace)
    valid_payloads = [
        json.dumps(
            {
                "id": 42,
                "score": -3.14e+2,
                "ok": True,
                "note": None,
                "kind": "report",
                "status": "final",
                "tags": ["a", "b\nc", "quote\"here", "slash\\end"],
                "meta": {"author": "ada", "rev": 2},
            }
        ),
        '{ "meta" : { "author" : "grace" } , "status" : "draft" , "kind" : "report" , "ok" : false , "id" : 0 }',
        '{"id":-7,"ok":true,"kind":"report","status":"archived","note":"\\u0041\\u0042\\n\\t\\/","meta":{"author":"x"}}',
    ]
    for p in valid_payloads:
        assert _accepts_full(eng, p), f"Expected valid payload to pass: {p}"
        assert isinstance(json.loads(p), dict)

    # Reject missing required key, extra unknown key, wrong type, duplicate key, bad enum/const, trailing comma
    invalid_payloads = [
        '{"id":1,"ok":true,"kind":"report","status":"final"}',  # missing meta
        '{"id":1,"ok":true,"kind":"report","status":"final","meta":{}}',  # missing meta.author
        '{"id":1,"ok":true,"kind":"report","status":"final","meta":{"author":"a"},"extra":1}',  # additionalProperties:false
        '{"id":1,"ok":true,"kind":"report","status":"final","meta":{"author":"a","bogus":2}}',  # nested additionalProperties:false
        '{"id":1.5,"ok":true,"kind":"report","status":"final","meta":{"author":"a"}}',  # float where integer required
        '{"id":1,"ok":1,"kind":"report","status":"final","meta":{"author":"a"}}',  # int where bool required
        '{"id":1,"ok":true,"kind":"other","status":"final","meta":{"author":"a"}}',  # const mismatch
        '{"id":1,"ok":true,"kind":"report","status":"unknown","meta":{"author":"a"}}',  # enum mismatch
        '{"id":1,"id":2,"ok":true,"kind":"report","status":"final","meta":{"author":"a"}}',  # duplicate key
        '{"id":1,"ok":true,"kind":"report","status":"final","tags":[123],"meta":{"author":"a"}}',  # bad array item type
        '{"id":1,"ok":true,"kind":"report","status":"final","meta":{"author":"a"},}',  # trailing comma
    ]
    for p in invalid_payloads:
        assert not _accepts_full(eng, p), f"Expected invalid payload to fail: {p}"


def test_json_schema_additional_properties_schema_and_true() -> None:
    schema_dict = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": {"type": "integer"},
    }
    eng = IncrementalGrammarEngine.from_json_schema(schema_dict)
    assert _accepts_full(eng, '{"name":"box","count":5,"other":-2}')
    assert not _accepts_full(eng, '{"name":"box","count":"five"}')
    assert not _accepts_full(eng, '{"name":"box","count":1.2}')

    eng_open = IncrementalGrammarEngine.from_json_schema(
        {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True}
    )
    assert _accepts_full(eng_open, '{"a":"ok","anything":[1,true,null,{"z":3.5}]}')


def test_json_schema_anyof_oneof_and_strict_primitives() -> None:
    anyof_eng = IncrementalGrammarEngine.from_json_schema(
        {
            "anyOf": [
                {"type": "integer"},
                {"type": "number"},
                {"type": "string"},
            ]
        }
    )
    assert _accepts_full(anyof_eng, "1")
    assert _accepts_full(anyof_eng, "1.5")
    assert _accepts_full(anyof_eng, '"hello"')
    assert not _accepts_full(anyof_eng, "true")

    # oneOf strictly requires EXACTLY ONE matching branch: 1 matches both integer & number -> reject!
    oneof_eng = IncrementalGrammarEngine.from_json_schema(
        {
            "oneOf": [
                {"type": "integer"},
                {"type": "number"},
            ]
        }
    )
    assert not _accepts_full(oneof_eng, "1")
    assert _accepts_full(oneof_eng, "1.5")
    assert _accepts_full(oneof_eng, "2e3")

    # Disjoint object oneOf
    oneof_obj = IncrementalGrammarEngine.from_json_schema(
        {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                    "required": ["a"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"b": {"type": "string"}},
                    "required": ["b"],
                    "additionalProperties": False,
                },
            ]
        }
    )
    assert _accepts_full(oneof_obj, '{"a": 7}')
    assert _accepts_full(oneof_obj, '{"b": "ok"}')
    assert not _accepts_full(oneof_obj, '{"a": 7, "b": "ok"}')
    assert not _accepts_full(oneof_obj, "{}")

    # Strict string escape & numeric syntax rejection
    str_eng = IncrementalGrammarEngine.from_json_schema({"type": "string"})
    assert _accepts_full(str_eng, r'"ok \"quoted\" \\ \/\b\f\n\r\t \u00Af"')
    for bad_s in (r'"\x41"', r'"\q"', r'"\u123g"', r'"\u12"', '"raw\nnewline"', '"raw\x01ctrl"'):
        assert not _accepts_full(str_eng, bad_s), f"Should reject bad escape: {bad_s!r}"

    num_eng = IncrementalGrammarEngine.from_json_schema({"type": "number"})
    for good_n in ("0", "-0", "123", "-45.67", "1e10", "1.2E-3", "0.0"):
        assert _accepts_full(num_eng, good_n), f"Should accept number: {good_n}"
    for bad_n in ("+1", "01", "-01", "1.", ".5", "1e", "1e+", "NaN", "Infinity", "-Infinity", "123abc"):
        assert not _accepts_full(num_eng, bad_n), f"Should reject bad number: {bad_n}"

    # Bool must never match integer enum/const
    enum_eng = IncrementalGrammarEngine.from_json_schema({"enum": [1, 2, "yes"]})
    assert _accepts_full(enum_eng, "1")
    assert _accepts_full(enum_eng, '"yes"')
    assert _accepts_full(enum_eng, r'"\u0079es"')
    assert not _accepts_full(enum_eng, "true")
    assert not _accepts_full(enum_eng, "3")
    assert not _accepts_full(enum_eng, '"no"')


def test_json_schema_refs_defs_and_dos_guards() -> None:
    linked_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "v": {"type": "integer"},
                    "next": {
                        "anyOf": [
                            {"$ref": "#/$defs/Node"},
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["v", "next"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    eng = IncrementalGrammarEngine.from_json_schema(linked_schema, max_depth=DEFAULT_MAX_DEPTH)
    assert _accepts_full(eng, '{"v":1,"next":{"v":2,"next":{"v":3,"next":null}}}')
    assert not _accepts_full(eng, '{"v":1,"next":{"v":"bad","next":null}}')
    assert not _accepts_full(eng, '{"v":1}')

    # Runtime recursion depth guard: nesting > max_depth=4 is rejected cleanly
    shallow_eng = IncrementalGrammarEngine.from_json_schema(linked_schema, max_depth=4)
    deep_payload = '{"v":1,"next":' * 6 + "null" + "}" * 6
    assert not _accepts_full(shallow_eng, deep_payload)

    # Compile-time nesting DoS guard (depth 40 > max_depth=32)
    nested: dict[str, Any] = {"type": "integer"}
    for _ in range(40):
        nested = {"type": "object", "properties": {"a": nested}}
    with pytest.raises(GrammarLimitError):
        RecursiveJsonSchemaCompiler(max_depth=32).compile(nested)

    # Schema byte size guard
    with pytest.raises(GrammarLimitError):
        RecursiveJsonSchemaCompiler(max_schema_bytes=64).compile(
            {"type": "object", "properties": {"very_long_property_name": {"type": "string"}}}
        )

    # External $ref forbidden
    with pytest.raises(GrammarCompilationError):
        RecursiveJsonSchemaCompiler().compile({"$ref": "https://example.invalid/schema.json"})

    # Unproductive cyclic $ref rejected
    with pytest.raises(GrammarLimitError):
        RecursiveJsonSchemaCompiler().compile(
            {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}
        )


def test_gbnf_compiler_features_recursion_and_guards() -> None:
    grammar = r"""
    # Arithmetic expression grammar with recursion, classes, negated classes, quantifiers
    root ::= expr
    expr ::= term (ws ("+" | "-") ws term)*
    term ::= "(" ws expr ws ")" | number | word
    number ::= "-"? [0-9]+ ("." [0-9]+)?
    word ::= [a-zA-Z_] [a-zA-Z0-9_]*
    ws ::= [ \t]*
    """
    eng = IncrementalGrammarEngine.from_gbnf(grammar, max_depth=16)
    for ok in ("42", "-3.14", "foo + bar_1", "(1 + 2) - (x_0 + 3.5)"):
        assert _accepts_full(eng, ok), f"Expected GBNF valid: {ok!r}"
    for bad in ("", "1 +", "(1 + 2", "1 + 2)", "1..2", "+1"):
        assert not _accepts_full(eng, bad), f"Expected GBNF invalid: {bad!r}"

    # Negated character class + wildcard
    neg_eng = IncrementalGrammarEngine.from_gbnf('root ::= "<" [^>\\n]+ ">"')
    assert _accepts_full(neg_eng, "<hello world>")
    assert not _accepts_full(neg_eng, "<>")
    assert not _accepts_full(neg_eng, "<bad\nline>")

    # Pathological backtracking pattern (a+)+b finishes quickly in bounded Thompson NFA
    bt_eng = IncrementalGrammarEngine.from_gbnf('root ::= ("a"+)+ "b"')
    assert _accepts_full(bt_eng, "a" * 30 + "b")
    assert not _accepts_full(bt_eng, "a" * 30 + "c")

    # Recursion depth guard on balanced parentheses
    paren_eng = IncrementalGrammarEngine.from_gbnf('root ::= "(" root ")" | "x"', max_depth=3)
    assert _accepts_full(paren_eng, "(((x)))")
    assert not _accepts_full(paren_eng, "((((x))))")

    # Compile-time errors: missing root, undefined rule, unproductive cycle, size cap
    with pytest.raises(GrammarCompilationError):
        GbnfGrammarCompiler().compile('only_other ::= "hi"')
    with pytest.raises(GrammarCompilationError):
        GbnfGrammarCompiler().compile("root ::= missing_rule")
    with pytest.raises(GrammarLimitError):
        GbnfGrammarCompiler().compile("root ::= a\na ::= b\nb ::= a")
    with pytest.raises(GrammarLimitError):
        GbnfGrammarCompiler(max_grammar_bytes=16).compile('root ::= "0123456789abcdef"')


def test_gbnf_and_json_constrained_generation_and_masking() -> None:
    vocab = [
        "<eos>",   # 0
        "{",       # 1
        "}",       # 2
        '"ok"',    # 3
        ":",       # 4
        "true",    # 5
        "false",   # 6
        '"bad"',   # 7
        "GARBAGE", # 8
        "YES",     # 9
        "NO",      # 10
        "-",       # 11
        "123",     # 12
        "!",       # 13
    ]
    tok = _DummyTokenizer(vocab)

    # 1. GBNF constrained generation: force picking highest-logit allowed token (preferring garbage if unmasked!)
    gbnf = 'root ::= ("YES" | "NO") "-" "123"'
    eng = IncrementalGrammarEngine.from_gbnf(gbnf, tokenizer=tok, eos_token_ids=(0,))
    assert tok.decode_calls == len(vocab)

    # Second engine sharing same tokenizer hits module-level vocab cache (0 extra decode calls!)
    eng2 = IncrementalGrammarEngine.from_gbnf(gbnf, tokenizer=tok, eos_token_ids=(0,))
    assert tok.decode_calls == len(vocab)
    _ = eng2

    raw_logits = np.array([10.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 99.0, 2.0, 1.0, 0.5, 0.4, 50.0], dtype=np.float32)
    generated: list[str] = []
    for _ in range(10):
        mask = eng.allowed_token_mask()
        assert mask.dtype == np.uint64
        masked = eng.mask_logits(raw_logits)
        assert masked.dtype == np.float32
        # Unmasked logits had GARBAGE=99.0 and !=50.0; both MUST be -inf!
        assert np.isneginf(masked[8])
        assert np.isneginf(masked[13])
        # EOS masked until grammar is complete
        if not eng.is_complete():
            assert np.isneginf(masked[0])
        tid = int(np.argmax(masked))
        assert np.isfinite(masked[tid])
        assert eng.accept_token(tid)
        if tid == 0:
            break
        generated.append(vocab[tid])
    out_text = "".join(generated)
    assert out_text == "YES-123"
    assert eng.is_complete()

    # 2. JSON Schema constrained generation via from_response_format
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "status_check",
            "schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
    }
    jeng = IncrementalGrammarEngine.from_response_format(rf, tokenizer=tok, eos_token_ids=(0,))
    assert jeng.mode == "json_schema"
    j_out: list[str] = []
    for _ in range(10):
        masked = jeng.mask_logits(raw_logits)
        assert np.isneginf(masked[7])  # "bad" key masked out immediately
        assert np.isneginf(masked[8])  # GARBAGE masked out
        tid = int(np.argmax(masked))
        assert jeng.accept_token(tid)
        if tid == 0:
            break
        j_out.append(vocab[tid])
    parsed = json.loads("".join(j_out))
    assert parsed == {"ok": True}

    # 3. Native kernel hook invocation (mock adapter verifying 6-arg contract)
    seen_calls: list[tuple[int, int, int, int]] = []

    class _MockNativeCore:
        def nexus_grammar_fsm_mask_logits_f32(
            self,
            work: np.ndarray,
            vsz: int,
            ns: int,
            cur: int,
            bm: np.ndarray,
            wps: int,
        ) -> int:
            seen_calls.append((vsz, ns, cur, wps))
            bits = np.unpackbits(bm.ravel().view(np.uint8), bitorder="little")[:vsz]
            work[bits == 0] = np.float32(-np.inf)
            return 0

    jeng.reset()
    out_mock = jeng.mask_logits(raw_logits, native_core=_MockNativeCore())
    assert len(seen_calls) == 1
    assert seen_calls[0][0] == len(vocab)
    assert np.isneginf(out_mock[8])
    assert jeng.stats()["native_mask_calls"] == 1

    # Also test real loaded native core DLL if available on this host
    from nexus import native_ffi

    real_core = native_ffi.load_core_lib()
    if real_core is not None and getattr(real_core, "nexus_grammar_fsm_mask_logits_f32", None) is not None:
        jeng.reset()
        out_real = jeng.mask_logits(raw_logits, native_core=real_core)
        assert np.isneginf(out_real[8])
        assert np.isfinite(out_real[1])  # "{" allowed at start
        assert jeng.stats()["native_mask_calls"] == 2

    # 4. from_response_format gbnf & json_object
    g_rf = IncrementalGrammarEngine.from_response_format(
        {"type": "gbnf", "gbnf": 'root ::= "YES" | "NO"'}, tokenizer=tok
    )
    assert g_rf.mode == "gbnf"
    assert _accepts_full(g_rf, "NO")

    o_rf = IncrementalGrammarEngine.from_response_format({"type": "json_object"}, tokenizer=tok)
    assert _accepts_full(o_rf, '{"k":[1,2,3]}')


def test_grammar_v62_zero_sleep_ast_audit() -> None:
    for rel in (pathlib.Path("nexus/core/grammar_compiler.py"), pathlib.Path("bench/test_grammar_v62.py")):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "sleep":
                    if isinstance(fn.value, ast.Name) and fn.value.id in ("time", "asyncio"):
                        pytest.fail(f"Forbidden {fn.value.id}.sleep() in {rel}")
