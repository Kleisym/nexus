"""NEXUS v44.0 SINGULARITY — PEG Tool-Call Parser, Token Sanitizer & Chat Template Renderer.

Fixes real-world IDE / agentic runtime defects:
  1. `normalize_reasoning_params`: prevents Jinja template conflicts (maps
     `"medium"` -> `"low"` when unsupported; forces `enable_thinking=False`
     when `reasoning_effort == "off"`).
  2. `repair_json_arguments`: recovers trailing commas, single quotes, unquoted
     keys, and truncated braces without altering valid JSON.
  3. `PegToolCallParser`: parses XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`,
     JSON `<tool_call>{...}</tool_call>`, `<atem:function_calls>...</atem:function_calls>`,
     `<invoke name="...">...</invoke>`, and fenced tool JSON blocks.
  4. `StreamingTokenSanitizer`: stateful chunk-by-chunk special-token stripper,
     `<think>` router, and bounded (`max_buffer_chars=16384`) tool-tag buffer so
     an unclosed tag can NEVER swallow a response.
  5. `ChatTemplateRenderer`: sandboxed Jinja2 rendering when installed + pure-Python
     ChatML/tool-definitions fallback.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
)


def normalize_reasoning_params(
    reasoning_effort: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
    *,
    allowed_efforts: Sequence[str] = ("off", "low", "high", "xhigh"),
) -> dict[str, Any]:
    """Normalize `reasoning_effort` and `enable_thinking` to avoid template conflicts."""
    allowed = tuple(str(x).strip().lower() for x in allowed_efforts if str(x).strip())
    eff = str(reasoning_effort).strip().lower() if reasoning_effort is not None else None
    eth = bool(enable_thinking) if enable_thinking is not None else None

    if eff is not None:
        if eff in ("none", "disabled", "false", "0"):
            eff = "off"
        elif eff == "medium" and "medium" not in allowed:
            eff = "low" if "low" in allowed else (allowed[0] if allowed else "low")
        elif allowed and eff not in allowed:
            eff = "low" if "low" in allowed else allowed[0]

    if eff == "off":
        eth = False
    elif eth is False:
        eff = "off"
    elif eff in ("low", "medium", "high", "xhigh") and eth is None:
        eth = True

    out: dict[str, Any] = {}
    if eff is not None:
        out["reasoning_effort"] = eff
    if eth is not None:
        out["enable_thinking"] = eth
    return out


def repair_json_arguments(raw: Any) -> dict[str, Any]:
    """Parse tool-call JSON arguments, repairing common LLM formatting errors."""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    s = str(raw).strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"value": obj}
    except Exception:
        pass

    cand = s
    # Strip markdown fences
    if cand.startswith("```"):
        cand = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cand)
        cand = re.sub(r"\s*```$", "", cand).strip()
    # Replace trailing commas before } or ]
    cand = re.sub(r",\s*([}\]])", r"\1", cand)
    # Try again
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else {"value": obj}
    except Exception:
        pass

    # Quote unquoted keys & convert single quotes to double quotes conservatively
    cand2 = re.sub(r"(?<=[{,\s])([A-Za-z_][A-Za-z0-9_-]*)\s*:", r'"\1":', cand)
    if "'" in cand2 and '"' not in cand2:
        cand2 = cand2.replace("'", '"')
    elif "'" in cand2:
        cand2 = re.sub(r":\s*'([^']*)'", r': "\1"', cand2)
        cand2 = re.sub(r"'([A-Za-z_][A-Za-z0-9_-]*)'\s*:", r'"\1":', cand2)
    cand2 = re.sub(r",\s*([}\]])", r"\1", cand2)
    try:
        obj = json.loads(cand2)
        return obj if isinstance(obj, dict) else {"value": obj}
    except Exception:
        pass

    # Close missing braces / brackets
    open_curly = cand2.count("{") - cand2.count("}")
    open_sq = cand2.count("[") - cand2.count("]")
    if open_sq > 0 or open_curly > 0:
        closed = cand2 + ("]" * max(0, open_sq)) + ("}" * max(0, open_curly))
        closed = re.sub(r",\s*([}\]])", r"\1", closed)
        try:
            obj = json.loads(closed)
            return obj if isinstance(obj, dict) else {"value": obj}
        except Exception:
            pass

    return {"raw": s}


def _coerce_param_value(raw_val: str) -> Any:
    s = raw_val.strip()
    if s.startswith(("{", "[", '"')) or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", s):
        try:
            return float(s)
        except Exception:
            return s
    return raw_val.strip("\r\n") if ("\n" in raw_val and raw_val.startswith("\n") and raw_val.endswith("\n")) else s


def _make_call(name: str, arguments: Any, call_id: Optional[str] = None) -> dict[str, Any]:
    args_dict = repair_json_arguments(arguments)
    return {
        "id": call_id or f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": str(name).strip(),
            "arguments": json.dumps(args_dict, ensure_ascii=False),
        },
    }


_TOOL_BLOCK_RE = re.compile(
    r"<(tool_call|atem:function_calls|function_calls)>(.*?)</\1>",
    re.DOTALL | re.IGNORECASE,
)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_INVOKE_RE = re.compile(r'<invoke\s+name="([^"]+)"[^>]*>(.*?)</invoke>', re.DOTALL | re.IGNORECASE)
_INVOKE_PARAM_RE = re.compile(r'<parameter\s+name="([^"]+)"[^>]*>(.*?)</parameter>', re.DOTALL | re.IGNORECASE)
_FENCED_TOOL_RE = re.compile(r"```(?:tool_call|json_tool|function_call)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class PegToolCallParser:
    """Structured PEG-style fallback parser for XML, ATEM, JSON, and fenced tool calls."""

    def parse_block_body(self, body: str) -> list[dict[str, Any]]:
        inner = body.strip()
        calls: list[dict[str, Any]] = []
        if not inner:
            return calls

        # 1. <function=NAME><parameter=K>V</parameter></function>
        for fm in _XML_FUNC_RE.finditer(inner):
            fn_name = fm.group(1).strip().strip('"').strip("'")
            fbody = fm.group(2)
            params: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(fbody):
                pk = pm.group(1).strip().strip('"').strip("'")
                params[pk] = _coerce_param_value(pm.group(2))
            calls.append(_make_call(fn_name, params))
        if calls:
            return calls

        # 2. <invoke name="NAME"><parameter name="K">V</parameter></invoke>
        for im in _INVOKE_RE.finditer(inner):
            fn_name = im.group(1).strip()
            ibody = im.group(2)
            params = {}
            for pm in _INVOKE_PARAM_RE.finditer(ibody):
                params[pm.group(1).strip()] = _coerce_param_value(pm.group(2))
            calls.append(_make_call(fn_name, params))
        if calls:
            return calls

        # 3. JSON object or array payload
        obj: Any = None
        try:
            obj = json.loads(inner)
        except Exception:
            repaired = repair_json_arguments(inner)
            if "raw" not in repaired:
                obj = repaired
        if isinstance(obj, dict):
            if "name" in obj:
                calls.append(_make_call(obj["name"], obj.get("arguments", obj.get("parameters", obj.get("input", {}))), obj.get("id")))
            elif isinstance(obj.get("function"), dict) and "name" in obj["function"]:
                fn = obj["function"]
                calls.append(_make_call(fn["name"], fn.get("arguments", fn.get("parameters", {})), obj.get("id")))
            elif isinstance(obj.get("tool_calls"), list):
                for item in obj["tool_calls"]:
                    if isinstance(item, dict):
                        fn = item.get("function", item)
                        if isinstance(fn, dict) and fn.get("name"):
                            calls.append(_make_call(fn["name"], fn.get("arguments", fn.get("parameters", {})), item.get("id")))
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    fn = item.get("function", item)
                    if isinstance(fn, dict) and fn.get("name"):
                        calls.append(_make_call(fn["name"], fn.get("arguments", fn.get("parameters", {})), item.get("id")))
        return calls

    def parse(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """Extract all tool calls and return `(clean_visible_text, tool_calls)`."""
        if not text:
            return "", []
        calls: list[dict[str, Any]] = []

        def _repl_block(m: re.Match[str]) -> str:
            parsed = self.parse_block_body(m.group(2))
            if parsed:
                calls.extend(parsed)
                return ""
            return m.group(0)

        cleaned = _TOOL_BLOCK_RE.sub(_repl_block, text)

        def _repl_invoke(m: re.Match[str]) -> str:
            params: dict[str, Any] = {}
            for pm in _INVOKE_PARAM_RE.finditer(m.group(2)):
                params[pm.group(1).strip()] = _coerce_param_value(pm.group(2))
            calls.append(_make_call(m.group(1).strip(), params))
            return ""

        cleaned = _INVOKE_RE.sub(_repl_invoke, cleaned)

        def _repl_fenced(m: re.Match[str]) -> str:
            parsed = self.parse_block_body(m.group(1))
            if parsed:
                calls.extend(parsed)
                return ""
            return m.group(0)

        cleaned = _FENCED_TOOL_RE.sub(_repl_fenced, cleaned)
        return cleaned.strip(), calls


@dataclass
class SanitizedDelta:
    """One sanitized streaming output event."""

    text: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    overflow_flushed: bool = False


class StreamingTokenSanitizer:
    """Chunk-safe special-token stripper, `<think>` router & bounded tool-tag buffer."""

    _OPEN_TAGS: tuple[tuple[str, str], ...] = (
        ("<think>", "</think>"),
        ("<\uff5cDSML\uff5cfunction_calls>", "</\uff5cDSML\uff5cfunction_calls>"),
        ("<|DSML|function_calls>", "</|DSML|function_calls>"),
        ("<tool_call>", "</tool_call>"),
        ("<atem:function_calls>", "</atem:function_calls>"),
        ("<function_calls>", "</function_calls>"),
    )

    def __init__(
        self,
        *,
        max_buffer_chars: int = 16384,
        parse_tools: bool = True,
        strip_special_tokens: bool = True,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self.max_buffer_chars = max(64, int(max_buffer_chars))
        self.parse_tools = bool(parse_tools)
        self.strip_special_tokens = bool(strip_special_tokens)
        self.special_tokens = tuple(special_tokens)
        self._parser = PegToolCallParser()
        self._buf: str = ""
        self._mode: str = "text"  # "text" | "think" | "tool"
        self._active_close: str = ""
        self._max_prefix_len = max(
            max((len(t) for t in self.special_tokens), default=0),
            max((len(o) for o, _ in self._OPEN_TAGS), default=0),
        )
        self.overflow_flushes: int = 0

    def _strip_known_specials(self, s: str) -> str:
        if not self.strip_special_tokens or not s:
            return s
        for tok in self.special_tokens:
            if tok in s:
                s = s.replace(tok, "")
        return s

    def _partial_tag_tail(self, s: str) -> int:
        """Return start index of any possible incomplete `<...` tag suffix."""
        lt = s.rfind("<")
        if lt < 0:
            return len(s)
        tail = s[lt:]
        if len(tail) > self._max_prefix_len:
            return len(s)
        for tok in self.special_tokens:
            if tok.startswith(tail) and len(tail) < len(tok):
                return lt
        for open_tag, close_tag in self._OPEN_TAGS:
            if open_tag.startswith(tail) and len(tail) < len(open_tag):
                return lt
            if self._mode != "text" and close_tag.startswith(tail) and len(tail) < len(close_tag):
                return lt
        return len(s)

    def feed(self, chunk: str) -> SanitizedDelta:
        out_text: list[str] = []
        out_reason: list[str] = []
        out_calls: list[dict[str, Any]] = []
        overflow = False

        if chunk:
            self._buf += chunk

        while self._buf:
            if self._mode == "text":
                # Strip complete special tokens immediately before scanning open tags.
                if self.strip_special_tokens:
                    self._buf = self._strip_known_specials(self._buf)
                best_pos = -1
                best_open = ""
                best_close = ""
                for open_tag, close_tag in self._OPEN_TAGS:
                    if not self.parse_tools and open_tag != "<think>":
                        continue
                    pos = self._buf.find(open_tag)
                    if pos >= 0 and (best_pos < 0 or pos < best_pos):
                        best_pos = pos
                        best_open = open_tag
                        best_close = close_tag
                if best_pos >= 0:
                    if best_pos > 0:
                        out_text.append(self._buf[:best_pos])
                    self._buf = self._buf[best_pos + len(best_open) :]
                    self._mode = "think" if best_open == "<think>" else "tool"
                    self._active_close = best_close
                    continue
                cut = self._partial_tag_tail(self._buf)
                if cut > 0:
                    out_text.append(self._buf[:cut])
                    self._buf = self._buf[cut:]
                break

            if self._mode == "think":
                cpos = self._buf.find(self._active_close)
                if cpos >= 0:
                    out_reason.append(self._strip_known_specials(self._buf[:cpos]))
                    self._buf = self._buf[cpos + len(self._active_close) :]
                    self._mode = "text"
                    self._active_close = ""
                    continue
                if len(self._buf) > self.max_buffer_chars:
                    out_reason.append(self._strip_known_specials(self._buf))
                    self._buf = ""
                    self._mode = "text"
                    self._active_close = ""
                    overflow = True
                    self.overflow_flushes += 1
                    break
                cut = self._partial_tag_tail(self._buf)
                if cut > 0:
                    out_reason.append(self._strip_known_specials(self._buf[:cut]))
                    self._buf = self._buf[cut:]
                break

            # self._mode == "tool"
            cpos = self._buf.find(self._active_close)
            if cpos >= 0:
                body = self._buf[:cpos]
                close_tag = self._active_close
                self._buf = self._buf[cpos + len(close_tag) :]
                self._mode = "text"
                self._active_close = ""
                if "DSML" in close_tag:
                    parsed = DsmlToolCallParser().parse_block_body(body)
                else:
                    parsed = self._parser.parse_block_body(body)
                if parsed:
                    out_calls.extend(parsed)
                else:
                    out_text.append(self._strip_known_specials(body))
                continue
            if len(self._buf) > self.max_buffer_chars:
                # Hard bound: unclosed tag MUST NOT swallow the response!
                out_text.append(self._strip_known_specials(self._buf))
                self._buf = ""
                self._mode = "text"
                self._active_close = ""
                overflow = True
                self.overflow_flushes += 1
                break
            break

        return SanitizedDelta(
            text="".join(out_text),
            reasoning="".join(out_reason),
            tool_calls=out_calls,
            overflow_flushed=overflow,
        )

    def flush(self) -> SanitizedDelta:
        if not self._buf:
            self._mode = "text"
            self._active_close = ""
            return SanitizedDelta()
        rem = self._strip_known_specials(self._buf)
        mode = self._mode
        close_tag = self._active_close
        self._buf = ""
        self._mode = "text"
        self._active_close = ""
        if mode == "think":
            return SanitizedDelta(reasoning=rem)
        if mode == "tool" and self.parse_tools:
            if "DSML" in close_tag or "DSML" in rem:
                parsed = DsmlToolCallParser().parse_block_body(rem)
            else:
                parsed = self._parser.parse_block_body(rem)
            if parsed:
                return SanitizedDelta(tool_calls=parsed)
        return SanitizedDelta(text=rem)


# ---------------------------------------------------------------------------
# NEXUS v59.0 FRONTIER — Parallel DSML Tool Parser & Thinking Block Splitter
# ---------------------------------------------------------------------------
_DSML_BAR = r"(?:\uff5c|\|)"
_DSML_FC_BLOCK_RE = re.compile(
    rf"<{_DSML_BAR}DSML{_DSML_BAR}function_calls\s*>(.*?)</{_DSML_BAR}DSML{_DSML_BAR}function_calls\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_INVOKE_RE = re.compile(
    rf"<{_DSML_BAR}DSML{_DSML_BAR}invoke\s+([^>]*?)>(.*?)</{_DSML_BAR}DSML{_DSML_BAR}invoke\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_PARAM_RE = re.compile(
    rf"<{_DSML_BAR}DSML{_DSML_BAR}parameter\s+([^>]*?)>(.*?)</{_DSML_BAR}DSML{_DSML_BAR}parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)
_DSML_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'>]+))')
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_XML_JSON_TOOL_CALL_RE = re.compile(r"<tool_call\s*>(.*?)</tool_call\s*>", re.DOTALL | re.IGNORECASE)


def _parse_tag_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in _DSML_ATTR_RE.finditer(attr_str or ""):
        k = m.group(1).strip().lower()
        v = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        attrs[k] = v
    return attrs


def _convert_dsml_param_value(raw_val: str, string_attr: Optional[str]) -> Any:
    """Convert DSML parameter text honoring explicit `string="true|false"` semantics."""
    if string_attr is not None:
        flag = string_attr.strip().lower()
        if flag == "true":
            return raw_val
        if flag == "false":
            stripped = raw_val.strip()
            if not stripped:
                return ""
            low = stripped.lower()
            if low == "true":
                return True
            if low == "false":
                return False
            if low == "null":
                return None
            try:
                return json.loads(stripped)
            except Exception:
                pass
            if re.fullmatch(r"-?\d+", stripped):
                try:
                    return int(stripped)
                except Exception:
                    return raw_val
            if re.fullmatch(r"-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", stripped):
                try:
                    return float(stripped)
                except Exception:
                    return raw_val
            return raw_val
    return _coerce_param_value(raw_val)


def split_thinking_blocks(text: str) -> tuple[str, str]:
    """Split `<think>...</think>` reasoning blocks from visible content.

    Handles multiple `<think>` blocks and an unclosed trailing `<think>` block.
    Returns `(visible_text, reasoning_text)`.
    """
    if not text:
        return "", ""
    thoughts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        thoughts.append(m.group(1))
        return ""

    visible = _THINK_BLOCK_RE.sub(_collect, text)
    # Handle an unclosed trailing <think> tag cleanly.
    open_idx = visible.lower().find("<think>")
    if open_idx >= 0:
        thoughts.append(visible[open_idx + len("<think>") :])
        visible = visible[:open_idx]
    reasoning = "\n".join(t.strip() for t in thoughts if t is not None and t.strip())
    return visible.strip(), reasoning


class DsmlToolCallParser:
    """Parallel DSML (`<\uff5cDSML\uff5cfunction_calls>` / `<|DSML|function_calls>`) & `<tool_call>` parser."""

    def parse_block_body(self, body: str) -> list[dict[str, Any]]:
        """Parse zero or more parallel `<DSML invoke>` entries inside a `function_calls` block."""
        if not body:
            return []
        calls: list[dict[str, Any]] = []
        for im in _DSML_INVOKE_RE.finditer(body):
            inv_attrs = _parse_tag_attrs(im.group(1))
            fn_name = str(inv_attrs.get("name") or "").strip()
            if not fn_name:
                continue
            call_id = inv_attrs.get("id") or None
            inv_body = im.group(2)
            params: dict[str, Any] = {}
            for pm in _DSML_PARAM_RE.finditer(inv_body):
                p_attrs = _parse_tag_attrs(pm.group(1))
                p_name = str(p_attrs.get("name") or "").strip()
                if not p_name:
                    continue
                params[p_name] = _convert_dsml_param_value(pm.group(2), p_attrs.get("string"))
            calls.append(_make_call(fn_name, params, call_id))
        return calls

    def parse(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """Extract parallel DSML and XML `<tool_call>` invocations from `text`."""
        if not text:
            return "", []
        calls: list[dict[str, Any]] = []

        def _repl_dsml_block(m: re.Match[str]) -> str:
            parsed = self.parse_block_body(m.group(1))
            if parsed:
                calls.extend(parsed)
                return ""
            return m.group(0)

        cleaned = _DSML_FC_BLOCK_RE.sub(_repl_dsml_block, text)

        def _repl_dsml_invoke(m: re.Match[str]) -> str:
            inv_attrs = _parse_tag_attrs(m.group(1))
            fn_name = str(inv_attrs.get("name") or "").strip()
            if not fn_name:
                return m.group(0)
            params: dict[str, Any] = {}
            for pm in _DSML_PARAM_RE.finditer(m.group(2)):
                p_attrs = _parse_tag_attrs(pm.group(1))
                p_name = str(p_attrs.get("name") or "").strip()
                if not p_name:
                    continue
                params[p_name] = _convert_dsml_param_value(pm.group(2), p_attrs.get("string"))
            calls.append(_make_call(fn_name, params, inv_attrs.get("id") or None))
            return ""

        cleaned = _DSML_INVOKE_RE.sub(_repl_dsml_invoke, cleaned)

        peg = PegToolCallParser()

        def _repl_xml_tc(m: re.Match[str]) -> str:
            parsed = peg.parse_block_body(m.group(1))
            if parsed:
                calls.extend(parsed)
                return ""
            return m.group(0)

        cleaned = _XML_JSON_TOOL_CALL_RE.sub(_repl_xml_tc, cleaned)
        return cleaned.strip(), calls


def parse_tool_calls_universal(
    text: str,
    *,
    strip_thinking: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse DSML (fullwidth/ASCII), XML `<tool_call>`, ATEM, `<invoke>`, and fenced tool calls."""
    if not text:
        return "", []
    work = text
    if strip_thinking:
        work, _reasoning = split_thinking_blocks(work)
    dsml_parser = DsmlToolCallParser()
    cleaned, calls = dsml_parser.parse(work)
    peg_cleaned, peg_calls = PegToolCallParser().parse(cleaned)
    if peg_calls:
        calls.extend(peg_calls)
        cleaned = peg_cleaned
    return cleaned.strip(), calls


class StreamingToolCallState:
    """Chunk-safe streaming parser for `<think>`, parallel DSML, and XML/ATEM tool calls.

    Never drops text or crashes on malformed or partial trailing chunks; enforces a
    bounded tag buffer so an unclosed open tag cannot stall output indefinitely.
    """

    _TAGS: tuple[tuple[str, str, str], ...] = (
        ("<think>", "</think>", "think"),
        ("<\uff5cDSML\uff5cfunction_calls>", "</\uff5cDSML\uff5cfunction_calls>", "dsml"),
        ("<|DSML|function_calls>", "</|DSML|function_calls>", "dsml"),
        ("<tool_call>", "</tool_call>", "peg"),
        ("<atem:function_calls>", "</atem:function_calls>", "peg"),
        ("<function_calls>", "</function_calls>", "peg"),
    )

    def __init__(
        self,
        *,
        max_buffer_chars: int = 65536,
        parse_tools: bool = True,
        strip_special_tokens: bool = True,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self.max_buffer_chars = max(128, int(max_buffer_chars))
        self.parse_tools = bool(parse_tools)
        self.strip_special_tokens = bool(strip_special_tokens)
        self.special_tokens = tuple(special_tokens)
        self._dsml = DsmlToolCallParser()
        self._peg = PegToolCallParser()
        self._buf: str = ""
        self._mode: str = "text"  # "text" | "think" | "dsml" | "peg"
        self._active_close: str = ""
        self._max_prefix_len = max(
            max((len(t) for t in self.special_tokens), default=0),
            max((len(o) for o, _, _ in self._TAGS), default=0),
            max((len(c) for _, c, _ in self._TAGS), default=0),
        )
        self.tool_calls_parsed: int = 0
        self.overflow_flushes: int = 0

    def reset(self) -> None:
        self._buf = ""
        self._mode = "text"
        self._active_close = ""

    def _strip_specials(self, s: str) -> str:
        if not self.strip_special_tokens or not s:
            return s
        for tok in self.special_tokens:
            if tok in s:
                s = s.replace(tok, "")
        return s

    def _partial_prefix_cut(self, s: str) -> int:
        lt = s.rfind("<")
        if lt < 0:
            return len(s)
        tail = s[lt:]
        if len(tail) > self._max_prefix_len:
            return len(s)
        if self.strip_special_tokens:
            for tok in self.special_tokens:
                if tok.startswith(tail) and len(tail) < len(tok):
                    return lt
        for open_tag, close_tag, kind in self._TAGS:
            if not self.parse_tools and kind != "think":
                continue
            if self._mode == "text" and open_tag.startswith(tail) and len(tail) < len(open_tag):
                return lt
            if self._mode != "text" and close_tag == self._active_close and close_tag.startswith(tail) and len(tail) < len(close_tag):
                return lt
        return len(s)

    def feed(self, chunk: str) -> SanitizedDelta:
        out_text: list[str] = []
        out_reason: list[str] = []
        out_calls: list[dict[str, Any]] = []
        overflow = False
        if chunk:
            self._buf += chunk

        while self._buf:
            if self._mode == "text":
                if self.strip_special_tokens:
                    self._buf = self._strip_specials(self._buf)
                best_pos = -1
                best_open = ""
                best_close = ""
                best_kind = ""
                for open_tag, close_tag, kind in self._TAGS:
                    if not self.parse_tools and kind != "think":
                        continue
                    pos = self._buf.find(open_tag)
                    if pos >= 0 and (best_pos < 0 or pos < best_pos):
                        best_pos = pos
                        best_open = open_tag
                        best_close = close_tag
                        best_kind = kind
                if best_pos >= 0:
                    if best_pos > 0:
                        out_text.append(self._buf[:best_pos])
                    self._buf = self._buf[best_pos + len(best_open) :]
                    self._mode = best_kind
                    self._active_close = best_close
                    continue
                cut = self._partial_prefix_cut(self._buf)
                if cut > 0:
                    out_text.append(self._buf[:cut])
                    self._buf = self._buf[cut:]
                break

            if self._mode == "think":
                cpos = self._buf.find(self._active_close)
                if cpos >= 0:
                    out_reason.append(self._strip_specials(self._buf[:cpos]))
                    self._buf = self._buf[cpos + len(self._active_close) :]
                    self._mode = "text"
                    self._active_close = ""
                    continue
                if len(self._buf) > self.max_buffer_chars:
                    out_reason.append(self._strip_specials(self._buf))
                    self._buf = ""
                    self._mode = "text"
                    self._active_close = ""
                    overflow = True
                    self.overflow_flushes += 1
                    break
                cut = self._partial_prefix_cut(self._buf)
                if cut > 0:
                    out_reason.append(self._strip_specials(self._buf[:cut]))
                    self._buf = self._buf[cut:]
                break

            # Tool block mode ("dsml" | "peg")
            cpos = self._buf.find(self._active_close)
            if cpos >= 0:
                body = self._buf[:cpos]
                mode_cur = self._mode
                self._buf = self._buf[cpos + len(self._active_close) :]
                self._mode = "text"
                self._active_close = ""
                parsed = self._dsml.parse_block_body(body) if mode_cur == "dsml" else self._peg.parse_block_body(body)
                if parsed:
                    self.tool_calls_parsed += len(parsed)
                    out_calls.extend(parsed)
                else:
                    out_text.append(self._strip_specials(body))
                continue
            if len(self._buf) > self.max_buffer_chars:
                out_text.append(self._strip_specials(self._buf))
                self._buf = ""
                self._mode = "text"
                self._active_close = ""
                overflow = True
                self.overflow_flushes += 1
                break
            break

        return SanitizedDelta(
            text="".join(out_text),
            reasoning="".join(out_reason),
            tool_calls=out_calls,
            overflow_flushed=overflow,
        )

    def flush(self) -> SanitizedDelta:
        if not self._buf:
            self._mode = "text"
            self._active_close = ""
            return SanitizedDelta()
        rem = self._strip_specials(self._buf)
        mode = self._mode
        self._buf = ""
        self._mode = "text"
        self._active_close = ""
        if mode == "think":
            return SanitizedDelta(reasoning=rem)
        if mode == "dsml" and self.parse_tools:
            parsed = self._dsml.parse_block_body(rem)
            if parsed:
                self.tool_calls_parsed += len(parsed)
                return SanitizedDelta(tool_calls=parsed)
        elif mode == "peg" and self.parse_tools:
            parsed = self._peg.parse_block_body(rem)
            if parsed:
                self.tool_calls_parsed += len(parsed)
                return SanitizedDelta(tool_calls=parsed)
        return SanitizedDelta(text=rem)


class ChatTemplateRenderer:
    """Sandboxed Jinja2 chat-template renderer with pure-Python ChatML/tool fallback."""

    def __init__(self, template: Optional[str] = None) -> None:
        self.template = str(template) if template else None
        self._compiled: Any = None
        if self.template:
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                self._compiled = env.from_string(self.template)
            except Exception:
                self._compiled = None

    def render(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        norm = normalize_reasoning_params(reasoning_effort, enable_thinking)
        if self._compiled is not None:
            try:
                return str(
                    self._compiled.render(
                        messages=list(messages),
                        tools=list(tools) if tools else None,
                        add_generation_prompt=bool(add_generation_prompt),
                        **norm,
                    )
                )
            except Exception:
                pass
        # Deterministic ChatML + tool-definition fallback
        parts: list[str] = []
        if tools:
            tool_json = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"))
            parts.append(f"<|im_start|>system\nAvailable tools:\n{tool_json}\nUse <tool_call>...</tool_call> to invoke.<|im_end|>\n")
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if isinstance(content, list):
                content_s = "\n".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in content
                )
            else:
                content_s = str(content or "")
            if m.get("tool_calls"):
                tc_s = json.dumps(m["tool_calls"], ensure_ascii=False, separators=(",", ":"))
                content_s = f"{content_s}\n<tool_call>{tc_s}</tool_call>" if content_s else f"<tool_call>{tc_s}</tool_call>"
            parts.append(f"<|im_start|>{role}\n{content_s}<|im_end|>\n")
        if add_generation_prompt:
            eff_think = norm.get("enable_thinking", True)
            if eff_think is False:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "".join(parts)


__all__ = [
    "ChatTemplateRenderer",
    "DEFAULT_SPECIAL_TOKENS",
    "DsmlToolCallParser",
    "PegToolCallParser",
    "SanitizedDelta",
    "StreamingTokenSanitizer",
    "StreamingToolCallState",
    "normalize_reasoning_params",
    "parse_tool_calls_universal",
    "repair_json_arguments",
    "split_thinking_blocks",
]
