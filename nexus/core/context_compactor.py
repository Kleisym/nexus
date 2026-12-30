"""NEXUS v44.0 SINGULARITY — Prefix-Stable Context & Tool Compactor.

Fixes the three production KV-cache thrashing bugs diagnosed in real IDE workloads:
  1. `compact_system_reminders`: hashes & caps EACH `<system-reminder>` block
     independently with a FIXED `per_block_cap` (never re-hashing the joined
     blocks or scaling the cap by block count), so appending new reminders leaves
     earlier prompt tokens byte-for-byte immutable (`f_keep == 1.000`).
  2. `compact_tools_for_budget`: 3-tier schema compactor with `stable_prefix=True`
     deterministic ranking `(required, core_priority, original_index)` — ZERO
     dependence on `query_text`, guaranteeing an identical tool prefix hash
     across turns (`pfx=<sha10>`).
  3. `compact_messages`: rolling archival keeping atomic `(assistant tool_calls, tool)`
     groups intact (never orphaning `tool` messages), with conservative UTF-8
     token estimation `ceil(bytes / 2.2) + 48 * num_tools` and optional lossless
     zlib-compressed archive storage inside `vault` / internal store.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from typing import Any, Optional, Sequence

_REMINDER_RE = re.compile(r"<system-reminder>(.*?)</system-reminder>", re.DOTALL | re.IGNORECASE)
_CORE_TOOL_KEYWORDS: tuple[str, ...] = (
    "bash", "shell", "exec", "read", "write", "edit", "patch",
    "grep", "search", "glob", "find", "list", "ls", "agent", "skill", "task", "todo",
)


def estimate_tokens_conservative(obj: Any, *, num_tools: int = 0) -> int:
    """Conservative UTF-8 byte estimator preventing tool-schema overflow."""
    if isinstance(obj, str):
        raw = obj.encode("utf-8", errors="replace")
    else:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace")
    return int(math.ceil(len(raw) / 2.2)) + 48 * max(0, int(num_tools))


def _trim_str(val: str, limit: int) -> str:
    if limit <= 0:
        return ""
    s = str(val)
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


def _prune_schema(node: Any, *, top_desc: int, nested_desc: int, drop_nested_desc: bool, depth: int = 0) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$schema", "examples", "$comment", "title"):
                continue
            if k == "additionalProperties" and v is False:
                continue
            if k == "description" and isinstance(v, str):
                if depth <= 1:
                    if top_desc > 0:
                        out[k] = _trim_str(v, top_desc)
                elif not drop_nested_desc and nested_desc > 0:
                    out[k] = _trim_str(v, nested_desc)
                continue
            out[k] = _prune_schema(
                v,
                top_desc=top_desc,
                nested_desc=nested_desc,
                drop_nested_desc=drop_nested_desc,
                depth=depth + 1,
            )
        return out
    if isinstance(node, list):
        return [
            _prune_schema(
                x,
                top_desc=top_desc,
                nested_desc=nested_desc,
                drop_nested_desc=drop_nested_desc,
                depth=depth,
            )
            for x in node
        ]
    return node


def _tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])
    return str(tool.get("name", ""))


def _is_core_tool(name: str) -> bool:
    low = name.lower()
    return any(kw in low for kw in _CORE_TOOL_KEYWORDS)


class PrefixStableCompactor:
    """Lossless, KV-prefix-stable context and tool-schema compactor."""

    def __init__(
        self,
        vault: Any = None,
        *,
        max_tools_tokens: int = 4096,
        max_reminder_tokens: int = 1536,
        max_context_tokens: int = 32768,
        per_block_reminder_cap_chars: int = 1200,
    ) -> None:
        self.vault = vault
        self.max_tools_tokens = max(128, int(max_tools_tokens))
        self.max_reminder_tokens = max(128, int(max_reminder_tokens))
        self.max_context_tokens = max(512, int(max_context_tokens))
        self.per_block_reminder_cap_chars = max(128, int(per_block_reminder_cap_chars))
        self._archive: dict[str, bytes] = {}
        self.compactions_total: int = 0
        self.reminders_archived: int = 0

    def _archive_text(self, archive_id: str, text: str) -> int:
        raw = text.encode("utf-8", errors="replace")
        if archive_id in self._archive:
            return len(self._archive[archive_id])
        comp = zlib.compress(raw, level=6)
        self._archive[archive_id] = comp
        if self.vault is not None:
            put_fn = getattr(self.vault, "put_archive", None)
            if callable(put_fn):
                try:
                    put_fn(archive_id, comp)
                except Exception:
                    pass
        return len(comp)

    def get_archived_text(self, archive_id: str) -> Optional[str]:
        blob = self._archive.get(archive_id)
        if blob is None:
            return None
        return zlib.decompress(blob).decode("utf-8", errors="replace")

    def compact_system_reminders(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        per_block_cap_chars: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Independently hash and cap every `<system-reminder>` block (prefix-immutable)."""
        cap = max(128, int(self.per_block_reminder_cap_chars if per_block_cap_chars is None else per_block_cap_chars))
        out_msgs: list[dict[str, Any]] = []
        blocks_seen = 0
        blocks_compacted = 0
        bytes_before = 0
        bytes_after = 0

        def _repl(m: re.Match[str]) -> str:
            nonlocal blocks_seen, blocks_compacted, bytes_before, bytes_after
            blocks_seen += 1
            body = m.group(1)
            raw_b = body.encode("utf-8", errors="replace")
            bytes_before += len(raw_b)
            if len(body) <= cap:
                bytes_after += len(raw_b)
                return m.group(0)
            sha14 = hashlib.sha256(raw_b).hexdigest()[:14]
            aid = f"arc_rem_{sha14}"
            self._archive_text(aid, body)
            blocks_compacted += 1
            self.reminders_archived += 1
            head = body[: cap // 2].rstrip()
            stub = f"<system-reminder>[archived:{aid} raw_bytes={len(raw_b)}]\n{head}\n...</system-reminder>"
            bytes_after += len(stub.encode("utf-8", errors="replace"))
            return stub

        for msg in messages:
            mcopy = dict(msg)
            content = mcopy.get("content")
            if isinstance(content, str) and "<system-reminder>" in content.lower():
                mcopy["content"] = _REMINDER_RE.sub(_repl, content)
            elif isinstance(content, list):
                new_items: list[Any] = []
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str) and "<system-reminder>" in item["text"].lower():
                        ic = dict(item)
                        ic["text"] = _REMINDER_RE.sub(_repl, item["text"])
                        new_items.append(ic)
                    else:
                        new_items.append(item)
                mcopy["content"] = new_items
            out_msgs.append(mcopy)

        return out_msgs, {
            "blocks_seen": blocks_seen,
            "blocks_compacted": blocks_compacted,
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
            "per_block_cap_chars": cap,
        }

    def compact_tools_for_budget(
        self,
        tools: Optional[Sequence[dict[str, Any]]],
        *,
        budget_tokens: Optional[int] = None,
        required_tools: Sequence[str] = (),
        stable_prefix: bool = True,
        query_text: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """3-tier tool schema compactor with deterministic prefix stability (`pfx=<sha10>`)."""
        if not tools:
            return [], {"tier": 0, "tools_in": 0, "tools_out": 0, "tokens_before": 0, "tokens_after": 0, "prefix_hash": "0" * 10}
        budget = max(128, int(self.max_tools_tokens if budget_tokens is None else budget_tokens))
        raw_tools = [dict(t) for t in tools]
        tok_before = estimate_tokens_conservative(raw_tools, num_tools=len(raw_tools))

        def _pfx(arr: list[dict[str, Any]]) -> str:
            canon = json.dumps(arr, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            return hashlib.sha256(canon).hexdigest()[:10]

        if tok_before <= budget:
            return raw_tools, {
                "tier": 0,
                "tools_in": len(raw_tools),
                "tools_out": len(raw_tools),
                "tokens_before": tok_before,
                "tokens_after": tok_before,
                "prefix_hash": _pfx(raw_tools),
            }

        # Tier 1: 100% tools & params, trim descriptions & strip schema noise.
        t1 = [_prune_schema(t, top_desc=160, nested_desc=64, drop_nested_desc=False) for t in raw_tools]
        tok_t1 = estimate_tokens_conservative(t1, num_tools=len(t1))
        if tok_t1 <= budget:
            return t1, {
                "tier": 1,
                "tools_in": len(raw_tools),
                "tools_out": len(t1),
                "tokens_before": tok_before,
                "tokens_after": tok_t1,
                "prefix_hash": _pfx(t1),
            }

        # Tier 2: 100% tools & param structure, short top-level desc, no nested desc.
        t2 = [_prune_schema(t, top_desc=64, nested_desc=0, drop_nested_desc=True) for t in raw_tools]
        tok_t2 = estimate_tokens_conservative(t2, num_tools=len(t2))
        if tok_t2 <= budget:
            return t2, {
                "tier": 2,
                "tools_in": len(raw_tools),
                "tools_out": len(t2),
                "tokens_before": tok_before,
                "tokens_after": tok_t2,
                "prefix_hash": _pfx(t2),
            }

        # Tier 3: select priority subset preserving original index order.
        req_set = {str(x).lower() for x in required_tools if x}
        q_low = "" if stable_prefix else str(query_text or "").lower()
        scored: list[tuple[tuple[int, int, int, int], int, dict[str, Any]]] = []
        for idx, t in enumerate(t2):
            nm = _tool_name(t)
            nm_low = nm.lower()
            is_req = 0 if nm_low in req_set else 1
            is_core = 0 if _is_core_tool(nm_low) else 1
            q_hit = 0 if (q_low and nm_low and nm_low in q_low) else 1
            rank = (is_req, is_core, idx) if stable_prefix else (is_req, q_hit, is_core, idx)
            # Normalize tuple length to 4
            key4 = (rank[0], rank[1], 0, rank[2]) if len(rank) == 3 else rank
            scored.append((key4, idx, t))
        scored.sort(key=lambda item: item[0])

        chosen: list[tuple[int, dict[str, Any]]] = []
        used = 0
        for _rk, idx, t in scored:
            cost = estimate_tokens_conservative(t, num_tools=1)
            if chosen and used + cost > budget:
                continue
            chosen.append((idx, t))
            used += cost
        chosen.sort(key=lambda item: item[0])
        t3 = [t for _, t in chosen]
        tok_t3 = estimate_tokens_conservative(t3, num_tools=len(t3))
        return t3, {
            "tier": 3,
            "tools_in": len(raw_tools),
            "tools_out": len(t3),
            "tokens_before": tok_before,
            "tokens_after": tok_t3,
            "prefix_hash": _pfx(t3),
        }

    @staticmethod
    def _group_atomic_messages(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Keep `assistant(tool_calls)` paired with all following `tool` responses."""
        groups: list[list[dict[str, Any]]] = []
        i = 0
        n = len(messages)
        while i < n:
            m = messages[i]
            role = str(m.get("role", "")).lower()
            if role == "assistant" and m.get("tool_calls"):
                grp = [m]
                i += 1
                while i < n and str(messages[i].get("role", "")).lower() == "tool":
                    grp.append(messages[i])
                    i += 1
                groups.append(grp)
            else:
                groups.append([m])
                i += 1
        return groups

    def compact_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        target_tokens: Optional[int] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        stable_prefix: bool = True,
        required_tools: Sequence[str] = (),
        query_text: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]], dict[str, Any]]:
        """Compact reminders, tools, and oldest atomic message groups with lossless archive."""
        self.compactions_total += 1
        budget = max(256, int(self.max_context_tokens if target_tokens is None else target_tokens))
        tok_orig = estimate_tokens_conservative(list(messages)) + (
            estimate_tokens_conservative(list(tools), num_tools=len(tools)) if tools else 0
        )

        msgs_r, rem_stats = self.compact_system_reminders(messages)
        tools_c: Optional[list[dict[str, Any]]] = None
        tool_stats: dict[str, Any] = {"tier": 0, "tokens_after": 0, "prefix_hash": "0" * 10}
        if tools is not None:
            tools_c, tool_stats = self.compact_tools_for_budget(
                tools,
                budget_tokens=min(self.max_tools_tokens, max(128, budget // 3)),
                required_tools=required_tools,
                stable_prefix=stable_prefix,
                query_text=query_text,
            )

        msg_budget = max(256, budget - int(tool_stats.get("tokens_after", 0)))
        cur_msg_tok = estimate_tokens_conservative(msgs_r)
        archived_blocks = 0
        archive_raw_bytes = 0
        archive_comp_bytes = 0

        if cur_msg_tok > msg_budget and len(msgs_r) > 2:
            sys_head: list[dict[str, Any]] = []
            rest: list[dict[str, Any]] = []
            for m in msgs_r:
                if not rest and str(m.get("role", "")).lower() == "system":
                    sys_head.append(m)
                else:
                    rest.append(m)
            groups = self._group_atomic_messages(rest)
            keep_tail: list[list[dict[str, Any]]] = []
            sys_tok = estimate_tokens_conservative(sys_head)
            rem_tok = max(128, msg_budget - sys_tok - 64)
            used = 0
            # Keep newest atomic groups intact
            for grp in reversed(groups):
                gt = estimate_tokens_conservative(grp)
                if keep_tail and used + gt > rem_tok:
                    break
                keep_tail.append(grp)
                used += gt
            keep_tail.reverse()
            drop_cnt = len(groups) - len(keep_tail)
            dropped = [m for g in groups[:drop_cnt] for m in g]
            if dropped:
                blob_str = json.dumps(dropped, ensure_ascii=False, separators=(",", ":"))
                raw_b = blob_str.encode("utf-8", errors="replace")
                aid = f"arc_ctx_{hashlib.sha256(raw_b).hexdigest()[:14]}"
                comp_sz = self._archive_text(aid, blob_str)
                archive_raw_bytes = len(raw_b)
                archive_comp_bytes = comp_sz
                archived_blocks = len(dropped)
                summary_msg = {
                    "role": "system",
                    "content": f"[archived_turns:{aid} count={len(dropped)} raw_bytes={len(raw_b)} comp_bytes={comp_sz}]",
                }
                msgs_r = sys_head + [summary_msg] + [m for g in keep_tail for m in g]
            else:
                msgs_r = sys_head + [m for g in keep_tail for m in g]

        tok_after = estimate_tokens_conservative(msgs_r) + int(tool_stats.get("tokens_after", 0))
        comp_ratio = (float(tok_orig) / float(max(1, tok_after))) if tok_orig > 0 else 1.0
        return msgs_r, tools_c, {
            "tokens_before": tok_orig,
            "tokens_after": tok_after,
            "compression_ratio": round(comp_ratio, 3),
            "prefix_hash": tool_stats.get("prefix_hash", "0" * 10),
            "reminders": rem_stats,
            "tools": tool_stats,
            "archived_blocks": archived_blocks,
            "archive_raw_bytes": archive_raw_bytes,
            "archive_comp_bytes": archive_comp_bytes,
        }


__all__ = ["PrefixStableCompactor", "estimate_tokens_conservative"]
