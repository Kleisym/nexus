"""Fast Deterministic Python Unit Tests for KOLITI-NEXUS Core & Local-Cloud Modules."""
from __future__ import annotations

import sys
import numpy as np

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from koliti_nexus.cloud.protocol import (
    NXC1_HDR,
    NXC1_REQ_MAGIC,
    OP_MOE_BATCH,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    make_frame,
    pack_moe_batch_payload,
    unpack_moe_batch_payload,
    Nxc1Header,
)
from koliti_nexus.core.native_ffi import zexp_sm_decode, zexp_sm_encode
from koliti_nexus.core.nexus_verify import (
    SpecTree,
    compact_kv_indices,
    optimal_draft_horizon_dense,
    optimal_moe_tree_budget,
)
from koliti_nexus.core.sam_drafter import SuffixAutomatonDrafter


def test_nxc1_protocol() -> None:
    assert NXC1_HDR.size == 64
    tok_ids = np.array([0, 3, 7], dtype=np.uint16)
    r_slot = np.array([0, 0, 1, 2], dtype=np.uint16)
    r_exp = np.array([12, 44, 12, 99], dtype=np.uint16)
    r_w = np.array([0.4, 0.6, 1.0, 0.5], dtype=np.float32)
    x_u16 = f32_to_bf16_u16(np.arange(3 * 64, dtype=np.float32).reshape(3, 64) * 0.1)
    payload = pack_moe_batch_payload(tok_ids, r_slot, r_exp, r_w, x_u16)
    t2, s2, e2, w2, x2 = unpack_moe_batch_payload(payload, 3, 64, 4)
    assert np.array_equal(t2, tok_ids)
    assert np.array_equal(s2, r_slot)
    assert np.array_equal(e2, r_exp)
    assert np.allclose(w2, r_w)
    assert np.array_equal(x2, x_u16)

    hdr_b, body_b = make_frame(
        magic=NXC1_REQ_MAGIC, op=OP_MOE_BATCH, req_id=999, payload=payload,
        layer_id=5, M=3, hidden_dim=64, aux_dim=4, compute_crc=True
    )
    h = Nxc1Header.unpack(hdr_b)
    assert h.req_id == 999 and h.layer_id == 5 and h.payload_len == len(body_b)


def test_zexp_sm_all_65536() -> None:
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    blob = zexp_sm_encode(all_u16)
    dec = zexp_sm_decode(blob)
    assert np.array_equal(dec, all_u16), "ZEXP-SM failed exhaustive 65,536 BF16 test!"


def test_sam_drafter() -> None:
    sam = SuffixAutomatonDrafter()
    seq = [10, 20, 30, 40, 50, 60, 10, 20, 30]
    sam.extend_many(seq)
    cand, mlen = sam.propose(seq, max_len=4, min_match=2)
    assert mlen >= 3 and cand == [40, 50, 60, 10], f"Unexpected SAM proposal: {cand} (mlen={mlen})"


def test_spec_tree_and_kv_compact() -> None:
    tr = SpecTree.create(100)
    c1 = tr.add_child(0, 101)
    c2 = tr.add_child(0, 102)
    c3 = tr.add_child(c1, 103)
    c4 = tr.add_child(c2, 104)
    c5 = tr.add_child(c4, 105)
    mask = tr.causal_attention_mask(prefix_len=10)
    # Node c5 attends to prefix [0..9] + {0, c2, c4, c5}, NOT c1 or c3!
    assert mask[c5, :10].all()
    assert mask[c5, 10 + 0] and mask[c5, 10 + c2] and mask[c5, 10 + c4] and mask[c5, 10 + c5]
    assert not mask[c5, 10 + c1] and not mask[c5, 10 + c3]

    # Accepted path [0, c2=2, c4=4, c5=5] compacts in-place safely!
    copies = compact_kv_indices(10, [0, c2, c4, c5])
    assert copies == [(12, 11), (14, 12), (15, 13)]


def test_adaptive_controllers() -> None:
    k_opt = optimal_draft_horizon_dense(alpha=0.92, gamma=0.10, k_max=16)
    assert 6 <= k_opt <= 15, f"Unexpected k_opt={k_opt}"

    # Verify MoE budget shrinks when cold NVMe miss rate is high vs 0% cold miss!
    b_cold, _ = optimal_moe_tree_budget(
        alpha1=0.80, alpha2=0.92, n_experts=384, top_k=8, cold_miss_frac=0.65,
        expert_bytes=60e6, shared_bytes=200e6, io_bw_bytes_s=7e9, t_draft_per_node_s=0.002,
    )
    b_warm, _ = optimal_moe_tree_budget(
        alpha1=0.85, alpha2=0.95, n_experts=384, top_k=8, cold_miss_frac=0.05,
        expert_bytes=60e6, shared_bytes=200e6, io_bw_bytes_s=75e9, t_draft_per_node_s=0.001,
    )
    assert b_cold <= b_warm, f"Expected adaptive MoE budget to shrink under cold NVMe: cold={b_cold} warm={b_warm}"


def main() -> None:
    test_nxc1_protocol()
    test_zexp_sm_all_65536()
    test_sam_drafter()
    test_spec_tree_and_kv_compact()
    test_adaptive_controllers()
    print("[PASS] All Python unit tests passed (NXC1, ZEXP-SM 65536, SAM, SpecTree/KV-compact, Adaptive B*).")


if __name__ == "__main__":
    main()
