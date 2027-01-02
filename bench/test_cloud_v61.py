"""Standalone v61.0 tests for DisaggregatedPDCoordinator, SHM/TCP KV transfer, and TLS/mTLS."""

from __future__ import annotations

import ast
import datetime
import ipaddress
import json
import pathlib
import socket
import ssl
import sys
import zlib
from multiprocessing import shared_memory

import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nexus.cloud.supercluster import (
    DisaggregatedPDCoordinator,
    PDBackpressureError,
    PDIntegrityError,
    PDNodeConfig,
    PDTransferError,
    PDTransferReceipt,
    PDTransportBackend,
    PDValidationError,
    RdmaTransportUnavailableError,
    ShmRingPDTransport,
    WeakNodeProfile,
    _NXPD_CHUNK_HDR,
    _NXPD_CREDIT_HDR,
    _NXPD_CREDIT_MAGIC,
    _NXPD_HDR,
    _NXPD_MAGIC,
    _NXPD_OP_ERR,
    _NXPD_OP_PUT_KV,
    _NXPD_SHM_HDR,
    _NXPD_VERSION,
    _recv_exact,
    build_pd_ssl_context,
    probe_rdma_transport,
    register_rdma_provider,
    unregister_rdma_provider,
)


def _generate_ephemeral_mtls_certs(tmp_path: pathlib.Path, cn: str = "127.0.0.1") -> dict[str, pathlib.Path]:
    """Generate ephemeral CA, server, and client X.509 certs in tmp_path (zero hardcoded keys)."""
    crypto = pytest.importorskip("cryptography")
    _ = crypto
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    not_before = now - datetime.timedelta(minutes=5)
    not_after = now + datetime.timedelta(hours=1)

    def _write_pem_key(path: pathlib.Path, key: ec.EllipticCurvePrivateKey) -> None:
        path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    def _write_pem_cert(path: pathlib.Path, cert: x509.Certificate) -> None:
        path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    def _make_ca(label: str) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, label)])
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(not_before)
            .not_valid_after(not_after)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .sign(key, hashes.SHA256())
        )
        return key, cert

    ca_key, ca_cert = _make_ca("nexus-pd-test-ca")
    bad_ca_key, bad_ca_cert = _make_ca("nexus-pd-untrusted-ca")

    srv_key = ec.generate_private_key(ec.SECP256R1())
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_cert.subject)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")), x509.DNSName("localhost")]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    cli_key = ec.generate_private_key(ec.SECP256R1())
    cli_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "nexus-pd-client")])
    cli_cert = (
        x509.CertificateBuilder()
        .subject_name(cli_name)
        .issuer_name(ca_cert.subject)
        .public_key(cli_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    paths = {
        "ca_cert": tmp_path / "ca.pem",
        "bad_ca_cert": tmp_path / "bad_ca.pem",
        "srv_cert": tmp_path / "srv.pem",
        "srv_key": tmp_path / "srv.key",
        "cli_cert": tmp_path / "cli.pem",
        "cli_key": tmp_path / "cli.key",
    }
    _write_pem_cert(paths["ca_cert"], ca_cert)
    _write_pem_cert(paths["bad_ca_cert"], bad_ca_cert)
    _write_pem_cert(paths["srv_cert"], srv_cert)
    _write_pem_key(paths["srv_key"], srv_key)
    _write_pem_cert(paths["cli_cert"], cli_cert)
    _write_pem_key(paths["cli_key"], cli_key)
    _ = bad_ca_key
    return paths


def _make_raw_nxpd_header(
    *,
    meta_bytes: bytes,
    page_count: int,
    page_size: int,
    total_bytes: int,
    chunk_size: int,
    payload_crc: int,
    seq: int = 1,
    version: int = _NXPD_VERSION,
    op: int = _NXPD_OP_PUT_KV,
) -> bytes:
    return _NXPD_HDR.pack(
        _NXPD_MAGIC,
        version,
        op,
        0,
        len(meta_bytes),
        seq,
        total_bytes,
        page_count,
        page_size,
        chunk_size,
        payload_crc,
    )


def _recv_raw_err(sock: socket.socket) -> dict[str, str]:
    raw_hdr = _recv_exact(sock, _NXPD_HDR.size)
    hdr = _NXPD_HDR.unpack(raw_hdr)
    assert hdr[0] == _NXPD_MAGIC
    assert hdr[2] == _NXPD_OP_ERR
    body = _recv_exact(sock, int(hdr[4]))
    return json.loads(body.decode("utf-8"))


def test_pd_shm_roundtrip_and_auto_unlink() -> None:
    rng = np.random.default_rng(61001)
    pages_np = [rng.standard_normal((16, 32)).astype(np.float32) for _ in range(4)]
    expected = [p.tobytes() for p in pages_np]

    nodes = [
        PDNodeConfig("prefill-0", role="prefill"),
        PDNodeConfig("decode-0", role="decode", max_queue_bytes=1024 * 1024),
    ]
    with DisaggregatedPDCoordinator(nodes, chunk_size_bytes=512) as coord:
        receipt = coord.transfer_kv_pages(
            pages_np,
            request_id="req-shm-1",
            page_ids=[10, 11, 12, 13],
            layer_id=3,
            transport="shm",
            shm_name="nxpd_rt_test_01",
            keep_shm=False,
        )
        assert isinstance(receipt, PDTransferReceipt)
        assert receipt.transport == "shm"
        assert receipt.page_count == 4
        assert receipt.total_bytes == sum(len(b) for b in expected)
        assert receipt.chunks_transferred == (receipt.total_bytes + 511) // 512
        assert receipt.shm_name is None
        assert receipt.tls_version is None
        assert receipt.to_dict()["request_id"] == "req-shm-1"

        got = coord.get_received_pages("decode-0", "req-shm-1")
        assert got == expected
        for i, buf in enumerate(got):
            assert (zlib.crc32(buf) & 0xFFFFFFFF) == receipt.page_crc32s[i]

        st = coord.status()
        assert st["open_shm_segments"] == 0
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name="nxpd_rt_test_01", create=False)

    assert coord.status()["status"] == "stopped"
    assert coord.status()["open_listeners"] == 0
    assert coord.status()["open_sockets"] == 0
    assert coord.status()["open_shm_segments"] == 0
    assert coord.status()["alive_threads"] == 0


def test_pd_tcp_chunked_backpressure_roundtrip_and_queue_limit() -> None:
    rng = np.random.default_rng(61002)
    pages = [rng.bytes(1024) for _ in range(5)]  # 5120 bytes total
    nodes = [
        PDNodeConfig("pf-a", role="prefill"),
        PDNodeConfig("dc-a", role="decode", max_queue_bytes=8192, max_pages=8),
    ]
    with DisaggregatedPDCoordinator(
        nodes,
        chunk_size_bytes=512,
        max_inflight_chunks=2,
        backpressure_window_bytes=1024,
    ) as coord:
        r1 = coord.transfer_kv_pages(
            pages,
            request_id="req-tcp-1",
            layer_id=0,
            transport="tcp",
        )
        assert r1.transport == "tcp"
        assert r1.chunks_transferred == 10
        # 10 chunks with window=2 forces >= 8 real credit-wait stalls (zero sleep)
        assert r1.backpressure_stalls >= 8
        assert coord.get_received_pages("dc-a", "req-tcp-1") == pages

        # Second 5120-byte transfer exceeds 8192-byte queue -> PDBackpressureError
        with pytest.raises(PDBackpressureError):
            coord.transfer_kv_pages(
                pages,
                request_id="req-tcp-2",
                src_node="pf-a",
                dst_node="dc-a",
                transport="tcp",
            )

        # Free capacity and retry -> succeeds cleanly
        freed = coord.release_request("dc-a", "req-tcp-1")
        assert freed == 5120
        r2 = coord.transfer_kv_pages(
            pages,
            request_id="req-tcp-2",
            transport="tcp",
        )
        assert r2.request_id == "req-tcp-2"
        assert coord.get_received_pages("dc-a", "req-tcp-2") == pages


def test_pd_crc32_corruption_rejection_shm_and_tcp() -> None:
    nodes = [
        PDNodeConfig("pf-c", role="prefill"),
        PDNodeConfig("dc-c", role="decode", max_queue_bytes=65536),
    ]
    pages = [b"A" * 256, b"B" * 256]

    with DisaggregatedPDCoordinator(nodes, chunk_size_bytes=128) as coord:
        # 1. SHM corruption: flip 1 byte in the payload region before decode node reads it
        rcpt = coord.transfer_kv_pages(
            pages,
            request_id="req-shm-bad",
            transport="shm",
            shm_name="nxpd_corrupt_01",
            keep_shm=True,
        )
        assert rcpt.shm_name == "nxpd_corrupt_01"
        shm = shared_memory.SharedMemory(name="nxpd_corrupt_01", create=False)
        try:
            assert shm.buf is not None
            # Flip a byte inside the actual payload (Windows rounds SHM size up to 4 KiB).
            payload_offset = _NXPD_SHM_HDR.size + len(pages) * 4 + 10
            shm.buf[payload_offset] ^= 0xFF
        finally:
            shm.close()

        with pytest.raises(PDIntegrityError):
            coord.receive_shm_pages(
                "nxpd_corrupt_01",
                request_id="req-shm-bad",
                dst_node="dc-c",
                release_after=True,
            )
        assert coord.status()["open_shm_segments"] == 0
        assert coord.status()["nodes"]["dc-c"]["used_bytes"] == 0
        assert coord.status()["nodes"]["dc-c"]["reserved_bytes"] == 0
        with pytest.raises(KeyError):
            coord.get_received_pages("dc-c", "req-shm-bad")

        # 2. TCP chunk CRC32 corruption
        host, port = coord.node_endpoint("dc-c")
        payload = b"".join(pages)
        page_crcs = [zlib.crc32(p) & 0xFFFFFFFF for p in pages]
        full_crc = zlib.crc32(payload) & 0xFFFFFFFF
        meta = json.dumps(
            {
                "request_id": "req-tcp-badchunk",
                "src_node": "pf-c",
                "dst_node": "dc-c",
                "layer_id": 0,
                "page_ids": [0, 1],
                "page_crc32s": page_crcs,
            }
        ).encode("utf-8")

        with socket.create_connection((host, port), timeout=5.0) as s:
            s.sendall(
                _make_raw_nxpd_header(
                    meta_bytes=meta,
                    page_count=2,
                    page_size=256,
                    total_bytes=512,
                    chunk_size=512,
                    payload_crc=full_crc,
                )
                + meta
            )
            credit = _recv_exact(s, _NXPD_CREDIT_HDR.size)
            assert credit[:4] == _NXPD_CREDIT_MAGIC
            corrupted = bytearray(payload)
            corrupted[10] ^= 0x01
            # Keep old CRC32 to simulate wire corruption
            s.sendall(_NXPD_CHUNK_HDR.pack(0, 0, len(corrupted), full_crc) + bytes(corrupted))
            err = _recv_raw_err(s)
            assert err["error_type"] == "PDIntegrityError"

        assert coord.status()["nodes"]["dc-c"]["used_bytes"] == 0
        assert coord.status()["nodes"]["dc-c"]["reserved_bytes"] == 0

        # 3. TCP payload CRC32 mismatch (chunk CRC matches corrupted data, manifest CRC differs)
        with socket.create_connection((host, port), timeout=5.0) as s:
            bad_manifest_crc = (full_crc ^ 0x12345678) & 0xFFFFFFFF
            s.sendall(
                _make_raw_nxpd_header(
                    meta_bytes=meta,
                    page_count=2,
                    page_size=256,
                    total_bytes=512,
                    chunk_size=512,
                    payload_crc=bad_manifest_crc,
                )
                + meta
            )
            credit = _recv_exact(s, _NXPD_CREDIT_HDR.size)
            assert credit[:4] == _NXPD_CREDIT_MAGIC
            s.sendall(_NXPD_CHUNK_HDR.pack(0, 0, len(payload), full_crc) + payload)
            err = _recv_raw_err(s)
            assert err["error_type"] == "PDIntegrityError"

        assert coord.status()["nodes"]["dc-c"]["used_bytes"] == 0
        assert coord.status()["nodes"]["dc-c"]["reserved_bytes"] == 0


def test_pd_path_size_and_overflow_rejection() -> None:
    # Path traversal / invalid identifiers / non-loopback hosts
    for bad_id in ("../escape", "dir/name", "dir\\name", "bad\x00id", "..hidden", "", "x" * 65, "has space"):
        with pytest.raises(PDValidationError):
            PDNodeConfig(bad_id, role="prefill")

    for bad_host in ("0.0.0.0", "10.0.0.1", "example.com", "bad\x00host"):
        with pytest.raises(PDValidationError):
            PDNodeConfig("n0", role="decode", host=bad_host)

    with pytest.raises(PDValidationError):
        PDNodeConfig("n0", role="invalid_role")

    nodes = [
        PDNodeConfig("pf-v", role="prefill"),
        PDNodeConfig("dc-v", role="decode", max_queue_bytes=8192, max_pages=4),
    ]
    with DisaggregatedPDCoordinator(
        nodes,
        max_pages=4,
        max_page_bytes=512,
        max_transfer_bytes=1024,
        max_chunk_bytes=512,
        chunk_size_bytes=256,
    ) as coord:
        # Bad SHM / request_id paths
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="../bad", transport="shm")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="ok-id", transport="shm", shm_name="../../shm")
        # Empty pages, page_count overflow, page_size overflow, total_bytes overflow, ragged pages
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([], request_id="empty")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"a" * 8] * 5, request_id="too-many-pages")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"a" * 513], request_id="page-too-big")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"a" * 400] * 3, request_id="total-too-big")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"a" * 16, b"b" * 32], request_id="ragged")
        # OOB / duplicate / bool / length-mismatched page_ids
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="neg-id", page_ids=[-1])
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="big-id", page_ids=[0x80000000])
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd", b"efgh"], request_id="dup-id", page_ids=[2, 2])
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="bool-id", page_ids=[True])
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd", b"efgh"], request_id="len-id", page_ids=[0])
        # Chunk size bounds
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="ch-0", chunk_size_bytes=0)
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"abcd"], request_id="ch-big", chunk_size_bytes=513)

        # Raw TCP manifest overflow / mismatch attacks
        host, port = coord.node_endpoint("dc-v")
        dummy_meta = b'{"request_id":"atk"}'
        attacks = [
            (1_000_000, 64, 64_000_000, 64),  # page_count overflow
            (2, 64, (1 << 63), 64),  # u64 total_bytes overflow / mismatch
            (2, 64, 127, 64),  # total_bytes != page_count * page_size
            (2, 4096, 8192, 64),  # page_size overflow
        ]
        for pc, ps, tb, cs in attacks:
            with socket.create_connection((host, port), timeout=5.0) as s:
                s.sendall(
                    _make_raw_nxpd_header(
                        meta_bytes=dummy_meta,
                        page_count=pc,
                        page_size=ps,
                        total_bytes=tb,
                        chunk_size=cs,
                        payload_crc=0,
                    )
                    + dummy_meta
                )
                err = _recv_raw_err(s)
                assert err["error_type"] == "PDValidationError"

        assert coord.status()["nodes"]["dc-v"]["used_bytes"] == 0
        assert coord.status()["nodes"]["dc-v"]["reserved_bytes"] == 0


def test_pd_tls_context_policy_and_live_mtls_roundtrip(tmp_path: pathlib.Path) -> None:
    # Default client context enforces TLS >= 1.2 and CERT_REQUIRED + check_hostname
    default_cli = build_pd_ssl_context()
    assert default_cli.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert default_cli.verify_mode == ssl.CERT_REQUIRED
    assert default_cli.check_hostname is True

    # Reject deprecated TLS versions & unverified modes
    for weak in (ssl.TLSVersion.MINIMUM_SUPPORTED, ssl.TLSVersion.SSLv3, ssl.TLSVersion.TLSv1, ssl.TLSVersion.TLSv1_1):
        with pytest.raises(PDValidationError):
            build_pd_ssl_context(minimum_version=weak)
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(verify_mode=ssl.CERT_NONE)
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(server_side=True)  # missing certfile
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(keyfile=tmp_path / "missing.key")  # key without cert
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(cafile=tmp_path / "does_not_exist.pem")
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(cafile="bad\x00path.pem")

    # Reject manually downgraded contexts passed to DisaggregatedPDCoordinator
    weak_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    weak_ctx.minimum_version = ssl.TLSVersion.TLSv1_1
    with pytest.raises(PDValidationError):
        DisaggregatedPDCoordinator(client_ssl_context=weak_ctx)

    noverify_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    noverify_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    noverify_ctx.check_hostname = False
    noverify_ctx.verify_mode = ssl.CERT_NONE
    with pytest.raises(PDValidationError):
        DisaggregatedPDCoordinator(client_ssl_context=noverify_ctx)

    certs = _generate_ephemeral_mtls_certs(tmp_path)

    # Server mTLS without CA file must be rejected
    with pytest.raises(PDValidationError):
        build_pd_ssl_context(
            server_side=True,
            certfile=certs["srv_cert"],
            keyfile=certs["srv_key"],
            require_client_cert=True,
        )

    # 1. Server-auth TLSv1.2+ round-trip
    srv_tls = build_pd_ssl_context(
        server_side=True,
        certfile=certs["srv_cert"],
        keyfile=certs["srv_key"],
    )
    cli_tls = build_pd_ssl_context(cafile=certs["ca_cert"])
    assert srv_tls.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert cli_tls.minimum_version >= ssl.TLSVersion.TLSv1_2

    nodes = [
        PDNodeConfig("pf-tls", role="prefill"),
        PDNodeConfig("dc-tls", role="decode", max_queue_bytes=65536),
    ]
    pages = [b"T" * 512, b"L" * 512]
    with DisaggregatedPDCoordinator(
        nodes,
        server_ssl_context=srv_tls,
        client_ssl_context=cli_tls,
        chunk_size_bytes=256,
    ) as coord:
        r = coord.transfer_kv_pages(pages, request_id="req-tls-1", transport="tcp")
        assert r.transport == "tcp_tls"
        assert r.tls_version in ("TLSv1.2", "TLSv1.3")
        assert coord.get_received_pages("dc-tls", "req-tls-1") == pages

    # 2. mTLS mutual authentication round-trip + rejection without client cert / untrusted CA
    srv_mtls = build_pd_ssl_context(
        server_side=True,
        certfile=certs["srv_cert"],
        keyfile=certs["srv_key"],
        cafile=certs["ca_cert"],
        require_client_cert=True,
    )
    cli_mtls = build_pd_ssl_context(
        cafile=certs["ca_cert"],
        certfile=certs["cli_cert"],
        keyfile=certs["cli_key"],
        require_client_cert=True,
    )
    assert srv_mtls.verify_mode == ssl.CERT_REQUIRED

    with DisaggregatedPDCoordinator(
        nodes,
        server_ssl_context=srv_mtls,
        client_ssl_context=cli_mtls,
        chunk_size_bytes=256,
    ) as coord:
        r_ok = coord.transfer_kv_pages(pages, request_id="req-mtls-ok", transport="tcp")
        assert r_ok.transport == "tcp_tls"
        assert r_ok.tls_version in ("TLSv1.2", "TLSv1.3")
        assert coord.get_received_pages("dc-tls", "req-mtls-ok") == pages

        # Client WITHOUT client cert must fail mTLS handshake / alert
        host, port = coord.node_endpoint("dc-tls")
        cli_nocert = build_pd_ssl_context(cafile=certs["ca_cert"])
        with pytest.raises((ssl.SSLError, OSError, EOFError)):
            with socket.create_connection((host, port), timeout=5.0) as raw:
                with cli_nocert.wrap_socket(raw, server_hostname=host) as tls_s:
                    meta = json.dumps(
                        {
                            "request_id": "req-mtls-deny",
                            "src_node": "pf-tls",
                            "dst_node": "dc-tls",
                            "layer_id": 0,
                            "page_ids": [0],
                            "page_crc32s": [zlib.crc32(pages[0]) & 0xFFFFFFFF],
                        }
                    ).encode("utf-8")
                    tls_s.sendall(
                        _make_raw_nxpd_header(
                            meta_bytes=meta,
                            page_count=1,
                            page_size=512,
                            total_bytes=512,
                            chunk_size=256,
                            payload_crc=zlib.crc32(pages[0]) & 0xFFFFFFFF,
                        )
                        + meta
                    )
                    _recv_exact(tls_s, 1)

        # Client trusting wrong CA must fail certificate verification
        cli_wrong_ca = build_pd_ssl_context(cafile=certs["bad_ca_cert"])
        with pytest.raises(ssl.SSLCertVerificationError):
            with socket.create_connection((host, port), timeout=5.0) as raw:
                cli_wrong_ca.wrap_socket(raw, server_hostname=host)


def test_pd_multinode_routing_and_clean_teardown() -> None:
    weak_p = WeakNodeProfile("pf-1", ram_mb=16.0, net_bw_mbps=1000.0)
    nodes = [
        PDNodeConfig("pf-0", role="prefill"),
        PDNodeConfig.from_weak_node(weak_p, role="prefill"),
        PDNodeConfig("dc-0", role="decode", max_queue_bytes=4096),
        PDNodeConfig("dc-1", role="decode", max_queue_bytes=4096),
        PDNodeConfig("dc-2", role="decode", max_queue_bytes=4096),
    ]
    coord = DisaggregatedPDCoordinator(nodes, chunk_size_bytes=512)
    ports = [coord.node_endpoint(nid)[1] for nid in ("dc-0", "dc-1", "dc-2")]
    try:
        r0 = coord.transfer_kv_pages([b"0" * 1024], request_id="r0", transport="tcp")
        r1 = coord.transfer_kv_pages([b"1" * 1024], request_id="r1", transport="tcp")
        r2 = coord.transfer_kv_pages([b"2" * 1024], request_id="r2", transport="shm")

        # Round-robin across prefill nodes and least-loaded spread across all 3 decode nodes
        assert {r0.src_node, r1.src_node} == {"pf-0", "pf-1"}
        assert {r0.dst_node, r1.dst_node, r2.dst_node} == {"dc-0", "dc-1", "dc-2"}

        # Role enforcement
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"x" * 64], request_id="bad-src", src_node="dc-0", dst_node="dc-1")
        with pytest.raises(PDValidationError):
            coord.transfer_kv_pages([b"x" * 64], request_id="bad-dst", src_node="pf-0", dst_node="pf-1")

        # Leave an unlinked? No, intentionally leave a keep_shm=True segment to prove close() cleans it!
        leftover = coord.transfer_kv_pages(
            [b"Z" * 128],
            request_id="leftover-shm",
            transport="shm",
            shm_name="nxpd_teardown_chk",
            keep_shm=True,
        )
        assert leftover.shm_name == "nxpd_teardown_chk"
        assert coord.status()["open_shm_segments"] == 1
    finally:
        coord.close()
        coord.close()  # idempotent

    st = coord.status()
    assert st["status"] == "stopped"
    assert st["open_listeners"] == 0
    assert st["open_sockets"] == 0
    assert st["open_shm_segments"] == 0
    assert st["alive_threads"] == 0

    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name="nxpd_teardown_chk", create=False)

    for port in ports:
        with pytest.raises(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                pass

    with pytest.raises(PDTransferError):
        coord.transfer_kv_pages([b"x" * 64], request_id="after-close")


def test_pd_shm_ring_zero_copy_wraparound_crc_and_unlink() -> None:
    ring_name = "nxpdr_v62_rt_01"
    with ShmRingPDTransport(ring_name, capacity_bytes=1024, create=True) as ring:
        assert isinstance(ring, PDTransportBackend)

        p1 = [b"A" * 256, b"B" * 256]
        s1 = ring.send_pages(p1, request_id="r-ring-1", page_ids=[0, 1], layer_id=2)
        assert s1["zero_copy"] is True
        assert s1["wrapped"] is False

        info1, views1 = ring.recv_pages(request_id="r-ring-1", release_view=False)
        assert len(views1) == 2
        assert all(isinstance(v, memoryview) for v in views1)
        # Verify true zero-copy: view directly aliases the shared memory buffer object.
        assert views1[0].obj is ring._shm.buf.obj
        assert [bytes(v) for v in views1] == p1
        ring.release_views(views1, view_token=info1["view_token"])

        # Second write forces wrap-around sentinel because ~656 bytes remain at end < 656 slot!
        p2 = [b"C" * 256, b"D" * 256]
        s2 = ring.send_pages(p2, request_id="r-ring-2", page_ids=[2, 3], layer_id=2)
        assert s2["wrapped"] is True
        assert ring.status()["wraps"] >= 1

        # Ring overflow check while p2 is still unread (capacity=1024 cannot fit a second 600+B slot).
        with pytest.raises(PDBackpressureError):
            ring.send_pages([b"E" * 256, b"F" * 256], request_id="r-ring-ovf")

        # Tamper with 1 byte inside SHM payload region -> CRC32 integrity error.
        probe_shm = shared_memory.SharedMemory(name=ring_name, create=False)
        try:
            assert probe_shm.buf is not None
            tamper_off = int(s2["payload_offset"]) + 17
            orig = probe_shm.buf[tamper_off]
            probe_shm.buf[tamper_off] ^= 0x5A
            with pytest.raises(PDIntegrityError):
                ring.recv_pages(request_id="r-ring-2", release_view=False)
            # Restore byte and confirm clean zero-copy read succeeds.
            probe_shm.buf[tamper_off] = orig
        finally:
            probe_shm.close()

        info2, views2 = ring.recv_pages(request_id="r-ring-2", release_view=False)
        assert [bytes(v) for v in views2] == p2
        ring.release_views(views2, view_token=info2["view_token"])
        assert ring.status()["used_bytes"] == 0
        assert ring.status()["open_views"] == 0

    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=ring_name, create=False)

    # Coordinator integration with transport="shm_ring"
    nodes = [
        PDNodeConfig("pf-r", role="prefill"),
        PDNodeConfig("dc-r", role="decode", max_queue_bytes=1024 * 1024),
    ]
    with DisaggregatedPDCoordinator(nodes, ring_capacity_bytes=8192) as coord:
        pages = [b"X" * 512, b"Y" * 512]
        rcpt = coord.transfer_kv_pages(pages, request_id="coord-ring-1", transport="shm_ring")
        assert rcpt.transport == "shm_ring"
        assert coord.get_received_pages("dc-r", "coord-ring-1") == pages
        assert coord.status()["open_ring_transports"] == 0


def test_pd_rdma_unavailable_honest_probe_and_connection_cap() -> None:
    unregister_rdma_provider()
    probe = probe_rdma_transport()
    assert probe["rdma_available"] is False
    assert probe["provider"] is None
    assert "shm_ring" in probe["supported_transports"]
    assert "rdma" not in probe["supported_transports"]

    nodes = [
        PDNodeConfig("pf-cap", role="prefill"),
        PDNodeConfig("dc-cap", role="decode", max_queue_bytes=65536),
    ]
    with DisaggregatedPDCoordinator(nodes, max_concurrent_connections=2, io_timeout_s=2.0) as coord:
        assert coord.status()["rdma_available"] is False
        assert coord.status()["max_concurrent_connections"] == 2
        with pytest.raises(RdmaTransportUnavailableError):
            coord.transfer_kv_pages([b"R" * 64], request_id="rdma-denied", transport="rdma")

        # Verify explicit external provider registration/unregistration hook
        class _DummyProvider:
            name = "rdma"

            def send_pages(self, pages, *, request_id, page_ids=None, layer_id=0):
                _ = (pages, request_id, page_ids, layer_id)
                return {"chunks_transferred": 1, "backpressure_stalls": 0}

            def recv_pages(self, *, request_id=None, release_view=False):
                _ = (request_id, release_view)
                return ({}, [])

            def close(self) -> None:
                pass

        register_rdma_provider("ucx-test", _DummyProvider())
        try:
            assert probe_rdma_transport()["rdma_available"] is True
            r_ext = coord.transfer_kv_pages([b"R" * 64], request_id="rdma-ext", transport="rdma")
            assert r_ext.transport == "rdma"
        finally:
            unregister_rdma_provider()
        assert probe_rdma_transport()["rdma_available"] is False

        # Verify max_concurrent_connections=2 rejects a 3rd simultaneous TCP socket cleanly
        host, port = coord.node_endpoint("dc-cap")
        held: list[socket.socket] = []
        try:
            for _ in range(2):
                s = socket.create_connection((host, port), timeout=2.0)
                held.append(s)
            # Send minimal handshake on 3rd socket; loop accepts & rejects immediately over cap
            # Wait deterministically until server tracks both held sockets without any sleep.
            deadline_iters = 0
            while coord.status()["nodes"]["dc-cap"]["active_connections"] < 2 and deadline_iters < 100000:
                deadline_iters += 1
            with socket.create_connection((host, port), timeout=2.0) as extra:
                err = _recv_raw_err(extra)
                assert err["error_type"] == "PDBackpressureError"
            assert coord.status()["connection_limit_rejections"] >= 1
        finally:
            for s in held:
                try:
                    s.close()
                except OSError:
                    pass

    st = coord.status()
    assert st["open_listeners"] == 0
    assert st["open_sockets"] == 0
    assert st["open_ring_transports"] == 0
    assert st["alive_threads"] == 0


def test_pd_zero_sleep_ast_audit() -> None:
    for rel in (pathlib.Path("nexus/cloud/supercluster.py"), pathlib.Path("bench/test_cloud_v61.py")):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "sleep":
                    if isinstance(fn.value, ast.Name) and fn.value.id in ("time", "asyncio"):
                        pytest.fail(f"Forbidden {fn.value.id}.sleep() in {rel}")
