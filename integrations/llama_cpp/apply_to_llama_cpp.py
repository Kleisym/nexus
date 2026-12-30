#!/usr/bin/env python3
"""Apply, revert, or build the NEXUS v42.0 OMEGA ggml backend in a llama.cpp checkout.

Stdlib-only helper supporting:
  --mode plugin     Builds the dynamic GGML_BACKEND_DL `ggml-nexus` plugin out-of-tree
                    without mutating llama.cpp core sources (writes only a metadata
                    marker under ggml/src/ggml-nexus when not dry-run).
  --mode integrate  Installs ggml-nexus sources under <llama-dir>/ggml/src/ggml-nexus,
                    patches ggml/src/CMakeLists.txt (and optionally ggml-backend-reg.cpp)
                    with reversible marker blocks and `.nexus.bak` backups.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

MARK_BEGIN = "// >>> NEXUS_BACKEND_BEGIN"
MARK_END = "// <<< NEXUS_BACKEND_END"
CMAKE_BEGIN = "# >>> NEXUS_BACKEND_BEGIN"
CMAKE_END = "# <<< NEXUS_BACKEND_END"
BACKUP_SUFFIX = ".nexus.bak"


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def nexus_root() -> Path:
    return script_dir().parent.parent


def backup_file(path: Path, dry_run: bool) -> Path:
    bak = Path(str(path) + BACKUP_SUFFIX)
    if not bak.exists():
        print(f"[backup] {path} -> {bak}")
        if not dry_run:
            shutil.copy2(path, bak)
    return bak


def strip_block(text: str, begin: str, end: str) -> Tuple[str, bool]:
    changed = False
    while begin in text and end in text:
        start = text.index(begin)
        stop = text.index(end, start) + len(end)
        if stop < len(text) and text[stop : stop + 1] == "\n":
            stop += 1
        text = text[:start] + text[stop:]
        changed = True
    return text, changed


def patch_cmake_lists(cmake_path: Path, dry_run: bool) -> None:
    if not cmake_path.is_file():
        print(f"[skip] missing {cmake_path}")
        return
    original = cmake_path.read_text(encoding="utf-8")
    if CMAKE_BEGIN in original:
        print(f"[ok] {cmake_path} already patched")
        return
    backup_file(cmake_path, dry_run)
    block = (
        f"\n{CMAKE_BEGIN}\n"
        'option(GGML_NEXUS "Enable NEXUS v48.0 OMNISCIENCE acceleration backend" ON)\n'
        "if(GGML_NEXUS)\n"
        "    add_subdirectory(ggml-nexus)\n"
        "    if(NOT GGML_BACKEND_DL AND TARGET ggml)\n"
        "        target_compile_definitions(ggml PRIVATE GGML_USE_NEXUS)\n"
        "        target_link_libraries(ggml PRIVATE ggml-nexus)\n"
        "    endif()\n"
        "endif()\n"
        f"{CMAKE_END}\n"
    )
    updated = original + block
    print(f"[patch] {cmake_path}")
    if not dry_run:
        cmake_path.write_text(updated, encoding="utf-8", newline="\n")


def patch_backend_reg(reg_path: Path, dry_run: bool) -> None:
    if not reg_path.is_file():
        print(f"[skip] missing {reg_path}")
        return
    original = reg_path.read_text(encoding="utf-8")
    if MARK_BEGIN in original:
        print(f"[ok] {reg_path} already patched")
        return
    backup_file(reg_path, dry_run)
    decl_block = (
        f"\n{MARK_BEGIN}\n"
        "#ifdef GGML_USE_NEXUS\n"
        'extern "C" ggml_backend_reg_t ggml_backend_nexus_reg(void);\n'
        "#endif\n"
        f"{MARK_END}\n"
    )
    # Insert declaration before first anonymous or ggml_backend_registry definition when found.
    anchor = "struct ggml_backend_registry"
    if anchor in original:
        idx = original.index(anchor)
        updated = original[:idx] + decl_block + original[idx:]
    else:
        updated = decl_block + original

    reg_anchor = "register_backend(ggml_backend_cpu_reg())"
    if reg_anchor in updated:
        r_idx = updated.index(reg_anchor)
        semi_idx = updated.find(";", r_idx)
        ins_at = (semi_idx + 1) if semi_idx != -1 else (r_idx + len(reg_anchor))
        reg_insert = (
            f"\n{MARK_BEGIN}\n"
            "#ifdef GGML_USE_NEXUS\n"
            "        register_backend(ggml_backend_nexus_reg());\n"
            "#endif\n"
            f"{MARK_END}\n"
        )
        updated = updated[:ins_at] + reg_insert + updated[ins_at:]

    print(f"[patch] {reg_path}")
    if not dry_run:
        reg_path.write_text(updated, encoding="utf-8", newline="\n")


def write_integrated_cmake(dst_dir: Path, src_repo: Path, dry_run: bool) -> None:
    # Use POSIX slashes inside CMake files so paths remain portable across OSes.
    repo_posix = src_repo.as_posix()
    content = (
        "cmake_minimum_required(VERSION 3.18)\n"
        'if(NOT TARGET nexus_core)\n'
        '    set(NEXUS_BUILD_LLAMA_INTEGRATION OFF CACHE BOOL "" FORCE)\n'
        '    if(GGML_BACKEND_DL AND NOT DEFINED NEXUS_BUILD_STATIC)\n'
        '        set(NEXUS_BUILD_STATIC ON CACHE BOOL "" FORCE)\n'
        '    endif()\n'
        f'    add_subdirectory("{repo_posix}" "${{CMAKE_CURRENT_BINARY_DIR}}/nexus_core_build")\n'
        "endif()\n"
        "if(GGML_BACKEND_DL)\n"
        "    add_library(ggml-nexus SHARED ggml_nexus_backend.cpp)\n"
        "    target_compile_definitions(ggml-nexus PRIVATE\n"
        "        NEXUS_WITH_GGML_HEADERS=1\n"
        "        GGML_BACKEND_DL=1\n"
        "        GGML_BACKEND_BUILD=1\n"
        "        GGML_BACKEND_SHARED=1\n"
        "    )\n"
        "    if(TARGET ggml-base)\n"
        "        target_link_libraries(ggml-nexus PRIVATE ggml-base)\n"
        "    endif()\n"
        "else()\n"
        "    add_library(ggml-nexus STATIC ggml_nexus_backend.cpp)\n"
        "    target_compile_definitions(ggml-nexus PUBLIC NEXUS_WITH_GGML_HEADERS=1)\n"
        "    if(TARGET ggml-base)\n"
        "        target_link_libraries(ggml-nexus PUBLIC ggml-base)\n"
        "    endif()\n"
        "endif()\n"
        'target_include_directories(ggml-nexus PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")\n'
        "target_link_libraries(ggml-nexus PUBLIC nexus_core)\n"
        "if(WIN32)\n"
        "    target_link_libraries(ggml-nexus PRIVATE Synchronization)\n"
        "else()\n"
        "    target_compile_options(ggml-nexus PRIVATE -fPIC)\n"
        "endif()\n"
    )
    cmake_out = dst_dir / "CMakeLists.txt"
    print(f"[write] {cmake_out}")
    if not dry_run:
        cmake_out.write_text(content, encoding="utf-8", newline="\n")


def apply_integrate(llama_dir: Path, dry_run: bool) -> None:
    dst_dir = llama_dir / "ggml" / "src" / "ggml-nexus"
    print(f"[mkdir] {dst_dir}")
    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("ggml_nexus_backend.h", "ggml_nexus_backend.cpp"):
        src = script_dir() / fname
        dst = dst_dir / fname
        print(f"[copy] {src} -> {dst}")
        if not dry_run:
            shutil.copy2(src, dst)
    write_integrated_cmake(dst_dir, nexus_root(), dry_run)
    patch_cmake_lists(llama_dir / "ggml" / "src" / "CMakeLists.txt", dry_run)
    patch_backend_reg(llama_dir / "ggml" / "src" / "ggml-backend-reg.cpp", dry_run)


def apply_plugin(llama_dir: Path, dry_run: bool) -> None:
    dst_dir = llama_dir / "ggml" / "src" / "ggml-nexus"
    print(f"[plugin] staging metadata only (core llama.cpp sources untouched): {dst_dir}")
    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        marker = dst_dir / ".nexus_plugin_mode"
        marker.write_text(
            f"mode=plugin\nnexus_root={nexus_root().as_posix()}\n",
            encoding="utf-8",
            newline="\n",
        )


def patch_deep_cpu_graph(cpu_path: Path, dry_run: bool) -> None:
    if not cpu_path.is_file():
        print(f"[skip] missing {cpu_path}")
        return
    original = cpu_path.read_text(encoding="utf-8")
    if MARK_BEGIN in original:
        print(f"[ok] {cpu_path} already deep-cpu patched")
        return
    backup_file(cpu_path, dry_run)
    decl_block = (
        f"\n{MARK_BEGIN}\n"
        "#ifdef GGML_USE_NEXUS\n"
        '#include "ggml-nexus/ggml_nexus_backend.h"\n'
        "#endif\n"
        f"{MARK_END}\n"
    )
    updated = decl_block + original
    anchor = "ggml_graph_compute_with_ctx("
    if anchor in updated:
        a_idx = updated.index(anchor)
        brace = updated.find("{", a_idx)
        if brace != -1:
            hook = (
                f"\n{MARK_BEGIN}\n"
                "#ifdef GGML_USE_NEXUS\n"
                "    /* Deep CPU hook: caller may dispatch graph nodes via ggml_nexus_cpu_graph_run(). */\n"
                "#endif\n"
                f"{MARK_END}\n"
            )
            updated = updated[: brace + 1] + hook + updated[brace + 1 :]
    print(f"[patch] {cpu_path} (deep-cpu)")
    if not dry_run:
        cpu_path.write_text(updated, encoding="utf-8", newline="\n")


def apply_deep_cpu(llama_dir: Path, dry_run: bool) -> None:
    apply_integrate(llama_dir, dry_run)
    for rel in ("ggml/src/ggml-cpu/ggml-cpu.c", "ggml/src/ggml-cpu/ggml-cpu.cpp"):
        patch_deep_cpu_graph(llama_dir / rel, dry_run)


def revert_all(llama_dir: Path, dry_run: bool) -> None:
    for rel in (
        "ggml/src/CMakeLists.txt",
        "ggml/src/ggml-backend-reg.cpp",
        "ggml/src/ggml-cpu/ggml-cpu.c",
        "ggml/src/ggml-cpu/ggml-cpu.cpp",
    ):
        target = llama_dir / rel
        bak = Path(str(target) + BACKUP_SUFFIX)
        if bak.exists():
            print(f"[restore] {bak} -> {target}")
            if not dry_run:
                shutil.move(str(bak), str(target))
        elif target.is_file():
            text = target.read_text(encoding="utf-8")
            text, c1 = strip_block(text, CMAKE_BEGIN, CMAKE_END)
            text, c2 = strip_block(text, MARK_BEGIN, MARK_END)
            if c1 or c2:
                print(f"[strip] {target}")
                if not dry_run:
                    target.write_text(text, encoding="utf-8", newline="\n")
    dst_dir = llama_dir / "ggml" / "src" / "ggml-nexus"
    if dst_dir.exists():
        print(f"[remove] {dst_dir}")
        if not dry_run:
            shutil.rmtree(dst_dir)


def run_cmd(cmd: List[str], dry_run: bool) -> int:
    print("[exec]", " ".join(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd)


def build_backend(
    llama_dir: Path,
    mode: str,
    build_dir: Path,
    config: str,
    target: str,
    dry_run: bool,
) -> int:
    if mode == "plugin":
        cfg_cmd = [
            "cmake",
            "-S",
            str(script_dir()),
            "-B",
            str(build_dir),
            "-DNEXUS_WITH_GGML_HEADERS=ON",
            "-DGGML_BACKEND_DL=ON",
            "-DNEXUS_BUILD_STATIC=ON",
            "-DNEXUS_BUILD_INTEGRATION_TEST=OFF",
            f"-DLLAMA_CPP_DIR={llama_dir}",
            f"-DCMAKE_BUILD_TYPE={config}",
        ]
        default_target = "ggml-nexus"
    else:
        cfg_cmd = [
            "cmake",
            "-S",
            str(llama_dir),
            "-B",
            str(build_dir),
            "-DGGML_NEXUS=ON",
            f"-DCMAKE_BUILD_TYPE={config}",
        ]
        default_target = "llama-cli"

    rc = run_cmd(cfg_cmd, dry_run)
    if rc != 0:
        return rc
    build_cmd = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        config,
        "--target",
        target or default_target,
    ]
    return run_cmd(build_cmd, dry_run)


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Apply, revert, or build the NEXUS v42.0 OMEGA backend for llama.cpp."
    )
    p.add_argument("--llama-dir", required=True, type=Path, help="Path to llama.cpp checkout")
    p.add_argument(
        "--mode",
        choices=("plugin", "integrate", "deep-cpu"),
        default="plugin",
        help="plugin (GGML_BACKEND_DL out-of-tree), integrate (in-tree CMake patch), or deep-cpu (integrate + ggml-cpu hook)",
    )
    p.add_argument("--dry-run", action="store_true", help="Print actions without modifying files")
    p.add_argument("--revert", action="store_true", help="Undo previous apply operations")
    p.add_argument("--build", action="store_true", help="Run CMake configure & build after apply")
    p.add_argument("--target", default="", help="Optional CMake build target override")
    p.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="CMake build directory (default: <llama-dir>/build_nexus)",
    )
    p.add_argument("--config", default="Release", help="CMake build configuration")
    return p.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    llama_dir = args.llama_dir.resolve()
    if not llama_dir.is_dir():
        print(f"[error] llama-dir does not exist: {llama_dir}", file=sys.stderr)
        return 2
    if not (llama_dir / "ggml").is_dir():
        print(f"[error] missing ggml/ directory under: {llama_dir}", file=sys.stderr)
        return 2

    if args.revert:
        revert_all(llama_dir, args.dry_run)
        return 0

    if args.mode == "plugin":
        apply_plugin(llama_dir, args.dry_run)
    elif args.mode == "deep-cpu":
        apply_deep_cpu(llama_dir, args.dry_run)
    else:
        apply_integrate(llama_dir, args.dry_run)

    if args.build:
        bdir = (args.build_dir or (llama_dir / "build_nexus")).resolve()
        return build_backend(llama_dir, args.mode, bdir, args.config, args.target, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
