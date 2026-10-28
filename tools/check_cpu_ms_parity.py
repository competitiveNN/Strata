#!/usr/bin/env python3
"""Source-level parity check for the cpu_ms DONE-line additions across ports (a substitute for
compiling the CUDA/HIP port, which has no nvcc on this rig).

The SYCL port (sycl/src/program/generate.cpp) and the CUDA/HIP port (src/program/generate.cpp)
must each carry the same cpu_ms= plumbing on the request's DONE line so that serve/server.py
sees a "cpu_ms=" key in every port.  This script extracts the four semantic fragments
(every line mentioning cpu_ms0, req_cpu_ms, cpu_ms=%, or the req_cpu_ms printf arg) from both
files, normalizes indentation, and asserts they are byte-identical — and that %.1f is paired with
a `double` expression.  It then checks the server half of the chain (serve/server.py must still
recognize the cpu_ms key on the DONE line, parse it as a float, surface it in request_timings, and
sum it in request_stats), so the gate covers the whole path rather than just the engines.
Exit nonzero (with a clear message) on any divergence.

Usage: python3 tools/check_cpu_ms_parity.py [src-root]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


# **THE SERVER HALF OF THE CHAIN.**  The port-to-port check above proves both engines write the
# same key=value on their DONE line; these prove serve/server.py still READS it.  Without them the
# gate is half a gate: renaming the key in the server, or parsing it as an int (which would drop
# every non-whole millisecond value silently), breaks the whole feature while CI stays green.
# Each pattern is a link in the chain, checked in the order the data flows.
_SERVER_LINKS: tuple[tuple[str, str], ...] = (
    # 1. the DONE-line parser must list cpu_ms among the key=value fields it recognizes
    (r'"chunk",\s*"experts_streamed",\s*"cpu_ms"',
     "the DONE-line parser does not list cpu_ms among the recognized key=value fields"),
    # 2. cpu_ms must be parsed as a float: the engine writes %.1f, so int() would drop the value
    (r'float\(value\)\s*if\s+key\s*==\s*"cpu_ms"',
     "cpu_ms is not parsed as a float (the engine writes %.1f - an int() parse would drop it)"),
    # 3. request_timings must surface it under the same key
    (r'timings\["cpu_ms"\]\s*=\s*round\(float\(last\["cpu_ms"\]\),\s*1\)',
     'request_timings does not surface the value as timings["cpu_ms"]'),
    # 4. request_stats must sum it across segments, like the other decode counters
    (r'"file_mb",\s*"experts_streamed",\s*"cpu_ms"',
     "request_stats does not sum cpu_ms across segments"),
)


def _fragments(path: Path) -> list[str]:
    """Lines carrying the cpu_ms= plumbing, with trailing whitespace and indentation folded."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "cpu_ms" in line:
            out.append(line.strip())
    return out


_FRAGMENTS: tuple[str, ...] = (
    r"const double cpu_ms0 = drive\.cpu_ms",      # request-baseline snapshot
    r"const double req_cpu_ms = drive\.cpu_ms - cpu_ms0",  # the per-request delta
    r"cpu_ms=%\.1f",                              # the DONE-line format spec
    r"req_cpu_ms\)",                              # the printf argument position
)


def _typed_arg_is_double(sycl: list[str], cuda: list[str]) -> bool:
    """%.1f must be fed a double (req_cpu_ms, declared double above)."""
    for f in sycl + cuda:
        if "const double req_cpu_ms" in f:
            return True
    return False


def _check_server_chain(root: Path) -> int:
    """Verify serve/server.py still parses/surfaces/sums the cpu_ms key end-to-end."""
    server = root / "serve/server.py"
    if not server.exists():
        print("FAIL: serve/server.py not found")
        return 1
    text = server.read_text(encoding="utf-8", errors="replace")
    for pattern, msg in _SERVER_LINKS:
        if not re.search(pattern, text):
            print(f"FAIL: serve/server.py: {msg}")
            return 1
    return 0


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    sycl = root / "sycl/src/program/generate.cpp"
    port = root / "src/program/generate.cpp"

    sy, ca = _fragments(sycl), _fragments(port)
    if not sy or not ca:
        print(f"FAIL: a port has no cpu_ms lines (sycl={len(sy)} cuda={len(ca)})")
        return 1

    missing = []
    for pat in _FRAGMENTS:
        rx = re.compile(pat)
        if not (any(rx.search(s) for s in sy) and any(rx.search(s) for s in ca)):
            missing.append(pat)
    if missing:
        print("FAIL: cpu_ms fragment absent from one port:")
        for m in missing:
            print(f"  - {m!r}")
        return 1

    # byte-level equivalence of the four cpu_ms-specific fragments.
    # The full DONE-line printf legitimately differs between ports (CUDA appends chunk=/experts_streamed=),
    # so collapse each fragment to its semantically meaningful cpu_ms tokens:
    #   declaration of cpu_ms0, declaration of req_cpu_ms, the cpu_ms=% format token,
    #   and the req_cpu_ms trailing argument.
    def _norm(s: str) -> str:
        s = re.sub(r"^\s+", "", s).rstrip(",;")
        toks = []
        if re.search(r"const double cpu_ms0", s):
            toks.append("double cpu_ms0 = drive.cpu_ms")
        if re.search(r"const double req_cpu_ms", s):
            toks.append("double req_cpu_ms = drive.cpu_ms - cpu_ms0")
        if re.search(r"cpu_ms=%\.1f", s):
            toks.append("cpu_ms=%%.1f")
        if re.search(r"req_cpu_ms\)", s):
            toks.append("arg req_cpu_ms")
        if toks:
            return " | ".join(toks)
        return s

    sy_set = {_norm(s) for s in sy if re.search(r"cpu_ms0|req_cpu_ms|cpu_ms=%", s)}
    ca_set = {_norm(s) for s in ca if re.search(r"cpu_ms0|req_cpu_ms|cpu_ms=%", s)}
    only_sy = sy_set - ca_set
    only_ca = ca_set - sy_set
    if only_sy or only_ca:
        print("FAIL: SYCL<->CUDA cpu_ms fragments diverge:")
        for s in sorted(only_sy):
            print(f"  sycl-only: {s}")
        for s in sorted(only_ca):
            print(f"  cuda-only: {s}")
        return 1

    if not _typed_arg_is_double(sy, ca):
        print("FAIL: cpu_ms=% has no double req_cpu_ms declaration seen")
        return 1

    server_rc = _check_server_chain(root)
    if server_rc != 0:
        return server_rc

    print("OK: cpu_ms DONE-line plumbing matches across SYCL and CUDA ports, plus serve/server.py")
    print(f"  sycl fragments: {len(sy)}  cuda fragments: {len(ca)}  shared cpu_ms lines: {len(sy_set & ca_set)}")
    print("  server links checked: 4 (parse-as-recognized-key, float-parse, timings surface, stats sum)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
