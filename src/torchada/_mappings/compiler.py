"""compiler CUDA->MUSA porting rules."""

import re

# Safe, side-effect-free C++ operand expressions (identifiers, `.`/`->` member
# accesses, and `[idx]` subscripts). Excludes arbitrary calls or nested parens.
_OPERAND = r"[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*|\[\s*[A-Za-z0-9_]+\s*\])*"

# Standalone single-line or multi-line CUDA PTX `asm volatile(...)` statement.
_PTX_ASM_STMT = re.compile(
    r"(?m)^(?P<indent>[ \t]*)asm\s+volatile\s*\(\s*"
    r'"(?P<insn>[^"\n]+?)"\s*:\s*(?P<outs>[^:;]+?)\s*:\s*(?P<ins>[^:;]+?)\s*\)\s*;'
)
_INSN_RE = re.compile(r"^\s*(?P<op>[a-z][a-z0-9_.]*)\s+(?P<args>[^;]+?)\s*;\s*(?:\\n|\\t|\s)*$")
_OUT_OP_RE = re.compile(rf'"=([fhr])"\s*\(\s*({_OPERAND})\s*\)')
_IN_OP_RE = re.compile(rf'"([fhr])"\s*\(\s*({_OPERAND})\s*\)')

_COMMENT_OR_STR_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)
_FP16_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"](?:musa_fp16|cuda_fp16)\.h[>"]')
_PRAGMA_ONCE_RE = re.compile(r"^[ \t]*#[ \t]*pragma[ \t]+once\b")
_IFNDEF_RE = re.compile(r"^[ \t]*#[ \t]*ifndef[ \t]+([A-Za-z_]\w*)\b")
_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\b")
_IF_RE = re.compile(r"^[ \t]*#[ \t]*if(?:def|ndef)?\b")
_ENDIF_RE = re.compile(r"^[ \t]*#[ \t]*endif\b")

_SCALAR_F16_OPS = {
    "add.f16": "__hadd",
    "add.rn.f16": "__hadd",
    "sub.f16": "__hsub",
    "sub.rn.f16": "__hsub",
    "mul.f16": "__hmul",
    "mul.rn.f16": "__hmul",
}
_PACKED_F16_OPS = {
    "add.f16x2": "__hadd2",
    "add.rn.f16x2": "__hadd2",
    "sub.f16x2": "__hsub2",
    "sub.rn.f16x2": "__hsub2",
    "mul.f16x2": "__hmul2",
    "mul.rn.f16x2": "__hmul2",
}


def _parse_ops(raw: str, pattern: re.Pattern):
    parsed = []
    for part in raw.split(","):
        m = pattern.fullmatch(part.strip())
        if not m:
            return None
        parsed.append((m.group(1), m.group(2)))
    return parsed


def _u32_to_h2(var: str) -> str:
    return (
        f"__halves2half2(__ushort_as_half(static_cast<unsigned short>({var})), "
        f"__ushort_as_half(static_cast<unsigned short>({var} >> 16)))"
    )


def _h2_to_u32(var: str) -> str:
    return (
        f"(static_cast<unsigned int>(__half_as_ushort(__low2half({var}))) | "
        f"(static_cast<unsigned int>(__half_as_ushort(__high2half({var}))) << 16))"
    )


def _do_block(indent: str, *stmts: str) -> str:
    return f"{indent}do {{ {' '.join(stmts)} }} while (0);"


def _lower_ptx_match(match: re.Match):
    """Lower one matched CUDA PTX asm statement to portable MUSA C++.

    Returns ``(replacement, needs_fp16_header)`` or ``(None, False)`` when the
    statement is outside the supported FP16/16-bit-pack subset.
    """
    m_insn = _INSN_RE.match(match.group("insn"))
    if not m_insn:
        return None, False

    op = m_insn.group("op")
    args = " ".join(m_insn.group("args").split())
    outs = _parse_ops(match.group("outs"), _OUT_OP_RE)
    ins = _parse_ops(match.group("ins"), _IN_OP_RE)
    if outs is None or ins is None:
        return None, False

    indent = match.group("indent")
    sig = (args, tuple(c for c, _ in outs), tuple(c for c, _ in ins))
    o = [v for _, v in outs]
    i = [v for _, v in ins]

    # 1) Scalar & packed FP16 <-> FP32 conversions
    if op == "cvt.f32.f16" and sig == ("%0, %1", ("f",), ("h",)):
        return (
            f"{indent}{o[0]} = __half2float(__ushort_as_half(static_cast<unsigned short>({i[0]})));",
            True,
        )

    if op == "cvt.rn.f16.f32" and sig == ("%0, %1", ("h",), ("f",)):
        return f"{indent}{o[0]} = __half_as_ushort(__float2half_rn({i[0]}));", True

    # PTX `cvt.rn.f16x2.f32 %0, %1, %2` puts %2 into the low 16 bits and %1 into the high 16 bits.
    if op == "cvt.rn.f16x2.f32" and sig == ("%0, %1, %2", ("r",), ("f", "f")):
        return (
            _do_block(
                indent,
                f"const unsigned short __ta_hi = __half_as_ushort(__float2half_rn({i[0]}));",
                f"const unsigned short __ta_lo = __half_as_ushort(__float2half_rn({i[1]}));",
                f"{o[0]} = static_cast<unsigned int>(__ta_lo) | (static_cast<unsigned int>(__ta_hi) << 16);",
            ),
            True,
        )

    # 2) 16-bit <-> 32-bit pack / unpack moves (`mov.b32`)
    if op == "mov.b32":
        if sig == ("%0, {%1, %1}", ("r",), ("h",)):
            return (
                _do_block(
                    indent,
                    f"const unsigned short __ta_v = static_cast<unsigned short>({i[0]});",
                    f"{o[0]} = static_cast<unsigned int>(__ta_v) | (static_cast<unsigned int>(__ta_v) << 16);",
                ),
                False,
            )
        if sig == ("%0, {%1, %2}", ("r",), ("h", "h")):
            return (
                _do_block(
                    indent,
                    f"const unsigned short __ta_lo = static_cast<unsigned short>({i[0]});",
                    f"const unsigned short __ta_hi = static_cast<unsigned short>({i[1]});",
                    f"{o[0]} = static_cast<unsigned int>(__ta_lo) | (static_cast<unsigned int>(__ta_hi) << 16);",
                ),
                False,
            )
        if sig == ("{%0, %1}, %2", ("h", "h"), ("r",)):
            return (
                _do_block(
                    indent,
                    f"const unsigned int __ta_v = static_cast<unsigned int>({i[0]});",
                    f"{o[0]} = static_cast<unsigned short>(__ta_v);",
                    f"{o[1]} = static_cast<unsigned short>(__ta_v >> 16);",
                ),
                False,
            )

    # 3) Scalar & packed FP16 arithmetic (`add`/`sub`/`mul`/`fma`)
    if op in _SCALAR_F16_OPS and sig == ("%0, %1, %2", ("h",), ("h", "h")):
        fn = _SCALAR_F16_OPS[op]
        return (
            f"{indent}{o[0]} = __half_as_ushort({fn}("
            f"__ushort_as_half(static_cast<unsigned short>({i[0]})), "
            f"__ushort_as_half(static_cast<unsigned short>({i[1]}))));",
            True,
        )

    if op == "fma.rn.f16" and sig == ("%0, %1, %2, %3", ("h",), ("h", "h", "h")):
        return (
            f"{indent}{o[0]} = __half_as_ushort(__hfma("
            f"__ushort_as_half(static_cast<unsigned short>({i[0]})), "
            f"__ushort_as_half(static_cast<unsigned short>({i[1]})), "
            f"__ushort_as_half(static_cast<unsigned short>({i[2]}))));",
            True,
        )

    if op in _PACKED_F16_OPS and sig == ("%0, %1, %2", ("r",), ("r", "r")):
        fn = _PACKED_F16_OPS[op]
        return (
            _do_block(
                indent,
                f"const unsigned int __ta_a = static_cast<unsigned int>({i[0]});",
                f"const unsigned int __ta_b = static_cast<unsigned int>({i[1]});",
                f"const __half2 __ta_r = {fn}({_u32_to_h2('__ta_a')}, {_u32_to_h2('__ta_b')});",
                f"{o[0]} = {_h2_to_u32('__ta_r')};",
            ),
            True,
        )

    if op == "fma.rn.f16x2" and sig == ("%0, %1, %2, %3", ("r",), ("r", "r", "r")):
        return (
            _do_block(
                indent,
                f"const unsigned int __ta_a = static_cast<unsigned int>({i[0]});",
                f"const unsigned int __ta_b = static_cast<unsigned int>({i[1]});",
                f"const unsigned int __ta_c = static_cast<unsigned int>({i[2]});",
                f"const __half2 __ta_r = __hfma2({_u32_to_h2('__ta_a')}, {_u32_to_h2('__ta_b')}, {_u32_to_h2('__ta_c')});",
                f"{o[0]} = {_h2_to_u32('__ta_r')};",
            ),
            True,
        )

    return None, False


def _strip_comments_keep_lines(source_code: str) -> str:
    """Replace comments with line-preserving blanks while leaving strings intact."""

    def _blank(match: re.Match) -> str:
        text = match.group(0)
        return "\n" * text.count("\n") if text.startswith(("/*", "//")) else text

    return _COMMENT_OR_STR_RE.sub(_blank, source_code)


def _ensure_musa_fp16_include(source_code: str) -> str:
    """Ensure ``<musa_fp16.h>`` is visible at unconditional top-level scope.

    Inserts after ``#pragma once``, or inside a true file-spanning header guard
    (``#ifndef GUARD / #define GUARD ... #endif``), or at line 0 — never inside
    an arbitrary ``#ifdef`` branch such as ``#ifdef USE_ROCM``.
    """
    orig_lines = source_code.splitlines(keepends=True)
    clean_lines = _strip_comments_keep_lines(source_code).splitlines(keepends=True)
    nonblank = [idx for idx, ln in enumerate(clean_lines) if ln.strip()]

    # Detect a true file-spanning include guard: first two non-blank lines are
    # `#ifndef G` / `#define G`, and nesting never returns to 0 before the last
    # non-blank line.
    guard_define_idx = None
    if len(nonblank) >= 3:
        m_if = _IFNDEF_RE.match(clean_lines[nonblank[0]])
        m_def = _DEFINE_RE.match(clean_lines[nonblank[1]])
        if m_if and m_def and m_if.group(1) == m_def.group(1):
            depth, closes_early = 0, False
            for idx in nonblank:
                if _IF_RE.match(clean_lines[idx]):
                    depth += 1
                elif _ENDIF_RE.match(clean_lines[idx]):
                    depth = max(0, depth - 1)
                    if depth == 0 and idx != nonblank[-1]:
                        closes_early = True
                        break
            if not closes_early and depth == 0:
                guard_define_idx = nonblank[1]

    base_depth = 1 if guard_define_idx is not None else 0
    depth = 0
    pragma_once_idx = None
    for idx, ln in enumerate(clean_lines):
        if _IF_RE.match(ln):
            depth += 1
        elif _ENDIF_RE.match(ln):
            depth = max(0, depth - 1)
        elif depth <= base_depth:
            if _FP16_INCLUDE_RE.match(ln):
                return source_code
            if pragma_once_idx is None and _PRAGMA_ONCE_RE.match(ln):
                pragma_once_idx = idx

    insert_idx = (
        pragma_once_idx + 1
        if pragma_once_idx is not None
        else (guard_define_idx + 1 if guard_define_idx is not None else 0)
    )
    orig_lines.insert(insert_idx, "#include <musa_fp16.h>\n")
    return "".join(orig_lines)


def port_half_ptx_source(source_code: str) -> str:
    """Lower supported CUDA FP16 / 16-bit-pack PTX asm blocks to MUSA C++.

    Runs at whole-file scope before line-by-line ``asm volatile`` neutralization
    so multiline PTX statements are handled cleanly and ``<musa_fp16.h>`` is
    injected once at unconditional top-level scope when needed. Comments and
    non-matching ``asm volatile`` blocks are left untouched.
    """
    if "asm" not in source_code:
        return source_code

    comment_spans = [
        (m.start(), m.end())
        for m in _COMMENT_OR_STR_RE.finditer(source_code)
        if m.group(0).startswith(("/*", "//"))
    ]
    needs_fp16_header = False

    def _replace(match: re.Match) -> str:
        nonlocal needs_fp16_header
        pos = match.start()
        if any(s <= pos < e for s, e in comment_spans):
            return match.group(0)
        replacement, needs_hdr = _lower_ptx_match(match)
        if replacement is None:
            return match.group(0)
        needs_fp16_header = needs_fp16_header or needs_hdr
        return replacement

    lowered = _PTX_ASM_STMT.sub(_replace, source_code)
    return _ensure_musa_fp16_include(lowered) if needs_fp16_header else lowered


MAPPING = {
    "CUDA_KERNEL_LOOP": "MUSA_KERNEL_LOOP",
    "CUDA_1D_KERNEL_LOOP": "MUSA_1D_KERNEL_LOOP",
    "CUDA_2D_KERNEL_LOOP": "MUSA_2D_KERNEL_LOOP",
    "CUDA_NUM_THREADS": "MUSA_NUM_THREADS",
    "#include <THC/THCAtomics.cuh>": "#include <THC/THCAtomics.muh>",
    "asm volatile": "if(0) asm volatile",
    "const void* __restrict__ ptrs[8]": "const void* ptrs[8]",
}
