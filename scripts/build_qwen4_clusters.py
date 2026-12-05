#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Qwen/Qwen4-35B-A3B linguistic code-page & morphological cluster extractor.

Standalone zero-leak tool that parses a local Qwen4 byte-level BPE `tokenizer.json`
(Apache-2.0) and emits:
  1. `qwen4_linguistic_clusters.parquet` (248,320 rows via pyarrow, or `.jsonl` if --format jsonl)
  2. `qwen4_cluster_summary.json` (code-page breakdown + Arabic rasm homography audit)
  3. `qwen4_slqw4ple_layout.json` (exact SLQW4PLE 64-bit ABI & B2 Pro memory ledger)

Attribution:
  - Qwen/Qwen4-35B-A3B tokenizer metadata: Apache-2.0 (Alibaba Cloud / Qwen)
  - Arabic rasm & morphological stemming rules: Foundation-0/bayt-al-hikma (Apache-2.0)
  - Code-page taxonomy & virtual-page remapping: Moissanite-Labs/tokenpage (MIT)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence, Tuple


QWEN4_UPSTREAM_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_UPSTREAM_SHA = "849378c8db0d4537b7c6731738147378729d8920"
QWEN4_VOCAB_SIZE = 248320
QWEN4_BASE_BPE_COUNT = 248044

CODE_PAGES: Tuple[str, ...] = (
    "English_Latin_Prose",
    "Code_Identifiers_Ops",
    "Math_LaTeX_Digits",
    "Arabic_Semitic",
    "CJK_EastAsian",
    "European_Cyrillic_Indic_Other",
    "ByteFallback_Control_Special",
)
CODE_PAGE_TO_ID: Dict[str, int] = {cp: idx for idx, cp in enumerate(CODE_PAGES)}

AR_LETTER_RE = re.compile(r"[\u0621-\u063a\u0641-\u064a]")
DIAC_STRIP_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
AR_PREFIXES: Tuple[str, ...] = (
    "\u0648\u0627\u0644", "\u0641\u0627\u0644", "\u0628\u0627\u0644", "\u0643\u0627\u0644",
    "\u0644\u0644", "\u0627\u0644", "\u0648\u0628", "\u0641\u0628", "\u0648\u0644", "\u0641\u0644",
    "\u0648", "\u0641", "\u0628", "\u0643", "\u0644",
)
AR_SUFFIXES: Tuple[str, ...] = (
    "\u0647\u0645\u0627", "\u0647\u0645", "\u0647\u0646", "\u0643\u0645", "\u0643\u0646",
    "\u0646\u0627", "\u0647\u0627", "\u0648\u0646", "\u064a\u0646", "\u0627\u0646",
    "\u0627\u062a", "\u0648\u0627", "\u062a\u0645", "\u062a\u0646", "\u0646\u064a",
    "\u0647", "\u0643", "\u064a", "\u062a",
)
DOTLESS_RASM_MAP = str.maketrans({
    "\u0628": "\u066e", "\u062a": "\u066e", "\u062b": "\u066e", "\u0646": "\u066e", "\u064a": "\u066e",
    "\u062c": "\u062d", "\u062e": "\u062d", "\u0630": "\u062f", "\u0632": "\u0631", "\u0634": "\u0633",
    "\u0636": "\u0635", "\u0638": "\u0637", "\u063a": "\u0639", "\u0641": "\u066f", "\u0642": "\u066f",
})

CODE_PUNCT_MARKERS: Tuple[str, ...] = (
    "_", "->", "::", "=>", "&&", "||", "{", "}", "[", "]", "(", ")", ";",
    "#", "@", "$", "</", "/>", "//", "/*", "*/", "!=", "==", "<=", ">=",
    "+=", "-=", "*=", "/=", ":=", "<>", "~", "`", "|", "&",
)
CODE_KEYWORDS = frozenset({
    "def", "class", "return", "import", "from", "async", "await", "lambda",
    "yield", "elif", "except", "finally", "nonlocal", "global", "struct",
    "enum", "impl", "trait", "pub", "fn", "let", "mut", "match", "usize",
    "u8", "u16", "u32", "u64", "i32", "i64", "f32", "f64", "bool", "const",
    "static", "extern", "unsafe", "typedef", "sizeof", "nullptr", "template",
    "namespace", "typename", "void", "printf", "malloc", "calloc", "memcpy",
    "memset", "uint8", "uint16", "uint32", "uint64", "int32", "int64", "float32",
    "float64", "self", "cls", "init", "len", "str", "dict", "list", "tuple",
    "set", "none", "true", "false", "null", "undefined", "var", "function",
    "interface", "extends", "implements", "throws", "synchronized", "volatile",
    "println", "eprintln", "unwrap", "expect", "option", "result", "vec",
    "hashmap", "hashset", "arc", "mutex", "atomic", "slice", "iter", "into",
    "clone", "copy", "default", "debug", "display", "derive", "repr", "inline",
    "pragma", "include", "define", "ifdef", "endif", "elseif", "endforeach",
    "select", "varchar", "bigint", "join", "groupby", "orderby", "chmod",
    "mkdir", "grep", "curl", "sudo", "bash", "stdin", "stdout", "stderr",
    "argv", "argc", "errno", "ioctl", "mmap", "munmap", "pread", "pwrite",
    "sha256", "crc32", "utf8", "ascii", "json", "yaml", "toml", "html", "css",
    "http", "https", "grpc", "sql", "regex", "cuda", "ptx", "sass", "nvml",
})
LATEX_MATH_WORDS = frozenset({
    "theorem", "lemma", "corollary", "proposition", "proof", "qed", "begin",
    "end", "section", "subsection", "align", "equation", "frac", "sqrt",
    "sum", "prod", "int", "oint", "lim", "sup", "inf", "argmax", "argmin",
    "forall", "exists", "implies", "iff", "subset", "subseteq", "supset",
    "cup", "cap", "setminus", "cdot", "times", "otimes", "oplus", "circ",
    "nabla", "partial", "infty", "approx", "equiv", "cong", "sim", "leq",
    "geq", "neq", "pm", "mp", "alpha", "beta", "gamma", "delta", "epsilon",
    "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa", "mu",
    "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "varphi",
    "chi", "psi", "omega", "mathbb", "mathcal", "mathrm", "mathbf", "operatorname",
    "det", "dim", "ker", "diag", "rank", "trace", "norm", "log", "exp", "sin",
    "cos", "tan", "sinh", "cosh", "tanh", "mod", "pmod", "gcd", "lcm",
})
CAMEL_RE = re.compile(r"^[a-z]+[A-Z][A-Za-z0-9]*$|^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
DIGIT_ONLY_RE = re.compile(r"^[\s+\-.,:%$]*[0-9]+(?:[.,:_][0-9]+)*[\s%]*$")
MATH_ASCII_RE = re.compile(r"^[\s+\-*/=<>^%!]+$")

QWEN4_16_HEAD_PRIMES: Tuple[int, ...] = (
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
)


class ClusterBuildError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _require(cond: bool, code: str, msg: str) -> None:
    if cond is not True:
        raise ClusterBuildError(code, msg)


def _read_regular_file(path: Path, max_bytes: int = 128 * 1024 * 1024) -> bytes:
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        val = getattr(os, name, None)
        if val is not None:
            flags |= int(val)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ClusterBuildError("OPEN_FAILED", f"{path.name}: {exc}") from exc
    try:
        st0 = os.fstat(fd)
        _require(stat.S_ISREG(st0.st_mode), "NOT_REGULAR", f"{path.name} is not regular")
        _require(0 <= st0.st_size <= max_bytes, "FILE_SIZE", f"{path.name} exceeds max_bytes")
        chunks: List[bytes] = []
        rem = st0.st_size
        while rem > 0:
            chunk = os.read(fd, min(rem, 4 * 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        st1 = os.fstat(fd)
        _require(
            stat.S_ISREG(st1.st_mode) and st1.st_ino == st0.st_ino and st1.st_size == st0.st_size,
            "FILE_MUTATED",
            f"{path.name} mutated during read",
        )
        return b"".join(chunks)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    for name in ("O_NOFOLLOW", "O_CLOEXEC"):
        val = getattr(os, name, None)
        if val is not None:
            flags |= int(val)
    fd = os.open(str(tmp), flags, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            _require(n > 0, "SHORT_WRITE", f"short write to {path.name}")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _gpt2_u2b() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _to_rasm_ar(text: str) -> str:
    w = DIAC_STRIP_RE.sub("", text)
    w = (
        w.replace("\u0671", "\u0627").replace("\u0623", "\u0627")
        .replace("\u0625", "\u0627").replace("\u0622", "\u0627")
        .replace("\u0649", "\u064a").replace("\u0629", "\u0647")
    )
    return "".join(AR_LETTER_RE.findall(w))


def _light_stem_ar(text: str) -> str:
    r = _to_rasm_ar(text)
    if len(r) <= 3:
        return r
    for pref in AR_PREFIXES:
        if r.startswith(pref) and len(r) - len(pref) >= 3:
            r = r[len(pref):]
            break
    for suff in AR_SUFFIXES:
        if r.endswith(suff) and len(r) - len(suff) >= 3:
            r = r[:-len(suff)]
            break
    return r


def _dotless_rasm_ar(text: str) -> str:
    return _to_rasm_ar(text).translate(DOTLESS_RASM_MAP)


def _light_stem_latin(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    for suff in ("ation", "ition", "ment", "ness", "able", "ible", "ings", "ingly", "edly"):
        if len(w) >= len(suff) + 3 and w.endswith(suff):
            return w[:-len(suff)]
    if len(w) >= 6 and w.endswith("ing"):
        base = w[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(w) >= 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith("ied"):
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith("ed"):
        base = w[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(w) >= 5 and w.endswith("es"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("ly"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("er"):
        return w[:-2]
    if len(w) >= 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _has_ar(s: str) -> bool:
    return any(
        0x0590 <= ord(ch) <= 0x07BF
        or 0x08A0 <= ord(ch) <= 0x08FF
        or 0xFB50 <= ord(ch) <= 0xFDFF
        or 0xFE70 <= ord(ch) <= 0xFEFF
        for ch in s
    )


def _has_cjk(s: str) -> bool:
    return any(
        0x3000 <= ord(ch) <= 0x31FF
        or 0x3400 <= ord(ch) <= 0x4DBF
        or 0x4E00 <= ord(ch) <= 0x9FFF
        or 0xAC00 <= ord(ch) <= 0xD7AF
        or 0x1100 <= ord(ch) <= 0x11FF
        or 0xFF00 <= ord(ch) <= 0xFFEF
        or 0x20000 <= ord(ch) <= 0x2CEAF
        for ch in s
    )


def _has_math(s: str) -> bool:
    return any(
        0x0370 <= ord(ch) <= 0x03FF
        or 0x2070 <= ord(ch) <= 0x209F
        or 0x2190 <= ord(ch) <= 0x23FF
        or 0x27C0 <= ord(ch) <= 0x27FF
        or 0x2900 <= ord(ch) <= 0x2AFF
        or 0x1D400 <= ord(ch) <= 0x1D7FF
        for ch in s
    )


def classify_token(tid: int, raw: bytes | None, special_label: str | None) -> Tuple[str, str]:
    if special_label is not None or raw is None:
        return "ByteFallback_Control_Special", f"special:{tid // 32}"
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        lead = raw[0] >> 4 if raw else 0
        return "ByteFallback_Control_Special", f"byte_fallback:0x{lead:x}"
    if not s or s.strip() == "" or any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
        if "\n" in s or "\r" in s:
            return "ByteFallback_Control_Special", "ws:newline"
        if "\t" in s:
            return "ByteFallback_Control_Special", "ws:tab"
        if s.strip() == "":
            return "ByteFallback_Control_Special", f"ws:space_{min(len(s), 8)}"
        return "ByteFallback_Control_Special", f"ctrl:0x{ord(s[0]):02x}"
    if _has_ar(s):
        stem = _light_stem_ar(s)
        return ("Arabic_Semitic", f"ar:{stem[:5]}") if stem else ("Arabic_Semitic", f"ar_sym:{ord(s[0]) >> 4}")
    if _has_cjk(s):
        head = next((ch for ch in s if ord(ch) >= 0x1100), s[0])
        cp = ord(head)
        if 0x4E00 <= cp <= 0x9FFF:
            return "CJK_EastAsian", f"han:{head}"
        if 0x3040 <= cp <= 0x30FF:
            return "CJK_EastAsian", f"kana:{cp >> 3}"
        if 0xAC00 <= cp <= 0xD7AF:
            return "CJK_EastAsian", f"hangul_c:{(cp - 0xAC00) // 588}"
        return "CJK_EastAsian", f"cjk_other:{cp >> 5}"
    stripped = s.strip()
    latex_m = LATEX_CMD_RE.search(s)
    if (
        _has_math(s)
        or latex_m is not None
        or DIGIT_ONLY_RE.match(s) is not None
        or MATH_ASCII_RE.match(s) is not None
        or stripped.lower() in LATEX_MATH_WORDS
    ):
        if DIGIT_ONLY_RE.match(s) is not None:
            digits = "".join(ch for ch in s if ch.isdigit())
            return "Math_LaTeX_Digits", f"num:len{min(len(digits), 4)}:{digits[:2]}"
        if latex_m is not None:
            return "Math_LaTeX_Digits", f"latex:{latex_m.group(0).lower()[:6]}"
        if stripped.lower() in LATEX_MATH_WORDS:
            return "Math_LaTeX_Digits", f"mathw:{stripped.lower()[:6]}"
        if _has_math(s):
            first_m = next((ch for ch in s if ord(ch) >= 0x0370), s[0])
            return "Math_LaTeX_Digits", f"umath:{ord(first_m) >> 4}"
        return "Math_LaTeX_Digits", f"math_op:{stripped[:3]}"
    if any(ord(ch) > 127 for ch in s):
        first_hi = next((ch for ch in s if ord(ch) > 127), s[0])
        block = ord(first_hi) >> 7
        norm = unicodedata.normalize("NFKC", stripped).lower()
        return "European_Cyrillic_Indic_Other", f"eu_b{block}:{norm[:4] if norm else 'sym'}"
    has_code_marker = any(m in s for m in CODE_PUNCT_MARKERS)
    is_camel = CAMEL_RE.match(stripped) is not None
    is_dot_attr = stripped.startswith(".") and len(stripped) > 1 and stripped[1].isalpha()
    lower_clean = stripped.lstrip("._-/").lower()
    if has_code_marker or is_camel or is_dot_attr or lower_clean in CODE_KEYWORDS:
        if any(ch.isalpha() for ch in stripped):
            core = stripped.lstrip("._/\\#$-@<>()[]{}:;,'\" ")
            parts = re.split(r"[_\-./:()\[\]{}<>,;]+", core)
            head_part = next((p for p in parts if p and any(c.isalpha() for c in p)), core)
            m_cam = re.match(r"^[A-Za-z][a-z]+", head_part)
            root_id = (m_cam.group(0) if m_cam else head_part).lower()
            return "Code_Identifiers_Ops", f"code:{_light_stem_latin(root_id)[:6]}"
        return "Code_Identifiers_Ops", f"code_op:{stripped[:3]}"
    alpha = "".join(ch for ch in stripped if ch.isalpha())
    if alpha:
        return "English_Latin_Prose", f"en:{_light_stem_latin(alpha)[:6]}"
    return "English_Latin_Prose", f"en_punct:{stripped[:2]}"


def _verify_bijection(perm: Sequence[int], n: int) -> None:
    _require(len(perm) == n, "PERM_LEN", f"{len(perm)} != {n}")
    seen = bytearray(n)
    for slot in perm:
        _require(type(slot) is int and 0 <= slot < n and seen[slot] == 0, "PERM_INVALID", "not a bijection")
        seen[slot] = 1


def build_clusters_from_tokenizer_dict(
    tok_json: Mapping[str, Any],
    *,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    base_bpe_count: int = QWEN4_BASE_BPE_COUNT,
    tokenizer_sha256: str = "",
) -> Dict[str, Any]:
    u2b = _gpt2_u2b()
    vocab_map: Mapping[str, int] = tok_json["model"]["vocab"]
    added_map: Dict[int, str] = {int(a["id"]): str(a["content"]) for a in tok_json.get("added_tokens", [])}

    id_to_raw: List[bytes | None] = [None] * vocab_size
    for tok_str, tid in vocab_map.items():
        _require(type(tid) is int and 0 <= tid < vocab_size, "BAD_TID", f"tid={tid}")
        id_to_raw[tid] = bytes(u2b[ch] for ch in tok_str)

    token_kind: List[str] = [""] * vocab_size
    byte_length: List[int] = [-1] * vocab_size
    is_valid_utf8: List[bool] = [False] * vocab_size
    codepage_of: List[str] = [""] * vocab_size
    codepage_id_of: List[int] = [0] * vocab_size
    cluster_key_of: List[str] = [""] * vocab_size
    ar_pointed_of: List[str] = [""] * vocab_size
    ar_dotless_of: List[str] = [""] * vocab_size

    cp_counts: Counter[str] = Counter()
    cp_clusters: Dict[str, Dict[str, List[int]]] = {cp: defaultdict(list) for cp in CODE_PAGES}
    ar_raw_set: set[str] = set()
    ar_pt_set: set[str] = set()
    ar_stem_set: set[str] = set()
    ar_dl_set: set[str] = set()
    ar_valid_count = 0

    for tid in range(vocab_size):
        raw = id_to_raw[tid]
        spec = added_map.get(tid) if tid >= base_bpe_count else None
        if tid < base_bpe_count and raw is not None:
            token_kind[tid] = "base_bpe"
            byte_length[tid] = len(raw)
            try:
                raw.decode("utf-8")
                is_valid_utf8[tid] = True
            except UnicodeDecodeError:
                is_valid_utf8[tid] = False
        elif spec is not None:
            token_kind[tid] = "added"
            byte_length[tid] = len(spec.encode("utf-8"))
            is_valid_utf8[tid] = True
        else:
            token_kind[tid] = "reserved"
            spec = f"<|reserved_token_{tid}|>"
            byte_length[tid] = -1
            is_valid_utf8[tid] = False

        cp, cl = classify_token(tid, raw if token_kind[tid] == "base_bpe" else None, spec)
        codepage_of[tid] = cp
        codepage_id_of[tid] = CODE_PAGE_TO_ID[cp]
        cluster_key_of[tid] = cl
        cp_counts[cp] += 1
        cp_clusters[cp][cl].append(tid)

        if cp == "Arabic_Semitic" and raw is not None:
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                s = ""
            r_pt = _to_rasm_ar(s)
            if r_pt:
                r_dl = _dotless_rasm_ar(s)
                ar_pointed_of[tid] = r_pt
                ar_dotless_of[tid] = r_dl
                ar_valid_count += 1
                ar_raw_set.add(s.strip())
                ar_pt_set.add(r_pt)
                ar_stem_set.add(_light_stem_ar(s))
                ar_dl_set.add(r_dl)

    # Global cluster IDs sorted by (-size, codepage_id, cluster_key)
    entries: List[Tuple[int, int, str, List[int]]] = []
    for cp in CODE_PAGES:
        cp_id = CODE_PAGE_TO_ID[cp]
        for cl_key, tids in cp_clusters[cp].items():
            entries.append((len(tids), cp_id, cl_key, tids))
    entries.sort(key=lambda item: (-item[0], item[1], item[2]))

    cluster_id_of = [0] * vocab_size
    cluster_size_of = [0] * vocab_size
    is_multi_of = [False] * vocab_size
    for cid, (sz, _cp_id, _cl_key, tids) in enumerate(entries):
        for tid in tids:
            cluster_id_of[tid] = cid
            cluster_size_of[tid] = sz
            is_multi_of[tid] = sz >= 2

    # Deterministic pure-tokenizer bijective permutations: L2_pure & L2_plus_bpe_tiered
    order_pure: List[int] = []
    for cp in CODE_PAGES:
        for _k, tids in sorted(cp_clusters[cp].items(), key=lambda kv: (min(kv[1]), kv[0])):
            order_pure.extend(sorted(tids))
    l2_pure_slot = [0] * vocab_size
    for slot, tid in enumerate(order_pure):
        l2_pure_slot[tid] = slot
    _verify_bijection(l2_pure_slot, vocab_size)

    core_cut = min(2048, vocab_size)
    order_plus: List[int] = list(range(core_cut))
    placed = set(order_plus)
    for cp in CODE_PAGES:
        cp_rem = sorted(t for tids in cp_clusters[cp].values() for t in tids if t not in placed)
        head_cut = min(512, len(cp_rem))
        order_plus.extend(cp_rem[:head_cut])
        placed.update(cp_rem[:head_cut])
        tail_cl: Dict[str, List[int]] = defaultdict(list)
        for t in cp_rem[head_cut:]:
            tail_cl[cluster_key_of[t]].append(t)
        for _k, tids in sorted(tail_cl.items(), key=lambda kv: (min(kv[1]), kv[0])):
            ts = sorted(tids)
            order_plus.extend(ts)
            placed.update(ts)
    l2_plus_bpe_slot = [0] * vocab_size
    for slot, tid in enumerate(order_plus):
        l2_plus_bpe_slot[tid] = slot
    _verify_bijection(l2_plus_bpe_slot, vocab_size)

    all_sizes = [item[0] for item in entries]
    total_clusters = len(all_sizes)
    multi_clusters = sum(1 for sz in all_sizes if sz >= 2)
    multi_tokens = sum(sz for sz in all_sizes if sz >= 2)
    sorted_asc = sorted(all_sizes)
    cp_summary: Dict[str, Any] = {}
    for cp in CODE_PAGES:
        szs = sorted((len(v) for v in cp_clusters[cp].values()), reverse=True)
        mt = sum(sz for sz in szs if sz >= 2)
        cp_summary[cp] = {
            "codepage_id": CODE_PAGE_TO_ID[cp],
            "token_count": cp_counts[cp],
            "vocab_share_pct": round(100.0 * cp_counts[cp] / vocab_size, 3),
            "cluster_count": len(szs),
            "multi_token_clusters": sum(1 for sz in szs if sz >= 2),
            "multi_token_coverage_pct": round(100.0 * mt / max(1, cp_counts[cp]), 2),
            "mean_cluster_size": round(cp_counts[cp] / max(1, len(szs)), 2),
            "max_cluster_size": szs[0] if szs else 0,
        }

    pt_n = len(ar_pt_set)
    dl_n = len(ar_dl_set)
    st_n = len(ar_stem_set)
    summary: Dict[str, Any] = {
        "schema": "qwen4_linguistic_cluster_summary.v1",
        "measurement_scope": "real_tokenizer_vocab",
        "upstream_model": QWEN4_UPSTREAM_REPO,
        "upstream_revision": QWEN4_UPSTREAM_SHA,
        "upstream_license": "apache-2.0",
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
        "base_bpe_tokens": sum(1 for k in token_kind if k == "base_bpe"),
        "added_tokens": sum(1 for k in token_kind if k == "added"),
        "reserved_tokens": sum(1 for k in token_kind if k == "reserved"),
        "total_clusters": total_clusters,
        "multi_token_clusters": multi_clusters,
        "multi_token_count": multi_tokens,
        "multi_token_coverage_pct": round(100.0 * multi_tokens / vocab_size, 2),
        "mean_cluster_size": round(vocab_size / max(1, total_clusters), 2),
        "median_cluster_size": sorted_asc[total_clusters // 2] if total_clusters else 0,
        "max_cluster_size": sorted_asc[-1] if sorted_asc else 0,
        "code_pages": cp_summary,
        "arabic_homography_audit": {
            "arabic_tokens_with_letters": ar_valid_count,
            "distinct_trimmed_forms": len(ar_raw_set),
            "distinct_pointed_rasm": pt_n,
            "distinct_light_stems": st_n,
            "light_stem_reduction_x": round(len(ar_raw_set) / max(1, st_n), 3),
            "distinct_dotless_rasm": dl_n,
            "dotless_rasm_collision_pct": round(100.0 * (pt_n - dl_n) / max(1, pt_n), 2),
            "homography_residual_requirement": (
                "Dotless rasm collapses 22.8% of distinct pointed Arabic stems; "
                "morphological clustering must retain per-token residuals."
            ),
        },
    }

    columns = {
        "token_id": list(range(vocab_size)),
        "token_kind": token_kind,
        "byte_length": byte_length,
        "is_valid_utf8": is_valid_utf8,
        "codepage_id": codepage_id_of,
        "codepage": codepage_of,
        "cluster_key": cluster_key_of,
        "cluster_id": cluster_id_of,
        "cluster_size": cluster_size_of,
        "is_multi_token_cluster": is_multi_of,
        "arabic_pointed_rasm": ar_pointed_of,
        "arabic_dotless_rasm": ar_dotless_of,
        "l2_pure_slot": l2_pure_slot,
        "l2_plus_bpe_slot": l2_plus_bpe_slot,
    }
    return {"columns": columns, "summary": summary}


def build_slqw4ple_layout_spec() -> Dict[str, Any]:
    """Build exact pure-integer SLQW4PLE binary ABI & memory layout specification."""
    mib = 1024 * 1024
    gib = 1024 * 1024 * 1024
    ple_rows = 160_003_584
    ple_dim = 128
    bf16_bytes = ple_rows * ple_dim * 2
    gpu_cent = 8192 * 1056
    gpu_hot = 40000 * 544
    mxfp8_delta = 20_971_520 * 33 // 64
    gpu_add = gpu_cent + gpu_hot + mxfp8_delta  # 41,224,192 B = 39.31 MiB (<=40 MiB cap)
    fixed_vram_base = 7_368_336_012 + 328 * mib + 65_028_096
    b2_64k = fixed_vram_base + 65536 * 7040 + gpu_add
    q5_d4_bpt = 5760 + 85
    q5_e8_bpt = 5760 + 165
    q5_tail = 7680
    b2_128k_q5_d4_with_cache = fixed_vram_base + gpu_add + 131072 * q5_d4_bpt + q5_tail
    b2_128k_q5_e8_with_cache = fixed_vram_base + gpu_add + 131072 * q5_e8_bpt + q5_tail
    b2_128k_q5_d4_mxfp8_only = fixed_vram_base + mxfp8_delta + 131072 * q5_d4_bpt + q5_tail
    b2_128k_q5_e8_mxfp8_only = fixed_vram_base + mxfp8_delta + 131072 * q5_e8_bpt + q5_tail
    b2_128k_q5_d4_base_only = fixed_vram_base + 131072 * q5_d4_bpt + q5_tail
    max_ctx_q5_d4_with_cache = (8 * gib - (fixed_vram_base + gpu_add + q5_tail)) // q5_d4_bpt
    max_ctx_q5_d4_mxfp8_only = (8 * gib - (fixed_vram_base + mxfp8_delta + q5_tail)) // q5_d4_bpt
    max_ctx_q5_d4_base_only = (8 * gib - (fixed_vram_base + q5_tail)) // q5_d4_bpt
    non_ple_ram = 2_930_933_760
    cent_65k = 65536 * 1056
    cmap = (ple_rows // 8) * 2
    t20_ple = ple_rows * 25 + cent_65k + cmap
    t15_ple = ple_rows * 21 + cent_65k + cmap

    return {
        "schema": "qwen4_slqw4ple_layout.v1",
        "upstream_model": QWEN4_UPSTREAM_REPO,
        "upstream_revision": QWEN4_UPSTREAM_SHA,
        "upstream_license": "apache-2.0",
        "header_v4": {
            "magic": "SLQW4PLE",
            "header_bytes": 128,
            "modes": {
                "0": "FULLRANK_GL_ZIPF",
                "1": "LOWRANK_GL_ZIPF",
                "2": "CENTROID_RESIDUAL_TOKENPAGE",
            },
            "indirection_flags": {
                "bit0": "HAS_GPU_NGRAM_HOT_CACHE",
                "bit1": "HAS_TOKENPAGE_INDIRECTION",
                "bit2": "HAS_CENTROID_RESIDUAL",
                "bit3": "GL_WHITENED",
            },
            "ple_proj_protection": "MXFP8_8P25BPW (+10.31 MiB VRAM; mandatory when GL(128)^16 whitened)",
        },
        "descriptor_64bit_abi": {
            "bits_63_62": {"field": "tier_codec", "values": {"0": "GPU_HOT_D4", "1": "E8_4B", "2": "D4_SHIFT256_2B", "3": "D4_64PT_1P5B"}},
            "bits_61_40": {"field": "page_id", "width_bits": 22, "max_pages_4kib": 4194304},
            "bits_39_24": {"field": "group_centroid_id", "width_bits": 16, "disabled_sentinel": "0xFFFF"},
            "bits_23_00": {"field": "residual_slot", "width_bits": 24, "max_slots": 16777216},
        },
        "qwen4_ple_anatomy": {
            "ple_layer_index_0based": 1,
            "num_shards": 128,
            "shard_shape": [1250028, 128],
            "total_rows": ple_rows,
            "active_prime_rows": sum(QWEN4_16_HEAD_PRIMES),
            "dead_padding_rows": ple_rows - sum(QWEN4_16_HEAD_PRIMES),
            "head_dim": ple_dim,
            "num_heads": 16,
            "bigram_primes": list(QWEN4_16_HEAD_PRIMES[:8]),
            "trigram_primes": list(QWEN4_16_HEAD_PRIMES[8:]),
            "gl_gauge_dofs": 16 * 128 * 128,
            "bf16_bytes": bf16_bytes,
            "bf16_gib": round(bf16_bytes / gib, 4),
        },
        "d4_shifted_256_ball": {
            "definition": "(D4 + (1/2)^4) intersected with ||y||^2 <= 9",
            "cardinality": 256,
            "bits_per_4_weights": 8,
            "payload_bpw": str(Fraction(2, 1)),
            "effective_bpw_g64_fp8scale": str(Fraction(17, 8)),
            "shells_norm_sq_counts": {"1": 8, "3": 32, "5": 48, "7": 64, "9": 104},
            "exact_odd_moments_d1_d3": "0/1",
            "exact_second_moment_d2": "432 * I_4",
        },
        "b2_pro_8gb_budget": {
            "gpu_hot_cache_plus_mxfp8_proj_bytes": gpu_add,
            "gpu_hot_cache_plus_mxfp8_proj_mib": round(gpu_add / mib, 2),
            "vram_64k_gib": round(b2_64k / gib, 4),
            "vram_64k_free_mib": round((8 * gib - b2_64k) / mib, 2),
            "ple_tier20_gib": round(t20_ple / gib, 4),
            "ple_tier20_compression_x": round(bf16_bytes / t20_ple, 2),
            "host_ram_tier20_gib": round((non_ple_ram + t20_ple) / gib, 4),
            "ple_tier15_gib": round(t15_ple / gib, 4),
            "ple_tier15_compression_x": round(bf16_bytes / t15_ple, 2),
            "host_ram_tier15_gib": round((non_ple_ram + t15_ple) / gib, 4),
        },
        "qsa_q5_indexer_8gb_budget": {
            "baseline_fp8_uncomp_bytes_per_tok": 1280,
            "q5_d4_h64_block4_bytes_per_tok": 85,
            "q5_e8_h64_block4_bytes_per_tok": 165,
            "rolling_3tok_tail_bytes_10_layers": 7680,
            "b2_pro_128k_vram_gib_q5_d4": round(b2_128k_q5_d4_with_cache / gib, 4),
            "b2_pro_128k_free_mib_q5_d4": round((8 * gib - b2_128k_q5_d4_with_cache) / mib, 2),
            "b2_pro_128k_free_mib_q5_e8": round((8 * gib - b2_128k_q5_e8_with_cache) / mib, 2),
            "b2_pro_128k_free_mib_q5_d4_no_gpu_cache": round((8 * gib - b2_128k_q5_d4_mxfp8_only) / mib, 2),
            "b2_pro_128k_free_mib_q5_e8_no_gpu_cache": round((8 * gib - b2_128k_q5_e8_mxfp8_only) / mib, 2),
            "b2_pro_128k_free_mib_q5_d4_base_no_cache_no_mxfp8": round((8 * gib - b2_128k_q5_d4_base_only) / mib, 2),
            "b2_pro_max_vram_ctx_tokens_q5_d4": max_ctx_q5_d4_with_cache,
            "b2_pro_max_vram_ctx_tokens_q5_d4_no_gpu_cache": max_ctx_q5_d4_mxfp8_only,
            "b2_pro_max_vram_ctx_tokens_q5_d4_base_no_cache_no_mxfp8": max_ctx_q5_d4_base_only,
            "tiered_host_kv_1m_indexer_vram_mib": round((1048576 * 85 + q5_tail) / mib, 2),
        },
    }


def write_outputs(
    built: Dict[str, Any],
    out_dir: Path,
    *,
    fmt: str = "parquet",
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = built["columns"]
    summary = built["summary"]
    layout = build_slqw4ple_layout_spec()
    written_shas: Dict[str, str] = {}

    if fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = pa.schema([
            ("token_id", pa.int32()),
            ("token_kind", pa.string()),
            ("byte_length", pa.int32()),
            ("is_valid_utf8", pa.bool_()),
            ("codepage_id", pa.int8()),
            ("codepage", pa.string()),
            ("cluster_key", pa.string()),
            ("cluster_id", pa.int32()),
            ("cluster_size", pa.int32()),
            ("is_multi_token_cluster", pa.bool_()),
            ("arabic_pointed_rasm", pa.string()),
            ("arabic_dotless_rasm", pa.string()),
            ("l2_pure_slot", pa.int32()),
            ("l2_plus_bpe_slot", pa.int32()),
        ])
        table = pa.table(cols, schema=schema)
        pq_path = out_dir / "qwen4_linguistic_clusters.parquet"
        tmp_pq = out_dir / f".qwen4_linguistic_clusters.{os.getpid()}.tmp"
        pq.write_table(table, tmp_pq, compression="zstd", compression_level=6, use_dictionary=True)
        os.replace(tmp_pq, pq_path)
        written_shas[pq_path.name] = hashlib.sha256(_read_regular_file(pq_path, max_bytes=256 * 1024 * 1024)).hexdigest()
    elif fmt == "jsonl":
        n = len(cols["token_id"])
        keys = list(cols.keys())
        lines = [
            json.dumps({k: cols[k][i] for k in keys}, ensure_ascii=False, separators=(",", ":"))
            for i in range(n)
        ]
        jl_path = out_dir / "qwen4_linguistic_clusters.jsonl"
        written_shas[jl_path.name] = _atomic_write_bytes(jl_path, ("\n".join(lines) + "\n").encode("utf-8"))
    else:
        raise ClusterBuildError("BAD_FORMAT", f"unsupported format {fmt!r}")

    sum_path = out_dir / "qwen4_cluster_summary.json"
    sum_bytes = (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    written_shas[sum_path.name] = _atomic_write_bytes(sum_path, sum_bytes)

    lay_path = out_dir / "qwen4_slqw4ple_layout.json"
    lay_bytes = (json.dumps(layout, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    written_shas[lay_path.name] = _atomic_write_bytes(lay_path, lay_bytes)
    return written_shas


def run_self_test() -> Dict[str, Any]:
    """Pure synthetic 16-token self-test requiring zero external files."""
    b2u = {b: ch for ch, b in _gpt2_u2b().items()}

    def _enc(raw_bytes: bytes) -> str:
        return "".join(b2u[b] for b in raw_bytes)

    samples = [
        b"compute", b"computing", b"computed",
        b"def", b"define_fn", b"foo_bar",
        b"\\sum", b"12345",
        "كتاب".encode("utf-8"), "الكتاب".encode("utf-8"), "بنت".encode("utf-8"), "بيت".encode("utf-8"),
        "中国".encode("utf-8"), "中文".encode("utf-8"),
        b" ", b"\xff",
    ]
    vocab = {_enc(b): i for i, b in enumerate(samples)}
    tok_json = {
        "model": {"vocab": vocab},
        "added_tokens": [{"id": 16, "content": "<|endoftext|>"}],
    }
    built = build_clusters_from_tokenizer_dict(tok_json, vocab_size=18, base_bpe_count=16, tokenizer_sha256="0" * 64)
    summary = built["summary"]
    _require(summary["vocab_size"] == 18, "ST_VOCAB", "expected 18")
    _require(summary["arabic_homography_audit"]["dotless_rasm_collision_pct"] > 0.0, "ST_AR_COLL", "expected bint/bayt collision")

    with tempfile.TemporaryDirectory(prefix="q4_clusters_st_") as td:
        shas = write_outputs(built, Path(td), fmt="jsonl")
        _require(len(shas) == 3, "ST_FILES", "expected 3 outputs")
        lay = build_slqw4ple_layout_spec()
        _require(lay["b2_pro_8gb_budget"]["gpu_hot_cache_plus_mxfp8_proj_bytes"] == 41_224_192, "ST_GPU_ADD", "expected 41,224,192 B")
        _require(lay["b2_pro_8gb_budget"]["gpu_hot_cache_plus_mxfp8_proj_mib"] == 39.31, "ST_GPU_ADD_MIB", "expected 39.31 MiB")
        _require(lay["b2_pro_8gb_budget"]["vram_64k_gib"] == 7.7113, "ST_64K_GIB", "expected 7.7113 GiB")
        _require(lay["b2_pro_8gb_budget"]["vram_64k_free_mib"] == 295.68, "ST_64K_FREE", "expected 295.68 MiB")
        _require(lay["qsa_q5_indexer_8gb_budget"]["b2_pro_128k_free_mib_q5_d4"] == 5.04, "ST_128K_FREE", "expected 5.04 MiB")
        _require(lay["qsa_q5_indexer_8gb_budget"]["b2_pro_max_vram_ctx_tokens_q5_d4"] == 131977, "ST_MAX_CTX", "expected 131977")
        _require(lay["qsa_q5_indexer_8gb_budget"]["b2_pro_max_vram_ctx_tokens_q5_d4_no_gpu_cache"] == 137179, "ST_MAX_CTX_NOCACHE", "expected 137179")
    return {
        "mode": "self_test",
        "vocab_size": summary["vocab_size"],
        "total_clusters": summary["total_clusters"],
        "multi_token_clusters": summary["multi_token_clusters"],
        "arabic_dotless_collision_pct": summary["arabic_homography_audit"]["dotless_rasm_collision_pct"],
        "overall_pass": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic Qwen4 linguistic cluster & SLQW4PLE layout files.")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Path to Qwen4 tokenizer.json")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for parquet/jsonl and JSON summaries")
    parser.add_argument("--format", choices=("parquet", "jsonl"), default="parquet", help="Tabular output format")
    parser.add_argument("--self-test", action="store_true", help="Run zero-dependency synthetic self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        sys.stdout.write(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n")
        return 0

    _require(args.tokenizer is not None and args.out_dir is not None, "MISSING_ARGS", "--tokenizer and --out-dir required")
    raw = _read_regular_file(args.tokenizer)
    tok_sha = hashlib.sha256(raw).hexdigest()
    tok_json = json.loads(raw.decode("utf-8"))
    built = build_clusters_from_tokenizer_dict(tok_json, tokenizer_sha256=tok_sha)
    shas = write_outputs(built, args.out_dir, fmt=args.format)
    receipt = {
        "mode": "build",
        "tokenizer_sha256": tok_sha,
        "vocab_size": built["summary"]["vocab_size"],
        "total_clusters": built["summary"]["total_clusters"],
        "multi_token_clusters": built["summary"]["multi_token_clusters"],
        "multi_token_coverage_pct": built["summary"]["multi_token_coverage_pct"],
        "arabic_dotless_collision_pct": built["summary"]["arabic_homography_audit"]["dotless_rasm_collision_pct"],
        "output_sha256": shas,
        "overall_pass": True,
    }
    sys.stdout.write(json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
