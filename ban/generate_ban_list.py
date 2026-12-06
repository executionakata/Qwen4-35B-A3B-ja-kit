#!/usr/bin/env python3
"""Generate a verified Japanese-safe foreign-script / Chinese-only token ban list
for Qwen4 / Qwen3.8 (and any BPE tokenizer or GGUF model).

Zero external dependencies (Python standard library only).

Outputs:
  - logit_bias.json       : {"<id>": -100, ...} (OpenAI / vLLM / llama.cpp / Strata compatible)
  - logit_bias_pairs.json : [[id, false], ...]  (Strata pair-list ban format)
  - ban_ids.txt           : id:<id> lines       (kestrom rows ban compatible)
  - audit_report.json     : Full counts, protected ranges, sample tokens, and SHA-256

License: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

# Chinese-only multi-character tokens composed exclusively of JIS-valid kanji
# that do NOT appear as valid Japanese words or substrings of common Japanese words.
# Every entry is matched by EXACT token text (never substring) to avoid collateral damage.
SAFE_ZH_ONLY_EXACT_TOKENS: Tuple[str, ...] = (
    "有的",
    "好的",
    "批量",
    "不是",
    "可以",
    "但是",
    "如果",
    "或者",
    "而且",
    "然后",
    "比如",
    "并且",
    "即使",
    "只要",
    "只有",
    "只是",
    "就是",
    "也是",
    "都是",
    "并非",
    "知道",
    "有些",
    "一些",
    "很多",
    "很少",
    "非常",
    "因为",
    "虽然",
    "无论",
    "不管",
    "除了",
    "以及",
    "对于",
    "关于",
    "通过",
    "这是",
    "那是",
    "这个",
    "那个",
    "这些",
    "那些",
    "什么",
    "怎么",
    "为什么",
    "已经",
    "还是",
    "应该",
    "需要",
    "没有",
    "不会",
    "不能",
    "可能",
)

# Strictly audited subset that cannot collide with valid Japanese words/compounds.
# Excluded from the above raw candidates:
#   - 非常 (非常口 / 非常に), 需要 (需要と供給), 不能 (不能), 可能 (可能性),
#     深入 (深入り), 所以 (所以), 依然 (依然として), 握手 (handshake in ZH IT jargon,
#     but common everyday JA word), 无论/通过/已经/没有/不会/这是/对于 etc. already caught by non_jis_han.
STRICT_SAFE_ZH_EXACT_TOKENS: Tuple[str, ...] = (
    "有的",
    "好的",
    "批量",
    "不是",
    "可以",
    "但是",
    "如果",
    "或者",
    "而且",
    "然后",
    "比如",
    "例如",
    "并且",
    "即使",
    "只要",
    "只有",
    "只是",
    "就是",
    "也是",
    "都是",
    "并非",
    "知道",
    "有些",
    "一些",
    "很多",
    "很少",
    "不管",
    "除了",
    "以及",
    "那是",
    "痛点",
    "想到",
    "在前",
    "而不是",
    "因此",
    "拆卸",
    "角色",
    "之后",
    "窗口",
    "成本",
    "并称",
    "日志",
    "返回",
    "不代表",
    "完全不同",
    # v0.2.26 4x10 audit additions (all verified against Qwen4 248k vocab with zero JA collision):
    # Simplified '征' for '徴' (JA: 特徴)
    "特征",
    "其特征",
    "的特征",
    "其特征在于",
    "特征的",
    "特征是",
    # Chinese '仍*' multi-char adverbs (single '仍' kept unbanned for 仍って)
    "仍以",
    "仍是",
    "仍然",
    "仍然是",
    "仍然存在",
    "但仍然",
    "仍在",
    "仍有",
    "仍未",
    "但仍",
    "仍需",
    "仍将",
    "仍能",
    "至今仍",
    "仍可",
    "仍存在",
    "仍旧",
    # Chinese function / copula / negation compounds
    "已是",
    "而非",
    "也只",
    "也只有",
    "也只是",
    "也只能",
    "不会被",
    "看不",
    "看不到",
    "看不出",
    "看不清",
    "看不起",
    "原因是",
    "的原因是",
    "主要原因是",
    "是因為",
    "是由于",
    "特点是",
    "缺点是",
    "的特点是",
    "也是如此",
    "如此的",
    "是如此",
    "尽管如此",
    "既然如此",
    "如此一来",
    "即便如此",
    "如此之",
    # Simplified '后' for '後' compounds ('皇后' and single '后' kept unbanned)
    "最后",
    "最后的",
    "最后一",
    "以后",
    "以后的",
    "背后",
    "背后的",
    "先后",
    "之后的",
    "后来",
    "后面",
    "随后",
    "今后",
    "前后",
    "身后",
    "落后",
    "后悔",
    "然后再",
    "后者",
    "完成后",
    "而后",
    "后台",
    "后果",
    "售后",
    # Simplified '几' for '幾' multi-char compounds (single '几' kept unbanned for 几帳/几帳面)
    "几乎",
    "几乎是",
    "几乎没有",
    "几乎所有",
    "以下几",
    "以下几点",
    "几何",
    "几率",
    "的几率",
    "几天",
    "前几天",
    "好几",
    "有几",
    "了几",
    # Chinese-only IT / modifier compounds ('需要' itself kept unbanned)
    "需要的",
    "密碼",
    "號碼",
    "硬件",
    "硬體",
    "字段",
    # Simplified '坏' for '壊' compounds (single '坏' kept unbanned for archaic JA 高坏/坏)
    "破坏",
    "损坏",
    "坏了",
    "好坏",
)


def unicode_to_bytes_map() -> Dict[str, int]:
    """Standard GPT-2 reversible byte <-> unicode mapping used by Qwen BPE vocab.json."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip((chr(c) for c in cs), bs))


# Simplified Chinese characters that happen to exist as rare JIS X 0208 Level-2
# archaic variants in cp932, while modern Japanese uses 無/従/個/気 instead.
JIS2_SIMPLIFIED_VARIANTS: Tuple[str, ...] = (
    "无",  # modern JA: 無 (frequently leaks in Qwen outputs, e.g. 啥也无 / 无かぎり)
    "从",  # modern JA: 従
    "个",  # modern JA: 個 (frequently leaks in 一个 / 这个)
    "气",  # modern JA: 気
    "档",  # modern JA: 檔/文書 (frequently leaks in 文档 / 归档)
    "并",  # modern JA: 並/併 (all 75 Qwen4 vocab tokens are Simplified Chinese, e.g. 并利用 / 并不 / 合并)
    "它",  # Chinese inanimate pronoun 'it' (all 59 Qwen4 vocab tokens are Chinese, e.g. 它 / 其它 / 它们 / 用它)
)


def is_jis_char(ch: str, *, include_jis2004: bool = False) -> bool:
    """Return True if `ch` is in JIS X 0208 (cp932).
    Optionally includes JIS X 0213 Level 3-4 (euc_jis_2004), though note that Level 3-4
    contains many Simplified Chinese forms (e.g., 构, 确, 极, 离, 种, 运, 达, 适, 众).
    """
    encs = ("cp932", "euc_jis_2004", "iso2022_jp_2004") if include_jis2004 else ("cp932",)
    for enc in encs:
        try:
            ch.encode(enc)
            return True
        except UnicodeEncodeError:
            continue
    return False


def classify_char(ch: str, *, include_jis2004: bool = False) -> str:
    cp = ord(ch)
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return "cyrillic"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return "hangul"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x2FA1F):
        if ch in JIS2_SIMPLIFIED_VARIANTS:
            return "jis2_simplified_variants"
        return "jis_han" if is_jis_char(ch, include_jis2004=include_jis2004) else "non_jis_han"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
        return "arabic"
    if 0x0E00 <= cp <= 0x0E7F:
        return "thai"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    return "other"


def _read_gguf_tokens(gguf_path: Path) -> List[Tuple[int, str, bool]]:
    """Read tokenizer.ggml.tokens directly from a GGUF file (zero dependencies).
    Returns list of (token_id, raw_bpe_or_text, is_gpt2_bpe_encoded).
    """
    with open(gguf_path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vt: int) -> None:
            if vt in (0, 1, 7):
                f.seek(1, 1)
            elif vt in (2, 3):
                f.seek(2, 1)
            elif vt in (4, 5, 6):
                f.seek(4, 1)
            elif vt in (10, 11, 12):
                f.seek(8, 1)
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF value type: {vt}")

        tokens: List[str] | None = None
        tok_model = "gpt2"
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.model" and vt == 8:
                tok_model = rstr()
            elif k == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et != 8:
                    raise ValueError(f"Expected string array for tokens, got type {et}")
                tokens = [rstr() for _ in range(cnt)]
            else:
                skip_val(vt)
        if tokens is None:
            raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")
        is_gpt2 = tok_model == "gpt2"
        return [(i, s, is_gpt2) for i, s in enumerate(tokens)]


def load_vocab_entries(source: Path) -> Tuple[List[Tuple[int, str, bool]], int]:
    """Load vocabulary from a tokenizer directory, vocab.json, tokenizer.json, or GGUF file.
    Returns (entries, special_start_hint).
    """
    if source.is_dir():
        if (source / "vocab.json").exists():
            source = source / "vocab.json"
        elif (source / "tokenizer.json").exists():
            source = source / "tokenizer.json"
        else:
            raise FileNotFoundError(f"No vocab.json or tokenizer.json found in {source}")

    if source.suffix.lower() == ".gguf":
        entries = _read_gguf_tokens(source)
        return entries, 248044 if len(entries) == 248320 else len(entries)

    data = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "model" in data and isinstance(data["model"], dict) and "vocab" in data["model"]:
        vocab = data["model"]["vocab"]
        added = {int(t["id"]) for t in data.get("added_tokens", []) if isinstance(t, dict) and "id" in t}
        special_start = min(added) if added else len(vocab)
        entries = [(int(tid), tok_str, True) for tok_str, tid in vocab.items()]
        return entries, special_start

    if isinstance(data, dict):
        entries = [(int(tid), tok_str, True) for tok_str, tid in data.items()]
        special_start = 248044 if len(entries) == 248320 else len(entries)
        return entries, special_start

    raise ValueError(f"Unsupported vocabulary file format: {source}")


def decode_token_text(tok_str: str, is_gpt2: bool, u2b: Dict[str, int]) -> Tuple[str | None, int]:
    """Decode a vocabulary token string into UTF-8 text.
    Returns (decoded_text_or_None_if_incomplete_utf8, byte_len).
    """
    if is_gpt2:
        try:
            raw = bytes(u2b[c] for c in tok_str)
        except KeyError:
            # Special token literal like <|endoftext|> or [PAD...]
            return None, 0
    else:
        raw = tok_str.encode("utf-8")
    try:
        return raw.decode("utf-8"), len(raw)
    except UnicodeDecodeError:
        return None, len(raw)


# Multi-letter ASCII prose token matcher for the optional `ja-novel` soft-penalty preset.
# Single-byte ASCII letters/digits/punctuation are ALWAYS protected (byte_len <= 1).
EN_PROSE_TOKEN_RE = re.compile(r"^[ \t]*[A-Za-z]{2,}[A-Za-z'-]*$")

# Short uppercase/marker tokens kept unpenalized even in `ja-novel` creative writing.
JA_NOVEL_KEEP_ASCII: Set[str] = {
    "OK", "NG", "SF", "TV", "PC", "AI", "ID", "CD", "AM", "PM", "HP", "MP",
    "Lv", "No", "vs", "BGM", "SNS", "URL", "POV", "Day", "DAY",
}


def is_en_prose_soft_target(text: str) -> bool:
    """Return True for multi-letter ASCII English-like tokens targeted by `ja-novel` soft bias."""
    if not EN_PROSE_TOKEN_RE.match(text):
        return False
    stripped = text.strip()
    if stripped in JA_NOVEL_KEEP_ASCII or stripped.upper() in JA_NOVEL_KEEP_ASCII:
        return False
    return True


# 2..4-letter ALLCAPS English prose/emphasis tokens that MUST still receive soft penalty
# in `ja-tech` (e.g., "ONLY" leaked in P11 `ONLY に留める`; "ONE" leaked in P06).
# SQL/HTTP/C/Tech 2..4-char tokens (JOIN, FROM, NULL, TRUE, VOID, JSON, HTTP, PDB, API, OK, NG)
# are intentionally NOT in this denylist so they remain at 0.0 bias.
ALLCAPS_PROSE_DENYLIST: Set[str] = {
    "ONLY", "VERY", "SUCH", "JUST", "EVEN", "ALSO", "MUST", "EVER", "ONCE",
    "WHY", "HOW", "WHO", "WHOM", "WHAT", "HERE", "THIS", "THAT", "SOME",
    "MORE", "MOST", "LESS", "MANY", "MUCH", "SAME", "BOTH", "EACH", "ONE",
    "TWO", "FOUR", "FIVE", "NINE", "NOW", "SOON", "LATE", "YET", "TOO",
    "NEAR", "AWAY", "BACK", "DOWN", "OVER", "OUT", "OFF", "YES", "NO",
    "WELL", "GOOD", "BEST", "BAD", "EASY", "FREE", "SURE", "REAL", "NICE",
    "HUGE", "TINY", "FINE", "HARD", "FAST", "SLOW", "HIGH", "LONG", "DEEP",
    "WIDE", "DARK", "WARM", "COLD", "COOL", "OLD", "NEW", "BIG", "FAR",
    "FEW", "LOT", "OWN", "WAY", "DAY", "MAN", "MEN", "BOY", "OUR", "HER",
    "HIM", "HIS", "SHE", "YOU", "THEY", "THEM", "WERE", "HAVE", "WILL",
    "NEED", "WANT", "KNOW", "MAKE", "TAKE", "GIVE", "COME", "CAME", "WENT",
    "GONE", "SAID", "SAY", "SAW", "SEE", "GOT", "MAY", "CAN", "BUT", "THE",
}

# Compact, strictly case-sensitive allowlist of programming keywords, builtins, types,
# test primitives, SQL/HTTP/Dockerfile 5+ char uppercase keywords, CLI tools, and
# non-prose dev identifiers. Matched after `.strip(" \t")` so `"def"` and `" def"` both stay 0.0.
TECH_CODE_ALLOWLIST: Set[str] = {
    # Python keywords, literals, builtins & dunder cores
    "def", "class", "return", "yield", "import", "from", "as", "if", "elif", "else",
    "for", "while", "break", "continue", "pass", "try", "except", "finally", "raise",
    "with", "assert", "lambda", "del", "global", "nonlocal", "async", "await", "match",
    "case", "and", "or", "not", "in", "is", "None", "True", "False", "self", "cls",
    "super", "init", "main", "repr", "str", "int", "float", "bool", "bytes", "bytearray",
    "list", "tuple", "set", "frozenset", "dict", "type", "object", "len", "range",
    "enumerate", "zip", "map", "filter", "sorted", "reversed", "min", "max", "sum",
    "abs", "round", "divmod", "any", "all", "isinstance", "issubclass", "hasattr",
    "getattr", "setattr", "delattr", "callable", "iter", "next", "open", "print",
    "format", "chr", "ord", "hex", "bin", "oct", "id", "hash", "dir", "vars",
    "property", "staticmethod", "classmethod", "dataclass", "dataclasses", "typing",
    "Optional", "Union", "Any", "Callable", "Iterable", "Iterator", "Sequence",
    "Mapping", "Dict", "List", "Tuple", "Set", "Protocol", "Literal", "Final", "Path",
    "pathlib", "asyncio", "collections", "defaultdict", "Counter", "deque", "itertools",
    "functools", "re", "os", "sys", "io", "time", "datetime", "logging", "logger",
    "unittest", "pytest", "mock", "fixture", "parametrize", "monkeypatch",
    "append", "extend", "insert", "remove", "pop", "update", "keys", "values", "items",
    "get", "setdefault", "split", "splitlines", "join", "strip", "lstrip", "rstrip",
    "replace", "startswith", "endswith", "lower", "upper", "encode", "decode",
    "dumps", "loads", "dump", "load", "read", "write", "close", "flush", "seek",
    "exists", "mkdir", "unlink", "resolve", "glob", "rglob", "sub", "search", "findall",
    "compile", "copy", "deepcopy", "add", "discard", "getitem", "setitem", "enter",
    "exit", "eq", "ne", "lt", "le", "gt", "ge", "slots", "doc", "name", "file",
    "args", "kwargs",
    # JS / TS / Web / JSON / HTML
    "const", "let", "var", "function", "typeof", "instanceof", "void", "delete", "new",
    "this", "export", "default", "extends", "implements", "interface", "enum",
    "namespace", "readonly", "private", "protected", "public", "abstract", "declare",
    "keyof", "infer", "never", "unknown", "boolean", "number", "string", "bigint",
    "symbol", "undefined", "null", "true", "false", "NaN", "Infinity", "console", "log",
    "warn", "error", "debug", "window", "document", "process", "module", "exports",
    "require", "Promise", "Array", "Object", "String", "Number", "Boolean", "Map",
    "Error", "RegExp", "Date", "Math", "Buffer", "fetch", "then", "catch", "push",
    "shift", "unshift", "slice", "splice", "concat", "includes", "reduce", "flat",
    "entries", "assign", "freeze", "length", "prototype", "constructor", "describe",
    "test", "expect", "jest", "vitest", "div", "span", "img", "src", "href", "rel",
    "alt", "nav", "ul", "li", "tr", "td", "th", "thead", "tbody", "form", "input",
    "button", "label", "textarea", "canvas", "script", "style", "meta", "link", "props",
    "ref", "dom",
    # Rust / Go / C / C++
    "fn", "mut", "pub", "mod", "use", "crate", "impl", "trait", "struct", "unsafe",
    "extern", "move", "loop", "where", "dyn", "Self", "Some", "Ok", "Err", "Option",
    "Result", "Vec", "Box", "Rc", "Arc", "Cell", "Mutex", "usize", "isize", "char",
    "unwrap", "clone", "into", "collect", "println", "eprintln", "vec", "panic",
    "derive", "Debug", "Clone", "Copy", "Default", "Send", "Sync", "serde", "tokio",
    "func", "package", "defer", "go", "chan", "select", "fallthrough", "switch", "make",
    "cap", "recover", "nil", "iota", "byte", "rune", "uint", "uintptr", "fmt",
    "Sprintf", "Printf", "Println", "Errorf", "sizeof", "typedef", "union", "static",
    "volatile", "inline", "goto", "short", "long", "signed", "unsigned", "double",
    "auto", "constexpr", "decltype", "noexcept", "nullptr", "template", "typename",
    "using", "virtual", "override", "final", "explicit", "operator", "std", "cout",
    "cerr", "endl", "cin", "vector", "pair", "malloc", "calloc", "realloc", "memcpy",
    "memset", "strlen", "strcmp", "printf", "fprintf", "snprintf", "include", "define",
    "ifdef", "ifndef", "endif", "pragma",
    # SQL / HTTP / Dockerfile / System 5+ char uppercase + lowercase SQL keywords
    "SELECT", "WHERE", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "TABLE",
    "INDEX", "GROUP", "ORDER", "LIMIT", "OFFSET", "HAVING", "UNION", "INNER", "OUTER",
    "RIGHT", "CROSS", "VALUES", "PRIMARY", "FOREIGN", "UNIQUE", "DEFAULT", "CHECK",
    "BEGIN", "COMMIT", "ROLLBACK", "TRUNCATE", "EXPLAIN", "ANALYZE", "DISTINCT",
    "EXISTS", "BETWEEN", "RETURNING", "CASCADE", "CONSTRAINT", "REFERENCES", "VARCHAR",
    "BIGINT", "SMALLINT", "INTEGER", "NUMERIC", "DECIMAL", "BOOLEAN", "TIMESTAMP",
    "SERIAL", "PRAGMA", "HTTPS", "PATCH", "OPTIONS", "CONNECT", "TRACE", "ASCII",
    "STDIN", "STDOUT", "STDERR", "POSIX", "LINUX", "DOCKER", "NGINX", "REDIS", "KAFKA",
    "CMAKE", "CARGO", "PYTEST", "OPENAI", "STRATA", "FALSE", "ERROR", "DEBUG", "FATAL",
    "PANIC", "CONST", "STATIC", "FINAL", "ASYNC", "AWAIT", "YIELD", "MATCH", "BREAK",
    "WHILE", "RETURN", "IMPORT", "EXPORT", "PUBLIC", "CLASS", "STRUCT", "TRAIT",
    "SUPER", "LABEL", "EXPOSE", "ENTRYPOINT", "VOLUME", "WORKDIR", "HEALTHCHECK",
    "UNLOGGED", "PARTITION",
    "table", "index", "limit", "offset", "having", "distinct", "commit", "rollback",
    "truncate", "varchar", "timestamp",
    # Shell / CLI / Docker / K8s / Infra / Non-prose Dev Abbreviations
    "fi", "esac", "done", "do", "echo", "pwd", "ls", "cp", "mv", "rm", "rmdir", "touch",
    "chmod", "chown", "cat", "grep", "rg", "sed", "awk", "xargs", "sort", "uniq", "wc",
    "cut", "tee", "tar", "gzip", "curl", "wget", "ssh", "scp", "rsync", "kill", "sudo",
    "apt", "apk", "brew", "dnf", "yum", "systemctl", "journalctl", "jq", "yq", "git",
    "docker", "podman", "kubectl", "helm", "terraform", "ansible", "npm", "npx", "pnpm",
    "yarn", "bun", "deno", "node", "python", "pip", "uv", "poetry", "mypy", "ruff",
    "cargo", "rustc", "gcc", "clang", "cmake", "ninja", "gradle", "mvn", "java", "javac",
    "dotnet", "psql", "mysql", "sqlite", "redis", "nginx", "postgres", "http", "https",
    "localhost", "json", "yaml", "toml", "xml", "html", "css", "svg", "utf", "ascii",
    "cors", "jwt", "oauth", "Bearer", "schema", "api", "sdk", "cli", "gui", "tui", "ide",
    "lsp", "mcp", "ast", "jit", "gil", "eof", "cpu", "gpu", "vram", "cuda", "gguf",
    "pod", "pods", "svc", "ingress", "replicas", "containers", "metadata", "spec",
    "configmap", "statefulset", "daemonset", "cronjob", "Kubernetes", "Docker", "Linux",
    "Git", "Redis", "Postgres", "Nginx", "Sentry", "Prometheus", "Grafana", "Python",
    "idx", "val", "vals", "res", "ret", "err", "errs", "msg", "buf", "ctx", "req",
    "resp", "cfg", "config", "opt", "opts", "env", "dst", "tmp", "ptr", "pkg", "cmd",
    "arg", "attr", "obj", "seq", "arr", "num", "cnt", "dev", "prod", "repo", "auth",
    "sync", "vs",
}


def is_ja_tech_protected(text: str) -> bool:
    """Return True if an `EN_PROSE_TOKEN_RE`-matched token should stay at 0.0 bias in `ja-tech`.

    Tokens containing `_` (`_dedupe`, `snake_case`), digits (`utf8`, `k8s`, `int32`),
    punctuation/operators (`.append`, `--flag`, `/api`), or <=1 letter (`a`, ` i`, `    x`)
    already fail `EN_PROSE_TOKEN_RE` and remain at 0.0 bias before this helper is called.
    """
    s = text.strip(" \t")
    if not s:
        return True
    if s in TECH_CODE_ALLOWLIST:
        return True
    # Structural mixed-case identifiers (camelCase, PascalCase, ACRONYMCase);
    # rejects TitleCase prose like "Problem" or "Whereas".
    if s.isalpha() and any(c.islower() for c in s) and any(c.isupper() for c in s[1:]):
        return True
    # Short ALLCAPS acronyms / SQL / HTTP / C tokens (2..4 chars), minus prose emphasis words.
    if s.isalpha() and s.isupper() and 2 <= len(s) <= 4 and s not in ALLCAPS_PROSE_DENYLIST:
        return True
    return False


def build_ban_plan(
    entries: Iterable[Tuple[int, str, bool]],
    *,
    special_start: int,
    categories: Set[str],
    zh_exact_phrases: Set[str],
    allow_tokens: Set[str] | None = None,
    include_jis2004: bool = False,
    soft_en_prose: bool = False,
    protect_tech_code: bool = False,
) -> Dict[str, object]:
    """Classify vocabulary entries and build a strictly audited ban plan."""
    u2b = unicode_to_bytes_map()
    allow_tokens = allow_tokens or set()

    by_category: Dict[str, List[Tuple[int, str]]] = {
        "non_jis_han": [],
        "jis2_simplified_variants": [],
        "cyrillic": [],
        "hangul": [],
        "arabic": [],
        "thai": [],
        "devanagari": [],
        "zh_exact_phrases": [],
        "en_prose_soft": [],
    }
    protected_special = 0
    protected_incomplete_utf8 = 0
    protected_single_byte = 0
    protected_tech_code = 0
    total_vocab = 0
    banned_ids: Set[int] = set()
    soft_en_ids: Set[int] = set()

    for tid, tok_str, is_gpt2 in entries:
        total_vocab += 1
        if tid >= special_start:
            protected_special += 1
            continue
        text, byte_len = decode_token_text(tok_str, is_gpt2, u2b)
        if text is None:
            protected_incomplete_utf8 += 1
            continue
        if byte_len <= 1:
            protected_single_byte += 1
            continue
        if text in allow_tokens or text.strip(" \t") in allow_tokens:
            continue

        matched_cats: Set[str] = set()
        for ch in text:
            c = classify_char(ch, include_jis2004=include_jis2004)
            if c in categories:
                matched_cats.add(c)

        if "zh_exact_phrases" in categories and (
            text in zh_exact_phrases or text.lstrip(" \t") in zh_exact_phrases
        ):
            matched_cats.add("zh_exact_phrases")

        if matched_cats:
            banned_ids.add(tid)
            for c in matched_cats:
                by_category[c].append((tid, text))
        elif soft_en_prose:
            if protect_tech_code:
                if EN_PROSE_TOKEN_RE.match(text):
                    if is_ja_tech_protected(text):
                        protected_tech_code += 1
                    else:
                        soft_en_ids.add(tid)
                        by_category["en_prose_soft"].append((tid, text))
            elif is_en_prose_soft_target(text):
                soft_en_ids.add(tid)
                by_category["en_prose_soft"].append((tid, text))

    for k in by_category:
        by_category[k].sort(key=lambda x: x[0])

    sorted_ids = sorted(banned_ids)
    sorted_soft_en_ids = sorted(soft_en_ids)
    protected_summary: Dict[str, int] = {
        "special_tokens": protected_special,
        "incomplete_utf8_or_literal": protected_incomplete_utf8,
        "single_byte_tokens": protected_single_byte,
    }
    if protect_tech_code:
        protected_summary["tech_code_tokens"] = protected_tech_code

    return {
        "total_vocab": total_vocab,
        "special_start": special_start,
        "protected": protected_summary,
        "enabled_categories": sorted(categories) + (["en_prose_soft"] if soft_en_prose else []),
        "zh_exact_phrases_configured": sorted(zh_exact_phrases),
        "total_banned": len(sorted_ids),
        "total_soft_penalized": len(sorted_soft_en_ids),
        "counts_by_category": {k: len(v) for k, v in by_category.items()},
        "samples_by_category": {k: v[:25] for k, v in by_category.items() if v},
        "zh_exact_phrases_matched": by_category["zh_exact_phrases"],
        "banned_ids": sorted_ids,
        "soft_en_ids": sorted_soft_en_ids,
    }


def write_outputs(
    plan: Dict[str, object],
    out_dir: Path,
    bias_value: float = -100.0,
    soft_en_bias: float = -5.0,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    banned_ids: List[int] = plan["banned_ids"]  # type: ignore[assignment]
    soft_en_ids: List[int] = plan.get("soft_en_ids", [])  # type: ignore[assignment]

    bias_dict: Dict[str, float] = {}
    bias_pairs: List[List[object]] = []
    # Merge in sorted token ID order for deterministic SHA-256
    all_items: List[Tuple[int, float, bool]] = [(i, bias_value, True) for i in banned_ids] + [
        (i, soft_en_bias, False) for i in soft_en_ids
    ]
    all_items.sort(key=lambda x: x[0])
    for tid, val, is_hard in all_items:
        bias_dict[str(tid)] = val
        bias_pairs.append([tid, False if is_hard and val == -100.0 else val])
    ban_txt = "\n".join(f"id:{i}" for i in banned_ids) + ("\n" if banned_ids else "")

    p_dict = out_dir / "logit_bias.json"
    p_pairs = out_dir / "logit_bias_pairs.json"
    p_txt = out_dir / "ban_ids.txt"
    p_report = out_dir / "audit_report.json"

    p_dict.write_text(json.dumps(bias_dict, separators=(",", ":")), encoding="utf-8")
    p_pairs.write_text(json.dumps(bias_pairs, separators=(",", ":")), encoding="utf-8")
    p_txt.write_text(ban_txt, encoding="utf-8")

    sha_dict = hashlib.sha256(p_dict.read_bytes()).hexdigest()
    report = {k: v for k, v in plan.items() if k not in ("banned_ids", "soft_en_ids")}
    report["bias_value"] = bias_value
    if soft_en_ids:
        report["soft_en_bias"] = soft_en_bias
    report["outputs"] = {
        "logit_bias.json": {"sha256": sha_dict, "bytes": p_dict.stat().st_size},
        "logit_bias_pairs.json": {"bytes": p_pairs.stat().st_size},
        "ban_ids.txt": {"bytes": p_txt.stat().st_size},
    }
    p_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "logit_bias": str(p_dict),
        "logit_bias_pairs": str(p_pairs),
        "ban_ids": str(p_txt),
        "audit_report": str(p_report),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Japanese-safe token ban lists for Qwen4 / BPE models.")
    ap.add_argument("--source", required=True, type=Path, help="Path to tokenizer dir, vocab.json, tokenizer.json, or .gguf")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    ap.add_argument(
        "--preset",
        choices=("ja-scripts-only", "ja-zh-only", "ja-strict", "ja-strict-plus-extra", "ja-novel", "ja-tech"),
        default="ja-strict",
        help="ja-scripts-only: non-JIS Han + Cyrillic + Hangul; "
             "ja-zh-only: non-JIS Han + JIS-2 simplified + Chinese-only exact tokens (keeps Cyrillic and Hangul); "
             "ja-strict: ja-zh-only + Cyrillic + Hangul (50,822 tokens on Qwen4); "
             "ja-strict-plus-extra: + Arabic/Thai/Devanagari; "
             "ja-novel: ja-strict + -5.0 soft bias on multi-letter English prose tokens for Japanese creative writing; "
             "ja-tech: ja-strict + soft bias (-2.5 default) on non-code English prose tokens for coding/OpenCode",
    )
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not ban Cyrillic tokens (Russian/Ukrainian/etc.)")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not ban Hangul tokens (Korean)")
    ap.add_argument("--special-start", type=int, default=None, help="Override first special token ID to protect")
    ap.add_argument("--bias", type=float, default=-100.0, help="Hard ban logit bias value (default: -100.0)")
    ap.add_argument(
        "--en-soft-bias",
        type=float,
        default=None,
        help="Soft bias for English prose tokens (default: -5.0 for ja-novel, -2.5 for ja-tech)",
    )
    ap.add_argument("--extra-zh-phrases", type=Path, default=None, help="Optional UTF-8 file (one exact token per line)")
    ap.add_argument("--protect-jis2004", action="store_true", help="Also protect JIS X 0213 Level 3-4 kanji (allows 构/确/极 etc.)")
    args = ap.parse_args()

    resolved_soft_bias = args.en_soft_bias
    if resolved_soft_bias is None:
        resolved_soft_bias = -2.5 if args.preset == "ja-tech" else -5.0
    if args.bias > 0 or resolved_soft_bias > 0:
        raise ValueError(f"Logit bias penalties must be <= 0 (got bias={args.bias}, en_soft_bias={resolved_soft_bias})")

    entries, hint = load_vocab_entries(args.source)
    special_start = args.special_start if args.special_start is not None else hint

    cats: Set[str] = {"non_jis_han"}
    if args.preset != "ja-zh-only":
        if not args.keep_cyrillic:
            cats.add("cyrillic")
        if not args.keep_hangul:
            cats.add("hangul")
    zh_phrases: Set[str] = set()
    soft_en_prose = args.preset in ("ja-novel", "ja-tech")
    protect_tech_code = args.preset == "ja-tech"
    if args.preset in ("ja-zh-only", "ja-strict", "ja-strict-plus-extra", "ja-novel", "ja-tech"):
        cats.update({"jis2_simplified_variants", "zh_exact_phrases"})
        zh_phrases.update(STRICT_SAFE_ZH_EXACT_TOKENS)
    if args.preset == "ja-strict-plus-extra":
        cats.update({"arabic", "thai", "devanagari"})
    if args.extra_zh_phrases is not None:
        cats.add("zh_exact_phrases")
        for line in args.extra_zh_phrases.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                zh_phrases.add(s)

    plan = build_ban_plan(
        entries,
        special_start=special_start,
        categories=cats,
        zh_exact_phrases=zh_phrases,
        include_jis2004=args.protect_jis2004,
        soft_en_prose=soft_en_prose,
        protect_tech_code=protect_tech_code,
    )
    paths = write_outputs(plan, args.out_dir, bias_value=args.bias, soft_en_bias=resolved_soft_bias)
    print(json.dumps({
        "ok": True,
        "preset": args.preset,
        "en_soft_bias": resolved_soft_bias if soft_en_prose else None,
        "total_vocab": plan["total_vocab"],
        "total_banned": plan["total_banned"],
        "total_soft_penalized": plan["total_soft_penalized"],
        "protected": plan["protected"],
        "counts_by_category": plan["counts_by_category"],
        "zh_exact_phrases_matched": plan["zh_exact_phrases_matched"],
        "outputs": paths,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
