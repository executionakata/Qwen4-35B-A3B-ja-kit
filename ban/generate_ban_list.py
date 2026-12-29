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
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

# Strictly audited Chinese-only multi-character tokens composed exclusively of JIS-valid kanji
# that rarely collide with modern Japanese words/compounds.
# Every entry is matched by EXACT token text (never substring) to avoid collateral damage.
# Excluded raw candidates that DO appear in everyday/technical Japanese:
#   - 非常 (非常口 / 非常に), 需要 (需要と供給), 不能 (不能), 可能 (可能性),
#     深入 (深入り), 所以 (所以), 依然 (依然として), 握手 (common everyday JA word),
#     痛点 (medical/standard JA term), 想到 / 知道 (dictionary JA compounds),
#     无论/通过/已经/没有/不会/这是/对于 etc. already caught by non_jis_han.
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
    "有些",
    "一些",
    "很多",
    "很少",
    "不管",
    "除了",
    "以及",
    "那是",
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
    # Simplified '几' for '幾' multi-char compounds (single '几' kept unbanned for 几帳/几帳面;
    # '几何' removed in v0.5.0 to protect rare Japanese 'いくばく' spelling)
    "几乎",
    "几乎是",
    "几乎没有",
    "几乎所有",
    "以下几",
    "以下几点",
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
    # v0.4.1 audited multi-character Chinese-only JIS-kanji compounds (zero JA/BPE collision):
    # Note: bare '挂' (埴輪 挂甲の武人), '新的' (革新的 -> [革, 新的]), '其他' (statutory JA),
    # '渠道' (暗渠道), '其中'/'其中最' (其中の一つ/其中最有力), '更新的'/'清新的'/'最新的' (最新の/最新的中実績),
    # '新的一'/'新的一年' (革新的一年), '及其他'/'其他人'/'尤其'/'及其' are intentionally NOT banned.
    "挂号",
    "壁挂",
    "挂牌",
    "挂在",
    "挂着",
    "挂机",
    "挂了",
    "挂靠",
    "挂件",
    "壁挂炉",
    "外挂",
    "多渠道",
    "其中的",
    "其中包括",
    "在其中",
    "参与其中",
    "在新的",
    "有了新的",
    "在新的一年里",
    "有新的",
    "或以其他方式",
    "其他的",
    "以及其他",
    "或者其他",
    "尤其是",
    "尤其是在",
    "尤其在",
    # v0.5.0 clean-room audited multi-character Chinese-only JIS-kanji compounds (zero JA/BPE collision;
    # excludes bare '列表' [BPE-collides in 行列表現/配列表/時系列表], '能否' [JA dict のうひ], '写入', '几何',
    # '之内'/'之上'/'之下'/'之外'/'之中' for JA names/places, and bare '如何'/'是否'/'功能'):
    "做法",
    "的做法",
    "返回列表",
    "列表中",
    "文件名",
    "那里",
    "包里",
    "跌破",
    "机会",
    "的机会",
    "有机会",
    "投资机会",
    "还有机会",
    "想象",
    "想象力",
    "想象的",
    "想象中的",
    "想象中",
    "的功能",
    "功能的",
    "等功能",
    "功能和",
    "是否有",
    "你是否",
    "是否存在",
    "是否能",
    "是否符合",
    "是否可以",
    "是否会",
    "是否需要",
    # v0.6.0 audited multi-character Chinese-only JIS-kanji compounds (zero JA/BPE collision;
    # excludes '版本' [JA はんぽん woodblock-printed book], '退休' [archaic JA], '不能'/'不要'/'所以'/'算法'/'渠道'):
    "熟悉",
    "熟悉的",
    "随机",
    "机器",
    "与其",
    "鼻子",
    "做了",
    "想想",
    "拆除",
    "代号",
    "清洗",
    "托付",
    "水杯",
    "手册",
    "商城",
    "背影",
    "人群",
    "没有",
    # v0.6.1 BPE-audited multi-character Chinese-only JIS-kanji compounds (zero JA/BPE collision;
    # excludes bare '列表' [BPE-collides in 行列表現/配列表/対照列表/陳列表], '点是' [原点是正],
    # '恤' [撫恤], and '版本' [JA はんぽん] — those 4 are routed to conditional `zh_soft` instead):
    "嵌入式",
    "知其",
    "之中的",
    "醉了",
    "醉酒",
    "麻醉",
    "陶醉",
    "的一些",
    "的一部分",
    "的一年里",
    "的一款",
    "情况",
    "的情况",
    "情况下",
    "相当于",
    "理由是",
    "很久",
    "等待",
    "正常的",
    "走了",
    "那些",
    "永不",
    "成了",
    "主角",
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


# 2010 revised Joyo Kanji (added via JIS X 0213, absent from CP932) plus common
# Japanese place/person/culinary/traditional kanji that NEVER collide with Simplified Chinese.
JA_SAFE_NON_CP932_KANJI: Set[str] = {
    # 2010 Joyo Kanji official forms outside CP932
    "剝", "頰", "塡", "𠮟",
    # Common Japanese place/person/literary/food kanji outside CP932 (non-simplified)
    "麴", "鷗", "驒", "彅", "𠮷", "醬", "麵", "禱", "瀆", "繫",
    "瘦", "噓", "俱", "吞", "蟬", "搔", "潑", "醱", "萊", "嚙", "蠟", "俠", "軀", "喩",
}


def is_jis_char(ch: str, *, include_jis2004: bool = False) -> bool:
    """Return True if `ch` is in JIS X 0208 (cp932) or `JA_SAFE_NON_CP932_KANJI`.
    Optionally includes JIS X 0213 Level 3-4 (euc_jis_2004), though note that Level 3-4
    contains many Simplified Chinese forms (e.g., 构, 确, 极, 离, 种, 运, 达, 适, 众).
    """
    if ch in JA_SAFE_NON_CP932_KANJI:
        return True
    encs = ("cp932", "euc_jis_2004", "iso2022_jp_2004") if include_jis2004 else ("cp932",)
    for enc in encs:
        try:
            ch.encode(enc)
            return True
        except UnicodeEncodeError:
            continue
    return False


def is_jis_level1_kanji(ch: str) -> bool:
    """Return True iff `ch` is one of the 2,965 JIS X 0208 Level 1 kanji (ku 16..46, ten 1..94; ku 47, ten 1..51)."""
    if len(ch) != 1:
        return False
    try:
        raw = ch.encode("euc_jp")
    except UnicodeEncodeError:
        return False
    if len(raw) != 2:
        return False
    ku = raw[0] - 0xA0
    ten = raw[1] - 0xA0
    return (16 <= ku <= 46 and 1 <= ten <= 94) or (ku == 47 and 1 <= ten <= 51)


def classify_char(ch: str, *, include_jis2004: bool = False) -> str:
    cp = ord(ch)
    if 0x0400 <= cp <= 0x052F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return "cyrillic"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return "hangul"
    # Vietnamese toned vowels (U+1EA0..U+1EF9) + exclusively Vietnamese horn vowels (Ơ/ơ/Ư/ư).
    # Intentionally excludes U+1E00..U+1E9F (German ẞ, Welsh Ẁ, IAST Sanskrit ḍ/ṭ/ṇ/ṃ/ṣ),
    # Đ/đ (Croatian/Sami), and Ă/ă (Romanian). Controllable via --keep-vietnamese.
    if (0x1EA0 <= cp <= 0x1EF9) or cp in (0x01A0, 0x01A1, 0x01AF, 0x01B0):
        return "vietnamese"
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


PRESET_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "ja-scripts-only": ("non_jis_han", "cyrillic", "hangul", "vietnamese"),
    "ja-zh-only": ("non_jis_han", "jis2_simplified_variants", "zh_exact_phrases"),
    "ja-strict": ("non_jis_han", "jis2_simplified_variants", "zh_exact_phrases", "cyrillic", "hangul", "vietnamese"),
    "ja-strict-plus-extra": (
        "non_jis_han",
        "jis2_simplified_variants",
        "zh_exact_phrases",
        "cyrillic",
        "hangul",
        "vietnamese",
        "arabic",
        "thai",
        "devanagari",
    ),
    "ja-novel": ("non_jis_han", "jis2_simplified_variants", "zh_exact_phrases", "cyrillic", "hangul", "vietnamese"),
    "ja-tech": ("non_jis_han", "jis2_simplified_variants", "zh_exact_phrases", "cyrillic", "hangul", "vietnamese"),
}


def resolve_ban_categories(
    preset: str,
    *,
    keep_cyrillic: bool = False,
    keep_hangul: bool = False,
    keep_vietnamese: bool = False,
) -> Set[str]:
    """Single authoritative hard-ban category resolver shared across all CLIs."""
    if preset not in PRESET_CATEGORIES:
        raise ValueError(f"Unknown preset {preset!r} (expected one of {sorted(PRESET_CATEGORIES)})")
    cats = set(PRESET_CATEGORIES[preset])
    if keep_cyrillic:
        cats.discard("cyrillic")
    if keep_hangul:
        cats.discard("hangul")
    if keep_vietnamese:
        cats.discard("vietnamese")
    return cats


_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1, 1: 1, 7: 1,
    2: 2, 3: 2,
    4: 4, 5: 4, 6: 4,
    10: 8, 11: 8, 12: 8,
}


_GGUF_SPECIAL_ID_KEYS: Set[str] = {
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unk_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.pad_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.sep_token_id",
    "tokenizer.ggml.separator_token_id",
    "tokenizer.ggml.cls_token_id",
    "tokenizer.ggml.mask_token_id",
}
# GGUF llama_token_type values for non-normal special/control tokens:
# 2 = UNKNOWN, 3 = CONTROL, 5 = UNUSED (1 = NORMAL, 4 = USER_DEFINED, 6 = BYTE)
_GGUF_SPECIAL_TOKEN_TYPES: Set[int] = {2, 3, 5}


def _read_gguf_tokens_and_specials(gguf_path: Path) -> Tuple[List[Tuple[int, str, object]], Set[int]]:
    """Read tokenizer.ggml.tokens and explicit special/control token IDs from a GGUF v2/v3 file.
    Returns (entries, explicit_special_ids).
    """
    def read_exact(f, n: int) -> bytes:
        buf = f.read(n)
        if len(buf) != n:
            raise EOFError(f"Unexpected EOF reading {gguf_path}: expected {n} bytes, got {len(buf)}")
        return buf

    with open(gguf_path, "rb") as f:
        if read_exact(f, 4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {gguf_path}")

        def rstr() -> str:
            n = struct.unpack("<Q", read_exact(f, 8))[0]
            return read_exact(f, n).decode("utf-8", errors="replace")

        def skip_val(vt: int) -> None:
            if vt in _GGUF_SCALAR_SIZES:
                f.seek(_GGUF_SCALAR_SIZES[vt], os.SEEK_CUR)
            elif vt == 8:
                n = struct.unpack("<Q", read_exact(f, 8))[0]
                f.seek(n, os.SEEK_CUR)
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et in _GGUF_SCALAR_SIZES:
                    f.seek(cnt * _GGUF_SCALAR_SIZES[et], os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF value type: {vt}")

        tokens: List[str] | None = None
        token_types: List[int] | None = None
        special_ids: Set[int] = set()
        tok_model = "gpt2"
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", read_exact(f, 4))[0]
            if k == "tokenizer.ggml.model" and vt == 8:
                tok_model = rstr()
            elif k == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et != 8:
                    raise ValueError(f"Expected string array for tokens, got type {et}")
                tokens = [rstr() for _ in range(cnt)]
            elif k == "tokenizer.ggml.token_type" and vt == 9:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et == 5:  # INT32
                    token_types = list(struct.unpack(f"<{cnt}i", read_exact(f, cnt * 4)))
                elif et == 4:  # UINT32
                    token_types = list(struct.unpack(f"<{cnt}I", read_exact(f, cnt * 4)))
                else:
                    raise ValueError(f"Expected INT32/UINT32 array for token_type, got type {et}")
            elif k in _GGUF_SPECIAL_ID_KEYS and vt in (4, 5):
                val = struct.unpack("<I" if vt == 4 else "<i", read_exact(f, 4))[0]
                if val >= 0:
                    special_ids.add(int(val))
            else:
                skip_val(vt)
        if tokens is None:
            raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")
        if token_types is not None:
            if len(token_types) != len(tokens):
                raise ValueError(
                    f"tokenizer.ggml.token_type length ({len(token_types)}) != tokens length ({len(tokens)}) in {gguf_path}"
                )
            for idx, tt in enumerate(token_types):
                if tt in _GGUF_SPECIAL_TOKEN_TYPES:
                    special_ids.add(idx)
        special_ids = {tid for tid in special_ids if 0 <= tid < len(tokens)}
        decode_mode: object = True if tok_model == "gpt2" else ("metaspace" if tok_model == "llama" else False)
        return [(i, s, decode_mode) for i, s in enumerate(tokens)], special_ids


def _read_gguf_tokens(gguf_path: Path) -> List[Tuple[int, str, object]]:
    """Read tokenizer.ggml.tokens directly from a GGUF v2/v3 file (zero dependencies)."""
    entries, _specials = _read_gguf_tokens_and_specials(gguf_path)
    return entries


def _detect_tokenizer_json_mode(data: dict) -> str:
    """Detect whether a Hugging Face tokenizer.json uses GPT-2 ByteLevel BPE, Metaspace, or literal tokens."""
    dec = data.get("decoder")
    if isinstance(dec, dict):
        dtype = str(dec.get("type", ""))
        if dtype == "ByteLevel":
            return "gpt2"
        if dtype == "Metaspace":
            return "metaspace"
        if dtype in ("WordPiece", "CTC"):
            return "literal"
        if dtype == "Sequence" and isinstance(dec.get("decoders"), list):
            types = [str(d.get("type", "")) for d in dec["decoders"] if isinstance(d, dict)]
            if "ByteLevel" in types:
                return "gpt2"
            if "Metaspace" in types:
                return "metaspace"
    pre = data.get("pre_tokenizer")
    if isinstance(pre, dict):
        ptype = str(pre.get("type", ""))
        if ptype == "ByteLevel":
            return "gpt2"
        if ptype == "Metaspace":
            return "metaspace"
        if ptype == "Sequence" and isinstance(pre.get("pretokenizers"), list):
            types = [str(p.get("type", "")) for p in pre["pretokenizers"] if isinstance(p, dict)]
            if "ByteLevel" in types:
                return "gpt2"
            if "Metaspace" in types:
                return "metaspace"
    return "gpt2"


def resolve_vocab_source_path(source: Path) -> Path:
    """Resolve a tokenizer directory to the concrete vocab file that will be opened."""
    if source.is_dir():
        if (source / "tokenizer.json").exists():
            return source / "tokenizer.json"
        if (source / "vocab.json").exists():
            return source / "vocab.json"
        raise FileNotFoundError(f"No tokenizer.json or vocab.json found in {source}")
    return source


def load_vocab_with_specials(source: Path) -> Tuple[List[Tuple[int, str, object]], int, Set[int]]:
    """Load vocabulary from a tokenizer directory, vocab.json, tokenizer.json, or GGUF file.
    Returns (entries, special_start_hint, explicit_special_ids).

    Each entry is (token_id, token_str, decode_mode) where decode_mode is:
      - True / "gpt2"      : GPT-2 ByteLevel byte-unicode encoded string
      - "metaspace"        : SentencePiece/Metaspace string (U+2581 -> ASCII space)
      - False / "literal"  : Raw UTF-8 literal string (no U+2581 replacement)
    """
    source = resolve_vocab_source_path(source)

    if source.suffix.lower() == ".gguf":
        entries, gguf_specials = _read_gguf_tokens_and_specials(source)
        if not entries:
            raise ValueError(f"Empty vocabulary in {source}")
        default_start = 248044 if len(entries) == 248320 else len(entries)
        return entries, default_start, gguf_specials

    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and "model" in data and isinstance(data["model"], dict) and "vocab" in data["model"]:
        vocab = data["model"]["vocab"]
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError(f"Empty or invalid model.vocab in {source}")
        base_mode: object = _detect_tokenizer_json_mode(data)
        if base_mode == "gpt2":
            base_mode = True
        u2b = unicode_to_bytes_map()
        by_id: Dict[int, Tuple[int, str, object]] = {}
        for tok_str, raw_tid in vocab.items():
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int) or raw_tid < 0:
                raise ValueError(f"Invalid token ID in {source}: {raw_tid!r}")
            if raw_tid in by_id:
                raise ValueError(f"Duplicate token ID {raw_tid} in {source}")
            by_id[raw_tid] = (raw_tid, tok_str, base_mode)
        special_added: Set[int] = set()
        seen_added: Dict[int, Tuple[str, bool]] = {}
        for t in data.get("added_tokens", []):
            if not isinstance(t, dict) or "id" not in t:
                continue
            raw_tid = t["id"]
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int) or raw_tid < 0:
                raise ValueError(f"Invalid added_token ID in {source}: {raw_tid!r}")
            content = str(t.get("content", ""))
            is_spec = bool(t.get("special", False))
            if raw_tid in seen_added and seen_added[raw_tid] != (content, is_spec):
                raise ValueError(
                    f"Conflicting duplicate added_token ID {raw_tid} in {source}: "
                    f"{seen_added[raw_tid]!r} vs {(content, is_spec)!r}"
                )
            seen_added[raw_tid] = (content, is_spec)
            if is_spec:
                special_added.add(raw_tid)
            if raw_tid in by_id:
                existing_str, existing_mode = by_id[raw_tid][1], by_id[raw_tid][2]
                decoded_existing, _ = decode_token_text(existing_str, existing_mode, u2b)
                if decoded_existing is not None:
                    if decoded_existing != content:
                        raise ValueError(
                            f"added_token ID {raw_tid} ({content!r}) conflicts with decoded model.vocab entry ({decoded_existing!r}) in {source}"
                        )
                elif existing_str != content:
                    raise ValueError(
                        f"added_token ID {raw_tid} ({content!r}) conflicts with model.vocab entry ({existing_str!r}) in {source}"
                    )
            # Hugging Face added_tokens `content` is always literal UTF-8
            by_id[raw_tid] = (raw_tid, content, False)
        max_id = max(by_id)
        # Trailing contiguous special-token boundary (while leading/middle specials are protected via `special_added`)
        non_special_ids = [tid for tid in by_id if tid not in special_added]
        max_non_special = max(non_special_ids) if non_special_ids else -1
        trailing_special = [tid for tid in special_added if tid > max_non_special]
        special_start = min(trailing_special) if trailing_special else (max_id + 1)
        entries_out = [by_id[k] for k in sorted(by_id)]
        return entries_out, special_start, special_added

    if isinstance(data, dict):
        if not data:
            raise ValueError(f"Empty vocabulary in {source}")
        by_id_plain: Dict[int, Tuple[int, str, object]] = {}
        for tok_str, raw_tid in data.items():
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int) or raw_tid < 0:
                raise ValueError(f"Invalid token ID in {source}: {raw_tid!r}")
            if raw_tid in by_id_plain:
                raise ValueError(f"Duplicate token ID {raw_tid} in {source}")
            by_id_plain[raw_tid] = (raw_tid, tok_str, True)
        entries_plain = [by_id_plain[k] for k in sorted(by_id_plain)]
        special_start = 248044 if len(entries_plain) == 248320 else (max(by_id_plain) + 1)
        return entries_plain, special_start, set()

    raise ValueError(f"Unsupported vocabulary file format: {source}")


def load_vocab_entries(source: Path) -> Tuple[List[Tuple[int, str, object]], int]:
    """Load vocabulary from a tokenizer directory, vocab.json, tokenizer.json, or GGUF file.
    Returns (entries, special_start_hint). For explicit leading/middle special IDs, use `load_vocab_with_specials`.
    """
    entries, special_start, _special_ids = load_vocab_with_specials(source)
    return entries, special_start


def decode_token_raw_bytes(tok_str: str, decode_mode: object, u2b: Dict[str, int]) -> bytes | None:
    """Return raw UTF-8/byte sequence for a vocabulary token, or None for unmappable literals."""
    if decode_mode is True or decode_mode == "gpt2":
        try:
            return bytes(u2b[c] for c in tok_str)
        except KeyError:
            return None
    try:
        if decode_mode == "metaspace":
            return tok_str.replace("\u2581", " ").encode("utf-8")
        return tok_str.encode("utf-8")
    except UnicodeEncodeError:
        return None


def decode_token_text(tok_str: str, decode_mode: object, u2b: Dict[str, int]) -> Tuple[str | None, int]:
    """Decode a vocabulary token string into UTF-8 text.
    Returns (decoded_text_or_None_if_incomplete_utf8, byte_len).
    """
    raw = decode_token_raw_bytes(tok_str, decode_mode, u2b)
    if raw is None:
        return None, 0
    try:
        return raw.decode("utf-8"), len(raw)
    except UnicodeDecodeError:
        return None, len(raw)


def classify_incomplete_utf8_2byte_prefixes(
    entries: Iterable[Tuple[int, str, object]],
    *,
    special_start: int,
    special_ids: Set[int] | None = None,
    categories: Set[str],
    allow_tokens: Set[str] | None = None,
    include_jis2004: bool = False,
) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Audit 2-byte incomplete UTF-8 lead+continuation prefix tokens [b0, b1]
    (0xE0 <= b0 <= 0xEF, 0x80 <= b1 <= 0xBF) in GPT-2 byte-BPE vocabularies by exhaustively
    checking all 64 reachable 3-byte UTF-8 completions (b2 in 0x80..0xBF):

      - hard_ban_prefixes:
          (a) 100% of valid reachable codepoints belong to `categories` and none are in `allow_tokens`
              (e.g. 0xE7 0xBB -> U+7EC0..U+7EFF Simplified Chinese radical 纟 block, 64/64 non-JIS), OR
          (b) >=75% of valid reachable codepoints belong to `categories` AND every single remaining
              non-banned/allowed reachable char already exists in the vocabulary as a non-banned
              complete 1-char token (e.g. 0xE7 0xBC -> 61/64 non-JIS; all 3 allowed chars 缶/缸/缺 standalone).
      - high_ban_soft_prefixes (for optional novel conditional damping):
          Remaining 2-byte prefixes where >=54/64 valid completions belong to `categories`
          (e.g. 0xE8 0xB0 -> 61/64 non-JIS, blocks byte-fallback 谏 while preserving rare JIS fallback).

    Note: Only applies to GPT-2 byte-level BPE tokens where incomplete 2-byte UTF-8 sequences exist;
    metaspace/SentencePiece tokenizers do not emit raw incomplete UTF-8 2-byte strings.
    Returns (hard_ban_prefixes: {tid: hex_str}, high_ban_soft_prefixes: {tid: hex_str}).
    """
    u2b = unicode_to_bytes_map()
    explicit_special = special_ids or set()
    allow_set = allow_tokens or set()
    entries_list = list(entries)

    complete_single_chars: Set[str] = set()
    for tid, tok_str, decode_mode in entries_list:
        if tid >= special_start or tid in explicit_special:
            continue
        txt, _ = decode_token_text(tok_str, decode_mode, u2b)
        if txt is not None and len(txt) == 1:
            if txt in allow_set or classify_char(txt, include_jis2004=include_jis2004) not in categories:
                complete_single_chars.add(txt)

    hard_prefixes: Dict[int, str] = {}
    soft_prefixes: Dict[int, str] = {}
    for tid, tok_str, decode_mode in entries_list:
        if tid >= special_start or tid in explicit_special:
            continue
        txt, blen = decode_token_text(tok_str, decode_mode, u2b)
        if txt is not None or blen not in (2, 3):
            continue
        raw = decode_token_raw_bytes(tok_str, decode_mode, u2b)
        if raw is None or len(raw) != blen:
            continue
        # Handle bare 2-byte incomplete UTF-8 prefix [b0, b1] AND space-prefixed [0x20, b0, b1]
        if blen == 2:
            b0, b1 = raw[0], raw[1]
            prefix_tag = "utf8_2b"
        elif blen == 3 and raw[0] == 0x20:
            b0, b1 = raw[1], raw[2]
            prefix_tag = "utf8_sp2b"
        else:
            continue
        if not (0xE0 <= b0 <= 0xEF and 0x80 <= b1 <= 0xBF):
            continue
        valid_total = 0
        banned_n = 0
        allowed_missing = 0
        for b2 in range(0x80, 0xC0):
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
            if cp < 0x0800 or (0xD800 <= cp <= 0xDFFF):
                continue
            valid_total += 1
            ch = chr(cp)
            is_banned = (ch not in allow_set) and (classify_char(ch, include_jis2004=include_jis2004) in categories)
            if is_banned:
                banned_n += 1
            elif ch not in complete_single_chars:
                allowed_missing += 1
        if valid_total == 0:
            continue
        hex_label = f"{prefix_tag}:{raw.hex()}"
        if banned_n == valid_total:
            hard_prefixes[tid] = hex_label
        elif banned_n * 4 >= valid_total * 3 and allowed_missing == 0 and valid_total > banned_n:
            hard_prefixes[tid] = hex_label
        elif banned_n >= 54 and valid_total == 64:
            soft_prefixes[tid] = hex_label

    return hard_prefixes, soft_prefixes


def collect_jis1_safe_cjk_2byte_prefixes(
    entries: Iterable[Tuple[int, str, object]],
    *,
    special_start: int,
    special_ids: Set[int] | None = None,
    categories: Set[str],
    hard_ban_set: Set[int] | None = None,
    allow_tokens: Set[str] | None = None,
    include_jis2004: bool = False,
) -> Dict[int, str]:
    """Return unbanned 2-byte incomplete UTF-8 CJK prefixes (`0xE4..0xE9`, bare or space-prefixed)
    that can synthesize at least one banned Hanzi byte-fallback character (e.g. `0xE6 0x81` -> `恻/恶/恼/恳`)
    while having ZERO missing JIS X 0208 Level 1 kanji (all reachable JIS Level 1 kanji already exist as
    standalone unbanned 1-char tokens in the vocabulary).

    Fail-closed by construction: any prefix covering a JIS Level 1 kanji (or explicitly allowed char)
    without a standalone 1-char token in `entries` is strictly excluded.
    """
    if "non_jis_han" not in categories and "jis2_simplified_variants" not in categories:
        return {}

    u2b = unicode_to_bytes_map()
    explicit_special = special_ids or set()
    hard_banned = hard_ban_set or set()
    allow_set = allow_tokens or set()
    entries_list = list(entries)

    complete_single_chars: Set[str] = set()
    for tid, tok_str, decode_mode in entries_list:
        if tid >= special_start or tid in explicit_special or tid in hard_banned:
            continue
        txt, _ = decode_token_text(tok_str, decode_mode, u2b)
        if txt is not None and len(txt) == 1:
            if txt in allow_set or classify_char(txt, include_jis2004=include_jis2004) not in categories:
                complete_single_chars.add(txt)

    jis1_safe: Dict[int, str] = {}
    for tid, tok_str, decode_mode in entries_list:
        if tid >= special_start or tid in explicit_special or tid in hard_banned:
            continue
        txt, blen = decode_token_text(tok_str, decode_mode, u2b)
        if txt is not None or blen not in (2, 3):
            continue
        raw = decode_token_raw_bytes(tok_str, decode_mode, u2b)
        if raw is None or len(raw) != blen:
            continue
        if blen == 2:
            b0, b1 = raw[0], raw[1]
            prefix_tag = "utf8_2b"
        elif blen == 3 and raw[0] == 0x20:
            b0, b1 = raw[1], raw[2]
            prefix_tag = "utf8_sp2b"
        else:
            continue
        if not (0xE4 <= b0 <= 0xE9 and 0x80 <= b1 <= 0xBF):
            continue

        has_banned = False
        missing_protected = False
        for b2 in range(0x80, 0xC0):
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
            ch = chr(cp)
            is_banned = (ch not in allow_set) and (classify_char(ch, include_jis2004=include_jis2004) in categories)
            if is_banned:
                has_banned = True
            elif (is_jis_level1_kanji(ch) or ch in allow_set) and ch not in complete_single_chars:
                missing_protected = True
                break
        if has_banned and not missing_protected:
            jis1_safe[tid] = f"{prefix_tag}:{raw.hex()}"

    return jis1_safe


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
    entries: Iterable[Tuple[int, str, object]],
    *,
    special_start: int,
    special_ids: Set[int] | None = None,
    categories: Set[str],
    zh_exact_phrases: Set[str],
    allow_tokens: Set[str] | None = None,
    include_jis2004: bool = False,
    soft_en_prose: bool = False,
    protect_tech_code: bool = False,
    ban_incomplete_utf8_prefixes: bool = True,
) -> Dict[str, object]:
    """Classify vocabulary entries and build a strictly audited ban plan."""
    u2b = unicode_to_bytes_map()
    allow_tokens = allow_tokens or set()
    explicit_special = special_ids or set()
    entries_list = list(entries)

    by_category: Dict[str, List[Tuple[int, str]]] = {
        "non_jis_han": [],
        "jis2_simplified_variants": [],
        "cyrillic": [],
        "hangul": [],
        "vietnamese": [],
        "arabic": [],
        "thai": [],
        "devanagari": [],
        "zh_exact_phrases": [],
        "incomplete_utf8_banned_prefix": [],
        "en_prose_soft": [],
    }
    unknown_cats = set(categories) - set(by_category.keys())
    if unknown_cats:
        raise ValueError(f"Unknown ban categories: {sorted(unknown_cats)}")

    hard_utf8_prefixes: Dict[int, str] = {}
    if ban_incomplete_utf8_prefixes:
        hard_utf8_prefixes, _ = classify_incomplete_utf8_2byte_prefixes(
            entries_list,
            special_start=special_start,
            special_ids=explicit_special,
            categories=categories,
            allow_tokens=allow_tokens,
            include_jis2004=include_jis2004,
        )

    protected_special = 0
    protected_incomplete_utf8 = 0
    protected_single_byte = 0
    protected_tech_code = 0
    total_vocab = 0
    banned_ids: Set[int] = set()
    soft_en_ids: Set[int] = set()

    for tid, tok_str, decode_mode in entries_list:
        total_vocab += 1
        if tid >= special_start or tid in explicit_special:
            protected_special += 1
            continue
        text, byte_len = decode_token_text(tok_str, decode_mode, u2b)
        if text is None:
            if tid in hard_utf8_prefixes:
                banned_ids.add(tid)
                by_category["incomplete_utf8_banned_prefix"].append((tid, hard_utf8_prefixes[tid]))
            else:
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
            text in zh_exact_phrases or text.strip(" \t\r\n") in zh_exact_phrases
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


def _atomic_write_text(dst: Path, content: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_outputs(
    plan: Dict[str, object],
    out_dir: Path,
    bias_value: float = -100.0,
    soft_en_bias: float = -5.0,
) -> Dict[str, str]:
    if not math.isfinite(bias_value) or bias_value > 0:
        raise ValueError(f"bias_value must be finite and <= 0 (got {bias_value!r})")
    if not math.isfinite(soft_en_bias) or soft_en_bias > 0:
        raise ValueError(f"soft_en_bias must be finite and <= 0 (got {soft_en_bias!r})")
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
        bias_pairs.append([tid, False if is_hard else val])
    ban_txt = "\n".join(f"id:{i}" for i in banned_ids) + ("\n" if banned_ids else "")

    p_dict = out_dir / "logit_bias.json"
    p_pairs = out_dir / "logit_bias_pairs.json"
    p_txt = out_dir / "ban_ids.txt"
    p_report = out_dir / "audit_report.json"

    _atomic_write_text(p_dict, json.dumps(bias_dict, separators=(",", ":"), allow_nan=False))
    _atomic_write_text(p_pairs, json.dumps(bias_pairs, separators=(",", ":"), allow_nan=False))
    _atomic_write_text(p_txt, ban_txt)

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
    _atomic_write_text(p_report, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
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
        help="ja-scripts-only: non-JIS Han + Cyrillic + Hangul + Vietnamese vowels; "
             "ja-zh-only: non-JIS Han + JIS-2 simplified + Chinese-only exact tokens (keeps Cyrillic, Hangul, Vietnamese); "
             "ja-strict: ja-zh-only + Cyrillic + Hangul + Vietnamese vowels; "
             "ja-strict-plus-extra: + Arabic/Thai/Devanagari; "
             "ja-novel: ja-strict + -5.0 soft bias on multi-letter English prose tokens for Japanese creative writing; "
             "ja-tech: ja-strict + soft bias (-2.5 default) on non-code English prose tokens for coding/OpenCode",
    )
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not ban Cyrillic tokens (Russian/Ukrainian/etc.)")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not ban Hangul tokens (Korean)")
    ap.add_argument("--keep-vietnamese", action="store_true", help="Do not ban Vietnamese toned/horn vowel tokens")
    ap.add_argument(
        "--keep-incomplete-utf8-prefixes",
        action="store_true",
        help="Do not statically ban 2-byte incomplete UTF-8 prefixes whose completions are 100%% banned (or already covered by complete single-char tokens)",
    )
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
    if not math.isfinite(args.bias) or args.bias > 0 or not math.isfinite(resolved_soft_bias) or resolved_soft_bias > 0:
        raise ValueError(f"Logit bias penalties must be finite and <= 0 (got bias={args.bias}, en_soft_bias={resolved_soft_bias})")

    resolved_source = resolve_vocab_source_path(args.source)
    input_paths = [resolved_source] + ([args.extra_zh_phrases] if args.extra_zh_phrases is not None else [])
    output_paths = [
        args.out_dir / "logit_bias.json",
        args.out_dir / "logit_bias_pairs.json",
        args.out_dir / "ban_ids.txt",
        args.out_dir / "audit_report.json",
    ]
    for in_p in input_paths:
        for out_p in output_paths:
            if in_p.resolve() == out_p.resolve() or (in_p.exists() and out_p.exists() and os.path.samefile(in_p, out_p)):
                raise ValueError(f"Output path collides with input path: {out_p} == {in_p}")

    entries, hint, explicit_special = load_vocab_with_specials(resolved_source)
    special_start = args.special_start if args.special_start is not None else hint

    cats = resolve_ban_categories(
        args.preset,
        keep_cyrillic=args.keep_cyrillic,
        keep_hangul=args.keep_hangul,
        keep_vietnamese=args.keep_vietnamese,
    )
    zh_phrases: Set[str] = set()
    soft_en_prose = args.preset in ("ja-novel", "ja-tech")
    protect_tech_code = args.preset == "ja-tech"
    if "zh_exact_phrases" in cats:
        zh_phrases.update(STRICT_SAFE_ZH_EXACT_TOKENS)
    if args.extra_zh_phrases is not None:
        cats.add("zh_exact_phrases")
        for line in args.extra_zh_phrases.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                zh_phrases.add(s)

    plan = build_ban_plan(
        entries,
        special_start=special_start,
        special_ids=explicit_special,
        categories=cats,
        zh_exact_phrases=zh_phrases,
        include_jis2004=args.protect_jis2004,
        soft_en_prose=soft_en_prose,
        protect_tech_code=protect_tech_code,
        ban_incomplete_utf8_prefixes=not args.keep_incomplete_utf8_prefixes,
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
