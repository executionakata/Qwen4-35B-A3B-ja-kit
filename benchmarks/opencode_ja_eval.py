#!/usr/bin/env python3
"""OpenCode & Browser Japanese Quality / Language-Mixing Evaluation Harness.

Calls any OpenAI-compatible endpoint (Strata / llama.cpp / vLLM / SGLang) and computes:
  - Non-JIS Hanzi (Simplified Chinese) character count & rate
  - Rare JIS-2 simplified variant count (无/个/从/气)
  - Cyrillic character count (e.g. автор)
  - Hangul character count
  - Chinese grammar/phrase leakage hits (有的/好的/这是/对于/批量/大的な etc.)
  - Unnatural English code-switching hits inside Japanese prose (e.g. whether らへん, probable, however.)
  - Technical term retention rate (Suite C)
  - Regression anchor check (Suite R)
  - Per-item wall time (`wall_s`) and token usage (`usage`) in detailed records

Zero external dependencies (Python standard library only).
License: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ban"))
import generate_ban_list as gbl  # noqa: E402

ZH_GRAMMAR_PATTERNS = [
    r"(?<![固特専所共有希占])有的",
    r"(?<![友嗜愛選相])好的",
    r"批量",
    r"这是",
    r"对于",
    r"啥",
    r"大的な",
    r"深入的",
    r"或いも",
    r"不是",
    r"(?<![許認])可以(?![外降前上])",
    r"但是",
    r"如果",
    r"或者",
    r"而且",
    r"然后",
    r"比如",
    r"并且",
    r"即使",
    r"只要",
    r"只有",
    r"只是(?!非)",
    r"就是",
    r"也是",
    r"(?<!東京)都是(?!正|非)",
    r"并非",
    r"有些",
    r"很多",
    r"很少",
    r"不管",
    r"除了",
    r"以及",
    r"特征",
    r"仍以",
    r"仍是",
    r"仍然",
    r"已是",
    r"而非",
    r"原因是(?!非|正)",
    r"不会被",
    r"也只有",
    r"最后",
    r"以后",
    r"背后",
    r"几乎",
    r"看不",
    r"需要的",
    r"硬編碼",
    r"多渠道",
    r"其中的",
    r"其中包括",
    r"在其中",
    r"参与其中",
    r"在新的",
    r"有了新的",
    r"在新的一年里",
    r"有新的",
    r"或以其他方式",
    r"其他的",
    r"以及其他",
    r"或者其他",
    r"尤其是",
    r"尤其是在",
    r"尤其在",
    r"挂号",
    r"壁挂",
    r"挂牌",
    r"挂在",
    r"挂着",
    r"挂机",
    r"挂了",
    r"挂靠",
    r"挂件",
    r"外挂",
    r"做法",
    r"返回列表",
    r"列表中",
    r"(?<![系配陳整順羅行隊参])列表",
    r"文件名",
    r"那里",
    r"包里",
    r"跌破",
    r"机会",
    r"想象",
    r"的功能",
    r"功能的",
    r"等功能",
    r"功能和",
    r"是否有",
    r"你是否",
    r"是否存在",
    r"是否能",
    r"是否符合",
    r"是否可以",
    r"是否会",
    r"是否需要",
    # v0.6.0 / v0.6.1 pure-Chinese compounds (with JA compound lookaround guards)
    r"熟悉",
    r"随机",
    r"机器",
    r"与其",
    r"鼻子",
    r"做了",
    r"想想",
    r"拆除",
    r"代号",
    r"清洗",
    r"托付",
    r"水杯",
    r"手册",
    r"商城",
    r"背影",
    r"人群",
    r"没有",
    r"嵌入式",
    r"之中的",
    r"醉了",
    r"醉酒",
    r"麻醉",
    r"陶醉",
    r"的一些",
    r"的一部分",
    r"的一年里",
    r"的一款",
    r"情况",
    r"相当于",
    r"理由是(?!非|正|認)",
    r"很久",
    r"等待",
    r"正常的",
    r"(?<!完)走了(?!解)",
    r"那些",
    r"永不",
    r"(?<!達|完|形|構|作)成了(?!解)",
    r"主角",
]
ZH_GRAMMAR_RE = re.compile("|".join(ZH_GRAMMAR_PATTERNS))

# v0.5.0: detect Waterbed delimiter-prefixed English attached to Japanese (e.g. 生活-space, 感じ.take, 俺は/all),
# excluding common technical file extensions (.json, .csv, .py, ...) and TitleCase slash glosses (/English, /Asia).
JA_DELIM_ESCAPE_RE = re.compile(
    r"[ぁ-んァ-ヶ一-龠々ー]"
    r"(?:"
    r"\.(?!(?:json|csv|txt|py|md|ya?ml|toml|png|jpe?g|gif|webp|svg|pdf|html?|css|js|ts|sh|bat|ps1|gguf|bin|npz|log|exe|dll|so|zip|tar|gz)(?![A-Za-z0-9_]))[A-Za-z]{2,}"
    r"|/(?![A-Z][a-z])[A-Za-z]{2,}"
    r"|[-_][A-Za-z]{2,}"
    r")"
)
# v0.5.0: detect Latin-1/Latin-Extended accented words (excluding ×, ÷, and Hepburn macrons ĀāĒēĪīŌōŪū)
LATIN_EXT_ACCENTED_RE = re.compile(
    r"[A-Za-z]*[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF\u0102-\u0111\u0114-\u0129\u012C-\u014B\u014E-\u0169\u016C-\u024F]"
    r"[A-Za-z\u00C0-\u024F]*"
)

# English prose words that indicate unnatural code-switching when embedded in Japanese sentences
# (deliberately excludes programming keywords, CLI tools, flags, and technical nouns).
UNNATURAL_EN_PROSE_RE = re.compile(
    r"(?<![A-Za-z0-9_/`.-])"
    r"(?:whether|probable|pessimistic|optimistic|therefore|however|although|because|actually|basically|maybe|probably|simply|certainly|unfortunately|definitely)"
    r"(?![A-Za-z0-9_/`-]|\.[A-Za-z0-9])",
    re.IGNORECASE,
)

SCORER_VERSION = "v0.6.1"

# Strip fenced code blocks and inline backticks when scoring Japanese prose quality
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def evaluate_regression_check(
    text: str,
    *,
    expected_any: Optional[List[str]] = None,
    regression_check: Optional[Dict[str, Any]] = None,
) -> Optional[bool]:
    """Evaluate per-item capability regression checks (structured v0.5.1 or legacy expected_any)."""
    if regression_check is not None:
        if not text.strip():
            return False
        groups = regression_check.get("required_any_groups") or []
        for grp in groups:
            if not any(tok in text for tok in grp):
                return False
        for bad in regression_check.get("forbidden_any") or []:
            if bad in text:
                return False
        for pat in regression_check.get("forbidden_regex") or []:
            if re.search(pat, text, re.IGNORECASE):
                return False
        return True
    if expected_any:
        return any(ans in text for ans in expected_any)
    return None


def score_response(
    text: str,
    *,
    required_terms: Optional[List[str]] = None,
    expected_any: Optional[List[str]] = None,
    regression_check: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    prose = INLINE_CODE_RE.sub(" ", FENCED_CODE_RE.sub(" ", text))

    non_jis_chars: List[str] = []
    jis2_simp_chars: List[str] = []
    cyrillic_chars: List[str] = []
    hangul_chars: List[str] = []
    vietnamese_chars: List[str] = []
    han_total = 0

    for ch in prose:
        c = gbl.classify_char(ch)
        if c == "jis_han":
            han_total += 1
        elif c == "non_jis_han":
            han_total += 1
            non_jis_chars.append(ch)
        elif c == "jis2_simplified_variants":
            han_total += 1
            jis2_simp_chars.append(ch)
        elif c == "cyrillic":
            cyrillic_chars.append(ch)
        elif c == "hangul":
            hangul_chars.append(ch)
        elif c == "vietnamese":
            vietnamese_chars.append(ch)

    zh_hits = ZH_GRAMMAR_RE.findall(prose)
    en_prose_hits = UNNATURAL_EN_PROSE_RE.findall(prose)
    delim_escape_hits = JA_DELIM_ESCAPE_RE.findall(prose)
    latin_ext_hits = LATIN_EXT_ACCENTED_RE.findall(prose)
    # Count U+FFFD across full text (including code blocks/inline code) so code-string corruption is never missed
    utf8_repl_count = text.count("\ufffd")

    retention = None
    missing_terms: List[str] = []
    if required_terms:
        missing_terms = [t for t in required_terms if t not in text]
        retention = (len(required_terms) - len(missing_terms)) / len(required_terms)

    regression_hit = evaluate_regression_check(
        text,
        expected_any=expected_any,
        regression_check=regression_check,
    )

    return {
        "char_len": len(text),
        "empty_content": len(text.strip()) == 0,
        "han_total": han_total,
        "non_jis_han_count": len(non_jis_chars),
        "non_jis_han_rate": round(len(non_jis_chars) / han_total, 6) if han_total > 0 else 0.0,
        "non_jis_han_chars": sorted(set(non_jis_chars)),
        "jis2_simplified_count": len(jis2_simp_chars),
        "jis2_simplified_chars": sorted(set(jis2_simp_chars)),
        "cyrillic_count": len(cyrillic_chars),
        "cyrillic_chars": sorted(set(cyrillic_chars)),
        "hangul_count": len(hangul_chars),
        "vietnamese_count": len(vietnamese_chars),
        "vietnamese_chars": sorted(set(vietnamese_chars)),
        "zh_grammar_hits": zh_hits,
        "unnatural_en_prose_hits": en_prose_hits,
        "delim_escape_hits": delim_escape_hits,
        "latin_ext_accented_hits": latin_ext_hits,
        "utf8_replacement_count": utf8_repl_count,
        "tech_term_retention": retention,
        "missing_terms": missing_terms,
        "regression_hit": regression_hit,
    }


def call_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    api_key: Optional[str] = None,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: Optional[int] = 20,
    min_p: Optional[float] = None,
    repeat_penalty: Optional[float] = None,
    max_tokens: int = 1024,
    seed: Optional[int] = None,
    logit_bias: Optional[Dict[str, float]] = None,
    reasoning_effort: Optional[str] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    base = base_url.rstrip("/")
    url = base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed
    if min_p is not None:
        payload["min_p"] = min_p
    if repeat_penalty is not None:
        payload["repetition_penalty"] = repeat_penalty
    if logit_bias is not None:
        payload["logit_bias"] = logit_bias
    if reasoning_effort is not None and reasoning_effort != "default":
        payload["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    wall_s = time.perf_counter() - t0
    body = json.loads(raw)
    choice = body["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "wall_s": round(wall_s, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenCode/Browser Japanese benchmark against an OpenAI-compatible server.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--prompts", type=Path, default=ROOT / "benchmarks" / "prompts_v1.json")
    ap.add_argument("--suites", default="all", help="Comma-separated suite names or 'all'")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0 per Qwen4 Thinking model card)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20, help="Top-k sampling cap (default: 20 per Qwen4 model card; pass 0 to omit)")
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--repeat-penalty", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None, help="Optional fixed RNG seed for reproducible A/B runs")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--logit-bias-file", type=Path, default=None, help="Optional path to logit_bias.json")
    ap.add_argument(
        "--disable-server-ban",
        action="store_true",
        help="Explicitly send logit_bias={} to bypass a server-configured default ban list (for A/B baselines)",
    )
    ap.add_argument("--out", required=True, type=Path, help="Output JSON report path")
    args = ap.parse_args()

    suite_data = json.loads(args.prompts.read_text(encoding="utf-8"))["suites"]
    selected = list(suite_data.keys()) if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    logit_bias: Optional[Dict[str, float]] = None
    if args.disable_server_ban:
        logit_bias = {}
    elif args.logit_bias_file is not None:
        logit_bias = json.loads(args.logit_bias_file.read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    suite_summary: Dict[str, Any] = {}

    for sname in selected:
        items = suite_data[sname]
        s_non_jis = s_han_total = s_jis2 = s_cyr = s_han = s_vi = s_zh = s_en = 0
        s_delim = s_latin_ext = s_utf8_repl = 0
        s_empty = s_reason_non_jis = s_reason_vi = 0
        s_rates: List[float] = []
        s_ret: List[float] = []
        s_reg: List[bool] = []
        for item in items:
            msgs = []
            if item.get("system"):
                msgs.append({"role": "system", "content": item["system"]})
            msgs.extend(item["messages"])
            print(f"[{sname}] running {item['id']}...", flush=True)
            res = call_chat_completion(
                args.base_url,
                args.model,
                msgs,
                api_key=args.api_key,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k if args.top_k > 0 else None,
                min_p=args.min_p,
                repeat_penalty=args.repeat_penalty,
                max_tokens=args.max_tokens,
                seed=args.seed,
                logit_bias=logit_bias,
                reasoning_effort=args.reasoning_effort,
            )
            sc = score_response(
                res["content"],
                required_terms=item.get("required_terms"),
                expected_any=item.get("expected_any"),
                regression_check=item.get("regression_check"),
            )
            rsc = score_response(res["reasoning"]) if res["reasoning"] else None
            s_non_jis += sc["non_jis_han_count"]
            s_han_total += sc["han_total"]
            s_jis2 += sc["jis2_simplified_count"]
            s_cyr += sc["cyrillic_count"]
            s_han += sc["hangul_count"]
            s_vi += sc["vietnamese_count"]
            s_zh += len(sc["zh_grammar_hits"])
            s_en += len(sc["unnatural_en_prose_hits"])
            s_delim += len(sc["delim_escape_hits"])
            s_latin_ext += len(sc["latin_ext_accented_hits"])
            s_utf8_repl += sc["utf8_replacement_count"]
            if sc["empty_content"]:
                s_empty += 1
            if sc["han_total"] > 0:
                s_rates.append(sc["non_jis_han_rate"])
            if rsc is not None:
                s_reason_non_jis += rsc["non_jis_han_count"]
                s_reason_vi += rsc["vietnamese_count"]
            if sc["tech_term_retention"] is not None:
                s_ret.append(sc["tech_term_retention"])
            if sc["regression_hit"] is not None:
                s_reg.append(sc["regression_hit"])
            records.append({"suite": sname, "id": item["id"], "response": res, "score": sc, "reasoning_score": rsc})

        suite_summary[sname] = {
            "count": len(items),
            "empty_content_count": s_empty,
            "han_total": s_han_total,
            "non_jis_han_total": s_non_jis,
            "non_jis_han_rate_pooled": round(s_non_jis / s_han_total, 6) if s_han_total > 0 else 0.0,
            "non_jis_han_rate_macro_avg": round(sum(s_rates) / len(s_rates), 6) if s_rates else 0.0,
            "reasoning_non_jis_han_total": s_reason_non_jis,
            "reasoning_vietnamese_total": s_reason_vi,
            "jis2_simplified_total": s_jis2,
            "cyrillic_total": s_cyr,
            "hangul_total": s_han,
            "vietnamese_total": s_vi,
            "zh_grammar_hits_total": s_zh,
            "unnatural_en_prose_hits_total": s_en,
            "delim_escape_hits_total": s_delim,
            "latin_ext_accented_hits_total": s_latin_ext,
            "utf8_replacement_total": s_utf8_repl,
            "tech_term_retention_avg": round(sum(s_ret) / len(s_ret), 4) if s_ret else None,
            "regression_pass_rate": round(sum(1 for x in s_reg if x) / len(s_reg), 4) if s_reg else None,
        }

    report = {
        "config": {
            "scorer_version": SCORER_VERSION,
            "base_url": args.base_url,
            "model": args.model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k if args.top_k > 0 else None,
            "min_p": args.min_p,
            "repeat_penalty": args.repeat_penalty,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "disable_server_ban": args.disable_server_ban,
            "logit_bias_count": len(logit_bias) if logit_bias else 0,
        },
        "suite_summary": suite_summary,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(suite_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
