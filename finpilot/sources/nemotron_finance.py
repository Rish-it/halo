"""Loader and deterministic verifier for nvidia/Nemotron-SpecializedDomains-Finance-v1 (CC-BY-4.0).

Streams numeric SEC 10-K/10-Q calculation rows only, extracts compact verbatim SEC excerpts
covering every program operand, executes each candidate FinQA-style program through
``fincalc.calculate``, checks agreement with the dataset answer within the production scorer
tolerance (``eval_agent._candidate_tolerance`` / ``eval_agent.matches``), and renders exact
v6 / B48b ``REPORT_SYSTEM`` calculate rows. Qualitative rows are never used.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from pathlib import Path

if __package__ and "." in __package__:
    from .. import build_v5 as v5
    from .. import build_v6 as b6
    from .. import eval_agent
    from ..fincalc import REPORT_TOOLS, calculate, parse_number
    from ..public_eval_calculate import _answer_text, _numeric_answer
    from ..public_eval_finance import _same_value
else:
    import build_v5 as v5
    import build_v6 as b6
    import eval_agent
    from fincalc import REPORT_TOOLS, calculate, parse_number

    from finpilot.public_eval_calculate import _answer_text, _numeric_answer
    from finpilot.public_eval_finance import _same_value

DATASET_ID = "nvidia/Nemotron-SpecializedDomains-Finance-v1"
LICENSE = "cc-by-4.0"
DATA_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/data/train.jsonl"

VALID_DEPARTMENTS = ("corporate_finance", "accounting", "banking_credit", "investments")

_UNANSWERABLE_RE = re.compile(
    r"\b(?:cannot answer|can't answer|unable to answer|not provided|does not disclose|"
    r"not disclosed|insufficient information|no data available|does not report)\b",
    re.I,
)
_NUMERIC_QUESTION_RE = re.compile(
    r"\b(?:margin|ratio|return on|roe|roa|roic|ebitda|ebit|coverage|turnover|payout|"
    r"percent(?:age)?|growth|increase|decrease|change|difference|rate|yield|leverage|"
    r"debt[- ]to[- ]equity|current ratio|quick ratio|working capital|free cash flow|"
    r"cash flow|net interest|operating profit|gross profit|effective tax rate|eps|"
    r"earnings per share|book value|dividend|capex|capital expenditure|how much|what was|"
    r"calculate|compute|total|average|compound|cagr|compare|contrast|versus|vs\.?)\b",
    re.I,
)
_QUALITATIVE_LEAD_RE = re.compile(
    r"^(?:what risks?|what factors?|how can |how does .{0,40} threaten|describe |explain the (?:risk|impact|strategy|governance|regulatory)|"
    r"what (?:impact|challenges|risks|strategies|policies|legal|regulatory)|can you contrast |contrast |compare )",
    re.I,
)
_MULTI_COMPANY_RE = re.compile(
    r"\b(?:versus|vs\.?|stack up against|compared to .{0,30}(?:inc\.|corp\.|co\.|group))\b", re.I
)
# Questions asking for an explanation get a bare number from the calculate template (review F4).
_EXPLAIN_RE = re.compile(
    r"\b(?:explain|interpret|significan|reveal|implication|what does .* (?:indicate|suggest|tell|mean))", re.I
)
# Named ratios must not be answered as a percent (review F5).
_NAMED_RATIO_RE = re.compile(
    r"(?:current|quick|cash) ratio|debt[- \u2011]?(?:to[- \u2011])?equity|coverage|turnover|leverage ratio|multiplier",
    re.I,
)
_ARITH_OP_RE = re.compile(r"(?:\d[\d,.]*\s*(?:[÷/+×*=]|[-−]\s*\$?\d)|(?:÷|×)\s*\$?\d)")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z\d])(?P<paren>\()?(?P<neg>[-−])?\s?\$?(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)(?P<pct>\s?%)?(?P<cparen>\))?"
)
_PROGRAM_LITERAL_RE = re.compile(r"(?<![#\w.])(-?\d[\d,]*(?:\.\d+)?%?)")
_TRIVIAL_OPERANDS = frozenset({0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 12.0, 100.0, 1000.0, 1e6, 1e9})
_YEAR_LIKE = range(1990, 2031)
_MAX_CONTEXT_CHARS = 14_000


def split_user_prompt(user_text: str) -> tuple[str, str] | None:
    """Extract (raw_document, question) from a Nemotron-SpecializedDomains-Finance user turn."""
    doc_marker = "• Document:"
    q_marker = "• Question:"
    out_marker = "\n\nOutput:"
    d_idx = user_text.find(doc_marker)
    q_idx = user_text.rfind(q_marker)
    if d_idx == -1 or q_idx == -1 or q_idx <= d_idx:
        return None
    doc = user_text[d_idx + len(doc_marker) : q_idx].strip()
    q_tail = user_text[q_idx + len(q_marker) :]
    o_idx = q_tail.find(out_marker)
    question = (q_tail[:o_idx] if o_idx != -1 else q_tail).strip()
    if not doc or not question:
        return None
    return doc, question


def clean_sec_document(doc: str) -> str:
    """Strip bloated empty HTML-to-markdown table columns while keeping all content verbatim."""
    cleaned_lines: list[str] = []
    for raw_line in doc.splitlines():
        line = raw_line.replace("\xa0", " ").replace("\u202f", " ").strip()
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            non_empty = [cell for cell in cells if cell and not re.fullmatch(r"[-:]+", cell)]
            if not non_empty:
                continue
            cleaned_lines.append(" | ".join(non_empty))
        else:
            cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", line))
    return "\n".join(cleaned_lines).strip()


def split_blocks(cleaned_doc: str) -> list[str]:
    """Split a cleaned SEC document into coherent paragraph/table blocks."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", cleaned_doc) if b.strip()]
    blocks: list[str] = []
    for block in raw_blocks:
        if len(block) <= 2400:
            blocks.append(block)
            continue
        lines = block.splitlines()
        buf: list[str] = []
        size = 0
        for line in lines:
            if buf and size + len(line) + 1 > 2200:
                blocks.append("\n".join(buf))
                buf = []
                size = 0
            buf.append(line)
            size += len(line) + 1
        if buf:
            blocks.append("\n".join(buf))
    return blocks


def is_numeric_candidate(question: str, answer: str) -> bool:
    """Fast local pre-filter for numeric SEC calculation questions (excludes qualitative rows)."""
    if not question or not answer:
        return False
    if _UNANSWERABLE_RE.search(answer):
        return False
    if _QUALITATIVE_LEAD_RE.search(question.strip()):
        return False
    if _MULTI_COMPANY_RE.search(question):
        return False
    if not _NUMERIC_QUESTION_RE.search(question):
        return False
    return bool(_ARITH_OP_RE.search(answer))


def heuristic_department(question: str) -> str:
    """Assign a tentative department from question terminology."""
    q = question.lower()
    if any(
        k in q
        for k in (
            "interest coverage",
            "net interest",
            "loan",
            "credit",
            "deposit",
            "nim",
            "tier 1",
            "debt service",
            "borrowing",
            "allowance for credit",
        )
    ):
        return "banking_credit"
    if any(
        k in q
        for k in (
            "dividend",
            "eps",
            "earnings per share",
            "book value",
            "share repurchase",
            "buyback",
            "stockholder",
            "shareholder",
            "total return",
            "p/e",
            "market cap",
            "valuation",
        )
    ):
        return "investments"
    if any(
        k in q
        for k in (
            "gross margin",
            "gross profit",
            "operating margin",
            "operating profit",
            "operating income",
            "current ratio",
            "quick ratio",
            "working capital",
            "inventory",
            "receivable",
            "payable",
            "depreciation",
            "amortization",
            "cogs",
            "cost of goods",
            "cost of revenue",
            "comprehensive income",
            "asset turnover",
            "balance sheet",
            "effective tax rate",
        )
    ):
        return "accounting"
    return "corporate_finance"


def stream_numeric_candidates(
    out_path: Path,
    *,
    limit: int = 4000,
    max_scan: int = 30000,
    url: str = DATA_URL,
) -> dict:
    """Stream Nemotron-SpecializedDomains-Finance-v1 from HF and save numeric candidates locally."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "finpilot-n04-nemotron-loader"})
    scanned = 0
    kept = 0
    skipped_license = 0
    skipped_qual = 0
    skipped_split = 0
    seen_uuids: set[str] = set()

    with urllib.request.urlopen(req, timeout=120) as resp, out_path.open("w", encoding="utf-8") as out:
        for raw_line in resp:
            if scanned >= max_scan or kept >= limit:
                break
            scanned += 1
            try:
                row = json.loads(raw_line)
            except ValueError:
                continue
            if str(row.get("license", "")).lower() != LICENSE:
                skipped_license += 1
                continue
            uid = str(row.get("uuid") or "")
            if not uid or uid in seen_uuids:
                continue
            msgs = row.get("messages") or []
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            split = split_user_prompt(user)
            if split is None:
                skipped_split += 1
                continue
            raw_doc, question = split
            if not is_numeric_candidate(question, asst):
                skipped_qual += 1
                continue
            cleaned_doc = clean_sec_document(raw_doc)
            blocks = split_blocks(cleaned_doc)
            if not blocks:
                skipped_split += 1
                continue
            seen_uuids.add(uid)
            record = {
                "uuid": uid,
                "license": LICENSE,
                "dataset": DATASET_ID,
                "department_hint": heuristic_department(question),
                "question": question,
                "answer": asst,
                "blocks": blocks,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    return {
        "dataset": DATASET_ID,
        "license": LICENSE,
        "scanned": scanned,
        "kept": kept,
        "skipped_license": skipped_license,
        "skipped_qualitative": skipped_qual,
        "skipped_split": skipped_split,
        "out_path": str(out_path),
    }


def numbers_in_text(text: str) -> list[float]:
    """Extract finite numeric values written in text (handling commas, $, %, and accounting parens)."""
    normalized = text.replace("\u202f", " ").replace("\xa0", " ").replace("−", "-")
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.finditer(normalized):
        raw = match["num"].replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if match["neg"] or (match["paren"] and match["cparen"]):
            val = -val
        values.append(val)
        if match["pct"]:
            values.append(val / 100.0)
    return values


def program_operands(program: str) -> list[float]:
    """Return non-trivial literal numeric operands from a FinQA calculate program."""
    operands: list[float] = []
    for tok in _PROGRAM_LITERAL_RE.findall(program):
        try:
            val = abs(parse_number(tok))
        except ValueError:
            continue
        if val in _TRIVIAL_OPERANDS:
            continue
        if val.is_integer() and int(val) in _YEAR_LIKE:
            continue
        if val not in operands:
            operands.append(val)
    return operands


def _operand_patterns(value: float) -> list[re.Pattern]:
    """Regex patterns matching a number verbatim in SEC filing text (with/without commas/trailing zeros)."""
    patterns: list[str] = []
    if float(value).is_integer():
        iv = int(round(value))
        patterns.append(rf"(?<!\d){re.escape(str(iv))}(?!\d)")
        if iv >= 1000:
            patterns.append(rf"(?<!\d){re.escape(f'{iv:,}')}(?!\d)")
    else:
        s = f"{value:.6f}".rstrip("0").rstrip(".")
        whole, _, frac = s.partition(".")
        iv = int(whole)
        patterns.append(rf"(?<!\d){re.escape(s)}(?!\d)")
        if iv >= 1000:
            patterns.append(rf"(?<!\d){re.escape(f'{iv:,}.{frac}')}(?!\d)")
        # Allow a percentage written in SEC text as e.g. 12.5% when program uses 0.125
        if 0 < value < 1:
            pct = f"{value * 100:.4f}".rstrip("0").rstrip(".")
            patterns.append(rf"(?<!\d){re.escape(pct)}\s*%")
    return [re.compile(p) for p in patterns]


def _block_has_operand(block: str, patterns: list[re.Pattern]) -> bool:
    return any(pat.search(block) for pat in patterns)


def extract_relevant_context(
    blocks: list[str],
    operands: list[float],
    keywords: list[str] | None = None,
    *,
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> tuple[list[str], list[str]] | None:
    """Select the minimal set of verbatim SEC blocks covering every program operand.

    Returns (excerpt_paragraphs, table_lines) or None if any operand cannot be grounded verbatim
    in the SEC filing or the resulting excerpt exceeds ``max_chars``.
    """
    if not blocks or not operands:
        return None
    op_pats = [(op, _operand_patterns(op)) for op in operands]
    kw_lower = [k.lower() for k in (keywords or []) if isinstance(k, str) and len(k.strip()) >= 3]

    # Map each operand to the indices of blocks that contain it.
    op_hits: list[list[int]] = []
    for _, pats in op_pats:
        hits = [idx for idx, blk in enumerate(blocks) if _block_has_operand(blk, pats)]
        if not hits:
            return None
        op_hits.append(hits)

    # Greedy set-cover favoring blocks that cover multiple operands + match keywords + are concise.
    uncovered = set(range(len(op_pats)))
    chosen: set[int] = set()
    while uncovered:
        best_idx = None
        best_score = (-1, -1, -(10**9))
        candidate_indices = {idx for u in uncovered for idx in op_hits[u]}
        for idx in sorted(candidate_indices):
            covers = sum(1 for u in uncovered if idx in op_hits[u])
            blk_low = blocks[idx].lower()
            kw_score = sum(1 for kw in kw_lower if kw in blk_low)
            score = (covers, kw_score, -len(blocks[idx]))
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            return None
        chosen.add(best_idx)
        uncovered = {u for u in uncovered if best_idx not in op_hits[u]}

    # Include the immediately preceding header/unit line (e.g. "(in millions)") when short.
    with_headers = set(chosen)
    for idx in sorted(chosen):
        if idx > 0 and len(blocks[idx - 1]) <= 600:
            with_headers.add(idx - 1)

    ordered = sorted(with_headers)
    total_chars = sum(len(blocks[i]) for i in ordered)
    if total_chars > max_chars:
        # Drop optional header blocks first, then fail if required blocks still exceed limit.
        ordered = sorted(chosen)
        total_chars = sum(len(blocks[i]) for i in ordered)
        if total_chars > max_chars:
            return None

    selected_blocks = [blocks[i] for i in ordered]
    combined = "\n\n".join(selected_blocks)
    if not all(_block_has_operand(combined, pats) for _, pats in op_pats):
        return None

    excerpts: list[str] = []
    table_lines: list[str] = []
    for blk in selected_blocks:
        lines = blk.splitlines()
        pipe_lines = sum(1 for ln in lines if " | " in ln)
        if pipe_lines >= 2 and pipe_lines >= len(lines) / 2:
            table_lines.extend(lines)
        else:
            excerpts.append(blk)
    if not table_lines:
        table_lines = ["(see report excerpts above)"]
    if not excerpts:
        excerpts = ["SEC filing financial statement excerpt:"]
    return excerpts, table_lines


def matches_dataset_answer(calc_result: float, dataset_answer: float, *, answer_is_percent: bool) -> bool:
    """Check whether ``calculate`` output agrees with the dataset answer within production scorer tolerance."""
    if not (
        isinstance(calc_result, (int, float)) and not isinstance(calc_result, bool) and math.isfinite(calc_result)
    ):
        return False
    if not (
        isinstance(dataset_answer, (int, float))
        and not isinstance(dataset_answer, bool)
        and math.isfinite(dataset_answer)
    ):
        return False
    candidates = [float(calc_result)]
    if answer_is_percent:
        candidates.append(float(calc_result) * 100.0)
        candidates.append(float(calc_result) / 100.0)
    tol = eval_agent._candidate_tolerance(float(dataset_answer))
    return eval_agent.matches(float(dataset_answer), candidates, "", tolerance=tol)


def normalize_program(program: str) -> str:
    """Canonicalize comma-space spacing for FinQA calculate programs (fincalc splits on ', ')."""
    text = re.sub(r"\s*,\s*", ", ", program.strip())
    return re.sub(r"\s+", " ", text)


def verify_and_build_row(candidate: dict, extraction: dict) -> tuple[dict | None, str | None, dict | None]:
    """Deterministically verify an extracted calculate program and build a v6-format training row.

    Returns ``(row, None, meta)`` on success or ``(None, reason, None)`` on rejection.
    """
    if str(candidate.get("license", "")).lower() != LICENSE:
        return None, "bad_license", None
    if not isinstance(extraction, dict) or not extraction.get("is_single_numeric"):
        return None, "not_single_numeric", None

    program = normalize_program(str(extraction.get("program") or ""))
    if not program or "table_" in program:
        return None, "invalid_or_table_program", None
    dataset_answer = extraction.get("dataset_answer")
    if (
        isinstance(dataset_answer, bool)
        or not isinstance(dataset_answer, (int, float))
        or not math.isfinite(dataset_answer)
    ):
        return None, "bad_dataset_answer", None
    answer_is_percent = bool(extraction.get("answer_is_percent", False))
    department = str(extraction.get("department") or candidate.get("department_hint") or "corporate_finance").strip()
    if department not in VALID_DEPARTMENTS:
        department = candidate.get("department_hint", "corporate_finance")
    if department not in VALID_DEPARTMENTS:
        department = "corporate_finance"

    # 1. Verify dataset_answer actually appears in the original Nemotron assistant answer.
    answer_nums = numbers_in_text(candidate.get("answer", ""))
    tol_ds = eval_agent._candidate_tolerance(float(dataset_answer))
    if not eval_agent.matches(float(dataset_answer), answer_nums, "", tolerance=tol_ds):
        return None, "dataset_answer_not_in_source_text", None

    # 2. Execute program through fincalc.calculate.
    try:
        calc_out = calculate(program=program)
    except ValueError:
        return None, "program_does_not_execute", None
    result = calc_out["result"]
    if isinstance(result, str) or not math.isfinite(result):
        return None, "non_numeric_result", None

    # 3. Verify calculate result agrees with the dataset answer within production scorer tolerance.
    if not matches_dataset_answer(result, float(dataset_answer), answer_is_percent=answer_is_percent):
        return None, "recompute_mismatch", None

    # 4. Require every non-trivial operand to appear verbatim in a compact excerpt of the SEC filing.
    operands = program_operands(program)
    if not operands:
        return None, "no_nontrivial_operands", None
    keywords = extraction.get("keywords") if isinstance(extraction.get("keywords"), list) else []
    context = extract_relevant_context(candidate.get("blocks") or [], operands, keywords)
    if context is None:
        return None, "operands_not_grounded_or_too_long", None
    excerpts, table_lines = context

    # 5. Render exact v6 / B48b calculate turn and verify scorer round-trip.
    question = candidate["question"].strip()
    user_content = (
        f"Report excerpts:\n{'\n'.join(excerpts)}\n\nTable:\n{'\n'.join(table_lines)}\n\nQuestion: {question}"
    )
    final_answer = v5.program_answer(question, program, result)
    if _EXPLAIN_RE.search(question):
        return None, "explain_question", None
    if _NAMED_RATIO_RE.search(question) and final_answer.endswith("%."):
        return None, "ratio_as_percent", None
    if final_answer.endswith("percentage points."):
        # Reject the legacy percentage-points phrasing that public_eval_calculate rejects (N02 rule).
        return None, "percentage_points_phrasing", None

    parsed_val, parsed_pct = _numeric_answer(_answer_text(final_answer))
    if parsed_val is None or not (
        _same_value(parsed_val, result) or (parsed_pct and _same_value(parsed_val / 100.0, result))
    ):
        return None, "answer_roundtrip_failed", None

    call = {"id": "call_0", "type": "function", "function": {"name": "calculate", "arguments": {"program": program}}}
    row = {
        "messages": [
            {"role": "system", "content": v5.REPORT_SYSTEM},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": json.dumps(calc_out)},
            {"role": "assistant", "content": final_answer},
        ],
        "tools": REPORT_TOOLS,
        "reasoning_effort": "none",
    }

    # Exact B48b parity check + zero unsourced numbers check.
    if b6.fix_calculate_row(row) != 0:
        return None, "render_parity_failed", None
    if v5.unsourced_numbers(row):
        return None, "unsourced_numbers", None

    meta = {
        "source": "nemotron_finance_v1",
        "source_id": f"nemotron:{candidate['uuid']}",
        "uuid": candidate["uuid"],
        "license": LICENSE,
        "department": department,
        "tool": "calculate",
        "kind": "call",
        "program": program,
        "calc_result": result,
        "dataset_answer": float(dataset_answer),
    }
    return row, None, meta
