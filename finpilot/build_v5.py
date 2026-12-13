"""Build FinPilot SFT v5: India tool rows, FinQA / ConvFinQA / TAT-QA train questions answered through `calculate`,
abstention rows and, with `--with-b28-b37`, the pinned B28 distill and B37 no-call train shards (never the B37 probe).
Public sources download from pinned upstream commits and every input is SHA-256 pinned; a train
row that shares an id, filing page or table with a held-out item, or comes near one, fails the build.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from assemble_b28 import replay_row, row_passes_replay
from datasets import Dataset, DatasetDict, Features, Value, load_from_disk
from datasets.utils.json import ujson_loads
from fincalc import REPORT_TOOLS, calculate, parse_number
from fintools import ALL_TOOLS, call_tool
from gen_data import inr
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids

SEED = 34
MAX_ROW_TOKENS = 8192
JACCARD_DROP = 0.3
INDIA_TOOL_COUNT = 9
TRAIN_TARGETS = {"finqa": 3930, "convfinqa": 550, "tatqa_arithmetic": 2300, "tatqa_direct": 1500, "abstention": 300}
TEST_TARGETS = {"finqa": 40, "convfinqa": 30, "tatqa_arithmetic": 20, "tatqa_direct": 20, "abstention_test": 20}
RELEASES = {
    "finqa": ("czyssrs/FinQA", "0f16e2867befa6840783e58be38c9efb9229d742"),
    "tatqa": ("NExTplusplus/TAT-QA", "870accc41953dcde885aabeb963d94aabdc0fbc3"),
    "convfinqa": ("czyssrs/ConvFinQA", "cf3eed2d5984960bf06bb8145bcea5e80b0222a6"),
    "bfcl": ("ShishirPatil/gorilla", "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"),
}
BFCL_DATA = "berkeley-function-call-leaderboard/bfcl_eval/data"
# local name -> (release, path in the release, sha256)
PUBLIC_FILES = {
    "finqa-train.json": (
        "finqa",
        "dataset/train.json",
        "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    ),
    "finqa-dev.json": (
        "finqa",
        "dataset/dev.json",
        "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    ),
    "finqa-test.json": (
        "finqa",
        "dataset/test.json",
        "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    ),
    "tatqa-train.json": (
        "tatqa",
        "dataset_raw/tatqa_dataset_train.json",
        "2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69",
    ),
    "tatqa-dev.json": (
        "tatqa",
        "dataset_raw/tatqa_dataset_dev.json",
        "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5",
    ),
    "tatqa-test_gold.json": (
        "tatqa",
        "dataset_raw/tatqa_dataset_test_gold.json",
        "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597",
    ),
    "convfinqa.zip": ("convfinqa", "data.zip", "d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a"),
    **{
        f"bfcl-{category}.json": ("bfcl", f"{BFCL_DATA}/BFCL_v4_{category}.json", digest)
        for category, digest in {
            "simple_python": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
            "simple_java": "13d2303a125b08754f0e41995b9273b5005fa8ed8ebfaa24ef53b4d83c4b5c6e",
            "simple_javascript": "329e67fedf79a6243d93dbda4b388d12bd2d31f1f2163d92cb6ef676d1764f44",
            "multiple": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
            "parallel": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
            "parallel_multiple": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
            "irrelevance": "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
            "live_irrelevance": "6559fda2beaceb609a2cd2e504c65b4a56cb448e1ef88fddfd199e163d163349",
            "live_relevance": "e03f9e241657a137cba48a89ee12f47bf3fcb7e4f6274263e9c699a0c974203a",
        }.items()
    },
}
# FinPilot's own files, all in one directory: key -> (file name, sha256)
FINPILOT_FILES = {
    "india_train": ("india_train.jsonl", "1bd1ccee456509f53f24ed3ca78c0b10a05e85de1eeaf6b0d15f4a6accd6f83a"),
    "india_test": ("india_test.jsonl", "f86590a271fb22e418621cb0eb108bdb6ad3e011b956d8c8794b31c388c0447e"),
    "india_eval": ("india_eval.jsonl", "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"),
    "fresh": ("fresh_99.jsonl", "3cbf7c210453adec6f530d78300b00bc23bd1abe15e46546e5b32a21273397c6"),
    "regression": ("general_regression.json", "daac79336c6fd3b5fa293a0bafbb5c11d6c88ba05a232f55ca9f47fb3b6069d6"),
    "public_ids": ("public_eval_ids.json", "4afbd6965e9139ecc83f96cf32abf6ac34103fc639c25a44460c06af756e2fa6"),
}
TOKENIZER_REPO = "thinkingmachines/Inkling-2-Mini"
TOKENIZER_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TOKENIZER_FILES = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "generation_config.json": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
    "special_tokens_map.json": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}
# Optional train-only shards (--with-b28-b37): shard name -> (path under the --finpilot directory, sha256, rows).
# The B37 probe is never read here; its file is not listed.
EXTRA_TRAIN_FILES = {
    "b28_distill": (
        "b28/distill.jsonl",
        "02582825c2910d02b68c515d651079ddda669d67e6df894b37d18742c8640d0c",
        2364,
    ),
    "b37_nocall": (
        "b37/nocall.jsonl",
        "20d2be79bbcc73a24b79d0908a24bc45a040938ed4858d51bb021af6b59705e8",
        2000,
    ),
}
EXPECTED_TEST_SHA256 = (
    "c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c"  # the v5 test split, unchanged
)
OWN_SHARDS = (
    "india_v2",
    "india_v2_test",
    "abstention",
    "abstention_test",
    "b28_distill",
    "b37_nocall",
)  # FinPilot-authored rows, published as is
# String columns holding stdlib-JSON text. The datasets Json feature encodes/decodes through pandas ujson
# (10-decimal write, imprecise float read), which turns 0.35 into 0.35000000000000003; Halo's loader parses
# string columns with stdlib json (halo.data.conversation.resolve_json_value), which is exact.
ROW_FEATURES = Features({"messages": Value("string"), "tools": Value("string"), "reasoning_effort": Value("string")})
REPORT_SYSTEM = (
    "You are FinPilot, a financial analyst assistant. Answer questions about the report excerpts and tables the user "
    "gives you. For any arithmetic, call calculate with a program over the report's figures and answer from its "
    "result; never work out figures yourself. When the answer is a value or text stated in the report, answer "
    "directly. Keep answers short."
)
SCALE_SUFFIX = {"": "", "thousand": " thousand", "million": " million", "billion": " billion", "percent": "%"}
RATIO_WORDS = re.compile(
    r"\b(?:percent(?:s|ages?|ual(?:ly)?)?|ratios?|proportion(?:s|al(?:ly)?)?|portions?|share of)\b|%", re.IGNORECASE
)
PERCENT_FACTOR = re.compile(r"[*xX×]\s*100(?![\d.,])|(?<![\d.,])100\s*[*xX×]")
CONV_PREFIX = re.compile(r"^(?:Single|Double)_")
# train items a check outside the pinned pool flagged: key -> the held-out item it is too close to
EXCLUDED = {"Single_AMT/2010/page_118.pdf-2": "BFCL live_simple_116-72-0, outside the nine pinned categories"}
# India template phrases whose numbers neither the prompt nor a tool states, and their rewording
INDIA_REWORDS = (
    (re.compile(r"is one of the 8 metro cities of Rule 279"), "is a metro city for HRA"),
    (re.compile(r"is outside the 8 metro cities of Rule 279"), "is not a metro city for HRA"),
    (re.compile(r"is at most ₹50,00,000, so no surcharge applies"), "is within the no-surcharge limit"),
)
NUMBER = re.compile(r"(?<![#\w.])-?\d[\d,]*(?:\.\d+)?%?")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
GENERIC_SYSTEM = "You are a helpful assistant. Use a tool only when it fits the request."


class Rejected(ValueError):
    """A source item that cannot become a verified row; `reason` keys the drop count."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def read_pinned(path: Path, digest: str) -> bytes:
    """Return the bytes of `path` after checking its SHA-256."""
    data = path.read_bytes()
    if (actual := hashlib.sha256(data).hexdigest()) != digest:
        raise ValueError(f"{path}: expected sha256 {digest}, got {actual}")
    return data


def masked(text: str) -> str:
    """Digit-masked, whitespace-normalized text for near-exact matching."""
    return " ".join(re.sub(r"\d", "#", text).lower().split())


def rank(source: str, key: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{source}:{key}".encode()).digest()


def page_of(item_id: str) -> str | None:
    """The filing page a FinQA or ConvFinQA id points at (both releases cut questions from the same pages), or None
    for any other id."""
    match = re.match(r"(.+?\.pdf)", CONV_PREFIX.sub("", item_id))
    return match[1] if match else None


# ---------- rendering and the calculate turn ----------
def render_report(paragraphs: list[str], table: list[list[str]], question: str) -> str:
    """The user turn: the same layout the public eval harness sends."""
    table_text = "\n".join(" | ".join(cells) for cells in table)
    return f"Report excerpts:\n{'\n'.join(paragraphs)}\n\nTable:\n{table_text}\n\nQuestion: {question}"


def report_row(messages: list[dict]) -> dict:
    return {
        "messages": [{"role": "system", "content": REPORT_SYSTEM}, *messages],
        "tools": REPORT_TOOLS,
        "reasoning_effort": "none",
    }


def say(value) -> str:
    """A tool result as the answer prints it: the same value, without a float's exponent or trailing zeros."""
    if isinstance(value, str):
        return value
    text = f"{value:.5f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def table_rows(program: str, table: list[list[str]]) -> dict:
    """Numbers of each row a table operation names, read the way the FinQA executor reads a row."""
    by_label = {row[0]: row[1:] for row in table}  # the executor keeps the last row of a repeated label
    rows = {}
    for label in re.findall(r"table_[a-z]+\(([^,()]+),", program):
        label = label.strip()
        if label not in by_label:
            raise Rejected("table row missing")
        try:
            values = [parse_number(cell.replace("$", "").strip().split("(")[0].strip()) for cell in by_label[label]]
        except ValueError as exc:
            raise Rejected("table row not numeric") from exc
        # as the table writes it: `x%` divided by 100 leaves binary noise (70% reads 0.7000000000000001)
        rows[label] = [int(value) if value.is_integer() else round(value, 10) for value in values]
    return rows


def calculate_turn(program: str, rows: dict, call_id: str) -> tuple[list[dict], object]:
    """The assistant call and the tool reply for one program, and the executed result."""
    arguments = {"program": program, **({"rows": rows} if rows else {})}
    try:
        output = calculate(**arguments)
    except ValueError as exc:
        raise Rejected("program does not execute") from exc
    call = {"id": call_id, "type": "function", "function": {"name": "calculate", "arguments": arguments}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "name": "calculate", "content": json.dumps(output)},
    ], output["result"]


def table_numbers(table: list[list[str]]) -> set[float]:
    """Every table cell that reads as one number the way the FinQA executor reads a cell: `$`, spaces and commas
    removed, anything from `(` on dropped."""
    numbers = set()
    for cell in (cell for row in table for cell in row):
        try:
            numbers.add(parse_number(re.sub(r"[\s$]", "", cell.split("(")[0])))
        except ValueError:
            continue
    return numbers


def cell_for_period(table: list[list[str]], found, question: str) -> bool:
    """True when a cell for which `found(cell)` holds sits under a header or beside a row label naming a year the
    question asks about, or the question names no year."""
    years = set(YEAR.findall(question))
    for r, row in enumerate(table):
        for c, cell in enumerate(row):
            if c and found(cell):
                labels = " ".join([row[0], *(table[k][c] for k in range(r) if c < len(table[k]))])
                if not years or years & set(YEAR.findall(labels)):
                    return True
    return False


def _cell_number(cell: str):
    try:
        return parse_number(re.sub(r"[\s$]", "", cell.split("(")[0]))
    except ValueError:
        return None


def same_value(value, gold) -> bool:
    """The FinQA executor's check: yes/no match exactly, numbers within 1e-5."""
    if isinstance(value, str) or isinstance(gold, str):
        return value == gold
    return math.isclose(value, gold, rel_tol=0.0, abs_tol=1e-5)


def program_answer(question: str, program: str, value) -> str:
    if isinstance(value, str):
        return f"{value.capitalize()}."
    op, args = re.findall(r"([a-z_]+)\(([^()]*)\)", program)[-1]
    if RATIO_WORDS.search(question):
        if re.search(r"multiply\(#\d+, const_100\)$", program):
            return f"The answer is {say(value)}%."
        if op == "divide":
            return f"As a decimal ratio, the answer is {say(value)}."
        if op == "subtract" and re.search(r"percent", question, re.I) and not re.search(r"[#%]|const_", args):
            return f"The answer is {say(value)} percentage points."  # a difference of two stated percentages
    return f"The answer is {say(value)}."


# ---------- FinQA and ConvFinQA ----------
def finqa_row(item: dict) -> dict:
    qa = item["qa"]
    turn, value = calculate_turn(qa["program"], table_rows(qa["program"], item["table"]), "call_0")
    if not same_value(value, qa["exe_ans"]):
        raise Rejected("executed result disagrees with gold")
    user = render_report([*item["pre_text"], *item["post_text"]], item["table"], qa["question"])
    return report_row(
        [
            {"role": "user", "content": user},
            *turn,
            {"role": "assistant", "content": program_answer(qa["question"], qa["program"], value)},
        ]
    )


def convfinqa_row(item: dict) -> dict:
    notes = item["annotation"]
    context = [*item["pre_text"], *item["post_text"]]
    messages = []
    for index, (question, program, gold) in enumerate(
        zip(notes["dialogue_break"], notes["turn_program"], notes["exe_ans_list"], strict=True)
    ):
        messages.append(
            {"role": "user", "content": render_report(context, item["table"], question) if index == 0 else question}
        )
        if "(" not in program:  # a lookup: the value is stated in the report, so the answer quotes it
            literal = program.strip()
            if not same_value(round(parse_number(literal), 5), gold):
                raise Rejected("executed result disagrees with gold")
            if parse_number(literal) not in table_numbers(item["table"]):
                raise Rejected("lookup value is not a table cell")
            if not cell_for_period(
                item["table"], lambda cell, literal=literal: _cell_number(cell) == parse_number(literal), question
            ):
                raise Rejected("lookup cell is not for the year asked")
            messages.append({"role": "assistant", "content": f"The report gives {literal}."})
            continue
        turn, value = calculate_turn(program, table_rows(program, item["table"]), f"call_{index}")
        if not same_value(value, gold):
            raise Rejected("executed result disagrees with gold")
        messages.extend([*turn, {"role": "assistant", "content": program_answer(question, program, value)}])
    return report_row(messages)


# ---------- TAT-QA ----------
def derivation_program(derivation: str) -> str:
    """Translate a TAT-QA infix derivation into the calculate program that computes it."""
    text = derivation.replace("$", "").replace("×", "*").replace("÷", "/")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(?<=[\d)%])\s*[xX]\s*(?=[\d(])", "*", text)
    literals = []

    def keep(match):
        literals.append(match[0])
        return f"n{len(literals) - 1}"

    text = re.sub(r"\d+(?:\.\d+)?%?", keep, text)
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise Rejected("derivation does not parse") from exc
    steps = []
    ops = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}

    def emit(node) -> str:
        if isinstance(node, ast.Name) and re.fullmatch(r"n\d+", node.id):
            return literals[int(node.id[1:])]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = emit(node.operand)
            if not inner.startswith(("#", "-")):
                return f"-{inner}"
            steps.append(f"multiply({inner}, const_m1)")
            return f"#{len(steps) - 1}"
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            left, right = emit(node.left), emit(node.right)
            steps.append(f"{ops[type(node.op)]}({left}, {right})")
            return f"#{len(steps) - 1}"
        raise Rejected("derivation uses an unsupported form")

    emit(tree)
    if not steps:
        raise Rejected("derivation has no operation")
    return ", ".join(steps)


def tatqa_matches(value, gold) -> bool:
    """True when `value` and `gold` agree at two decimals, the precision the official TAT-QA metric compares."""
    return not isinstance(value, str) and round(value, 2) == round(float(gold), 2)


def tatqa_context(group: dict) -> tuple[list[str], list[list[str]]]:
    return [p["text"] for p in sorted(group["paragraphs"], key=lambda p: p["order"])], group["table"]["table"]


def tatqa_row(group: dict, question: dict) -> dict:
    paragraphs, table = tatqa_context(group)
    user = {"role": "user", "content": render_report(paragraphs, table, question["question"])}
    suffix = SCALE_SUFFIX[question["scale"]]
    if question["answer_type"] == "arithmetic":
        program = derivation_program(question["derivation"])
        if question["scale"] == "percent" and not PERCENT_FACTOR.search(question["derivation"]):
            program = f"{program}, multiply(#{program.count('(') - 1}, const_100)"  # a ratio asked as a percentage
        turn, value = calculate_turn(program, {}, "call_0")
        if not tatqa_matches(value, question["answer"]):
            raise Rejected("executed result disagrees with gold")
        answer = f"The answer is {say(value)}{suffix}."
        return report_row([user, *turn, {"role": "assistant", "content": answer}])
    if question["answer_type"] == "count":
        return report_row([user, {"role": "assistant", "content": f"{question['answer']}."}])
    spans = question["answer"] if isinstance(question["answer"], list) else [question["answer"]]
    document = "\n".join([*paragraphs, *(" ".join(row) for row in table)])
    if not spans or any(str(span) not in document for span in spans):
        raise Rejected("span not in report")
    numeric = all(re.fullmatch(r"[-$(]*[\d,.]+\)?", str(span)) for span in spans)
    cells = {cell.strip() for row in table for cell in row}
    if any(re.search(r"\d", str(span)) and str(span).strip() not in cells for span in spans):
        raise Rejected("number in answer is not a table cell")
    for span in (str(span).strip() for span in spans if re.search(r"\d", str(span))):
        if not cell_for_period(table, lambda cell, span=span: cell.strip() == span, question["question"]):
            raise Rejected("answer cell is not for the year asked")
    return report_row(
        [user, {"role": "assistant", "content": "; ".join(map(str, spans)) + (suffix if numeric else "")}]
    )


# ---------- abstention ----------
def _tool(name, description, props, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def _text(description):
    return {"type": "string", "description": description}


# (schema, what it does, in the words of a refusal)
IRRELEVANT_TOOLS = [
    (
        _tool(
            "get_weather_forecast",
            "Daily weather forecast for an Indian city.",
            {"city": _text("City name"), "days": {"type": "integer", "description": "Days ahead, 1 to 7"}},
            ["city"],
        ),
        "looks up weather forecasts",
    ),
    (
        _tool(
            "set_reminder",
            "Create a phone reminder.",
            {"note": _text("What to remind about"), "when": _text("Date and time, e.g. 2026-12-20 09:00")},
            ["note", "when"],
        ),
        "sets phone reminders",
    ),
    (
        _tool(
            "play_song",
            "Play a song in the music app.",
            {"title": _text("Song title"), "artist": _text("Artist")},
            ["title"],
        ),
        "plays music",
    ),
    (
        _tool(
            "track_courier", "Delivery status of a courier shipment.", {"awb": _text("Air waybill number")}, ["awb"]
        ),
        "tracks courier shipments",
    ),
    (
        _tool(
            "book_cab",
            "Book a cab between two places.",
            {"pickup": _text("Pickup address"), "drop": _text("Drop address")},
            ["pickup", "drop"],
        ),
        "books cabs",
    ),
    (
        _tool(
            "translate_text",
            "Translate text into another language.",
            {"text": _text("Text to translate"), "language": _text("Target language, e.g. Hindi")},
            ["text", "language"],
        ),
        "translates text",
    ),
    (
        _tool(
            "live_cricket_score",
            "Live score of a cricket match.",
            {"team": _text("One of the teams playing")},
            ["team"],
        ),
        "fetches cricket scores",
    ),
    (
        _tool(
            "find_recipe",
            "Recipes for a dish.",
            {"dish": _text("Dish name"), "vegetarian": {"type": "boolean", "description": "Vegetarian only"}},
            ["dish"],
        ),
        "finds recipes",
    ),
    (
        _tool(
            "train_pnr_status", "Booking status of an Indian Railways ticket.", {"pnr": _text("10-digit PNR")}, ["pnr"]
        ),
        "checks train ticket status",
    ),
    (
        _tool(
            "send_sms", "Send a text message.", {"to": _text("Phone number"), "body": _text("Message")}, ["to", "body"]
        ),
        "sends text messages",
    ),
    # near misses: calculators for another domain, which must not be bent to a finance question
    (
        _tool(
            "bmi_calculator",
            "Body mass index from weight and height.",
            {
                "weight_kg": {"type": "number", "description": "Weight in kilograms"},
                "height_cm": {"type": "number", "description": "Height in centimetres"},
            },
            ["weight_kg", "height_cm"],
        ),
        "computes body mass index",
    ),
    (
        _tool(
            "convert_length",
            "Convert a length between metric and imperial units.",
            {
                "value": {"type": "number", "description": "Length"},
                "from_unit": _text("km, m, cm, mi, ft or in"),
                "to_unit": _text("km, m, cm, mi, ft or in"),
            },
            ["value", "from_unit", "to_unit"],
        ),
        "converts lengths",
    ),
    (
        _tool(
            "trip_fuel_cost",
            "Fuel cost of a road trip.",
            {
                "distance_km": {"type": "number", "description": "Distance in km"},
                "mileage_kmpl": {"type": "number", "description": "Mileage in km per litre"},
                "price_per_litre": {"type": "number", "description": "Fuel price in rupees per litre"},
            },
            ["distance_km", "mileage_kmpl", "price_per_litre"],
        ),
        "works out a trip's fuel cost",
    ),
    (
        _tool(
            "days_between",
            "Number of days between two dates.",
            {"start": _text("YYYY-MM-DD"), "end": _text("YYYY-MM-DD")},
            ["start", "end"],
        ),
        "counts days between dates",
    ),
]
# (question templates, what the tool cannot do, what the user can do instead); amounts filled per row
CALC_ASKS = [
    (
        [
            "What will my EMI be on a {a} home loan at {r}% for {y} years?",
            "Work out the monthly instalment for borrowing {a} at {r}% over {y} years.",
        ],
        "work out a loan EMI",
        "A loan EMI calculator, or your lender's repayment schedule, will give the exact figure.",
    ),
    (
        [
            "How much income tax do I pay on a salary of {a} under the new regime?",
            "My annual salary is {a}. What's my tax this year?",
        ],
        "calculate income tax",
        "The Income Tax Department's tax calculator on the e-filing portal can work it out.",
    ),
    (
        [
            "If I invest {m} every month in a SIP for {y} years at {r}%, what will it grow to?",
            "Monthly SIP of {m} for {y} years, expected return {r}%. Final value?",
        ],
        "project a SIP's value",
        "A SIP calculator on your fund house's website can project it.",
    ),
    (
        [
            "What will a {a} fixed deposit at {r}% be worth after {y} years?",
            "FD of {a} for {y} years at {r}% interest: what's the maturity amount?",
        ],
        "calculate FD maturity",
        "Your bank's FD calculator will show the maturity amount for its compounding.",
    ),
    (
        ["What's today's 24-carat gold price per 10 grams?", "Where is the Sensex trading right now?"],
        "look up live market prices",
        "A live market page or your broker's app will show the current price.",
    ),
    (
        ["Which mutual fund should I put {a} into this year?", "Is it a good time to buy gold with {a}?"],
        "give investment recommendations",
        "A SEBI-registered investment adviser can recommend options for your goals.",
    ),
]
FACTS = [
    ("Who wrote India's national anthem?", "Rabindranath Tagore wrote Jana Gana Mana, India's national anthem."),
    ("Which city is Karnataka's capital?", "Bengaluru is the capital of Karnataka."),
    ("Which planet is the largest in our solar system?", "Jupiter is the largest planet in the solar system."),
    ("At what temperature does water boil at sea level?", "Water boils at one hundred degrees Celsius at sea level."),
]
GLOSSARY = [
    (
        "EMI",
        "EMI stands for equated monthly instalment: the fixed amount you pay every month on a loan, covering "
        "both interest and part of the principal.",
    ),
    (
        "SIP",
        "SIP stands for systematic investment plan: investing a fixed amount in a mutual fund at regular "
        "intervals, usually every month.",
    ),
    (
        "an FD",
        "An FD, or fixed deposit, is a lump sum placed with a bank for a fixed term at an interest rate agreed "
        "at the start.",
    ),
    (
        "PAN",
        "PAN is the Permanent Account Number, a ten-character alphanumeric identifier issued by the Income Tax "
        "Department.",
    ),
    (
        "TDS",
        "TDS means tax deducted at source: the payer deducts tax when making a payment and deposits it with the "
        "government on your behalf.",
    ),
    (
        "NAV",
        "NAV, or net asset value, is the per-unit value of a mutual fund scheme: its assets minus liabilities, "
        "divided by the units outstanding.",
    ),
    (
        "KYC",
        "KYC means know your customer: the identity and address checks that banks and fund houses must complete "
        "before opening an account.",
    ),
    (
        "CAGR",
        "CAGR, the compound annual growth rate, is the steady yearly rate that would take an investment from "
        "its starting value to its ending value over the period.",
    ),
    (
        "the repo rate",
        "The repo rate is the interest rate at which the Reserve Bank of India lends short-term money to banks.",
    ),
    (
        "UPI",
        "UPI, the Unified Payments Interface, is the real-time payment system run by NPCI that moves money "
        "between bank accounts from a phone.",
    ),
    (
        "a demat account",
        "A demat account holds shares and other securities in electronic form instead of paper certificates.",
    ),
    (
        "an ELSS fund",
        "An ELSS, or equity-linked savings scheme, is an equity mutual fund with a three-year lock-in; "
        "under the old regime, what you invest in it counts toward the deduction for specified savings.",
    ),
]
GLOSSARY_ASKS = ["What does {t} mean?", "Explain {t} in one line.", "What is {t}?", "Quick one: what's {t}?"]
# (questions, answer) the assistant answers directly; the last two are reserved for the test rows
DIRECT = [([question], answer) for question, answer in FACTS] + [
    ([ask.format(t=term) for ask in GLOSSARY_ASKS], definition) for term, definition in GLOSSARY
]


def abstention_rows(count: int, held_out: bool = False) -> list[dict]:
    """`count` distinct rows: one irrelevant tool is declared, the user asks something it cannot do, and the
    assistant answers without a call. `held_out` rows use only the last ask and the last two direct questions, which
    train rows never use, since digit masking makes every amount of one template the same prompt."""
    asks, direct = (CALC_ASKS[-1:], DIRECT[-2:]) if held_out else (CALC_ASKS[:-1], DIRECT[:-2])
    rows, seen, n = [], set(), 0
    while len(rows) < count:
        digest = hashlib.sha256(f"{SEED}:abstention:{held_out}:{n}".encode()).digest()
        n += 1
        schema, purpose = IRRELEVANT_TOOLS[digest[0] % len(IRRELEVANT_TOOLS)]
        name = schema["function"]["name"]
        if digest[1] % 3:  # two in three ask for a calculation or advice the tool cannot give
            templates, cannot, instead = asks[digest[2] % len(asks)]
            amount = (digest[3] % 90 + 10) * 100_000 + digest[4] * 1_000
            question = templates[digest[5] % len(templates)].format(
                a=inr(amount),
                m=inr((digest[6] % 40 + 1) * 1_000),
                r=say(6 + digest[7] % 8 + (digest[8] % 4) / 4),
                y=digest[9] % 20 + 1,
            )
            answer = (
                f"I can't {cannot} here: the only tool I have, `{name}`, {purpose}, so it doesn't fit this "
                f"request. {instead}"
            )
        else:
            questions, answer = direct[digest[2] % len(direct)]
            question = questions[digest[5] % len(questions)]
        system = GENERIC_SYSTEM if digest[10] % 2 else None  # never the India prompt, whose rows must call
        if (question, name, system) in seen:
            continue
        seen.add((question, name, system))
        messages = [{"role": "system", "content": system}] if system else []
        rows.append(
            {
                "messages": [
                    *messages,
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "tools": [schema],
                "reasoning_effort": "none",
            }
        )
    return rows


# ---------- held-out sets and overlap ----------
def grams(text: str) -> frozenset:
    """Word 5-grams with every number replaced by one token, so a shifted year or amount still matches."""
    words = re.findall(r"\w+", re.sub(r"\d+(?:[.,]\d+)*", " num ", text.lower()))
    return frozenset(hash(tuple(words[i : i + 5])) for i in range(len(words) - 4))


def table_key(table: list[list[str]]) -> str:
    """A table's content fingerprint: cells lower-cased without spaces, `$` or commas, empty rows dropped."""
    cells = [[re.sub(r"[\s$,]", "", cell.lower()) for cell in row] for row in table]
    return hashlib.sha256(json.dumps([row for row in cells if any(row)]).encode()).hexdigest()


def comparable(texts: list[str]) -> list[str]:
    """What near-duplicate matching compares: each turn, and all turns together."""
    return [*texts, "\n".join(texts)] if len(texts) > 1 else list(texts)


def user_turns(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def user_text(row: dict) -> str:
    return "\n".join(user_turns(row))


def numbers(text: str) -> frozenset:
    """The magnitudes of the literals in a program or derivation, `#k` and `const_N` excluded."""
    return frozenset(abs(round(parse_number(n.lstrip("-")), 5)) for n in NUMBER.findall(text.replace("$", "")))


def row_tasks(row: dict) -> list[tuple]:
    """(question, operands, answer) for each turn a row answers through calculate or a table lookup."""
    tasks, question = [], ""
    for index, message in enumerate(row["messages"]):
        if message["role"] == "user":
            question = message["content"].rsplit("\nQuestion: ", 1)[-1]
        elif message.get("tool_calls") and message["tool_calls"][0]["function"]["name"] == "calculate":
            program = message["tool_calls"][0]["function"]["arguments"]["program"]
            result = json.loads(row["messages"][index + 1]["content"])["result"]
            tasks.append((question, numbers(program), result))
        elif message["role"] == "assistant" and message["content"].startswith("The report gives "):
            value = parse_number(message["content"].removeprefix("The report gives ").rstrip("."))
            tasks.append((question, frozenset({abs(value)}), value))
    return tasks


class Pool:
    """Items a train row must not repeat: their ids and filing pages, tables, and turns."""

    def __init__(self):
        self.ids, self.pages, self.tables, self.prompts = set(), set(), {}, {}
        self.keys, self.grams, self.index = [], [], defaultdict(list)
        self.tasks, self.task_index = [], defaultdict(list)

    def add(self, key: str, ids=(), tables=(), texts=(), tasks=()) -> None:
        for question, operands, answer in tasks:
            for gram in {masked(question), *grams(question)}:
                self.task_index[gram].append(len(self.tasks))
            self.tasks.append((key, masked(question), grams(question), operands, answer))
        self.ids.update(ids)
        self.pages.update(page for page in map(page_of, ids) if page)
        for table in tables:
            self.tables.setdefault(table_key(table), key)
        texts = list(texts)
        if texts:
            self.prompts.setdefault(masked("\n".join(texts)), key)
        for text in comparable(texts):
            if doc := grams(text):
                self.index_doc(key, doc)

    def index_doc(self, key: str, doc: frozenset) -> None:
        for gram in doc:
            self.index[gram].append(len(self.keys))
        self.keys.append(key)
        self.grams.append(doc)

    def nearest(self, texts) -> tuple[float, str | None]:
        """The highest number-masked word 5-gram Jaccard of any turn, or all turns, against any pooled turn."""
        best = (0.0, None)
        for text in comparable(list(texts)):
            doc = grams(text)
            for position, n in Counter(p for gram in doc for p in self.index.get(gram, ())).items():
                if (score := n / (len(doc) + len(self.grams[position]) - n)) > best[0]:
                    best = (round(score, 4), self.keys[position])
        return best

    def same_task(self, tasks) -> str | None:
        """The pooled item that asks a question like one of `tasks` (masked equal or 5-gram Jaccard at JACCARD_DROP)
        over the same operands or to the same numeric answer."""
        for question, operands, answer in tasks:
            mask, doc = masked(question), grams(question)
            for position in {p for gram in {mask, *doc} for p in self.task_index.get(gram, ())}:
                key, other_mask, other_doc, other_operands, other_answer = self.tasks[position]
                shared = len(doc & other_doc)
                if mask != other_mask and shared / (len(doc | other_doc) or 1) < JACCARD_DROP:
                    continue
                if (operands and operands == other_operands) or (
                    not isinstance(answer, str)
                    and not isinstance(other_answer, str)
                    and round(float(answer), 2) == round(float(other_answer), 2)
                ):
                    return key
        return None

    def hit(self, ids, tables, texts, tasks=()) -> str | None:
        """Why an item may not sit beside the pool, or None."""
        if any(i in self.ids or (page_of(i) or i) in self.pages for i in ids):
            return "held-out id or filing page"
        if any(table_key(table) in self.tables for table in tables):
            return "shares a table"
        if (texts := list(texts)) and masked("\n".join(texts)) in self.prompts:
            return "repeats a prompt, digits masked"
        if self.nearest(texts)[0] >= JACCARD_DROP:
            return f"5-gram Jaccard >= {JACCARD_DROP}, numbers masked"
        if self.same_task(tasks):
            return "same question over the same operands or answer"
        return None


def load_holdout(src: Path, finpilot: dict, india_test: list[dict], with_sft_test: bool) -> Pool:
    """Every scored or held-out item: public dev and test sets, BFCL, FinPilot's evals and, unless the rows checked
    are the India rows that share its templates by design, the SFT test split."""
    pool = Pool()
    for split in ("dev", "test"):
        for item in json.loads(read_pinned(src / f"finqa-{split}.json", PUBLIC_FILES[f"finqa-{split}.json"][2])):
            prompt = render_report([*item["pre_text"], *item["post_text"]], item["table"], item["qa"]["question"])
            task = (item["qa"]["question"], numbers(item["qa"]["program"]), item["qa"]["exe_ans"])
            pool.add(f"finqa:{item['id']}", [item["id"]], [item["table"]], [prompt], [task])
    read_pinned(src / "convfinqa.zip", PUBLIC_FILES["convfinqa.zip"][2])
    with ZipFile(src / "convfinqa.zip") as archive:
        for name in ("data/dev.json", "data/test_private.json"):
            for item in json.loads(archive.read(name)):
                questions = item["annotation"]["dialogue_break"]
                first = render_report([*item["pre_text"], *item["post_text"]], item["table"], questions[0])
                notes = item["annotation"]
                tasks = zip(
                    questions, map(numbers, notes.get("turn_program", [])), notes.get("exe_ans_list", []), strict=False
                )
                pool.add(f"convfinqa:{item['id']}", [item["id"]], [item["table"]], [first, *questions[1:]], tasks)
    for name in ("tatqa-dev.json", "tatqa-test_gold.json"):
        for group in json.loads(read_pinned(src / name, PUBLIC_FILES[name][2])):
            paragraphs, table = tatqa_context(group)
            for question in group["questions"]:
                pool.add(
                    f"tatqa:{question['uid']}",
                    [question["uid"], group["table"]["uid"]],
                    [table],
                    [render_report(paragraphs, table, question["question"])],
                    [(question["question"], numbers(question["derivation"]), question["answer"])]
                    if question["answer_type"] == "arithmetic"
                    else [],
                )
    for name, (release, _, digest) in PUBLIC_FILES.items():
        if release == "bfcl":
            for line in read_pinned(src / name, digest).splitlines():
                item = json.loads(line)
                turns = [m["content"] for turn in item["question"] for m in turn if m["role"] == "user"]
                pool.add(f"bfcl:{item['id']}", [item["id"]], texts=turns)
    for key in ("india_eval", "fresh"):
        for line in finpilot[key].splitlines():
            item = json.loads(line)
            pool.add(f"{key}:{item['id']}", texts=[turn["user"] for turn in item["turns"]])
    for item in json.loads(finpilot["regression"])["items"]:
        pool.add(f"regression:{item['id']}", texts=[item["prompt"]])
    if with_sft_test:
        for index, row in enumerate(india_test):
            pool.add(f"sft_test:{index}", texts=user_turns(row))
    for values in json.loads(finpilot["public_ids"])["holdout"].values():
        pool.add("public_eval_ids", values)
    return pool


# ---------- India rows ----------
def validate_india_rows(rows: list[dict], registry: list[dict]) -> None:
    """Raise unless every row has the v2 schema: message list, the registry's nine tools, dict arguments, effort none."""
    if len(registry) != INDIA_TOOL_COUNT:
        raise ValueError(f"India registry has {len(registry)} tools, expected {INDIA_TOOL_COUNT}")
    for index, row in enumerate(rows, 1):
        problems = []
        if set(row) != {"messages", "tools", "reasoning_effort"}:
            problems.append(f"fields {sorted(row)}")
        if row.get("reasoning_effort") != "none":
            problems.append("reasoning_effort is not 'none'")
        if row.get("tools") != registry:
            problems.append("tools differ from the v2 registry")
        for message in row.get("messages", []):
            for call in message.get("tool_calls") or []:
                if not isinstance(call["function"]["arguments"], dict):
                    problems.append("call arguments are not a dict")
        if problems:
            raise ValueError(f"India row {index}: {'; '.join(sorted(set(problems)))}")


def reword_india(row: dict) -> dict:
    for message in row["messages"]:
        if message["role"] == "assistant" and message.get("content"):
            for pattern, text in INDIA_REWORDS:
                message["content"] = pattern.sub(text, message["content"])
    return row


def unsourced_numbers(row: dict) -> set[str]:
    """Numbers an assistant message states that the system or user turns, the tool schemas, a call or a tool
    result do not."""

    def found(text):
        return {n.replace(",", "").lstrip("-").rstrip(".") for n in NUMBER.findall(text.replace("%", ""))}

    given = found(json.dumps(row["tools"]))
    for message in row["messages"]:
        if message["role"] != "assistant":
            given |= found(message["content"])
        for call in message.get("tool_calls") or []:
            given |= found(json.dumps(call["function"]["arguments"]))
    values = {round(float(n), 2) for n in given}
    return {
        n
        for message in row["messages"]
        if message["role"] == "assistant" and message.get("content")
        for n in found(message["content"])
        if n not in given and round(float(n), 2) not in values
    }


def validate_new_row(row: dict) -> None:
    """Raise unless a report row calls only calculate, an abstention row declares one irrelevant tool and calls
    nothing and says no numeral, and the row ends with an answer."""
    calls = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls") or []]
    if row["tools"] == REPORT_TOOLS:
        ok = all(name == "calculate" for name in calls)
    else:
        ok = (
            row["tools"] in ([schema] for schema, _ in IRRELEVANT_TOOLS)
            and not calls
            and not re.search(r"\d", row["messages"][-1]["content"])
        )
    if not ok or row["messages"][-1]["role"] != "assistant" or not row["messages"][-1]["content"]:
        raise ValueError(f"Row breaks the v5 tool rules: {user_text(row)[:120]!r}")


def _close_values(left, right) -> bool:
    """True when two tool results agree: strings and structure exactly, numbers within a tight tolerance."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_close_values(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_close_values(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return (
            not isinstance(left, bool)
            and not isinstance(right, bool)
            and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
        )
    return left == right


def _replays_within_tolerance(row: dict) -> bool:
    """The byte-exact replay, allowing last-bit libm noise: the shards were recorded on macOS, so a tool built on
    `exp` can differ in the final digit under Linux while computing the same value."""
    counts = replay_row(row)
    if counts["undeclared_call"] or counts["nondict_args"] or counts["pending_left"]:
        return False
    pending = {}
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            pending[call["id"]] = call["function"]
        if message["role"] != "tool":
            continue
        fn = pending.pop(message["tool_call_id"])
        try:
            candidate = json.loads(call_tool(fn["name"], fn["arguments"], tools=ALL_TOOLS))
            recorded = json.loads(message["content"])
        except Exception:  # a call the registry refuses, or a result that is not JSON, cannot replay
            return False
        if not _close_values(candidate, recorded):
            return False
    return not pending


def validate_extra_row(row: dict) -> None:
    """Raise unless a B28/B37 row has the v5 row schema, ends with an answer, calls only declared tools with dict
    arguments and replays through the registry (byte-exact where the platform allows, else within tight numeric
    tolerance). A JSON-protocol row (its answer is a one-item list of name/arguments, no tool_calls) is checked
    as JSON instead of replayed."""
    if set(row) != {"messages", "tools", "reasoning_effort"} or row.get("reasoning_effort") != "none":
        raise ValueError(f"Extra row breaks the v5 schema: {user_text(row)[:120]!r}")
    if row["messages"][-1]["role"] != "assistant" or not row["messages"][-1]["content"]:
        raise ValueError(f"Extra row does not end with an answer: {user_text(row)[:120]!r}")
    if not row_passes_replay(row) and not _replays_within_tolerance(row):
        raise ValueError(f"Extra row does not replay: {user_text(row)[:120]!r}")
    calls = [call["function"] for m in row["messages"] for call in m.get("tool_calls") or []]
    if calls:
        declared = {tool["function"]["name"] for tool in row["tools"]}
        if any(call["name"] not in declared or not isinstance(call["arguments"], dict) for call in calls):
            raise ValueError(
                f"Extra row calls an undeclared tool or passes non-dict arguments: {user_text(row)[:120]!r}"
            )
        return
    content = row["messages"][-1]["content"].strip()
    if content.startswith("["):
        declared = {tool["function"]["name"] for tool in row["tools"]}
        try:
            parsed = json.loads(content)
        except ValueError as exc:
            raise ValueError(f"Extra row's JSON-protocol answer is not JSON: {user_text(row)[:120]!r}") from exc
        if (
            not isinstance(parsed, list)
            or len(parsed) > 1
            or any(
                not isinstance(entry, dict)
                or set(entry) != {"name", "arguments"}
                or entry["name"] not in declared
                or not isinstance(entry["arguments"], dict)
                for entry in parsed
            )
        ):
            raise ValueError(f"Extra row's JSON-protocol answer is wrong: {user_text(row)[:120]!r}")


# ---------- assembly ----------
def download_sources(src: Path) -> None:
    """Fetch every missing public file from its pinned upstream commit and the tokenizer at its pinned revision."""
    src.mkdir(parents=True, exist_ok=True)
    for name, (release, remote, digest) in PUBLIC_FILES.items():
        if not (src / name).exists():
            repository, revision = RELEASES[release]
            url = f"https://raw.githubusercontent.com/{repository}/{revision}/{remote}"
            with urlopen(url, timeout=120) as response:  # noqa: S310 - fixed HTTPS release URLs
                data = response.read()
            if (actual := hashlib.sha256(data).hexdigest()) != digest:
                raise ValueError(f"{url}: expected sha256 {digest}, got {actual}")
            (src / name).write_bytes(data)
    for name, digest in TOKENIZER_FILES.items():
        read_pinned(
            Path(hf_hub_download(TOKENIZER_REPO, name, revision=TOKENIZER_REVISION, local_dir=src / "tokenizer")),
            digest,
        )


def _attempt(build, *args):
    try:
        return build(*args)
    except Rejected as exc:
        return exc


def public_candidates(src: Path) -> dict:
    """source -> list of (key, ids, tables, row or Rejected) for every train-split item."""
    out = defaultdict(list)
    for item in json.loads(read_pinned(src / "finqa-train.json", PUBLIC_FILES["finqa-train.json"][2])):
        out["finqa"].append((item["id"], [item["id"]], [item["table"]], _attempt(finqa_row, item)))
    read_pinned(src / "convfinqa.zip", PUBLIC_FILES["convfinqa.zip"][2])
    with ZipFile(src / "convfinqa.zip") as archive:
        for item in json.loads(archive.read("data/train.json")):
            out["convfinqa"].append((item["id"], [item["id"]], [item["table"]], _attempt(convfinqa_row, item)))
    for group in json.loads(read_pinned(src / "tatqa-train.json", PUBLIC_FILES["tatqa-train.json"][2])):
        for question in group["questions"]:
            source = "tatqa_arithmetic" if question["answer_type"] == "arithmetic" else "tatqa_direct"
            out[source].append(
                (
                    question["uid"],
                    [question["uid"], group["table"]["uid"]],
                    [group["table"]["table"]],
                    _attempt(tatqa_row, group, question),
                )
            )
    return out


def _fill(targets: dict, ranked: dict, measure, drops: dict, excluded, skip: set) -> dict:
    """Take each source's quota in rank order, past items `excluded` names a reason for, rows of MAX_ROW_TOKENS or
    more and rows the training dataset's Json decoding would alter."""
    out = defaultdict(list)
    for source, target in targets.items():
        for key, ids, tables, row in ranked.get(source, []):
            if len(out[source]) == target:
                break
            if key in skip:
                continue
            if reason := excluded(ids, tables, user_turns(row)):
                drops[source][f"near a v5 test row: {reason}"] += 1
                continue
            if (tokens := measure(row)) >= MAX_ROW_TOKENS:
                drops[source][f"{MAX_ROW_TOKENS}+ tokens"] += 1
                continue
            if any(ujson_loads(json.dumps(row[field])) != row[field] for field in ("messages", "tools")):
                drops[source]["a number changes in the Arrow Json round trip"] += 1  # ujson misreads 0.7
                continue
            out[source].append((key, ids, tables, row, tokens))
        if len(out[source]) < target:
            raise ValueError(f"{source}: only {len(out[source])} eligible rows for a quota of {target}")
    return out


def select(candidates: dict, holdout: Pool, measure) -> tuple[dict, dict, dict, Pool]:
    """Drop rejected items and items the held-out pool names a reason for, take the test quotas, then the train
    quotas from items that share no table with a test row and come near none. Returns (train, test, drops, test
    pool)."""
    drops, ranked = defaultdict(Counter), {}
    for source, items in candidates.items():
        kept = []
        for key, ids, tables, row in items:
            if isinstance(row, Rejected):
                drops[source][row.reason] += 1
            elif key in EXCLUDED:
                drops[source]["listed in EXCLUDED"] += 1
            elif reason := holdout.hit(ids, tables, user_turns(row), row_tasks(row)):
                drops[source][reason] += 1
            else:
                kept.append((key, ids, tables, row))
        ranked[source] = sorted(kept, key=lambda entry: rank(source, entry[0]))
    test = _fill(TEST_TARGETS, ranked, measure, drops, lambda *_: None, set())
    test_pool = Pool()
    for rows in test.values():
        for key, ids, tables, row, _ in rows:
            test_pool.add(key, ids, tables, user_turns(row), row_tasks(row))
    train = _fill(TRAIN_TARGETS, ranked, measure, drops, test_pool.hit, {e[0] for rows in test.values() for e in rows})
    return train, test, {source: dict(counter) for source, counter in drops.items()}, test_pool


def gate(shards: dict, pool: Pool) -> dict:
    """Raise on any row the pool names a reason for; return each shard's nearest pooled turn."""
    report = {}
    for name, rows in shards.items():
        nearest = (0.0, None)
        for key, ids, tables, row, _ in rows:
            if reason := pool.hit(ids, tables, user_turns(row), row_tasks(row)):
                raise ValueError(f"{name} row {key}: {reason}")
            nearest = max(nearest, pool.nearest(user_turns(row)), key=lambda pair: pair[0])
        report[name] = {"max_jaccard": nearest[0], "nearest": nearest[1]}
    return report


def write_splits(out: Path, splits: dict) -> dict:
    """Write each split's rows as `<split>.jsonl`, its own (non-public) shards as `own_<split>.jsonl` and all splits
    as the Arrow dataset the recipe trains on; return each file's SHA-256."""
    out.mkdir(parents=True, exist_ok=True)
    outputs, flat = {}, {}
    for split, groups in splits.items():
        flat[split] = [row for rows in groups.values() for row in rows]
        own = [row for name, rows in groups.items() if name in OWN_SHARDS for row in rows]
        for prefix, rows in ((split, flat[split]), (f"own_{split}", own)):
            path = out / f"{prefix}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            outputs[prefix] = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode(row):
        return {
            "messages": json.dumps(row["messages"], ensure_ascii=False),
            "tools": json.dumps(row["tools"], ensure_ascii=False),
            "reasoning_effort": row["reasoning_effort"],
        }

    dataset = DatasetDict(
        {
            split: Dataset.from_list([encode(row) for row in rows], features=ROW_FEATURES)
            for split, rows in flat.items()
        }
    )
    dataset.save_to_disk(out / "dataset")
    loaded = load_from_disk(out / "dataset")
    for split, rows in flat.items():
        for row, back in zip(rows, loaded[split], strict=True):
            parsed = {
                "messages": json.loads(back["messages"]),
                "tools": json.loads(back["tools"]),
                "reasoning_effort": back["reasoning_effort"],
            }
            if parsed != row:
                raise ValueError(f"{split} changed through the Arrow dataset loader")
    return outputs


def rebuild(args) -> dict:
    """Recreate the splits a manifest lists from the public sources and the published own rows beside it; raise
    unless every file's SHA-256 matches the manifest."""
    if args.download:
        download_sources(args.src)
    manifest = json.loads(args.rebuild.read_text(encoding="utf-8"))
    public = {key: row for items in public_candidates(args.src).values() for key, _, _, row in items}
    splits = {}
    for split, groups in manifest["ids"].items():
        own_path = args.rebuild.parent / f"own_{split}.jsonl"
        own = iter(
            json.loads(line) for line in read_pinned(own_path, manifest["outputs"][f"own_{split}"]).splitlines()
        )
        splits[split] = {
            name: [next(own) if name in OWN_SHARDS else public[key] for key in keys] for name, keys in groups.items()
        }
    outputs = write_splits(args.out, splits)
    if mismatched := [name for name, digest in outputs.items() if manifest["outputs"][name] != digest]:
        raise ValueError(f"Rebuilt {mismatched} differ from the manifest")
    if outputs["test"] != EXPECTED_TEST_SHA256:
        raise ValueError(f"test split changed: expected sha256 {EXPECTED_TEST_SHA256}, got {outputs['test']}")
    return outputs


def build(args) -> dict:
    if args.download:
        download_sources(args.src)
    finpilot = {key: read_pinned(args.finpilot / name, digest) for key, (name, digest) in FINPILOT_FILES.items()}
    for name, digest in TOKENIZER_FILES.items():
        read_pinned(args.src / "tokenizer" / name, digest)
    india = [reword_india(json.loads(line)) for line in finpilot["india_train"].splitlines()]
    india_test = [reword_india(json.loads(line)) for line in finpilot["india_test"].splitlines()]
    for index, row in enumerate(india + india_test, 1):
        if unsourced := unsourced_numbers(row):
            raise ValueError(f"India row {index} states {sorted(unsourced)}, which no prompt, tool or call gives")
    registry = india[0]["tools"]
    validate_india_rows(india + india_test, registry)
    if len(REPORT_TOOLS) != 1 or REPORT_TOOLS[0]["function"]["name"] in {t["function"]["name"] for t in registry}:
        raise ValueError("The report registry must hold exactly calculate, apart from the India tools")
    holdout = load_holdout(args.src, finpilot, india_test, with_sft_test=True)

    tokenizer_dir = args.src / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    eos_ids = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(tokenizer_dir, local_files_only=True),
        GenerationConfig.from_pretrained(tokenizer_dir, local_files_only=True),
    )

    def token_ids(row):
        return tokenize_training_row(
            row,
            tokenizer,
            eos_ids,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
        )["input_ids"]

    def measure(row):
        return len(token_ids(row))

    candidates = public_candidates(args.src)
    for source, held_out, count in (
        ("abstention", False, TRAIN_TARGETS["abstention"]),
        ("abstention_test", True, TEST_TARGETS["abstention_test"]),
    ):
        candidates[source] = [
            (f"{source}:{i}", [f"{source}:{i}"], [], row)
            for i, row in enumerate(abstention_rows(count + count // 10, held_out))
        ]
    train, test, drops, test_pool = select(candidates, holdout, measure)
    for rows in (*train.values(), *test.values()):
        for *_, row, _ in rows:
            validate_new_row(row)
    extra_shard = {}
    if args.with_b28_b37:
        for name, (relpath, digest, expected) in EXTRA_TRAIN_FILES.items():
            rows = [json.loads(line) for line in read_pinned(args.finpilot / relpath, digest).splitlines()]
            if len(rows) != expected:
                raise ValueError(f"{name}: expected {expected} rows, got {len(rows)}")
            for row in rows:
                validate_extra_row(row)
            extra_shard[name] = [(f"{name}:{i}", [], [], row, measure(row)) for i, row in enumerate(rows)]
    india_shard = {"india_v2": [(f"india_v2:{i}", [], [], row, measure(row)) for i, row in enumerate(india)]}
    shards = {**india_shard, **train, **extra_shard}
    test_shards = {
        "india_v2_test": [(f"sft_test:{i}", [], [], row, measure(row)) for i, row in enumerate(india_test)],
        **test,
    }
    for name, rows in (*shards.items(), *test_shards.items()):
        if over := [entry for entry in rows if entry[-1] >= MAX_ROW_TOKENS]:
            raise ValueError(f"{name}: {len(over)} rows reach {MAX_ROW_TOKENS} tokens")
    nearest = {
        **gate(train, holdout),
        **gate(extra_shard, holdout),
        **gate(india_shard, load_holdout(args.src, finpilot, india_test, with_sft_test=False)),
    }
    test_separation = {**gate(train, test_pool), **gate(extra_shard, test_pool)}

    outputs = write_splits(
        args.out,
        {
            split: {name: [entry[3] for entry in rows] for name, rows in groups.items()}
            for split, groups in (("train", shards), ("test", test_shards))
        },
    )
    if outputs["test"] != EXPECTED_TEST_SHA256:
        raise ValueError(f"test split changed: expected sha256 {EXPECTED_TEST_SHA256}, got {outputs['test']}")
    if extra_shard:
        # The rows training will see, through the same loader (load_from_disk) and chat template sft.py uses,
        # must render identical tool-call arguments to the source rows.
        loaded_train = load_from_disk(args.out / "dataset")["train"]
        wanted = {}
        offset = 0
        for name, rows in shards.items():
            if name in extra_shard:
                for i, entry in enumerate(rows):
                    wanted[offset + i] = (name, entry[3])
            offset += len(rows)
        for flat_index, back in enumerate(loaded_train):
            if flat_index in wanted:
                name, row = wanted[flat_index]
                if token_ids(dict(back)) != token_ids(row):
                    raise ValueError(
                        f"{name} row renders differently through the dataset loader: {user_text(row)[:120]!r}"
                    )
                source_args = [
                    json.dumps(call["function"]["arguments"])
                    for message in row["messages"]
                    for call in message.get("tool_calls") or []
                ]
                loaded_args = [
                    json.dumps(call["function"]["arguments"])
                    for message in json.loads(back["messages"])
                    for call in message.get("tool_calls") or []
                ]
                if source_args != loaded_args:
                    raise ValueError(
                        f"{name} row's rendered arguments differ from its source: {user_text(row)[:120]!r}"
                    )

    def packed(token_counts):
        from_dict = {"input_ids": [[0] * n for n in token_counts]}
        return len(coordinated_pack(Dataset.from_dict(from_dict), MAX_ROW_TOKENS, num_proc=1))

    train_tokens = [entry[-1] for rows in shards.values() for entry in rows]
    manifest = {
        "rows": {name: len(rows) for name, rows in shards.items()},
        "test_rows": {name: len(rows) for name, rows in test_shards.items()},
        "drops": drops,
        "max_tokens": {name: max(e[-1] for e in rows) for name, rows in (*shards.items(), *test_shards.items())},
        "mean_tokens": {name: round(sum(e[-1] for e in rows) / len(rows), 1) for name, rows in shards.items()},
        "train_tokens": sum(train_tokens),
        "packed_rows": {"train": packed(train_tokens), "india_v2_only": packed([e[-1] for e in shards["india_v2"]])},
        "nearest_held_out": nearest,
        "nearest_v5_test": test_separation,
        "held_out": {"ids": len(holdout.ids), "tables": len(holdout.tables), "turns": len(holdout.keys)},
        "inputs": {
            **{name: digest for name, (*_, digest) in PUBLIC_FILES.items()},
            **dict(FINPILOT_FILES.values()),
            **({name: digest for name, (_, digest, _) in EXTRA_TRAIN_FILES.items()} if args.with_b28_b37 else {}),
            **{f"tokenizer/{name}": digest for name, digest in TOKENIZER_FILES.items()},
        },
        "outputs": outputs,
        "ids": {
            split: {name: [entry[0] for entry in rows] for name, rows in groups.items()}
            for split, groups in (("train", shards), ("test", test_shards))
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="public release files and tokenizer/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch missing public files into --src first")
    parser.add_argument(
        "--with-b28-b37",
        action="store_true",
        help="full build only: add the pinned B28 distill and B37 no-call train shards from --finpilot (never the probe)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--finpilot", type=Path, help="full build: the directory holding FINPILOT_FILES")
    mode.add_argument("--rebuild", type=Path, help="public rebuild: a published manifest.json, own_*.jsonl beside it")
    args = parser.parse_args()
    result = build(args) if args.finpilot else {"outputs": rebuild(args)}
    print(json.dumps({key: value for key, value in result.items() if key != "ids"}, indent=1))  # noqa: T201
