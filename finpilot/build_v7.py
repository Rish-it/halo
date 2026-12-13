"""Build the FinPilot SFT v7 continuation dataset from the pinned B48b/v6 baseline.

Addresses N01 measured v6 misses without widening the recipe or touching eval/scorers:
1. Cleans all 36 FinQA/ConvFinQA calculate turns ending in "percentage points." to bare numbers.
2. Restores ConvFinQA (all 554 audited rows x2) & FinQA balance against TAT-QA under REPORT_SYSTEM.
3. Adds 1,600 synthetic zero-overlap BFCL JSON-list rows (parallel, single/multiple, Java/JS, strict []).
4. Keeps India-200 + B28 replay (1,200 rows) as a regression floor.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from finpilot.public_eval import _bfcl_prediction
from finpilot.public_eval_calculate import REPORT_SYSTEM, _answer_text, _numeric_answer

B48B_TRAIN_SHA256 = "c13128b950b9ab75c908d9e1bebbf195098b9ce086809fa1cb633e7b01efb3a1"
B48B_MANIFEST_SHA256 = "3d1328772a0b15394557dd1e7ef1e7135c44f3a731c6b8773e2668178df7ddc7"
EXPECTED_CONTINUATION_SHA256 = "87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f"
EXCLUDED_TATQA_DIRECT_UID = "b4f619c3-8fd8-4a36-82f8-8a0022971c56"

BFCL_JSON_SYSTEM = (
    "Select the tool calls that answer the request. Return only a JSON list with one object per call, "
    'e.g. [{"function_name":{"argument":123}}]. Return [] if none applies. Preserve exact function names.'
)
BFCL_JAVA_JS_SUFFIX = " Encode each argument as a string containing its source-language literal or variable."

PERCENTAGE_POINTS_RE = re.compile(r"\s+percentage points\.?$", re.I)

V7_TARGETS = {
    "convfinqa_replay": 1108,  # 554 audited rows x2
    "finqa_replay": 1000,  # 200 v6 + 800 v5
    "tatqa_replay": 800,  # 400 tatqa_calculate + 250 tatqa_direct + 150 tatqa_scaled_answer
    "bfcl_v7_parallel": 600,
    "bfcl_v7_single_multiple": 400,
    "bfcl_v7_java_js": 300,
    "bfcl_v7_abstention": 300,
    "india_b28_replay": 1200,  # 700 india_v2 + 120 india_lakh + 120 india_monthly_total + 260 b28_distill
}
PACKED_LIMIT = 1600
MAX_EXACT_ROW_REPEATS = 4
SEED = 7071


def stable_key(value: str) -> bytes:
    return hashlib.sha256(f"v7:{value}".encode()).digest()


def _say_number(value: float | int) -> str:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric calculation result")
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    return f"{round(float(value), 5):g}"


def clean_calculate_percentage_points(row: dict) -> int:
    """Rewrite any FinQA/ConvFinQA calculate reply ending in 'percentage points.' to a bare numeric answer.

    Returns the number of turns rewritten and asserts every calculate turn parses back to its tool result.
    """
    msgs = row.get("messages") or []
    rewritten = 0
    for idx, msg in enumerate(msgs):
        if msg.get("role") != "assistant" or idx < 2:
            continue
        prev = msgs[idx - 1]
        if prev.get("role") != "tool" or prev.get("name") != "calculate":
            continue
        tool_out = json.loads(prev["content"])
        result = tool_out.get("result")
        content = msg.get("content", "")
        if isinstance(result, str):
            continue
        if PERCENTAGE_POINTS_RE.search(content.strip()):
            new_content = f"The answer is {_say_number(result)}."
            parsed_val, _ = _numeric_answer(_answer_text(new_content))
            if parsed_val is None or not math.isclose(parsed_val, float(result), rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Cleaned calculate reply {new_content!r} disagrees with tool result {result!r}")
            msg["content"] = new_content
            rewritten += 1
        else:
            parsed_val, is_pct = _numeric_answer(_answer_text(content))
            if parsed_val is None:
                raise ValueError(f"Calculate reply does not parse numerically: {content!r} (tool={result!r})")
            ok = math.isclose(parsed_val, float(result), rel_tol=0.0, abs_tol=1e-5) or (
                is_pct and math.isclose(parsed_val / 100.0, float(result), rel_tol=0.0, abs_tol=1e-5)
            )
            if not ok:
                raise ValueError(f"Calculate reply {content!r} disagrees with tool result {result!r}")
    return rewritten


def _bfcl_system(functions: list[dict], *, java_js: bool = False) -> str:
    prefix = BFCL_JSON_SYSTEM + (BFCL_JAVA_JS_SUFFIX if java_js else "")
    return prefix + "\nTool declarations:\n" + json.dumps(functions, ensure_ascii=False, separators=(",", ":"))


def _make_bfcl_row(functions: list[dict], user_text: str, calls: list[dict], *, java_js: bool = False) -> dict:
    reply = json.dumps(calls, ensure_ascii=False, separators=(",", ":"))
    row = {
        "messages": [
            {"role": "system", "content": _bfcl_system(functions, java_js=java_js)},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": reply},
        ],
        "tools": [],
        "reasoning_effort": "none",
    }
    parsed = _bfcl_prediction({"finish_reason": "stop", "reply": reply})
    if parsed != calls:
        raise ValueError(f"Synthetic BFCL row failed _bfcl_prediction round-trip: {parsed!r} != {calls!r}")
    return row


# ---------- Synthetic non-BFCL tool catalog (100% original domains & names) ----------
PYTHON_TOOLS = [
    {
        "name": "cargo_hub.quote_freight",
        "description": "Estimate freight cost between two depots for a shipment weight.",
        "parameters": {
            "type": "dict",
            "properties": {
                "origin_depot": {"type": "string", "description": "Origin depot code"},
                "dest_depot": {"type": "string", "description": "Destination depot code"},
                "weight_kg": {"type": "float", "description": "Shipment weight in kilograms"},
                "refrigerated": {"type": "boolean", "description": "Whether cold-chain is needed"},
            },
            "required": ["origin_depot", "dest_depot", "weight_kg"],
        },
    },
    {
        "name": "cargo_hub.slot_availability",
        "description": "Check loading dock slots at a depot on a given date.",
        "parameters": {
            "type": "dict",
            "properties": {
                "depot_code": {"type": "string", "description": "Depot code"},
                "date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                "bay_type": {"type": "string", "description": "Bay type: standard or heavy"},
            },
            "required": ["depot_code", "date"],
        },
    },
    {
        "name": "grid_meter.read_tariff",
        "description": "Fetch industrial electricity tariff for a substation zone and billing band.",
        "parameters": {
            "type": "dict",
            "properties": {
                "zone_id": {"type": "string", "description": "Substation zone identifier"},
                "band": {"type": "string", "description": "Tariff band: peak, off_peak, or shoulder"},
                "include_levies": {"type": "boolean", "description": "Include regulatory surcharges"},
            },
            "required": ["zone_id", "band"],
        },
    },
    {
        "name": "grid_meter.load_forecast",
        "description": "Forecast megawatt demand for a substation zone over a horizon in hours.",
        "parameters": {
            "type": "dict",
            "properties": {
                "zone_id": {"type": "string", "description": "Substation zone identifier"},
                "horizon_hours": {"type": "integer", "description": "Forecast window in hours"},
            },
            "required": ["zone_id", "horizon_hours"],
        },
    },
    {
        "name": "agri_probe.moisture_index",
        "description": "Query soil moisture index for a field parcel and depth layer.",
        "parameters": {
            "type": "dict",
            "properties": {
                "parcel_code": {"type": "string", "description": "Farm parcel code"},
                "depth_cm": {"type": "integer", "description": "Sensor depth in centimeters"},
            },
            "required": ["parcel_code", "depth_cm"],
        },
    },
    {
        "name": "agri_probe.irrigation_window",
        "description": "Compute recommended irrigation duration in minutes for a crop block.",
        "parameters": {
            "type": "dict",
            "properties": {
                "parcel_code": {"type": "string", "description": "Farm parcel code"},
                "crop_variety": {"type": "string", "description": "Crop name"},
                "target_mm": {"type": "float", "description": "Target water application in mm"},
            },
            "required": ["parcel_code", "crop_variety", "target_mm"],
        },
    },
    {
        "name": "archive_vault.fetch_manifest",
        "description": "Retrieve archival holdings count for a collection and decade.",
        "parameters": {
            "type": "dict",
            "properties": {
                "collection": {"type": "string", "description": "Archive collection code"},
                "decade": {"type": "integer", "description": "Four-digit starting year of decade"},
                "digitized_only": {"type": "boolean", "description": "Limit to digitized items"},
            },
            "required": ["collection", "decade"],
        },
    },
    {
        "name": "archive_vault.reserve_reading_desk",
        "description": "Reserve a reading desk in a specific archive wing for a date.",
        "parameters": {
            "type": "dict",
            "properties": {
                "wing": {"type": "string", "description": "Reading wing name"},
                "date": {"type": "string", "description": "Reservation date YYYY-MM-DD"},
                "seats": {"type": "integer", "description": "Number of seats"},
            },
            "required": ["wing", "date", "seats"],
        },
    },
    {
        "name": "kiln_ops.batch_thermal_log",
        "description": "Fetch peak temperature and soak duration for a kiln batch.",
        "parameters": {
            "type": "dict",
            "properties": {
                "kiln_id": {"type": "string", "description": "Kiln machine ID"},
                "batch_no": {"type": "integer", "description": "Batch sequence number"},
            },
            "required": ["kiln_id", "batch_no"],
        },
    },
    {
        "name": "kiln_ops.schedule_cooldown",
        "description": "Schedule a controlled kiln cooldown ramp to a target Celsius temperature.",
        "parameters": {
            "type": "dict",
            "properties": {
                "kiln_id": {"type": "string", "description": "Kiln machine ID"},
                "target_celsius": {"type": "integer", "description": "Target cooldown temperature in C"},
                "vent_open": {"type": "boolean", "description": "Open exhaust damper during ramp"},
            },
            "required": ["kiln_id", "target_celsius"],
        },
    },
    {
        "name": "ferry_desk.crossing_status",
        "description": "Check live crossing delay and vessel assignment for a maritime route.",
        "parameters": {
            "type": "dict",
            "properties": {
                "port_from": {"type": "string", "description": "Departure port code"},
                "port_to": {"type": "string", "description": "Arrival port code"},
                "sailing_hour": {"type": "integer", "description": "Scheduled departure hour 0-23"},
            },
            "required": ["port_from", "port_to"],
        },
    },
    {
        "name": "ferry_desk.berth_allocation",
        "description": "Assign a berth number for a vessel class at a terminal.",
        "parameters": {
            "type": "dict",
            "properties": {
                "terminal": {"type": "string", "description": "Terminal code"},
                "vessel_class": {"type": "string", "description": "Vessel class: ropax, cat, or barge"},
                "length_m": {"type": "integer", "description": "Vessel length in meters"},
            },
            "required": ["terminal", "vessel_class", "length_m"],
        },
    },
]

JAVA_TOOLS = [
    {
        "name": "DepotSyncService.reconcileBatches",
        "description": "Reconcile integer batch IDs for a warehouse manifest with retry settings.",
        "parameters": {
            "type": "dict",
            "properties": {
                "manifestFile": {"type": "String", "description": "Manifest filename"},
                "batchIds": {"type": "ArrayList", "items": {"type": "integer"}, "description": "Batch IDs to sync"},
                "retryLimit": {"type": "integer", "description": "Maximum retry count"},
                "strictCheck": {"type": "boolean", "description": "Enable strict checksum mode"},
                "syncMode": {"type": "any", "description": "SyncMode enum constant"},
            },
            "required": ["manifestFile", "batchIds", "retryLimit"],
        },
    },
    {
        "name": "TelemetryPipe.openCursor",
        "description": "Open a cursor on a telemetry channel with scroll mode, timeout, and fetch size.",
        "parameters": {
            "type": "dict",
            "properties": {
                "channelKey": {"type": "String", "description": "Telemetry channel name"},
                "bufferObj": {"type": "any", "description": "Pre-allocated buffer variable"},
                "scrollMode": {"type": "any", "description": "Cursor scroll constant"},
                "timeoutMs": {"type": "long", "description": "Cursor read timeout in milliseconds"},
                "fetchSize": {"type": "integer", "description": "Rows fetched per round trip"},
            },
            "required": ["channelKey", "bufferObj", "scrollMode", "timeoutMs"],
        },
    },
    {
        "name": "ParcelRouter.registerZones",
        "description": "Register active zone labels and threshold weights on a routing table.",
        "parameters": {
            "type": "dict",
            "properties": {
                "tableRef": {"type": "any", "description": "Routing table object variable"},
                "zoneLabels": {"type": "ArrayList", "items": {"type": "String"}, "description": "Zone names"},
                "maxWeight": {"type": "float", "description": "Max parcel weight in kg"},
                "allowOverflow": {"type": "boolean", "description": "Allow overflow spillover"},
            },
            "required": ["tableRef", "zoneLabels", "maxWeight"],
        },
    },
    {
        "name": "VaultIndexer.compactShards",
        "description": "Compact archive shard IDs using a retention policy object and retention days.",
        "parameters": {
            "type": "dict",
            "properties": {
                "clusterPath": {"type": "String", "description": "Shard root path"},
                "shardIds": {"type": "ArrayList", "items": {"type": "long"}, "description": "Long shard identifiers"},
                "policyHandle": {"type": "any", "description": "Retention policy variable"},
                "retainDays": {"type": "integer", "description": "Days to retain snapshots"},
            },
            "required": ["clusterPath", "shardIds", "policyHandle"],
        },
    },
    {
        "name": "GridMeterRegistry.recordReadings",
        "description": "Record an int array of kilowatt readings with a double voltage ratio.",
        "parameters": {
            "type": "dict",
            "properties": {
                "meterCode": {"type": "String", "description": "Substation meter identifier"},
                "samplesKw": {"type": "Array", "items": {"type": "integer"}, "description": "Kilowatt sample array"},
                "voltageRatio": {"type": "double", "description": "Line voltage scaling ratio"},
                "calibrate": {"type": "boolean", "description": "Recalibrate meter offset"},
            },
            "required": ["meterCode", "samplesKw", "voltageRatio"],
        },
    },
    {
        "name": "KilnController.applyProfile",
        "description": "Apply a thermal hold profile with duration in ms, ramp rate, and metadata tags.",
        "parameters": {
            "type": "dict",
            "properties": {
                "furnaceRef": {"type": "any", "description": "Furnace controller variable"},
                "holdDurationMs": {"type": "long", "description": "Thermal hold duration in milliseconds"},
                "rampRate": {"type": "double", "description": "Degrees Celsius per minute ramp rate"},
                "profileTags": {"type": "HashMap", "description": "Key-value thermal profile metadata"},
            },
            "required": ["furnaceRef", "holdDurationMs", "rampRate", "profileTags"],
        },
    },
    {
        "name": "FerrySchedule.publishManifest",
        "description": "Publish maritime dock variables and vessel long IDs to a dispatcher.",
        "parameters": {
            "type": "dict",
            "properties": {
                "routeCode": {"type": "String", "description": "Maritime corridor code"},
                "dockVars": {"type": "Array", "items": {"type": "String"}, "description": "Dock name String array"},
                "vesselIds": {"type": "Array", "items": {"type": "long"}, "description": "Long vessel identifiers"},
                "dispatcherRef": {"type": "any", "description": "Schedule dispatcher variable"},
            },
            "required": ["routeCode", "dockVars", "vesselIds", "dispatcherRef"],
        },
    },
    {
        "name": "AgriProbeHub.configureThresholds",
        "description": "Configure field sensor metadata map, alert float margin, and sampling window.",
        "parameters": {
            "type": "dict",
            "properties": {
                "parcelCode": {"type": "String", "description": "Agricultural parcel code"},
                "metadata": {"type": "HashMap", "description": "String key-value parcel attributes"},
                "alertMargin": {"type": "float", "description": "Moisture alert threshold margin"},
                "sampleWindowMs": {"type": "long", "description": "Polling interval in milliseconds"},
            },
            "required": ["parcelCode", "metadata", "alertMargin", "sampleWindowMs"],
        },
    },
]

JS_TOOLS = [
    {
        "name": "dispatchTransitBanner",
        "description": "Render live transit alerts for listed stop codes using a filter callback.",
        "parameters": {
            "type": "dict",
            "properties": {
                "lineSlug": {"type": "String", "description": "Transit corridor slug"},
                "stopList": {"type": "array", "items": {"type": "String"}, "description": "Stop code array"},
                "delayMins": {"type": "integer", "description": "Delay cutoff in minutes"},
                "predicateFn": {"type": "any", "description": "Filter callback function identifier"},
                "opts": {
                    "type": "dict",
                    "properties": {"sticky": {"type": "Boolean"}, "maxItems": {"type": "integer"}},
                    "description": "Display options object",
                },
            },
            "required": ["lineSlug", "stopList", "delayMins", "predicateFn"],
        },
    },
    {
        "name": "mountMeterChart",
        "description": "Attach a substation load chart to a container node with series data.",
        "parameters": {
            "type": "dict",
            "properties": {
                "containerRef": {"type": "any", "description": "DOM container variable"},
                "seriesData": {"type": "array", "items": {"type": "integer"}, "description": "Hourly MW readings"},
                "scaleFactor": {"type": "float", "description": "Axis multiplier"},
                "autoRefresh": {"type": "Boolean", "description": "Refresh chart automatically"},
                "themeName": {"type": "String", "description": "Palette identifier"},
            },
            "required": ["containerRef", "seriesData", "scaleFactor", "autoRefresh"],
        },
    },
    {
        "name": "bindKilnWatchers",
        "description": "Subscribe alert handlers to a kiln telemetry stream.",
        "parameters": {
            "type": "dict",
            "properties": {
                "streamVar": {"type": "any", "description": "Telemetry stream variable"},
                "sensorIds": {"type": "array", "items": {"type": "String"}, "description": "Sensor identifiers"},
                "onSpike": {"type": "any", "description": "Spike handler function identifier"},
                "config": {
                    "type": "dict",
                    "properties": {"debounceMs": {"type": "integer"}, "verbose": {"type": "Boolean"}},
                    "description": "Watcher options",
                },
            },
            "required": ["streamVar", "sensorIds", "onSpike"],
        },
    },
    {
        "name": "calibrateSoilSensors",
        "description": "Apply floating-point calibration offsets to field moisture probes.",
        "parameters": {
            "type": "dict",
            "properties": {
                "parcelId": {"type": "String", "description": "Field parcel identifier"},
                "offsetsMm": {"type": "array", "items": {"type": "float"}, "description": "Probe offsets in mm"},
                "dryRun": {"type": "Boolean", "description": "Simulate without writing firmware"},
                "gainFactor": {"type": "float", "description": "Sensor amplifier gain"},
            },
            "required": ["parcelId", "offsetsMm", "dryRun", "gainFactor"],
        },
    },
    {
        "name": "scheduleFerrySync",
        "description": "Schedule maritime timetable sync polling with request options and callback.",
        "parameters": {
            "type": "dict",
            "properties": {
                "terminalCode": {"type": "String", "description": "Ferry terminal code"},
                "pollIntervalSec": {"type": "integer", "description": "Polling interval in seconds"},
                "retryOnTimeout": {"type": "Boolean", "description": "Retry failed timetable fetches"},
                "headers": {
                    "type": "dict",
                    "properties": {
                        "region": {"type": "String"},
                        "maxRetries": {"type": "integer"},
                        "compress": {"type": "Boolean"},
                    },
                    "description": "Sync transport headers",
                },
                "onComplete": {"type": "any", "description": "Completion callback identifier"},
            },
            "required": ["terminalCode", "pollIntervalSec", "retryOnTimeout", "onComplete"],
        },
    },
    {
        "name": "renderArchiveTree",
        "description": "Render an archival collection tree into a DOM root with tag filters.",
        "parameters": {
            "type": "dict",
            "properties": {
                "rootNode": {"type": "any", "description": "Target DOM root variable"},
                "collectionCode": {"type": "String", "description": "Archive collection code"},
                "branchTags": {"type": "array", "items": {"type": "String"}, "description": "Included branch tags"},
                "maxDepth": {"type": "integer", "description": "Maximum tree expansion depth"},
                "expandAll": {"type": "Boolean", "description": "Expand every folder on mount"},
            },
            "required": ["rootNode", "collectionCode", "branchTags", "maxDepth", "expandAll"],
        },
    },
]


def _pick_distractors(rng: random.Random, exclude: set[str], k: int) -> list[dict]:
    pool = [t for t in PYTHON_TOOLS if t["name"] not in exclude]
    return rng.sample(pool, min(k, len(pool)))


def _canonical_row(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _java_types_covered() -> list[str]:
    return sorted({prop["type"] for tool in JAVA_TOOLS for prop in tool["parameters"]["properties"].values()})


def _js_types_covered() -> list[str]:
    return sorted({prop["type"] for tool in JS_TOOLS for prop in tool["parameters"]["properties"].values()})


def generate_bfcl_v7_rows_with_gold(
    seed: int = SEED,
) -> tuple[dict[str, list[tuple[str, dict]]], dict[str, dict[str, dict]]]:
    """Generate 1,600 unique synthetic BFCL JSON-list rows plus independent typed gold for all 300 Java/JS rows."""
    rng = random.Random(seed)
    depots = [
        "DEP-W1",
        "DEP-E4",
        "DEP-N2",
        "DEP-S7",
        "DEP-C9",
        "DEP-M3",
        "DEP-K5",
        "DEP-R8",
        "DEP-T6",
        "DEP-B2",
        "DEP-H4",
        "DEP-L9",
    ]
    zones = [
        "Z-ALPHA",
        "Z-BETA",
        "Z-GAMMA",
        "Z-DELTA",
        "Z-OMEGA",
        "Z-SIGMA",
        "Z-THETA",
        "Z-KAPPA",
        "Z-LAMBDA",
        "Z-ORION",
        "Z-NOVA",
        "Z-VEGA",
        "Z-LYRA",
        "Z-DRACO",
        "Z-CYGNUS",
        "Z-CETUS",
        "Z-AQUILA",
        "Z-HYDRA",
    ]
    parcels = [
        "P-104",
        "P-208",
        "P-312",
        "P-419",
        "P-527",
        "P-631",
        "P-745",
        "P-853",
        "P-912",
        "P-968",
        "P-1024",
        "P-1140",
    ]
    kilns = [
        "KILN-01",
        "KILN-02",
        "KILN-04",
        "KILN-07",
        "KILN-09",
        "KILN-11",
        "KILN-14",
        "KILN-18",
        "KILN-21",
        "KILN-25",
    ]
    ports = [
        "PRT-A",
        "PRT-B",
        "PRT-C",
        "PRT-D",
        "PRT-E",
        "PRT-F",
        "PRT-G",
        "PRT-H",
        "PRT-J",
        "PRT-K",
    ]
    wings = ["North Wing", "East Annex", "Rare Folios", "Map Room", "South Gallery", "West Reading Room"]
    collections = ["MARITIME", "RAILWAY", "BOTANY", "CARTOGRAPHY", "TEXTILES", "METALLURGY", "OPTICS", "GEOLOGY"]
    crops = ["millet", "barley", "clover", "sorghum", "flax", "oats", "rye", "buckwheat"]
    bands = ["peak", "off_peak", "shoulder"]
    dates = [
        "2026-04-12",
        "2026-04-28",
        "2026-05-03",
        "2026-05-19",
        "2026-06-18",
        "2026-06-30",
        "2026-07-22",
        "2026-08-09",
        "2026-08-25",
        "2026-09-14",
        "2026-10-05",
        "2026-11-11",
    ]

    out: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    java_js_gold: dict[str, dict[str, dict]] = {}
    by_name = {t["name"]: t for t in PYTHON_TOOLS}
    seen_rows: set[str] = set()
    seen_user_reply: set[tuple[str, str]] = set()

    def _register_unique(row: dict) -> bool:
        canon = _canonical_row(row)
        ur = (row["messages"][1]["content"], row["messages"][-1]["content"])
        if canon in seen_rows or ur in seen_user_reply:
            return False
        seen_rows.add(canon)
        seen_user_reply.add(ur)
        return True

    # 1. Parallel & parallel_multiple (600 rows: 200 Cartesian 2x2, 200 multi-entity 2-3 calls, 200 parallel_multiple)
    for i in range(600):
        mode = i % 3
        for _attempt in range(64):
            if mode == 0:
                variant = (i // 3) % 4
                if variant == 0:
                    z1, z2 = rng.sample(zones, 2)
                    b1, b2 = rng.sample(bands, 2)
                    fn = by_name["grid_meter.read_tariff"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    calls = [{fn["name"]: {"zone_id": z, "band": b}} for z in (z1, z2) for b in (b1, b2)]
                    q = (
                        f"Look up the electricity tariff for both substations {z1} and {z2} across both the "
                        f"{b1} and {b2} billing bands (all four combinations)."
                    )
                elif variant == 1:
                    p1, p2 = rng.sample(parcels, 2)
                    d1, d2 = sorted(rng.sample([10, 15, 20, 25, 30, 40, 45, 55, 60], 2))
                    fn = by_name["agri_probe.moisture_index"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    calls = [{fn["name"]: {"parcel_code": p, "depth_cm": d}} for p in (p1, p2) for d in (d1, d2)]
                    q = (
                        f"Check the soil moisture index for parcels {p1} and {p2} at both {d1} cm and {d2} cm "
                        f"sensor depths."
                    )
                elif variant == 2:
                    dp1, dp2 = rng.sample(depots, 2)
                    dt1, dt2 = rng.sample(dates, 2)
                    fn = by_name["cargo_hub.slot_availability"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    calls = [{fn["name"]: {"depot_code": dp, "date": dt}} for dp in (dp1, dp2) for dt in (dt1, dt2)]
                    q = f"Check loading dock availability at depots {dp1} and {dp2} on both {dt1} and {dt2}."
                else:
                    k1, k2 = rng.sample(kilns, 2)
                    n1, n2 = rng.sample(range(101, 299), 2)
                    fn = by_name["kiln_ops.batch_thermal_log"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    calls = [{fn["name"]: {"kiln_id": k, "batch_no": n}} for k in (k1, k2) for n in (n1, n2)]
                    q = f"Pull the thermal logs for kilns {k1} and {k2} for both batch {n1} and batch {n2}."
            elif mode == 1:
                n_calls = 2 if (i // 3) % 2 == 0 else 3
                variant = (i // 6) % 3
                if variant == 0:
                    fn = by_name["cargo_hub.quote_freight"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    pairs = [rng.sample(depots, 2) for _ in range(n_calls)]
                    weights = [round(rng.uniform(45.0, 820.0), 1) for _ in range(n_calls)]
                    calls = [
                        {fn["name"]: {"origin_depot": o, "dest_depot": d, "weight_kg": w}}
                        for (o, d), w in zip(pairs, weights, strict=True)
                    ]
                    parts = [f"{w} kg from {o} to {d}" for (o, d), w in zip(pairs, weights, strict=True)]
                    q = "Quote freight costs for these shipments: " + "; ".join(parts) + "."
                elif variant == 1:
                    fn = by_name["grid_meter.load_forecast"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    zs = rng.sample(zones, n_calls)
                    hrs = [rng.choice([4, 6, 8, 12, 18, 24, 36, 48, 72]) for _ in range(n_calls)]
                    calls = [{fn["name"]: {"zone_id": z, "horizon_hours": h}} for z, h in zip(zs, hrs, strict=True)]
                    parts = [f"{z} over {h} hours" for z, h in zip(zs, hrs, strict=True)]
                    q = "Run megawatt demand forecasts for " + ", and ".join(parts) + "."
                else:
                    fn = by_name["archive_vault.fetch_manifest"]
                    funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(0, 2))]
                    rng.shuffle(funcs)
                    cs = rng.sample(collections, n_calls)
                    decs = [
                        rng.choice([1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000])
                        for _ in range(n_calls)
                    ]
                    calls = [{fn["name"]: {"collection": c, "decade": dec}} for c, dec in zip(cs, decs, strict=True)]
                    parts = [f"{c} ({dec}s)" for c, dec in zip(cs, decs, strict=True)]
                    q = "Get archival holdings manifests for " + ", ".join(parts) + "."
            else:
                variant = (i // 3) % 3
                if variant == 0:
                    f1, f2 = by_name["grid_meter.read_tariff"], by_name["grid_meter.load_forecast"]
                    z1, z2 = rng.sample(zones, 2)
                    band = rng.choice(bands)
                    hrs = rng.choice([6, 12, 18, 24, 36, 48, 72])
                    funcs = [f1, f2, *_pick_distractors(rng, {f1["name"], f2["name"]}, 2)]
                    rng.shuffle(funcs)
                    calls = [
                        {f1["name"]: {"zone_id": z1, "band": band}},
                        {f2["name"]: {"zone_id": z2, "horizon_hours": hrs}},
                    ]
                    q = f"Get the {band} electricity tariff for {z1}, and forecast {hrs}-hour demand for {z2}."
                elif variant == 1:
                    f1, f2 = by_name["agri_probe.moisture_index"], by_name["agri_probe.irrigation_window"]
                    p1, p2 = rng.sample(parcels, 2)
                    depth = rng.choice([10, 15, 25, 30, 45, 60])
                    crop = rng.choice(crops)
                    mm = round(rng.uniform(8.0, 28.0), 1)
                    funcs = [f1, f2, *_pick_distractors(rng, {f1["name"], f2["name"]}, 2)]
                    rng.shuffle(funcs)
                    calls = [
                        {f1["name"]: {"parcel_code": p1, "depth_cm": depth}},
                        {f2["name"]: {"parcel_code": p2, "crop_variety": crop, "target_mm": mm}},
                    ]
                    q = (
                        f"Read soil moisture at {depth} cm in parcel {p1}, and compute the irrigation window for "
                        f"{crop} in parcel {p2} targeting {mm} mm."
                    )
                else:
                    f1, f2 = by_name["ferry_desk.crossing_status"], by_name["ferry_desk.berth_allocation"]
                    pf, pt = rng.sample(ports, 2)
                    hr = rng.choice([6, 7, 9, 10, 13, 14, 17, 18, 20, 21])
                    vclass = rng.choice(["ropax", "cat", "barge"])
                    length = rng.choice([38, 45, 64, 72, 95, 110, 130, 148])
                    funcs = [f1, f2, *_pick_distractors(rng, {f1["name"], f2["name"]}, 2)]
                    rng.shuffle(funcs)
                    calls = [
                        {f1["name"]: {"port_from": pf, "port_to": pt, "sailing_hour": hr}},
                        {f2["name"]: {"terminal": pt, "vessel_class": vclass, "length_m": length}},
                    ]
                    q = (
                        f"Check the {hr}:00 ferry crossing from {pf} to {pt}, and allocate a berth at {pt} for a "
                        f"{length}-meter {vclass} vessel."
                    )
            row = _make_bfcl_row(funcs, q, calls)
            if _register_unique(row):
                out["bfcl_v7_parallel"].append((f"bfcl_v7_parallel_{i}", row))
                break
        else:
            raise RuntimeError(f"Failed to sample unique bfcl_v7_parallel row {i}")

    # 2. Single & multiple tool calls (400 rows: 1-5 declared tools, clean Python types, optional args only when asked)
    for i in range(400):
        fn = PYTHON_TOOLS[i % len(PYTHON_TOOLS)]
        name = fn["name"]
        include_opt = i % 3 == 0
        for _attempt in range(64):
            n_dist = 0 if i % 4 == 0 else rng.randint(1, 4)
            funcs = [fn, *_pick_distractors(rng, {fn["name"]}, n_dist)]
            rng.shuffle(funcs)
            if name == "cargo_hub.quote_freight":
                o, d = rng.sample(depots, 2)
                w = round(rng.uniform(12.5, 950.0), 1)
                args = {"origin_depot": o, "dest_depot": d, "weight_kg": w}
                if include_opt:
                    args["refrigerated"] = True
                    q = f"Quote a refrigerated freight shipment of {w} kg from {o} to {d}."
                else:
                    q = f"Estimate freight cost for a {w} kg parcel from {o} to {d}."
            elif name == "cargo_hub.slot_availability":
                dp, dt = rng.choice(depots), rng.choice(dates)
                args = {"depot_code": dp, "date": dt}
                if include_opt:
                    btype = rng.choice(["heavy", "standard"])
                    args["bay_type"] = btype
                    q = f"Check {btype} loading bay availability at {dp} on {dt}."
                else:
                    q = f"Are loading dock slots open at {dp} on {dt}?"
            elif name == "grid_meter.read_tariff":
                z, b = rng.choice(zones), rng.choice(bands)
                args = {"zone_id": z, "band": b}
                if include_opt:
                    lev = rng.choice([True, False])
                    args["include_levies"] = lev
                    suffix = "including regulatory levies" if lev else "excluding regulatory levies"
                    q = f"Fetch the {b} power tariff for substation {z}, {suffix}."
                else:
                    q = f"What is the {b} electricity tariff for zone {z}?"
            elif name == "grid_meter.load_forecast":
                z, h = rng.choice(zones), rng.choice([4, 6, 8, 12, 16, 24, 36, 48, 60, 72, 96])
                args = {"zone_id": z, "horizon_hours": h}
                q = f"Forecast megawatt load for substation {z} over the next {h} hours."
            elif name == "agri_probe.moisture_index":
                p, dep = rng.choice(parcels), rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75])
                args = {"parcel_code": p, "depth_cm": dep}
                q = f"Retrieve the soil moisture index for parcel {p} at {dep} cm depth."
            elif name == "agri_probe.irrigation_window":
                p, c, mm = rng.choice(parcels), rng.choice(crops), round(rng.uniform(6.0, 32.0), 1)
                args = {"parcel_code": p, "crop_variety": c, "target_mm": mm}
                q = f"How long should we irrigate {c} on parcel {p} to deliver {mm} mm of water?"
            elif name == "archive_vault.fetch_manifest":
                col, dec = (
                    rng.choice(collections),
                    rng.choice([1890, 1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010]),
                )
                args = {"collection": col, "decade": dec}
                if include_opt:
                    args["digitized_only"] = True
                    q = f"How many digitized items are in the {col} archive collection for the {dec}s?"
                else:
                    q = f"Fetch the holdings count for the {col} collection from the {dec}s."
            elif name == "archive_vault.reserve_reading_desk":
                w, dt, s = rng.choice(wings), rng.choice(dates), rng.randint(1, 8)
                args = {"wing": w, "date": dt, "seats": s}
                q = f"Reserve {s} reading desk seat(s) in the {w} for {dt}."
            elif name == "kiln_ops.batch_thermal_log":
                k, bno = rng.choice(kilns), rng.randint(200, 999)
                args = {"kiln_id": k, "batch_no": bno}
                q = f"Show the peak temperature and soak time for {k} batch {bno}."
            elif name == "kiln_ops.schedule_cooldown":
                k, tc = rng.choice(kilns), rng.choice([60, 80, 100, 120, 140, 160, 185, 210, 240])
                args = {"kiln_id": k, "target_celsius": tc}
                if include_opt:
                    vent = rng.choice([True, False])
                    args["vent_open"] = vent
                    state = "open" if vent else "closed"
                    q = f"Schedule a cooldown on {k} down to {tc} C with the exhaust damper {state}."
                else:
                    q = f"Schedule a controlled cooldown ramp on {k} to {tc} C."
            elif name == "ferry_desk.crossing_status":
                pf, pt = rng.sample(ports, 2)
                args = {"port_from": pf, "port_to": pt}
                if include_opt:
                    hr = rng.choice([5, 6, 8, 9, 11, 13, 15, 17, 19, 20, 22])
                    args["sailing_hour"] = hr
                    q = f"Check crossing status for the {hr}:00 sailing from {pf} to {pt}."
                else:
                    q = f"Check live ferry crossing delays from {pf} to {pt}."
            else:
                pt, vc, lm = (
                    rng.choice(ports),
                    rng.choice(["ropax", "cat", "barge"]),
                    rng.choice([32, 38, 48, 64, 78, 95, 112, 130, 155]),
                )
                args = {"terminal": pt, "vessel_class": vc, "length_m": lm}
                q = f"Assign a berth at terminal {pt} for a {lm}-meter {vc}."
            row = _make_bfcl_row(funcs, q, [{name: args}])
            if _register_unique(row):
                out["bfcl_v7_single_multiple"].append((f"bfcl_v7_sm_{i}", row))
                break
        else:
            raise RuntimeError(f"Failed to sample unique bfcl_v7_single_multiple row {i} ({name})")

    # 3. Java (200 rows, 8 schemas) & JavaScript (100 rows, 6 schemas) with exact bfcl-eval literals + independent gold
    dock_var_pool = [
        "northDock",
        "eastDock",
        "southDock",
        "westDock",
        "outerPier",
        "innerSlip",
        "cargoQuay",
        "ferrySlip",
    ]
    zone_label_pool = ["NORTH_A", "EAST_B", "SOUTH_C", "WEST_D", "CORE_E", "RING_F", "HUB_G", "PORT_H"]
    soil_types = ["loam", "clay", "silt", "peat", "sandy", "chalk"]
    regions = ["north", "south", "east", "west", "coastal", "upland"]

    for i in range(200):
        fn = JAVA_TOOLS[i % len(JAVA_TOOLS)]
        name = fn["name"]
        key = f"bfcl_v7_java_{i}"
        for _attempt in range(64):
            args: dict[str, str] = {}
            gold: dict[str, object] = {}
            if name == "DepotSyncService.reconcileBatches":
                fname = f"depot-map-{100 + i}.yml"
                ids = [100 + i * 3 + k * 7 for k in range(3)]
                retries = rng.randint(1, 6)
                args = {
                    "manifestFile": fname,
                    "batchIds": f"new ArrayList<>(Arrays.asList({', '.join(map(str, ids))}))",
                    "retryLimit": str(retries),
                }
                gold = {"manifestFile": fname, "batchIds": ids, "retryLimit": retries}
                if i % 2 == 0:
                    strict = rng.choice([True, False])
                    mode_const = rng.choice(["SyncMode.INCREMENTAL", "SyncMode.FULL_REBUILD", "SyncMode.VERIFY_ONLY"])
                    args["strictCheck"] = "true" if strict else "false"
                    args["syncMode"] = mode_const
                    gold["strictCheck"] = strict
                    gold["syncMode"] = mode_const
                    strict_txt = "enabled" if strict else "disabled"
                    q = (
                        f"In Java, reconcile batch IDs {ids} for manifest file '{fname}' with up to {retries} retries, "
                        f"strict checksum {strict_txt}, using constant `{mode_const}`."
                    )
                else:
                    q = f"In Java, reconcile batch IDs {ids} for manifest file '{fname}' with retry limit {retries}."
            elif name == "TelemetryPipe.openCursor":
                ch = f"pipe.zone.{i + 1}.{rng.choice(['alpha', 'beta', 'gamma', 'delta'])}"
                buf = rng.choice(["frameBuf", "ringBuffer", "ingestBuffer", "telemetryBuf"])
                scroll = rng.choice(
                    ["CursorMode.SCROLL_INSENSITIVE", "CursorMode.FORWARD_ONLY", "CursorMode.SCROLL_SENSITIVE"]
                )
                timeout = rng.choice([2500, 5000, 7500, 10000, 15000, 30000]) + i * 10
                args = {
                    "channelKey": ch,
                    "bufferObj": buf,
                    "scrollMode": scroll,
                    "timeoutMs": f"{timeout}L",
                }
                gold = {"channelKey": ch, "bufferObj": buf, "scrollMode": scroll, "timeoutMs": timeout}
                if i % 2 == 0:
                    fs = rng.choice([64, 128, 256, 512, 1024])
                    args["fetchSize"] = str(fs)
                    gold["fetchSize"] = fs
                    q = (
                        f"In Java, open a telemetry cursor on channel '{ch}' using buffer variable `{buf}`, scroll "
                        f"constant `{scroll}`, timeout {timeout}L ms, and fetch size {fs}."
                    )
                else:
                    q = (
                        f"In Java, open a telemetry cursor on channel '{ch}' with buffer `{buf}`, scroll mode "
                        f"`{scroll}`, and a {timeout}L ms timeout."
                    )
            elif name == "ParcelRouter.registerZones":
                tref = rng.choice(["activeRouter", "regionalTable", "dispatchTable", "freightRouter"])
                zs = rng.sample(zone_label_pool, 3)
                mw = round(rng.uniform(15.0, 95.0), 1)
                z_java = ", ".join(f'"{z}"' for z in zs)
                args = {
                    "tableRef": tref,
                    "zoneLabels": f"new ArrayList<>(Arrays.asList({z_java}))",
                    "maxWeight": f"{mw}f",
                }
                gold = {"tableRef": tref, "zoneLabels": zs, "maxWeight": mw}
                if i % 2 == 0:
                    overflow = rng.choice([True, False])
                    args["allowOverflow"] = "true" if overflow else "false"
                    gold["allowOverflow"] = overflow
                    ov_txt = "enabled" if overflow else "disabled"
                    q = (
                        f"Register zones {zs} on Java routing table `{tref}` with float max weight {mw} kg and "
                        f"overflow {ov_txt}."
                    )
                else:
                    q = f"Register zones {zs} on Java routing table `{tref}` with float max parcel weight {mw} kg."
            elif name == "VaultIndexer.compactShards":
                cpath = f"/var/archive/cluster-{i + 1}"
                sids = [100000 + i * 100 + k * 13 for k in range(3)]
                ph = rng.choice(["coldPolicy", "tierOnePolicy", "auditRetention", "glacialPolicy"])
                sids_java = ", ".join(f"{s}L" for s in sids)
                args = {
                    "clusterPath": cpath,
                    "shardIds": f"new ArrayList<>(Arrays.asList({sids_java}))",
                    "policyHandle": ph,
                }
                gold = {"clusterPath": cpath, "shardIds": sids, "policyHandle": ph}
                if i % 2 == 0:
                    rd = rng.choice([30, 45, 60, 90, 120, 180])
                    args["retainDays"] = str(rd)
                    gold["retainDays"] = rd
                    q = (
                        f"In Java, compact long shard IDs {sids} under '{cpath}' using policy `{ph}` and retaining "
                        f"snapshots for {rd} days."
                    )
                else:
                    q = f"In Java, compact long shard IDs {sids} under path '{cpath}' with policy variable `{ph}`."
            elif name == "GridMeterRegistry.recordReadings":
                mcode = f"MTR-{rng.choice(zones)}-{10 + i}"
                kws = [rng.randint(40, 480) for _ in range(3)]
                vratio = round(rng.uniform(0.85, 1.35), 3)
                args = {
                    "meterCode": mcode,
                    "samplesKw": f"new int[]{{{', '.join(map(str, kws))}}}",
                    "voltageRatio": str(vratio),
                }
                gold = {"meterCode": mcode, "samplesKw": kws, "voltageRatio": vratio}
                if i % 2 == 0:
                    cal = rng.choice([True, False])
                    args["calibrate"] = "true" if cal else "false"
                    gold["calibrate"] = cal
                    cal_txt = "with recalibration" if cal else "without recalibration"
                    q = (
                        f"In Java, record kilowatt array {kws} for meter '{mcode}' at double voltage ratio "
                        f"{vratio} {cal_txt}."
                    )
                else:
                    q = f"In Java, record kilowatt int array {kws} for meter '{mcode}' with voltage ratio {vratio}."
            elif name == "KilnController.applyProfile":
                fref = rng.choice(["primaryKiln", "tunnelFurnace", "batchOven", "ceramicUnit"])
                dur = rng.choice([30000, 60000, 90000, 120000, 180000]) + i * 50
                rr = round(rng.uniform(1.25, 6.75), 2)
                tzone = rng.choice(["upper", "middle", "lower", "hearth"])
                mtemp = rng.choice([780, 840, 910, 960, 1020])
                vent = rng.choice([True, False])
                vent_lit = "true" if vent else "false"
                args = {
                    "furnaceRef": fref,
                    "holdDurationMs": f"{dur}L",
                    "rampRate": str(rr),
                    "profileTags": (
                        f'new HashMap<String, Object>() {{{{ put("zone", "{tzone}"); '
                        f'put("maxTemp", {mtemp}); put("vent", {vent_lit}); }}}}'
                    ),
                }
                gold = {
                    "furnaceRef": fref,
                    "holdDurationMs": dur,
                    "rampRate": rr,
                    "profileTags": {"zone": tzone, "maxTemp": mtemp, "vent": vent},
                }
                q = (
                    f"In Java, apply a thermal profile on `{fref}` with hold duration {dur} ms (long), double ramp "
                    f"rate {rr} C/min, and HashMap tags zone='{tzone}', maxTemp={mtemp}, vent={vent_lit}."
                )
            elif name == "FerrySchedule.publishManifest":
                rcode = f"RTE-{rng.choice(ports)}-{10 + i}"
                dvars = rng.sample(dock_var_pool, 2)
                vids = [500000 + i * 17 + k * 29 for k in range(2)]
                dref = rng.choice(["harborDispatcher", "portControl", "berthScheduler"])
                args = {
                    "routeCode": rcode,
                    "dockVars": f"new String[]{{{', '.join(dvars)}}}",
                    "vesselIds": f"new long[]{{{', '.join(f'{v}L' for v in vids)}}}",
                    "dispatcherRef": dref,
                }
                gold = {"routeCode": rcode, "dockVars": dvars, "vesselIds": vids, "dispatcherRef": dref}
                q = (
                    f"In Java, publish ferry manifest for route '{rcode}' passing String variables {dvars} in a "
                    f"String[] array, long vessel IDs {vids} in a long[] array, to dispatcher `{dref}`."
                )
            else:
                pcode = f"{rng.choice(parcels)}-SEC{i + 1}"
                soil = rng.choice(soil_types)
                reg = rng.choice(regions)
                am = round(rng.uniform(0.5, 4.5), 2)
                win = rng.choice([15000, 30000, 45000, 60000]) + i * 25
                args = {
                    "parcelCode": pcode,
                    "metadata": f'new HashMap<String, String>() {{{{ put("soil", "{soil}"); put("region", "{reg}"); }}}}',
                    "alertMargin": f"{am}f",
                    "sampleWindowMs": f"{win}L",
                }
                gold = {
                    "parcelCode": pcode,
                    "metadata": {"soil": soil, "region": reg},
                    "alertMargin": am,
                    "sampleWindowMs": win,
                }
                q = (
                    f"In Java, configure sensor thresholds for parcel '{pcode}' with String HashMap soil='{soil}', "
                    f"region='{reg}', float alert margin {am}, and long sample window {win} ms."
                )
            row = _make_bfcl_row([fn], q, [{name: args}], java_js=True)
            if _register_unique(row):
                out["bfcl_v7_java_js"].append((key, row))
                java_js_gold[key] = {name: gold}
                break
        else:
            raise RuntimeError(f"Failed to sample unique Java row {i} ({name})")

    for i in range(100):
        fn = JS_TOOLS[i % len(JS_TOOLS)]
        name = fn["name"]
        key = f"bfcl_v7_js_{i}"
        for _attempt in range(64):
            args = {}
            gold = {}
            if name == "dispatchTransitBanner":
                slug = f"corridor-{i + 1}"
                stops = [f"ST-{10 + i}", f"ST-{40 + i}"]
                mins = rng.choice([5, 8, 10, 12, 15, 20, 25])
                cb = rng.choice(["isPeakWindow", "filterActiveStops", "matchExpressOnly", "checkDelayGate"])
                args = {
                    "lineSlug": slug,
                    "stopList": "[" + ", ".join(f"'{s}'" for s in stops) + "]",
                    "delayMins": str(mins),
                    "predicateFn": cb,
                }
                gold = {"lineSlug": slug, "stopList": stops, "delayMins": mins, "predicateFn": cb}
                if i % 2 == 0:
                    sticky = rng.choice([True, False])
                    mx = rng.choice([3, 5, 8, 10])
                    sticky_lit = "true" if sticky else "false"
                    args["opts"] = f"{{sticky: {sticky_lit}, maxItems: {mx}}}"
                    gold["opts"] = {"sticky": sticky, "maxItems": mx}
                    q = (
                        f"In JavaScript, dispatch transit alerts on '{slug}' for stops {stops} with delay threshold "
                        f"{mins} min, callback `{cb}`, sticky {sticky_lit}, and maxItems {mx}."
                    )
                else:
                    q = (
                        f"In JavaScript, dispatch transit alerts on '{slug}' for stops {stops} with delay threshold "
                        f"{mins} minutes using callback `{cb}`."
                    )
            elif name == "mountMeterChart":
                cref = rng.choice(["chartRoot", "loadPanelEl", "gridCanvas", "meterMountNode"])
                vals = [rng.randint(20, 99) for _ in range(4)]
                sf = round(rng.uniform(0.5, 3.5), 1)
                auto_ref = rng.choice([True, False])
                auto_lit = "true" if auto_ref else "false"
                args = {
                    "containerRef": cref,
                    "seriesData": str(vals),
                    "scaleFactor": str(sf),
                    "autoRefresh": auto_lit,
                }
                gold = {"containerRef": cref, "seriesData": vals, "scaleFactor": sf, "autoRefresh": auto_ref}
                if i % 2 == 0:
                    th = rng.choice(["slate-dark", "amber-light", "cobalt-high"])
                    args["themeName"] = th
                    gold["themeName"] = th
                    q = (
                        f"Mount a JS load chart in DOM node `{cref}` with readings {vals}, scale factor {sf}, "
                        f"autoRefresh {auto_lit}, and theme '{th}'."
                    )
                else:
                    q = (
                        f"Mount a JS load chart in `{cref}` with hourly readings {vals}, scale factor {sf}, "
                        f"and autoRefresh {auto_lit}."
                    )
            elif name == "bindKilnWatchers":
                sv = rng.choice(["kilnStream", "thermalFeed", "ovenBus", "hearthChannel"])
                sids = [f"TH-{i + 1}", f"TH-{50 + i}"]
                cb = rng.choice(["handleOverheat", "alertOperator", "tripBreaker", "logThermalSpike"])
                args = {
                    "streamVar": sv,
                    "sensorIds": "[" + ", ".join(f"'{s}'" for s in sids) + "]",
                    "onSpike": cb,
                }
                gold = {"streamVar": sv, "sensorIds": sids, "onSpike": cb}
                if i % 2 == 0:
                    db = rng.choice([150, 250, 500, 750, 1000])
                    verb = rng.choice([True, False])
                    verb_lit = "true" if verb else "false"
                    args["config"] = f"{{debounceMs: {db}, verbose: {verb_lit}}}"
                    gold["config"] = {"debounceMs": db, "verbose": verb}
                    q = (
                        f"Bind JS kiln watchers on `{sv}` for sensors {sids} with spike handler `{cb}`, "
                        f"debounceMs {db}, and verbose {verb_lit}."
                    )
                else:
                    q = f"Bind JS kiln watchers on `{sv}` for sensors {sids} using spike callback `{cb}`."
            elif name == "calibrateSoilSensors":
                pid = f"{rng.choice(parcels)}-JS{i + 1}"
                offs = [round(rng.uniform(0.2, 4.8), 1) for _ in range(3)]
                dry = rng.choice([True, False])
                dry_lit = "true" if dry else "false"
                gain = round(rng.uniform(0.8, 2.4), 2)
                args = {
                    "parcelId": pid,
                    "offsetsMm": str(offs),
                    "dryRun": dry_lit,
                    "gainFactor": str(gain),
                }
                gold = {"parcelId": pid, "offsetsMm": offs, "dryRun": dry, "gainFactor": gain}
                q = (
                    f"In JavaScript, calibrate soil sensors on parcel '{pid}' with float offsets {offs} mm, "
                    f"dryRun {dry_lit}, and gain factor {gain}."
                )
            elif name == "scheduleFerrySync":
                tcode = f"{rng.choice(ports)}-TERM{i + 1}"
                poll = rng.choice([15, 30, 45, 60, 120])
                retry = rng.choice([True, False])
                retry_lit = "true" if retry else "false"
                cb = rng.choice(["onSyncFinished", "refreshTimetable", "notifyHarborMaster"])
                args = {
                    "terminalCode": tcode,
                    "pollIntervalSec": str(poll),
                    "retryOnTimeout": retry_lit,
                    "onComplete": cb,
                }
                gold = {
                    "terminalCode": tcode,
                    "pollIntervalSec": poll,
                    "retryOnTimeout": retry,
                    "onComplete": cb,
                }
                if i % 2 == 0:
                    reg = rng.choice(regions)
                    mr = rng.choice([2, 3, 5])
                    comp = rng.choice([True, False])
                    comp_lit = "true" if comp else "false"
                    args["headers"] = f"{{region: '{reg}', maxRetries: {mr}, compress: {comp_lit}}}"
                    gold["headers"] = {"region": reg, "maxRetries": mr, "compress": comp}
                    q = (
                        f"In JavaScript, schedule ferry sync for '{tcode}' every {poll}s with retryOnTimeout "
                        f"{retry_lit}, callback `{cb}`, and headers region='{reg}', maxRetries={mr}, compress={comp_lit}."
                    )
                else:
                    q = (
                        f"In JavaScript, schedule ferry sync for '{tcode}' every {poll} seconds with retryOnTimeout "
                        f"{retry_lit} and callback `{cb}`."
                    )
            else:
                rnode = rng.choice(["archiveTreeEl", "catalogSidebar", "vaultRootNode"])
                ccode = f"{rng.choice(collections)}-{1900 + (i % 12) * 10}"
                tags = rng.sample(["maps", "ledgers", "folios", "letters", "plates", "blueprints"], 2)
                mdepth = rng.choice([2, 3, 4, 5])
                exp = rng.choice([True, False])
                exp_lit = "true" if exp else "false"
                args = {
                    "rootNode": rnode,
                    "collectionCode": ccode,
                    "branchTags": "[" + ", ".join(f"'{t}'" for t in tags) + "]",
                    "maxDepth": str(mdepth),
                    "expandAll": exp_lit,
                }
                gold = {
                    "rootNode": rnode,
                    "collectionCode": ccode,
                    "branchTags": tags,
                    "maxDepth": mdepth,
                    "expandAll": exp,
                }
                q = (
                    f"In JavaScript, render archive tree into `{rnode}` for collection '{ccode}' filtering branch "
                    f"tags {tags}, maxDepth {mdepth}, and expandAll {exp_lit}."
                )
            row = _make_bfcl_row([fn], q, [{name: args}], java_js=True)
            if _register_unique(row):
                out["bfcl_v7_java_js"].append((key, row))
                java_js_gold[key] = {name: gold}
                break
        else:
            raise RuntimeError(f"Failed to sample unique JS row {i} ({name})")

    # 4. Strict [] pure-irrelevance rows (300 unique rows: NO declared function can fulfill the request!)
    materials = ["ceramic tiles", "optical glass", "copper coils", "pine timber", "linen bolts", "basalt slabs"]
    irrelevance_templates = [
        ("cargo_hub.quote_freight", "What customs tariff code applies to {mat} shipped out of {d1} on {dt}?"),
        (
            "cargo_hub.slot_availability",
            "Who is the union safety steward assigned to the night shift at {d1} on {dt}?",
        ),
        ("grid_meter.read_tariff", "Which transformer vendor manufactured the switchgear at substation {z1} in {yr}?"),
        (
            "grid_meter.load_forecast",
            "Submit an environmental noise permit for the cooling fans at {z1} valid through {yr}.",
        ),
        (
            "agri_probe.moisture_index",
            "How much nitrogen fertilizer should I spread on parcel {p1} before planting {crop}?",
        ),
        (
            "agri_probe.irrigation_window",
            "File a hail damage insurance claim for the {crop} crop on parcel {p1} after {dt}.",
        ),
        ("archive_vault.fetch_manifest", "Who wrote the {yr} monograph stored in the {col} collection?"),
        (
            "archive_vault.reserve_reading_desk",
            "Request chemical paper de-acidification conservation for box {box} in the {wing}.",
        ),
        (
            "kiln_ops.batch_thermal_log",
            "Order {qty} replacement refractory bricks for {kiln} from our approved supplier.",
        ),
        (
            "kiln_ops.schedule_cooldown",
            "Renew the municipal air-emissions compliance certificate for {kiln} through {yr}.",
        ),
        (
            "ferry_desk.crossing_status",
            "Book {qty} passenger cabin tickets and meal vouchers from {pf} to {pt} on {dt}.",
        ),
        (
            "ferry_desk.berth_allocation",
            "Hire a licensed marine surveyor to inspect the hull coating at {pt} on {dt}.",
        ),
        (
            "cargo_hub.quote_freight",
            "Translate the hazardous-materials handling placard for {mat} at {d1} into Portuguese.",
        ),
        ("archive_vault.fetch_manifest", "Design an exhibition poster advertising the {col} gallery opening on {dt}."),
        (
            "grid_meter.read_tariff",
            "Draft an internal newsletter celebrating zero safety incidents at {z1} during {yr}.",
        ),
    ]
    for i in range(300):
        target_name, tmpl = irrelevance_templates[i % len(irrelevance_templates)]
        fn = by_name[target_name]
        for _attempt in range(64):
            funcs = [fn, *_pick_distractors(rng, {fn["name"]}, rng.randint(1, 3))]
            rng.shuffle(funcs)
            d1, d2 = rng.sample(depots, 2)
            pf, pt = rng.sample(ports, 2)
            q = tmpl.format(
                d1=d1,
                d2=d2,
                z1=rng.choice(zones),
                p1=rng.choice(parcels),
                crop=rng.choice(crops),
                wing=rng.choice(wings),
                dt=rng.choice(dates),
                kiln=rng.choice(kilns),
                col=rng.choice(collections),
                pf=pf,
                pt=pt,
                mat=rng.choice(materials),
                yr=rng.randint(1925, 2028),
                box=rng.randint(101, 989),
                qty=rng.randint(2, 65),
            )
            row = _make_bfcl_row(funcs, q, [])
            if _register_unique(row):
                out["bfcl_v7_abstention"].append((f"bfcl_v7_abstain_{i}", row))
                break
        else:
            raise RuntimeError(f"Failed to sample unique bfcl_v7_abstention row {i}")

    if len(seen_rows) != 1600:
        raise RuntimeError(f"Expected 1600 distinct synthetic BFCL rows, got {len(seen_rows)}")
    return out, java_js_gold


def generate_bfcl_v7_rows(seed: int = SEED) -> dict[str, list[tuple[str, dict]]]:
    """Generate 1,600 unique synthetic BFCL JSON-list rows (parallel, single/multiple, java/js, pure-irrelevance [])."""
    return generate_bfcl_v7_rows_with_gold(seed=seed)[0]


def _classify_b48b_rows(
    b48b_rows: list[dict], v5_manifest: dict, b48b_manifest: dict, *, india_system: str
) -> dict[str, list[tuple[str, dict]]]:
    """Partition all 17,787 B48b train rows into their exact audited source buckets."""
    v5_aligned = [(source, key) for source, keys in v5_manifest["ids"]["train"].items() for key in keys]
    v5_aligned.remove(("tatqa_direct", EXCLUDED_TATQA_DIRECT_UID))
    if len(v5_aligned) != b48b_manifest["v5_rows"]:
        raise ValueError(f"v5 alignment mismatch: {len(v5_aligned)} != {b48b_manifest['v5_rows']}")

    buckets: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for (source, key), row in zip(v5_aligned, b48b_rows[: len(v5_aligned)], strict=True):
        buckets[source].append((key, row))

    tail = b48b_rows[len(v5_aligned) :]
    expected_tail = sum(b48b_manifest["added_rows"].values())
    if len(tail) != expected_tail:
        raise ValueError(f"B48b addition tail mismatch: {len(tail)} != {expected_tail}")

    # Classify tail rows deterministically by structural signature and cross-check exact counts vs manifest.
    for idx, row in enumerate(tail):
        msgs = row["messages"]
        sys_txt = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
        if sys_txt.startswith("Read the financial report and give the requested value."):
            buckets["tatqa_scaled_answer"].append((f"v6_scaled_{idx}", row))
        elif sys_txt == REPORT_SYSTEM:
            user_turns = [m["content"] for m in msgs if m["role"] == "user"]
            if len(user_turns) >= 2:
                buckets["convfinqa_calculate"].append((f"v6_conv_{idx}", row))
            else:
                q_part = user_turns[0].rsplit("Question:", 1)[-1].strip()
                # TAT-QA arithmetic rows start with uppercase question; FinQA is lowercase.
                if q_part and q_part[0].islower():
                    buckets["finqa_calculate"].append((f"v6_finqa_{idx}", row))
                else:
                    buckets["tatqa_calculate"].append((f"v6_tatqa_{idx}", row))
        else:
            tool_names = [
                tc["function"]["name"]
                for m in msgs
                if m.get("role") == "assistant"
                for tc in (m.get("tool_calls") or [])
            ]
            if "equity_capital_gains" in tool_names and sys_txt == india_system:
                buckets["india_lakh"].append((f"v6_lakh_{idx}", row))
            elif "goal_plan" in tool_names and sys_txt == india_system:
                buckets["india_monthly_total"].append((f"v6_monthly_{idx}", row))
            else:
                buckets["v6_bfcl_legacy"].append((f"v6_bfcl_{idx}", row))

    for group in (
        "finqa_calculate",
        "convfinqa_calculate",
        "tatqa_calculate",
        "tatqa_scaled_answer",
        "india_lakh",
        "india_monthly_total",
    ):
        got = len(buckets[group])
        want = b48b_manifest["added_rows"][group]
        if got != want:
            raise ValueError(f"B48b tail classification count mismatch for {group}: got {got}, expected {want}")
    return buckets


def _sample_deterministic(
    items: list[tuple[str, dict]], n: int, tag: str, *, max_repeats: int = MAX_EXACT_ROW_REPEATS
) -> list[tuple[str, dict]]:
    if len(items) < n:
        raise ValueError(f"Not enough rows in {tag}: have {len(items)}, need {n}")
    ordered = sorted(items, key=lambda pair: stable_key(f"{tag}:{pair[0]}"))
    picked: list[tuple[str, dict]] = []
    counts: Counter[str] = Counter()
    for pair in ordered:
        canon = _canonical_row(pair[1])
        if counts[canon] >= max_repeats:
            continue
        counts[canon] += 1
        picked.append(pair)
        if len(picked) == n:
            return picked
    raise ValueError(f"Not enough rows in {tag} under max_repeats={max_repeats}: got {len(picked)}, need {n}")


def _assemble_v7(
    buckets: dict[str, list[tuple[str, dict]]],
    test_rows: list[dict],
    *,
    measure,
    out_dir: Path,
    gate_fn=None,
) -> dict:
    import build_v5 as v5  # noqa: PLC0415
    import build_v6 as v6  # noqa: PLC0415

    # 1. Clean all 36 "percentage points." rows across FinQA & ConvFinQA pools before sampling.
    pct_points_cleaned_pool = 0
    cleaned_row_keys: set[tuple[str, str]] = set()
    for pool_name in ("convfinqa", "convfinqa_calculate", "finqa", "finqa_calculate"):
        cleaned_pool = []
        for key, row in buckets[pool_name]:
            row_copy = copy.deepcopy(row)
            rewritten = clean_calculate_percentage_points(row_copy)
            pct_points_cleaned_pool += rewritten
            if rewritten:
                cleaned_row_keys.add((pool_name, key))
            cleaned_pool.append((key, row_copy))
        buckets[pool_name] = cleaned_pool

    # 2. Assemble audited replay slices.
    selected: dict[str, list[dict]] = defaultdict(list)
    pct_points_cleaned_output = 0

    conv_pairs = [("convfinqa", k, r) for k, r in buckets["convfinqa"]] + [
        ("convfinqa_calculate", k, r) for k, r in buckets["convfinqa_calculate"]
    ]
    if len(conv_pairs) != 554:
        raise ValueError(f"Expected 554 audited ConvFinQA rows, got {len(conv_pairs)}")
    conv_all = [r for _, _, r in conv_pairs]
    pct_points_cleaned_output += 2 * sum(1 for pool_name, k, _ in conv_pairs if (pool_name, k) in cleaned_row_keys)
    selected["convfinqa_replay"] = [*conv_all, *[copy.deepcopy(r) for r in conv_all]]

    finqa_v6_pairs = buckets["finqa_calculate"]
    finqa_v5_pairs = _sample_deterministic(buckets["finqa"], 800, "finqa_v5")
    pct_points_cleaned_output += sum(1 for k, _ in finqa_v6_pairs if ("finqa_calculate", k) in cleaned_row_keys)
    pct_points_cleaned_output += sum(1 for k, _ in finqa_v5_pairs if ("finqa", k) in cleaned_row_keys)
    selected["finqa_replay"] = [*[r for _, r in finqa_v6_pairs], *[r for _, r in finqa_v5_pairs]]

    tatqa_calc = [row for _, row in buckets["tatqa_calculate"]]
    tatqa_dir = [row for _, row in _sample_deterministic(buckets["tatqa_direct"], 250, "tatqa_direct")]
    tatqa_scl = [row for _, row in _sample_deterministic(buckets["tatqa_scaled_answer"], 150, "tatqa_scaled")]
    selected["tatqa_replay"] = [*tatqa_calc, *tatqa_dir, *tatqa_scl]

    india_v2 = [row for _, row in _sample_deterministic(buckets["india_v2"], 700, "india_v2")]
    india_lakh = [row for _, row in buckets["india_lakh"]]
    india_monthly = [row for _, row in buckets["india_monthly_total"]]
    b28 = [row for _, row in _sample_deterministic(buckets["b28_distill"], 260, "b28_distill")]
    selected["india_b28_replay"] = [*india_v2, *india_lakh, *india_monthly, *b28]

    # 3. Generate (& gate-verify in full build) 1,600 synthetic BFCL JSON-list rows.
    drops = Counter()
    heldout_max: dict[str, float] = defaultdict(float)
    bfcl_generated = generate_bfcl_v7_rows(seed=SEED)
    synthetic_distinct: set[str] = set()
    for group, pairs in bfcl_generated.items():
        for _key, row in pairs:
            if gate_fn is not None:
                reason, nearest = gate_fn(row)
                if reason:
                    drops[f"{group}: {reason}"] += 1
                    continue
                heldout_max[group] = max(heldout_max[group], nearest)
            selected[group].append(row)
            synthetic_distinct.add(_canonical_row(row))
        if len(selected[group]) != V7_TARGETS[group]:
            raise ValueError(
                f"BFCL group {group} yielded {len(selected[group])} rows after overlap gate, expected {V7_TARGETS[group]} "
                f"(drops={dict(drops)})"
            )
    if len(synthetic_distinct) != 1600:
        raise ValueError(f"Expected 1600 distinct synthetic BFCL rows, got {len(synthetic_distinct)}")

    for group, target in V7_TARGETS.items():
        if len(selected[group]) != target:
            raise ValueError(f"Slice {group} count {len(selected[group])} != target {target}")

    # 4. Measure exact token lengths, enforce < 8192, max exact row repeats <= 4, packed <= 1600, shuffle deterministically.
    all_entries: list[tuple[str, dict, int]] = []
    max_tokens = 0
    for group in V7_TARGETS:
        for i, row in enumerate(selected[group]):
            toks = measure(row)
            if toks >= v5.MAX_ROW_TOKENS:
                raise ValueError(f"Row {group}:{i} has {toks} tokens >= {v5.MAX_ROW_TOKENS}")
            max_tokens = max(max_tokens, toks)
            all_entries.append((f"{group}:{i}", row, toks))

    all_entries.sort(key=lambda entry: stable_key(entry[0]))
    continuation_rows = [row for _, row, _ in all_entries]
    continuation_lengths = [toks for _, _, toks in all_entries]

    exact_row_counts = Counter(json.dumps(r, ensure_ascii=False) for r in continuation_rows)
    max_exact_row_repeats = max(exact_row_counts.values())
    if max_exact_row_repeats > MAX_EXACT_ROW_REPEATS:
        raise ValueError(
            f"Continuation has {max_exact_row_repeats} exact row repeats, limit is {MAX_EXACT_ROW_REPEATS}"
        )

    from datasets import Dataset  # noqa: PLC0415

    from halo.data.pipeline.coordinated_map import coordinated_pack  # noqa: PLC0415

    packed = len(
        coordinated_pack(
            Dataset.from_dict({"input_ids": [[0] * n for n in continuation_lengths]}),
            v5.MAX_ROW_TOKENS,
            num_proc=1,
        )
    )
    if packed > PACKED_LIMIT:
        raise ValueError(f"v7 continuation needs {packed} packed rows, limit is {PACKED_LIMIT}")

    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        "continuation": v6.write_rows(out_dir / "continuation.jsonl", continuation_rows),
        "test": v6.write_rows(out_dir / "test.jsonl", test_rows),
    }
    if hashes["test"] != v5.EXPECTED_TEST_SHA256:
        raise ValueError("Frozen test split digest changed")

    manifest = {
        "sha256": hashes,
        "base_b48b_train_sha256": B48B_TRAIN_SHA256,
        "percentage_points_cleaned_pool": pct_points_cleaned_pool,
        "percentage_points_cleaned": pct_points_cleaned_output,
        "slice_counts": {group: len(selected[group]) for group in V7_TARGETS},
        "continuation_rows": len(continuation_rows),
        "continuation_packed_rows": packed,
        "max_train_row_tokens": max_tokens,
        "max_exact_row_repeats": max_exact_row_repeats,
        "distinct_synthetic_bfcl_rows": len(synthetic_distinct),
        "java_types_covered": _java_types_covered(),
        "js_types_covered": _js_types_covered(),
        "max_heldout_jaccard": dict(heldout_max),
        "overlap_hits": 0,
        "rejected_candidates": dict(drops),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _rows_sha256(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    return h.hexdigest()


def build(args) -> dict:
    import build_v5 as v5  # noqa: PLC0415
    import build_v6 as v6  # noqa: PLC0415
    import gen_nocall  # noqa: PLC0415

    v5_manifest = json.loads(v5.read_pinned(args.v5 / "manifest.json", v6.V5_MANIFEST_SHA256))
    b48b_manifest = json.loads(v5.read_pinned(args.b48b / "manifest.json", B48B_MANIFEST_SHA256))
    b48b_rows = v6.read_rows(args.b48b / "train.jsonl", B48B_TRAIN_SHA256)
    test_rows = v6.read_rows(args.b48b / "test.jsonl", v5.EXPECTED_TEST_SHA256)

    holdout_inputs = {
        key: v5.read_pinned(args.inputs / filename, digest)
        for key, (filename, digest) in v5.FINPILOT_FILES.items()
        if key not in {"india_train", "india_test"}
    }
    holdout = v5.load_holdout(args.src, holdout_inputs, test_rows, with_sft_test=True)
    corpora, bfcl_names, _ = gen_nocall.build_corpora(
        args.inputs / "india_eval.jsonl",
        args.b48b / "test.jsonl",
        args.bfcl,
        args.candidates,
    )
    # Verify ZERO synthetic tool names collide with official BFCL function names!
    synthetic_names = {t["name"] for t in [*PYTHON_TOOLS, *JAVA_TOOLS, *JS_TOOLS]}
    if overlap := (synthetic_names & set(bfcl_names)):
        raise ValueError(f"Synthetic v7 tool names collide with BFCL: {sorted(overlap)}")

    measure = v6.row_tokens(args.src / "tokenizer")
    buckets = _classify_b48b_rows(b48b_rows, v5_manifest, b48b_manifest, india_system=v6.SYSTEM)

    def gate_fn(row: dict) -> tuple[str | None, float]:
        turns = v5.user_turns(row)
        reason = holdout.hit([], [], turns, ())
        if not reason:
            reason = gen_nocall.gate_hit(row, corpora, bfcl_names)
        if reason:
            return reason, 0.0
        return None, holdout.nearest(turns)[0]

    return _assemble_v7(buckets, test_rows, measure=measure, out_dir=args.out, gate_fn=gate_fn)


def rebuild(args) -> dict:
    """Rebuild v7 continuation.jsonl & test.jsonl from FinTabNet-free published files + public upstream sources.

    The published --rebuild directory holds only non-FinTabNet files:
      - v5_manifest.json (pinned V5_MANIFEST_SHA256)
      - own_train.jsonl & own_test.jsonl (FinPilot-authored + B28/B37 shards, pinned by v5_manifest)
      - b48b_manifest.json (pinned B48B_MANIFEST_SHA256; source IDs & hashes only)
      - manifest.json (v7 manifest; hashes & stats only)
    Public FinQA/ConvFinQA/TAT-QA files + Inkling-2-Mini tokenizer are read from --src (or fetched with --download),
    reconstructing continuation.jsonl and test.jsonl byte-for-byte and raising ValueError on any SHA-256 mismatch.
    """
    import build_v5 as v5  # noqa: PLC0415
    import build_v6 as v6  # noqa: PLC0415

    if args.download:
        v5.download_sources(args.src)

    pub_dir = args.rebuild
    if args.out.resolve() == pub_dir.resolve():
        raise ValueError(f"--out ({args.out}) must not equal --rebuild bundle dir ({pub_dir})")
    v5_manifest = json.loads(v5.read_pinned(pub_dir / "v5_manifest.json", v6.V5_MANIFEST_SHA256))
    b48b_manifest = json.loads(v5.read_pinned(pub_dir / "b48b_manifest.json", B48B_MANIFEST_SHA256))
    expected_v7 = json.loads((pub_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_cont_sha = expected_v7["sha256"]["continuation"]
    if expected_cont_sha != EXPECTED_CONTINUATION_SHA256:
        raise ValueError(
            f"Published v7 manifest continuation sha {expected_cont_sha} != pinned {EXPECTED_CONTINUATION_SHA256}"
        )

    # 1. Reconstruct v5 train (15,344 rows) and test (250 rows) from public upstream releases + own_*.jsonl.
    public = {key: row for items in v5.public_candidates(args.src).values() for key, _, _, row in items}
    v5_splits: dict[str, list[dict]] = {}
    for split, groups in v5_manifest["ids"].items():
        own_path = pub_dir / f"own_{split}.jsonl"
        own_iter = iter(
            json.loads(line) for line in v5.read_pinned(own_path, v5_manifest["outputs"][f"own_{split}"]).splitlines()
        )
        v5_splits[split] = [
            copy.deepcopy(next(own_iter) if name in v5.OWN_SHARDS else public[key])
            for name, keys in groups.items()
            for key in keys
        ]
    baseline = v5_splits["train"]
    test_rows = v5_splits["test"]
    if (got_v5_train := _rows_sha256(baseline)) != v6.V5_TRAIN_SHA256:
        raise ValueError(f"Rebuilt v5 train sha {got_v5_train} != pinned {v6.V5_TRAIN_SHA256}")
    if (got_v5_test := _rows_sha256(test_rows)) != v5.EXPECTED_TEST_SHA256:
        raise ValueError(f"Rebuilt v5 test sha {got_v5_test} != pinned {v5.EXPECTED_TEST_SHA256}")

    # 2. Reconstruct B48b additions used by v7 from public report_candidates + deterministic india_rows.
    tatqa_questions = {
        question["uid"]: question
        for group in json.loads(v5.read_pinned(args.src / "tatqa-train.json", v5.PUBLIC_FILES["tatqa-train.json"][2]))
        for question in group["questions"]
    }
    report_pools = {
        group: {key: row for key, _, _, row, _ in items} for group, items in v6.report_candidates(args.src).items()
    }
    india_pool = {
        f"synthetic_india_{i}": v6.india_row(ask, name, arguments)
        for i, (_, ask, name, arguments) in enumerate(v6.india_rows())
    }
    additions: dict[str, list[dict]] = {}
    for group in ("finqa_calculate", "convfinqa_calculate", "tatqa_calculate", "tatqa_scaled_answer"):
        pool = report_pools[group]
        additions[group] = [copy.deepcopy(pool[key]) for key in b48b_manifest["source_ids"][group]]
    for group in ("india_lakh", "india_monthly_total"):
        additions[group] = [copy.deepcopy(india_pool[key]) for key in b48b_manifest["source_ids"][group]]

    # 3. Apply B48b's exact render-parity fixes, INR output refresh, and broken TAT-QA row exclusion.
    aligned = [(source, key) for source, keys in v5_manifest["ids"]["train"].items() for key in keys]
    excluded_index = aligned.index(("tatqa_direct", EXCLUDED_TATQA_DIRECT_UID))
    for (source, key), row in zip(aligned, baseline, strict=True):
        if source in v6.BFCL_SOURCES:
            v6.fix_bfcl_row(row)
        elif source == "tatqa_arithmetic":
            v6.fix_tatqa_row(row, tatqa_questions[key])
        elif source in {"finqa", "convfinqa"}:
            v6.fix_calculate_row(row)
    for group in ("finqa_calculate", "convfinqa_calculate", "tatqa_calculate", "tatqa_scaled_answer"):
        for row, key in zip(additions[group], b48b_manifest["source_ids"][group], strict=True):
            if group == "tatqa_calculate":
                v6.fix_tatqa_row(row, tatqa_questions[key])
            elif group == "tatqa_scaled_answer":
                v6.fix_scaled_row(row, tatqa_questions[key])
            else:
                v6.fix_calculate_row(row)
    for row in baseline:
        v6.refresh_outputs(row)
    del baseline[excluded_index]
    del aligned[excluded_index]

    # 4. Populate buckets with exact B48b tail indices so deterministic sampling matches build() byte-for-byte.
    buckets: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for (source, key), row in zip(aligned, baseline, strict=True):
        buckets[source].append((key, row))
    tail_idx = 0
    tail_prefixes = (
        ("finqa_calculate", "v6_finqa"),
        ("convfinqa_calculate", "v6_conv"),
        ("tatqa_calculate", "v6_tatqa"),
        ("tatqa_scaled_answer", "v6_scaled"),
    )
    for group, prefix in tail_prefixes:
        for row in additions[group]:
            buckets[group].append((f"{prefix}_{tail_idx}", row))
            tail_idx += 1
    # Advance tail_idx past the 3 legacy BFCL addition groups (unused by v7).
    tail_idx += sum(b48b_manifest["added_rows"][g] for g in ("bfcl_near_miss", "bfcl_exclusion", "bfcl_call"))
    for group, prefix in (("india_lakh", "v6_lakh"), ("india_monthly_total", "v6_monthly")):
        for row in additions[group]:
            buckets[group].append((f"{prefix}_{tail_idx}", row))
            tail_idx += 1

    measure = v6.row_tokens(args.src / "tokenizer")
    manifest = _assemble_v7(buckets, test_rows, measure=measure, out_dir=args.out, gate_fn=None)
    if manifest["sha256"]["continuation"] != expected_cont_sha:
        (args.out / "continuation.jsonl").unlink(missing_ok=True)
        raise ValueError(
            f"Rebuilt continuation.jsonl sha {manifest['sha256']['continuation']} != manifest {expected_cont_sha}"
        )
    if manifest["sha256"]["test"] != expected_v7["sha256"]["test"]:
        (args.out / "test.jsonl").unlink(missing_ok=True)
        raise ValueError(
            f"Rebuilt test.jsonl sha {manifest['sha256']['test']} != manifest {expected_v7['sha256']['test']}"
        )
    return manifest


BUNDLE_FILES = ("v5_manifest.json", "own_train.jsonl", "own_test.jsonl", "b48b_manifest.json", "manifest.json")


def _assert_no_fintabnet_rows(rows: list[dict], *, label: str) -> None:
    """Fail closed if any row carries FinQA/ConvFinQA/TAT-QA report/FinTabNet markers."""
    for idx, row in enumerate(rows):
        msgs = row.get("messages") or []
        sys_txt = msgs[0].get("content", "") if msgs and msgs[0].get("role") == "system" else ""
        if sys_txt == REPORT_SYSTEM or sys_txt.startswith("Read the financial report"):
            raise ValueError(f"{label} row {idx} contains report/FinTabNet system prompt and must not be published")
        for msg in msgs:
            if msg.get("role") == "user" and "Table:" in (msg.get("content") or ""):
                raise ValueError(f"{label} row {idx} contains FinTabNet report table and must not be published")


def bundle(args) -> dict:
    """Write the FinTabNet-free public publish bundle (own_* + pinned manifests only) and assert 0 FinTabNet rows."""
    import build_v5 as v5  # noqa: PLC0415
    import build_v6 as v6  # noqa: PLC0415

    bundle_dir = args.bundle
    for other_name in ("out", "v5", "b48b", "v7"):
        other = getattr(args, other_name, None)
        if other is not None and other.resolve() == bundle_dir.resolve():
            raise ValueError(f"--bundle ({bundle_dir}) must not equal --{other_name} ({other})")

    v5_raw = v5.read_pinned(args.v5 / "manifest.json", v6.V5_MANIFEST_SHA256).decode("utf-8")
    v5_manifest = json.loads(v5_raw)
    b48b_raw = v5.read_pinned(args.b48b / "manifest.json", B48B_MANIFEST_SHA256).decode("utf-8")
    v7_raw = (args.v7 / "manifest.json").read_text(encoding="utf-8")
    v7_manifest = json.loads(v7_raw)
    if v7_manifest.get("sha256", {}).get("continuation") != EXPECTED_CONTINUATION_SHA256:
        raise ValueError(f"v7 manifest continuation sha != pinned {EXPECTED_CONTINUATION_SHA256}")
    if v7_manifest.get("sha256", {}).get("test") != v5.EXPECTED_TEST_SHA256:
        raise ValueError(f"v7 manifest test sha != pinned {v5.EXPECTED_TEST_SHA256}")

    own_blobs: dict[str, tuple[str, int]] = {}
    for split in ("train", "test"):
        expected_own_sha = v5_manifest["outputs"][f"own_{split}"]
        own_src = args.v5 / f"own_{split}.jsonl"
        if own_src.exists():
            text = v5.read_pinned(own_src, expected_own_sha).decode("utf-8")
            own_lines = [line for line in text.splitlines() if line.strip()]
        else:
            split_sha = v6.V5_TRAIN_SHA256 if split == "train" else v5.EXPECTED_TEST_SHA256
            all_lines = v5.read_pinned(args.v5 / f"{split}.jsonl", split_sha).decode("utf-8").splitlines()
            own_lines = []
            pos = 0
            for name, keys in v5_manifest["ids"][split].items():
                n = len(keys)
                if name in v5.OWN_SHARDS:
                    own_lines.extend(all_lines[pos : pos + n])
                pos += n
            if pos != len(all_lines):
                raise ValueError(f"v5 {split}.jsonl length {len(all_lines)} != manifest count {pos}")
            text = "\n".join(own_lines) + "\n"
            actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if actual_sha != expected_own_sha:
                raise ValueError(f"Extracted own_{split}.jsonl sha {actual_sha} != pinned {expected_own_sha}")
        rows = [json.loads(line) for line in own_lines]
        _assert_no_fintabnet_rows(rows, label=f"own_{split}.jsonl")
        own_blobs[split] = (text, len(rows))

    bundle_dir.mkdir(parents=True, exist_ok=True)
    for forbidden in ("continuation.jsonl", "train.jsonl", "test.jsonl"):
        if (bundle_dir / forbidden).exists():
            raise ValueError(f"Bundle dir {bundle_dir} contains forbidden raw file {forbidden}")

    (bundle_dir / "v5_manifest.json").write_text(v5_raw, encoding="utf-8")
    (bundle_dir / "b48b_manifest.json").write_text(b48b_raw, encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(v7_raw, encoding="utf-8")
    for split, (text, _n) in own_blobs.items():
        (bundle_dir / f"own_{split}.jsonl").write_text(text, encoding="utf-8")

    return {
        "bundle_dir": str(bundle_dir),
        "files": list(BUNDLE_FILES),
        "fintabnet_rows": 0,
        "own_train_rows": own_blobs["train"][1],
        "own_test_rows": own_blobs["test"][1],
        "sha256": {name: hashlib.sha256((bundle_dir / name).read_bytes()).hexdigest() for name in BUNDLE_FILES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, help="public release files and tokenizer/")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--download", action="store_true", help="fetch missing public files into --src first")
    parser.add_argument(
        "--rebuild",
        type=Path,
        help="public rebuild: directory with v5_manifest.json, own_*.jsonl, b48b_manifest.json, and v7 manifest.json",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="write FinTabNet-free publish bundle (requires --v5, --b48b, --v7; asserts 0 FinTabNet rows)",
    )
    for name in ("v5", "b48b", "v7", "inputs", "bfcl", "candidates"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.bundle is not None:
        if args.rebuild is not None:
            parser.error("--bundle cannot be combined with --rebuild")
        missing = [f"--{name}" for name in ("v5", "b48b", "v7") if getattr(args, name) is None]
        if missing:
            parser.error(f"--bundle requires {', '.join(missing)}")
        manifest = bundle(args)
    elif args.rebuild is not None:
        missing = [f"--{name}" for name in ("src", "out") if getattr(args, name) is None]
        if missing:
            parser.error(f"--rebuild requires {', '.join(missing)}")
        manifest = rebuild(args)
    else:
        missing = [
            f"--{name}"
            for name in ("src", "out", "v5", "b48b", "inputs", "bfcl", "candidates")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"full build requires {', '.join(missing)} (or pass --rebuild / --bundle)")
        manifest = build(args)
    print(json.dumps(manifest, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
