#!/usr/bin/env python3
"""Fetch structured community speed reports from llamaperf's public agent API.

llamaperf publishes an MCP read server for agents at
https://llamaperf.com/api/mcp/public (no account or key).  We store the raw
responses under data/raw/llamaperf/ and later convert only single-request
("plain") reports into observations.

Usage: python3 inference/src/fetch_llamaperf.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph

MCP_URL = "https://llamaperf.com/api/mcp/public"
RAW_DIR = ph.INF / "data" / "raw" / "llamaperf"

# llamaperf hardware slug -> our GPU sku (None means skip for now; listed for completeness)
SLUGS: dict[str, str | None] = {
    "tesla-p40-24gb": "p40_24gb",
    "tesla-p100-16gb": "p100_16gb_pcie",
    "v100-16gb": "v100_16gb_sxm2",
    "v100-32gb": "v100_32gb_sxm2",
    "amd-mi50-16gb": "mi50_16gb",
    "amd-mi50-32gb": "mi50_32gb",
    "rtx-a4000-16gb": "rtx_a4000_16gb",
    "rtx-3090": "rtx_3090_24gb",
    "rtx-3090-ti": "rtx_3090_ti_24gb",
    "rtx-4090": "rtx_4090_24gb",
    "rtx-5090": "rtx_5090_32gb",
    "rtx-5060-ti-16gb": "rtx_5060_ti_16gb",
    "rtx-5080": "rtx_5080_16gb",
    "rtx-4080": "rtx_4080_16gb",
    "rtx-4080-super": "rtx_4080_super_16gb",
    "rtx-4070-ti-super": "rtx_4070_ti_super_16gb",
    "rtx-4060-ti-16gb": "rtx_4060_ti_16gb",
    "rtx-a5000": "rtx_a5000_24gb",
    "rtx-a6000-48gb": "rtx_a6000_48gb",
    "quadro-rtx-6000": "quadro_rtx_6000_24gb",
    "a40-48gb": "a40_48gb",
    "l40s": "l40s_48gb",
    "t4-16gb": "t4_16gb",
    "rx-6800-16gb": "rx_6800_16gb",
    "rx-6800-xt-16gb": "rx_6800_xt_16gb",
    "rx-6900-xt-16gb": "rx_6900_xt_16gb",
    "rx-7800-xt-16gb": "rx_7800_xt_16gb",
    "rx-7900-xt": "rx_7900_xt_20gb",
    "rx-7900-xtx": "rx_7900_xtx_24gb",
    "rx-9070": "rx_9070_16gb",
    "rx-9070-xt-16gb": "rx_9070_xt_16gb",
    "rx-9060-xt-16gb": "rx_9060_xt_16gb",
    # High-volume old/used cards not yet in the market table.  Kept here so a
    # future pass can ingest them after adding their specs.
    "rtx-3060-12gb": None,
    "rtx-3080-20gb": None,
    "rtx-3080-ti": None,
    "rtx-2080-ti-22gb": None,
}

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def call_tool(name: str, arguments: dict, session=None) -> dict:
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    last = None
    for attempt in range(7):
        try:
            r = session.post(MCP_URL, headers=HEADERS, json=payload, timeout=60) if session else requests.post(MCP_URL, headers=HEADERS, json=payload, timeout=60)
            if r.status_code == 429:
                time.sleep(20.0 * (attempt + 1))
                last = RuntimeError("HTTP 429 rate limit")
                continue
            r.raise_for_status()
            j = r.json()
            c = j.get("result", {}).get("content", [])
            if c and c[0].get("type") == "text":
                return json.loads(c[0]["text"])
            return j
        except Exception as e:  # retry transient MCP/network errors
            last = e
            time.sleep(4.0 * (attempt + 1))
    raise RuntimeError(f"MCP call failed: {last}")


def fetch_hardware(slug: str, session=None, refresh: bool = False) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{slug}.json"
    if out.exists() and not refresh:
        return json.loads(out.read_text())
    first = call_tool("search_reports", {"hardware": slug, "limit": 25, "page": 1}, session)
    total = int(first.get("total_matching", len(first.get("reports", []))))
    reports = list(first.get("reports", []))
    pages = min((total + 24) // 25, 200)
    for page in range(2, pages + 1):
        res = call_tool("search_reports", {"hardware": slug, "limit": 25, "page": page}, session)
        batch = res.get("reports", [])
        if not batch:
            break
        reports.extend(batch)
        time.sleep(0.20)
    payload = {"slug": slug, "total_matching": total, "fetched": len(reports), "reports": reports}
    out.write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    s = requests.Session()
    summary = {}
    for slug, sku in SLUGS.items():
        try:
            data = fetch_hardware(slug, s, args.refresh)
        except Exception as e:
            print(f"ERROR {slug}: {e}")
            continue
        reports = data.get("reports", [])
        plain = [r for r in reports if r.get("run_kind") == "plain"]
        summary[slug] = {"total": len(reports), "plain": len(plain), "mapped_sku": sku}
        print(f"{slug:24s} total={len(reports):4d} plain={len(plain):3d} mapped={sku}")
    (RAW_DIR / "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RAW_DIR / "README.md").write_text(
        "# llamaperf raw community reports\n\n"
        "Fetched via llamaperf's public agent read server, `https://llamaperf.com/api/mcp/public`\n"
        "(documented at https://llamaperf.com/agents; no key required). Each file is the response of\n"
        "`search_reports` for one hardware slug, with the report URL so the original source can be\n"
        "checked. Reports are community measurements, not controlled lab results. Only `run_kind=plain`\n"
        "rows (one request, no speculative decoding, nothing offloaded) are used for fitting.\n"
    )
    print("wrote", RAW_DIR / "_summary.json")


if __name__ == "__main__":
    main()
