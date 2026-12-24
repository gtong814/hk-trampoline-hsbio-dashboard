from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

HKT = ZoneInfo("Asia/Hong_Kong")
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "hsbio_dashboard.json"
CONSTITUENTS_CSV = DATA_DIR / "hsbio_constituents.csv"
FLOWS_JSON = DATA_DIR / "radar_flows.json"

# 預設成分股清單（含原名單 + 圖片 CXO / 創新藥名單；若 repo 有 CSV 會優先改用）
DEFAULT_CONSTITUENTS: list[dict[str, Any]] = [
    # 原預設成分股
    {"code_4": "1177", "name": "中國生物製藥", "weight_pct": 8.0, "category": "INNOVATION"},
    {"code_4": "2269", "name": "藥明生物", "weight_pct": 8.0, "category": "CXO"},
    {"code_4": "3692", "name": "翰森製藥", "weight_pct": 6.5, "category": "INNOVATION"},
    {"code_4": "1066", "name": "石藥集團", "weight_pct": 5.5, "category": "LEGACY"},
    {"code_4": "2359", "name": "藥明康德", "weight_pct": 5.5, "category": "CXO"},
    {"code_4": "2268", "name": "藥明合聯", "weight_pct": 4.5, "category": "CXO"},
    {"code_4": "0241", "name": "阿里健康", "weight_pct": 4.5, "category": "CORE"},
    {"code_4": "6855", "name": "亞盛醫藥", "weight_pct": 3.0, "category": "CORE"},
    {"code_4": "2228", "name": "晶泰控股", "weight_pct": 3.0, "category": "CORE"},
    # 圖片新增：醫藥外包 (CXO)
    {"code_4": "1548", "name": "金斯瑞生物", "weight_pct": 0.0, "category": "CXO"},
    {"code_4": "6821", "name": "凱萊英", "weight_pct": 0.0, "category": "CXO"},
    {"code_4": "3759", "name": "康龍化成", "weight_pct": 0.0, "category": "CXO"},
    {"code_4": "6127", "name": "昭衍新藥", "weight_pct": 0.0, "category": "CXO"},
    {"code_4": "3347", "name": "泰格醫藥", "weight_pct": 0.0, "category": "CXO"},
    # 圖片新增：創新藥
    {"code_4": "6160", "name": "百濟神州", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "6990", "name": "科倫博泰生物", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "1801", "name": "信達生物", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "1093", "name": "石藥集團", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "9995", "name": "榮昌生物", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "9926", "name": "康方生物", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "1276", "name": "恆瑞醫藥", "weight_pct": 0.0, "category": "INNOVATION"},
    {"code_4": "1530", "name": "三生製藥", "weight_pct": 0.0, "category": "INNOVATION"},
]


def to_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        n = float(v)
        return None if (math.isnan(n) or math.isinf(n)) else n
    except (TypeError, ValueError):
        return None


def normalize_code_4(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit()).lstrip("0")
    return (digits or "0").zfill(4)


def dedupe_constituents(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        code_4 = normalize_code_4(row.get("code_4"))
        if code_4 == "0000":
            continue
        weight = to_float(row.get("weight_pct")) or 0.0
        name = str(row.get("name") or code_4).strip()
        category = str(row.get("category") or "CORE").strip() or "CORE"

        if code_4 not in merged:
            merged[code_4] = {
                "code_4": code_4,
                "name": name,
                "weight_pct": weight,
                "category": category,
            }
            order.append(code_4)
        else:
            existing = merged[code_4]
            if weight > (existing["weight_pct"] or 0.0):
                existing["weight_pct"] = weight
                existing["name"] = name
                existing["category"] = category
            elif existing["name"] == code_4 and name != code_4:
                existing["name"] = name
    return [merged[c] for c in order]


def load_constituents() -> list[dict[str, Any]]:
    if CONSTITUENTS_CSV.exists():
        try:
            df = pd.read_csv(CONSTITUENTS_CSV, dtype=str)
            rows: list[dict[str, Any]] = []
            for _, r in df.iterrows():
                code_4 = normalize_code_4(r.get("code_4") or r.get("code") or r.get("ticker"))
                if code_4 == "0000":
                    continue
                rows.append({
                    "code_4": code_4,
                    "name": str(r.get("name") or code_4).strip(),
                    "weight_pct": to_float(r.get("weight_pct") or r.get("weight")) or 0.0,
                    "category": str(r.get("category") or "CORE").strip() or "CORE",
                })
            deduped = dedupe_constituents(rows)
            if deduped:
                return deduped
        except Exception as exc:
            print(f"[WARN] 讀取 {CONSTITUENTS_CSV} 失敗，改用預設清單: {exc}")
    return dedupe_constituents(DEFAULT_CONSTITUENTS)


def load_flow_map() -> dict[str, tuple[float | None, float | None]]:
    if not FLOWS_JSON.exists():
        return {}
    try:
        raw = json.loads(FLOWS_JSON.read_text(encoding="utf-8"))
        flow_map: dict[str, tuple[float | None, float | None]] = {}

        if isinstance(raw, dict) and not any(k in raw for k in ("rows", "stocks", "items")):
            iterable = [
                {"code_4": code_key, **(item if isinstance(item, dict) else {})}
                for code_key, item in raw.items()
            ]
        elif isinstance(raw, list):
            iterable = raw
        else:
            iterable = raw.get("rows") or raw.get("stocks") or raw.get("items") or []

        for item in iterable:
            if not isinstance(item, dict):
                continue
            c4 = normalize_code_4(item.get("code_4") or item.get("code") or item.get("ticker"))
            f5 = to_float(item.get("flow5") if "flow5" in item else item.get("flow_5d"))
            f20 = to_float(item.get("flow20") if "flow20" in item else item.get("flow_20d"))
            flow_map[c4] = (f5, f20)
        return flow_map
    except Exception as exc:
        print(f"[WARN] 讀取 {FLOWS_JSON} 失敗，略過資金流: {exc}")
        return {}


def calc_pct_change(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    prev = to_float(series.iloc[-(periods + 1)])
    curr = to_float(series.iloc[-1])
    if prev is None or curr is None or prev == 0:
        return None
    return (curr / prev - 1.0) * 100.0


def classify_signal(ma20_bias: float | None, vol_ratio: float | None, breakout_20d: bool, sata: float) -> str:
    if breakout_20d and (vol_ratio or 0.0) >= 1.5 and sata >= 65:
        return "STRONG_BREAKOUT"
    if ma20_bias is not None and ma20_bias > 0 and sata >= 55:
        return "RESONANCE_BUY"
    if ma20_bias is not None and ma20_bias >= 0:
        return "WATCH"
    return "WEAK"


def fetch_batch_history(tickers: list[str]) -> dict[str, pd.DataFrame]:
    if not tickers:
        return {}
    try:
        data = yf.download(
            tickers=tickers,
            period="6mo",
            interval="1d",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        print(f"[WARN] 批次抓取 yfinance 失敗: {exc}")
        return {}

    result: dict[str, pd.DataFrame] = {}
    if data is None or data.empty:
        return result

    if len(tickers) == 1:
        t = tickers[0]
        df = data.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        result[t] = df.dropna(how="all")
        return result

    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(data.columns.get_level_values(0))
        for t in tickers:
            if t in lvl0:
                df = data[t]
                if isinstance(df, pd.DataFrame):
                    result[t] = df.dropna(how="all")
    return result


def compute_row(
    item: dict[str, Any],
    flow_map: dict[str, tuple[float | None, float | None]],
    hist: pd.DataFrame | None,
) -> dict[str, Any]:
    code_4 = normalize_code_4(item["code_4"])
    code_5 = code_4.zfill(5)
    yf_ticker = f"{code_4}.HK"
    flow5, flow20 = flow_map.get(code_4, (None, None))

    base_row: dict[str, Any] = {
        "code_4": code_4,
        "code_5": code_5,
        "name": item["name"],
        "category": item.get("category") or "CORE",
        "weight_pct": to_float(item.get("weight_pct")),
        "close": None,
        "chg_1d": None,
        "chg_5d": None,
        "chg_20d": None,
        "ma20_bias": None,
        "vol_ratio": None,
        "sata_score": 0.0,
        "flow5": flow5,
        "flow20": flow20,
        "breakout_20d": False,
        "signal": "WEAK",
        "data_ok": False,
    }

    if hist is None or hist.empty or "Close" not in hist.columns:
        return base_row

    try:
        close = hist["Close"].dropna()
        if len(close) < 21:
            return base_row

        last_close = to_float(close.iloc[-1])
        chg_1d = calc_pct_change(close, 1)
        chg_5d = calc_pct_change(close, 5)
        chg_20d = calc_pct_change(close, 20)

        ma20 = to_float(close.tail(20).mean())
        ma20_bias = ((last_close / ma20 - 1.0) * 100.0) if (last_close and ma20) else None

        prev_20_high = to_float(close.iloc[-21:-1].max())
        breakout_20d = bool(last_close is not None and prev_20_high is not None and last_close > prev_20_high)

        vol_ratio = None
        if "Volume" in hist.columns:
            vol = hist["Volume"].reindex(close.index).dropna()
            if len(vol) >= 21:
                avg_vol20 = to_float(vol.iloc[-21:-1].mean())
                last_vol = to_float(vol.iloc[-1])
                if avg_vol20 and avg_vol20 > 0 and last_vol is not None:
                    vol_ratio = last_vol / avg_vol20

        score = 40.0
        if ma20_bias is not None and ma20_bias > 0:
            score += 20.0
        if chg_5d is not None and chg_5d > 0:
            score += 15.0
        if vol_ratio is not None and vol_ratio >= 1.2:
            score += 15.0
        if breakout_20d:
            score += 10.0
        sata_score = round(max(0.0, min(100.0, score)), 1)

        signal = classify_signal(ma20_bias, vol_ratio, breakout_20d, sata_score)

        base_row.update({
            "close": round(last_close, 3) if last_close is not None else None,
            "chg_1d": round(chg_1d, 2) if chg_1d is not None else None,
            "chg_5d": round(chg_5d, 2) if chg_5d is not None else None,
            "chg_20d": round(chg_20d, 2) if chg_20d is not None else None,
            "ma20_bias": round(ma20_bias, 2) if ma20_bias is not None else None,
            "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
            "sata_score": sata_score,
            "breakout_20d": breakout_20d,
            "signal": signal,
            "data_ok": True,
        })
        return base_row
    except Exception as exc:
        print(f"[WARN] {yf_ticker} 計算失敗: {exc}")
        return base_row


def weighted_avg(rows: list[dict[str, Any]], field: str) -> float | None:
    pairs = []
    for r in rows:
        w = to_float(r.get("weight_pct"))
        v = to_float(r.get(field))
        if w is not None and w > 0 and v is not None:
            pairs.append((w, v))
    if not pairs:
        return None
    total_w = sum(w for w, _ in pairs)
    return round(sum(w * v for w, v in pairs) / total_w, 2)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def main() -> None:
    now_hkt = datetime.now(HKT)
    constituents = load_constituents()
    flow_map = load_flow_map()

    tickers = [f"{normalize_code_4(c['code_4'])}.HK" for c in constituents]
    hist_map = fetch_batch_history(tickers)

    rows = [
        compute_row(item, flow_map, hist_map.get(f"{normalize_code_4(item['code_4'])}.HK"))
        for item in constituents
    ]
    valid_rows = [r for r in rows if r.get("data_ok")]

    above_ma20_count = sum(1 for r in valid_rows if (to_float(r.get("ma20_bias")) or -999.0) > 0)
    breakout_20d_count = sum(1 for r in valid_rows if r.get("breakout_20d"))
    sata_vals = [to_float(r.get("sata_score")) for r in valid_rows if to_float(r.get("sata_score")) is not None]
    avg_sata = round(float(np.mean(sata_vals)), 1) if sata_vals else None

    flows_loaded = any(r.get("flow5") is not None or r.get("flow20") is not None for r in valid_rows)

    constituents_as_of = (
        datetime.fromtimestamp(CONSTITUENTS_CSV.stat().st_mtime, tz=HKT).strftime("%Y-%m-%d")
        if CONSTITUENTS_CSV.exists()
        else now_hkt.strftime("%Y-%m-%d")
    )

    payload = {
        "index": "HSBIO",
        "as_of_constituents": constituents_as_of,
        "updated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M:%S HKT"),
        "flows_loaded": flows_loaded,
        "summary": {
            "total_constituents": len(rows),
            "valid_stocks": len(valid_rows),
            "above_ma20_count": above_ma20_count,
            "breadth_ma20_pct": round((above_ma20_count / len(valid_rows)) * 100.0, 1) if valid_rows else 0.0,
            "breakout_20d_count": breakout_20d_count,
            "avg_sata_score": avg_sata,
            "weighted_chg_1d": weighted_avg(valid_rows, "chg_1d"),
            "weighted_chg_5d": weighted_avg(valid_rows, "chg_5d"),
            "weighted_chg_20d": weighted_avg(valid_rows, "chg_20d"),
            "weighted_flow5": weighted_avg(valid_rows, "flow5"),
            "weighted_flow20": weighted_avg(valid_rows, "flow20"),
        },
        "rows": rows,
    }

    atomic_write_json(OUT_PATH, payload)
    print(f"[OK] 已輸出 {OUT_PATH}（有效 {len(valid_rows)}/{len(rows)} 檔，{payload['updated_at_hkt']}）")


if __name__ == "__main__":
    main()
