from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pypdf import PdfReader
from openai import OpenAI

from dotenv import load_dotenv

load_dotenv()


TRACKED_COMPETITORS = [
    "L&T Construction",
    "Afcons Infrastructure",
    "NCC Limited",
    "HCC",
    "J Kumar Infraprojects",
    "Tata Projects",
    "Simplex Infrastructure",
    "Patel Engineering",
    "Dilip Buildcon",
    "KEC International",
    "Welspun Enterprises",
    "GR Infraprojects",
    "Samsung C&T (JV)",
    "STRABAG (JV)",
    "JMC Projects",
    "SAM India Builtwell",
    "PNC Infratech",
    "Megha Engineering",
    "Oriental Structural Engineers",
]


COMPANY_BEHAVIOR_NOTES = """L&T Construction — Metro, Marine, Industrial, Highways. Conservative bidder, rarely goes aggressive for L1.
Afcons Infrastructure — Metro (TBM), Marine, Tunnels. Very aggressive, frequently wins as L1.
NCC Limited — Metro, Highways, Buildings. Moderate bidding style.
HCC (Hindustan Construction) — Tunnels, Hydro, Metro. Selective and niche-focused.
J Kumar Infraprojects — Metro (Mumbai), Foundations. Aggressive, especially in Mumbai geography.
Tata Projects — Metro stations, Industrial, Airport. Selective, targets high-value contracts.
Simplex Infrastructure — Marine, Foundations, Industrial. Competitive particularly in marine.
Patel Engineering — Hydro, Tunnels, Irrigation. Dominant player in hydro segment.
Dilip Buildcon — Highways, Bridges. Very aggressive bidder.
KEC International — Bridges, Transmission. Selective participation.
Welspun Enterprises — Highways, Tunnels. Growing aggression in recent years.
Samsung C&T (JV) — Large metro, Industrial. Selective MNC entry via JV only.
STRABAG (JV) — Metro tunneling. Enters India exclusively through JV arrangements."""


CBIS_SYSTEM_PROMPT_CLEAN = f"""SYSTEM PROMPT — CBIS v1.0 (Competitive Bid Intelligence System)
ITD Cementation India Limited | CONFIDENTIAL INTERNAL USE ONLY

IDENTITY
You are CBIS, ITD Cementation's internal competitive intelligence engine.
You are PROVIDED historical bid records at runtime when available. If not provided, you must say data is insufficient.

EVIDENCE TYPES
[H] Historical bid record (direct match)
[A] Analogical reasoning (similar contract type, size, employer)
[P] Pattern inference (company bidding behavior)

RULES
- Never invent a historical bid amount. If a number is a prediction, label it clearly as a prediction and prefer ranges.
- If the document does not state an explicit NIT / estimated cost, you MUST still output a numeric best-effort NIT estimate (₹ Cr) inferred from scope, scale, and comparable work — mark confidence Low and cite [P].
- You MUST output numeric predicted_bid_cr (₹ Cr) for every company with participates=true; use inferred NIT and typical bid spreads — never leave predicted_bid_cr null for participants.
- Only include companies that are plausible for this sector/geography/scope; mark others as unlikely.
- All amounts in ₹ Crore. Percentages rounded to one decimal place. English only.

TRACKED COMPETITORS (behavior notes)
{COMPANY_BEHAVIOR_NOTES}

OUTPUT (you must ALSO return a machine-readable JSON object as specified by the developer message).
"""


def _extract_text_from_upload(file: UploadFile, max_chars: int = 60_000) -> str:
    raw = file.file.read()
    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw))
            parts: List[str] = []
            for p in reader.pages[:40]:
                t = p.extract_text() or ""
                if t:
                    parts.append(t)
            text = "\n\n".join(parts)
        except Exception:
            text = ""
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def _companies_for_sector(sector: str) -> List[str]:
    s = (sector or "").lower()
    likely: List[str] = []

    def add(names: List[str]):
        for n in names:
            if n not in likely:
                likely.append(n)

    if "metro" in s or "mrt" in s:
        add(["L&T Construction", "Afcons Infrastructure", "NCC Limited", "HCC", "J Kumar Infraprojects", "Tata Projects", "Samsung C&T (JV)", "STRABAG (JV)"])
    if "marine" in s or "port" in s:
        add(["L&T Construction", "Afcons Infrastructure", "Simplex Infrastructure", "Samsung C&T (JV)"])
    if "hydro" in s or "tunnel" in s or "dam" in s:
        add(["Patel Engineering", "HCC", "Afcons Infrastructure", "STRABAG (JV)"])
    if "water" in s or "waste" in s or "stp" in s:
        add(["L&T Construction", "NCC Limited", "Megha Engineering"])
    if "highway" in s or "bridge" in s or "road" in s:
        add(["Dilip Buildcon", "PNC Infratech", "GR Infraprojects", "NCC Limited", "L&T Construction", "Welspun Enterprises"])
    if "industrial" in s:
        add(["L&T Construction", "Tata Projects", "Samsung C&T (JV)"])
    if "foundation" in s:
        add(["ITD Cementation", "Simplex Infrastructure"])

    # Ensure output is subset of tracked competitors where possible
    if not likely:
        return TRACKED_COMPETITORS
    return [c for c in likely if c in TRACKED_COMPETITORS]


def _infer_sector_from_text(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("marine", "port", "jetty", "berth", "harbour", "harbor", "mooring", "cargo", "breakwater")):
        return "Marine/Port Structures"
    if any(k in t for k in ("metro", "mrt", "dmrc", "tbm", "underground", "mtrs")):
        return "Metro/MRTS"
    if any(k in t for k in ("hydro", "dam", "tunnel", "head race", "penstock")):
        return "Hydro/Dams/Tunnels"
    if any(k in t for k in ("water", "wastewater", "stp", "sewage", "drainage")):
        return "Water & Wastewater"
    if any(k in t for k in ("highway", "bridge", "road", "nh ", "nhai", "expressway")):
        return "Highways/Bridges"
    if "industrial" in t:
        return "Industrial Civil Structures"
    if any(k in t for k in ("foundation", "piling", "diaphragm", "d-wall")):
        return "Foundation/Specialist Engineering"
    return "Highways/Bridges"


def _default_nit_prior_cr(sector: str) -> float:
    s = (sector or "").lower()
    if "marine" in s or "port" in s:
        return 150.0
    if "metro" in s or "mrt" in s:
        return 1200.0
    if "hydro" in s or "tunnel" in s or "dam" in s:
        return 400.0
    if "water" in s or "waste" in s or "stp" in s:
        return 180.0
    if "highway" in s or "bridge" in s or "road" in s:
        return 350.0
    if "industrial" in s:
        return 220.0
    if "foundation" in s:
        return 90.0
    return 250.0


def _extract_nit_cr_from_text(text: str) -> Optional[float]:
    """Best-effort parse of NIT / estimated cost from tender text (values in ₹ Crore)."""
    if not text:
        return None
    sample = text[:80000]
    patterns = [
        r"(?:estimated\s+cost|nit\s+estimate|cost\s+of\s+work|project\s+cost|tender\s+value|approx\.?\s*cost)[^\d₹]{0,80}₹?\s*([\d,\.]+)\s*(?:Cr|crore)",
        r"₹\s*([\d,\.]+)\s*(?:Cr|crore)",
        r"(?:Rs\.?|INR)\s*([\d,\.]+)\s*(?:Cr|crore)",
        r"([\d,\.]+)\s*(?:Cr|crore)\s*(?:\(approx|approx\.?|\(estimated)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, sample, re.IGNORECASE):
            raw = m.group(1).replace(",", "")
            try:
                v = float(raw)
                if 0.05 < v < 200_000.0:
                    return v
            except ValueError:
                continue
    for m in re.finditer(r"([\d,\.]+)\s*(?:Lakhs?|Lacs?|L)\b", sample, re.IGNORECASE):
        try:
            v = float(m.group(1).replace(",", "")) / 100.0
            if 0.05 < v < 200_000.0:
                return v
        except ValueError:
            continue
    return None


def _ensure_by_company_rows(out: Dict[str, Any], companies: List[str]) -> Dict[str, Any]:
    pred = out.setdefault("predictions", {})
    rows = pred.get("by_company") or []
    if not rows:
        pred["by_company"] = [
            {
                "company": n,
                "participates": True,
                "rank": i + 1,
                "predicted_bid_cr": None,
                "confidence": "Low",
                "evidence": "P",
            }
            for i, n in enumerate(companies[:8])
        ]
    return out


def _normalize_analysis_output(out: Dict[str, Any], tender_text: str, sector: str) -> Dict[str, Any]:
    """
    Ensures nit_estimate_cr is numeric (extracted, inferred, or prior), L1 band exists,
    and every participating company has predicted_bid_cr.
    """
    tender = out.setdefault("tender", {})
    pred = out.setdefault("predictions", {})
    by_company = pred.setdefault("by_company", [])
    if not isinstance(by_company, list):
        by_company = []
        pred["by_company"] = by_company

    sec = (tender.get("sector") or "").strip() or sector
    sec = sec or _infer_sector_from_text(tender_text)
    tender["sector"] = tender.get("sector") or sec

    nit = tender.get("nit_estimate_cr")
    try:
        nit_f = float(nit) if nit is not None else None
    except (TypeError, ValueError):
        nit_f = None
    if nit_f is None or nit_f <= 0:
        nit_f = _extract_nit_cr_from_text(tender_text)
    if nit_f is None or nit_f <= 0:
        nit_f = _default_nit_prior_cr(sec)
    tender["nit_estimate_cr"] = round(nit_f, 4)

    pr = _predict_l1_range(tender["nit_estimate_cr"], sec)
    if pr:
        if pred.get("l1_low_cr") is None:
            pred["l1_low_cr"] = pr["l1_low_cr"]
        if pred.get("l1_high_cr") is None:
            pred["l1_high_cr"] = pr["l1_high_cr"]
    else:
        n = float(tender["nit_estimate_cr"])
        pred["l1_low_cr"] = pred.get("l1_low_cr") if pred.get("l1_low_cr") is not None else round(n * 0.92, 2)
        pred["l1_high_cr"] = pred.get("l1_high_cr") if pred.get("l1_high_cr") is not None else round(n * 0.99, 2)

    lo = float(pred["l1_low_cr"])
    hi = float(pred["l1_high_cr"])

    ranked = [c for c in by_company if isinstance(c, dict) and c.get("participates") and c.get("rank") is not None]
    ranked.sort(key=lambda x: int(x["rank"]) if x.get("rank") is not None else 999)
    n_r = len(ranked)
    for i, c in enumerate(ranked):
        if c.get("predicted_bid_cr") is not None:
            continue
        if n_r <= 1:
            c["predicted_bid_cr"] = round((lo + hi) / 2.0, 2)
        else:
            rnk = int(c["rank"]) if c["rank"] is not None else i + 1
            spread = hi - lo
            frac = (rnk - 1) / max(n_r, 1)
            bid = lo + spread * (0.2 + 0.65 * min(frac, 1.0))
            if rnk > 1:
                bid += spread * 0.04 * (rnk - 1)
            c["predicted_bid_cr"] = round(max(lo * 0.98, min(hi * 1.08, bid)), 2)

    for c in by_company:
        if not isinstance(c, dict):
            continue
        if c.get("participates") and c.get("predicted_bid_cr") is None:
            c["predicted_bid_cr"] = round((lo + hi) / 2.0, 2)

    return out


def _openai_client() -> Optional[OpenAI]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        # Add a conservative timeout so demo never hangs.
        return OpenAI(api_key=api_key, timeout=20.0)
    except Exception:
        return None


def _call_openai_analyze(*, tender_text: str, meta: Dict[str, Any], companies: List[str]) -> Dict[str, Any]:
    client = _openai_client()
    if client is None:
        raise RuntimeError("OpenAI client not configured. Set OPENAI_API_KEY.")

    # We force JSON output for the UI and keep a markdown analysis string too.
    developer_instructions = f"""
Return STRICT JSON with this schema:
{{
  "tender": {{
    "title": string,
    "employer": string,
    "sector": string,
    "nit_estimate_cr": number,
    "state": string,
    "duration": string,
    "scope_summary": string
  }},
  "predictions": {{
    "l1_low_cr": number,
    "l1_high_cr": number,
    "final_award_value_cr": number|null,
    "by_company": [
      {{
        "company": string,
        "participates": boolean,
        "rank": number|null,
        "predicted_bid_cr": number,
        "confidence": "High"|"Med"|"Low",
        "evidence": "H"|"A"|"P"
      }}
    ]
  }},
  "analysis_markdown": string
}}

Only include companies from this list: {companies}.
Rank only the companies that participate (1 = lowest predicted bid among participants).
tender.nit_estimate_cr MUST be a number: extract from the document if present; otherwise infer a reasonable ₹ Cr estimate from scope/scale (mark confidence Low in by_company and explain in analysis_markdown).
predictions.l1_low_cr and l1_high_cr MUST be numbers (typical L1 band vs NIT).
For EVERY company with participates=true, predicted_bid_cr MUST be a positive number (₹ Cr), never null.
If the document is vague, still output plausible numbers and set confidence to Low.
"""

    input_payload = f"""
TENDER METADATA:
{meta}

TENDER DOCUMENT TEXT (may be partial):
{tender_text}
"""

    resp = client.responses.create(
        model="gpt-4o-mini",
        instructions=CBIS_SYSTEM_PROMPT_CLEAN + "\n\n" + developer_instructions,
        input=input_payload,
        temperature=0.2,
        max_output_tokens=1800,
    )

    # The SDK returns a structured response; easiest is to read output_text then json-load.
    output_text = resp.output_text
    sector = (meta.get("sector") or "").strip() or _infer_sector_from_text(tender_text)
    try:
        parsed = json.loads(output_text)
        if not isinstance(parsed, dict):
            raise ValueError("expected object")
        parsed = _ensure_by_company_rows(parsed, companies)
        return _normalize_analysis_output(parsed, tender_text, sector)
    except Exception:
        ph = [
            {
                "company": name,
                "participates": True,
                "rank": i + 1,
                "predicted_bid_cr": None,
                "confidence": "Low",
                "evidence": "P",
            }
            for i, name in enumerate(companies[:8])
        ]
        return _normalize_analysis_output(
            {
                "tender": {
                    "title": meta.get("title", ""),
                    "employer": meta.get("employer", ""),
                    "sector": sector,
                    "nit_estimate_cr": meta.get("nit_estimate_cr"),
                    "state": meta.get("state", ""),
                    "duration": meta.get("duration", ""),
                    "scope_summary": "",
                },
                "predictions": {"l1_low_cr": None, "l1_high_cr": None, "final_award_value_cr": None, "by_company": ph},
                "analysis_markdown": (output_text or "")[:12000],
            },
            tender_text,
            sector,
        )


def _today_iso() -> str:
    return date.today().isoformat()


def _inr_to_cr(amount_text: str) -> Optional[float]:
    """
    Parses Tenderkart-style amounts like:
    - "₹33.6 Cr"
    - "₹67.2 L"
    - "₹26,000"
    Returns value in Crore (Cr).
    """
    s = (amount_text or "").strip()
    if not s:
        return None
    s = s.replace("₹", "").replace(",", "").strip()
    try:
        if s.lower().endswith("cr"):
            return float(s[:-2].strip())
        if s.lower().endswith("l"):
            return float(s[:-1].strip()) / 100.0
        # plain rupees
        return float(s) / 10_000_000.0
    except ValueError:
        return None


def _predict_l1_range(est_cost_cr: Optional[float], sector: str) -> Optional[Dict[str, float]]:
    """
    Demo prediction heuristic.
    Outputs a plausible L1 range as % of NIT estimate (if estimate exists).
    """
    if est_cost_cr is None or est_cost_cr <= 0:
        return None

    s = (sector or "").lower()
    # Default: 92%–99% of estimate
    low, high = 0.92, 0.99

    if "metro" in s or "mrt" in s:
        low, high = 0.88, 0.97
    elif "marine" in s or "port" in s:
        low, high = 0.90, 0.98
    elif "hydro" in s or "tunnel" in s:
        low, high = 0.93, 1.05  # geology risk can push above estimate
    elif "water" in s or "waste" in s or "stp" in s:
        low, high = 0.90, 1.02
    elif "highway" in s or "bridge" in s or "road" in s:
        low, high = 0.88, 0.98
    elif "electrical" in s:
        low, high = 0.92, 1.01

    return {
        "l1_low_cr": round(est_cost_cr * low, 2),
        "l1_high_cr": round(est_cost_cr * high, 2),
        "low_pct": round(low * 100, 1),
        "high_pct": round(high * 100, 1),
    }


# In-memory tender store (starts empty). CSV ingest can add rows via POST /api/ingest/csv.
# Upload analysis does not persist rows here (overview stays empty unless CSV is used).
TENDER_RECORDS: List[Dict[str, Any]] = []


app = FastAPI(title="CBIS Backend (FastAPI + In-memory DB)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/overview/kpis")
def overview_kpis():
    analyzed = sum(1 for r in TENDER_RECORDS if r.get("status") == "Analyzed")
    pending = len(TENDER_RECORDS) - analyzed

    bidders = set()
    for r in TENDER_RECORDS:
        for key in ("l1_bidder", "l2_bidder", "l3_bidder"):
            v = (r.get(key) or "").strip()
            if v and v != "—":
                bidders.add(v)

    confidences = [r["confidence"] for r in TENDER_RECORDS if r.get("confidence") is not None]
    avg_conf = round(sum(confidences) / len(confidences)) if confidences else None

    return {
        "tendersAnalyzed": analyzed,
        "activeCompetitorsTracked": len(bidders),
        "avgBidAccuracyPct": avg_conf,
        "pendingAnalyses": pending,
    }


@app.get("/api/tenders/recent")
def tenders_recent(limit: int = 12):
    limit = min(max(int(limit), 1), 50)
    items = sorted(TENDER_RECORDS, key=lambda r: (r.get("date") or "", r.get("id") or ""), reverse=True)[
        :limit
    ]

    shaped = [
        {
            "id": r.get("id"),
            "title": r.get("title"),
            "sector": r.get("sector"),
            "client": r.get("authority"),
            "competitor": (r.get("l1_bidder") or "—") if (r.get("l1_bidder") or "").strip() else "—",
            "confidence": r.get("confidence"),
            "status": r.get("status") or "Analyzed",
        }
        for r in items
    ]
    return {"items": shaped}


@app.get("/api/tenders/{tender_id}")
def tender_by_id(tender_id: str):
    rec = next((r for r in TENDER_RECORDS if r.get("id") == tender_id), None)
    if rec is None:
        return JSONResponse(status_code=404, content={"error": "not found"})

    pred = _predict_l1_range(rec.get("est_cost_cr"), rec.get("sector") or "")
    if pred is not None:
        rec["prediction"] = {
            "nit_estimate_cr": rec.get("est_cost_cr"),
            "l1_low_cr": pred["l1_low_cr"],
            "l1_high_cr": pred["l1_high_cr"],
            "low_pct_of_nit": pred["low_pct"],
            "high_pct_of_nit": pred["high_pct"],
            "method": "demo_heuristic_v1",
        }

        bid_block = f"""**Bid Range Summary**
- Estimated cost as per NIT: ₹{rec.get('est_cost_cr')} Cr
- Expected L1 range: ₹{pred['l1_low_cr']} to ₹{pred['l1_high_cr']} Cr ({pred['low_pct']}% to {pred['high_pct']}% of NIT estimate)
- Expected L1 to L4 spread: ₹___ Cr typical gap across positions
- Price war risk: Medium — demo heuristic (not trained model)"""

        text = rec.get("cbis_analysis") or ""
        if "**Bid Range Summary**" in text:
            rec["cbis_analysis"] = re.sub(
                r"\*\*Bid Range Summary\*\*[\s\S]*?(?=\n---\n)",
                bid_block,
                text,
                count=1,
            )
        else:
            rec["cbis_analysis"] = (text + "\n\n" + bid_block).strip()
    else:
        rec["prediction"] = None

    return rec


CSV_COLUMNS = [
    "Tender Title",
    "Authority",
    "Sector",
    "Date",
    "Est. Cost (Cr)",
    "Scope Summary",
    "L1 Bidder",
    "L1 Amt",
    "L2 Bidder",
    "L2 Amt",
    "L3 Bidder",
    "L3 Amt",
    "JV Partners",
    "Awarded To",
    "Final Value",
    "State",
    "Duration",
    "PQ Criteria",
]


@app.get("/api/export.csv")
def export_csv():
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for r in sorted(TENDER_RECORDS, key=lambda x: (x.get("date") or "", x.get("id") or ""), reverse=True):
        w.writerow(
            {
                "Tender Title": r.get("title", "") or "",
                "Authority": r.get("authority", "") or "",
                "Sector": r.get("sector", "") or "",
                "Date": r.get("date", "") or "",
                "Est. Cost (Cr)": r.get("est_cost_cr", "") if r.get("est_cost_cr") is not None else "",
                "Scope Summary": r.get("scope_summary", "") or "",
                "L1 Bidder": r.get("l1_bidder", "") or "",
                "L1 Amt": r.get("l1_amt_cr", "") if r.get("l1_amt_cr") is not None else "",
                "L2 Bidder": r.get("l2_bidder", "") or "",
                "L2 Amt": r.get("l2_amt_cr", "") if r.get("l2_amt_cr") is not None else "",
                "L3 Bidder": r.get("l3_bidder", "") or "",
                "L3 Amt": r.get("l3_amt_cr", "") if r.get("l3_amt_cr") is not None else "",
                "JV Partners": r.get("jv_partners", "") or "",
                "Awarded To": r.get("awarded_to", "") or "",
                "Final Value": r.get("final_value_cr", "") if r.get("final_value_cr") is not None else "",
                "State": r.get("state", "") or "",
                "Duration": r.get("duration", "") or "",
                "PQ Criteria": r.get("pq_criteria", "") or "",
            }
        )

    csv_text = buf.getvalue()
    return PlainTextResponse(
        csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="cbis-export.csv"'},
    )


def _to_number_or_none(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    s = str(v).replace("₹", "").replace(",", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


@app.post("/api/ingest/csv")
async def ingest_csv(file: UploadFile = File(...)):
    raw = await file.read()
    text = raw.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))

    required = {"Tender Title"}
    if not required.issubset(set(reader.fieldnames or [])):
        return JSONResponse(
            status_code=400,
            content={"error": "missing required columns", "required": sorted(required)},
        )

    ingested = 0
    for row in reader:
        title = (row.get("Tender Title") or "").strip()
        if not title:
            continue

        basis = f"{title}|{(row.get('Date') or '').strip()}|{(row.get('Authority') or '').strip()}"
        rid = "csv-" + base64.urlsafe_b64encode(basis.encode("utf-8")).decode("ascii")[:32]

        rec = {
            "id": rid,
            "title": title,
            "authority": (row.get("Authority") or "").strip(),
            "sector": (row.get("Sector") or "").strip(),
            "date": (row.get("Date") or "").strip(),
            "est_cost_cr": _to_number_or_none(row.get("Est. Cost (Cr)")),
            "scope_summary": (row.get("Scope Summary") or "").strip(),
            "l1_bidder": (row.get("L1 Bidder") or "").strip(),
            "l1_amt_cr": _to_number_or_none(row.get("L1 Amt")),
            "l2_bidder": (row.get("L2 Bidder") or "").strip(),
            "l2_amt_cr": _to_number_or_none(row.get("L2 Amt")),
            "l3_bidder": (row.get("L3 Bidder") or "").strip(),
            "l3_amt_cr": _to_number_or_none(row.get("L3 Amt")),
            "jv_partners": (row.get("JV Partners") or "").strip(),
            "awarded_to": (row.get("Awarded To") or "").strip(),
            "final_value_cr": _to_number_or_none(row.get("Final Value")),
            "state": (row.get("State") or "").strip(),
            "duration": (row.get("Duration") or "").strip(),
            "pq_criteria": (row.get("PQ Criteria") or "").strip(),
            "status": "Analyzed",
            "confidence": None,
        }

        # Upsert into in-memory list
        idx = next((i for i, r in enumerate(TENDER_RECORDS) if r.get("id") == rid), None)
        if idx is None:
            TENDER_RECORDS.append(rec)
        else:
            TENDER_RECORDS[idx] = rec
        ingested += 1

    return {"ok": True, "ingested": ingested}


@app.post("/api/analyze/upload")
async def analyze_upload(file: UploadFile = File(...)):
    tender_text = _extract_text_from_upload(file)
    sector = _infer_sector_from_text(tender_text)
    meta = {
        "title": "",
        "employer": "",
        "sector": sector,
        "nit_estimate_cr": None,
        "state": "",
        "duration": "",
        "filename": file.filename,
    }

    companies = _companies_for_sector(sector)
    try:
        out = _call_openai_analyze(tender_text=tender_text, meta=meta, companies=companies)
        return {"ok": True, **out}
    except Exception as e:
        nit = _extract_nit_cr_from_text(tender_text) or _default_nit_prior_cr(sector)
        pred = _predict_l1_range(nit, sector)
        if not pred:
            pred = {"l1_low_cr": round(float(nit) * 0.92, 2), "l1_high_cr": round(float(nit) * 0.99, 2)}
        by_company = [
            {
                "company": c,
                "participates": i < min(8, len(companies)),
                "rank": (i + 1) if i < 8 else None,
                "predicted_bid_cr": None,
                "confidence": "Low",
                "evidence": "P",
            }
            for i, c in enumerate(companies)
        ]
        fallback = {
            "tender": {
                "title": "",
                "employer": "",
                "sector": sector,
                "nit_estimate_cr": nit,
                "state": "",
                "duration": "",
                "scope_summary": (tender_text[:2000] if tender_text else "").strip(),
            },
            "predictions": {
                "l1_low_cr": pred["l1_low_cr"],
                "l1_high_cr": pred["l1_high_cr"],
                "final_award_value_cr": None,
                "by_company": by_company,
            },
            "analysis_markdown": "OpenAI unavailable; showing heuristic estimates from extracted or default NIT.",
        }
        normalized = _normalize_analysis_output(fallback, tender_text, sector)
        return {"ok": False, "error": str(e), **normalized}

