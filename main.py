# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import re
from tier2 import Tier2Semantic



app = FastAPI(
    title="Procurement Barrier Analysis API (Rule-based MVP)",
    description="Detects high/medium/low barrier phrases in tender text and returns a barrier score."
)

class TenderAnalysisRequest(BaseModel):
    tender_text: str

class TenderPhrase(BaseModel):
    rule: str
    phrase: str
    start: int
    end: int
    points: int
    severity: str

class TenderAnalysisResponse(BaseModel):
    barrier_score: int
    flagged_phrases: List[Dict[str, Any]]
    recommendation: str

RULES = [
    ("trading_history_high", r"\bminimum(?: of)?\s*(?:\b|the\s*)?(?:1[0-9]|\d{2,})\s*years?\b", 15, "high"), # Simplified regex for 10+
    ("trading_history_med", r"\bminimum(?: of)?\s*(?:5|6|7|8|9)\s*years?\b", 8, "medium"),
    ("insurance_high", r"(professional indemnity|public liability).*?£\s*(?:2[0-9]|[3-9]\d|[1-9]\d{2})\s*m", 12, "high"),
    ("insurance_med", r"(professional indemnity|public liability).*?£\s*(?:1[0-9])\s*m", 8, "medium"), # Matches 10-19
    ("turnover_high", r"turnover.*?£\s*(?:50|[6-9]\d|[1-9]\d{2})\s*m", 12, "high"),
    ("turnover_med", r"turnover.*?£\s*(?:10|[1-4]\d)\s*m", 8, "medium"),
    ("multiple_certs", r"(ISO\s*9001.*ISO\s*27001|Cyber Essentials Plus)", 12, "high"),
    # NEW: Catch single certifications as Medium barrier
    ("single_cert", r"(ISO\s*9001|ISO\s*27001|ISO\s*14001)", 5, "medium"), 
    ("tight_deadlines", r"(no extensions|zero tolerance|mobilization.*?48\s*hours)", 10, "high"),
    ("staff_reqs", r"must employ at least\s*\d+\s*full-?time", 10, "high"),
    ("penalties", r"(performance bond|liquidated damages)", 10, "high"),
    ("sole_source", r"(sole source|proprietary|must use materials from)", 10, "high"),
    # MODIFIED: Bumped to 10 points to match 'High Barrier' category in guide
    ("geographic", r"(must maintain offices|operate from specific locations|own equipment valued)", 10, "high"),
]


def detect_phrases_tier2(text: str) -> List[Dict[str, Any]]:
    model = Tier2Semantic()

    results = model.analyze(text)
    return list(results)


def detect_phrases(text: str) -> List[Dict[str, Any]]:
    """
    Scan the text using RULES and return list of flagged phrase dicts:
    {rule, phrase, start, end, points, severity}
    """
    if not text:
        return []
    flagged = []
    for name, pattern, points, severity in RULES:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            snippet = text[m.start():m.end()].strip()
            flagged.append({
                "rule": name,
                "phrase": snippet,
                "start": m.start(),
                "end": m.end(),
                "points": points,
                "severity": severity
            })

    # Generic catch for "minimum X years" not captured earlier
    for m in re.finditer(r"\bminimum(?: of)?\s*(\d{1,2})\s*years?\b", text, flags=re.IGNORECASE):
        years = int(m.group(1))
        if years > 10:
            pts = 15
            sev = "high"
        elif years >= 5:
            pts = 8
            sev = "medium"
        else:
            pts = 3
            sev = "low"
        snippet = text[m.start():m.end()].strip()
        flagged.append({
            "rule": "minimum_years_generic",
            "phrase": snippet,
            "start": m.start(),
            "end": m.end(),
            "points": pts,
            "severity": sev
        })

    # De-duplicate overlapping/identical findings by (phrase, start)
    unique = {}
    for f in flagged:
        key = (f["phrase"].lower(), f["start"])
        if key not in unique:
            unique[key] = f
        else:
            # keep the record with higher points
            if f["points"] > unique[key]["points"]:
                unique[key] = f
    return list(unique.values())

def calculate_score(flagged_list: List[Dict[str, Any]]) -> int:
    """
    Sum points, dampen repeated identical phrases (repeat = 50% points),
    clamp to 0-100.
    """
    if not flagged_list:
        return 0
    total = 0
    counts = {}
    for f in flagged_list:
        k = f["phrase"].lower()
        counts[k] = counts.get(k, 0) + 1
        if counts[k] == 1:
            total += f["points"]
        else:
            total += int(f["points"] * 0.5)  # half points for repeats
    total = max(0, min(100, total))
    return total

@app.get("/")
def read_root():
    return {
        "message": "Procurement Barrier Analysis API (Rule-based MVP)",
        "status": "running",
        "endpoints": {"POST /analyze_tender": "Accepts {'tender_text': '<text>'}"}
    }

@app.post("/analyze_tender", response_model=TenderAnalysisResponse)
def analyze_tender(request: TenderAnalysisRequest):
    if not request.tender_text or not request.tender_text.strip():
        raise HTTPException(status_code=400, detail="tender_text cannot be empty")

    text = request.tender_text
    flagged = detect_phrases(text)
    barrier_score = calculate_score(flagged)

    if barrier_score >= 76:
        recommendation = "Very high barrier risk - strongly recommend review and revision"
    elif barrier_score >= 51:
        recommendation = "High barrier risk - recommend review for SME accessibility"
    elif barrier_score >= 26:
        recommendation = "Medium barrier risk - consider reviewing requirements"
    else:
        recommendation = "Low barrier risk - tender appears SME-friendly"

    # sort flagged by points desc for nicer output
    flagged_sorted = sorted(flagged, key=lambda x: -x["points"])
    return TenderAnalysisResponse(
        barrier_score=barrier_score,
        flagged_phrases=flagged_sorted,
        recommendation=recommendation
    )

@app.get("/analyze_given_tender")
def analyze_given_tender():
    result = {}
    file_path = r"data\sample_tender_documents.json"
    import json
    with open(file_path, 'r') as f:
        tenders = json.load(f)
    for tender in tenders:
        text = tender.get("text", "")
        flagged = detect_phrases(text)
        barrier_score = calculate_score(flagged)
        tender['barrier_score'] = barrier_score
        tender['flagged_phrases'] = flagged
        #append id as key and list of flagged phrases, barrier score as value to result
        result[tender.get("id", "unknown")] = {
            "barrier_score": barrier_score,
            "flagged_phrases": flagged
        }
    return result

@app.post("/analyze_tender_tier2")
def analyze_tender_tier2(request: TenderAnalysisRequest):
    if not request.tender_text or not request.tender_text.strip():
        raise HTTPException(status_code=400, detail="tender_text cannot be empty")

    text = request.tender_text
    flagged = detect_phrases_tier2(text)
    return {"results": flagged}
    
@app.get("/analyze_given_tender_tier2")
def analyze_given_tender_tier2():
    result = {}
    file_path = r"data\sample_tender_documents.json"
    import json
    with open(file_path, 'r') as f:
        tenders = json.load(f)
    for tender in tenders:
        text = tender.get("text", "")
        flagged = detect_phrases_tier2(text)
        tender['tier2_results'] = flagged
        #append id as key and list of flagged phrases, barrier score as value to result
        result[tender.get("id", "unknown")] = {
            "tier2_results": flagged
        }
    return result