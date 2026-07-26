# backend.py
import os
import json
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import boto3
import logging
from typing import Optional
from flask import request
import json, datetime
import re
from typing import List, Optional, Tuple
import io
import re
import math

# ---------------- Config & Logging ----------------
load_dotenv()  # loads AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION from .env if present
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"  # Claude Sonnet model id (Bedrock)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend")

# ---------------- AWS Session & Bedrock client ----------------
session = boto3.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=AWS_REGION,
)
bedrock = session.client("bedrock-runtime")

# ---------------- Flask App ----------------
app = Flask(__name__, static_folder=".")
CORS(app)  # enable CORS for local development; restrict in production

# ---------------- Utilities ----------------
def call_claude(prompt_text: str, max_tokens: int = 900, temperature: float = 0.7) -> str:
    """
    Call Anthropic Claude (via Bedrock) with the correct Claude request shape.
    Returns the text response (raises Exception on failure).
    """
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "system": "You are a pragmatic, empathetic personal finance advisor for Indian users. Keep language simple and actionable.",
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    logger.info("Invoking Bedrock Claude model...")
    resp = bedrock.invoke_model(
        modelId=MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )

    raw = resp["body"].read().decode("utf-8")
    try:
        resp_json = json.loads(raw)
    except Exception:
        # if response is not JSON, return raw
        logger.error("Bedrock returned non-json response")
        raise RuntimeError(f"Unexpected non-JSON response: {raw[:1000]}")

    # Robust parsing for common Bedrock/Claude response shapes
    # 1) Try content[0].text (common)
    if isinstance(resp_json, dict):
        content = resp_json.get("content")
        if isinstance(content, list) and len(content) > 0:
            first = content[0]
            text = first.get("text") or first.get("output_text")
            if text:
                return text

        # 2) Try results array (other models/versions)
        results = resp_json.get("results")
        if isinstance(results, list) and len(results) > 0:
            maybe = results[0].get("outputText") or results[0].get("content")
            if maybe:
                return maybe

        # 3) fallback top-level fields
        if "outputText" in resp_json:
            return resp_json["outputText"]
        if "text" in resp_json:
            return resp_json["text"]

    # If we get here, we didn't find the expected field — raise with debugging info
    logger.error("Could not parse Bedrock response JSON for text output")
    raise RuntimeError(f"Could not parse model response. Raw JSON (truncated): {json.dumps(resp_json)[:2000]}")


def build_prompt_from_payload(payload: dict) -> str:
    """
    Build a carefully structured prompt for Claude using payload fields.
    """
    age = payload.get("age", "N/A")
    monthly_income = payload.get("monthly_income", 0)
    current_savings = payload.get("current_savings", 0)
    risk = payload.get("risk", "Medium")
    goal = payload.get("goal", "No goal provided")
    expenses = payload.get("expenses", {})  # optional dict of expense categories

    expense_breakdown = ", ".join([f"{k}:{v}" for k, v in (expenses.items() if isinstance(expenses, dict) else [])]) or "Not provided"

    prompt = f"""
You are a kind and practical financial advisor for Indian users. Use the user's details to write a short, plain-language, actionable financial plan.

User details:
- Age: {age}
- Monthly income (INR): ₹{monthly_income}
- Current savings (INR): ₹{current_savings}
- Risk preference: {risk}
- Monthly expenses: {expense_breakdown}
- Goal: {goal}

Instructions:
1) Start with a one-sentence empathetic acknowledgement.
2) Calculate monthly disposable income = income - expenses (if breakdown provided) and comment on saving capacity.
3) If the goal contains a numeric amount and timeline, estimate the monthly contribution required (assume ~8% annual return) and show the simple monthly savings required.
4) Provide a simple allocation recommendation: emergency fund, goal-savings (SIP/FD), retirement, buffer. Use percentages and one-sentence rationale.
5) Provide 3-5 immediate action steps the user can take today.
6) Keep language plain, avoid jargon; if you mention SIP/PPF/FD, give a one-line explanation.
7) Keep the response ~300-600 words and end with an encouraging line.
"""
    return prompt.strip()

import re
from typing import List, Optional, Tuple

def _normalize_number_str(s: str) -> Optional[int]:
    """
    Clean number string (remove ₹, commas, whitespace, decimals) and convert to int.
    Return None if conversion fails or number is too small.
    """
    if not s:
        return None
    s = s.strip()
    # remove currency symbols and common separators
    s = re.sub(r"[₹Rs\.\s,]+", "", s, flags=re.IGNORECASE)
    # if contains letters or unexpected chars after cleaning, bail
    if not re.match(r"^\d+(\.\d+)?$", s):
        return None
    # drop decimals
    if "." in s:
        s = s.split(".")[0]
    try:
        val = int(s)
        return val
    except:
        return None

def _find_all_number_candidates(text: str) -> List[Tuple[int, str]]:
    """
    Return list of (int_value, original_string) for number-like substrings found in text.
    Filters out values < 1000 (too small to be a monthly salary in most cases).
    """
    candidates = []
    # patterns: ₹12,34,567 or 1,234,567.00 or 1234567 ; also allow 'Rs' prefix
    raw_matches = re.findall(r"(?:₹\s?|Rs\.?\s?)?[\d{1,3},]*(?:\d+)(?:\.\d+)?", text, flags=re.IGNORECASE)
    for raw in raw_matches:
        cleaned = _normalize_number_str(raw)
        if cleaned and cleaned >= 1000:
            candidates.append((cleaned, raw))
    # deduplicate by value
    seen = set()
    unique = []
    for v, raw in candidates:
        if v not in seen:
            seen.add(v)
            unique.append((v, raw))
    # sort descending by value
    unique.sort(key=lambda x: x[0], reverse=True)
    return unique

def _find_keyword_hits(text_lines: List[str], keywords: List[str]) -> List[Tuple[int,int,str]]:
    """
    For each line, if it contains any keyword, return (line_index, keyword_index, line_text)
    """
    hits = []
    for idx, line in enumerate(text_lines):
        low = line.lower()
        for k_idx, kw in enumerate(keywords):
            if kw in low:
                hits.append((idx, k_idx, line))
    return hits

def find_salary_from_text(extracted_text: str) -> Optional[int]:
    """
    Improved salary detection:
    - splits text into lines
    - searches for lines containing salary-like keywords (net pay, take home, salary, gross, total)
    - from those lines (and nearby +/-2 lines) picks number candidates
    - scoring: prefer 'net pay' or 'take home' matches; otherwise prefer largest candidate but with context
    - returns integer salary (monthly) or None
    """
    if not extracted_text:
        return None

    lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
    # common payroll keywords (ordered by priority)
    keywords = [
        "take home", "take-home", "net pay", "net salary", "net amount", "net ",
        "netpay", "monthly salary", "monthly gross", "monthly", "salary", "gross pay",
        "gross salary", "total", "amount", "payable", "in hand"
    ]

    # find all numeric candidates in entire text
    all_candidates = _find_all_number_candidates(extracted_text)  # sorted desc
    # debug: if you want to inspect candidates, uncomment/log these
    # print("ALL CANDIDATES:", all_candidates)

    # look for keyword hits
    hits = _find_keyword_hits(lines, keywords)
    # search numbers in hit lines and in nearby lines (window)
    window = 2
    contextual_candidates = []
    for line_idx, kw_idx, line_text in hits:
        # gather lines in window
        start = max(0, line_idx - window)
        end = min(len(lines) - 1, line_idx + window)
        window_text = " ".join(lines[start:end+1])
        found = _find_all_number_candidates(window_text)
        for v, raw in found:
            # carry context: which keyword matched (priority)
            contextual_candidates.append((v, raw, keywords[kw_idx], line_idx))

    # If we found contextual candidates, pick best by heuristic:
    if contextual_candidates:
        # prefer candidates whose keyword is high-priority (earlier in keywords list)
        # and prefer candidates that are not huge outliers (e.g., extremely large annual numbers)
        # We'll score as (keyword_priority, -abs(log_ratio_to_median), value) for tie-break
        values = [c[0] for c in contextual_candidates]
        median = values[len(values)//2] if values else None

        scored = []
        for v, raw, kw, li in contextual_candidates:
            kw_pri = keywords.index(kw) if kw in keywords else len(keywords)
            # penalty for being very far from median (if median exists)
            penalty = 0
            if median:
                try:
                    ratio = v / (median if median>0 else 1)
                    penalty = abs(math.log(max(ratio, 1e-6)))
                except:
                    penalty = 0
            scored.append(((kw_pri, penalty, -v), (v, raw, kw, li)))
        # pick lowest score (best)
        scored.sort(key=lambda x: x[0])
        best = scored[0][1][0]
        return int(best)

    # if no contextual hits, fallback to heuristics:
    # 1) if there's a very plausible single large candidate (largest >> others), choose it
    if all_candidates:
        if len(all_candidates) == 1:
            return int(all_candidates[0][0])
        # compare largest vs second largest
        largest = all_candidates[0][0]
        second = all_candidates[1][0] if len(all_candidates) > 1 else 0
        if second == 0 or largest / (second + 1) >= 3:
            # largest is at least 3x second -> likely correct
            return int(largest)
        # otherwise pick a candidate that looks like a monthly salary:
        # many monthly salaries are between 5,000 and 1,000,000 (₹). Prefer values in that range.
        plausible = [v for v, raw in all_candidates if 3000 <= v <= 2000000]
        if plausible:
            return int(plausible[0])
        # final fallback: return largest
        return int(largest)

    return None

# --- PDF text extraction and currency parsing helpers ---
def extract_text_from_pdf_bytes(file_bytes: bytes) -> str:
    """
    Try AWS Textract first (if available). If Textract fails or isn't configured,
    fall back to a simple PyPDF2 text extraction.
    Returns extracted text as a string (may be empty).
    """
    # Try Textract if client available
    try:
        textract_client = session.client("textract")
        resp = textract_client.analyze_document(Document={"Bytes": file_bytes}, FeatureTypes=["TABLES", "FORMS"])
        lines = []
        for block in resp.get("Blocks", []):
            if block.get("BlockType") == "LINE":
                lines.append(block.get("Text", ""))
        text = "\n".join(lines)
        if text.strip():
            return text
    except Exception as e:
        # Textract might not be available or could fail — fall back to PyPDF2
        app.logger.debug("Textract not used or failed: %s", str(e))

    # Fallback: try PyPDF2
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for p in reader.pages:
            try:
                pages_text.append(p.extract_text() or "")
            except Exception:
                # skip page on error
                continue
        return "\n".join(pages_text)
    except Exception as e:
        app.logger.warning("PyPDF2 extraction failed: %s", str(e))
        return ""
    


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_ID, "region": AWS_REGION})


@app.route("/", methods=["GET"])
def serve_index():
    # Serves index.html from current directory if present
    try:
        return send_from_directory(".", "index.html")
    except Exception:
        return "<h3>Backend running. Place index.html in the same directory to serve UI.</h3>", 200


@app.route("/generate", methods=["POST"])
def generate():
    """
    Accepts:
      - multipart/form-data with 'payload' (JSON string) and optional 'salary_file' (PDF)
      - or JSON body (application/json) with keys:
          age, monthly_income_manual, current_savings, goal, risk, other_incomes, expenses
    Returns JSON: { plan: "...", detected_salary: int_or_null, monthly_income_used: int, total_expenses: int }
    """
    # 1) Load payload (supports form-data or JSON)
    payload = None
    if request.content_type and request.content_type.startswith("multipart/form-data"):
        payload_str = request.form.get("payload")
        if not payload_str:
            return jsonify({"error": "Missing 'payload' field in form-data"}), 400
        try:
            payload = json.loads(payload_str)
        except Exception as e:
            return jsonify({"error": "Invalid JSON in payload field", "detail": str(e)}), 400
    else:
        payload = request.get_json(silent=True)
        if not payload:
            return jsonify({"error": "Missing JSON body"}), 400

    # 2) Check for uploaded salary file and try to detect salary
    salary_value = None
    file = request.files.get("salary_file")
    if file:
        try:
            file_bytes = file.read()
            extracted_text = extract_text_from_pdf_bytes(file_bytes)
            # optional: log extracted_text for debugging (first N chars)
            app.logger.info("Extracted text sample: %s", extracted_text[:2000])

            salary_value = find_salary_from_text(extracted_text)
            if salary_value:
                app.logger.info("Salary detected from PDF: %s", salary_value)
            else:
                app.logger.info("No salary detected from PDF; candidates: %s", _find_all_number_candidates(extracted_text)[:10])
                app.logger.info("Detected salary from PDF: %s", salary_value)
        except Exception as e:
            app.logger.warning("Failed to process uploaded salary file: %s", str(e))
            salary_value = None

    # 3) Determine monthly income to use
    monthly_income_manual = payload.get("monthly_income_manual") or payload.get("monthly_income") or 0
    # If other_incomes array exists, sum them
    other_incomes = payload.get("other_incomes", [])  # expected list of {name,amount}
    try:
        total_other_income = sum([float(it.get("amount", 0)) for it in other_incomes]) if isinstance(other_incomes, list) else 0
    except Exception:
        total_other_income = 0

    # prefer detected salary (if present), else manual
    chosen_salary = int(salary_value) if salary_value else int(monthly_income_manual or 0)
    total_monthly_income = chosen_salary + int(total_other_income)

    # 4) Normalize expenses shape: payload may provide dict or list
    expenses = payload.get("expenses", {})
    if isinstance(expenses, list):
        # expecting list of {"name": "...", "amount": 123}
        exp_dict = {}
        for item in expenses:
            try:
                name = item.get("name")
                amt = float(item.get("amount", 0))
                if name:
                    exp_dict[name] = exp_dict.get(name, 0) + amt
            except Exception:
                continue
        expenses = exp_dict
    elif not isinstance(expenses, dict):
        expenses = {}

    total_expenses = int(sum([float(v) for v in expenses.values()])) if expenses else 0

    # 5) Build enriched payload for prompt builder
    enriched = {
        "age": payload.get("age"),
        "monthly_income": int(total_monthly_income),
        "current_savings": int(payload.get("current_savings", 0)),
        "risk": payload.get("risk", "Medium"),
        "goal": payload.get("goal", ""),
        "expenses": expenses
    }

    # 6) Build prompt and call Claude
    try:
        prompt = build_prompt_from_payload(enriched)
        claude_text = call_claude(prompt, max_tokens=900, temperature=0.65)
        # ---------- Visualization / Meta data section ----------
        # Helper to compute monthly contribution for goal
        def monthly_contribution(fv, years, annual_return=0.08):
            n = int(max(1, years) * 12)
            r = (1 + annual_return) ** (1/12) - 1
            if r == 0:
                return fv / n
            factor = ((1 + r) ** n - 1) / r
            return fv / factor

        # Parse goal details if possible
        import re
        goal_text = enriched.get("goal", "")
        goal_amount = None
        goal_years = 5  # default

        # try to detect amount like ₹50,00,000 or 5000000
        amt_match = re.search(r"₹?\s?([\d,]{4,})", goal_text)
        if amt_match:
            goal_amount = int(re.sub(r"[₹,\s]", "", amt_match.group(1)))
        # try to detect years (e.g. 'in 5 years')
        yrs_match = re.search(r"(\d+)\s*years?", goal_text.lower())
        if yrs_match:
            goal_years = int(yrs_match.group(1))

        # compute monthly required to reach goal
        monthly_required = None
        projection = []
        if goal_amount:
            monthly_required = int(monthly_contribution(goal_amount, goal_years))

        # compute disposable & allocations
        disposable = max(0, total_monthly_income - total_expenses)
        allocations = {
            "Emergency Fund": 0.25,
            "Goal Savings": 0.40,
            "Retirement": 0.20,
            "Buffer/Fun": 0.15
        }
        alloc_amounts = {k: int(disposable * v) for k, v in allocations.items()}

        # generate projection (savings growth)
        months = goal_years * 12
        monthly_contrib = alloc_amounts.get("Goal Savings", monthly_required or 0)
        balance = 0
        annual_return = 0.08
        r = (1 + annual_return) ** (1/12) - 1
        projection = []
        for m in range(1, months + 1):
            balance = balance * (1 + r) + monthly_contrib
            projection.append({"month": m, "balance": int(balance)})

        # ---------- end visualization meta block ----------
        return jsonify({
            "plan": claude_text,
            "detected_salary": salary_value,
            "monthly_income_used": total_monthly_income,
            "total_expenses": total_expenses,
            "meta": {
                "monthly_required": monthly_required,
                "disposable": disposable,
                "allocations": alloc_amounts,
                "alloc_percent": allocations,
                "projection": projection,
                "monthly_income": total_monthly_income,
                "total_expenses": total_expenses
            }
        })

    except Exception as exc:
        app.logger.exception("Error generating plan")
        return jsonify({"error": str(exc)}), 500
    



# ---------------- Main ----------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    logger.info(f"Starting backend on http://127.0.0.1:{port} (Region={AWS_REGION}, Model={MODEL_ID})")
    app.run(host="127.0.0.1", port=port, debug=True)
