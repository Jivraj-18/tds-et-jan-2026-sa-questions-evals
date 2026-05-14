#!/usr/bin/env python3
"""
Grade student short-answer exam responses using Gemini 2.5 Flash.

Usage:
    source .venv/bin/activate
    python3 grade_responses.py

Outputs (in ./output/):
    graded_results.csv  — anonymized scores + reasoning (safe to push)
    user_id_map.csv     — hall_ticket ↔ user_id mapping (DO NOT push to GitHub)
"""

import asyncio
import csv
import json
import os
import hashlib
from pathlib import Path
from google import genai
from google.genai import types

# ── Config ───────────────────────────────────────────────────────────────────

INPUT_CSV = Path(__file__).parent / "final_response_row_wise (5).csv"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

GRADED_CSV   = OUTPUT_DIR / "graded_results.csv"
USER_MAP_CSV = OUTPUT_DIR / "user_id_map.csv"   # INTERNAL — do not push
CHECKPOINT   = OUTPUT_DIR / ".checkpoint.json"  # resume support

MODEL       = "gemini-2.5-flash"
SALT        = "tds-et-2026"   # change to re-randomise user IDs
CONCURRENCY = 20              # simultaneous Gemini API calls

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# ── Comprehension passages ───────────────────────────────────────────────────

COMP_S1 = """\
A student develops a sentiment analysis API using FastAPI. The endpoint
behaves inconsistently with invalid inputs: if `text` is missing the API
fails silently; if `text` is empty ("") it always returns "positive".

app.py:
    from fastapi import FastAPI
    app = FastAPI()

    @app.get('/sentiment')
    def analyze(text):
        result = {"label": "positive", "score": 0.95}
        return result
"""

COMP_S2 = """\
A developer deploys an ML text-classification service on Hugging Face
Docker Spaces. The container boots slowly and crashes during initialisation.

Dockerfile:
    FROM python:3.10
    WORKDIR /app
    COPY . .
    RUN pip install transformers fastapi
    CMD ["python", "app.py"]

app.py:
    from transformers import pipeline
    from fastapi import FastAPI

    app = FastAPI()
    model = pipeline("text-classification")  # global initialisation

    @app.get("/classify")
    def classify(text: str):
        return model(text)
"""

# ── Per-question config ──────────────────────────────────────────────────────
#
# rubric: three named criteria, each with:
#   description — what the criterion measures for THIS question
#   weight      — contribution to overall_score (must sum to 1.0)
# ideal_points: key facts a strong answer would contain (grader reference only)

QUESTIONS = {
    # ── FN / S1 ──────────────────────────────────────────────────────────────

    "6406532128536": {
        "comprehension": COMP_S1,
        "question": (
            "Write the necessary Python/FastAPI technical improvements required "
            "(e.g., Type Hinting) to structurally force the endpoint to become reliable."
        ),
        "rubric": {
            "answer_correctness": {
                "description": (
                    "Does the student identify valid FastAPI/Python improvements "
                    "such as type hints, input validation, or explicit error responses? "
                    "Are the improvements technically sound?"
                ),
                "weight": 0.40,
            },
            "explanation_quality": {
                "description": (
                    "How specific and actionable is the answer? Does it name concrete "
                    "techniques (e.g. type hints like `text: str`, checking for empty "
                    "string, raising proper errors) rather than staying vague?"
                ),
                "weight": 0.35,
            },
            "depth_and_completeness": {
                "description": (
                    "Does the answer address both reliability gaps — the missing-text "
                    "case AND the empty-string default — rather than only one?"
                ),
                "weight": 0.25,
            },
        },
        "ideal_points": [
            "Add type hint `text: str` to the function signature",
            "Validate for empty or None text and return a proper error (e.g. HTTPException 400/422)",
            "Use a Pydantic BaseModel for structured request-body validation",
        ],
    },

    "6406532128537": {
        "comprehension": COMP_S1,
        "question": (
            "Should an LLM/Sentiment inference endpoint ideally operate via a GET "
            "mapped method, or a POST method? Provide a rigid technical justification "
            "analysing payload limits and REST architectures."
        ),
        "rubric": {
            "answer_correctness": {
                "description": (
                    "Does the student correctly choose POST over GET? "
                    "Answering GET should score very low here regardless of reasoning."
                ),
                "weight": 0.35,
            },
            "explanation_quality": {
                "description": (
                    "How strong and technically grounded are the reasons given? "
                    "Good reasons include: GET URL-length limits, REST idempotency "
                    "semantics, POST body being more appropriate for inference payloads, "
                    "or security (query params appearing in logs)."
                ),
                "weight": 0.40,
            },
            "depth_and_completeness": {
                "description": (
                    "Does the answer go beyond a single reason to show broader "
                    "understanding — covering both payload/limit concerns and "
                    "REST architectural semantics?"
                ),
                "weight": 0.25,
            },
        },
        "ideal_points": [
            "POST is the correct choice",
            "GET has URL-length limits (~2 000 chars) — insufficient for large text payloads",
            "REST semantics: GET is idempotent/read-only; POST is for processing operations",
            "POST body is more secure than query params (not exposed in server logs or browser history)",
        ],
    },

    # ── AN / S2 ──────────────────────────────────────────────────────────────

    "6406532126093": {
        "comprehension": COMP_S2,
        "question": (
            "Identify the critical sequencing error within the provided Dockerfile. "
            "Explain structurally how this specific order ruins layer caching, leading "
            "to severely inefficient build pipelines upon every minor code update."
        ),
        "rubric": {
            "answer_correctness": {
                "description": (
                    "Does the student correctly identify `COPY . .` appearing before "
                    "`RUN pip install` as the sequencing error?"
                ),
                "weight": 0.35,
            },
            "explanation_quality": {
                "description": (
                    "Does the student explain WHY this ordering breaks caching — "
                    "i.e. that any code change invalidates the COPY layer, causing "
                    "pip install to re-run on every build?"
                ),
                "weight": 0.40,
            },
            "depth_and_completeness": {
                "description": (
                    "Does the student describe the correct fix or the underlying "
                    "principle — that dependencies (pip install) should be in a "
                    "separate, stable layer before copying application code?"
                ),
                "weight": 0.25,
            },
        },
        "ideal_points": [
            "`COPY . .` before `RUN pip install` is the error",
            "Any code change invalidates the COPY layer, forcing pip install to re-run every build",
            "Correct order: COPY requirements.txt → RUN pip install → COPY . .",
            "Docker rebuilds all layers downstream of any invalidated layer",
        ],
    },

    "6406532126094": {
        "comprehension": COMP_S2,
        "question": (
            "The Hugging Face pipeline initialises globally at application startup. "
            "Explain fundamentally why executing parameter-weight fetching dynamically "
            "during runtime creates massive 'Cold Start' execution latency."
        ),
        "rubric": {
            "answer_correctness": {
                "description": (
                    "Does the student correctly identify that the cold start latency "
                    "stems from downloading large model weights at container startup?"
                ),
                "weight": 0.40,
            },
            "explanation_quality": {
                "description": (
                    "Does the student explain the mechanism — that model weights are "
                    "hundreds of MB to GB in size, must be fetched over the network "
                    "from HuggingFace Hub, and this blocks the container from serving "
                    "any request until complete?"
                ),
                "weight": 0.40,
            },
            "depth_and_completeness": {
                "description": (
                    "Does the student show understanding of why this is a *cold start* "
                    "problem specifically — i.e. fresh containers have no cached weights "
                    "and must repeat this cost on every new instance?"
                ),
                "weight": 0.20,
            },
        },
        "ideal_points": [
            "HuggingFace pipeline downloads model weights (hundreds of MB to GB) on first initialisation",
            "Cold start: a fresh container has no cached weights and must download before serving",
            "Network download from HuggingFace Hub is slow for large models",
            "Global init means this cost is paid at every new container startup",
        ],
    },
}

# ── Prompt builder ────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """\
You are an expert examiner grading a student short-answer exam response.
Students wrote prose paragraphs — no code was submitted.

CONTEXT:
{comprehension}

QUESTION:
{question}

STUDENT ANSWER:
{answer}

IDEAL ANSWER POINTS (grader reference — do not penalise for not using these exact words):
{ideal_points}

Evaluate the student answer on exactly these three criteria (each scored 0.0–1.0):

1. answer_correctness ({w_correctness:.0%} of overall)
   {desc_correctness}

2. explanation_quality ({w_explanation:.0%} of overall)
   {desc_explanation}

3. depth_and_completeness ({w_depth:.0%} of overall)
   {desc_depth}

Scoring rules:
- A blank or completely off-topic answer → all scores 0.0.
- Award partial credit for partially correct answers.
- Answers are capped at 200 words; brevity is expected and not penalised.

overall_score = {w_correctness} * answer_correctness
              + {w_explanation} * explanation_quality
              + {w_depth}       * depth_and_completeness

Respond ONLY with valid JSON (no markdown fences):
{{
  "answer_correctness": <float 0.0–1.0>,
  "explanation_quality": <float 0.0–1.0>,
  "depth_and_completeness": <float 0.0–1.0>,
  "overall_score": <float 0.0–1.0>,
  "reasoning": "<2-3 sentences explaining the scores>"
}}
"""


def build_prompt(question_id: str, answer: str) -> str:
    q = QUESTIONS[question_id]
    r = q["rubric"]
    ideal = "\n".join(f"  - {p}" for p in q["ideal_points"])
    return PROMPT_TEMPLATE.format(
        comprehension=q["comprehension"],
        question=q["question"],
        answer=answer.strip() or "[NO ANSWER PROVIDED]",
        ideal_points=ideal,
        w_correctness=r["answer_correctness"]["weight"],
        w_explanation=r["explanation_quality"]["weight"],
        w_depth=r["depth_and_completeness"]["weight"],
        desc_correctness=r["answer_correctness"]["description"],
        desc_explanation=r["explanation_quality"]["description"],
        desc_depth=r["depth_and_completeness"]["description"],
    )

# ── Helpers ──────────────────────────────────────────────────────────────────

ZERO_SCORES = {
    "answer_correctness":     0.0,
    "explanation_quality":    0.0,
    "depth_and_completeness": 0.0,
    "overall_score":          0.0,
    "reasoning":              "Skipped — answer is blank or too short to evaluate.",
}


def is_skippable(answer: str) -> bool:
    """Return True for blank answers or ones too short to contain any substance."""
    return len(answer.strip().split()) < 10


def make_user_id(hall_ticket: str) -> str:
    digest = hashlib.sha256(f"{SALT}:{hall_ticket}".encode()).hexdigest()[:12]
    return f"U{digest}"


async def grade_async(sem: asyncio.Semaphore, question_id: str, answer: str) -> dict:
    prompt = build_prompt(question_id, answer)
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.aio.models.generate_content(
                    model=MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                return json.loads(resp.text)
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)


def load_checkpoint() -> set:
    if CHECKPOINT.exists():
        data = json.loads(CHECKPOINT.read_text())
        return set(tuple(k) for k in data)
    return set()


def save_checkpoint(done: set) -> None:
    CHECKPOINT.write_text(json.dumps([list(k) for k in done]))

# ── Main ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Build user-ID map
    hall_tickets = sorted({r["Hall Ticket Number"] for r in rows})
    uid_map = {ht: make_user_id(ht) for ht in hall_tickets}

    with open(USER_MAP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hall_ticket_number", "user_id"])
        for ht, uid in uid_map.items():
            w.writerow([ht, uid])
    print(f"User-ID map → {USER_MAP_CSV}  ({len(uid_map)} students)")

    done_keys  = load_checkpoint()
    fieldnames = [
        "user_id", "question_id", "shift",
        "answer_correctness", "explanation_quality", "depth_and_completeness",
        "overall_score", "reasoning",
    ]

    write_header = not GRADED_CSV.exists() or len(done_keys) == 0
    out_f  = open(GRADED_CSV, "a" if done_keys else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    # ── Separate skippable rows (instant zero) from rows needing the API ──────
    sem        = asyncio.Semaphore(CONCURRENCY)
    api_tasks  = []   # (row_meta, coroutine)
    total      = len(rows)
    errors     = 0

    for i, row in enumerate(rows):
        ht          = row["Hall Ticket Number"]
        question_id = row["Question Id"]
        answer      = row["Selected Option ID/Value"]
        shift       = row["shift"]
        uid         = uid_map[ht]
        key         = (uid, question_id)

        if key in done_keys:
            continue

        meta = dict(uid=uid, question_id=question_id, shift=shift, key=key)

        if is_skippable(answer):
            print(f"[{i+1}/{total}] zero    uid={uid} Q={question_id} (blank/too short)")
            writer.writerow({
                "user_id":                uid,
                "question_id":            question_id,
                "shift":                  shift,
                **{k: ZERO_SCORES[k] for k in fieldnames[3:]},
            })
            out_f.flush()
            done_keys.add(key)
        else:
            api_tasks.append((meta, grade_async(sem, question_id, answer)))

    save_checkpoint(done_keys)
    print(f"Skippable done. Sending {len(api_tasks)} answers to Gemini "
          f"(concurrency={CONCURRENCY}) …")

    # ── Fire all API calls concurrently ──────────────────────────────────────
    if api_tasks:
        metas, coros = zip(*api_tasks)
        results = await asyncio.gather(*coros, return_exceptions=True)

        for meta, result in zip(metas, results):
            uid         = meta["uid"]
            question_id = meta["question_id"]
            shift       = meta["shift"]
            key         = meta["key"]

            if isinstance(result, Exception):
                errors += 1
                print(f"  ERROR uid={uid} Q={question_id} — {result}")
                writer.writerow({
                    "user_id":                uid,
                    "question_id":            question_id,
                    "shift":                  shift,
                    "answer_correctness":     "",
                    "explanation_quality":    "",
                    "depth_and_completeness": "",
                    "overall_score":          "",
                    "reasoning":              f"GRADING_ERROR: {result}",
                })
            else:
                print(f"  done  uid={uid} Q={question_id} overall={result.get('overall_score', 0):.2f}")
                writer.writerow({
                    "user_id":                uid,
                    "question_id":            question_id,
                    "shift":                  shift,
                    "answer_correctness":     round(float(result.get("answer_correctness", 0)), 3),
                    "explanation_quality":    round(float(result.get("explanation_quality", 0)), 3),
                    "depth_and_completeness": round(float(result.get("depth_and_completeness", 0)), 3),
                    "overall_score":          round(float(result.get("overall_score", 0)), 3),
                    "reasoning":              result.get("reasoning", ""),
                })
                done_keys.add(key)

        out_f.flush()
        save_checkpoint(done_keys)

    out_f.close()
    print(f"\nDone. {len(done_keys)} rows graded, {errors} errors.")
    print(f"Results → {GRADED_CSV}")
    if not errors and CHECKPOINT.exists():
        CHECKPOINT.unlink()


if __name__ == "__main__":
    asyncio.run(main())
