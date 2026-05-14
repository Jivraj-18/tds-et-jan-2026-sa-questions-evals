# Grading Prompts — TDS End-Term Short Answer Evaluation

This document explains the exact prompts and methodology used to grade student
short-answer responses with Gemini 2.5 Flash.

---

## Model

**`gemini-2.5-flash`** (Google GenAI SDK `google-genai`)

Chosen because it is the latest stable Gemini Flash model — strong reasoning,
fast throughput, and reliable structured JSON output suitable for grading at scale.

---

## Important note on answer format

Students submitted **prose paragraphs only** — no code was written in any answer.
The rubric is designed accordingly: criteria assess conceptual understanding and
quality of explanation, not code syntax.

---

## Grading Parameters

All four questions use the same three CSV column names, but each question has its
own definition and weighting for each criterion:

| Column | What it measures |
|---|---|
| `answer_correctness` | Is the core answer correct — right stance, right problem identified? |
| `explanation_quality` | How specific, technical, and well-reasoned is the explanation? |
| `depth_and_completeness` | Does the answer cover the full scope, not just one narrow point? |
| `overall_score` | Weighted composite (weights vary per question — see below) |

---

## Questions Graded

There are 4 short-answer question IDs, split by shift:

### FN Shift — S1 paper

**Comprehension context (FASTAPI_ENDPOINT_RELIABILITY):**
A student builds a broken FastAPI sentiment endpoint:
```python
from fastapi import FastAPI
app = FastAPI()

@app.get('/sentiment')
def analyze(text):
    result = {"label": "positive", "score": 0.95}
    return result
```
Issues: no type hints, silent failure when `text` is missing, always returns
"positive" when `text=""`.

---

**Question ID `6406532128536` — Robust Improvements (2 marks)**

> Write the necessary Python/FastAPI technical improvements required (e.g.,
> Type Hinting) to structurally force the endpoint to become reliable.

| Criterion | Weight | Definition for this question |
|---|---|---|
| `answer_correctness` | 40% | Identifies valid FastAPI improvements (type hints, validation, error responses) |
| `explanation_quality` | 35% | Names concrete techniques (e.g. `text: str`, HTTPException, Pydantic) |
| `depth_and_completeness` | 25% | Addresses both the missing-text AND empty-string reliability gaps |

*Ideal answer covers:*
- Add `text: str` type hint to the function signature
- Validate for empty or None text and return a proper error (HTTPException 400/422)
- Use a Pydantic BaseModel for structured request-body validation

---

**Question ID `6406532128537` — RESTful Semantics (2 marks)**

> Should an LLM/Sentiment inference endpoint ideally operate via a GET mapped
> method, or a POST method? Provide a rigid technical justification analysing
> payload limits and REST architectures.

| Criterion | Weight | Definition for this question |
|---|---|---|
| `answer_correctness` | 35% | Correctly chooses POST (answering GET scores very low) |
| `explanation_quality` | 40% | Gives strong technical reasons (URL limits, REST semantics, body vs query params) |
| `depth_and_completeness` | 25% | Covers more than one reason — both payload limits AND REST semantics |

*Ideal answer covers:*
- POST is the correct choice
- GET has URL-length limits (~2 000 chars) — insufficient for text payloads
- REST semantics: GET is idempotent/read-only; POST is for processing
- POST body is more secure than query params (not exposed in server logs)

---

### AN Shift — S2 paper

**Comprehension context (HUGGINGFACE_DOCKER_LATENCY):**
```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install transformers fastapi
CMD ["python", "app.py"]
```
```python
from transformers import pipeline
from fastapi import FastAPI

app = FastAPI()
model = pipeline("text-classification")  # global init

@app.get("/classify")
def classify(text: str):
    return model(text)
```

---

**Question ID `6406532126093` — Docker Layer Caching (2 marks)**

> Identify the critical sequencing error within the provided Dockerfile.
> Explain structurally how this specific order ruins layer caching, leading
> to severely inefficient build pipelines upon every minor code update.

| Criterion | Weight | Definition for this question |
|---|---|---|
| `answer_correctness` | 35% | Identifies `COPY . .` before `RUN pip install` as the sequencing error |
| `explanation_quality` | 40% | Explains WHY — code changes invalidate the COPY layer, re-triggering pip install |
| `depth_and_completeness` | 25% | Describes the correct fix or the underlying caching principle |

*Ideal answer covers:*
- `COPY . .` before `RUN pip install` is the error
- Any code change invalidates the COPY layer, forcing pip install to re-run
- Correct order: COPY requirements.txt → RUN pip install → COPY . .
- Docker rebuilds all downstream layers when one layer is invalidated

---

**Question ID `6406532126094` — Model Cold Starts (2 marks)**

> The Hugging Face pipeline initialises globally at application startup.
> Explain fundamentally why executing parameter-weight fetching dynamically
> during runtime creates massive 'Cold Start' execution latency.

| Criterion | Weight | Definition for this question |
|---|---|---|
| `answer_correctness` | 40% | Identifies large model weight download as the root cause |
| `explanation_quality` | 40% | Explains the mechanism — large files, network fetch, blocks startup |
| `depth_and_completeness` | 20% | Shows understanding of the cold-start nature — fresh containers have no cached weights |

*Ideal answer covers:*
- HuggingFace pipeline downloads model weights (hundreds of MB to GB) on first init
- Cold start: a fresh container has no cached weights and must download before serving
- Network download from HuggingFace Hub is slow for large models
- Global init means this cost is paid at every new container startup

---

## Exact Prompt Template

The same template is used for all questions. Per-question values are injected at
`{...}` placeholders:

```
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
{
  "answer_correctness": <float 0.0–1.0>,
  "explanation_quality": <float 0.0–1.0>,
  "depth_and_completeness": <float 0.0–1.0>,
  "overall_score": <float 0.0–1.0>,
  "reasoning": "<2-3 sentences explaining the scores>"
}
```

---

## How to Re-run This Grading in the Future

### 1. Prerequisites

```bash
uv venv
uv pip install -r requirements.txt
```

Add your Google AI Studio API key to `~/.bashrc`:
```bash
export GOOGLE_API_KEY=your_key_here
```

### 2. Prepare input

Place the student-response CSV (columns: `Hall Ticket Number`, `Question Id`,
`qustion`, `Selected Option ID/Value`, `shift`) in the project root.
Update `INPUT_CSV` in `grade_responses.py` if the filename differs.

### 3. Run

```bash
source ~/.bashrc
source .venv/bin/activate
python3 grade_responses.py
```

Progress is checkpointed after every row. If interrupted, re-run and it resumes
from where it left off.

### 4. Outputs

| File | Push to GitHub? | Contents |
|---|---|---|
| `output/graded_results.csv` | ✅ Yes | Anonymised scores + reasoning |
| `output/user_id_map.csv` | ❌ No | Hall-ticket ↔ user_id mapping |

**`output/user_id_map.csv` is already in `.gitignore`.**

### 5. Changing questions or rubric

Edit the `QUESTIONS` dict in `grade_responses.py`:
- `comprehension` — passage students read before the question
- `question` — exact question text
- `rubric` — three criteria with `description` and `weight` (weights must sum to 1.0)
- `ideal_points` — reference bullets the LLM uses as a rubric anchor

### 6. Changing the model

Update `MODEL = "gemini-2.5-flash"` in `grade_responses.py`.

---

## Anonymisation

Hall ticket numbers are never in output CSVs pushed to GitHub.
Each hall ticket maps to a deterministic `user_id` via:

```
user_id = "U" + SHA-256(SALT + ":" + hall_ticket)[:12]
```

Change `SALT` in `grade_responses.py` to generate a different set of user IDs
(e.g. for a new exam cohort).
