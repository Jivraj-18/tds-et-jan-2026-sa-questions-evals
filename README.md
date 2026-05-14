# TDS End-Term Short-Answer Grading

LLM-powered grading pipeline for the **Diploma: Tools in Data Science** end-term
exam (May 10 2026). Uses **Gemini 2.5 Flash** to evaluate student short-answer
responses on a 0–1 scale across three rubric dimensions.

---

## Repository structure

```
ET-SA-evals/
├── grade_responses.py         # main grading script
├── prompts.md                 # full prompt + methodology documentation
├── README.md                  # this file
├── output/
│   ├── graded_results.csv     # ✅ anonymised scores — safe to push
│   └── user_id_map.csv        # ❌ hall-ticket mapping — DO NOT push
└── .gitignore                 # excludes user_id_map.csv and input CSVs
```

> **Input CSVs and `user_id_map.csv` are excluded from this repo to protect
> student identity.**

---

## What is graded

Four short-answer questions (2 marks each) from two exam shifts:

| Shift | Question ID | Topic |
|---|---|---|
| FN (S1) | `6406532128536` | FastAPI Robust Improvements |
| FN (S1) | `6406532128537` | RESTful Semantics: GET vs POST |
| AN (S2) | `6406532126093` | Docker Layer Caching |
| AN (S2) | `6406532126094` | HuggingFace Model Cold Starts |

---

## Scoring rubric

Students submitted **prose paragraphs only** (no code). The rubric reflects this.
Column names are the same for all questions; definitions and weights vary per question.

| Column | Description |
|---|---|
| `answer_correctness` | Is the core answer correct — right stance, right problem identified? |
| `explanation_quality` | How specific, technical, and well-reasoned is the explanation? |
| `depth_and_completeness` | Does the answer cover the full scope, not just one narrow point? |
| `overall_score` | Weighted composite — use this as the final grade (0.0 – 1.0) |
| `reasoning` | 2-3 sentence LLM explanation of the scores |

Multiply `overall_score` by 2 to get marks out of 2.
See [prompts.md](prompts.md) for per-question weights and criteria definitions.

---

## Quick start

```bash
# 1. Create virtual environment and install dependencies
uv venv
uv pip install google-genai

# 2. Export your Google AI Studio API key
export GOOGLE_API_KEY=your_key_here

# 3. Run
source .venv/bin/activate
python3 grade_responses.py
```

The script checkpoints after every row. If interrupted, re-run and it will
resume automatically.

---

## Output columns (graded_results.csv)

| Column | Notes |
|---|---|
| `user_id` | Anonymous ID — no hall ticket number |
| `question_id` | Question ID from the exam system |
| `shift` | FN or AN |
| `answer_correctness` | 0.0 – 1.0 |
| `explanation_quality` | 0.0 – 1.0 |
| `depth_and_completeness` | 0.0 – 1.0 |
| `overall_score` | 0.0 – 1.0 |
| `reasoning` | LLM explanation |

---

## Privacy

Hall ticket numbers are **never** stored in output files pushed to GitHub.
Each hall ticket is mapped to a deterministic anonymous `user_id` via
`SHA-256(SALT + ":" + hall_ticket)[:12]`. The mapping lives only in
`output/user_id_map.csv` (gitignored).

See [prompts.md](prompts.md) for full methodology and re-run instructions.
