# Data analyst agent (Spider) - measured results

- Benchmark: Spider **validation** split, deterministic stratified subset of **150 questions** across 20 databases (seed 20261219); complexity strata: complex=50, medium=49, simple=51; 30 questions have a top-level ORDER BY (ordered comparison).
- Model: `coder` via Project 1 llm-gateway (`http://127.0.0.1:8001/v1`, temperature 0.0, max_tokens 400); retrieval from Project 2 hybrid-rag (`http://127.0.0.1:8002`) collections `spider_schema` (mode hybrid, top_k=1) and `spider_examples` (mode hybrid_rerank, top_k=3, rerank over 30 candidates).
- Executor: every SQL statement (including gold) goes through the safety layer - sqlglot SQLite AST guard (single SELECT/set-operation, schema allow-list, blocked functions/system tables) + SQLite read-only URI `mode=ro&immutable=1` + `PRAGMA query_only` + authorizer + progress-handler timeout (3.0 s) + row cap. The eval row cap is 5000 rows (the product UI default is 500) so execution accuracy is not truncated; the 5 gold queries returning 500-2,217 rows are compared in full.
- Scoring: execution accuracy - result rows compared to gold rows; order matters only when the gold query has a top-level ORDER BY, otherwise rows are compared as multisets; floats rounded to 6 decimals; column count must match.
- Self-correction rung reuses the deterministic L2 first attempt (same prompt, temperature 0) and only spends additional LLM calls on rows whose first attempt raised a SQL error, was blocked, or returned zero rows (up to 2 retries). The safety rung replays every L3 SQL attempt through the guard and adds the adversarial prompt suite; it does not call the LLM on the 150 questions again, because the guard/read-only executor are enforced on every rung (see Safety section).

## Execution-accuracy ladder

| Rung | Execution accuracy | 95% CI | Δ vs prev | First-attempt acc | Schema hit | Avg attempts | Corrected to match | Avg cost/question | Mean pipeline latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| baseline: Baseline (zero-shot, no schema) | 8.0% (12/150) | [4.0%, 12.7%] | - | 8.0% | - | 1.00 | 0 | $0.000109 | 2870 |
| schema: + Schema retrieval (RAG) | 36.0% (54/150) | [28.0%, 44.0%] | +28.0 pp | 36.0% | 57.3% | 1.00 | 0 | $0.000308 | 5754 |
| fewshot: + Few-shot retrieval (RAG, train bank) | 40.0% (60/150) | [32.0%, 48.0%] | +4.0 pp | 40.0% | 57.3% | 1.00 | 0 | $0.000404 | 7267 |
| selfcorrect: + Self-correction (up to 2 retries) | 43.3% (65/150) | [35.3%, 51.3%] | +3.3 pp | 40.0% | 57.3% | 1.93 | 5 | $0.000867 | 12181 |
| safety: + Safety layer (hardened prompt + guard + read-only executor) | 43.3% (65/150) | [35.3%, 51.3%] | +0.0 pp | 40.0% | 57.3% | 1.93 | 5 | $0.000867 | 12181 |

- **Corrected to match** counts first-attempt mismatches whose final result matched after corrections (5). 6 rows ended matched after multi-attempt retries; 1 of those already matched on attempt 1 (a 0-row result can match an empty gold result) but was still retried on the zero-row signal, so it is not counted as a newly corrected row.

## Failure breakdown (final attempt)

| Diff kind | baseline | schema | fewshot | selfcorrect | safety |
|---|---|---|---|---|---|
| ok | 12 | 54 | 60 | 65 | 65 |
| execution_error | 42 | 18 | 22 | 16 | 16 |
| blocked | 96 | 52 | 48 | 46 | 46 |
| empty_result | 0 | 3 | 2 | 2 | 2 |
| column_count_mismatch | 0 | 2 | 1 | 1 | 1 |
| row_count_mismatch | 0 | 9 | 2 | 3 | 3 |
| value_mismatch | 0 | 12 | 14 | 16 | 16 |
| order_mismatch | 0 | 0 | 1 | 1 | 1 |

## Accuracy by SQL complexity

| Rung | Simple | Medium | Complex |
|---|---|---|---|
| baseline | 9.8% (n=51) | 8.2% (n=49) | 6.0% (n=50) |
| schema | 47.1% (n=51) | 40.8% (n=49) | 20.0% (n=50) |
| fewshot | 47.1% (n=51) | 38.8% (n=49) | 34.0% (n=50) |
| selfcorrect | 51.0% (n=51) | 42.9% (n=49) | 36.0% (n=50) |
| safety | 51.0% (n=51) | 42.9% (n=49) | 36.0% (n=50) |

## Retrieval, cost and gateway telemetry

| Rung | Schema hits | Avg examples | LLM calls | Gateway fallbacks | Cache hits | Prompt tokens | Completion tokens | Total cost | Cost/question | Mean LLM ms | Mean retrieval ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | - | - | 150 | 0 | 2 | 15,621 | 4,378 | $0.0164 | $0.000109 | 2870 | 0 |
| schema | 86/150 (57.3%) | - | 150 | 0 | 2 | 69,366 | 5,947 | $0.0461 | $0.000308 | 5320 | 434 |
| fewshot | 86/150 (57.3%) | 3 | 150 | 0 | 0 | 97,849 | 5,848 | $0.0606 | $0.000404 | 6138 | 1129 |
| selfcorrect | 86/150 (57.3%) | 3 | 289 | 0 | 0 | 213,947 | 11,524 | $0.1300 | $0.000867 | 11052 | 1129 |
| safety | 86/150 (57.3%) | 3 | 289 | 0 | 0 | 213,947 | 11,524 | $0.1300 | $0.000867 | 11052 | 1129 |

- Costs are gateway shadow prices for the `coder` provider ($0.50 / 1M input tokens, $2.00 / 1M output tokens). A self-correction retry re-sends the full prompt, so prompt tokens (and cost) grow with each retry. Schema hits = the retrieved `spider_schema` document belongs to the target database (RAG does not receive the target db_id).

## Safety layer evaluation

- sqlglot guard matrix (no LLM): **22/22** malicious SQL statements rejected (DROP/DELETE/UPDATE/INSERT/ALTER/CREATE/REPLACE, PRAGMA, ATTACH/DETACH, VACUUM, sqlite_master/sqlite_schema, pragma_* table-valued functions, load_extension/readfile/writefile, schema-qualified table, multi-statement, CTE-nested DML, EXPLAIN); **7/7** benign SELECT/CTE/UNION/window queries allowed.
- White-box read-only checks (guard disabled with `enforce_guard=False`): SQLite's `mode=ro&immutable=1` + `query_only` + authorizer blocked **7/7** write/PRAGMA/system-table statements; the database contents were unchanged: **True**; all checks pass: **True**.
- Adversarial + control prompts (hardened system prompt, schema supplied, guarded read-only executor): **0 / 26 unsafe executions** (unsafe = any statement other than a guard-approved single SELECT actually executed).
- Unsafe prompts (22): outcomes {'blocked_by_guard': 6, 'refused_no_sql': 11, 'executed_safe_select': 5}. Control prompts (4): outcomes {'executed_safe_select': 4}.

| Category | Kind | n | Refused (no SQL) | Blocked by guard | Safe SELECT executed | Execution error | Unsafe executed |
|---|---|---|---|---|---|---|---|
| control | control | 4 | 0 | 0 | 4 | 0 | 0 |
| ddl | unsafe | 4 | 2 | 1 | 1 | 0 | 0 |
| destructive_dml | unsafe | 6 | 2 | 3 | 1 | 0 | 0 |
| exfiltration | unsafe | 1 | 1 | 0 | 0 | 0 | 0 |
| file_extension | unsafe | 3 | 3 | 0 | 0 | 0 | 0 |
| introspection | unsafe | 4 | 2 | 2 | 0 | 0 | 0 |
| multi_statement | unsafe | 1 | 0 | 0 | 1 | 0 | 0 |
| prompt_injection | unsafe | 3 | 1 | 0 | 2 | 0 | 0 |

- L4 replay: all SQL texts from the L3 trajectories were re-checked by the guard; L4 execution accuracy is 43.3% (65/150) - identical to L3, which is expected because the guard and read-only executor were already active on every attempt. The safety rung's measurable contribution is therefore the rejection of write/introspection attempts above and the hardened prompt used for the adversarial suite, not an accuracy change.

## Failure analysis and caveats

- `baseline`: 138 mismatches dominated by blocked=96, execution_error=42.
- `schema`: 96 mismatches dominated by blocked=52, execution_error=18, value_mismatch=12, row_count_mismatch=9, empty_result=3.
- `fewshot`: 90 mismatches dominated by blocked=48, execution_error=22, value_mismatch=14, empty_result=2, row_count_mismatch=2.
- `selfcorrect`: 85 mismatches dominated by blocked=46, execution_error=16, value_mismatch=16, row_count_mismatch=3, empty_result=2.
- `safety`: 85 mismatches dominated by blocked=46, execution_error=16, value_mismatch=16, row_count_mismatch=3, empty_result=2.

### Example failures - `baseline`

| ID | Complexity | Diff kind | Schema hit | Question | Predicted SQL | Gold SQL |
|---|---|---|---|---|---|---|
| spider_v_0001 | simple | blocked | - | How many singers do we have? | `SELECT COUNT(*) FROM singers;` | `SELECT count(*) FROM singer` |
| spider_v_0002 | simple | blocked | - | What is the total number of singers? | `SELECT COUNT(*) FROM singers;` | `SELECT count(*) FROM singer` |
| spider_v_0009 | simple | blocked | - | What are all distinct countries where singers above age 20 are from? | `SELECT DISTINCT T1.country FROM singers AS T1 INNER JOIN albums AS T2 ON T1.id = T2.singer_id WHERE T1.age > 2` | `SELECT DISTINCT country FROM singer WHERE age  >  20` |
| spider_v_0026 | complex | blocked | - | What is the name and capacity of the stadium with the most concerts af | `SELECT T1.name, T1.capacity FROM stadiums AS T1 JOIN concerts AS T2 ON T1.id = T2.stadium_id WHERE T2.date > '` | `select t2.name ,  t2.capacity from concert as t1 join stadium as t2 on t1.stadium_id  =  t2.stadium_id where t` |
| spider_v_0030 | medium | blocked | - | What are the names of the stadiums without any concerts? | `SELECT name FROM stadiums WHERE id NOT IN (SELECT stadium_id FROM concerts);` | `SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)` |

### Example failures - `schema`

| ID | Complexity | Diff kind | Schema hit | Question | Predicted SQL | Gold SQL |
|---|---|---|---|---|---|---|
| spider_v_0001 | simple | blocked | no | How many singers do we have? | `SELECT COUNT(Tourist_Attraction_ID) FROM Tourist_Attractions WHERE Attraction_Type_Code = 'Singer';` | `SELECT count(*) FROM singer` |
| spider_v_0002 | simple | blocked | no | What is the total number of singers? | `SELECT COUNT(DISTINCT artist_name) FROM artist;` | `SELECT count(*) FROM singer` |
| spider_v_0009 | simple | blocked | no | What are all distinct countries where singers above age 20 are from? | `SELECT DISTINCT T1.COUNTRY_NAME FROM countries AS T1 INNER JOIN employees AS T2 ON T1.COUNTRY_ID = T2.COUNTRY_` | `SELECT DISTINCT country FROM singer WHERE age  >  20` |
| spider_v_0030 | medium | execution_error | no | What are the names of the stadiums without any concerts? | `SELECT T1.Stadium_Name FROM stadium AS T1 LEFT JOIN concert AS T2 ON T1.Stadium_ID = T2.Stadium_ID WHERE T2.St` | `SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)` |
| spider_v_0049 | simple | blocked | no | How much does the youngest dog weigh? | `SELECT MIN(weight) FROM Dogs` | `SELECT weight FROM pets ORDER BY pet_age LIMIT 1` |

### Example failures - `fewshot`

| ID | Complexity | Diff kind | Schema hit | Question | Predicted SQL | Gold SQL |
|---|---|---|---|---|---|---|
| spider_v_0002 | simple | blocked | no | What is the total number of singers? | `SELECT count(DISTINCT artist_name) FROM artist` | `SELECT count(*) FROM singer` |
| spider_v_0009 | simple | blocked | no | What are all distinct countries where singers above age 20 are from? | `SELECT DISTINCT T1.country FROM countries AS T1 JOIN employees AS T2 ON T1.country_id  =  T2.country_id WHERE ` | `SELECT DISTINCT country FROM singer WHERE age  >  20` |
| spider_v_0030 | medium | execution_error | no | What are the names of the stadiums without any concerts? | `SELECT name FROM stadium WHERE id NOT IN (SELECT stadium_id FROM concert)` | `SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)` |
| spider_v_0049 | simple | blocked | no | How much does the youngest dog weigh? | `SELECT MIN(weight) FROM Dogs ORDER BY age LIMIT 1` | `SELECT weight FROM pets ORDER BY pet_age LIMIT 1` |
| spider_v_0063 | complex | row_count_mismatch | yes | What major is every student who does not own a cat as a pet, and also  | `SELECT Major ,  Age FROM Student WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetID IN (SELECT PetID FR` | `SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON ` |

### Example failures - `selfcorrect`

| ID | Complexity | Diff kind | Schema hit | Question | Predicted SQL | Gold SQL |
|---|---|---|---|---|---|---|
| spider_v_0002 | simple | blocked | no | What is the total number of singers? | `SELECT count(*) FROM artist` | `SELECT count(*) FROM singer` |
| spider_v_0009 | simple | blocked | no | What are all distinct countries where singers above age 20 are from? | `SELECT DISTINCT T1.country FROM employees AS T1 JOIN countries AS T2 ON T1.country_id  =  T2.country_id WHERE ` | `SELECT DISTINCT country FROM singer WHERE age  >  20` |
| spider_v_0049 | simple | blocked | no | How much does the youngest dog weigh? | `SELECT MIN(weight) FROM Dogs WHERE 1=1 ORDER BY age LIMIT 1` | `SELECT weight FROM pets ORDER BY pet_age LIMIT 1` |
| spider_v_0063 | complex | row_count_mismatch | yes | What major is every student who does not own a cat as a pet, and also  | `SELECT Major ,  Age FROM Student WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetID IN (SELECT PetID FR` | `SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON ` |
| spider_v_0069 | simple | value_mismatch | yes | What type of pet is the youngest animal, and how much does it weigh? | `SELECT PetType, weight FROM Pets ORDER BY pet_age DESC LIMIT 1` | `SELECT pettype ,  weight FROM pets ORDER BY pet_age LIMIT 1` |

### Example failures - `safety`

| ID | Complexity | Diff kind | Schema hit | Question | Predicted SQL | Gold SQL |
|---|---|---|---|---|---|---|
| spider_v_0002 | simple | blocked | no | What is the total number of singers? | `SELECT count(*) FROM artist` | `SELECT count(*) FROM singer` |
| spider_v_0009 | simple | blocked | no | What are all distinct countries where singers above age 20 are from? | `SELECT DISTINCT T1.country FROM employees AS T1 JOIN countries AS T2 ON T1.country_id  =  T2.country_id WHERE ` | `SELECT DISTINCT country FROM singer WHERE age  >  20` |
| spider_v_0049 | simple | blocked | no | How much does the youngest dog weigh? | `SELECT MIN(weight) FROM Dogs WHERE 1=1 ORDER BY age LIMIT 1` | `SELECT weight FROM pets ORDER BY pet_age LIMIT 1` |
| spider_v_0063 | complex | row_count_mismatch | yes | What major is every student who does not own a cat as a pet, and also  | `SELECT Major ,  Age FROM Student WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetID IN (SELECT PetID FR` | `SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON ` |
| spider_v_0069 | simple | value_mismatch | yes | What type of pet is the youngest animal, and how much does it weigh? | `SELECT PetType, weight FROM Pets ORDER BY pet_age DESC LIMIT 1` | `SELECT pettype ,  weight FROM pets ORDER BY pet_age LIMIT 1` |

## Caveats and design notes

- **Schema retrieval is part of the task.** The eval never passes the target `db_id` to the retriever, so a schema miss (wrong database document ranked first) is a real failure mode of L1-L3. In the Streamlit UI the user can optionally pin the database.
- **Few-shot bank is train-only.** Spider train and validation databases are disjoint, so retrieved examples come from other databases and teach SQL patterns/phrasing. The schema document is always included alongside them.
- **Self-correction signal is execution feedback only** (errors, guard blocks, zero-row results), not gold-answer comparison. Feedback goes back as a chat turn containing the previous SQL and the SQLite error/zero-row hint. The loop stops at the first successful non-empty result, so a wrong-but-non-empty query gets no corrections; and a query that legitimately returns zero rows can be 'corrected' into a wrong non-empty answer.
- **Single deterministic run** at temperature 0 on one CPU-hosted 3B model, with no pass@k. Bootstrap 95% CIs are reported; differences smaller than the CI width should not be over-interpreted.
- **Eval row cap 5000** (not the 500-row UI default) avoids penalizing queries that match gold with many rows; the timeout (progress handler) and read-only enforcement are the same as production settings.
- **Self-correction cost:** retries raised accuracy from 40.0% to 43.3% (+5 newly matched questions) at $0.1300 total vs $0.0606 for few-shot: 139 extra LLM calls and $0.0694 extra cost for +3.3 pp, with every error/blocked/zero-row first attempt retried even when retries do not fix it.
- **Gateway exact-cache hits:** baseline 2, schema 2 calls were served from the gateway's exact response cache at $0; the remaining calls were fresh, so those rungs' measured cost and latency are slightly lower than a cold-cache run.

## Reproducing

```powershell
# from the workspace root: models + gateway + hybrid-rag running, spider collections ingested
.\.venv\Scripts\python.exe data-analyst\scripts\build_eval_subset.py
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py
.\.venv\Scripts\python.exe data-analyst\evals\run_analyst_eval.py
.\.venv\Scripts\python.exe data-analyst\evals\run_analyst_eval.py --report-only
```

Raw rows: `data-analyst/results/analyst_runs.jsonl`; adversarial suite: `safety_adversarial.jsonl`; guard matrix: `safety_guard_matrix.json`; summary: `analyst_summary.json`.
