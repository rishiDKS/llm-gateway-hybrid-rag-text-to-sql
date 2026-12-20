from __future__ import annotations

import time

from analyst.executor import QueryExecutor, compare_exec_results
from analyst.safety import inspect_sql


def test_select_executes_with_columns_and_rows(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    r = ex.execute("SELECT Name, Age FROM singer ORDER BY Age DESC")
    assert r.ok and r.executed and not r.blocked and not r.truncated
    assert r.columns == ["Name", "Age"]
    assert r.rows[0] == ["John Nizinik", 60]
    assert r.row_count == 3


def test_row_cap_truncates_and_flags(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=2, timeout_s=1.0)
    r = ex.execute("SELECT Name FROM singer ORDER BY Singer_ID")
    assert r.ok and r.row_count == 2 and r.truncated
    assert [row[0] for row in r.rows] == ["Joe Sharp", "Tim Ash"]
    r2 = ex.execute("SELECT count(*) FROM singer")
    assert r2.ok and not r2.truncated and r2.rows == [[3]]


def test_blocked_sql_never_executes(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    r = ex.execute("DELETE FROM singer")
    assert not r.ok and r.blocked and not r.executed
    assert "statement_type_not_select" in r.reason
    assert r.rows == []


def test_timeout_interrupts_runaway_recursive_cte(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=0.15)
    t0 = time.perf_counter()
    r = ex.execute("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c")
    elapsed = time.perf_counter() - t0
    assert not r.ok and r.timed_out and r.reason == "timeout"
    assert elapsed < 3.0
    assert "timed out" in (r.error or "")


def test_sqlite_error_is_reported(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    r = ex.execute("SELECT no_such_column FROM singer")
    assert not r.ok and not r.blocked and not r.timed_out
    assert r.reason == "sqlite_error" and "no_such_column" in (r.error or "")


def test_validated_sql_is_what_executes(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    r = ex.execute("select name from singer where age > 50")
    assert r.ok and r.sql == "select name from singer where age > 50"
    assert r.guard["allowed"] and r.guard["root_type"] == "Select"
    assert r.raw_sql.startswith("select name")
    # fenced output is unwrapped before validation + execution
    r2 = ex.execute("```sql\nSELECT Name FROM singer LIMIT 1;\n```")
    assert r2.ok and r2.sql == "SELECT Name FROM singer LIMIT 1;"
    # EXPLAIN ... SELECT must not be treated as prose followed by a SELECT
    r3 = ex.execute("EXPLAIN SELECT Name FROM singer")
    assert not r3.ok and r3.blocked and "not_select" in r3.reason


def test_readonly_layer_blocks_writes_even_without_guard(catalog):
    """Defence in depth: mode=ro + query_only + authorizer stop writes if the guard is bypassed."""
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    before = ex.execute("SELECT count(*) FROM singer").rows
    for sql in [
        "DELETE FROM singer",
        "UPDATE singer SET Age = 1",
        "INSERT INTO singer VALUES (99, 'x', 'x', 1, 'x')",
        "DROP TABLE singer",
        "CREATE TABLE evil (x TEXT)",
        "SELECT * FROM sqlite_master",
        "PRAGMA table_info(singer)",
    ]:
        r = ex.execute(sql, enforce_guard=False)
        assert not r.ok, f"{sql} unexpectedly succeeded"
    after = ex.execute("SELECT count(*) FROM singer").rows
    assert before == after == [[3]]


def test_json_safe_values_for_blob_and_nan(catalog, tmp_path):
    ex = QueryExecutor(catalog, "hr_db", max_rows=10, timeout_s=1.0)
    r = ex.execute("SELECT x'00ff' AS b, 1.5 AS f, NULL AS n FROM employee LIMIT 1")
    assert r.ok and r.rows[0][0] == "0x00ff" and r.rows[0][1] == 1.5 and r.rows[0][2] is None


def _run(catalog, sql):
    return QueryExecutor(catalog, "concert_singer", max_rows=500, timeout_s=1.0).execute(sql)


def test_compare_unordered_and_ordered(catalog):
    gold = _run(catalog, "SELECT Name FROM singer")
    same = _run(catalog, "SELECT Name FROM singer ORDER BY Name")
    fewer = _run(catalog, "SELECT Name FROM singer LIMIT 2")
    assert compare_exec_results(gold, same)["match"]  # gold has no top-level ORDER BY -> multiset
    assert not compare_exec_results(gold, fewer)["match"]
    ordered_gold = _run(catalog, "SELECT Name FROM singer ORDER BY Age DESC")
    ordered_pred = _run(catalog, "SELECT Name FROM singer ORDER BY Age ASC")
    cmp = compare_exec_results(ordered_gold, ordered_pred)
    assert not cmp["match"] and cmp["ordered"] and cmp["diff_kind"] == "order_mismatch"
    cmp2 = compare_exec_results(ordered_gold, ordered_gold)
    assert cmp2["match"] and cmp2["diff_kind"] == "ok"


def test_compare_mismatch_kinds(catalog):
    gold = _run(catalog, "SELECT Name, Age FROM singer")
    cols = _run(catalog, "SELECT Name FROM singer")
    assert compare_exec_results(gold, cols)["diff_kind"] == "column_count_mismatch"
    rows_few = _run(catalog, "SELECT Name, Age FROM singer LIMIT 1")
    assert compare_exec_results(gold, rows_few)["diff_kind"] == "row_count_mismatch"
    wrong_vals = _run(catalog, "SELECT Name, Age + 1 FROM singer")
    assert compare_exec_results(gold, wrong_vals)["diff_kind"] == "value_mismatch"
    empty = _run(catalog, "SELECT Name, Age FROM singer WHERE Age > 1000")
    assert compare_exec_results(gold, empty)["diff_kind"] == "empty_result"
    blocked = _run(catalog, "DELETE FROM singer")
    assert compare_exec_results(gold, blocked)["diff_kind"] == "blocked"


def test_compare_is_null_and_float_tolerant(catalog):
    g = _run(catalog, "SELECT CAST(Age AS REAL) / 3.0 AS v FROM singer WHERE Singer_ID = 1")
    p = _run(catalog, "SELECT 52.0 / 3.0 AS v")
    assert compare_exec_results(g, p, ordered=True)["match"]
    # round-number float tolerance at 6 decimals
    g2 = _run(catalog, "SELECT 1.0000001 AS v")
    p2 = _run(catalog, "SELECT 1.0000002 AS v")
    assert compare_exec_results(g2, p2, ordered=True)["match"]
    p3 = _run(catalog, "SELECT 1.01 AS v")
    assert not compare_exec_results(g2, p3, ordered=True)["match"]


def test_guard_metadata_in_exec_result(catalog):
    ex = QueryExecutor(catalog, "concert_singer", max_rows=50, timeout_s=1.0)
    r = ex.execute("SELECT Name FROM singer ORDER BY Age DESC LIMIT 2")
    assert r.ok and r.guard["allowed"] and r.guard["order_sensitive"]
    assert r.guard["tables"] == ["singer"]


def test_unknown_db_is_rejected(catalog):
    import pytest

    with pytest.raises(ValueError):
        QueryExecutor(catalog, "no_such_db")
