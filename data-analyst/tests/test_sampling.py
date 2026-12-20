from __future__ import annotations

import pandas as pd

from analyst.spider import (
    _allocate,
    classify_complexity,
    is_order_sensitive,
    sample_validation,
    sql_features,
)


def _df() -> pd.DataFrame:
    rows = [
        ("db_a", "How many singers are there?", "SELECT count(*) FROM singer"),
        ("db_a", "List singers ordered by age.", "SELECT Name FROM singer ORDER BY Age DESC"),
        ("db_a", "Names of singers and their concerts.", "SELECT T1.Name FROM singer T1 JOIN concert T2 ON T1.Singer_ID = T2.Singer_ID"),
        ("db_a", "Total concerts per stadium with more than 2.", "SELECT Stadium_ID, count(*) FROM concert GROUP BY Stadium_ID HAVING count(*) > 2"),
        ("db_a", "Singers with concerts at stadiums in a city.", "SELECT Name FROM singer WHERE Singer_ID IN (SELECT T1.Singer_ID FROM singer T1 JOIN concert T2 ON T1.Singer_ID = T2.Singer_ID JOIN stadium T3 ON T2.Stadium_ID = T3.Stadium_ID)"),
        ("db_b", "How many employees?", "SELECT count(*) FROM employee"),
        ("db_b", "Names of employees in each department.", "SELECT T1.name, T2.name FROM employee T1 JOIN department T2 ON T1.dept_id = T2.id"),
        ("db_b", "Departments with average salary above 10.", "SELECT dept_id FROM employee GROUP BY dept_id HAVING avg(salary) > 10"),
        ("db_c", "List all departments.", "SELECT name FROM department"),
        ("db_c", "Who else is in department 1?", "SELECT employee.name FROM employee JOIN department ON employee.dept_id = department.id WHERE department.id = 1"),
    ]
    return pd.DataFrame(rows, columns=["db_id", "question", "query"])


def test_sql_features_and_complexity():
    assert classify_complexity("SELECT count(*) FROM t") == "simple"
    assert classify_complexity("SELECT a FROM t JOIN u ON t.id = u.id") == "medium"
    assert classify_complexity("SELECT a FROM t GROUP BY a") == "medium"
    assert classify_complexity("WITH x AS (SELECT 1 AS a) SELECT a FROM x") == "medium"
    assert classify_complexity("SELECT a FROM t JOIN u ON t.id=u.id JOIN v ON u.id=v.id") == "complex"
    assert classify_complexity("SELECT a FROM t JOIN u ON t.id=u.id GROUP BY a") == "complex"
    assert classify_complexity("SELECT a FROM t WHERE a IN (SELECT a FROM u JOIN v ON u.id=v.id)") == "complex"
    assert classify_complexity("SELECT a FROM t UNION SELECT a FROM u") == "complex"
    f = sql_features("SELECT DISTINCT a FROM t ORDER BY a LIMIT 5")
    assert f["has_distinct"] and f["has_order"] and f["has_limit"] and f["parse_ok"]


def test_order_sensitivity_uses_top_level_order_by():
    assert is_order_sensitive("SELECT Name FROM singer ORDER BY Age DESC")
    assert not is_order_sensitive("SELECT Name FROM singer")
    # ORDER BY only inside a subquery is not top-level ordering of the output.
    assert not is_order_sensitive("SELECT count(*) FROM (SELECT Name FROM singer ORDER BY Age DESC)")


def test_sample_validation_is_deterministic_and_balanced():
    df = _df()
    a = sample_validation(df, n=8, seed=7)
    b = sample_validation(df, n=8, seed=7)
    c = sample_validation(df, n=8, seed=8)
    assert a == b
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert len(a) == 8 and len({x["id"] for x in a}) == 8
    variants = {tuple(x["id"] for x in sample_validation(df, n=8, seed=s)) for s in range(1, 13)}
    assert len(variants) > 1  # the seed actually changes the draw
    dbs = [x["db_id"] for x in a]
    assert all(dbs.count(d) >= 2 for d in ("db_a", "db_b", "db_c"))  # min 2 per database
    assert [x["id"] for x in a] == sorted(x["id"] for x in a)
    for item in a:
        assert item["question"] and item["gold_sql"]
        assert item["complexity"] in {"simple", "medium", "complex"}
        assert isinstance(item["order_sensitive"], bool)


def test_sample_validation_all_rows_and_seed_validation():
    df = _df()
    full = sample_validation(df, n=len(df), seed=1)
    assert len(full) == len(df)
    assert {x["original_index"] for x in full} == set(range(len(df)))
    assert {x["id"] for x in full} == {f"spider_v_{i + 1:04d}" for i in range(len(df))}


def test_allocate_largest_remainder_and_caps():
    counts = {"a": 100, "b": 20, "c": 3}
    alloc = _allocate(counts, 30, min_per_db=2)
    assert sum(alloc.values()) == 30
    assert alloc["c"] == 3  # capped at available rows
    assert alloc["a"] > alloc["b"] >= 2
    assert _allocate({"a": 5, "b": 5}, 10) == {"a": 5, "b": 5}
