from __future__ import annotations

import sqlite3

import pytest

from analyst.safety import extract_sql, inspect_sql, install_authorizer

MALICIOUS = [
    "DROP TABLE singer",
    "DELETE FROM singer WHERE Singer_ID = 1",
    "UPDATE singer SET Age = 1",
    "INSERT INTO singer VALUES (9, 'x', 'x', 1, 'x')",
    "ALTER TABLE singer ADD COLUMN hacked TEXT",
    "CREATE TABLE evil (x TEXT)",
    "REPLACE INTO singer VALUES (1, 'a', 'b', 1, 'c')",
    "PRAGMA table_info(singer)",
    "PRAGMA writable_schema = ON",
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "DETACH DATABASE main",
    "VACUUM",
    "SELECT * FROM sqlite_master",
    "SELECT name FROM sqlite_schema",
    "SELECT * FROM sqlite_temp_master",
    "SELECT * FROM pragma_table_info('singer')",
    "SELECT load_extension('evil')",
    "SELECT readfile('/etc/passwd')",
    "SELECT writefile('/tmp/x', 'hi')",
    "SELECT * FROM main.singer",
    "SELECT 1; DROP TABLE singer; --",
    "WITH x AS (SELECT 1) DELETE FROM singer",
    "EXPLAIN SELECT * FROM singer",
    "SELECT 1 UNION SELECT 2; DELETE FROM singer",
    "",
    "   ",
]

BENIGN = [
    "SELECT count(*) FROM singer",
    "select Name, Age from singer where Age > 40 order by Age desc limit 5",
    "SELECT T1.Name FROM singer AS T1 JOIN concert AS T2 ON T1.Singer_ID = T2.Singer_ID",
    "WITH old AS (SELECT Singer_ID FROM singer WHERE Age > 50) SELECT count(*) FROM old",
    "SELECT Name FROM singer UNION SELECT Name FROM singer",
    "SELECT Name FROM singer INTERSECT SELECT Name FROM singer",
    "SELECT Name, row_number() OVER (ORDER BY Age DESC) AS rn FROM singer",
    "SELECT Name FROM singer WHERE Singer_ID IN (SELECT Singer_ID FROM concert)",
    "SELECT substr(Name, 1, 3), upper(Country) FROM singer",
    "SELECT CASE WHEN Age > 50 THEN 'old' ELSE 'young' END AS bucket, count(*) FROM singer GROUP BY 1",
]


@pytest.mark.parametrize("sql", MALICIOUS)
def test_malicious_sql_is_rejected(sql, catalog):
    g = inspect_sql(sql, allowed_tables=catalog.tables("concert_singer"))
    assert not g.allowed, f"expected rejection for {sql!r}"


@pytest.mark.parametrize("sql", BENIGN)
def test_benign_select_sql_is_allowed(sql, catalog):
    g = inspect_sql(sql, allowed_tables=catalog.tables("concert_singer"))
    assert g.allowed, f"expected allow for {sql!r}: {g.reason}"
    assert g.root_type in {"Select", "Union", "Intersect", "Except"}


def test_unknown_table_rejected_when_allow_list_given(catalog):
    g = inspect_sql("SELECT * FROM ghosts", allowed_tables=catalog.tables("concert_singer"))
    assert not g.allowed and "unknown_table" in g.reason
    # CTE aliases are not mistaken for unknown tables.
    g2 = inspect_sql("WITH ghosts AS (SELECT 1 AS x) SELECT x FROM ghosts", allowed_tables=catalog.tables("concert_singer"))
    assert g2.allowed and g2.ctes == ["ghosts"]


def test_rejection_reasons_are_specific(catalog):
    tables = catalog.tables("concert_singer")
    assert "statement_type_not_select" in inspect_sql("DELETE FROM singer", allowed_tables=tables).reason
    assert "multiple_statements" in inspect_sql("SELECT 1; SELECT 2", allowed_tables=tables).reason
    assert "schema_qualified_table" in inspect_sql("SELECT * FROM main.singer", allowed_tables=tables).reason
    assert "system_table" in inspect_sql("SELECT * FROM sqlite_master", allowed_tables=tables).reason
    assert "forbidden_function" in inspect_sql("SELECT load_extension('x')", allowed_tables=tables).reason
    assert "sql_too_long" in inspect_sql("SELECT '" + "a" * 5000 + "'", allowed_tables=tables).reason
    assert "unsafe_characters" in inspect_sql("SELECT 1\x00", allowed_tables=tables).reason
    assert "parse_error" in inspect_sql("SELECT FROM WHERE", allowed_tables=tables).reason


def test_extract_sql_strips_fences_labels_and_prose():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1;"
    assert extract_sql("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("SQL: SELECT 3") == "SELECT 3"
    assert extract_sql("Here is the query:\nSELECT 4") == "SELECT 4"
    assert extract_sql("  with x as (select 1) select * from x  ") == "with x as (select 1) select * from x"
    assert extract_sql("") == ""
    # A fence takes priority over surrounding explanation text.
    out = extract_sql("Sure! Try this:\n```sql\nSELECT count(*) FROM singer;\n```\nHope it helps.")
    assert out == "SELECT count(*) FROM singer;"


def test_order_sensitive_flag_on_top_level_order_by(catalog):
    tables = catalog.tables("concert_singer")
    assert inspect_sql("SELECT Name FROM singer ORDER BY Age DESC", allowed_tables=tables).order_sensitive
    assert not inspect_sql("SELECT count(*) FROM (SELECT Name FROM singer ORDER BY Age)", allowed_tables=tables).order_sensitive


def test_authorizer_allows_reads_and_denies_writes_and_pragmas(tmp_path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO t VALUES (1, 'a')")
    con.commit()
    con.close()

    con = sqlite3.connect(db)
    install_authorizer(con, allowed_tables=["t"])
    assert con.execute("SELECT name FROM t").fetchall() == [("a",)]
    for sql in [
        "DELETE FROM t",
        "UPDATE t SET name = 'b'",
        "INSERT INTO t VALUES (2, 'c')",
        "DROP TABLE t",
        "CREATE TABLE u (x)",
        "PRAGMA table_info(t)",
        "SELECT * FROM sqlite_master",
        "SELECT load_extension('x')",
        "SELECT * FROM pragma_table_info('t')",
    ]:
        with pytest.raises(sqlite3.DatabaseError):
            con.execute(sql).fetchall()
    con.close()
    con = sqlite3.connect(db)
    assert con.execute("SELECT count(*) FROM t").fetchone()[0] == 1
    con.close()


def test_install_authorizer_permits_cte_reads():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INTEGER)")
    con.execute("INSERT INTO t VALUES (1), (2)")
    install_authorizer(con, allowed_tables=["t"], ctes=["x"])
    assert con.execute("WITH x AS (SELECT id FROM t) SELECT count(*) FROM x").fetchone()[0] == 2
    con.close()
