from __future__ import annotations

import pytest

from analyst.spider import SpiderCatalog  # noqa: F401


def test_catalog_lists_tables_and_schema(catalog):
    assert catalog.db_ids() == ["concert_singer", "hr_db"]
    assert catalog.tables("hr_db") == ["department", "employee"]
    ddl = catalog.schema_ddl("hr_db")
    assert "CREATE TABLE employee" in ddl and "CREATE TABLE department" in ddl
    doc = catalog.schema_doc("hr_db")
    assert doc["id"] == "schema::hr_db"
    assert "Database: hr_db" in doc["text"]
    assert "DDL:" in doc["text"] and "CREATE TABLE" in doc["text"]
    assert doc["metadata"]["db_id"] == "hr_db"
    assert doc["metadata"]["num_tables"] == 2
    docs = catalog.schema_docs()
    assert {d["id"] for d in docs} == {"schema::concert_singer", "schema::hr_db"}


def test_catalog_rejects_invalid_and_traversal_ids(catalog):
    for bad in ["../concert_singer", "a/b", "a.b", "a b", "", "nope_db"]:
        with pytest.raises(ValueError):
            catalog.validate_db_id(bad)
    with pytest.raises(ValueError):
        catalog.db_path("../etc")


def test_table_info(catalog):
    info = catalog.table_info("hr_db", "employee")
    assert [c["name"] for c in info] == ["id", "name", "salary", "dept_id"]
    assert info[0]["pk"] is True
    assert any(c["name"] == "salary" for c in info)
