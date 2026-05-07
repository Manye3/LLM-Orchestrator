"""Structured data lookup tool — queries local database via NL-to-SQL.

Failure contract:
- Timeout (>5s): Returns status "timeout"
- Empty results: Returns status "empty" with suggestion
- Malformed input: Returns status "malformed" if query cannot be converted to SQL
"""

from __future__ import annotations
import asyncio
import sqlite3
import os
import re
import random
from src.tools.base import BaseTool, ToolFailureContract

SAMPLE_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "sample_data", "sample.db")


def init_sample_database():
    """Create and populate a sample database for the data lookup tool."""
    db_path = os.path.abspath(SAMPLE_DB_PATH)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL, stock INTEGER, rating REAL);
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary REAL, hire_date TEXT);
        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY, product_id INTEGER, quantity INTEGER, total REAL, sale_date TEXT);
    """)
    c.execute("SELECT COUNT(*) FROM products")
    if c.fetchone()[0] == 0:
        c.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", [
            (1,"Laptop Pro","Electronics",1299.99,45,4.5),(2,"Wireless Mouse","Electronics",29.99,200,4.2),
            (3,"Standing Desk","Furniture",599.99,30,4.7),(4,"Ergonomic Chair","Furniture",449.99,25,4.6),
            (5,"Python Handbook","Books",39.99,150,4.8),(6,"ML Textbook","Books",79.99,80,4.4),
            (7,"Monitor 4K","Electronics",699.99,35,4.3),(8,"Keyboard","Electronics",149.99,100,4.5)])
        c.executemany("INSERT INTO employees VALUES (?,?,?,?,?)", [
            (1,"Alice Chen","Engineering",120000,"2021-03-15"),(2,"Bob Smith","Marketing",85000,"2020-07-01"),
            (3,"Carol Davis","Engineering",135000,"2019-01-10"),(4,"David Lee","Sales",90000,"2022-06-20"),
            (5,"Eve Wilson","Engineering",115000,"2023-02-01")])
        c.executemany("INSERT INTO sales VALUES (?,?,?,?,?)", [
            (1,1,5,6499.95,"2024-01-15"),(2,2,50,1499.50,"2024-01-20"),(3,3,3,1799.97,"2024-02-10"),
            (4,5,20,799.80,"2024-02-15"),(5,7,8,5599.92,"2024-03-01")])
    conn.commit()
    conn.close()

NL_TO_SQL = [
    (r"(?:show|list|get|find)\s+(?:all\s+)?products", "SELECT * FROM products"),
    (r"(?:show|list|get|find)\s+(?:all\s+)?employees", "SELECT * FROM employees"),
    (r"(?:show|list|get|find)\s+(?:all\s+)?sales", "SELECT * FROM sales"),
    (r"(?:how many|count)\s+products", "SELECT COUNT(*) as count FROM products"),
    (r"(?:how many|count)\s+employees", "SELECT COUNT(*) as count FROM employees"),
    (r"average\s+(?:price|cost)", "SELECT AVG(price) as avg_price FROM products"),
    (r"average\s+salary", "SELECT AVG(salary) as avg_salary FROM employees"),
    (r"(?:highest|top|most expensive)\s+.*product", "SELECT name,price FROM products ORDER BY price DESC LIMIT 1"),
    (r"(?:highest|top)\s+.*employee", "SELECT name,salary FROM employees ORDER BY salary DESC LIMIT 1"),
    (r"total\s+sales", "SELECT SUM(total) as total_sales FROM sales"),
]


class DataLookupTool(BaseTool):
    """Queries a local SQLite database via natural language converted to SQL."""

    def __init__(self):
        super().__init__()
        init_sample_database()

    @property
    def name(self) -> str:
        return "data_lookup"

    @property
    def description(self) -> str:
        return "Query a local database using natural language. Tables: products, employees, sales."

    @property
    def failure_contract(self) -> ToolFailureContract:
        return ToolFailureContract(
            on_timeout={"status":"timeout","output":None,"error_message":"Database query timed out"},
            on_empty={"status":"empty","output":{"rows":[],"columns":[]},"error_message":"No results found"},
            on_malformed={"status":"malformed","output":None,"error_message":"Could not convert to SQL"},
            timeout_seconds=5.0, max_retries=2)

    def _nl_to_sql(self, query: str) -> str:
        q = query.lower().strip()
        for pattern, sql in NL_TO_SQL:
            if re.search(pattern, q, re.IGNORECASE):
                return sql
        if q.startswith("select"):
            if any(kw in q for kw in ["drop","delete","update","insert","alter"]):
                raise ValueError("Only SELECT queries allowed")
            return query
        raise ValueError(f"Could not convert query to SQL: '{query}'")

    async def _execute(self, input_data: dict) -> dict:
        query = input_data.get("query", "")
        if not query or len(query.strip()) < 3:
            raise ValueError("Query must be at least 3 characters")
        if "FORCE_TIMEOUT" in query:
            await asyncio.sleep(6)
            raise TimeoutError("Query timed out")
        sql = self._nl_to_sql(query)
        await asyncio.sleep(random.uniform(0.05, 0.15))
        db_path = os.path.abspath(SAMPLE_DB_PATH)
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            if not rows:
                raise LookupError("No results found")
            return {"sql": sql, "columns": cols, "rows": [list(r) for r in rows], "row_count": len(rows)}
        except sqlite3.Error as e:
            raise ValueError(f"SQL error: {e}")
        finally:
            conn.close()
