import re

import sqlglot
from sqlglot import expressions as exp


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|execute|vacuum|analyze|refresh)\b",
    re.IGNORECASE,
)
FORBIDDEN_FUNCTIONS = re.compile(
    r"\b(pg_read_file|pg_ls_dir|pg_stat_file|lo_import|lo_export|dblink|postgres_fdw|file_fdw)\b",
    re.IGNORECASE,
)


def sanitize_select_sql(sql: str, max_rows: int = 50) -> str:
    candidate = sql.strip().strip("`").strip()
    if candidate.lower().startswith("sql"):
        candidate = candidate[3:].strip()
    candidate = candidate.rstrip(";")

    if not candidate:
        raise ValueError("SQL is empty")
    if ";" in candidate:
        raise ValueError("Only one SQL statement is allowed")
    if FORBIDDEN_SQL.search(candidate) or FORBIDDEN_FUNCTIONS.search(candidate):
        raise ValueError("Only safe SELECT queries are allowed")

    parsed = sqlglot.parse_one(candidate, read="postgres")
    if not _is_read_only_expression(parsed):
        raise ValueError("Only SELECT queries are allowed")

    if not parsed.args.get("limit"):
        parsed = parsed.limit(max_rows)
    return parsed.sql(dialect="postgres")


def _is_read_only_expression(expression: exp.Expression) -> bool:
    if isinstance(expression, (exp.Select, exp.Union)):
        return True
    if isinstance(expression, exp.Subqueryable):
        return True
    return False
