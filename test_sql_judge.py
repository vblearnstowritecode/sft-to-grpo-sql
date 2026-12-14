"""
Unit tests for Day 9 Text-to-SQL Live SQLite Execution Judge — runs locally on CPU!
"""

import math
import re
import sqlite3


def normalize_sql(sql):
    s = sql.strip().rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace('"', "'")
    s = re.sub(r"\s*([(),=<>!]+)\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def executes_in_sqlite(schema, query):
    try:
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        cur.executescript(schema)
        cur.execute(query)
        cur.fetchall()
        conn.close()
        return True
    except Exception:
        return False


def grade_sql_completion(completion_text, schema, gold_sql):
    match = re.search(r"<sql>(.*?)</sql>", completion_text, re.DOTALL | re.IGNORECASE)
    if not match:
        return 0.0, False, False, False
    pred_sql = match.group(1).strip()
    if not pred_sql:
        return 0.0, False, False, False
    exec_ok = executes_in_sqlite(schema, pred_sql)
    exact_ok = exec_ok and (normalize_sql(pred_sql) == normalize_sql(gold_sql))
    return 0.25 + (0.25 if exec_ok else 0.0) + (1.0 if exact_ok else 0.0), True, exec_ok, exact_ok


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []
    schema = "CREATE TABLE head (head_id INTEGER, name VARCHAR, age INTEGER)"
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"

    # 1. Exact valid SQL inside <sql> tags -> 1.50
    r1, fmt1, ex1, ok1 = grade_sql_completion(" <sql>SELECT COUNT(*) FROM head WHERE age > 56;</sql>", schema, gold)
    tests.append(run_test(f"Exact valid SQL scores 1.50 (got {r1})", math.isclose(r1, 1.5) and fmt1 and ex1 and ok1))

    # 2. Case/spacing insensitive exact match -> 1.50
    r2, _, _, ok2 = grade_sql_completion("<sql>select count( * ) from head where age>56</sql>", schema, gold)
    tests.append(run_test(f"Lowercase/spacing variant still scores 1.50 (got {r2})", math.isclose(r2, 1.5) and ok2))

    # 3. Valid SQLite but wrong filter (>= instead of >) -> 0.50
    r3, fmt3, ex3, ok3 = grade_sql_completion("<sql>SELECT COUNT(*) FROM head WHERE age >= 56</sql>", schema, gold)
    tests.append(run_test(f"Valid SQLite but wrong operator scores 0.50 (got {r3})", math.isclose(r3, 0.5) and fmt3 and ex3 and not ok3))

    # 4. Hallucinated column (years instead of age) -> crashes SQLite -> 0.25 (format only)
    r4, fmt4, ex4, ok4 = grade_sql_completion("<sql>SELECT COUNT(*) FROM head WHERE years > 56</sql>", schema, gold)
    tests.append(run_test(f"Hallucinated column crashes sqlite3 -> 0.25 (got {r4})", math.isclose(r4, 0.25) and fmt4 and not ex4 and not ok4))

    # 5. Missing <sql> tags (raw prose) -> 0.00 (Cold-Start Dead Zone!)
    r5, fmt5, ex5, ok5 = grade_sql_completion("To find this, query SELECT COUNT(*) FROM head WHERE age > 56", schema, gold)
    tests.append(run_test(f"Missing <sql> tags scores 0.00 (got {r5})", r5 == 0.0 and not fmt5))

    print(f"\nResult: {sum(tests)}/{len(tests)} passed.")
    assert all(tests), "Some tests failed!"


if __name__ == "__main__":
    main()
