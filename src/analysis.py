"""Load the Telco CSV into SQLite and answer 5 business questions with SQL."""

import sqlite3
from pathlib import Path

import pandas as pd

# Build paths from this file's location so the script works from any folder, on any OS.
ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "telco.csv"
DB_PATH = ROOT / "data" / "telco.db"
SQL_PATH = ROOT / "sql" / "analysis.sql"


def load_csv_into_sqlite(conn):
    """Copy the CSV into a SQLite table called 'customers' (replacing any old copy)."""
    df = pd.read_csv(CSV_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    print(f"Loaded {len(df)} rows into SQLite table 'customers'\n")


def read_queries():
    """Split analysis.sql into (title, query) pairs. Each query starts with a '-- Q' comment."""
    queries = []
    for block in SQL_PATH.read_text().split(";"):
        block = block.strip()
        if block:
            title = block.splitlines()[0].lstrip("- ").strip()
            queries.append((title, block))
    return queries


def main():
    conn = sqlite3.connect(DB_PATH)
    load_csv_into_sqlite(conn)
    for title, query in read_queries():
        print(title)
        print(pd.read_sql_query(query, conn).to_string(index=False))
        print()
    conn.close()


if __name__ == "__main__":
    main()
