# Dump roads.db to CSV so the tables can be opened in Excel.
#
#   .\venv\Scripts\python.exe export_db.py            # every table
#   .\venv\Scripts\python.exe export_db.py repair_tasks
#
# Writes one <table>.csv per table into db_export/. Unix timestamp columns are
# duplicated as a readable <col>_readable column, because a raw 1787026626 in a
# spreadsheet cell tells you nothing.
import csv
import os
import sqlite3
import sys
import time

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "roads.db")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db_export")

# Columns holding unix seconds — these get a human-readable twin.
TIME_COLS = {"timestamp", "expires_at", "detected_at", "resolved_at", "assigned_at"}


def readable(ts):
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(ts))) if ts else ""
    except (TypeError, ValueError):
        return ""


def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = [r[0] for r in cur.fetchall()]

    wanted = sys.argv[1:] or tables
    unknown = [t for t in wanted if t not in tables]
    if unknown:
        sys.exit(f"No such table(s): {', '.join(unknown)}. Available: {', '.join(tables)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for table in wanted:
        cur.execute(f"SELECT * FROM {table}")
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()

        header = []
        for c in cols:
            header.append(c)
            if c in TIME_COLS:
                header.append(f"{c}_readable")

        path = os.path.join(OUT_DIR, f"{table}.csv")
        # utf-8-sig so Excel renders the ₹/– characters instead of mojibake.
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in rows:
                out = []
                for c, v in zip(cols, row):
                    out.append(v)
                    if c in TIME_COLS:
                        out.append(readable(v))
                w.writerow(out)
        print(f"{table:<22} {len(rows):>5} rows  ->  {path}")

    conn.close()


if __name__ == "__main__":
    main()
