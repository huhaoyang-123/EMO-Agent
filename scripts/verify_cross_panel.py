"""Audit the local cross-industry panel and write stage 1 and 2 acceptance evidence."""
import json
import hashlib
import os
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/derived/cross_industry_v1"


def main():
    os.chdir(ROOT)
    con = duckdb.connect()
    con.execute("""
        CREATE VIEW panel AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/aligned/company_days.parquet');
        CREATE VIEW splits AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/aligned/split_membership.parquet');
        CREATE VIEW trace AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/selected_intervals.parquet');
        CREATE VIEW source AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/guba/book_*.parquet');
        CREATE VIEW prices AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/aligned/selected_prices.parquet');
        CREATE VIEW status AS SELECT substring(code,4) AS code,date,tradestatus
            FROM read_csv_auto('data/raw/cross_industry_v1/baostock_status/*.csv');
        CREATE VIEW calendar AS SELECT date::DATE AS day,
            lead(date::DATE) OVER (ORDER BY date) AS end1,
            lead(date::DATE,5) OVER (ORDER BY date) AS end5
            FROM read_csv_auto('data/input/market/trading_calendar.csv');
    """)
    checks = {
        "duplicate_panel_key": "SELECT count(*)-count(DISTINCT (code,date)) FROM panel",
        "duplicate_source_trace_key": "SELECT count(*)-count(DISTINCT (book_id,excel_row)) FROM trace",
        "future_interval": "SELECT count(*) FROM trace WHERE end_at > day+INTERVAL 16 HOUR",
        "wrong_label_calendar": """SELECT count(*) FROM panel JOIN calendar USING(day)
            WHERE label_end_date_1::DATE IS DISTINCT FROM end1 OR label_end_date_5::DATE IS DISTINCT FROM end5""",
        "panel_trace_mismatch": """WITH totals AS (
                SELECT code,day,sum(Tpostnum) AS posts,count(*) AS slots FROM trace GROUP BY ALL)
            SELECT count(*) FROM panel p LEFT JOIN totals t USING(code,day)
            WHERE p.total_posts IS DISTINCT FROM t.posts OR p.observed_slots<>coalesce(t.slots,0)""",
        "sample_source_mismatch": """SELECT count(*) FROM trace t LEFT JOIN source s USING(book_id,excel_row)
            WHERE (t.day BETWEEN '2024-06-01' AND '2024-06-30' OR t.day BETWEEN '2025-04-01' AND '2025-04-30')
            AND (s.Scode IS DISTINCT FROM t.code OR s.Date IS DISTINCT FROM t.source_date OR s.Time IS DISTINCT FROM t.slot
               OR s.Tpostnum IS DISTINCT FROM t.Tpostnum OR s.Pospostnum IS DISTINCT FROM t.Pospostnum
               OR s.Negpostnum IS DISTINCT FROM t.Negpostnum OR s.Neupostnum IS DISTINCT FROM t.Neupostnum)""",
        "nonzero_flat_label": """SELECT count(*) FROM panel WHERE
            (return_forward_1=0 AND target_1<>0) OR (return_forward_5=0 AND target_5<>0)""",
        "labeled_suspension": """SELECT count(*) FROM panel WHERE
            (label_reason_1='suspended_endpoint' AND target_1 IS NOT NULL) OR
            (label_reason_5='suspended_endpoint' AND target_5 IS NOT NULL)""",
        "evaluation_boundary_violation": """SELECT count(*) FROM splits WHERE
            stage='evaluation' AND last_day(date::DATE + (3-extract(month from date::DATE)%3)%3 * INTERVAL 1 MONTH) < label_end_date::DATE""",
    }
    for h in (1, 5):
        checks[f"label_{h}_disagrees_with_source"] = f"""
            SELECT count(*) FROM panel p
            LEFT JOIN prices start ON p.code=start.Stkcd AND p.date=start.Trddt::VARCHAR
            LEFT JOIN prices finish ON p.code=finish.Stkcd AND p.label_end_date_{h}=finish.Trddt::VARCHAR
            LEFT JOIN status s ON p.code=s.code AND p.label_end_date_{h}=s.date::VARCHAR
            WHERE p.target_{h} IS DISTINCT FROM CASE
                WHEN start.Dnshrtrd>0 AND finish.Dnshrtrd>0 AND p.tradestatus IS DISTINCT FROM 0
                 AND s.tradestatus IS DISTINCT FROM 0 THEN (finish.Adjprcnd>start.Adjprcnd)::INT END
        """
    results = {name: con.execute(sql).fetchone()[0] for name, sql in checks.items()}
    config = pd.read_json(ROOT / "configs/company_pilot_v1.json", typ="series")
    split_frame = con.execute("SELECT fold,stage,max(date) latest_date,min(date) first_date,max(label_end_date) latest_label FROM splits GROUP BY ALL").df()
    for fold in config["folds"]:
        table = split_frame[split_frame.fold.eq(fold["name"])].set_index("stage")
        assert table.loc["train","latest_label"] <= fold["train_end"]
        assert table.loc["evaluation","first_date"] > fold["train_end"]
        assert table.loc["evaluation","latest_label"] <= fold["evaluation_end"]
    samples = con.execute("""
        SELECT strftime(day,'%Y-%m') AS month,sector_name,count(*) AS company_days,
            count(*) FILTER (WHERE stock_present) AS price_days,
            count(*) FILTER (WHERE tradestatus=0) AS suspended_days,
            count(*) FILTER (WHERE observed_slots>0) AS observed_days,
            count(*) FILTER (WHERE market_eligible) AS eligible,
            count(target_5) FILTER (WHERE market_eligible) AS usable_5
        FROM panel WHERE month IN ('2024-06','2025-04') GROUP BY ALL ORDER BY month,sector_name
    """).df()
    samples.to_csv(BASE/"aligned/sample_months.csv", index=False)
    meta = json.loads((BASE/"aligned/alignment.json").read_text(encoding="utf-8"))
    gates = {"integrity": all(x == 0 for x in results.values()),
             "legacy_price_overlap": meta["legacy_overlap_rows"] > 0,
             "evaluation_companies": meta["min_eval_companies"] >= 20,
             "evaluation_joint_coverage": meta["min_eval_joint_fraction"] >= .80,
             "sample_months_present": len(samples) == 6}
    examples = {
        "suspension": con.execute("SELECT code,date FROM panel WHERE tradestatus=0 ORDER BY date,code LIMIT 1").fetchall(),
        "weekend": con.execute("""SELECT code,source_date::VARCHAR,day::VARCHAR FROM trace
                 WHERE day='2025-04-07' AND dayofweek(source_date)=0 ORDER BY code LIMIT 1""").fetchall(),
        "industry_change": con.execute("""SELECT code,min(date) AS first_date FROM panel
                 WHERE code='000701' GROUP BY code HAVING min(date)='2024-07-30'""").fetchall(),
        "flat_label": con.execute("SELECT code,date FROM panel WHERE return_forward_5=0 ORDER BY date,code LIMIT 1").fetchall(),
    }
    gates["boundary_examples_present"] = all(examples.values())
    snapshots = [BASE/"industry_selection.csv", BASE/"universe_manifest.json", BASE/"security_request.csv",
                 BASE/"sentiment_panel.parquet", BASE/"selected_intervals.parquet",
                 *sorted((BASE/"aligned").glob("*.parquet")), BASE/"aligned/coverage.csv",
                 *sorted((ROOT/"data/raw/cross_industry_v1/baostock_status").glob("*.csv"))]
    digests = {}
    for path in snapshots:
        with path.open("rb") as f:
            digests[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    report = {"passed": all(gates.values()), "checks": results, "gates": gates,
              "examples": examples, "sha256": digests}
    (BASE/"aligned/verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print({key: value for key, value in report.items() if key != "sha256"})
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
