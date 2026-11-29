# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb==2.0.1"]
# ///
"""Freeze the training-only industry selection and align company GUBA observations locally."""
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/derived/cross_industry_v1"


def main():
    import os
    os.chdir(ROOT)
    con = duckdb.connect()
    con.execute("SET threads=4")
    def save(name, query):
        path = (OUT / name).as_posix().replace("'", "''")
        con.execute(f"COPY ({query}) TO '{path}'")
    def check(query, reason):
        n = con.execute(query).fetchone()[0]
        if n:
            raise ValueError(f"{reason}: {n}")
    manifest = json.loads((OUT / "guba/manifest.json").read_text(encoding="utf-8"))
    if len(manifest) != 24:
        raise ValueError("Incomplete workbook inventory")
    con.execute("""
      CREATE VIEW g AS SELECT * FROM read_parquet('data/derived/cross_industry_v1/guba/book_*.parquet');
      CREATE VIEW industries AS SELECT code, sector, sector_name, in_date::DATE AS start_day,
          coalesce(out_date::DATE, DATE '2099-01-01') AS end_day
          FROM read_csv('data/derived/cross_industry_v1/industry_intervals.csv',all_varchar=true);
      CREATE VIEW optical AS SELECT stkcd AS code, in_date::DATE AS start_day,
          coalesce(out_date::DATE, DATE '2099-01-01') AS end_day
          FROM read_csv('data/input/market/index_931723_members.csv',all_varchar=true);
      CREATE TABLE cal AS SELECT date::DATE AS day FROM read_csv_auto('data/input/market/trading_calendar.csv')
          WHERE date BETWEEN '2023-10-31' AND '2026-06-30';
      CREATE TABLE universe AS SELECT day, i.* FROM cal JOIN industries i
          ON day>=i.start_day AND day<i.end_day;
      CREATE TABLE pool AS SELECT u.day,u.code,u.sector,u.sector_name FROM universe u
          ANTI JOIN optical o ON u.code=o.code AND u.day>=o.start_day AND u.day<o.end_day;
      CREATE TABLE slot_clock AS
          WITH days AS (SELECT d::DATE AS src FROM generate_series(DATE '2023-10-31',DATE '2026-06-30',INTERVAL 1 DAY) t(d)),
          slots AS (SELECT src, unnest(CASE dayofweek(src)
            WHEN 0 THEN ['0:00-24:00'] WHEN 6 THEN ['0:00-24:00']
            WHEN 1 THEN ['0:00-9:00','9:00-15:00']
            WHEN 5 THEN ['15:00-9:00','9:00-15:00','15:00-24:00']
            ELSE ['15:00-9:00','9:00-15:00'] END) AS slot FROM days),
          ends AS (SELECT *, CASE WHEN slot IN ('0:00-24:00','15:00-24:00') THEN src+INTERVAL 1 DAY
                         WHEN slot='9:00-15:00' THEN src+INTERVAL 15 HOUR ELSE src+INTERVAL 9 HOUR END AS end_at,
             CASE slot WHEN '0:00-24:00' THEN 24 WHEN '15:00-24:00' THEN 9 WHEN '0:00-9:00' THEN 9
                  WHEN '9:00-15:00' THEN 6 ELSE 18 END AS hours FROM slots)
          SELECT ends.*, cal.day FROM ends ASOF LEFT JOIN cal ON ends.end_at <= cal.day+INTERVAL 16 HOUR;
    """)
    check("SELECT count(*) FROM (SELECT day,code FROM universe GROUP BY ALL HAVING count(*)>1)", "Ambiguous industry")
    check("SELECT count(*) FROM (SELECT Scode,Date,Time FROM g GROUP BY ALL HAVING count(*)>1)", "Duplicate GUBA key")
    check("""SELECT count(*) FROM g ANTI JOIN slot_clock s ON g.Date=s.src AND g.Time=s.slot
             WHERE g.Date BETWEEN '2023-10-31' AND '2026-06-30'""", "Unexpected source interval")
    check("SELECT count(*) FROM slot_clock WHERE end_at>day+INTERVAL 16 HOUR", "Late input")
    con.execute("""
      CREATE TABLE observed AS SELECT g.Scode AS code,s.day,
        sum(Tpostnum)::BIGINT AS total_posts,sum(Pospostnum)::BIGINT AS pos,
        sum(Negpostnum)::BIGINT AS neg,sum(Neupostnum)::BIGINT AS neutral,
        sum(s.hours)::INT AS observed_hours,count(*)::INT AS observed_slots, max(s.end_at) AS latest_interval
        FROM g JOIN slot_clock s ON g.Date=s.src AND g.Time=s.slot WHERE s.day IS NOT NULL GROUP BY ALL;
      CREATE TABLE stats AS WITH company AS (
        SELECT sector,sector_name,p.code,median(o.total_posts/o.observed_hours) AS company_rate
        FROM pool p JOIN observed o USING(day,code) WHERE day BETWEEN '2023-11-28' AND '2024-12-31'
        GROUP BY ALL HAVING count(*)>=60)
        SELECT sector,sector_name,count(*) AS companies,median(company_rate) AS rate FROM company GROUP BY ALL HAVING count(*)>=20;
    """)
    stats = con.sql("SELECT sector,sector_name,rate FROM stats ORDER BY rate,sector").fetchall()
    selected = []
    for q in [.25,.50,.75]:
        # Percentile of ordered industry ranks, with ties resolved by sector code.
        goal = q * (len(stats)-1)
        idx = min((i for i in range(len(stats)) if i not in selected),key=lambda i:(abs(i-goal),stats[i][0]))
        selected.append(idx)
    con.execute("CREATE TABLE chosen(sector VARCHAR, attention_band VARCHAR)")
    con.executemany("INSERT INTO chosen VALUES (?,?)",[(stats[i][0],b) for i,b in zip(selected,["low","medium","high"])])
    save("industry_selection.csv","SELECT s.*,c.attention_band FROM stats s LEFT JOIN chosen c USING(sector) ORDER BY rate,sector")
    save("training_coverage.csv","""SELECT sector,count(*) expected_company_days,count(observed_slots) observed_company_days,
         count(observed_slots)/count(*) coverage FROM pool LEFT JOIN observed USING(day,code)
         WHERE day BETWEEN '2023-11-28' AND '2024-12-31' GROUP BY sector ORDER BY sector""")
    save("security_request.csv","""SELECT DISTINCT code,sector,sector_name FROM pool JOIN chosen USING(sector)
                                  WHERE day>='2023-11-28' ORDER BY sector,code""")
    save("optical_exclusions.parquet","""SELECT day,u.code,u.sector FROM universe u JOIN chosen USING(sector)
         JOIN optical o ON u.code=o.code AND day>=o.start_day AND day<o.end_day""")
    save("selected_intervals.parquet","""SELECT p.day,g.Scode AS code,g.Date AS source_date,g.Time AS slot,s.end_at,
         s.hours,g.book_id,g.excel_row,g.Tpostnum,g.Pospostnum,g.Negpostnum,g.Neupostnum
         FROM g JOIN slot_clock s ON g.Date=s.src AND g.Time=s.slot JOIN pool p ON p.day=s.day AND p.code=g.Scode
         JOIN chosen c ON c.sector=p.sector ORDER BY day,code,end_at""")
    save("sentiment_panel.parquet","""WITH windows AS (SELECT day,count(*) AS expected_slots,sum(hours) AS expected_hours,
         min(end_at-hours*INTERVAL 1 HOUR) AS window_start FROM slot_clock WHERE day IS NOT NULL GROUP BY day)
         SELECT p.*,c.attention_band AS sector_band,p.day+INTERVAL 16 HOUR AS cutoff_shanghai,
         w.expected_slots,w.expected_hours,w.window_start,o.total_posts,o.pos,o.neg,o.neutral,
         coalesce(o.observed_hours,0) AS observed_hours,coalesce(o.observed_slots,0) AS observed_slots,
         o.latest_interval,o.total_posts/o.observed_hours AS post_rate,
         (o.pos-o.neg)/nullif(o.total_posts,0) AS net_sentiment
         FROM pool p JOIN chosen c USING(sector) JOIN windows w USING(day) LEFT JOIN observed o USING(day,code)
         ORDER BY code,day""")
    save("sentiment_coverage.csv","""SELECT sector,sector_name,date_trunc('quarter',day)::DATE AS quarter,
         count(*) AS expected_company_days,count(DISTINCT code) AS companies,count(total_posts) AS observed_days,
         count(*) FILTER (WHERE total_posts=0) AS observed_zero_days,count(*)-count(total_posts) AS missing_days
         FROM read_parquet('data/derived/cross_industry_v1/sentiment_panel.parquet') WHERE day>='2023-11-28' GROUP BY ALL ORDER BY sector,quarter""")
    for i in selected:
        print(stats[i])


if __name__ == "__main__":
    main()
