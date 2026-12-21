"""Load processed data into Postgres and build the SQL layers.

    python -m clutch.db load     # schema + COPY all tables + staging views + marts
    python -m clutch.db marts    # rebuild only staging views + marts
    python -m clutch.db summary  # row counts and headline rates

Works against local Docker Postgres or Azure PostgreSQL: set DATABASE_URL.
"""

from __future__ import annotations

import argparse
import io
import logging

import pandas as pd
import psycopg

from clutch import config
from clutch.ingest.client import read_json_gz

log = logging.getLogger(__name__)
SQL_DIR = config.REPO_ROOT / "sql"
_INT_TYPES = {"smallint", "integer", "bigint"}


def connect() -> psycopg.Connection:
    # psycopg wants a libpq URL, not the SQLAlchemy "+psycopg" dialect form
    return psycopg.connect(config.DATABASE_URL.replace("postgresql+psycopg://", "postgresql://"))


def run_sql_file(conn: psycopg.Connection, name: str) -> None:
    log.info("running %s", name)
    conn.execute((SQL_DIR / name).read_text())
    conn.commit()


def _target_columns(conn, table: str) -> dict[str, str]:
    schema, name = table.split(".")
    rows = conn.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
        (schema, name)).fetchall()
    return dict(rows)


def copy_df(conn: psycopg.Connection, df: pd.DataFrame, table: str, chunk: int = 250_000) -> None:
    """Bulk-load a DataFrame with COPY, coercing columns to the table's types."""
    cols = _target_columns(conn, table)
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{table}: DataFrame lacks columns {sorted(missing)}")
    df = df[list(cols)].copy()
    for c, t in cols.items():
        if t in _INT_TYPES:
            df[c] = pd.to_numeric(df[c]).round().astype("Int64")
    col_list = ", ".join(cols)
    with conn.cursor() as cur:
        for start in range(0, len(df), chunk):
            buf = io.StringIO()
            df.iloc[start:start + chunk].to_csv(buf, index=False, header=False)
            buf.seek(0)
            with cur.copy(f"COPY {table} ({col_list}) FROM STDIN WITH (FORMAT csv)") as cp:
                while data := buf.read(1 << 20):
                    cp.write(data)
    conn.commit()
    log.info("loaded %s: %d rows", table, len(df))


def player_season_df() -> pd.DataFrame:
    frames = []
    for path in sorted((config.RAW_DIR / "players").glob("*.json.gz")):
        season, st = path.name.removesuffix(".json.gz").split("_", 1)
        rs = read_json_gz(path)["resultSets"][0]
        d = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
        d = d.rename(columns={"PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
                              "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team"})
        d.columns = [c.lower() for c in d.columns]
        d["season"] = season
        d["season_type"] = "Regular Season" if st == "regular_season" else "Playoffs"
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_all() -> None:
    p = config.PROCESSED_DIR
    with connect() as conn:
        run_sql_file(conn, "01_schema.sql")
        copy_df(conn, pd.read_parquet(p / "games.parquet"), "raw.games")
        copy_df(conn, player_season_df(), "raw.player_season")
        copy_df(conn, pd.read_parquet(p / "possessions.parquet"), "staging.possessions")
        copy_df(conn, pd.read_parquet(p / "events.parquet"), "staging.events")
        copy_df(conn, pd.read_parquet(p / "dq.parquet"), "staging.game_dq")
        conn.execute("ANALYZE")
        conn.commit()
    build_marts()


def build_marts() -> None:
    with connect() as conn:
        run_sql_file(conn, "02_staging.sql")
        run_sql_file(conn, "03_marts.sql")


def summary() -> None:
    q = {
        "games": "SELECT count(*) FROM raw.games WHERE has_pbp",
        "events": "SELECT count(*) FROM staging.events",
        "possessions": "SELECT count(*) FROM staging.possessions",
        "clutch possessions": "SELECT count(*) FROM staging.clutch_possessions",
        "clutch games": "SELECT count(DISTINCT game_id) FROM staging.clutch_possessions",
        "games within 6 at 2:00": "SELECT count(*) FROM marts.entry_states",
    }
    with connect() as conn:
        for label, sql in q.items():
            print(f"{label:>24}: {conn.execute(sql).fetchone()[0]:,}")
        for t in ["shot_rates", "ft_rates", "oreb_rates", "turnover_rates", "intentional_fouls",
                  "empirical_win_rates"]:
            print(f"\nmarts.{t}")
            print(pd.read_sql(f"SELECT * FROM marts.{t}", conn).round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.db")
    ap.add_argument("command", choices=["load", "marts", "summary"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"load": load_all, "marts": build_marts, "summary": summary}[args.command]()


if __name__ == "__main__":
    main()
