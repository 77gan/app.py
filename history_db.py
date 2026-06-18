import json
import sqlite3
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List


DB_PATH = Path(__file__).resolve().parent / "match_history.sqlite3"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                tournament TEXT,
                objective_home REAL NOT NULL,
                objective_draw REAL NOT NULL,
                objective_away REAL NOT NULL,
                final_home REAL NOT NULL,
                final_draw REAL NOT NULL,
                final_away REAL NOT NULL,
                objective_pick TEXT NOT NULL,
                final_pick TEXT NOT NULL,
                confidence_level TEXT NOT NULL,
                top_score TEXT,
                home_score INTEGER,
                away_score INTEGER,
                actual_result TEXT,
                objective_hit INTEGER,
                final_hit INTEGER,
                input_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )
        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        for column, definition in {
            "home_score": "INTEGER",
            "away_score": "INTEGER",
            "actual_result": "TEXT",
            "objective_hit": "INTEGER",
            "final_hit": "INTEGER",
        }.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {definition}")


def save_prediction(config: Dict[str, object], result: Dict[str, object]) -> int:
    init_db()
    match = config.get("match", {})
    objective = result["objective_outcomes"]
    final = result["outcomes"]
    objective_pick = result["objective_confidence"]["pick"]
    final_pick = result["confidence"]["pick"]
    confidence_level = result["confidence"]["level"]
    top_score = result["top_scores"][0]["score"] if result.get("top_scores") else ""

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at,
                home_team,
                away_team,
                tournament,
                objective_home,
                objective_draw,
                objective_away,
                final_home,
                final_draw,
                final_away,
                objective_pick,
                final_pick,
                confidence_level,
                top_score,
                input_json,
                result_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                match.get("home_team", ""),
                match.get("away_team", ""),
                match.get("tournament", ""),
                objective["home"],
                objective["draw"],
                objective["away"],
                final["home"],
                final["draw"],
                final["away"],
                objective_pick,
                final_pick,
                confidence_level,
                top_score,
                json.dumps(config, ensure_ascii=False),
                json.dumps(result, ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid)


def list_predictions(limit: int = 200) -> List[Dict[str, object]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                created_at,
                home_team,
                away_team,
                tournament,
                objective_home,
                objective_draw,
                objective_away,
                final_home,
                final_draw,
                final_away,
                objective_pick,
                final_pick,
                confidence_level,
                top_score
                home_score,
                away_score,
                actual_result,
                objective_hit,
                final_hit
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_completed_predictions(limit: int = 10000) -> List[Dict[str, object]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE actual_result IS NOT NULL
            ORDER BY id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def actual_result_from_score(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def update_actual_score(prediction_id: int, home_score: int, away_score: int) -> Dict[str, object]:
    init_db()
    actual = actual_result_from_score(home_score, away_score)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT objective_pick, final_pick FROM predictions WHERE id = ?",
            (prediction_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Prediction id not found: {prediction_id}")

        objective_hit = int(row["objective_pick"] == actual)
        final_hit = int(row["final_pick"] == actual)
        conn.execute(
            """
            UPDATE predictions
            SET home_score = ?,
                away_score = ?,
                actual_result = ?,
                objective_hit = ?,
                final_hit = ?
            WHERE id = ?
            """,
            (home_score, away_score, actual, objective_hit, final_hit, prediction_id),
        )

    return {
        "prediction_id": prediction_id,
        "home_score": home_score,
        "away_score": away_score,
        "actual_result": actual,
        "objective_hit": bool(objective_hit),
        "final_hit": bool(final_hit),
    }


def export_predictions_csv(path: str) -> str:
    rows = list_predictions(limit=100000)
    if not rows:
        headers = [
            "id",
            "created_at",
            "home_team",
            "away_team",
            "tournament",
            "objective_home",
            "objective_draw",
            "objective_away",
            "final_home",
            "final_draw",
            "final_away",
            "objective_pick",
            "final_pick",
            "confidence_level",
            "top_score",
            "home_score",
            "away_score",
            "actual_result",
            "objective_hit",
            "final_hit",
        ]
    else:
        headers = list(rows[0].keys())

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return path
