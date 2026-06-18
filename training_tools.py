import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

from history_db import list_completed_predictions


CONFIG_PATH = Path(__file__).resolve().parent / "worldcup_trained_config.json"


PARAM_GRID = {
    "market_weight": [0.28, 0.34, 0.40],
    "tarot_max_boost": [0.04, 0.08, 0.12],
    "round1_draw_boost": [0.03, 0.05, 0.07],
}


def _clip_prob(value: float) -> float:
    return max(1e-12, min(1.0, value))


def _normalize(row: Dict[str, float]) -> Dict[str, float]:
    total = row["home"] + row["draw"] + row["away"]
    if total <= 0:
        return {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
    return {key: row[key] / total for key in ("home", "draw", "away")}


def _score_rows(rows: List[Dict[str, object]], params: Dict[str, float]) -> Dict[str, object]:
    correct = 0
    log_loss = 0.0
    brier = 0.0

    for row in rows:
        objective = {
            "home": float(row["objective_home"]),
            "draw": float(row["objective_draw"]),
            "away": float(row["objective_away"]),
        }
        final = {
            "home": float(row["final_home"]),
            "draw": float(row["final_draw"]),
            "away": float(row["final_away"]),
        }

        tarot_delta = {
            key: final[key] - objective[key]
            for key in ("home", "draw", "away")
        }
        candidate = {
            key: objective[key] + tarot_delta[key] * (params["tarot_max_boost"] / 0.08)
            for key in ("home", "draw", "away")
        }
        candidate["draw"] *= 1.0 + params["round1_draw_boost"]
        candidate = _normalize(candidate)

        actual = row["actual_result"]
        pick = max(candidate, key=candidate.get)
        correct += int(pick == actual)
        log_loss += -math.log(_clip_prob(candidate[actual]))
        brier += sum(
            (candidate[key] - (1.0 if key == actual else 0.0)) ** 2
            for key in ("home", "draw", "away")
        )

    n = len(rows)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "correct": correct,
        "log_loss": log_loss / n if n else None,
        "brier": brier / n if n else None,
        "params": params,
    }


def train_from_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("没有带真实赛果的历史记录，无法训练。")

    best = None
    all_results = []
    for market_weight in PARAM_GRID["market_weight"]:
        for tarot_max_boost in PARAM_GRID["tarot_max_boost"]:
            for round1_draw_boost in PARAM_GRID["round1_draw_boost"]:
                params = {
                    "market_weight": market_weight,
                    "tarot_max_boost": tarot_max_boost,
                    "round1_draw_boost": round1_draw_boost,
                }
                result = _score_rows(rows, params)
                all_results.append(result)
                if (
                    best is None
                    or result["accuracy"] > best["accuracy"]
                    or (
                        result["accuracy"] == best["accuracy"]
                        and result["log_loss"] < best["log_loss"]
                    )
                ):
                    best = result

    return {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "source": "sqlite_completed_predictions",
        "sample_count": len(rows),
        "best": best,
        "all_results": all_results,
    }


def train_from_sqlite() -> Dict[str, object]:
    return train_from_rows(list_completed_predictions())


def train_from_csv_path(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {
        "objective_home",
        "objective_draw",
        "objective_away",
        "final_home",
        "final_draw",
        "final_away",
        "actual_result",
    }
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"CSV 缺少字段：{sorted(missing)}")
    return train_from_rows(rows)


def save_training_config(result: Dict[str, object], path: Path = CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
