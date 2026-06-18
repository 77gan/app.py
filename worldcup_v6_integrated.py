import json
import math
import os
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple


MAX_GOALS = 10


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def poisson(k: int, expected: float) -> float:
    return math.exp(-expected) * expected**k / math.factorial(k)


def normalize_odds(home: float, draw: float, away: float) -> Dict[str, float]:
    if min(home, draw, away) <= 1.0:
        raise ValueError("Decimal odds must all be greater than 1.00")
    inv = {"home": 1 / home, "draw": 1 / draw, "away": 1 / away}
    total = sum(inv.values())
    return {key: value / total for key, value in inv.items()}


@dataclass
class MatchInput:
    home_team: str
    away_team: str
    home_xg_for_avg: Optional[float] = None
    home_xg_against_avg: Optional[float] = None
    away_xg_for_avg: Optional[float] = None
    away_xg_against_avg: Optional[float] = None
    home_scored_avg: Optional[float] = None
    home_conceded_avg: Optional[float] = None
    away_scored_avg: Optional[float] = None
    away_conceded_avg: Optional[float] = None
    opening_home_odds: Optional[float] = None
    opening_draw_odds: Optional[float] = None
    opening_away_odds: Optional[float] = None
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    opening_handicap: Optional[float] = None
    current_handicap: Optional[float] = None
    opening_total_goals: Optional[float] = None
    current_total_goals: Optional[float] = None
    tournament: str = ""
    round_number: Optional[int] = None
    neutral: bool = True
    home_core_missing: bool = False
    away_core_missing: bool = False
    home_goalkeeper_missing: bool = False
    away_goalkeeper_missing: bool = False
    home_defender_missing: bool = False
    away_defender_missing: bool = False
    home_midfielder_missing: bool = False
    away_midfielder_missing: bool = False
    home_forward_missing: bool = False
    away_forward_missing: bool = False
    home_must_win: bool = False
    away_must_win: bool = False
    home_accept_draw: bool = False
    away_accept_draw: bool = False
    home_rotation_risk: bool = False
    away_rotation_risk: bool = False
    home_fatigue_risk: bool = False
    away_fatigue_risk: bool = False
    heat_or_bad_weather: bool = False
    high_temperature: bool = False
    high_humidity: bool = False
    strong_wind: bool = False
    rain: bool = False
    home_rest_days: Optional[int] = None
    away_rest_days: Optional[int] = None
    home_travel_km: Optional[float] = None
    away_travel_km: Optional[float] = None
    home_clean_sheet_rate: Optional[float] = None
    away_clean_sheet_rate: Optional[float] = None
    tarot_enabled: bool = False
    tarot_pick: str = ""
    tarot_strength: Optional[float] = None


@dataclass
class TeamProfile:
    team: str
    matches: int
    goals_for_avg: float
    goals_against_avg: float
    clean_sheet_rate: float
    last_match_date: str
    source: str


@dataclass
class TrainingSnapshot:
    trained_at: str
    as_of: str
    source_path: str
    source_type: str
    row_count: int
    verified: bool
    warnings: List[str]
    teams: Dict[str, TeamProfile]


class AutoTrainer:
    REQUIRED_COLUMNS = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    }

    @staticmethod
    def _parse_date(value: str) -> date:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()

    @classmethod
    def train_from_results_csv(
        cls,
        path: str,
        as_of: Optional[str] = None,
        lookback_matches: int = 10,
    ) -> TrainingSnapshot:
        import csv

        cutoff = cls._parse_date(as_of) if as_of else date.today()
        warnings: List[str] = []
        rows = []

        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = set(reader.fieldnames or [])
            missing = cls.REQUIRED_COLUMNS - fieldnames
            if missing:
                raise ValueError(f"CSV missing required columns: {sorted(missing)}")

            for index, row in enumerate(reader, start=2):
                try:
                    match_date = cls._parse_date(row["date"])
                    if match_date >= cutoff:
                        continue
                    home_score = int(row["home_score"])
                    away_score = int(row["away_score"])
                    if home_score < 0 or away_score < 0:
                        raise ValueError("negative score")
                    home_team = row["home_team"].strip()
                    away_team = row["away_team"].strip()
                    if not home_team or not away_team:
                        raise ValueError("empty team")
                except Exception as exc:
                    warnings.append(f"skipped row {index}: {exc}")
                    continue

                rows.append(
                    {
                        "date": match_date,
                        "home": home_team,
                        "away": away_team,
                        "home_score": home_score,
                        "away_score": away_score,
                    }
                )

        if not rows:
            raise ValueError("No verified historical rows available for training")

        rows.sort(key=lambda item: item["date"])
        appearances: Dict[str, List[Dict[str, object]]] = {}
        for row in rows:
            appearances.setdefault(row["home"], []).append(
                {
                    "date": row["date"],
                    "for": row["home_score"],
                    "against": row["away_score"],
                }
            )
            appearances.setdefault(row["away"], []).append(
                {
                    "date": row["date"],
                    "for": row["away_score"],
                    "against": row["home_score"],
                }
            )

        teams: Dict[str, TeamProfile] = {}
        for team, matches in appearances.items():
            recent = matches[-lookback_matches:]
            goals_for = sum(float(item["for"]) for item in recent) / len(recent)
            goals_against = sum(float(item["against"]) for item in recent) / len(recent)
            clean_sheets = sum(1 for item in recent if int(item["against"]) == 0) / len(recent)
            teams[team] = TeamProfile(
                team=team,
                matches=len(matches),
                goals_for_avg=goals_for,
                goals_against_avg=goals_against,
                clean_sheet_rate=clean_sheets,
                last_match_date=matches[-1]["date"].isoformat(),
                source=path,
            )

        return TrainingSnapshot(
            trained_at=datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            as_of=cutoff.isoformat(),
            source_path=path,
            source_type="verified_results_csv",
            row_count=len(rows),
            verified=True,
            warnings=warnings,
            teams=teams,
        )

    @staticmethod
    def save_snapshot(snapshot: TrainingSnapshot, path: str) -> None:
        payload = asdict(snapshot)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

    @staticmethod
    def load_snapshot(path: str) -> TrainingSnapshot:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
        payload["teams"] = {
            name: TeamProfile(**profile)
            for name, profile in payload.get("teams", {}).items()
        }
        return TrainingSnapshot(**payload)

    @staticmethod
    def build_match_from_snapshot(
        snapshot: TrainingSnapshot,
        home_team: str,
        away_team: str,
        **manual_fields,
    ) -> MatchInput:
        home = snapshot.teams.get(home_team)
        away = snapshot.teams.get(away_team)
        if not home or not away:
            missing = [team for team, profile in ((home_team, home), (away_team, away)) if not profile]
            raise ValueError(f"Team profile missing from verified training data: {missing}")

        manual_fields.setdefault("home_scored_avg", home.goals_for_avg)
        manual_fields.setdefault("home_conceded_avg", home.goals_against_avg)
        manual_fields.setdefault("away_scored_avg", away.goals_for_avg)
        manual_fields.setdefault("away_conceded_avg", away.goals_against_avg)
        manual_fields.setdefault("home_clean_sheet_rate", home.clean_sheet_rate)
        manual_fields.setdefault("away_clean_sheet_rate", away.clean_sheet_rate)
        return MatchInput(home_team=home_team, away_team=away_team, **manual_fields)

    @classmethod
    def auto_train_loop(
        cls,
        source_path: str,
        output_path: str,
        interval_seconds: int = 3600,
        as_of: Optional[str] = None,
    ) -> None:
        while True:
            snapshot = cls.train_from_results_csv(source_path, as_of=as_of)
            cls.save_snapshot(snapshot, output_path)
            print(
                f"trained {snapshot.row_count} verified rows, "
                f"{len(snapshot.teams)} teams -> {output_path}"
            )
            time.sleep(interval_seconds)


class DataFetcher:
    @staticmethod
    def _get_json(url: str, timeout: int = 15) -> Dict[str, object]:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "worldcup-v6-integrated/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _team_match(name: str, target: str) -> bool:
        left = name.lower().replace(" ", "")
        right = target.lower().replace(" ", "")
        return left == right or left in right or right in left

    @classmethod
    def fetch_odds_from_the_odds_api(
        cls,
        home_team: str,
        away_team: str,
        api_key: Optional[str] = None,
        sport_key: str = "soccer_fifa_world_cup",
        regions: str = "eu,uk,us",
        markets: str = "h2h",
        odds_format: str = "decimal",
    ) -> Dict[str, object]:
        api_key = api_key or os.getenv("THE_ODDS_API_KEY")
        if not api_key:
            return {
                "ok": False,
                "reason": "missing THE_ODDS_API_KEY",
                "home_odds": None,
                "draw_odds": None,
                "away_odds": None,
            }

        query = urllib.parse.urlencode(
            {
                "apiKey": api_key,
                "regions": regions,
                "markets": markets,
                "oddsFormat": odds_format,
            }
        )
        url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/?{query}"

        try:
            events = cls._get_json(url)
        except Exception as exc:
            return {"ok": False, "reason": f"odds fetch failed: {exc}"}

        if not isinstance(events, list):
            return {"ok": False, "reason": "unexpected odds response"}

        selected = None
        for event in events:
            event_home = str(event.get("home_team", ""))
            event_away = str(event.get("away_team", ""))
            teams = [event_home, event_away] + [str(team) for team in event.get("teams", [])]
            has_home = any(cls._team_match(team, home_team) for team in teams)
            has_away = any(cls._team_match(team, away_team) for team in teams)
            if has_home and has_away:
                selected = event
                break

        if not selected:
            return {"ok": False, "reason": "match not found in odds feed"}

        prices = {"home": [], "draw": [], "away": []}
        for bookmaker in selected.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []):
                    name = str(outcome.get("name", ""))
                    price = outcome.get("price")
                    if not isinstance(price, (int, float)):
                        continue
                    if cls._team_match(name, home_team):
                        prices["home"].append(float(price))
                    elif cls._team_match(name, away_team):
                        prices["away"].append(float(price))
                    elif name.lower() in {"draw", "tie"}:
                        prices["draw"].append(float(price))

        if not all(prices[key] for key in prices):
            return {
                "ok": False,
                "reason": "incomplete h2h odds",
                "event": selected.get("id"),
            }

        avg = {key: sum(values) / len(values) for key, values in prices.items()}
        return {
            "ok": True,
            "source": "the-odds-api",
            "event_id": selected.get("id"),
            "commence_time": selected.get("commence_time"),
            "home_odds": avg["home"],
            "draw_odds": avg["draw"],
            "away_odds": avg["away"],
            "bookmaker_count": max(len(values) for values in prices.values()),
        }

    @classmethod
    def fetch_weather_open_meteo(
        cls,
        latitude: float,
        longitude: float,
        match_date: Optional[str] = None,
        kickoff_hour: int = 15,
    ) -> Dict[str, object]:
        target_date = match_date or date.today().isoformat()
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,weather_code",
            "timezone": "auto",
            "start_date": target_date,
            "end_date": target_date,
        }
        url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)

        try:
            payload = cls._get_json(url)
        except Exception as exc:
            return {"ok": False, "reason": f"weather fetch failed: {exc}"}

        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            return {"ok": False, "reason": "no hourly weather returned"}

        target_prefix = f"{target_date}T{kickoff_hour:02d}:"
        index = next((i for i, value in enumerate(times) if str(value).startswith(target_prefix)), None)
        if index is None:
            index = min(range(len(times)), key=lambda i: abs(int(str(times[i])[11:13]) - kickoff_hour))

        def pick(key: str) -> Optional[float]:
            values = hourly.get(key, [])
            if index >= len(values) or values[index] is None:
                return None
            return float(values[index])

        temperature = pick("temperature_2m")
        humidity = pick("relative_humidity_2m")
        wind = pick("wind_speed_10m")
        precipitation = pick("precipitation")
        code = pick("weather_code")
        rainy_codes = {51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99}

        high_temperature = temperature is not None and temperature >= 30
        high_humidity = humidity is not None and humidity >= 75
        strong_wind = wind is not None and wind >= 30
        rain = (precipitation is not None and precipitation >= 0.5) or int(code or 0) in rainy_codes

        return {
            "ok": True,
            "source": "open-meteo",
            "time": times[index],
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "wind_kmh": wind,
            "precipitation_mm": precipitation,
            "weather_code": code,
            "high_temperature": high_temperature,
            "high_humidity": high_humidity,
            "strong_wind": strong_wind,
            "rain": rain,
            "heat_or_bad_weather": high_temperature or high_humidity or strong_wind or rain,
        }

    @classmethod
    def build_match_best_effort(
        cls,
        home_team: str,
        away_team: str,
        api_key: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        match_date: Optional[str] = None,
        kickoff_hour: int = 15,
        **manual_fields,
    ) -> Tuple[MatchInput, Dict[str, object]]:
        metadata: Dict[str, object] = {"odds": None, "weather": None, "warnings": []}

        odds = cls.fetch_odds_from_the_odds_api(home_team, away_team, api_key=api_key)
        metadata["odds"] = odds
        if odds.get("ok"):
            manual_fields.setdefault("home_odds", odds.get("home_odds"))
            manual_fields.setdefault("draw_odds", odds.get("draw_odds"))
            manual_fields.setdefault("away_odds", odds.get("away_odds"))
        else:
            metadata["warnings"].append(odds.get("reason", "odds unavailable"))

        if latitude is not None and longitude is not None:
            weather = cls.fetch_weather_open_meteo(latitude, longitude, match_date, kickoff_hour)
            metadata["weather"] = weather
            if weather.get("ok"):
                for key in ("high_temperature", "high_humidity", "strong_wind", "rain", "heat_or_bad_weather"):
                    manual_fields.setdefault(key, weather.get(key))
            else:
                metadata["warnings"].append(weather.get("reason", "weather unavailable"))
        else:
            metadata["warnings"].append("weather skipped: latitude/longitude not provided")

        allowed = set(MatchInput.__dataclass_fields__)
        clean_fields = {key: value for key, value in manual_fields.items() if key in allowed}
        ignored = sorted(set(manual_fields) - allowed)
        if ignored:
            metadata["warnings"].append(f"ignored fields: {', '.join(ignored)}")

        match = MatchInput(home_team=home_team, away_team=away_team, **clean_fields)
        return match, metadata


class WorldCupV6Integrated:
    def __init__(self):
        self.home_goal_average = 1.45
        self.away_goal_average = 1.15

    def matrix(self, home_xg: float, away_xg: float) -> List[List[float]]:
        home_probs = [poisson(i, home_xg) for i in range(MAX_GOALS + 1)]
        away_probs = [poisson(i, away_xg) for i in range(MAX_GOALS + 1)]
        matrix = [
            [home_probs[h] * away_probs[a] for a in range(MAX_GOALS + 1)]
            for h in range(MAX_GOALS + 1)
        ]
        total = sum(sum(row) for row in matrix)
        return [[value / total for value in row] for row in matrix]

    @staticmethod
    def outcomes(matrix: List[List[float]]) -> Dict[str, float]:
        result = {"home": 0.0, "draw": 0.0, "away": 0.0}
        for h, row in enumerate(matrix):
            for a, p in enumerate(row):
                if h > a:
                    result["home"] += p
                elif h == a:
                    result["draw"] += p
                else:
                    result["away"] += p
        return result

    @staticmethod
    def normalize_outcomes(outcomes: Dict[str, float]) -> Dict[str, float]:
        clipped = {key: max(0.0, value) for key, value in outcomes.items()}
        total = sum(clipped.values())
        return {key: value / total for key, value in clipped.items()}

    def base_xg(self, match: MatchInput) -> Tuple[float, float]:
        home_xg = self.home_goal_average
        away_xg = self.away_goal_average

        xg_values = (
            match.home_xg_for_avg,
            match.home_xg_against_avg,
            match.away_xg_for_avg,
            match.away_xg_against_avg,
        )
        if all(value is not None for value in xg_values):
            xg_home = (match.home_xg_for_avg + match.away_xg_against_avg) / 2
            xg_away = (match.away_xg_for_avg + match.home_xg_against_avg) / 2
            home_xg = 0.20 * home_xg + 0.80 * xg_home
            away_xg = 0.20 * away_xg + 0.80 * xg_away

        recent_values = (
            match.home_scored_avg,
            match.home_conceded_avg,
            match.away_scored_avg,
            match.away_conceded_avg,
        )
        if all(value is not None for value in recent_values):
            recent_home = (match.home_scored_avg + match.away_conceded_avg) / 2
            recent_away = (match.away_scored_avg + match.home_conceded_avg) / 2
            home_xg = 0.35 * home_xg + 0.65 * recent_home
            away_xg = 0.35 * away_xg + 0.65 * recent_away

        if match.away_goalkeeper_missing:
            home_xg *= 1.12
        if match.home_goalkeeper_missing:
            away_xg *= 1.12
        if match.away_defender_missing:
            home_xg *= 1.08
        if match.home_defender_missing:
            away_xg *= 1.08
        if match.home_forward_missing:
            home_xg *= 0.88
        if match.away_forward_missing:
            away_xg *= 0.88
        if match.home_midfielder_missing:
            home_xg *= 0.94
            away_xg *= 1.03
        if match.away_midfielder_missing:
            away_xg *= 0.94
            home_xg *= 1.03

        if match.heat_or_bad_weather or match.high_temperature or match.high_humidity:
            home_xg *= 0.96
            away_xg *= 0.96
        if match.strong_wind or match.rain:
            home_xg *= 0.94
            away_xg *= 0.94

        return clamp(home_xg, 0.15, 4.5), clamp(away_xg, 0.15, 4.5)

    def fit_to_market(self, home_xg: float, away_xg: float, market: Dict[str, float]) -> Tuple[float, float]:
        best = (float("inf"), home_xg, away_xg)
        for hs in range(-12, 13):
            candidate_home = clamp(home_xg + hs * 0.06, 0.15, 4.5)
            for aas in range(-12, 13):
                candidate_away = clamp(away_xg + aas * 0.06, 0.15, 4.5)
                out = self.outcomes(self.matrix(candidate_home, candidate_away))
                error = sum((out[key] - market[key]) ** 2 for key in market)
                penalty = 0.035 * ((candidate_home - home_xg) ** 2 + (candidate_away - away_xg) ** 2)
                score = error + penalty
                if score < best[0]:
                    best = (score, candidate_home, candidate_away)
        return best[1], best[2]

    def apply_objective_adjustments(
        self,
        outcomes: Dict[str, float],
        match: MatchInput,
        market: Optional[Dict[str, float]],
    ) -> Tuple[Dict[str, float], List[str]]:
        adjusted = dict(outcomes)
        notes = []

        if market:
            market_weight = 0.34
            adjusted = {
                key: (1 - market_weight) * adjusted[key] + market_weight * market[key]
                for key in adjusted
            }
            notes.append(f"market_blend={market_weight:.2f}")

        if match.home_core_missing:
            adjusted["home"] *= 0.84
            adjusted["draw"] *= 1.10
            adjusted["away"] *= 1.07
            notes.append("home_core_missing")
        if match.away_core_missing:
            adjusted["away"] *= 0.84
            adjusted["draw"] *= 1.10
            adjusted["home"] *= 1.07
            notes.append("away_core_missing")

        if match.home_must_win:
            adjusted["home"] *= 1.06
            adjusted["draw"] *= 0.97
            notes.append("home_must_win")
        if match.away_must_win:
            adjusted["away"] *= 1.06
            adjusted["draw"] *= 0.97
            notes.append("away_must_win")
        if match.home_accept_draw:
            adjusted["draw"] *= 1.06
            adjusted["home"] *= 0.98
            notes.append("home_accept_draw")
        if match.away_accept_draw:
            adjusted["draw"] *= 1.06
            adjusted["away"] *= 0.98
            notes.append("away_accept_draw")

        if match.home_rotation_risk:
            adjusted["home"] *= 0.93
            adjusted["draw"] *= 1.04
            adjusted["away"] *= 1.03
            notes.append("home_rotation_risk")
        if match.away_rotation_risk:
            adjusted["away"] *= 0.93
            adjusted["draw"] *= 1.04
            adjusted["home"] *= 1.03
            notes.append("away_rotation_risk")

        if match.home_fatigue_risk:
            adjusted["home"] *= 0.94
            adjusted["draw"] *= 1.04
            adjusted["away"] *= 1.03
            notes.append("home_fatigue_risk")
        if match.away_fatigue_risk:
            adjusted["away"] *= 0.94
            adjusted["draw"] *= 1.04
            adjusted["home"] *= 1.03
            notes.append("away_fatigue_risk")
        if match.home_rest_days is not None and match.away_rest_days is not None:
            rest_diff = match.home_rest_days - match.away_rest_days
            if rest_diff >= 2:
                adjusted["home"] *= 1.04
                adjusted["away"] *= 0.97
                notes.append(f"home_rest_edge={rest_diff}")
            elif rest_diff <= -2:
                adjusted["away"] *= 1.04
                adjusted["home"] *= 0.97
                notes.append(f"away_rest_edge={-rest_diff}")
        if match.home_travel_km is not None and match.away_travel_km is not None:
            travel_diff = match.home_travel_km - match.away_travel_km
            if travel_diff >= 2500:
                adjusted["home"] *= 0.96
                adjusted["draw"] *= 1.02
                adjusted["away"] *= 1.02
                notes.append(f"home_travel_disadvantage={travel_diff:.0f}km")
            elif travel_diff <= -2500:
                adjusted["away"] *= 0.96
                adjusted["draw"] *= 1.02
                adjusted["home"] *= 1.02
                notes.append(f"away_travel_disadvantage={-travel_diff:.0f}km")
        if match.heat_or_bad_weather or match.high_temperature or match.high_humidity:
            adjusted["draw"] *= 1.04
            notes.append("heat_humidity")
        if match.strong_wind:
            adjusted["draw"] *= 1.03
            notes.append("strong_wind")
        if match.rain:
            adjusted["draw"] *= 1.03
            notes.append("rain")

        if match.away_goalkeeper_missing:
            adjusted["home"] *= 1.07
            adjusted["draw"] *= 0.97
            notes.append("away_goalkeeper_missing")
        if match.home_goalkeeper_missing:
            adjusted["away"] *= 1.07
            adjusted["draw"] *= 0.97
            notes.append("home_goalkeeper_missing")
        if match.away_defender_missing:
            adjusted["home"] *= 1.05
            adjusted["draw"] *= 0.98
            notes.append("away_defender_missing")
        if match.home_defender_missing:
            adjusted["away"] *= 1.05
            adjusted["draw"] *= 0.98
            notes.append("home_defender_missing")
        if match.away_midfielder_missing:
            adjusted["home"] *= 1.03
            adjusted["draw"] *= 0.99
            notes.append("away_midfielder_missing")
        if match.home_midfielder_missing:
            adjusted["away"] *= 1.03
            adjusted["draw"] *= 0.99
            notes.append("home_midfielder_missing")
        if match.away_forward_missing:
            adjusted["away"] *= 0.90
            adjusted["draw"] *= 1.04
            adjusted["home"] *= 1.03
            notes.append("away_forward_missing")
        if match.home_forward_missing:
            adjusted["home"] *= 0.90
            adjusted["draw"] *= 1.04
            adjusted["away"] *= 1.03
            notes.append("home_forward_missing")

        if match.opening_home_odds and match.home_odds:
            odds_drop = (match.opening_home_odds - match.home_odds) / match.opening_home_odds
            if odds_drop >= 0.03:
                adjusted["home"] *= 1.0 + min(0.05, odds_drop)
                notes.append(f"home_odds_drop={odds_drop:.2f}")
            elif odds_drop <= -0.03:
                adjusted["home"] *= 1.0 + max(-0.05, odds_drop)
                adjusted["draw"] *= 1.02
                adjusted["away"] *= 1.02
                notes.append(f"home_odds_drift={odds_drop:.2f}")
        if match.opening_draw_odds and match.draw_odds:
            draw_drop = (match.opening_draw_odds - match.draw_odds) / match.opening_draw_odds
            if draw_drop >= 0.03:
                adjusted["draw"] *= 1.0 + min(0.05, draw_drop)
                notes.append(f"draw_odds_drop={draw_drop:.2f}")
        if match.opening_away_odds and match.away_odds:
            away_drop = (match.opening_away_odds - match.away_odds) / match.opening_away_odds
            if away_drop >= 0.03:
                adjusted["away"] *= 1.0 + min(0.05, away_drop)
                notes.append(f"away_odds_drop={away_drop:.2f}")
            elif away_drop <= -0.03:
                adjusted["away"] *= 1.0 + max(-0.05, away_drop)
                adjusted["draw"] *= 1.02
                adjusted["home"] *= 1.02
                notes.append(f"away_odds_drift={away_drop:.2f}")

        if match.opening_handicap is not None and match.current_handicap is not None:
            handicap_move = match.opening_handicap - match.current_handicap
            if handicap_move >= 0.25:
                adjusted["home"] *= 1.04
                adjusted["draw"] *= 0.98
                notes.append(f"handicap_home_support={handicap_move:.2f}")
            elif handicap_move <= -0.25:
                adjusted["away"] *= 1.04
                adjusted["draw"] *= 0.98
                notes.append(f"handicap_away_support={handicap_move:.2f}")

        if match.opening_total_goals is not None and match.current_total_goals is not None:
            total_move = match.current_total_goals - match.opening_total_goals
            if total_move >= 0.25:
                adjusted["draw"] *= 0.97
                notes.append(f"total_goals_up={total_move:.2f}")
            elif total_move <= -0.25:
                adjusted["draw"] *= 1.03
                notes.append(f"total_goals_down={total_move:.2f}")

        adjusted = self.normalize_outcomes(adjusted)

        major = {"WorldCup", "Euro", "CopaAmerica", "AsianCup", "AfricanCup"}
        if match.tournament in major and match.round_number == 1:
            adjusted["draw"] *= 1.05
            favorite = max(("home", "away"), key=lambda key: adjusted[key])
            adjusted[favorite] *= 0.98
            notes.append("major_first_round_conservative")
            adjusted = self.normalize_outcomes(adjusted)

        if market and match.tournament in major and match.round_number == 1:
            favorite = max(adjusted, key=adjusted.get)
            if (
                favorite == "home"
                and match.away_odds
                and match.away_odds > 3.5
                and (match.away_clean_sheet_rate or 0.0) >= 0.60
                and adjusted["away"] > 0.18
            ):
                excess = adjusted["away"] - 0.18
                adjusted["away"] = 0.18
                adjusted["draw"] += excess
                notes.append("away_underdog_cap")
            if (
                favorite == "away"
                and match.home_odds
                and match.home_odds > 3.5
                and (match.home_clean_sheet_rate or 0.0) >= 0.60
                and adjusted["home"] > 0.18
            ):
                excess = adjusted["home"] - 0.18
                adjusted["home"] = 0.18
                adjusted["draw"] += excess
                notes.append("home_underdog_cap")

        return self.normalize_outcomes(adjusted), notes

    def apply_tarot_adjustment(
        self,
        outcomes: Dict[str, float],
        match: MatchInput,
    ) -> Tuple[Dict[str, float], List[str]]:
        adjusted = dict(outcomes)
        notes: List[str] = []

        if match.tarot_enabled:
            tarot_map = {
                "home": "home",
                "home_win": "home",
                "1": "home",
                "draw": "draw",
                "x": "draw",
                "away": "away",
                "away_win": "away",
                "2": "away",
            }
            pick = tarot_map.get(match.tarot_pick.strip().lower())
            if pick:
                strength = clamp(match.tarot_strength or 0.5, 0.0, 1.0)
                adjusted[pick] *= 1.0 + 0.08 * strength
                notes.append(f"tarot_{pick}_{strength:.2f}")

        return self.normalize_outcomes(adjusted), notes

    @staticmethod
    def confidence(outcomes: Dict[str, float]) -> Dict[str, object]:
        ordered = sorted(outcomes.items(), key=lambda item: item[1], reverse=True)
        pick, top = ordered[0]
        margin = top - ordered[1][1]
        if top >= 0.62 and margin >= 0.18:
            level = "high"
        elif top >= 0.52 and margin >= 0.10:
            level = "medium"
        else:
            level = "low"
        return {"pick": pick, "probability": top, "margin": margin, "level": level}

    def predict(self, match: MatchInput) -> Dict[str, object]:
        home_xg, away_xg = self.base_xg(match)
        market = None

        if any(v is not None for v in (match.home_odds, match.draw_odds, match.away_odds)):
            if not all(v is not None for v in (match.home_odds, match.draw_odds, match.away_odds)):
                raise ValueError("home_odds, draw_odds and away_odds must be filled together")
            market = normalize_odds(match.home_odds, match.draw_odds, match.away_odds)
            home_xg, away_xg = self.fit_to_market(home_xg, away_xg, market)

        matrix = self.matrix(home_xg, away_xg)
        raw_outcomes = self.outcomes(matrix)
        objective_outcomes, objective_notes = self.apply_objective_adjustments(raw_outcomes, match, market)
        final_outcomes, tarot_notes = self.apply_tarot_adjustment(objective_outcomes, match)

        scores = sorted(
            (
                {"score": f"{h}-{a}", "probability": matrix[h][a]}
                for h in range(MAX_GOALS + 1)
                for a in range(MAX_GOALS + 1)
            ),
            key=lambda item: item["probability"],
            reverse=True,
        )

        return {
            "match": f"{match.home_team} vs {match.away_team}",
            "home_xg": home_xg,
            "away_xg": away_xg,
            "odds_probabilities": market,
            "outcomes": final_outcomes,
            "objective_outcomes": objective_outcomes,
            "raw_outcomes": raw_outcomes,
            "top_scores": scores[:8],
            "objective_confidence": self.confidence(objective_outcomes),
            "confidence": self.confidence(final_outcomes),
            "objective_adjustments": objective_notes,
            "tarot_adjustments": tarot_notes,
            "adjustments": objective_notes + tarot_notes,
        }


if __name__ == "__main__":
    model = WorldCupV6Integrated()
    match = MatchInput(
        home_team="France",
        away_team="Senegal",
        home_xg_for_avg=1.85,
        home_xg_against_avg=0.95,
        away_xg_for_avg=1.25,
        away_xg_against_avg=1.10,
        opening_home_odds=1.78,
        opening_draw_odds=3.55,
        opening_away_odds=4.80,
        home_odds=1.70,
        draw_odds=3.60,
        away_odds=5.00,
        opening_handicap=-0.50,
        current_handicap=-0.75,
        opening_total_goals=2.25,
        current_total_goals=2.50,
        tournament="WorldCup",
        round_number=1,
        neutral=True,
        away_defender_missing=True,
        away_forward_missing=False,
        home_must_win=True,
        away_accept_draw=True,
        high_temperature=False,
        high_humidity=False,
        strong_wind=False,
        rain=False,
        home_rest_days=5,
        away_rest_days=4,
        home_travel_km=1200,
        away_travel_km=3600,
        tarot_enabled=True,
        tarot_pick="home_win",
        tarot_strength=1.0,
    )
    result = model.predict(match)
    print(result["match"])
    print("Odds de-vig probabilities:", result["odds_probabilities"])
    print("Model xG:", round(result["home_xg"], 2), "-", round(result["away_xg"], 2))
    print("Objective result:")
    print("  Home:", round(result["objective_outcomes"]["home"] * 100, 1), "%")
    print("  Draw:", round(result["objective_outcomes"]["draw"] * 100, 1), "%")
    print("  Away:", round(result["objective_outcomes"]["away"] * 100, 1), "%")
    print("  Pick:", result["objective_confidence"])
    print("Final result with tarot:")
    print("  Home:", round(result["outcomes"]["home"] * 100, 1), "%")
    print("  Draw:", round(result["outcomes"]["draw"] * 100, 1), "%")
    print("  Away:", round(result["outcomes"]["away"] * 100, 1), "%")
    print("  Pick:", result["confidence"])
    print("Scores:", result["top_scores"][:3])
    print("Objective adjustments:", result["objective_adjustments"])
    print("Tarot adjustments:", result["tarot_adjustments"])
