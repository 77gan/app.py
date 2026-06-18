import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from worldcup_mid_v3_auto_trainer import DataFetcher, MatchInput, WorldCupV6Integrated


PICK_ZH = {
    "home": "主胜",
    "draw": "平局",
    "away": "客胜",
}


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def read_json(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def flatten_config(config: Dict[str, object]) -> Dict[str, object]:
    data: Dict[str, object] = {}
    for section in (
        "match",
        "odds",
        "markets",
        "team_stats",
        "injuries",
        "motivation",
        "weather_fitness",
        "tarot",
    ):
        value = config.get(section, {})
        if isinstance(value, dict):
            data.update(value)

    if "home_striker_missing" in data:
        data["home_forward_missing"] = data.pop("home_striker_missing")
    if "away_striker_missing" in data:
        data["away_forward_missing"] = data.pop("away_striker_missing")
    if "home_draw_acceptable" in data:
        data["home_accept_draw"] = data.pop("home_draw_acceptable")
    if "away_draw_acceptable" in data:
        data["away_accept_draw"] = data.pop("away_draw_acceptable")

    allowed = set(MatchInput.__dataclass_fields__)
    return {key: value for key, value in data.items() if key in allowed}


def build_match(config: Dict[str, object]) -> Tuple[MatchInput, Dict[str, object]]:
    fields = flatten_config(config)
    auto_fetch = config.get("auto_fetch", {})
    metadata = {"warnings": [], "odds": None, "weather": None}

    if not isinstance(auto_fetch, dict):
        auto_fetch = {}

    home_team = str(fields.get("home_team", "")).strip()
    away_team = str(fields.get("away_team", "")).strip()
    if not home_team or not away_team:
        raise ValueError("match.home_team and match.away_team are required")

    if auto_fetch.get("odds") or auto_fetch.get("weather"):
        fetch_fields = dict(fields)
        fetch_fields.pop("home_team", None)
        fetch_fields.pop("away_team", None)
        match, metadata = DataFetcher.build_match_best_effort(
            home_team,
            away_team,
            api_key=os.getenv("THE_ODDS_API_KEY"),
            latitude=auto_fetch.get("latitude"),
            longitude=auto_fetch.get("longitude"),
            match_date=auto_fetch.get("match_date"),
            kickoff_hour=int(auto_fetch.get("kickoff_hour") or 15),
            **fetch_fields,
        )
        return match, metadata

    return MatchInput(**fields), metadata


def confidence_zh(level: str) -> str:
    return {
        "high": "高",
        "medium": "中等偏高",
        "low": "偏低",
    }.get(level, level)


def pick_name(result: Dict[str, object], home: str, away: str, objective: bool = False) -> str:
    key = "objective_confidence" if objective else "confidence"
    pick = result[key]["pick"]
    if pick == "home":
        return f"{home} 胜"
    if pick == "away":
        return f"{away} 胜"
    return "平局"


def factors_from_adjustments(adjustments: Iterable[str], home: str, away: str) -> Tuple[List[str], List[str]]:
    support: List[str] = []
    risks: List[str] = []

    for item in adjustments:
        if item.startswith("market_blend"):
            support.append("已参考赔率去水概率")
        elif item.startswith("home_odds_drop"):
            support.append("主胜赔率下降，市场对主队支持增强")
        elif item.startswith("away_odds_drop"):
            support.append("客胜赔率下降，市场对客队支持增强")
        elif item.startswith("home_odds_drift"):
            risks.append("主胜赔率走高，主队热度存在回落")
        elif item.startswith("away_odds_drift"):
            support.append("客胜赔率走高，对主队方向相对有利")
        elif item.startswith("handicap_home_support"):
            support.append("让球盘口加深，支持主队方向")
        elif item.startswith("handicap_away_support"):
            support.append("让球盘口向客队方向移动")
        elif item.startswith("total_goals_up"):
            support.append("大小球盘口上调，进攻预期增强")
        elif item.startswith("total_goals_down"):
            risks.append("大小球盘口下调，比赛节奏可能偏保守")
        elif item == "away_defender_missing":
            support.append(f"{away} 后卫线有伤停")
        elif item == "home_defender_missing":
            risks.append(f"{home} 后卫线有伤停")
        elif item == "away_goalkeeper_missing":
            support.append(f"{away} 门将伤停，主队进球预期提高")
        elif item == "home_goalkeeper_missing":
            risks.append(f"{home} 门将伤停，防守风险提高")
        elif item == "away_forward_missing":
            support.append(f"{away} 前锋伤停，客队进攻预期下降")
        elif item == "home_forward_missing":
            risks.append(f"{home} 前锋伤停，主队进攻效率可能下降")
        elif item == "home_must_win":
            support.append(f"{home} 必须赢，战意更强")
        elif item == "away_must_win":
            risks.append(f"{away} 必须赢，比赛对抗风险提高")
        elif item == "away_accept_draw":
            support.append(f"{away} 可接受平局，客队主动冒险意愿可能较低")
        elif item == "home_accept_draw":
            risks.append(f"{home} 可接受平局，主队未必全力压上")
        elif item == "major_first_round_conservative":
            risks.append("世界杯首轮存在保守倾向")
        elif item in {"heat_humidity", "strong_wind", "rain"}:
            risks.append("天气因素可能降低比赛流畅度")
        elif item.startswith("home_rest_edge"):
            support.append(f"{home} 休息时间更充分")
        elif item.startswith("away_rest_edge"):
            risks.append(f"{away} 休息时间更充分")
        elif item.startswith("away_travel_disadvantage"):
            support.append(f"{away} 旅途消耗更大")
        elif item.startswith("home_travel_disadvantage"):
            risks.append(f"{home} 旅途消耗更大")

    return support, risks


def add_default_risks(risks: List[str], result: Dict[str, object], home: str) -> None:
    objective = result["objective_outcomes"]
    draw_prob = objective["draw"]
    if draw_prob >= 0.20:
        risks.append(f"平局概率仍有 {pct(draw_prob)}")
    if objective["home"] >= max(objective["draw"], objective["away"]):
        risks.append(f"如果 {home} 上半场迟迟不进球，平局风险会提高")


def tarot_text(config: Dict[str, object], result: Dict[str, object]) -> List[str]:
    tarot = config.get("tarot", {})
    if not isinstance(tarot, dict) or not tarot.get("tarot_enabled"):
        return ["塔罗未启用"]

    pick = str(tarot.get("tarot_pick", "")).strip()
    strength = tarot.get("tarot_strength", "")
    objective = result["objective_outcomes"]
    final = result["outcomes"]
    delta_home = (final["home"] - objective["home"]) * 100
    delta_draw = (final["draw"] - objective["draw"]) * 100
    delta_away = (final["away"] - objective["away"]) * 100
    return [
        f"塔罗方向：{pick}",
        f"塔罗强度：{strength}",
        f"影响：主胜 {delta_home:+.1f} 个百分点，平局 {delta_draw:+.1f} 个百分点，客胜 {delta_away:+.1f} 个百分点",
    ]


def render_report(config: Dict[str, object], result: Dict[str, object], metadata: Dict[str, object]) -> str:
    home = str(config["match"]["home_team"])
    away = str(config["match"]["away_team"])
    objective = result["objective_outcomes"]
    final = result["outcomes"]
    scores = result["top_scores"][:5]
    support, risks = factors_from_adjustments(result["objective_adjustments"], home, away)
    add_default_risks(risks, result, home)

    if result.get("odds_probabilities"):
        odds = result["odds_probabilities"]
        support.insert(0, f"赔率去水后：{home} {pct(odds['home'])}，平局 {pct(odds['draw'])}，{away} {pct(odds['away'])}")

    lines: List[str] = []
    lines.append(f"比赛：{home} vs {away}")
    lines.append("")
    lines.append("一、最终判断")
    lines.append(f"客观模型倾向：{pick_name(result, home, away, objective=True)}")
    lines.append(f"塔罗修正后倾向：{pick_name(result, home, away)}")
    lines.append(f"信心等级：{confidence_zh(result['confidence']['level'])}")
    lines.append("")
    lines.append("二、胜平负概率")
    lines.append("【客观模型】")
    lines.append(f"{home} 胜：{pct(objective['home'])}")
    lines.append(f"平局：{pct(objective['draw'])}")
    lines.append(f"{away} 胜：{pct(objective['away'])}")
    lines.append("")
    lines.append("【塔罗修正后】")
    lines.append(f"{home} 胜：{pct(final['home'])}")
    lines.append(f"平局：{pct(final['draw'])}")
    lines.append(f"{away} 胜：{pct(final['away'])}")
    lines.append("")
    lines.append("三、最可能比分")
    for item in scores:
        lines.append(f"{item['score']}：{pct(item['probability'])}")
    lines.append("")
    lines.append(f"四、支持 {pick_name(result, home, away).replace(' 胜', '')} 的因素")
    if support:
        for index, item in enumerate(dict.fromkeys(support), start=1):
            lines.append(f"{index}. {item}")
    else:
        lines.append("1. 暂无明显额外支持因素，主要依据基础概率模型")
    lines.append("")
    lines.append("五、风险提醒")
    if risks:
        for index, item in enumerate(dict.fromkeys(risks), start=1):
            lines.append(f"{index}. {item}")
    else:
        lines.append("1. 暂无额外风险信号，但足球赛果本身存在随机性")
    lines.append("")
    lines.append("六、塔罗修正")
    for item in tarot_text(config, result):
        lines.append(item)

    warnings = metadata.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("数据提示")
        for item in warnings:
            lines.append(f"- {item}")

    lines.append("")
    lines.append("说明：客观模型先计算，塔罗只在最后做小幅修正。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a readable World Cup match report.")
    parser.add_argument("--input", default="match_input_template.json", help="Path to match input JSON.")
    parser.add_argument("--output", default="result.txt", help="Path to output text report.")
    args = parser.parse_args()

    config = read_json(args.input)
    match, metadata = build_match(config)
    result = WorldCupV6Integrated().predict(match)
    report = render_report(config, result, metadata)
    # Use UTF-8 with BOM so Windows Notepad/WPS can reliably detect Chinese text.
    Path(args.output).write_text(report, encoding="utf-8-sig")
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
