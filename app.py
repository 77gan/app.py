import json
from pathlib import Path

import pandas as pd
try:
    import streamlit as st
except ModuleNotFoundError:
    st = None

from history_db import DB_PATH, export_predictions_csv, list_predictions, save_prediction, update_actual_score
from run_match_report import (
    add_default_risks,
    build_match,
    factors_from_adjustments,
    read_json,
    render_report,
    tarot_text,
)
from worldcup_mid_v3_auto_trainer import DataFetcher, WorldCupV3AutoTrainer
from training_tools import CONFIG_PATH, save_training_config, train_from_csv_path, train_from_sqlite


APP_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = APP_DIR / "match_input_template.json"
DEFAULT_OUTPUT = APP_DIR / "result.txt"


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .section-card {
            background: #ffffff;
            border: 1px solid #e6eaf0;
            border-radius: 16px;
            padding: 18px 20px;
            margin: 12px 0 18px 0;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .result-card {
            border-radius: 16px;
            padding: 18px 20px;
            color: #0f172a;
            min-height: 120px;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        }
        .home-card {
            background: linear-gradient(135deg, #e8f7ef, #c8efd8);
            border: 1px solid #8fd3a9;
        }
        .draw-card {
            background: linear-gradient(135deg, #fff7df, #ffe8a3);
            border: 1px solid #f4c95d;
        }
        .away-card {
            background: linear-gradient(135deg, #eaf1ff, #cbdcff);
            border: 1px solid #9ab8ff;
        }
        .card-label {
            font-size: 0.92rem;
            color: #475569;
            margin-bottom: 8px;
        }
        .card-value {
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 4px;
        }
        .card-sub {
            font-size: 0.92rem;
            color: #334155;
        }
        .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            background: #f1f5f9;
            margin: 3px 4px 3px 0;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f"### {text}")


def load_config() -> dict:
    if DEFAULT_INPUT.exists():
        return read_json(str(DEFAULT_INPUT))
    return {
        "match": {},
        "odds": {},
        "markets": {},
        "team_stats": {},
        "injuries": {},
        "motivation": {},
        "weather_fitness": {},
        "tarot": {},
        "auto_fetch": {"odds": False, "weather": False},
    }


def save_config(config: dict) -> None:
    DEFAULT_INPUT.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8-sig",
    )


def run_prediction(config: dict) -> tuple[dict, str, dict]:
    match, metadata = config_to_match_input(config)
    result = WorldCupV3AutoTrainer().predict(match)
    report = render_report(config, result, metadata)
    DEFAULT_OUTPUT.write_text(report, encoding="utf-8-sig")
    metadata["prediction_id"] = save_prediction(config, result)
    return result, report, metadata


def config_to_match_input(config: dict):
    """Convert the Streamlit form config into the model's MatchInput object."""
    return build_match(config)


def number_or_default(section: dict, key: str, default: float) -> float:
    value = section.get(key)
    return float(default if value is None else value)


def int_or_default(section: dict, key: str, default: int) -> int:
    value = section.get(key)
    return int(default if value is None else value)


def show_home() -> None:
    st.title("世界杯赛果预测系统")
    st.write("左侧是页面导航。日常使用：先填写比赛输入，再生成报告。")
    st.subheader("当前流程")
    st.markdown(
        """
        1. 在 **比赛输入** 填主队、客队、赔率、盘口、伤停、战意和塔罗。
        2. 点击 **保存比赛输入**。
        3. 到 **生成报告** 点击按钮。
        4. 打开或查看 `result.txt`。
        """
    )


def show_input() -> None:
    st.title("比赛输入表单")
    st.caption("按模块填写即可。保存后会写入 match_input_template.json。")
    config = load_config()

    st.subheader("自动拉赔率")
    fetch_match = config.setdefault("match", {})
    fetch_col1, fetch_col2, fetch_col3 = st.columns([2, 2, 1])
    fetch_home = fetch_col1.text_input("自动拉赔率 - 主队", fetch_match.get("home_team", "France"))
    fetch_away = fetch_col2.text_input("自动拉赔率 - 客队", fetch_match.get("away_team", "Senegal"))
    if fetch_col3.button("拉取赔率", type="primary"):
        odds_result = DataFetcher.fetch_odds_from_the_odds_api(fetch_home, fetch_away)
        if odds_result.get("ok"):
            config.setdefault("match", {})["home_team"] = fetch_home
            config.setdefault("match", {})["away_team"] = fetch_away
            config.setdefault("odds", {})["home_odds"] = odds_result["home_odds"]
            config.setdefault("odds", {})["draw_odds"] = odds_result["draw_odds"]
            config.setdefault("odds", {})["away_odds"] = odds_result["away_odds"]
            save_config(config)
            st.success(
                f"赔率已写入：主胜 {odds_result['home_odds']:.2f}，"
                f"平局 {odds_result['draw_odds']:.2f}，"
                f"客胜 {odds_result['away_odds']:.2f}"
            )
            st.info("如果页面表单没有立刻刷新，请点击浏览器刷新或重新进入本页。")
        else:
            st.error(f"拉取失败：{odds_result.get('reason', 'unknown error')}")
            st.caption("请确认已设置环境变量 THE_ODDS_API_KEY，并且 The Odds API 里有这场比赛。")

    st.subheader("自动拉天气")
    auto_fetch = config.setdefault("auto_fetch", {})
    weather_col1, weather_col2, weather_col3, weather_col4 = st.columns(4)
    latitude = weather_col1.number_input(
        "球场纬度",
        value=float(auto_fetch.get("latitude") or 34.05),
        format="%.6f",
    )
    longitude = weather_col2.number_input(
        "球场经度",
        value=float(auto_fetch.get("longitude") or -118.24),
        format="%.6f",
    )
    match_date = weather_col3.text_input(
        "比赛日期",
        str(auto_fetch.get("match_date") or "2026-06-19"),
        help="格式：YYYY-MM-DD",
    )
    kickoff_hour = weather_col4.number_input(
        "开赛小时",
        min_value=0,
        max_value=23,
        value=int(auto_fetch.get("kickoff_hour") or 15),
    )
    if st.button("拉取天气", type="secondary"):
        weather_result = DataFetcher.fetch_weather_open_meteo(
            latitude=latitude,
            longitude=longitude,
            match_date=match_date,
            kickoff_hour=int(kickoff_hour),
        )
        if weather_result.get("ok"):
            auto_fetch["latitude"] = latitude
            auto_fetch["longitude"] = longitude
            auto_fetch["match_date"] = match_date
            auto_fetch["kickoff_hour"] = int(kickoff_hour)

            weather = config.setdefault("weather_fitness", {})
            weather["temperature_c"] = weather_result.get("temperature_c")
            weather["humidity"] = weather_result.get("humidity_pct")
            weather["wind_speed"] = weather_result.get("wind_kmh")
            weather["rain_mm"] = weather_result.get("precipitation_mm")
            weather["high_temperature"] = bool(weather_result.get("high_temperature"))
            weather["high_humidity"] = bool(weather_result.get("high_humidity"))
            weather["strong_wind"] = bool(weather_result.get("strong_wind"))
            weather["rain"] = bool(weather_result.get("rain"))

            save_config(config)
            st.success(
                "天气已写入："
                f"温度 {weather['temperature_c']}℃，"
                f"湿度 {weather['humidity']}%，"
                f"风速 {weather['wind_speed']} km/h，"
                f"降雨 {weather['rain_mm']} mm"
            )
            st.info("如果表单没有立刻刷新，请刷新页面或重新进入本页。")
        else:
            st.error(f"拉取失败：{weather_result.get('reason', 'unknown error')}")

    with st.form("match_form"):
        st.subheader("1. 比赛基础信息")
        match = config.setdefault("match", {})
        col1, col2 = st.columns(2)
        match["home_team"] = col1.text_input("主队", match.get("home_team", "France"))
        match["away_team"] = col2.text_input("客队", match.get("away_team", "Senegal"))
        match["tournament"] = col1.text_input("赛事", match.get("tournament", "WorldCup"))
        match["round_number"] = col2.number_input(
            "轮次",
            min_value=0,
            value=int_or_default(match, "round_number", 1),
        )
        match["neutral"] = st.checkbox("中立场", bool(match.get("neutral", True)))

        st.subheader("2. 赔率")
        odds = config.setdefault("odds", {})
        col1, col2, col3 = st.columns(3)
        odds["home_odds"] = col1.number_input(
            "主胜赔率", value=number_or_default(odds, "home_odds", 1.70), step=0.01
        )
        odds["draw_odds"] = col2.number_input(
            "平局赔率", value=number_or_default(odds, "draw_odds", 3.60), step=0.01
        )
        odds["away_odds"] = col3.number_input(
            "客胜赔率", value=number_or_default(odds, "away_odds", 5.00), step=0.01
        )
        odds["opening_home_odds"] = col1.number_input(
            "初始主胜赔率",
            value=number_or_default(odds, "opening_home_odds", 1.78),
            step=0.01,
        )
        odds["opening_draw_odds"] = col2.number_input(
            "初始平局赔率",
            value=number_or_default(odds, "opening_draw_odds", 3.50),
            step=0.01,
        )
        odds["opening_away_odds"] = col3.number_input(
            "初始客胜赔率",
            value=number_or_default(odds, "opening_away_odds", 4.80),
            step=0.01,
        )

        st.subheader("3. 盘口")
        markets = config.setdefault("markets", {})
        col1, col2 = st.columns(2)
        markets["opening_handicap"] = col1.number_input(
            "初始让球", value=number_or_default(markets, "opening_handicap", -0.50), step=0.25
        )
        markets["current_handicap"] = col2.number_input(
            "即时让球", value=number_or_default(markets, "current_handicap", -0.75), step=0.25
        )
        markets["opening_total_goals"] = col1.number_input(
            "初始大小球",
            value=number_or_default(markets, "opening_total_goals", 2.25),
            step=0.25,
        )
        markets["current_total_goals"] = col2.number_input(
            "即时大小球",
            value=number_or_default(markets, "current_total_goals", 2.50),
            step=0.25,
        )

        st.subheader("4. xG / 近期进失球")
        stats = config.setdefault("team_stats", {})
        col1, col2 = st.columns(2)
        stats["home_xg_for_avg"] = col1.number_input(
            "主队 xG 进攻", value=number_or_default(stats, "home_xg_for_avg", 1.85), step=0.05
        )
        stats["home_xg_against_avg"] = col1.number_input(
            "主队 xG 防守", value=number_or_default(stats, "home_xg_against_avg", 0.95), step=0.05
        )
        stats["away_xg_for_avg"] = col2.number_input(
            "客队 xG 进攻", value=number_or_default(stats, "away_xg_for_avg", 1.25), step=0.05
        )
        stats["away_xg_against_avg"] = col2.number_input(
            "客队 xG 防守", value=number_or_default(stats, "away_xg_against_avg", 1.10), step=0.05
        )

        st.subheader("5. 伤停")
        injuries = config.setdefault("injuries", {})
        col1, col2 = st.columns(2)
        injuries["home_goalkeeper_missing"] = col1.checkbox("主队门将缺阵", bool(injuries.get("home_goalkeeper_missing", False)))
        injuries["home_defender_missing"] = col1.checkbox("主队后卫缺阵", bool(injuries.get("home_defender_missing", False)))
        injuries["home_midfielder_missing"] = col1.checkbox("主队中场缺阵", bool(injuries.get("home_midfielder_missing", False)))
        injuries["home_striker_missing"] = col1.checkbox("主队前锋缺阵", bool(injuries.get("home_striker_missing", False)))
        injuries["away_goalkeeper_missing"] = col2.checkbox("客队门将缺阵", bool(injuries.get("away_goalkeeper_missing", False)))
        injuries["away_defender_missing"] = col2.checkbox("客队后卫缺阵", bool(injuries.get("away_defender_missing", False)))
        injuries["away_midfielder_missing"] = col2.checkbox("客队中场缺阵", bool(injuries.get("away_midfielder_missing", False)))
        injuries["away_striker_missing"] = col2.checkbox("客队前锋缺阵", bool(injuries.get("away_striker_missing", False)))

        st.subheader("6. 战意")
        motivation = config.setdefault("motivation", {})
        col1, col2 = st.columns(2)
        motivation["home_must_win"] = col1.checkbox("主队必须赢", bool(motivation.get("home_must_win", False)))
        motivation["away_must_win"] = col2.checkbox("客队必须赢", bool(motivation.get("away_must_win", False)))
        motivation["home_draw_acceptable"] = col1.checkbox("主队可接受平局", bool(motivation.get("home_draw_acceptable", False)))
        motivation["away_draw_acceptable"] = col2.checkbox("客队可接受平局", bool(motivation.get("away_draw_acceptable", False)))
        motivation["home_rotation_risk"] = col1.checkbox("主队轮换风险", bool(motivation.get("home_rotation_risk", False)))
        motivation["away_rotation_risk"] = col2.checkbox("客队轮换风险", bool(motivation.get("away_rotation_risk", False)))

        st.subheader("7. 天气体能")
        weather = config.setdefault("weather_fitness", {})
        col1, col2 = st.columns(2)
        weather["temperature_c"] = col1.number_input(
            "温度 ℃",
            value=number_or_default(weather, "temperature_c", 25.0),
            step=0.5,
        )
        weather["humidity"] = col2.number_input(
            "湿度 %",
            min_value=0.0,
            max_value=100.0,
            value=number_or_default(weather, "humidity", 60.0),
            step=1.0,
        )
        weather["wind_speed"] = col1.number_input(
            "风速 km/h",
            min_value=0.0,
            value=number_or_default(weather, "wind_speed", 10.0),
            step=1.0,
        )
        weather["rain_mm"] = col2.number_input(
            "降雨 mm",
            min_value=0.0,
            value=number_or_default(weather, "rain_mm", 0.0),
            step=0.1,
        )
        weather["high_temperature"] = col1.checkbox("高温", bool(weather.get("high_temperature", False)))
        weather["high_humidity"] = col1.checkbox("高湿", bool(weather.get("high_humidity", False)))
        weather["strong_wind"] = col2.checkbox("大风", bool(weather.get("strong_wind", False)))
        weather["rain"] = col2.checkbox("下雨", bool(weather.get("rain", False)))
        weather["home_rest_days"] = col1.number_input(
            "主队休息天数", min_value=0, value=int_or_default(weather, "home_rest_days", 5)
        )
        weather["away_rest_days"] = col2.number_input(
            "客队休息天数", min_value=0, value=int_or_default(weather, "away_rest_days", 4)
        )
        weather["home_travel_km"] = col1.number_input(
            "主队旅途公里", min_value=0, value=int_or_default(weather, "home_travel_km", 1200), step=100
        )
        weather["away_travel_km"] = col2.number_input(
            "客队旅途公里", min_value=0, value=int_or_default(weather, "away_travel_km", 3600), step=100
        )

        st.subheader("8. 塔罗")
        tarot = config.setdefault("tarot", {})
        tarot["tarot_enabled"] = st.checkbox("启用塔罗修正", bool(tarot.get("tarot_enabled", True)))
        options = ["home_win", "draw", "away_win"]
        current_pick = tarot.get("tarot_pick", "home_win")
        if current_pick not in options:
            current_pick = "home_win"
        tarot["tarot_pick"] = st.selectbox("塔罗方向", options, index=options.index(current_pick))
        tarot["tarot_strength"] = st.slider(
            "塔罗强度", 0.0, 1.0, float(tarot.get("tarot_strength") or 1.0), 0.1
        )

        submitted = st.form_submit_button("保存并开始预测")
        if submitted:
            save_config(config)
            try:
                match_input, _ = config_to_match_input(config)
                st.success("已保存，并已自动生成 MatchInput")
                st.caption(f"当前比赛：{match_input.home_team} vs {match_input.away_team}")
                result, report, metadata = run_prediction(config)
                render_result_cards(config, result)
                st.divider()
                render_explanation_report(config, result)
                st.divider()
                st.text_area("中文报告", report, height=360)
            except Exception as exc:
                st.error(f"已保存，但生成 MatchInput 失败：{exc}")


def show_report() -> None:
    st.title("生成报告")
    st.caption("点击按钮后，会生成 result.txt，并在网页中展示结果卡片、图表和中文解释。")
    st.info("本页会自动把网页输入字段转换成 MatchInput，然后调用 WorldCupV3AutoTrainer.predict()。不需要手动写 JSON。")
    config = load_config()
    if st.button("开始预测", type="primary"):
        try:
            result, report, metadata = run_prediction(config)
            st.success("已生成 result.txt")
            render_result_cards(config, result)
            st.divider()
            render_explanation_report(config, result)
            st.divider()
            st.text_area("报告预览", report, height=360)
            if metadata.get("warnings"):
                st.warning("\n".join(metadata["warnings"]))
        except Exception as exc:
            st.error(str(exc))

    if DEFAULT_OUTPUT.exists():
        st.subheader("当前 result.txt")
        st.text_area("内容", DEFAULT_OUTPUT.read_text(encoding="utf-8-sig"), height=520)


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def pick_label(pick: str, home: str, away: str) -> str:
    if pick == "home":
        return f"{home} 胜"
    if pick == "away":
        return f"{away} 胜"
    return "平局"


def confidence_label(level: str) -> str:
    return {
        "high": "高",
        "medium": "中等偏高",
        "low": "偏低",
    }.get(level, level)


def render_result_cards(config: dict, result: dict) -> None:
    home = config["match"]["home_team"]
    away = config["match"]["away_team"]
    objective = result["objective_outcomes"]
    final = result["outcomes"]
    objective_conf = result["objective_confidence"]
    final_conf = result["confidence"]

    st.subheader("结果卡片")

    col1, col2, col3 = st.columns(3)
    col1.markdown(
        f"""
        <div class="result-card home-card">
            <div class="card-label">{home} 胜</div>
            <div class="card-value">{percent(final["home"])}</div>
            <div class="card-sub">主胜概率</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col2.markdown(
        f"""
        <div class="result-card draw-card">
            <div class="card-label">平局</div>
            <div class="card-value">{percent(final["draw"])}</div>
            <div class="card-sub">平局概率</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col3.markdown(
        f"""
        <div class="result-card away-card">
            <div class="card-label">{away} 胜</div>
            <div class="card-value">{percent(final["away"])}</div>
            <div class="card-sub">客胜概率</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.info(f"客观模型结果：{pick_label(objective_conf['pick'], home, away)}")
    col2.success(f"塔罗修正后：{pick_label(final_conf['pick'], home, away)}")
    col3.warning(f"信心等级：{confidence_label(final_conf['level'])}")

    st.markdown("#### 胜平负概率柱状图")
    final_chart = pd.DataFrame(
        [
            {"结果": f"{home} 胜", "概率": final["home"]},
            {"结果": "平局", "概率": final["draw"]},
            {"结果": f"{away} 胜", "概率": final["away"]},
        ]
    )
    st.bar_chart(final_chart, x="结果", y="概率")
    st.divider()

    st.markdown("#### 比分概率 Top 8")
    score_chart = pd.DataFrame(
        [
            {"比分": item["score"], "概率": item["probability"]}
            for item in result["top_scores"][:8]
        ]
    )
    st.bar_chart(score_chart, x="比分", y="概率")
    st.divider()

    st.markdown("#### 客观 vs 塔罗对比图")
    compare = pd.DataFrame(
        [
            {"结果": f"{home} 胜", "客观模型": objective["home"], "塔罗修正后": final["home"]},
            {"结果": "平局", "客观模型": objective["draw"], "塔罗修正后": final["draw"]},
            {"结果": f"{away} 胜", "客观模型": objective["away"], "塔罗修正后": final["away"]},
        ]
    )
    st.bar_chart(compare, x="结果", y=["客观模型", "塔罗修正后"])

    st.markdown("#### 最可能比分")
    score_cols = st.columns(min(5, len(result["top_scores"])))
    for col, item in zip(score_cols, result["top_scores"][:5]):
        col.metric(item["score"], percent(item["probability"]))


def render_explanation_report(config: dict, result: dict) -> None:
    home = config["match"]["home_team"]
    away = config["match"]["away_team"]
    support, risks = factors_from_adjustments(result["objective_adjustments"], home, away)
    add_default_risks(risks, result, home)
    final_pick = pick_label(result["confidence"]["pick"], home, away)
    level = confidence_label(result["confidence"]["level"])

    st.subheader("中文解释报告")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 支持因素")
        if support:
            for index, item in enumerate(dict.fromkeys(support), start=1):
                st.write(f"{index}. {item}")
        else:
            st.write("1. 暂无明显额外支持因素，主要依据基础概率模型。")

    with col2:
        st.markdown("#### 风险因素")
        if risks:
            for index, item in enumerate(dict.fromkeys(risks), start=1):
                st.write(f"{index}. {item}")
        else:
            st.write("1. 暂无额外风险信号，但足球赛果本身存在随机性。")

    st.markdown("#### 塔罗影响")
    for item in tarot_text(config, result):
        st.write(item)

    st.markdown("#### 最终建议")
    if result["confidence"]["level"] == "high":
        advice = f"模型倾向较明确：{final_pick}。"
    elif result["confidence"]["level"] == "medium":
        advice = f"模型倾向：{final_pick}，信心等级为{level}，建议同时关注平局风险。"
    else:
        advice = f"模型倾向不够强：{final_pick}，更适合作为参考，不建议重仓判断。"
    st.info(advice)


def show_history() -> None:
    st.title("历史记录")
    st.subheader("赛后更新比分")
    existing_rows = list_predictions(limit=300)
    if existing_rows:
        options = {
            f"#{row['id']} {row['home_team']} vs {row['away_team']}（{row['created_at']}）": row["id"]
            for row in existing_rows
        }
        with st.form("actual_score_form"):
            selected = st.selectbox("选择预测记录", list(options.keys()))
            col1, col2 = st.columns(2)
            home_score = col1.number_input("主队真实进球", min_value=0, value=0)
            away_score = col2.number_input("客队真实进球", min_value=0, value=0)
            submitted = st.form_submit_button("更新真实比分并判断命中")
            if submitted:
                updated = update_actual_score(
                    options[selected],
                    int(home_score),
                    int(away_score),
                )
                st.success(
                    "已更新："
                    f"实际赛果={updated['actual_result']}，"
                    f"客观模型命中={updated['objective_hit']}，"
                    f"最终预测命中={updated['final_hit']}"
                )
    else:
        st.info("还没有可更新的预测记录。")

    st.divider()
    st.subheader("预测历史（SQLite 自动保存）")
    rows = list_predictions(limit=300)
    if rows:
        df = pd.DataFrame(rows)
        for col in [
            "objective_home",
            "objective_draw",
            "objective_away",
            "final_home",
            "final_draw",
            "final_away",
        ]:
            df[col] = (df[col] * 100).round(1)
        df = df.rename(
            columns={
                "id": "编号",
                "created_at": "预测时间",
                "home_team": "主队",
                "away_team": "客队",
                "tournament": "赛事",
                "objective_home": "客观主胜%",
                "objective_draw": "客观平局%",
                "objective_away": "客观客胜%",
                "final_home": "最终主胜%",
                "final_draw": "最终平局%",
                "final_away": "最终客胜%",
                "objective_pick": "客观倾向",
                "final_pick": "最终倾向",
                "confidence_level": "信心",
                "top_score": "最可能比分",
                "home_score": "主队真实进球",
                "away_score": "客队真实进球",
                "actual_result": "实际赛果",
                "objective_hit": "客观命中",
                "final_hit": "最终命中",
            }
        )
        st.dataframe(df, use_container_width=True)
    else:
        st.info("还没有预测历史。请先到“生成报告”点击一次按钮。")

    st.divider()
    st.subheader("赛后真实结果 CSV")
    path = APP_DIR / "history_results.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
    else:
        st.info("还没有 history_results.csv")


def show_settings() -> None:
    st.title("设置")
    st.write("启动命令：")
    st.code("streamlit run app.py")
    st.write("如果需要自动赔率，请设置环境变量 THE_ODDS_API_KEY。")


def show_training() -> None:
    st.title("模型训练")
    st.write("先训练参数权重，不训练准确比分。训练目标：提高胜平负方向准确率，降低 log loss / Brier score。")

    source = st.radio(
        "选择训练数据来源",
        ["SQLite 已更新真实比分的历史记录", "上传 CSV"],
    )

    uploaded_path = None
    if source == "上传 CSV":
        uploaded = st.file_uploader("上传训练 CSV", type=["csv"])
        if uploaded is not None:
            uploaded_path = APP_DIR / "_uploaded_training.csv"
            uploaded_path.write_bytes(uploaded.getbuffer())
            st.success("CSV 已上传")

    if st.button("开始训练", type="primary"):
        try:
            if source == "SQLite 已更新真实比分的历史记录":
                training_result = train_from_sqlite()
            else:
                if uploaded_path is None:
                    raise ValueError("请先上传 CSV")
                training_result = train_from_csv_path(str(uploaded_path))

            save_training_config(training_result)
            best = training_result["best"]
            st.success(f"训练完成，配置已保存到 {CONFIG_PATH.name}")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("样本数", training_result["sample_count"])
            col2.metric("准确率", percent(best["accuracy"]))
            col3.metric("Log Loss", f"{best['log_loss']:.4f}")
            col4.metric("Brier", f"{best['brier']:.4f}")

            st.subheader("最佳参数")
            st.json(best["params"])

            st.subheader("训练结果明细")
            rows = []
            for item in training_result["all_results"]:
                rows.append(
                    {
                        "market_weight": item["params"]["market_weight"],
                        "tarot_max_boost": item["params"]["tarot_max_boost"],
                        "round1_draw_boost": item["params"]["round1_draw_boost"],
                        "accuracy": item["accuracy"],
                        "log_loss": item["log_loss"],
                        "brier": item["brier"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        except Exception as exc:
            st.error(str(exc))


def show_backup_security() -> None:
    st.title("备份和安全")

    st.subheader("API Key 安全")
    st.success("API key 没有写死在代码里。")
    st.write("The Odds API key 只从环境变量或 Streamlit Secrets 读取：")
    st.code("THE_ODDS_API_KEY")
    st.caption("云端部署时，请在 Streamlit Cloud 的 Secrets 中配置，不要写进 app.py。")

    st.divider()
    st.subheader("历史数据导出")
    export_path = APP_DIR / "predictions_export.csv"
    if st.button("生成历史数据 CSV"):
        export_predictions_csv(str(export_path))
        st.success(f"已生成 {export_path.name}")

    if export_path.exists():
        st.download_button(
            "下载历史数据 CSV",
            data=export_path.read_bytes(),
            file_name="predictions_export.csv",
            mime="text/csv",
        )

    if DB_PATH.exists():
        st.download_button(
            "下载 SQLite 数据库",
            data=DB_PATH.read_bytes(),
            file_name="match_history.sqlite3",
            mime="application/octet-stream",
        )
    else:
        st.info("还没有 SQLite 数据库。生成一次报告后会自动创建。")

    st.divider()
    st.subheader("训练配置下载")
    if CONFIG_PATH.exists():
        st.download_button(
            "下载训练配置 worldcup_trained_config.json",
            data=CONFIG_PATH.read_bytes(),
            file_name="worldcup_trained_config.json",
            mime="application/json",
        )
    else:
        st.info("还没有训练配置。请先到“模型训练”页训练一次。")


def main() -> None:
    if st is None:
        raise RuntimeError("请先安装 Streamlit：pip install streamlit plotly pandas")
    st.set_page_config(page_title="世界杯预测系统", layout="wide")
    inject_css()
    page = st.sidebar.radio(
        "页面导航",
        ["首页", "比赛输入", "生成报告", "赛后记录", "模型训练", "备份和安全", "设置"],
    )

    if page == "首页":
        show_home()
    elif page == "比赛输入":
        show_input()
    elif page == "生成报告":
        show_report()
    elif page == "赛后记录":
        show_history()
    elif page == "模型训练":
        show_training()
    elif page == "备份和安全":
        show_backup_security()
    else:
        show_settings()


if __name__ == "__main__":
    main()
