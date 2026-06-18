"""
Core model entrypoint for the World Cup match predictor.

This file keeps the stable public name requested by the workflow.  The
implementation lives in worldcup_v6_integrated.py, which contains:
- MatchInput
- WorldCupV6Integrated
- DataFetcher
- AutoTrainer
"""

from worldcup_v6_integrated import AutoTrainer, DataFetcher, MatchInput, WorldCupV6Integrated


class WorldCupV3AutoTrainer(WorldCupV6Integrated):
    """Stable app-facing model API.

    The Streamlit app imports this class and calls predict(match).  Internally it
    currently uses the integrated v6 calculation engine, but this public name
    stays fixed for the mid-v3 workflow.
    """

    pass


__all__ = [
    "AutoTrainer",
    "DataFetcher",
    "MatchInput",
    "WorldCupV3AutoTrainer",
    "WorldCupV6Integrated",
]


if __name__ == "__main__":
    model = WorldCupV3AutoTrainer()
    match = MatchInput(
        home_team="France",
        away_team="Senegal",
        home_xg_for_avg=1.85,
        home_xg_against_avg=0.95,
        away_xg_for_avg=1.25,
        away_xg_against_avg=1.10,
        home_odds=1.70,
        draw_odds=3.60,
        away_odds=5.00,
        tournament="WorldCup",
        round_number=1,
        neutral=True,
        tarot_enabled=True,
        tarot_pick="home_win",
        tarot_strength=1.0,
    )
    result = model.predict(match)
    print(result)
