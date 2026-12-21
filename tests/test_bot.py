"""
Offline tests for bot.py. No network, no API keys: every AI call is faked.

Run with:  uv run --with pytest pytest -q tests
"""

from __future__ import annotations

import asyncio
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402  (the template module bot.py builds on)
import bot as botmod  # noqa: E402
from bot import BotConfig, ForecastingBot  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryPrediction,
    BinaryQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    PredictedOptionList,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption  # noqa: E402

MODELS = ("openrouter/test/gpt", "openrouter/test/claude", "openrouter/test/gemini")
NOW = datetime.now(timezone.utc)


def make_config(**overrides) -> BotConfig:
    base = dict(
        forecaster_models=MODELS,
        helper_model="openrouter/test/helper",
        researcher="openrouter/test/search",
        publish=False,
        reports_folder=None,
        max_questions_per_run=0,
    )
    base.update(overrides)
    return BotConfig(**base)


def binary_question(qid: int = 1, **overrides) -> BinaryQuestion:
    fields = dict(
        question_text="Will OpenAI file a public S-1 before 2027?",
        id_of_question=qid,
        page_url=f"https://www.metaculus.com/questions/{qid}/",
        resolution_criteria="Resolves YES only for a public, non-confidential S-1 on EDGAR.",
        fine_print="Confidential draft filings do not count.",
        background_info="OpenAI submitted a confidential draft S-1 in June 2026.",
        close_time=NOW + timedelta(days=10),
        scheduled_resolution_time=NOW + timedelta(days=11),
        already_forecasted=False,
    )
    fields.update(overrides)
    return BinaryQuestion(**fields)


class FakeLlms:
    """Replaces GeneralLlm.invoke and the template's output parser."""

    def __init__(self, probabilities: dict[str, float], failing: set[str] | None = None):
        self.probabilities = probabilities
        self.failing = failing or set()
        self.forecast_calls: list[str] = []
        self.prompts: list[str] = []

    async def invoke(self, llm: GeneralLlm, prompt, *args, **kwargs) -> str:
        text = prompt if isinstance(prompt, str) else str(prompt)
        if llm.model == "openrouter/test/search":
            return "RESEARCH: no public S-1 found as of December 2026."
        if 'Probability: ZZ%' in text:
            self.forecast_calls.append(llm.model)
            self.prompts.append(text)
            if llm.model in self.failing:
                raise RuntimeError(f"{llm.model} is down")
            return f"Reasoning from {llm.model}.\nProbability: {self.probabilities[llm.model] * 100:g}%"
        return "Summary of the research."

    async def structure_output(self, text, output_type, *args, **kwargs):
        match = re.search(r"Probability:\s*([\d.]+)%", text)
        assert match, f"parser got no probability in: {text!r}"
        return BinaryPrediction(prediction_in_decimal=float(match.group(1)) / 100)


@pytest.fixture
def fake_llms(monkeypatch):
    def install(probabilities, failing=None):
        fake = FakeLlms(probabilities, failing)

        async def invoke(self, prompt, *args, **kwargs):
            return await fake.invoke(self, prompt, *args, **kwargs)

        monkeypatch.setattr(GeneralLlm, "invoke", invoke)
        monkeypatch.setattr(main, "structure_output", fake.structure_output)
        return fake

    return install


# ------------------------------------------------------------------------------ config


def test_config_defaults_when_env_is_empty(monkeypatch):
    # GitHub passes unset repo variables as empty strings: they must mean "default".
    for name in ["FORECASTER_MODELS", "PROB_FLOOR", "PROB_CEILING", "MAX_COST_PER_RUN",
                 "MAX_QUESTIONS_PER_RUN", "RUN_MINIBENCH", "PUBLISH", "REASONING_EFFORT",
                 "SEASON_TOURNAMENT_ID", "HELPER_MODEL", "RESEARCHER"]:
        monkeypatch.setenv(name, "")
    for name in ["ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "ASKNEWS_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    config = BotConfig.from_env()
    assert config.forecaster_models == botmod.DEFAULT_FORECASTER_MODELS
    assert (config.prob_floor, config.prob_ceiling) == (0.03, 0.97)
    assert config.researcher == botmod.DEFAULT_SEARCH_MODEL
    assert config.publish is True and config.run_minibench is True
    assert config.season_tournament_id is None
    assert config.reasoning_effort == "high"


def test_config_reads_overrides(monkeypatch):
    monkeypatch.setenv("FORECASTER_MODELS", " a/one , b/two ")
    monkeypatch.setenv("PROB_FLOOR", "0.02")
    monkeypatch.setenv("PUBLISH", "false")
    monkeypatch.setenv("SEASON_TOURNAMENT_ID", "33200")
    monkeypatch.setenv("REASONING_EFFORT", "none")
    monkeypatch.setenv("ASKNEWS_CLIENT_ID", "id")
    monkeypatch.setenv("ASKNEWS_SECRET", "secret")
    monkeypatch.setenv("RESEARCHER", "")
    config = BotConfig.from_env()
    assert config.forecaster_models == ("a/one", "b/two")
    assert (config.prob_floor, config.prob_ceiling) == (0.02, 0.98)
    assert config.publish is False
    assert config.season_tournament_id == 33200
    assert config.reasoning_effort is None
    assert config.researcher == botmod.ASKNEWS_RESEARCHER


@pytest.mark.parametrize("name,value", [("PROB_FLOOR", "0.7"), ("PUBLISH", "maybe"),
                                        ("MAX_COST_PER_RUN", "-1"), ("FORECASTER_MODELS", " , ")])
def test_config_rejects_bad_values(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    if name == "FORECASTER_MODELS":
        # An all-blank list falls back to the defaults rather than running with no models.
        monkeypatch.setenv(name, ",")
    with pytest.raises(ValueError):
        BotConfig.from_env()


# ------------------------------------------------------------------------------ ensemble


def test_each_lab_forecasts_once_and_median_is_submitted(fake_llms, tmp_path):
    fake = fake_llms({MODELS[0]: 0.10, MODELS[1]: 0.20, MODELS[2]: 0.60})
    bot = ForecastingBot(config=make_config(reports_folder=str(tmp_path)))
    [report] = asyncio.run(bot.forecast_questions([binary_question()]))
    assert sorted(fake.forecast_calls) == sorted(MODELS)
    assert report.prediction == pytest.approx(statistics.median([0.10, 0.20, 0.60]))
    for model in MODELS:
        assert f"Forecaster: {model}" in report.explanation
    assert list(tmp_path.glob("*.json")), "a report file should be saved"


def test_one_model_failing_still_forecasts_with_the_other_two(fake_llms):
    fake_llms({MODELS[0]: 0.10, MODELS[1]: 0.30, MODELS[2]: 0.60}, failing={MODELS[2]})
    bot = ForecastingBot(config=make_config())
    [report] = asyncio.run(bot.forecast_questions([binary_question()]))
    assert report.prediction == pytest.approx(0.20)  # median of 10% and 30%


def test_two_models_failing_posts_nothing(fake_llms):
    # Never a silent 50%: too few forecasts means the question is skipped and retried later.
    fake_llms({m: 0.5 for m in MODELS}, failing={MODELS[0], MODELS[1]})
    bot = ForecastingBot(config=make_config())
    [result] = asyncio.run(bot.forecast_questions([binary_question()], return_exceptions=True))
    assert isinstance(result, BaseException)


def test_extreme_forecasts_are_clamped(fake_llms):
    fake_llms({MODELS[0]: 0.001, MODELS[1]: 0.01, MODELS[2]: 0.02})
    bot = ForecastingBot(config=make_config())
    [low] = asyncio.run(bot.forecast_questions([binary_question(1)]))
    assert low.prediction == pytest.approx(0.03)

    fake_llms({m: 0.999 for m in MODELS})
    bot = ForecastingBot(config=make_config())
    [high] = asyncio.run(bot.forecast_questions([binary_question(2)]))
    assert high.prediction == pytest.approx(0.97)


def test_two_questions_each_get_all_three_labs(fake_llms):
    fake = fake_llms({MODELS[0]: 0.1, MODELS[1]: 0.2, MODELS[2]: 0.3})
    bot = ForecastingBot(config=make_config())
    reports = asyncio.run(bot.forecast_questions([binary_question(1), binary_question(2)]))
    assert len(reports) == 2
    assert sorted(fake.forecast_calls) == sorted(MODELS * 2)


# ------------------------------------------------------------------------------ prompts


def test_binary_prompt_puts_rules_and_base_rate_before_the_news(fake_llms):
    fake = fake_llms({m: 0.05 for m in MODELS})
    bot = ForecastingBot(config=make_config())
    asyncio.run(bot.forecast_questions([binary_question()]))
    prompt = fake.prompts[0]
    rules = prompt.index("HOW THIS QUESTION RESOLVES")
    research = prompt.index("RESEARCH (may be incomplete")
    assert rules < research
    assert "assume the outcome has NOT happened yet" in prompt
    assert "Confidential draft filings do not count." in prompt
    assert prompt.index("Base rate") < prompt.index("Evidence")


def test_research_prompt_asks_for_markets_and_base_rates():
    prompt = ForecastingBot._get_research_prompt(binary_question(), "openrouter/test/search")
    assert "prediction-market prices" in prompt
    assert "Base-rate data" in prompt
    assert ForecastingBot._get_research_prompt(binary_question(), "asknews/news-summaries") == (
        binary_question().question_text
    )


# ------------------------------------------------------------------------------ multiple choice


def test_multiple_choice_floor_keeps_every_option_above_one_percent():
    bot = ForecastingBot(config=make_config())
    raw = PredictedOptionList(predicted_options=[
        PredictedOption(option_name="A", probability=0.95),
        PredictedOption(option_name="B", probability=0.05),
        PredictedOption(option_name="C", probability=0.0),
    ])
    floored = bot._floor_multiple_choice(raw).predicted_options
    assert sum(o.probability for o in floored) == pytest.approx(1.0)
    assert min(o.probability for o in floored) >= 0.01 - 1e-9
    assert [o.option_name for o in floored] == ["A", "B", "C"]
    assert floored[0].probability > floored[1].probability > floored[2].probability


def test_multiple_choice_aggregate_is_floored():
    bot = ForecastingBot(config=make_config())
    question = MultipleChoiceQuestion(question_text="Who wins?", options=["A", "B", "C"],
                                      id_of_question=9)
    preds = [PredictedOptionList(predicted_options=[
        PredictedOption(option_name="A", probability=1.0),
        PredictedOption(option_name="B", probability=0.0),
        PredictedOption(option_name="C", probability=0.0),
    ])] * 3
    result = asyncio.run(bot._aggregate_predictions(preds, question))
    assert min(o.probability for o in result.predicted_options) >= 0.01 - 1e-9


# ------------------------------------------------------------------------------ selection


def test_question_cap_takes_soonest_closing_unforecasted_questions():
    bot = ForecastingBot(config=make_config(max_questions_per_run=2))
    questions = [
        binary_question(1, close_time=NOW + timedelta(days=30)),
        binary_question(2, close_time=NOW + timedelta(days=1), already_forecasted=True),
        binary_question(3, close_time=NOW + timedelta(days=3)),
        binary_question(4, close_time=None),
        binary_question(5, close_time=NOW + timedelta(days=2)),
    ]
    picked = [q.id_of_question for q in bot.select_questions(questions)]
    assert picked == [5, 3]


def test_test_mode_reforecasts_and_tournament_mode_adds_minibench(monkeypatch):
    bot = ForecastingBot(config=make_config(season_tournament_id=12345))
    seen = []

    async def fake_forecast_on_tournament(target, return_exceptions=False):
        seen.append(target)
        return []

    monkeypatch.setattr(bot, "forecast_on_tournament", fake_forecast_on_tournament)

    class Client:
        CURRENT_AI_COMPETITION_ID = 999
        CURRENT_MINIBENCH_ID = "minibench"
        CURRENT_METACULUS_CUP_ID = 777

    asyncio.run(botmod.run(bot, "tournament", Client()))
    assert seen == [12345, "minibench"]
    seen.clear()
    asyncio.run(botmod.run(bot, "test_questions", Client()))
    assert seen == ["bot-testing-area"]
    assert bot.skip_previously_forecasted_questions is False
