"""
Forecasting bot for the Metaculus FutureEval tournaments (seasonal tournament + MiniBench).

Built on Metaculus's template bot. `main.py` is left exactly as Metaculus ships it, so
"Sync fork" on GitHub keeps pulling in their fixes. This file is what actually runs.

What this bot adds to the template:
  1. Three forecasters from three AI labs. Each question gets one forecast from each,
     and the median is submitted. Models are set in one place (FORECASTER_MODELS).
  2. Prompts that read the resolution rules first, anchor on a base rate before the news,
     and only then adjust for dated evidence and prediction-market prices.
  3. A research prompt that asks for base rates, market prices and dated facts.
  4. A probability clamp (default 3%-97%) so one confident miss can't wipe out many
     good forecasts. Multiple-choice options get a 1% floor.
  5. A spending cap per run and a cap on questions per run (soonest-closing first).
  6. Every setting comes from environment variables (GitHub repo "Variables"), so models
     and limits can be changed without touching code.

Run:
  uv run python bot.py --mode test_questions   # smoke test on the bot-testing-area
  uv run python bot.py --mode tournament       # seasonal tournament + MiniBench
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Sequence

from main import FallTemplateBot2026  # also loads .env and quiets noisy dependencies

from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
)
from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------

# Model names use litellm's "openrouter/<slug>" form. Slugs checked on openrouter.ai, Dec 2026.
# Check the FutureEval model leaderboard (metaculus.com/aib) before each season and update
# the FORECASTER_MODELS repo variable rather than this file.
DEFAULT_FORECASTER_MODELS: tuple[str, ...] = (
    "openrouter/openai/gpt-5.6-sol",
    "openrouter/anthropic/claude-opus-5.5",
    "openrouter/google/gemini-3.5-flash",
)
DEFAULT_HELPER_MODEL = "openrouter/google/gemini-3.5-flash"  # parsing + summaries (cheap)
DEFAULT_SEARCH_MODEL = "openrouter/perplexity/sonar-pro"  # used when AskNews isn't set up
ASKNEWS_RESEARCHER = "asknews/news-summaries"
MAX_FORECASTERS = 8

TOURNAMENT_URLS = {
    "tournament": "https://www.metaculus.com/futureeval/participate/",
    "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
    "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
}


def _env(name: str, default: str) -> str:
    """Read an env var, treating unset AND empty as "use the default".

    GitHub passes an unset repo variable through as an empty string, so empty must mean default.
    """
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a number, got {raw!r}") from e


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from e


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


def _has_asknews() -> bool:
    return bool(
        (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
        or os.getenv("ASKNEWS_API_KEY")
    )


@dataclass(frozen=True)
class BotConfig:
    forecaster_models: tuple[str, ...] = DEFAULT_FORECASTER_MODELS
    helper_model: str = DEFAULT_HELPER_MODEL
    researcher: str = DEFAULT_SEARCH_MODEL
    reasoning_effort: str | None = "high"
    prob_floor: float = 0.03
    prob_ceiling: float = 0.97
    mc_option_floor: float = 0.01
    max_cost_per_run: float = 5.0  # USD; 0 = no cap
    max_questions_per_run: int = 15  # per tournament per run; 0 = no cap
    run_minibench: bool = True
    season_tournament_id: int | str | None = None  # None = forecasting-tools' current season
    publish: bool = True
    reports_folder: str | None = "reports"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.forecaster_models:
            raise ValueError("FORECASTER_MODELS needs at least one model")
        if len(self.forecaster_models) > MAX_FORECASTERS:
            raise ValueError(f"FORECASTER_MODELS allows at most {MAX_FORECASTERS} models")
        if not 0 < self.prob_floor < 0.5:
            raise ValueError("PROB_FLOOR must be between 0 and 0.5 (e.g. 0.03)")
        if not 0.5 < self.prob_ceiling < 1:
            raise ValueError("PROB_CEILING must be between 0.5 and 1 (e.g. 0.97)")
        if not 0 <= self.mc_option_floor < 0.2:
            raise ValueError("MC_OPTION_FLOOR must be between 0 and 0.2 (e.g. 0.01)")
        if self.max_cost_per_run < 0 or self.max_questions_per_run < 0:
            raise ValueError("MAX_COST_PER_RUN and MAX_QUESTIONS_PER_RUN can't be negative")

    @classmethod
    def from_env(cls) -> "BotConfig":
        models_raw = _env("FORECASTER_MODELS", ",".join(DEFAULT_FORECASTER_MODELS))
        models = tuple(m.strip() for m in models_raw.split(",") if m.strip())
        effort = _env("REASONING_EFFORT", "high").lower()
        researcher_default = ASKNEWS_RESEARCHER if _has_asknews() else DEFAULT_SEARCH_MODEL
        season_raw = _env("SEASON_TOURNAMENT_ID", "")
        season: int | str | None = None
        if season_raw:
            season = int(season_raw) if season_raw.isdigit() else season_raw
        floor = _env_float("PROB_FLOOR", 0.03)
        return cls(
            forecaster_models=models,
            helper_model=_env("HELPER_MODEL", DEFAULT_HELPER_MODEL),
            researcher=_env("RESEARCHER", researcher_default),
            reasoning_effort=None if effort in ("none", "off", "default") else effort,
            prob_floor=floor,
            prob_ceiling=_env_float("PROB_CEILING", round(1 - floor, 6)),
            mc_option_floor=_env_float("MC_OPTION_FLOOR", 0.01),
            max_cost_per_run=_env_float("MAX_COST_PER_RUN", 5.0),
            max_questions_per_run=_env_int("MAX_QUESTIONS_PER_RUN", 15),
            run_minibench=_env_bool("RUN_MINIBENCH", True),
            season_tournament_id=season,
            publish=_env_bool("PUBLISH", True),
        )


def build_llms(config: BotConfig) -> dict[str, str | GeneralLlm | None]:
    def forecaster(model: str) -> GeneralLlm:
        kwargs: dict[str, Any] = {"timeout": 300, "allowed_tries": 2}
        if config.reasoning_effort:
            kwargs["reasoning_effort"] = config.reasoning_effort
        return GeneralLlm(model=model, **kwargs)

    helper = GeneralLlm(model=config.helper_model, temperature=0.2, timeout=120)
    if config.researcher.startswith("asknews/"):
        researcher: str | GeneralLlm = config.researcher
    else:
        researcher = GeneralLlm(model=config.researcher, temperature=0.1, timeout=180)

    llms: dict[str, str | GeneralLlm | None] = {
        "default": forecaster(config.forecaster_models[0]),
        "summarizer": helper,
        "parser": helper,
        "researcher": researcher,
    }
    for i in range(1, MAX_FORECASTERS + 1):
        if i <= len(config.forecaster_models):
            llms[f"forecaster_{i}"] = forecaster(config.forecaster_models[i - 1])
        else:
            llms[f"forecaster_{i}"] = None  # unused slot; listed so the template doesn't warn
    return llms


# Which forecaster the current prediction task should use. Each prediction runs in its own
# asyncio task, so each gets its own copy of this value.
_current_forecaster: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_forecaster", default=None
)


def _fmt_date(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d") if value else "unknown"


# --------------------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------------------


class ForecastingBot(FallTemplateBot2026):
    """Template bot + multi-lab ensemble, rules-first prompts, clamps and budget limits."""

    _max_concurrent_questions = 2
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)

    def __init__(self, *, config: BotConfig, **kwargs: Any) -> None:
        self.config = config
        self._forecaster_counter: dict[str, int] = {}
        kwargs.setdefault("research_reports_per_question", 1)
        kwargs.setdefault("use_research_summary_to_forecast", False)
        kwargs.setdefault("skip_previously_forecasted_questions", True)
        kwargs.setdefault("extra_metadata_in_explanation", True)
        kwargs.setdefault("publish_reports_to_metaculus", config.publish)
        kwargs.setdefault("folder_to_save_reports_to", config.reports_folder)
        super().__init__(
            llms=build_llms(config),
            predictions_per_research_report=len(config.forecaster_models),
            **kwargs,
        )
        if self.folder_to_save_reports_to:
            os.makedirs(self.folder_to_save_reports_to, exist_ok=True)

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        defaults = super()._llm_config_defaults()
        for i in range(1, MAX_FORECASTERS + 1):
            defaults[f"forecaster_{i}"] = None
        return defaults

    # ---------------------------------------------------------------- model rotation

    def _next_forecaster_purpose(self, question: MetaculusQuestion) -> str:
        key = str(question.id_of_question or question.page_url or question.question_text)
        index = self._forecaster_counter.get(key, 0)
        self._forecaster_counter[key] = index + 1
        return f"forecaster_{index % len(self.config.forecaster_models) + 1}"

    def get_llm(self, purpose: str = "default", guarantee_type: Any = None) -> Any:  # type: ignore[override]
        # The template asks for "default" whenever it forecasts. Inside a prediction task we
        # swap in that task's forecaster, so each prediction comes from a different lab.
        if purpose == "default":
            current = _current_forecaster.get()
            if current is not None:
                purpose = current
        return super().get_llm(purpose, guarantee_type)

    async def _make_prediction(
        self, question: MetaculusQuestion, research: str
    ) -> ReasonedPrediction[Any]:
        purpose = self._next_forecaster_purpose(question)
        token = _current_forecaster.set(purpose)
        try:
            prediction = await super()._make_prediction(question, research)
        finally:
            _current_forecaster.reset(token)
        model_name = self.get_llm(purpose, "llm").model
        logger.info(f"{question.page_url}: {model_name} forecast {prediction.prediction_value}")
        return prediction.model_copy(
            update={"reasoning": f"*Forecaster: {model_name}*\n\n{prediction.reasoning}"}
        )

    # ---------------------------------------------------------------- clamps

    def _clamp_binary(self, p: float) -> float:
        return float(min(self.config.prob_ceiling, max(self.config.prob_floor, p)))

    def _floor_multiple_choice(self, option_list: PredictedOptionList) -> PredictedOptionList:
        floor = self.config.mc_option_floor
        options = option_list.predicted_options
        if floor <= 0 or floor * len(options) >= 1:
            return option_list
        raised = [max(o.probability, floor) for o in options]
        # Take the extra mass only from options above the floor, so none drops below it.
        excess = sum(raised) - 1.0
        room = sum(p - floor for p in raised)
        adjusted = [p - excess * (p - floor) / room if room > 0 else p for p in raised]
        total = sum(adjusted)
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=o.option_name, probability=p / total)
                for o, p in zip(options, adjusted)
            ]
        )

    async def _aggregate_predictions(self, predictions: list[Any], question: MetaculusQuestion) -> Any:
        aggregate = await super()._aggregate_predictions(predictions, question)
        if isinstance(question, BinaryQuestion) and isinstance(aggregate, (int, float)):
            clamped = self._clamp_binary(float(aggregate))
            if clamped != aggregate:
                logger.info(f"{question.page_url}: clamped {aggregate:.4f} -> {clamped:.4f}")
            return clamped
        if isinstance(question, MultipleChoiceQuestion) and isinstance(aggregate, PredictedOptionList):
            return self._floor_multiple_choice(aggregate)
        return aggregate

    # ---------------------------------------------------------------- question selection

    def select_questions(self, questions: Sequence[MetaculusQuestion]) -> list[MetaculusQuestion]:
        """Skip already-forecast questions, then take the soonest-closing up to the cap."""
        selected = list(questions)
        if self.skip_previously_forecasted_questions:
            selected = [q for q in selected if not q.already_forecasted]
        selected.sort(key=lambda q: (q.close_time is None, q.close_time or datetime.max))
        cap = self.config.max_questions_per_run
        if cap and len(selected) > cap:
            logger.info(f"Forecasting the {cap} soonest-closing of {len(selected)} new questions")
            selected = selected[:cap]
        return selected

    async def forecast_questions(  # type: ignore[override]
        self, questions: Sequence[MetaculusQuestion], return_exceptions: bool = False
    ) -> list[Any]:
        return await super().forecast_questions(self.select_questions(questions), return_exceptions)

    # ---------------------------------------------------------------- prompts

    @staticmethod
    def _rules_block(question: MetaculusQuestion) -> str:
        return clean_indents(
            f"""
            HOW THIS QUESTION RESOLVES (read this first and apply it literally):
            {question.resolution_criteria or "Not stated."}

            {question.fine_print or ""}

            Unless the question says otherwise, assume the outcome has NOT happened yet as of today.
            Only what matches the exact wording above counts. Announcements, rumours, plans,
            confidential or partial versions of the event do not count unless the criteria say so.
            """
        )

    @staticmethod
    def _timing_line(question: MetaculusQuestion) -> str:
        return (
            f"Today is {datetime.now().strftime('%Y-%m-%d')}. "
            f"The question closes on {_fmt_date(question.close_time)} and is scheduled to "
            f"resolve on {_fmt_date(question.scheduled_resolution_time)}."
        )

    @staticmethod
    def _get_research_prompt(question: MetaculusQuestion, researcher: str | GeneralLlm) -> str:
        if GeneralLlm.to_model_name(researcher) == ASKNEWS_RESEARCHER:
            return question.question_text
        return clean_indents(
            f"""
            You are the research assistant to a professional forecaster. Do not give a forecast.
            Search for and report, with a date and source for every fact:
            1. Whether anything has ALREADY happened that meets, or nearly meets, the resolution
               criteria below, and anything that clearly does NOT count under them.
            2. The most recent developments (last few weeks first).
            3. Base-rate data: how often comparable events have happened historically.
            4. Current prediction-market prices or published expert forecasts on this exact
               question or a close equivalent (Polymarket, Kalshi, Manifold, Metaculus, analysts).
            5. Scheduled events before the resolution date that could decide it.
            Keep it concise and factual. Say clearly when you could not find something.

            Question: {question.question_text}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print or ""}
            """
        )

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a superforecaster in a forecasting tournament scored with a log score.
            Being well calibrated matters more than being bold: overconfidence on a wrong answer
            is punished heavily, and so is timidity on an obvious one.

            QUESTION:
            {question.question_text}

            {self._rules_block(question)}

            BACKGROUND:
            {question.background_info or "None given."}

            RESEARCH (may be incomplete or wrong; check the dates):
            {research}

            {self._timing_line(question)}

            Work through these steps in order, with a short answer to each:
            1. Resolution check: in one or two sentences, what exactly must happen for YES,
               by when, and what does NOT count.
            2. Base rate: name a reference class of similar situations and estimate how often
               they resolve YES. Do this before weighing the news.
            3. Time left and status quo: how long until resolution, and the outcome if nothing
               changes. The world usually changes slowly.
            4. Evidence: which specific, dated facts move you away from the base rate, in which
               direction, and roughly how much. Weigh any prediction-market prices or expert
               forecasts on this question heavily.
            5. Scenarios: one brief path to YES and one brief path to NO.
            6. Final check: if your number feels surprising either way, adjust it.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        return await self._binary_prompt_to_forecast(question, prompt)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a superforecaster in a forecasting tournament scored with a log score.
            Be well calibrated and never put near-zero probability on an option that could
            plausibly happen.

            QUESTION:
            {question.question_text}

            The options are: {question.options}

            {self._rules_block(question)}

            BACKGROUND:
            {question.background_info or "None given."}

            RESEARCH (may be incomplete or wrong; check the dates):
            {research}

            {self._timing_line(question)}

            Work through these steps in order, with a short answer to each:
            1. Resolution check: what decides which option wins, and by when.
            2. Base rates: how often each kind of outcome happens in comparable situations.
            3. Status quo: which option wins if nothing changes.
            4. Evidence: dated facts and any market or expert forecasts that shift the odds.
            5. Surprises: a plausible path to an unexpected option.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final probabilities for the N options in this
            order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = self._create_upper_and_lower_bound_messages(
            question
        )
        units = question.unit_of_measure or "Not stated (please infer this)"
        prompt = clean_indents(
            f"""
            You are a superforecaster in a forecasting tournament scored with a log score.
            Set honest, wide 10th-90th percentile ranges: a true value outside your range is
            punished heavily.

            QUESTION:
            {question.question_text}

            {self._rules_block(question)}

            BACKGROUND:
            {question.background_info or "None given."}

            Units for the answer: {units}

            RESEARCH (may be incomplete or wrong; check the dates):
            {research}

            {self._timing_line(question)}

            {lower_bound_message}
            {upper_bound_message}

            Work through these steps in order, with a short answer to each:
            1. Resolution check: exactly what number is measured, from which source, and when.
            2. Base rate: recent values and their historical spread or growth rate.
            3. Status quo and trend: the value if nothing changes, and if the trend continues.
            4. Evidence: dated facts and any market or expert forecasts that shift it.
            5. Tails: a plausible path to a surprisingly low value and to a surprisingly high one.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Formatting:
            - Give values in the units requested, never in scientific notation.
            - Percentiles must increase: percentile 10 is the smallest value.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)


# --------------------------------------------------------------------------------------
# Running it
# --------------------------------------------------------------------------------------


def _describe(config: BotConfig) -> str:
    return (
        f"forecasters={list(config.forecaster_models)}, helper={config.helper_model}, "
        f"researcher={config.researcher}, effort={config.reasoning_effort}, "
        f"clamp={config.prob_floor}-{config.prob_ceiling}, "
        f"max_cost_per_run=${config.max_cost_per_run}, "
        f"max_questions_per_run={config.max_questions_per_run}, "
        f"minibench={config.run_minibench}, publish={config.publish}"
    )


async def run(
    bot: ForecastingBot,
    mode: Literal["tournament", "metaculus_cup", "test_questions"],
    client: MetaculusClient,
) -> list[Any]:
    config = bot.config
    if mode == "tournament":
        season = config.season_tournament_id or client.CURRENT_AI_COMPETITION_ID
        targets: list[int | str] = [season]
        if config.run_minibench:
            targets.append(client.CURRENT_MINIBENCH_ID)
    elif mode == "metaculus_cup":
        bot.skip_previously_forecasted_questions = False
        targets = [client.CURRENT_METACULUS_CUP_ID]
    else:
        bot.skip_previously_forecasted_questions = False
        targets = ["bot-testing-area"]

    reports: list[Any] = []
    for target in targets:
        logger.info(f"Forecasting on tournament: {target}")
        reports += await bot.forecast_on_tournament(target, return_exceptions=True)
    return reports


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    parser = argparse.ArgumentParser(description="Run the forecasting bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
    )
    args = parser.parse_args()

    check_environment(strict=True)
    config = BotConfig.from_env()
    logger.info(f"Config: {_describe(config)}")
    print_startup_banner(args.mode, will_publish=config.publish)

    bot = ForecastingBot(config=config)
    client = MetaculusClient()
    hard_limit = config.max_cost_per_run if config.max_cost_per_run > 0 else 0
    with MonetaryCostManager(hard_limit=hard_limit) as run_costs:
        reports = asyncio.run(run(bot, args.mode, client))
    logger.info(f"Estimated spend this run: ${run_costs.current_usage:.3f}")

    bot.log_report_summary(reports)
    print_run_summary_banner(
        reports, will_publish=config.publish, tournament_url=TOURNAMENT_URLS.get(args.mode)
    )


if __name__ == "__main__":
    main()
