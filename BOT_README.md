# How this bot works

This is a fork of Metaculus's template bot. `main.py` is Metaculus's untouched template.
`bot.py` is the bot that actually runs. It builds on the template and adds:

| What | Why |
|---|---|
| Three forecasters from three AI labs (GPT, Claude, Gemini), median submitted | Different labs make different mistakes; the median cancels them out |
| Prompts read the resolution rules first and set a base rate before the news | Misread rules and news-driven overconfidence are the commonest point losses |
| Research asks for base rates, prediction-market prices and dated facts | Bots that checked markets and similar questions scored higher |
| Probabilities clamped to 3%–97% (multiple choice: every option at least 1%) | One confident miss can wipe out dozens of good forecasts |
| Spending cap per run and question cap per run (soonest-closing first) | Keeps the free credits from running out early |
| If fewer than 2 of the 3 forecasters succeed, nothing is posted | Never a silent 50%; the question is retried on the next run |

Each question costs 1 research call, 3 forecast calls and a few cheap parsing calls.

## One-time setup

1. **Secrets** (Settings → Secrets and variables → Actions → *Secrets* tab → New repository secret):
   - `METACULUS_TOKEN`: your bot account's token
   - `OPENROUTER_API_KEY`: from the free-credits form or openrouter.ai
   - Optional, once AskNews approves you: `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`. The bot switches to AskNews for research automatically.
2. **Enable Actions**: Actions tab → "I understand my workflows, go ahead and enable them".
3. **Test**: Actions → *Test Bot* → Run workflow. It runs the offline tests, then forecasts on the bot-testing-area questions. Check the log ends with a "Bot submitted N forecast(s)" banner and note the "Average cost per question" line.
4. **Go live**: the *Forecast on new AI tournament questions* workflow then runs every 20 minutes on the seasonal tournament and MiniBench.

## Settings (all optional)

Settings → Secrets and variables → Actions → *Variables* tab. Anything unset uses the default.

| Variable | Default | What it does |
|---|---|---|
| `FORECASTER_MODELS` | `openrouter/openai/gpt-5.6-sol,openrouter/anthropic/claude-opus-5.5,openrouter/google/gemini-3.5-flash` | The forecasters, comma-separated. Check the FutureEval leaderboard (metaculus.com/aib) each season. |
| `HELPER_MODEL` | `openrouter/google/gemini-3.5-flash` | Cheap model for parsing answers and summaries |
| `RESEARCHER` | AskNews if its keys are set, else `openrouter/perplexity/sonar-pro` | Where the news research comes from |
| `REASONING_EFFORT` | `high` | `low`, `medium`, `high`, or `none` to use each model's default. Lower is cheaper. |
| `PROB_FLOOR` / `PROB_CEILING` | `0.03` / `0.97` | The clamp on yes/no forecasts |
| `MC_OPTION_FLOOR` | `0.01` | Minimum probability for every multiple-choice option |
| `MAX_COST_PER_RUN` | `5` | US dollars per run (runs every 20 min); `0` = no cap |
| `MAX_QUESTIONS_PER_RUN` | `15` | Per tournament per run; `0` = no cap |
| `RUN_MINIBENCH` | `true` | Also forecast on MiniBench |
| `SEASON_TOURNAMENT_ID` | the current season in forecasting-tools | Set this if a new season starts before you sync the fork |
| `PUBLISH` | `true` | `false` = dry run, nothing posted |

**Budget safety:** `MAX_COST_PER_RUN` relies on OpenRouter reporting each call's cost. If the test run's "Average cost per question" line shows $0, the cap isn't seeing costs, and `MAX_QUESTIONS_PER_RUN` is your main limit. Either way, set a credit limit on the OpenRouter key itself (openrouter.ai → Keys → edit the key) as the hard stop.

## When a new season starts

Metaculus updates the season ID in the `forecasting-tools` package. On your fork's GitHub page, click **Sync fork** to pull their update. If the new season has started and the fork isn't synced yet, set `SEASON_TOURNAMENT_ID` to the new tournament's ID or slug from its Metaculus page.

## Checking how it's doing

- Every run uploads its forecast reports as an artifact (Actions → the run → Artifacts), kept 30 days.
- The *Review recent forecasts* workflow scores resolved questions for free. Run it by hand, or set the variable `REVIEW_BOT_ENABLED` to `true` for a weekly review.
- See your bot's forecasts on Metaculus: Settings → My Forecasting Bots → Switch to bot account.

## Changing the bot

Change one thing at a time and compare results before changing the next. Run the offline tests after any code change:

```bash
uv run --with pytest pytest -q tests
```

The *Forecast on Metaculus Cup* workflow is manual only, so it never spends credits on its own.
