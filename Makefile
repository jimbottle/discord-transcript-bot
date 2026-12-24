# Secrets come from 1Password when op.env exists (op:// references resolved
# by `op run` at launch); otherwise the bot falls back to the literal .env.
# --account pins the account that holds them: with several signed in, op
# otherwise picks whichever it defaults to and fails with "isn't a vault in
# this account". Set OP_ACCOUNT to use another one.
OP_ACCOUNT ?= my.1password.com
RUN = $(shell [ -f op.env ] && echo "op run --account $(OP_ACCOUNT) --env-file=$(CURDIR)/op.env --")

# The bot runs uv.lock's packages, the set CI tests (discord-transcript-bot-owi),
# on BOT_PYTHON, the requires-python floor that CI and the Docker image also run
# (.python-version's 3.12 is only `uv run`'s default). The targets below run
# ./venv/bin/python and create ./venv from the lock only when it is missing;
# they never re-sync it, so a pull that moves uv.lock changes the bot only when
# you run `make venv` (preflight fails until you do). Not `uv run`, which syncs
# on every start; the dashboard also starts the bot with ./venv/bin/python.
BOT_PYTHON ?= 3.10
SYNC = UV_PROJECT_ENVIRONMENT=venv uv sync --frozen --python $(BOT_PYTHON)

# Every target is a command, not a file; without this `make web` says
# "`web' is up to date" because the web/ directory exists.
.PHONY: help venv start web test test-integration preflight prewarm recaps capture-session verify-session hooks

# The bot's command-line options (-v/--verbose).
help: | venv/bin/python
	./venv/bin/python main.py --help

# Sync ./venv to uv.lock exactly (dev group included, for `make test`): setup,
# and after a pull that changed the lock. Removes anything not in the lock.
venv:
	$(SYNC)

# Only when ./venv is missing; an existing one is left alone.
venv/bin/python:
	$(SYNC)

# Run the bot. Secrets are injected by $(RUN) when op.env exists.
start: | venv/bin/python
	$(RUN) ./venv/bin/python main.py

# Under $(RUN) too: the Live page's ask box calls Claude from the dashboard
# process, and a bot started from the dashboard inherits the key.
web: | venv/bin/python
	cd web && $(RUN) ../venv/bin/python app.py

test: | venv/bin/python
	./venv/bin/python -m pytest tests/ -v -m "not integration"

test-integration: | venv/bin/python
	./venv/bin/python -m pytest tests/ -v -m integration

preflight:
	BOT_PYTHON=$(BOT_PYTHON) ./scripts/preflight.sh

prewarm: | venv/bin/python
	./venv/bin/python scripts/prewarm_models.py

# Write the cached recap of every finished session that lacks one (one model
# call each, on the /ask provider); /ask then reads recaps before transcripts.
recaps: | venv/bin/python
	$(RUN) ./venv/bin/python scripts/recap_sessions.py --generate

capture-session: | venv/bin/python
	CAPTURE_SESSION_AUDIO=1 $(RUN) ./venv/bin/python main.py

verify-session:
	./scripts/post_session_verify.sh

# Install the pre-commit hooks (ruff, gitleaks, the commit-message checks).
# Works when bd has pointed core.hooksPath at .beads/hooks, where plain
# `pre-commit install` refuses to run.
hooks:
	sh scripts/install_hooks.sh
