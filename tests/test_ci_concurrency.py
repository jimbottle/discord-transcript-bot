"""CI must not cancel a run on main (discord-transcript-bot-7q9).

With cancel-in-progress always on, two quick merges cancelled the first
push run, so that commit never got a CI result on main (0a6b160, #21).
"""

import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_only_pull_request_runs_are_cancelled():
    with open(os.path.join(ROOT, ".github", "workflows", "ci.yml")) as fh:
        workflow = yaml.safe_load(fh)
    cancel = workflow["concurrency"]["cancel-in-progress"]
    assert cancel == "${{ github.event_name == 'pull_request' }}", cancel
