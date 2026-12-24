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


def test_each_push_to_main_has_its_own_group():
    """A group holds one pending run, and a newer one cancels it: with every
    push to main in one group, three quick merges cancelled the middle
    commit's run while it waited (roborev #9050). Pushes are grouped by
    commit; a PR's runs still share its ref, so a new push replaces them."""
    with open(os.path.join(ROOT, ".github", "workflows", "ci.yml")) as fh:
        workflow = yaml.safe_load(fh)
    group = workflow["concurrency"]["group"]
    assert group == (
        "ci-${{ github.workflow }}-${{ github.event_name == 'pull_request'"
        " && github.ref || github.sha }}"
    ), group
