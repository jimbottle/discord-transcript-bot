"""The commit-msg hook refuses AI bylines in any spelling
(discord-transcript-bot-vbg).

pygrep is case-sensitive unless the hook passes --ignore-case, and GitHub
writes the trailer as "Co-authored-by:". This applies the configured
pattern with the configured flags, as pre-commit's pygrep does per line.
"""

import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _byline_hook():
    with open(os.path.join(ROOT, ".pre-commit-config.yaml")) as fh:
        config = yaml.safe_load(fh)
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook["id"] == "no-ai-bylines":
                return hook
    raise AssertionError("no no-ai-bylines hook in .pre-commit-config.yaml")


def _refuses(message: str) -> bool:
    hook = _byline_hook()
    flags = re.IGNORECASE if "--ignore-case" in hook.get("args", []) else 0
    pattern = re.compile(hook["entry"], flags)
    return any(pattern.search(line) for line in message.splitlines())


def test_github_style_bylines_are_refused():
    for trailer in (
        "Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>",
        "Co-authored-by: Cursor Agent <cursoragent@cursor.com>",
        "Co-Authored-By: Claude <noreply@anthropic.com>",
        "co-authored-by: claude <someone@example.com>",
        "Generated with [Claude Code](https://claude.com/claude-code)",
    ):
        assert _refuses(f"fix: x\n\nBody.\n\n{trailer}\n"), trailer


def test_an_ordinary_message_passes():
    assert not _refuses(
        "fix(bot): keep the cursor position\n\nThe claude-api docs say so.\n"
    )
