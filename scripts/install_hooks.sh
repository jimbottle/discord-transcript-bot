#!/usr/bin/env sh
# Install the .pre-commit-config.yaml hooks (ruff, gitleaks, whitespace, and
# the commit-msg checks that refuse AI bylines and long subjects).
#
# Plain `pre-commit install` refuses to run while core.hooksPath is set, and
# bd sets it to .beads/hooks for its own hooks, so in a bd checkout the
# pre-commit hooks never ran (discord-transcript-bot-a9c). In that case this
# appends a block to the hooks in that folder. bd keeps anything outside its
# BEGIN/END BEADS markers when it reinstalls its hooks, so the block survives.
# Safe to run again: a hook that already has the block is left alone. A hook
# without uvx on PATH refuses the commit: the checks never fail open.
#
# Usage: make hooks   (or sh scripts/install_hooks.sh)
set -eu

top=$(git rev-parse --show-toplevel)
cd "$top"

if [ -z "$(git config --get core.hooksPath || true)" ]; then
  exec uvx pre-commit install --hook-type pre-commit --hook-type commit-msg
fi

# Edit only a hooks folder this repository itself points at, inside the
# repository: a global or system core.hooksPath is shared by every repo, and
# a block there would run this repo's hook command in all of them.
hooks_path=$(git config --local --get core.hooksPath || true)
if [ -z "$hooks_path" ]; then
  echo >&2 "core.hooksPath is set outside this repository ($(git config --show-origin --get core.hooksPath)); not editing shared hooks. Install the pre-commit hooks there yourself, or unset it."
  exit 1
fi
case "$hooks_path" in
  /*) ;;
  *) hooks_path="$top/$hooks_path" ;;
esac
hooks_path=$(cd "$hooks_path" && pwd -P)
case "$hooks_path/" in
  "$(pwd -P)"/*) ;;
  *)
    echo >&2 "core.hooksPath ($hooks_path) is outside this checkout; not editing it. Run this from the checkout that owns it."
    exit 1
    ;;
esac

BEGIN="# --- BEGIN PRE-COMMIT CHAIN (scripts/install_hooks.sh) ---"

for hook in pre-commit commit-msg; do
  file="$hooks_path/$hook"
  if [ ! -f "$file" ]; then
    printf '#!/usr/bin/env sh\n' >"$file"
  fi
  if grep -qF "$BEGIN" "$file"; then
    echo "$file: already runs pre-commit"
  else
    cat >>"$file" <<EOF

$BEGIN
# core.hooksPath points at this folder, so \`pre-commit install\` refuses to
# run; this block runs the .pre-commit-config.yaml hooks itself.
if command -v uvx >/dev/null 2>&1; then
  uvx pre-commit hook-impl --config=.pre-commit-config.yaml --hook-type=$hook \\
    --hook-dir "\$(cd "\$(dirname "\$0")" && pwd)" -- "\$@" || exit \$?
else
  echo >&2 "$hook: uvx not found, so the pre-commit checks cannot run; install uv (https://docs.astral.sh/uv/) and commit again"
  exit 1
fi
# --- END PRE-COMMIT CHAIN ---
EOF
    echo "$file: now runs pre-commit"
  fi
  chmod +x "$file"
done
