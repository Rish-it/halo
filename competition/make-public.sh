#!/usr/bin/env bash
# Export HEAD into a new directory outside the checkout. Only the CTO creates the orphan.
set -euo pipefail
case "${1:-}" in
  --preview|--orphan) ;;
  *) echo "Usage: bash competition/make-public.sh --preview|--orphan" >&2; exit 2 ;;
esac
cd "$(git rev-parse --show-toplevel)"
source_commit=$(git rev-parse HEAD)
out=$(mktemp -d /tmp/public-v7.XXXXXXXX)
echo "Source $source_commit" >&2
git archive "$source_commit" -- . ':!finpilot/data' ':!finpilot/candidates' \
  ':(exclude,icase)*fintabnet*' ':(exclude,icase)*.jsonl' ':(exclude,icase)*.parquet' ':(exclude,icase)*.arrow' \
  ':(exclude,icase)*.jsonl.gz' ':(exclude,icase)*.jsonl.zst' ':(exclude,icase)*.csv' ':(exclude,icase)*.safetensors' | tar -xf - -C "$out"

# Keep the source notices even though their original directory contains datasets.
if grep -q '../finpilot/data/v5/CARD.md' "$out/competition/RELEASE.md" 2>/dev/null; then
  git show "$source_commit:finpilot/data/v5/CARD.md" > "$out/competition/v5-notices.md"
  sed 's|../finpilot/data/v5/CARD.md|v5-notices.md|g' "$out/competition/RELEASE.md" > "$out/competition/RELEASE.tmp"
  mv "$out/competition/RELEASE.tmp" "$out/competition/RELEASE.md"
fi
if git ls-tree -r "$source_commit" | grep '^160000 '; then
  echo "Review submodules before export" >&2
  exit 1
fi
cd "$out"
python3 - <<'PY' >&2
from pathlib import Path

sizes = {}
links = []
for path in Path(".").rglob("*"):
    name = str(path).lower()
    if (
        name.startswith(("finpilot/data/", "finpilot/candidates/"))
        or "fintabnet" in name
        or name.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst", ".parquet", ".arrow", ".csv", ".safetensors"))
    ):
        raise SystemExit(f"Excluded path survived export: {path}")
    if path.is_symlink():
        if name not in {".agents/skills", ".claude/skills"} or path.readlink() != Path("../skills"):
            raise SystemExit(f"Unexpected link: {path}")
        links.append(name)
    elif path.is_dir():
        continue
    sizes[path] = path.lstat().st_size
largest = max(sizes, key=sizes.get)
total = sum(sizes.values())
print(f"{len(sizes)} files, {total} bytes, largest {largest} ({sizes[largest]} bytes), links {sorted(links)}")
if sizes[largest] >= 10_000_000 or total >= 100_000_000:
    raise SystemExit("Release size limit reached")
PY
if [[ $1 == --orphan ]]; then
  # Never rewrite a branch or copy private objects into the export.
  test -f competition/RELEASE.md || { echo "Missing release notes in HEAD" >&2; exit 1; }
  unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
  git init -q -b public-v7
  git add -f --all
  git diff --cached --stat >&2
  git commit -q -m "Release the FinPilot v7 source snapshot from $source_commit" \
    -m "Co-Authored-By: OpenAI Codex <codex@openai.com>"
  test "$(git rev-list --count HEAD)" = 1
fi
echo "$out"
