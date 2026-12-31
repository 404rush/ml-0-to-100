"""Point all links at another owner or repo name. Useful after a fork or a rename.

    python scripts/rename_repo.py owner/new-name
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = {".md", ".py", ".yml", ".ipynb"}

current = re.search(r'^REPO = "(.+)"$', (ROOT / "scripts" / "build_notebooks.py").read_text(), re.M)[1]

if len(sys.argv) != 2 or not re.fullmatch(r"[\w.-]+/[\w.-]+", sys.argv[1]):
    sys.exit(f"Usage: python scripts/rename_repo.py owner/name   (now: {current})")

new = sys.argv[1]
old_owner, old_name = current.split("/")
new_owner, new_name = new.split("/")
changed = 0

for path in ROOT.rglob("*"):
    if path.suffix not in KINDS or {".git", ".venv", "site"} & set(path.parts):
        continue
    text = path.read_text(encoding="utf-8")
    fresh = text.replace(current, new).replace(
        f"{old_owner}.github.io/{old_name}", f"{new_owner}.github.io/{new_name}"
    ).replace(f"cd {old_name}\n", f"cd {new_name}\n").replace(f"`{old_name}`", f"`{new_name}`")
    if fresh != text:
        path.write_text(fresh, encoding="utf-8")
        changed += 1

print(f"{current} -> {new}: {changed} files changed")
