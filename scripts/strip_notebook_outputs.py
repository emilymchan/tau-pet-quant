"""Git clean filter: a notebook goes into git without cell outputs and execution counts.

Git runs this on every notebook it stores (stdin -> stdout); the notebook on disk keeps its
outputs. Standard library only, so it runs with any Python. Enabled by scripts/setup_git_safety.sh.
"""

import json
import sys

text = sys.stdin.read()
try:
    notebook = json.loads(text)
except json.JSONDecodeError:
    sys.stdout.write(text)  # not a notebook: store unchanged
    sys.exit(0)
for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"], cell["execution_count"] = [], None
sys.stdout.write(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
