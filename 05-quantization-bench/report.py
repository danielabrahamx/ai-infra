"""Write results JSON + markdown table."""
import json
from pathlib import Path


def write_outputs(rows, stem, meta=None):
    data = json.dumps({"meta": meta or {}, "results": rows}, indent=2, allow_nan=False)
    Path(f"{stem}.json").write_text(data + "\n", encoding="utf-8")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join("n/a" if r.get(c) is None else str(r[c]) for c in cols) + " |")
    Path(f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
