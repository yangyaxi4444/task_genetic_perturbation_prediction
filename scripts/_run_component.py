"""Run a component's script.py with given parameters, without Viash.

Replaces the `## VIASH START ... ## VIASH END` block with `par` and `meta`, the same
way Viash injects them, and executes the script in a fresh namespace.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_component(rel_path, par):
  script = ROOT / "src" / rel_path / "script.py"
  src = script.read_text()
  name = rel_path.rstrip("/").split("/")[-1]
  src, n = re.subn(r"## VIASH START.*?## VIASH END",
                   f"par = {par!r}\nmeta = {{'name': {name!r}}}", src, flags=re.S)
  if n != 1:
    raise RuntimeError(f"No VIASH START/END block in {script}")
  exec(compile(src, str(script), "exec"), {"__name__": "__main__"})
