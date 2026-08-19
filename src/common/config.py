"""Config loading. YAML is the single source of truth for hyperparameters (mirrors the thesis)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML (preferred) or JSON config file into a dict."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "PyYAML is required to read YAML configs: pip install PyYAML"
            ) from exc
        return yaml.safe_load(text)
    return json.loads(text)


def save_config_copy(config: Dict[str, Any], output_dir: str | Path) -> Path:
    """Snapshot the resolved config next to a run's outputs, so results are traceable."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / "resolved_config.json"
    dest.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest
