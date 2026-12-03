"""Record machine resources and verify environment setup (Phase 0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import PROJECT_ROOT, get_system_resources, setup_logger


def main() -> None:
    logger = setup_logger("phase0", PROJECT_ROOT / "logs" / "phase0.log")
    res = get_system_resources()
    logger.info("Detected machine resources: %s", json.dumps(res))
    out_path = PROJECT_ROOT / "logs" / "system_resources.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
