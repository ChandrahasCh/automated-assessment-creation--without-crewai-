from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from models import CatalogTrait


def load_catalog(csv_path: Path) -> List[CatalogTrait]:
    traits: List[CatalogTrait] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            traits.append(
                CatalogTrait(
                    trait_id=row.get("trait_id", "").strip(),
                    factor_name=row.get("factor_name", "").strip(),
                    trait_name=row.get("trait_name", "").strip(),
                    measured_in=row.get("measured_in", "").strip(),
                    module_name=row.get("module_name", "").strip(),
                    duration=row.get("duration", "").strip(),
                    description=(row.get("description") or "").strip() or (row.get("Detailed Description") or "").strip(),
                )
            )
    return traits


def trait_duration_map(traits: Iterable[CatalogTrait]) -> Dict[str, Tuple[str, int]]:
    result: Dict[str, Tuple[str, int]] = {}
    for t in traits:
        h, m, s = [int(x) for x in t.duration.split(":")] if t.duration else (0, 0, 0)
        seconds = h * 3600 + m * 60 + s
        result[t.trait_id] = (t.measured_in, seconds)
    return result


