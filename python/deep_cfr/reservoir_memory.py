from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import List, Tuple

from deep_cfr.sample_data import expected_header


def _read_rows(path: Path) -> List[List[str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header != expected_header():
            raise ValueError(f"unexpected Deep CFR schema in {path}")
        return list(reader)


def merge_reservoir(
    reservoir_path: str | Path,
    new_samples_path: str | Path,
    capacity: int,
    seen_count: int,
    seed: int,
) -> int:
    if capacity <= 0:
        raise ValueError("reservoir capacity must be positive")

    output_path = Path(reservoir_path)
    rows = _read_rows(output_path)
    if len(rows) > capacity or seen_count < len(rows):
        raise ValueError("reservoir state is inconsistent")

    random_source = random.Random(seed)
    new_path = Path(new_samples_path)
    with new_path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header != expected_header():
            raise ValueError(f"unexpected Deep CFR schema in {new_path}")
        for row in reader:
            seen_count += 1
            if len(rows) < capacity:
                rows.append(row)
                continue
            replacement = random_source.randrange(seen_count)
            if replacement < capacity:
                rows[replacement] = row

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(expected_header())
        writer.writerows(rows)
    os.replace(temporary_path, output_path)
    return seen_count
