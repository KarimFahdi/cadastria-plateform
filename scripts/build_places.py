"""Build the gazetteer used to find a plan's Lambert zone.

Downloads are not done here: get the GeoNames country files first,

    https://download.geonames.org/export/dump/MA.zip   (Morocco)
    https://download.geonames.org/export/dump/EH.zip   (Western Sahara)

then run:

    python scripts/build_places.py MA.zip EH.zip

Only populated places (class P) and administrative areas (class A) are kept,
with their Latin-script names. The result is written to
src/cadastria/data/places_morocco.json.gz.

Data: GeoNames (https://www.geonames.org), licence CC BY 4.0.
"""

from pathlib import Path
import csv
import gzip
import io
import json
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.places import DATA_FILE, index_keys

KEEP_CLASSES = {"P", "A"}


def latin(name: str) -> bool:
    return any(ch.isalpha() for ch in name) and all(ord(ch) < 0x0250 for ch in name)


def main():
    entries, index = [], {}

    for archive in sys.argv[1:]:
        with zipfile.ZipFile(archive) as zipped:
            table = next(n for n in zipped.namelist() if n.endswith(".txt") and n != "readme.txt")
            with zipped.open(table) as raw:
                rows = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
                for row in rows:
                    if len(row) < 15 or row[6] not in KEEP_CLASSES:
                        continue
                    name, ascii_name, alternates = row[1], row[2], row[3]
                    try:
                        lat, lon = round(float(row[4]), 5), round(float(row[5]), 5)
                        population = int(row[14] or 0)
                    except ValueError:
                        continue

                    keys = set()
                    for candidate in [name, ascii_name, *alternates.split(",")]:
                        if candidate and latin(candidate):
                            keys |= index_keys(candidate)
                    if not keys:
                        continue

                    position = len(entries)
                    entries.append([name, lat, lon, row[7], population])
                    for key in keys:
                        index.setdefault(key, []).append(position)

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "GeoNames (https://www.geonames.org), CC BY 4.0",
        "entries": entries,
        "index": index,
    }
    with gzip.open(DATA_FILE, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))

    print(f"{len(entries)} places, {len(index)} names -> {DATA_FILE} ({DATA_FILE.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
