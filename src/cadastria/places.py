"""Find the Lambert zone of a plan from the place names written on it.

The graduations give X and Y but not the zone, and the four Moroccan Lambert
zones reuse the same ranges of numbers: the same X, Y falls inside the
official area of two to four zones. The title block, however, names the
place ("Située à : ...", "Carte topographique au 1/50 000 Agadir"). Those
names are looked up in a gazetteer of Moroccan places, and the zone kept is
the one that puts the plan next to them. Wrong zones land hundreds of
kilometres away, so the answer is clear-cut.

Place data: GeoNames (https://www.geonames.org), licence CC BY 4.0. The
gazetteer file is built by scripts/build_places.py.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "data" / "places_morocco.json.gz"

ZONES = {26191: "Zone 1 - Nord Maroc", 26192: "Zone 2 - Sud Maroc",
         26194: "Zone 3 - Sahara Nord", 26195: "Zone 4 - Sahara Sud"}

NEAR_KM = 60.0          # a named place this close to the plan supports a zone
CONTEXT_WEIGHT = 3.0    # names in "Située à ..." or after "au 1/50 000"
MAX_HOMONYMS = 25       # a name shared by more small places is too vague
MAX_WORDS = 4           # longest place name tried, in words
IMPORTANT_POPULATION = 1000

# Words of the title block that are never place names on their own.
STOPWORDS = set("""
propriete proprietes dite dit situee situe titre titres echelle plan plans leve levee limite
carte cartes topographique mappe reperage division cadastre cadastral cadastrale direction
geometre geometres dessinateur dessine produit requerant nord morcellement contenance province
prefecture commune communes rurale urbaine cercle ville quartier lotissement lot lots rue avenue
boulevard route secteur arrondissement arrondissements municipalite pre pce au aux de du des la le
les et en par mise jour date signe digitally signed code verification ligne etabli etablie partie
parties privative murs piliers gaines legende coupe suivant verticale hauteurs sol sous rez chaussee
terrain agrandissement conforme certifie etat lieux janvier fevrier mars avril mai juin juillet
aout septembre octobre novembre decembre ancfcc sidi ain oued douar ouled beni ait hay el al ben bou
moulay lalla cite centre nouvelle ancienne zone industriel industrielle residence residences
automatique copropriete topo topographe ingenieur maroc royaume
""".split())

FUZZY_RATIO = 0.8       # similarity accepted for a misread name (context only)
FUZZY_MIN_LENGTH = 6    # letters; shorter names must be read exactly
FUZZY_WEIGHT = 2.0

_SPLIT = re.compile(r"[^0-9a-z]+")
_CONTEXT_SCALE = re.compile(r"1\s*[/:]?\s*(?:50|25|20|10|5)\s*[.\s]?\s*000")
# The place line: "Située à ...", or an address made of administrative words
# (the word "Située" itself is often misread on poor scans).
_CONTEXT_SITUATED = re.compile(
    r"\bsitu|\b(?:commune|province|prefecture|pce|cercle|municipalite|arrondissement|lotissement|quartier|douar)\b"
)


def normalize(text: str) -> str:
    """Lower case, accents removed, anything but letters and digits as one space."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return " ".join(part for part in _SPLIT.split(plain) if part)


def index_keys(name: str) -> set[str]:
    """Keys a place name is filed under: normalised, and without spaces."""
    key = normalize(name)
    if not key or not any(ch.isalpha() for ch in key):
        return set()
    return {key, key.replace(" ", "")}


@lru_cache(maxsize=1)
def load_places() -> dict | None:
    """
    The gazetteer: {"entries": [[name, lat, lon, code, population]],
    "index": {key: [i]}, "buckets": {(first letter, length): [space-less keys]}}.
    """
    if not DATA_FILE.is_file():
        return None
    with gzip.open(DATA_FILE, "rt", encoding="utf-8") as handle:
        data = json.load(handle)

    buckets: dict[tuple, list] = {}
    for key in data["index"]:
        if " " not in key and len(key) >= FUZZY_MIN_LENGTH - 1:
            buckets.setdefault((key[0], len(key)), []).append(key)
    return {"entries": data["entries"], "index": data["index"], "buckets": buckets}


def fuzzy_key(key: str, places: dict) -> str | None:
    """The gazetteer name closest to a misread one ("agadii" -> "agadir"), if close enough."""
    from difflib import SequenceMatcher

    compact = key.replace(" ", "")
    if len(compact) < FUZZY_MIN_LENGTH:
        return None

    best, best_ratio = None, FUZZY_RATIO
    for length in range(len(compact) - 2, len(compact) + 3):
        for candidate in places["buckets"].get((compact[0], length), []):
            ratio = SequenceMatcher(None, compact, candidate).ratio()
            if ratio > best_ratio:
                best, best_ratio = candidate, ratio
    return best


def _important(entry) -> bool:
    _name, _lat, _lon, code, population = entry
    return population >= IMPORTANT_POPULATION or code.startswith(("PPLA", "PPLC", "ADM"))


def lookup(key: str, places: dict) -> list:
    """Entries filed under ``key``: the notable ones when the name is shared."""
    entries = [places["entries"][i] for i in places["index"].get(key, [])]
    if not entries:
        return []
    notable = [e for e in entries if _important(e)]
    if notable:
        return notable
    return entries if len(entries) <= MAX_HOMONYMS else []


def candidate_names(lines) -> dict[str, float]:
    """
    Word sequences of the title block that may be place names, with a weight:
    higher for those after "Située à" or after a map scale ("au 1/50 000").
    """
    found: dict[str, float] = {}
    for line in lines:
        text = normalize(line)
        words = text.split()
        if not words:
            continue

        # Where the strong context starts in this line, in words.
        context_from = len(words)
        match = _CONTEXT_SITUATED.search(text) or _CONTEXT_SCALE.search(text)
        if match:
            context_from = len(text[:match.start()].split())

        for i in range(len(words)):
            for n in range(1, MAX_WORDS + 1):
                group = words[i:i + n]
                if len(group) < n:
                    break
                if any(any(ch.isdigit() for ch in w) for w in group):
                    break
                if all(w in STOPWORDS for w in group):
                    continue
                key = " ".join(group)
                if len(key.replace(" ", "")) < 4:
                    continue
                weight = CONTEXT_WEIGHT if i >= context_from else 1.0
                for variant in (key, key.replace(" ", "")):
                    found[variant] = max(found.get(variant, 0.0), weight)
    return found


@lru_cache(maxsize=None)
def _to_wgs84(code: int):
    """Converter from a Lambert zone to latitude / longitude (created once)."""
    from pyproj import Transformer

    return Transformer.from_crs(code, 4326, always_xy=True)


def _distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


class ZoneVote:
    """
    Evidence for each Lambert zone, fed one line of text at a time, so the
    reading can stop as soon as the answer is clear.

    For each zone, the point (x, y) is placed on the map; a place name read
    on the plan supports the zone when one of its entries lies within
    NEAR_KM of that position.
    """

    def __init__(self, x: float, y: float):
        self.places = load_places()
        self.positions = {}
        for code in ZONES:
            lon, lat = _to_wgs84(code).transform(x, y)
            self.positions[code] = (lat, lon)
        self.support = {code: {} for code in ZONES}
        self.seen: dict[str, float] = {}

    def add_line(self, line: str):
        if self.places is None:
            return
        for key, weight in candidate_names([line]).items():
            if self.seen.get(key, 0.0) >= weight:
                continue
            self.seen[key] = weight

            entries = lookup(key, self.places)
            if not entries and weight >= CONTEXT_WEIGHT:
                # Names in the place line or after the map scale may be misread.
                close = fuzzy_key(key, self.places)
                if close:
                    entries, weight = lookup(close, self.places), FUZZY_WEIGHT
            if not entries:
                continue

            for code, (lat, lon) in self.positions.items():
                nearest = min(entries, key=lambda e: _distance_km(lat, lon, e[1], e[2]))
                km = _distance_km(lat, lon, nearest[1], nearest[2])
                if km <= NEAR_KM:
                    known = self.support[code].get(nearest[0])
                    if known is None or known["weight"] < weight:
                        self.support[code][nearest[0]] = {"name": nearest[0], "km": round(km, 1), "weight": weight}

    def scores(self) -> dict[int, float]:
        return {code: sum(item["weight"] for item in found.values()) for code, found in self.support.items()}

    def decided(self) -> bool:
        """One zone holds a strong clue (place line or map sheet name) and no other has any."""
        ranked = sorted(self.scores().values(), reverse=True)
        return ranked[0] >= CONTEXT_WEIGHT and ranked[1] == 0

    def result(self) -> dict:
        report = {"epsg": None, "label": None, "reason": "no_place", "places": [], "scores": {}}
        if self.places is None:
            report["reason"] = "no_gazetteer"
            return report

        scores = self.scores()
        report["scores"] = {str(code): round(score, 1) for code, score in scores.items()}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        (best, best_score), (_second, second_score) = ranked[0], ranked[1]
        if best_score <= 0:
            return report
        if second_score > 0 and best_score < 2 * second_score:
            report["reason"] = "ambiguous"
            return report

        names = sorted(self.support[best].values(), key=lambda item: (-item["weight"], item["km"]))
        report.update(
            epsg=best,
            label=ZONES[best],
            reason="place",
            places=[{"name": item["name"], "km": item["km"]} for item in names[:3]],
        )
        return report


PLAUSIBLE_KM = 30.0     # a real plan lies this close to some known Moroccan place
DEFAULT_EPSG = 26191


@lru_cache(maxsize=1)
def _place_coordinates():
    """Latitudes and longitudes of every gazetteer entry, in radians (numpy arrays)."""
    import numpy as np

    places = load_places()
    if places is None:
        return None
    coords = np.radians(np.asarray([[e[1], e[2]] for e in places["entries"]], dtype=np.float64))
    return coords[:, 0], coords[:, 1]


def nearest_place_km(lat: float, lon: float) -> float | None:
    """Distance from a point to the closest place of the gazetteer, in km."""
    import numpy as np

    coords = _place_coordinates()
    if coords is None:
        return None
    lats, lons = coords
    p, l = math.radians(lat), math.radians(lon)
    a = np.sin((lats - p) / 2) ** 2 + math.cos(p) * np.cos(lats) * np.sin((lons - l) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(1.0, a.min()))))


def zone_from_position(x: float, y: float) -> dict:
    """
    Fallback when no place name was read: keep the zones that put the plan
    on land in Morocco (a known place within PLAUSIBLE_KM; at sea or in the
    middle of nowhere there is none). The default zone 1 is kept whenever it
    is plausible; otherwise the plausible zone closest to a known place.

    Returns {"epsg", "label", "reason", "nearest_km"}: reason "position" when
    zone 1 had to be ruled out, "default" when zone 1 is plausible, and
    "no_plausible_zone" (epsg None) when no zone puts the plan in Morocco.
    """
    nearest = {}
    for code in ZONES:
        lon, lat = _to_wgs84(code).transform(x, y)
        distance = nearest_place_km(lat, lon)
        if distance is None:
            return {"epsg": None, "label": None, "reason": "no_gazetteer"}
        nearest[code] = round(distance, 1)

    report = {"nearest_km": {str(code): km for code, km in nearest.items()}}
    plausible = [code for code, km in nearest.items() if km <= PLAUSIBLE_KM]

    if DEFAULT_EPSG in plausible:
        report.update(epsg=DEFAULT_EPSG, label=ZONES[DEFAULT_EPSG], reason="default")
    elif plausible:
        best = min(plausible, key=lambda code: nearest[code])
        report.update(epsg=best, label=ZONES[best], reason="position")
    else:
        report.update(epsg=None, label=None, reason="no_plausible_zone")
    return report


def choose_zone(lines, x: float, y: float) -> dict:
    """
    Pick the Lambert zone that puts the point (x, y) next to the places named
    in ``lines`` (text read on the plan).

    Returns {"epsg", "label", "reason", "places", "scores"}; ``epsg`` is None
    when no named place was recognised or the evidence is not clear-cut.
    """
    vote = ZoneVote(x, y)
    for line in lines:
        vote.add_line(line)
    return vote.result()
