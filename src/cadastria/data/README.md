# Données

`places_morocco.json.gz` : localités et divisions administratives du Maroc et du Sahara (classes GeoNames P et A), avec leurs noms en écriture latine et leurs coordonnées WGS 84. La plateforme s'en sert pour choisir la zone Lambert d'un plan d'après le lieu écrit dessus (voir `src/cadastria/places.py`).

Source : [GeoNames](https://www.geonames.org), fichiers `MA.zip` et `EH.zip`, sous licence [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Le fichier est produit par `scripts/build_places.py`.
