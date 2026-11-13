# cadastria

Géoréférencement automatique de plans cadastraux marocains scannés.

## Plateforme locale

On glisse un plan (PDF, PNG, JPG ou TIFF) dans la page ; le plan est analysé sur l'ordinateur, puis placé sur la carte.

Sous Windows, double-cliquer sur `lancer_cadastria.bat` : la plateforme démarre et la page s'ouvre dans le navigateur. Fermer la fenêtre noire arrête la plateforme.

Ou, depuis un terminal ouvert dans le dossier du projet :

```bash
python scripts/run_platform.py --open
```

Sans `--open`, ouvrir soi-même http://127.0.0.1:8000 dans le navigateur. Autres options : `--port 8080` pour changer de port, `--no-reader` pour démarrer sans la lecture automatique des nombres (saisie à la main).

Au démarrage, la lecture des nombres met une vingtaine de secondes à se charger ; la page l'indique en haut à droite.

Les plans cadastraux sont des données confidentielles : aucun n'est versionné. Les plans déposés et leurs résultats restent dans `outputs/`, ignoré par git, comme `data/examples/`.

Dépendances : celles de `requirements.txt`. La page web n'ajoute aucun paquet (serveur écrit avec la bibliothèque standard de Python). Au premier lancement, PaddleOCR télécharge ses deux modèles légers (PP-OCRv5 mobile, quelques dizaines de Mo) dans `~/.paddlex`.

### Ce que fait la plateforme

1. **Analyse** : rendu de la page, détection du cadre et des graduations, lecture des nombres par PaddleOCR (local, gratuit).
2. **Calage** : une droite par axe à travers toutes les graduations lues. Un nombre mal lu ressort comme un écart et est écarté ; si le calage est sûr, il est lancé tout seul, sinon l'écran de vérification s'ouvre.
3. **Vérification** : chaque graduation est montrée avec son extrait du plan et son nombre, modifiable. Si le cadre ou les graduations ne sont pas trouvés, on place des points à la main sur le plan et on saisit leurs coordonnées.
4. **Résultat** : le plan superposé à la carte, le lieu trouvé (pour repérer une mauvaise zone Lambert), et les téléchargements. Sur la carte, le plan s'affiche au choix en traits seuls (papier transparent) ou en entier, noir et blanc comme sur la feuille ; un curseur règle son opacité dans les deux cas.

### Fichiers produits

Dans `outputs/platform/<identifiant>/` :

- `<nom>_georef_epsg<code>.tif` : plan redressé, nord en haut, dans la zone Lambert choisie ;
- `<nom>_points_calage_epsg<code>.geojson` : points de calage, au même format que l'export existant ;
- `overlay_epsg<code>.png` : traits du plan sur fond transparent, affichés sur la carte ;
- `overlay_full_epsg<code>.png` : la feuille entière avec son papier blanc, pour l'affichage « plan complet ».

### Zones Lambert

Zone 1 Nord Maroc (EPSG:26191, par défaut), zone 2 Sud Maroc (26192), zone 3 Sahara Nord (26194), zone 4 Sahara Sud (26195). Si le plan tombe en mer ou hors du Maroc avec la zone choisie, la page le signale et propose les zones plausibles.

La carte, les fonds de plan et la recherche du lieu demandent une connexion internet ; seules la latitude et la longitude du centre du plan sont envoyées au service de recherche de lieux d'OpenStreetMap.

### Code

- `src/cadastria/georef_axes.py` : calage par axe et par points manuels.
- `src/cadastria/georef_export.py` : GeoTIFF redressé et image pour la carte.
- `src/cadastria/ocr/paddle_reader.py` : lecture des nombres avec PaddleOCR.
- `src/cadastria/webapp/` : analyse, serveur local et page web.

## Pipeline en ligne de commande

`python scripts/run_pipeline.py chemin/du/plan.pdf` lance l'ancien enchaînement (lecture des nombres par un serveur Qwen sur Colab, adresse dans `GRADIO_URL`).
