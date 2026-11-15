# cadastria

Géoréférencement automatique de plans cadastraux marocains scannés : on glisse un plan dans une page web, il est analysé sur l'ordinateur, puis placé sur la carte.

## Lancer la plateforme

La plateforme tourne sur votre ordinateur. Elle s'utilise dans le navigateur, mais n'est accessible que depuis ce PC (adresse http://127.0.0.1:8000).

### Au quotidien (PC déjà installé)

1. Ouvrir le dossier du projet dans l'Explorateur de fichiers Windows.
2. Double-cliquer sur **`lancer_cadastria.bat`**.
3. Une fenêtre noire s'ouvre : c'est la plateforme qui tourne. **La laisser ouverte** pendant toute l'utilisation (on peut la réduire).
4. La page s'ouvre toute seule dans le navigateur.
5. Attendre qu'en haut à droite de la page s'affiche **« Lecture des nombres : prête »** (une vingtaine de secondes).
6. Glisser un plan (PDF, PNG, JPG ou TIFF) dans le grand cadre, ou cliquer dessus pour choisir le fichier.

Le tout premier double-clic installe d'abord ce qu'il faut (plusieurs minutes, voir « Première installation » plus bas) ; ensuite, la plateforme démarre en quelques secondes.

**Pour arrêter** : fermer la fenêtre noire. La page du navigateur ne répond plus ensuite, c'est normal.

**Page fermée par erreur** (fenêtre noire toujours ouverte) : rouvrir http://127.0.0.1:8000 dans le navigateur.

**Raccourci sur le Bureau** (facultatif) : clic droit sur `lancer_cadastria.bat` → « Afficher d'autres options » → « Envoyer vers » → « Bureau (créer un raccourci) ». Le raccourci se lance ensuite comme le fichier.

### Depuis un terminal (autre façon)

Ouvrir un terminal dans le dossier du projet (dans l'Explorateur : clic droit dans le dossier → « Ouvrir dans le Terminal »), puis :

```powershell
.\lancer_cadastria.bat
```

`Ctrl+C` arrête la plateforme. Options utiles :

- `--port 8010` : utiliser un autre port si le 8000 est pris, par exemple `.\lancer_cadastria.bat --port 8010` ;
- `--no-reader` : démarrer sans la lecture automatique des nombres (démarrage plus rapide, nombres saisis à la main).

Une fois l'installation faite, on peut aussi lancer directement le Python du projet : `.venv\Scripts\python scripts\run_platform.py --open` (mêmes options ; sans `--open`, ouvrir soi-même http://127.0.0.1:8000).

### Première installation sur un autre ordinateur (Windows)

À faire une seule fois par ordinateur.

1. **Installer Python 3.13 (64 bits)** depuis https://www.python.org/downloads/windows/ : choisir une version 3.13, « Windows installer (64-bit) ». Pendant l'installation, cocher **« Add python.exe to PATH »**. Le lanceur demande exactement Python 3.13, la version avec laquelle toutes les bibliothèques ont été testées ; elle peut cohabiter avec une autre version de Python.
2. **Récupérer le code.** Le dépôt GitHub est privé : il faut y avoir accès. Soit avec Git :

   ```bash
   git clone https://github.com/KarimFahdi/cadastria-plateform.git
   ```

   soit sur la page GitHub du dépôt : bouton « Code » → « Download ZIP », puis décompresser.

   Placer le dossier à un endroit dont le chemin est court, par exemple `C:\Users\<nom>\cadastria` : le chemin du dossier du projet doit faire **90 caractères au plus**, car certaines bibliothèques rangent leurs fichiers très profondément et Windows refuse les chemins de plus de 260 caractères. Éviter aussi un dossier synchronisé par OneDrive, qui enverrait dans le cloud tout le dossier `.venv` (voir ci-dessous).
3. **Double-cliquer sur `lancer_cadastria.bat`, avec internet.** Le premier lancement prépare tout seul le dossier `.venv` du projet : un Python à part, avec les bibliothèques de `requirements.txt` (environ 1,3 Go, plusieurs minutes). La plateforme démarre ensuite, et PaddleOCR télécharge ses deux modèles de lecture (quelques dizaines de Mo) dans le dossier `.paddlex` de l'utilisateur.

Les lancements suivants démarrent directement, et la lecture des nombres fonctionne sans internet.

Le dossier `.venv` est propre à chaque ordinateur : il n'est pas versionné et ne touche pas aux autres installations de Python. Pour tout réinstaller : supprimer le dossier `.venv`, puis relancer.

### Mettre à jour

Si le code a été récupéré avec Git, dans un terminal ouvert dans le dossier du projet :

```bash
git pull
```

puis relancer la plateforme. Si la mise à jour change `requirements.txt`, le lanceur installe de lui-même ce qui manque.

### En cas de problème

| Ce que vous voyez | Que faire |
|---|---|
| « CadastrIA a besoin de Python 3.13 en version 64 bits » | Installer Python 3.13 (64 bits) en cochant « Add python.exe to PATH », puis relancer. |
| « Le chemin du dossier du projet est trop long pour Windows » | Déplacer le dossier du projet plus près de la racine, par exemple `C:\Users\<nom>\cadastria`, puis relancer. |
| « L'installation des bibliothèques n'a pas abouti » | Vérifier la connexion internet et la place libre sur le disque (environ 3 Go), puis relancer : l'installation reprend où elle s'était arrêtée. Si l'erreur revient, supprimer le dossier `.venv` et relancer. |
| « Le port 8000 est déjà utilisé » | La plateforme tourne sans doute déjà : ouvrir http://127.0.0.1:8000. Sinon, depuis un terminal : `.\lancer_cadastria.bat --port 8010`. |
| « Lecture des nombres : indisponible » en haut à droite | PaddleOCR n'a pas pu démarrer : les nombres se saisissent à la main. Internet est nécessaire au tout premier lancement, pour télécharger les modèles. Supprimer le dossier `.venv` puis relancer réinstalle tout. |
| La carte reste vide ou grise | La carte et ses fonds demandent internet. Les fichiers (GeoTIFF, points de calage) restent téléchargeables. |
| Un message d'erreur, puis « La plateforme ne s'est pas lancee » | Lire le message au-dessus dans la fenêtre noire ; il indique en général le paquet manquant ou le port en cause. |

## Utiliser la plateforme

1. **Analyse** : rendu de la page, détection du cadre et des graduations, lecture des nombres par PaddleOCR (sur l'ordinateur, gratuit).
   - Le cadre est recalé sur ses traits imprimés, y compris quand le scan est légèrement tourné ou n'occupe qu'une partie de la page du PDF.
   - Les textes proches du cadre qui ne sont pas des coordonnées (référence de mappe comme « 32-6-39-A », numéro de titre, heure de signature) sont ignorés.
2. **Calage** : une droite par axe à travers toutes les graduations lues. Un nombre mal lu ressort comme un écart et est écarté ; si le calage est sûr, il est lancé tout seul, sinon l'écran de vérification s'ouvre.
   - Au géoréférencement, la plateforme cherche ensuite les croisillons « + » imprimés aux nœuds de la grille. Ce sont des points de calage exacts : ils servent à affiner le calage (modèle affine, homographie ou polynôme de degré 2 pour une feuille déformée), mais seulement si cela améliore la précision.
   - La précision est contrôlée sur ces croisillons : chacun est retiré à tour de rôle, le calage est refait sans lui, et l'écart à sa position est mesuré. Le résultat affiche cet écart (« Contrôle sur les croisillons »).
3. **Vérification** : chaque graduation est montrée avec son extrait du plan et son nombre, modifiable. Si le cadre ou les graduations ne sont pas trouvés, on place des points à la main sur le plan et on saisit leurs coordonnées.
4. **Résultat** : le plan superposé à la carte, le lieu trouvé (pour repérer une mauvaise zone Lambert), et les téléchargements.
   - Plan cadastral : par défaut le **plan complet**, noir et blanc comme sur la feuille, à 70 % d'opacité ; ou ses traits seuls (papier transparent). Le curseur règle l'opacité dans les deux cas.
   - Fond de carte : la vignette en bas à gauche de la carte, comme dans Google Maps. Un clic bascule entre photo satellite et plan ; au survol, les trois fonds sont proposés : **Google satellite hybride** (photo + routes et noms, par défaut), plan OpenStreetMap, satellite Esri.
   - « Corriger les nombres » rouvre l'écran de vérification. Tant que le géoréférencement n'est pas relancé, « Annuler les corrections » (ou « Retour au résultat » en haut) revient au résultat sans rien changer.

**Aucun plan n'est conservé.** Un plan et tous ses fichiers sont effacés de l'ordinateur dès que vous cliquez sur « Nouveau plan » (ou sur le nom CadastrIA en haut à gauche), et ceux restés ouverts sont effacés au lancement suivant de la plateforme. Téléchargez donc le GeoTIFF et les points de calage avant de passer au plan suivant.

### Fichiers produits

Le temps du traitement, dans `outputs/platform/<identifiant>/` :

- `<nom>_georef_epsg<code>.tif` : plan redressé, nord en haut, dans la zone Lambert choisie ;
- `<nom>_points_calage_epsg<code>.geojson` : points de calage, au même format que l'export existant (les croisillons mesurés quand ils ont servi au calage, sinon les intersections des graduations) ;
- `overlay_epsg<code>.png` : traits du plan sur fond transparent, affichés sur la carte ;
- `overlay_full_epsg<code>.png` : la feuille entière avec son papier blanc, pour l'affichage « plan complet ».

### Zones Lambert

Zone 1 Nord Maroc (EPSG:26191), zone 2 Sud Maroc (26192), zone 3 Sahara Nord (26194), zone 4 Sahara Sud (26195).

Les quatre zones réutilisent les mêmes plages de nombres : les X et Y d'un plan ne suffisent pas à dire dans quelle zone il est. La zone est donc choisie d'après **le lieu écrit sur le plan** :

1. le cartouche (au-dessus et au-dessous du cadre) est lu par PaddleOCR : « Située à : … », « Carte topographique au 1/50 000 Agadir », etc. ;
2. les noms lus sont cherchés dans un annuaire des localités du Maroc et du Sahara, tiré de [GeoNames](https://www.geonames.org) (licence CC BY 4.0), rangé dans `src/cadastria/data/places_morocco.json.gz` et utilisé sans internet ;
3. pour chaque zone, la plateforme calcule où tomberait le plan, et garde la zone qui le place à côté de ces lieux (moins de 60 km). Les mauvaises zones tombent à des centaines de kilomètres : pour un plan d'Agadir, la zone 2 le place à une dizaine de kilomètres de la ville, la zone 1 à près de 400 km.

Si aucun lieu n'est reconnu, la plateforme écarte les zones qui placeraient le plan en mer ou loin de toute localité de l'annuaire (plus de 30 km), et garde la zone 1 si elle reste plausible.

La zone est toujours décidée **avant** le calage : le plan n'est calé et affiché qu'une seule fois, au bon endroit. L'écran de vérification et le résultat indiquent d'où vient la zone. Après l'affichage, la page vérifie encore le lieu auprès d'OpenStreetMap ; en cas de doute, elle propose les autres zones, sans rien changer d'elle-même.

Pour reconstruire l'annuaire à partir d'une version plus récente de GeoNames : télécharger `MA.zip` et `EH.zip` sur https://download.geonames.org/export/dump/, puis lancer `python scripts/build_places.py MA.zip EH.zip`.

### Confidentialité et internet

Les plans cadastraux sont des données confidentielles : aucun n'est versionné (`outputs/` et `data/examples/` sont ignorés par git). Les plans déposés ne quittent pas l'ordinateur et ne sont pas conservés après usage (voir plus haut).

La carte, ses fonds et la recherche du lieu demandent une connexion internet :

- les fonds de carte sont chargés depuis Google, OpenStreetMap ou Esri, qui voient donc quelle zone est affichée (pas le plan lui-même) ;
- seules la latitude et la longitude du centre du plan sont envoyées au service de recherche de lieux d'OpenStreetMap.

Le fond Google utilise la même adresse que la couche « Google Satellite Hybrid » de QGIS. Google n'autorise officiellement ses images que via ses API (clé et compte de facturation) : à revoir avant toute mise en ligne publique.

### Code

- `lancer_cadastria.bat` : lanceur Windows (double-clic) ; prépare le dossier `.venv` au premier lancement.
- `scripts/check_folder.py` : vérifications du lanceur avant l'installation (longueur du chemin, place libre).
- `scripts/run_platform.py` : démarrage de la plateforme en ligne de commande.
- `src/cadastria/georef_axes.py` : calage par axe et par points manuels.
- `src/cadastria/georef_crosses.py` : recherche des croisillons imprimés, affinage et contrôle du calage.
- `src/cadastria/places.py` : choix de la zone Lambert d'après les lieux écrits sur le plan (annuaire GeoNames).
- `src/cadastria/detection/frame_refine.py` : recalage des bords du cadre sur les traits imprimés.
- `src/cadastria/georef_export.py` : GeoTIFF redressé et image pour la carte.
- `src/cadastria/ocr/paddle_reader.py` : lecture des nombres avec PaddleOCR.
- `src/cadastria/webapp/` : analyse, serveur local et page web.

Le serveur est écrit avec la bibliothèque standard de Python : la page web n'ajoute aucun paquet à `requirements.txt`.

## Pipeline en ligne de commande

`python scripts/run_pipeline.py chemin/du/plan.pdf` lance l'ancien enchaînement (lecture des nombres par un serveur Qwen sur Colab, adresse dans `GRADIO_URL`).
