# HelmetGuard AI

Projet RSSP · ENSA Marrakech

**Système Smart City d’alerte et de sensibilisation au port du casque pour motards.** L’application lit une vidéo locale, annote le flux pendant l’inférence, met à jour le tableau de bord et conserve les alertes confirmées dans SQLite.

## Démarrage sur Windows

Depuis PowerShell, dans le dossier contenant ce README. Installez Python 3.12 x64 et Git au préalable. Le mode CPU suffit pour le premier essai.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-dev.txt
& $py -m pip check
& $py scripts/get_assets.py --sample saigon
& $py -m pytest -q
& $py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Démarrage sur Ubuntu

Depuis la racine du projet. Sur une installation minimale, installez aussi `python3.12-venv`, `libgl1` et `libglib2.0-0` via le gestionnaire de paquets, si nécessaires. Ubuntu 24.04 fournit Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/get_assets.py --sample saigon
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

1. Ouvrez [le tableau de bord](http://127.0.0.1:8000), sélectionnez `samples/saigon.webm` et cliquez sur **Démarrer**. La vidéo présente surtout des motards casqués.
2. Lancez un deuxième essai avec un extrait où la tête et la moto d’un conducteur sans casque sont visibles. Voir les [sources des vidéos](docs/RESSOURCES.md).
3. Vérifiez les événements via [Swagger](http://127.0.0.1:8000/docs) et les états via [l’état du service](http://127.0.0.1:8000/health).
4. L’arrêt conserve les statistiques et la dernière image. La réinitialisation efface la session affichée et conserve son historique SQLite. Les fichiers importés sont temporaires.

## Docker Compose sur le PC de Yahya

Téléchargez les poids sur l’hôte avec le script du projet. Copiez `.env.example` vers `.env` avant de lancer Compose. Sur PowerShell, utilisez `Copy-Item .env.example .env`. Sous Ubuntu, utilisez `cp .env.example .env`.

```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps
docker compose logs helmetguard
```

Le dashboard utilise le port local 8000. Le volume `helmetguard-data` contient SQLite. Pour arrêter les services en conservant l’historique, exécutez `docker compose down`. En cas de blocage Docker, reprenez les commandes Windows et conservez la même vidéo et les mêmes seuils.

## Réglages

| Variable | Par défaut | Usage |
| --- | --- | --- |
| `HG_MODEL` | `models/helmet-small.pt` | Modèle routier YOLO11s |
| `HG_RIDER_MODEL` | `models/rider-nano.pt` | YOLO11n COCO. Une valeur vide active le mode de secours qui suit les zones de tête |
| `HG_DEVICE` | `cpu` | `0` pour une carte CUDA validée avec une installation PyTorch correspondante |
| `HG_IMGSZ` | `640` | Taille d’inférence du modèle casque. Comparer 512 et 640 si le débit est insuffisant |
| `HG_STRIDE` | `3` | Analyse une image source sur trois. `1` analyse toutes les images |
| `HG_THRESHOLD` | `0.45` | Seuil appliqué à la classe casque |
| `HG_CONFIRM_FRAMES` | `3` | Images traitées consécutives au minimum pour confirmer |
| `HG_AWARENESS_SECONDS` | `8` | Durée du panneau d’alerte |
| `HG_TORCH_THREADS` | `4` | Threads de calcul PyTorch en CPU |
| `HG_UPLOAD_MB` | `150` | Taille autorisée du fichier vidéo importé en Mio |
| `HG_CAMERA` | vide | `0` active le bouton Webcam pour une caméra locale accessible par le serveur |

Pour appliquer les valeurs du fichier `.env` en mode natif, ajoutez `--env-file .env` à la commande Uvicorn. Pour un essai caméra, privilégiez le lancement natif sur la machine qui possède la webcam. Le port du service local doit être libre. Si le téléchargement est bloqué, téléchargez les mêmes fichiers via les liens de [ressources](docs/RESSOURCES.md) et utilisez les noms attendus. Vérifiez les sommes SHA-256 avec `python scripts/get_assets.py` ou `Get-FileHash`.

## Mesurer

```bash
python -m scripts.probe samples/saigon.webm --max-frames 120 --output outputs/saigon.mp4
python -m scripts.evaluate outputs/annotations.csv outputs/saigon.csv --frames outputs/frames.txt --iou 0.50
```

Le premier script fournit une vidéo annotée de contrôle, un CSV de détections par image et un rapport JSON. Le deuxième requiert les boîtes annotées par Hiba et les indices des images de validation. La vidéo annotée sert à relire les erreurs. Lors de la soutenance, importez la vidéo source afin que le modèle recalcule les résultats devant le jury.

### Documentation

- [Plan d’équipe et jalons](docs/PLAN.md)
- [Architecture et contrat d’interface](docs/API.md)
- [Sources, poids et licences](docs/RESSOURCES.md)
- [Protocole de validation et soutenance](docs/VALIDATION.md)
- [Résultats vérifiés sur les premiers essais](docs/ESSAIS.md)

Code de départ sous AGPL-3.0. Poids et extraits téléchargés séparément avec leur provenance. [Licence Ultralytics](https://www.ultralytics.com/license)
