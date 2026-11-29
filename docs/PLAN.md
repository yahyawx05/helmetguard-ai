# Plan de réalisation · 2 jours

## Hypothèses de départ

L’équipe RSSP compte cinq membres. Le PC Windows de Yahya, avec 32 Go de RAM, SSD de 1 To et fibre, sert de machine centrale. Le premier test et la démonstration visent le CPU avec un fichier vidéo réel. Si le terminal `nvidia-smi` détecte une carte et que le test PyTorch valide CUDA, Yahya compare le résultat GPU. Une webcam, Colab et Kaggle peuvent servir aux essais complémentaires. Le planning réserve six heures par jour et par personne, soit 60 heures-personnes. Deux heures supplémentaires par jour et par personne restent disponibles selon votre emploi du temps.

## Répartition et branches

| Membre | Responsable de | Branche |
| --- | --- | --- |
| Ali Saba | Architecture, contrats, dépôt GitHub, Docker, intégration et seuils d’alerte en binôme avec Yahya et Soufiane | `ali/integration` |
| Yahya Rtiby | Moteur vidéo, modèles, association, suivi, réglages CPU/GPU, installation et benchmark sur sa machine | `yahya/vision` |
| Soufiane Laghzaoui | FastAPI, cycle des sessions, WebSocket, MJPEG, SQLite et règle de confirmation | `soufiane/backend` |
| Ilyas Zaouia | Tableau de bord, flux, graphiques, historique, contrôle et panneau de sensibilisation | `ilyas/dashboard` |
| Hiba Azendour | Provenance des clips, annotations, métriques, rapport de tests et synthèse académique | `hiba/evaluation` |

Ali crée le dépôt d’équipe `helmetguard-ai` et pousse le code de départ sur `main`. Chaque membre tire sa branche de `main`. Les PR sont courtes. Le propriétaire du lot présente la commande de vérification et sa preuve. Ali et le propriétaire du lot voisin relisent dès qu'un contrat partagé change. Dossiers `ai/`, `backend/`, `frontend/`, `scripts/`, `tests/`, `docs/`, `models/` et `samples/`. Les poids, vidéos, sorties de test volumineuses et bases restent sur les machines.

## Jour 1 · Démontrer le flux complet avant H6

| Heure | Ali | Yahya | Soufiane | Ilyas | Hiba |
| --- | --- | --- | --- | --- | --- |
| H0 à H1 | Dépôt, branches, contrat API, ports et règles d’intégration | Python, CPU, poids et première lecture | Santé, modèle d’événement et DB | Pages, états et contrat visuel | Droits et sélection de deux clips, références à conserver |
| H1 à H2 | Installation native sur PC central, lancement Compose en parallèle | Tester les deux poids principaux sur un court extrait, tester l’association | Import vidéo, cycle de session et stockage | Import, actions et états de chargement à partir du contrat | Vérifier les deux classes visuellement et relever les repères temporels |
| H2 à H3 | Choisir les poids et réglages avec Yahya, figer les contrats | Valider petites boîtes, personnes voisines et têtes occultées | Tester confirmation et unicité SQLite | Connecter REST, état LIVE et WebSocket | Commencer les annotations d’une vidéo distincte |
| H3 à H4 | Intégration moteur–API et mise à jour du README | Sortir un flux avec IDs et trois couleurs | Brancher le JPEG et contrôler les erreurs | Afficher le MJPEG, les mesures et le panneau automatique | Revue sur 5 à 10 images, journal des erreurs |
| H4 à H5 | Fusionner et isoler les problèmes de dépendances | Chronométrer CPU et relire la classe casque | Tester arrêt, reset, alertes et reconnexion | Brancher graphiques et historique réels | Observer T01 à T08 sur sources réelles |
| H5 à H6 | Valider un parcours complet sur PC central | Fixer paramètres, conserver rapport JSON | Vérifier la persistance après relance | Vérifier l’alerte et l’affichage mobile | Consigner les preuves d’intégration et les cas à corriger |

Point de dix minutes toutes les deux heures. Si un clip déclenche des verdicts incertains, refaire un essai sur une prise plus proche à H2. Si Docker bloque, effectuer l’intégration native sur le PC de Yahya. Si YOLO11s manque les têtes visibles, comparer YOLO11m sur le même extrait et conserver les résultats par mode. Une alerte exige trois observations explicites. Même en mode de secours, conserver les calculs IA réels.

**Validation H6.** Ouvrir la page sur le PC central, importer une vidéo réelle et observer une boîte et un compteur évoluer. Confirmer sur un deuxième extrait autorisé qu’une tête sans casque produit une alerte, que le panneau s’active et que l’événement apparaît dans l’historique.

## Jour 2 · Valider, mesurer et préparer le jury

| Heure | Ali | Yahya | Soufiane | Ilyas | Hiba |
| --- | --- | --- | --- | --- | --- |
| H0 à H1 | Repartir du clone propre et lancer Compose | Corriger l’association si un cas réaliste l’exige | Corriger les erreurs de sessions et déduplication | Corriger les états vides et la navigation | Verrouiller l’échantillon d’évaluation |
| H1 à H2 | Vérifier le déploiement natif et le conteneur | Comparer 512/640 et stride 2/3 sur le même clip | Vérifier WS, MJPEG et historique après redémarrage | Vérifier le mobile et chronométrer le panneau | Calculer Precision, Recall, F1 et le support par classe |
| H2 à H3 | Intégrer la dernière version démo et poser le tag | Lancer la tenue de 15 minutes et relever les mesures | Vérifier erreurs d’import et concurrence | Figer la scène dashboard et le script UI | Observer T01–T12 et documenter les écarts |
| H3 à H4 | Rassembler les preuves, figer le README | Expliquer limites et fragmentation des IDs | Compléter Swagger et le contrat | Captures sur source autorisée | Tableau des métriques et limites |
| H4 à H5 | Préparer l’architecture et le passage DevOps | Préparer démonstration du suivi | Préparer démonstration de l’alerte et de la DB | Construire le support et enregistrer la démo de secours | Relire et mettre en forme le rapport académique |
| H5 à H6 | Répétition sur PC central et livraison | Rejouer les clips sur version finale | Rejouer start, stop et reset | Rejouer la navigation et le panneau | Réviser résultats, crédits et cohérence du dossier |

Les créneaux H6 à H8 servent aux corrections, au GPU ou à la webcam si l’équipe a déjà validé le chemin vidéo principal. Les objectifs indicatifs sont 10–15 FPS CPU, 25 FPS GPU si le matériel suit, précision ≥ 85 %, rappel ≥ 80 %, 15 minutes continues et affichage d’une alerte en moins d’une seconde après confirmation. Le rapport final indique toutes les valeurs observées, l’échantillon, le profil machine et les écarts par rapport aux objectifs.

## Premiers lots et preuves

Les commandes s’exécutent depuis la racine. Les fichiers de départ sont dans l’archive. Les preuves conditionnent la validation sur vos machines.

| Membre · durée | Action et commande | Preuve et premier commit |
| --- | --- | --- |
| Ali · 60 min | Créer le dépôt et importer la base. `git init -b main`, `git add .`, `git commit -m "chore: initialize HelmetGuard AI"`. Après création du dépôt d’équipe, ajouter son URL comme `origin`, puis `git push -u origin main`. Lire `docs/API.md`, copier `.env.example` et vérifier `docker compose config --quiet` | `git status`, URL d’équipe, compose valide. Branche de travail `git switch -c ali/integration`. Premier commit `chore: validate Windows and Compose setup` |
| Yahya · 90 min | Télécharger les poids via `python scripts/get_assets.py --sample saigon`. Faire `python -m scripts.probe samples/saigon.webm --max-frames 120 --output outputs/first-run.mp4`. Lancer `nvidia-smi` si le GPU est présumé NVIDIA | Version Python, empreinte poids, modèle et classes, fichier JSON, vidéo de contrôle. Branche `yahya/vision`. Commit `feat: validate rider and helmet pipeline` |
| Soufiane · 90 min | Voir `backend/main.py`, `session.py`, `temporal.py` et `store.py`. Démarrer Uvicorn et faire `python -m pytest -q`. Depuis un second terminal `curl http://127.0.0.1:8000/health` et `curl http://127.0.0.1:8000/api/stats` | Sorties HTTP/pytest, alerte unique, DB lisible après relance. Branche `soufiane/backend`. Commit `test: verify session and alert persistence` |
| Ilyas · 90 min | Voir `frontend/index.html`, `style.css`, `app.js`. Lancer Uvicorn, ouvrir `http://127.0.0.1:8000`. Observer `/ws/live` dans les outils du navigateur et vérifier le flux au changement de source | Captures desktop/mobile, état LIVE et message lié à une alerte réelle. Branche `ilyas/dashboard`. Commit `feat: validate live dashboard states` |
| Hiba · 90 min | Consigner dans `docs/RESSOURCES.md` l’origine, les droits, les durées et les timestamps. Préparer `outputs/annotations.csv` et `outputs/frames.txt` selon le [protocole](VALIDATION.md) | Deux clips adaptés aux classes, échantillon indépendant, identifiants d’images et cas d’occultation. Branche `hiba/evaluation`. Commit `docs: record validation clips and sampling plan` |

Sur PowerShell, utilisez l’interpréteur `& $py` du README à la place de `python` si l’environnement virtuel reste inactif, et `curl.exe` si `curl` désigne un alias PowerShell. Un résultat attendu manquant reste à valider. Les erreurs de poids, de port et de webcam sont documentées dans le README.

## Tableau d’avancement à compléter

| Membre | Tâche | Priorité | Statut | Dépendance | Preuve | Temps restant |
| --- | --- | --- | --- | --- | --- | --- |
| Ali | Premier clone propre et lancement natif ou Compose | P0 | À faire | Accès GitHub et PC central | `/health`, journal Compose | 60 min |
| Yahya | Deux classes sur extraits réels et mesure CPU | P0 | À valider | Poids vérifiés et clips | Sortie de `scripts.probe` | 90 min |
| Soufiane | Cycle de session, SQLite et WS sur PC central | P0 | À valider | Contrat commun | Tests et historique | 90 min |
| Ilyas | Dashboard réel et panneau sur PC central | P0 | À valider | WS et MJPEG | Capture ou enregistrement | 90 min |
| Hiba | Références, annotations et protocole avant les mesures | P0 | À faire | Clips autorisés | CSV et feuillets d’annotation | 90 min |

Statuts du suivi d’équipe. À faire, En cours, Bloqué, À valider, Terminé.
