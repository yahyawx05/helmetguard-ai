# Validation et soutenance

## Protocole IA et performance

Hiba choisit un clip de validation distinct des clips de réglage et vérifie la présence des deux classes. Elle sélectionne 30 à 50 images espacées, incluant scènes vides, passages de face et de dos, plusieurs motards et occultations. Consigner la provenance, l’intervalle, la résolution, les tailles et le nombre d’instances par classe. Choisir les images avant de comparer les sorties. Si la provenance de l’entraînement du modèle tiers reste inconnue, noter que l’indépendance vis-à-vis de son entraînement n’est pas démontrée.

Annoter les boîtes de personnes correspondant aux sorties du mode complet. Une ligne par motard visible et classable. L’index est celui de la vidéo initiale, à partir de zéro. Le champ `class` vaut `helmet` ou `no_helmet`. Laisser les trames sans objet dans la liste des indices. Noter les trames ambiguës dans un journal et les exclure du calcul supervisé par classe si aucune annotation fiable n’est possible. Les tester séparément pour le comportement indéterminé. Exporter `frame,class,x1,y1,x2,y2` avec coordonnées en pixels et un fichier `frames.txt` listant exactement les indices évalués.

```bash
python -m scripts.probe samples/validation.mp4 --stride 1 --max-frames 600 --output outputs/validation.mp4
python -m scripts.evaluate outputs/annotations.csv outputs/validation.csv --frames outputs/frames.txt --iou 0.50
```

Augmenter `--max-frames` si une image annotée en dépasse la limite. L’appariement est un à un, par classe, à IoU ≥ 0,50. Une erreur de classe est un faux positif pour la classe prédite et un faux négatif pour la classe réelle. Le rapport expose précision, rappel, F1, TP, FP, FN et support. Pour la validation d’alertes, faire une deuxième comparaison au niveau des suivis et compter les alertes manquées, fausses ou dupliquées.

Mesurer sur le même fichier, les mêmes frames et le même nombre de threads. Comparer 512 et 640 puis comparer les variantes seulement si utile. Consigner les FPS, les latences médiane et p95 à chaud, le temps du premier traitement, le délai de confirmation et le délai d’affichage avec accusé du navigateur. Distinguer les mesures hors ligne du débit dans l’interface. Pour l’endurance, utiliser une source continue de 15 minutes ou un montage local répété de clips autorisés, à cadence réelle. Les répétitions servent à éprouver le système et se documentent comme telles.

## Scénarios de validation

| Test | Procédure | Attendu | Preuve à garder |
| --- | --- | --- | --- |
| T01 · Casque | Vidéo de Saïgon, regarder notamment à partir de 23 s selon la résolution du test | Boîte verte et compteur casque | Timestamp, capture et snapshot |
| T02 · Sans casque | Utiliser un extrait autorisé avec une tête nue et une moto visibles | Boîte rouge et alerte si confirmée | Timestamp, snapshot et alerte SQLite |
| T03 · Plusieurs motards | Choisir un passage de trafic dense | Pistes distinctes, statut orange si association ambiguë | Capture, IDs et limites observées |
| T04 · Incertitude | Occultation ou tête peu visible | Pas d’alerte sur la seule absence d’une détection de casque | Images consécutives et compteurs |
| T05 · Confirmation | Comparer trois images traitées successives | Alerte à la troisième observation admissible pour la même piste | Test et `confirmation_ms` |
| T06 · Dédoublonnage | Suivre une piste rouge sur plusieurs images | Un événement par session et ID | Réponse API et enregistrement SQLite |
| T07 · Dashboard | Observer WS et MJPEG pendant l’inférence | Compteurs, vidéo et graphiques évoluent | Capture et trame WS |
| T08 · Sensibilisation | Déclencher une alerte vraie, attendre 8 s | Message d’alerte puis retour au message préventif | Enregistrement et délai |
| T09 · Sessions | Démarrer, arrêter, réinitialiser puis recommencer | Cycle cohérent, nouveaux ID de session, historique conservé | Captures ou résultats API |
| T10 · Source invalide | Importer un texte, puis un fichier illisible portant une extension vidéo | HTTP 415, puis état erreur lisible | Réponses et message UI |
| T11 · Historique | Relancer FastAPI ou arrêter puis redémarrer Compose | L’événement est conservé | Même UUID avant et après |
| T12 · Performances | Traiter 15 minutes d’affilée sur le PC central | Débit et latences relevés, service disponible | Journal horodaté et profil machine |

Pour chaque ligne du rapport d’équipe, écrire le résultat observé, son statut, la configuration, la preuve et les limites. Les tests automatisés de session utilisent un détecteur déterministe avec des images artificielles, pour vérifier les règles et routes. Les essais bout en bout avec des poids chargés et des extraits originaux vérifient la chaîne IA.

## Démonstration proposée · environ 5 minutes

| Durée | Qui | Ce que voit le jury |
| --- | --- | --- |
| 0:00–0:40 | Ali | Problème de sécurité routière, architecture locale, démarrage du dashboard |
| 0:40–1:25 | Yahya | Import d’un court extrait réel, suivi, association avec la moto et trois couleurs |
| 1:25–2:10 | Ilyas | Compteurs qui évoluent, taux et gestion des indéterminés |
| 2:10–3:00 | Soufiane | Extrait sans casque, alerte, panneau, historique après reset |
| 3:00–4:00 | Hiba | Échantillon, Precision/Recall/F1, FPS et principales erreurs |
| 4:00–5:00 | Ali et équipe | Reproductibilité, limites et questions |

Pour rendre le scénario fluide, préparer localement le clip de Saïgon et un extrait court distinct pour l’alerte. Les deux sont chargés comme fichiers sources au moment de la démonstration. Un enregistrement de secours doit montrer le parcours réel effectué au préalable. Montrer une seule performance chiffrée par écran, avec la configuration et sa portée.

### Support de soutenance

1. Sujet et périmètre de sensibilisation.
2. Vue du pipeline et architecture logicielle.
3. Choix des poids, de ByteTrack et de la confirmation.
4. Démonstration des deux extraits.
5. Résultats mesurés, erreurs et limites.
6. Installation reproductible et contributions de chacun.

Le rapport académique peut suivre ce même ordre en ajoutant les sources, le protocole, le tableau des tests et les réglages utilisés pendant la démonstration.
