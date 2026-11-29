# Architecture et contrat d’interface

## Flux d’une session

```mermaid
flowchart TD
    A["Vidéo locale ou webcam"] --> B["OpenCV et lecture échantillonnée"]
    B --> C["YOLO11n et ByteTrack"]
    C --> D["YOLO11s casque et association"]
    D --> E["Confirmation par suivi"]
    E --> F["SQLite · alertes"]
    E --> G["FastAPI · WebSocket et MJPEG"]
    F --> G
    G --> H["Dashboard JavaScript"]
```

FastAPI sert à la fois l’application web et les API. Un seul processus Uvicorn et un seul thread vidéo par session suffisent. Le serveur mémorise le dernier JPEG et l’état courant. Un navigateur lent reçoit l’image la plus récente, sans accumulation d’images côté serveur. Une vidéo locale est lue à sa cadence échantillonnée si la machine suit. Si l’inférence est plus lente, le défilement ralentit et le dashboard affiche les FPS traités. Le serveur ignore les images intermédiaires selon `HG_STRIDE`.

Deux modèles ont chacun un rôle. YOLO11n COCO détecte personnes et motos. Une personne dont la boîte recoupe la zone plausible d’une moto devient candidate. ByteTrack maintient les identifiants des personnes. YOLO11s estime le port du casque dans l’image, puis la correspondance compare le centre de chaque tête avec le haut des boîtes de personnes candidates. Une tête est attribuée au plus à une personne. Une proximité ambiguë ou deux classes opposées de scores proches donnent `unknown`. Une moto peut avoir plusieurs personnes suivies. Cette association géométrique est une heuristique, avec des erreurs possibles en trafic dense.

Le mode de secours utilise le checkpoint spécialisé seul. Il suit des zones de tête détectées. Le dashboard indique dans ce mode que les unités sont des zones suivies et la preuve d’association aux motos doit être reprise en mode complet.

## REST et WebSocket

| Méthode et route | Requête | Réponse utile |
| --- | --- | --- |
| GET `/` | — | Dashboard |
| GET `/health` | — | `status`, `model_present`, `camera_configured`, `device`, `mode` |
| GET `/api/stats` | — | Vue courante avec statistiques, état et alertes récentes |
| GET `/api/events` | `limit=30` et `session_id` UUID facultatifs | `{"events":[…]}`, ordre du plus récent au plus ancien |
| GET `/api/video` | `session_id` UUID | MJPEG `multipart/x-mixed-replace` |
| GET `/api/frame` | `session_id` UUID | Dernier JPEG disponible |
| POST `/api/session/start` | Champ multipart `file`. Sans fichier, webcam configurée | HTTP 202 et `{"session_id":"…"}` |
| POST `/api/session/stop` | — | Vue courante, puis `stopped` quand le moteur a terminé l’image en cours |
| POST `/api/session/reset` | Session inactive | Vue `idle` initiale, historique persisté |
| WS `/ws/live` | Connexion de la page | Vues `snapshot`, puis message client `event_displayed` après affichage |

L’état peut valoir `idle`, `starting`, `running`, `stopping`, `stopped`, `completed` ou `error`. Une seconde session concurrente renvoie HTTP 409. Un format refusé renvoie 415, un fichier trop lourd 413, des poids manquants 503. Un conteneur vidéo accepté avec des octets illisibles donne un état `error` après l’acceptation, car la validation de la lecture s’effectue dans le thread vidéo.

Le format Python d’une détection est `Detection(track_id, xyxy, helmet_status, confidence)`. La boîte `xyxy` utilise des pixels de la source sous la forme `(x_min, y_min, x_max, y_max)`. Un `track_id` entier est local à une session. Sans identifiant, la boîte affichée reste indéterminée et aucun suivi n’est incrémenté. Les scores sont entre 0 et 1. Pour une boîte résolue, c’est le score du modèle casque. Pour une personne sans tête associée, le score affiché appartient au modèle personne.

| Objet | Champs |
| --- | --- |
| Vue | `type`, `revision`, `session_id`, `state`, `source`, `stats`, `recent_events`, `awareness`, `frame_available`, `error` |
| Statistiques | `total`, `helmet`, `no_helmet`, `unknown`, `compliance_pct`, `alerts`, `frames_processed`, `source_ms`, `source_fps`, `fps`, `inference_ms`, `frame_publish_ms`, `alert_display_ms` |
| Événement | `event_id` UUID, `timestamp` ISO 8601 UTC, `session_id` UUID, `track_id`, `helmet_status`, `confidence`, `event_type`, `source_ms`, `confirmation_ms` |
| Accusé navigateur | `{"type":"event_displayed","event_id":"…"}` |

Une piste compte une fois. Sa dernière classe confirmée reste comptabilisée jusqu’à ce qu’une décision différente soit confirmée. Une observation faible, ambiguë ou manquante rompt la série consécutive. Un suivi nouvellement détecté compte comme indéterminé tant que sa classe reste sans confirmation. Un changement ou une fragmentation d’identifiant après occultation peut compter une personne plusieurs fois. Le nombre d’alertes de la session est cumulatif et peut différer du nombre courant de pistes classées sans casque. SQLite refuse un deuxième événement pour le même couple (session, suivi).

Le taux affiché vaut `100 × avec_casque / (avec_casque + sans_casque)`. Sans piste classée, la valeur est `null` et la page affiche un tiret. Une classe `no_helmet` exige une prédiction explicite confirmée. Une absence de boîte casque aboutit à `unknown`.

## Mesures

| Champ | Définition |
| --- | --- |
| `fps` | Images annotées publiées par seconde, sur au plus 30 images |
| `inference_ms` | Temps des modèles, du suivi et de l’association sur la dernière image traitée |
| `frame_publish_ms` | Temps de l’image disponible à la publication JPEG côté serveur |
| `confirmation_ms` | Temps de la première observation de la série à la confirmation |
| `alert_display_ms` | De la confirmation à la réception par le serveur de l’accusé du navigateur, émis après mise à jour de la page. Cette mesure inclut le retour réseau et sert de borne supérieure pour l’affichage du panneau dans ce navigateur |

La latence vidéo depuis une caméra jusqu’à l’écran nécessite un test horodaté supplémentaire. Le champ `frame_publish_ms` s’arrête avant la réception par le navigateur. SQLite ne garde que les événements. Les vidéos importées et JPEG restent temporaires. Le service tourne sur l’interface locale, et aucun processus n’identifie les personnes ou ne lit les plaques.
