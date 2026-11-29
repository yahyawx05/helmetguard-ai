# Premiers essais vérifiés

Exécution sous Linux avec Python 3.12, PyTorch 2.7.1 CPU, Ultralytics 8.3.230, OpenCV 4.12.0.88 et Chromium. Le CPU exposé était un AMD EPYC 9V74. Le modèle a utilisé quatre threads de calcul, `HG_IMGSZ=640`, `HG_STRIDE=3`, le seuil `0.45` et trois images traitées consécutives. Les chiffres caractérisent ces essais et les sources indiquées.

| Essai | Observation |
| --- | --- |
| Poids YOLO11s et YOLO11m | Téléchargés et chargés. Deux classes casque vérifiées dans chaque checkpoint. Le YOLO11n COCO a été utilisé dans les essais intégrés |
| Cas sans casque · extrait Pexels | Le navigateur a affiché une boîte rouge, un suivi et une alerte réelle. Score moyen de la série confirmée 74,69 %. Temps de confirmation 339,1 ms. Confirmation à l’accusé navigateur 45,7 ms. Débit observé au snapshot 6,2 FPS pendant le début du clip |
| Cas avec casque · Saïgon | Après environ 23 s dans une copie vidéo ramenée à 960 × 540, 1 suivi classé avec casque et 8 indéterminés sur 9 suivis. Aucun événement dans cette portion. Débit observé 10,1 FPS |
| Transport d’une image | Chromium a affiché le MJPEG pendant l’analyse. L’API a également renvoyé des JPEG valides dans les deux scénarios |
| Session et historique | Arrêt, réinitialisation et redémarrage d’une autre analyse dans Chromium. L’événement est resté visible après réinitialisation. La persistance après recréation du serveur a aussi été vérifiée par un test automatisé |
| Tests automatisés | 4 tests réussis. Ils couvrent la confirmation, le dédoublonnage, la géométrie ambiguë, l’import, le WebSocket, MJPEG, l’arrêt, le reset et la persistance SQLite |
| Docker Compose | Configuration validée avec Compose 2.39.4. Construction et exécution du conteneur à rejouer sur le PC de Yahya |

Les suivis indéterminés sur l’extrait de Saïgon illustrent la difficulté de l’angle et des occultations. Le score de 74,69 % correspond à la confiance du modèle sur une alerte. La précision, le rappel et le F1 requièrent l’échantillon annoté de Hiba. Restent aussi à exécuter la recette complète de 15 minutes, le test webcam s’il y en a une et le benchmark sur le PC de Yahya. Le débit au début du clip portrait est inférieur à l’objectif indicatif de 10–15 FPS sur CPU.

La copie réduite de Saïgon, sans annotations ni résultats calculés, a été préparée avec la commande suivante. L’application refait ensuite l’inférence à chaque lecture.

```bash
ffmpeg -i samples/saigon.webm -vf scale=960:-2 -an -c:v libx264 -preset fast -pix_fmt yuv420p samples/saigon.mp4
```

Sources et crédits dans [RESSOURCES.md](RESSOURCES.md).
