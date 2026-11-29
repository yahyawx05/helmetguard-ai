# Poids, vidéos et documentation

| Ressource | Rôle et vérification |
| --- | --- |
| [nnsohamnn · YOLO11s](https://huggingface.co/nnsohamnn/helmet-detection-yolo11/blob/main/yolov11s%2880%20epochs%29.pt) | 19,2 Mo. Fichier téléchargé, empreinte vérifiée et checkpoint chargé. Le modèle expose `With Helmet` et `Without Helmet`. Le dépôt Hugging Face affiche MIT. Pour le projet incluant Ultralytics et son modèle COCO, la base utilise AGPL-3.0 |
| [nnsohamnn · YOLO11m](https://huggingface.co/nnsohamnn/helmet-detection-yolo11/tree/main) | 40,5 Mo. Fichier téléchargé, mêmes classes chargées. À comparer sur le même extrait si YOLO11s manque des cas importants. Le test rapide à Hanoi a favorisé le modèle léger |
| [Ultralytics · YOLO11n](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | Poids COCO chargés et utilisés pour repérer les personnes et les motos. [Classes COCO](https://docs.ultralytics.com/datasets/detect/coco/) |
| [Saigon traffic · Karel Bílek](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm) | Trafic réel, plusieurs motos et occultations, 47 s. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). La version originale se télécharge avec `--sample saigon` |
| [Hanoi traffic · Nick Nguyen](https://commons.wikimedia.org/wiki/File:Hanoi_traffic.ogv) | 41 s, 400 × 300. Téléchargement léger, utile pour vérifier la lecture. Modèle très limité sur cet extrait. [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| [Transporting goods using motorcycle · RahimMngwaya](https://commons.wikimedia.org/wiki/File:Transporting_goods_using_motorcycle.webm) | Clip de 18 s avec un motard casqué. Dans l’essai à un modèle, la boîte casque devient stable quand le motard s’approche. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Person Riding a Motorcycle · Pexels](https://www.pexels.com/video/person-riding-a-motorcycle-5199363/) | Extrait de 8,48 s qui a permis de vérifier le chemin d’alerte sans casque. Télécharger depuis la fiche et utiliser un extrait autorisé pour le contexte de la démonstration. La licence exclut certains usages qui présentent défavorablement des personnes identifiables. [Licence Pexels](https://www.pexels.com/license/) |
| [AI City Challenge 2024 · Track 5](https://www.aicitychallenge.org/2024-data-and-evaluation/) | Jeu de données académique spécialisé, utile pour un élargissement après le sprint selon ses conditions d’accès |

Le script `scripts/get_assets.py` vérifie les empreintes SHA-256 avant de placer les ressources dans `models/` ou `samples/`. Pour publier une version annotée d’une vidéo Commons, inclure titre, auteur, source, licence et modifications, et respecter le partage dans les mêmes conditions pour la vidéo adaptée. Le code du projet conserve sa propre licence.

### Documentation technique

[Installation Ultralytics](https://docs.ultralytics.com/quickstart/) · [ByteTrack](https://docs.ultralytics.com/modes/track/) · [Licence Ultralytics](https://www.ultralytics.com/license) · [PyTorch versions et commandes CPU/CUDA](https://pytorch.org/get-started/previous-versions/) · [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html) · [FastAPI UploadFile](https://fastapi.tiangolo.com/tutorial/request-files/) · [FastAPI WebSocket](https://fastapi.tiangolo.com/advanced/websockets/) · [FastAPI streaming](https://fastapi.tiangolo.com/advanced/stream-data/) · [Docker Compose](https://docs.docker.com/compose/gettingstarted/)
