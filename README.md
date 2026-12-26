# TIPE autofocus (prépa MPI, 2024/2025) - Hugo Le Labousse

Étude des systèmes de mise au point des appareils photo.

Problématique : comment optimiser les performances des systèmes autofocus pour garantir
une netteté rapide et précise dans des conditions variées ?

L'idée est de donner un score de netteté à chaque image d'une vidéo (variance du Laplacien)
et de garder la meilleure, puis de comparer avec un appareil de référence (Canon EOS 250D).
Accord avec l'appareil : 22 % au début, 68 % en tenant compte de la profondeur de champ,
83 % avec une pondération gaussienne (détails dans [la présentation](presentation.pdf)).
Les scripts ici ne contiennent ni le seuil de tolérance ni la pondération gaussienne.

| Script (`code/`) | Rôle |
|---|---|
| `score_image.py` | score de netteté d'une image, avec un seuil flou / net |
| `analyse_video.py` | courbe du score sur une vidéo et 3 images les plus nettes |
| `analyse_dossier.py` | même analyse sur toutes les vidéos d'un dossier |
| `frame_la_plus_nette.py` | extrait l'image la plus nette d'une vidéo |
| `comparaison_scores.py` | Laplacien, carré du gradient et variance normalisée |
| `carte_thermique.py` | carte thermique du Laplacien |
| `niveaux_de_gris_3d.py` | image en niveaux de gris vue en 3D |

## Lancer le code

    pip install numpy matplotlib opencv-python

Les images et vidéos de test ne sont pas fournies : mettre ses propres fichiers
et adapter le chemin en bas de chaque script.
