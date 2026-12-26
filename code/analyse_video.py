#--------------------------------------------------------------------------------------------------------------------#
# Fonction d'évaluation du score de netteté de toutes les frames d'une vidéo qui renvoie les 3 frames les plus nettes
# #------------------------------------------------------------------------------------------------------------------#

import cv2
import numpy as np
import matplotlib.pyplot as plt


def analyze_video_focus(video_path):

    # Chargement de la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo. Vérifiez le chemin fourni.")

    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames par seconde
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Nombre total de frames
    duration = frame_count / fps  # Durée totale de la vidéo

    print(f"\nAnalyse de la vidéo : {video_path}")
    print(f"FPS : {fps}, Durée : {duration:.2f} secondes, Frames totales : {frame_count}")

    # Liste pour enregistrer la netteté de chaque frame
    focus_values = []
    sharpest_frames = []  # Stocker les 3 meilleures frames (les plus nettes)

    # Analyse de chaque frame de la vidéo
    for frame_idx in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break

        # Conversion en niveaux de gris 
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calcul de la netteté : variance du filtre Laplacien
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        focus_value = laplacian.var()
        focus_values.append(focus_value)

        # Enregistrement des 3 images les plus nettes
        sharpest_frames.append((focus_value, frame_idx))
        sharpest_frames = sorted(sharpest_frames, reverse=True, key=lambda x: x[0])[:3]

    # Fermeture du fichier vidéo
    cap.release()

    # Affichage du graphique de netteté en fonction des frames
    plt.figure(figsize=(12, 6))
    frames = np.arange(len(focus_values))
    plt.plot(frames, focus_values, label="Valeur de focus", color="blue")
    plt.title("Focus sur chaque frame de la vidéo")
    plt.xlabel("Frame")
    plt.ylabel("Valeur de focus (variance du Laplacien)")
    plt.legend()
    plt.grid()
    plt.show()

    # Conversion des indices en timecodes (secondes)
    sharpest_frames_info = [
        {
            "frame": idx,
            "timecode": idx / fps,
            "focus": focus
        }
        for focus, idx in sharpest_frames
    ]

    # Affichage dans la console des 3 meilleures images
    print("\nLes 3 frames les plus nettes :")
    for i, frame_info in enumerate(sharpest_frames_info, start=1):
        print(f"- Frame {frame_info['frame']} (Focus : {frame_info['focus']:.2f}, Timecode : {frame_info['timecode']:.2f} s)")

    return sharpest_frames_info


def display_frame(video_path, frame_idx):

    # Chargement de la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo. Vérifiez le chemin fourni.")

    # Positionnement sur la frame demandée
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if ret:
        # Affichage de l’image avec OpenCV
        cv2.imshow(f"Frame {frame_idx}", frame)
        print(f"Affichage de la frame {frame_idx}. Fermez la fenêtre pour continuer.")
        cv2.waitKey(0)  # Attendre que l'utilisateur ferme la fenêtre
        cv2.destroyAllWindows()
    else:
        print(f"Impossible d'extraire la frame {frame_idx}.")

    # Libération de la ressource vidéo
    cap.release()


#Exécution sur une vidéo locale
if __name__ == "__main__":
    # Chemin vers la vidéo 
    video_path = "IMG_6349.mp4"  

    try:
        # Analyse de la vidéo
        results = analyze_video_focus(video_path)

        # Afficher les 3 meilleures frames
        for i, frame_info in enumerate(results, start=1):
            frame_idx = frame_info["frame"]
            display_frame(video_path, frame_idx)

    except Exception as e:
        print(f"Erreur : {e}")
