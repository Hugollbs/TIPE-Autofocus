import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def analyze_video_focus(video_path):

    # Ouvrir la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo. Vérifiez le chemin fourni.")

    # Informations sur la vidéo
    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames par seconde
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Nombre total de frames
    duration = frame_count / fps  # Durée totale de la vidéo

    print(f"\nAnalyse de la vidéo : {video_path}")
    print(f"FPS : {fps}, Durée : {duration:.2f} secondes, Frames totales : {frame_count}")

    focus_values = []  # Stocker les valeurs de focus pour chaque frame
    sharpest_frames = []  # Stocker les 3 meilleures frames (les plus nettes)

    # Parcourir chaque frame
    for frame_idx in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir la frame en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculer le focus (variance du Laplacien)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        focus_value = laplacian.var()
        focus_values.append(focus_value)

        # Mettre à jour les frames les plus nettes
        sharpest_frames.append((focus_value, frame_idx))
        sharpest_frames = sorted(sharpest_frames, reverse=True, key=lambda x: x[0])[:3]

    # Libérer les ressources
    cap.release()

    # Tracer les résultats
    plt.figure(figsize=(12, 6))
    frames = np.arange(len(focus_values))
    plt.plot(frames, focus_values, label="Valeur de focus", color="blue")
    plt.title("Focus sur chaque frame de la vidéo")
    plt.xlabel("Frame")
    plt.ylabel("Valeur de focus (variance du Laplacien)")
    plt.legend()
    plt.grid()
    plt.show()

    # Calculer les timecodes des 3 meilleures frames
    sharpest_frames_info = [
        {
            "frame": idx,
            "timecode": idx / fps,
            "focus": focus
        }
        for focus, idx in sharpest_frames
    ]

    # Afficher les résultats
    print("\nLes 3 frames les plus nettes :")
    for i, frame_info in enumerate(sharpest_frames_info, start=1):
        print(f"- Frame {frame_info['frame']} (Focus : {frame_info['focus']:.2f}, Timecode : {frame_info['timecode']:.2f} s)")

    return sharpest_frames_info


def display_frame(video_path, frame_idx):

    # Ouvrir la vidéo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo. Vérifiez le chemin fourni.")

    # Accéder à la frame spécifiée
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if ret:
        # Afficher la frame
        cv2.imshow(f"Frame {frame_idx}", frame)
        print(f"Affichage de la frame {frame_idx}. Fermez la fenêtre pour continuer.")
        cv2.waitKey(0)  # Attendre que l'utilisateur ferme la fenêtre
        cv2.destroyAllWindows()
    else:
        print(f"Impossible d'extraire la frame {frame_idx}.")

    # Libérer les ressources
    cap.release()


# Nouvelle fonction pour traiter tous les fichiers vidéo dans un dossier
def process_all_videos_in_folder(folder_path):

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_path = os.path.join(folder_path, filename)
            print(f"\nTraitement de la vidéo : {filename}")
            try:
                results = analyze_video_focus(video_path)
                for i, frame_info in enumerate(results, start=1):
                    display_frame(video_path, frame_info["frame"])
            except Exception as e:
                print(f"Erreur lors du traitement de {filename} : {e}")


# Exemple d'utilisation
if __name__ == "__main__":
    # Chemin vers le dossier contenant les vidéos (remplacez par le chemin de votre dossier)
    folder_path = "total"  # Remplacez avec le chemin de votre dossier

    try:
        process_all_videos_in_folder(folder_path)
    except Exception as e:
        print(f"Erreur : {e}")
