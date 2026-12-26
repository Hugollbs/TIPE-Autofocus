import cv2
import numpy as np
import matplotlib.pyplot as plt

def calculate_laplacian_variance(image):
    """Calcule la variance du Laplacien d'une image."""
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    return np.var(laplacian)

def process_video(video_path, output_path=None):
    """Trouve la frame la plus nette d'une vidéo."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Impossible de lire la vidéo.")

    max_variance = -1
    sharpest_frame = None
    frame_index = 0
    sharpest_frame_index = 0

    # Parcourir les frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = calculate_laplacian_variance(gray_frame)

        if variance > max_variance:
            max_variance = variance
            sharpest_frame = frame
            sharpest_frame_index = frame_index

        frame_index += 1

    cap.release()

    # Sauvegarder ou afficher la frame la plus nette
    if sharpest_frame is not None:
        print(f"Frame la plus nette : {sharpest_frame_index} (Variance : {max_variance:.2f})")
        plt.figure(figsize=(8, 6))
        plt.title(f"Frame la plus nette (Index: {sharpest_frame_index}, Variance: {max_variance:.2f})")
        plt.imshow(cv2.cvtColor(sharpest_frame, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

        # Sauvegarde facultative
        if output_path:
            cv2.imwrite(output_path, sharpest_frame)
    else:
        print("Aucune frame trouvée.")

# Exemple d'utilisation
process_video("test.mp4", output_path="frame_la_plus_nette.jpg")