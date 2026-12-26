import cv2
import numpy as np
import matplotlib.pyplot as plt

# Charger la vidéo
video_path = "test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la vidéo.")
    exit()

# Initialisation des données
laplacian_focus = []
gradient_focus = []
variance_focus = []

# Dictionnaire pour stocker la meilleure image pour chaque score
best_frames = {"laplacian": None, "gradient": None, "variance": None}
best_scores = {"laplacian": -float("inf"), "gradient": -float("inf"), "variance": -float("inf")}

frame_count = 0

# Initialisation des graphiques
plt.ion()
fig, axs = plt.subplots(3, 1, figsize=(10, 8))  # 3 graphiques empilés verticalement

# Configuration des graphiques
titles = ['Focus avec Laplacien', 'Focus avec Carré du Gradient', 'Focus avec Variance Normalisée']
lines = []
for i, ax in enumerate(axs):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_title(titles[i])
    ax.set_xlabel('Frame')
    ax.set_ylabel('Valeur de Focus')
    line, = ax.plot([], [], label=titles[i])
    lines.append(line)
    ax.legend()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Méthode 1 : Focus avec le Laplacien
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_focus_value = np.var(laplacian)
    laplacian_focus.append(laplacian_focus_value)

    # Sauvegarder la meilleure frame pour Laplacien
    if laplacian_focus_value > best_scores["laplacian"]:
        best_scores["laplacian"] = laplacian_focus_value
        best_frames["laplacian"] = frame.copy()

    # Méthode 2 : Focus avec le carré du gradient
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    gradient_focus_value = np.sum(gradient_magnitude**2)
    gradient_focus.append(gradient_focus_value)

    # Sauvegarder la meilleure frame pour le carré du gradient
    if gradient_focus_value > best_scores["gradient"]:
        best_scores["gradient"] = gradient_focus_value
        best_frames["gradient"] = frame.copy()

    # Méthode 3 : Focus avec la variance normalisée
    mean_intensity = np.mean(gray)
    variance_intensity = np.var(gray)
    normalized_variance = variance_intensity / (mean_intensity + 1e-5)
    variance_focus.append(normalized_variance)

    # Sauvegarder la meilleure frame pour la variance normalisée
    if normalized_variance > best_scores["variance"]:
        best_scores["variance"] = normalized_variance
        best_frames["variance"] = frame.copy()

    # Mise à jour des graphiques
    frame_count += 1
    x_values = range(frame_count)

    lines[0].set_xdata(x_values)
    lines[0].set_ydata(laplacian_focus)

    lines[1].set_xdata(x_values)
    lines[1].set_ydata(gradient_focus)

    lines[2].set_xdata(x_values)
    lines[2].set_ydata(variance_focus)

    for i, ax in enumerate(axs):
        ax.set_xlim(0, max(100, frame_count))
        if i == 0 and laplacian_focus:
            ax.set_ylim(0, max(laplacian_focus) * 1.1)
        elif i == 1 and gradient_focus:
            ax.set_ylim(0, max(gradient_focus) * 1.1)
        elif i == 2 and variance_focus:
            ax.set_ylim(0, max(variance_focus) * 1.1)

    plt.pause(0.01)

    # Affichage de la vidéo en direct
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Quitter avec 'q'
        break

# Libération des ressources
cap.release()
cv2.destroyAllWindows()
plt.ioff()

# Affichage de la meilleure image pour chaque score
for metric, best_frame in best_frames.items():
    if best_frame is not None:
        print(f"La meilleure frame pour {metric.capitalize()} :")
        window_name = f"Meilleure frame ({metric.capitalize()})"
        cv2.imshow(window_name, best_frame)
        # Sauvegarde de l'image la plus nette
        cv2.imwrite(f"best_frame_{metric}.jpg", best_frame)

cv2.waitKey(0)  # Attendre que l'utilisateur appuie sur une touche avant de fermer
cv2.destroyAllWindows()
plt.show()