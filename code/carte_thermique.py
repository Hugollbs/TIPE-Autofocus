import cv2
import numpy as np
import matplotlib.pyplot as plt

def visualize_laplacian_heatmap(image_path):
    # Charger l'image en niveaux de gris
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Impossible de charger l'image. Vérifiez le chemin.")

    # Calculer le Laplacien
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    laplacian_abs = np.abs(laplacian)  # Prendre la valeur absolue
    laplacian_var = np.var(laplacian_abs)  # Variance pour évaluer la netteté

    # Normaliser les valeurs pour les afficher sous forme de carte thermique
    laplacian_normalized = cv2.normalize(laplacian_abs, None, 0, 255, cv2.NORM_MINMAX)

    # Conversion en uint8 pour l'affichage
    laplacian_uint8 = laplacian_normalized.astype(np.uint8)

    # Optionnel : Appliquer un lissage pour améliorer la lisibilité
    smoothed_laplacian = cv2.GaussianBlur(laplacian_uint8, (5, 5), 0)

    # Afficher l'image originale et la carte thermique
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.title("Image originale")
    plt.imshow(image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f"Carte thermique (Variance : {laplacian_var:.2f})")
    plt.imshow(smoothed_laplacian, cmap='hot')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# Exemple d'utilisation
visualize_laplacian_heatmap("claire.jpg")