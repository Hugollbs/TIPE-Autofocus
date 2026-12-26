import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_image_in_3d(image_path):
    """
    Affiche une image en 3D où l'axe Z représente l'intensité du pixel (niveau de gris) de l'image.
    Cela permet de visualiser l'image en noir et blanc, et d'avoir une vue 3D de l'intensité des pixels.

    Args:
        image_path (str): Chemin de l'image à analyser.

    Returns:
        None
    """
    # Charger l'image en couleur
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("L'image n'a pas pu être chargée. Vérifiez le chemin fourni.")

    # Convertir l'image en niveaux de gris (image en noir et blanc)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Obtenir les dimensions de l'image
    height, width = gray_image.shape

    # Créer une grille de coordonnées (X, Y)
    X, Y = np.meshgrid(np.arange(width), np.arange(height))

    # Utiliser les valeurs de l'image en niveaux de gris comme intensité sur l'axe Z
    Z = gray_image

    # Créer la figure et l'axe 3D
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Afficher l'image en 3D
    surface = ax.plot_surface(X, Y, Z, cmap='gray', edgecolor='none')

    # Ajouter une barre de couleur pour mieux visualiser les variations d'intensité
    fig.colorbar(surface, ax=ax, shrink=0.6, aspect=10)

    # Ajuster les limites des axes pour respecter les dimensions de l'image
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_zlim(0, 255)  # Les valeurs de niveaux de gris varient entre 0 et 255

    # Inverser l'axe Y pour que l'origine soit en haut à gauche
    ax.invert_yaxis()

    # Régler l'échelle des axes pour respecter les proportions
    ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag([1, float(height) / width, 0.5, 1]))

    # Supprimer les axes pour une meilleure visualisation
    ax.axis('off')

    # Ajuster la vue pour que l'image soit clairement visible
    ax.view_init(elev=60, azim=-90)  # Vue ajustée pour être plus naturelle

    # Afficher la visualisation
    plt.show()

# Exemple d'utilisation
if __name__ == "__main__":
    # Chemin vers l'image (remplacez par le chemin de votre image)
    image_path = "claire.jpg"  # Remplacez par un chemin valide

    try:
        plot_image_in_3d(image_path)
    except Exception as e:
        print(f"Erreur : {e}")