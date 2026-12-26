import cv2
import numpy as np

def calculate_focus(image_path):

    # Charger l'image en niveaux de gris
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("L'image n'a pas pu être chargée. Vérifiez le chemin fourni.")
    
    # Calcul de la transformation de Laplace
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    
    # Calcul de la variance du Laplacien ( dispertionndes valeurs par rapport à la moyenne )
    focus_value = laplacian.var()
    
    return focus_value


if __name__ == "__main__":
    # Chemin vers l'image (remplacez par le chemin de votre image)
    image_path = "Screenshot 2025-01-16 at 18.05.57.jpg"
    
    try:
        focus_value = calculate_focus(image_path)
        print(f"\nNiveau de focus (netteté) : {focus_value:.2f}")
        seuil = 12.5
        #décide si l'image est floue ou pas à partir du seuil : 
        if focus_value > seuil :
            print("Image bien mise au point.")
        else:
            print("Image floue.\n")
    except Exception as e:
        print(f"Erreur : {e}")