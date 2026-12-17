"""Page web pour prendre un billet en photo et voir la réponse du modèle (bonus).

Lancement
---------
    python app.py

puis ouvrir l'adresse affichée (par défaut http://127.0.0.1:7860).

Sur un téléphone, utiliser l'envoi de fichier : il propose l'appareil photo,
avec la caméra arrière.

Fonctionnement
--------------
La page ne refait pas le travail : elle réutilise les fonctions de predire.py
(chargement du modèle, préparation de la photo, seuil). Le « cerveau » est dans
predire.py, app.py n'est qu'une interface autour, construite avec Gradio.
"""
import gradio as gr  # crée une page web en quelques lignes, sans écrire de HTML

from predire import charger_modele, formater, predire

# On charge le modèle une seule fois, au démarrage :
# le recharger à chaque photo serait beaucoup trop lent.
modele, config = charger_modele()


def analyser(image):
    """Appelée par Gradio à chaque nouvelle photo.

    Paramètres
    ----------
    image : image PIL, ou None si l'utilisateur n'a encore rien envoyé.

    Renvoie
    -------
    reponse : str
        « Billet de 5 000 F » ou « Reprends la photo ».
    details : dict
        La probabilité de chaque valeur, affichée sous forme de barres :
        {"500 F": 0.02, "1 000 F": 0.01, ..., "5 000 F": 0.93, ...}
    """
    if image is None:
        return "Prends un billet en photo.", {}
    valeur, probas = predire(image, modele, config)
    if valeur is None:
        reponse = "Reprends la photo"  # confiance sous le seuil
    else:
        reponse = f"Billet de {formater(valeur)} F"
    # zip associe chaque classe à sa probabilité ; float() car Gradio attend des nombres Python.
    details = {f"{formater(c)} F": float(p) for c, p in zip(config["classes"], probas)}
    return reponse, details


page = gr.Interface(
    fn=analyser,  # la fonction appelée à chaque photo
    # type="pil" : on reçoit une image PIL, que preparer_image sait lire.
    # "upload" en premier : sur téléphone, il ouvre l'appareil photo (caméra arrière).
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Photo du billet"),
    outputs=[
        gr.Textbox(label="Réponse"),  # la phrase de réponse
        gr.Label(label="Probabilités", num_top_classes=5),  # les 5 barres de probabilité
    ],
    title="Reconnaître un billet FCFA",
    description="Prends un billet BCEAO en photo (500, 1 000, 2 000, 5 000 ou 10 000 F). "
                "Le billet doit remplir la plus grande partie de la photo.",
    flagging_mode="never",  # retire le bouton « Flag » de Gradio, inutile ici
)

# Lance le serveur web seulement si on exécute ce fichier directement.
if __name__ == "__main__":
    page.launch()
