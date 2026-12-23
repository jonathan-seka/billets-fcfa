"""Page web pour prendre un billet en photo et voir la réponse du modèle (bonus) — version 2.

Lancement
---------
    python app.py

puis ouvrir l'adresse affichée (par défaut http://127.0.0.1:7860).

Sur un téléphone, utiliser l'envoi de fichier : il propose l'appareil photo,
avec la caméra arrière.

La page réutilise les fonctions de predire.py et montre en plus le cadre vert
autour du billet trouvé par le détecteur (étape 1).
"""
import gradio as gr  # crée une page web en quelques lignes, sans écrire de HTML
from PIL import ImageDraw  # dessiner le cadre autour du billet

from predire import charger_modeles, formater, ouvrir, predire

# On charge les modèles une seule fois, au démarrage : les recharger à chaque photo serait trop lent.
detecteur, classifieur, config = charger_modeles()


def analyser(image):
    """Appelée par Gradio à chaque nouvelle photo.

    Renvoie
    -------
    vue : la photo avec un cadre vert autour du billet trouvé
    reponse : « Billet de 5 000 F », « Reprends la photo » ou « Aucun billet trouvé »
    details : la probabilité de chaque valeur, affichée en barres
    """
    if image is None:
        return None, "Prends un billet en photo.", {}
    image = ouvrir(image)
    r = predire(image, detecteur, classifieur, config)

    vue = image.copy()
    if r["trouve"]:
        epaisseur = max(4, vue.width // 150)
        ImageDraw.Draw(vue).rectangle(r["boite"], outline=(0, 200, 0), width=epaisseur)

    if not r["trouve"]:
        return vue, "Aucun billet trouvé : reprends la photo", {}
    reponse = "Reprends la photo" if r["valeur"] is None else f"Billet de {formater(r['valeur'])} F"
    # zip associe chaque classe à sa probabilité ; float() car Gradio attend des nombres Python.
    details = {f"{formater(c)} F": float(p) for c, p in zip(config["classes"], r["probas"])}
    return vue, reponse, details


page = gr.Interface(
    fn=analyser,
    # "upload" en premier : sur téléphone, il ouvre l'appareil photo (caméra arrière).
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Photo du billet"),
    outputs=[
        gr.Image(label="Billet trouvé (étape 1 : détection)"),
        gr.Textbox(label="Réponse (étape 2 : classification)"),
        gr.Label(label="Probabilités", num_top_classes=5),
    ],
    title="Reconnaître un billet FCFA",
    description="Prends un billet BCEAO en photo (500, 1 000, 2 000, 5 000 ou 10 000 F). "
                "Le modèle trouve d'abord le billet dans la photo, puis reconnaît sa valeur.",
    flagging_mode="never",
)

if __name__ == "__main__":
    page.launch()
