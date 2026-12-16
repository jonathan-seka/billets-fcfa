"""Petite page web pour prendre un billet en photo et voir la réponse du modèle.

Lancement :
    python app.py
puis ouvrir l'adresse affichée (par défaut http://127.0.0.1:7860).
"""
import gradio as gr

from predire import charger_modele, formater, predire

modele, config = charger_modele()


def analyser(image):
    if image is None:
        return "Prends un billet en photo.", {}
    valeur, probas = predire(image, modele, config)
    if valeur is None:
        reponse = "Reprends la photo"
    else:
        reponse = f"Billet de {formater(valeur)} F"
    details = {f"{formater(c)} F": float(p) for c, p in zip(config["classes"], probas)}
    return reponse, details


page = gr.Interface(
    fn=analyser,
    inputs=gr.Image(type="pil", sources=["webcam", "upload"], label="Photo du billet"),
    outputs=[gr.Textbox(label="Réponse"), gr.Label(label="Probabilités", num_top_classes=5)],
    title="Reconnaître un billet FCFA",
    description="Prends un billet BCEAO en photo (500, 1 000, 2 000, 5 000 ou 10 000 F).",
    flagging_mode="never",
)

if __name__ == "__main__":
    page.launch()
