"""
Serveur Flask : interface web pour utiliser les modèles LeNet-5 entraînés.

Usage :
    cd algo
    python -m webapp.app

Puis ouvrir http://127.0.0.1:5000
"""

import base64
import io
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

# Permettre l'import depuis algo/ quand on lance `python -m webapp.app`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from net5 import ACTIVATIONS, LeNet5, TEST_TRANSFORM, build_class_map  # noqa: E402
from resnet import CompactResNet  # noqa: E402


APP_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = APP_ROOT.parent / "checkpoints"

app = Flask(__name__, template_folder=str(APP_ROOT / "templates"),
            static_folder=str(APP_ROOT / "static"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cache : {nom_checkpoint: {model, activation, test_acc, chars, classes_mode}}
MODELS: dict[str, dict] = {}


def detect_activation_from_filename(name: str) -> str | None:
    """Cherche un mot-clé d'activation dans le nom de fichier (fallback)."""
    lower = name.lower()
    for act in ACTIVATIONS:
        if re.search(rf"\b{act}\b|_{act}\.|{act}\.pt$", lower):
            return act
    return None


def detect_architecture(checkpoint: dict) -> str:
    """Retourne 'resnet' ou 'lenet5' selon le checkpoint.

    On se fie d'abord au champ 'model' écrit à l'entraînement ; à défaut
    (anciens checkpoints) on regarde les clés du state_dict.
    """
    if checkpoint.get("model") == "resnet":
        return "resnet"
    state = checkpoint.get("model_state_dict", {})
    if any(k.startswith(("stem.", "stage1.", "fc.")) for k in state):
        return "resnet"
    return "lenet5"


def load_all_checkpoints():
    """Charge tous les .pt présents dans checkpoints/."""
    MODELS.clear()
    if not CHECKPOINTS_DIR.exists():
        print(f"[warn] Dossier introuvable : {CHECKPOINTS_DIR}")
        return

    for ckpt_path in sorted(CHECKPOINTS_DIR.glob("*.pt")):
        try:
            checkpoint = torch.load(ckpt_path, map_location=device)
        except Exception as e:  # pragma: no cover
            print(f"[warn] {ckpt_path.name} illisible : {e}")
            continue

        activation = checkpoint.get("activation")
        if activation is None:
            activation = detect_activation_from_filename(ckpt_path.name) or "tanh"
            print(f"[info] {ckpt_path.name} sans champ 'activation', "
                  f"déduit : {activation}")

        classes_mode = checkpoint.get("classes_mode", "digits")
        chars = checkpoint.get("chars") or build_class_map(classes_mode)[0]
        num_classes = checkpoint.get("num_classes", len(chars))

        arch = detect_architecture(checkpoint)
        if arch == "resnet":
            blocks = checkpoint.get("blocks_per_stage", 1)
            model = CompactResNet(num_classes=num_classes, activation=activation,
                                  blocks_per_stage=blocks).to(device)
        else:
            model = LeNet5(num_classes=num_classes, activation=activation).to(device)

        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as e:
            print(f"[warn] {ckpt_path.name} incompatible avec l'archi '{arch}', "
                  f"ignoré : {e}")
            continue
        model.eval()
        test_acc = float(checkpoint.get("test_acc", 0.0))
        MODELS[ckpt_path.name] = {
            "model": model,
            "arch": arch,
            "activation": activation,
            "test_acc": test_acc,
            "chars": chars,
            "classes_mode": classes_mode,
        }
        print(f"[ok] {ckpt_path.name}  arch={arch}  activation={activation}  "
              f"classes={classes_mode}({num_classes})  acc={test_acc*100:.2f}%")


def preprocess_image(pil_img: Image.Image, invert: bool) -> torch.Tensor:
    """Convertit une PIL Image en tenseur (1, 1, 32, 32) prêt pour le modèle.

    NIST by_class : chiffre sombre sur fond clair.
    - Upload utilisateur : on suppose le même format → invert=False
    - Canvas (trait noir sur fond blanc) → invert=False également
    - Image style MNIST (trait blanc sur fond noir) → invert=True
    """
    img = pil_img.convert("L")
    if invert:
        img = ImageOps.invert(img)
    tensor = TEST_TRANSFORM(img).unsqueeze(0)  # (1, 1, 32, 32)
    return tensor.to(device)


def decode_data_url(data_url: str) -> Image.Image:
    """Décode une data URL 'data:image/png;base64,xxx' en PIL Image."""
    match = re.match(r"data:image/\w+;base64,(.+)", data_url)
    if not match:
        raise ValueError("Data URL invalide")
    raw = base64.b64decode(match.group(1))
    return Image.open(io.BytesIO(raw))


def _model_summary(name, m):
    return {
        "name": name,
        "arch": m.get("arch", "lenet5"),
        "activation": m["activation"],
        "test_acc": m["test_acc"],
        "classes_mode": m["classes_mode"],
        "num_classes": len(m["chars"]),
    }


@app.route("/")
def index():
    models_info = [_model_summary(name, m) for name, m in MODELS.items()]
    return render_template("index.html", models=models_info)


@app.route("/api/models")
def api_models():
    return jsonify([_model_summary(name, m) for name, m in MODELS.items()])


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not MODELS:
        return jsonify({"error": "Aucun modèle chargé. Entraîne-en un d'abord."}), 400

    payload = request.get_json(silent=True) or {}
    model_name = payload.get("model")
    image_data = payload.get("image")
    source = payload.get("source", "canvas")  # 'canvas' ou 'upload'

    if not image_data:
        return jsonify({"error": "Champ 'image' manquant"}), 400
    if model_name not in MODELS:
        return jsonify({"error": f"Modèle inconnu : {model_name}"}), 400

    try:
        pil_img = decode_data_url(image_data)
    except Exception as e:
        return jsonify({"error": f"Image illisible : {e}"}), 400

    # Le canvas envoie : trait noir sur fond blanc → pas d'inversion (match NIST)
    # Upload : on suppose aussi noir/blanc → pas d'inversion par défaut
    invert = bool(payload.get("invert", False))
    tensor = preprocess_image(pil_img, invert=invert)

    entry = MODELS[model_name]
    model, activation, chars = entry["model"], entry["activation"], entry["chars"]
    n = len(chars)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    top1 = max(range(n), key=lambda i: probs[i])
    # Top-K pour l'affichage (utile en mode 62 classes)
    top_k = min(int(payload.get("top_k", 10)), n)
    top_indices = sorted(range(n), key=lambda i: probs[i], reverse=True)[:top_k]
    top = [{"index": i, "char": chars[i], "prob": probs[i]} for i in top_indices]

    return jsonify({
        "prediction_index": top1,
        "prediction": chars[top1],
        "confidence": probs[top1],
        "probabilities": probs,
        "labels": list(chars),
        "top": top,
        "model": model_name,
        "activation": activation,
        "classes_mode": entry["classes_mode"],
    })


def main():
    load_all_checkpoints()
    if not MODELS:
        print("\n[!] Aucun checkpoint trouvé dans algo/checkpoints/")
        print("    Entraîne d'abord un modèle :")
        print("    python net5.py --train --activation tanh "
              "--checkpoint checkpoints/best_tanh.pt\n")
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
