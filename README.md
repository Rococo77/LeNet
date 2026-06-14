# Reconnaissance de Caractères Manuscrits avec CNN

Reconnaissance de chiffres et de lettres manuscrits (dataset **NIST by_class**) avec deux
architectures de réseaux convolutifs implémentées de zéro : **LeNet-5** et un **ResNet compact**.
Toutes les fonctions d'activation (`tanh`, `sigmoid`, `relu`, `leaky_relu`) sont codées à la main
(forward **et** backward) pour étudier le phénomène de *vanishing gradient*.

---

## ⚙️ Installation

> Toutes les commandes se lancent depuis le dossier `algo/`.

### 1️⃣ Créer l'environnement virtuel

**Windows (PowerShell)**
```powershell
cd algo
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
cd algo
python3 -m venv .venv
source .venv/bin/activate
```

### 2️⃣ Installer les dépendances

```bash
pip install -r requirements.txt
```

Dépendances : `torch`, `torchvision`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`,
`seaborn`, `pillow`, `tqdm`, `flask`, `tensorboard`.

---

## 🧠 Utilisation

### Valeurs communes

- `--classes` : `digits` (10 classes : 0-9) ou `all` (62 classes : chiffres + lettres maj/min).
- `--activation` : `tanh`, `sigmoid`, `relu`, `leaky_relu` (activations maison).
- `--checkpoint` : chemin du fichier `.pt` (modèle + métadonnées) à sauvegarder / charger.

> 💡 **Convention de nommage pour la webapp** : nommez vos checkpoints
> `best_<classes>_<activation>.pt` (ex. `best_digits_tanh.pt`) et placez-les dans
> `checkpoints/` pour qu'ils soient chargés automatiquement par l'interface web.

---

### `net5.py` — LeNet-5 (modèle principal)

CNN LeNet-5. Entrée `1×32×32` → conv(6,5×5) → pool → conv(16,5×5) → pool → FC 120 → 84 → N classes.

**Entraîner**
```bash
python net5.py --train --classes digits --activation tanh --checkpoint checkpoints/best_digits_tanh.pt
python net5.py --train --classes all    --activation relu --checkpoint checkpoints/best_all_relu.pt --epochs 30
```

**Évaluer (précision globale rapide)**
```bash
python net5.py --eval --checkpoint checkpoints/best_digits_tanh.pt --classes digits
```

Options utiles : `--epochs 20`, `--batch-size 256`, `--lr 1e-3`, `--workers 4`,
`--no-tensorboard`, `--run-name mon_experience`.

---

### `resnet.py` — ResNet compact (architecture alternative)

ResNet à blocs résiduels (stem → 3 étages → AdaptiveAvgPool → FC). Pensé pour le cas
62 classes ; les connexions résiduelles atténuent le *vanishing gradient*.

**Entraîner**
```bash
python resnet.py --train --classes all --activation leaky_relu --checkpoint checkpoints/resnet_all.pt
```

**Évaluer**
```bash
python resnet.py --eval --checkpoint checkpoints/resnet_all.pt --classes all
```

Option spécifique : `--blocks 2` (nombre de blocs résiduels par étage ; 1 = léger, 2 = +capacité).

---

### `evaluate.py` — Évaluation détaillée du LeNet-5

Lit l'activation et le jeu de classes depuis le checkpoint, puis génère matrices de confusion
et métriques par classe dans `reports/`.

```bash
python evaluate.py --checkpoint checkpoints/best_digits_tanh.pt
python evaluate.py --checkpoint checkpoints/best_all_relu.pt --output-dir reports/all_relu --show
```

Produit : `confusion_matrix.png`, `confusion_matrix_normalized.png`,
`per_class_metrics.png`, `support.png`.

---

### `gradient_analysis.py` — Étude du *vanishing gradient*

Entraîne brièvement plusieurs activations en parallèle et compare l'amplitude des gradients
par couche (illustre pourquoi `sigmoid` sature).

```bash
python gradient_analysis.py --classes digits --activations tanh sigmoid relu --epochs 2
```

Produit dans `reports/gradients/` : `gradient_curves.png`, `gradient_mean_per_layer.png`,
`gradient_ratio.png`.

---

### `activations.py` — Vérification des activations maison

Lance un `gradcheck` qui compare le backward codé à la main au gradient numérique.

```bash
python activations.py
```

---

### `make_report_figures.py` — Figures du rapport

Génère les figures principales du rapport dans `docs/rapport/images/` (comparaison
d'exactitude, matrices de confusion, schémas d'architecture, pipeline…).
Nécessite les checkpoints `best_*` présents dans `checkpoints/`.

```bash
python make_report_figures.py
```

### `make_extra_figures.py` — Figures complémentaires

Robustesse au bruit, échantillons bruités, codage des caractères, diagramme de Gantt.
Sorties également dans `docs/rapport/images/`.

```bash
python make_extra_figures.py
```

---

### `webapp/app.py` — Interface web (Flask)

Serveur web pour dessiner / uploader un caractère et le faire reconnaître. Charge
automatiquement tous les `.pt` de `checkpoints/` (LeNet-5 **et** ResNet, détection
automatique de l'architecture).

```bash
python -m webapp.app
```

Puis ouvrir <http://127.0.0.1:5000>.

---

### TensorBoard — Suivi de l'entraînement

Après avoir lancé un `--train`, dans un autre terminal :

```bash
tensorboard --logdir runs
```

Puis ouvrir <http://localhost:6006>. Onglets utiles :
- **Scalars** : courbes loss/accuracy train vs test, `Gap/loss` et `Gap/accuracy` (sur-apprentissage), learning rate.
- **Images** : matrice de confusion et exemples mal classés par epoch.
- **Histograms** : distribution des poids et gradients par couche.
- **Graphs** : architecture du modèle.
- **Projector** : projection 2D/3D des features (fin du run, LeNet-5 uniquement).
- **HParams** : comparaison de plusieurs runs (lr, activation, classes…).

Désactiver le logging : ajouter `--no-tensorboard`. Les runs sont sauvegardés dans
`runs/<timestamp>__<classes>_<activation>_lr<lr>/`. Surnommer un run : `--run-name mon_experience`.

---

## 📝 Description des fichiers

| Fichier | Description | Commande type |
|---------|-------------|---------------|
| `net5.py` | Modèle **LeNet-5** : entraînement et évaluation | `python net5.py --train` |
| `resnet.py` | Modèle **ResNet compact** : entraînement et évaluation | `python resnet.py --train --classes all` |
| `activations.py` | Activations maison (forward + backward) + `gradcheck` | `python activations.py` |
| `evaluate.py` | Évaluation détaillée LeNet-5 (confusion, métriques par classe) | `python evaluate.py --checkpoint …` |
| `gradient_analysis.py` | Comparaison du *vanishing gradient* entre activations | `python gradient_analysis.py` |
| `tb_logging.py` | Helpers TensorBoard (scalars, histogrammes, figures, embeddings, HParams) | *(importé, non exécuté)* |
| `make_report_figures.py` | Figures principales du rapport | `python make_report_figures.py` |
| `make_extra_figures.py` | Figures complémentaires (bruit, Gantt, codage) | `python make_extra_figures.py` |
| `webapp/app.py` | Interface web Flask (dessin / upload + prédiction) | `python -m webapp.app` |
| `requirements.txt` | Dépendances du projet | `pip install -r requirements.txt` |

**Dossiers générés** : `checkpoints/` (modèles `.pt`), `runs/` (logs TensorBoard),
`reports/` (graphiques d'évaluation), `docs/rapport/images/` (figures du rapport).

---

## 📊 Données

Le dataset **NIST by_class** est organisé dans `by_class/` :
- Un dossier par classe nommé en hexadécimal (ex. `30`–`39` pour les chiffres `0`–`9`,
  `41`–`5a` pour `A`–`Z`, `61`–`7a` pour `a`–`z`).
- Dans chaque dossier de classe : `hsf_0/` (split **train**) et `hsf_1/` (split **test**),
  contenant les images au format `.png`.
- Chargement, mapping des classes et transforms gérés par `NistByClassDataset` (`net5.py`).
- Prétraitement : redimensionnement `32×32`, normalisation ; augmentation (rotation/translation/zoom)
  uniquement à l'entraînement.
