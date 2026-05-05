# Projet : Reconnaissance de chiffres avec un CNN (PyTorch)

Ce projet implémente un réseau de neurones convolutif (CNN) en **PyTorch** pour la reconnaissance de chiffres (0–9).  
L'objectif est d'entraîner un modèle capable de reconnaître des caractères à partir d'images organisées par classe.

---

## 📁 Structure du projet

```
.
├── README.md
├── algo/
│   ├── net5.py           # Modèle CNN principal
│   ├── resnet.py         # Modèle ResNet alternatif
│   ├── evaluate.py       # Script d'évaluation et de test
│   ├── requirements.txt   # Dépendances Python
│   └── by_class/         # Données d'entraînement organisées par classe
│      ├── etc/
```

---

## 📦 Prérequis

Assurez-vous d'avoir installé :

- Python 3.10+  
- pip (gestionnaire de paquets Python)

---

## 🚀 Installation et configuration

### 1️⃣ Accédez au dossier `algo`

```bash
cd algo
```

### 2️⃣ Créez un environnement virtuel

**Windows (PowerShell) :**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux :**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Installez les dépendances

```bash
pip install -r requirements.txt
```

---

## 🧠 Utilisation

### Entraîner le modèle

```bash
python net5.py
```

### Évaluer le modèle

```bash
python evaluate.py
```

---

## 📝 Description des fichiers

| Fichier | Description |
|---------|-------------|
| `net5.py` | Modèle CNN principal pour l'entraînement |
| `resnet.py` | Implémentation alternative avec ResNet |
| `evaluate.py` | Script de test et d'évaluation du modèle |
| `requirements.txt` | Dépendances du projet |

---

## 📊 Données

Les données d'entraînement sont organisées dans le dossier `by_class/` avec les structures suivantes :
- Dossiers par classe (30 à 39 pour les chiffres)
- Fichiers `.mit` contenant les images
- Sous-dossiers correspondants pour les données traitées
- Dossiers `train_*` pour les données d'entraînement par classe
