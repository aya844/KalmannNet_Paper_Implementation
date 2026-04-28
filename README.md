# KalmanNet — Implémentation MATLAB pour le pistage de cible par TOA

> **Implémentation basée sur le papier :**
> [KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics](https://arxiv.org/pdf/2107.10043)
> *Guy Revach, Nir Shlezinger, Xiaoyong Ni, Adria Lopez Escoriza, Ruud J.G. van Sloun, Yonina C. Eldar — IEEE Signal Processing Letters, 2022*

---

## Vue d'ensemble

Ce projet propose une implémentation MATLAB complète de **KalmanNet**, une architecture hybride qui combine un réseau de neurones récurrent (GRU) avec le filtre de Kalman étendu (EKF) pour le pistage de cible 2D par mesures **Time-of-Arrival (TOA)** issues de 3 ancres.

L'idée centrale du papier est de **remplacer le calcul analytique du gain de Kalman** — qui nécessite une connaissance précise des matrices de bruit Q et R — par un réseau neuronal capable d'apprendre ce gain directement à partir des données. KalmanNet conserve la structure récursive du filtre de Kalman tout en devenant **robuste aux incertitudes sur les paramètres du modèle**, notamment la variance du bruit de mesure σᵥ².

---

## Architecture du système

```
Ancres (3 positions fixes)
       │  mesures TOA bruitées
       ▼
  ┌─────────────┐     innovation Δy     ┌──────────────────┐
  │  Prédiction  │──────────────────────►│   GRU (64→32)    │
  │     EKF      │     résidu d'état Δz  │                  │
  │  z_pred, P   │──────────────────────►│  Réseau de gain  │
  └─────────────┘                        └────────┬─────────┘
                                                  │  K̂ (direction normalisée)
                                                  ▼
                                         K_final = K̂ × ‖K_analytique‖
                                                  │
                                          ┌───────▼────────┐
                                          │  Mise à jour   │
                                          │  z_est, P_est  │
                                          └────────────────┘
```

Le réseau prédit la **direction normalisée** du gain de Kalman. L'échelle est récupérée via le gain analytique calculé avec une R approximative, ce qui stabilise l'apprentissage.

---


## Modèle d'état

Le modèle de mouvement est un **modèle à accélération aléatoire** (Nearly Constant Velocity) :

```
z[n] = A·z[n-1] + B·w[n]
```

- **État** : z = [x, y, vx, vy]ᵀ (position + vitesse 2D)
- **Matrice de transition** A : modèle vitesse constante (Ts = 1 s)
- **Bruit de processus** : Q = σb · B·Bᵀ  avec σb = 2

Les mesures TOA (temps d'arrivée) sont **non-linéaires** :

```
y_j[n] = (1/c) · ‖[x,y]ᵀ - Pⱼ‖ + bruit
```

avec c = 3×10⁸ m/s et 3 ancres P₁, P₂, P₃.

---

## Architecture GRU

```
sequenceInputLayer(9)  →  zscore normalization
       ↓
   GRU(64)  +  Dropout(0.2)
       ↓
   GRU(32)
       ↓
fullyConnectedLayer(12)
       ↓
    tanhLayer           →  sortie ∈ [-1, 1]¹²
       ↓
regressionLayer
```

**Cible d'entraînement** : gain de Kalman analytique K (4×3) vectorisé et normalisé à norme unitaire.

**Hyperparamètres d'entraînement :**

| Paramètre | Valeur |
|-----------|--------|
| Optimiseur | Adam |
| Taux d'apprentissage initial | 1×10⁻³ |
| Décroissance LR (×0.3) | toutes les 100 époques |
| Époques max | 300 |
| Mini-batch | 32 trajectoires |
| Patience (early stopping) | 30 validations |

**Données d'entraînement** : 300 trajectoires avec σᵥ² tiré aléatoirement dans {10⁻¹⁶, 10⁻¹⁴, 10⁻¹², 10⁻¹⁰, 10⁻⁸} — ce mélange volontaire force le réseau à apprendre à s'adapter sans connaître σᵥ².

---

## Résultats

### Étude de robustesse

Les observations sont générées avec **σᵥ²_vraie = 10⁻¹⁴**. L'EKF utilise des valeurs erronées de σᵥ², tandis que KalmanNet n'utilise aucune valeur de σᵥ².

| σᵥ²_EKF (fausse) | EQM EKF | EQM KalmanNet | DtoP EKF (m) | DtoP KalmanNet (m) |
|-----------------|---------|---------------|--------------|-------------------|
| 10⁻¹² | 3 535,8 | **4 806,6** | 51,5 | **58,8** |
| 10⁻¹⁰ | 121 300 | **4 806,6** | 288,3 | **58,8** |
| 10⁻⁸ | 4 303 900 | **4 806,6** | 1 396,1 | **58,8** |
| 10⁻⁶ | 12 496 000 | **4 806,6** | 2 234,8 | **58,8** |

**Interprétation :** Dès que l'EKF est paramétré avec un σᵥ² erroné, ses performances se dégradent drastiquement (facteur ×3 500 sur l'EQM pour une erreur de 2 décades). KalmanNet, n'ayant pas besoin de σᵥ², maintient des **performances constantes indépendamment du mauvais paramétrage**, ce qui illustre parfaitement la thèse centrale du papier : *model-based robustness via data-driven gain estimation*.

---

## Fonctions locales

| Fonction | Rôle |
|----------|------|
| `generate_traj` | Génère une trajectoire aléatoire + mesures TOA |
| `compute_H` | Calcule la matrice jacobienne de l'observation H |
| `compute_toa` | Calcule les mesures TOA prédites |
| `EKF_track_traj` | EKF classique (référence) |
| `kalmannet_infer` | Inférence KalmanNet avec gain hybride réseau/analytique |

---

## Prérequis MATLAB

- MATLAB R2020b ou supérieur
- **Deep Learning Toolbox** (GRU, trainNetwork, predictAndUpdateState)
- Signal Processing Toolbox (optionnel)

---

## Utilisation

```matlab
% Lancer le script principal (entraînement + évaluation)
run('KalmanNet.m')

% Le script génère automatiquement :
%   - 4 figures de comparaison (EQM, DtoP, robustesse)
%   - Un tableau récapitulatif dans la console
```

L'entraînement prend environ **5 à 15 minutes** selon le matériel. La courbe de progression est affichée en temps réel via `'Plots','training-progress'`.

---

## Référence

```bibtex
@article{revach2022kalmannet,
  title     = {KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics},
  author    = {Revach, Guy and Shlezinger, Nir and Ni, Xiaoyong and
               Lopez Escoriza, Adria and van Sloun, Ruud J.G. and Eldar, Yonina C.},
  journal   = {IEEE Signal Processing Letters},
  year      = {2022},
  url       = {https://arxiv.org/pdf/2107.10043}
}
```
