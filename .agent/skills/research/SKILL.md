---
name: research
description: >-
  Mène des recherches techniques (état de l'art, papiers, modèles, datasets,
  architectures Edge AI / Visual Place Recognition) puis les traduit en
  implémentations concrètes et mesurées sur les axes Modèle, Data et
  Architecture dans le projet Arduino UNO Q. À utiliser lorsque l'utilisateur
  demande de rechercher des solutions, comparer des approches, prototyper ou
  implémenter une amélioration issue de la recherche.
---

# Research & Implementation Skill (Modèle, Data, Architecture)

Workflow structuré pour passer d'une question de recherche (papier, dépôt, benchmark, technique Edge AI) à une implémentation vérifiée dans `prototype_atlas_ai` sous contrainte **Arduino UNO Q** (4 Go RAM, ARM64 CPU, sans PyTorch sur l'edge).

---

## Phase 1 — Cadrage & Recherche ciblée

1. **Définir l'hypothèse et les métriques cibles** avant de chercher :
   - Quel problème résoudre ? (ex. précision Recall@K en mètres, dérive FOV webcam, latence P99, empreinte RAM/Flash, robustesse jour/nuit).
2. **Rechercher via `search_web`** selon l'axe concerné :
   - **Modèle :** backbones VPR légers (CosPlace, EigenPlaces, MixVPR, MegaLoc, MobileNetV3, ViT-Tiny), agrégation (GeM, NetVLAD, BoQ), quantification INT8 statique/dynamique, pruning / BN-folding, compatibilité opérateurs ONNX Runtime / ARM64.
   - **Data :** collecte street-level (Mapillary, KartaView), projection équirectangulaire / cubemap / multi-FOV, filtrage spatial, augmentations (perspective, éclairage, occultation), protocoles d'évaluation **sans fuite spatiale** (*spatial/temporal disjoint splits*).
   - **Architecture :** séparation stricte `pc_pipeline/` vs `edge_app/`, indexation vectorielle compacte (`float16`, quantification produit, recherche approximative ou BLAS), fusion multi-vues, calibration caméra.
3. **Restituer une synthèse décisionnelle concise** avant les gros changements :
   - Tableau comparatif (Approche | Gain attendu | Impact RAM/Latence Edge | Complexité d'intégration | Sources/URLs).
   - Recommander une option principale alignée sur les contraintes matérielles.

---

## Phase 2 — Plan d'implémentation par axe

Avant de modifier le code, vérifier la cohérence sur les 3 axes :

### 1. Axe Modèle (`pc_pipeline/3_export_and_build_db.py`, `config.yaml`)
- Paramétrer le backbone, la dimension d'embedding et la résolution dans `config.yaml` (`model:`).
- Vérifier que les couches sont exportables en ONNX statique (ex. remplacer les opérations dynamiques comme `F.avg_pool2d` variable dans `GeM` par `ReduceMean` statique).
- Vérifier la parité numérique PyTorch ↔ ONNX FP32 ↔ INT8 (similarité cosinus) et le support effectif des noyaux CPU (`ConvInteger` vs `quantize_static` avec calibration vs `MatMul`/`Gemm`).

### 2. Axe Data (`pc_pipeline/1_fetch_mapillary.py`, `pc_pipeline/2_slice_panoramas.py`, `config.yaml`)
- Centraliser les hyperparamètres géographiques et de projection dans `config.yaml` (`geo:`, `panorama:`).
- **Règle critique anti-fuite :** ne jamais évaluer les performances de localisation uniquement sur les coupes exactes déjà indexées dans `taipei_db.npz`. Toujours constituer un jeu de requête disjoint (autre séquence temporelle, décalage spatial connu ou captures terrain géolocalisées).
- Garantir la cohérence géométrique entre les coupes de référence (FOV, ratio 1:1) et l'optique réelle de la caméra USB.

### 3. Axe Architecture (`edge_app/locate.py`, `config.py`, `config.yaml`)
- **Séparation stricte :** `edge_app/` ne doit jamais importer PyTorch, Torchvision ou des dépendances lourdes (`requirements_edge.txt` minimal uniquement).
- **Symétrie de prétraitement :** toute modification de crop, resize, normalisation ou ordre des canaux dans `pc_pipeline/` doit être répliquée à l'identique dans `edge_app/locate.py`.
- **Budget mémoire (4 Go RAM) :** évaluer la taille de la base en RAM (`N × vues × dim × 4` octets en `float32`) et la compatibilité standalone sur UNO Q (fallback dans `config.py` / `locate.py`).

---

## Phase 3 — Implémentation incrémentale
Cette phase se fait toujours sous l'approbation de l'utilisateur.
Appliquer les changements dans cet ordre :
1. **`config.yaml` & `config.py`** : ajouter les nouveaux paramètres et leur parsing typé (avec valeurs par défaut sûres).
2. **`pc_pipeline/`** : implémenter collecte/prétraitement/export/indexation (compatible `--config`).
3. **`edge_app/`** : adapter l'inférence, le chargement DB ou le matching sans casser le mode standalone ni les flags existants (`--camera`, `--test-dir`, `--int8`, `--config`).
4. **Dépendances & docs** : mettre à jour `requirements_pc.txt` / `requirements_edge.txt` et `README.md` si de nouveaux modules ou CLI apparaissent.

---

## Phase 4 — Vérification & Benchmark (obligatoire)

Valider toute implémentation de recherche avant de conclure :
1. **Contrôle statique :** compiler les fichiers modifiés (`python3 -m py_compile ...`) et tester le chargement de `config.yaml` (y compris avec `--config`).
2. **Validation ONNX (si modèle modifié) :** `onnx.checker.check_model`, test `CPUExecutionProvider` sur FP32 et INT8, cosinus PyTorch ↔ ONNX.
3. **Évaluation Baseline vs Variante :** comparer sur le même jeu disjoint :
   - **Précision :** Recall@1 / Recall@3 (à 10 m, 25 m, 50 m) et erreur médiane / P90 en mètres.
   - **Edge :** taille des artefacts (Mo), RAM pic estimée, latence P50/P99 (`prep`, `inference`, `matching`).

> **Rappel :** Respecter les règles d'économie de tokens de `agent-manager` lors de l'exploration de gros fichiers de métadonnées (`metadata.json`), logs ou poids `.onnx`.
