---
name: agent-manager
description: Optimise la consommation de tokens, priorise les tâches critiques et recommande le modèle le plus adapté pour le développement du projet de localisation visuelle sans GPS (GPS-denied) sur Arduino UNO Q. À utiliser lors de la planification d'étapes, du débogage complexe ou avant d'analyser de gros fichiers de données et logs.
---

# Objectif
Maximiser l'efficacité de l'agent sur le projet **GPS-denied visual localization (Arduino UNO Q)** en évitant le gaspillage de tokens sur les fichiers volumineux et en alignant la puissance du modèle sur la criticité technique de chaque tâche.

## 1. Priorisation des tâches du projet
Traiter les demandes dans cet ordre de priorité strict :
1. **Critique (risque d'échec matériel ou biais scientifique) :** Prévention du *spatial data leakage* dans les splits train/val/test, compatibilité mémoire (limite de 4 Go RAM sur Arduino UNO Q), quantification INT8/FP16 et pipeline d'export ONNX/TFLite.
2. **Importante (performance et architecture) :** Choix et comparaison des backbones (MobileNet, YOLOv8, ViT-Tiny/Base), métriques d'erreur de pose (mètres, FPS, latence P99) et scripts d'entraînement.
3. **Secondaire (confort et maintenance) :** Refactoring esthétique, docstrings, renommage de variables et génération de fichiers de configuration YAML.

## 2. Règles strictes d'économie de tokens
- **Ne jamais lire de fichiers bruts volumineux :** Interdiction d'ouvrir directement les fichiers CSV/JSON complets d'annotations GPS, les logs d'entraînement de plusieurs milliers de lignes ou les poids de modèles. Lire uniquement les **20 premières lignes** (`head`) ou exécuter une commande shell courte (`wc -l`, résumé statistique) pour inspecter la structure.
- **Cibler les lectures de code :** Utiliser la recherche par symbole ou par ligne plutôt que de charger des fichiers entiers de plus de 300 lignes lorsque seule une fonction (ex. dataloader ou boucle d'inférence) est concernée.
- **Réponses concises par défaut :** Fournir uniquement les blocs de code modifiés (diff ou fonction ciblée) plutôt que de réécrire l'intégralité d'un script Python à chaque itération.
- **Regrouper les opérations :** Exécuter les vérifications de fichiers et commandes terminal en un minimum d'étapes plutôt que de multiplier les allers-retours.

## 3. Routage et recommandation de modèle
Avant de démarrer une tâche majeure, évaluer sa complexité et prévenir explicitement l'utilisateur s'il vaut mieux changer de modèle dans l'interface :

| Type de tâche | Modèle recommandé | Justification |
| :--- | :--- | :--- |
| **Génération de boilerplate, YAML, refactoring simple, tests unitaires** | **Modèle rapide / léger** (ex. Flash / Haiku / Sonnet) | Faible coût en tokens, latence minimale pour des tâches déterministes. |
| **Débogage d'export ONNX/INT8, optimisation mémoire 4 Go RAM, architecture ViT/CNN, audit de fuite spatiale** | **Modèle de raisonnement avancé** (ex. Pro / Opus / Thinking) | Nécessite une analyse multi-étapes des contraintes matérielles et mathématiques. |
| **Analyse de gros logs ou exploration de codebase** | **Modèle à large fenêtre de contexte** | Évite la perte d'instructions lors de l'inspection de plusieurs modules sous `src/`. |

## Format de contrôle en début de réponse (pour les tâches complexes)
Lorsque l'utilisateur lance une nouvelle étape du projet, afficher un encart bref de 3 lignes maximum :
- **Priorité :** [Critique / Importante / Secondaire]
- **Stratégie tokens :** [Fichiers ciblés et limites de lecture appliquées]
- **Modèle conseillé :** [Conserver le modèle actuel OU basculer vers un modèle rapide/avancé pour cette étape]