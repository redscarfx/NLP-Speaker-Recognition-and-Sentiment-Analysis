# Projet TAL – Classification de textes

## Présentation générale  
Ce projet a été réalisé dans le cadre du **Master DAC (2024/2025) à Sorbonne Université**, sous l’encadrement de **Laure Soulier**.  
Il porte sur l’**application de méthodes de traitement automatique du langage naturel (TAL/NLP)** à deux tâches principales :  

1. **Classification de critiques de films** en sentiments *positif* ou *négatif*.  
2. **Classification de discours présidentiels français**, visant à distinguer ceux prononcés par **Jacques Chirac** et **François Mitterrand**.  

Le projet explore différentes stratégies de **prétraitement textuel**, de **représentation vectorielle** (embeddings, TF-IDF) et d’**apprentissage supervisé** (régression logistique, SVM, réseaux de neurones).  

---

##  Fonctionnalités principales  

### 1. Classification des critiques de films  
- Prétraitement :  
  - Normalisation (minuscules, suppression ponctuation, lemmatisation/stemming)  
  - Élimination des stopwords  
  - Encodage des séquences textuelles  
- Approches implémentées :  
  - **Embeddings GloVe 50d + LSTM bidirectionnel**  
  - **TF-IDF + régression logistique** (sur petit et grand ensemble)  

### 2. Classification des discours présidentiels  
- Prétraitement spécifique au français (lemmatisation FrenchPorter, suppression accents, stopwords FR).  
- Gestion du déséquilibre des classes :  
  - **Suréchantillonnage (SMOTE)**  
  - **Sous-échantillonnage partiel de la classe majoritaire**  
- Modèles testés :  
  - **TF-IDF + SGDClassifier**  
  - **TF-IDF + SVM linéaire**  
  - **TF-IDF + SGDClassifier avec réduction de la classe positive**  

---

##  Résultats principaux  

### Critiques de films  
| Approche | F1-score (local) | F1-score (plateforme) | Accuracy (plateforme) |
|----------|------------------|------------------------|------------------------|
| GloVe + LSTM | 88,4 | 74,4 | 77,5 |
| TF-IDF + LogReg (petit) | 0,82 | 79,5 | 80,4 |
| TF-IDF + LogReg (grand) | 0,89 | 93,8 | 93,8 |

### Discours présidentiels  
| Approche | F1-score (plateforme) | ROC-AUC | AP |
|----------|------------------------|---------|----|
| TF-IDF + SMOTE + SGD | 29,1 | 64,6 | 24,9 |
| TF-IDF + SMOTE + SVM | 47,4 | 82,5 | 49,9 |
| TF-IDF + Réduction classe majoritaire + SGD | 54,5 | 87,3 | 61,6 |

