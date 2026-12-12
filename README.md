# SMS Spam Detection with MLflow

## 1. Présentation du projet

Ce projet consiste à développer un système de classification automatique des SMS. Il permet de distinguer les messages normaux (Ham) des messages indésirables (Spam) à l'aide du Machine Learning.

## 2. Dataset

Dataset : SMS Spam Collection

- Nombre initial de messages : 5 572
- Nombre de messages après nettoyage : 5 169
- Classe Ham : 4 516
- Classe Spam : 653
- Variable cible : `label`
- Variable textuelle : `sms`

## 3. Prétraitement

Les opérations réalisées :

- Conversion en minuscules.
- Suppression des URLs et des emails.
- Suppression des nombres et caractères spéciaux.
- Tokenisation.
- Suppression des stopwords.
- Stemming avec PorterStemmer.

## 4. Modèles utilisés

Quatre algorithmes ont été comparés :

- Multinomial Naive Bayes
- Logistic Regression
- LinearSVC
- Random Forest

LinearSVC a obtenu les meilleurs résultats lors de la comparaison initiale.

Une optimisation avec GridSearchCV a ensuite été réalisée.

## 5. Résultats du modèle optimisé

| Métrique | Résultat |
|---|---:|
| Accuracy | 98.74 % |
| Precision | 96.83 % |
| Recall | 93.13 % |
| F1-score | 94.94 % |

## 6. Suivi avec MLflow

MLflow permet de :

- Suivre les expériences.
- Enregistrer les paramètres et les métriques.
- Comparer les modèles.
- Enregistrer les artifacts.
- Utiliser Autolog.
- Définir une Model Signature.
- Gérer les versions avec Model Registry.
- Utiliser des aliases.

Modèle enregistré : `SMS_Spam_Classifier`

Version optimisée : `2`

Alias : `champion`

## 7. Structure du projet

```text
SMS_Spam_MLflow/
│
├── data/
├── notebooks/
├── models/
├── assets/
├── reports/
├── app.py
├── requirements.txt
└── README.md
```

## 8. Installation et exécution

Créer un environnement virtuel :

```bash
python -m venv venv
```

Activer l'environnement sous Windows :

```bash
venv\Scripts\activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Lancer l'interface Streamlit :

```bash
streamlit run app.py
```

Lancer l'interface MLflow depuis la racine du projet :

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Ouvrir ensuite :

- Streamlit : http://localhost:8501
- MLflow : http://localhost:5000
