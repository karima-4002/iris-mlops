import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def train():
    # 1. Charger le dataset Iris
    X, y = load_iris(return_X_y=True)

    # 2. Diviser les données : 80% entraînement, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3. Configurer MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Iris-MLOps")

    # 4. Définir les modèles à comparer
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    best_score = -1
    best_model = None
    best_name = None

    # 5. Entraîner et évaluer chaque modèle
    for name, model in models.items():
        with mlflow.start_run(run_name=name):

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            accuracy = accuracy_score(y_val, predictions)

            f1 = f1_score(
                y_val,
                predictions,
                average="macro",
            )

            # Enregistrer les paramètres et les métriques
            mlflow.log_param("model_type", name)
            mlflow.log_params(model.get_params())

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_macro", f1)

            # Enregistrer le modèle dans MLflow
            mlflow.sklearn.log_model(
                model,
                name="model",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            print(f"\nModel: {name}")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1-score: {f1:.4f}")

            # Sélectionner le meilleur modèle
            if f1 > best_score:
                best_score = f1
                best_model = model
                best_name = name

    # 6. Afficher le meilleur modèle
    print("\n-----------------------------")
    print("Best model:", best_name)
    print("F1-score:", best_score)
    print("-----------------------------")

    # 7. Vérifier le seuil de performance
    if best_score < 0.90:
        raise ValueError("Model validation failed")

    # 8. Sauvegarder le meilleur modèle
    joblib.dump(best_model, "model.joblib")

    print("\nModel saved successfully: model.joblib")


if __name__ == "__main__":
    train()
