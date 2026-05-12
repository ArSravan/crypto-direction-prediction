from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), feature_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["symbol"]),
    ])


def get_candidate_models(random_state: int = 42) -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "SGDClassifier": SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=2000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=50,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            random_state=random_state,
        ),
    }


def build_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])