import src.config as cfg
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def make_model(name: str):
    name = name.upper()
    if name == "LOGREG":
        return LogisticRegression(max_iter=2000, n_jobs=None)

    if name == "RANDOM_FOREST":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=cfg.SEED,
            n_jobs=1,          # <-- IMPORTANT: avoid Colab freezing
            verbose=0
        )

    if name == "GRADIENT_BOOSTING":
        return GradientBoostingClassifier(random_state=cfg.SEED)

    raise ValueError(f"Unknown model: {name}")
