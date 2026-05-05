"""
evaluation.py
-------------
Funções reutilizáveis de avaliação e visualização de modelos de classificação.

Funções exportadas:
  - print_metrics(y_true, y_pred, y_proba, model_name)
  - plot_confusion_matrix(y_true, y_pred, model_name, ax)
  - plot_roc_curve(y_true, y_proba_dict, ax)
  - compare_models(results_dict)
  - plot_feature_importance(model, feature_names, top_n, ax)
  - plot_shap_values(model, X_train, X_test, feature_names, max_display)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Métricas textuais
# ---------------------------------------------------------------------------

def print_metrics(
    y_true,
    y_pred,
    y_proba=None,
    model_name: str = "Modelo",
) -> dict:
    """Imprime e retorna as principais métricas de classificação."""
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    print(f"\n{'─' * 45}")
    print(f"  {model_name}")
    print(f"{'─' * 45}")
    print(f"  Accuracy :  {acc:.4f}")
    print(f"  Recall   :  {rec:.4f}")
    print(f"  F1-score :  {f1:.4f}")
    if auc is not None:
        print(f"  ROC-AUC  :  {auc:.4f}")
    print(f"{'─' * 45}")
    print(classification_report(y_true, y_pred, target_names=["Maligno", "Benigno"], zero_division=0))

    return {"model": model_name, "accuracy": acc, "recall": rec, "f1": f1, "roc_auc": auc}


# ---------------------------------------------------------------------------
# Matriz de confusão
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name: str = "Modelo",
    ax=None,
    save: bool = True,
) -> None:
    """Plota a matriz de confusão com anotações."""
    cm = confusion_matrix(y_true, y_pred)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Maligno", "Benigno"],
        yticklabels=["Maligno", "Benigno"],
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {model_name}", fontsize=11, pad=8)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")

    if own_fig:
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"cm_{model_name.lower().replace(' ', '_')}.png"
            plt.savefig(path, dpi=150)
            print(f"Figura salva: {path}")
        plt.show()


# ---------------------------------------------------------------------------
# Curva ROC
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true,
    y_proba_dict: dict,
    ax=None,
    save: bool = True,
) -> None:
    """Plota curvas ROC para um ou mais modelos.

    Parameters
    ----------
    y_proba_dict : dict
        {nome_modelo: array de probabilidades da classe positiva}
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 5))

    for name, proba in y_proba_dict.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Falso Positivo (FPR)")
    ax.set_ylabel("Verdadeiro Positivo (TPR)")
    ax.set_title("Curvas ROC — Comparação de Modelos", fontsize=11)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    if own_fig:
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "roc_curves.png"
            plt.savefig(path, dpi=150)
            print(f"Figura salva: {path}")
        plt.show()


# ---------------------------------------------------------------------------
# Comparação tabular de modelos
# ---------------------------------------------------------------------------

def compare_models(results: list[dict]) -> pd.DataFrame:
    """Recebe lista de dicts retornados por `print_metrics` e exibe tabela comparativa."""
    df = pd.DataFrame(results).set_index("model")
    df = df[["accuracy", "recall", "f1", "roc_auc"]].round(4)
    df.columns = ["Accuracy", "Recall", "F1-score", "ROC-AUC"]
    print("\n=== Comparação dos Modelos ===")
    print(df.to_string())
    return df


# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 15,
    model_name: str = "Random Forest",
    ax=None,
    save: bool = True,
) -> None:
    """Plota as top_n features mais importantes de um modelo tree-based."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 5))

    colors = sns.color_palette("Blues_r", n_colors=top_n)
    ax.barh(
        range(top_n),
        importances[indices][::-1],
        color=colors[::-1],
        edgecolor="none",
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices][::-1], fontsize=9)
    ax.set_xlabel("Importância")
    ax.set_title(f"Top {top_n} Features Mais Importantes — {model_name}", fontsize=11)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="x", alpha=0.3)

    if own_fig:
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"feature_importance_{model_name.lower().replace(' ', '_')}.png"
            plt.savefig(path, dpi=150)
            print(f"Figura salva: {path}")
        plt.show()


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def plot_shap_values(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    max_display: int = 15,
    model_name: str = "Modelo",
    save: bool = True,
) -> None:
    """Gera o SHAP summary plot para o modelo fornecido."""
    try:
        import shap
    except ImportError:
        print("Pacote 'shap' não instalado. Execute: pip install shap")
        return

    print(f"\nCalculando valores SHAP para {model_name}...")

    # TreeExplainer funciona para modelos baseados em árvores
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        X_plot = X_test
    except Exception:
        # Fallback para KernelExplainer (mais lento)
        background = shap.sample(X_train, min(100, len(X_train)))
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test[:50])
        X_plot = X_test[:50]

    # Resolve diferentes formatos de retorno do SHAP para classificação.
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values.values if hasattr(shap_values, "values") else shap_values
        if isinstance(sv, np.ndarray) and sv.ndim == 3:
            # Formatos comuns: (n_amostras, n_features, n_classes) ou
            # (n_classes, n_amostras, n_features)
            if sv.shape[0] == len(X_plot):
                class_idx = 1 if sv.shape[2] > 1 else 0
                sv = sv[:, :, class_idx]
            else:
                class_idx = 1 if sv.shape[0] > 1 else 0
                sv = sv[class_idx]

    n_rows = min(len(X_plot), len(sv))
    X_plot = X_plot[:n_rows]
    sv = sv[:n_rows]

    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        sv,
        X_plot,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.gca().set_title(f"SHAP Summary Plot — {model_name}", fontsize=11, pad=10)
    plt.tight_layout()
    if save:
        path = FIGURES_DIR / f"shap_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Figura salva: {path}")
    plt.show()
