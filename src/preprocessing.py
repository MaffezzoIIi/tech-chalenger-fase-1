"""
preprocessing.py
----------------
Pipeline de pré-processamento de dados médicos para o Tech Challenge IADT Fase 1.

Responsabilidades:
  - Carregamento do dataset via Kaggle API (com fallback sklearn)
  - Limpeza: remoção de colunas desnecessárias, tratamento de valores ausentes
  - Encoding de variáveis categóricas
  - Escalonamento de features numéricas
  - Análise de correlação
  - Divisão treino/teste estratificada

Configuração do Kaggle API:
  1. Acesse https://www.kaggle.com/settings → "API" → "Create New Token"
  2. Salve o arquivo kaggle.json em:
     - Windows: C:\\Users\\<user>\\.kaggle\\kaggle.json
     - Linux/macOS: ~/.kaggle/kaggle.json
  3. O arquivo deve conter: {"username": "...", "key": "..."}
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Kaggle dataset identifier
KAGGLE_DATASET = "uciml/breast-cancer-wisconsin-data"
KAGGLE_FILE    = "data.csv"


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _rename_sklearn_to_kaggle(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia colunas do formato sklearn ('mean radius') para Kaggle ('radius_mean')."""
    rename = {}
    for col in df.columns:
        if col in ("diagnosis", "target"):
            continue
        parts = col.split(" ", 1)
        if len(parts) == 2:
            stat, feat = parts
            feat_clean = feat.replace(" ", "_")
            if stat == "mean":
                rename[col] = f"{feat_clean}_mean"
            elif stat == "worst":
                rename[col] = f"{feat_clean}_worst"
        elif col.endswith(" error"):
            feat_clean = col[:-6].replace(" ", "_")
            rename[col] = f"{feat_clean}_se"
    return df.rename(columns=rename)


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """Carrega o dataset Breast Cancer Wisconsin.

    Prioridade:
      1. `csv_path` informado e arquivo existente → lê direto
      2. Cache local em data/breast_cancer.csv → lê direto
      3. Download via Kaggle API (uciml/breast-cancer-wisconsin-data)
      4. Fallback: sklearn.datasets.load_breast_cancer (sem credenciais Kaggle)

    Colunas padronizadas no formato Kaggle: radius_mean, texture_mean, etc.
    diagnosis: 'M' (Maligno=0) e 'B' (Benigno=1) — codificado em encode_target().
    """
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "breast_cancer.csv"

    # 1. CSV explicitamente fornecido
    if csv_path is not None:
        path = Path(csv_path)
        if path.exists():
            df = pd.read_csv(path)
            print(f"Dataset carregado de: {path}  ({df.shape[0]} linhas, {df.shape[1]} colunas)")
            return df
        print(f"Aviso: '{csv_path}' não encontrado. Tentando Kaggle / cache...")

    # 2. Cache local já existente
    if out_path.exists():
        df = pd.read_csv(out_path)
        print(f"Dataset carregado do cache: {out_path}  ({df.shape[0]} linhas, {df.shape[1]} colunas)")
        return df

    # 3. Download via Kaggle API
    try:
        import kaggle  # noqa: F401 — dispara ImportError se não instalado
        kaggle.api.authenticate()
        print(f"Baixando dataset do Kaggle: {KAGGLE_DATASET} ...")
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(out_dir),
            unzip=True,
            quiet=False,
        )
        downloaded = out_dir / KAGGLE_FILE
        if downloaded.exists():
            df = pd.read_csv(downloaded)
            df.to_csv(out_path, index=False)
            downloaded.unlink()
            print(f"Dataset salvo em: {out_path}  ({df.shape[0]} linhas, {df.shape[1]} colunas)")
            return df
        raise FileNotFoundError(f"Arquivo '{KAGGLE_FILE}' não encontrado após download.")

    except Exception as e:
        print(f"⚠  Kaggle indisponível ({type(e).__name__}: {e}).")
        print("   → Usando sklearn.datasets como fallback (mesmos dados, colunas renomeadas).\n")

    # 4. Fallback: sklearn
    from sklearn.datasets import load_breast_cancer
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df.rename(columns={"target": "diagnosis"}, inplace=True)
    # Normaliza diagnóstico para formato Kaggle (0→'M', 1→'B')
    df["diagnosis"] = df["diagnosis"].map({0: "M", 1: "B"})
    # Renomeia features para o formato Kaggle
    df = _rename_sklearn_to_kaggle(df)
    df.to_csv(out_path, index=False)
    print(f"Dataset sklearn salvo em formato Kaggle: {out_path}  ({df.shape[0]} linhas, {df.shape[1]} colunas)")
    return df


# ---------------------------------------------------------------------------
# Limpeza
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Realiza limpeza básica do dataframe.

    - Remove colunas de ID (não preditivas)
    - Substitui valores infinitos por NaN e depois imputa com mediana
    - Remove duplicatas
    """
    df = df.copy()

    # Remove coluna ID se presente (Wisconsin Kaggle inclui coluna 'id')
    id_cols = [c for c in df.columns if c.lower() in ("id", "unnamed: 32")]
    if id_cols:
        df.drop(columns=id_cols, inplace=True)
        print(f"Colunas removidas (ID/desnecessárias): {id_cols}")

    # Troca infinitos por NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Verifica nulos
    nulls = df.isnull().sum()
    if nulls.any():
        print("\nValores ausentes detectados:")
        print(nulls[nulls > 0].to_string())
        # Imputa com mediana para numéricas
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        print("→ Imputados com mediana das colunas numéricas.")
    else:
        print("Sem valores ausentes.")

    # Remove duplicatas
    before = len(df)
    df.drop_duplicates(inplace=True)
    removed = before - len(df)
    if removed:
        print(f"Duplicatas removidas: {removed}")

    return df


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_target(df: pd.DataFrame, target_col: str = "diagnosis") -> pd.DataFrame:
    """Converte a coluna alvo para numérico.

    Mapeamento explícito: 'M' (Maligno) → 0 | 'B' (Benigno) → 1
    Mantém a convenção do sklearn (0 = classe de risco, 1 = benigno).
    Se a coluna já for numérica, não altera.
    """
    df = df.copy()
    if df[target_col].dtype == object:
        mapping = {"M": 0, "B": 1}
        unknown = set(df[target_col].unique()) - set(mapping)
        if unknown:
            raise ValueError(f"Valores inesperados em '{target_col}': {unknown}. Esperado 'M'/'B'.")
        df[target_col] = df[target_col].map(mapping)
        print(f"Encoding aplicado em '{target_col}': M → 0 (Maligno), B → 1 (Benigno)")
    return df


# ---------------------------------------------------------------------------
# Divisão e escalonamento
# ---------------------------------------------------------------------------

def split_and_scale(
    df: pd.DataFrame,
    target_col: str = "diagnosis",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Divide o dataset em treino/teste e aplica StandardScaler nas features.

    Returns
    -------
    X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print(f"\nDivisão treino/teste: {X_train_sc.shape[0]} treino | {X_test_sc.shape[0]} teste")
    print(f"Distribuição alvo no treino:  {dict(pd.Series(y_train).value_counts().sort_index())}")
    print(f"Distribuição alvo no teste:   {dict(pd.Series(y_test).value_counts().sort_index())}")

    return X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names


# ---------------------------------------------------------------------------
# Função de conveniência: pipeline completo
# ---------------------------------------------------------------------------

def run_pipeline(
    csv_path: str | None = None,
    target_col: str = "diagnosis",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Executa o pipeline completo de pré-processamento.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, feature_names, df_clean
    """
    df = load_dataset(csv_path)
    df = clean_data(df)
    df = encode_target(df, target_col)
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(
        df, target_col, test_size, random_state
    )
    return X_train, X_test, y_train, y_test, scaler, feature_names, df
