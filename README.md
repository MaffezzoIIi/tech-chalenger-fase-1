# Sistema Inteligente de Suporte ao Diagnóstico — Saúde Feminina
### IADT Tech Challenge — Fase 1

Sistema de Machine Learning para classificação e detecção de riscos em dados médicos relacionados à saúde da mulher, com foco em diagnóstico de **câncer de mama**.

---

## Descrição do Projeto

Uma rede de hospitais e centros de saúde especializados no atendimento à mulher precisa de um sistema inteligente capaz de auxiliar profissionais de saúde na identificação precoce de condições de risco. Este projeto implementa a base de IA com foco em **Machine Learning supervisionado** para classificação de diagnósticos médicos.

### Dataset Utilizado

**Breast Cancer Wisconsin (Diagnostic) Dataset** — UCI Machine Learning Repository  
- 569 amostras | 30 features | 2 classes: Maligno (M→0) e Benigno (B→1)  
- Features extraídas de imagens digitalizadas de aspiração por agulha fina (FNA) de massa mamária  
- Fonte primária (Kaggle): https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data  
- Formato das colunas: `radius_mean`, `texture_mean`, ..., `radius_se`, ..., `radius_worst`, ...
- Fallback automático via `sklearn.datasets.load_breast_cancer()` (mesmos dados, colunas renomeadas)

---

## Estrutura do Projeto

```
semestre/
├── data/
│   └── breast_cancer.csv          # Dataset exportado em CSV
├── notebooks/
│   └── 01_analise_e_modelagem.ipynb  # Notebook principal
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Pipeline de pré-processamento
│   └── evaluation.py              # Funções de avaliação e visualização
├── models/                        # Modelos treinados (.pkl)
├── reports/
│   └── figures/                   # Gráficos e visualizações exportados
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Instalação e Execução

### Requisitos
- Python 3.11+
- pip
- Conta no Kaggle (para download automático do dataset)

### Configuração da API do Kaggle

1. Acesse [https://www.kaggle.com/settings](https://www.kaggle.com/settings) → seção **"API"** → clique em **"Create New Token"**
2. O arquivo `kaggle.json` será baixado automaticamente
3. Mova-o para o local correto:
   - **Windows:** `C:\Users\<seu_usuario>\.kaggle\kaggle.json`
   - **Linux/macOS:** `~/.kaggle/kaggle.json`
4. Conteúdo do arquivo: `{"username": "seu_usuario", "key": "sua_chave_api"}`

> **Sem credenciais Kaggle?** O sistema usa `sklearn.datasets` como fallback automático — os dados são idênticos e as colunas são renomeadas para o formato Kaggle.

### Opção 1 — Ambiente Local

```bash
# 1. Clone o repositório
git clone <url-do-repositorio>
cd semestre

# 2. Crie e ative um ambiente virtual
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Inicie o JupyterLab
jupyter lab
```

Abra o notebook em `notebooks/01_analise_e_modelagem.ipynb` e execute todas as células.

### Opção 2 — Docker

```bash
# Build da imagem
docker build -t iadt-saude-feminina .

# Execução do container
docker run -p 8888:8888 -v $(pwd):/app iadt-saude-feminina
```

Acesse `http://localhost:8888` no navegador e abra o notebook.

---

## Técnicas e Modelos Utilizados

| Etapa                   | Técnica/Ferramenta                          |
|-------------------------|---------------------------------------------|
| Exploração (EDA)        | pandas, seaborn, matplotlib                 |
| Análise de correlação   | Heatmap (Pearson)                           |
| Pré-processamento       | StandardScaler, LabelEncoder, train_test_split |
| Tratamento de desbalanceamento | SMOTE (se necessário)              |
| Modelo 1                | Regressão Logística                         |
| Modelo 2                | Random Forest                               |
| Modelo 3                | K-Nearest Neighbors (KNN)                   |
| Avaliação               | Accuracy, Recall, F1-score, ROC-AUC         |
| Validação               | Cross-validation estratificada (5-fold)     |
| Explicabilidade         | Feature Importance + SHAP                   |

---

## Resultados

Os resultados completos — incluindo gráficos, métricas comparativas e análise crítica — estão documentados diretamente no notebook `notebooks/01_analise_e_modelagem.ipynb`.

**Métrica principal**: **Recall** — minimiza falsos negativos (paciente com câncer classificado como benigno), que é o erro mais crítico em diagnóstico oncológico.

---

## Observações Importantes

- O sistema é uma ferramenta de **suporte à decisão**, não substitui o julgamento clínico.
- O médico sempre deve ter a palavra final no diagnóstico.
- Os modelos foram treinados exclusivamente com dados do dataset Wisconsin. Generalização para outras populações requer validação adicional.

---

## Tecnologias

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Jupyter](https://img.shields.io/badge/JupyterLab-4.2-orange)
