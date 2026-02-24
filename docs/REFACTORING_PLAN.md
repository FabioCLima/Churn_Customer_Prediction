# 📋 Plano de Refatoração - Churn Customer Prediction

> **Objetivo:** Transformar o notebook Jupyter em código de produção seguindo as melhores práticas de MLOps e Engenharia de Software.

---

## 🎯 Visão Geral do Projeto

**Problema de Negócio:**
Identificar clientes de cartão de crédito com maior probabilidade de churn (cancelamento).

**Solução Atual:**
Notebook Jupyter (`src/churn_notebook.ipynb`) com pipeline completo de ML, mas sem aplicação de best practices de engenharia.

**Solução Alvo:**
Código modular, testado, documentado e pronto para produção.

---

## 📦 Stack Tecnológica

### Core Dependencies
```toml
pandas>=3.0.0          # Manipulação de dados
scikit-learn>=1.8.0    # Algoritmos de ML
matplotlib>=3.10.8     # Visualização
seaborn>=0.13.2        # Visualização estatística
joblib>=1.5.3          # Persistência de modelos
shap>=0.49.1           # Explicabilidade de modelos
```

### Development Tools
```toml
ruff>=0.15.0           # Linter + Formatter ultra-rápido
pylint>=4.0.4          # Análise profunda de código (score 10/10)
mypy>=1.19.1           # Type checking estático
pytest>=9.0.2          # Framework de testes profissional
```

### Package Manager

- **uv** - Gerenciador de pacotes Python ultra-rápido (escrito em Rust)
- Comandos principais:
  - `uv sync` - Sincronizar dependências
  - `uv add <package>` - Adicionar pacote
  - `uv run <command>` - Executar comando no ambiente

---

## 🏗️ Estrutura de Arquivos

```
Churn_Customer_Prediction/
├── data/
│   └── bank_data.csv              # Dataset original
├── images/
│   ├── eda/                        # Gráficos de EDA
│   └── results/                    # Métricas e resultados
├── logs/
│   └── churn_library.log           # Logs de execução e testes
├── models/
│   ├── rfc_model.pkl              # Random Forest treinado
│   └── logistic_model.pkl         # Logistic Regression treinado
├── src/
│   ├── constants.py                # ⭐ NOVO: Constantes do projeto
│   ├── churn_library.py            # ⭐ Biblioteca principal (funções)
│   ├── churn_notebook.ipynb        # Notebook original (referência)
│   └── Guide.ipynb                 # Guia do curso
├── tests/
│   └── churn_script_logging_and_tests.py  # ⭐ Testes com pytest
├── .gitignore                      # ⭐ Arquivos ignorados pelo git
├── pyproject.toml                  # ⭐ Configuração do projeto
├── requirements.txt                # ⭐ Dependências (gerado do pyproject.toml)
└── README.md                       # ⭐ Documentação completa
```

---

## 🔄 Pipeline de ML (do Notebook)

### 1️⃣ **Data Loading**
- Carrega `bank_data.csv` (10.127 linhas, 22 colunas)
- Cria feature target `Churn` a partir de `Attrition_Flag`

### 2️⃣ **EDA (Exploratory Data Analysis)**
- Histogramas: `Churn`, `Customer_Age`
- Bar plot: `Marital_Status`
- Distribuição: `Total_Trans_Ct` (KDE)
- Heatmap de correlação

### 3️⃣ **Feature Engineering**
- **Encoding de Categóricas** (mean encoding por churn):
  - `Gender` → `Gender_Churn`
  - `Education_Level` → `Education_Level_Churn`
  - `Marital_Status` → `Marital_Status_Churn`
  - `Income_Category` → `Income_Category_Churn`
  - `Card_Category` → `Card_Category_Churn`

- **Features Finais** (19 colunas):
  - 14 numéricas originais
  - 5 categóricas encodadas

### 4️⃣ **Model Training**
- **Train/Test Split:** 70/30 (random_state=42)
- **Modelos:**
  - **Random Forest** com GridSearchCV
    - `n_estimators`: [200, 500]
    - `max_features`: ['auto', 'sqrt']
    - `max_depth`: [4, 5, 100]
    - `criterion`: ['gini', 'entropy']
  - **Logistic Regression** (solver='lbfgs', max_iter=3000)

### 5️⃣ **Evaluation**
- Classification reports (train/test)
- ROC curves
- Feature importance plots
- SHAP values

### 6️⃣ **Model Persistence**
- Salva modelos com `joblib` em `./models/`

---

## 📝 Fases de Refatoração

---

## **FASE 1: Setup & Configuração** ⚙️

### **Objetivo:**
Preparar ambiente de desenvolvimento profissional com ferramentas modernas.

### **Tarefas:**

#### ✅ 1.1. Configurar `.gitignore`
**O que fazer:**
- Adicionar padrões para ignorar arquivos temporários, cache, modelos, logs
- Proteger dados sensíveis e arquivos grandes

**Arquivos afetados:** `.gitignore`

---

#### ✅ 1.2. Atualizar `pyproject.toml`
**O que fazer:**
- ✅ Dependências principais já configuradas
- Adicionar configurações de ferramentas:
  - **[tool.ruff]** - Regras de linting/formatting
  - **[tool.pylint]** - Configurações para score 10/10
  - **[tool.mypy]** - Type checking settings
  - **[tool.pytest]** - Configurações de testes

**Arquivos afetados:** `pyproject.toml`

---

#### ✅ 1.3. Gerar `requirements.txt`
**O que fazer:**
- Exportar dependências do `pyproject.toml` para compatibilidade com ambientes que não usam uv
- Sincronizar dependências com uv

**Comandos (usando uv):**
```bash
# Sincronizar todas as dependências (core + dev)
uv sync

# Exportar para requirements.txt (opcional, para compatibilidade)
uv pip freeze > requirements.txt
```

**Arquivos afetados:** `requirements.txt`, `uv.lock`

---

#### ✅ 1.4. Validar instalação

**O que fazer:**

- Verificar que todos os pacotes foram instalados corretamente
- Testar imports básicos

**Comandos (usando uv):**

```bash
# Verificar versões das ferramentas
uv run ruff --version
uv run pylint --version
uv run mypy --version
uv run pytest --version

# Testar imports das bibliotecas principais
python -c "import pandas, sklearn, matplotlib, seaborn, shap, joblib; print('✅ Todas as bibliotecas importadas com sucesso!')"
```

---

## **FASE 2: Constants & Structure** 📁

### **Objetivo:**
Extrair valores hardcoded para arquivo de constantes, melhorando manutenibilidade.

### **Tarefas:**

#### ✅ 2.1. Criar `src/constants.py`
**O que fazer:**
- Extrair todos os valores hardcoded do notebook:
  - Paths de arquivos (data, models, images)
  - Listas de colunas categóricas e quantitativas
  - Parâmetros de modelos (GridSearch params, random_state, test_size)
  - Configurações de plots (figsize, colormaps)

**Exemplo:**
```python
# src/constants.py
from pathlib import Path

# Paths
DATA_PATH = Path("./data/bank_data.csv")
MODELS_DIR = Path("./models")
IMAGES_DIR = Path("./images")
LOGS_DIR = Path("./logs")

# Features
CATEGORICAL_FEATURES = [
    'Gender',
    'Education_Level',
    'Marital_Status',
    'Income_Category',
    'Card_Category'
]

QUANTITATIVE_FEATURES = [
    'Customer_Age',
    'Dependent_count',
    # ... etc
]

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.3

RF_PARAM_GRID = {
    'n_estimators': [200, 500],
    'max_features': ['auto', 'sqrt'],
    'max_depth': [4, 5, 100],
    'criterion': ['gini', 'entropy']
}

# Plot settings
PLOT_FIGSIZE = (20, 10)
HEATMAP_CMAP = 'Dark2_r'
```

**Arquivos afetados:** `src/constants.py` (NOVO)

---

## **FASE 3: Core Library Implementation** 🔨

### **Objetivo:**
Implementar funções modulares e reutilizáveis em `churn_library.py`.

### **Tarefas:**

#### ✅ 3.1. Função `import_data(pth: str) -> pd.DataFrame`
**O que fazer:**
- Ler CSV do path fornecido
- Criar coluna `Churn` a partir de `Attrition_Flag`
- Validar que o DataFrame não está vazio
- Adicionar type hints
- Adicionar docstring completa

**Código do notebook (cell 2, 7):**
```python
df = pd.read_csv(r"./data/bank_data.csv")
df['Churn'] = df['Attrition_Flag'].apply(lambda val: 0 if val == "Existing Customer" else 1)
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.2. Função `perform_eda(df: pd.DataFrame) -> None`
**O que fazer:**
- Gerar e salvar visualizações em `./images/eda/`:
  - Histograma de `Churn`
  - Histograma de `Customer_Age`
  - Bar plot de `Marital_Status` (normalizado)
  - Distribuição de `Total_Trans_Ct` (com KDE)
  - Heatmap de correlação
- Usar constantes para figsize, cmap
- Garantir que o diretório existe (`os.makedirs`)

**Código do notebook (cells 8-12):**
```python
plt.figure(figsize=(20,10))
df['Churn'].hist()
# ... etc
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.3. Função `encoder_helper(df: pd.DataFrame, category_lst: list, response: str) -> pd.DataFrame`
**O que fazer:**
- Generalizar a lógica de encoding do notebook (cell 15)
- Para cada coluna em `category_lst`:
  - Calcular média de `response` por categoria
  - Criar nova coluna `{column}_{response}`
- **Melhorar:** Usar `.map()` em vez de loops for

**Código do notebook (cell 15):**
```python
# ANTES (repetitivo):
gender_lst = []
gender_groups = df.groupby('Gender').mean()['Churn']
for val in df['Gender']:
    gender_lst.append(gender_groups.loc[val])
df['Gender_Churn'] = gender_lst

# DEPOIS (generalizado):
def encoder_helper(df, category_lst, response='Churn'):
    for category in category_lst:
        category_groups = df.groupby(category).mean()[response]
        df[f'{category}_{response}'] = df[category].map(category_groups)
    return df
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.4. Função `perform_feature_engineering(df: pd.DataFrame, response: str) -> tuple`
**O que fazer:**
- Aplicar `encoder_helper` nas features categóricas
- Selecionar colunas finais (`keep_cols` do constants)
- Criar X (features) e y (target)
- Fazer train_test_split
- Retornar (X_train, X_test, y_train, y_test)

**Código do notebook (cells 13-14, 16-17, início de 18):**
```python
y = df['Churn']
X = pd.DataFrame()
X[keep_cols] = df[keep_cols]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.5. Função `train_models(X_train, X_test, y_train, y_test) -> None`
**O que fazer:**
- Treinar Random Forest com GridSearchCV (params do constants)
- Treinar Logistic Regression
- Gerar predições (train e test)
- Salvar modelos com joblib em `./models/`
- Chamar `classification_report_image()` e `feature_importance_plot()`

**Código do notebook (cell 18, 21):**
```python
rfc = RandomForestClassifier(random_state=42)
lrc = LogisticRegression(solver='lbfgs', max_iter=3000)
cv_rfc = GridSearchCV(estimator=rfc, param_grid=param_grid, cv=5)
cv_rfc.fit(X_train, y_train)
lrc.fit(X_train, y_train)
joblib.dump(cv_rfc.best_estimator_, './models/rfc_model.pkl')
joblib.dump(lrc, './models/logistic_model.pkl')
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.6. Função `classification_report_image(...) -> None`
**O que fazer:**
- Gerar classification reports para ambos os modelos (train/test)
- Salvar como imagens em `./images/results/`:
  - `rf_classification_report.png`
  - `lr_classification_report.png`
- Usar `plt.text()` para renderizar texto do sklearn's `classification_report()`

**Código do notebook (cells 27-28):**
```python
plt.text(0.01, 1.25, str('Random Forest Train'), ...)
plt.text(0.01, 0.05, str(classification_report(y_test, y_test_preds_rf)), ...)
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.7. Função `feature_importance_plot(model, X_data, output_pth) -> None`
**O que fazer:**
- Calcular feature importances do modelo
- Criar bar plot ordenado
- Salvar em `output_pth`
- **BONUS:** Adicionar SHAP summary plot

**Código do notebook (cell 26):**
```python
importances = cv_rfc.best_estimator_.feature_importances_
indices = np.argsort(importances)[::-1]
names = [X.columns[i] for i in indices]
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(range(X.shape[1]), names, rotation=90)
```

**Arquivos afetados:** `src/churn_library.py`

---

#### ✅ 3.8. Adicionar Type Hints e Docstrings
**O que fazer:**
- Todas as funções devem ter:
  - Type hints completos (parâmetros e retorno)
  - Docstrings em formato Google/NumPy style
  - Exemplos de uso (opcional)

**Exemplo:**
```python
def import_data(pth: str) -> pd.DataFrame:
    """
    Import data from CSV and create Churn column.

    Args:
        pth: Path to the CSV file

    Returns:
        DataFrame with Churn column added

    Raises:
        FileNotFoundError: If the file doesn't exist
        pd.errors.EmptyDataError: If the file is empty
    """
    pass
```

**Arquivos afetados:** `src/churn_library.py`

---

## **FASE 4: Testing & Logging** ✅

### **Objetivo:**
Criar suite de testes robusta com pytest e logging profissional.

### **Tarefas:**

#### ✅ 4.1. Configurar Logging
**O que fazer:**
- Configurar logger no início de `churn_script_logging_and_tests.py`
- Formato: `'%(asctime)s - %(name)s - %(levelname)s - %(message)s'`
- Output: `./logs/churn_library.log`
- Levels: INFO para sucessos, ERROR para falhas

**Código existente (lines 5-9):**
```python
logging.basicConfig(
    filename='./logs/churn_library.log',
    level=logging.INFO,
    filemode='w',
    format='%(name)s - %(levelname)s - %(message)s'
)
```

**Melhorias:**
- Adicionar timestamp no formato
- Criar fixture do pytest para logging

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.2. Implementar `test_import_data()`
**O que fazer:**
- ✅ Estrutura básica já existe (lines 11-27)
- Melhorar com pytest:
  - Usar fixtures para paths
  - Testar cenários de erro (arquivo inexistente, CSV vazio)
  - Validar schema (colunas esperadas)
  - Verificar que coluna `Churn` foi criada

**Testes a adicionar:**
```python
def test_import_data_success(sample_data_path):
    """Test successful data import"""
    df = import_data(sample_data_path)
    assert df.shape[0] > 0
    assert df.shape[1] > 0
    assert 'Churn' in df.columns

def test_import_data_file_not_found():
    """Test import with non-existent file"""
    with pytest.raises(FileNotFoundError):
        import_data("./data/nonexistent.csv")
```

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.3. Implementar `test_perform_eda()`
**O que fazer:**
- Criar DataFrame de teste (fixture)
- Chamar `perform_eda()`
- Verificar que imagens foram salvas em `./images/eda/`:
  - `churn_histogram.png`
  - `customer_age_histogram.png`
  - `marital_status_barplot.png`
  - `total_trans_ct_distribution.png`
  - `correlation_heatmap.png`
- Verificar que arquivos não estão vazios (size > 0)

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.4. Implementar `test_encoder_helper()`
**O que fazer:**
- Criar DataFrame de teste com features categóricas
- Chamar `encoder_helper(df, category_lst=['Gender', 'Education_Level'], response='Churn')`
- Verificar que novas colunas foram criadas:
  - `Gender_Churn` existe
  - `Education_Level_Churn` existe
- Validar que valores são numéricos (0-1 range)
- Verificar que não há NaNs

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.5. Implementar `test_perform_feature_engineering()`
**O que fazer:**
- Criar DataFrame de teste completo
- Chamar `perform_feature_engineering(df, response='Churn')`
- Verificar retorno:
  - 4 elementos (X_train, X_test, y_train, y_test)
  - Shapes corretos (train=70%, test=30%)
  - X tem 19 colunas (14 numéricas + 5 encoded)
  - y tem apenas 0s e 1s

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.6. Implementar `test_train_models()`
**O que fazer:**
- Usar dados de teste (ou subsample do dataset real)
- Chamar `train_models(X_train, X_test, y_train, y_test)`
- Verificar:
  - Modelos foram salvos (`./models/rfc_model.pkl`, `./models/logistic_model.pkl`)
  - Modelos podem ser carregados com joblib
  - Imagens de resultados foram salvas
  - Predições funcionam

**Atenção:**
Esse teste pode demorar (GridSearch). Considerar:
- Usar parâmetros reduzidos para teste
- Ou usar `pytest.mark.slow` para testes longos

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.7. Adicionar Fixtures do Pytest
**O que fazer:**
- Criar fixtures reutilizáveis:
  - `sample_dataframe`: DataFrame sintético para testes
  - `sample_data_path`: Path para CSV de teste
  - `clean_output_dirs`: Limpar imagens/modelos antes dos testes

**Exemplo:**
```python
@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing"""
    return pd.DataFrame({
        'Attrition_Flag': ['Existing Customer', 'Attrited Customer'] * 50,
        'Customer_Age': np.random.randint(20, 70, 100),
        'Gender': np.random.choice(['M', 'F'], 100),
        # ... etc
    })
```

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`

---

#### ✅ 4.8. Habilitar execução via CLI
**O que fazer:**
- Atualizar `if __name__ == "__main__":` para rodar todos os testes
- Alternativamente, documentar uso do pytest:

```bash
# Rodar todos os testes (usando uv)
uv run pytest tests/churn_script_logging_and_tests.py -v

# Rodar com coverage
uv run pytest tests/ --cov=src --cov-report=html

# Rodar apenas testes rápidos (skip slow)
uv run pytest tests/ -m "not slow"
```

**Arquivos afetados:** `tests/churn_script_logging_and_tests.py`, `README.md`

---

## **FASE 5: Code Quality** 🎨

### **Objetivo:**
Atingir score 10/10 no pylint e passar em todas as verificações de qualidade.

### **Tarefas:**

#### ✅ 5.1. Configurar Ruff
**O que fazer:**
- Adicionar configuração no `pyproject.toml`:

```toml
[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = [
    "E",   # pycodestyle errors
    "W",   # pycodestyle warnings
    "F",   # pyflakes
    "I",   # isort
    "N",   # pep8-naming
    "UP",  # pyupgrade
    "B",   # flake8-bugbear
    "C4",  # flake8-comprehensions
]
ignore = ["E501"]  # line too long (let formatter handle it)

[tool.ruff.format]
quote-style = "double"
indent-style = "space"
```

**Rodar (usando uv):**

```bash
uv run ruff check src/ tests/
uv run ruff format src/ tests/
```

**Arquivos afetados:** `pyproject.toml`, todos os `.py`

---

#### ✅ 5.2. Configurar Pylint
**O que fazer:**
- Adicionar configuração no `pyproject.toml`:

```toml
[tool.pylint.main]
max-line-length = 88
disable = [
    "C0103",  # Invalid name (allow short var names)
    "R0913",  # Too many arguments
    "R0914",  # Too many local variables
    "W0212",  # Access to protected member (for tests)
]

[tool.pylint.format]
max-module-lines = 1000

[tool.pylint.design]
max-args = 7
max-attributes = 10
```

**Rodar (usando uv):**

```bash
uv run pylint src/churn_library.py
uv run pylint tests/churn_script_logging_and_tests.py
```

**Meta:** Score >= 9.0/10 (ideal: 10/10)

**Arquivos afetados:** `pyproject.toml`, todos os `.py`

---

#### ✅ 5.3. Configurar Mypy
**O que fazer:**
- Adicionar configuração no `pyproject.toml`:

```toml
[tool.mypy]
python_version = "3.12"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
disallow_incomplete_defs = true
check_untyped_defs = true
no_implicit_optional = true

[[tool.mypy.overrides]]
module = [
    "sklearn.*",
    "seaborn.*",
    "shap.*",
]
ignore_missing_imports = true
```

**Rodar (usando uv):**

```bash
uv run mypy src/
```

**Arquivos afetados:** `pyproject.toml`, todos os `.py`

---

#### ✅ 5.4. Adicionar Module Docstrings
**O que fazer:**
- Adicionar docstring no topo de cada arquivo `.py`:

```python
"""
Churn Library - Customer Churn Prediction Pipeline.

This module contains functions for:
- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Model training and evaluation
- Results visualization

Author: [Seu Nome]
Date: 2026-02-11
"""
```

**Arquivos afetados:** `src/churn_library.py`, `src/constants.py`, `tests/churn_script_logging_and_tests.py`

---

#### ✅ 5.5. Corrigir Issues do Pylint
**O que fazer:**
- Rodar pylint e corrigir todos os warnings/errors:
  - Missing docstrings
  - Line too long
  - Unused variables
  - Invalid variable names
  - Etc.

**Iteração (usando uv):**

```bash
uv run pylint src/churn_library.py --output-format=colorized
# Corrigir issues
# Repetir até score >= 9.0
```

**Arquivos afetados:** Todos os `.py`

---

## **FASE 6: Documentation** 📚

### **Objetivo:**
Criar documentação completa e profissional do projeto.

### **Tarefas:**

#### ✅ 6.1. Atualizar `README.md`
**O que fazer:**
Substituir o template por documentação completa com seções:

**Seções obrigatórias:**
1. **Project Description**
   - Problema de negócio
   - Solução implementada
   - Tecnologias usadas

2. **Files and Data Description**
   - Estrutura de diretórios
   - Descrição de cada arquivo
   - Schema do dataset

3. **Installation**
   - Requirements (Python 3.12+)
   - Passo a passo de instalação

4. **Running Files**
   - Como rodar o pipeline completo
   - Como rodar testes
   - Como rodar linters

5. **Results**
   - Métricas dos modelos
   - Exemplos de outputs

6. **Testing & Logging**
   - Como rodar testes
   - Como visualizar logs

7. **Code Quality**
   - Badges de pylint score
   - Coverage %
   - Ferramentas usadas

**Arquivos afetados:** `README.md`

---

#### ✅ 6.2. Adicionar Exemplos de Uso
**O que fazer:**
- Criar seção "Usage Examples" no README com exemplos práticos:

```python
# Example: Run full pipeline
from src.churn_library import *
from src.constants import DATA_PATH

# Load data
df = import_data(DATA_PATH)

# Perform EDA
perform_eda(df)

# Feature engineering
X_train, X_test, y_train, y_test = perform_feature_engineering(df, 'Churn')

# Train models
train_models(X_train, X_test, y_train, y_test)
```

**Arquivos afetados:** `README.md`

---

#### ✅ 6.3. Adicionar Badges
**O que fazer:**
- Criar badges para:
  - Python version
  - License
  - Code style (black/ruff)
  - Pylint score

**Exemplo:**
```markdown
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![Pylint](https://img.shields.io/badge/pylint-10.0-brightgreen.svg)
```

**Arquivos afetados:** `README.md`

---

## **FASE 7: Melhorias Avançadas** 🚀 (OPCIONAL)

### **Objetivo:**
Implementar sugestões extras do curso para destacar o projeto.

### **Tarefas:**

#### ⭐ 7.1. Refatorar para Classes (OOP)
**O que fazer:**
- Criar classes para organizar o código:
  - `ChurnDataLoader` - Load e validação de dados
  - `ChurnEDA` - Análise exploratória
  - `ChurnFeatureEngineer` - Feature engineering
  - `ChurnModelTrainer` - Treinamento de modelos
  - `ChurnEvaluator` - Avaliação e visualização

**Exemplo:**
```python
class ChurnModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rf_model = None
        self.lr_model = None

    def train_random_forest(self, X_train, y_train, param_grid):
        # ...

    def train_logistic_regression(self, X_train, y_train):
        # ...
```

**Benefícios:**
- Melhor organização
- Reutilização de código
- State management

**Arquivos afetados:** `src/churn_library.py` (refatoração completa)

---

#### ⭐ 7.2. Adicionar CLI (Command Line Interface)
**O que fazer:**
- Usar `argparse` ou `click` para criar CLI:

```bash
# Run full pipeline
python -m src.churn_library --mode train --data ./data/bank_data.csv

# Run only EDA
python -m src.churn_library --mode eda --data ./data/bank_data.csv

# Run inference
python -m src.churn_library --mode predict --model ./models/rfc_model.pkl --data ./data/new_data.csv
```

**Arquivos afetados:** `src/churn_library.py` ou novo `src/cli.py`

---

#### ⭐ 7.3. Adicionar Configuração via YAML
**O que fazer:**
- Mover constantes para arquivo `config.yaml`:

```yaml
data:
  input_path: ./data/bank_data.csv
  output_dir: ./models

features:
  categorical:
    - Gender
    - Education_Level
  quantitative:
    - Customer_Age
    - Dependent_count

models:
  random_forest:
    n_estimators: [200, 500]
    max_depth: [4, 5, 100]
  random_state: 42
  test_size: 0.3
```

**Biblioteca:** `pyyaml` ou `omegaconf`

**Arquivos afetados:** Novo `config.yaml`, `src/constants.py` (carregar YAML)

---

#### ⭐ 7.4. Adicionar Dockerfile
**O que fazer:**
- Criar `Dockerfile` para containerização:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "-m", "pytest", "tests/"]
```

**Benefícios:**
- Reprodutibilidade total
- Deploy facilitado
- Isolamento de ambiente

**Arquivos afetados:** Novo `Dockerfile`, `.dockerignore`

---

#### ⭐ 7.5. Adicionar CI/CD Pipeline
**O que fazer:**
- Criar GitHub Actions workflow (`.github/workflows/ci.yml`):

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.12'
      - name: Install uv
        run: curl -LsSf https://astral.sh/uv/install.sh | sh
      - name: Sync dependencies
        run: uv sync
      - name: Run linters and tests
        run: |
          uv run ruff check src/ tests/
          uv run pylint src/ tests/
          uv run mypy src/
          uv run pytest tests/ --cov=src
```

**Benefícios:**
- Testes automáticos em cada commit
- Validação de qualidade de código
- Confiança em merges

**Arquivos afetados:** Novo `.github/workflows/ci.yml`

---

## 📊 Checklist de Entrega

### **Requisitos Mínimos (Passar no Curso)**
- [ ] `churn_library.py` com todas as funções implementadas
- [ ] `churn_script_logging_and_tests.py` com testes completos
- [ ] `README.md` atualizado
- [ ] Logging funcional (salva em `./logs/`)
- [ ] Testes executáveis via CLI
- [ ] PEP 8 compliance (ruff)
- [ ] Pylint score >= 8.0

### **Requisitos para Excelência**
- [ ] Pylint score = 10/10
- [ ] Type hints completos (mypy pass)
- [ ] Pytest com fixtures e parametrização
- [ ] Coverage >= 80%
- [ ] `constants.py` implementado
- [ ] Documentation badges

### **Diferenciais (Destacar Projeto)**
- [ ] Refatoração para classes (OOP)
- [ ] CLI implementado
- [ ] Dockerfile funcional
- [ ] CI/CD configurado
- [ ] YAML config

---

## 🎯 Ordem de Execução Recomendada

```
1. FASE 1 (Setup)           → 30 min
2. FASE 2 (Constants)       → 20 min
3. FASE 3 (Core Library)    → 2-3 horas
4. FASE 4 (Tests)           → 1-2 horas
5. FASE 5 (Quality)         → 1 hora
6. FASE 6 (Docs)            → 30 min
7. FASE 7 (Opcional)        → 2-4 horas
```

**Total (mínimo):** ~6-8 horas
**Total (com opcionais):** ~8-12 horas

---

## 📚 Recursos Úteis

### **Documentação Oficial**
- [Scikit-learn Migration Guide](https://scikit-learn.org/stable/whats_new.html)
- [Ruff Documentation](https://docs.astral.sh/ruff/)
- [Pytest Best Practices](https://docs.pytest.org/en/stable/goodpractices.html)
- [PEP 8 Style Guide](https://pep8.org/)

### **Type Hints**
- [Python Type Hints Cheat Sheet](https://mypy.readthedocs.io/en/stable/cheat_sheet_py3.html)

### **MLOps**
- [Google MLOps Guide](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

---

## 🤝 Próximos Passos

**Agora que você leu o plano completo, vamos começar?**

Sugiro começarmos pela **FASE 1** (Setup & Configuração) para garantir que todo o ambiente está pronto antes de codificar.

**Está pronto para começar a implementação? Por qual fase quer começar?**