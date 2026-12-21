# Arquitetura de Software e Engenharia Experimental — QML Model Selection Lab

**Versão:** `1.1-draft` *(revisada após 1ª auditoria; sujeita à 2ª rodada de auditoria antes do congelamento `1.0`)*  
**Pacote Python:** `qml_model_selection` (Python $\ge 3.11$, gerenciado via `uv` + `pyproject.toml`)

---

## 1. Princípios de Design

1. **Separação estrita entre código, configuração e artefatos:** hiperparâmetros, catálogo de circuitos e definição do benchmark vivem em arquivos YAML versionados (`configs/`) validados por Pydantic v2; nenhum experimento depende de estado oculto de notebook.
2. **Idempotência e retomada por checkpoint com granularidade de semente:** toda unidade de checkpoint é identificada de forma única por `(experiment_id, dataset_id, config_id, fold_id, init_seed)` com `config_hash` cobrindo a configuração completa, a semente e `pipeline_version`. Interrupções ou migração entre o PC local e o cluster da faculdade retomam sem conflito nem sobrescrita.
3. **Invariantes verificadas em código:** proteções contra *data leakage* em dois níveis (CV externo e interno), normalização de estados, matrizes de Gram PSD, contagem de portas pós-decomposição e cobertura 100% fatorial são validadas em `tests/`.
4. **Compatibilidade entre compartilhamento de estados e paralelismo:** o escalonamento de Quantum Kernels é agrupado por `(dataset_id, feature_map, fold_id)` dentro de um único worker — permitindo computar os vetores de estado $|\psi(\mathbf{x})\rangle$ uma única vez para derivar **FQK** e **PQK** (respeitando o aninhamento interno do pré-processamento!) e gravar seus checkpoints como configurações independentes.
5. **Dimensionamento empírico de recursos:** concorrência e memória não são fixadas por chute; o runner separa `--kernel-workers` e `--vqc-workers`, fixa `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` e `MKL_NUM_THREADS=1`, e registra pico de RSS na Fase 0A para calibrar o paralelismo.

---

## 2. Estrutura de Diretórios do Repositório

```text
qml-model-selection/
├── docs/
│   ├── research-proposal.md        # Motivação, RQ, hipóteses H1-H5, escopo e ameaças à validade
│   ├── experimental-protocol.md    # Leis geradoras das 12 famílias, 12 reais, modelos e validação
│   ├── architecture.md             # Este documento: módulos, schemas, paralelismo, CLI e testes
│   └── literature-review.md        # Queries arXiv, datas, critérios de inclusão e síntese
│
├── configs/
│   ├── datasets/
│   │   ├── synthetic_v1.yaml       # 12 famílias × 7 perfis (84 datasets) + parâmetros calibrados
│   │   └── real_manifest.yaml      # 12 datasets reais (IDs OpenML, versões, licenças, SHA-256)
│   ├── models/
│   │   ├── quantum_catalog_v1.yaml # 12 configurações quânticas (3 FQK, 3 PQK, 3 VQC std, 3 reup)
│   │   └── classical_v1.yaml       # 3 baselines clássicos (LogReg, RBF-SVM, RF)
│   └── experiments/
│       ├── pilot_v1.yaml           # Fase 0A: 12 datasets (d=4 e d=8, P1/P2/P7), 3 seeds VQC
│       ├── full_synthetic_v1.yaml  # Fase 1: 84 datasets, catálogo completo, 3 seeds VQC
│       ├── external_real_v1.yaml   # Fase 2: 12 datasets reais + sensibilidade de subamostragem
│       └── meta_learning_v1.yaml   # Fase 3: Sets A/B/C/D, ablações c_i, LOFO-CV e zero-shot real
│
├── src/qml_model_selection/
│   ├── __init__.py
│   ├── version.py                  # PIPELINE_VERSION incluída em todo config_hash
│   ├── config.py                   # Schemas Pydantic v2 para validação estrita dos YAMLs
│   ├── seeding.py                  # Derivação determinística de SeedSequence por chave canônica
│   │
│   ├── benchmark/
│   │   ├── splits.py               # StratifiedKFold determinístico (externo 5x + interno 3x)
│   │   ├── synthetic/
│   │   │   ├── base.py             # Interface SyntheticFamily, imersão ortogonal A*u e perfis P1..P7
│   │   │   └── families.py         # Implementação inequívoca de F01..F12
│   │   └── real/
│   │       └── loader.py           # Ingestão OpenML/sklearn, limpeza Pima/IDs, verificação SHA-256
│   │
│   ├── preprocessing/
│   │   └── transforms.py           # TransformPipeline fit-on-train-only (Imputer, ConstDrop,
│   │                               # StandardScaler, PCA condicional, tanh-angle, norm-amplitude)
│   │
│   ├── features/
│   │   ├── base.py                 # Interface MetaFeatureExtractor (agnóstica à biblioteca)
│   │   ├── problexity_ext.py       # Set A: wrapper seguro de problexity (22 métricas)
│   │   ├── stats_info_ext.py       # Set B: 10 descritores matemáticos exatamente definidos
│   │   ├── pymfe_ext.py            # Set C (intrínsecos) e Set D (landmarking explícito)
│   │   └── circuit_descriptors.py  # Extração de c_i compilado em {RX,RY,RZ,H,CNOT} (separando
│   │                               # encoding vs. ansatz; interface extensível para v2)
│   │
│   ├── models/
│   │   ├── base.py                 # Contrato comum BinaryModel (fit, predict_score, diagnostics)
│   │   ├── classical.py            # LogReg, RBF-SVM, RF com CV interno aninhado
│   │   └── quantum/
│   │       ├── circuits.py         # Feature maps (angle_ry, zz_iqp, Mottonen amplitude) e ansätze
│   │       ├── kernels.py          # KernelPairEvaluator (FQK + PQK no mesmo worker, CV interno aninhado)
│   │       └── vqc.py              # VQC padrão e Data Re-uploading (Adam, early stopping 85/15, grad norm)
│   │
│   ├── runner/
│   │   ├── jobs.py                 # Tipos de job: KernelPairJob, VQCJob, ClassicalJob
│   │   ├── orchestrator.py         # ProcessPoolExecutor separado por tipo, RSS profiling, resume atômico
│   │   └── manifest.py             # Registro de ambiente (Python/PennyLane/Torch/CPU/RAM/git SHA)
│   │
│   ├── meta_learning/
│   │   ├── dataset_builder.py      # Constrói meta-tabela (m_D, c_i) -> mu (preservando sigma como diagnóstico)
│   │   ├── baselines.py            # Oracle, Random, SingleBestSolver, MetaKNN
│   │   ├── recommenders.py         # Ridge, RF, ExtraTrees, HistGBR + ablações 0/1/2/3 de c_i
│   │   └── evaluation.py           # Nested LOFO-CV (otimizando mean Regret), Zero-Shot Real,
│   │                               # Bootstrap por família, Wilcoxon complementar e Pareto
│   │
│   ├── storage/
│   │   └── io.py                   # Escrita atômica (tmp + os.replace) em JSON/Parquet + consolidação
│   │
│   └── cli.py                      # Interface CLI (typer)
│
├── tests/
│   ├── test_seeding_determinism.py # Reprodutibilidade bit-a-bit de geradores, splits e inicializações
│   ├── test_synthetic_families.py  # Verificação estatística das distribuições F01..F12 e perfis P1..P7
│   ├── test_no_data_leakage.py     # Auditoria em 2 níveis (CV externo e interno + meta-features)
│   ├── test_quantum_circuits.py    # Normalização, PSD de FQK/PQK, decomposição Mottonen e contagem de portas
│   ├── test_vqc_smoke.py           # Convergência básica em problema linear simples (AUC > 0.90)
│   ├── test_checkpoint_resume.py   # Unicidade da chave com init_seed e retomada idempotente
│   ├── test_meta_features.py       # Extratores A/B/C/D sem vazamento e sanitização de NaN
│   └── test_meta_evaluation.py     # Integridade de GroupKFold (0 famílias vazando), Regret e ablações
│
├── artifacts/                      # Saídas geradas (ignoradas pelo Git)
│   ├── datasets_cache/
│   ├── runs/<experiment_id>/
│   │   ├── manifest.json
│   │   ├── checkpoints/            # <dataset_id>__<config_id>__f<fold>__s<seed>.json
│   │   ├── fold_results.parquet
│   │   ├── summary_results.parquet
│   │   └── meta_features.parquet
│   └── reports/<experiment_id>/
│
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## 3. Unidade de Execução, Checkpoints e Contratos de Dados

### 3.1. Chave Única de Checkpoint vs. Unidade de Despacho (*Dispatch*)

Distinguimos explicitamente a **unidade de armazenamento (checkpoint)** da **unidade de agendamento (job no worker)**:

- **Chave única de checkpoint (armazenamento):**
  ```text
  (experiment_id, dataset_id, config_id, fold_id, init_seed)
  ```
  - Para QKernels e modelos clássicos: `init_seed = 0`.
  - Para VQCs: `init_seed` $\in \{0, 1, 2\}$.
  - `config_hash` = SHA-256 de `(PIPELINE_VERSION, dataset_spec, config_spec, fold_id, init_seed)`.
  - Nome do arquivo atômico: `<dataset_id>__<config_id>__f<fold_id>__s<init_seed>.json`, gravado via escrita em `.tmp` + `os.replace()`.
- **Unidade de despacho no worker (paralelismo):**
  - **`KernelPairJob(dataset_id, feature_map, fold_id)`:** executa em **um único worker** que calcula os statevectors (nos 3 folds internos com pré-processamento aninhado e no fold externo), avalia **FQK** e **PQK** compartilhando os estados em memória e grava **dois arquivos de checkpoint independentes** (`fqk_<fm>` e `pqk_<fm>`). Se um dos dois já existir com `config_hash` válido, apenas o faltante é avaliado.
  - **`VQCJob(dataset_id, config_id, fold_id, init_seed)`:** um treinamento independente por semente de inicialização.
  - **`ClassicalJob(dataset_id, config_id, fold_id)`:** avaliação com 3-fold CV interno aninhado.

### 3.2. Schema Consolidado de Execução (`fold_results.parquet`)

| Coluna | Tipo | Descrição |
|---|---|---|
| `experiment_id` | `str` | Identificador da rodada (ex.: `pilot_v1`, `full_synthetic_v1`) |
| `dataset_id` | `str` | ID único (ex.: `F07_checkerboard_periodic__P1_base_d4`) |
| `dataset_source` | `str` | `synthetic` ou `real` |
| `family_id` | `str` | `F01..F12` nos sintéticos; `dataset_id` nos reais (chave de grupo no CV) |
| `profile_id` | `str` | `P1_base_d4..P7_hard_d8` ou `real` |
| `n_features_target` | `int` | $4$ ou $8$ |
| `config_id` | `str` | Uma das 12 configs quânticas ou 3 clássicas |
| `fold_id` | `int` | `0..4` |
| `init_seed` | `int` | `0..2` (VQCs) ou `0` (QKernels/Clássicos) |
| `roc_auc_test` | `float` | **Métrica primária** no fold de teste |
| `roc_auc_train` | `float` | Diagnóstico de overfitting |
| `balanced_acc_test` | `float` | Métrica secundária |
| `f1_macro_test` | `float` | Métrica secundária |
| `best_inner_params_json` | `str` | Hiperparâmetros escolhidos no CV interno ($C$, $\gamma$, etc.) |
| `fit_time_sec` | `float` | Tempo de treino/construção de kernel |
| `eval_time_sec` | `float` | Tempo de inferência no teste |
| `peak_rss_mb` | `float` | Pico de memória residente do worker (profiling de infraestrutura) |
| `diagnostics_json` | `str` | KTA, `kernel_offdiag_mean/var`, `kernel_eff_rank`, `vqc_epochs_run`, `vqc_init_grad_norm/var`, `pca_var_explained` |
| `pipeline_version` | `str` | Versão semântica do pipeline |
| `config_hash` | `str` | SHA-256 da configuração exata + `init_seed` + `pipeline_version` |

### 3.3. Tabela Agregada para Meta-Learning (`summary_results.parquet`)

Agregação por `(dataset_id, config_id)`:
- **Alvo principal v1 (Opção B):** `roc_auc_mean` ($\mu_{D,i}$).
- **Diagnósticos de estabilidade (e alvo opcional da Opção A):** `roc_auc_std_folds`, `roc_auc_std_seeds`, `roc_auc_std_total` ($\sigma_{D,i}$).
- Médias de `balanced_acc_test`, `f1_macro_test`, `fit_time_sec`, diagnósticos quânticos;
- Colunas completas dos **descritores estruturais $\mathbf{c}_i$**, separando `encoding_*` vs. `ansatz_*` vs. `total_*`.

### 3.4. Tabela de Meta-Features (`meta_features.parquet`)

Uma linha por `(dataset_id, feature_set, fold_id)` (e tabela agregada média/desvio por `(dataset_id, feature_set)` sobre os 5 folds de treino), além de relatório de auditoria de taxas de `NaN`, atributos constantes e matriz de redundância entre Set A (`problexity`) e Set C (`PyMFE`).

---

## 4. Paralelismo, Backends e Profiling Empírico

- **Isolamento de threads por processo:** todos os workers definem no bootstrap `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1` para eliminar *oversubscription*.
- **Concorrência parametrizada e medida empiricamente:**
  - A CLI expõe `--kernel-workers` e `--vqc-workers` separadamente (padrão conservador inicial: `4` para VQCs e `8` para Kernels na Fase 0A).
  - Na Fase 0A, mede-se `peak_rss_mb` por worker em $d=4$ e $d=8$ (máquina local: 24 núcleos / 15 GiB RAM) para definir o limite seguro sem *swapping* antes da Fase 1.
- **Backend PennyLane:** preferência por `lightning.qubit` (C++ vetorizado com diferenciação *adjoint* integrada a `torch` CPU nos VQCs) com *fallback* validado em `default.qubit` caso algum gate exija decomposição específica.

---

## 5. Interface CLI

```bash
# 1. Preparar datasets sintéticos e/ou reais (com verificação de manifestos e SHA-256)
uv run qml-msl prepare-datasets --config configs/experiments/pilot_v1.yaml

# 2. Extrair meta-features (Sets A, B, C, D) sobre os folds de treino
uv run qml-msl extract-features --config configs/experiments/pilot_v1.yaml

# 3. Executar benchmark com workers separados por perfil e retomada automática
uv run qml-msl run-benchmark \
  --config configs/experiments/pilot_v1.yaml \
  --kernel-workers 8 \
  --vqc-workers 4

# 4. Auditar integridade (100% fatorial, zero NaNs, tempos e pico RSS)
uv run qml-msl audit-run --run-dir artifacts/runs/pilot_v1

# 5. Treinar e avaliar meta-modelos (LOFO-CV, ablações A/B/C/D e c_i, zero-shot real)
uv run qml-msl run-meta --config configs/experiments/meta_learning_v1.yaml
```

---

## 6. Dependências Principais (`pyproject.toml`)

- **Núcleo numérico & ML:** `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`
- **Computação Quântica:** `pennylane`, `pennylane-lightning`, `torch` (CPU — para Adam vetorizado e diferenciação *adjoint* em `lightning.qubit`)
- **Meta-Features:** `problexity`, `pymfe` (isoladas atrás de adaptadores em `src/qml_model_selection/features/`)
- **Configuração, CLI, Profiling & Qualidade:** `pydantic>=2`, `pyyaml`, `typer`, `rich`, `psutil`, `matplotlib`, `seaborn`, `pytest`, `ruff`

---

## 7. Ordem Incremental de Implementação (Após Aprovação da Especificação `v1.0`)

1. **Gate 0 — Fechamento da Especificação (`v1.0`):** aprovar após 2ª auditoria os documentos em `docs/` e inicializar `pyproject.toml` + `uv`.
2. **Etapa 1 — Benchmark Sintético & Testes de Distribuição:** implementar `config.py`, `seeding.py`, `splits.py`, `F01..F12`, `P1..P7` e validar estatisticamente as distribuições, margens e determinismo.
3. **Etapa 2 — Pré-processamento & Extração de Meta-Features:** implementar `transforms.py` e os extratores A/B/C/D com testes automatizados de *no-leakage* e sanitização de `NaN`/redundância.
4. **Etapa 3 — Pipeline Vertical Mínimo (Pré-Piloto):** implementar **1 FQK, 1 PQK, 1 VQC e os 3 clássicos** com `KernelPairJob`, checkpoints com `init_seed` e testes de PSD/decomposição/convergência.
5. **Etapa 4 — Fase 0A (Piloto $d=4$ e $d=8$ com 3 seeds):** medir tempo real, memória RSS, convergência, norma inicial de gradientes e calibração das 4 famílias piloto; decidir execução local vs. cluster da faculdade.
6. **Etapa 5 — Expansão Completa e Execução das Fases 1–3:** completar o catálogo das 12 configurações quânticas, ingerir e travar o manifesto SHA-256 dos 12 datasets reais, executar Fases 1–3 e gerar o relatório científico final.
