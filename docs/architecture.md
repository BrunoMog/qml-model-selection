# Arquitetura de Software e Engenharia Experimental — QML Model Selection Lab

**Versão:** `v1.0.0` *(congelada após 3 rodadas de auditoria)*  
**Pacote Python:** `qml_model_selection` (Python $\ge 3.11$, gerenciado via `uv` + `pyproject.toml`)

---

## 1. Princípios de Design

1. **Separação estrita entre código, configuração e artefatos:** hiperparâmetros, catálogo de circuitos e definição do benchmark vivem em YAMLs versionados (`configs/`) validados por Pydantic v2; nenhum experimento depende de estado oculto de notebook.
2. **Idempotência e retomada por checkpoint com rastreabilidade completa:** toda unidade de checkpoint é identificada de forma única por `(experiment_id, dataset_id, subsample_variant_id, config_id, fold_id, init_seed)` com `config_hash` cobrindo `PIPELINE_VERSION`, revisão Git (e flag `dirty`), hash do `uv.lock`, `dataset_sha256`, `subsample_variant_id`, `split_id`, `config_spec` e `init_seed`. Qualquer alteração de código ou dados invalida automaticamente caches incompatíveis.
3. **Falhas explícitas, nunca silenciosas:** todo checkpoint e linha de resultado carrega `status` (`"ok"` | `"failed"`) e `error_message`; falhas numéricas nunca são substituídas por valores artificiais nem descartadas silenciosamente.
4. **Compatibilidade entre compartilhamento de estados e paralelismo:** Quantum Kernels são despachados agrupados em `KernelPairJob(dataset_id, subsample_variant_id, feature_map, fold_id)` dentro de um único worker, computando os vetores de estado $|\psi(\mathbf{x})\rangle$ uma única vez para derivar **FQK** e **PQK** (com aninhamento estrito nos 3 folds internos) e gravando dois checkpoints independentes.
5. **Auditabilidade total de predições e splits:** além das métricas agregadas, salvam-se `predictions.parquet` (scores contínuos individuais) e `splits_manifest.json` (índices exatos de cada fold externo/interno), permitindo recalcular qualquer métrica sem reexecutar circuitos quânticos.

---

## 2. Estrutura de Diretórios do Repositório

```text
qml-model-selection/
├── docs/
│   ├── research-proposal.md        # Motivação, RQ, hipóteses H1-H5, escopo e ameaças à validade
│   ├── experimental-protocol.md    # Leis geradoras F01..F12, 12 reais, modelos, fórmulas e validação
│   ├── architecture.md             # Este documento: módulos, schemas, paralelismo, CLI e testes
│   └── literature-review.md        # Consultas arXiv Q1-Q6, IDs retornados, critérios e síntese
│
├── configs/
│   ├── datasets/
│   │   ├── synthetic_v1.yaml       # 12 famílias × 7 perfis (84 datasets) + parâmetros calibrados
│   │   └── real_manifest.yaml      # 12 datasets reais (source_id, version, license, sha256)
│   ├── models/
│   │   ├── quantum_catalog_v1.yaml # 12 configurações quânticas (3 FQK, 3 PQK, 3 VQC std, 3 reup)
│   │   └── classical_v1.yaml       # 3 baselines clássicos (LogReg, RBF-SVM, RF)
│   └── experiments/
│       ├── pilot_v1.yaml           # Fase 0A: 4 famílias × 4 perfis (P1/P2/P3/P7) = 16 datasets, 3 seeds VQC
│       ├── full_synthetic_v1.yaml  # Fase 1: 84 datasets, catálogo completo, 3 seeds VQC
│       ├── external_real_v1.yaml   # Fase 2: 12 datasets reais + variantes sens_1/sens_2
│       └── meta_learning_v1.yaml   # Fase 3: Sets A/B/C/D, ablações 0-3 de c_i, LOFO-CV e zero-shot real
│
├── src/qml_model_selection/
│   ├── __init__.py
│   ├── version.py                  # PIPELINE_VERSION incluída em todo config_hash
│   ├── config.py                   # Schemas Pydantic v2 para validação estrita dos YAMLs
│   ├── seeding.py                  # Derivação determinística de SeedSequence (master_seed vs. calibration_seed)
│   │
│   ├── benchmark/
│   │   ├── splits.py               # StratifiedKFold determinístico (externo 5x + interno 3x) + splits_manifest
│   │   ├── synthetic/
│   │   │   ├── base.py             # Interface SyntheticFamily, escala isotrópica, A*u e perfis P1..P7
│   │   │   └── families.py         # Implementação inequívoca de F01..F12
│   │   └── real/
│   │       └── loader.py           # Ingestão OpenML/sklearn, limpeza Pima, subamostragem e verificação SHA-256
│   │
│   ├── preprocessing/
│   │   └── transforms.py           # ModelTransformPipeline (com PCA condicional) separado de
│   │                               # MetaFeatureTransformPipeline (pré-PCA), ambos fit-on-train-only
│   │
│   ├── features/
│   │   ├── base.py                 # Interface MetaFeatureExtractor (agnóstica à biblioteca; média em 5 splits 80%)
│   │   ├── problexity_ext.py       # Set A: wrapper seguro de problexity (22 métricas, pré-PCA)
│   │   ├── stats_info_ext.py       # Set B: 10 descritores matemáticos (pré-PCA + n_features_model)
│   │   ├── pymfe_ext.py            # Set C (intrínsecos) e Set D (landmarking balanced-accuracy, 5-fold CV)
│   │   └── circuit_descriptors.py  # Extração de c_i compilado em {RX,RY,RZ,H,CNOT} (encoding vs. ansatz,
│   │                               # encoding/ansatz_entanglement_topology, decomposição de parâmetros)
│   │
│   ├── models/
│   │   ├── base.py                 # Contrato comum BinaryModel (fit, predict_score, diagnostics)
│   │   ├── classical.py            # LogReg, RBF-SVM, RF com CV interno aninhado
│   │   └── quantum/
│   │       ├── circuits.py         # Feature maps (angle_ry, zz_iqp, Mottonen amplitude) e ansätze
│   │       ├── kernels.py          # KernelPairEvaluator (FQK + PQK no mesmo worker, KTA/CKTA/erank)
│   │       └── vqc.py              # VQC 2-passos (seleção T* em 85/15 -> refit 100% com cosine T_max=T*)
│   │
│   ├── runner/
│   │   ├── jobs.py                 # KernelPairJob, VQCJob, ClassicalJob
│   │   ├── orchestrator.py         # ProcessPoolExecutor separado, RSS profiling, resume atômico e status
│   │   └── manifest.py             # Registro de ambiente (Python/PennyLane/Torch/uv.lock/git SHA/CPU/RAM)
│   │
│   ├── meta_learning/
│   │   ├── dataset_builder.py      # Constrói meta-tabela (m_D, c_i) -> mu (preservando sigma_fold/sigma_seed)
│   │   ├── baselines.py            # Oracle, Random, SingleBestSolver, MetaKNN
│   │   ├── recommenders.py         # HistGBR (primário H1), Ridge (interações), RF, ExtraTrees + ablações 0-3
│   │   └── evaluation.py           # Nested LOFO-CV (mean Regret), Zero-Shot Real, desempate físico,
│   │                               # Bootstrap por família, Wilcoxon Holm-Bonferroni e Pareto
│   │
│   ├── storage/
│   │   └── io.py                   # Escrita atômica (tmp + os.replace) em JSON/Parquet + consolidação
│   │
│   └── cli.py                      # Interface CLI (typer)
│
├── tests/
│   ├── test_seeding_determinism.py # Reprodutibilidade bit-a-bit de geradores, splits e inicializações
│   ├── test_synthetic_families.py  # Distribuições F01..F12, P7 72,5/27,5 pós-ruído, F05 s_sep pós-padronização
│   ├── test_no_data_leakage.py     # Auditoria em 2 níveis (CV externo e interno + meta-features pré-PCA)
│   ├── test_quantum_circuits.py    # Normalização, PSD, KTA/CKTA/erank, decomposição Mottonen e
│   │                               # teste explícito de gradientes de vqc_std_amp_he em lightning.qubit+torch
│   ├── test_vqc_smoke.py           # Convergência básica + paridade 2-passos (85/15 -> refit 100%, T_max=T*)
│   ├── test_checkpoint_resume.py   # Unicidade com subsample_variant_id + init_seed, status failed e resume
│   ├── test_meta_features.py       # Extratores A/B/C/D pré-PCA (preserva correlações em dados com PCA) e PyMFE
│   └── test_meta_evaluation.py     # Integridade GroupKFold, Regret/NormRegret, desempate físico e ablações
│
├── artifacts/                      # Saídas geradas (ignoradas pelo Git)
│   ├── datasets_cache/
│   ├── runs/<experiment_id>/
│   │   ├── manifest.json           # Versões, git SHA, uv.lock hash, configs exatas, hardware
│   │   ├── splits_manifest.json    # Índices exatos de cada fold externo/interno por (dataset, variant)
│   │   ├── checkpoints/            # <dataset_id>__<variant>__<config_id>__f<fold>__s<seed>.json
│   │   ├── fold_results.parquet    # Métricas e diagnósticos por execução (com status/error_message)
│   │   ├── predictions.parquet     # Predições individuais (sample_idx, y_true, y_score) para auditoria
│   │   ├── summary_results.parquet # Tabela agregada (mu, sigma_fold, sigma_seed, c_i, diagnósticos)
│   │   └── meta_features.parquet   # Meta-features por (dataset, variant, feature_set, fold)
│   └── reports/<experiment_id>/
│
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## 3. Unidade de Execução, Checkpoints e Contratos de Dados

### 3.1. Chave Única de Checkpoint vs. Unidade de Despacho (*Dispatch*)

- **Chave única de checkpoint (armazenamento):**
  ```text
  (experiment_id, dataset_id, subsample_variant_id, config_id, fold_id, init_seed)
  ```
  - `subsample_variant_id`: `"full"` (sintéticos e reais com $N \le 300$), `"primary"` (reais com $N > 300$), ou `"sens_1"` / `"sens_2"` (diagnóstico de sensibilidade).
  - `init_seed`: `0` (QKernels e Clássicos) ou `0..2` (VQCs).
  - **`config_hash`:** SHA-256 canônico de `(PIPELINE_VERSION, git_commit_sha, git_is_dirty, git_worktree_sha256, uv_lock_sha256, dataset_sha256, subsample_variant_id, split_id, config_spec_json, master_seed, init_seed)`.
  - Nome do arquivo atômico: `<experiment_id>__<dataset_id>__<subsample_variant_id>__<config_id>__f<fold_id>__s<init_seed>.json`, gravado via `.tmp` + `os.replace()`.
  - **Invariantes de integridade (adendo `v1.0.1`):** (a) `run-benchmark` recusa árvore Git suja por padrão (exige `--allow-dirty` para desenvolvimento, sempre com `git_worktree_sha256` incluído no hash); (b) `_load_dataset_and_fold()` verifica `compute_dataset_sha256(X, y) == ref.dataset_sha256 == ds_splits.dataset_sha256` com cache por worker; (c) `consolidate()` restringe a leitura estritamente aos jobs agendados da execução corrente; e (d) `audit-run` exige execução não vazia, cobertura exata de `expected_job_keys`, zero duplicatas e `is_complete == True` em todas as linhas de `summary_results.parquet`.
- **Unidade de despacho no worker (paralelismo):**
  - **`KernelPairJob(dataset_id, subsample_variant_id, feature_map, fold_id)`:** calcula os statevectors (nos 3 folds internos com pré-processamento aninhado e no fold externo) uma única vez em memória para derivar **FQK** e **PQK** e grava dois checkpoints independentes (`fqk_<fm>` e `pqk_<fm>`) mais suas linhas de predição.
  - **`VQCJob(dataset_id, subsample_variant_id, config_id, fold_id, init_seed)`:** executa o protocolo simétrico de 2 passos (85/15 $\to$ $T^*$ $\to$ refit em 100%).
  - **`ClassicalJob(dataset_id, subsample_variant_id, config_id, fold_id)`:** executa com 3-fold CV interno aninhado.

### 3.2. Schema Consolidado de Execução (`fold_results.parquet`)

| Coluna | Tipo | Descrição |
|---|---|---|
| `experiment_id` | `str` | Identificador da rodada (ex.: `pilot_v1`, `full_synthetic_v1`) |
| `dataset_id` | `str` | ID único (ex.: `F07_checkerboard_periodic__P1_base_d4`) |
| `subsample_variant_id` | `str` | `full`, `primary`, `sens_1` ou `sens_2` |
| `dataset_source` | `str` | `synthetic` ou `real` |
| `family_id` | `str` | `F01..F12` nos sintéticos; `dataset_id` nos reais |
| `profile_id` | `str` | `P1_base_d4..P7_hard_d8` ou `real` |
| `n_features_target` | `int` | $4$ ou $8$ |
| `config_id` | `str` | Uma das 12 configs quânticas ou 3 clássicas |
| `fold_id` | `int` | `0..4` |
| `init_seed` | `int` | `0..2` (VQCs) ou `0` (QKernels/Clássicos) |
| `status` | `str` | `"ok"` ou `"failed"` (falhas nunca são silenciadas) |
| `error_message` | `str \| null` | Traceback resumido caso `status == "failed"` |
| `roc_auc_test` | `float` | **Métrica primária** no fold de teste (`NaN` se falhou) |
| `roc_auc_train` | `float` | Diagnóstico de overfitting |
| `balanced_acc_test` | `float` | Métrica secundária |
| `f1_macro_test` | `float` | Métrica secundária |
| `best_inner_params_json` | `str` | Hiperparâmetros escolhidos ($C$, $\gamma$, ou `best_epoch` $T^*$) |
| `fit_time_sec` | `float` | Tempo de treino/construção de kernel |
| `eval_time_sec` | `float` | Tempo de inferência no teste |
| `peak_rss_mb` | `float` | Pico de memória residente do worker |
| `diagnostics_json` | `str` | KTA, CKTA, `kernel_offdiag_mean/var`, `kernel_erank/ratio`, `vqc_best_epoch`, `vqc_init_grad_norm/var`, `pca_var_explained` |
| `pipeline_version` | `str` | Versão semântica do pipeline |
| `config_hash` | `str` | SHA-256 completo da execução |

### 3.3. Schema de Predições Individuais (`predictions.parquet`)

Uma linha por amostra do fold de teste externo:
`(experiment_id, dataset_id, subsample_variant_id, config_id, fold_id, init_seed, sample_idx, y_true, y_score, y_pred_default)` — permite auditoria independente de ROC-AUC, curvas ROC/PR e recálculo de métricas secundárias sem reexecutar circuitos.

### 3.4. Tabela Agregada para Meta-Learning (`summary_results.parquet`)

Agregação por `(experiment_id, dataset_id, subsample_variant_id, config_id)` com colunas explícitas `n_runs_expected` e `is_complete` (verdadeiro apenas quando `n_runs_failed == 0` e `n_runs_ok == n_runs_expected`; quando `is_complete == False`, `roc_auc_mean`, `balanced_acc_mean`, `f1_macro_mean` e variâncias ficam obrigatoriamente `NaN`):
- **Alvo principal v1 (Opção B):** `roc_auc_mean` ($\mu_{D,i}$).
- **Diagnósticos de estabilidade decompostos:** `roc_auc_std_folds` ($\sigma_{\text{fold}}$), `roc_auc_std_seeds` ($\sigma_{\text{seed}}$ para VQCs; `NaN` para QKernels/Clássicos), `roc_auc_std_total` ($\sigma_{\text{total}}$) e `seed_variance_share` (VQCs; `NaN` para determinísticos).
- Metadados externos de redução dimensional (`n_features_raw`, `pca_var_explained`, `external_origin_type`), médias de `balanced_acc_test`, `f1_macro_test`, `fit_time_sec` e diagnósticos quânticos;
- Colunas completas dos **descritores estruturais $\mathbf{c}_i$**, separando `encoding_entanglement_topology` vs. `ansatz_entanglement_topology`, `encoding_*` vs. `ansatz_*` vs. `total_*` e decomposição de parâmetros (`n_ansatz_params`, `n_encoding_params`, `n_classical_readout_params`, `n_trainable_params_total`).

---

## 4. Paralelismo, Backends e Profiling Empírico

- **Isolamento de threads por processo:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`.
- **Concorrência separada e calibrada empiricamente:** `--kernel-workers` e `--vqc-workers` (padrão conservador inicial na Fase 0A: `8` e `4`, ajustados após medição de `peak_rss_mb` em $d=4$ e $d=8$ nos 24 núcleos / 15 GiB RAM).
- **Backend PennyLane (adendo `v1.0.1`):** o *fallback* validado **`default.qubit` + `torch` (`float64`) com `diff_method="backprop"`** foi ativado para treinamento e avaliação dos VQCs após verificação empírica contra diferenças finitas centrais em `vqc_std_amp_he`: `lightning.qubit` + `adjoint` apresentou erro máximo de gradiente `2.442e-03`, enquanto `default.qubit` + `backprop` atingiu **`1.34e-10` / `1.48e-10`** com suporte a batching completo em PyTorch e ganho de **8,6×** em 8 qubits (`432 ms` vs. `3714 ms` em 5 passos × 32 amostras). A decomposição de `qml.MottonenStatePreparation` em `{RX, RY, RZ, H, CNOT}` permanece inalterada em `circuit_descriptors.py`.

---

## 5. Interface CLI

```bash
# 1. Calibrar sigma_f em sementes exclusivas (calibration_seed != master_seed)
uv run qml-msl calibrate-synthetic --config configs/datasets/synthetic_v1.yaml

# 2. Preparar datasets sintéticos e/ou reais (com manifestos, splits_manifest.json e SHA-256)
uv run qml-msl prepare-datasets --config configs/experiments/pilot_v1.yaml

# 3. Extrair meta-features (Sets A, B, C, D) sobre os folds de treino
uv run qml-msl extract-features --config configs/experiments/pilot_v1.yaml

# 4. Executar benchmark com workers separados e retomada atômica
uv run qml-msl run-benchmark \
  --config configs/experiments/pilot_v1.yaml \
  --kernel-workers 8 \
  --vqc-workers 4

# 5. Auditar integridade (100% fatorial, status ok, predictions.parquet, tempos e RSS)
uv run qml-msl audit-run --run-dir artifacts/runs/pilot_v1

# 6. Treinar e avaliar meta-modelos (LOFO-CV, ablações A/B/C/D e c_i, zero-shot real)
uv run qml-msl run-meta --config configs/experiments/meta_learning_v1.yaml
```

---

## 6. Dependências Principais (`pyproject.toml`)

- **Núcleo numérico & ML:** `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`
- **Computação Quântica:** `pennylane`, `pennylane-lightning`, `torch` (CPU)
- **Meta-Features:** `problexity`, `pymfe` (isoladas atrás de adaptadores em `src/qml_model_selection/features/`)
- **Configuração, CLI, Profiling & Qualidade:** `pydantic>=2`, `pyyaml`, `typer`, `rich`, `psutil`, `matplotlib`, `seaborn`, `pytest`, `ruff`

---

## 7. Ordem Incremental de Implementação (Especificação `v1.0.0` Congelada)

1. **Gate 0 — Especificação Congelada (`v1.0.0`) & Ambiente:** inicializar `pyproject.toml` + `uv.lock` e estrutura base de `src/` e `tests/`.
2. **Etapa 1 — Benchmark Sintético & Testes de Distribuição:** implementar `config.py`, `seeding.py`, `splits.py`, `F01..F12`, `P1..P7` e validar estatisticamente distribuições, `P7` (`72,5/27,5`), escala isotrópica e determinismo.
3. **Etapa 2 — Pré-processamento & Extração de Meta-Features:** implementar `transforms.py` e extratores A/B/C/D com testes automatizados de *no-leakage* em 2 níveis.
4. **Etapa 3 — Pipeline Vertical Mínimo (Pré-Piloto):** implementar **1 FQK, 1 PQK, 1 VQC (2-passos) e os 3 clássicos** com `KernelPairJob`, checkpoints completos, `predictions.parquet` e teste específico de gradientes em `vqc_std_amp_he`.
5. **Etapa 4 — Fase 0A (Calibração Isolada + Piloto 16 datasets em `P1/P2/P3/P7` com 3 seeds):** medir tempo real, `peak_rss_mb`, convergência e norma inicial de gradientes; decidir execução local vs. cluster da faculdade (Fase 0B).
6. **Etapa 5 — Expansão Completa e Execução das Fases 1–3:** completar as 12 configurações quânticas, ingerir e travar `real_manifest.yaml` com SHA-256 dos 12 datasets reais, executar Fases 1–3 e gerar o relatório científico final.
