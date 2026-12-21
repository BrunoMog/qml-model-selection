# Arquitetura de Software e Engenharia Experimental — QML Model Selection Lab

**Versão:** `1.0-draft`  
**Pacote Python:** `qml_model_selection` (Python $\ge 3.11$, gerenciado via `uv` + `pyproject.toml`)

---

## 1. Princípios de Design

1. **Separação estrita entre código, configuração e artefatos de experimento:** hiperparâmetros, catálogo de circuitos e definição do benchmark vivem em arquivos YAML versionados (`configs/`); nenhum experimento depende de estado oculto de notebook.
2. **Idempotência e retomada por checkpoint (*resume-safe*):** cada unidade atômica de execução `(dataset_id, config_id, fold_id)` gera um registro determinístico com hash de configuração. Se uma rodada de 3 horas for interrompida ou migrada para o cluster da faculdade, o runner retoma exatamente de onde parou sem retrabalho nem duplicação.
3. **Invariantes verificadas em código:** proteções contra *data leakage*, normalização inválida, matrizes de Gram não-PSD e cobertura fatorial incompleta não dependem de disciplina manual — são impostas por contratos de interface e validadas em `tests/`.
4. **Extensibilidade modular:** adicionar um novo *feature map*, um novo *ansatz*, uma nova biblioteca de meta-features ou descritores v2 (*Expressibility*, *Meyer-Wallach*) exige apenas registrar uma nova classe/YAML, sem modificar o núcleo do pipeline.
5. **Eficiência computacional para simulações exatas:** no backend de vetor de estados (`lightning.qubit` / `default.qubit`), os estados $|\psi(x)\rangle$ de um *feature map* são avaliados uma única vez por fold para construir simultaneamente as matrizes **FQK** (via produto interno matricial BLAS) e os vetores 1-RDM do **PQK**, reduzindo o tempo de simulação dos kernels em mais de uma ordem de grandeza com exatidão matemática.

---

## 2. Estrutura de Diretórios do Novo Repositório

```text
qml-model-selection/ (este repositório após limpeza dos arquivos legados)
├── docs/
│   ├── research-proposal.md        # Motivação, literatura, RQ, hipóteses H1-H5 e limites
│   ├── experimental-protocol.md    # Definição matemática do benchmark, modelos e validação
│   └── architecture.md             # Este documento: módulos, schemas, CLI e testes
│
├── configs/
│   ├── datasets/
│   │   ├── synthetic_v1.yaml       # 12 famílias × 7 perfis (84 datasets) + seeds
│   │   └── real_manifest.yaml      # 16 datasets reais (IDs OpenML, versões, licenças, SHA-256)
│   ├── models/
│   │   ├── quantum_catalog_v1.yaml # 12 configurações quânticas (FQK, PQK, VQC std/reup)
│   │   └── classical_v1.yaml       # 3 baselines clássicos (LogReg, RBF-SVM, RF)
│   └── experiments/
│       ├── pilot_v1.yaml           # Fase 0: 12 datasets (P1_base_d4), 1 seed VQC
│       ├── full_synthetic_v1.yaml  # Fase 1: 84 datasets, 3 seeds VQC
│       ├── external_real_v1.yaml   # Fase 2: 16 datasets reais, 3 seeds VQC
│       └── meta_learning_v1.yaml   # Fase 3: ablações A/B/C/D, LOFO-CV e testes estatísticos
│
├── src/qml_model_selection/
│   ├── __init__.py
│   ├── config.py                   # Modelos Pydantic v2 para validação estrita de YAMLs
│   ├── seeding.py                  # Derivação determinística de SeedSequence por chave
│   │
│   ├── benchmark/
│   │   ├── splits.py               # StratifiedKFold determinístico + contratos de fold
│   │   ├── synthetic/
│   │   │   ├── base.py             # Interface SyntheticFamily + rotação ortogonal + perfis
│   │   │   └── families.py         # Implementação das 12 famílias geométricas F01..F12
│   │   └── real/
│   │       └── loader.py           # Ingestão OpenML/sklearn, verificação SHA-256 e cache
│   │
│   ├── preprocessing/
│   │   └── transforms.py           # Fit-on-train-only: StandardScaler, PCA condicional,
│   │                               # tanh-angle scaling e amplitude norm-preserving
│   │
│   ├── features/
│   │   ├── base.py                 # Interface MetaFeatureExtractor (agnóstica à biblioteca)
│   │   ├── problexity_ext.py       # Set A: wrapper seguro de problexity (22 métricas)
│   │   ├── stats_info_ext.py       # Set B: 10 descritores estatísticos/informacionais
│   │   ├── pymfe_ext.py            # Set C/D: wrapper modular de grupos da PyMFE
│   │   └── circuit_descriptors.py  # Descritores estruturais c_i (extensível para v2)
│   │
│   ├── models/
│   │   ├── base.py                 # Contrato comum BinaryModel (fit, predict_score, diagnostics)
│   │   ├── classical.py            # LogReg, RBF-SVM, RandomForest com CV interna
│   │   └── quantum/
│   │       ├── circuits.py         # Feature maps (angle_ry, zz_iqp, amplitude) e ansätze
│   │       ├── kernels.py          # FQK + PQK (statevector cacheado) + KTA/concentração/rank
│   │       └── vqc.py              # VQC padrão e Data Re-uploading (Adam + early stopping)
│   │
│   ├── runner/
│   │   ├── orchestrator.py         # Execução paralela (ProcessPoolExecutor), checkpoints e logs
│   │   └── manifest.py             # Registro de ambiente (versões Python/PennyLane/CPU/git SHA)
│   │
│   ├── meta_learning/
│   │   ├── dataset_builder.py      # Construção da meta-tabela (m_D, c_i) -> (mu, sigma)
│   │   ├── baselines.py            # Oracle, Random, SingleBestSolver, MetaKNN
│   │   ├── recommenders.py         # Ridge, RF, ExtraTrees, HistGBR + ablação Multi-Output
│   │   └── evaluation.py           # Nested LOFO-CV, Zero-Shot Real, Regret, Kendall, Wilcoxon
│   │
│   ├── storage/
│   │   └── io.py                   # Leitura/escrita atômica em Parquet/JSONL + consolidação
│   │
│   └── cli.py                      # Interface de linha de comando (typer/argparse)
│
├── tests/
│   ├── test_seeding_determinism.py # Reprodutibilidade bit-a-bit de geradores e splits
│   ├── test_synthetic_families.py  # Formas, balanço, ruído de rótulo e ortogonalidade
│   ├── test_no_data_leakage.py     # Auditoria: alterar X_test/y_test não muda fit nem m_D
│   ├── test_quantum_circuits.py    # Normalização de estados, PSD de FQK/PQK, contagem de portas
│   ├── test_vqc_smoke.py           # Convergência básica em problema linear simples (AUC > 0.90)
│   ├── test_meta_features.py       # Extratores A/B/C sem vazamento e sanitização de NaN
│   └── test_meta_evaluation.py     # Integridade de GroupKFold (0 famílias vazando), Regret/Wilcoxon
│
├── artifacts/                      # Saídas geradas (ignoradas pelo Git, exceto resumos finais)
│   ├── datasets_cache/             # Datasets brutos/gerados + hashes
│   ├── runs/<experiment_id>/
│   │   ├── manifest.json           # Versões, git commit, configs exatas, hardware
│   │   ├── checkpoints/            # Resultados atômicos por (dataset_id, config_id, fold_id)
│   │   ├── fold_results.parquet    # Tabela consolidada por fold e seed
│   │   ├── summary_results.parquet # Tabela agregada (mu, sigma, diagnósticos, recursos)
│   │   └── meta_features.parquet   # Meta-features por dataset e conjunto (A/B/C/D)
│   └── reports/<experiment_id>/    # Figuras, tabelas LaTeX/Markdown e veredito H1-H5
│
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## 3. Contratos de Dados (Schemas Principais)

### 3.1. Resultado Atômico de Avaliação (`fold_results.parquet`)

Cada linha representa uma execução `(dataset_id, config_id, fold_id, init_seed)`:

| Coluna | Tipo | Descrição |
|---|---|---|
| `experiment_id` | `str` | Identificador da rodada (ex.: `full_synthetic_v1`) |
| `dataset_id` | `str` | ID único (ex.: `F07_checkerboard_periodic__P1_base_d4`) |
| `dataset_source` | `str` | `synthetic` ou `real` |
| `family_id` | `str` | `F01..F12` nos sintéticos; `dataset_id` nos reais (chave de grupo no CV!) |
| `profile_id` | `str` | `P1_base_d4..P7_hard_d8` ou `real` |
| `n_features_target` | `int` | $4$ ou $8$ |
| `config_id` | `str` | Uma das 12 configs quânticas ou 3 clássicas |
| `fold_id` | `int` | `0..4` |
| `init_seed` | `int` | `0..2` para VQCs; `0` para QKernels/Clássicos determinísticos |
| `roc_auc_test` | `float` | **Métrica primária** no fold de teste |
| `roc_auc_train` | `float` | Diagnóstico de overfitting |
| `balanced_acc_test` | `float` | Métrica secundária |
| `f1_macro_test` | `float` | Métrica secundária |
| `best_inner_params_json` | `str` | Hiperparâmetros escolhidos no CV interno ($C$, $\gamma$, etc.) |
| `fit_time_sec` | `float` | Tempo de treino/construção de kernel |
| `eval_time_sec` | `float` | Tempo de inferência no teste |
| `diagnostics_json` | `str` | KTA, `kernel_offdiag_var`, `kernel_eff_rank`, `vqc_epochs_run`, `pca_var_explained` |
| `config_hash` | `str` | SHA-256 da configuração exata do modelo + dataset + fold |

### 3.2. Tabela Agregada para Meta-Learning (`summary_results.parquet`)

Agregação por `(dataset_id, config_id)`:
- `roc_auc_mean` ($\mu_{D,i}$), `roc_auc_std_folds` ($\sigma_{\text{folds}}$), `roc_auc_std_seeds` ($\sigma_{\text{seeds}}$ para VQCs), `roc_auc_std_total` ($\sigma_{D,i}$);
- Médias de `balanced_acc_test`, `f1_macro_test`, `fit_time_sec`, diagnósticos quânticos;
- Colunas completas dos **descritores estruturais $\mathbf{c}_i$** (`paradigm`, `encoding_family`, `entanglement_topology`, `n_qubits`, `circuit_depth`, `n_1q_gates`, `n_2q_gates`, `n_trainable_params`, etc.).

### 3.3. Tabela de Meta-Features (`meta_features.parquet`)

Uma linha por `(dataset_id, feature_set, fold_id)` (além da visão agregada média/desvio por `dataset_id` sobre os 5 folds de treino):
- Garante rastreabilidade total de estabilidade amostral de cada métrica entre folds e permite auditar taxas de `NaN` ou valores constantes antes do meta-treinamento.

---

## 4. Estratégia de Paralelismo e Performance (24 Núcleos CPU)

- **Evitar oversubscription de threads:** ao lançar `N_workers` processos via `ProcessPoolExecutor` (ex.: `workers = 16` ou `20` nos 24 núcleos, preservando folga de RAM nos 15 GiB), o runner fixa explicitamente `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` dentro de cada worker. Sem isso, BLAS/PennyLane geram contenção severa de threads e perdem 3–5× de velocidade.
- **Backend PennyLane:** preferência por `lightning.qubit` (C++ vetorizado) com *adjoint differentiation* para VQCs (muito mais rápido que `parameter-shift` em simulação exata!) e fallback automático validado para `default.qubit` se necessário.
- **Compartilhamento de estados entre FQK e PQK:** para um mesmo `(dataset_id, fold_id, feature_map)`, o worker calcula a matriz de vetores de estado $\Psi_{\text{train}} \in \mathbb{C}^{N_{\text{tr}} \times 2^{n_q}}$ e $\Psi_{\text{test}} \in \mathbb{C}^{N_{\text{te}} \times 2^{n_q}}$ **uma única vez**, derivando tanto $K_{\text{FQK}}$ quanto $\mathbf{v}(x)$ do PQK na mesma passagem.
- **Escrita atômica:** cada tarefa concluída salva seu JSON/Parquet em arquivo temporário + `os.replace()` em `checkpoints/`, garantindo que nenhum arquivo fique corrompido em caso de queda de energia ou interrupção manual.

---

## 5. Fluxo de CLI e Ciclo de Vida de um Experimento

```bash
# 1. Gerar/baixar datasets e validar manifestos + hashes
uv run qml-msl prepare-datasets --config configs/experiments/pilot_v1.yaml

# 2. Extrair meta-features (Sets A, B, C, D) estritamente sobre folds de treino
uv run qml-msl extract-features --config configs/experiments/pilot_v1.yaml

# 3. Executar benchmark de modelos (com paralelismo e resume automático)
uv run qml-msl run-benchmark --config configs/experiments/pilot_v1.yaml --workers 16

# 4. Auditar integridade (100% fatorial, zero NaNs, invariantes)
uv run qml-msl audit-run --run-dir artifacts/runs/pilot_v1

# 5. Treinar e avaliar meta-modelos (LOFO-CV, ablações, zero-shot real, testes estatísticos)
uv run qml-msl run-meta --config configs/experiments/meta_learning_v1.yaml
```

---

## 6. Dependências Principais (`pyproject.toml`)

- **Núcleo numérico & ML:** `numpy`, `scipy`, `pandas`, `pyarrow` (Parquet), `scikit-learn`
- **Computação Quântica:** `pennylane`, `pennylane-lightning` (com diferenciação adjoint via `torch` ou `autograd`/`jax` — **decisão recomendada: `pennylane` + `torch` (CPU)** ou `jax` para Adam vetorizado e rápido; `torch` CPU tem ótima integração com `qml.qnn` / `lightning.qubit` adjoint e zero surpresas de instalação em Linux)
- **Meta-Features:** `problexity`, `pymfe` (isoladas atrás de adaptadores em `src/qml_model_selection/features/`)
- **Configuração, CLI & Qualidade:** `pydantic>=2`, `pyyaml`, `typer`, `rich`, `matplotlib`, `seaborn`, `pytest`, `ruff`

---

## 7. Plano de Transição do Repositório e Próximas Fases de Implementação

Assim que esta especificação (os 3 documentos em `docs/`) for revisada e aprovada:

1. **Higienização do repositório:** remover os diretórios legados da IC antiga (`datasets/`, `meta_dados/`, `requirements/`, `training_models/`), mantendo `notes.txt` e `relatorio_final_pibic_assinado_assinado.pdf` apenas no `.gitignore` (ou removidos conforme sua preferência), e inicializar `pyproject.toml` com `uv`.
2. **Sprint 1 — Benchmark & Pré-processamento:** implementar `config.py`, `seeding.py`, as 12 famílias sintéticas, o loader de datasets reais com manifesto SHA-256, `splits.py`, `transforms.py` e os testes de determinismo e ausência de vazamento.
3. **Sprint 2 — Modelos Quânticos, Clássicos e Descritores:** implementar os 6 Quantum Kernels (com cache de statevector + diagnósticos), os 6 VQCs (com adjoint diff + early stopping), os 3 baselines clássicos, os extratores de meta-features (A/B/C/D) e os descritores de circuito $\mathbf{c}_i$, todos cobertos por testes unitários.
4. **Sprint 3 — Runner Paralelo + Experimento Piloto (Fase 0):** executar o piloto de 12 datasets, auditar calibração de dificuldade, tempos de execução, convergência dos VQCs e estabilidade das meta-features antes de disparar o benchmark completo (Fases 1–3).
