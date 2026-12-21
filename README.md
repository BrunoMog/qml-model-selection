# QML Model Selection Lab

**Meta-Learning para Seleção e Ranqueamento de Modelos de Aprendizado de Máquina Quântico em Problemas de Classificação Binária**

> **Status atual:** Especificação **`v1.0.0`** congelada (com adendo de implementação **`v1.0.1`**); Etapas 1–4 implementadas, calibração isolada **`12/12 PASS`**, piloto da Fase 0A concluído (`1.040/1.040 ok`, `max_roc_auc_recompute_err = 0.0`) e correções de integridade pós-auditoria aplicadas.

---

## Visão Geral

O **QML Model Selection Lab** (`qml_model_selection`) investiga em quais condições meta-features extraídas de um conjunto de suporte rotulado ($\mathbf{m}_D$), combinadas a descritores estruturais de configurações quânticas ($\mathbf{c}_i$), permitem prever o desempenho esperado (ROC-AUC) e ranquear modelos de Aprendizado de Máquina Quântico em famílias de problemas não vistas durante o treinamento — sem executar circuitos quânticos no tempo de inferência.

O projeto integra no mesmo protocolo controlado:
- **4 paradigmas QML (catálogo estruturado de 12 configurações selecionadas):** Fidelity Quantum Kernels (FQK), Projected Quantum Kernels (PQK via 1-RDM), VQCs padrão e VQCs com *Data Re-uploading* (incluindo ablações sem emaranhamento);
- **3 baselines clássicos calibrados** (`LogisticRegression`, `RBF-SVM`, `RandomForest`) como referência experimental forte;
- **Benchmark controlado + externo:** 84 datasets sintéticos (12 famílias geométricas formalizadas × 7 perfis de perturbação/estresse) e 12 datasets externos puramente numéricos sem estrutura conhecida de série temporal, sujeitos repetidos ou ensembles (11 observacionais + 1 simulado por Monte Carlo);
- **Ablação empírica de meta-features (extraídas em pipeline pré-PCA dedicado)** (`problexity`, 10 descritores estatísticos/informacionais enxutos, `PyMFE` intrínseco e *landmarking* diagnóstico) e **ablação pareada dos descritores estruturais $\mathbf{c}_i$**;
- **Validação rigorosa sem vazamento:** pré-processamento aninhado em dois níveis (CV externo e interno), paridade de 100% dos dados de treino entre VQCs, Kernels e Clássicos, validação *Nested Leave-One-Family-Out* (LOFO-CV) e avaliação *zero-shot* exploratória em dados reais.

---

## Documentação da Especificação (`docs/`)

1. **[docs/research-proposal.md](docs/research-proposal.md)** — Motivação, posicionamento frente ao estado da arte, pergunta de pesquisa, hipóteses falsificáveis (`H1`–`H5`, com modelo primário pré-especificado), escopo v1 vs. v2 e ameaças à validade.
2. **[docs/experimental-protocol.md](docs/experimental-protocol.md)** — Invariantes experimentais, leis matemáticas geradoras das 12 famílias sintéticas, catálogo limpo dos 12 datasets reais, catálogo de modelos, protocolo simétrico 2-passos dos VQCs, fórmulas exatas de KTA/CKTA/erank/variância/Regret e protocolo estatístico.
3. **[docs/architecture.md](docs/architecture.md)** — Estrutura modular do pacote, schemas (`fold_results.parquet`, `predictions.parquet`, `splits_manifest.json`), checkpointing atômico com `subsample_variant_id` e `init_seed`, `KernelPairJob`, tratamento explícito de falhas e plano incremental de implementação.
4. **[docs/literature-review.md](docs/literature-review.md)** — Estratégia de busca bibliográfica reproduzível (consultas `Q1`–`Q6` no arXiv com IDs retornados), critérios de inclusão/exclusão e rastreabilidade entre artigos e decisões de projeto.

---

## Roadmap

- [x] Auditoria crítica da investigação anterior e revisão bibliográfica (até dezembro de 2026)
- [x] Especificação científica e técnica congelada em `v1.0.0` após três rodadas de auditoria (adendo técnico `v1.0.1`)
- [x] Etapa 1: Ambiente `uv`, benchmark sintético (`F01..F12`, `P1..P7`) e testes de distribuição/determinismo
- [x] Etapa 2: Pipelines separados (modelos vs. meta-features pré-PCA) e extratores Sets A/B/C/D com testes de *no-leakage*
- [x] Etapa 3 & Fase 0A: Catálogo completo (12 quânticos + 3 clássicos), calibração isolada (`12/12 PASS`), piloto (`1.040/1.040 ok`) e endurecimento pós-auditoria (`v1.0.1`)
- [ ] Etapa 5 & Fases 1–3: Benchmark sintético completo (11.340 execuções), benchmark externo (1.620 + sensibilidade), meta-learning e relatório final
