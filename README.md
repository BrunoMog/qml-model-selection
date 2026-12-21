# QML Model Selection Lab

**Meta-Learning para Seleção e Ranqueamento de Modelos de Aprendizado de Máquina Quântico em Problemas de Classificação Binária**

> **Status atual:** Especificação científica e técnica em revisão (`v1.1-draft` — aguardando 2ª rodada de auditoria antes do congelamento `v1.0` e início da implementação).

---

## Visão Geral

O **QML Model Selection Lab** (`qml_model_selection`) investiga em quais condições meta-features extraídas de um conjunto de suporte rotulado ($\mathbf{m}_D$), combinadas a descritores estruturais de configurações quânticas ($\mathbf{c}_i$), permitem prever o desempenho esperado (ROC-AUC) e ranquear modelos de Aprendizado de Máquina Quântico em famílias de problemas não vistas durante o treinamento — sem executar circuitos quânticos no tempo de inferência.

O projeto integra no mesmo protocolo controlado:
- **4 paradigmas QML (12 configurações selecionadas):** Fidelity Quantum Kernels (FQK), Projected Quantum Kernels (PQK via 1-RDM), VQCs padrão e VQCs com *Data Re-uploading* (incluindo ablações sem emaranhamento);
- **3 baselines clássicos calibrados** (`LogisticRegression`, `RBF-SVM`, `RandomForest`) como referência honesta de calibração;
- **Benchmark controlado + externo:** 84 datasets sintéticos (12 famílias geométricas formalizadas × 7 perfis de perturbação/estresse) e 12 datasets reais puramente numéricos e i.i.d.;
- **Ablação empírica de meta-features** (`problexity`, descritores estatísticos/informacionais enxutos, `PyMFE` intrínseco e *landmarking* diagnóstico) e **ablação pareada dos descritores estruturais $\mathbf{c}_i$**;
- **Validação rigorosa sem vazamento:** pré-processamento aninhado nos CVs externo e interno, validação *Nested Leave-One-Family-Out* (LOFO-CV), *bootstrap* agrupado por família e avaliação *zero-shot* exploratória em dados reais.

---

## Documentação da Especificação (`docs/`)

1. **[docs/research-proposal.md](docs/research-proposal.md)** — Motivação, posicionamento frente ao estado da arte, pergunta de pesquisa, hipóteses falsificáveis (`H1`–`H5`), escopo v1 vs. v2 e ameaças à validade.
2. **[docs/experimental-protocol.md](docs/experimental-protocol.md)** — Invariantes experimentais, leis matemáticas geradoras das 12 famílias sintéticas, seleção limpa dos 12 datasets reais, catálogo de modelos, definições exatas das meta-features e protocolo estatístico.
3. **[docs/architecture.md](docs/architecture.md)** — Estrutura modular do pacote, schemas Parquet/JSON, checkpointing atômico por `(experiment_id, dataset_id, config_id, fold_id, init_seed)`, paralelismo compatível com compartilhamento de estado entre FQK/PQK e plano incremental de implementação.
4. **[docs/literature-review.md](docs/literature-review.md)** — Estratégia de busca bibliográfica reproduzível (arXiv + periódicos), critérios de inclusão/exclusão e tabela de rastreabilidade entre artigos e decisões de projeto.

---

## Roadmap

- [x] Auditoria crítica da investigação anterior e revisão bibliográfica (até 2026)
- [x] Especificação científica e técnica (`v1.0-draft` $\to$ revisão `v1.1-draft` após 1ª auditoria)
- [ ] 2ª auditoria e congelamento da especificação (`v1.0`)
- [ ] Implementação incremental: benchmark sintético $\to$ extratores de meta-features $\to$ pipeline vertical mínimo
- [ ] Fase 0A: Piloto $d \in \{4, 8\}$ com 3 seeds e profiling empírico de tempo/memória RSS
- [ ] Fases 1–3: Benchmark sintético completo, benchmark real externo, meta-learning e relatório final
