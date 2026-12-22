# QML Model Selection Lab

Um projeto independente de pesquisa e portfólio que investiga **como recomendar e ranquear modelos de Aprendizado de Máquina Quântico (QML)** para classificação binária — sem precisar rodar todos os circuitos a cada novo dataset.

O projeto reconstrói do zero um estudo anterior de iniciação científica, corrigindo problemas de vazamento de dados, cobertura incompleta e instabilidade de inicialização, com **13.770 execuções auditadas** (zero falhas) em **84 datasets sintéticos** e **12 datasets reais externos**.

---

## Como funciona

```mermaid
flowchart LR
    A["Datasets (84 sintéticos + 12 externos)"] --> B["Meta-features pré-PCA"]
    A --> C["12 modelos QML + 3 clássicos"]
    B --> D["Meta-recomendador"]
    C --> D
    D --> E["Ranking e recomendação"]
```

---

## Principais resultados em resumo

Veja a análise completa, com todas as tabelas, gráficos e limitações, em **[docs/results.md](docs/results.md)**.

![Comparação média de ROC-AUC entre modelos sintéticos e externos reais](docs/figures/fig1_model_comparison.png)

- **Modelos simples foram os mais fortes e estáveis:** `pqk_angle_ry` (0 portas CNOT, profundidade 1) liderou tanto nos 84 sintéticos (**0,891**) quanto nos 12 externos (**0,910**), empatando tecnicamente com `classical_rbf_svm` (**0,890** / **0,908**).
- **Data Re-uploading superou VQCs padrão:** nas famílias não lineares/periódicas (`F05`–`F09`), os VQCs com *Data Re-uploading* venceram em **91,4%** dos datasets (+0,121 de ROC-AUC médio).
- **Sementes de inicialização mudam o vencedor:** nos VQCs, 31%–53% da variância veio apenas da semente inicial, e variar a semente trocou o VQC líder em **75%** dos datasets.
- **Concentração em kernel emaranhado:** de 4 para 8 qubits, a variância fora da diagonal do `fqk_zz_iqp` caiu **8,7×**, contra **1,9×** no `pqk_zz_iqp`.

![Recommendation Regret médio na validação fora da família (LOFO-CV)](docs/figures/fig3_meta_regret_lofo.png)

- **Meta-learning aprende bem o ranking, mas não bate o melhor modelo fixo no Top-1:** em famílias inéditas (LOFO-CV), o recomendador reduz o *regret* em até **16×** frente ao aleatório (`0,1019 → 0,0062`) e melhora bastante a ordenação completa das 12 opções (`Kendall τ` de **0,447 → 0,654**), porém empata com repetir sempre `pqk_angle_ry` (`0,0063`) na escolha do 1º colocado.
- **Boa transferência para dados reais (*zero-shot*):** treinados só nos sintéticos, `MetaKNN`, `ExtraTrees`, `RandomForest` e `HistGBR` mantiveram *regret* entre **0,0071 e 0,0110** nos 12 datasets reais (vs. `0,0459` aleatório).

---

## Como reproduzir

Requer Python 3.12 e [`uv`](https://docs.astral.sh/uv/).

```bash
# Instalar dependências e rodar todos os testes offline
uv sync --frozen
uv run pytest -v

# Reexecutar as etapas do pipeline (opcional — os benchmarks completos levam algumas horas em CPU)
uv run qml-msl prepare-synthetic --config configs/datasets/synthetic_v1.yaml
uv run qml-msl prepare-real --config configs/datasets/real_manifest.yaml
uv run qml-msl extract-features --datasets-dir artifacts/datasets_cache/synthetic_v1 --output-dir artifacts/runs/full_synthetic_v1
uv run qml-msl extract-features --datasets-dir artifacts/datasets_cache/real_v1 --output-dir artifacts/runs/external_real_v1
uv run qml-msl run-benchmark --config configs/experiments/full_synthetic_v1.yaml --kernel-workers 10 --vqc-workers 10 --classical-workers 10
uv run qml-msl run-benchmark --config configs/experiments/external_real_v1.yaml --kernel-workers 10 --vqc-workers 10 --classical-workers 10
uv run qml-msl run-meta --config configs/experiments/meta_learning_v1.yaml --workers 12
```

---

## Documentação

- **[Resultados e figuras (`docs/results.md`)](docs/results.md)** — leitura rápida com todos os 6 gráficos, tabelas e conclusões.
- **Especificações técnicas e desenvolvimento:**
  - [docs/research-proposal.md](docs/research-proposal.md) — proposta científica e hipóteses
  - [docs/experimental-protocol.md](docs/experimental-protocol.md) — fórmulas, famílias sintéticas e protocolo sem vazamento
  - [docs/architecture.md](docs/architecture.md) — módulos, checkpoints e CLI
  - [docs/literature-review.md](docs/literature-review.md) — revisão bibliográfica reproduzível
