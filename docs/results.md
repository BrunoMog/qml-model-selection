# Resultados Observados — QML Model Selection Lab

Este documento resume, de forma direta e visual, o que foi testado e o que os dados mostraram após a execução completa do experimento: **13.770 execuções individuais** (sem nenhuma falha silenciosa e com 100% de reprodução exata das predições), cobrindo **84 datasets sintéticos** (12 geometrias × 7 perfis) e **12 datasets reais externos** (mais 6 variantes extras de sensibilidade).

---

## Como o experimento funciona

```mermaid
flowchart LR
    A["Datasets (84 sintéticos + 12 externos)"] --> B["Meta-features pré-PCA"]
    A --> C["Benchmark completo (12 QML + 3 clássicos)"]
    B --> D["Meta-recomendador"]
    C --> D
    D --> E["Ranking QML sem rodar circuitos"]
```

A ideia central é simples: em vez de treinar todos os modelos quânticos para cada novo problema, extraímos características estatísticas e de complexidade dos dados de treino (antes do PCA) e combinamos essas pistas com a estrutura de cada circuito (paradigma, codificação, profundidade e portas de 2 qubits) para prever o desempenho esperado (ROC-AUC) e recomendar as melhores opções.

---

## 1. Quem teve melhor desempenho médio?

![Comparação média de ROC-AUC entre modelos sintéticos e externos reais](figures/fig1_model_comparison.png)

- **Em média, os métodos mais simples e bem calibrados lideraram:** `pqk_angle_ry` (kernel projetado sem emaranhamento) obteve **0,891** nos 84 sintéticos e **0,910** nos 12 externos, praticamente empatado com `classical_rbf_svm` (**0,890** / **0,908**).
- **Empate técnico com os clássicos (sem "vantagem quântica"):** a diferença entre o melhor modelo quântico e o melhor clássico por dataset foi mínima — média de **−0,0016** nos sintéticos (quânticos venceram em 47,6% dos casos), **+0,0026** nos 12 externos e **+0,0015** nos 11 estritamente observacionais.
- **Re-uploading superou VQCs padrão:** entre os circuitos variacionais, `vqc_reup_ry_strong` liderou (**0,839** nos sintéticos; **0,890** nos externos), com grande margem sobre os VQCs de codificação única.

---

## 2. Cada geometria favorece uma família diferente?

![Heatmap de especialização das 12 famílias sintéticas × 12 configurações quânticas](figures/fig2_family_heatmap.png)

- **Sim, há especialização clara:** `fqk_amplitude` brilhou em `F06 XOR` (0,90), `F11 Aniso.` (0,95) e `F12 Sparse` (0,94), mas colapsou em `F05 Spirals` (0,56), `F07 Checker` (0,56) e `F08 Parity` (0,52).
- **Re-uploading se destacou nos problemas mais difíceis:** nas 5 famílias não lineares/periódicas (`F05`–`F09`), o melhor VQC com *Data Re-uploading* superou o melhor VQC padrão em **91,4%** dos datasets (**+0,121** de ROC-AUC em média: 0,806 vs. 0,685).
- **Por outro lado, `pqk_angle_ry` foi muito consistente:** obteve os maiores valores em `F04`, `F05`, `F07`, `F08`, `F09`, `F11` e ficou próximo do topo nas demais, tornando o *SingleBestSolver* um baseline difícil de bater.

---

## 3. O meta-recomendador funciona em famílias nunca vistas?

![Recommendation Regret médio na validação fora da família (LOFO-CV)](figures/fig3_meta_regret_lofo.png)

Na validação *Leave-One-Family-Out* (LOFO-CV), o recomendador treina em 11 famílias e recomenda modelos para uma 12ª família totalmente inédita. O *Regret* mede quanto ROC-AUC se perde ao escolher o 1º recomendado em vez do melhor modelo real (*Oracle*). Quanto menor, melhor.

| Modelo (`Set B`, descritores completos) | Regret médio | Hit@1 (ε = 0,01) | Hit@3 (ε = 0,01) | Kendall τ | Spearman ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Oracle` (teto teórico) | 0,0000 | 1,000 | 1,000 | 1,000 | 1,000 |
| `SingleBestSolver` (sempre escolhe o líder médio) | **0,0063** | 0,857 | 0,917 | 0,447 | 0,578 |
| `ExtraTrees` | 0,0065 | 0,845 | **0,940** | **0,632** | **0,768** |
| `RandomForest` | 0,0066 | 0,857 | 0,929 | 0,619 | 0,754 |
| `MetaKNN` | 0,0069 | 0,833 | **0,940** | 0,615 | 0,753 |
| `HistGBR` (modelo primário pré-especificado) | 0,0114 | 0,762 | 0,917 | 0,605 | 0,741 |
| `Ridge` (com interações) | 0,0350 | 0,536 | 0,821 | 0,536 | 0,680 |
| `Random` (escolha aleatória esperada) | 0,1019 | 0,173 | 0,450 | 0,000 | 0,000 |

- **Contra escolha aleatória, ganho enorme:** `HistGBR` venceu o `Random` nas **12/12 famílias** (regret 8,9× menor; `p_holm = 0,00049`).
- **Contra o melhor modelo fixo, não houve ganho no Top-1:** `HistGBR` (`0,0114`) não superou o `SingleBestSolver` (`0,0063`; `p_holm = 1,0`), principalmente porque errou em uma única família (`F05 Spirals`: regret `0,0483` vs. `0,0009`). Já `ExtraTrees` em `Set C` (`PyMFE` intrínseco) atingiu o menor regret geral (**0,0062**, Hit@1 **0,869**, τ **0,654**, ρ **0,791**).
- **Onde o meta-learning realmente brilhou:** na **ordenação completa das 12 arquiteturas**. O ranking de `ExtraTrees`, `RandomForest`, `MetaKNN` e `HistGBR` (τ = **0,605–0,654**, ρ = **0,741–0,791**) é muito mais fiel à realidade do que repetir sempre o ranking médio fixo (τ = **0,447**, ρ = **0,578**).

---

## 4. Descritores de circuito e transferência para dados reais

![Ablação de descritores estruturais e transferência zero-shot para dados reais](figures/fig4_ablations_and_zeroshot.png)

- **Ablação de descritores de circuito (esquerda):** adicionar os descritores numéricos completos (`Abl. 3`) **não** superou usar apenas a identidade nominal (`Abl. 1`) no regret Top-1 do `HistGBR` (`0,0114` vs. `0,0065`), embora tenha elevado o Kendall τ (`0,605` vs. `0,571`). No `Ridge`, criar todas as interações lineares `m × c` gerou sobreajuste claro (`0,0063` sem interação em `Abl. 0` → `0,0350` em `Abl. 3`).
- **Transferência *zero-shot* para dados reais (direita):** modelos treinados **apenas** nos 84 sintéticos transferiram bem para dados reais, mantendo regret entre **0,0071** e **0,0110** nos 12 externos (**0,0077** a **0,0120** nos 11 observacionais), bem abaixo do aleatório (`0,0459` / `0,0442`) e próximos ao `SingleBestSolver` (`0,0070` / `0,0076`). O `Ridge` sofreu extrapolação de escala (`0,0596`).

| Modelo (`Set B`, Zero-Shot) | Regret (12 externos) | Regret (11 observacionais) | Hit@1 (12) | Hit@3 (12) | Kendall τ (12) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SingleBestSolver` | **0,0070** | **0,0076** | 0,750 | 0,833 | 0,444 |
| `MetaKNN` | 0,0071 | 0,0077 | 0,750 | **0,917** | **0,464** |
| `ExtraTrees` | 0,0081 | 0,0088 | 0,750 | 0,833 | 0,439 |
| `RandomForest` | 0,0092 | 0,0100 | 0,750 | 0,833 | 0,429 |
| `HistGBR` | 0,0110 | 0,0120 | 0,667 | 0,833 | 0,398 |
| `Random` | 0,0459 | 0,0442 | 0,236 | 0,544 | 0,000 |
| `Ridge` | 0,0596 | 0,0578 | 0,167 | 0,667 | −0,023 |

---

## 5. O que acontece dentro dos circuitos quânticos?

![Concentração de kernels (d=4 para d=8) e variância por semente nos VQCs](figures/fig5_quantum_diagnostics.png)

- **Concentração do kernel `ZZ/IQP` (esquerda):** ao dobrar de 4 para 8 qubits (`P1 → P2`), a variância fora da diagonal do `fqk_zz_iqp` despencou **8,7×** (`0,0252 → 0,0029`) e o *effective rank* normalizado subiu de `0,216` para `0,827` (a matriz de Gram fica mais próxima da identidade). O `pqk_zz_iqp` (projeção 1-RDM) caiu bem menos: **1,9×** (`0,0199 → 0,0103`). Ainda assim, ambos perderam cerca de 0,055–0,059 de AUC nesse salto.
- **Sensibilidade forte à inicialização nos VQCs (direita):** entre **42,6% e 53,0%** da variância nos sintéticos (**31,3% a 43,3%** nos externos) veio exclusivamente da semente inicial. Mais impressionante: trocar apenas a semente mudou qual VQC era o líder em **75,0%** dos datasets — tanto nos 84 sintéticos quanto nos 12 externos. Avaliar VQCs com uma única semente gera rankings pouco confiáveis.

---

## 6. Custo de emaranhamento vs. desempenho (Fronteira de Pareto)

![Fronteira de Pareto comparando ROC-AUC médio e número de portas CNOT](figures/fig6_pareto_frontier.png)

- **Menos emaranhamento foi suficiente (e melhor):** nas famílias mais simples (`F01 Linear` e `F02 Blobs`), configurações sem nenhuma porta CNOT empataram (dentro de 0,01) ou superaram as emaranhadas em **92,9%** (`13/14`) dos datasets.
- **Ponto único de Pareto:** tanto nos 84 sintéticos quanto nos 12 externos, **`pqk_angle_ry`** (0 CNOTs, profundidade 1) dominou simultaneamente em desempenho médio e em menor custo de circuito.

---

## 7. Resumo das hipóteses

| Hipótese | Pergunta resumida | Resultado observado |
| --- | --- | --- |
| **H1** | Meta-recomendador supera `Random` e `SingleBestSolver` no Top-1? | **Parcial:** bate `Random` com folga (12/12 famílias, `p_holm = 0,00049`) e melhora muito o ranking global (τ até `0,654` vs. `0,447`), mas **não** bate `SingleBestSolver` no regret Top-1. |
| **H2** | Descritores estruturais do circuito ajudam mais que o ID nominal? | **Não no Top-1 / Misto no ranking:** no `HistGBR`, `Abl. 1` venceu no regret, enquanto `Abl. 3` melhorou o τ. No `Ridge`, as interações pioraram por sobreajuste. |
| **H3** | Expandir `Set A` (`problexity`) para `Set B/C/D` traz ganho claro? | **Não conclusivo:** resultados muito próximos entre os conjuntos. O menor regret geral veio de `ExtraTrees` com `Set C` (`0,0062`). |
| **H4a** | `FQK ZZ/IQP` concentra mais que `PQK ZZ/IQP` de d = 4 para d = 8? | **Sim (concentração):** queda de **8,7×** no FQK vs. **1,9×** no PQK (embora a queda de AUC tenha sido parecida). |
| **H4b** | *Data Re-uploading* vence VQC padrão e sementes importam? | **Sim:** `re-up` venceu em **91,4%** das famílias não lineares (+0,121 AUC). Trocar a semente mudou o VQC líder em **75%** dos datasets. |
| **H4c** | Em `F01/F02`, circuitos sem emaranhamento empatam e dominam Pareto? | **Sim:** 92,9% dentro de ±0,01 ou acima. `pqk_angle_ry` (0 CNOTs) foi o único ótimo de Pareto. |
| **H5** | Meta-modelos transferem *zero-shot* para reais e QML empata com clássicos? | **Sim:** regret externo baixo (`0,0071–0,0110` vs. `0,0459` aleatório) e Δ(QML − Clássico) próximo de zero (`−0,0016` sint.; `+0,0026` reais). |

---

## Limitações importantes

1. **Pequena escala e simulação sem ruído:** todos os testes usam 3–8 qubits com simulação exata de vetor de estados. Os resultados não se extrapolam automaticamente para hardware NISQ ruidoso ou problemas maiores.
2. **Subamostragem em `htru2_pulsar`:** por ser fortemente desbalanceado (~9% de positivos, cerca de 27 exemplos positivos em `N = 300`), o ranking entre os 15 modelos oscilou bastante entre subamostras (`ρ = −0,257` e `0,168`). Já em `magic_gamma_telescope` (`ρ = 0,879 / 0,932`) e `spambase` (`ρ = 0,750 / 0,904`) os rankings foram bem estáveis.
3. **Compressão PCA no `spambase`:** reduzir de 57 para 8 atributos preservou apenas **38,1%** da variância (em comparação com 71%–99,6% nos demais datasets reais reduzidos).
4. **Poucas famílias independentes:** embora existam 84 datasets sintéticos, eles vêm de 12 famílias geométricas, o que limita o poder estatístico de comparações entre recomendadores muito próximos.

---

## Onde encontrar os detalhes técnicos

Para quem quiser auditar o desenho experimental completo, as fórmulas matemáticas ou a arquitetura do código, a documentação técnica está em:

- [research-proposal.md](research-proposal.md) — proposta científica e hipóteses
- [experimental-protocol.md](experimental-protocol.md) — geradores sintéticos, datasets reais e protocolo de validação
- [architecture.md](architecture.md) — módulos, checkpoints e schemas de dados
- [literature-review.md](literature-review.md) — revisão bibliográfica reproduzível
