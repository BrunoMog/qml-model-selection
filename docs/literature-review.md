# Revisão Bibliográfica Estruturada — QML Model Selection Lab

**Data das consultas:** 2026-12-20  
**Versão:** `v1.0-rc2`  
**Finalidade:** Documentar de forma reproduzível e auditável as buscas realizadas, os identificadores efetivamente retornados pelas APIs, os critérios de inclusão/exclusão e o mapeamento direto entre a literatura (até dezembro de 2026) e as decisões metodológicas do projeto.

---

## 1. Estratégia de Busca e Fontes

### Fontes Consultadas
1. **arXiv API** (via ferramenta oficial `literature-search-arxiv`, respeitando termos de uso em https://info.arxiv.org/help/api/index.html).
2. **Verificação bibliográfica complementar via busca web** para confirmação de publicação definitiva em periódicos/DOIs (`Qmes` em *Computer Physics Communications*) e verificação de parâmetros oficiais de bibliotecas (`problexity`, `PyMFE`, `qml-benchmarks`).

### Consultas Executadas no arXiv (`2026-12-20`) e IDs Efetivamente Retornados

| ID | Consulta (arXiv Query Syntax) | Ordenação | Retornados | IDs arXiv Efetivamente Retornados |
|---|---|---|---|---|
| `Q1` | `(abs:"meta-learning" OR abs:"algorithm selection" OR abs:"AutoQML" OR abs:"automated quantum machine learning") AND (abs:"quantum circuit" OR abs:"variational quantum" OR abs:"quantum kernel")` | Relevância (`max=12`) | 12 | `2205.09115v1`, `2506.21940v3`, `2407.12636v1`, `2609.04652v1`, `2103.08572v2`, `2003.02989v2`, `2501.05906v1`, `2512.05058v1`, `2602.15706v1`, `1907.05415v1`, `2507.16373v3`, `2206.09966v1` |
| `Q2` | `(abs:"data complexity" OR abs:"complexity measures" OR abs:"meta-features" OR abs:"problexity") AND (abs:"quantum machine learning" OR abs:"variational quantum" OR abs:"quantum kernel")` | Relevância (`max=12`) | 10 | `2504.11846v1`, `2601.15483v1`, `2602.20352v1`, `2609.04652v1`, `2306.13461v2`, `2610.24426v1`, `2509.16410v2`, `2604.19076v1`, `2503.00080v2`, `1501.00559v1` |
| `Q3` | `(ti:"quantum kernel" OR ti:"benchmarking quantum machine learning" OR ti:"Better than classical") AND (abs:"variational" OR abs:"classification" OR abs:"kernel")` | Relevância (`max=12`) | 12 | `2403.07059v2`, `2408.10274v2`, `2511.10831v3`, `2203.08884v1`, `2207.05865v2`, `2210.06971v3`, `2604.07896v1`, `2601.03974v1`, `2211.01134v2`, `2606.16191v1`, `2605.17587v1`, `2004.03489v1` |
| `Q4` | `(ti:"AutoQML" OR ti:"ansatz selection" OR ti:"encoding selection" OR ti:"feature map selection" OR ti:"circuit selection" OR ti:"algorithm selection") AND (abs:"quantum" AND abs:"classification")` | Relevância (`max=12`) | 2 | `2609.04652v1`, `2208.13246v1` |
| `Q5` | `(ti:"Power of data in quantum machine learning" OR ti:"Supervised quantum machine learning models are kernel methods" OR ti:"Better than classical" OR ti:"kernel-target alignment" OR ti:"exponential concentration") AND abs:"quantum"` | Relevância (`max=12`) | 12 | `2101.11020v2`, `2608.24923v1`, `2011.01938v2`, `2502.08225v1`, `quant-ph/0006018v1`, `2211.04543v1`, `2403.07059v2`, `1112.3330v1`, `2306.14515v1`, `2208.11060v2`, `2505.10062v2`, `2605.16051v1` |
| `Q6` | `(abs:"AutoQML" OR abs:"sQUlearn" OR abs:"quantum algorithm selection" OR abs:"meta-learning") AND (abs:"variational quantum classifier" OR abs:"quantum kernel")` | Data submissão desc. (`max=10`) | 4 | `2609.04652v1`, `2604.19076v1`, `2512.05058v1`, `2311.08990v2` |

### Critérios de Inclusão e Exclusão

- **Incluídos:** artigos teóricos, revisões ou estudos empíricos abordando (i) meta-learning / seleção automatizada de encodings ou circuitos em QML supervisionado, (ii) medidas clássicas de complexidade de dados aplicadas a QML, (iii) fundamentos comparativos entre VQCs, *Data Re-uploading*, Fidelity Quantum Kernels e Projected Quantum Kernels, ou (iv) metodologia e rigor de benchmarking em QML.
- **Excluídos do núcleo principal:** trabalhos focados apenas em meta-inicialização de parâmetros para otimização combinatória/química quântica (ex.: `2501.05906v1`, `2512.05058v1`, `2602.15706v1`, `2507.16373v3`), aplicações verticais isoladas sem contribuição metodológica para seleção de modelos (`2504.11846v1`, `2503.00080v2`, `2606.16191v1`, `2605.17587v1`), ou resultados fora de escopo (ex.: jogos XOR `1112.3330v1`, busca de Grover `2211.04543v1`, portfólios clássicos `2601.03974v1`).
- **Referências fundacionais clássicas/matemáticas adicionadas diretamente:** Cortes et al. (2012, *Centered KTA*), Roy & Vetterli (2007, *Effective Rank*), Cerezo et al. (2021, *Cost-function dependent barren plateaus*), Pérez-Salinas et al. (2020, *Data Re-uploading*), Sim et al. (2019), Lorena et al. (2019) e Komorniczak & Ksieniewicz (2023).

---

## 2. Síntese dos Artigos Selecionados e Impacto no Desenho Experimental

| Referência | Ano | Tipo / Veículo | Contribuição Principal | Decisão Diretamente Influenciada no Projeto |
|---|---|---|---|---|
| **Tung et al. (2026b) — `Qmes`** (`10.1016/j.cpc.2026.110521` / `arXiv:2609.04652v1`) | 2026 | *Comput. Phys. Commun.* Vol. 332 | Pacote Python de meta-learning usando complexidade clássica para recomendar *encodings* em Quantum Kernels (105 datasets de classificação; redução de 2,2× no *regret*). | Define o estado da arte imediato; posiciona nosso projeto na combinação multi-paradigma (FQK, PQK, VQC, Re-uploading) + descritores estruturais $\mathbf{c}_i$ + custo + LOFO-CV; adota *Recommendation Regret* como métrica primária. |
| **Tung et al. (2026a)** (`arXiv:2604.19076v1`) | 2026 | Preprint arXiv | Avalia 9 circuitos de encoding + 24 métricas de complexidade + 14 modelos clássicos em QKMs (Top-3 até 85,7%). | Confirma sinal preditivo de métricas clássicas de complexidade em QKMs sem avaliação quântica na inferência. |
| **Pere (2025)** (`arXiv:2509.16410v2`) | 2025 | Preprint arXiv | Teste pré-especificado em 27 datasets (LODO): complexidade de dados **não** previu vantagem quântica frente a 6 baselines clássicos ($R^2 = -0{,}94$). | Evita formular o projeto como previsão de "vantagem quântica"; motiva manter baselines clássicos fortes e formular o alvo como seleção entre modelos QML. |
| **Rhrissorrakrai et al. (2026)** (`arXiv:2601.15483v1`) | 2026 | Preprint arXiv | Assinatura multivariada (entropia, $F_1$, curtose, correlações) previu utilidade condicional de *Projected Quantum Learning* (AUC = 0,88). | Inspira os descritores estatísticos/informacionais do **Set B** e reforça a inclusão de **PQKs**. |
| **Tanner, Kam & Wang (2026)** (`arXiv:2604.07896v1`) | 2026 | Revisão arXiv | Revisão abrangente de QKMs supervisionados não-variacionais (FQK vs. PQK, concentração, propriedades espectrais). | Orienta os diagnósticos de kernel (*effective rank*, concentração off-diagonal, KTA/CKTA). |
| **Ryu, Hur & Park (2026)** (`arXiv:2610.24426v1`) | 2026 | Preprint arXiv | Generalização baseada em margem para encodings fixos vs. treináveis em 19.440 execuções simuladas. | Reforça a distinção entre *encodings* fixos (QKMs/VQC padrão) e *encodings* escalados/treináveis (*Data Re-uploading*). |
| **Bowles, Ahmed & Schuld (2024)** (`arXiv:2403.07059v2`) | 2024 | Benchmark PennyLane | Estudo em 160 datasets: clássicos frequentemente vencem; circuitos sem emaranhamento frequentemente empatam ou superam circuitos emaranhados. | Motiva os 3 baselines clássicos calibrados e as ablações explícitas sem emaranhamento (`angle_ry` kernel, `vqc_std_angle_prod`, `vqc_reup_ry_prod`). |
| **Alvarez-Estevez (2024)** (`arXiv:2408.10274v2`) | 2024 | Preprint arXiv | Compara QKE fixo vs. QKT treinável; mostra que escolher bem um *feature map* fixo + $C$ frequentemente supera o custo do QKT. | Justifica manter QKMs não-variacionais com tuning aninhado de $C/\gamma$ na v1. |
| **Thanasilp et al. (2022)** (`arXiv:2208.11060v2`) | 2022/2024 | *Nature Communications* | Demonstra concentração exponencial em FQKs devido a expressibilidade, medições globais, emaranhamento e ruído. | Fundamenta a Hipótese `H4a`, o registro de variância off-diagonal ($a<b$) e a inclusão de PQKs. |
| **Schuld (2021)** (`arXiv:2101.11020v2`) | 2021 | Preprint arXiv | Relaciona formalmente VQCs supervisionados de encoding fixo a métodos de kernel no espaço de Hilbert. | Motiva incluir *Data Re-uploading* (`Pérez-Salinas et al., 2020`) para que os VQCs não sejam apenas aproximações de FQK fixo. |
| **Huang et al. (2021)** (`arXiv:2011.01938v2`) | 2021 | *Nature Communications* | Introduz **Projected Quantum Kernels (PQK)** baseados em 1-RDMs e diferença geométrica. | Define a construção exata dos PQKs de 1-RDM adotada no protocolo. |
| **Cerezo et al. (2021)** | 2021 | *Nature Communications* | Relaciona *barren plateaus* em circuitos rasos à localidade da função de custo. | Motiva o observável local $O_{\text{local}} = \frac{1}{n_q}\sum_k Z_k$ e o diagnóstico empírico de norma/variância inicial dos gradientes. |
| **Lorena et al. (2019)** & **Komorniczak & Ksieniewicz (2023)** | 2019/2023 | *ACM CSUR* / *Neurocomputing* | Revisão das 22 medidas de complexidade de classificação e implementação em Python (`problexity`). | Base do **Set A** de meta-features (comparado empiricamente contra Set B e `PyMFE`). |

---

## 3. Licenças e Restrições

Todos os artigos do arXiv foram consultados exclusivamente para síntese científica e fundamentação metodológica. Nenhum código ou dado de terceiros foi copiado. Antes de reutilizar qualquer figura ou implementação externa em trabalhos derivados, verificar a licença individual de cada publicação.
