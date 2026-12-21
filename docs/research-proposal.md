# Proposta Científica — QML Model Selection Lab

**Título:** *Meta-Learning para Seleção e Ranqueamento de Modelos de Aprendizado de Máquina Quântico em Problemas de Classificação Binária*  
**Projeto / Pacote:** `QML Model Selection Lab` (`qml_model_selection`)  
**Versão da Especificação:** `v1.0.0` *(congelada após 3 rodadas de auditoria)*  
**Data:** 2026-12-20

---

## 1. Contexto e Motivação

O Aprendizado de Máquina Quântico (*Quantum Machine Learning*, QML) baseado em circuitos parametrizados divide-se hoje em dois grandes paradigmas supervisionados para a era NISQ (*Noisy Intermediate-Scale Quantum*):

1. **Circuitos Quânticos Variacionais (VQCs / QNNs):** combinam mapas de codificação de dados (*data encoding*) com blocos parametrizados treináveis (*ansätze*), inclusive em regimes de *Data Re-uploading*, otimizados iterativamente por algoritmos clássicos.
2. **Métodos de Kernel Quântico (*Quantum Kernel Methods*, QKMs):** projetam os dados em um espaço de Hilbert por meio de um circuito de *feature map* fixo e resolvem o problema de classificação classicamente via otimização convexa (SVM), nas variantes **Fidelity Quantum Kernel (FQK)** e **Projected Quantum Kernel (PQK)**.

Na prática, o desempenho de um modelo QML depende fortemente de escolhas acopladas — paradigma (FQK, PQK, VQC padrão ou VQC com *Data Re-uploading*), estratégia de codificação de dados, presença e topologia de emaranhamento, profundidade do circuito e pré-processamento. Avaliar exaustivamente todas as configurações candidatas para cada novo dataset é computacionalmente custoso em simulação clássica e proibitivo em hardware quântico real.

### Lições da Investigação Anterior (PIBIC PIC380-2024)

Este projeto nasce como uma **reconstrução independente, do zero e metodologicamente rigorosa** de uma investigação anterior de iniciação científica que tentou correlacionar medidas de complexidade de dados (`problexity`) com o desempenho de 36 arquiteturas de CQVs. Uma auditoria direta dos dados e scripts legados revelou cinco defeitos estruturais que invalidavam as conclusões originais e motivam o novo desenho experimental:

1. **Confundimento experimental por cobertura incompleta:** arquiteturas e embeddings não foram avaliados nos mesmos datasets (`phasex` nunca foi executado em datasets de 8 ou 16 atributos, fazendo `amplitude` vencer por W.O. em 100% desses casos e inflando artificialmente a acurácia do recomendador de embedding para ~90%).
2. **Desalinhamento paradigmático e semântico:** métricas de complexidade **supervisionadas** (`problexity`) foram pareadas com circuitos treinados de forma **não supervisionada** via `SPSAOptimizer(10)` medindo apenas 1 qubit mesmo em problemas multiclasse, com 22,15% dos valores de `TEST_ACCURACY` negativos.
3. **Alvo ruidoso e viés de desempate:** o uso de `idxmax()` sobre um único vencedor após ordenação alfabética desperdiçou ~97% dos dados de desempenho e atribuiu 27,5% das vitórias da arquitetura líder (`0_zero`) a empates exatos.
4. **Desalinhamento de partições:** as meta-features foram computadas em subamostragens aleatórias distintas das divisões usadas no treinamento dos circuitos.
5. **Ausência de Nested CV e vazamento por família:** hiperparâmetros dos meta-modelos foram escolhidos sobre o mesmo *Leave-One-Out* reportado como resultado final, misturando instâncias quase idênticas da mesma família sintética entre treino e teste.

---

## 2. Posicionamento Frente ao Estado da Arte

A estratégia de busca, IDs efetivamente retornados, datas de consulta e critérios de seleção bibliográfica estão documentados de forma reproduzível em [literature-review.md](literature-review.md). A literatura (até dezembro de 2026) situa este projeto na interseção de quatro eixos:

| Eixo | Referências-Chave | Achado Principal | Implicação para este Projeto |
|---|---|---|---|
| **Meta-Learning para QML** | Tung et al. (2026a; 2026b — `Qmes`, *Comput. Phys. Commun.*) | 24 medidas clássicas de complexidade recomendam *encodings* para Quantum Kernels com redução de 2,2× no *recommendation regret* ($p < 10^{-4}$). | O `Qmes` concentra-se em seleção de *encoding* para métodos de kernel. Nosso diferencial reside na **integração conjunta** de meta-features de dados ($\mathbf{m}_D$), descritores estruturais de circuitos ($\mathbf{c}_i$), comparação multi-paradigma (FQK, PQK, VQC padrão e Data Re-uploading), predição de desempenho com ranking, análise de custo computacional e validação fora da família (LOFO-CV). |
| **Complexidade de Dados vs. Vantagem Quântica** | Pere (2025); Rhrissorrakrai et al. (2026) | Pere (2025) reportou resultado **nulo** ($R^2 = -0{,}32$ agregado; $-0{,}94$ vs. melhor clássico) ao tentar prever *vantagem quântica* a partir de complexidade; Rhrissorrakrai et al. (2026) encontraram assinatura multivariada para utilidade condicional de PQK em dados clínicos (AUC = 0,88). | **Não formulamos** o problema como previsão de "vantagem quântica". O foco é **recomendar e ranquear configurações QML condicionadas ao problema**, mantendo modelos clássicos calibrados como referência experimental forte (onde resultados negativos também são cientificamente informativos). |
| **Teoria VQC vs. Quantum Kernels** | Schuld (2021); Huang et al. (2021); Thanasilp et al. (2022); Alvarez-Estevez (2024); Tanner et al. (2026) | VQCs de encoding fixo operam no mesmo RKHS que FQKs, mas *Data Re-uploading* acessa famílias de funções distintas e a kernelização nem sempre melhora a generalização. FQKs sofrem de *concentração exponencial* com mais qubits/emaranhamento, mitigada por **PQKs**. | Justifica incluir **FQK, PQK, VQC padrão e Data Re-uploading VQC** no mesmo espaço comparativo, além de registrar diagnósticos de concentração (variância off-diagonal, *effective rank* e KTA). |
| **Rigor em Benchmarking QML** | Bowles, Ahmed & Schuld (2024 — `qml-benchmarks`); Lorena et al. (2019); Komorniczak & Ksieniewicz (2023) | Modelos clássicos bem ajustados costumam empatar ou vencer em pequena escala; remover emaranhamento frequentemente iguala ou melhora circuitos pequenos. | Exige **baselines clássicos fortes**, **ablação explícita sem emaranhamento (`Product`)**, aninhamento estrito de pré-processamento, paridade de amostras de treino, múltiplas inicializações e transparência de recursos quânticos. |

---

## 3. Pergunta de Pesquisa, Regime Operacional e Objetivos

### Pergunta Operacional Principal

> **Dado um problema de classificação binária caracterizado por um conjunto de suporte rotulado $D_{\text{support}} = (X_{\text{support}}, y_{\text{support}})$, em quais condições meta-features do problema ($\mathbf{m}_D$) combinadas a descritores estruturais de configurações quânticas ($\mathbf{c}_i$) permitem prever o desempenho esperado $\mu_{D,i}$ e produzir rankings confiáveis entre configurações de Quantum Kernels (FQK e PQK) e Circuitos Quânticos Variacionais (padrão e Data Re-uploading) para famílias de problemas não observadas durante o treinamento?**

### Regime Operacional de Inferência

Como os extratores baseados em complexidade de classificação (`problexity` e parte da `PyMFE`) dependem de atributos e rótulos, o recomendador opera explicitamente sob o regime de **meta-learning supervisionado com conjunto de suporte rotulado** $D_{\text{support}} = (X_{\text{support}}, y_{\text{support}})$ disponível no momento da recomendação. Para manter paridade exata entre treino e inferência do meta-modelo, em qualquer novo problema as meta-features $\mathbf{m}_D$ são extraídas pela **média em 5 partições estratificadas de 80% de $D_{\text{support}}$** (espelhando o protocolo de 5 folds de treino externo) sobre o pipeline pré-PCA, sem execuções quânticas em tempo de inferência.

### Objetivos Específicos

1. **Construir um benchmark controlado e reproduzível** composto por **12 famílias geométricas sintéticas** formalizadas matematicamente (**84 datasets** em desenho de perturbações controladas + cenário multifatorial combinado) e **12 datasets tabulares externos** puramente numéricos sem estrutura conhecida de série temporal, sujeitos repetidos ou ensembles (**11 observacionais/coletados** e **1 externo simulado por Monte Carlo**), com rastreabilidade integral de sementes, versões, licenças e hashes SHA-256.
2. **Avaliar integralmente um catálogo estruturado por paradigmas de 12 configurações quânticas selecionadas** (3 FQK, 3 PQK, 3 VQC padrão, 3 VQC com *Data Re-uploading*, incluindo ablações sem emaranhamento) e **3 baselines clássicos calibrados** sobre 100% dos datasets e nos exatos mesmos splits estratificados (matriz de avaliação fatorial completa, zero células faltantes e paridade de 100% das amostras de treino externo em todos os modelos).
3. **Investigar empiricamente a representação de meta-features ($\mathbf{m}_D$)** comparando uma base de referência (`problexity`, Set A) contra extensões estatísticas/informacionais definidas matematicamente (Set B), grupos intrínsecos da `PyMFE` (Set C) e *landmarking* clássico separado como diagnóstico (Set D), com seleção/regularização estritamente dentro dos folds.
4. **Formular e avaliar meta-modelos baseados em previsão de desempenho e ranking** $f_\mu(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\mu}_{D,i}$ sob validação agrupada por família (*Nested Leave-One-Family-Out*, 12 folds) e validação externa exploratória *zero-shot* nos 12 datasets reais, separando a análise de estabilidade entre folds ($\sigma_{\text{fold}}$) da variabilidade de inicialização dos VQCs ($\sigma_{\text{seed}}$) e avaliando trade-offs desempenho × custo quântico em fronteira de Pareto.
5. **Diagnosticar mecanisticamente** as diferenças empíricas entre FQK, PQK e VQCs (concentração exponencial, *Kernel-Target Alignment*, variância de inicialização, norma inicial dos gradientes, papel do emaranhamento e gap em relação aos baselines clássicos).

---

## 4. Hipóteses Científicas Falsificáveis

Todas as hipóteses abaixo são **pré-especificadas antes da coleta de dados** e possuem critérios objetivos de suporte ou refutação:

- **H1 (Eficácia do Meta-Recomendador Fora da Família — Modelo Primário Pré-Especificado):** Na validação *Nested Leave-One-Family-Out* (LOFO-CV, 12 famílias sintéticas), o meta-regressor primário pré-especificado (**`HistGradientBoostingRegressor`** sobre $(\mathbf{m}_D, \mathbf{c}_i)$) alcança *Recommendation Regret* médio e mediano (em ROC-AUC) inferiores aos dos baselines **`Random`** e **`SingleBestSolver`** (2 comparações confirmatórias primárias), avaliado primariamente pela diferença média/mediana agregada por família ($n=12$) e inspeção família-a-família, complementado pelo teste pareado de Wilcoxon *one-sided* com correção de Holm-Bonferroni para essas 2 comparações (interpretado conservadoramente dado $n=12$ e sobreposição de folds). Os demais 3 meta-regressores (`Ridge`, `RandomForestRegressor`, `ExtraTreesRegressor`) compõem a **análise comparativa secundária** (com correção de Holm-Bonferroni sobre a família completa de $4 \times 2 = 8$ comparações quando reportados em conjunto), eliminando viés de seleção pós-hoc sobre os folds externos.
  - *Critério de refutação:* se `HistGradientBoostingRegressor` não reduzir consistentemente o *regret* frente ao `SingleBestSolver` nas 12 famílias (e nenhum modelo secundário sustentar redução após correção de multiplicidade), concluímos que a sinalização inter-famílias não supera a melhor configuração média global neste regime.
- **H2 (Valor dos Descritores Estruturais $\mathbf{c}_i$):** No **teste estritamente pareado** mantendo exatamente o mesmo algoritmo regressor conjunto, a representação com descritores estruturais completos $[\mathbf{m}_D, \mathbf{c}_{i,\text{full}}]$ (`Ablation-3`) reduz o *Recommendation Regret* ou eleva a correlação média de ranking (Kendall $\tau$) em comparação à identidade nominal $[\mathbf{m}_D, \text{one-hot}(\text{config\_id})]$ (`Ablation-1`) e aos atributos apenas categóricos $[\mathbf{m}_D, \mathbf{c}_{i,\text{cat}}]$ (`Ablation-2`). Adicionalmente, `Ablation-0` (*Multi-Output Regressor* sem compartilhamento entre configurações) e `MetaKNN` atuam como baselines de formulação (não como teste isolado de $\mathbf{c}_i$, pois alteram o compartilhamento de parâmetros).
  - *Critério de refutação:* se `Ablation-3` não superar `Ablation-1` nem `Ablation-2` no mesmo regressor conjunto, concluímos que os descritores estruturais numéricos do circuito não adicionam poder preditivo além da identidade nominal/categórica das configurações neste catálogo fixo.
- **H3 (Suficiência vs. Expansão das Meta-Features):** A expansão das 22 métricas da `problexity` (Set A) pelos 10 descritores estatísticos/informacionais enxutos (Set B) ou pelos grupos intrínsecos da `PyMFE` (Set C, com filtragem/regularização dentro do fold) melhora o *Recommendation Regret* ou reduz a dispersão entre famílias em LOFO-CV.
  - *Critério de refutação:* ausência de ganho consistente (ou piora por alta dimensionalidade frente a $n=12$ famílias) favorece a parcimônia do Set A neste regime.
- **H4 (Dinâmica Comparativa entre Paradigmas QML):**
  - **H4a (Sinais empíricos de concentração sob efeito acoplado de $d$ e $n_q$ em FQK vs. PQK):** Na comparação pareada por família `P1_base_d4` ($d=4$) vs. `P2_base_d8` ($d=8$) — que acopla explicitamente o aumento de dimensionalidade dos dados ao aumento do número de qubits ($n_q: 4 \to 8$ em `angle_ry`/`zz_iqp`; $3 \to 4$ em `amplitude`) —, observa-se tendência de queda da variância off-diagonal do FQK emaranhado (`zz_iqp`) (sinal empírico de concentração, **sem pretender demonstrar uma lei de escala exponencial a partir de dois pontos**), enquanto o PQK correspondente preserva ROC-AUC superior ou menor queda relativa de desempenho que o FQK.
  - **H4b (VQC Padrão vs. Data Re-uploading e Quantificação de Instabilidade de Sementes):** VQCs com *Data Re-uploading* superam VQCs padrão em famílias não-lineares/periódicas (`checkerboard_periodic`, `intertwined_spirals`, `sinusoidal_boundary`, `generalized_xor`, `multiplicative_parity`). Na análise de estabilidade, compara-se separadamente $\sigma_{\text{fold}}$ entre paradigmas e quantifica-se o impacto real da inicialização dos VQCs por duas métricas objetivas: (i) a **fração da variância total atribuída às sementes** ($\sigma_{\text{seed}}^2 / (\sigma_{\text{fold}}^2 + \sigma_{\text{seed}}^2)$) e (ii) a **taxa de troca do modelo líder induzida por semente** (fração de datasets onde variar `init_seed` altera o melhor VQC ou inverte o líder entre VQC e Kernel).
  - **H4c (Ablação de Emaranhamento):** Em famílias linearmente separáveis ou fracamente acopladas (`linear_gaussian`, `multimodal_blobs`), circuitos produto (0 portas de 2 qubits) empatam com circuitos emaranhados dentro de $\epsilon = 0{,}01$ de ROC-AUC, dominando a fronteira de Pareto (desempenho × `total_2q_gates`).
- **H5 (Transferência Sintético $\to$ Externo e Calibração Clássica):** Em avaliação externa **exploratória** *zero-shot* sobre os **12 datasets externos** — reportada integralmente tanto no conjunto completo (12 bases) quanto no recorte estritamente observacional (**11 bases observacionais**, separando `magic_gamma_telescope` simulado por Monte Carlo) —, o recomendador treinado apenas nos 84 sintéticos mantém *Recommendation Regret* inferior ao *Random* e competitivo com o *Single Best Solver* sintético. Em consonância com Bowles et al. (2024) e Pere (2025), **não se postula superioridade dos modelos QML sobre os baselines clássicos**; reporta-se integralmente o gap $\Delta_{\text{QML}-\text{Clássico}}$ como diagnóstico de calibração.

---

## 5. Escopo Explícito (v1 vs. Extensões v2)

| Dimensão | Incluído na v1 | Explicitamente Fora da v1 (Extensões v2) |
|---|---|---|
| **Tarefa** | Classificação binária tabular (ROC-AUC como métrica primária única) | Classificação multiclasse e regressão |
| **Simulação Quântica** | Simulação exata de vetor de estados (`lightning.qubit` / `default.qubit`, sem ruído de hardware/shots) | Ruído de portas (depolarizing/readout), *shot noise* e execução em QPU real |
| **Paradigmas QML** | Catálogo estruturado de 12 configs: 3 FQK, 3 PQK (1-RDM), 3 VQC padrão, 3 Data Re-uploading VQC | *Quantum Kernel Training* (QKT), QCNN, Quantum Reservoir Computing, QAS evolutivo |
| **Descritores de Circuito** | Atributos estruturais determinísticos separando custo de preparação/encoding vs. ansatz e decompondo parâmetros treináveis (ansatz / encoding / readout clássico) | *Expressibility* (KL-div) e *Entangling Capability* (Meyer-Wallach) via Monte Carlo (interface já prevista no código) |
| **Alvo do Meta-Learning** | **Opção B (principal):** predição de desempenho médio $f_\mu(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\mu}_{D,i}$ com $(\sigma_{\text{fold}}, \sigma_{\text{seed}})$ como diagnósticos empíricos | **Opção A (extensão opcional):** segundo regressor $f_\sigma(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\sigma}_{D,i}$ para ranking averso a risco $\hat{\mu} - \lambda\hat{\sigma}$; *learning-to-rank* neural; MAML |

---

## 6. Ameaças à Validade e Mitigações

1. **Validade Interna (Vazamento de Dados em Dois Níveis e Calibração):** Todo pré-processamento (imputação, `StandardScaler`, PCA condicional, escalonamento de ângulos/amplitudes e $\gamma_{\text{med}}$) é aninhado **tanto nos 5 folds externos quanto nos 3 folds internos** de tuning. A calibração dos níveis de ruído $\sigma_f$ do gerador sintético ocorre exclusivamente sobre **sementes de calibração separadas** (`calibration_seed != master_seed`) congeladas antes da Fase 1.
2. **Validade Estatística ($n=12$ Famílias e Sobreposição de Folds LOFO):** Embora existam $84 \times 12 = 1.008$ pares dataset-configuração nos sintéticos, as unidades experimentais independentes são as **12 famílias sintéticas** e os **12 datasets reais**. Além disso, os 12 folds de LOFO-CV compartilham 10/11 dos dados de treino entre si — dependência que afeta **tanto os testes pareados de Wilcoxon quanto os intervalos de confiança de *bootstrap* agrupado por família**. Portanto, tanto o *bootstrap* quanto o Wilcoxon são interpretados como evidência descritiva/complementar conservadora junto à desagregação família-a-família, e os 12 datasets reais permanecem como validação **exploratória**.
3. **Validade de Construto (Acoplamento Dimensão-Qubits e PCA nos Reais):** `P1 × P2` altera simultaneamente $d$ e $n_q$, o que é declarado explicitamente em `H4a`. Nos datasets reais com $d_{\text{orig}} \notin \{4, 8\}$, a projeção PCA ajustada no treino preserva comparabilidade, mas pode atenuar estrutura não-linear; a variância explicada retida é registrada e reportada em cada dataset.
4. **Validade Externa (Regime Simulado sem Ruído, Baixa Escala e Curadoria Externa):** Simulações exatas com $n_q \le 8$ qubits não implicam transferibilidade direta para hardware NISQ ruidoso ou alta escala. No benchmark externo, `magic_gamma_telescope` é proveniente de simulação física por Monte Carlo (separado explicitamente no recorte de 11 observacionais) e `spambase` constitui uma coleção curada de fontes específicas de e-mails (não uma amostra aleatória da população geral). Todas as conclusões restringem-se ao regime simulado sem ruído em pequena escala ($d \in \{4, 8\}$).

---

## 7. Referências Bibliográficas

1. **Alvarez-Estevez, D. (2024).** *Benchmarking quantum machine learning kernel training for classification tasks.* arXiv:2408.10274. https://arxiv.org/pdf/2408.10274v2
2. **Bowles, J., Ahmed, S., & Schuld, M. (2024).** *Better than classical? The subtle art of benchmarking quantum machine learning models.* arXiv:2403.07059. https://arxiv.org/pdf/2403.07059v2
3. **Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021).** *Cost function dependent barren plateaus in shallow parametrized quantum circuits.* Nature Communications, 12, 1791.
4. **Cortes, C., Mohri, M., & Rostamizadeh, A. (2012).** *Algorithms for learning kernels based on centered alignment.* Journal of Machine Learning Research, 13, 795–828.
5. **Huang, H.-Y., Broughton, M., Mohseni, M., Babbush, R., Boixo, S., Neven, H., & McClean, J. R. (2021).** *Power of data in quantum machine learning.* Nature Communications, 12, 2631. arXiv:2011.01938. https://arxiv.org/pdf/2011.01938v2
6. **Komorniczak, J., & Ksieniewicz, P. (2023).** *problexity — An open-source Python library for supervised learning problem complexity assessment.* Neurocomputing, 521, 126–136.
7. **Lorena, A. C., Garcia, L. P. F., Lehmann, J., Souto, M. C. P., & Ho, T. K. (2019).** *How complex is your classification problem? A survey on measuring classification complexity.* ACM Computing Surveys, 52(5), 1–34.
8. **Pere, C. (2025).** *Does Data Complexity Predict Quantum Advantage? A framework, a pre-specified test, and an attribution of the measured edge.* arXiv:2509.16410. https://arxiv.org/pdf/2509.16410v2
9. **Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020).** *Data re-uploading for a universal quantum classifier.* Quantum, 4, 226.
10. **Rhrissorrakrai, K., Utro, F., Milinovich, A., Vasavada, S., Rhoads, D., Parida, L., & Werneburg, G. T. (2026).** *Data complexity signature predicts quantum projected learning benefit for antibiotic resistance.* arXiv:2601.15483. https://arxiv.org/pdf/2601.15483v1
11. **Roy, O., & Vetterli, M. (2007).** *The effective rank: A measure of effective dimensionality.* 15th European Signal Processing Conference (EUSIPCO), 606–610.
12. **Ryu, J.-Y., Hur, T., & Park, D. K. (2026).** *Margin-Based Generalization for Quantum Machine Learning with Classical Data Encoding.* arXiv:2610.24426. https://arxiv.org/pdf/2610.24426v1
13. **Schuld, M. (2021).** *Supervised quantum machine learning models are kernel methods.* arXiv:2101.11020. https://arxiv.org/pdf/2101.11020v2
14. **Sim, S., Johnson, P. D., & Aspuru-Guzik, A. (2019).** *Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms.* Advanced Quantum Technologies, 2(12), 1900070.
15. **Tanner, J., Kam, C.-F., & Wang, J. (2026).** *Non-variational supervised quantum kernel methods: a review.* arXiv:2604.07896. https://arxiv.org/pdf/2604.07896v1
16. **Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2022).** *Exponential concentration in quantum kernel methods.* Nature Communications (2024) / arXiv:2208.11060. https://arxiv.org/pdf/2208.11060v2
17. **Tung, D. D., Nguyen, Q. C., Hai, V. T., Ho, L. B., & Tran, L. N. (2026a).** *Towards Automated Selection of Quantum Encoding Circuits via Meta-Learning.* arXiv:2604.19076. https://arxiv.org/pdf/2604.19076v1
18. **Tung, D. D., Nguyen, Q. C., Hai, V. T., Ho, L.-B., & Tran, L. N. (2026b).** *Qmes: Quantum Meta-Learning for Encoding Selection in Quantum Kernel Methods.* Computer Physics Communications, Vol. 332, 110521. DOI: `10.1016/j.cpc.2026.110521`. Preprint: https://arxiv.org/pdf/2609.04652v1
