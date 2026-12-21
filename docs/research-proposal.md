# Proposta Científica — QML Model Selection Lab

**Título:** *Meta-Learning para Seleção e Ranqueamento de Modelos de Aprendizado de Máquina Quântico em Problemas de Classificação Binária*  
**Projeto / Pacote:** `QML Model Selection Lab` (`qml_model_selection`)  
**Versão da Especificação:** `1.0-draft`  
**Data:** 2026-12-20

---

## 1. Contexto e Motivação

O Aprendizado de Máquina Quântico (*Quantum Machine Learning*, QML) baseado em circuitos parametrizados divide-se hoje em dois grandes paradigmas supervisionados para a era NISQ (*Noisy Intermediate-Scale Quantum*):

1. **Circuitos Quânticos Variacionais (VQCs / QNNs):** combinam mapas de codificação de dados (*data encoding*) com blocos parametrizados treináveis (*ansätze*), inclusive em regimes de *Data Re-uploading*, otimizados iterativamente por algoritmos clássicos.
2. **Métodos de Kernel Quântico (*Quantum Kernel Methods*, QKMs):** projetam os dados em um espaço de Hilbert por meio de um circuito de *feature map* fixo e resolvem o problema de classificação classicamente via otimização convexa (SVM), nas variantes **Fidelity Quantum Kernel (FQK)** e **Projected Quantum Kernel (PQK)**.

Na prática, o desempenho de um modelo QML depende fortemente de escolhas acopladas — paradigma (FQK, PQK, VQC padrão ou VQC com *Data Re-uploading*), estratégia de codificação de dados, presença e topologia de emaranhamento, profundidade do circuito e pré-processamento. Avaliar exaustivamente todas as configurações candidatas para cada novo dataset é computacionalmente custoso em simulação clássica e proibitivo em hardware quântico real.

### Lições da Investigação Anterior (PIBIC PIC380-2024)

Este projeto nasce como uma **reconstrução independente, do zero e metodologicamente rigorosa** de uma investigação anterior de iniciação científica que tentou correlacionar medidas de complexidade de dados (`problexity`) com o desempenho de 36 arquiteturas de CQVs. Uma auditoria técnica completa dos dados e scripts legados revelou cinco defeitos estruturais que invalidavam as conclusões originais e que motivam diretamente o novo desenho experimental:

1. **Confundimento experimental não fatorial:** arquiteturas e embeddings não foram avaliados nos mesmos datasets (`phasex` nunca foi executado em datasets de 8 ou 16 atributos, fazendo `amplitude` vencer por W.O. em 100% desses casos e inflando artificialmente a acurácia do recomendador de embedding para ~90%).
2. **Desalinhamento paradigmático e semântico:** métricas de complexidade **supervisionadas** (`problexity`) foram pareadas com circuitos treinados de forma **não supervisionada** via `SPSAOptimizer(10)` medindo apenas 1 qubit mesmo em problemas multiclasse, com 22,15% dos valores de `TEST_ACCURACY` negativos.
3. **Alvo ruidoso e viés de desempate:** o uso de `idxmax()` sobre um único vencedor após ordenação alfabética desperdiçou ~97% dos dados de desempenho e atribuiu 27,5% das vitórias da arquitetura líder (`0_zero`) a empates exatos.
4. **Desalinhamento de partições:** as meta-features foram computadas em subamostragens aleatórias distintas das divisões usadas no treinamento dos circuitos.
5. **Ausência de Nested CV e vazamento por família:** hiperparâmetros dos meta-modelos foram escolhidos sobre o mesmo *Leave-One-Out* reportado como resultado final, misturando instâncias quase idênticas da mesma família sintética entre treino e teste.

---

## 2. Posicionamento Frente ao Estado da Arte

A revisão estruturada da literatura (até o final de 2026) situa este projeto na interseção de quatro linhas de pesquisa:

| Eixo | Referências-Chave | Achado Principal | Implicação para este Projeto |
|---|---|---|---|
| **Meta-Learning para QML** | Tung et al. (2026a, 2026b — `Qmes`) | 24 medidas clássicas de complexidade recomendam *encodings* para Quantum Kernels com redução de 2,2× no *recommendation regret* ($p < 10^{-4}$). | **Diferenciação central:** `Qmes` foca apenas em *encoding* para kernels fixos. Investigamos **seleção conjunta de paradigma + encoding + arquitetura** (FQK, PQK, VQC padrão e Data Re-uploading) usando $(\mathbf{m}_D, \mathbf{c}_i)$. |
| **Complexidade de Dados vs. Vantagem Quântica** | Pere (2025); Rhrissorrakrai et al. (2026) | Pere (2025) mostrou resultado **nulo** ($R^2 = -0{,}32$ agregado; $-0{,}94$ vs. melhor clássico) ao tentar prever *vantagem quântica* a partir de complexidade; Rhrissorrakrai et al. (2026) acharam assinatura multivariada para benefício condicional de PQK em dados clínicos (AUC = 0,88). | **Não formulamos** o problema como previsão de "vantagem quântica". O foco é **ranquear configurações QML entre si**, mantendo modelos clássicos calibrados como referência honesta. |
| **Teoria VQC vs. Quantum Kernels** | Schuld (2021); Huang et al. (2021); Thanasilp et al. (2022); Alvarez-Estevez (2024); Tanner et al. (2026) | VQCs de encoding fixo operam no mesmo RKHS que FQKs, mas *Data Re-uploading* altera o mapa efetivo. FQKs sofrem de *concentração exponencial* com mais qubits/emaranhamento, mitigada por **PQKs**. Escolher bem o *feature map* fixo muitas vezes supera *kernel training* caro. | Justifica incluir **FQK, PQK, VQC padrão e Data Re-uploading VQC** no mesmo espaço comparativo, além de medir diagnósticos de concentração (variância off-diagonal, *effective rank* e KTA). |
| **Rigor em Benchmarking QML** | Bowles, Ahmed & Schuld (2024 — `qml-benchmarks`); Sim et al. (2019); Lorena et al. (2019); Komorniczak & Ksieniewicz (2023) | Modelos clássicos bem ajustados costumam empatar ou vencer em pequena escala; remover emaranhamento frequentemente iguala ou melhora circuitos pequenos. | Exige **baselines clássicos fortes**, **ablação explícita sem emaranhamento (`Product`)**, separação estrita de folds, múltiplas inicializações e transparência de recursos quânticos. |

---

## 3. Pergunta de Pesquisa e Objetivos

### Pergunta Operacional Principal

> **Em quais condições características intrínsecas de problemas de classificação binária ($\mathbf{m}_D$), combinadas a descritores estruturais de modelos quânticos ($\mathbf{c}_i$), permitem prever o desempenho esperado e produzir rankings confiáveis entre configurações de Quantum Kernels (FQK e PQK) e Circuitos Quânticos Variacionais (padrão e Data Re-uploading) para famílias de problemas não observadas durante o treinamento?**

### Objetivos Específicos

1. **Construir um benchmark fatorial controlado e reproduzível** composto por 12 famílias geométricas sintéticas (84 instâncias com fatores ortogonais explicitamente separados) e 16 datasets tabulares reais externos, com rastreabilidade integral de sementes, versões e partições.
2. **Avaliar integralmente um catálogo balanceado de 12 configurações quânticas** (3 FQK, 3 PQK, 3 VQC padrão, 3 VQC com *Data Re-uploading*, incluindo ablações sem emaranhamento) e **3 baselines clássicos calibrados** sobre 100% dos datasets e nos mesmos splits estratificados (zero células faltantes).
3. **Investigar empiricamente a representação de meta-features ($\mathbf{m}_D$)** comparando uma base de referência (`problexity`) contra extensões estatísticas/informacionais e grupos intrínsecos da `PyMFE`, com seleção/regularização estritamente dentro dos folds.
4. **Formular e avaliar meta-modelos baseados em previsão de desempenho e ranking** $f(\mathbf{m}_D, \mathbf{c}_i) \to \widehat{\mu}_{D,i}$ (com análise complementar de estabilidade $\sigma_{D,i}$ e custo quântico em fronteira de Pareto) sob validação agrupada por família (*Nested Leave-One-Family-Out*) e teste externo *zero-shot* em dados reais.
5. **Diagnosticar mecanisticamente** as diferenças empíricas entre FQK, PQK e VQCs (concentração exponencial, *Kernel-Target Alignment*, variância de inicialização, efeito do emaranhamento e gap em relação aos baselines clássicos).

---

## 4. Hipóteses Científicas Falsificáveis

Todas as hipóteses abaixo são **pré-especificadas antes da coleta de dados** e possuem critérios objetivos de suporte ou refutação:

- **H1 (Eficácia do Meta-Recomendador Fora da Família):** Na validação *Leave-One-Family-Out* (LOFO-CV, 12 famílias sintéticas), pelo menos um meta-regressor treinado sobre $(\mathbf{m}_D, \mathbf{c}_i)$ alcança *Recommendation Regret* médio (em ROC-AUC) estritamente inferior ao *Random* e ao *Single Best Solver (Global)*, com significância estatística ($p < 0{,}05$, teste pareado de Wilcoxon *one-sided* com correção de Holm-Bonferroni).
  - *Critério de refutação:* se nenhum meta-regressor superar estatisticamente o *Single Best Solver*, concluímos que a sinalização inter-famílias não generaliza para além da melhor configuração média global neste regime.
- **H2 (Valor dos Descritores Estruturais $\mathbf{c}_i$ e Interações):** A formulação conjunta $f(\mathbf{m}_D, \mathbf{c}_i)$ obtém menor *Recommendation Regret* e maior correlação média de ranking (Kendall $\tau$) do que o *Meta-kNN* baseado apenas em similaridade de $\mathbf{m}_D$, e sofre degradação mensurável quando $\mathbf{c}_i$ é substituído apenas por indicadores categóricos sem atributos estruturais ou quando as interações $\mathbf{m}_D \times \mathbf{c}_i$ são removidas (modelo aditivo puro).
- **H3 (Suficiência vs. Expansão das Meta-Features):** A expansão das 22 métricas da `problexity` (Conjunto A) por descritores estatísticos/informacionais enxutos (Conjunto B) ou grupos intrínsecos da `PyMFE` (Conjunto C, com seleção interna) melhora o *Recommendation Regret* ou a estabilidade do ranking em LOFO-CV.
  - *Critério de refutação:* ausência de ganho estatisticamente consistente (ou piora por sobreajuste em alta dimensão) confirma a suficiência/parcimônia do Conjunto A neste tamanho amostral.
- **H4 (Dinâmica Comparativa entre Paradigmas QML):**
  - **H4a (Concentração em FQK vs. PQK):** Ao dobrar a dimensionalidade de $d=4$ para $d=8$ (mantendo os demais fatores fixos), a variância off-diagonal dos FQKs emaranhados (`ZZ/IQP`) decresce sistematicamente, e os PQKs mantêm ROC-AUC superior ou mais estável que os FQKs correspondentes.
  - **H4b (VQC Padrão vs. Data Re-uploading e Estabilidade):** VQCs com *Data Re-uploading* superam VQCs padrão em famílias não-lineares/periódicas (`checkerboard_periodic`, `intertwined_spirals`, `sinusoidal_boundary`, `generalized_xor`, `multiplicative_parity`), porém exibem variância entre execuções ($\sigma_{D,i}$) superior à dos Quantum Kernels convexos.
  - **H4c (Ablação de Emaranhamento):** Em famílias linearmente separáveis ou fracamente acopladas (`linear_gaussian`, `multimodal_blobs`), circuitos produto sem portas de 2 qubits empatam estatisticamente com circuitos emaranhados, dominando a fronteira de Pareto (desempenho × portas CNOT).
- **H5 (Transferência Sintético $\to$ Real e Calibração Clássica):** Em avaliação *zero-shot* sobre os 16 datasets reais externos (meta-modelo treinado apenas nos 84 sintéticos), o recomendador mantém *Recommendation Regret* inferior ao *Random* e não-inferior ao *Single Best Solver* sintético. Em consonância com Bowles et al. (2024) e Pere (2025), **não se hipóteseia vantagem dos modelos QML sobre os baselines clássicos**; reporta-se integralmente a distribuição de $\Delta_{\text{QML}-\text{Clássico}}$ para transparência científica.

---

## 5. Escopo Explícito (v1 vs. Fora de Escopo / v2)

| Dimensão | Incluído na v1 | Explicitamente Fora da v1 (Extensões v2) |
|---|---|---|
| **Tarefa** | Classificação binária tabular (ROC-AUC primária) | Classificação multiclasse e regressão |
| **Simulação Quântica** | Simulação exata de vetor de estados (`lightning.qubit` / `default.qubit`, sem ruído de hardware/shots) | Ruído de portas (depolarizing/readout), amostragem finita (*shot noise*) e execução em QPU real |
| **Paradigmas QML** | FQK, PQK (1-RDM), VQC padrão, Data Re-uploading VQC | *Quantum Kernel Training* (QKT), QCNN, Quantum Reservoir Computing, QAS evolutivo |
| **Descritores de Circuito** | Atributos estruturais determinísticos ($n_q$, profundidade, portas 1Q/2Q, nº parâmetros, paradigma, encoding, re-uploading, emaranhamento) | *Expressibility* (KL-div) e *Entangling Capability* (Meyer-Wallach) via Monte Carlo (interface já prevista no código) |
| **Meta-Learning** | Meta-regressão ($f(\mathbf{m}_D, \mathbf{c}_i)$), Meta-kNN, baselines globais, ranking derivado e Pareto | *Learning-to-rank* neural profundo, MAML/meta-inicialização de parâmetros $\theta$ |

---

## 6. Ameaças à Validade e Mitigações

1. **Validade Interna (Vazamento de Dados):** Todo pré-processamento (`StandardScaler`, projeção PCA nos reais, escalonamento de ângulos, tuning de $C/\gamma$, extração de meta-features e seleção de features do meta-modelo) é encapsulado **estritamente dentro dos folds de treino**. Testes automatizados auditam ausência de vazamento.
2. **Validade Estatística ($n$ de Famílias e Datasets Reais):** Embora existam $84 \times 12 = 1.008$ pares dataset-configuração nos sintéticos, as **unidades experimentais independentes** são as 12 famílias sintéticas e os 16 datasets reais. Toda inferência estatística agrupa por família/dataset, reporta intervalos de confiança por *bootstrap* e trata os 16 datasets reais como validação externa **exploratória**, evitando sobre-interpretação de $p$-valores em $n$ pequeno.
3. **Validade de Construto (Representação Dimensional):** Datasets reais com $d_{\text{orig}} \notin \{4, 8\}$ passam por PCA ajustado no fold de treino para $d \in \{4, 8\}$; isso preserva a comparabilidade fatorial mas pode descartar estrutura não-linear em componentes de menor variância. Por isso, a variância explicada retida é registrada explicitamente em cada dataset real e reportada na análise de erros.
4. **Validade Externa (Regime sem Ruído e Baixa Escala):** Simulações sem ruído com $n_q \le 8$ qubits não implicam transferibilidade direta para hardware NISQ ruidoso ou para regimes de dezenas de qubits. As conclusões serão estritamente delimitadas ao regime simulado sem ruído em pequena escala ($d \in \{4, 8\}$).

---

## 7. Referências Bibliográficas

1. **Alvarez-Estevez, D. (2024).** *Benchmarking quantum machine learning kernel training for classification tasks.* arXiv:2408.10274. https://arxiv.org/pdf/2408.10274v2
2. **Bowles, J., Ahmed, S., & Schuld, M. (2024).** *Better than classical? The subtle art of benchmarking quantum machine learning models.* arXiv:2403.07059. https://arxiv.org/pdf/2403.07059v2
3. **Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021).** *Cost function dependent barren plateaus in shallow parametrized quantum circuits.* Nature Communications, 12, 1791.
4. **Huang, H.-Y., Broughton, M., Mohseni, M., Babbush, R., Boixo, S., Neven, H., & McClean, J. R. (2021).** *Power of data in quantum machine learning.* Nature Communications, 12, 2631. arXiv:2011.01938. https://arxiv.org/pdf/2011.01938v2
5. **Komorniczak, J., & Ksieniewicz, P. (2023).** *problexity — An open-source Python library for supervised learning problem complexity assessment.* Neurocomputing, 521, 126–136.
6. **Lorena, A. C., Garcia, L. P. F., Lehmann, J., Souto, M. C. P., & Ho, T. K. (2019).** *How complex is your classification problem? A survey on measuring classification complexity.* ACM Computing Surveys, 52(5), 1–34.
7. **Pere, C. (2025).** *Does Data Complexity Predict Quantum Advantage? A framework, a pre-specified test, and an attribution of the measured edge.* arXiv:2509.16410. https://arxiv.org/pdf/2509.16410v2
8. **Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020).** *Data re-uploading for a universal quantum classifier.* Quantum, 4, 226.
9. **Rhrissorrakrai, K., Utro, F., Milinovich, A., Vasavada, S., Rhoads, D., Parida, L., & Werneburg, G. T. (2026).** *Data complexity signature predicts quantum projected learning benefit for antibiotic resistance.* arXiv:2601.15483. https://arxiv.org/pdf/2601.15483v1
10. **Ryu, J.-Y., Hur, T., & Park, D. K. (2026).** *Margin-Based Generalization for Quantum Machine Learning with Classical Data Encoding.* arXiv:2610.24426. https://arxiv.org/pdf/2610.24426v1
11. **Schuld, M. (2021).** *Supervised quantum machine learning models are kernel methods.* arXiv:2101.11020. https://arxiv.org/pdf/2101.11020v2
12. **Sim, S., Johnson, P. D., & Aspuru-Guzik, A. (2019).** *Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms.* Advanced Quantum Technologies, 2(12), 1900070.
13. **Tanner, J., Kam, C.-F., & Wang, J. (2026).** *Non-variational supervised quantum kernel methods: a review.* arXiv:2604.07896. https://arxiv.org/pdf/2604.07896v1
14. **Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2022).** *Exponential concentration in quantum kernel methods.* Nature Communications (2024) / arXiv:2208.11060. https://arxiv.org/pdf/2208.11060v2
15. **Tung, D. D., Nguyen, Q. C., Hai, V. T., Ho, L. B., & Tran, L. N. (2026a).** *Towards Automated Selection of Quantum Encoding Circuits via Meta-Learning.* arXiv:2604.19076. https://arxiv.org/pdf/2604.19076v1
16. **Tung, D. D., Nguyen, Q. C., Hai, V. T., Ho, L. B., & Tran, L. N. (2026b).** *Qmes: Quantum Meta-Learning for Encoding Selection in Quantum Kernel Methods.* arXiv:2609.04652. https://arxiv.org/pdf/2609.04652v1
