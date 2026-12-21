# Protocolo Experimental — QML Model Selection Lab

**Versão:** `1.0-draft`  
**Escopo:** Definição matemática, estatística e operacional completa do benchmark de dados, catálogo de modelos, extração de meta-features e protocolo de avaliação do meta-learner.

---

## 1. Invariantes Experimentais Invioláveis

Qualquer execução experimental só é considerada válida se respeitar integralmente as 7 invariantes abaixo (verificadas por testes automatizados):

1. **Design Fatorial Completo (Zero W.O.):** Todas as **12 configurações quânticas** e **3 baselines clássicos** devem ser avaliados sobre **100% dos datasets** e **exatamente sobre os mesmos 5 folds estratificados**.
2. **Isolamento Absoluto de Folds (Zero Data Leakage):** Todo pré-processamento (`StandardScaler`, projeção PCA nos reais, escalonamento de ângulos, cálculo de pesos de classe, tuning de $C/\gamma$, *early stopping* de VQCs e extração de meta-features) é ajustado **exclusivamente no conjunto de treino de cada fold**.
3. **Alinhamento Estrito de Meta-Features e Desempenho:** As meta-features $\mathbf{m}_D$ usadas para representar um dataset $D$ são calculadas sobre os **mesmos folds de treino** nos quais os modelos foram avaliados (registrando a média e o desvio padrão entre os 5 folds de treino, $\bar{\mathbf{m}}_D$ e $\mathbf{s}_{\mathbf{m},D}$, **sem jamais incluir dados de teste**).
4. **Métrica Primária Única e Pré-Especificada:** A métrica primária de avaliação e otimização de ranking é **ROC-AUC** (calculada a partir de scores contínuos de decisão). *Balanced Accuracy* e *F1-macro* (com limiar padrão calibrado no treino) são registradas como diagnósticos secundários, mas não alteram o alvo principal.
5. **Unidade Experimental Independente no Meta-Learning:** Na validação do meta-learner, todas as linhas `(dataset, config)` pertencentes à mesma **família sintética** (ou ao mesmo **dataset real**) ficam obrigatoriamente juntas no mesmo lado do split. É proibido embaralhar linhas `(dataset, config)`.
6. **Determinismo Completo:** Toda geração de dados, divisão de folds, inicialização de parâmetros de VQCs, subamostragem e meta-treinamento deriva de `numpy.random.SeedSequence` a partir de uma semente raiz registrada em manifesto (`master_seed = 20261220`).
7. **Registro de Variabilidade e Recursos:** Para cada par $(D, C_i)$, preservam-se tanto a média quanto a dispersão $(\mu_{D,i}, \sigma_{D,i})$, além dos recursos estruturais/computacionais exatos do circuito e do tempo de parede.

---

## 2. Benchmark de Datasets

### 2.1. Benchmark Sintético Controlado (84 Datasets = 12 Famílias × 7 Perfis)

Cada dataset sintético possui **$N = 240$ amostras** e classificação binária $y \in \{0, 1\}$. Para evitar que modelos explorem apenas eixos coordenados privilegiados, famílias cuja estrutura geométrica nativa tem dimensão intrínseca $k < d$ recebem uma **rotação ortogonal aleatória determinística** $Q \in O(d)$ (obtida via decomposição QR de matriz Gaussiana) sobre o subespaço de atributos informativos.

#### As 12 Famílias Geométricas Independentes

| ID | Família | Dimensão Intrínseca Base ($k$) | Estrutura Matemática da Fronteira | Propriedade Principal Testada |
|---|---|---|---|---|
| `F01` | `linear_gaussian` | $d$ | Duas Gaussianas separadas por vetor normal unitário $\mathbf{w}$ com margem controlada | Separabilidade linear pura |
| `F02` | `multimodal_blobs` | $d$ | 3 sub-clusters Gaussianos por classe posicionados em vértices alternados | Multimodalidade local |
| `F03` | `moons_embedded` | $2 \to d$ | Duas meias-luas 2D (`make_moons`) + projeção em subespaço rotacionado de $\mathbb{R}^d$ (coordenadas extras correlacionadas/informativas via cópia não-linear suave ou dimensão livre controlada) | Curvatura não-linear suave |
| `F04` | `concentric_shells` | $d$ | Duas cascas hiperesféricas concêntricas em $\mathbb{R}^{d_{\text{inf}}}$: $\|x\|_2 \approx r_0$ vs. $\|x\|_2 \approx r_1$ | Fronteira radial nativa em $d$ dimensões (teste crítico de preservação de norma!) |
| `F05` | `intertwined_spirals` | $2 \to d$ | Duas espirais de Arquimedes entrelaçadas ($1{,}5$ voltas) rotacionadas em $\mathbb{R}^d$ | Alta curvatura e vizinhança complexa |
| `F06` | `generalized_xor` | $2 \to d$ | 4 clusters nos vértices de um quadrado 2D com rótulo $y = \mathbb{I}[u_1 u_2 < 0]$, imerso e rotacionado em $\mathbb{R}^d$ | Interação bilinear / paridade de 2ª ordem |
| `F07` | `checkerboard_periodic` | $2 \to d$ | Grade periódica $3 \times 3$ em $[0, 3]^2$ com rótulo $(\lfloor u_1 \rfloor + \lfloor u_2 \rfloor) \bmod 2$, rotacionada em $\mathbb{R}^d$ | Estrutura periódica multi-frequência (espectro de Fourier) |
| `F08` | `multiplicative_parity` | $4 \to d$ | $u \sim \mathcal{N}(0, I_4)$, margem mínima $|u_j| \ge \delta$, rótulo $y = \mathbb{I}[\prod_{j=1}^4 u_j > 0]$ (imerso/rotacionado em $\mathbb{R}^d$) | Interação de 4ª ordem (zero poder discriminativo marginal em $F_1$!) |
| `F09` | `sinusoidal_boundary` | $2 \to d$ | $u_1 \sim \mathcal{U}[-\pi, \pi]$, $u_2 \sim \mathcal{U}[-2, 2]$, rótulo $y = \mathbb{I}[u_2 > \sin(2 u_1)]$ com margem $\delta$, rotacionado em $\mathbb{R}^d$ | Fronteira oscilatória contínua |
| `F10` | `low_rank_manifold` | $2 \to d$ | Variedade não-linear 2D (curva quadrática/cúbica) mapeada em $\mathbb{R}^d$ por matriz de mistura de posto 2 + leve ruído transversal | Alta colinearidade / posto efetivo baixo |
| `F11` | `anisotropic_gaussians` | $d$ | Duas Gaussianas com covariâncias altamente anisotrópicas ($\kappa(\Sigma) \approx 50$) e direções principais ortogonais | Fronteira quadrática elipsoidal |
| `F12` | `sparse_corners` | $3 \to d$ | Regra não-linear concentrada em 3 coordenadas ($u_1^2 + u_2^2 - u_3^2 > \tau$), demais $d-3$ coordenadas sem sinal | Esparsidade estrutural nativa |

> **Nota sobre imersão em $d \in \{4, 8\}$:** Para famílias de dimensão intrínseca $k < d$ nos perfis sem atributos irrelevantes (`irrelevant_frac = 0`), as $d - k$ coordenadas adicionais são geradas como **combinações lineares/suaves correlacionadas + pequeno ruído** das $k$ coordenadas intrínsecas antes da rotação ortogonal $Q$, de modo que todos os $d$ atributos contenham informação distribuída (diferenciando claramente esse regime do perfil `irrelevant_d8`, onde 4 coordenadas são ruído independente puro).

#### Os 7 Perfis Ortogonais Aplicados a Cada Família ($12 \times 7 = 84$ Datasets)

| Perfil | $d$ | `feature_noise` | `label_noise` | `imbalance` (Maj/Min) | `irrelevant_frac` | `redundancy_frac` | `separability` | Fator Isolado |
|---|---|---|---|---|---|---|---|---|
| `P1_base_d4` | 4 | Baixo | 0% | 50 / 50 | 0% | 0% | Média | Referência base em $d=4$ |
| `P2_base_d8` | 8 | Baixo | 0% | 50 / 50 | 0% | 0% | Média | Efeito puro de dimensionalidade ($d: 4 \to 8$) |
| `P3_feat_noise_d4` | 4 | Alto | 0% | 50 / 50 | 0% | 0% | Média | Sobreposição por ruído nos atributos |
| `P4_label_noise_d4` | 4 | Baixo | 10% | 50 / 50 | 0% | 0% | Média | Erro de Bayes / ruído nos rótulos |
| `P5_imbalanced_d4` | 4 | Baixo | 0% | 80 / 20 | 0% | 0% | Média | Desbalanceamento de classes (ativa `c1`, `c2`) |
| `P6_irrelevant_d8` | 8 | Baixo | 0% | 50 / 50 | 50% (4/8) | 0% | Média | Robustez a atributos irrelevantes |
| `P7_hard_d8` | 8 | Médio | 5% | 75 / 25 | 25% (2/8) | 25% (2/8) | Baixa | Regime difícil multifatorial combinado |

- **Calibração dos níveis de `feature_noise` e `separability`:** os desvios-padrão concretos por família serão calibrados no **Experimento Piloto (Fase 0)** de forma que o teto do classificador de Bayes / melhor modelo clássico em `P1_base_d4` fique na faixa não-trivial ($\text{ROC-AUC} \in [0{,}85, 0{,}99]$) e caia de forma mensurável em `P3_feat_noise_d4` e `P7_hard_d8`, evitando tanto datasets trivialmente 1,00 quanto puro acaso 0,50.

### 2.2. Benchmark Real Externo (16 Datasets Tabulares Binários)

Destinado à **avaliação externa exploratória** (transferência *zero-shot* sintético $\to$ real e validação interna LODO-CV nos reais).

- **Critérios estritos de inclusão:**
  1. Tarefa de classificação binária real (ou par binário bem definido de benchmark clássico);
  2. $N \ge 150$ amostras após remoção de linhas com alvo ausente;
  3. Atributos puramente numéricos (ou já codificados numericamente sem alta cardinalidade categórica) e $d_{\text{orig}} \ge 4$ (evitando qualquer *zero-padding* artificial de features);
  4. Fonte aberta com licença permissiva e versão/ID travados em `configs/datasets/real_manifest.yaml` (com hash SHA-256 dos arquivos brutos no momento da ingestão).
- **Regras determinísticas de preparo (aplicadas sem leakage):**
  - **Amostragem:** se $N > 300$, aplica-se subamostragem estratificada determinística para $N = 300$ (preservando a razão original de classes).
  - **Imputação:** se houver valores ausentes em atributos numéricos, imputação pela mediana **ajustada somente no fold de treino**.
  - **Dimensionalidade compatível ($d_{\text{target}} \in \{4, 8\}$):**
    - Se $d_{\text{orig}} \in \{4, 8\}$: usa os atributos originais diretamente (`dim_reduction = "none"`).
    - Se $4 < d_{\text{orig}} < 8$: projeta para $d_{\text{target}} = 4$ via **PCA ajustado exclusivamente no fold de treino** (após `StandardScaler` no treino).
    - Se $d_{\text{orig}} > 8$: projeta para $d_{\text{target}} = 8$ via **PCA ajustado exclusivamente no fold de treino**.
    - Registra-se no manifesto a variância explicada acumulada média nos folds para auditar eventual perda de informação.
- **Lista candidata de 16 datasets reais (OpenML / scikit-learn):**
  1. `banknote_authentication` ($d=4$, nativo)
  2. `blood_transfusion` ($d=4$, nativo)
  3. `iris_versicolor_vs_virginica` ($d=4$, nativo)
  4. `phoneme` ($d=5 \to 4$)
  5. `monks_problems_2` ($d=6 \to 4$)
  6. `pima_indians_diabetes` ($d=8$, nativo)
  7. `magic_gamma_telescope` ($d=10 \to 8$)
  8. `heart_statlog` ($d=13 \to 8$)
  9. `wine_class1_vs_2` ($d=13 \to 8$)
  10. `australian_credit` ($d=14 \to 8$)
  11. `eeg_eye_state` ($d=14 \to 8$)
  12. `climate_model_simulation_crashes` ($d=18 \to 8$)
  13. `kc2_software_defect` ($d=21 \to 8$)
  14. `parkinsons` ($d=22 \to 8$)
  15. `breast_cancer_wisconsin` ($d=30 \to 8$)
  16. `ionosphere` ($d=34 \to 8$)

*(Nota: os IDs OpenML exatos, versões e licenças serão consultados, validados e gravados em manifesto durante a etapa de engenharia do benchmark, sem presumir IDs estáticos antes da verificação.)*

---

## 3. Protocolo de Pré-Processamento por Estratégia de Codificação

Todo pré-processamento é ajustado **exclusivamente no conjunto de treino de cada fold**:

1. **Padronização base (todos os modelos):** `StandardScaler` (média 0, variância 1 no treino). Se o dataset real exigir redução dimensional, o PCA entra imediatamente após o `StandardScaler` (seguido de re-padronização das componentes selecionadas).
2. **Escalonamento para `Angle-RY`, `ZZ/IQP` e `ReUpload-RY`:**
   $$\phi(z_j) = \frac{\pi}{2} \tanh\!\left(\frac{z_j}{2}\right) \in \left(-\frac{\pi}{2}, +\frac{\pi}{2}\right)$$
   - *Justificativa físico-matemática:* estritamente monotônico, diferenciável, imune a *outliers* extremos no conjunto de teste e **elimina o artefato de *wrap-around* periódico** na esfera de Bloch (onde $-\pi$ e $+\pi$ colidiriam com `MinMaxScaler`).
3. **Pré-processamento para `Amplitude` (Amplitude Encoding com Preservação de Norma):**
   - Constrói-se o vetor aumentado com constante unitária e preenchimento determinístico de zeros até a potência de 2 imediatamente superior a $d + 1$:
     $$\mathbf{x}_{\text{aug}} = \left[z_1, \dots, z_d, 1{,}0, \underbrace{0, \dots, 0}_{2^{n_q} - (d+1)}\right], \qquad \tilde{\mathbf{x}} = \frac{\mathbf{x}_{\text{aug}}}{\|\mathbf{x}_{\text{aug}}\|_2}$$
   - Assim: para **$d=4 \implies n_q = 3$ qubits** ($2^3 = 8$ amplitudes); para **$d=8 \implies n_q = 4$ qubits** ($2^4 = 16$ amplitudes).
   - *Justificativa físico-matemática:* garante $\|\mathbf{x}_{\text{aug}}\|_2 \ge 1$ (zero divisões por zero), **preserva integralmente a informação radial $\|z\|_2$** (indispensável em famílias como `concentric_shells`), mantém compressão logarítmica de qubits e garante $n_q \ge 3$ permitindo emaranhamento em todos os datasets.

---

## 4. Catálogo v1 de Modelos (12 Quânticos + 3 Clássicos)

### 4.1. Quantum Kernels (6 Configurações)

Para cada *feature map* $U_\phi(x)$ aplicado a $|0\rangle^{\otimes n_q}$, definem-se duas famílias de kernel sobre os estados $|\psi(x)\rangle = U_\phi(x)|0\rangle^{\otimes n_q}$:

- **Fidelity Quantum Kernel (FQK):**
  $$K_{\text{FQK}}(x, x') = \left|\langle \psi(x) \mid \psi(x') \rangle\right|^2$$
- **Projected Quantum Kernel (PQK — 1-RDM, Huang et al., 2021):**
  Extrai-se o vetor de expectativas locais de Pauli de 1 qubit $\mathbf{v}(x) = [\langle X_0 \rangle, \langle Y_0 \rangle, \langle Z_0 \rangle, \dots, \langle Z_{n_q-1} \rangle] \in [-1, 1]^{3 n_q}$ e calcula-se:
  $$K_{\text{PQK}}(x, x') = \exp\!\left(-\gamma \, \|\mathbf{v}(x) - \mathbf{v}(x')\|_2^2\right)$$

Os **3 feature maps** são:
1. **`angle_ry` (Produto, 0 emaranhamento — ablação Bowles et al., 2024):** $n_q = d$; uma camada $R_Y(\phi(z_j))$ em cada qubit $j$, 0 portas de 2 qubits.
2. **`zz_iqp` (Emaranhamento IQP/ZZ, 2 repetições):** $n_q = d$; 2 repetições de $H^{\otimes n_q} \to R_Z(2\phi(z_j)) \to \prod_{j=0}^{n_q-2} \text{CNOT}_{j,j+1} R_Z(2\phi(z_j)\phi(z_{j+1}))_{j+1} \text{CNOT}_{j,j+1}$ (cadeia linear com fechamento em anel $(n_q-1, 0)$).
3. **`amplitude` (Amplitude Encoding com preservação de norma):** $n_q = \lceil \log_2(d+1) \rceil \in \{3, 4\}$; preparação de estado `AmplitudeEmbedding` de $\tilde{\mathbf{x}}$.

- **Treinamento do QSVM:** `SVC(kernel="precomputed", class_weight="balanced")`. Hiperparâmetros selecionados via **3-fold Stratified CV interno estritamente no fold de treino** (maximizando ROC-AUC):
  - FQK: $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$.
  - PQK: $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$ e $\gamma \in \{0{,}25, 0{,}5, 1{,}0, 2{,}0\} \times \gamma_{\text{med}}$, onde $\gamma_{\text{med}} = 1 / \operatorname{median}_{a < b}\|\mathbf{v}(x_a) - \mathbf{v}(x_b)\|_2^2$ (heurística da mediana calculada somente no treino).
- **Score contínuo:** `svc.decision_function(K_test)`.
- **Diagnósticos internos registrados por fold:**
  1. *Kernel-Target Alignment (KTA)* centrado e não-centrado no conjunto de treino;
  2. Média e variância dos elementos fora da diagonal $K_{ab}$ ($a \neq b$) — detector direto de **concentração exponencial**;
  3. *Effective Rank* da matriz de Gram de treino ($\exp(-\sum p_i \ln p_i)$ sobre os autovalores normalizados $\lambda_i / \operatorname{tr}(K)$).

### 4.2. Variational Quantum Classifiers — VQCs (6 Configurações)

Todos os VQCs compartilham o mesmo protocolo de leitura, função de perda e otimização para isolar o efeito da arquitetura:

- **Observável local (mitigação de *barren plateaus*, Cerezo et al., 2021):**
  $$O_{\text{local}} = \frac{1}{n_q} \sum_{k=0}^{n_q - 1} Z_k \in [-1, 1]$$
- **Saída e Perda:** logit calibrado $h_\theta(x) = a \cdot \langle O_{\text{local}} \rangle_{x,\theta} + b$ (com $a, b \in \mathbb{R}$ treináveis, inicializados em $a=2{,}0, b=0{,}0$), probabilidade $\hat{p}(x) = \sigma(h_\theta(x))$ e perda **Binary Cross-Entropy ponderada por classe** (pesos inversos à prevalência no treino).
- **Otimização:** **Adam** com `lr = 0.05`, decaimento cosseno até `lr_min = 0.005`, `batch_size = 32`, máximo de `80` épocas e *early stopping* (paciência de 15 épocas monitorando ROC-AUC em 15% de validação interna estratificada retirada do fold de treino, restaurando os melhores pesos).
- **Sementes de inicialização:** **3 inicializações independentes** por fold ($\theta_0 \sim \mathcal{U}[-\pi/4, \pi/4]$, inicialização moderada para evitar saturação inicial), registrando tanto a variabilidade entre seeds quanto entre folds.
- **Score contínuo:** $h_\theta(x)$.

#### As 6 Arquiteturas de VQC

| ID | Regime | Encoding | Ansatz | Profundidade ($L$) | $n_q$ ($d=4 / d=8$) | Portas 2Q |
|---|---|---|---|---|---|---|
| `vqc_std_angle_prod` | Padrão | `Angle-RY` (1×) | `Product` (`RY-RZ` por qubit) | $L=2$ | $4 / 8$ | 0 (ablação) |
| `vqc_std_angle_he` | Padrão | `Angle-RY` (1×) | `HE-Linear` (`RY-RZ` + CNOT em cadeia) | $L=2$ | $4 / 8$ | $2(n_q - 1)$ |
| `vqc_std_amp_he` | Padrão | `Amplitude` (1×) | `HE-Linear` (`RY-RZ` + CNOT em cadeia) | $L=2$ | $3 / 4$ | $2(n_q - 1)$ |
| `vqc_reup_ry_prod` | Data Re-uploading | `Angle-RY` intercalado | `Product` (`RY-RZ` por bloco) | $L=3$ | $4 / 8$ | 0 (ablação) |
| `vqc_reup_ry_he` | Data Re-uploading | `Angle-RY` intercalado | `HE-Linear` (`RY-RZ` + CNOT cadeia por bloco) | $L=3$ | $4 / 8$ | $3(n_q - 1)$ |
| `vqc_reup_ry_strong` | Data Re-uploading | `Angle-RY` intercalado | `StronglyEntangling` (`Rot` + CNOT em anel com deslocamento cíclico por bloco) | $L=3$ | $4 / 8$ | $3 n_q$ |

*(Nota: em cada bloco $\ell \in \{1, \dots, L\}$ do regime Data Re-uploading, aplica-se a codificação de dados $S(x) = \bigotimes_j R_Y(w_{\ell,j} \phi(z_j))$ — com escala treinável $w_{\ell,j}$ inicializada em $1{,}0$ — seguida da camada variacional $W_\ell(\theta_\ell)$, mais uma camada variacional final $W_{L+1}$ opcional ou embutida conforme a convenção fixa de $L=3$ blocos `Encode -> Variational`.)*

### 4.3. Baselines Clássicos Calibrados (3 Modelos)

Avaliados sobre os **exatos mesmos 5 folds estratificados** com `class_weight="balanced"` (ou `sample_weight`) e 3-fold CV interno para tuning básico:
1. **`classical_logreg`:** `LogisticRegression(class_weight="balanced", max_iter=1000)`, $C \in \{0{,}01, 0{,}1, 1, 10, 100\}$.
2. **`classical_rbf_svm`:** `SVC(kernel="rbf", class_weight="balanced")`, $C \in \{0{,}1, 1, 10, 100\}$, $\gamma \in \{\text{"scale"}, 0{,}01, 0{,}1, 1{,}0\}$.
3. **`classical_rf`:** `RandomForestClassifier(n_estimators=200, class_weight="balanced")`, `max_depth` $\in \{3, 6, \text{None}\}$, `min_samples_leaf` $\in \{1, 5\}$.

---

## 5. Representação de Meta-Features ($\mathbf{m}_D$) e Descritores de Circuito ($\mathbf{c}_i$)

### 5.1. Extração de Meta-Features do Dataset ($\mathbf{m}_D$) e Experimento de Ablação (A / B / C / D)

As meta-features são extraídas **somente dos conjuntos de treino de cada um dos 5 folds** e sumarizadas pela média entre folds (preservando também o desvio padrão entre folds para auditar sensibilidade amostral).

Serão comparados **4 conjuntos de meta-features** como experimento controlado:

| Conjunto | Fonte / Composição | Propósito Científico |
|---|---|---|
| **Set A** | `problexity` (22 métricas de complexidade: `f1..f4, f1v, l1..l3, n1..n4, t1, lsc, density, clsCoef, hubs, t2..t4, c1, c2`) | Referência padrão da literatura (`Lorena et al. 2019`, `Qmes 2026`, continuidade limpa do PIBIC) |
| **Set B** | **Set A** + 10 descritores estatísticos/informacionais enxutos (`d`, `log(N/d)`, `minority_ratio`, `mean_entropy`, `mean_mutual_info`, `max_mutual_info`, `mean_abs_corr`, `max_abs_corr`, `mean_kurtosis`, `pca_effective_rank_ratio`) | Testa se propriedades distribucionais/correlacionais (inspiradas em Rhrissorrakrai et al. 2026 e no `notes.txt`) agregam sinal sem explodir a dimensionalidade |
| **Set C** | Grupos intrínsecos selecionados da **`PyMFE`** (`general`, `statistical`, `info-theory`, `complexity` com sumarizações `mean` e `sd`) + seleção/regularização **dentro do fold** | Avalia cobertura ampla da `PyMFE` e mede custo/benefício frente à maldição da dimensionalidade |
| **Set D** *(opcional/diagnóstico)* | **Set B** + grupo `landmarking` da `PyMFE` (1NN, Naive Bayes, linear node) | Separa explicitamente o valor de *características intrínsecas* vs. *probing rápido com classificadores clássicos* |

- **Sanitização dentro do fold:** atributos com variância zero ou $>20\%$ de valores `NaN`/infinitos no treino são removidos; `NaN` esporádicos são imputados pela mediana do fold de treino; registra-se um relatório completo de taxa de falha, constantes e redundância (VIF/correlação) de cada fonte.

### 5.2. Descritores Estruturais das Configurações Quânticas ($\mathbf{c}_i$)

Cada uma das 12 configurações quânticas (para um dado $d \in \{4, 8\}$) é representada exclusivamente por atributos estruturais/metodológicos objetivos — **jamais por um identificador ordinal**:

- **Atributos categóricos (One-Hot Encoding):**
  - `paradigm` $\in \{\text{fqk}, \text{pqk}, \text{vqc\_std}, \text{vqc\_reup}\}$
  - `encoding_family` $\in \{\text{angle\_ry}, \text{zz\_iqp}, \text{amplitude}\}$
  - `entanglement_topology` $\in \{\text{none}, \text{linear}, \text{ring}\}$
- **Atributos binários:**
  - `is_kernel` $\in \{0, 1\}$, `is_projected_kernel` $\in \{0, 1\}$, `uses_reuploading` $\in \{0, 1\}$, `has_entanglement` $\in \{0, 1\}$
- **Atributos numéricos exatos (extraídos via inspeção do circuito PennyLane compilado em portas base `{RX, RY, RZ, H, CNOT}`):**
  - `n_qubits`, `qubits_per_feature` ($n_q / d$), `circuit_depth`, `n_1q_gates`, `n_2q_gates`, `two_qubit_gate_ratio` ($n_{2q} / (n_{1q} + n_{2q})$), `n_trainable_params`, `n_data_layers` ($L_{\text{data}}$).

---

## 6. Formulação do Meta-Learning, Validação e Inferência Estatística

### 6.1. Formulação da Tarefa de Recomendação

Dado o vetor concatenado $\mathbf{z}_{D,i} = [\mathbf{m}_D, \mathbf{c}_i]$, o meta-modelo aprende a estimar o desempenho esperado:
$$\hat{\mu}_{D,i} = f(\mathbf{m}_D, \mathbf{c}_i) \approx \mu_{D,i} = \frac{1}{5} \sum_{f=1}^{5} \text{ROC-AUC}_{D,i}^{(f)}$$

Para um novo dataset $D_{\text{new}}$, o recomendador avalia $f(\mathbf{m}_{D_{\text{new}}}, \mathbf{c}_i)$ para todas as 12 configurações candidatas (custo clássico instantâneo, **zero execuções quânticas em inferência**) e ordena as configurações de forma decrescente.

- **Análise complementar sensível à estabilidade (risco):** avalia-se também um segundo alvo penalizado pela variância entre folds/seeds, $S_\lambda(D, C_i) = \mu_{D,i} - \lambda \sigma_{D,i}$ com $\lambda \in \{0{,}0, 0{,}5, 1{,}0\}$, verificando como o ranking favorece Quantum Kernels convexos frente a VQCs de maior variância.
- **Análise de Fronteira de Pareto:** avalia-se a recomendação sob restrição de orçamento NISQ (ex.: menor número de portas de 2 qubits `n_2q_gates` ou menor profundidade) dentro de uma margem de tolerância $\epsilon \in \{0{,}01, 0{,}02\}$ de ROC-AUC em relação ao topo previsto.

### 6.2. Modelos e Baselines Comparados

- **Baselines Obrigatórios:**
  1. **Oracle:** escolhe $\arg\max_i \mu_{D,i}$ (teto superior, Regret = 0).
  2. **Random:** valor esperado analítico ao escolher uma das 12 configurações uniformemente ao acaso.
  3. **Single Best Solver (Global):** escolhe a configuração com maior $\mu$ médio no conjunto de treino do meta-modelo (testa se a personalização por dataset realmente agrega valor).
  4. **Meta-kNN:** encontra os $k \in \{3, 5, 7\}$ datasets de treino mais próximos em distância cosseno/euclidiana padronizada sobre $\mathbf{m}_D$ e pondera seus desempenhos observados (sem usar $\mathbf{c}_i$).
- **Meta-Regressores em $(\mathbf{m}_D, \mathbf{c}_i)$:**
  1. **`Ridge`** (linear regularizado com termos de interação explícitos $\mathbf{m}_D \otimes \mathbf{c}_i$ ou PCA+Ridge — baseline interpretável);
  2. **`RandomForestRegressor`**;
  3. **`ExtraTreesRegressor`**;
  4. **`HistGradientBoostingRegressor`** (ou `LightGBM` / `XGBoost` se leve e estável no ambiente).
- **Ablação de Formulação:** comparar o melhor meta-regressor em $[\mathbf{m}_D, \mathbf{c}_i]$ contra um **Multi-Output Regressor** (12 regressores independentes $g_i(\mathbf{m}_D) \to \mu_{D,i}$, sem usar $\mathbf{c}_i$) para isolar empiricamente a contribuição dos descritores do circuito (Hipótese H2).

### 6.3. Protocolo de Validação Cruzada (Zero Leakage)

1. **Validação Principal (Sintéticos): Nested Leave-One-Family-Out CV (LOFO-CV, 12 folds externos).**
   - Em cada fold externo $k \in \{1, \dots, 12\}$: todas as 7 instâncias da família `Fk` ficam isoladas para teste; as 77 instâncias das outras 11 famílias formam o treino.
   - Seleção de hiperparâmetros e seleção de meta-features (Conjunto C) acontecem em um **loop interno `GroupKFold(n_splits=5)` por família** usando exclusivamente as 11 famílias de treino (otimizando *negative mean Recommendation Regret* ou RMSE intra-dataset).
2. **Validação Externa Zero-Shot (Sintéticos $\to$ Reais):**
   - O meta-modelo final (com hiperparâmetros escolhidos via GroupKFold apenas nos 84 sintéticos) é avaliado uma única vez sobre os **16 datasets reais nunca vistos**.
3. **Validação Exploratória Intra-Reais (LODO-CV):**
   - *Nested Leave-One-Dataset-Out* dentro dos 16 datasets reais (reportado separadamente como análise complementar de limite amostral).

### 6.4. Métricas de Recomendação e Testes Estatísticos

Para cada dataset de teste $D$, seja $\hat{C}_1$ a 1ª configuração recomendada, $\hat{C}_{1:3}$ o Top-3 recomendado e $C^* = \arg\max_i \mu_{D,i}$:

1. **Recommendation Regret (Métrica Principal do Meta-Learner):**
   $$\text{Regret}(D) = \mu_{D, C^*} - \mu_{D, \hat{C}_1} \ge 0$$
2. **Normalized Regret:** $\frac{\mu_{D, C^*} - \mu_{D, \hat{C}_1}}{\mu_{D, C^*} - \min_i \mu_{D,i} + \varepsilon} \in [0, 1]$ (invariante à amplitude de variação do dataset).
3. **Top-1 e Top-3 Hit Rate ($\epsilon$-tolerante):** fração de datasets onde $\hat{C}_1$ (ou o melhor dentro de $\hat{C}_{1:3}$) está a no máximo $\epsilon = 0{,}01$ de ROC-AUC do Oracle (evita punir escolhas estatisticamente empatadas com o ótimo!).
4. **Correlação de Ranking Intra-Dataset:** **Kendall $\tau$** e **Spearman $\rho$** entre o vetor previsto $\hat{\boldsymbol{\mu}}_D$ e o real $\boldsymbol{\mu}_D$.
5. **Inferência Estatística:**
   - **Agregação por unidade independente:** nos sintéticos, agregam-se os resultados no nível de **família** (média dos 7 perfis por família $\implies n=12$ unidades independentes) **e** também reporta-se no nível de dataset ($n=84$, deixando explícita a estrutura hierárquica).
   - **Testes pareados:** teste de **Wilcoxon signed-rank** pareado comparando o meta-recomendador vs. *Single Best Solver*, *Random* e *Meta-kNN*, com correção de **Holm-Bonferroni** para múltiplas comparações e **intervalos de confiança de 95% via bootstrap estratificado por família** (10.000 reamostragens).

---

## 7. Orçamento Computacional e Execução em Fases

Dimensionado para execução local no ambiente atual (**24 núcleos de CPU, 15 GiB RAM**, sem GPU, usando `lightning.qubit` / `default.qubit` com paralelismo por processo):

| Fase | Escopo | Volume de Avaliações | Tempo Estimado (24 núcleos) | Critério de Aprovação (Gate) |
|---|---|---|---|---|
| **Fase 0 — Piloto (Smoke Benchmark)** | 12 datasets sintéticos (`P1_base_d4` de cada família) × 15 modelos × 5 folds × 1 seed | 900 fits (360 VQCs + 360 QKernels + 180 Clássicos) | ~3–6 min | 100% dos testes de invariantes passando; calibração das faixas de ROC-AUC por família; checagem de convergência dos VQCs e estabilidade das meta-features |
| **Fase 1 — Benchmark Sintético Completo** | 84 datasets × (6 QKernels × 5 folds + 6 VQCs × 5 folds × 3 seeds + 3 Clássicos × 5 folds) | 7.560 treinos VQC + 2.520 QKernels + 1.260 Clássicos | ~1,5–3,5 h (retomável por checkpoint!) | Cobertura 100% fatorial (zero NaNs/falhas); auditoria de concentração e convergência |
| **Fase 2 — Benchmark Real Externo** | 16 datasets reais × mesmo protocolo (5 folds, 3 seeds VQC) | 1.440 treinos VQC + 480 QKernels + 240 Clássicos | ~25–50 min | Manifesto SHA-256 fechado; variância PCA auditada; cobertura 100% fatorial |
| **Fase 3 — Meta-Learning, Ablações e Relatório** | Conjuntos A/B/C/D × Baselines + 4 Meta-Regressores + LOFO-CV + Zero-Shot Real + Testes Estatísticos | Puramente clássico tabular | ~5–15 min | Tabelas, gráficos, testes de Wilcoxon/bootstrap e avaliação explícita de H1–H5 |

> Caso a Fase 1 apresente tempo acima do previsto em $d=8$ nos VQCs (`vqc_reup_ry_strong`), a arquitetura de checkpointing por tarefa `(dataset_id, config_id, fold_id)` permite migrar exatamente as execuções pendentes para o cluster da faculdade sem alterar uma única linha do protocolo.
