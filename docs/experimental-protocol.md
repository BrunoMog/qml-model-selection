# Protocolo Experimental — QML Model Selection Lab

**Versão:** `1.1-draft` *(revisada após 1ª auditoria; sujeita à 2ª rodada de auditoria antes do congelamento `1.0`)*  
**Escopo:** Definição matemática, estatística e operacional completa do benchmark de dados, catálogo de modelos, extração de meta-features e protocolo de avaliação do meta-learner.

---

## 1. Invariantes Experimentais Invioláveis

Qualquer execução experimental só é válida se satisfizer integralmente as 7 invariantes abaixo (auditadas por testes automatizados):

1. **Matriz de Avaliação Fatorial Completa (Zero W.O.):** Todas as **12 configurações quânticas** e **3 baselines clássicos** devem ser avaliados sobre **100% dos datasets** e **exatamente sobre os mesmos 5 folds estratificados**.
2. **Isolamento Estrito em Dois Níveis (CV Externo e CV Interno):** Todo pré-processamento (`SimpleImputer`, remoção de colunas constantes, `StandardScaler`, `PCA` condicional nos reais, escalonamento de ângulos/amplitudes, cálculo de pesos de classe e heurística $\gamma_{\text{med}}$ do PQK) é ajustado **exclusivamente no conjunto de treino de cada fold externo E reajustado exclusivamente no treino de cada um dos 3 folds internos** durante a seleção de hiperparâmetros.
3. **Regime Operacional com Suporte Rotulado e Alinhamento de Meta-Features:** O recomendador assume disponibilidade de um conjunto de suporte rotulado $D_{\text{support}} = (X_{\text{support}}, y_{\text{support}})$ no tempo de inferência. Nos experimentos, as meta-features $\mathbf{m}_D$ são computadas sobre os **mesmos 5 conjuntos de treino externos** (média $\bar{\mathbf{m}}_D$ e desvio $\mathbf{s}_{\mathbf{m},D}$ entre folds), sem jamais tocar dados de teste.
4. **Métrica Primária Única Pré-Especificada:** A métrica primária de avaliação dos classificadores é **ROC-AUC** (a partir de scores contínuos). *Balanced Accuracy* e *F1-macro* são registradas como diagnósticos secundários. No meta-learning, o critério único de seleção de hiperparâmetros é **minimizar o *Recommendation Regret* médio**.
5. **Unidade Experimental Independente no Meta-Learning:** Na validação do meta-learner, todas as linhas `(dataset, config)` pertencentes à mesma **família sintética** (ou ao mesmo **dataset real**) ficam obrigatoriamente juntas no mesmo lado do split. É proibido embaralhar linhas `(dataset, config)`.
6. **Determinismo Completo:** Geração de dados, splits, subamostragens, inicializações de VQCs (`init_seed`) e meta-modelos derivam deterministicamente de `numpy.random.SeedSequence` a partir de `master_seed = 20261220`.
7. **Registro de Estabilidade e Recursos:** Para cada par $(D, C_i)$, registram-se tanto o desempenho médio quanto sua dispersão $(\mu_{D,i}, \sigma_{D,i})$, os diagnósticos quânticos internos e o custo de circuito separado entre **preparação/encoding** e **ansatz**.

---

## 2. Benchmark de Datasets

### 2.1. Benchmark Sintético: Desenho de Perturbações Controladas + Cenário Multifatorial (84 Datasets)

> **Nota terminológica explícita:** Os 7 perfis abaixo **não** constituem um desenho fatorial completo de fatores nem assumem ortogonalidade estatística entre fatores. Trata-se de um **desenho de perturbações controladas em relação a configurações-base (`P1` e `P2`)**, acrescido de um **cenário multifatorial combinado (`P7`)** para estresse conjunto.

Cada dataset sintético possui exatamente **$N = 240$ amostras** e classificação binária $y \in \{0, 1\}$.

#### Perfis Experimentais Aplicados a Cada uma das 12 Famílias ($12 \times 7 = 84$ Datasets)

| Perfil | $d$ | `feature_noise` | `label_noise` | `imbalance` (Maj/Min) | `d_irrel` (Irrelevantes) | `d_red` (Redundantes) | `separability` | Comparação Controlada Explícita |
|---|---|---|---|---|---|---|---|---|
| `P1_base_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 0 | 0 | Média | Referência base em $d=4$ |
| `P2_base_d8` | 8 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P2`: efeito **acoplado** de $d: 4 \to 8$ e aumento de $n_q$ |
| `P3_feat_noise_d4` | 4 | Alto ($\sigma_f^{\text{high}}$) | 0% | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P3`: efeito isolado de ruído nos atributos |
| `P4_label_noise_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 10% | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P4`: efeito isolado de ruído nos rótulos (erro de Bayes) |
| `P5_imbalanced_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 80 / 20 (192 / 48) | 0 | 0 | Média | `P1 × P5`: efeito isolado de desbalanceamento (ativa `c1`, `c2`) |
| `P6_irrelevant_d8` | 8 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 4 (50%) | 0 | Média | `P2 × P6`: efeito isolado de atributos irrelevantes a $d=8$ fixo |
| `P7_hard_d8` | 8 | Médio ($\sigma_f^{\text{med}}$) | 5% | 75 / 25 (180 / 60) | 2 (25%) | 2 (25%) | Baixa | Cenário multifatorial de estresse (não isola fator individual) |

#### Mecânica Unificada e Determinística de Construção das Dimensões

Para um perfil com dimensão total $d$, $d_{\text{irrel}}$ atributos irrelevantes e $d_{\text{red}}$ atributos redundantes, define-se a dimensão estrutural ativa:
$$d_{\text{active}} = d - d_{\text{irrel}} - d_{\text{red}}$$
*(Assim: $d_{\text{active}} = 4$ em `P1, P3, P4, P5, P6, P7` e $d_{\text{active}} = 8$ em `P2`.)*

1. **Geração do bloco ativo $\mathbf{X}_{\text{active}} \in \mathbb{R}^{N \times d_{\text{active}}}$ e rótulos limpos $\mathbf{y}_{\text{clean}} \in \{0, 1\}^N$:**
   - **Famílias nativas em $d_{\text{active}}$ (`F01`, `F02`, `F04`, `F11`):** geram diretamente em $\mathbb{R}^{d_{\text{active}}}$ conforme as equações abaixo.
   - **Famílias de subespaço intrínseco rotacionado (`F03`, `F05`, `F06`, `F07`, `F08`, `F09`, `F10` com dimensão intrínseca $k \le d_{\text{active}}$):** geram primeiro o vetor intrínseco $\mathbf{u} \in \mathbb{R}^k$ (padronizado por população/construção para escala unitária), constroem uma matriz determinística de colunas ortonormais $A \in \mathbb{R}^{d_{\text{active}} \times k}$ ($A^\top A = I_k$, obtida via fatoração QR de uma matriz Gaussiana gerada pela semente da instância) e projetam em $\mathbb{R}^{d_{\text{active}}}$ com pequeno ruído transversal no complemento ortogonal:
     $$\mathbf{x}_{\text{active}} = A \mathbf{u} + \boldsymbol{\epsilon}_\perp, \qquad \boldsymbol{\epsilon}_\perp = (I_{d_{\text{active}}} - A A^\top) \boldsymbol{\xi}, \quad \boldsymbol{\xi} \sim \mathcal{N}(0, \sigma_\perp^2 I_{d_{\text{active}}}), \quad \sigma_\perp = 0{,}15$$
     Esta projeção imersa **já aplica uma rotação ortogonal isotrópica** no subespaço ativo sem privilégio de eixo coordenado.
   - **Família estruturalmente esparsa alinhada aos eixos (`F12_sparse_corners`):** gera $k = 3$ coordenadas ativas $\mathbf{u} \in \mathbb{R}^3$ e, **por definição própria da família**, preenche as $d_{\text{active}} - 3$ coordenadas restantes do bloco ativo com ruído independente $\mathcal{N}(0, 1)$ **sem rotação misturando sinal e ruído** (mantendo suporte estritamente esparso em 3 coordenadas, mesmo quando $d_{\text{irrel}} = 0$).
2. **Controle exato de desbalanceamento:** a geração utiliza amostragem estratificada (ou amostragem por rejeição determinística quando $y = g(\mathbf{u})$) até obter exatamente $(N_0, N_1)$ amostras das classes $(0, 1)$ especificadas pelo perfil.
3. **Adição de atributos redundantes ($d_{\text{red}}$ em `P7`):** gera-se $W_{\text{red}} \in \mathbb{R}^{d_{\text{active}} \times d_{\text{red}}}$ com colunas unitárias amostradas de $\mathcal{N}(0, 1)$ normalizadas e define-se $\mathbf{X}_{\text{red}} = \mathbf{X}_{\text{active}} W_{\text{red}} + \mathcal{N}(0, 0{,}10^2)$.
4. **Adição de atributos irrelevantes ($d_{\text{irrel}}$ em `P6`, `P7`):** gera-se $\mathbf{X}_{\text{irrel}} \sim \mathcal{N}(0, I_{d_{\text{irrel}}})$ independente de $y$.
5. **Concatenação, ruído de atributos e ruído de rótulos:**
   - Concatena-se $\mathbf{X}_0 = [\mathbf{X}_{\text{active}}, \mathbf{X}_{\text{red}}, \mathbf{X}_{\text{irrel}}] \in \mathbb{R}^{N \times d}$ e aplica-se uma permutação determinística de colunas $\pi$ (registrada no manifesto).
   - Para todas as famílias onde `feature_noise` é aditivo, soma-se ruído Gaussiano isotrópico $\mathcal{N}(0, \sigma_f^2 I_d)$ (exceto quando o ruído é intrínseco ao raio/gerador, conforme definido explicitamente abaixo).
   - Se `label_noise` $= \eta > 0$, seleciona-se deterministicamente uma fração $\eta$ estratificada por classe e inverte-se o rótulo ($y \leftarrow 1 - y$).

#### Definição Matemática Completa das 12 Famílias Geométricas

Em todas as definições abaixo, o multiplicador de separabilidade é $s_{\text{sep}} = 1{,}0$ para `separability = Média` e $s_{\text{sep}} = 0{,}65$ para `separability = Baixa` (`P7`). Os níveis concretos $(\sigma_f^{\text{low}}, \sigma_f^{\text{med}}, \sigma_f^{\text{high}})$ possuem valores iniciais definidos abaixo e passam por **verificação de calibração na Fase 0** (critério: melhor baseline clássico em `P1_base_d4` com $\text{ROC-AUC} \in [0{,}85, 0{,}99]$ e queda mensurável em `P3` e `P7`).

| ID | Família | $k$ | Lei Geradora Explícita $(X_{\text{active}}, Y_{\text{clean}}) \sim \mathcal{D}_\theta$ | Níveis Iniciais $(\sigma_f^{\text{low}}, \sigma_f^{\text{med}}, \sigma_f^{\text{high}})$ |
|---|---|---|---|---|
| `F01` | `linear_gaussian` | $d_{\text{active}}$ | Direção unitária aleatória $\mathbf{w} \in S^{d_{\text{active}}-1}$. $\mathbf{x} \mid (y=0) \sim \mathcal{N}(-\mu \mathbf{w}, \sigma_f^2 I)$, $\mathbf{x} \mid (y=1) \sim \mathcal{N}(+\mu \mathbf{w}, \sigma_f^2 I)$ com $\mu = 1{,}1 \cdot s_{\text{sep}}$. | $(0{,}80, 1{,}05, 1{,}50)$ |
| `F02` | `multimodal_blobs` | $d_{\text{active}}$ | 6 centróides em $\mathbb{R}^{d_{\text{active}}}$ amostrados de $\mathcal{N}(0, (2{,}2 \cdot s_{\text{sep}})^2 I)$ sujeitos a distância mínima inter-classe $\ge 2{,}5 \cdot s_{\text{sep}}$ (3 por classe, pesos iguais). $\mathbf{x} \mid (y, c) \sim \mathcal{N}(\boldsymbol{\mu}_{y,c}, \sigma_f^2 I)$. | $(0{,}65, 0{,}95, 1{,}35)$ |
| `F03` | `moons_embedded` | $2$ | $\theta \sim \mathcal{U}[0, \pi]$. Classe 0: $(u_1, u_2) = (\cos\theta, \sin\theta)$; Classe 1: $(1 - \cos\theta, 1 - \sin\theta - 0{,}5 \cdot s_{\text{sep}})$. Padroniza-se $\mathbf{u}$ para variância unitária e aplica-se a projeção ortogonal $A\mathbf{u} + \boldsymbol{\epsilon}_\perp$, somando ruído isotrópico $\sigma_f$. | $(0{,}15, 0{,}28, 0{,}45)$ |
| `F04` | `concentric_shells` | $d_{\text{active}}$ | Direção uniforme $\mathbf{v} = \mathbf{g}/\|\mathbf{g}\|_2$ com $\mathbf{g} \sim \mathcal{N}(0, I_{d_{\text{active}}})$. Raio $r \mid (y=0) \sim \max(0{,}1, \mathcal{N}(r_0, \sigma_f^2))$ e $r \mid (y=1) \sim \max(0{,}1, \mathcal{N}(r_1, \sigma_f^2))$ com $r_0 = 1{,}0$, $r_1 = 1{,}0 + 1{,}2 \cdot s_{\text{sep}}$; $\mathbf{x}_{\text{active}} = r \mathbf{v}$ (sem ruído aditivo adicional fora do raio). | $(0{,}16, 0{,}28, 0{,}45)$ |
| `F05` | `intertwined_spirals` | $2$ | $t \sim \mathcal{U}[0{,}25, 1{,}0]$, ângulo $\alpha = 3\pi t$ (1,5 voltas), raio $\rho = t$. Classe 0: $(\rho\cos\alpha, \rho\sin\alpha)$; Classe 1: $(-\rho\cos\alpha, -\rho\sin\alpha)$, escala radial multiplicada por $s_{\text{sep}}$. Padroniza-se $\mathbf{u}$, projeta-se via $A\mathbf{u}+\boldsymbol{\epsilon}_\perp$ e soma-se ruído $\sigma_f$. | $(0{,}12, 0{,}22, 0{,}36)$ |
| `F06` | `generalized_xor` | $2$ | 4 vértices $(\pm m, \pm m)$ com $m = 1{,}0 \cdot s_{\text{sep}}$: Classe 0 em $\{(-m,-m),(+m,+m)\}$; Classe 1 em $\{(-m,+m),(+m,-m)\}$. $\mathbf{u} \sim \mathcal{N}(\text{vértice}, 0{,}25^2 I_2)$, projetado via $A\mathbf{u}+\boldsymbol{\epsilon}_\perp$ + ruído aditivo $\sigma_f$. | $(0{,}18, 0{,}32, 0{,}52)$ |
| `F07` | `checkerboard_periodic` | $2$ | $\mathbf{u}_0 \sim \mathcal{U}[0, 3]^2$ com margem de exclusão $\delta = 0{,}10 \cdot s_{\text{sep}}$ das bordas inteiras ($\min(|u_{0,j} - \text{round}(u_{0,j})|) \ge \delta$ para inteiros internos $\{1, 2\}$); $y = (\lfloor u_{0,1} \rfloor + \lfloor u_{0,2} \rfloor) \bmod 2$. Centraliza/padroniza $\mathbf{u}$, projeta via $A\mathbf{u}+\boldsymbol{\epsilon}_\perp$ + ruído $\sigma_f$. | $(0{,}10, 0{,}20, 0{,}34)$ |
| `F08` | `multiplicative_parity` | $4$ | $\mathbf{u} \sim \mathcal{N}(0, I_4)$ com amostragem por rejeição exigindo $|u_j| \ge \delta = 0{,}25 \cdot s_{\text{sep}}$ para $j=1..4$; $y = \mathbb{I}[\prod_{j=1}^4 u_j > 0]$. Projeta-se via $A\mathbf{u}+\boldsymbol{\epsilon}_\perp$ ($A \in \mathbb{R}^{d_{\text{active}} \times 4}$) + ruído $\sigma_f$. | $(0{,}12, 0{,}24, 0{,}42)$ |
| `F09` | `sinusoidal_boundary` | $2$ | $u_1 \sim \mathcal{U}[-\pi, \pi]$, $u_2 \sim \mathcal{U}[-2, 2]$ com rejeição na faixa $|u_2 - \sin(2u_1)| < 0{,}20 \cdot s_{\text{sep}}$; $y = \mathbb{I}[u_2 > \sin(2u_1)]$. Padroniza-se $\mathbf{u}$, projeta-se via $A\mathbf{u}+\boldsymbol{\epsilon}_\perp$ + ruído $\sigma_f$. | $(0{,}14, 0{,}26, 0{,}44)$ |
| `F10` | `low_rank_manifold` | $2$ | Coordenada latente $t \sim \mathcal{U}[-2, 2]$ e deslocamento $b \in \{-1, +1\}$ (classe $y = (b+1)/2$): $u_1 = t$, $u_2 = 0{,}5 t^2 + 0{,}7 \cdot s_{\text{sep}} \cdot b$. Padroniza-se $\mathbf{u}$, constrói-se $M = [\mathbf{a}_1, (\mathbf{a}_2 + 0{,}8\mathbf{a}_1)/\|\mathbf{a}_2 + 0{,}8\mathbf{a}_1\|_2] \in \mathbb{R}^{d_{\text{active}} \times 2}$ (a partir das colunas ortonormais de $A$) e projeta-se via $M\mathbf{u} + \boldsymbol{\epsilon}_\perp$ com $\sigma_\perp = 0{,}05$ (variedade estreita de posto efetivo baixo) + ruído $\sigma_f$. | $(0{,}14, 0{,}26, 0{,}42)$ |
| `F11` | `anisotropic_gaussians` | $d_{\text{active}}$ | Duas bases ortonormais aleatórias distintas $Q_0, Q_1 \in O(d_{\text{active}})$ e autovalores log-espaçados $\Lambda = \operatorname{diag}(1, \dots, 0{,}02)$ ($\kappa = 50$). $\mathbf{x} \mid (y=0) \sim \mathcal{N}(-\mathbf{m}, Q_0 \Lambda Q_0^\top)$ e $\mathbf{x} \mid (y=1) \sim \mathcal{N}(+\mathbf{m}, Q_1 \Lambda Q_1^\top)$ com $\|\mathbf{m}\|_2 = 0{,}6 \cdot s_{\text{sep}}$ + ruído isotrópico $\sigma_f$. | $(0{,}15, 0{,}30, 0{,}50)$ |
| `F12` | `sparse_corners` | $3$ | $\mathbf{u} \sim \mathcal{N}(0, I_3)$, função $h(\mathbf{u}) = u_1^2 + u_2^2 - u_3^2$ com limiar mediano $\tau = 0{,}70$ e margem $|h(\mathbf{u}) - 0{,}70| \ge 0{,}25 \cdot s_{\text{sep}}$; $y = \mathbb{I}[h(\mathbf{u}) > 0{,}70]$. Coordenadas $4..d_{\text{active}}$ amostradas i.i.d. $\mathcal{N}(0, 1)$ **sem rotação** + ruído aditivo $\sigma_f$ apenas nas 3 coordenadas ativas. | $(0{,}15, 0{,}28, 0{,}46)$ |

---

### 2.2. Benchmark Real Externo (12 Datasets Tabulares Puramente Numéricos e i.i.d.)

Destinado à **avaliação externa exploratória** (transferência *zero-shot* sintético $\to$ real e validação interna LODO-CV nos reais).

- **Critérios estritos de inclusão (todos obrigatórios):**
  1. Classificação binária bem definida (nativamente binária ou binarização 1-vs-rest explícita registrada em manifesto);
  2. $N \ge 150$ amostras válidas;
  3. **100% atributos numéricos contínuos/inteiros** (excluídos datasets com atributos categóricos como `MONK-2` e `Australian Credit`);
  4. **Observações i.i.d.** (excluídas séries temporais como `EEG Eye State` e bases com múltiplas amostras do mesmo sujeito como `Parkinsons`);
  5. $d_{\text{orig}} \ge 4$ (zero *padding* artificial de atributos);
  6. Fonte aberta com ID OpenML/sklearn, versão, licença e hash SHA-256 travados em `configs/datasets/real_manifest.yaml` na etapa de ingestão.

#### Catálogo Selecionado de 12 Datasets Reais

| # | Dataset | $N_{\text{orig}}$ | $d_{\text{orig}}$ | $d_{\text{target}}$ | Redução / Tratamento Especial Documentado |
|---|---|---|---|---|---|
| 1 | `banknote_authentication` | 1.372 | 4 | 4 | Nativo ($d=4$), subamostra estratificada $N=300$ |
| 2 | `blood_transfusion` | 748 | 4 | 4 | Nativo ($d=4$), subamostra estratificada $N=300$ |
| 3 | `phoneme` | 5.404 | 5 | 4 | PCA no fold ($5 \to 4$), subamostra estratificada $N=300$ |
| 4 | `pima_indians_diabetes` | 768 | 8 | 8 | Nativo ($d=8$); **zeros impossíveis em `Glucose, BloodPressure, SkinThickness, Insulin, BMI` convertidos para `NaN` antes da imputação por mediana dentro de cada fold**; subamostra $N=300$ |
| 5 | `magic_gamma_telescope` | 19.020 | 10 | 8 | PCA no fold ($10 \to 8$), subamostra estratificada $N=300$ |
| 6 | `wine_class1_vs_rest` | 178 | 13 | 8 | Alvo explícito: classe 1 ($N_1=71$) vs. classes 0+2 ($N_0=107$); sem subamostragem; PCA no fold ($13 \to 8$) |
| 7 | `climate_model_crashes` | 540 | 18 | 8 | Remoção explícita das colunas de ID `Study`/`Run` caso presentes na versão OpenML (mantendo os 18 parâmetros físicos); PCA no fold ($18 \to 8$); subamostra $N=300$ |
| 8 | `kc2_software_defect` | 522 | 21 | 8 | PCA no fold ($21 \to 8$), subamostra estratificada $N=300$ |
| 9 | `breast_cancer_wisconsin` | 569 | 30 | 8 | PCA no fold ($30 \to 8$), subamostra estratificada $N=300$ |
| 10 | `ionosphere` | 351 | 34 | 8 | Remoção automática de colunas constantes (ex.: atributo 2) dentro do fold; PCA no fold ($\to 8$); subamostra $N=300$ |
| 11 | `qsar_biodegradation` | 1.055 | 41 | 8 | PCA no fold ($41 \to 8$), subamostra estratificada $N=300$ |
| 12 | `sonar` | 208 | 60 | 8 | Sem subamostragem ($N=208$); PCA no fold ($60 \to 8$) |

- **Análise de sensibilidade da subamostragem ($N > 300$):** a avaliação principal usa uma única subamostra estratificada fixa (`subsample_seed_0`) por dataset. Como diagnóstico complementar, os 3 maiores datasets (`magic_gamma_telescope`, `phoneme`, `banknote_authentication`) serão reavaliados em 2 subamostras adicionais independentes (`subsample_seed_1`, `subsample_seed_2`) **exclusivamente para medir sensibilidade da subamostragem**, jamais duplicando datasets no treinamento ou teste do meta-learner.

---

## 3. Pré-Processamento Estritamente Aninhado

### Fluxo de Aninhamento em Dois Níveis

Para cada fold externo $f \in \{0, \dots, 4\}$ com partição $(D_{\text{tr}}^{(f)}, D_{\text{te}}^{(f)})$:

1. **Tuning interno (3-fold Stratified CV dentro de $D_{\text{tr}}^{(f)}$):**
   - Para cada fold interno $g \in \{0, 1, 2\}$ dividindo $D_{\text{tr}}^{(f)} = (D_{\text{in-tr}}^{(f,g)}, D_{\text{in-val}}^{(f,g)})$:
     - Ajustar `TransformPipeline` (`SimpleImputer(median)` $\to$ remoção de colunas de variância zero $\to$ `StandardScaler` $\to$ `PCA(d_target)` se aplicável + `StandardScaler` pós-PCA) **exclusivamente em $D_{\text{in-tr}}^{(f,g)}$** e transformar $D_{\text{in-tr}}^{(f,g)}$ e $D_{\text{in-val}}^{(f,g)}$.
     - Para PQK, computar os vetores 1-RDM $\mathbf{v}(x)$ e calcular $\gamma_{\text{med}} = 1 / \operatorname{median}_{a<b} \|\mathbf{v}(x_a) - \mathbf{v}(x_b)\|_2^2$ **exclusivamente sobre $D_{\text{in-tr}}^{(f,g)}$**.
     - Avaliar cada combinação de hiperparâmetros $(C, \gamma)$ sobre $D_{\text{in-val}}^{(f,g)}$ em ROC-AUC.
2. **Reajuste final no fold externo:**
   - Selecionar o melhor hiperparâmetro pela média de ROC-AUC nos 3 folds internos.
   - Reajustar `TransformPipeline` (e $\gamma_{\text{med}}$ no PQK) **exclusivamente em $D_{\text{tr}}^{(f)}$**, treinar o modelo final em $D_{\text{tr}}^{(f)}$ e avaliar uma única vez em $D_{\text{te}}^{(f)}$.

### Transformações Específicas de Codificação Quântica

1. **Para `angle_ry`, `zz_iqp` e `reup_ry`:** após `TransformPipeline`, aplica-se o mapeamento suave bijetivo:
   $$\phi(z_j) = \frac{\pi}{2} \tanh\!\left(\frac{z_j}{2}\right) \in \left(-\frac{\pi}{2}, +\frac{\pi}{2}\right)$$
   Elimina *wrap-around* periódico na esfera de Bloch diante de *outliers* de teste.
2. **Para `amplitude` (Amplitude Encoding com Preservação de Norma):**
   $$\mathbf{x}_{\text{aug}} = \left[z_1, \dots, z_d, 1{,}0, \underbrace{0, \dots, 0}_{2^{n_q} - (d+1)}\right], \qquad \tilde{\mathbf{x}} = \frac{\mathbf{x}_{\text{aug}}}{\|\mathbf{x}_{\text{aug}}\|_2}, \qquad n_q = \lceil \log_2(d+1) \rceil$$
   Para $d=4 \implies n_q = 3$ qubits; para $d=8 \implies n_q = 4$ qubits. Garante $\|\mathbf{x}_{\text{aug}}\|_2 \ge 1$, preserva informação radial e mantém $n_q \ge 3$.

---

## 4. Catálogo Estruturado de Modelos v1 (12 Quânticos + 3 Clássicos)

> **Nota terminológica:** Este é um **catálogo estruturado por paradigmas (12 configurações quânticas selecionadas)**, e não um cruzamento fatorial exaustivo de todos os encodings × todos os ansätze.

### 4.1. Quantum Kernels (6 Configurações = 2 Tipos × 3 Feature Maps)

Para cada *feature map* $U_\phi(\mathbf{x})$ produzindo $|\psi(\mathbf{x})\rangle = U_\phi(\mathbf{x})|0\rangle^{\otimes n_q}$:

- **Fidelity Quantum Kernel (FQK):** $K_{\text{FQK}}(\mathbf{x}, \mathbf{x}') = |\langle \psi(\mathbf{x}) \mid \psi(\mathbf{x}') \rangle|^2$.
- **Projected Quantum Kernel (PQK — 1-RDM, Huang et al., 2021):** extrai-se $\mathbf{v}(\mathbf{x}) = [\langle X_0\rangle, \langle Y_0\rangle, \langle Z_0\rangle, \dots, \langle Z_{n_q-1}\rangle] \in [-1, 1]^{3 n_q}$ e calcula-se $K_{\text{PQK}}(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \|\mathbf{v}(\mathbf{x}) - \mathbf{v}(\mathbf{x}')\|_2^2)$ (o fator constante $1/2$ da distância de Frobenius das 1-RDMs é absorvido em $\gamma$).

#### Definição Unitária Inequívoca dos 3 Feature Maps

1. **`angle_ry` (Produto, 0 emaranhamento — ablação Bowles et al., 2024):**
   $$U_{\text{angle}}(\mathbf{x}) = \bigotimes_{j=0}^{n_q-1} R_Y(\phi(z_j))_j, \qquad n_q = d$$
2. **`zz_iqp` (Feature map ZZ/IQP-inspirado em anel, $R = 2$ repetições):**
   Sejam $\phi_j = \phi(z_j)$ e o conjunto ordenado de arestas em anel $E_{\text{ring}} = \{(0,1), (1,2), \dots, (n_q-2, n_q-1), (n_q-1, 0)\}$ sobre $n_q = d$ qubits. Define-se cada bloco unitário $B(\mathbf{x})$ na ordem de aplicação ao estado (da direita para a esquerda):
   $$U_{\text{zz}}(\mathbf{x}) = \left[ B(\mathbf{x}) \right]^2, \qquad B(\mathbf{x}) = \left(\prod_{(j,k) \in E_{\text{ring}}} \text{CNOT}_{j,k}\, R_Z(2\phi_j \phi_k)_k\, \text{CNOT}_{j,k}\right) \left(\bigotimes_{j=0}^{n_q-1} R_Z(2\phi_j)_j\right) H^{\otimes n_q}$$
   *(Ordem temporal no circuito em cada repetição: 1. $H^{\otimes n_q}$; 2. camada $R_Z(2\phi_j)$ em todos os qubits; 3. blocos sequenciais $\text{CNOT}_{j,k} \to R_Z(2\phi_j \phi_k)_k \to \text{CNOT}_{j,k}$ para $(j,k) \in E_{\text{ring}}$.)*
3. **`amplitude` (Preparação de estado de amplitudes com decomposição explícita):**
   $$U_{\text{amp}}(\mathbf{x}) = \operatorname{MottonenStatePreparation}(\tilde{\mathbf{x}}), \qquad n_q = \lceil \log_2(d+1) \rceil \in \{3, 4\}$$
   A simulação numérica pode usar vetor de estados equivalente, mas o **custo estrutural** em $\mathbf{c}_i$ é contabilizado a partir da decomposição explícita e versionada de `qml.MottonenStatePreparation` na base `{RX, RY, RZ, H, CNOT}` (jamais tratado como custo zero).

- **Tuning do QSVM (`SVC(kernel="precomputed", class_weight="balanced")`):** 3-fold Stratified CV interno estritamente aninhado:
  - **FQK:** $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$ ($4 \times 3 = 12$ fits internos de SVM por fold externo).
  - **PQK:** $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$ e $\gamma \in \{0{,}25, 0{,}5, 1{,}0, 2{,}0\} \times \gamma_{\text{med}}$ ($4 \times 4 \times 3 = 48$ fits internos de SVM por fold externo).
- **Score contínuo:** `svc.decision_function(K_test)`.
- **Diagnósticos internos por fold:** KTA centrado e não-centrado no treino, média e variância off-diagonal de $K_{\text{train}}$ (detector de concentração exponencial) e *effective rank* da matriz de Gram de treino.

### 4.2. Variational Quantum Classifiers — VQCs (6 Configurações)

- **Observável e função de custo:** adota-se o observável local médio $O_{\text{local}} = \frac{1}{n_q} \sum_{k=0}^{n_q-1} Z_k \in [-1, 1]$, escolha motivada pela literatura sobre a dependência entre *barren plateaus* e a localidade da função de custo (Cerezo et al., 2021) — **sem assumir a priori eliminação de barren plateaus**, cuja ocorrência é diagnosticada empiricamente pela norma e variância iniciais do gradiente $\|\nabla_\theta \mathcal{L}(\theta_0)\|_2$ e $\operatorname{Var}_j(\partial_{\theta_j}\mathcal{L}(\theta_0))$.
- **Saída, perda e otimização:** logit $h_\theta(x) = a \cdot \langle O_{\text{local}} \rangle_{x,\theta} + b$ ($a_0 = 2{,}0, b_0 = 0{,}0$), $\hat{p}(x) = \sigma(h_\theta(x))$, perda *Weighted Binary Cross-Entropy*, otimizador **Adam** (`lr=0.05` com decaimento cosseno para `0.005`, `batch_size=32`, máx. `80` épocas, *early stopping* com paciência `15` monitorando ROC-AUC em 15% de validação interna estratificada do fold de treino, onde o `TransformPipeline` interno é ajustado nos 85% restantes durante a parada antecipada e reajustado nos 100% do treino externo caso se use o número ótimo de épocas — ou usando a divisão 85/15 interna fixa com o `TransformPipeline` ajustado exclusivamente nos 85% de treino efetivo!).
  - *Regra inequívoca escolhida para zero leakage no VQC:* dentro de cada fold externo $D_{\text{tr}}^{(f)}$, divide-se estratificadamente em 85% treino efetivo ($D_{\text{fit}}$) e 15% validação interna ($D_{\text{es}}$); o `TransformPipeline` é ajustado **exclusivamente em $D_{\text{fit}}$**, o VQC treina em $D_{\text{fit}}$ com *early stopping* em $D_{\text{es}}$ (restaurando os melhores pesos), e o modelo restaurado + `TransformPipeline` ajustado em $D_{\text{fit}}$ avaliam $D_{\text{te}}^{(f)}$.
- **Inicializações:** **3 sementes independentes** (`init_seed` $\in \{0, 1, 2\}$, $\theta_0 \sim \mathcal{U}[-\pi/4, \pi/4]$) por fold.

| ID | Regime | Encoding | Ansatz | Blocos ($L$) | $n_q$ ($d=4 / d=8$) | Portas 2Q (Ansatz) |
|---|---|---|---|---|---|---|
| `vqc_std_angle_prod` | Padrão | `angle_ry` (1×) | `Product` (`RY-RZ` por qubit) | $L=2$ | $4 / 8$ | 0 (ablação) |
| `vqc_std_angle_he` | Padrão | `angle_ry` (1×) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=2$ | $4 / 8$ | $2(n_q - 1)$ |
| `vqc_std_amp_he` | Padrão | `amplitude` (1×) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=2$ | $3 / 4$ | $2(n_q - 1)$ |
| `vqc_reup_ry_prod` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `Product` (`RY-RZ` por bloco) | $L=3$ | $4 / 8$ | 0 (ablação) |
| `vqc_reup_ry_he` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=3$ | $4 / 8$ | $3(n_q - 1)$ |
| `vqc_reup_ry_strong` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `StronglyEntangling` (`Rot` + CNOT anel com deslocamento $r=\ell \bmod (n_q-1)+1$) | $L=3$ | $4 / 8$ | $3 n_q$ |

### 4.3. Baselines Clássicos Calibrados (3 Modelos)

Avaliados com o mesmo aninhamento estrito (3-fold CV interno sobre ROC-AUC, `class_weight="balanced"`):
1. `classical_logreg`: `LogisticRegression(max_iter=1000)`, $C \in \{0{,}01, 0{,}1, 1{,}0, 10{,}0, 100{,}0\}$.
2. `classical_rbf_svm`: `SVC(kernel="rbf")`, $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$, $\gamma \in \{\text{"scale"}, 0{,}01, 0{,}1, 1{,}0\}$.
3. `classical_rf`: `RandomForestClassifier(n_estimators=200)`, `max_depth` $\in \{3, 6, \text{None}\}$, `min_samples_leaf` $\in \{1, 5\}$.

---

## 5. Meta-Features ($\mathbf{m}_D$) e Descritores de Circuito ($\mathbf{c}_i$)

### 5.1. Conjuntos de Meta-Features (Ablação A / B / C / D)

Extraídas exclusivamente sobre os 5 conjuntos de treino externos (após `TransformPipeline` ajustado em cada fold de treino, exceto `log_n_over_d` e `minority_class_ratio` que medem dimensões/balanço do treino) e agregadas por média (com desvio padrão entre folds auditado).

| Conjunto | Composição Exata | Papel Científico |
|---|---|---|
| **Set A** | `problexity` (`ComplexityCalculator`, 22 métricas: `f1, f1v, f2, f3, f4, l1, l2, l3, n1, n2, n3, n4, t1, lsc, density, clsCoef, hubs, t2, t3, t4, c1, c2`) | Referência padrão da literatura |
| **Set B** | **Set A** + os **10 descritores estatísticos/informacionais** definidos matematicamente abaixo | Extensão parcimoniosa de distribuição/dependência |
| **Set C** | `pymfe.MFE(groups=["general", "statistical", "info-theory", "complexity"], summary=["mean", "sd"])` + auditoria de sobreposição com Set A + filtragem de variância/correlação e seleção/regularização **dentro dos folds** | Avaliação da biblioteca `PyMFE` ampla |
| **Set D** *(diagnóstico)* | **Set B** + `pymfe.MFE(groups=["landmarking"], features=["one_nn", "naive_bayes", "linear_discr", "best_node"], summary=["mean", "sd"])` | Separa meta-features intrínsecas de *landmarking* clássico |

#### Definição Operacional Exata dos 10 Descritores do Set B

Calculados sobre $(X_{\text{tr,std}}, y_{\text{tr}})$ de cada fold de treino ($N_{\text{tr}}$ linhas, $d$ colunas padronizadas):

1. `n_features`: $d \in \{4, 8\}$.
2. `log_n_over_d`: $\ln(N_{\text{tr}} / d)$ (logaritmo natural; nota explícita: nos sintéticos com $N_{\text{tr}} = 192$ constante, é colinear com $d$, atuando como eixo variável apenas na transferência para os datasets reais onde $N_{\text{tr}}$ varia).
3. `minority_class_ratio`: $\min(N_{\text{tr},0}, N_{\text{tr},1}) / N_{\text{tr}} \in (0, 0{,}5]$.
4. `mean_feature_entropy`: média em $j \in \{1..d\}$ da entropia de Shannon discreta $H(X_j) = -\sum_{b=1}^{B} p_{j,b} \ln p_{j,b}$ (em *nats*), com histograma de $B = \lceil \log_2(N_{\text{tr}}) \rceil + 1$ bins equidistantes (regra de Sturges fixa) sobre a faixa de cada atributo padronizado no treino.
5. `mean_mutual_info_target`: média em $j \in \{1..d\}$ de $\operatorname{MI}(X_j; Y)$ estimado via `sklearn.feature_selection.mutual_info_classif(X_tr_std, y_tr, n_neighbors=5, random_state=fold_seed)` (em *nats*).
6. `max_mutual_info_target`: $\max_{j \in \{1..d\}} \operatorname{MI}(X_j; Y)$ da mesma estimativa.
7. `mean_abs_feature_corr`: média de $|r_{jk}|$ (correlação linear de Pearson) sobre todos os $\binom{d}{2}$ pares distintos $j < k$ de atributos.
8. `max_abs_feature_corr`: $\max_{j < k} |r_{jk}|$.
9. `mean_excess_kurtosis`: média em $j \in \{1..d\}$ do excesso de curtose de Fisher não-viesado (`scipy.stats.kurtosis(X_tr_std, axis=0, fisher=True, bias=False)`).
10. `pca_effective_rank_ratio`: posto efetivo normalizado (Roy & Vetterli, 2007) sobre os autovalores $\lambda_1, \dots, \lambda_d \ge 0$ da matriz de correlação amostral de $X_{\text{tr,std}}$:
    $$r_{\text{eff}} / d = \frac{1}{d} \exp\!\left(-\sum_{k: \lambda_k > 0} p_k \ln p_k\right), \qquad p_k = \frac{\lambda_k}{\sum_{m=1}^{d} \lambda_m}$$

### 5.2. Descritores Estruturais das Configurações Quânticas ($\mathbf{c}_i$)

Todos extraídos de forma determinística do circuito PennyLane compilado na base `{RX, RY, RZ, H, CNOT}` (incluindo a decomposição de `MottonenStatePreparation` para `amplitude`):

- **Categóricos (`c_i_cat`, via One-Hot):**
  - `paradigm` $\in \{\text{fqk}, \text{pqk}, \text{vqc\_std}, \text{vqc\_reup}\}$
  - `encoding_family` $\in \{\text{angle\_ry}, \text{zz\_iqp}, \text{amplitude}\}$
  - `entanglement_topology` $\in \{\text{none}, \text{linear}, \text{ring}, \text{generic\_state\_prep}\}$
  - Flags binárias: `is_kernel`, `is_projected_kernel`, `uses_reuploading`, `has_entanglement`.
- **Numéricos estruturais (`c_i_num`, separando preparação/encoding vs. ansatz):**
  - `n_qubits`, `qubits_per_feature` ($n_q / d$), `n_data_layers` ($L_{\text{data}}$), `n_trainable_params`;
  - Custo de encoding/preparação: `encoding_depth`, `encoding_1q_gates`, `encoding_2q_gates`;
  - Custo do bloco variacional (0 para kernels): `ansatz_depth`, `ansatz_1q_gates`, `ansatz_2q_gates`;
  - Custo total compilado: `total_depth`, `total_1q_gates`, `total_2q_gates`, `two_qubit_gate_ratio`.

---

## 6. Formulação do Meta-Learning, Ablações e Inferência Estatística

### 6.1. Alvo Principal e Análise de Estabilidade

- **Alvo Principal da v1 (Opção B):** treinar um meta-regressor $f_\mu(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\mu}_{D,i}$ para estimar o ROC-AUC médio nos 5 folds externos, ordenando as 12 configurações quânticas de forma decrescente. A variabilidade observada $\sigma_{D,i}$ (decomposta em $\sigma_{\text{folds}}$ e $\sigma_{\text{seeds}}$) é reportada como **diagnóstico empírico de estabilidade** por paradigma e família.
- **Extensão Opcional Exploratória (Opção A — separada do resultado principal):** investigar um segundo regressor $f_\sigma(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\sigma}_{D,i}$ para construir um ranking averso a risco $\hat{S}_\lambda(D, C_i) = \hat{\mu}_{D,i} - \lambda \hat{\sigma}_{D,i}$ ($\lambda \in \{0{,}5, 1{,}0\}$) sem depender de $\sigma_{D,i}$ real na inferência.

### 6.2. Baselines, Meta-Regressores e Ablação Isolada de $\mathbf{c}_i$

- **Baselines Obrigatórios:** `Oracle`, `Random` (valor esperado analítico), `SingleBestSolver` (melhor média global no treino), `MetaKNN` ($k \in \{3, 5, 7\}$, distância cosseno/euclidiana padronizada sobre $\mathbf{m}_D$).
- **Meta-Regressores:** `Ridge` (com termos de interação $\mathbf{m}_D \otimes \mathbf{c}_i$ ou PCA+Ridge), `RandomForestRegressor`, `ExtraTreesRegressor`, `HistGradientBoostingRegressor`.
- **Ablação Pareada para Isolar o Valor de $\mathbf{c}_i$ (Hipótese H2):** avaliada com o **mesmo algoritmo regressor** (aplicado ao melhor modelo de árvore e ao `Ridge`):
  1. `Ablation-0 (Multi-Output)`: 12 regressores independentes $g_i(\mathbf{m}_D) \to \mu_{D,i}$ (sem $\mathbf{c}_i$);
  2. `Ablation-1 (Nominal ID)`: regressor conjunto em $[\mathbf{m}_D, \text{one-hot}(\text{config\_id})]$;
  3. `Ablation-2 (Categórico)`: regressor conjunto em $[\mathbf{m}_D, \mathbf{c}_{i,\text{cat}}]$;
  4. `Ablation-3 (Estrutural Completo)`: regressor conjunto em $[\mathbf{m}_D, \mathbf{c}_{i,\text{cat}}, \mathbf{c}_{i,\text{num}}]$.

### 6.3. Validação Cruzada, Critério de Tuning e Métricas

- **Validação Principal (Sintéticos):** *Nested Leave-One-Family-Out CV* (LOFO-CV, 12 folds externos = 12 famílias). O loop interno usa `GroupKFold(n_splits=5)` agrupado por família sobre as 11 famílias de treino.
- **Critério Único de Tuning Interno:** **minimizar o *Recommendation Regret* médio** agrupado por dataset nos folds internos de validação (RMSE e Kendall $\tau$ registrados apenas como diagnósticos).
- **Validação Externa Exploratória (Reais):** *zero-shot* (modelo final ajustado nos 84 sintéticos avaliado uma única vez nos 12 datasets reais) + LODO-CV exploratório dentro dos 12 reais.
- **Métricas de Recomendação:**
  - *Recommendation Regret* ($\mu_{D, C^*} - \mu_{D, \hat{C}_1}$ — **métrica primária**);
  - *Normalized Regret*;
  - *Top-1 e Top-3 Hit Rate* $\epsilon$-tolerante ($\epsilon = 0{,}01$ de ROC-AUC);
  - *Kendall $\tau$* e *Spearman $\rho$* intra-dataset;
  - *Fronteira de Pareto:* escolha de menor `total_2q_gates` dentro de $\epsilon \in \{0{,}01, 0{,}02\}$ do topo previsto.
- **Inferência Estatística Conservadora ($n = 12$ Famílias):**
  - Reconhecendo explicitamente que há apenas 12 unidades independentes e que os 12 folds LOFO compartilham 10/11 dos dados de treino entre si, a **evidência primária** consiste em: (i) diferença média e mediana de *regret* agregada por família ($n = 12$), (ii) intervalos de confiança de 95% via *bootstrap* agrupado por família (10.000 reamostragens) e (iii) tabela completa por família individual.
  - O teste pareado de **Wilcoxon signed-rank** (com correção de Holm-Bonferroni) é reportado como **evidência complementar conservadora**. Os 12 datasets reais são analisados de forma descritiva/exploratória.

---

## 7. Plano Incremental de Execução e Calibração (Sem Estimativas Não Medidas)

Seguindo validação progressiva com gates objetivos (sem assumir tempos de execução antes de medi-los em $d=8$):

| Fase | Escopo | Gate de Aprovação |
|---|---|---|
| **Fase 0A — Pipeline Vertical Mínimo & Profiling** | 4 famílias representativas (`F01`, `F04`, `F07`, `F08`) × 3 perfis (**`P1_base_d4`**, **`P2_base_d8`**, **`P7_hard_d8`**) = **12 datasets piloto**; subconjunto com os modelos mais custosos (`fqk_zz_iqp`, `pqk_zz_iqp`, `fqk_amplitude`, `pqk_amplitude`, `vqc_reup_ry_strong`, `vqc_std_amp_he` + 3 clássicos); 5 folds × **3 seeds nos VQCs** | Medição empírica de **tempo por fold** ($d=4$ vs. $d=8$) e **memória RSS de pico por worker**; dimensionamento baseado em dados de `--kernel-workers` e `--vqc-workers`; calibração de dificuldade (`P1`/`P3`/`P7`); auditoria de convergência e norma de gradientes dos VQCs; 100% dos testes de *no-leakage* e determinismo passando |
| **Fase 0B — Decisão de Infraestrutura** | Projeção fundamentada do tempo total das Fases 1 e 2 com base nos logs reais da Fase 0A | Decisão objetiva entre execução integral local (24 núcleos) ou envio das execuções pesadas ($d=8$ VQCs) para o cluster da faculdade usando os mesmos checkpoints retomáveis |
| **Fase 1 — Benchmark Sintético Completo** | 84 datasets × 15 modelos × 5 folds (3 seeds VQC) = 7.560 treinos VQC + 2.520 avaliações QKernel (com 12/48 fits internos de SVM por fold) + 1.260 clássicos | Cobertura 100% fatorial (zero NaNs/falhas); auditoria completa de concentração e estabilidade |
| **Fase 2 — Benchmark Real Externo** | 12 datasets reais limpos × mesmo protocolo + sensibilidade de subamostragem nos 3 maiores datasets | Manifesto SHA-256 validado; variância PCA e tratamento de zeros (`Pima`) auditados |
| **Fase 3 — Meta-Learning, Ablações e Relatório** | Sets A/B/C/D × Ablações de $\mathbf{c}_i$ × LOFO-CV × Zero-Shot Real × Fronteira de Pareto × Veredito explícito de `H1`–`H5` | Relatório reprodutível com tabelas, figuras e intervalos de confiança por família |
