# Protocolo Experimental — QML Model Selection Lab

**Versão:** `v1.0.0` *(congelada após 3 rodadas de auditoria)*  
**Escopo:** Definição matemática, estatística e operacional completa do benchmark de dados, catálogo de modelos, extração de meta-features e protocolo de avaliação do meta-learner.

---

## 1. Invariantes Experimentais Invioláveis

Qualquer execução experimental só é válida se satisfizer integralmente as 7 invariantes abaixo (auditadas por testes automatizados):

1. **Matriz de Avaliação Fatorial Completa e Paridade de Amostras (Zero W.O.):** Todas as **12 configurações quânticas** e **3 baselines clássicos** devem ser avaliados sobre **100% dos datasets**, **exatamente sobre os mesmos 5 folds estratificados** e com **ajuste final sobre 100% das amostras do conjunto de treino externo** de cada fold (incluindo os VQCs).
2. **Isolamento Estrito em Dois Níveis (CV Externo e CV Interno):** Todo pré-processamento (`SimpleImputer`, remoção de colunas constantes, `StandardScaler`, `PCA` condicional nos reais, escalonamento de ângulos/amplitudes, cálculo de pesos de classe e heurística $\gamma_{\text{med}}$ do PQK) é ajustado **exclusivamente no conjunto de treino de cada fold externo E reajustado exclusivamente no treino de cada sub-fold interno** durante a seleção de hiperparâmetros ou número de épocas.
3. **Regime Operacional com Suporte Rotulado, Separação de Pipelines e Paridade na Inferência:** O recomendador assume disponibilidade de um conjunto de suporte rotulado $D_{\text{support}} = (X_{\text{support}}, y_{\text{support}})$. Para preservar correlações e posto efetivo originais sem apagamento por PCA, as meta-features $\mathbf{m}_D$ são extraídas por um **pipeline de caracterização dedicado (pré-PCA)** sobre as 5 partições de treino de 80% de $D_{\text{support}}$ (média $\bar{\mathbf{m}}_D$ e desvio $\mathbf{s}_{\mathbf{m},D}$). O **mesmo procedimento de 5 partições estratificadas de 80%** é executado em tempo de inferência sobre qualquer novo $D_{\text{support}}$, garantindo paridade de distribuição entre treino e inferência sem jamais tocar dados de teste.
4. **Métrica Primária Única Pré-Especificada:** A métrica primária de avaliação dos classificadores é **ROC-AUC** (a partir de scores contínuos). *Balanced Accuracy* e *F1-macro* são registradas como diagnósticos secundários. No meta-learning, o critério único de seleção de hiperparâmetros é **minimizar o *Recommendation Regret* médio**.
5. **Unidade Experimental Independente no Meta-Learning:** Na validação do meta-learner, todas as linhas `(dataset, config)` pertencentes à mesma **família sintética** (ou ao mesmo **dataset real**) ficam obrigatoriamente juntas no mesmo lado do split. É proibido embaralhar linhas `(dataset, config)`.
6. **Determinismo Completo e Isolamento da Calibração:** Geração de dados, splits, subamostragens, inicializações de VQCs (`init_seed`) e meta-modelos derivam deterministicamente de `numpy.random.SeedSequence` a partir de `master_seed = 20261220`. A calibração dos parâmetros de ruído $\sigma_f$ usa uma semente estritamente disjunta (`calibration_seed = 20260101 != master_seed`), sendo congelada antes da execução final.
7. **Registro de Estabilidade Decomposta, Falhas e Recursos:** Para cada par $(D, C_i)$, registram-se separadamente $\sigma_{\text{fold}}$ e $\sigma_{\text{seed}}$ (`NaN`/`N/A` para modelos determinísticos), os diagnósticos quânticos internos, status explícito de execução (`ok`/`failed`) e o custo de circuito separado entre **preparação/encoding** e **ansatz**.

---

## 2. Benchmark de Datasets

### 2.1. Benchmark Sintético: Desenho de Perturbações Controladas + Cenário Multifatorial (84 Datasets)

> **Nota terminológica explícita:**
> 1. Os 7 perfis abaixo **não** constituem um desenho fatorial completo de fatores nem assumem ortogonalidade estatística entre fatores: tratam-se de **perturbações controladas em relação a configurações-base (`P1` e `P2`)**, acrescidas de um **cenário multifatorial combinado (`P7`)**.
> 2. **Regime de amostragem entre perfis:** cada instância `(family_id, profile_id)` é uma **replicação independente** gerada a partir de sua própria sub-semente determinística derivada de `(master_seed, family_id, profile_id)` — **não** há pareamento no nível de observações individuais. As comparações controladas entre perfis (`P1×P2`, `P1×P3`, `P1×P4`, `P1×P5`, `P2×P6`) são pareadas no **nível da família** ($n = 12$ famílias).

Cada dataset sintético possui exatamente **$N = 240$ amostras** e classificação binária $y \in \{0, 1\}$.

#### Perfis Experimentais Aplicados a Cada uma das 12 Famílias ($12 \times 7 = 84$ Datasets)

| Perfil | $d$ | `feature_noise` | `label_noise` | `clean_class_ratio` (Pré-ruído) | `observed_class_ratio` (Pós-ruído) | `d_irrel` | `d_red` | `separability` | Comparação Controlada (Nível Família) |
|---|---|---|---|---|---|---|---|---|---|
| `P1_base_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 50 / 50 (120 / 120) | 0 | 0 | Média | Referência base em $d=4$ |
| `P2_base_d8` | 8 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P2`: efeito **acoplado** de $d: 4 \to 8$ e aumento de $n_q$ |
| `P3_feat_noise_d4` | 4 | Alto ($\sigma_f^{\text{high}}$) | 0% | 50 / 50 (120 / 120) | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P3`: alteração de ruído nos atributos |
| `P4_label_noise_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 10% | 50 / 50 (120 / 120) | 50 / 50 (120 / 120) | 0 | 0 | Média | `P1 × P4`: alteração de ruído nos rótulos (12 flips por classe) |
| `P5_imbalanced_d4` | 4 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 80 / 20 (192 / 48) | 80 / 20 (192 / 48) | 0 | 0 | Média | `P1 × P5`: alteração de desbalanceamento (ativa `c1`, `c2`) |
| `P6_irrelevant_d8` | 8 | Baixo ($\sigma_f^{\text{low}}$) | 0% | 50 / 50 (120 / 120) | 50 / 50 (120 / 120) | 4 (50%) | 0 | Média | `P2 × P6`: atributos irrelevantes a $d=8$ fixo |
| `P7_hard_d8` | 8 | Médio ($\sigma_f^{\text{med}}$) | 5% | 75 / 25 (180 / 60) | **72,5 / 27,5 (174 / 66)** | 2 (25%) | 2 (25%) | Baixa | Cenário multifatorial de estresse (não isola fator individual) |

> **Regra explícita sobre `P7_hard_d8`:** A proporção `75/25` (180/60) corresponde à distribuição dos **rótulos limpos pré-corrupção** (`clean_class_ratio`). A inversão estratificada de 5% por classe (9 flips na classe majoritária e 3 flips na minoritária) produz exatamente **174/66 (`72,5% / 27,5%`)** como distribuição final observada (`observed_class_ratio`). Ambas as proporções são registradas no manifesto de cada dataset, e todas as meta-features (`minority_class_ratio`, `c1`, `c2`) refletem a distribuição observada real utilizada no treinamento.

#### Decomposição Dimensional e Mecânica Determinística de Construção

Para evitar ambiguidade entre dimensão do bloco gerado e dimensão real do sinal (especialmente em `F12`), definem-se explicitamente três quantidades registradas no manifesto de cada dataset:
- **`d_block`** $= d - d_{\text{irrel}} - d_{\text{red}}$: dimensão do bloco gerado pela família antes da adição de redundantes/irrelevantes pelo perfil ($d_{\text{block}} = 4$ em `P1, P3, P4, P5, P6, P7`; $d_{\text{block}} = 8$ em `P2`).
- **`d_signal`** ($k$): dimensão intrínseca do sinal que determina os rótulos ($k \le d_{\text{block}}$).
- **`d_family_noise`**: dimensões de ruído puro inerentes à própria família dentro de `d_block` ($0$ em `F01`–`F11`; igual a $d_{\text{block}} - 3$ em `F12_sparse_corners`, ou seja, $1$ em `P1` e $5$ em `P2`).

**Passos determinísticos de geração:**
1. **Geração do bloco da família $\mathbf{X}_{\text{block}} \in \mathbb{R}^{N \times d_{\text{block}}}$ e rótulos limpos $\mathbf{y}_{\text{clean}} \in \{0, 1\}^N$:**
   - **Famílias nativas em $d_{\text{block}}$ (`F01`, `F02`, `F04`, `F11`):** geram diretamente em $\mathbb{R}^{d_{\text{block}}}$ ($d_{\text{signal}} = d_{\text{block}}$).
   - **Famílias de subespaço intrínseco rotacionado (`F03`, `F05`, `F06`, `F07`, `F08`, `F09`, `F10`, com $k = d_{\text{signal}} \le d_{\text{block}}$):** geram o vetor latente $\mathbf{u} \in \mathbb{R}^k$. Quando a tabela abaixo indicar **padronização isotrópica global**, aplica-se:
     $$\tilde{\mathbf{u}} = \frac{\mathbf{u} - \bar{\mathbf{u}}}{\sqrt{\frac{1}{k}\operatorname{tr}(\hat{\Sigma}_u)}}$$
     *(Preserva integralmente ângulos, círculos, espirais e a razão de aspecto da grade, evitando distorção geométrica causada por z-score independente por eixo.)*  
     Em seguida, constrói-se a matriz determinística de colunas ortonormais $A \in \mathbb{R}^{d_{\text{block}} \times k}$ ($A^\top A = I_k$, via decomposição QR de matriz Gaussiana gerada pela semente) e projeta-se em $\mathbb{R}^{d_{\text{block}}}$:
     $$\mathbf{x}_{\text{block}} = A \tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp, \qquad \boldsymbol{\epsilon}_\perp = (I_{d_{\text{block}}} - A A^\top) \boldsymbol{\xi}, \quad \boldsymbol{\xi} \sim \mathcal{N}(0, \sigma_\perp^2 I_{d_{\text{block}}}), \quad \sigma_\perp = 0{,}15$$
     *(Exceto `F10`, que usa matriz de mistura correlacionada $M$ e $\sigma_\perp = 0{,}05$ definidos na tabela.)*
   - **Família estruturalmente esparsa alinhada aos eixos (`F12_sparse_corners`):** gera $k = 3$ coordenadas ativas $\mathbf{u} \in \mathbb{R}^3$ e preenche as $d_{\text{family\_noise}} = d_{\text{block}} - 3$ coordenadas restantes com $\mathcal{N}(0, 1)$ i.i.d. **sem rotação misturando sinal e ruído**.
2. **Controle exato de `clean_class_ratio`:** utiliza-se amostragem estratificada (ou rejeição determinística quando $y = g(\mathbf{u})$) até atingir exatamente $(N_0^{\text{clean}}, N_1^{\text{clean}})$.
3. **Adição de atributos redundantes ($d_{\text{red}}$ em `P7`):** constrói-se $W_{\text{red}} \in \mathbb{R}^{d_{\text{block}} \times d_{\text{red}}}$ com colunas unitárias amostradas de $\mathcal{N}(0, 1)$ normalizadas e $\mathbf{X}_{\text{red}} = \mathbf{X}_{\text{block}} W_{\text{red}} + \mathcal{N}(0, 0{,}10^2)$.
4. **Adição de atributos irrelevantes ($d_{\text{irrel}}$ em `P6`, `P7`):** $\mathbf{X}_{\text{irrel}} \sim \mathcal{N}(0, I_{d_{\text{irrel}}})$ independente de $y$.
5. **Concatenação, permutação, ruído de atributos e ruído de rótulos:**
   - Concatena-se $\mathbf{X}_0 = [\mathbf{X}_{\text{block}}, \mathbf{X}_{\text{red}}, \mathbf{X}_{\text{irrel}}]$ e aplica-se permutação determinística de colunas $\pi$ (registrada no manifesto).
   - Soma-se ruído Gaussiano isotrópico $\mathcal{N}(0, \sigma_f^2 I_d)$ (exceto `F04`, onde $\sigma_f$ atua no raio, e `F12`, onde $\sigma_f$ atua nas 3 coordenadas ativas antes da permutação).
   - Se `label_noise` $= \eta > 0$, inverte-se deterministicamente uma fração exata $\lfloor \eta N_c^{\text{clean}} \rceil$ em cada classe $c \in \{0, 1\}$.

#### Definição Matemática Completa das 12 Famílias Geométricas

Multiplicador de separabilidade: $s_{\text{sep}} = 1{,}0$ (`Média`) e $s_{\text{sep}} = 0{,}65$ (`Baixa` em `P7`).

| ID | Família | $d_{\text{signal}}$ | Lei Geradora Explícita $(X_{\text{block}}, Y_{\text{clean}}) \sim \mathcal{D}_\theta$ | Níveis Iniciais $(\sigma_f^{\text{low}}, \sigma_f^{\text{med}}, \sigma_f^{\text{high}})$ |
|---|---|---|---|---|
| `F01` | `linear_gaussian` | $d_{\text{block}}$ | Direção unitária aleatória $\mathbf{w} \in S^{d_{\text{block}}-1}$. $\mathbf{x} \mid (y=0) \sim \mathcal{N}(-\mu \mathbf{w}, \sigma_f^2 I)$, $\mathbf{x} \mid (y=1) \sim \mathcal{N}(+\mu \mathbf{w}, \sigma_f^2 I)$ com $\mu = 1{,}1 \cdot s_{\text{sep}}$. | $(0{,}80, 1{,}05, 1{,}50)$ |
| `F02` | `multimodal_blobs` | $d_{\text{block}}$ | 6 centróides em $\mathbb{R}^{d_{\text{block}}}$ amostrados de $\mathcal{N}(0, (2{,}2 \cdot s_{\text{sep}})^2 I)$ com distância mínima inter-classe $\ge 2{,}5 \cdot s_{\text{sep}}$ (3 por classe, pesos iguais). $\mathbf{x} \mid (y, c) \sim \mathcal{N}(\boldsymbol{\mu}_{y,c}, \sigma_f^2 I)$. | $(0{,}65, 0{,}95, 1{,}35)$ |
| `F03` | `moons_embedded` | $2$ | $\theta \sim \mathcal{U}[0, \pi]$. Classe 0: $(\cos\theta, \sin\theta)$; Classe 1: $(1 - \cos\theta, 1 - \sin\theta - 0{,}5 \cdot s_{\text{sep}})$. Aplica-se **padronização isotrópica global** em $\mathbf{u}$, projeta-se via $A\tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp$ e soma-se ruído $\sigma_f$. | $(0{,}15, 0{,}28, 0{,}45)$ |
| `F04` | `concentric_shells` | $d_{\text{block}}$ | Direção uniforme $\mathbf{v} = \mathbf{g}/\|\mathbf{g}\|_2$ com $\mathbf{g} \sim \mathcal{N}(0, I_{d_{\text{block}}})$. Raio $r \mid (y=0) \sim \max(0{,}1, \mathcal{N}(r_0, \sigma_f^2))$ e $r \mid (y=1) \sim \max(0{,}1, \mathcal{N}(r_1, \sigma_f^2))$ com $r_0 = 1{,}0$, $r_1 = 1{,}0 + 1{,}2 \cdot s_{\text{sep}}$; $\mathbf{x}_{\text{block}} = r\mathbf{v}$ (sem ruído aditivo adicional fora do raio). | $(0{,}16, 0{,}28, 0{,}45)$ |
| `F05` | `intertwined_spirals` | $2$ | $t \sim \mathcal{U}[0{,}25, 1{,}0]$, raio fixo $\rho = t$ e frequência angular $\alpha = (3\pi / s_{\text{sep}}) \cdot t$ (1,5 voltas em `Média` $s_{\text{sep}}=1{,}0$ com espaçamento radial $\Delta\rho = 1/3$; ~2,31 voltas em `Baixa` $s_{\text{sep}}=0{,}65$ com $\Delta\rho = 0{,}65/3$, comprimindo os braços em 35% de forma invariante à escala global). Classe 0: $(\rho\cos\alpha, \rho\sin\alpha)$; Classe 1: $(-\rho\cos\alpha, -\rho\sin\alpha)$. Aplica-se **padronização isotrópica global** em $\mathbf{u}$, projeta-se via $A\tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp$ e soma-se ruído $\sigma_f$. | $(0{,}12, 0{,}22, 0{,}36)$ |
| `F06` | `generalized_xor` | $2$ | 4 vértices $(\pm m, \pm m)$ com $m = 1{,}0 \cdot s_{\text{sep}}$: Classe 0 em $\{(-m,-m),(+m,+m)\}$; Classe 1 em $\{(-m,+m),(+m,-m)\}$. $\mathbf{u} \sim \mathcal{N}(\text{vértice}, 0{,}25^2 I_2)$ (sem padronização extra), projetado via $A\mathbf{u} + \boldsymbol{\epsilon}_\perp$ + ruído $\sigma_f$. | $(0{,}18, 0{,}32, 0{,}52)$ |
| `F07` | `checkerboard_periodic` | $2$ | $\mathbf{u}_0 \sim \mathcal{U}[0, 3]^2$ com margem $\delta = 0{,}10 \cdot s_{\text{sep}}$ das bordas internas $\{1, 2\}$; $y = (\lfloor u_{0,1} \rfloor + \lfloor u_{0,2} \rfloor) \bmod 2$. Aplica-se **padronização isotrópica global** em $\mathbf{u}_0$, projeta-se via $A\tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp$ + ruído $\sigma_f$. | $(0{,}10, 0{,}20, 0{,}34)$ |
| `F08` | `multiplicative_parity` | $4$ | $\mathbf{u} \sim \mathcal{N}(0, I_4)$ com rejeição exigindo $|u_j| \ge 0{,}25 \cdot s_{\text{sep}}$ ($j=1..4$); $y = \mathbb{I}[\prod_{j=1}^4 u_j > 0]$. Projeta-se via $A\mathbf{u} + \boldsymbol{\epsilon}_\perp$ ($A \in \mathbb{R}^{d_{\text{block}} \times 4}$) + ruído $\sigma_f$. | $(0{,}12, 0{,}24, 0{,}42)$ |
| `F09` | `sinusoidal_boundary` | $2$ | $u_1 \sim \mathcal{U}[-\pi, \pi]$, $u_2 \sim \mathcal{U}[-2, 2]$ com rejeição em $|u_2 - \sin(2u_1)| < 0{,}20 \cdot s_{\text{sep}}$; $y = \mathbb{I}[u_2 > \sin(2u_1)]$. Aplica-se **padronização isotrópica global** em $\mathbf{u}$, projeta-se via $A\tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp$ + ruído $\sigma_f$. | $(0{,}14, 0{,}26, 0{,}44)$ |
| `F10` | `low_rank_manifold` | $2$ | $t \sim \mathcal{U}[-2, 2]$, $b \in \{-1, +1\}$ ($y = (b+1)/2$): $u_1 = t$, $u_2 = 0{,}5 t^2 + 0{,}7 \cdot s_{\text{sep}} \cdot b$. Aplica-se **padronização isotrópica global** em $\mathbf{u}$, constrói-se $M = [\mathbf{a}_1, (\mathbf{a}_2 + 0{,}8\mathbf{a}_1)/\|\mathbf{a}_2 + 0{,}8\mathbf{a}_1\|_2] \in \mathbb{R}^{d_{\text{block}} \times 2}$ e projeta-se via $M\tilde{\mathbf{u}} + \boldsymbol{\epsilon}_\perp$ com $\sigma_\perp = 0{,}05$ + ruído $\sigma_f$. | $(0{,}14, 0{,}26, 0{,}42)$ |
| `F11` | `anisotropic_gaussians` | $d_{\text{block}}$ | Bases ortonormais aleatórias distintas $Q_0, Q_1 \in O(d_{\text{block}})$ e $\Lambda = \operatorname{diag}(1, \dots, 0{,}02)$ ($\kappa = 50$, log-espaçados). $\mathbf{x} \mid (y=0) \sim \mathcal{N}(-\mathbf{m}, Q_0 \Lambda Q_0^\top)$, $\mathbf{x} \mid (y=1) \sim \mathcal{N}(+\mathbf{m}, Q_1 \Lambda Q_1^\top)$ com $\|\mathbf{m}\|_2 = 0{,}6 \cdot s_{\text{sep}}$ + ruído $\sigma_f$. | $(0{,}15, 0{,}30, 0{,}50)$ |
| `F12` | `sparse_corners` | $3$ | $\mathbf{u} \sim \mathcal{N}(0, I_3)$, $h(\mathbf{u}) = u_1^2 + u_2^2 - u_3^2$ com limiar $\tau = 0{,}70$ e margem $|h(\mathbf{u}) - 0{,}70| \ge 0{,}25 \cdot s_{\text{sep}}$; $y = \mathbb{I}[h(\mathbf{u}) > 0{,}70]$. Coordenadas $4..d_{\text{block}}$ amostradas i.i.d. $\mathcal{N}(0, 1)$ **sem rotação** (`d_family_noise` $= d_{\text{block}} - 3$) + ruído $\sigma_f$ apenas nas 3 coordenadas ativas. | $(0{,}15, 0{,}28, 0{,}46)$ |

#### Protocolo Isolado de Calibração de $\sigma_f$

Antes da Fase 1, executa-se uma calibração dedicada exclusivamente sobre **sementes de calibração disjuntas (`calibration_seed = 20260101 != master_seed`)** utilizando os 3 baselines clássicos sobre os perfis `P1_base_d4`, `P3_feat_noise_d4` e `P7_hard_d8`. Critério: melhor baseline clássico em `P1_base_d4` dentro de $\text{ROC-AUC} \in [0{,}85, 0{,}99]$ e queda mensurável em `P3` e `P7`. Qualquer ajuste de $\sigma_f$ é congelado em `configs/datasets/synthetic_v1.yaml` e documentado em tabela de *changelog* de calibração antes de qualquer execução com `master_seed`.

##### Changelog de Calibração Isolada (`v1.0.1`, `calibration_seed = 20260101`, `12/12 PASS`)

As 7 famílias restantes (`F01`, `F05`, `F07`, `F08`, `F09`, `F11`, `F12`) já atingiram `PASS` com os valores iniciais; apenas as 5 famílias com efeito teto (`P1 > 0.99`) foram recalibradas e congeladas em `configs/datasets/synthetic_v1.yaml`:

| Família | `low / med / high` anterior | `low / med / high` calibrado | `P1` | `P3` | `P7` | `ΔP3` | `ΔP7` | Status |
|---|---|---|---|---|---|---|---|---|
| `F02 multimodal_blobs` | `0.65 / 0.95 / 1.35` | `1.65 / 2.05 / 2.75` | `0.9441` | `0.9219` | `0.6266` | `-0.0222` | `-0.3175` | PASS |
| `F03 moons_embedded` | `0.15 / 0.28 / 0.45` | `0.38 / 0.52 / 0.75` | `0.9812` | `0.8795` | `0.8150` | `-0.1017` | `-0.1662` | PASS |
| `F04 concentric_shells` | `0.16 / 0.28 / 0.45` | `0.40 / 0.52 / 0.72` | `0.9733` | `0.8837` | `0.7613` | `-0.0896` | `-0.2120` | PASS |
| `F06 generalized_xor` | `0.18 / 0.32 / 0.52` | `0.50 / 0.62 / 0.88` | `0.9823` | `0.7969` | `0.6377` | `-0.1854` | `-0.3446` | PASS |
| `F10 low_rank_manifold` | `0.14 / 0.26 / 0.42` | `0.32 / 0.45 / 0.65` | `0.9637` | `0.8531` | `0.8736` | `-0.1106` | `-0.0901` | PASS |

---

### 2.2. Benchmark Externo (12 Datasets Tabulares Numéricos: 11 Observacionais + 1 Simulado Externo)

Destinado à **avaliação externa exploratória** (transferência *zero-shot* sintético $\to$ externo e validação interna LODO-CV). Para evitar confusão metodológica em `H5`, os 12 datasets são classificados explicitamente em **11 observacionais/coletados** e **1 externo simulado por Monte Carlo (`magic_gamma_telescope`)**, sendo os resultados reportados tanto para os 12 externos quanto para o subconjunto estritamente observacional (11 bases).

- **Critérios estritos de inclusão:**
  1. Classificação binária bem definida (nativamente binária ou binarização 1-vs-rest explícita);
  2. $N \ge 150$ amostras válidas;
  3. **100% atributos numéricos contínuos/inteiros** (excluídos datasets com atributos categóricos);
  4. **Sem estrutura conhecida de série temporal, sujeitos repetidos, múltiplos ângulos de medição ou ensembles acoplados** (excluídos `EEG Eye State`, `Parkinsons`, `phoneme`, `climate_model_crashes`, `sonar` e `kc2`);
  5. $d_{\text{orig}} \ge 4$ (zero *padding* artificial);
  6. **Rastreabilidade obrigatória antes da Fase 2:** `source` (`openml` / `sklearn` / `uci`), `source_id`, `version`, `license`, `external_origin_type` (`observational` | `monte_carlo_sim`), `n_samples_raw`, `n_features_raw` e `sha256` gravados em `configs/datasets/real_manifest.yaml`.

#### Catálogo Selecionado de 12 Datasets Externos (4 em $d=4$ e 8 em $d=8$)

| # | Dataset | Origem | Domínio | $N_{\text{orig}}$ | $d_{\text{orig}}$ | $d_{\text{target}}$ | Redução / Tratamento Especial Documentado |
|---|---|---|---|---|---|---|---|
| 1 | `banknote_authentication` | Observacional | Finanças / Imagem | 1.372 | 4 | 4 | Nativo ($d=4$), subamostra estratificada $N=300$ (`primary`) |
| 2 | `blood_transfusion` | Observacional | Medicina | 748 | 4 | 4 | Nativo ($d=4$), subamostra estratificada $N=300$ (`primary`) |
| 3 | `vertebral_column_2c` | Observacional | Biomecânica | 310 | 6 | 4 | 1 linha por paciente (Normal vs. Abnormal); PCA no fold ($6 \to 4$); subamostra $N=300$ |
| 4 | `raisin` | Observacional | Agricultura | 900 | 7 | 4 | 1 linha por unidade (Kecimen vs. Besni); PCA no fold ($7 \to 4$); subamostra $N=300$ |
| 5 | `pima_indians_diabetes` | Observacional | Medicina | 768 | 8 | 8 | Nativo ($d=8$); **zeros impossíveis em `Glucose, BloodPressure, SkinThickness, Insulin, BMI` convertidos para `NaN` antes da imputação por mediana dentro de cada fold**; subamostra $N=300$ |
| 6 | `htru2_pulsar` | Observacional | Astrofísica | 17.898 | 8 | 8 | Nativo ($d=8$, desbalanceado real ~9% positivos); subamostra estratificada $N=300$ |
| 7 | `magic_gamma_telescope` | **Monte Carlo (Sim. Externa)** | Física de Partículas | 19.020 | 10 | 8 | Simulador físico externo (separado no recorte observacional de `H5`); PCA no fold ($10 \to 8$); subamostra $N=300$ |
| 8 | `wine_class1_vs_rest` | Observacional | Química | 178 | 13 | 8 | Alvo explícito: classe 1 ($N_1=71$) vs. classes 0+2 ($N_0=107$); sem subamostragem (`full`); PCA no fold ($13 \to 8$) |
| 9 | `breast_cancer_wisconsin` | Observacional | Medicina | 569 | 30 | 8 | PCA no fold ($30 \to 8$), subamostra estratificada $N=300$ |
| 10 | `ionosphere` | Observacional | Radar | 351 | 34 | 8 | Remoção automática de colunas constantes (atributo 2) dentro do fold; PCA no fold ($\to 8$); subamostra $N=300$ |
| 11 | `qsar_biodegradation` | Observacional | Quimioinformática | 1.055 | 41 | 8 | 1 linha por molécula única; PCA no fold ($41 \to 8$); subamostra $N=300$ |
| 12 | `spambase` | Observacional *(curado)* | Texto / Frequências | 4.601 | 57 | 8 | 1 linha por e-mail (coleção curada de fontes específicas — limitação registrada em validade externa); PCA no fold ($57 \to 8$); subamostra $N=300$ |

- **Análise de sensibilidade da subamostragem (`subsample_variant_id`):** datasets com $N \le 300$ usam `subsample_variant_id = "full"`; os demais usam `subsample_variant_id = "primary"` ($N=300$ estratificado determinístico) no benchmark principal. Para quantificar sensibilidade, os 3 maiores datasets (`magic_gamma_telescope`, `htru2_pulsar`, `spambase`) são adicionalmente avaliados com `subsample_variant_id` $\in \{\text{"sens\_1"}, \text{"sens\_2"}\}$ como diagnóstico separado, **jamais entrando como datasets duplicados no meta-learning**.

---

## 3. Pré-Processamento Separado (Modelos vs. Meta-Features) e Aninhamento em Dois Níveis

Separamos explicitamente dois pipelines ajustados **exclusivamente sobre dados de treino**:

- **`ModelTransformPipeline` (entrada dos modelos QML e clássicos):** `SimpleImputer(median)` $\to$ `VarianceThreshold(0)` $\to$ `StandardScaler` $\to$ `PCA(d_target)` condicional (quando $d_{\text{orig}} \notin \{4, 8\}$) + `StandardScaler` pós-PCA.
- **`MetaFeatureTransformPipeline` (extração de $\mathbf{m}_D$ nos Sets A, B, C e D):** `SimpleImputer(median)` $\to$ `VarianceThreshold(0)` $\to$ `StandardScaler` — **sem PCA**, evitando decorrelação artificial ($\operatorname{Corr} \approx I$) que destruiria `mean_abs_feature_corr`, `max_abs_feature_corr`, `pca_effective_rank_ratio` e medidas correlacionais da `PyMFE`.

Para cada fold externo $f \in \{0, \dots, 4\}$ com partição $(D_{\text{tr}}^{(f)}, D_{\text{te}}^{(f)})$:

1. **Sub-nível interno (tuning de hiperparâmetros ou seleção de épocas):**
   - **QKernels e Clássicos (3-fold Stratified CV interno em $D_{\text{tr}}^{(f)}$):** em cada fold interno $g \in \{0, 1, 2\}$, ajusta-se `ModelTransformPipeline` **exclusivamente em $D_{\text{in-tr}}^{(f,g)}$**. Para PQK, computa-se $\gamma_{\text{med}} = 1 / \operatorname{median}_{a<b} \|\mathbf{v}(x_a) - \mathbf{v}(x_b)\|_2^2$ **exclusivamente sobre $D_{\text{in-tr}}^{(f,g)}$**. Seleciona-se o hiperparâmetro de maior ROC-AUC médio interno.
   - **VQCs (protocolo simétrico de 2 passos — paridade de 100% dos dados de treino):**
     - *Passo 1 (seleção de época $T^*$):* divide-se $D_{\text{tr}}^{(f)}$ estratificadamente em 85% treino interno ($D_{\text{fit}}$) e 15% validação interna ($D_{\text{es}}$); ajusta-se `ModelTransformPipeline` **exclusivamente em $D_{\text{fit}}$**; treina-se o VQC a partir de $\theta_0(\text{init\_seed})$ com Adam e *cosine annealing* (`lr: 0.05 -> 0.005`, `T_max = 80`) por até 80 épocas com *early stopping* (paciência 15 sobre ROC-AUC em $D_{\text{es}}$), registrando $T^* = \max(5, t_{\text{best}})$.
     - *Passo 2 (reajuste final em 100% de $D_{\text{tr}}^{(f)}$):* ajusta-se um novo `ModelTransformPipeline` em **100% de $D_{\text{tr}}^{(f)}$**, reinicializa-se o VQC exatamente na mesma semente $\theta_0(\text{init\_seed})$ e treina-se por exatamente $T^*$ épocas fixas com o **scheduler *cosine annealing* recalibrado para `T_max = T*`** (`lr: 0.05 -> 0.005` ao longo das $T^*$ épocas, completando o ciclo de convergência).
2. **Avaliação externa:** o pipeline final ajustado em 100% de $D_{\text{tr}}^{(f)}$ é avaliado uma única vez em $D_{\text{te}}^{(f)}$, gravando as predições individuais em `predictions.parquet`.

### Transformações de Codificação Quântica

1. **Para `angle_ry`, `zz_iqp` e `reup_ry`:** $\phi(z_j) = \frac{\pi}{2} \tanh(z_j / 2) \in (-\frac{\pi}{2}, +\frac{\pi}{2})$ (elimina *wrap-around* periódico na esfera de Bloch).
2. **Para `amplitude` (Amplitude Encoding com Preservação de Norma):**
   $$\mathbf{x}_{\text{aug}} = \left[z_1, \dots, z_d, 1{,}0, \underbrace{0, \dots, 0}_{2^{n_q} - (d+1)}\right], \qquad \tilde{\mathbf{x}} = \frac{\mathbf{x}_{\text{aug}}}{\|\mathbf{x}_{\text{aug}}\|_2}, \qquad n_q = \lceil \log_2(d+1) \rceil \in \{3, 4\}$$

---

## 4. Catálogo Estruturado de Modelos v1 (12 Quânticos + 3 Clássicos)

> **Nota terminológica:** Catálogo estruturado por paradigmas (12 configurações quânticas selecionadas), não um cruzamento fatorial completo de encodings × ansätze.

### 4.1. Quantum Kernels (6 Configurações = 2 Tipos × 3 Feature Maps)

- **FQK:** $K_{\text{FQK}}(\mathbf{x}, \mathbf{x}') = |\langle \psi(\mathbf{x}) \mid \psi(\mathbf{x}') \rangle|^2$.
- **PQK (1-RDM, Huang et al., 2021):** $\mathbf{v}(\mathbf{x}) = [\langle X_0\rangle, \langle Y_0\rangle, \langle Z_0\rangle, \dots, \langle Z_{n_q-1}\rangle] \in [-1, 1]^{3 n_q}$ e $K_{\text{PQK}}(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \|\mathbf{v}(\mathbf{x}) - \mathbf{v}(\mathbf{x}')\|_2^2)$.

**Definição Unitária dos 3 Feature Maps:**
1. **`angle_ry`** ($n_q = d$, 0 portas 2Q): $U_{\text{angle}}(\mathbf{x}) = \bigotimes_{j=0}^{n_q-1} R_Y(\phi(z_j))_j$.
2. **`zz_iqp`** ($n_q = d$, anel $E_{\text{ring}} = \{(0,1), \dots, (n_q-2, n_q-1), (n_q-1, 0)\}$, $R=2$):
   $$U_{\text{zz}}(\mathbf{x}) = \left[\left(\prod_{(j,k) \in E_{\text{ring}}} \text{CNOT}_{j,k}\, R_Z(2\phi_j \phi_k)_k\, \text{CNOT}_{j,k}\right) \left(\bigotimes_{j=0}^{n_q-1} R_Z(2\phi_j)_j\right) H^{\otimes n_q}\right]^2$$
3. **`amplitude`** ($n_q = \lceil \log_2(d+1) \rceil \in \{3, 4\}$): $U_{\text{amp}}(\mathbf{x}) = \operatorname{MottonenStatePreparation}(\tilde{\mathbf{x}})$, com custo estrutural contabilizado pela decomposição explícita e versionada na base `{RX, RY, RZ, H, CNOT}`.

- **Tuning do QSVM (`SVC(kernel="precomputed", class_weight="balanced")`):** 3-fold CV interno estritamente aninhado:
  - **FQK:** $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$ (12 fits internos de SVM por fold externo).
  - **PQK:** $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$, $\gamma \in \{0{,}25, 0{,}5, 1{,}0, 2{,}0\} \times \gamma_{\text{med}}$ (48 fits internos de SVM por fold externo).
- **Fórmulas Operacionais dos Diagnósticos de Kernel (no conjunto de treino externo $K = K_{\text{train}} \in \mathbb{R}^{N_{\text{tr}} \times N_{\text{tr}}}$):**
  1. **Codificação do alvo para KTA:** $y_a \in \{-1, +1\}$ (mapeando $0 \mapsto -1, 1 \mapsto +1$), matriz alvo $Y = \mathbf{y}\mathbf{y}^\top$.
  2. **KTA não-centrado:** $\operatorname{KTA}(K, Y) = \frac{\langle K, Y \rangle_F}{\|K\|_F \|Y\|_F}$.
  3. **KTA centrado (Cortes et al., 2012):** com $H = I_{N_{\text{tr}}} - \frac{1}{N_{\text{tr}}}\mathbf{1}\mathbf{1}^\top$, $K_c = H K H$, $Y_c = H Y H$:
     $$\operatorname{CKTA}(K, Y) = \frac{\langle K_c, Y_c \rangle_F}{\|K_c\|_F \|Y_c\|_F}$$
  4. **Concentração fora da diagonal:** média e variância amostral (`ddof=1`) sobre o **triângulo superior estrito** $\mathcal{U} = \{K_{ab} : 1 \le a < b \le N_{\text{tr}}\}$ (sem diagonal e sem duplicação simétrica) — usada em `H4a` para diagnosticar **tendência empírica de concentração** entre $d=4$ e $d=8$ (sem alegar demonstração de lei exponencial a partir de dois pontos).
  5. **Effective Rank da matriz de Gram (não centralizada, Roy & Vetterli, 2007):** sendo $\{\lambda_k\}$ os autovalores de $K$ com $\lambda_k > 10^{-12}$ e $p_k = \lambda_k / \sum_m \lambda_m$:
     $$\operatorname{erank}(K) = \exp\!\left(-\sum_k p_k \ln p_k\right), \qquad \operatorname{erank\_ratio}(K) = \frac{\operatorname{erank}(K)}{N_{\text{tr}}}$$

### 4.2. Variational Quantum Classifiers — VQCs (6 Configurações)

- **Observável e saída:** $O_{\text{local}} = \frac{1}{n_q} \sum_{k=0}^{n_q-1} Z_k$ (escolha motivada por Cerezo et al., 2021, sem pressupor eliminação de *barren plateaus*, auditada pela norma e variância iniciais dos gradientes $\|\nabla_\theta \mathcal{L}(\theta_0)\|_2$ e $\operatorname{Var}_j(\partial_{\theta_j}\mathcal{L}(\theta_0))$). Logit $h_\theta(x) = a \cdot \langle O_{\text{local}} \rangle_{x,\theta} + b$ com inicialização fixa $a_0 = 2{,}0, b_0 = 0{,}0$.
- **Perda e otimização:** *Weighted Binary Cross-Entropy*, **Adam** (`lr=0.05` com decaimento cosseno para `0.005`, `batch_size=32`, máx. `80` épocas, protocolo simétrico de 2 passos definido na Seção 3).
- **Inicialização reprodutível (`init_seed` $\in \{0, 1, 2\}$):**
  - Parâmetros do ansatz: $\theta_0 \sim \mathcal{U}[-\pi/4, \pi/4]$;
  - Pesos de codificação do Data Re-uploading: **$w_{\ell,j}^{(0)} = 1{,}0$** para todos $\ell \in \{1..L\}, j \in \{0..n_q-1\}$;
  - Readout clássico: $a_0 = 2{,}0, b_0 = 0{,}0$.

| ID | Regime | Encoding | Ansatz | Blocos ($L$) | $n_q$ ($d=4 / d=8$) | Portas 2Q (Ansatz) |
|---|---|---|---|---|---|---|
| `vqc_std_angle_prod` | Padrão | `angle_ry` (1×) | `Product` (`RY-RZ`) | $L=2$ | $4 / 8$ | 0 (ablação) |
| `vqc_std_angle_he` | Padrão | `angle_ry` (1×) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=2$ | $4 / 8$ | $2(n_q - 1)$ |
| `vqc_std_amp_he` | Padrão | `amplitude` (1×) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=2$ | $3 / 4$ | $2(n_q - 1)$ |
| `vqc_reup_ry_prod` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `Product` (`RY-RZ`) | $L=3$ | $4 / 8$ | 0 (ablação) |
| `vqc_reup_ry_he` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `HE-Linear` (`RY-RZ` + CNOT cadeia) | $L=3$ | $4 / 8$ | $3(n_q - 1)$ |
| `vqc_reup_ry_strong` | Data Re-uploading | `angle_ry` escalado ($w_{\ell,j}$) | `StronglyEntangling` (`Rot` + CNOT anel, passo $r=\ell \bmod (n_q-1)+1$) | $L=3$ | $4 / 8$ | $3 n_q$ |

### 4.3. Decomposição Formal da Média e Variância de Desempenho

Seja $A_{f,s}$ o ROC-AUC no fold externo $f \in \{1..F\}$ ($F=5$) e semente de inicialização $s \in \{1..S\}$ ($S=3$ para VQCs; $S=1$ para QKernels e Clássicos):

$$\bar{A}_f = \frac{1}{S}\sum_{s=1}^{S} A_{f,s}, \qquad \mu_{D,i} = \frac{1}{F}\sum_{f=1}^{F} \bar{A}_f$$

$$\sigma_{\text{fold}} = \sqrt{\frac{1}{F-1}\sum_{f=1}^{F}(\bar{A}_f - \mu_{D,i})^2}$$

- **Para VQCs ($S=3$):**
  $$\sigma_{\text{seed}} = \sqrt{\frac{1}{F}\sum_{f=1}^{F}\frac{1}{S-1}\sum_{s=1}^{S}(A_{f,s} - \bar{A}_f)^2}, \qquad \sigma_{\text{total}} = \sqrt{\frac{1}{FS - 1}\sum_{f=1}^{F}\sum_{s=1}^{S}(A_{f,s} - \mu_{D,i})^2}$$
  **Métricas quantitativas de impacto de inicialização (`H4b`):**
  - `seed_variance_share` $= \dfrac{\sigma_{\text{seed}}^2}{\sigma_{\text{fold}}^2 + \sigma_{\text{seed}}^2}$ (definida como `0.0` se o denominador for $< 10^{-12}$): mede a fração da dispersão devida às sementes de inicialização.
  - `seed_rank_flip_rate`: fração dos datasets onde variar a semente individual $s \in \{0, 1, 2\}$ (comparando o ranking médio por semente $\bar{A}_{\cdot, s}$) altera a configuração VQC líder ou inverte a liderança entre melhor VQC e melhor Quantum Kernel.
- **Para QKernels e Clássicos ($S=1$):** `roc_auc_std_seeds` e `seed_variance_share` são explicitamente **`NaN` (`N/A`)** — **jamais `0.0`** — e $\sigma_{\text{total}} = \sigma_{\text{fold}}$.

### 4.4. Baselines Clássicos Calibrados (3 Modelos)

Avaliados com 3-fold CV interno aninhado sobre ROC-AUC e `class_weight="balanced"`:
1. `classical_logreg`: `LogisticRegression(max_iter=1000)`, $C \in \{0{,}01, 0{,}1, 1{,}0, 10{,}0, 100{,}0\}$.
2. `classical_rbf_svm`: `SVC(kernel="rbf")`, $C \in \{0{,}1, 1{,}0, 10{,}0, 100{,}0\}$, $\gamma \in \{\text{"scale"}, 0{,}01, 0{,}1, 1{,}0\}$.
3. `classical_rf`: `RandomForestClassifier(n_estimators=200)`, `max_depth` $\in \{3, 6, \text{None}\}$, `min_samples_leaf` $\in \{1, 5\}$.

---

## 5. Meta-Features ($\mathbf{m}_D$) e Descritores de Circuito ($\mathbf{c}_i$)

### 5.1. Conjuntos de Meta-Features (Ablação A / B / C / D — Pipeline Pré-PCA)

Extraídas exclusivamente sobre os 5 conjuntos de treino externos utilizando **`MetaFeatureTransformPipeline` (pré-PCA, preservando correlações e posto efetivo originais)** e agregadas por média entre as 5 partições (com desvio padrão entre folds auditado). Em tempo de inferência sobre um novo problema dado $D_{\text{support}}$, aplica-se o **exato mesmo procedimento de média em 5 partições estratificadas de 80% de $D_{\text{support}}$**.

| Conjunto | Composição Exata | Papel Científico |
|---|---|---|
| **Set A** | `problexity` (`ComplexityCalculator`, 22 métricas) | Referência padrão da literatura |
| **Set B** | **Set A** + os **10 descritores estatísticos/informacionais** definidos abaixo | Extensão parcimoniosa de distribuição/dependência |
| **Set C** | `pymfe.MFE(groups=["general", "statistical", "info-theory", "complexity"], summary=["mean", "sd"], random_state=fold_seed)` + auditoria de sobreposição com Set A + filtragem/seleção dentro dos folds | Avaliação ampla da `PyMFE` |
| **Set D** *(diagnóstico)* | **Set B** + `pymfe.MFE(groups=["landmarking"], features=["one_nn", "naive_bayes", "linear_discr", "best_node"], summary=["mean", "sd"], score="balanced-accuracy", num_cv_folds=5, shuffle_cv_folds=True, lm_sample_frac=1.0, random_state=fold_seed)` *(nota: o 5-fold CV interno do `PyMFE` opera sobre a matriz padronizada pré-PCA do suporte de treino como descritor fixo, sem nunca tocar dados de teste externos)* | Separa meta-features intrínsecas de *landmarking* clássico |

#### Definição Exata dos 10 Descritores do Set B (sobre $(X_{\text{tr,prePCA,std}}, y_{\text{tr}})$)

1. `n_features_model`: $d_{\text{target}} \in \{4, 8\}$ (dimensionalidade efetivamente fornecida aos modelos, evitando extrapolação OOD em `Ridge` nos datasets externos de até 57 colunas; `n_features_raw` $= d_{\text{orig}}$ e `pca_var_explained` são registrados como metadados diagnósticos no manifesto).
2. `log_n_over_d_model`: $\ln(N_{\text{tr}} / d_{\text{target}})$ (colinear com $d_{\text{target}}$ nos sintéticos de $N$ fixo; informativo nos externos onde $N_{\text{tr}}$ varia).
3. `minority_class_ratio`: $\min(N_{\text{tr},0}, N_{\text{tr},1}) / N_{\text{tr}} \in (0, 0{,}5]$ (sobre os rótulos observados).
4. `mean_feature_entropy`: média em $j \in \{1..d_{\text{pre}}\}$ de $H(X_j) = -\sum_{b=1}^{B} p_{j,b} \ln p_{j,b}$ (*nats*), com $B = \lceil \log_2(N_{\text{tr}}) \rceil + 1$ bins equidistantes (Sturges) sobre a matriz padronizada pré-PCA.
5. `mean_mutual_info_target`: média de `mutual_info_classif(X_tr_prePCA_std, y_tr, n_neighbors=5, random_state=fold_seed)` (*nats*).
6. `max_mutual_info_target`: máximo da estimativa acima.
7. `mean_abs_feature_corr`: média de $|r_{jk}|$ (Pearson) sobre $j < k$ na matriz pré-PCA.
8. `max_abs_feature_corr`: máximo de $|r_{jk}|$ sobre $j < k$ na matriz pré-PCA.
9. `mean_excess_kurtosis`: média de `scipy.stats.kurtosis(X_tr_prePCA_std, axis=0, fisher=True, bias=False)`.
10. `pca_effective_rank_ratio`: $\frac{1}{d_{\text{pre}}}\exp(-\sum_{\lambda_k > 0} p_k \ln p_k)$ com $p_k = \lambda_k / \sum_m \lambda_m$ sobre autovalores da matriz de correlação de $X_{\text{tr,prePCA,std}}$ (Roy & Vetterli, 2007).

### 5.2. Descritores Estruturais das Configurações Quânticas ($\mathbf{c}_i$)

Extraídos do circuito PennyLane compilado em `{RX, RY, RZ, H, CNOT}` (incluindo decomposição de `MottonenStatePreparation` para `amplitude`):

- **Categóricos (`c_i_cat`, via One-Hot):**
  - `paradigm` $\in \{\text{fqk}, \text{pqk}, \text{vqc\_std}, \text{vqc\_reup}\}$;
  - `encoding_family` $\in \{\text{angle\_ry}, \text{zz\_iqp}, \text{amplitude}\}$;
  - `encoding_entanglement_topology` $\in \{\text{none}, \text{ring}, \text{generic\_state\_prep}\}$;
  - `ansatz_entanglement_topology` $\in \{\text{none}, \text{linear}, \text{ring}\}$ (`"none"` para Quantum Kernels e VQCs `Product`; ex.: `vqc_std_amp_he` recebe `(generic_state_prep, linear)`);
  - Flags binárias: `is_kernel`, `is_projected_kernel`, `uses_reuploading`, `has_entanglement`.
- **Numéricos estruturais (`c_i_num`):**
  - Recursos e camadas: `n_qubits`, `qubits_per_feature`, `n_data_layers`;
  - Decomposição de parâmetros treináveis: `n_ansatz_params`, `n_encoding_params`, `n_classical_readout_params`, `n_trainable_params_total`;
  - Custo separado: `encoding_depth`, `encoding_1q_gates`, `encoding_2q_gates`, `ansatz_depth`, `ansatz_1q_gates`, `ansatz_2q_gates`, `total_depth`, `total_1q_gates`, `total_2q_gates`, `two_qubit_gate_ratio`.

---

## 6. Meta-Learning, Grades de Hiperparâmetros e Inferência Estatística

### 6.1. Formulação, Grades Fixas e Ablações

- **Alvo Principal v1 (Opção B):** $f_\mu(\mathbf{m}_D, \mathbf{c}_i) \to \hat{\mu}_{D,i}$; estabilidade $(\sigma_{\text{fold}}, \sigma_{\text{seed}})$ como diagnóstico empírico (Opção A com segundo regressor $f_\sigma$ marcada como extensão opcional separada).
- **Baselines Obrigatórios:** `Oracle`, `Random` (valor esperado analítico), `SingleBestSolver`, `MetaKNN` ($k \in \{3, 5, 7\}$, distância cosseno/euclidiana padronizada sobre $\mathbf{m}_D$).
- **Grades Fixas dos 4 Meta-Regressores (selecionados no loop interno minimizando *mean Recommendation Regret*):**
  1. **`HistGradientBoostingRegressor` (Modelo Primário Pré-Especificado para `H1`):** `max_iter` $\in \{100, 200\}$, `learning_rate` $\in \{0{,}03, 0{,}10\}$, `max_depth` $\in \{3, 6\}$, `min_samples_leaf` $\in \{5, 15\}$, `l2_regularization` $\in \{0{,}0, 1{,}0, 10{,}0\}$.
  2. **`Ridge` (formulação única fechada — sem alternativa solta):** `StandardScaler` sobre $\mathbf{m}_D$ e $\mathbf{c}_{i,\text{num}}$, construção explícita dos termos de interação $\mathbf{m}_D \otimes \mathbf{c}_i$ concatenados a $[\mathbf{m}_D, \mathbf{c}_i]$, seguido de `Ridge` com `alpha` $\in \{10^{-2}, 10^{-1}, 1{,}0, 10{,}0, 10^2, 10^3\}$.
  3. **`RandomForestRegressor`:** `n_estimators = 300`, `max_depth` $\in \{4, 8, \text{None}\}$, `min_samples_leaf` $\in \{1, 3, 5\}$, `max_features` $\in \{\text{"sqrt"}, 0{,}5, 1{,}0\}$.
  4. **`ExtraTreesRegressor`:** mesma grade do `RandomForestRegressor`.
- **Ablação de $\mathbf{c}_i$ (`H2`):**
  - **Teste estritamente pareado de $\mathbf{c}_i$ (mesmo algoritmo regressor conjunto — `HistGradientBoostingRegressor` e `Ridge`):** `Ablation-1` ($[\mathbf{m}_D, \text{one-hot}(\text{config\_id})]$) vs. `Ablation-2` ($[\mathbf{m}_D, \mathbf{c}_{i,\text{cat}}]$) vs. `Ablation-3` ($[\mathbf{m}_D, \mathbf{c}_{i,\text{cat}}, \mathbf{c}_{i,\text{num}}]$).
  - **Baseline de formulação (compartilhamento de parâmetros):** `Ablation-0` (*Multi-Output*: 12 regressores independentes $g_i(\mathbf{m}_D) \to \mu_{D,i}$), reportado separadamente sem ser tratado como teste isolado de $\mathbf{c}_i$.

### 6.2. Fórmulas das Métricas de Recomendação, Desempate e Inferência

Seja $\hat{\boldsymbol{\mu}}_D$ o vetor de desempenhos previstos para as 12 configurações quânticas no dataset $D$, e $C^* = \arg\max_i \mu_{D,i}$:

- **Regra determinística de desempate na ordenação prevista:** quando $|\hat{\mu}_{D,i} - \hat{\mu}_{D,j}| < 10^{-12}$, prefere-se: (1) menor `total_2q_gates`; (2) menor `total_depth`; (3) ordem lexicográfica de `config_id`.
- **Recommendation Regret (Métrica Primária):** $\operatorname{Regret}(D) = \mu_{D, C^*} - \mu_{D, \hat{C}_1} \ge 0$.
- **Normalized Regret:**
  $$\operatorname{NormRegret}(D) = \begin{cases} \dfrac{\mu_{D, C^*} - \mu_{D, \hat{C}_1}}{\mu_{D, C^*} - \min_i \mu_{D,i}}, & \text{se } \mu_{D, C^*} - \min_i \mu_{D,i} > 10^{-6} \\ 0{,}0, & \text{caso contrário} \end{cases}$$
- **Top-$k$ Hit Rate ($\epsilon$-tolerante, $k \in \{1, 3\}$, $\epsilon = 0{,}01$):**
  $$\operatorname{Hit@}k_\epsilon(D) = \mathbb{I}\!\left[\max_{c \in \hat{C}_{1:k}} \mu_{D, c} \ge \mu_{D, C^*} - \epsilon\right]$$
  *(Se múltiplas configurações estão dentro da tolerância $\epsilon$ do Oracle, recomendar qualquer uma delas conta como acerto.)*
- **Correlação de Ranking:** Kendall $\tau_b$ e Spearman $\rho$ entre $\hat{\boldsymbol{\mu}}_D$ e $\boldsymbol{\mu}_D$.
- **Validação e Inferência Conservadora ($n = 12$ Famílias):**
  - *Nested Leave-One-Family-Out CV* (12 folds externos; `GroupKFold(n_splits=5)` interno minimizando *mean Recommendation Regret*).
  - Como os 12 folds LOFO compartilham 10/11 dos dados de treino entre si, **tanto o *bootstrap* agrupado por família (10.000 reamostragens) quanto o teste pareado de Wilcoxon** herdam correlação de treinamento e têm poder limitado em $n = 12$. Portanto, reportam-se em conjunto: (i) diferença média/mediana de *regret* agregada por família ($n=12$) e tabela completa por família individual, (ii) ICs de 95% via *bootstrap* agrupado por família como medida descritiva de dispersão, e (iii) Wilcoxon pareado *one-sided* com correção de Holm-Bonferroni (2 comparações primárias para `HistGradientBoostingRegressor`; 8 comparações na análise secundária) como evidência complementar conservadora. Os 12 datasets externos são avaliados em modo **exploratório** (*zero-shot* + LODO-CV), reportando separadamente o total (12) e o recorte estritamente observacional (11).

---

## 7. Plano Incremental de Execução e Contagem Exata de Avaliações

| Fase | Escopo Exato | Gate de Aprovação |
|---|---|---|
| **Fase 0A — Calibração Isolada & Piloto de Profiling** | 1. Calibração de $\sigma_f$ com `calibration_seed != master_seed` nos 3 clássicos (`P1, P3, P7`).<br>2. Piloto com 4 famílias (`F01`, `F04`, `F07`, `F08`) × **4 perfis (`P1_base_d4`, `P2_base_d8`, `P3_feat_noise_d4`, `P7_hard_d8`) = 16 datasets piloto**; subconjunto com os modelos mais custosos (`fqk_zz_iqp`, `pqk_zz_iqp`, `fqk_amplitude`, `pqk_amplitude`, `vqc_reup_ry_strong`, `vqc_std_amp_he` + 3 clássicos); 5 folds × **3 seeds nos VQCs** (protocolo simétrico de 2 passos). | Congelamento dos $\sigma_f$; medição empírica de tempo por fold ($d=4$ vs. $d=8$) e `peak_rss_mb` por worker; dimensionamento baseado em dados de `--kernel-workers` e `--vqc-workers`; auditoria de gradientes (inclusive `vqc_std_amp_he`) e convergência; 100% dos testes de *no-leakage* e determinismo passando. |
| **Fase 0B — Decisão de Infraestrutura** | Projeção fundamentada do custo total das Fases 1 e 2 com base nas medições reais da Fase 0A. | Decisão objetiva entre execução local (24 núcleos / 15 GiB RAM) ou migração das execuções pesadas para o cluster da faculdade com os mesmos checkpoints retomáveis. |
| **Fase 1 — Benchmark Sintético Completo** | 84 datasets × $[(6 \times 5 \times 3)_{\text{VQC}} + (6 \times 5)_{\text{Kernel}} + (3 \times 5)_{\text{Clássico}}] = \mathbf{11.340}$ execuções externas (7.560 treinos VQC em 2 passos + 2.520 avaliações QKernel com 12/48 fits internos de SVM por fold + 1.260 clássicos). | Cobertura 100% fatorial com `status == "ok"` (zero falhas silenciosas); `predictions.parquet` e `splits_manifest.json` validados. |
| **Fase 2 — Benchmark Real Externo** | 12 datasets reais limpos × $[(6 \times 5 \times 3)_{\text{VQC}} + (6 \times 5)_{\text{Kernel}} + (3 \times 5)_{\text{Clássico}}] = \mathbf{1.620}$ execuções externas principais + 2 variantes de sensibilidade (`sens_1`, `sens_2`) nos 3 maiores datasets. | Manifesto SHA-256 + versão/licença travados; variância PCA e limpeza de `Pima` auditadas; cobertura 100% fatorial. |
| **Fase 3 — Meta-Learning, Ablações e Relatório** | Sets A/B/C/D × Ablações 0–3 de $\mathbf{c}_i$ × LOFO-CV × Zero-Shot Real × Fronteira de Pareto × Veredito explícito de `H1`–`H5`. | Relatório reprodutível com tabelas por família, figuras, intervalos de *bootstrap* e testes complementares. |
