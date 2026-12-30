<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 200 of 224 · parte 200 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_199.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_201.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OChaoEOConfinamento` · v421 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OChaoEOConfinamento.lean)

> # O chão e o confinamento: as duas contenções juntas dão o nome mínimo
>
> Leitura [ONTO]: um Hamiltoniano ilimitado inferiormente tem toda a energia disponível. Parece
> poder, e é o contrário: sem chão não há vácuo. O chão é a contenção. O nome `φ_min` só existe
> porque há chão.
>
> Sobre a Mathlib. Um espectro de linhas (um Hamiltoniano com base própria, a forma do teorema
> espectral com espectro pontual) é dado pelas energias `E : ℕ → ℝ` das linhas. Três contenções e o
> nome:
>
> * `TemChao E`: há `E₀` com `E₀ ≤ E n` para toda linha (o chão);
> * `Discreto E`: toda janela `|E| ≤ R` tem só um número finito de linhas (multiplicidade finita,
>   nenhuma acumulação a energia finita);
> * `Confinado E`: abaixo de toda energia `R` há só um número finito de linhas;
> * `TemNomeMinimo E`: o chão é alcançado por uma linha (o vácuo `φ_min`).
>
> Teoremas:
>
> * ★★★ `o_confinamento_e_chao_e_discreto`: `Confinado E ↔ TemChao E ∧ Discreto E`. O confinamento
>   são as duas contenções juntas.
> * ★★★ `o_confinamento_da_o_nome`: confinado ⇒ há `φ_min` (o mínimo é alcançado), e a linha do
>   nome tem multiplicidade finita (`o_nome_tem_multiplicidade_finita`).
> * ★★★ PAREDE 1, `o_chao_nao_da_o_discreto`: `E n = 1/(n+1)` tem chão (`0`), mas não é discreto
>   (infinitas linhas em `[0, 1]`), o chão é aproximado (`E n < ε`) e não é alcançado: não há
>   `φ_min`. O chão sozinho não dá o nome.
> * ★★★ PAREDE 2, `o_discreto_nao_pede_chao`: `E n = −n` é discreto (linhas isoladas, espaçamento
>   ≥ 1), mas não tem chão nem `φ_min`. Sem chão pode haver linhas isoladas; o que não há é vácuo.
> * ★★★★ `o_nome_pede_as_duas_contencoes`: a equivalência, o nome sob confinamento, e um espectro sem
>   nome com cada contenção sozinha.
> * ★★ `em_dimensao_finita_ha_chao_e_nome`: em dimensão finita não nula, todo Hamiltoniano
>   autoadjunto tem chão alcançado por um autovetor.
>
> A partícula livre, na representação de momento `H = p²` sobre `ℝ → ℂ`:
>
> * `a_particula_livre_tem_chao`: `∫ p² |f p|² ≥ 0` para toda `f` (o chão `0`);
> * ★★★ `o_chao_livre_e_aproximado`: para todo `ε > 0` há `f` de massa positiva com energia
>   `< ε · massa` (o chão `0` é o ínfimo);
> * ★★★ `a_particula_livre_nao_tem_linha`: para todo `λ ∈ ℂ`, se `p² f = λ f` quase sempre então
>   `f = 0` quase sempre. Nenhuma linha, nem no chão.
> * ★★★★ `a_particula_livre_tem_chao_e_nao_tem_nome`: as três juntas: há chão e não há linha alguma.
>
> O chão é condição e não basta; o confinamento (chão e discreto) basta para o nome.
>
> [OPEN]: operadores não limitados com domínio e o teorema espectral em dimensão infinita (o modelo
> de linhas é a forma diagonal; a partícula livre é tipada na representação de momento, sem a
> transformada de Fourier); o critério de Rellich e Molchanov (`V → ∞` e resolvente compacto) não é
> tocado. A fronteira não é tocada: [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.OChaoEOConfinamento.TemChao`

> O CHÃO: as energias das linhas têm cota inferior.

```lean
def TemChao (E : ℕ → ℝ) : Prop := ∃ E₀ : ℝ, ∀ n, E₀ ≤ E n
```

**def** `TGLExt.OChaoEOConfinamento.Discreto`

> O DISCRETO: toda janela de energia `|E| ≤ R` tem só um número finito de linhas.

```lean
def Discreto (E : ℕ → ℝ) : Prop := ∀ R : ℝ, {n | |E n| ≤ R}.Finite
```

**def** `TGLExt.OChaoEOConfinamento.Confinado`

> O CONFINAMENTO: abaixo de toda energia há só um número finito de linhas.

```lean
def Confinado (E : ℕ → ℝ) : Prop := ∀ R : ℝ, {n | E n ≤ R}.Finite
```

**def** `TGLExt.OChaoEOConfinamento.TemNomeMinimo`

> O NOME MÍNIMO: o chão é alcançado por uma linha (o vácuo `φ_min`).

```lean
def TemNomeMinimo (E : ℕ → ℝ) : Prop := ∃ n₀, ∀ n, E n₀ ≤ E n
```

**theorem** `TGLExt.OChaoEOConfinamento.o_confinamento_da_o_nome` (proof elided · prova elidida)

> ★★★ O CONFINAMENTO DÁ O NOME: abaixo de `E 0` há só finitas linhas, e a de menor energia
>     entre elas é o vácuo.

```lean
theorem o_confinamento_da_o_nome {E : ℕ → ℝ} (h : Confinado E) : TemNomeMinimo E := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_confinamento_da_o_chao` (proof elided · prova elidida)

> O confinamento dá o chão.

```lean
theorem o_confinamento_da_o_chao {E : ℕ → ℝ} (h : Confinado E) : TemChao E := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_confinamento_da_o_discreto` (proof elided · prova elidida)

> O confinamento dá o discreto.

```lean
theorem o_confinamento_da_o_discreto {E : ℕ → ℝ} (h : Confinado E) : Discreto E := …
```

**theorem** `TGLExt.OChaoEOConfinamento.chao_e_discreto_dao_o_confinamento` (proof elided · prova elidida)

> O chão e o discreto juntos dão o confinamento.

```lean
theorem chao_e_discreto_dao_o_confinamento {E : ℕ → ℝ} (hc : TemChao E) (hd : Discreto E) :
    Confinado E := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_confinamento_e_chao_e_discreto` (proof elided · prova elidida)

> ★★★ O CONFINAMENTO SÃO AS DUAS CONTENÇÕES: confinado ⇔ chão e discreto.

```lean
theorem o_confinamento_e_chao_e_discreto (E : ℕ → ℝ) :
    Confinado E ↔ TemChao E ∧ Discreto E := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_nome_tem_multiplicidade_finita` (proof elided · prova elidida)

> A linha do nome tem multiplicidade finita: só finitas linhas têm a energia do vácuo.

```lean
theorem o_nome_tem_multiplicidade_finita {E : ℕ → ℝ} (h : Confinado E) (n₀ : ℕ) :
    {n | E n = E n₀}.Finite := …
```

**def** `TGLExt.OChaoEOConfinamento.espalhado`

> As energias `1/(n+1)`: chão `0`, acumulação no chão.

```lean
noncomputable def espalhado (n : ℕ) : ℝ := 1 / ((n : ℝ) + 1)
```

**theorem** `TGLExt.OChaoEOConfinamento.espalhado_pos` (proof elided · prova elidida)

```lean
theorem espalhado_pos (n : ℕ) : 0 < espalhado n := …
```

**theorem** `TGLExt.OChaoEOConfinamento.espalhado_le_um` (proof elided · prova elidida)

```lean
theorem espalhado_le_um (n : ℕ) : espalhado n ≤ 1 := …
```

**theorem** `TGLExt.OChaoEOConfinamento.espalhado_desce` (proof elided · prova elidida)

```lean
theorem espalhado_desce (n : ℕ) : espalhado (n + 1) < espalhado n := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_chao_nao_da_o_discreto` (proof elided · prova elidida)

> ★★★ PAREDE: O CHÃO NÃO DÁ O DISCRETO. `E n = 1/(n+1)` tem chão, não é discreto, o chão é
>     aproximado por linhas e não é alcançado: sem `φ_min`.

```lean
theorem o_chao_nao_da_o_discreto :
    TemChao espalhado ∧ ¬ Discreto espalhado ∧ ¬ TemNomeMinimo espalhado ∧
      (∀ ε : ℝ, 0 < ε → ∃ n, espalhado n < ε) := …
```

**def** `TGLExt.OChaoEOConfinamento.semChao`

> As energias `−n`: discretas, sem chão.

```lean
def semChao (n : ℕ) : ℝ := -(n : ℝ)
```

**theorem** `TGLExt.OChaoEOConfinamento.o_discreto_nao_pede_chao` (proof elided · prova elidida)

> ★★★ PAREDE: O DISCRETO NÃO PEDE CHÃO. `E n = −n` é discreto, as linhas são isoladas
>     (espaçamento ≥ 1), e não há chão nem `φ_min`.

```lean
theorem o_discreto_nao_pede_chao :
    Discreto semChao ∧ ¬ TemChao semChao ∧ ¬ TemNomeMinimo semChao ∧
      (∀ n m : ℕ, n ≠ m → 1 ≤ |semChao n - semChao m|) := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_nome_pede_as_duas_contencoes` (proof elided · prova elidida)

> ★★★★ AS DUAS CONTENÇÕES E O NOME MÍNIMO: confinado ⇔ chão e discreto, o confinado tem nome, e há
>     espectro só com chão, e espectro só discreto, sem nome.

```lean
theorem o_nome_pede_as_duas_contencoes :
    (∀ E : ℕ → ℝ, Confinado E ↔ TemChao E ∧ Discreto E) ∧
      (∀ E : ℕ → ℝ, Confinado E → TemNomeMinimo E) ∧
      (∃ E : ℕ → ℝ, TemChao E ∧ ¬ Discreto E ∧ ¬ TemNomeMinimo E) ∧
      (∃ E : ℕ → ℝ, Discreto E ∧ ¬ TemChao E ∧ ¬ TemNomeMinimo E) := …
```

**theorem** `TGLExt.OChaoEOConfinamento.em_dimensao_finita_ha_chao_e_nome` (proof elided · prova elidida)

> ★★ EM DIMENSÃO FINITA HÁ CHÃO E NOME: todo Hamiltoniano autoadjunto tem uma menor energia,
>     alcançada por um autovetor não nulo.

```lean
theorem em_dimensao_finita_ha_chao_e_nome {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    {A : Matrix ι ι ℂ} (hA : A.IsHermitian) :
    ∃ i, (∀ j, hA.eigenvalues i ≤ hA.eigenvalues j) ∧
      A.mulVec ⇑(hA.eigenvectorBasis i) = (hA.eigenvalues i) • ⇑(hA.eigenvectorBasis i) ∧
      hA.eigenvectorBasis i ≠ 0 := …
```

**def** `TGLExt.OChaoEOConfinamento.energiaLivre`

> A energia da partícula livre na representação de momento: `∫ p² |f p|²`.

```lean
noncomputable def energiaLivre (f : ℝ → ℂ) : ℝ := ∫ p, p ^ 2 * ‖f p‖ ^ 2
```

**def** `TGLExt.OChaoEOConfinamento.massa`

> A massa (norma ao quadrado) de `f`.

```lean
noncomputable def massa (f : ℝ → ℂ) : ℝ := ∫ p, ‖f p‖ ^ 2
```

**theorem** `TGLExt.OChaoEOConfinamento.a_particula_livre_tem_chao` (proof elided · prova elidida)

> A partícula livre tem chão: a energia nunca é negativa.

```lean
theorem a_particula_livre_tem_chao (f : ℝ → ℂ) : 0 ≤ energiaLivre f := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_nivel_e_finito` (proof elided · prova elidida)

> Um nível de energia da partícula livre tem no máximo dois momentos (`±p`).

```lean
theorem o_nivel_e_finito (lam : ℂ) : {p : ℝ | ((p : ℂ)) ^ 2 = lam}.Finite := …
```

**theorem** `TGLExt.OChaoEOConfinamento.a_particula_livre_nao_tem_linha` (proof elided · prova elidida)

> ★★★ A PARTÍCULA LIVRE NÃO TEM LINHA: para todo `λ`, se `p² f = λ f` quase sempre então
>     `f = 0` quase sempre. Não há estado ligado em energia nenhuma, nem no chão.

```lean
theorem a_particula_livre_nao_tem_linha (lam : ℂ) (f : ℝ → ℂ)
    (hf : ∀ᵐ p ∂volume, (((p : ℝ) : ℂ)) ^ 2 * f p = lam * f p) : f =ᵐ[volume] 0 := …
```

**theorem** `TGLExt.OChaoEOConfinamento.o_chao_livre_e_aproximado` (proof elided · prova elidida)

> ★★★ O CHÃO LIVRE É APROXIMADO: para todo `ε > 0` há um estado de massa positiva com energia
>     menor que `ε` vezes a massa. O ínfimo é `0`.

```lean
theorem o_chao_livre_e_aproximado (ε : ℝ) (hε : 0 < ε) :
    ∃ f : ℝ → ℂ, 0 < massa f ∧ energiaLivre f < ε * massa f := …
```

**theorem** `TGLExt.OChaoEOConfinamento.a_particula_livre_tem_chao_e_nao_tem_nome` (proof elided · prova elidida)

> ★★★★ A PARTÍCULA LIVRE TEM CHÃO E NÃO TEM NOME: energia nunca negativa, chão `0` aproximado,
>     e nenhuma linha em energia nenhuma. O chão existe e a linha não.

```lean
theorem a_particula_livre_tem_chao_e_nao_tem_nome :
    (∀ f : ℝ → ℂ, 0 ≤ energiaLivre f) ∧
      (∀ ε : ℝ, 0 < ε → ∃ f : ℝ → ℂ, 0 < massa f ∧ energiaLivre f < ε * massa f) ∧
      (∀ (lam : ℂ) (f : ℝ → ℂ), (∀ᵐ p ∂volume, (((p : ℝ) : ℂ)) ^ 2 * f p = lam * f p) →
        f =ᵐ[volume] 0) := …
```

### `TGLExt.OClausiusLocalEALeiNoPonto` · v421 · 35 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OClausiusLocalEALeiNoPonto.lean)

> # O Clausius local é a lei de campo no ponto
>
> Caso curvo da ponte com Einstein. Sobre `ACinematicaDoAtlasCurvo` e `LiganteLeiCampoCurvoTestemunha`.
> Em `ACinematicaDoAtlasCurvo.namedAtlasH3_da_covariancia_local`, a H3 nomeada no atlas curvo segue de
> duas hipóteses: a covariância local do predicado de Clausius sob a ação do grupo das cunhas,
> transportada pela moldura do registro em cada ponto, e a H3 nas duas direções nulas de base de cada
> ponto. Este módulo caracteriza a primeira hipótese e o par. Onde se usa o balanço nulo, as cartas são
> abertas.
>
> 1. Em cada tela `(i, x, d)` do atlas, o predicado de Clausius (a lei de área da H3) equivale ao
>    balanço nulo `η·Ric(d, d) = 2π·T(d, d)`, isto é, a `Q(d, d) = 0` para o tensor
>    `Q = η·Ric − 2π·T` do ponto (`clausius_na_tela_sse_balanco`).
> 2. A covariância local é tudo ou nada em cada ponto: ela vale se e só se, em cada ponto, o balanço
>    vale em toda direção nula do ponto ou não vale em nenhuma (`a_covariancia_local_sse_tudo_ou_nada`).
> 3. Valer em toda direção nula do ponto é a lei de campo no ponto: `Q = c·g` para algum número `c`
>    (`tudo_no_ponto_sse_lei_no_ponto`, pela rigidez do cone nulo). Logo a covariância local é, ponto a
>    ponto, a lei de campo ou a recusa de Clausius em toda direção
>    (`a_covariancia_local_e_a_lei_no_ponto`).
> 4. As duas hipóteses de `ACinematicaDoAtlasCurvo`, juntas, são exatamente a H3 nomeada
>    (`as_duas_hipoteses_sao_a_h3`), e a H3 nomeada é exatamente a lei de campo em todo ponto
>    (`a_h3_nomeada_sse_a_lei_no_ponto`); com `η ≠ 0`, a fonte conservada e o domínio aberto e conexo, a lei
>    em todo ponto é Einstein com uma constante cosmológica na carta, e de volta
>    (`a_lei_no_ponto_sse_einstein`); com `η ≠ 0`, no atlas suave selecionado e conexo, de cartas abertas
>    e conexas e fonte conservada, a H3 nomeada é Einstein com uma única constante, e de volta
>    (`a_h3_nomeada_sse_a_lei_de_campo_global`).
>    O vácuo plano é uma solução global (`o_vacuo_plano_e_solucao_global`).
> 5. Parede (`o_feixe_de_luz`): um feixe de luz (poeira nula `T = k ⊗ k`, `k = (1, −1, 0, 0)`) no
>    espaço plano, com a métrica do vácuo e a fonte conservada. Clausius vale em todo ponto na direção
>    do próprio feixe e falha em todo ponto na direção `(1, 0, 1, 0)`; a covariância local, a H3 nomeada
>    e a lei de campo falham. A métrica é a do vácuo, onde as
>    três valem: a covariância local não é consequência da métrica; depende da fonte.
>
> Estatuto: [REAL] o compilado. O que está provado são equivalências: a covariância local é, em cada
> ponto, a lei de campo no ponto (com `η ≠ 0`, Einstein com o termo em `g` livre no ponto) ou a falha do
> balanço em toda direção nula do ponto; junto com a H3 nas direções de base, é a lei de campo em todo
> ponto. [OPEN]: a covariância local do predicado de Clausius; a dinâmica do caso curvo (uma rede de
> cunhas num espaço-tempo curvo, com Bisognano–Wichmann e KMS); a solução global da lei de campo
> fora da classe homogênea e isotrópica (o vácuo plano é o caso triv …

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tq_smul_sub_smul` (proof elided · prova elidida)

```lean
theorem tq_smul_sub_smul (a b : ℝ) (A B : Tensor4) (v : Coordinate4) :
    tensorQuad (a • A - b • B) v = a * tensorQuad A v - b * tensorQuad B v := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tq_smul_vetor` (proof elided · prova elidida)

```lean
theorem tq_smul_vetor (A : Tensor4) (c : ℝ) (v : Coordinate4) :
    tensorQuad A (c • v) = c * c * tensorQuad A v := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tq_smul_tensor` (proof elided · prova elidida)

```lean
theorem tq_smul_tensor (A : Tensor4) (c : ℝ) (v : Coordinate4) :
    tensorQuad (c • A) v = c * tensorQuad A v := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tq_zero_vetor` (proof elided · prova elidida)

```lean
theorem tq_zero_vetor (A : Tensor4) : tensorQuad A 0 = 0 := …
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.balancoNulo`

> O tensor do balanço de Clausius num ponto: `Q = η·Ric − 2π·T`.

```lean
def balancoNulo {U : Set Coordinate4} (eta : ℝ) (R : GravitationalResponseRecord U)
    (x : Coordinate4) : Tensor4 :=
  eta • coordinateRicci (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) x -
    (2 * Real.pi) • recordSource R x
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.clausius_na_tela_sse_balanco'` (proof elided · prova elidida)

> [KERNEL] ★★ CLAUSIUS NUMA TELA É O BALANÇO NULO: na tela `(i, x, d)` do atlas, o predicado de
>     Clausius da H3 nomeada vale se e só se `Q(d, d) = 0`, com `Q = η·Ric − 2π·T` no ponto `x`.

```lean
theorem clausius_na_tela_sse_balanco' (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i)))
    (i : ι) (x : Coordinate4) (hx : x ∈ U i) (d : Coordinate4) (hv : d ≠ 0)
    (hn : tensorQuad (recordMetric (R i) x) d = 0) :
    H3Pred eta U R screens ⟨(i, x, d), hx, hv, hn⟩ ↔
      tensorQuad (balancoNulo eta (R i) x) d = 0 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.clausius_na_tela_sse_balanco` (proof elided · prova elidida)

> [KERNEL] ★★ A mesma equivalência, para toda tela `p` do índice da H3.

```lean
theorem clausius_na_tela_sse_balanco (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) (p : H3Index U R) :
    H3Pred eta U R screens p ↔ tensorQuad (balancoNulo eta (R p.1.1) p.1.2.1) p.1.2.2 = 0 := …
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.CovarianciaLocal`

> A hipótese de `ACinematicaDoAtlasCurvo.namedAtlasH3_da_covariancia_local`: o predicado de Clausius
>     é covariante sob a ação local do grupo das cunhas, transportada pela moldura do registro.

```lean
def CovarianciaLocal (eta : ℝ) (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) : Prop :=
  ∀ (f : ι → Coordinate4 → generatedLorentz) (w : H3Index U R),
    H3Pred eta U R screens w → H3Pred eta U R screens (f • w)
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.TudoOuNada`

> Tudo ou nada no ponto `x`: o balanço vale em toda direção nula de `x`, ou em nenhuma.

```lean
def TudoOuNada {U : Set Coordinate4} (eta : ℝ) (R : GravitationalResponseRecord U)
    (x : Coordinate4) : Prop :=
  (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
      tensorQuad (balancoNulo eta R x) d = 0) ∨
    (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
      tensorQuad (balancoNulo eta R x) d ≠ 0)
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.inv_mulVec_lorentz` (proof elided · prova elidida)

```lean
theorem inv_mulVec_lorentz (L : LorentzGrp) (v : Fin 4 → ℝ) :
    (L⁻¹).val *ᵥ (L.val *ᵥ v) = v := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.transporte_entre_nulas` (proof elided · prova elidida)

> [KERNEL] ★★ DUAS DIREÇÕES NULAS DO MESMO PONTO DIFEREM PELO GRUPO DAS CUNHAS, A MENOS DO SINAL:
>     se `e` é inversível e `d₀` e `d` são nulas e não nulas para `eᵀ η e`, então `d = σ·e⁻¹ L e d₀` com `L` no grupo das
>     cunhas e `σ = ±1`.

```lean
theorem transporte_entre_nulas (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (d₀ d : Coordinate4) (h0ne : d₀ ≠ 0) (h0 : tensorQuad (eᵀ * eta4 * e) d₀ = 0)
    (hne : d ≠ 0) (h : tensorQuad (eᵀ * eta4 * e) d = 0) :
    ∃ L : LorentzGrp, L ∈ generatedLorentz ∧ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      d = σ • (e⁻¹ *ᵥ (L.val *ᵥ (e *ᵥ d₀))) := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.covariancia_no_vetor` (proof elided · prova elidida)

> A covariância local, lida no vetor: o balanço passa de `d` a `e⁻¹ L e d`.

```lean
theorem covariancia_no_vetor {eta : ℝ} {U : ι → Set Coordinate4} (hopenU : ∀ i, IsOpen (U i))
    {R : ∀ i, GravitationalResponseRecord (U i)}
    {screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))}
    (hcov : CovarianciaLocal eta U R screens) (i : ι) (x : Coordinate4) (hx : x ∈ U i)
    (L : LorentzGrp) (hL : L ∈ generatedLorentz) (d : Coordinate4) (hv : d ≠ 0)
    (hn : tensorQuad (recordMetric (R i) x) d = 0)
    (hB : tensorQuad (balancoNulo eta (R i) x) d = 0) :
    tensorQuad (balancoNulo eta (R i) x)
      ((moldura (R i) x)⁻¹ *ᵥ (L.val *ᵥ (moldura (R i) x *ᵥ d))) = 0 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.a_covariancia_local_sse_tudo_ou_nada` (proof elided · prova elidida)

> [KERNEL] ★★★ A COVARIÂNCIA LOCAL É TUDO OU NADA: o predicado de Clausius é covariante sob a ação
>     local do grupo das cunhas se e só se, em cada ponto de cada carta, o balanço nulo vale em toda
>     direção nula do ponto ou não vale em nenhuma.

```lean
theorem a_covariancia_local_sse_tudo_ou_nada (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    CovarianciaLocal eta U R screens ↔ ∀ i x, x ∈ U i → TudoOuNada eta (R i) x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.balanco_simetrico` (proof elided · prova elidida)

> O tensor do balanço é simétrico (Ricci de Levi-Civita e a fonte do registro são simétricos).

```lean
theorem balanco_simetrico (eta : ℝ) {U : Set Coordinate4} (hU : IsOpen U)
    (R : GravitationalResponseRecord U) {x : Coordinate4} (hx : x ∈ U) :
    (balancoNulo eta R x)ᵀ = balancoNulo eta R x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tudo_no_ponto_sse_lei_no_ponto` (proof elided · prova elidida)

> [KERNEL] ★★★ TUDO NO PONTO É A LEI DE CAMPO NO PONTO: o balanço nulo vale em toda direção nula do
>     ponto `x` se e só se `η·Ric − 2π·T = c·g` em `x` para algum número `c` (com `η ≠ 0`, a equação de
>     Einstein no ponto, com o termo em `g` livre). É a rigidez do cone nulo de uma métrica de Lorentz.

```lean
theorem tudo_no_ponto_sse_lei_no_ponto (eta : ℝ) {U : Set Coordinate4} (hU : IsOpen U)
    (R : GravitationalResponseRecord U) {x : Coordinate4} (hx : x ∈ U) :
    (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
        tensorQuad (balancoNulo eta R x) d = 0) ↔
      ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.a_covariancia_local_e_a_lei_no_ponto` (proof elided · prova elidida)

> [KERNEL] ★★★ A COVARIÂNCIA LOCAL É A LEI DE CAMPO NO PONTO: o predicado de Clausius é covariante
>     sob a ação local do grupo das cunhas se e só se, em cada ponto de cada carta, vale a lei de campo
>     no ponto (`η·Ric − 2π·T = c·g`) ou o balanço falha em toda direção nula do ponto.

```lean
theorem a_covariancia_local_e_a_lei_no_ponto (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    CovarianciaLocal eta U R screens ↔ ∀ i x, x ∈ U i →
      (∃ c : ℝ, balancoNulo eta (R i) x = c • recordMetric (R i) x) ∨
      (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric (R i) x) d = 0 →
        tensorQuad (balancoNulo eta (R i) x) d ≠ 0) := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.as_duas_hipoteses_sao_a_h3` (proof elided · prova elidida)

> [KERNEL] ★★★ AS DUAS HIPÓTESES SÃO A H3: a covariância local e a H3 nas direções nulas de base de
>     cada ponto, juntas, são exatamente a H3 nomeada no atlas inteiro.

```lean
theorem as_duas_hipoteses_sao_a_h3 (eta : ℝ) (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    (CovarianciaLocal eta U R screens ∧ ∀ b ∈ baseNula U R, H3Pred eta U R screens b) ↔
      NamedAtlasH3 eta U R screens := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.a_h3_nomeada_sse_a_lei_no_ponto` (proof elided · prova elidida)

> [KERNEL] ★★★ A H3 NOMEADA É A LEI DE CAMPO EM TODO PONTO: a H3 nomeada vale no atlas se e só se,
>     em cada ponto de cada carta, `η·Ric − 2π·T = c·g` para algum número `c`.

```lean
theorem a_h3_nomeada_sse_a_lei_no_ponto (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    NamedAtlasH3 eta U R screens ↔
      ∀ i x, x ∈ U i → ∃ c : ℝ, balancoNulo eta (R i) x = c • recordMetric (R i) x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.lei_no_ponto_de_einstein` (proof elided · prova elidida)

> [KERNEL] ★★ DE EINSTEIN À LEI NO PONTO: se `G + a·g = (2π/η)·T` no ponto (com `η ≠ 0`), então
>     `η·Ric − 2π·T = η·(s/2 − a)·g`, com `s` a curvatura escalar.

```lean
theorem lei_no_ponto_de_einstein {eta : ℝ} (heta : eta ≠ 0) {U : Set Coordinate4}
    (R : GravitationalResponseRecord U) (x : Coordinate4) (a : ℝ)
    (h : recordEinstein R x + a • recordMetric R x = (2 * Real.pi / eta) • recordSource R x) :
    ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.a_lei_no_ponto_sse_einstein` (proof elided · prova elidida)

> [KERNEL] ★★★ A LEI NO PONTO É EINSTEIN NA CARTA: com `η ≠ 0`, a fonte conservada e o domínio
>     aberto e conexo, a lei de campo em todo ponto (`η·Ric − 2π·T = c(x)·g`) equivale a Einstein com
>     uma única constante cosmológica `a` na carta: `G + a·g = (2π/η)·T`.

```lean
theorem a_lei_no_ponto_sse_einstein {eta : ℝ} (heta : eta ≠ 0) {U : Set Coordinate4} (hU : IsOpen U)
    (hconn : IsPreconnected U) (R : GravitationalResponseRecord U)
    (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
      (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j = 0) :
    (∀ x ∈ U, ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x) ↔
      ∃ a : ℝ, ∀ x ∈ U,
        recordEinstein R x + a • recordMetric R x = (2 * Real.pi / eta) • recordSource R x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.a_h3_nomeada_sse_a_lei_de_campo_global` (proof elided · prova elidida)

> [KERNEL] ★★★ A H3 NOMEADA É A LEI DE CAMPO GLOBAL: com `η ≠ 0`, num atlas suave
>     selecionado e conexo, com as cartas abertas e conexas e a fonte conservada, a H3 nomeada vale se e só se vale Einstein com uma
>     única constante cosmológica em todo o atlas.

```lean
theorem a_h3_nomeada_sse_a_lei_de_campo_global {X : Type} [TopologicalSpace X] [PreconnectedSpace X]
    {eta : ℝ} (heta : eta ≠ 0) (U : ι → Set Coordinate4) (hopenU : ∀ i, IsOpen (U i))
    (hconnU : ∀ i, IsPreconnected (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i)))
    (conserved : ∀ i, ∀ x ∈ U i, ∀ j,
      tensorFieldDivergence (metricInverse (recordMetric (R i)))
        (leviCivitaField (recordMetric (R i)) (metricInverse (recordMetric (R i))))
        (recordSource (R i)) x j = 0)
    (anchor : ι) (S : ι → Set X) (hopenS : ∀ i, IsOpen (S i))
    (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
    (chart : ∀ i, S i ≃ₜ U i)
    (htransitions : ∀ i j p (_hi : p ∈ S i) (hj : p ∈ S j),
      ∃ D : SmoothRecordTransition U R S chart i j, (chart j ⟨p, hj⟩).val ∈ D.source) :
    NamedAtlasH3 eta U R screens ↔
      ∃! a : ℝ, ∀ i x, x ∈ U i →
        recordEinstein (R i) x + a • recordMetric (R i) x =
          (2 * Real.pi / eta) • recordSource (R i) x := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.o_vacuo_plano_e_solucao_global` (proof elided · prova elidida)

> [KERNEL] ★ O VÁCUO PLANO É UMA SOLUÇÃO GLOBAL: no atlas plano de uma carta, com fonte nula, a H3
>     nomeada vale (para todo `η`) e a lei de campo global vale com uma única constante, para todo
>     `G > 0` (as duas metades de `AuditF23Flat`).

```lean
theorem o_vacuo_plano_e_solucao_global (G : ℝ) (hG : 0 < G) :
    (∀ eta : ℝ, NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS 0) (fun _ => AuditF23Flat.flatScreensS 0)) ∧
    ∃! a : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x +
        a • recordMetric ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x =
        (8 * Real.pi * G) • recordSource ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x := …
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.sLuz`

> As amostras do feixe de luz: decodificam em `k ⊗ k` com `k = (1, −1, 0, 0)`.

```lean
def sLuz : ResponseSamples :=
  fun i => if i = 0 ∨ i = 1 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 then -Real.pi else 0
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.feixe`

> O tensor do feixe: poeira nula ao longo do eixo `x`, `T = k ⊗ k`, `k = (1, −1, 0, 0)`.

```lean
def feixe : Tensor4 := !![1, -1, 0, 0; -1, 1, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0]
```

**def** `TGLExt.OClausiusLocalEALeiNoPonto.dirTransversa`

> A direção transversa `(1, 0, 1, 0)`: nula, e fora do feixe.

```lean
def dirTransversa : Coordinate4 := ![1, 0, 1, 0]
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.sLuz_decoded` (proof elided · prova elidida)

```lean
theorem sLuz_decoded : decodeResponse (normalizedSamples sLuz) = feixe := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.eta4_mul_feixe` (proof elided · prova elidida)

```lean
theorem eta4_mul_feixe : eta4 * feixe = !![1, -1, 0, 0; 1, -1, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0] := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.traco_do_feixe` (proof elided · prova elidida)

```lean
theorem traco_do_feixe : Matrix.trace (eta4 * feixe) = 0 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.metrica_plana` (proof elided · prova elidida)

```lean
theorem metrica_plana (s : ResponseSamples) (x : Coordinate4) :
    recordMetric (AuditF23Flat.flatRecordS s) x = eta4 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.fonte_do_feixe` (proof elided · prova elidida)

```lean
theorem fonte_do_feixe (x : Coordinate4) : recordSource (AuditF23Flat.flatRecordS sLuz) x = feixe := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.balanco_do_feixe` (proof elided · prova elidida)

```lean
theorem balanco_do_feixe (eta : ℝ) (x : Coordinate4) :
    balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x = (-(2 * Real.pi)) • feixe := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.tq_feixe` (proof elided · prova elidida)

```lean
theorem tq_feixe (v : Coordinate4) : tensorQuad feixe v = (v 0 - v 1) ^ 2 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.dirTransversa_ne` (proof elided · prova elidida)

```lean
theorem dirTransversa_ne : dirTransversa ≠ 0 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.dirTransversa_nula` (proof elided · prova elidida)

```lean
theorem dirTransversa_nula : tensorQuad eta4 dirTransversa = 0 := …
```

**theorem** `TGLExt.OClausiusLocalEALeiNoPonto.o_feixe_de_luz` (proof elided · prova elidida)

> [KERNEL] ★★★ PAREDE — O FEIXE DE LUZ: no espaço plano, com a métrica do vácuo e um feixe de luz
>     como fonte (`T = k ⊗ k`, conservada): (1) a métrica é a mesma do vácuo; (2) Clausius vale em todo
>     ponto na direção do próprio feixe, `(1, 1, 0, 0)`; (3) Clausius falha em todo ponto na direção
>     `(1, 0, 1, 0)`; (4) a covariância local falha; (5) a H3 nomeada falha; (6) a lei de campo falha
>     em todo ponto. Vale para todo `η`. A métrica é a do vácuo, onde as três valem
>     (`o_vacuo_plano_e_solucao_global` e, para a covariância, `as_duas_hipoteses_sao_a_h3`): a
>     covariância local não é consequência da métrica.

```lean
theorem o_feixe_de_luz (eta : ℝ) :
    (∀ x ∈ (univ : Set Coordinate4), ∀ j,
      tensorFieldDivergence (metricInverse (recordMetric (AuditF23Flat.flatRecordS sLuz)))
        (leviCivitaField (recordMetric (AuditF23Flat.flatRecordS sLuz))
          (metricInverse (recordMetric (AuditF23Flat.flatRecordS sLuz))))
        (recordSource (AuditF23Flat.flatRecordS sLuz)) x j = 0) ∧
    recordMetric (AuditF23Flat.flatRecordS sLuz) = recordMetric (AuditF23Flat.flatRecordS 0) ∧
    (∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x)
      horizonControlDirection = 0) ∧
    (∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x) dirTransversa ≠ 0) ∧
    ¬ CovarianciaLocal eta (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) ∧
    ¬ NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) ∧
    ∀ x, ¬ ∃ c : ℝ, balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x =
      c • recordMetric (AuditF23Flat.flatRecordS sLuz) x := …
```

### `TGLExt.OCocicloDeConnesEmOrdens` · v421 · 58 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCocicloDeConnesEmOrdens.lean)

> # O cociclo de Connes em ordens
>
> O cociclo é o de `TGLExt.Cocycle` (`TGLExt.cocycle`): `[Dφ : Dψ]_t = φ^{it} ψ^{−it}`, com o relógio
> `K_ρ = −log ρ` e o gerador `h = −i·(d/dt)u(0)` (E3). Aqui ele é aberto em ordens, sem supor que
> os estados comutem.
>
> * ★ `o_gerador_e_a_diferenca_dos_relogios` (E3): o gerador de `[Dφ : Dψ]` é `K_ψ − K_φ`.
> * ★ `a_primeira_ordem_e_o_salto_de_relogio` (E8): numa volta de cociclos, o gerador é a soma dos saltos de relógio.
> * ★ `a_segunda_ordem_e_o_comutador` (E11): com os dois defeitos pareados a primeira ordem some e
>   `(W(t) − 1)/t² → ½[M, K_d − K_c]`.
> * ★★★ `o_cociclo_e_o_canto_do_estado_equilibrado`: é o cociclo pela definição de Connes, o canto `e_ab ⊗ 1` levado pelo
>   fluxo modular do estado `⊕_a ρ_a` de todas as cartas.
> * ★★★ `o_estado_global_nao_tem_volta` (E4): com um estado por carta, todo caminho fechado de cociclos dá `1`.
> * ★★ `a_fase_e_calibre` (E12): mudar a normalização do estado só muda o cociclo por uma fase.
> * `duhamel` e ★★★ `a_ordem_do_cociclo_inteiro`: a ordem do cociclo inteiro, em todo `t`, é a média modular
>   `−i ∫₀ᵗ σ_r(X) dr` da ordem do gerador.
>
> O cálculo de ordens (`Jato f a b c`, isto é, `f(s) = a + s·b + s²·c + o(s²)`) é feito uma vez aqui e usado nos outros
> módulos. Dimensão finita. Sem sorry, sem axioma além do trio.

**def** `TGLExt.OCocicloDeConnesEmOrdens.Jato`

> [DEF] `f(s) = a + s·b + s²·c + o(s²)` quando `s → 0`: a ordem zero é `a`, a primeira é `b`, a segunda é `c`.

```lean
def Jato (f : ℝ → F) (a b c : F) : Prop :=
  (fun s : ℝ => f s - (a + s • b + s ^ 2 • c)) =o[𝓝 0] fun s : ℝ => s ^ 2
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.congr` (proof elided · prova elidida)

```lean
theorem Jato.congr {f g : ℝ → F} {a b c : F} (h : Jato f a b c) (e : ∀ s, g s = f s) : Jato g a b c := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.cast` (proof elided · prova elidida)

```lean
theorem Jato.cast {f : ℝ → F} {a b c a' b' c' : F} (h : Jato f a b c) (ha : a = a') (hb : b = b')
    (hc : c = c') : Jato f a' b' c' := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_poli` (proof elided · prova elidida)

```lean
theorem jato_poli (a b c : F) : Jato (fun s : ℝ => a + s • b + s ^ 2 • c) a b c := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_const` (proof elided · prova elidida)

```lean
theorem jato_const (a : F) : Jato (fun _ : ℝ => a) a 0 0 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_reta` (proof elided · prova elidida)

```lean
theorem jato_reta (b : F) : Jato (fun s : ℝ => s • b) 0 b 0 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.add` (proof elided · prova elidida)

```lean
theorem Jato.add {f g : ℝ → F} {a b c a' b' c' : F} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s + g s) (a + a') (b + b') (c + c') := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.neg` (proof elided · prova elidida)

```lean
theorem Jato.neg {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : Jato (fun s => -f s) (-a) (-b) (-c) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.sub` (proof elided · prova elidida)

```lean
theorem Jato.sub {f g : ℝ → F} {a b c a' b' c' : F} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s - g s) (a - a') (b - b') (c - c') := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.map` (proof elided · prova elidida)

```lean
theorem Jato.map {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] (L : F →L[ℝ] G) {f : ℝ → F} {a b c : F}
    (hf : Jato f a b c) : Jato (fun s => L (f s)) (L a) (L b) (L c) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.isBigO_one` (proof elided · prova elidida)

> O que resta depois da ordem zero é `O(s)`.

```lean
theorem Jato.isBigO_one {f : ℝ → F} {a b c : F} (hf : Jato f a b c) :
    (fun s => f s - a) =O[𝓝 0] fun s : ℝ => s := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.valor` (proof elided · prova elidida)

```lean
theorem Jato.valor {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : f 0 = a := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.derivada` (proof elided · prova elidida)

> ★ A primeira ordem do jato É a derivada.

```lean
theorem Jato.derivada {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : HasDerivAt f b 0 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.segunda` (proof elided · prova elidida)

> ★ Sem primeira ordem, a segunda é o limite de `(f(s) − f(0))/s²`.

```lean
theorem Jato.segunda {f : ℝ → F} {a c : F} (hf : Jato f a 0 c) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (f s - a)) (𝓝[≠] 0) (𝓝 c) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.unico` (proof elided · prova elidida)

> ★ As três ordens de um jato são únicas.

```lean
theorem Jato.unico {f : ℝ → F} {a b c a' b' c' : F} (h : Jato f a b c) (h' : Jato f a' b' c') :
    a = a' ∧ b = b' ∧ c = c' := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_deslocamento` (proof elided · prova elidida)

> Um deslocamento `s·N(s)` com `N` derivável só na origem já tem jato de segunda ordem.

```lean
theorem jato_deslocamento {N : ℝ → F} {N1 : F} (h : HasDerivAt N N1 0) :
    Jato (fun s => s • N s) 0 (N 0) N1 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.bilin` (proof elided · prova elidida)

> ★ PRODUTO DE JATOS, para qualquer produto bilinear contínuo.

```lean
theorem Jato.bilin {G H : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] [NormedAddCommGroup H] [NormedSpace ℝ H]
    (B : F →L[ℝ] G →L[ℝ] H) {f : ℝ → F} {g : ℝ → G} {a b c : F} {a' b' c' : G}
    (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => B (f s) (g s)) (B a a') (B a b' + B b a') (B a c' + B b b' + B c a') := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.mul` (proof elided · prova elidida)

> ★ REGRA DE LEIBNIZ de segunda ordem, em qualquer álgebra normada.

```lean
theorem Jato.mul {f g : ℝ → A} {a b c a' b' c' : A} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s * g s) (a * a') (a * b' + b * a') (a * c' + b * b' + c * a') := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.mul_um` (proof elided · prova elidida)

> Produto de dois jatos que partem da identidade.

```lean
theorem Jato.mul_um {f g : ℝ → A} {b c b' c' : A} (hf : Jato f 1 b c) (hg : Jato g 1 b' c') :
    Jato (fun s => f s * g s) 1 (b + b') (c + c' + b * b') := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.Jato.exp` (proof elided · prova elidida)

> ★ A EXPONENCIAL DE UM JATO: `exp(s·b + s²·c + o(s²)) = 1 + s·b + s²(c + ½b²) + o(s²)`.

```lean
theorem Jato.exp {f : ℝ → A} {b c : A} (hf : Jato f 0 b c) :
    Jato (fun s => NormedSpace.exp (f s)) 1 b (c + (1 / 2 : ℝ) • (b * b)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_exp_reta` (proof elided · prova elidida)

```lean
theorem jato_exp_reta (X : A) : Jato (fun s : ℝ => NormedSpace.exp (s • X)) 1 X ((1 / 2 : ℝ) • (X * X)) := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.relogioDe`

> [DEF] O RELÓGIO de um estado: `K = −log ρ`.

```lean
noncomputable def relogioDe (ρ : Matrix n n ℂ) : Matrix n n ℂ := -logRho ρ
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.gerador`

> [DEF] O GERADOR de um cociclo: `h = −i·u′(0)`.

```lean
noncomputable def gerador (u : ℝ → Matrix n n ℂ) : Matrix n n ℂ := (-Complex.I) • deriv u 0
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.gerador_de_derivada` (proof elided · prova elidida)

```lean
theorem gerador_de_derivada {u : ℝ → Matrix n n ℂ} {h : Matrix n n ℂ} (hu : HasDerivAt u (Complex.I • h) 0) :
    gerador u = h := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.modPow_reta` (proof elided · prova elidida)

```lean
theorem modPow_reta (ρ : Matrix n n ℂ) (t : ℝ) :
    modPow ρ t = NormedSpace.exp (t • (Complex.I • logRho ρ)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_modPow` (proof elided · prova elidida)

```lean
theorem jato_modPow (ρ : Matrix n n ℂ) :
    Jato (modPow ρ) 1 (Complex.I • logRho ρ) ((-(1 / 2) : ℝ) • (logRho ρ * logRho ρ)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_modPow_neg` (proof elided · prova elidida)

```lean
theorem jato_modPow_neg (ρ : Matrix n n ℂ) :
    Jato (fun t => modPow ρ (-t)) 1 (-(Complex.I • logRho ρ)) ((-(1 / 2) : ℝ) • (logRho ρ * logRho ρ)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_do_cociclo` (proof elided · prova elidida)

> ★★ O COCICLO ATÉ A SEGUNDA ORDEM: `[Dφ:Dψ]_t = 1 + it(log φ − log ψ) + t²(log φ·log ψ − ½log²φ − ½log²ψ) + o(t²)`.

```lean
theorem jato_do_cociclo (φ ψ : Matrix n n ℂ) :
    Jato (cocycle φ ψ) 1 (Complex.I • (logRho φ - logRho ψ))
      (logRho φ * logRho ψ - (1 / 2 : ℝ) • (logRho φ * logRho φ) - (1 / 2 : ℝ) • (logRho ψ * logRho ψ)) := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.laco`

> Um laço de cociclos: o produto `Π_j [Dα_j : Dβ_j]_t` ao longo de uma lista de pares de leituras.

```lean
noncomputable def laco : List (Matrix n n ℂ × Matrix n n ℂ) → ℝ → Matrix n n ℂ
  | [], _ => 1
  | (p :: l), t => cocycle p.1 p.2 t * laco l t
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.salto`

> O salto total de relógio do laço: `Σ_j (K_{β_j} − K_{α_j})`.

```lean
noncomputable def salto : List (Matrix n n ℂ × Matrix n n ℂ) → Matrix n n ℂ
  | [] => 0
  | (p :: l) => (relogioDe p.2 - relogioDe p.1) + salto l
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_do_laco` (proof elided · prova elidida)

```lean
theorem jato_do_laco (l : List (Matrix n n ℂ × Matrix n n ℂ)) :
    ∃ c, Jato (laco l) 1 (Complex.I • salto l) c := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.voltaDeQuatro`

> A volta de quatro cartas em que a carta `c` é lida como `c'` por quem chega e a `d` como `d'`:
> `W(t) = u_ab · u_{bc'} · u_{cd'} · u_da` (a holonomia de E5, E8 e E11).

```lean
noncomputable def voltaDeQuatro (a b c c' d d' : Matrix n n ℂ) (t : ℝ) : Matrix n n ℂ :=
  cocycle a b t * cocycle b c' t * cocycle c d' t * cocycle d a t
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.jato_da_volta` (proof elided · prova elidida)

```lean
theorem jato_da_volta (a b c c' d d' M : Matrix n n ℂ) (hc : logRho c' = logRho c + M)
    (hd : logRho d' = logRho d - M) :
    Jato (voltaDeQuatro a b c c' d d') 1 0
      ((1 / 2 : ℝ) • (M * (relogioDe d - relogioDe c) - (relogioDe d - relogioDe c) * M)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.a_derivada_do_cociclo` (proof elided · prova elidida)

> ★★★ E3, SEM HIPÓTESE DE COMUTAÇÃO: `u′_{ab}(0) = i(K_b − K_a)`.

```lean
theorem a_derivada_do_cociclo (φ ψ : Matrix n n ℂ) :
    HasDerivAt (cocycle φ ψ) (Complex.I • (relogioDe ψ - relogioDe φ)) 0 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.o_gerador_e_a_diferenca_dos_relogios` (proof elided · prova elidida)

> ★★★ O GERADOR É A DIFERENÇA DOS RELÓGIOS: `h_ab = −i·u′_ab(0) = K_b − K_a`.

```lean
theorem o_gerador_e_a_diferenca_dos_relogios (φ ψ : Matrix n n ℂ) :
    gerador (cocycle φ ψ) = relogioDe ψ - relogioDe φ := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.a_primeira_ordem_e_o_salto_de_relogio` (proof elided · prova elidida)

> ★★★ 1ª ORDEM (E8, para todo laço): o gerador de um laço de cociclos é o SALTO DE RELÓGIO acumulado.

```lean
theorem a_primeira_ordem_e_o_salto_de_relogio (l : List (Matrix n n ℂ × Matrix n n ℂ)) :
    gerador (laco l) = salto l := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.a_segunda_ordem_e_o_comutador` (proof elided · prova elidida)

> ★★★ 2ª ORDEM (E11): com defeitos pareados o linear cancela e sobra o comutador do defeito com a diferença de
> relógios, `W(t) = 1 + (t²/2)[M, K_d − K_c] + o(t²)`.

```lean
theorem a_segunda_ordem_e_o_comutador (a b c c' d d' M : Matrix n n ℂ) (hc : logRho c' = logRho c + M)
    (hd : logRho d' = logRho d - M) :
    gerador (voltaDeQuatro a b c c' d d') = 0 ∧
    Tendsto (fun t : ℝ => (t ^ 2)⁻¹ • (voltaDeQuatro a b c c' d d' t - 1)) (𝓝[≠] 0)
      (𝓝 ((1 / 2 : ℝ) • (M * (relogioDe d - relogioDe c) - (relogioDe d - relogioDe c) * M))) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.derivada_modPow` (proof elided · prova elidida)

```lean
theorem derivada_modPow (ρ : Matrix n n ℂ) (r : ℝ) :
    HasDerivAt (modPow ρ) (modPow ρ r * (Complex.I • logRho ρ)) r := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.derivada_modPow_neg` (proof elided · prova elidida)

```lean
theorem derivada_modPow_neg (ρ : Matrix n n ℂ) (r : ℝ) :
    HasDerivAt (fun t => modPow ρ (-t)) (-((Complex.I • logRho ρ) * modPow ρ (-r))) r := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.continua_modPow` (proof elided · prova elidida)

```lean
theorem continua_modPow (ρ : Matrix n n ℂ) : Continuous (modPow ρ) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.duhamel` (proof elided · prova elidida)

> ★★★★ DUHAMEL: o cociclo inteiro sai do gerador,
> `[Dφ:Dψ]_t = 1 + i ∫₀ᵗ φ^{ir} (K_ψ − K_φ) ψ^{−ir} dr`, para todo `t`.

```lean
theorem duhamel (φ ψ : Matrix n n ℂ) (t : ℝ) :
    cocycle φ ψ t = 1 + Complex.I • ∫ r in (0:ℝ)..t, modPow φ r * (relogioDe ψ - relogioDe φ) * modPow ψ (-r) := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.mediaModular`

> A média modular `∫₀ᵗ σ_r(X) dr` de um operador ao longo do fluxo modular de `ρ`.

```lean
noncomputable def mediaModular (ρ X : Matrix n n ℂ) (t : ℝ) : Matrix n n ℂ := ∫ r in (0:ℝ)..t, sigma ρ r X
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.derivada_da_mediaModular` (proof elided · prova elidida)

```lean
theorem derivada_da_mediaModular (ρ X : Matrix n n ℂ) (t : ℝ) :
    HasDerivAt (mediaModular ρ X) (sigma ρ t X) t := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.mediaModular_nula_sse` (proof elided · prova elidida)

> A média modular é nula para todo `t` se e só se o operador é nulo.

```lean
theorem mediaModular_nula_sse (ρ X : Matrix n n ℂ) : (∀ t, mediaModular ρ X t = 0) ↔ X = 0 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.a_ordem_do_cociclo_inteiro` (proof elided · prova elidida)

> ★★★★★ AS ORDENS PARA TODO `t`: se dois estados `φ_s, ψ_s` tendem ao mesmo `ρ` (em logaritmo) e a diferença dos
> relógios é `p(s)·X + o(p(s))`, então o cociclo inteiro é `1 − i·p(s)·∫₀ᵗ σ^ρ_r(X) dr + o(p(s))`.

```lean
theorem a_ordem_do_cociclo_inteiro {φ ψ : ℝ → Matrix n n ℂ} {ρ X : Matrix n n ℂ} {p : ℝ → ℝ} {l : Filter ℝ}
    (hφ : Tendsto (fun s => logRho (φ s)) l (𝓝 (logRho ρ))) (hψ : Tendsto (fun s => logRho (ψ s)) l (𝓝 (logRho ρ)))
    (hX : Tendsto (fun s => (p s)⁻¹ • (relogioDe (φ s) - relogioDe (ψ s))) l (𝓝 X)) (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (cocycle (φ s) (ψ s) t - 1)) l (𝓝 ((-Complex.I) • mediaModular ρ X t)) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.logRho_exp` (proof elided · prova elidida)

> O logaritmo de `e^H`, `H` hermitiana, é `H`.

```lean
theorem logRho_exp {H : Matrix n n ℂ} (h : H.IsHermitian) : logRho (NormedSpace.exp H) = H := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.exp_posDef` (proof elided · prova elidida)

```lean
theorem exp_posDef {H : Matrix n n ℂ} (h : H.IsHermitian) : (NormedSpace.exp H).PosDef := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.entreCartas`

> [DEF] A unidade matricial de cartas `e_ab ⊗ X`.

```lean
def entreCartas {m : Type} [DecidableEq m] (a b : m) (X : Matrix n n ℂ) : Matrix (n × m) (n × m) ℂ :=
  fun p q => if p.2 = a ∧ q.2 = b then X p.1 q.1 else 0
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.exp_das_cartas` (proof elided · prova elidida)

```lean
theorem exp_das_cartas {m : Type} [Fintype m] [DecidableEq m] (H : m → Matrix n n ℂ) :
    NormedSpace.exp (blockDiagonal H) = blockDiagonal fun a => NormedSpace.exp (H a) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.logRho_das_cartas` (proof elided · prova elidida)

```lean
theorem logRho_das_cartas {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ) (h : ∀ a, (ρ a).PosDef) :
    logRho (blockDiagonal ρ) = blockDiagonal fun a => logRho (ρ a) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.modPow_das_cartas` (proof elided · prova elidida)

```lean
theorem modPow_das_cartas {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ) (h : ∀ a, (ρ a).PosDef)
    (t : ℝ) : modPow (blockDiagonal ρ) t = blockDiagonal fun a => modPow (ρ a) t := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.bloco_entreCartas` (proof elided · prova elidida)

```lean
theorem bloco_entreCartas {m : Type} [Fintype m] [DecidableEq m] (U V : m → Matrix n n ℂ) (a b : m)
    (X : Matrix n n ℂ) :
    blockDiagonal U * entreCartas a b X * blockDiagonal V = entreCartas a b (U a * X * V b) := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.o_cociclo_e_o_canto_do_estado_equilibrado` (proof elided · prova elidida)

> ★★★ É O COCICLO DE CONNES, PELA DEFINIÇÃO DELE [KNOWN: Connes 1973]: com cada `ρ_a` positivo
> definido, no estado equilibrado de todas as cartas, `⊕_a ρ_a`, o fluxo modular leva a unidade
> matricial `e_ab ⊗ 1` em `e_ab ⊗ [Dρ_a : Dρ_b]_t`.

```lean
theorem o_cociclo_e_o_canto_do_estado_equilibrado {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ)
    (h : ∀ a, (ρ a).PosDef) (a b : m) (t : ℝ) :
    sigma (blockDiagonal ρ) t (entreCartas a b 1) = entreCartas a b (cocycle (ρ a) (ρ b) t) := …
```

**def** `TGLExt.OCocicloDeConnesEmOrdens.aoLongoDosEstados`

> [DEF] O produto dos cociclos ao longo de um caminho de estados `a → b₁ → b₂ → …`.

```lean
noncomputable def aoLongoDosEstados (a : Matrix n n ℂ) : List (Matrix n n ℂ) → ℝ → Matrix n n ℂ
  | [], _ => 1
  | (b :: l), t => cocycle a b t * aoLongoDosEstados b l t
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.o_caminho_so_ve_os_extremos` (proof elided · prova elidida)

```lean
theorem o_caminho_so_ve_os_extremos (a : Matrix n n ℂ) (l : List (Matrix n n ℂ)) (t : ℝ) :
    aoLongoDosEstados a l t = cocycle a (l.getLast?.getD a) t := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.o_estado_global_nao_tem_volta` (proof elided · prova elidida)

> ★★★ O ESTADO GLOBAL NÃO TEM VOLTA (E4, para todo polígono): se cada carta tem UM estado, o produto dos cociclos
> ao longo de qualquer caminho fechado de estados é `1`, para todo `t`.

```lean
theorem o_estado_global_nao_tem_volta (a : Matrix n n ℂ) (l : List (Matrix n n ℂ)) (t : ℝ) :
    aoLongoDosEstados a (l ++ [a]) t = 1 := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.a_fase_e_calibre` (proof elided · prova elidida)

> ★★ A FASE É CALIBRE (E12): se o logaritmo muda por um escalar `z`, o cociclo muda pela fase global `e^{itz}`.

```lean
theorem a_fase_e_calibre (φ φ' ψ : Matrix n n ℂ) (z : ℝ) (h : logRho φ' = logRho φ + (z : ℂ) • 1) (t : ℝ) :
    cocycle φ' ψ t = Complex.exp ((t : ℂ) * Complex.I * z) • cocycle φ ψ t := …
```

**theorem** `TGLExt.OCocicloDeConnesEmOrdens.logRho_da_escala` (proof elided · prova elidida)

> Normalizar o estado (`φ ↦ c·φ`, `c > 0`) só soma um escalar ao logaritmo.

```lean
theorem logRho_da_escala (φ : Matrix n n ℂ) (hφ : φ.PosDef) (c : ℝ) (hc : 0 < c) :
    logRho ((c : ℂ) • φ) = logRho φ + (Real.log c : ℂ) • 1 := …
```

### `TGLExt.OCocicloEmTodoTipo` · v421 · 65 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCocicloEmTodoTipo.lean)

> # O cociclo de Connes em álgebra de qualquer tipo
>
> Nada aqui usa matriz densidade nem traço: só uma C*-álgebra com unidade e um grupo a um parâmetro
> de automorfismos `σ`. Leitura [INPUT]: `σ` é lido como o fluxo modular do vácuo; aqui não há estado,
> só o fluxo. Um relógio `κ` é um elemento autoadjunto inteiro para o fluxo, e o cociclo é a solução inteira de
> `u′ = −i·u·σ_z(κ)`, `u(0) = 1`.
>
> * ★★ `existe_solucao`, ★★★ `solucao_unica`, `inverso_dos_dois_lados`: a equação `u′ = u·b` com coeficiente inteiro.
> * ★★★★ `identidade_de_cociclo`: `u(s + z) = u(s)·σ_s(u(z))`; ★★★ `coc_unitario`, `estrela_do_cociclo`.
> * `perturbado` (definição): o fluxo `σ^κ_t = Ad u(t) ∘ σ_t`; ★★★ `orbita_perturbada`.
> * ★★★★ `regra_da_cadeia`: `[Dω^{κ+μ}:Dω^κ]·[Dω^κ:Dω] = [Dω^{κ+μ}:Dω]`.
> * ★★★★ `o_ponto_de_partida_nao_importa`: `(σ^κ)^μ = σ^{κ+μ}`.
>
> ## Estatuto
>
> O relógio é limitado e inteiro (perturbação de Araki [KNOWN: Araki, 1973]); a notação
> `[Dω^κ : Dω]` é a do cociclo de Connes [KNOWN: Connes, 1973], lida aqui no cociclo do relógio `κ`.
> O cociclo de dois estados quaisquer, com relógio ilimitado, não está aqui. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.OCocicloEmTodoTipo.primitiva` (proof elided · prova elidida)

> Toda função inteira tem primitiva inteira nula na origem.

```lean
theorem primitiva {f : ℂ → A} (hf : Differentiable ℂ f) :
    ∃ g : ℂ → A, g 0 = 0 ∧ ∀ z, HasDerivAt g (f z) z := …
```

**def** `TGLExt.OCocicloEmTodoTipo.termo`

> [DEF] Os termos da série de Dyson: `D₀ = 1`, `D_{n+1}` a primitiva de `D_n·b`.

```lean
def termo {b : ℂ → A} (hb : Differentiable ℂ b) : ℕ → {f : ℂ → A // Differentiable ℂ f}
  | 0 => ⟨fun _ => 1, differentiable_const _⟩
  | n + 1 => ⟨(primitiva ((termo hb n).2.mul hb)).choose, fun z =>
      ((primitiva ((termo hb n).2.mul hb)).choose_spec.2 z).differentiableAt⟩
```

**theorem** `TGLExt.OCocicloEmTodoTipo.termo_origem` (proof elided · prova elidida)

```lean
theorem termo_origem (n : ℕ) : (termo hb (n + 1)).1 0 = 0 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.termo_derivada` (proof elided · prova elidida)

```lean
theorem termo_derivada (n : ℕ) (z : ℂ) : HasDerivAt (termo hb (n + 1)).1 ((termo hb n).1 z * b z) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.termo_cota` (proof elided · prova elidida)

```lean
theorem termo_cota {C : ℝ} {z : ℂ} (h : ∀ r ∈ Set.Icc (0:ℝ) 1, ‖b (r * z)‖ ≤ C) (n : ℕ) :
    ∀ r ∈ Set.Icc (0:ℝ) 1, ‖(termo hb n).1 (r * z)‖ ≤ ‖(1 : A)‖ * ((C * ‖z‖ * r) ^ n / n.factorial) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.existe_solucao` (proof elided · prova elidida)

> ★★ EXISTE A SOLUÇÃO INTEIRA: `u(0) = 1`, `u′ = u·b` em todo o plano.

```lean
theorem existe_solucao : ∃ u : ℂ → A, u 0 = 1 ∧ ∀ z, HasDerivAt u (u z * b z) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.existe_contraria` (proof elided · prova elidida)

> A solução do lado contrário: `v(0) = 1`, `v′ = −b·v`.

```lean
theorem existe_contraria : ∃ v : ℂ → A, v 0 = 1 ∧ ∀ z, HasDerivAt v (-(b z * v z)) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.constante_de_derivada_nula` (proof elided · prova elidida)

```lean
theorem constante_de_derivada_nula {f : ℂ → A} (h : ∀ z, HasDerivAt f 0 z) (z : ℂ) : f z = f 0 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.produto_constante` (proof elided · prova elidida)

> Uma solução vezes a contrária é constante.

```lean
theorem produto_constante {u v : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z)
    (hv : ∀ z, HasDerivAt v (-(b z * v z)) z) (z : ℂ) : u z * v z = u 0 * v 0 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.inverso_dos_dois_lados` (proof elided · prova elidida)

> ★★ A CONTRÁRIA É O INVERSO DOS DOIS LADOS.

```lean
theorem inverso_dos_dois_lados {u v : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z)
    (hv : ∀ z, HasDerivAt v (-(b z * v z)) z) (u0 : u 0 = 1) (v0 : v 0 = 1) (z : ℂ) :
    u z * v z = 1 ∧ v z * u z = 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.solucao_unica` (proof elided · prova elidida)

> ★★★ A SOLUÇÃO É ÚNICA: duas soluções com o mesmo valor na origem coincidem no plano.

```lean
theorem solucao_unica {u w : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z) (hw : ∀ z, HasDerivAt w (w z * b z) z)
    (h0 : u 0 = w 0) (z : ℂ) : u z = w z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.iguais_na_reta` (proof elided · prova elidida)

> Duas funções inteiras iguais na reta são iguais no plano.

```lean
theorem iguais_na_reta {A : Type*} [NormedAddCommGroup A] [NormedSpace ℂ A] [CompleteSpace A] {f g : ℂ → A}
    (hf : Differentiable ℂ f) (hg : Differentiable ℂ g) (h : ∀ t : ℝ, f t = g t) : f = g := …
```

**structure** `TGLExt.OCocicloEmTodoTipo.Fluxo`

> [DEF] UM FLUXO numa C*-álgebra com unidade (de qualquer tipo): um grupo a um parâmetro de automorfismos.

```lean
structure Fluxo (A : Type*) [CStarAlgebra A] where
  σ : ℝ → A ≃⋆ₐ[ℂ] A
  soma : ∀ s t x, σ (s + t) x = σ s (σ t x)
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.zero` (proof elided · prova elidida)

```lean
theorem zero (x : A) : F.σ 0 x = x := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.norma` (proof elided · prova elidida)

```lean
theorem norma (t : ℝ) (x : A) : ‖F.σ t x‖ = ‖x‖ := …
```

**def** `TGLExt.OCocicloEmTodoTipo.Fluxo.linear`

> O automorfismo como aplicação linear contínua.

```lean
def linear (t : ℝ) : A →L[ℂ] A :=
  LinearMap.mkContinuous
    { toFun := fun x => F.σ t x, map_add' := map_add _, map_smul' := fun c x => map_smul (F.σ t) c x } 1 fun x => by
    rw [one_mul]; exact (F.norma t x).le
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.linear_apply` (proof elided · prova elidida)

```lean
@[simp] theorem linear_apply (t : ℝ) (x : A) : F.linear t x = F.σ t x := …
```

**def** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita`

> [DEF] `f` É A ÓRBITA INTEIRA de `x`: `f` é inteira e `f(t) = σ_t(x)` na reta.

```lean
def Orbita (x : A) (f : ℂ → A) : Prop := Differentiable ℂ f ∧ ∀ t : ℝ, f t = F.σ t x
```

**def** `TGLExt.OCocicloEmTodoTipo.Fluxo.Inteiro`

> [DEF] `x` É INTEIRO para o fluxo.

```lean
def Inteiro (x : A) : Prop := ∃ f, F.Orbita x f
```

**def** `TGLExt.OCocicloEmTodoTipo.Fluxo.em`

> [DEF] `σ_z(x)` para `z` complexo (zero se `x` não é inteiro).

```lean
def em (x : A) : ℂ → A := by
  classical exact if h : F.Inteiro x then h.choose else 0
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Inteiro.orbita` (proof elided · prova elidida)

```lean
theorem Inteiro.orbita {x : A} (h : F.Inteiro x) : F.Orbita x (F.em x) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.inteiro` (proof elided · prova elidida)

```lean
theorem Orbita.inteiro {x : A} {f : ℂ → A} (h : F.Orbita x f) : F.Inteiro x := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.unica` (proof elided · prova elidida)

```lean
theorem Orbita.unica {x : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita x g) : f = g := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.em_eq` (proof elided · prova elidida)

```lean
theorem Orbita.em_eq {x : A} {f : ℂ → A} (h : F.Orbita x f) : F.em x = f := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.zero` (proof elided · prova elidida)

```lean
theorem Orbita.zero {x : A} {f : ℂ → A} (h : F.Orbita x f) : f 0 = x := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.add` (proof elided · prova elidida)

```lean
theorem Orbita.add {x y : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita y g) :
    F.Orbita (x + y) fun z => f z + g z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.smul` (proof elided · prova elidida)

```lean
theorem Orbita.smul {x : A} {f : ℂ → A} (c : ℂ) (hf : F.Orbita x f) : F.Orbita (c • x) fun z => c • f z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.mul` (proof elided · prova elidida)

```lean
theorem Orbita.mul {x y : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita y g) :
    F.Orbita (x * y) fun z => f z * g z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.orbita_um` (proof elided · prova elidida)

```lean
theorem orbita_um : F.Orbita 1 fun _ => 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.star` (proof elided · prova elidida)

```lean
theorem Orbita.star {x : A} {f : ℂ → A} (hf : F.Orbita x f) :
    F.Orbita (star x) fun z => star (f (starRingEnd ℂ z)) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Orbita.desloca` (proof elided · prova elidida)

> `σ_w(σ_z(x)) = σ_{z+w}(x)`: a órbita de um ponto da órbita.

```lean
theorem Orbita.desloca {x : A} {f : ℂ → A} (hf : F.Orbita x f) (w : ℂ) : F.Orbita (f w) fun z => f (w + z) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Inteiro.derivavel` (proof elided · prova elidida)

```lean
theorem Inteiro.derivavel {x : A} (h : F.Inteiro x) : Differentiable ℂ (F.em x) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Fluxo.Inteiro.real` (proof elided · prova elidida)

```lean
theorem Inteiro.real {x : A} (h : F.Inteiro x) (t : ℝ) : F.em x t = F.σ t x := …
```

**structure** `TGLExt.OCocicloEmTodoTipo.Relogio`

> [DEF] UM RELÓGIO para o fluxo: autoadjunto e inteiro.

```lean
structure Relogio (κ : A) : Prop where
  auto : IsSelfAdjoint κ
  inteiro : F.Inteiro κ
```

**def** `TGLExt.OCocicloEmTodoTipo.coef`

> O coeficiente da equação do cociclo: `−i·σ_z(κ)`.

```lean
def coef (κ : A) (z : ℂ) : A := (-I) • F.em κ z
```

**def** `TGLExt.OCocicloEmTodoTipo.coc`

> [DEF] O COCICLO `u_κ(z)` do fluxo perturbado pelo relógio `κ`: a solução inteira de `u′ = −i·u·σ_z(κ)`, `u(0) = 1`
> (vale `1` se `κ` não é inteiro).

```lean
def coc (κ : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (coef F κ) then (existe_solucao h).choose else 1
```

**def** `TGLExt.OCocicloEmTodoTipo.cocInv`

> [DEF] O inverso do cociclo.

```lean
def cocInv (κ : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (coef F κ) then (existe_contraria h).choose else 1
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coef_derivavel` (proof elided · prova elidida)

```lean
theorem coef_derivavel (h : F.Inteiro κ) : Differentiable ℂ (coef F κ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_zero` (proof elided · prova elidida)

```lean
theorem coc_zero (h : F.Inteiro κ) : coc F κ 0 = 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_deriv` (proof elided · prova elidida)

```lean
theorem coc_deriv (h : F.Inteiro κ) (z : ℂ) : HasDerivAt (coc F κ) (coc F κ z * coef F κ z) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.cocInv_zero` (proof elided · prova elidida)

```lean
theorem cocInv_zero (h : F.Inteiro κ) : cocInv F κ 0 = 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.cocInv_deriv` (proof elided · prova elidida)

```lean
theorem cocInv_deriv (h : F.Inteiro κ) (z : ℂ) : HasDerivAt (cocInv F κ) (-(coef F κ z * cocInv F κ z)) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_derivavel` (proof elided · prova elidida)

```lean
theorem coc_derivavel (h : F.Inteiro κ) : Differentiable ℂ (coc F κ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.cocInv_derivavel` (proof elided · prova elidida)

```lean
theorem cocInv_derivavel (h : F.Inteiro κ) : Differentiable ℂ (cocInv F κ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_mul_inv` (proof elided · prova elidida)

```lean
theorem coc_mul_inv (h : F.Inteiro κ) (z : ℂ) : coc F κ z * cocInv F κ z = 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.inv_mul_coc` (proof elided · prova elidida)

```lean
theorem inv_mul_coc (h : F.Inteiro κ) (z : ℂ) : cocInv F κ z * coc F κ z = 1 := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_unico` (proof elided · prova elidida)

> ★★★ O COCICLO É O ÚNICO: a equação e o valor na origem o determinam.

```lean
theorem coc_unico (h : F.Inteiro κ) {u : ℂ → A} (u0 : u 0 = 1) (hu : ∀ z, HasDerivAt u (u z * coef F κ z) z) :
    u = coc F κ := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coef_desloca` (proof elided · prova elidida)

```lean
theorem coef_desloca (h : F.Inteiro κ) (s : ℝ) (z : ℂ) : F.σ s (coef F κ z) = coef F κ (s + z) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.identidade_de_cociclo` (proof elided · prova elidida)

> ★★★★ A IDENTIDADE DE COCICLO: `u(s + z) = u(s)·σ_s(u(z))`.

```lean
theorem identidade_de_cociclo (h : F.Inteiro κ) (s : ℝ) (z : ℂ) :
    coc F κ (s + z) = coc F κ s * F.σ s (coc F κ z) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.orbita_do_cociclo` (proof elided · prova elidida)

> ★★★ O COCICLO É INTEIRO: `σ_z(u(w)) = u(z)⁻¹·u(z + w)`.

```lean
theorem orbita_do_cociclo (h : F.Inteiro κ) (w : ℂ) :
    F.Orbita (coc F κ w) fun z => cocInv F κ z * coc F κ (z + w) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coef_estrela` (proof elided · prova elidida)

```lean
theorem coef_estrela (h : Relogio F κ) (z : ℂ) : star (coef F κ (starRingEnd ℂ z)) = -coef F κ z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.estrela_do_cociclo` (proof elided · prova elidida)

> ★★★ A ESTRELA DO COCICLO: `u(z̄)* = u(z)⁻¹`.

```lean
theorem estrela_do_cociclo (h : Relogio F κ) (z : ℂ) : star (coc F κ (starRingEnd ℂ z)) = cocInv F κ z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.coc_unitario` (proof elided · prova elidida)

> ★★★ O COCICLO É UNITÁRIO em todo tempo real.

```lean
theorem coc_unitario (h : Relogio F κ) (t : ℝ) : coc F κ t ∈ unitary A := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.inv_real` (proof elided · prova elidida)

```lean
theorem inv_real (h : Relogio F κ) (t : ℝ) : cocInv F κ t = star (coc F κ t) := …
```

**def** `TGLExt.OCocicloEmTodoTipo.perturbado`

> [DEF] O FLUXO PERTURBADO: `σ^κ_t(x) = u(t)·σ_t(x)·u(t)*`. A lei de grupo é a identidade de cociclo.

```lean
def perturbado (h : Relogio F κ) : Fluxo A where
  σ t := (F.σ t).trans (Unitary.conjStarAlgAut ℂ A ⟨coc F κ t, coc_unitario h t⟩)
  soma s t x := by
    change coc F κ ↑(s + t) * F.σ (s + t) x * star (coc F κ ↑(s + t)) =
      coc F κ s * F.σ s (coc F κ t * F.σ t x * star (coc F κ t)) * star (coc F κ s)
    rw [Complex.ofReal_add, identidade_de_cociclo h.inteiro s (t:ℂ), F.soma]
    simp only [map_mul, map_star, star_mul, mul_assoc]
```

**theorem** `TGLExt.OCocicloEmTodoTipo.perturbado_apply` (proof elided · prova elidida)

```lean
theorem perturbado_apply (h : Relogio F κ) (t : ℝ) (x : A) :
    (perturbado h).σ t x = coc F κ t * F.σ t x * star (coc F κ t) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.orbita_perturbada` (proof elided · prova elidida)

> ★★★ Os elementos inteiros do vácuo são inteiros para o fluxo perturbado: `σ^κ_z(x) = u(z)·σ_z(x)·u(z)⁻¹`.

```lean
theorem orbita_perturbada (h : Relogio F κ) {x : A} {f : ℂ → A} (hf : F.Orbita x f) :
    (perturbado h).Orbita x fun z => coc F κ z * f z * cocInv F κ z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.perturba` (proof elided · prova elidida)

> Um relógio do vácuo é relógio de todo fluxo perturbado.

```lean
theorem Relogio.perturba (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) : Relogio (perturbado h) μ := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.soma` (proof elided · prova elidida)

```lean
theorem Relogio.soma {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : Relogio F (κ + μ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.escala` (proof elided · prova elidida)

```lean
theorem Relogio.escala (h : Relogio F κ) (r : ℝ) : Relogio F (r • κ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.zero` (proof elided · prova elidida)

```lean
theorem Relogio.zero : Relogio F (0 : A) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.nega` (proof elided · prova elidida)

```lean
theorem Relogio.nega (h : Relogio F κ) : Relogio F (-κ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.Relogio.menos` (proof elided · prova elidida)

```lean
theorem Relogio.menos {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : Relogio F (κ - μ) := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.regra_da_cadeia` (proof elided · prova elidida)

> ★★★★ A REGRA DA CADEIA DE CONNES: `[Dω^{κ+μ} : Dω^κ]·[Dω^κ : Dω] = [Dω^{κ+μ} : Dω]`. Perturbar o vácuo por `κ` e
> depois por `μ` é perturbar por `κ + μ`.

```lean
theorem regra_da_cadeia (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) (z : ℂ) :
    coc (perturbado h) μ z * coc F κ z = coc F (κ + μ) z := …
```

**theorem** `TGLExt.OCocicloEmTodoTipo.o_ponto_de_partida_nao_importa` (proof elided · prova elidida)

> ★★★★ O PONTO DE PARTIDA NÃO IMPORTA: `σ^{κ+μ} = (σ^κ)^μ`.

```lean
theorem o_ponto_de_partida_nao_importa (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) (t : ℝ) (x : A) :
    (perturbado (h.perturba hμ)).σ t x = (perturbado (h.soma hμ)).σ t x := …
```

