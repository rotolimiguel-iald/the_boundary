<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 187 of 224 · parte 187 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_186.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_188.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ALeiDeWignerEmProbabilidade` · v421 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALeiDeWignerEmProbabilidade.lean)

> ## Os autovalores de X/√N e a medida espectral empírica

**def** `TGLExt.ALeiDeWignerEmProbabilidade.normalizada`

> A matriz normalizada `X/√N`.

```lean
noncomputable def normalizada (ε : Sorteio N) : Matrix (Fin N) (Fin N) ℝ :=
  (Real.sqrt N)⁻¹ • matriz N ε
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.normalizada_hermitiana` (proof elided · prova elidida)

```lean
theorem normalizada_hermitiana (ε : Sorteio N) : (normalizada N ε).IsHermitian := …
```

**def** `TGLExt.ALeiDeWignerEmProbabilidade.autovalores`

> Os `N` autovalores reais de `X/√N`.

```lean
noncomputable def autovalores (ε : Sorteio N) : Fin N → ℝ :=
  (normalizada_hermitiana N ε).eigenvalues
```

**def** `TGLExt.ALeiDeWignerEmProbabilidade.medidaEspectral`

> A MEDIDA ESPECTRAL EMPÍRICA: `μ_N = (1/N) Σᵢ δ_{λᵢ}`.

```lean
noncomputable def medidaEspectral (ε : Sorteio N) : Measure ℝ :=
  (N : ENNReal)⁻¹ • ∑ i, Measure.dirac (autovalores N ε i)
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.integral_medidaEspectral` (proof elided · prova elidida)

```lean
theorem integral_medidaEspectral (ε : Sorteio N) (f : ℝ → ℝ) :
    ∫ x, f x ∂(medidaEspectral N ε) = (∑ i, f (autovalores N ε i)) / N := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.traco_pow_autovalores` (proof elided · prova elidida)

> ★★★ O TRAÇO DAS POTÊNCIAS É A SOMA DAS POTÊNCIAS DOS AUTOVALORES (teorema espectral).

```lean
theorem traco_pow_autovalores (ε : Sorteio N) (m : ℕ) :
    ((normalizada N ε) ^ m).trace = ∑ i, autovalores N ε i ^ m := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.momento_e_integral` (proof elided · prova elidida)

> ★★★ O momento empírico é o momento da medida espectral empírica.

```lean
theorem momento_e_integral (ε : Sorteio N) (m : ℕ) :
    momento N m ε = ∫ x, x ^ m ∂(medidaEspectral N ε) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.momento_do_semicirculo` (proof elided · prova elidida)

> Os momentos do semicírculo de raio 2 (σ = 1) são os limites.

```lean
theorem momento_do_semicirculo (m : ℕ) :
    ∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x = momentoLimite m := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.a_lei_do_semicirculo_em_probabilidade` (proof elided · prova elidida)

> ★★★★ A LEI DO SEMICÍRCULO DE WIGNER EM PROBABILIDADE (pelos momentos).
>     Para a matriz de Wigner de sinais ±1 e todo `m`, todo `δ > 0`:
>     `P(|∫ xᵐ dμ_N − ∫ xᵐ ρ_sc| ≥ δ) → 0` quando `N → ∞`,
>     onde `μ_N` é a medida espectral empírica de `X/√N` e `ρ_sc` o semicírculo de raio 2.

```lean
theorem a_lei_do_semicirculo_em_probabilidade (m : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε =>
      δ ≤ |∫ x, x ^ m ∂(medidaEspectral N ε) - ∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x|))
      atTop (𝓝 0) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.os_momentos_esperados_convergem` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS ESPERADOS DA MEDIDA ESPECTRAL CONVERGEM AOS DO SEMICÍRCULO.

```lean
theorem os_momentos_esperados_convergem (m : ℕ) :
    Tendsto (fun N => esp N (fun ε => ∫ x, x ^ m ∂(medidaEspectral N ε))) atTop
      (𝓝 (∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x)) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.a_variancia_dos_momentos_vai_a_zero` (proof elided · prova elidida)

> ★★★★ A VARIÂNCIA DOS MOMENTOS DA MEDIDA ESPECTRAL VAI A ZERO.

```lean
theorem a_variancia_dos_momentos_vai_a_zero (m : ℕ) :
    Tendsto (fun N => var N (fun ε => ∫ x, x ^ m ∂(medidaEspectral N ε))) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.prob_ou` (proof elided · prova elidida)

```lean
theorem prob_ou (A B : Sorteio N → Prop) [DecidablePred A] [DecidablePred B] :
    prob N (fun ε => A ε ∨ B ε) ≤ prob N A + prob N B := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.prob_existe` (proof elided · prova elidida)

```lean
theorem prob_existe {ι : Type*} [DecidableEq ι] (s : Finset ι) (A : ι → Sorteio N → Prop)
    [∀ i, DecidablePred (A i)] :
    prob N (fun ε => ∃ i ∈ s, A i ε) ≤ ∑ i ∈ s, prob N (A i) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.continuous_semicirculo` (proof elided · prova elidida)

```lean
theorem continuous_semicirculo (σ : ℝ) : Continuous (semicirculo σ) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.integral_polinomio` (proof elided · prova elidida)

> O momento empírico de um polinômio é a combinação dos momentos.

```lean
theorem integral_polinomio (ε : Sorteio N) (p : Polynomial ℝ) :
    ∫ x, p.eval x ∂(medidaEspectral N ε)
      = ∑ i ∈ range (p.natDegree + 1), p.coeff i * momento N i ε := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.integral_polinomio_semicirculo` (proof elided · prova elidida)

```lean
theorem integral_polinomio_semicirculo (p : Polynomial ℝ) :
    ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x
      = ∑ i ∈ range (p.natDegree + 1), p.coeff i * momentoLimite i := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.polinomio_em_probabilidade` (proof elided · prova elidida)

> ★★★★ POLINÔMIOS: `∫ p dμ_N → ∫ p ρ_sc` em probabilidade, para todo polinômio `p`.

```lean
theorem polinomio_em_probabilidade (p : Polynomial ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |∫ x, p.eval x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x|)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.cota_do_polinomio` (proof elided · prova elidida)

```lean
theorem cota_do_polinomio (p : Polynomial ℝ) {x : ℝ} (hx : 1 ≤ |x|) :
    |p.eval x| ≤ (∑ i ∈ range (p.natDegree + 1), |p.coeff i|) * |x| ^ p.natDegree := …
```

**theorem** `TGLExt.ALeiDeWignerEmProbabilidade.a_medida_espectral_converge` (proof elided · prova elidida)

> ★★★★ A LEI DO SEMICÍRCULO DE WIGNER EM PROBABILIDADE, PARA A MATRIZ SIMÉTRICA DE SINAIS ±1
>     (diagonal incluída, medida uniforme): a medida espectral empírica `μ_N` de `X/√N` converge
>     fracamente, em probabilidade, ao semicírculo `ρ_sc(x) = √(4 − x²)/(2π)` em `[−2, 2]`.
>     Para toda `f : ℝ → ℝ` contínua e limitada e todo `δ > 0`:
>     `P(|∫ f dμ_N − ∫ f ρ_sc| ≥ δ) → 0` quando `N → ∞`.

```lean
theorem a_medida_espectral_converge (f : ℝ → ℝ) (hf : Continuous f) {B : ℝ}
    (hB : ∀ x, |f x| ≤ B) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |∫ x, f x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x|)) atTop (𝓝 0) := …
```

### `TGLExt.ALuzEAContencaoTotal` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzEAContencaoTotal.lean)

> # A luz é a contenção total; o atrator é o que a contenção não exclui
>
> Leitura [ONTO]: a ressonância é contenção; a luz, `spec(Δ) = {1}`, é a contenção total: o nome é o
> estado. O atrator é o que o sistema recusa ser; unicidade = maximalidade da contenção. A contenção
> é a condição do poder, e o poder é o que ela torna possível.
>
> Sobre `AFitaEARessonancia`, `OMeioDaContencao` e `OChaoEOConfinamento`.
>
> ## O que se tipa
>
> * ★★★ `o_atrator_e_o_que_a_contencao_nao_exclui`: com `H = Hᴴ` e um estacionário fiel `ρ`, os
>   estacionários são exatamente `X·ρ` com `X` no comutante de `{H, L_k, L_kᴴ}`. O comutante é o
>   esconderijo (o que nenhum corte separa).
> * ★★ `mais_cortes_menos_esconderijo` e ★★★ `a_unicidade_e_herdada_por_mais_contencao`: pôr cortes
>   só encolhe o comutante; se uma subfamília já o reduz a `ℂ·1`, a família inteira também. Com o
>   critério `o_atrator_e_unico_sse_nao_ha_esconderijo` (estacionário fiel), único ⇔ comutante
>   `ℂ·1`.
> * ★★★ `a_luz_nao_paga_corte_normal`: `c·1` é estacionária para todo Lindblad de saltos normais
>   (`LᴴL = LLᴴ`), com qualquer Hamiltoniano.
> * ★★★ `so_a_luz_nao_paga_os_dois_cortes`: no psíon, `σ` é anulado pelos geradores dos cortes
>   `s·Pz` e `s·Px` (`s ≠ 0`) se e somente se é múltiplo de `1`.
> * ★★★★ `a_luz_e_a_contencao_total`: para `ρ` fiel de traço um no psíon e `betatgl > 0`, são
>   equivalentes: (i) `ρ` é estacionário das duas leituras; (ii) `Δ_ρ = id` (`spec(Δ) = {1}`: a fita
>   não anda); (iii) `ρ = ½·1`. Na luz, todo `y ≠ 0` é linha, e a linha é `1`: o nome é o estado.
> * ★★ `a_luz_nao_custa_nada` e `as_duas_leituras_nao_movem_a_luz`: o fluxo de todo corte idempotente
>   e o fluxo das duas leituras deixam `c·1` parada em todo tempo.
>
> ## Paredes
>
> * ★★★ `o_decaimento_leva_ao_chao_e_nao_a_luz`: o salto de decaimento `σ⁻ = |0⟩⟨1|` (não normal)
>   não fixa `½·1`; o seu gerador anula o chão `Pz = |0⟩⟨0|`. O que vale para os cortes de leitura (a
>   luz fixa) não vale para todo salto.
> * [OPEN]: a unicidade como contenção máxima é tipada como monotonia (mais cortes ⇒ menos
>   comutante) e pelo critério do comutante; a forma de bicomutante (os cortes geram toda a álgebra)
>   não é tipada.
>
> ## A síntese
>
> ★★★★ `a_contencao_e_a_condicao_do_poder` reúne num só enunciado: confinado ⇔ chão e discreto, e o
> chão sozinho não dá o nome; corte idempotente ⇔ perda controlada; as duas leituras convergem à
> luz; sem preço o estacionário não é único, com preço é único, a lacuna some nos dois extremos de
> `betatgl` e é máxima no meio; no psíon, único ⇔ sem esconderijo; na luz `Δ = id`.
>
> O acoplamento é `betatgl`. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.ALuzEAContencaoTotal.o_atrator_e_o_que_a_contencao_nao_exclui` (proof elided · prova elidida)

> ★★★ O ATRATOR É O QUE A CONTENÇÃO NÃO EXCLUI: com `H = Hᴴ` e um estacionário fiel `ρ`, uma
>     matriz `σ` é estacionária se e somente se `σ = X·ρ` com `X` no comutante de `{H, L_k, L_kᴴ}`.

```lean
theorem o_atrator_e_o_que_a_contencao_nao_exclui (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (σ : Matrix ι ι ℂ) :
    lind H L σ = 0 ↔ ∃ X : Matrix ι ι ℂ, NoComutante H L X ∧ σ = X * ρ := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.mais_cortes_menos_esconderijo` (proof elided · prova elidida)

> ★★ MAIS CORTES, MENOS ESCONDERIJO: o que comuta com uma família maior de cortes comuta com
>     toda subfamília.

```lean
theorem mais_cortes_menos_esconderijo {m' : ℕ} (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (e : Fin m' → Fin m) (X : Matrix ι ι ℂ) (h : NoComutante H L X) :
    NoComutante H (L ∘ e) X := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.a_unicidade_e_herdada_por_mais_contencao` (proof elided · prova elidida)

> ★★★ A UNICIDADE É HERDADA POR MAIS CONTENÇÃO: se uma subfamília de cortes já não deixa
>     esconderijo, a família inteira também não.

```lean
theorem a_unicidade_e_herdada_por_mais_contencao {m' : ℕ} (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (e : Fin m' → Fin m)
    (h : ∀ X : Matrix ι ι ℂ, NoComutante H (L ∘ e) X → ∃ c : ℂ, X = c • 1) :
    ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1 := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.unicidade_e_contencao_maxima` (proof elided · prova elidida)

> ★★★ A UNICIDADE PASSA À FAMÍLIA MAIOR: com `H = Hᴴ` e `ρ` fiel de traço um, estacionário da
>     subfamília `L ∘ e` e da família `L`, se `ρ` é o único estacionário de traço um da subfamília,
>     é também o da família inteira.

```lean
theorem unicidade_e_contencao_maxima {m' : ℕ} (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (e : Fin m' → Fin m) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (hst' : lind H (L ∘ e) ρ = 0)
    (huniq : ∀ σ : Matrix ι ι ℂ, lind H (L ∘ e) σ = 0 → trace σ = 1 → σ = ρ) :
    ∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = ρ := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.a_luz_nao_paga_corte_normal` (proof elided · prova elidida)

> ★★★ A LUZ NÃO PAGA CORTE NORMAL: com cortes normais (`LᴴL = LLᴴ`) e qualquer Hamiltoniano,
>     `c·1` é estacionária.

```lean
theorem a_luz_nao_paga_corte_normal (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ * L k = L k * (L k)ᴴ) (c : ℂ) : lind H L (c • 1) = 0 := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.o_corte_autoadjunto_e_normal` (proof elided · prova elidida)

> Um corte autoadjunto é normal.

```lean
theorem o_corte_autoadjunto_e_normal (C : Matrix ι ι ℂ) (hH : Cᴴ = C) : Cᴴ * C = C * Cᴴ := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.o_corte_fixa_o_que_comuta` (proof elided · prova elidida)

> Com `C² = C`, `Cᴴ = C` e `s ≠ 0`, o gerador do salto `s·C` se anula exatamente no que comuta com
>     o corte.

```lean
theorem o_corte_fixa_o_que_comuta (C : Matrix ι ι ℂ) (hC : C * C = C) (hH : Cᴴ = C) (s : ℝ)
    (hs : s ≠ 0) (σ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) σ = 0 ↔ C * σ = σ * C := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.so_a_luz_nao_paga_os_dois_cortes` (proof elided · prova elidida)

> ★★★ SÓ A LUZ NÃO PAGA OS DOIS CORTES: no psíon, um estado é fixo pelos cortes `s·Pz` e
>     `s·Px` (`s ≠ 0`; no kernel `s = √betatgl`) se e somente se é múltiplo de `1`.

```lean
theorem so_a_luz_nao_paga_os_dois_cortes (s : ℝ) (hs : s ≠ 0) (σ : Matrix Bool Bool ℂ) :
    (geradorDe ((s : ℂ) • Pz) σ = 0 ∧ geradorDe ((s : ℂ) • Px) σ = 0) ↔
      ∃ c : ℂ, σ = c • 1 := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.o_traco_fixa_a_luz` (proof elided · prova elidida)

> O traço fixa o múltiplo: `tr(c·1) = 1` no psíon dá `c = ½`.

```lean
theorem o_traco_fixa_a_luz (c : ℂ) (h : trace (c • (1 : Matrix Bool Bool ℂ)) = 1) :
    c • (1 : Matrix Bool Bool ℂ) = umAbsoluto := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.na_luz_o_modular_e_a_identidade` (proof elided · prova elidida)

> Na luz o modular é a identidade.

```lean
theorem na_luz_o_modular_e_a_identidade (y : Matrix Bool Bool ℂ) :
    TGLExt.Delta umAbsoluto y = y := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.o_modular_trivial_comuta_com_tudo` (proof elided · prova elidida)

> Um estado fiel cujo modular é a identidade comuta com tudo.

```lean
theorem o_modular_trivial_comuta_com_tudo (ρ : Matrix Bool Bool ℂ) (hρ : ρ.PosDef)
    (h : ∀ y, TGLExt.Delta ρ y = y) (y : Matrix Bool Bool ℂ) : ρ * y = y * ρ := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.a_luz_e_a_contencao_total` (proof elided · prova elidida)

> ★★★★ A LUZ É A CONTENÇÃO TOTAL. Para `ρ` fiel de traço um no psíon (e `betatgl > 0`), são
>     equivalentes: (i) `ρ` é estacionário das duas leituras; (ii) o modular de `ρ` é a
>     identidade (`spec(Δ) = {1}`, a fita não anda); (iii) `ρ = ½·1`. E na luz todo `y ≠ 0` é uma
>     linha, sempre com o nome `1`: o nome é o estado.

```lean
theorem a_luz_e_a_contencao_total (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix Bool Bool ℂ)
    (hρ : ρ.PosDef) (hρt : trace ρ = 1) :
    ((gerImp Pz betatgl ρ + gerImp Px betatgl ρ = 0) ↔ ρ = umAbsoluto) ∧
      ((∀ y, TGLExt.Delta ρ y = y) ↔ ρ = umAbsoluto) ∧
      (∀ y : Matrix Bool Bool ℂ, y ≠ 0 → Linha umAbsoluto 1 y) ∧
      (∀ (lam : ℂ) (y : Matrix Bool Bool ℂ), Linha umAbsoluto lam y → lam = 1) := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.a_luz_nao_custa_nada` (proof elided · prova elidida)

> ★★ A LUZ NÃO CUSTA NADA: o fluxo de todo corte idempotente deixa `c·1` parada.

```lean
theorem a_luz_nao_custa_nada (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ) (c : ℂ) :
    fluxoDe C a b t (c • 1) = c • 1 := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.as_duas_leituras_nao_movem_a_luz` (proof elided · prova elidida)

> ★★ E o fluxo das duas leituras também deixa `c·1` parada, em todo tempo.

```lean
theorem as_duas_leituras_nao_movem_a_luz (betatgl t : ℝ) (c : ℂ) :
    fluxoDasDuas betatgl t (c • 1) = c • 1 := …
```

**def** `TGLExt.ALuzEAContencaoTotal.decaimento`

> O salto de decaimento `σ⁻ = |0⟩⟨1|` (leva `true` em `false`).

```lean
def decaimento : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = false ∧ j = true then 1 else 0)
```

**theorem** `TGLExt.ALuzEAContencaoTotal.o_decaimento_leva_ao_chao_e_nao_a_luz` (proof elided · prova elidida)

> ★★★ PAREDE: O DECAIMENTO FIXA O CHÃO E NÃO A LUZ. O salto `σ⁻` não é normal; o seu gerador
>     não fixa `½·1` (nem `c·1`, `c ≠ 0`), e fixa o chão `Pz = |0⟩⟨0|`.

```lean
theorem o_decaimento_leva_ao_chao_e_nao_a_luz :
    decaimentoᴴ * decaimento ≠ decaimento * decaimentoᴴ ∧
      (∀ c : ℂ, c ≠ 0 → geradorDe decaimento (c • 1) ≠ 0) ∧
      geradorDe decaimento Pz = 0 ∧ geradorDe decaimento umAbsoluto ≠ 0 := …
```

**theorem** `TGLExt.ALuzEAContencaoTotal.a_contencao_e_a_condicao_do_poder` (proof elided · prova elidida)

> ★★★★ A CONTENÇÃO É A CONDIÇÃO DO PODER, para `ω > 0`. (1) Confinado ⇔ chão e discreto; confinado
>     dá o nome; há espectro com chão, não discreto e sem nome. (2) Corte autoadjunto `s·C`, `s ≠ 0`:
>     perda controlada ⇔ `C² = C`. (3) As duas leituras levam todo estado de traço um à luz. (4) Com
>     `betatgl = 0`, `Px` é estacionário de traço um distinto da luz; com `betatgl > 0` o único é a
>     luz; a lacuna some nos dois extremos e é máxima no meio (`betatgl = 4ω`). (5) No psíon, com
>     `H = Hᴴ`, dois saltos e `ρ` fiel de traço um estacionário: único ⇔ sem esconderijo, e os
>     estacionários são os `X·ρ`. (6) Na luz `Δ = id` e toda linha tem valor `1`.

```lean
theorem a_contencao_e_a_condicao_do_poder (ω : ℝ) (hω : 0 < ω) :
    -- (1) o chão
    (∀ E : ℕ → ℝ, Confinado E ↔ TemChao E ∧ Discreto E) ∧
    (∀ E : ℕ → ℝ, Confinado E → TemNomeMinimo E) ∧
    (∃ E : ℕ → ℝ, TemChao E ∧ ¬ Discreto E ∧ ¬ TemNomeMinimo E) ∧
    -- (2) o corte
    (∀ C : Matrix Bool Bool ℂ, Cᴴ = C → ∀ s : ℝ, s ≠ 0 →
      ((∃ κ : ℂ, κ ≠ 0 ∧ ∀ ρ, geradorDe ((s : ℂ) • C) ρ = κ • (leituraDe C ρ - ρ)) ↔
        C * C = C)) ∧
    -- (3) a convergência à luz
    (∀ b : ℝ, 0 < b → ∀ ρ : Matrix Bool Bool ℂ, trace ρ = 1 → ∀ i j : Bool,
      Tendsto (fun t => fluxoDasDuas b t ρ i j) atTop (𝓝 (umAbsoluto i j))) ∧
    -- (4) o preço
    (lindPsion 0 ω Px = 0 ∧ Px ≠ umAbsoluto ∧ trace Px = 1) ∧
    (∀ b : ℝ, 0 < b → ∀ σ : Matrix Bool Bool ℂ, lindPsion b ω σ = 0 → trace σ = 1 →
      σ = umAbsoluto) ∧
    Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun b => lacuna b ω) atTop (𝓝 0) ∧
    lacuna (4 * ω) ω = ω ∧ (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) ∧
    -- (5) o atrator
    (∀ (H : Matrix Bool Bool ℂ), Hᴴ = H → ∀ (L : Fin 2 → Matrix Bool Bool ℂ)
      (ρ : Matrix Bool Bool ℂ), ρ.PosDef → trace ρ = 1 → lind H L ρ = 0 →
      ((∀ σ, lind H L σ = 0 → trace σ = 1 → σ = ρ) ↔
        (∀ X, NoComutante H L X → ∃ c : ℂ, X = c • 1)) ∧
      (∀ σ, lind H L σ = 0 ↔ ∃ X, NoComutante H L X ∧ σ = X * ρ)) ∧
    -- (6) a luz
    (∀ y : Matrix Bool Bool ℂ, TGLExt.Delta umAbsoluto y = y) ∧
    (∀ (lam : ℂ) (y : Matrix Bool Bool ℂ), Linha umAbsoluto lam y → lam = 1) := …
```

### `TGLExt.ALuzEASimetriaCPT` · v421 · 137 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzEASimetriaCPT.lean)

> # A luz é a simetria combinada da propagação e da estagnação, em dinâmica = CPT
>
> Leitura [ONTO]: a luz é a simetria combinada da propagação e da estagnação; o par de sinais opostos
> conserva o momento angular, e por isso o espelho `J` mapeia a álgebra pela simetria da partição; o
> colapso é a leitura da fita; `J` é o índice, o que o índice faz na torre de Jones. A leitura não é
> enunciado dos teoremas abaixo, que são sobre as velocidades, o plano `(ct, x)`, o par de dois
> níveis, as partições de classes iguais e a fita.
>
> Os teoremas são gerais: para toda abertura `c, s > 0` do par (alguns para todo `c` e todo `s`
> reais), toda relação de equivalência de classes iguais e toda rapidez; as paredes também são
> teoremas. O módulo usa só a Mathlib, a leitura `TGLExt.OGravitonEAImagemDaLeitura.leituraDe` (por
> `TGLExt.OParLigadoEOSuperoperadorDeLeitura`) e a torre da fita, `TGLExt.JonesTowerZ`.
>
> ## 1–3. A luz e a CPT (o plano da cunha, `(ct, x)`)
>
> * ★★★ `a_luz_e_a_simetria_combinada`: para `c > 0`, uma velocidade `u` é fixa por todo impulso
>   (`u ⊕ v = u` para todo `|v| < c`) e tem ritmo próprio nulo (`1 − u²/c² = 0`) se e só se
>   `u = ±c`. P e T, cada um sozinho, trocam `c` por `−c`, e a combinação PT fixa `c`; nas
>   velocidades, P e T são a mesma troca de sinal, e PT é a identidade.
> * ★★★ `a_luz_e_a_unica_direcao_que_o_impulso_conserva`: um vetor não nulo do plano gera uma reta
>   que todo impulso conserva se e só se o seu intervalo é zero. Nos dois raios o impulso dilata por
>   `e^{r}` e por `e^{−r}` (`nos_raios_o_impulso_dilata_com_sinais_opostos`), e o intervalo de todo
>   vetor não muda (`o_intervalo_estagna`).
> * ★★★ `so_a_reflexao_combinada_comuta_com_a_dinamica`: entre `{1, P, T, PT}`, só `1` e `PT` comutam
>   com todo impulso (P e T, sozinhos, invertem a dinâmica).
> * ★★★★ `a_dinamica_no_meio_giro_imaginario_e_pt`: o impulso de rapidez complexa `iπ` é `PT`, e o de
>   `2πi` é `1`. O impulso de rapidez imaginária `iθ` é a rotação de ângulo `θ` do plano euclidiano
>   `(τ, x)`, com `ct = −iτ` (`o_impulso_imaginario_e_rotacao`). [KNOWN: Bisognano e Wichmann, 1975]
>   a conjugação modular da cunha é a CPT composta com uma rotação de π. No kernel, para o campo
>   livre de Maxwell, a conjugação antiunitária de `TGLExt.F1Fecho394.CanonicalWedge` é a helicidade
>   no meio giro composta com a reflexão `Theta` (`TGLExt.F1Fecho394.ScreenGeometricReflectionR4`),
>   `Theta` inverte as translações (`TGLExt.F1Fecho394.ScreenChargeConjugationR2`), e essa
>   conjugação comuta com os impulsos da cunha (`TGLExt.F1Fecho394.CanonicalWedgeFlowR2`) e leva a
>   translação por `a` na translação pela reflexão de `a` na cunha
>   (`TGLExt.F1Fecho394.WedgeReflectionTranslations`); esses módulos não são importados aqui.
> * ★★★ `a_cpt_conserva_a_propagacao_e_inverte_o_angulo`: com `cpt v = −v̄` (a conjugação complexa
>   composta com `PT`), `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`: a rapidez real fica e a
>   imaginária troca de sinal. No par, `J Δ^{it} J = Δ^{it}` é o quarto item de
>   `o_gerador_mod …

**def** `TGLExt.ALuzEASimetriaCPT.compoe`

> A composição relativística das velocidades (o impulso visto nas velocidades).

```lean
noncomputable def compoe (c u v : ℝ) : ℝ := (u + v) / (1 + u * v / c ^ 2)
```

**def** `TGLExt.ALuzEASimetriaCPT.paridadeV`

> A paridade nas velocidades.

```lean
def paridadeV (u : ℝ) : ℝ := -u
```

**def** `TGLExt.ALuzEASimetriaCPT.tempoV`

> A inversão do tempo nas velocidades (`dx/dt` troca de sinal).

```lean
def tempoV (u : ℝ) : ℝ := -u
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_luz_nao_e_movida` (proof elided · prova elidida)

```lean
theorem a_luz_nao_e_movida (c v : ℝ) (hc : 0 < c) (hv : |v| < c) :
    compoe c c v = c ∧ compoe c (-c) v = -c := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.so_a_luz_fica` (proof elided · prova elidida)

```lean
theorem so_a_luz_fica (c u : ℝ) (hc : 0 < c) :
    (∀ v, |v| < c → compoe c u v = u) ↔ (u = c ∨ u = -c) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_ritmo_proprio_da_luz_e_nulo` (proof elided · prova elidida)

> O ritmo próprio da luz é nulo: `1 − u²/c² = 0` exatamente nas duas luzes.

```lean
theorem o_ritmo_proprio_da_luz_e_nulo (c u : ℝ) (hc : 0 < c) :
    1 - u ^ 2 / c ^ 2 = 0 ↔ (u = c ∨ u = -c) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.p_e_t_trocam_as_luzes_e_pt_fixa` (proof elided · prova elidida)

> A paridade e a inversão do tempo, sozinhas, trocam as duas luzes; a combinação fixa cada uma.

```lean
theorem p_e_t_trocam_as_luzes_e_pt_fixa (c : ℝ) :
    paridadeV c = -c ∧ tempoV c = -c ∧ paridadeV (tempoV c) = c ∧ paridadeV (tempoV (-c)) = -c := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_paridade_respeita_a_composicao` (proof elided · prova elidida)

> A paridade é simetria da composição (o impulso de `−v` visto no espelho).

```lean
theorem a_paridade_respeita_a_composicao (c u v : ℝ) :
    paridadeV (compoe c u v) = compoe c (paridadeV u) (paridadeV v) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_luz_e_a_simetria_combinada` (proof elided · prova elidida)

> ★★★ **A LUZ É A SIMETRIA COMBINADA DA PROPAGAÇÃO E DA ESTAGNAÇÃO** (nas velocidades).
>     Para `c > 0`: uma velocidade `u` é fixa por todo impulso (`u ⊕ v = u` para todo `|v| < c`:
>     a estagnação, nada a move) e tem ritmo próprio nulo (`1 − u²/c² = 0`: o relógio dela não anda)
>     se e só se `u = ±c` (a propagação máxima). E cada luz é fixa pela combinação PT, enquanto P e T,
>     cada um sozinho, a trocam pela outra (`c ≠ −c`).

```lean
theorem a_luz_e_a_simetria_combinada (c : ℝ) (hc : 0 < c) :
    (∀ u : ℝ, ((∀ v, |v| < c → compoe c u v = u) ∧ 1 - u ^ 2 / c ^ 2 = 0) ↔ (u = c ∨ u = -c)) ∧
    paridadeV (tempoV c) = c ∧ paridadeV c ≠ c ∧ tempoV c ≠ c := …
```

**def** `TGLExt.ALuzEASimetriaCPT.impulso`

> O impulso de rapidez `r` nas coordenadas `(ct, x)`.

```lean
noncomputable def impulso (r : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cosh r, Real.sinh r; Real.sinh r, Real.cosh r]
```

**def** `TGLExt.ALuzEASimetriaCPT.matP`

> A paridade `x ↦ −x`.

```lean
def matP : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
```

**def** `TGLExt.ALuzEASimetriaCPT.matT`

> A inversão do tempo `t ↦ −t`.

```lean
def matT : Matrix (Fin 2) (Fin 2) ℝ := !![-1, 0; 0, 1]
```

**def** `TGLExt.ALuzEASimetriaCPT.matPT`

> A reflexão combinada `PT : (t, x) ↦ (−t, −x)`.

```lean
def matPT : Matrix (Fin 2) (Fin 2) ℝ := !![-1, 0; 0, -1]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.matP_mul_matT` (proof elided · prova elidida)

```lean
theorem matP_mul_matT : matP * matT = matPT := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.impulso_add` (proof elided · prova elidida)

```lean
theorem impulso_add (r s : ℝ) : impulso r * impulso s = impulso (r + s) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.impulso_zero` (proof elided · prova elidida)

```lean
theorem impulso_zero : impulso 0 = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.p_e_t_invertem_a_dinamica_e_pt_conserva` (proof elided · prova elidida)

> A paridade inverte o impulso; a inversão do tempo também; a combinação o conserva.

```lean
theorem p_e_t_invertem_a_dinamica_e_pt_conserva (r : ℝ) :
    matP * impulso r * matP = impulso (-r) ∧ matT * impulso r * matT = impulso (-r) ∧
      matPT * impulso r * matPT = impulso r := …
```

**inductive** `TGLExt.ALuzEASimetriaCPT.Reflexao`

> As quatro reflexões do plano da cunha.

```lean
inductive Reflexao
  | um | p | t | pt
  deriving DecidableEq
```

**def** `TGLExt.ALuzEASimetriaCPT.Reflexao.mat`

> A matriz de cada reflexão.

```lean
def Reflexao.mat : Reflexao → Matrix (Fin 2) (Fin 2) ℝ
  | .um => 1
  | .p => matP
  | .t => matT
  | .pt => matPT
```

**theorem** `TGLExt.ALuzEASimetriaCPT.so_a_reflexao_combinada_comuta_com_a_dinamica` (proof elided · prova elidida)

> ★★★ **SÓ A REFLEXÃO COMBINADA COMUTA COM A DINÂMICA**: entre as quatro reflexões
>     `{1, P, T, PT}`, as que comutam com todo impulso são exatamente `1` e `PT`.

```lean
theorem so_a_reflexao_combinada_comuta_com_a_dinamica (g : Reflexao) :
    (∀ r, g.mat * impulso r = impulso r * g.mat) ↔ (g = .um ∨ g = .pt) := …
```

**def** `TGLExt.ALuzEASimetriaCPT.raioDir`

> O raio de luz que vai para a direita e o que vai para a esquerda.

```lean
def raioDir (a : ℝ) : Fin 2 → ℝ := ![a, a]
```

**def** `TGLExt.ALuzEASimetriaCPT.raioEsq`

```lean
def raioEsq (a : ℝ) : Fin 2 → ℝ := ![a, -a]
```

**def** `TGLExt.ALuzEASimetriaCPT.intervalo`

> O intervalo `(ct)² − x²`.

```lean
def intervalo (w : Fin 2 → ℝ) : ℝ := w 0 ^ 2 - w 1 ^ 2
```

**theorem** `TGLExt.ALuzEASimetriaCPT.nos_raios_o_impulso_dilata_com_sinais_opostos` (proof elided · prova elidida)

> Nos raios, o impulso só DILATA, com expoentes opostos: `e^{r}` num, `e^{−r}` no outro.

```lean
theorem nos_raios_o_impulso_dilata_com_sinais_opostos (r a : ℝ) :
    impulso r *ᵥ raioDir a = Real.exp r • raioDir a ∧
      impulso r *ᵥ raioEsq a = Real.exp (-r) • raioEsq a := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_intervalo_estagna` (proof elided · prova elidida)

> O intervalo não muda pelo impulso (a estagnação do invariante).

```lean
theorem o_intervalo_estagna (r : ℝ) (w : Fin 2 → ℝ) : intervalo (impulso r *ᵥ w) = intervalo w := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_luz_e_a_unica_direcao_que_o_impulso_conserva` (proof elided · prova elidida)

> ★★★ **A LUZ É A ÚNICA DIREÇÃO QUE A DINÂMICA CONSERVA**: um vetor não nulo do plano
>     `(ct, x)` gera uma reta que todo impulso conserva se e só se ele é nulo (intervalo zero).

```lean
theorem a_luz_e_a_unica_direcao_que_o_impulso_conserva (w : Fin 2 → ℝ) (hw : w ≠ 0) :
    (∀ r, ∃ μ : ℝ, impulso r *ᵥ w = μ • w) ↔ intervalo w = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.as_reflexoes_nos_raios` (proof elided · prova elidida)

> P troca os raios; T também (com o sinal); PT leva cada raio nele mesmo.

```lean
theorem as_reflexoes_nos_raios (a : ℝ) :
    matP *ᵥ raioDir a = raioEsq a ∧ matT *ᵥ raioDir a = raioEsq (-a) ∧
      matPT *ᵥ raioDir a = raioDir (-a) ∧ matPT *ᵥ raioEsq a = raioEsq (-a) := …
```

**def** `TGLExt.ALuzEASimetriaCPT.impulsoC`

> O impulso de rapidez complexa `z` (rapidez real = propagação; imaginária = ângulo).

```lean
noncomputable def impulsoC (z : ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![Complex.cosh z, Complex.sinh z; Complex.sinh z, Complex.cosh z]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.impulsoC_add` (proof elided · prova elidida)

```lean
theorem impulsoC_add (z w : ℂ) : impulsoC z * impulsoC w = impulsoC (z + w) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.impulsoC_real` (proof elided · prova elidida)

```lean
theorem impulsoC_real (r : ℝ) : impulsoC (r : ℂ) = (impulso r).map (fun x : ℝ => (x : ℂ)) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_dinamica_no_meio_giro_imaginario_e_pt` (proof elided · prova elidida)

> ★★★★ **A DINÂMICA NO MEIO GIRO IMAGINÁRIO É A REFLEXÃO COMBINADA**: o impulso de rapidez
>     complexa `iπ` é `−1`, isto é, `PT : (t, x) ↦ (−t, −x)`, e o de `2πi` é `1`.
>     [KNOWN: Bisognano e Wichmann, 1975] a conjugação modular da cunha é a CPT composta com uma
>     rotação de π.

```lean
theorem a_dinamica_no_meio_giro_imaginario_e_pt :
    impulsoC (Real.pi * I) = matPT.map (fun x : ℝ => (x : ℂ)) ∧
      impulsoC (2 * Real.pi * I) = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.nos_raios_a_fase_tem_sinais_opostos` (proof elided · prova elidida)

> Nos raios, o impulso complexo é a fase com sinais opostos: `e^{z}` num, `e^{−z}` no outro;
>     no ângulo imaginário `θ`, as fases `e^{iθ}` e `e^{−iθ}`.

```lean
theorem nos_raios_a_fase_tem_sinais_opostos (z : ℂ) :
    impulsoC z *ᵥ ![1, 1] = Complex.exp z • ![1, 1] ∧
      impulsoC z *ᵥ ![1, -1] = Complex.exp (-z) • ![1, -1] := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_impulso_imaginario_e_rotacao` (proof elided · prova elidida)

> O impulso de rapidez imaginária é uma rotação: na coordenada euclidiana `ct = −iτ`, a rapidez
>     `iθ` gira o plano `(τ, x)` pelo ângulo `θ`.

```lean
theorem o_impulso_imaginario_e_rotacao (θ τ x : ℝ) :
    impulsoC (θ * I) *ᵥ ![-(τ * I), x] =
      ![-(((τ * Real.cos θ - x * Real.sin θ : ℝ) : ℂ) * I), ((τ * Real.sin θ + x * Real.cos θ : ℝ) : ℂ)] := …
```

**def** `TGLExt.ALuzEASimetriaCPT.cpt`

> A CPT antiunitária no plano: conjugação complexa composta com `PT`.

```lean
def cpt (v : Fin 2 → ℂ) : Fin 2 → ℂ := fun i => -(star (v i))
```

**theorem** `TGLExt.ALuzEASimetriaCPT.cpt_involutivo` (proof elided · prova elidida)

```lean
theorem cpt_involutivo (v : Fin 2 → ℂ) : cpt (cpt v) = v := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_cpt_conserva_a_propagacao_e_inverte_o_angulo` (proof elided · prova elidida)

> ★★★ **A CPT CONSERVA A PROPAGAÇÃO E INVERTE O ÂNGULO**: com `cpt v = −v̄`,
>     `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`. Na rapidez real nada muda; na imaginária o sinal se
>     inverte. No par, `J Δ^{it} J = Δ^{it}` é o quarto item de
>     `o_gerador_modular_e_o_momento_angular_total`.

```lean
theorem a_cpt_conserva_a_propagacao_e_inverte_o_angulo (z : ℂ) (v : Fin 2 → ℂ) :
    cpt (impulsoC z *ᵥ cpt v) = impulsoC ((starRingEnd ℂ) z) *ᵥ v := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_cpt_e_o_impulso_real` (proof elided · prova elidida)

```lean
theorem a_cpt_e_o_impulso_real (r : ℝ) (v : Fin 2 → ℂ) :
    cpt (impulsoC r *ᵥ cpt v) = impulsoC r *ᵥ v := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.no_angulo_de_miguel_as_fases_abrem_com_sinais_opostos` (proof elided · prova elidida)

> Com `betatgl ≤ 1` e `θ = arcsin √betatgl` (o ângulo de Miguel quando `betatgl` é o
>     acoplamento): `e^{iθ}` tem parte imaginária `√betatgl`, e `e^{−iθ}`, `−√betatgl`.

```lean
theorem no_angulo_de_miguel_as_fases_abrem_com_sinais_opostos (betatgl : ℝ) (h1 : betatgl ≤ 1) :
    (Complex.exp ((Real.arcsin (Real.sqrt betatgl) : ℂ) * I)).im = Real.sqrt betatgl ∧
      (Complex.exp (-((Real.arcsin (Real.sqrt betatgl) : ℂ) * I))).im = -Real.sqrt betatgl := …
```

**abbrev** `TGLExt.ALuzEASimetriaCPT.V`

> Os vetores de `ℂ² ⊗ ℂ²` escritos como matrizes: `η i j` é o coeficiente de `|i j⟩`.

```lean
abbrev V := Matrix (Fin 2) (Fin 2) ℂ
```

**def** `TGLExt.ALuzEASimetriaCPT.ip`

> O produto interno (Hilbert–Schmidt).

```lean
def ip (ξ η : V) : ℂ := (ξᴴ * η).trace
```

**def** `TGLExt.ALuzEASimetriaCPT.Zm`

> O spin `Z` e a troca `X`.

```lean
def Zm : V := !![1, 0; 0, -1]
```

**def** `TGLExt.ALuzEASimetriaCPT.Xm`

```lean
def Xm : V := !![0, 1; 1, 0]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Zm_00` (proof elided · prova elidida)

```lean
@[simp] theorem Zm_00 : Zm 0 0 = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Zm_01` (proof elided · prova elidida)

```lean
@[simp] theorem Zm_01 : Zm 0 1 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Zm_10` (proof elided · prova elidida)

```lean
@[simp] theorem Zm_10 : Zm 1 0 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Zm_11` (proof elided · prova elidida)

```lean
@[simp] theorem Zm_11 : Zm 1 1 = -1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_00` (proof elided · prova elidida)

```lean
@[simp] theorem Xm_00 : Xm 0 0 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_01` (proof elided · prova elidida)

```lean
@[simp] theorem Xm_01 : Xm 0 1 = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_10` (proof elided · prova elidida)

```lean
@[simp] theorem Xm_10 : Xm 1 0 = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_11` (proof elided · prova elidida)

```lean
@[simp] theorem Xm_11 : Xm 1 1 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_mul_Xm` (proof elided · prova elidida)

```lean
theorem Xm_mul_Xm : Xm * Xm = 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_conjTranspose` (proof elided · prova elidida)

```lean
theorem Xm_conjTranspose : Xmᴴ = Xm := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.Xm_transpose` (proof elided · prova elidida)

```lean
theorem Xm_transpose : Xmᵀ = Xm := …
```

**def** `TGLExt.ALuzEASimetriaCPT.ladoA`

> `a ⊗ 1` age à esquerda; `1 ⊗ b` age por `η ↦ η bᵀ`.

```lean
def ladoA (a η : V) : V := a * η
```

**def** `TGLExt.ALuzEASimetriaCPT.ladoB`

```lean
def ladoB (b η : V) : V := η * bᵀ
```

**def** `TGLExt.ALuzEASimetriaCPT.par`

> O par de sinais opostos `Ψ = c |01⟩ + s |10⟩`.

```lean
def par (c s : ℝ) : V := !![0, (c : ℂ); (s : ℂ), 0]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.par_00` (proof elided · prova elidida)

```lean
@[simp] theorem par_00 (c s : ℝ) : par c s 0 0 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.par_01` (proof elided · prova elidida)

```lean
@[simp] theorem par_01 (c s : ℝ) : par c s 0 1 = c := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.par_10` (proof elided · prova elidida)

```lean
@[simp] theorem par_10 (c s : ℝ) : par c s 1 0 = s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.par_11` (proof elided · prova elidida)

```lean
@[simp] theorem par_11 (c s : ℝ) : par c s 1 1 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.os_sinais_sao_opostos` (proof elided · prova elidida)

> ★ **OS SINAIS SÃO OPOSTOS**: o spin de `A` sobre o par é menos o spin de `B`; o momento angular
>     total `Z ⊗ 1 + 1 ⊗ Z` anula o par.

```lean
theorem os_sinais_sao_opostos (c s : ℝ) :
    ladoA Zm (par c s) = -(ladoB Zm (par c s)) ∧ ladoA Zm (par c s) + ladoB Zm (par c s) = 0 := …
```

**def** `TGLExt.ALuzEASimetriaCPT.giro`

> O giro de ângulo `φ` gerado por `Z`: `e^{iφZ} = diag(e^{iφ}, e^{−iφ})` (`φ` complexo: real = giro,
>     imaginário = escala).

```lean
noncomputable def giro (φ : ℂ) : V := Matrix.diagonal ![Complex.exp (φ * I), Complex.exp (-(φ * I))]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_00` (proof elided · prova elidida)

```lean
@[simp] theorem giro_00 (φ : ℂ) : giro φ 0 0 = Complex.exp (φ * I) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_01` (proof elided · prova elidida)

```lean
@[simp] theorem giro_01 (φ : ℂ) : giro φ 0 1 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_10` (proof elided · prova elidida)

```lean
@[simp] theorem giro_10 (φ : ℂ) : giro φ 1 0 = 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_11` (proof elided · prova elidida)

```lean
@[simp] theorem giro_11 (φ : ℂ) : giro φ 1 1 = Complex.exp (-(φ * I)) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_transpose` (proof elided · prova elidida)

```lean
theorem giro_transpose (φ : ℂ) : (giro φ)ᵀ = giro φ := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.giro_add` (proof elided · prova elidida)

```lean
theorem giro_add (φ ψ : ℂ) : giro φ * giro ψ = giro (φ + ψ) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_par_conserva_o_momento_angular` (proof elided · prova elidida)

> ★ **O PAR CONSERVA O MOMENTO ANGULAR**: o giro conjunto `e^{iφ(Z⊗1 + 1⊗Z)}` fixa o par em
>     TODO ângulo `φ` (inclusive o de Miguel e o meio giro).

```lean
theorem o_par_conserva_o_momento_angular (c s : ℝ) (φ : ℂ) :
    ladoA (giro φ) (ladoB (giro φ) (par c s)) = par c s := …
```

**def** `TGLExt.ALuzEASimetriaCPT.dM`

> A raiz do operador modular: `diag(√c/√s, √s/√c)`.

```lean
noncomputable def dM (c s : ℝ) : V :=
  Matrix.diagonal ![((Real.sqrt c / Real.sqrt s : ℝ) : ℂ), ((Real.sqrt s / Real.sqrt c : ℝ) : ℂ)]
```

**def** `TGLExt.ALuzEASimetriaCPT.meioDelta`

> `Δ^{1/2}`, `Δ` e `J` do par.

```lean
noncomputable def meioDelta (c s : ℝ) (η : V) : V := dM c s * η * dM c s
```

**def** `TGLExt.ALuzEASimetriaCPT.delta`

```lean
noncomputable def delta (c s : ℝ) (η : V) : V := (dM c s * dM c s) * η * (dM c s * dM c s)
```

**def** `TGLExt.ALuzEASimetriaCPT.jota`

```lean
def jota (η : V) : V := Xm * ηᴴ * Xm
```

**theorem** `TGLExt.ALuzEASimetriaCPT.dM_conjTranspose` (proof elided · prova elidida)

```lean
theorem dM_conjTranspose (c s : ℝ) : (dM c s)ᴴ = dM c s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.raiz_ne` (proof elided · prova elidida)

```lean
theorem raiz_ne (x : ℝ) (hx : 0 < x) : ((Real.sqrt x : ℝ) : ℂ) ≠ 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.raiz_sq` (proof elided · prova elidida)

```lean
theorem raiz_sq (x : ℝ) (hx : 0 ≤ x) : (x : ℂ) = ((Real.sqrt x : ℝ) : ℂ) ^ 2 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.par_mul_dM` (proof elided · prova elidida)

```lean
theorem par_mul_dM (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    par c s * dM c s = ((Real.sqrt c * Real.sqrt s : ℝ) : ℂ) • Xm := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.escala_dM_mul_Xm` (proof elided · prova elidida)

```lean
theorem escala_dM_mul_Xm (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    ((Real.sqrt c * Real.sqrt s : ℝ) : ℂ) • (dM c s * Xm) = par c s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_tomita_do_par` (proof elided · prova elidida)

> ★★★ **O TOMITA DO PAR**: `S(aΨ) = a*Ψ` com `S = J Δ^{1/2}`, para todo `a` de `A`
>     (o par é fiel quando `c, s > 0`). O `J` não depende da abertura `(c, s)`.

```lean
theorem o_tomita_do_par (c s : ℝ) (hc : 0 < c) (hs : 0 < s) (a : V) :
    jota (meioDelta c s (a * par c s)) = aᴴ * par c s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.jota_antiunitario` (proof elided · prova elidida)

> `J` é antiunitário e involutivo, e fixa o par.

```lean
theorem jota_antiunitario (ξ η : V) : ip (jota ξ) (jota η) = ip η ξ := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.jota_involutivo` (proof elided · prova elidida)

```lean
theorem jota_involutivo (η : V) : jota (jota η) = η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.jota_fixa_o_par` (proof elided · prova elidida)

```lean
theorem jota_fixa_o_par (c s : ℝ) : jota (par c s) = par c s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.delta_e_o_modulo_de_S` (proof elided · prova elidida)

> `Δ` é o operador de `S`: `⟨Sξ, Sη⟩ = ⟨η, Δξ⟩` (a definição `Δ = S*S̄`).

```lean
theorem delta_e_o_modulo_de_S (c s : ℝ) (ξ η : V) :
    ip (jota (meioDelta c s ξ)) (jota (meioDelta c s η)) = ip η (delta c s ξ) := …
```

**def** `TGLExt.ALuzEASimetriaCPT.fluxo`

> O fluxo modular do par: `Δ^{it} = e^{iκt(Z⊗1 + 1⊗Z)}` com `κ = log(c/s)`.

```lean
noncomputable def fluxo (c s t : ℝ) (η : V) : V :=
  ladoA (giro (Real.log (c / s) * t)) (ladoB (giro (Real.log (c / s) * t)) η)
```

**theorem** `TGLExt.ALuzEASimetriaCPT.dM_mul_dM` (proof elided · prova elidida)

```lean
theorem dM_mul_dM (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    dM c s * dM c s = giro (-(Real.log (c / s) * I)) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_gerador_modular_e_o_momento_angular_total` (proof elided · prova elidida)

> ★★★ **O GERADOR MODULAR É O MOMENTO ANGULAR TOTAL**: com `c, s > 0` e `κ = log(c/s)`, `Δ` é o
>     giro conjunto `e^{iφ(Z⊗1 + 1⊗Z)}` no ângulo imaginário `φ = −iκ`; o fluxo `Δ^{it}`, o mesmo
>     giro no ângulo real `κt`, fixa o par, conserva o produto interno e comuta com `J`.

```lean
theorem o_gerador_modular_e_o_momento_angular_total (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ η, delta c s η = ladoA (giro (-(Real.log (c / s) * I)))
        (ladoB (giro (-(Real.log (c / s) * I))) η)) ∧
    (∀ t, fluxo c s t (par c s) = par c s) ∧
    (∀ t ξ η, ip (fluxo c s t ξ) (fluxo c s t η) = ip ξ η) ∧
    (∀ t η, jota (fluxo c s t (jota η)) = fluxo c s t η) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.dM_sq` (proof elided · prova elidida)

```lean
theorem dM_sq (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    dM c s * dM c s = Matrix.diagonal ![((c / s : ℝ) : ℂ), ((s / c : ℝ) : ℂ)] := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_espelho_leva_a_algebra_de_A_na_de_B` (proof elided · prova elidida)

> ★★ **O ESPELHO LEVA A ÁLGEBRA DE A NA DE B, PELA SIMETRIA DA PARTIÇÃO**:
>     `J (a ⊗ 1) J = 1 ⊗ X ā X`. Em particular `J (Z ⊗ 1) J = −(1 ⊗ Z)`: o spin de `A` vira menos
>     o spin de `B` (os sinais opostos).

```lean
theorem o_espelho_leva_a_algebra_de_A_na_de_B (a η : V) :
    jota (ladoA a (jota η)) = ladoB (Xm * a.map star * Xm) η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_espelho_leva_o_spin_de_A_em_menos_o_de_B` (proof elided · prova elidida)

```lean
theorem o_espelho_leva_o_spin_de_A_em_menos_o_de_B (η : V) :
    jota (ladoA Zm (jota η)) = -(ladoB Zm η) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_espectro_do_par` (proof elided · prova elidida)

> ★★ **O ESPECTRO DO PAR**: com `c, s > 0`, `Δ` fixa o setor de sinais opostos (`|01⟩`, `|10⟩`)
>     e multiplica `|00⟩` por `(c/s)²` e `|11⟩` por `(s/c)²`.

```lean
theorem o_espectro_do_par (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    delta c s (Matrix.single 0 1 1) = Matrix.single 0 1 1 ∧
    delta c s (Matrix.single 1 0 1) = Matrix.single 1 0 1 ∧
    delta c s (Matrix.single 0 0 1) = (((c / s) ^ 2 : ℝ) : ℂ) • Matrix.single 0 0 1 ∧
    delta c s (Matrix.single 1 1 1) = (((s / c) ^ 2 : ℝ) : ℂ) • Matrix.single 1 1 1 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.so_o_par_maximo_estagna` (proof elided · prova elidida)

> ★★ **ESTAGNAÇÃO = PAR MÁXIMO**: com `c, s > 0`, o operador modular `Δ` é a identidade se e
>     só se `c = s`.

```lean
theorem so_o_par_maximo_estagna (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ η, delta c s η = η) ↔ c = s := …
```

**def** `TGLExt.ALuzEASimetriaCPT.P0`

> As duas projeções da leitura (as letras da fita).

```lean
def P0 : V := Matrix.diagonal ![1, 0]
```

**def** `TGLExt.ALuzEASimetriaCPT.P1`

```lean
def P1 : V := Matrix.diagonal ![0, 1]
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_colapso_e_linguagem` (proof elided · prova elidida)

> ★★ **O COLAPSO É LINGUAGEM**: toda palavra diagonal de `A` escreve sobre o par o mesmo vetor
>     que a palavra trocada de `B`; medir `0` em `A` é medir `1` em `B`, e vice-versa. Vale em toda
>     abertura `(c, s)`.

```lean
theorem o_colapso_e_linguagem (c s : ℝ) (f : Fin 2 → ℂ) :
    ladoA (Matrix.diagonal f) (par c s) = ladoB (Matrix.diagonal ![f 1, f 0]) (par c s) ∧
    ladoA P0 (par c s) = ladoB P1 (par c s) ∧ ladoA P1 (par c s) = ladoB P0 (par c s) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.as_palavras_do_colapso_sao_o_centralizador` (proof elided · prova elidida)

> ★★★ **AS PALAVRAS DO COLAPSO SÃO O CENTRALIZADOR**: com `c, s > 0` e `c ≠ s`, `Δ^{1/2}` fixa
>     `aΨ` exatamente quando `a` é diagonal. A equivalência com as matrizes que o fluxo `Δ^{it}`
>     fixa (o centralizador do estado) não é tipada aqui.

```lean
theorem as_palavras_do_colapso_sao_o_centralizador (c s : ℝ) (hc : 0 < c) (hs : 0 < s)
    (hcs : c ≠ s) (a : V) :
    meioDelta c s (a * par c s) = a * par c s ↔ (a 0 1 = 0 ∧ a 1 0 = 0) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_parede_da_abertura` (proof elided · prova elidida)

> ★★★ **A PAREDE DA ABERTURA**: com `c, s > 0`, a tradução pelo espelho, `aΨ = J a* Ψ` para TODA
>     matriz `a`, vale se e só se o par é máximo (`c = s`). Por `o_tomita_do_par`,
>     `J a* Ψ = Δ^{1/2}(aΨ)`, que fora do par máximo difere de `aΨ` nas matrizes não diagonais.

```lean
theorem a_parede_da_abertura (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    (∀ a : V, jota (aᴴ * par c s) = a * par c s) ↔ c = s := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.no_angulo_de_miguel_a_coerencia_paga` (proof elided · prova elidida)

> Com `0 < betatgl < 1`, `c = √(1 − betatgl)` e `s = √betatgl` (o ângulo de Miguel), a tradução
>     de toda matriz pelo espelho vale se e só se `betatgl = 1/2`.

```lean
theorem no_angulo_de_miguel_a_coerencia_paga (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ a : V, jota (aᴴ * par (Real.sqrt (1 - betatgl)) (Real.sqrt betatgl)) =
        a * par (Real.sqrt (1 - betatgl)) (Real.sqrt betatgl)) ↔ betatgl = 1 / 2 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.colapso_e_leitura_da_fita` (proof elided · prova elidida)

> ★★★ **COLAPSO = LEITURA DA FITA**: a leitura do kernel, `leituraDe P ρ = PρP + (1−P)ρ(1−P)`,
>     com `P` a letra `0`, guarda a diagonal de `a` e apaga o resto; guarda o estado do par
>     (`⟨Ψ, E(a)Ψ⟩ = ⟨Ψ, aΨ⟩`); e, com `c, s > 0` e `c ≠ s`, fixa `a` se e só se
>     `Δ^{1/2}(aΨ) = aΨ`. Leitura [ONTO]: o colapso é essa leitura.

```lean
theorem colapso_e_leitura_da_fita (c s : ℝ) (hc : 0 < c) (hs : 0 < s) (hcs : c ≠ s) (a : V) :
    leituraDe P0 a = Matrix.diagonal ![a 0 0, a 1 1] ∧
    ip (par c s) (leituraDe P0 a * par c s) = ip (par c s) (a * par c s) ∧
    (leituraDe P0 a = a ↔ meioDelta c s (a * par c s) = a * par c s) := …
```

**def** `TGLExt.ALuzEASimetriaCPT.ejones`

> A projeção de Jones da inclusão `diagonal ⊂ M₂` no par: `e = ½(1 − Z ⊗ Z)`, a projeção no
>     setor de sinais opostos.

```lean
noncomputable def ejones (η : V) : V := (1 / 2 : ℂ) • (η - Zm * η * Zm)
```

**theorem** `TGLExt.ALuzEASimetriaCPT.ejones_apply` (proof elided · prova elidida)

```lean
theorem ejones_apply (η : V) (i j : Fin 2) :
    ejones η i j = if i = j then 0 else η i j := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.ejones_idem` (proof elided · prova elidida)

```lean
theorem ejones_idem (η : V) : ejones (ejones η) = ejones η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.ejones_autoadjunta` (proof elided · prova elidida)

```lean
theorem ejones_autoadjunta (ξ η : V) : ip (ejones ξ) η = ip ξ (ejones η) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_projecao_de_jones_e_o_setor_de_sinais_opostos` (proof elided · prova elidida)

> Com `c, s ≠ 0`, a imagem de `e` é `L²(N)`: os vetores de diagonal nula, isto é, os `dΨ` com
>     `d` diagonal.

```lean
theorem a_projecao_de_jones_e_o_setor_de_sinais_opostos (c s : ℝ) (hc : c ≠ 0) (hs : s ≠ 0)
    (η : V) :
    (ejones η = η ↔ (η 0 0 = 0 ∧ η 1 1 = 0)) ∧
    ((η 0 0 = 0 ∧ η 1 1 = 0) ↔ ∃ f : Fin 2 → ℂ, η = Matrix.diagonal f * par c s) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_relacao_de_jones` (proof elided · prova elidida)

> ★★★ **A RELAÇÃO DE JONES COM O COLAPSO**: `e (a ⊗ 1) e = (E(a) ⊗ 1) e`, com `E` a leitura
>     `leituraDe P0` do kernel.

```lean
theorem a_relacao_de_jones (a η : V) :
    ejones (a * ejones η) = leituraDe P0 a * ejones η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.jota_comuta_com_ejones` (proof elided · prova elidida)

```lean
theorem jota_comuta_com_ejones (η : V) : jota (ejones (jota η)) = ejones η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_lado_B_sai_da_torre` (proof elided · prova elidida)

> O lado `B` nasce do andar seguinte: `1 ⊗ Z = (Z ⊗ 1)(1 − 2e)`.

```lean
theorem o_lado_B_sai_da_torre (η : V) : η * Zm = Zm * (η - (2 : ℂ) • ejones η) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.jota_diag_jota` (proof elided · prova elidida)

```lean
theorem jota_diag_jota (f : Fin 2 → ℂ) (η : V) :
    jota (Matrix.diagonal f * jota η) = η * Matrix.diagonal ![star (f 1), star (f 0)] := …
```

**def** `TGLExt.ALuzEASimetriaCPT.NoComutanteDeN`

> O comutante de `N = diagonal ⊗ 1`.

```lean
def NoComutanteDeN (T : V → V) : Prop := ∀ (f : Fin 2 → ℂ) (η : V),
  T (Matrix.diagonal f * η) = Matrix.diagonal f * T η
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_espelho_do_comutante` (proof elided · prova elidida)

> ★★ `J N′ J` é o comutante do lado `B` diagonal.

```lean
theorem o_espelho_do_comutante (T : V → V) :
    NoComutanteDeN (fun η => jota (T (jota η))) ↔
      ∀ (g : Fin 2 → ℂ) (η : V), T (η * Matrix.diagonal g) = T η * Matrix.diagonal g := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.P0_mul_diag` (proof elided · prova elidida)

```lean
theorem P0_mul_diag (g : Fin 2 → ℂ) : Matrix.diagonal g * P0 = P0 * Matrix.diagonal g := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.P1_mul_diag` (proof elided · prova elidida)

```lean
theorem P1_mul_diag (g : Fin 2 → ℂ) : Matrix.diagonal g * P1 = P1 * Matrix.diagonal g := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_andar_seguinte` (proof elided · prova elidida)

> ★★★ **O ANDAR SEGUINTE**: um operador linear comuta com o lado `B` diagonal se e só se é
>     `η ↦ a₀ η P₀ + a₁ η P₁`, com `a₀` e `a₁` matrizes do lado `A`. Por
>     `o_lado_B_diagonal_na_torre`, `η ↦ η P₀` e `η ↦ η P₁` se escrevem com `Z ⊗ 1` e `e`.
>     [KNOWN: Jones, 1983] `M₁ = ⟨M, e⟩ = J N′ J`.

```lean
theorem o_andar_seguinte (T : V →ₗ[ℂ] V) :
    (∀ (g : Fin 2 → ℂ) (η : V), T (η * Matrix.diagonal g) = T η * Matrix.diagonal g) ↔
      ∃ a₀ a₁ : V, ∀ η, T η = a₀ * (η * P0) + a₁ * (η * P1) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_posto_de_e_e_a_metade` (proof elided · prova elidida)

> A projeção de Jones tem posto `2` em `4`: mata o setor de sinais iguais e fixa o de sinais
>     opostos. [KNOWN: Jones, 1983] o índice `[M₂ : diagonal]` é 2, o inverso do peso de `e`.

```lean
theorem o_posto_de_e_e_a_metade :
    ejones (Matrix.single 0 0 1) = 0 ∧ ejones (Matrix.single 1 1 1) = 0 ∧
    ejones (Matrix.single 0 1 1) = Matrix.single 0 1 1 ∧
    ejones (Matrix.single 1 0 1) = Matrix.single 1 0 1 := …
```

**def** `TGLExt.ALuzEASimetriaCPT.eParticao`

> A projeção de Jones de uma partição (uma relação de equivalência) de classes de tamanho `m`:
>     `e i j = 1/m` se `i ~ j`, `0` se não (a média na classe).

```lean
noncomputable def eParticao (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) : Matrix ι ι ℂ :=
  Matrix.of fun i j => if R i j then (m : ℂ)⁻¹ else 0
```

**def** `TGLExt.ALuzEASimetriaCPT.mediaNaClasse`

> A esperança condicional da partição: a média na classe.

```lean
noncomputable def mediaNaClasse (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) (f : ι → ℂ) (i : ι) : ℂ :=
  (m : ℂ)⁻¹ * ∑ j ∈ Finset.univ.filter (R i), f j
```

**def** `TGLExt.ALuzEASimetriaCPT.Bloco`

> O bloco da partição: os operadores que só ligam pontos da mesma classe.

```lean
def Bloco (R : ι → ι → Prop) (A : Matrix ι ι ℂ) : Prop := ∀ i j, ¬ R i j → A i j = 0
```

**theorem** `TGLExt.ALuzEASimetriaCPT.conta_os_caminhos` (proof elided · prova elidida)

```lean
theorem conta_os_caminhos (i j : ι) :
    (∑ k, (if R i k then (1 : ℂ) else 0) * (if R k j then 1 else 0)) =
      if R i j then ((Finset.univ.filter (R i)).card : ℂ) else 0 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.eParticao_idem` (proof elided · prova elidida)

> `e` é uma projeção.

```lean
theorem eParticao_idem : eParticao R m * eParticao R m = eParticao R m := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.eParticao_real` (proof elided · prova elidida)

> `e` é real e simétrica: o espelho `J` (a conjugação) a fixa, e ela é autoadjunta.

```lean
theorem eParticao_real (hR' : Equivalence R) :
    (eParticao R m).map star = eParticao R m ∧ (eParticao R m)ᴴ = eParticao R m := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_relacao_de_jones_da_particao` (proof elided · prova elidida)

> ★★★ **A RELAÇÃO DE JONES DA PARTIÇÃO**: para uma relação de equivalência com todas as classes
>     de tamanho `m`, `e D_f e = D_{E f} e`, com `E` a média na classe.

```lean
theorem a_relacao_de_jones_da_particao (f : ι → ℂ) :
    eParticao R m * Matrix.diagonal f * eParticao R m =
      Matrix.diagonal (mediaNaClasse R m f) * eParticao R m := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_comutante_de_n_e_o_bloco` (proof elided · prova elidida)

> ★★ **O COMUTANTE DE N É O BLOCO**: `A` comuta com toda função constante nas classes se e só se
>     `A` só liga pontos da mesma classe.

```lean
theorem o_comutante_de_n_e_o_bloco (A : Matrix ι ι ℂ) :
    (∀ f : ι → ℂ, (∀ i j, R i j → f i = f j) →
        A * Matrix.diagonal f = Matrix.diagonal f * A) ↔ Bloco R A := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_espelho_guarda_o_bloco` (proof elided · prova elidida)

> `J N′ J = N′`: o espelho (a conjugação) leva o bloco no bloco.

```lean
theorem o_espelho_guarda_o_bloco (A : Matrix ι ι ℂ) : Bloco R A ↔ Bloco R (A.map star) := …
```

**def** `TGLExt.ALuzEASimetriaCPT.AndarSeguinte`

> O andar seguinte da torre: o fecho linear das palavras `D_f e D_g`.

```lean
def AndarSeguinte (R : ι → ι → Prop) [DecidableRel R] (m : ℕ) : Submodule ℂ (Matrix ι ι ℂ) :=
  Submodule.span ℂ {X | ∃ f g : ι → ℂ, X = Matrix.diagonal f * eParticao R m * Matrix.diagonal g}
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_andar_seguinte_e_o_bloco` (proof elided · prova elidida)

> ★★★★ **O ANDAR SEGUINTE É O ESPELHO DO COMUTANTE**: para uma relação de equivalência e
>     `m > 0`, uma matriz está no fecho linear das palavras `D_f e D_g` se e só se está no bloco, que
>     é o comutante de `N` (`o_comutante_de_n_e_o_bloco`) e o seu espelho
>     (`o_espelho_guarda_o_bloco`). [KNOWN: Jones, 1983] `⟨M, e⟩ = J N′ J`.

```lean
theorem o_andar_seguinte_e_o_bloco (A : Matrix ι ι ℂ) :
    A ∈ AndarSeguinte R m ↔ Bloco R A := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_peso_de_markov` (proof elided · prova elidida)

> O peso de Markov: `tr(e)/|ι| = 1/m`, o inverso do índice.

```lean
theorem o_peso_de_markov (hne : 0 < Fintype.card ι) :
    (eParticao R m).trace / (Fintype.card ι : ℂ) = (m : ℂ)⁻¹ := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_classe_da_cauda` (proof elided · prova elidida)

> Na fita de `n + 1` letras, a classe de `x` na partição da mesma cauda tem exatamente dois
>     pontos: as duas leituras da primeira letra.

```lean
theorem a_classe_da_cauda (n : ℕ) (x : Fin (n + 1) → Bool) :
    Finset.univ.filter (fun y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) =
      {Fin.cons false (Fin.tail x), Fin.cons true (Fin.tail x)} := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.as_duas_leituras_sao_distintas` (proof elided · prova elidida)

```lean
theorem as_duas_leituras_sao_distintas (n : ℕ) (t : Fin n → Bool) :
    (Fin.cons false t : Fin (n + 1) → Bool) ≠ Fin.cons true t := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_classe_da_cauda_tem_dois` (proof elided · prova elidida)

```lean
theorem a_classe_da_cauda_tem_dois (n : ℕ) (x : Fin (n + 1) → Bool) :
    (Finset.univ.filter (fun y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y)).card = 2 := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_cauda_e_equivalencia` (proof elided · prova elidida)

```lean
theorem a_cauda_e_equivalencia (n : ℕ) :
    Equivalence (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_leitura_da_fita_e_a_media_na_classe` (proof elided · prova elidida)

> ★★★ **A LEITURA DA FITA É A MÉDIA NA CLASSE**: a esperança condicional booleana do kernel,
>     `TGLExt.JonesTowerZ.bitExpectation`, é a média na classe da partição da mesma cauda, de classes
>     de tamanho 2.

```lean
theorem a_leitura_da_fita_e_a_media_na_classe (n : ℕ) (f : (Fin (n + 1) → Bool) → ℝ)
    (x : Fin (n + 1) → Bool) :
    mediaNaClasse (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2
        (fun y => (f y : ℂ)) x = (TGLExt.JonesTowerZ.bitExpectation f (Fin.tail x) : ℂ) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_torre_inteira_tem_indice_dois_a_n` (proof elided · prova elidida)

> ★★★ **A TORRE INTEIRA DA FITA TEM ÍNDICE `2ⁿ`**: a partição trivial da fita de `n` letras
>     (tudo numa classe só, de tamanho `2ⁿ`) tem por média `TGLExt.JonesTowerZ.jonesRead n f`; por
>     `o_peso_de_markov`, o peso de `e` é `2⁻ⁿ`.

```lean
theorem a_torre_inteira_tem_indice_dois_a_n (n : ℕ) (f : (Fin n → Bool) → ℝ) (x : Fin n → Bool) :
    (Finset.univ.filter (fun _ : Fin n → Bool => True)).card = 2 ^ n ∧
    mediaNaClasse (fun _ _ : Fin n → Bool => True) (2 ^ n) (fun y => (f y : ℂ)) x =
      (TGLExt.JonesTowerZ.jonesRead n f : ℂ) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_lado_B_diagonal_na_torre` (proof elided · prova elidida)

> A palavra do lado `B` diagonal escrita na torre: `η P₀ = ½(η + Z(η − 2eη))`,
>     `η P₁ = ½(η − Z(η − 2eη))`.

```lean
theorem o_lado_B_diagonal_na_torre (η : V) :
    η * P0 = (1 / 2 : ℂ) • (η + Zm * (η - (2 : ℂ) • ejones η)) ∧
      η * P1 = (1 / 2 : ℂ) • (η - Zm * (η - (2 : ℂ) • ejones η)) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.j_nao_mora_em_andar_nenhum` (proof elided · prova elidida)

> ★★ **A PAREDE DO ESPELHO**: nenhum operador linear de `V` é igual a `J`. Ele leva um andar no
>     outro: `a ⊗ 1` em `1 ⊗ X ā X` (`o_espelho_leva_a_algebra_de_A_na_de_B`) e o comutante de `N`
>     no comutante do lado `B` diagonal (`o_espelho_do_comutante`).

```lean
theorem j_nao_mora_em_andar_nenhum : ¬ ∃ T : V →ₗ[ℂ] V, ∀ η, T η = jota η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_relogio_do_par_finito_fecha` (proof elided · prova elidida)

> ★★ **A PAREDE DO TIPO**: com `κ = log(c/s) ≠ 0`, o fluxo do par volta à identidade em
>     `t = 2π/κ`. Em toda cunha ergódica o fluxo não tem período
>     (`TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico`); o tipo III não é tipado aqui.

```lean
theorem o_relogio_do_par_finito_fecha (c s : ℝ) (hκ : Real.log (c / s) ≠ 0) (η : V) :
    fluxo c s (2 * Real.pi / Real.log (c / s)) η = η := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.a_luz_e_cpt` (proof elided · prova elidida)

> ★★★★ **A LUZ É A SIMETRIA COMBINADA DA PROPAGAÇÃO E DA ESTAGNAÇÃO, EM DINÂMICA = CPT**.
>     Para `c > 0`: (i) `u` é fixa por todo impulso e tem ritmo próprio nulo se e só se `u = ±c`;
>     (ii) um vetor não nulo gera uma reta que todo impulso conserva se e só se o seu intervalo é
>     zero; (iii) das quatro reflexões, só `1` e `PT` comutam com todo impulso; (iv) o impulso de
>     rapidez `iπ` é `PT`; (v) `cpt (impulsoC z (cpt v)) = impulsoC z̄ v`.
>     Leitura [ONTO]: a luz é a simetria combinada da propagação e da estagnação.

```lean
theorem a_luz_e_cpt (c : ℝ) (hc : 0 < c) :
    (∀ u : ℝ, ((∀ v, |v| < c → compoe c u v = u) ∧ 1 - u ^ 2 / c ^ 2 = 0) ↔ (u = c ∨ u = -c)) ∧
    (∀ w : Fin 2 → ℝ, w ≠ 0 → ((∀ r, ∃ μ : ℝ, impulso r *ᵥ w = μ • w) ↔ intervalo w = 0)) ∧
    (∀ g : Reflexao, (∀ r, g.mat * impulso r = impulso r * g.mat) ↔ (g = .um ∨ g = .pt)) ∧
    impulsoC (Real.pi * I) = matPT.map (fun x : ℝ => (x : ℂ)) ∧
    (∀ (z : ℂ) (v : Fin 2 → ℂ), cpt (impulsoC z *ᵥ cpt v) = impulsoC ((starRingEnd ℂ) z) *ᵥ v) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.o_par_de_sinais_opostos_e_o_espelho` (proof elided · prova elidida)

> ★★★★ **O PAR DE SINAIS OPOSTOS E O ESPELHO**. Para o par `Ψ = c|01⟩ + s|10⟩` com `c, s > 0`:
>     o momento angular total o anula; `J Δ^{1/2}(aΨ) = a*Ψ` (Tomita); `Δ` é o giro conjunto no
>     ângulo imaginário `−i log(c/s)` e o fluxo real fixa o par; `J (Z ⊗ 1) J = −(1 ⊗ Z)`; `Δ = 1`
>     se e só se `c = s`; e `J a* Ψ = aΨ` para toda matriz `a` se e só se `c = s`.

```lean
theorem o_par_de_sinais_opostos_e_o_espelho (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    ladoA Zm (par c s) + ladoB Zm (par c s) = 0 ∧
    (∀ a : V, jota (meioDelta c s (a * par c s)) = aᴴ * par c s) ∧
    (∀ η, delta c s η = ladoA (giro (-(Real.log (c / s) * I)))
        (ladoB (giro (-(Real.log (c / s) * I))) η)) ∧
    (∀ t, fluxo c s t (par c s) = par c s) ∧
    (∀ η, jota (ladoA Zm (jota η)) = -(ladoB Zm η)) ∧
    ((∀ η, delta c s η = η) ↔ c = s) ∧
    ((∀ a : V, jota (aᴴ * par c s) = a * par c s) ↔ c = s) := …
```

**theorem** `TGLExt.ALuzEASimetriaCPT.j_e_o_indice` (proof elided · prova elidida)

> ★★★★ **J É O ÍNDICE** (a ação do espelho na torre de Jones). No par: `e = ½(1 − Z⊗Z)` é
>     idempotente, `e a e = E(a) e` com `E` a leitura `leituraDe P0`, `J e J = e`, um operador
>     linear `T` tem `J T J` no comutante de `N` se e só se é `η ↦ a₀ η P₀ + a₁ η P₁`, e `η ↦ η P₀`
>     se escreve com `Z ⊗ 1` e `e`. Na fita de `n + 1` letras, com a partição da mesma cauda:
>     `TGLExt.JonesTowerZ.bitExpectation` é a média na classe, e o fecho linear das palavras
>     `D_f e D_g` é o bloco. [KNOWN: Jones, 1983] `M₁ = ⟨M, e⟩ = J N′ J`, e o índice é o inverso do
>     peso de `e`. Leitura [ONTO]: `J` é o índice.

```lean
theorem j_e_o_indice :
    (∀ η : V, ejones (ejones η) = ejones η) ∧
    (∀ a η : V, ejones (a * ejones η) = leituraDe P0 a * ejones η) ∧
    (∀ η : V, jota (ejones (jota η)) = ejones η) ∧
    (∀ T : V →ₗ[ℂ] V, NoComutanteDeN (fun η => jota (T (jota η))) ↔
        ∃ a₀ a₁ : V, ∀ η, T η = a₀ * (η * P0) + a₁ * (η * P1)) ∧
    (∀ η : V, η * P0 = (1 / 2 : ℂ) • (η + Zm * (η - (2 : ℂ) • ejones η))) ∧
    (∀ (n : ℕ) (f : (Fin (n + 1) → Bool) → ℝ) (x : Fin (n + 1) → Bool),
      mediaNaClasse (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2
        (fun y => (f y : ℂ)) x = (TGLExt.JonesTowerZ.bitExpectation f (Fin.tail x) : ℂ)) ∧
    (∀ n : ℕ, ∀ A : Matrix (Fin (n + 1) → Bool) (Fin (n + 1) → Bool) ℂ,
      A ∈ AndarSeguinte (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) 2 ↔
        Bloco (fun x y : Fin (n + 1) → Bool => Fin.tail x = Fin.tail y) A) := …
```

### `TGLExt.ALuzEOBalancoDosCortes` · v421 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzEOBalancoDosCortes.lean)

> # A luz é o balanço dos cortes: a parede do decaimento, exata
>
> Em `ALuzEAContencaoTotal`, os cortes de leitura fixam a luz e o decaimento `σ⁻` não
> (`o_decaimento_leva_ao_chao_e_nao_a_luz`). O que decide não é a normalidade de cada corte, é o
> BALANÇO de todos eles,
>
>   `balanco L = Σ_k (L_k L_kᴴ − L_kᴴ L_k)`.
>
> ## O que se tipa (em toda dimensão finita)
>
> * ★★★ `lind_da_luz`: `lind H L (c·1) = c · balanco L`, com qualquer Hamiltoniano.
> * ★★★★ `a_luz_e_estacionaria_sse_o_balanco_e_nulo`: `c·1` (`c ≠ 0`) é estacionária SE E
>   SOMENTE SE `balanco L = 0` (o fluxo é unital). A normalidade de cada corte é suficiente
>   (`o_corte_normal_nao_desbalanca`), não necessária (`o_balanco_nao_pede_normalidade`).
> * ★★★★ `no_balanco_os_estacionarios_sao_o_comutante`: com `Hᴴ = H` e balanço nulo, `σ` é
>   estacionário SE E SOMENTE SE `σ` comuta com `H`, com cada `L_k` e cada `L_kᴴ` (`NoComutante`).
> * ★★★★★ `a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo`: com `Hᴴ = H`, `(1/d)·1` é estacionário
>   e é o ÚNICO estacionário de traço um SE E SOMENTE SE o balanço é nulo E o comutante de `H` e
>   dos cortes é `ℂ·1`.
>
> ## O decaimento e o bombeio (o psíon)
>
> Com o decaimento `σ⁻ = |0⟩⟨1|` à taxa `a` e o bombeio `σ⁺ = |1⟩⟨0|` à taxa `b`:
>
> * ★★★ `o_balanco_do_decaimento_e_do_bombeio`: `balanco = (a − b)·σ_z`.
> * ★★★★ `o_atrator_do_decaimento_e_do_bombeio`: para `a + b > 0`, o único estacionário de traço
>   um é `diag(a, b)/(a + b)` (populações na razão `b : a`, coerências nulas).
> * ★★★★ `o_decaimento_leva_so_ao_chao`: sem bombeio (`b = 0`, `a > 0`), o único estacionário de
>   traço um é o chão `Pz`.
> * ★★★★ `o_decaimento_compensado_e_a_luz`: a luz `½·1` é estacionária SE E SOMENTE SE `a = b`
>   (balanço nulo). Com o preço `betatgl` nos dois sentidos, `√betatgl·σ⁻` e `√betatgl·σ⁺`, o
>   único estacionário de traço um é a luz (`o_preco_igual_nos_dois_sentidos_e_a_luz`).
>
> ## Síntese e parede
>
> A luz é o único estacionário de traço um exatamente quando o balanço é nulo e não há
> esconderijo. O decaimento puro é o caso `b = 0` da família de estacionários `diag(a, b)/(a+b)`,
> e a luz é o ponto `a = b` dessa família. Nos nomes deste módulo, atrator é o único
> estacionário de traço um. A convergência das soluções ao estacionário, quando ele é fiel e não há
> esconderijo, é teorema em `TGLExt.OConvergenciaDeFrigerio` (saltos quaisquer). [OPEN]: a
> convergência ao estacionário não fiel (o decaimento puro, `b = 0`) não é tipada.
>
> O acoplamento é `betatgl`. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.ALuzEOBalancoDosCortes.balanco`

> O balanço dos cortes: `Σ_k (L_k L_kᴴ − L_kᴴ L_k)`.

```lean
def balanco (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ∑ k, (L k * (L k)ᴴ - (L k)ᴴ * L k)
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.geradorDe_da_luz` (proof elided · prova elidida)

```lean
theorem geradorDe_da_luz (L : Matrix ι ι ℂ) (c : ℂ) :
    geradorDe L (c • 1) = c • (L * Lᴴ - Lᴴ * L) := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.lind_da_luz` (proof elided · prova elidida)

> ★★★ `lind H L (c·1) = c · balanco L`.

```lean
theorem lind_da_luz (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (c : ℂ) :
    lind H L (c • 1) = c • balanco L := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.a_luz_e_estacionaria_sse_o_balanco_e_nulo` (proof elided · prova elidida)

> ★★★★ A LUZ É ESTACIONÁRIA SE E SOMENTE SE O BALANÇO É NULO.

```lean
theorem a_luz_e_estacionaria_sse_o_balanco_e_nulo (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    {c : ℂ} (hc : c ≠ 0) : lind H L (c • 1) = 0 ↔ balanco L = 0 := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_corte_normal_nao_desbalanca` (proof elided · prova elidida)

> Cortes normais não desbalançam.

```lean
theorem o_corte_normal_nao_desbalanca (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ * L k = L k * (L k)ᴴ) : balanco L = 0 := …
```

**def** `TGLExt.ALuzEOBalancoDosCortes.bombeio`

> O bombeio `σ⁺ = |1⟩⟨0|`, o adjunto do decaimento.

```lean
def bombeio : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = true ∧ j = false then 1 else 0)
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.bombeio_eq` (proof elided · prova elidida)

```lean
theorem bombeio_eq : bombeio = decaimentoᴴ := …
```

**def** `TGLExt.ALuzEOBalancoDosCortes.sz`

> O `σ_z` na base do psíon (`false` = chão).

```lean
def sz : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = j then (if i = false then 1 else -1) else 0)
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_balanco_do_decaimento_e_do_bombeio` (proof elided · prova elidida)

> ★★★ O BALANÇO DO DECAIMENTO E DO BOMBEIO: com taxas `a, b ≥ 0`,
>     `balanco ![√a·σ⁻, √b·σ⁺] = (a − b)·σ_z`.

```lean
theorem o_balanco_do_decaimento_e_do_bombeio {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    balanco ![((Real.sqrt a : ℝ) : ℂ) • decaimento, ((Real.sqrt b : ℝ) : ℂ) • bombeio]
      = ((a - b : ℝ) : ℂ) • sz := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_balanco_nao_pede_normalidade` (proof elided · prova elidida)

> ★★★ O BALANÇO NÃO PEDE NORMALIDADE: o decaimento e o bombeio, à mesma taxa, não são normais,
>     e o balanço é nulo; a luz é estacionária.

```lean
theorem o_balanco_nao_pede_normalidade {a : ℝ} (ha : 0 < a) :
    let L := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.no_balanco_os_estacionarios_sao_o_comutante` (proof elided · prova elidida)

> ★★★★ NO BALANÇO, OS ESTACIONÁRIOS SÃO O COMUTANTE: com `Hᴴ = H` e balanço nulo, `σ` é
>     estacionário se e somente se comuta com `H`, com cada `L_k` e cada `L_kᴴ`.

```lean
theorem no_balanco_os_estacionarios_sao_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hb : balanco L = 0) (σ : Matrix ι ι ℂ) :
    lind H L σ = 0 ↔ NoComutante H L σ := …
```

**def** `TGLExt.ALuzEOBalancoDosCortes.luzDe`

> O estado de máxima mistura `(1/d)·1`.

```lean
def luzDe (ι : Type*) [Fintype ι] [DecidableEq ι] : Matrix ι ι ℂ :=
  ((1 / (Fintype.card ι : ℝ) : ℝ) : ℂ) • 1
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.luzDe_posDef` (proof elided · prova elidida)

```lean
theorem luzDe_posDef [Nonempty ι] : (luzDe ι).PosDef := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.luzDe_traco` (proof elided · prova elidida)

```lean
theorem luzDe_traco [Nonempty ι] : trace (luzDe ι) = 1 := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo` (proof elided · prova elidida)

> ★★★★★ A LUZ É O ATRATOR SE E SOMENTE SE A CONTENÇÃO É BALANCEADA E SEM ESCONDERIJO:
>     com `Hᴴ = H`, `(1/d)·1` é estacionário e é o único estacionário de traço um se e somente se
>     o balanço é nulo e todo `X` que comuta com `H`, `L_k`, `L_kᴴ` é múltiplo de `1`.

```lean
theorem a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo [Nonempty ι] (H : Matrix ι ι ℂ)
    (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (lind H L (luzDe ι) = 0 ∧
        ∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = luzDe ι) ↔
      (balanco L = 0 ∧ ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1) := …
```

**def** `TGLExt.ALuzEOBalancoDosCortes.cortesDB`

> O fluxo do decaimento à taxa `a` e do bombeio à taxa `b`, sem Hamiltoniano.

```lean
def cortesDB (a b : ℝ) : Fin 2 → Matrix Bool Bool ℂ :=
  ![((Real.sqrt a : ℝ) : ℂ) • decaimento, ((Real.sqrt b : ℝ) : ℂ) • bombeio]
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.lind_DB_apply` (proof elided · prova elidida)

> As entradas do gerador do decaimento e do bombeio.

```lean
theorem lind_DB_apply {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (σ : Matrix Bool Bool ℂ) :
    lind 0 (cortesDB a b) σ false false = a * σ true true - b * σ false false ∧
    lind 0 (cortesDB a b) σ true true = b * σ false false - a * σ true true ∧
    lind 0 (cortesDB a b) σ false true = -((a + b) / 2) * σ false true ∧
    lind 0 (cortesDB a b) σ true false = -((a + b) / 2) * σ true false := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_atrator_do_decaimento_e_do_bombeio` (proof elided · prova elidida)

> ★★★★ O ATRATOR DO DECAIMENTO E DO BOMBEIO: para `a, b ≥ 0` com `a + b > 0`, `σ` é
>     estacionário de traço um se e somente se `σ = diag(a, b)/(a + b)` (o chão `false` com peso
>     `a`, o excitado `true` com peso `b`, coerências nulas).

```lean
theorem o_atrator_do_decaimento_e_do_bombeio {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hab : 0 < a + b) (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB a b) σ = 0 ∧ trace σ = 1) ↔
      σ = Matrix.diagonal (fun i => if i = false then ((a / (a + b) : ℝ) : ℂ)
        else ((b / (a + b) : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_decaimento_leva_so_ao_chao` (proof elided · prova elidida)

> ★★★★ O DECAIMENTO LEVA SÓ AO CHÃO: sem bombeio (`b = 0`, `a > 0`), o único estacionário de
>     traço um é o chão `Pz`.

```lean
theorem o_decaimento_leva_so_ao_chao {a : ℝ} (ha : 0 < a) (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB a 0) σ = 0 ∧ trace σ = 1) ↔ σ = Pz := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_decaimento_compensado_e_a_luz` (proof elided · prova elidida)

> ★★★★ O DECAIMENTO COMPENSADO É A LUZ: para `a, b ≥ 0`, a luz `½·1` é estacionária do
>     decaimento e do bombeio se e somente se `a = b`; e `a = b` se e somente se o balanço é nulo.

```lean
theorem o_decaimento_compensado_e_a_luz {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    ((lind 0 (cortesDB a b) umAbsoluto = 0) ↔ a = b) ∧
      (a = b ↔ balanco (cortesDB a b) = 0) := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.o_preco_igual_nos_dois_sentidos_e_a_luz` (proof elided · prova elidida)

> ★★★★ O PREÇO IGUAL NOS DOIS SENTIDOS É A LUZ: com `√betatgl·σ⁻` e `√betatgl·σ⁺`
>     (`betatgl > 0`), o único estacionário de traço um é a luz `½·1`.

```lean
theorem o_preco_igual_nos_dois_sentidos_e_a_luz (betatgl : ℝ) (hb : 0 < betatgl)
    (σ : Matrix Bool Bool ℂ) :
    (lind 0 (cortesDB betatgl betatgl) σ = 0 ∧ trace σ = 1) ↔ σ = umAbsoluto := …
```

**theorem** `TGLExt.ALuzEOBalancoDosCortes.a_parede_do_decaimento_e_exata` (proof elided · prova elidida)

> ★★★★★ A PAREDE DO DECAIMENTO, EXATA, no psíon (matrizes de índice `Bool`, dois cortes).
>     (1) Para dois cortes quaisquer: `c·1` (`c ≠ 0`) é estacionária ⇔ balanço nulo; com `Hᴴ = H`,
>     a luz é estacionária e é o único estacionário de traço um ⇔ balanço nulo e sem esconderijo.
>     (2) No decaimento e no bombeio: sem bombeio (`a > 0`) o único estacionário de traço um é o
>     chão `Pz`; para `a, b ≥ 0` com `a + b > 0`, a luz é estacionária ⇔ `a = b`; com o preço
>     `betatgl > 0` igual nos dois sentidos, o único estacionário de traço um é a luz. Os
>     enunciados em toda dimensão finita são `a_luz_e_estacionaria_sse_o_balanco_e_nulo` e
>     `a_luz_e_o_atrator_sse_balanco_e_sem_esconderijo`.

```lean
theorem a_parede_do_decaimento_e_exata :
    (∀ (H : Matrix Bool Bool ℂ) (L : Fin 2 → Matrix Bool Bool ℂ) (c : ℂ), c ≠ 0 →
      (lind H L (c • 1) = 0 ↔ balanco L = 0)) ∧
    (∀ (H : Matrix Bool Bool ℂ), Hᴴ = H → ∀ (L : Fin 2 → Matrix Bool Bool ℂ),
      ((lind H L (luzDe Bool) = 0 ∧
          ∀ σ, lind H L σ = 0 → trace σ = 1 → σ = luzDe Bool) ↔
        (balanco L = 0 ∧ ∀ X, NoComutante H L X → ∃ c : ℂ, X = c • 1))) ∧
    (∀ a : ℝ, 0 < a → ∀ σ, (lind 0 (cortesDB a 0) σ = 0 ∧ trace σ = 1) ↔ σ = Pz) ∧
    (∀ a b : ℝ, 0 ≤ a → 0 ≤ b → 0 < a + b →
      ((lind 0 (cortesDB a b) umAbsoluto = 0) ↔ a = b)) ∧
    (∀ betatgl : ℝ, 0 < betatgl → ∀ σ,
      (lind 0 (cortesDB betatgl betatgl) σ = 0 ∧ trace σ = 1) ↔ σ = umAbsoluto) := …
```

