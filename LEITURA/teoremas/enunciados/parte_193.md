<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 193 of 224 · parte 193 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_192.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_194.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.APrevisaoDoEcoComSigma` · v421 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APrevisaoDoEcoComSigma.lean)

> # A PREVISÃO DO ECO COM SIGMA — o que é teorema, o que é hipótese, o que é medida
>
> Tipa a parte de TEOREMA de uma previsão testável do eco gravitacional com barra de erro, e
> desenha em teorema a parede do atraso. `β` é um parâmetro real; cada enunciado diz a faixa de `β`.
>
> ## O que este arquivo É
>
> 1. **A amplitude, o sinal e o peso do eco** (§1): para `0 ≤ β ≤ 1`, a amplitude de reflexão
>    da matriz-S de `TGLExt.SMatrix` no ângulo de Miguel de `TGLExt.TheVerbalCoupling` é `−√β`
>    (`amplitudeDoEco_eq`), real e negativa se `β > 0` (`o_sinal_do_eco`), com peso `β`
>    (`o_peso_do_eco`). Para uma cópia atrasada de qualquer burst `h` (o atraso é uma isometria
>    `T`) e `β ≥ 0`, a energia do eco é `β·‖h‖²` (`a_energia_do_eco`).
> 2. **A parede do atraso** (§1): amplitude, sinal e energia não dependem do atraso — duas
>    isometrias quaisquer dão o mesmo eco em norma (`a_parede_do_atraso`). Nada do que o
>    kernel prova sobre `|𝓡|` fixa `τ`. As leis de atraso são entrada.
> 3. **O eco dentro do ringdown** (§2): a cópia atrasada de um modo quase-normal é o MESMO
>    modo com outra amplitude (`o_eco_do_modo_e_o_modo`). Daí a parede: quem só vê o ringdown
>    não separa o eco da amplitude do modo (`a_parede_do_ringdown`); o eco só se lê CONTRA a
>    amplitude prevista pela inspiral (`o_eco_se_le_contra_o_previsto`). O desvio previsto tem
>    tamanho `√β·e^{ω_I τ}` (`o_tamanho_do_desvio`), e, com o atraso `τ = 2M ln(1/β)` como
>    entrada e `β > 0`, ele é `β^{1/2 − 2Mω_I}` (`o_desvio_na_lei_de_maio`).
> 4. **O estimador marginalizado** (§3): com `u` o resíduo do molde do eco depois de tirar o
>    espaço tangente `K` do primário, `â = ⟪u, d⟫/‖u‖²`. O primário em `K` cancela exatamente
>    (`o_incomodo_cancela`); erro de molde dentro de `K` não enviesa, só a parte fora de `K`
>    (`o_vies_do_molde`), com teto `‖r‖/‖u‖` (`o_vies_tem_teto`); com ruído branqueado
>    isotrópico `σ_â = σ/‖u‖` (`o_sigma_do_estimador`); marginalizar nunca baixa o sigma
>    (`marginalizar_nao_baixa_o_sigma`), e o piso é `σ/(√β‖h‖)` (`o_piso_do_sigma`).
> 5. **O empilhamento** (§4): pesos `1/σᵢ²` dão `σ² = 1/Σ wᵢ` (`o_sigma_da_pilha`); com
>    `σᵢ = 1/(√β ρᵢ)`, `Σ wᵢ = β Σ ρᵢ²` (`o_peso_total_em_snr`); erro COERENTE não cai com a
>    pilha (`o_erro_coerente_nao_cai`), erro independente cai como `1/N`
>    (`o_erro_independente_cai`); o viés da pilha não passa do maior viés (`o_vies_da_pilha`).
> 6. **A regra de veredito e a sua justiça** (§5): `regra k σ b â` devolve exclui, compatível
>    ou inconclusivo. Com ruído dentro de `kσ` e viés dentro de `b`: se o eco previsto existe,
>    a regra nunca exclui (`a_regra_nao_exclui_o_verdadeiro`); se não existe, nunca diz
>    compatível (`a_regra_nao_inventa_o_eco`); e se `2(kσ + b) < 1` ela DECIDE nos dois mundos
>    (`com_poder_a_regra_decide`). Sem viés e com `σ = 1/(√β ρ)`, essa condição de poder é
>    `ρ > 2k/√β` (`o_limiar_de_snr`).
> 7. **A varredura do atraso** (§6): como o kernel não fixa `τ`, a previsão varre uma grade.
>    Excluir a grade inteira não paga o olhar …

**def** `TGLExt.APrevisaoDoEcoComSigma.amplitudeDoEco`

> [DEF] A AMPLITUDE DO ECO: a entrada de reflexão da matriz-S `Smat` no ângulo de Miguel.

```lean
def amplitudeDoEco (β : ℝ) : ℂ := (Smat (thetaMiguel β)).mulVec e1 1
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.amplitudeDoEco_eq` (proof elided · prova elidida)

> [REAL] ★ A amplitude do eco é `−√β` (`Smat_reflection` + `sin_thetaMiguel`).

```lean
theorem amplitudeDoEco_eq {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    amplitudeDoEco β = -((Real.sqrt β : ℝ) : ℂ) := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_sinal_do_eco` (proof elided · prova elidida)

> [REAL] ★ O SINAL DO ECO: real e negativo (o espelho inverte), para `0 < β ≤ 1`.

```lean
theorem o_sinal_do_eco {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1) :
    (amplitudeDoEco β).re < 0 ∧ (amplitudeDoEco β).im = 0 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_peso_do_eco` (proof elided · prova elidida)

> [REAL] ★ O PESO DO ECO é `β`, para `0 ≤ β ≤ 1` (é `pesoRefletido β`, de
>     `TGLExt.OEcoEOPisoDosVazios`).

```lean
theorem o_peso_do_eco {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    Complex.normSq (amplitudeDoEco β) = β := …
```

**def** `TGLExt.APrevisaoDoEcoComSigma.ecoDe`

> [DEF] O ECO PREVISTO de um burst `h`, atrasado pela isometria `T`: `−√β · T h`.

```lean
def ecoDe (β : ℝ) (T : E →ₗᵢ[ℝ] E) (h : E) : E := (-Real.sqrt β) • T h
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.norma_do_eco` (proof elided · prova elidida)

> [REAL] A norma do eco previsto é `√β·‖h‖`.

```lean
theorem norma_do_eco {β : ℝ} (T : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T h‖ = Real.sqrt β * ‖h‖ := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.a_energia_do_eco` (proof elided · prova elidida)

> [REAL] ★★ A ENERGIA DO ECO é `β` vezes a do burst, para QUALQUER atraso.

```lean
theorem a_energia_do_eco {β : ℝ} (h0 : 0 ≤ β) (T : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T h‖ ^ 2 = β * ‖h‖ ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.a_parede_do_atraso` (proof elided · prova elidida)

> [REAL] ★★ A PAREDE DO ATRASO: dois atrasos quaisquer dão ecos de mesma norma. O que o
>     kernel prova do eco (amplitude `−√β`, sinal, peso `β`) não vê o atraso; `τ` não sai de
>     `|𝓡|`.

```lean
theorem a_parede_do_atraso (β : ℝ) (T₁ T₂ : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T₁ h‖ = ‖ecoDe β T₂ h‖ := …
```

**def** `TGLExt.APrevisaoDoEcoComSigma.modo`

> [DEF] UM MODO QUASE-NORMAL `C·e^{−iωt}` (ω complexo; `Im ω < 0` é amortecido).

```lean
def modo (C ω : ℂ) (t : ℝ) : ℂ := C * Complex.exp (-(Complex.I * ω * t))
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.modo_atrasado` (proof elided · prova elidida)

> [REAL] O modo atrasado de `τ` é o modo com amplitude `C·e^{iωτ}`.

```lean
theorem modo_atrasado (C ω : ℂ) (t τ : ℝ) :
    modo C ω (t - τ) = modo (C * Complex.exp (Complex.I * ω * τ)) ω t := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_eco_do_modo_e_o_modo` (proof elided · prova elidida)

> [REAL] ★★ O ECO DE UM MODO É O MESMO MODO: `C e^{−iωt} + c·C e^{−iω(t−τ)}` é o modo de
>     amplitude `C (1 + c e^{iωτ})`.

```lean
theorem o_eco_do_modo_e_o_modo (C ω c : ℂ) (t τ : ℝ) :
    modo C ω t + c * modo C ω (t - τ)
      = modo (C * (1 + c * Complex.exp (Complex.I * ω * τ))) ω t := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.a_parede_do_ringdown` (proof elided · prova elidida)

> [REAL] ★★★ A PAREDE DO RINGDOWN: para todo eco `c`, o ringdown com eco é um modo puro
>     sem eco, com outra amplitude. Quem só lê o ringdown não separa o eco da amplitude do
>     modo.

```lean
theorem a_parede_do_ringdown (C ω c : ℂ) (τ : ℝ) :
    ∃ C' : ℂ, ∀ t : ℝ, modo C ω t + c * modo C ω (t - τ) = modo C' ω t := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_eco_se_le_contra_o_previsto` (proof elided · prova elidida)

> [REAL] ★★★ O ECO SE LÊ CONTRA O PREVISTO: se a amplitude sem eco `C₀ ≠ 0` é prevista
>     (pela inspiral, pelo molde), o fator medido `Q = C'/C₀` devolve o eco:
>     `c = (Q − 1)·e^{−iωτ}`.

```lean
theorem o_eco_se_le_contra_o_previsto (C₀ ω c : ℂ) (τ : ℝ) (hC : C₀ ≠ 0) :
    c = ((C₀ * (1 + c * Complex.exp (Complex.I * ω * τ))) / C₀ - 1)
          * Complex.exp (-(Complex.I * ω * τ)) := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_fator_previsto` (proof elided · prova elidida)

> [REAL] ★ O FATOR COM A AMPLITUDE DO ECO: para `0 ≤ β ≤ 1`, o modo somado à sua cópia
>     atrasada com a amplitude `amplitudeDoEco β` é o mesmo modo com o fator
>     `Q = 1 − √β·e^{iωτ}`.

```lean
theorem o_fator_previsto {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (C ω : ℂ) (t τ : ℝ) :
    modo C ω t + amplitudeDoEco β * modo C ω (t - τ)
      = modo (C * (1 - (Real.sqrt β : ℂ) * Complex.exp (Complex.I * ω * τ))) ω t := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_tamanho_do_desvio` (proof elided · prova elidida)

> [REAL] ★ O TAMANHO DO DESVIO: `|Q − 1| = √β·e^{−(Im ω) τ}` (com `Im ω = −ω_I`, o
>     eco chega quando o primário já caiu `e^{−ω_I τ}`, por isso cresce `e^{ω_I τ}`).

```lean
theorem o_tamanho_do_desvio {β : ℝ} (ω : ℂ) (τ : ℝ) :
    ‖(-((Real.sqrt β : ℝ) : ℂ)) * Complex.exp (Complex.I * ω * τ)‖
      = Real.sqrt β * Real.exp (-ω.im * τ) := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_desvio_na_lei_de_maio` (proof elided · prova elidida)

> [REAL] ★★ O DESVIO COM O ATRASO LOGARÍTMICO: para `β > 0`, com `τ = 2M ln(1/β)` e
>     `M ω_I = w`, o tamanho do desvio `√β·e^{ω_I τ}` é `β^{1/2 − 2w}`. (Esse atraso é entrada;
>     o teorema é a conta.)

```lean
theorem o_desvio_na_lei_de_maio {β : ℝ} (h0 : 0 < β) (w : ℝ) :
    Real.sqrt β * Real.exp (w * (2 * Real.log (1 / β))) = β ^ ((1 : ℝ) / 2 - 2 * w) := …
```

**structure** `TGLExt.APrevisaoDoEcoComSigma.Marginal`

> [DEF] O RESÍDUO MARGINAL do molde do eco `e` contra o espaço tangente `K` do primário:
>     `u ⊥ K`, `e − u ∈ K`, `u ≠ 0`. (É `e` menos a sua projeção em `K`; aqui basta a
>     propriedade, sem API de projeção.)

```lean
structure Marginal (K : Submodule ℝ E) (e : E) where
  u : E
  orto : ∀ v ∈ K, inner ℝ u v = 0
  resto : e - u ∈ K
  naoNulo : u ≠ 0
```

**def** `TGLExt.APrevisaoDoEcoComSigma.estimar`

> [DEF] O ESTIMADOR MARGINALIZADO da amplitude do eco: `â(d) = ⟪u, d⟫/‖u‖²`.

```lean
def estimar (m : Marginal K e) (d : E) : ℝ := inner ℝ m.u d / ‖m.u‖ ^ 2
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.norma_u_pos` (proof elided · prova elidida)

```lean
theorem norma_u_pos (m : Marginal K e) : 0 < ‖m.u‖ := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.norma_u_sq_pos` (proof elided · prova elidida)

```lean
theorem norma_u_sq_pos (m : Marginal K e) : 0 < ‖m.u‖ ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.inner_u_e` (proof elided · prova elidida)

> [REAL] `⟪u, e⟫ = ‖u‖²`.

```lean
theorem inner_u_e (m : Marginal K e) : inner ℝ m.u e = ‖m.u‖ ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_incomodo_cancela` (proof elided · prova elidida)

> [REAL] ★★★ O INCÔMODO CANCELA: `d = v + a·e + n` com `v ∈ K` (o primário, com
>     QUAISQUER parâmetros no espaço tangente) dá `â = a + ⟪u, n⟫/‖u‖²`.

```lean
theorem o_incomodo_cancela (m : Marginal K e) (v n : E) (hv : v ∈ K) (a : ℝ) :
    estimar m (v + a • e + n) = a + inner ℝ m.u n / ‖m.u‖ ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_vies_do_molde` (proof elided · prova elidida)

> [REAL] ★★★ O VIÉS DO MOLDE: se o primário erra por `k + r` com `k ∈ K`, a parte `k` é
>     absorvida e só `r` enviesa: `â = a + ⟪u, r⟫/‖u‖²`.

```lean
theorem o_vies_do_molde (m : Marginal K e) (v k r : E) (hv : v ∈ K) (hk : k ∈ K) (a : ℝ) :
    estimar m (v + k + r + a • e) = a + inner ℝ m.u r / ‖m.u‖ ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_vies_tem_teto` (proof elided · prova elidida)

> [REAL] ★★ O TETO DO VIÉS: `|⟪u, r⟫/‖u‖²| ≤ ‖r‖/‖u‖` (Cauchy–Schwarz).

```lean
theorem o_vies_tem_teto (m : Marginal K e) (r : E) :
    |inner ℝ m.u r / ‖m.u‖ ^ 2| ≤ ‖r‖ / ‖m.u‖ := …
```

**def** `TGLExt.APrevisaoDoEcoComSigma.varIso`

> [HIPÓTESE ESCRITA] O MODELO DO RUÍDO: ruído branqueado isotrópico de nível `σ`; a
>     variância de `⟪w, n⟫` é `σ²‖w‖²`.

```lean
def varIso (σ : ℝ) (w : E) : ℝ := σ ^ 2 * ‖w‖ ^ 2
```

**def** `TGLExt.APrevisaoDoEcoComSigma.varEstimador`

> [DEF] A variância do estimador sob o modelo do ruído: `Var⟪u,n⟫ / ‖u‖⁴`.

```lean
def varEstimador (σ : ℝ) (m : Marginal K e) : ℝ := varIso σ m.u / (‖m.u‖ ^ 2) ^ 2
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_sigma_do_estimador` (proof elided · prova elidida)

> [REAL] ★★ O SIGMA DO ESTIMADOR: `σ_â = σ/‖u‖`.

```lean
theorem o_sigma_do_estimador (σ : ℝ) (m : Marginal K e) :
    varEstimador σ m = (σ / ‖m.u‖) ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.marginalizar_nao_baixa_o_sigma` (proof elided · prova elidida)

> [REAL] ★★ MARGINALIZAR NÃO BAIXA O SIGMA: `‖u‖ ≤ ‖e‖` (Pitágoras: `e = u + (e − u)`,
>     com `e − u ∈ K ⊥ u`).

```lean
theorem marginalizar_nao_baixa_o_sigma (m : Marginal K e) : ‖m.u‖ ≤ ‖e‖ := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_piso_do_sigma` (proof elided · prova elidida)

> [REAL] ★★★ O PISO DO SIGMA: com o molde previsto `e = −√β·T h`, o sigma marginal nunca
>     desce de `σ/(√β‖h‖)`. É o piso do estimador: só um burst mais forte o baixa.

```lean
theorem o_piso_do_sigma {β : ℝ} (σ : ℝ) (hσ : 0 ≤ σ) (T : E →ₗᵢ[ℝ] E) (h : E)
    {K : Submodule ℝ E} (m : Marginal K (ecoDe β T h)) :
    σ / (Real.sqrt β * ‖h‖) ≤ σ / ‖m.u‖ := …
```

**def** `TGLExt.APrevisaoDoEcoComSigma.peso`

> [DEF] O peso de variância inversa `1/σᵢ²`.

```lean
def peso (s : ι → ℝ) (i : ι) : ℝ := 1 / s i ^ 2
```

**def** `TGLExt.APrevisaoDoEcoComSigma.pesoTotal`

> [DEF] O peso total `Σ wᵢ`.

```lean
def pesoTotal (s : ι → ℝ) : ℝ := ∑ i ∈ S, peso s i
```

**def** `TGLExt.APrevisaoDoEcoComSigma.media`

> [DEF] A média ponderada `Σ wᵢ aᵢ / Σ wᵢ`.

```lean
def media (s a : ι → ℝ) : ℝ := (∑ i ∈ S, peso s i * a i) / pesoTotal S s
```

**def** `TGLExt.APrevisaoDoEcoComSigma.varPilha`

> [DEF] A variância da média ponderada com erros independentes de variância `σᵢ²`:
>     `Σ wᵢ² σᵢ² / (Σ wᵢ)²`.

```lean
def varPilha (s : ι → ℝ) : ℝ := (∑ i ∈ S, peso s i ^ 2 * s i ^ 2) / pesoTotal S s ^ 2
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_sigma_da_pilha` (proof elided · prova elidida)

> [REAL] ★★ O SIGMA DA PILHA: `σ² = 1/Σ wᵢ`.

```lean
theorem o_sigma_da_pilha (s : ι → ℝ) (hs : ∀ i ∈ S, s i ≠ 0) (hW : 0 < pesoTotal S s) :
    varPilha S s = 1 / pesoTotal S s := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_peso_total_em_snr` (proof elided · prova elidida)

> [REAL] ★★ O PESO TOTAL EM SNR: se `σᵢ = 1/(√β ρᵢ)` com `ρᵢ > 0`, então
>     `Σ wᵢ = β Σ ρᵢ²` — a pilha soma as SNR do burst em quadratura.

```lean
theorem o_peso_total_em_snr {β : ℝ} (h0 : 0 < β) (ρ : ι → ℝ) (hρ : ∀ i ∈ S, 0 < ρ i) :
    pesoTotal S (fun i => 1 / (Real.sqrt β * ρ i)) = β * ∑ i ∈ S, ρ i ^ 2 := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_erro_coerente_nao_cai` (proof elided · prova elidida)

> [REAL] ★★ O ERRO COERENTE NÃO CAI: se todo evento erra pelo mesmo `B`, a pilha erra
>     `B`, com qualquer número de eventos.

```lean
theorem o_erro_coerente_nao_cai (s : ι → ℝ) (B : ℝ) (hW : 0 < pesoTotal S s) :
    media S s (fun _ => B) = B := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_erro_independente_cai` (proof elided · prova elidida)

> [REAL] ★★ O ERRO INDEPENDENTE CAI: com `N` eventos de mesmo sigma `s₀`, a variância da
>     pilha é `s₀²/N`.

```lean
theorem o_erro_independente_cai (s : ι → ℝ) (s₀ : ℝ) (hs₀ : s₀ ≠ 0)
    (hs : ∀ i ∈ S, s i = s₀) (hS : S.Nonempty) :
    varPilha S s = s₀ ^ 2 / S.card := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_vies_da_pilha` (proof elided · prova elidida)

> [REAL] ★ O VIÉS DA PILHA não passa do maior viés: se `|bᵢ| ≤ B`, `|média b| ≤ B`.

```lean
theorem o_vies_da_pilha (s b : ι → ℝ) (B : ℝ) (hb : ∀ i ∈ S, |b i| ≤ B)
    (hW : 0 < pesoTotal S s) :
    |media S s b| ≤ B := …
```

**inductive** `TGLExt.APrevisaoDoEcoComSigma.Veredito`

> [DEF] Os três desfechos permitidos. (CONFIRMED não existe aqui.)

```lean
inductive Veredito
  | exclui
  | compativel
  | inconclusivo
  deriving DecidableEq
```

**def** `TGLExt.APrevisaoDoEcoComSigma.regra`

> [DEF] A REGRA DE VEREDITO, com margem `kσ + b` (ruído a `k` sigmas mais o teto do
>     viés): exclui se `1 − â > kσ + b`; compatível se `â > kσ + b` e `|â − 1| ≤ kσ + b`;
>     senão inconclusivo. `â` em unidades da previsão (`â = 1` é o eco do molde).

```lean
def regra (k σ b ahat : ℝ) : Veredito :=
  if 1 - ahat > k * σ + b then .exclui
  else if ahat > k * σ + b ∧ |ahat - 1| ≤ k * σ + b then .compativel
  else .inconclusivo
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.a_regra_nao_exclui_o_verdadeiro` (proof elided · prova elidida)

> [REAL] ★★★ A REGRA NÃO EXCLUI O VERDADEIRO: se o eco previsto existe (`a = 1`), com ruído
>     `|ε| ≤ kσ` e viés `|δ| ≤ b`, a regra nunca exclui.

```lean
theorem a_regra_nao_exclui_o_verdadeiro (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b) :
    regra k σ b (1 + ε + δ) ≠ .exclui := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.a_regra_nao_inventa_o_eco` (proof elided · prova elidida)

> [REAL] ★★★ A REGRA NÃO INVENTA O ECO: sem eco (`a = 0`), com ruído e viés dentro da margem,
>     a regra nunca diz compatível.

```lean
theorem a_regra_nao_inventa_o_eco (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b) :
    regra k σ b (0 + ε + δ) ≠ .compativel := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.com_poder_a_regra_decide` (proof elided · prova elidida)

> [REAL] ★★★ COM PODER, A REGRA DECIDE: se `2(kσ + b) < 1`, no mundo do eco ela diz
>     compatível e no mundo sem eco ela exclui.

```lean
theorem com_poder_a_regra_decide (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b)
    (hpow : 2 * (k * σ + b) < 1) :
    regra k σ b (1 + ε + δ) = .compativel ∧ regra k σ b (0 + ε + δ) = .exclui := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.o_limiar_de_snr` (proof elided · prova elidida)

> [REAL] ★★ O LIMIAR DE SNR: para `β > 0` e `ρ > 0`, sem viés (`b = 0`) e com
>     `σ = 1/(√β ρ)`, a condição de poder `2(kσ + b) < 1` vale se e só se `ρ > 2k/√β`.

```lean
theorem o_limiar_de_snr {β : ℝ} (h0 : 0 < β) (k ρ : ℝ) (hρ : 0 < ρ) :
    2 * (k * (1 / (Real.sqrt β * ρ)) + 0) < 1 ↔ 2 * k / Real.sqrt β < ρ := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.excluir_nao_paga_a_varredura` (proof elided · prova elidida)

> [REAL] ★★★ EXCLUIR NÃO PAGA A VARREDURA: para todo atraso `l` da grade, a chance de
>     excluir TODOS os atrasos da grade é no máximo a de excluir `l` sozinho.

```lean
theorem excluir_nao_paga_a_varredura (G : Finset Λ) (Excl : Λ → Set Ω) {l : Λ} (hl : l ∈ G) :
    μ (⋂ x ∈ G, Excl x) ≤ μ (Excl l) := …
```

**theorem** `TGLExt.APrevisaoDoEcoComSigma.detectar_paga_a_varredura` (proof elided · prova elidida)

> [REAL] ★★★ DETECTAR PAGA A VARREDURA: se a chance de cada atraso da grade dizer
>     `compativel` é no máximo `p`, a chance de algum dizer é no máximo o número de atrasos
>     vezes `p`.

```lean
theorem detectar_paga_a_varredura (G : Finset Λ) (Det : Λ → Set Ω) (p : ENNReal)
    (hp : ∀ x ∈ G, μ (Det x) ≤ p) :
    μ (⋃ x ∈ G, Det x) ≤ G.card * p := …
```

### `TGLExt.AQuebraDeSimetriaDeBostConnes` · v421 · 52 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AQuebraDeSimetriaDeBostConnes.lean)

> ## 1. O estado de Gibbs de uma imersão

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs`

> O estado de Gibbs da imersão `e`: `Tr(e^{−βH} π_e(x))/ζ(β)` — a soma da diagonal da
>     representação na escala, com peso `k^{−β}`.

```lean
def gibbs (β : ℝ) (e : Imersao) (x : Monomio) : ℂ :=
  (∑' k : ℕ, ((peso β k : ℝ) : ℂ) * coef e.toCarater x k k) / ((particao β : ℝ) : ℂ)
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.valor`

> O valor nos caracteres: `F_e(r) = Σ_j j^{−β} χ(r j)/ζ(β)`.

```lean
def valor (β : ℝ) (e : Imersao) (r : ℚ) : ℂ :=
  (∑' j : ℕ, ((peso β j : ℝ) : ℂ) * e.χ (r * j)) / ((particao β : ℝ) : ℂ)
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.norm_coef_le` (proof elided · prova elidida)

```lean
theorem norm_coef_le (c : Carater) (x : Monomio) (t k : ℕ) : ‖coef c x t k‖ ≤ 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.somavel_com_peso` (proof elided · prova elidida)

> Toda sequência limitada por 1, pesada por `k^{−β}`, é somável acima de 1.

```lean
theorem somavel_com_peso {β : ℝ} (hβ : 1 < β) {f : ℕ → ℂ} (hf : ∀ k, ‖f k‖ ≤ 1) :
    Summable (fun k : ℕ => ((peso β k : ℝ) : ℂ) * f k) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_explicito` (proof elided · prova elidida)

> ★★★ O ESTADO DE GIBBS, EXPLÍCITO: `φ(μ_m e(r) μ_n*) = [m = n] · n^{−β} · F_e(r)`.

```lean
theorem gibbs_explicito {β : ℝ} (hβ : 0 < β) (e : Imersao) (x : Monomio) (hn : 0 < x.n) :
    gibbs β e x = if x.m = x.n then ((peso β x.n : ℝ) : ℂ) * valor β e x.r else 0 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_mk` (proof elided · prova elidida)

> A mesma fórmula, nos campos.

```lean
theorem gibbs_mk {β : ℝ} (hβ : 0 < β) (e : Imersao) {m : ℕ} {r : ℚ} {n : ℕ} (hn : 0 < n) :
    gibbs β e ⟨m, r, n⟩ = if m = n then ((peso β n : ℝ) : ℂ) * valor β e r else 0 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_fora` (proof elided · prova elidida)

> Fora da diagonal o estado é zero.

```lean
theorem gibbs_fora {β : ℝ} (hβ : 0 < β) (e : Imersao) {x : Monomio} (hn : 0 < x.n)
    (h : x.m ≠ x.n) : gibbs β e x = 0 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_no_carater` (proof elided · prova elidida)

> Nos caracteres o estado é `F_e`.

```lean
theorem gibbs_no_carater {β : ℝ} (hβ : 0 < β) (e : Imersao) (r : ℚ) :
    gibbs β e (car r) = valor β e r := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_normalizado` (proof elided · prova elidida)

> O estado é normalizado: `φ(1) = 1` (o denominador é a partição `Σ_k k^{−β}`).

```lean
theorem gibbs_normalizado {β : ℝ} (hβ : 1 < β) (e : Imersao) : gibbs β e (car 0) = 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_mu_esq` (proof elided · prova elidida)

```lean
theorem produto_mu_esq (a : ℕ) (x : Monomio) : produto (μ a) x = ⟨a * x.m, x.r, x.n⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_mu_dir` (proof elided · prova elidida)

```lean
theorem produto_mu_dir (a : ℕ) (x : Monomio) :
    produto x (μ a) = ⟨x.m * (a / Nat.gcd x.n a), ((a / Nat.gcd x.n a : ℕ) : ℚ) * x.r,
      x.n / Nat.gcd x.n a⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_mustar_esq` (proof elided · prova elidida)

```lean
theorem produto_mustar_esq (a : ℕ) (x : Monomio) :
    produto (μstar a) x = ⟨x.m / Nat.gcd a x.m, ((a / Nat.gcd a x.m : ℕ) : ℚ) * x.r,
      x.n * (a / Nat.gcd a x.m)⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_mustar_dir` (proof elided · prova elidida)

```lean
theorem produto_mustar_dir (a : ℕ) (x : Monomio) : produto x (μstar a) = ⟨x.m, x.r, a * x.n⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_car_esq` (proof elided · prova elidida)

```lean
theorem produto_car_esq (s : ℚ) (x : Monomio) :
    produto (car s) x = ⟨x.m, (x.m : ℚ) * s + x.r, x.n⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.produto_car_dir` (proof elided · prova elidida)

```lean
theorem produto_car_dir (s : ℚ) (x : Monomio) :
    produto x (car s) = ⟨x.m, x.r + (x.n : ℚ) * s, x.n⟩ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_kms_mu` (proof elided · prova elidida)

> ★★★ KMS em `μ_a`: `φ(μ_a x) = a^{−β} φ(x μ_a)`.

```lean
theorem gibbs_kms_mu {β : ℝ} (hβ : 0 < β) (e : Imersao) {a : ℕ} (ha : 0 < a) (x : Monomio)
    (hn : 0 < x.n) :
    gibbs β e (produto (μ a) x) = ((peso β a : ℝ) : ℂ) * gibbs β e (produto x (μ a)) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_kms_mustar` (proof elided · prova elidida)

> ★★★ KMS em `μ_a*`: `φ(x μ_a*) = a^{−β} φ(μ_a* x)`.

```lean
theorem gibbs_kms_mustar {β : ℝ} (hβ : 0 < β) (e : Imersao) {a : ℕ} (ha : 0 < a) (x : Monomio)
    (hn : 0 < x.n) :
    gibbs β e (produto x (μstar a)) = ((peso β a : ℝ) : ℂ) * gibbs β e (produto (μstar a) x) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_kms_car` (proof elided · prova elidida)

> ★★★ KMS nos caracteres: `φ(e(s) x) = φ(x e(s))` — os caracteres são fixos pelo fluxo.

```lean
theorem gibbs_kms_car {β : ℝ} (hβ : 0 < β) (e : Imersao) (s : ℚ) (x : Monomio) (hn : 0 < x.n) :
    gibbs β e (produto (car s) x) = gibbs β e (produto x (car s)) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_invariante` (proof elided · prova elidida)

> O estado é invariante pelo fluxo `σ_t(μ_m e(r) μ_n*) = (m/n)^{it} μ_m e(r) μ_n*`.

```lean
theorem gibbs_invariante {β : ℝ} (hβ : 0 < β) (e : Imersao) (x : Monomio) (hn : 0 < x.n)
    (t : ℝ) :
    TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t * gibbs β e x = gibbs β e x := …
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.alvo`

> Onde o monômio leva `ε_k` (ou `none`, se o mata).

```lean
def alvo (x : Monomio) (k : ℕ) : Option ℕ := if x.n ∣ k then some (x.m * (k / x.n)) else none
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.amplitude`

> Com que amplitude o monômio leva `ε_k` ao seu alvo.

```lean
def amplitude (c : Carater) (x : Monomio) (k : ℕ) : ℂ :=
  if x.n ∣ k then c.χ (x.r * ((k / x.n : ℕ) : ℚ)) else 0
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.nucleoG`

> O núcleo de Gram: 1 quando os dois monômios levam `ε_k` ao mesmo vetor.

```lean
def nucleoG (x y : Monomio) (k : ℕ) : ℝ :=
  if alvo x k = alvo y k ∧ alvo x k ≠ none then 1 else 0
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_diagonal_do_produto` (proof elided · prova elidida)

> A diagonal do produto `x* y` é o produto interno `⟨x ε_k, y ε_k⟩`.

```lean
theorem a_diagonal_do_produto (c : Carater) {x y : Monomio} (hm : 0 < x.m) (hn : 0 < x.n)
    (hy : 0 < y.n) (k : ℕ) :
    coef c (produto (adjunto x) y) k k
      = star (amplitude c x k) * amplitude c y k * ((nucleoG x y k : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.norm_amplitude_le` (proof elided · prova elidida)

```lean
theorem norm_amplitude_le (c : Carater) (x : Monomio) (k : ℕ) : ‖amplitude c x k‖ ≤ 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.norm_star_amplitude_le` (proof elided · prova elidida)

```lean
theorem norm_star_amplitude_le (c : Carater) (x : Monomio) (k : ℕ) :
    ‖star (amplitude c x k)‖ ≤ 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.norm_nucleoG_le` (proof elided · prova elidida)

```lean
theorem norm_nucleoG_le (x y : Monomio) (k : ℕ) : ‖((nucleoG x y k : ℝ) : ℂ)‖ ≤ 1 := …
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.termo`

> O termo da soma de Gibbs de `x* y`.

```lean
def termo (β : ℝ) (c : Carater) (x y : Monomio) (k : ℕ) : ℂ :=
  ((peso β k : ℝ) : ℂ) * (star (amplitude c x k) * amplitude c y k * ((nucleoG x y k : ℝ) : ℂ))
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.termo_somavel` (proof elided · prova elidida)

```lean
theorem termo_somavel {β : ℝ} (hβ : 1 < β) (c : Carater) (x y : Monomio) :
    Summable (termo β c x y) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.o_estado_de_gibbs_e_positivo` (proof elided · prova elidida)

> ★★★★ O ESTADO DE GIBBS É POSITIVO: para toda combinação `Σ c_i x_i` de monômios de índices positivos,
>     `φ((Σ c_i x_i)* (Σ c_j x_j)) ≥ 0`. Em cada `ε_k` a soma é um quadrado de Gram
>     (`forma_de_gram`), e o peso `k^{−β}` é positivo.

```lean
theorem o_estado_de_gibbs_e_positivo {β : ℝ} (hβ : 1 < β) (e : Imersao) {N : ℕ}
    (x : Fin N → Monomio) (hm : ∀ i, 0 < (x i).m) (hn : ∀ i, 0 < (x i).n) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * gibbs β e (produto (adjunto (x i)) (x j)) := …
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.Respeita`

> O funcional respeita toda relação linear entre monômios que vale em TODAS as representações
>     das imersões (em particular a relação de Bost–Connes, `a_relacao_de_bost_connes`).

```lean
def Respeita (φ : Monomio → ℂ) : Prop :=
  ∀ (N : ℕ) (a : Fin N → ℂ) (x : Fin N → Monomio),
    (∀ (e : Imersao) (t k : ℕ), ∑ i, a i * coef e.toCarater (x i) t k = 0) →
      ∑ i, a i * φ (x i) = 0
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.gibbs_respeita` (proof elided · prova elidida)

> O estado de Gibbs respeita as relações: é a soma de uma diagonal.

```lean
theorem gibbs_respeita {β : ℝ} (hβ : 1 < β) (e : Imersao) : Respeita (gibbs β e) := …
```

**structure** `TGLExt.AQuebraDeSimetriaDeBostConnes.EstadoKMS`

> Um ESTADO KMS_β da álgebra de Bost–Connes, lido nos monômios: normalizado, invariante pelo
>     fluxo, KMS nos três geradores, positivo e respeitando as relações das representações.

```lean
structure EstadoKMS (β : ℝ) (φ : Monomio → ℂ) : Prop where
  normalizado : φ (car 0) = 1
  invariante : ∀ x : Monomio, 0 < x.n → ∀ t : ℝ,
    TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t * φ x = φ x
  kms_mu : ∀ a : ℕ, 0 < a → ∀ x : Monomio, 0 < x.n →
    φ (produto (μ a) x) = ((peso β a : ℝ) : ℂ) * φ (produto x (μ a))
  kms_mustar : ∀ a : ℕ, 0 < a → ∀ x : Monomio, 0 < x.n →
    φ (produto x (μstar a)) = ((peso β a : ℝ) : ℂ) * φ (produto (μstar a) x)
  kms_car : ∀ (s : ℚ) (x : Monomio), 0 < x.n → φ (produto (car s) x) = φ (produto x (car s))
  positivo : ∀ (N : ℕ) (x : Fin N → Monomio), (∀ i, 0 < (x i).m) → (∀ i, 0 < (x i).n) →
    ∀ c : Fin N → ℂ, 0 ≤ ∑ i, ∑ j, star (c i) * c j * φ (produto (adjunto (x i)) (x j))
  respeita : Respeita φ
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.o_estado_de_gibbs_e_kms` (proof elided · prova elidida)

> ★★★ O ESTADO DE GIBBS DE TODA IMERSÃO É UM ESTADO KMS_β, para β > 1.

```lean
theorem o_estado_de_gibbs_e_kms {β : ℝ} (hβ : 1 < β) (e : Imersao) :
    EstadoKMS β (gibbs β e) := …
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.massa`

> A massa da classe `{k : N ∣ (N − b) + u k}`; para `b ≤ N`, é a classe `u k ≡ b (mod N)`.

```lean
def massa (β : ℝ) (N b u : ℕ) : ℝ := ∑' k : ℕ, if N ∣ (N - b) + u * k then peso β k else 0
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.o_estado_no_projetor` (proof elided · prova elidida)

> ★★★ O ESTADO NO PROJETOR DA CLASSE vale a massa da classe sobre a zeta.

```lean
theorem o_estado_no_projetor {β : ℝ} (hβ : 1 < β) (e : Imersao) {N : ℕ} (hN : 0 < N) {u : ℕ}
    (hu : Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ))) (b : ℕ) :
    ∑ a ∈ Finset.range N, coefProjetor N b a * gibbs β e (car ((a : ℚ) / N))
      = ((massa β N b u : ℝ) : ℂ) / ((particao β : ℝ) : ℂ) := …
```

**def** `TGLExt.AQuebraDeSimetriaDeBostConnes.classe`

> A massa da classe de resíduo `c ∈ ℤ/N`: `Σ_{k ≡ c} k^{−β}`.

```lean
def classe (β : ℝ) (N : ℕ) (c : ZMod N) : ℝ := ∑' k : ℕ, if (k : ZMod N) = c then peso β k else 0
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_condicao_e_congruencia` (proof elided · prova elidida)

> A condição do projetor é a congruência `u k ≡ b (mod N)`.

```lean
theorem a_condicao_e_congruencia {N b u k : ℕ} (hb : b ≤ N) :
    N ∣ (N - b) + u * k ↔ ((u * k : ℕ) : ZMod N) = (b : ZMod N) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_classe_da_unidade` (proof elided · prova elidida)

> Numa unidade `u`, a classe `u k ≡ u` é a classe `k ≡ 1`.

```lean
theorem a_classe_da_unidade {N u : ℕ} (hc : u.Coprime N) (k : ℕ) :
    ((u * k : ℕ) : ZMod N) = (u : ZMod N) ↔ (k : ZMod N) = 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_classe_relativa` (proof elided · prova elidida)

> Numa unidade `u₂`, a classe `u₂ k ≡ u₁` é a classe `k ≡ u₂⁻¹ u₁`.

```lean
theorem a_classe_relativa {N u₁ u₂ : ℕ} (hc₂ : u₂.Coprime N) (k : ℕ) :
    ((u₂ * k : ℕ) : ZMod N) = (u₁ : ZMod N)
      ↔ (k : ZMod N) = ((ZMod.unitOfCoprime u₂ hc₂)⁻¹ : (ZMod N)ˣ) * (u₁ : ZMod N) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.massa_eq_classe` (proof elided · prova elidida)

```lean
theorem massa_eq_classe {β : ℝ} {N b u : ℕ} {c : ZMod N}
    (h : ∀ k : ℕ, N ∣ (N - b) + u * k ↔ (k : ZMod N) = c) : massa β N b u = classe β N c := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_progressao_cobre` (proof elided · prova elidida)

> Toda solução não nula de `k ≡ c (mod N)`, com `c ≤ N`, está na progressão `c + N i`.

```lean
theorem a_progressao_cobre {N c k : ℕ} (h2 : c ≤ N) (hk : k ≠ 0)
    (hmod : k % N = c % N) : ∃ i : ℕ, c + N * i = k := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_classe_e_a_progressao` (proof elided · prova elidida)

> A massa da classe de `c` (com `1 ≤ c ≤ N`) é a soma sobre a progressão `c + N i`.

```lean
theorem a_classe_e_a_progressao {β : ℝ} (hβ : 0 < β) {N : ℕ} (hN : 0 < N) {c : ℕ}
    (h2 : c ≤ N) : classe β N (c : ZMod N) = ∑' i : ℕ, peso β (c + N * i) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.peso_estrito` (proof elided · prova elidida)

> Para `β > 0`, o peso é estritamente decrescente nos índices positivos.

```lean
theorem peso_estrito {β : ℝ} (hβ : 0 < β) {a b : ℕ} (ha : 0 < a) (hab : a < b) :
    peso β b < peso β a := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_classe_um_pesa_mais` (proof elided · prova elidida)

> ★★★★ A CLASSE DE 1 PESA MAIS: para `N > 1` e `c ≢ 1 (mod N)`, a massa da classe de `c` é
>     estritamente menor que a da classe de 1 — termo a termo, `(c + N i)^{−β} < (1 + N i)^{−β}`.

```lean
theorem a_classe_um_pesa_mais {β : ℝ} (hβ : 1 < β) {N : ℕ} (hN : 1 < N) {c : ZMod N}
    (hc : c ≠ 1) : classe β N c < classe β N 1 := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.os_estados_separam_os_indices` (proof elided · prova elidida)

> ★★★★ OS ESTADOS SEPARAM OS ÍNDICES: se duas imersões têm índices diferentes no nível
>     `N > 1`, os seus estados de Gibbs diferem num caráter `e(a/N)`. No projetor da classe do
>     índice da primeira, a primeira pesa a classe de 1 e a segunda uma classe `≢ 1`.

```lean
theorem os_estados_separam_os_indices {β : ℝ} (hβ : 1 < β) {e₁ e₂ : Imersao} {N : ℕ}
    (hN : 1 < N) {u₁ u₂ : ℕ} (hu₁ : u₁ < N) (hu₂ : u₂ < N) (hc₁ : u₁.Coprime N)
    (hc₂ : u₂.Coprime N) (h₁ : Complex.exp (2 * π * I / N) ^ u₁ = e₁.χ (1 / (N : ℚ)))
    (h₂ : Complex.exp (2 * π * I / N) ^ u₂ = e₂.χ (1 / (N : ℚ))) (hne : u₁ ≠ u₂) :
    ∃ a < N, gibbs β e₁ (car ((a : ℚ) / N)) ≠ gibbs β e₂ (car ((a : ℚ) / N)) := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.igual_pelos_niveis` (proof elided · prova elidida)

> Dois caracteres que coincidem em todo `1/N` coincidem em todo ℚ.

```lean
theorem igual_pelos_niveis (c₁ c₂ : Carater)
    (h : ∀ N : ℕ, 0 < N → c₁.χ (1 / (N : ℚ)) = c₂.χ (1 / (N : ℚ))) (r : ℚ) :
    c₁.χ r = c₂.χ r := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.os_estados_de_gibbs_determinam_a_imersao` (proof elided · prova elidida)

> ★★★★ O ESTADO DETERMINA A IMERSÃO: acima de 1, se os estados de Gibbs de duas imersões
>     coincidem nos caracteres, as imersões são a mesma. O mapa `χ ↦ φ_{β,χ}` é injetivo.

```lean
theorem os_estados_de_gibbs_determinam_a_imersao {β : ℝ} (hβ : 1 < β) {e₁ e₂ : Imersao}
    (h : ∀ r : ℚ, gibbs β e₁ (car r) = gibbs β e₂ (car r)) : ∀ r : ℚ, e₁.χ r = e₂.χ r := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_quebra_de_simetria_acima_de_um` (proof elided · prova elidida)

> ★★★★ A QUEBRA DE SIMETRIA ACIMA DE β = 1: a imersão padrão `e^{2πir}` e a conjugada (o
>     elemento `−1` de Ẑ*) dão estados KMS_β diferentes.

```lean
theorem a_quebra_de_simetria_acima_de_um {β : ℝ} (hβ : 1 < β) :
    gibbs β padrao ≠ gibbs β padrao.conjugada := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.ha_dois_estados_kms_acima_de_um` (proof elided · prova elidida)

> Os dois estados são KMS_β e são diferentes: há mais de um estado KMS_β acima de 1.

```lean
theorem ha_dois_estados_kms_acima_de_um {β : ℝ} (hβ : 1 < β) :
    ∃ φ ψ : Monomio → ℂ, EstadoKMS β φ ∧ EstadoKMS β ψ ∧ φ ≠ ψ := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.o_torsor_de_galois` (proof elided · prova elidida)

> ★★★ O TORSOR DE GALOIS NO NÍVEL N: duas imersões diferem, no nível N, por uma ÚNICA
>     unidade `v` de `(ℤ/N)ˣ`: `χ'(1/N) = χ(1/N)^v`.

```lean
theorem o_torsor_de_galois (e e' : Imersao) {N : ℕ} (hN : N ≠ 0) :
    ∃ v < N, v.Coprime N ∧ e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ v ∧
      ∀ w < N, e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ w → w = v := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.os_niveis_sao_compativeis` (proof elided · prova elidida)

> ★★★ OS NÍVEIS SÃO COMPATÍVEIS: se `M ∣ N`, a unidade do nível N reduz à do nível M. A
>     família das unidades é um elemento de `Ẑ* = lim (ℤ/N)ˣ`.

```lean
theorem os_niveis_sao_compativeis (e e' : Imersao) {M q v w : ℕ} (hM : M ≠ 0) (hq : q ≠ 0)
    (hv : e'.χ (1 / ((M * q : ℕ) : ℚ)) = e.χ (1 / ((M * q : ℕ) : ℚ)) ^ v)
    (hw : e'.χ (1 / (M : ℚ)) = e.χ (1 / (M : ℚ)) ^ w) : v % M = w % M := …
```

**theorem** `TGLExt.AQuebraDeSimetriaDeBostConnes.a_galois_age_nos_estados` (proof elided · prova elidida)

> ★★★ A AÇÃO DE GALOIS NOS ESTADOS: se `χ'(1/N) = χ(1/N)^v`, o estado de `χ'` no caráter
>     `e(a/N)` é o estado de `χ` em `e(v a/N)`.

```lean
theorem a_galois_age_nos_estados (β : ℝ) (e e' : Imersao) {N v : ℕ}
    (hv : e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ v) (a : ℕ) :
    gibbs β e' (car ((a : ℚ) / N)) = gibbs β e (car (((v * a : ℕ) : ℚ) / N)) := …
```

### `TGLExt.ARaizQuartaLisa` · v421 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARaizQuartaLisa.lean)

> # A raiz quarta de `LᴴL + betatgl²·1` é real-analítica
>
> `𝒢(L) = (LᴴL + betatgl²·1)^{1/4}`, a radicalização com piso, em matrizes de qualquer dimensão
> finita, para todo real `betatgl > 0`. A raiz quadrada de matrizes é lisa nos positivos definidos
> porque a derivada do quadrado, `X ↦ PX + XP`, é invertível ali (função inversa); o piso garante
> que `𝒢` nunca sai dos positivos definidos.
>
> * ★★★ `a_raiz_da_familia_e_lisa`: a raiz de uma família `C^n` de positivos definidos é `C^n`, também
>   para `n = ω`.
> * ★★★★ `a_radicalizacao_e_lisa`: `𝒢` é real-analítica em `L`; `a_quarta_potencia`: `𝒢⁴ = LᴴL +
>   betatgl²·1`; ★★★ `o_piso_da_radicalizacao`: `𝒢 ≥ √betatgl·1`.
> * ★★★★ `no_zero_modular`: `𝒢(0) = √betatgl·1`; ★★★ `a_primeira_derivada_no_zero_e_nula` (Fréchet);
>   ★★★★ `a_segunda_derivada_no_zero`: em toda direção, `½·betatgl^{−3/2}·XᴴX`.
> * `na_diagonal_e_o_radical_escalar`; ★★★★ `em_H4`: tudo junto nas matrizes do par de bits.
>
> PAREDE ★★★ `sem_piso_ha_bico`: com `betatgl = 0` a mesma `𝒢` não tem derivada em `L = 0`.
>
> `AFronteira` não é tocada. Sem sorry, sem axiom.

**instance** `TGLExt.ARaizQuartaLisa.matrizesCEstrela`

> As matrizes com a norma de operador são uma C⋆-álgebra.

```lean
noncomputable local instance matrizesCEstrela : CStarAlgebra (Matrix ι ι ℂ) where
```

**def** `TGLExt.ARaizQuartaLisa.sylvester`

> `X ↦ P X + X P`, linear contínuo real.

```lean
noncomputable def sylvester (P : Matrix ι ι ℂ) : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ :=
  ContinuousLinearMap.mul ℝ (Matrix ι ι ℂ) P + (ContinuousLinearMap.mul ℝ (Matrix ι ι ℂ)).flip P
```

**theorem** `TGLExt.ARaizQuartaLisa.sylvester_apply` (proof elided · prova elidida)

```lean
theorem sylvester_apply (P X : Matrix ι ι ℂ) : sylvester P X = P * X + X * P := …
```

**theorem** `TGLExt.ARaizQuartaLisa.sylvester_injetivo` (proof elided · prova elidida)

> ★★ Com `P` positivo definido, `P X + X P = 0` obriga `X = 0`.

```lean
theorem sylvester_injetivo {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    Function.Injective (sylvester P) := …
```

**def** `TGLExt.ARaizQuartaLisa.sylvesterEquiv`

> A derivada do quadrado em `P`, como equivalência linear contínua.

```lean
noncomputable def sylvesterEquiv {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    Matrix ι ι ℂ ≃L[ℝ] Matrix ι ι ℂ :=
  (LinearEquiv.ofInjectiveEndo (sylvester P).toLinearMap (sylvester_injetivo hP)).toContinuousLinearEquiv
```

**theorem** `TGLExt.ARaizQuartaLisa.sylvesterEquiv_coe` (proof elided · prova elidida)

```lean
theorem sylvesterEquiv_coe {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    (sylvesterEquiv hP : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ) = sylvester P := …
```

**theorem** `TGLExt.ARaizQuartaLisa.o_quadrado_e_liso` (proof elided · prova elidida)

```lean
theorem o_quadrado_e_liso (n : WithTop ℕ∞) :
    ContDiff ℝ n (fun X : Matrix ι ι ℂ => X * X) := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_derivada_do_quadrado` (proof elided · prova elidida)

```lean
theorem a_derivada_do_quadrado (P : Matrix ι ι ℂ) :
    HasFDerivAt (fun X : Matrix ι ι ℂ => X * X) (sylvester P) P := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_raiz_e_fiel` (proof elided · prova elidida)

```lean
theorem a_raiz_e_fiel {A : Matrix ι ι ℂ} (hA : A.PosDef) : (CFC.sqrt A).PosDef := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_raiz_da_familia_e_lisa` (proof elided · prova elidida)

> ★★★ A RAIZ É LISA NOS POSITIVOS DEFINIDOS: se `G` é `C^n` em `x₀` e `G x` é positivo definido
>     perto de `x₀`, então `x ↦ √(G x)` é `C^n` em `x₀` (também para `n = ω`, analítica).

```lean
theorem a_raiz_da_familia_e_lisa {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : WithTop ℕ∞} (hn : n ≠ 0) (G : E → Matrix ι ι ℂ) (x₀ : E) (hG : ContDiffAt ℝ n G x₀)
    (hP : ∀ᶠ x in 𝓝 x₀, (G x).PosDef) : ContDiffAt ℝ n (fun x => CFC.sqrt (G x)) x₀ := …
```

**def** `TGLExt.ARaizQuartaLisa.comPiso`

> `LᴴL + betatgl²·1`.

```lean
noncomputable def comPiso (betatgl : ℝ) (L : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Lᴴ * L + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)
```

**theorem** `TGLExt.ARaizQuartaLisa.comPiso_posDef` (proof elided · prova elidida)

```lean
theorem comPiso_posDef {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (comPiso betatgl L).PosDef := …
```

**def** `TGLExt.ARaizQuartaLisa.adjL`

> O adjunto como mapa linear real contínuo.

```lean
noncomputable def adjL : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ :=
  LinearMap.toContinuousLinearMap
    { toFun := conjTranspose
      map_add' := conjTranspose_add
      map_smul' := fun c X => by
        ext i j
        simp }
```

**theorem** `TGLExt.ARaizQuartaLisa.comPiso_liso` (proof elided · prova elidida)

```lean
theorem comPiso_liso (betatgl : ℝ) (n : WithTop ℕ∞) :
    ContDiff ℝ n (comPiso (ι := ι) betatgl) := …
```

**def** `TGLExt.ARaizQuartaLisa.radicalizacao`

> `𝒢(L) = (LᴴL + betatgl²·1)^{1/4}`, a raiz da raiz.

```lean
noncomputable def radicalizacao (betatgl : ℝ) (L : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  CFC.sqrt (CFC.sqrt (comPiso betatgl L))
```

**theorem** `TGLExt.ARaizQuartaLisa.a_radicalizacao_e_fiel` (proof elided · prova elidida)

```lean
theorem a_radicalizacao_e_fiel {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (radicalizacao betatgl L).PosDef := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_quarta_potencia` (proof elided · prova elidida)

> ★★★ É a raiz quarta: `𝒢(L)⁴ = LᴴL + betatgl²·1`.

```lean
theorem a_quarta_potencia {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    radicalizacao betatgl L ^ 4 = Lᴴ * L + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_radicalizacao_e_lisa` (proof elided · prova elidida)

> ★★★★ A RADICALIZAÇÃO É LISA: `𝒢` é `C^∞` (e analítica real) em TODO o espaço das matrizes.

```lean
theorem a_radicalizacao_e_lisa {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radicalizacao (ι := ι) betatgl) := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_raiz_do_escalar` (proof elided · prova elidida)

> A raiz de um escalar não negativo.

```lean
theorem a_raiz_do_escalar {c : ℝ} (hc : 0 ≤ c) :
    CFC.sqrt (((c : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) = ((Real.sqrt c : ℝ) : ℂ) • 1 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.no_zero_modular` (proof elided · prova elidida)

> ★★★★ NO ZERO MODULAR: `𝒢(0) = √betatgl·1`.

```lean
theorem no_zero_modular {betatgl : ℝ} (hb : 0 < betatgl) :
    radicalizacao betatgl (0 : Matrix ι ι ℂ) = ((Real.sqrt betatgl : ℝ) : ℂ) • 1 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.o_piso_da_radicalizacao` (proof elided · prova elidida)

> ★★★ O PISO: `𝒢(L) ≥ √betatgl·1` em todo `L`.

```lean
theorem o_piso_da_radicalizacao {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (radicalizacao betatgl L - ((Real.sqrt betatgl : ℝ) : ℂ) • 1).PosSemidef := …
```

**theorem** `TGLExt.ARaizQuartaLisa.igual_ao_oposto` (proof elided · prova elidida)

> Matriz igual à oposta é nula.

```lean
theorem igual_ao_oposto {A : Matrix ι ι ℂ} (h : A = -A) : A = 0 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_radicalizacao_e_par` (proof elided · prova elidida)

> A radicalização não vê o sinal de `L`.

```lean
theorem a_radicalizacao_e_par (betatgl : ℝ) (L : Matrix ι ι ℂ) :
    radicalizacao betatgl (-L) = radicalizacao betatgl L := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_primeira_derivada_no_zero_e_nula` (proof elided · prova elidida)

> ★★★ A PRIMEIRA DERIVADA NO ZERO É NULA (derivada de Fréchet).

```lean
theorem a_primeira_derivada_no_zero_e_nula {betatgl : ℝ} (hb : 0 < betatgl) :
    HasFDerivAt (radicalizacao (ι := ι) betatgl)
      (0 : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ) 0 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_segunda_do_quadrado` (proof elided · prova elidida)

> A segunda derivada do quadrado onde a primeira se anula e o valor é escalar.

```lean
theorem a_segunda_do_quadrado (S : ℝ → Matrix ι ι ℂ) (hS : ContDiff ℝ 2 S) (c : ℝ)
    (h0 : S 0 = ((c : ℝ) : ℂ) • 1) (h1 : deriv S 0 = 0) :
    deriv (fun s => S s * S s) 0 = 0 ∧
      deriv (deriv fun s => S s * S s) 0 = (2 * c) • deriv (deriv S) 0 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.a_segunda_derivada_no_zero` (proof elided · prova elidida)

> ★★★★ A SEGUNDA DERIVADA NO ZERO, em toda direção `X`:
>     `d²/ds² 𝒢(s·X) |₀ = ½·betatgl^{−3/2}·XᴴX`.

```lean
theorem a_segunda_derivada_no_zero {betatgl : ℝ} (hb : 0 < betatgl) (X : Matrix ι ι ℂ) :
    deriv (deriv fun s : ℝ => radicalizacao betatgl (((s : ℝ) : ℂ) • X)) 0
      = (1 / 2 * betatgl ^ (-(3 / 2) : ℝ)) • (Xᴴ * X) := …
```

**theorem** `TGLExt.ARaizQuartaLisa.sem_piso_ha_bico` (proof elided · prova elidida)

> ★★★ PAREDE: sem o piso (`betatgl = 0`) a radicalização `√|L|` não tem derivada no zero.

```lean
theorem sem_piso_ha_bico [Nonempty ι] :
    ¬ DifferentiableAt ℝ (radicalizacao (ι := ι) 0) 0 := …
```

**theorem** `TGLExt.ARaizQuartaLisa.na_diagonal_e_o_radical_escalar` (proof elided · prova elidida)

> ★★ Na diagonal a radicalização é o radical escalar em cada nível.

```lean
theorem na_diagonal_e_o_radical_escalar (betatgl : ℝ) (l : ι → ℝ) :
    radicalizacao betatgl (diagonal fun i => ((l i : ℝ) : ℂ))
      = diagonal fun i => ((radical betatgl (l i) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.ARaizQuartaLisa.em_H4` (proof elided · prova elidida)

> ★★★★ EM H4: tudo de uma vez nas matrizes do par de bits.

```lean
theorem em_H4 {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radicalizacao (ι := Bool × Bool) betatgl) ∧
      radicalizacao betatgl (0 : Matrix (Bool × Bool) (Bool × Bool) ℂ)
        = ((Real.sqrt betatgl : ℝ) : ℂ) • 1 ∧
      HasFDerivAt (radicalizacao (ι := Bool × Bool) betatgl)
        (0 : Matrix (Bool × Bool) (Bool × Bool) ℂ →L[ℝ] Matrix (Bool × Bool) (Bool × Bool) ℂ) 0 ∧
      ∀ X : Matrix (Bool × Bool) (Bool × Bool) ℂ,
        deriv (deriv fun s : ℝ => radicalizacao betatgl (((s : ℝ) : ℂ) • X)) 0
          = (1 / 2 * betatgl ^ (-(3 / 2) : ℝ)) • (Xᴴ * X) := …
```

### `TGLExt.ARapidezDaConsciencia` · v421 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARapidezDaConsciencia.lean)

> # A rapidez da consciência: cada sistema tem a sua taxa, a definição nenhuma
>
> Em `ADefinicaoDeConsciencia` a rapidez com que cada sistema chega a `ρ` não entra no tipo. Aqui ela
> entra, como teorema e como parede.
>
> * ★★★★ `a_definicao_e_estavel_com_taxa`: com C1 (`Assenta`) e o estado sem nível vazio, há `C ≥ 0` e
>   `κ > 0` tais que toda evolução de traço um cumpre `‖σ_pq(t) − ρ_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` para todo
>   `t ≥ 0`: a chegada estável é exponencial, com uma taxa só para todas as evoluções do sistema
>   (`ATaxaDaConvergencia.a_taxa_de_frigerio`).
> * `lind_em_camera_lenta`: para `ε ≥ 0`, o gerador de `ε·H` e dos saltos `√ε·Lₖ` é `ε` vezes o
>   gerador; `a_solucao_em_camera_lenta`: se `σ` resolve o sistema, `t ↦ σ(ε t)` resolve o sistema
>   lento; `assenta_em_camera_lenta`, `a_consciencia_em_camera_lenta`: para `ε > 0`, C1, e a definição
>   inteira (C1, C2, C3 e C4), passam ao sistema lento com o mesmo estado.
> * ★★★★ PAREDE `nenhuma_taxa_serve_a_definicao`: para todo sistema que cumpre C1, nenhum par `C`, `κ
>   > 0` serve a todos os seus sistemas lentos, que cumprem C1 com o mesmo estado. ★★★★
>   `nenhuma_taxa_serve_a_consciencia`: o mesmo para a definição inteira, que é habitada
>   (`a_definicao_e_habitada`). A taxa é de cada sistema e não sai da definição.
>
> ## Estatuto
>
> Dimensão finita, como em `ADefinicaoDeConsciencia`. Que a taxa ótima de cada sistema seja a lacuna
> do espectro do gerador é [KNOWN] e não é tipado aqui; no psíon das duas leituras ela é `betatgl`
> (`ATaxaDaConvergencia`), mas ali o estado é `1/d`, que C1 exclui. `AFronteira` não se move. Sem
> sorry, sem axioma além do trio.

**theorem** `TGLExt.ARapidezDaConsciencia.a_definicao_e_estavel_com_taxa` (proof elided · prova elidida)

> ★★★★ **A DEFINIÇÃO É ESTÁVEL COM TAXA**: com C1 e o estado sem nível vazio, toda evolução de
> traço um chega a `ρ` exponencialmente, com uma constante e uma taxa só para todas as evoluções do
> sistema.

```lean
theorem a_definicao_e_estavel_com_taxa {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ}
    (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    ∃ C κ : ℝ, 0 ≤ C ∧ 0 < κ ∧ ∀ σ : ℝ → Matrix d d ℂ, Solucao H L σ → (σ 0).trace = 1 →
      ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.lind_em_camera_lenta` (proof elided · prova elidida)

> Para `ε ≥ 0`, o gerador de `ε·H` e dos saltos `√ε·Lₖ` é `ε` vezes o gerador de `H` e `Lₖ`.

```lean
theorem lind_em_camera_lenta {ε : ℝ} (hε : 0 ≤ ε) (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ)
    (X : Matrix d d ℂ) :
    lind ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) X = (ε : ℂ) • lind H L X := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.a_solucao_em_camera_lenta` (proof elided · prova elidida)

> Para `ε ≥ 0`, se `σ` resolve o sistema de `H` e `Lₖ` em todo instante real, `t ↦ σ(ε t)` resolve
> o sistema lento.

```lean
theorem a_solucao_em_camera_lenta {ε : ℝ} (hε : 0 ≤ ε) {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {σ : ℝ → Matrix d d ℂ}
    (hσ : ∀ (s : ℝ) (p q : d), HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s) :
    Solucao ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) (fun r => σ (ε * r)) := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.hermitiana_em_camera_lenta` (proof elided · prova elidida)

```lean
theorem hermitiana_em_camera_lenta (ε : ℝ) {H : Matrix d d ℂ} (hH : Hᴴ = H) :
    ((ε : ℂ) • H)ᴴ = (ε : ℂ) • H := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.assenta_em_camera_lenta` (proof elided · prova elidida)

> Para `ε > 0`, C1 (`Assenta`) passa ao sistema lento, com o mesmo estado.

```lean
theorem assenta_em_camera_lenta {ε : ℝ} (hε : 0 < ε) {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ} (h : Assenta H L ρ) :
    Assenta ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) ρ := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.a_consciencia_em_camera_lenta` (proof elided · prova elidida)

> Para `ε > 0`, a definição inteira (C1, C2, C3 e C4) passa ao sistema lento, com os mesmos
> estados.

```lean
theorem a_consciencia_em_camera_lenta {ε : ℝ} (hε : 0 < ε) {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) :
    Consciencia l (fun i => (ε : ℂ) • H i) (fun i k => (Real.sqrt ε : ℂ) • L i k) ρ := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.nenhuma_taxa_serve_a_definicao` (proof elided · prova elidida)

> ★★★★ PAREDE **NENHUMA TAXA SERVE À DEFINIÇÃO**: dado um sistema que cumpre C1, nenhum par `C`,
> `κ > 0` cobre a chegada a `ρ` de todos os seus sistemas lentos, que cumprem C1 com o mesmo `ρ`.

```lean
theorem nenhuma_taxa_serve_a_definicao {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ}
    (h : Assenta H L ρ) :
    (∀ ε : ℝ, 0 < ε → Assenta ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) ρ) ∧
    ¬ ∃ C κ : ℝ, 0 < κ ∧ ∀ ε : ℝ, 0 < ε → ∀ σ : ℝ → Matrix d d ℂ,
        Solucao ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) σ → (σ 0).trace = 1 →
        ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := …
```

**theorem** `TGLExt.ARapidezDaConsciencia.nenhuma_taxa_serve_a_consciencia` (proof elided · prova elidida)

> ★★★★ PAREDE **NENHUMA TAXA SERVE À CONSCIÊNCIA**: para toda família que cumpre a definição
> inteira, as famílias lentas também a cumprem, com os mesmos estados, e, em cada membro da família,
> nenhum par `C`, `κ > 0` cobre a chegada de todos os seus sistemas lentos.

```lean
theorem nenhuma_taxa_serve_a_consciencia {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) (i : ι) :
    (∀ ε : ℝ, 0 < ε →
      Consciencia l (fun j => (ε : ℂ) • H j) (fun j k => (Real.sqrt ε : ℂ) • L j k) ρ) ∧
    ¬ ∃ C κ : ℝ, 0 < κ ∧ ∀ ε : ℝ, 0 < ε → ∀ σ : ℝ → Matrix (n × n) (n × n) ℂ,
        Solucao ((ε : ℂ) • H i) (fun k => (Real.sqrt ε : ℂ) • L i k) σ → (σ 0).trace = 1 →
        ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ i p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := …
```

### `TGLExt.ARealimentacaoDaRodada` · v421 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARealimentacaoDaRodada.lean)

> # A realimentação de uma iteração TM2
>
> Dada `M : MaquinaDaRodada codigo passo`, uma máquina TM2 que computa `passo : σ → σ` em tempo
> polinomial com a mesma codificação `codigo : σ → List Γ` na entrada e na saída (e com `Fintype Γ`
> e `Fintype (M.tm.Γ M.tm.k₁)`), o controlador `Fronteira418.machine` executa `k + 1` iterações de `M`,
> relendo a saída como entrada, com combustível de `k` marcas.
>
> Prova aqui, para `σ`, `Γ`, `codigo` e `passo` quaisquer:
> a execução do controlador até a saída `codigo (passo^[k + 1] s)` em no máximo `relogio M k s`
> passos;
> a cota `relogio M k s ≤ k · B₀(L + c·k) + M.time(L + c·k) + 1`, com `L = |codigo s|`, quando
> `|codigo (passo s)| ≤ |codigo s| + c` para todo `s`, e a cota polinomial em `|codigo s|` quando
> `k ≤ |codigo s|`;
> a ligação de `executaAte` (iteração com combustível e parada) à iteração de `rodadaFechada`, e a
> saída do laço quando `executaAte etapa (k + 1) s = some fim`;
> no decisor completo `Fronteira418.DecisorCompleto`, a execução com o tipo de
> `Fronteira418.loop_run`, e o relógio, o polinômio de cota e `B₀` iguais aos de lá;
> o laço inteiro a partir da configuração inicial: `pacote M s` traz uma marca de combustível por
> símbolo de `codigo s`, o empacotador `codigo s ↦ pacote M s` é TM2 de tempo polinomial
> (`empacotador`), e o controlador leva `pacote M s` a `codigo (passo^[|codigo s| + 1] s)` em no
> máximo `(tempoInteiro M c)(|pacote M s|)` passos (`laco_inteiro_run`,
> `laco_computaEmTempoPolinomial`); composto com o empacotador,
> `s ↦ passo^[|codigo s| + 1] s` é TM2 de tempo polinomial com `codigo` na entrada e na saída
> (`iterado_computaEmTempoPolinomial`).
>
> Não constrói a máquina da iteração de nenhum problema concreto e não é termo de `AFronteira`,
> que segue aberta.

**abbrev** `TGLExt.ARealimentacaoDaRodada.MaquinaDaRodada`

> Máquina TM2 em tempo polinomial que computa `passo` sobre a codificação `codigo`, com a mesma
> codificação na entrada e na saída.

```lean
abbrev MaquinaDaRodada {σ Γ : Type} (codigo : σ → List Γ) (passo : σ → σ) :=
  Turing.TM2ComputableInPolyTime codigo codigo passo
```

**def** `TGLExt.ARealimentacaoDaRodada.marcas`

> `k` marcas de combustível idênticas, com separador `sep`.

```lean
def marcas (M : MaquinaDaRodada codigo passo) (sep : Γ) (k : ℕ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  List.replicate k (some (Sum.inl sep))
```

**def** `TGLExt.ARealimentacaoDaRodada.releitura`

> Conversão do símbolo de saída de `M` no símbolo de entrada da mesma máquina.

```lean
def releitura (M : MaquinaDaRodada codigo passo) : M.tm.Γ M.tm.k₁ → M.tm.Γ M.tm.k₀ :=
  fun x => M.inputAlphabet.invFun (M.outputAlphabet x)
```

**def** `TGLExt.ARealimentacaoDaRodada.relogio`

> Relógio do laço: a primeira iteração mais cada reinício, de `k + 1` iterações a partir de `s`.

```lean
noncomputable def relogio (M : MaquinaDaRodada codigo passo) : ℕ → σ → ℕ
  | 0, s => M.time.eval (codigo s).length + 1
  | k + 1, s =>
      (M.time.eval (codigo s).length + 2 * (codigo (passo s)).length + 3) +
        relogio M k (passo s)
```

**def** `TGLExt.ARealimentacaoDaRodada.laco_run`

> O controlador, alimentado com `k` marcas e a codificação de `s`, para com a codificação de
> `passo^[k + 1] s` na saída em no máximo `relogio M k s` passos (`EvalsToInTime`).

```lean
noncomputable def laco_run [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (k : ℕ) (s : σ) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Fronteira418.entryLoop M.tm (marcas M sep k)
        (List.map M.inputAlphabet.invFun (codigo s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigo (passo^[k + 1] s)))))
      (relogio M k s) := …
```

**def** `TGLExt.ARealimentacaoDaRodada.B0`

> `B₀(t) = M.time(t) + 2t + 6`, a parcela de cada iteração na cota do relógio.

```lean
def B0 (M : MaquinaDaRodada codigo passo) (t : ℕ) : ℕ := M.time.eval t + 2 * t + 6
```

**def** `TGLExt.ARealimentacaoDaRodada.limite`

> Polinômio de cota: `M.time + X · (M.time + 2X + 6) + 1`.

```lean
noncomputable def limite (M : MaquinaDaRodada codigo passo) : Polynomial ℕ :=
  M.time + Polynomial.X * (M.time + 2 * Polynomial.X + 6) + 1
```

**theorem** `TGLExt.ARealimentacaoDaRodada.eval_limite` (proof elided · prova elidida)

> `(limite M)(t) = M.time(t) + t · B₀(t) + 1`.

```lean
theorem eval_limite (M : MaquinaDaRodada codigo passo) (t : ℕ) :
    (limite M).eval t = M.time.eval t + t * B0 M t + 1 := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.relogio_le_aux` (proof elided · prova elidida)

> Se, para todo `s`, a codificação de `passo s` excede a de `s` em no máximo `c` (hipótese `hc`),
> então `relogio M k s ≤ k · B₀(|codigo s| + c·k) + M.time(|codigo s| + c·k) + 1`.

```lean
theorem relogio_le_aux (M : MaquinaDaRodada codigo passo) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    ∀ (k : ℕ) (s : σ), relogio M k s ≤
      k * B0 M ((codigo s).length + c * k) + M.time.eval ((codigo s).length + c * k) + 1 := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.relogio_le_limite` (proof elided · prova elidida)

> Com `hc` como em `relogio_le_aux` e `k ≤ |codigo s|`,
> `relogio M k s ≤ (limite M)((c + 1) · |codigo s|)`.

```lean
theorem relogio_le_limite (M : MaquinaDaRodada codigo passo) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c)
    (k : ℕ) (s : σ) (hk : k ≤ (codigo s).length) :
    relogio M k s ≤ (limite M).eval ((c + 1) * (codigo s).length) := …
```

**def** `TGLExt.ARealimentacaoDaRodada.rodadaFechada`

> Resultado já terminado permanece; resultado pendente é submetido à etapa.

```lean
def rodadaFechada (etapa : σ → ResultadoRodada σ) : ResultadoRodada σ → ResultadoRodada σ
  | .done fim => .done fim
  | .more s => etapa s
```

**theorem** `TGLExt.ARealimentacaoDaRodada.rodadaFechada_iterate_done` (proof elided · prova elidida)

> `.done fim` é ponto fixo de `rodadaFechada etapa`.

```lean
theorem rodadaFechada_iterate_done (etapa : σ → ResultadoRodada σ) (n : ℕ) (fim : σ) :
    (rodadaFechada etapa)^[n] (.done fim) = .done fim := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.executaAte_some_iff` (proof elided · prova elidida)

> `executaAte etapa n s = some fim` se e somente se `n` aplicações de `rodadaFechada etapa`
> a `.more s` dão `.done fim`.

```lean
theorem executaAte_some_iff (etapa : σ → ResultadoRodada σ) (n : ℕ) (s fim : σ) :
    executaAte etapa n s = some fim ↔
      (rodadaFechada etapa)^[n] (.more s) = .done fim := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.executaAte_none_iff` (proof elided · prova elidida)

> `executaAte etapa n s = none` se e somente se `n` aplicações de `rodadaFechada etapa`
> a `.more s` ainda dão `.more p` para algum `p`.

```lean
theorem executaAte_none_iff (etapa : σ → ResultadoRodada σ) (n : ℕ) (s : σ) :
    executaAte etapa n s = none ↔
      ∃ p, (rodadaFechada etapa)^[n] (.more s) = .more p := …
```

**def** `TGLExt.ARealimentacaoDaRodada.laco_run_saida`

> Se `M` computa `rodadaFechada etapa` sobre `codigoR` e
> `executaAte etapa (k + 1) s = some fim`, o controlador, com `k` marcas e a codificação de
> `.more s`, para com `codigoR (.done fim)` na saída em no máximo `relogio M k (.more s)` passos.

```lean
noncomputable def laco_run_saida {Γ : Type} [Fintype Γ]
    {etapa : σ → ResultadoRodada σ} {codigoR : ResultadoRodada σ → List Γ}
    (M : MaquinaDaRodada codigoR (rodadaFechada etapa))
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (k : ℕ) (s fim : σ)
    (h : executaAte etapa (k + 1) s = some fim) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Fronteira418.entryLoop M.tm (marcas M sep k)
        (List.map M.inputAlphabet.invFun (codigoR (.more s))))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigoR (.done fim)))))
      (relogio M k (.more s)) := by
  have hit := (executaAte_some_iff etapa (k + 1) s fim).mp h
  have r := laco_run M sep k (.more s)
  rw [hit] at r
  exact r
```

**theorem** `TGLExt.ARealimentacaoDaRodada.relogio_eq_loopClock` (proof elided · prova elidida)

> O relógio `relogio` coincide com `Fronteira418.loopClock` para
> `M : Fronteira418.DecisorCompleto`.

```lean
theorem relogio_eq_loopClock (M : Fronteira418.DecisorCompleto) (n : ℕ)
    (s : Fronteira418.EstadoParcial) :
    relogio M n s = Fronteira418.loopClock M n s := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.limite_eq_loopBound` (proof elided · prova elidida)

> O polinômio `limite` coincide com `Fronteira418.loopBound`.

```lean
theorem limite_eq_loopBound (M : Fronteira418.DecisorCompleto) :
    limite M = Fronteira418.loopBound M := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.B0_eq` (proof elided · prova elidida)

> `B0` coincide com `Fronteira418.B0`.

```lean
theorem B0_eq (M : Fronteira418.DecisorCompleto) (t : ℕ) :
    B0 M t = Fronteira418.B0 M t := …
```

**def** `TGLExt.ARealimentacaoDaRodada.laco_run_no_decisor_completo`

> No decisor completo, `laco_run` dá a execução com o tipo de `Fronteira418.loop_run`: o
> controlador, com `n` marcas e a codificação de `s`, para com a codificação de
> `(passoParcial decideSAT)^[n + 1] s` em no máximo `Fronteira418.loopClock M n s` passos.

```lean
noncomputable def laco_run_no_decisor_completo (M : Fronteira418.DecisorCompleto)
    [Fintype (M.tm.Γ M.tm.k₁)] (n : ℕ) (s : Fronteira418.EstadoParcial) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun
        (Fronteira418.readOutM M)).step
      (Fronteira418.entryLoop M.tm (Fronteira418.canonicalFuel M n)
        (List.map M.inputAlphabet.invFun (codificaEntrada s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun (Fronteira418.readOutM M))
        (List.map M.outputAlphabet.invFun
          (codificaEntrada ((Fronteira418.passoParcial decideSAT)^[n + 1] s)))))
      (Fronteira418.loopClock M n s) := by
  have h := laco_run M Simbolo.sep n s
  rw [relogio_eq_loopClock] at h
  exact h
```

**def** `TGLExt.ARealimentacaoDaRodada.celulas`

> As duas células de um símbolo: a marca de combustível `none` e o dado `some (Sum.inl x)`.

```lean
def celulas (M : MaquinaDaRodada codigo passo) (x : Γ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  [none, some (Sum.inl x)]
```

**def** `TGLExt.ARealimentacaoDaRodada.pacote`

> O pacote de `s`: as células de cada símbolo de `codigo s`; tem `|codigo s|` marcas.

```lean
def pacote (M : MaquinaDaRodada codigo passo) (s : σ) :
    List (Option (Sum Γ (M.tm.Γ M.tm.k₁))) :=
  (codigo s).flatMap (celulas M)
```

**def** `TGLExt.ARealimentacaoDaRodada.corpoDoPacote`

> O corpo local do empacotador: duas células por símbolo.

```lean
def corpoDoPacote (M : MaquinaDaRodada codigo passo) :
    LoopBody Γ (Option (Sum Γ (M.tm.Γ M.tm.k₁))) where
  emit := celulas M
  cost _ := 2
  emit_length_le_cost := by
    intro x
    simp [celulas]
```

**def** `TGLExt.ARealimentacaoDaRodada.empacotador`

> TM2 de tempo polinomial que leva `codigo s` a `pacote M s`.

```lean
noncomputable def empacotador [Fintype Γ] (M : MaquinaDaRodada codigo passo) :
    Turing.TM2ComputableInPolyTime codigo (pacote M) id :=
  let B := boundedLoop_computableInPolyTime (corpoDoPacote M)
  { tm := B.tm
    inputAlphabet := B.inputAlphabet
    outputAlphabet := B.outputAlphabet
    time := B.time
    outputsFun := fun s => B.outputsFun (codigo s) }
```

**theorem** `TGLExt.ARealimentacaoDaRodada.ticks_celulas` (proof elided · prova elidida)

> Uma marca por símbolo.

```lean
theorem ticks_celulas [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (l : List Γ) :
    Fronteira418.ticks M.tm (l.flatMap (celulas M)) = l.length := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.dados_celulas` (proof elided · prova elidida)

> Os dados das células, lidos pelo controlador, são a entrada da primeira iteração.

```lean
theorem dados_celulas [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (l : List Γ) :
    ((l.flatMap (celulas M)).filterMap id).map
        (Fronteira418.readSymbol M.tm M.inputAlphabet.invFun (releitura M)) =
      l.map M.inputAlphabet.invFun := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.celulas_length` (proof elided · prova elidida)

> Duas células por símbolo.

```lean
theorem celulas_length (M : MaquinaDaRodada codigo passo) (l : List Γ) :
    (l.flatMap (celulas M)).length = 2 * l.length := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.ticks_do_pacote` (proof elided · prova elidida)

> O pacote de `s` tem `|codigo s|` marcas.

```lean
theorem ticks_do_pacote [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (s : σ) :
    Fronteira418.ticks M.tm (pacote M s) = (codigo s).length := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.dados_do_pacote` (proof elided · prova elidida)

> Os dados do pacote de `s` são `codigo s` no alfabeto de entrada de `M`.

```lean
theorem dados_do_pacote [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (s : σ) :
    ((pacote M s).filterMap id).map
        (Fronteira418.readSymbol M.tm M.inputAlphabet.invFun (releitura M)) =
      (codigo s).map M.inputAlphabet.invFun := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.pacote_length` (proof elided · prova elidida)

> `|pacote M s| = 2 · |codigo s|`.

```lean
theorem pacote_length (M : MaquinaDaRodada codigo passo) (s : σ) :
    (pacote M s).length = 2 * (codigo s).length := …
```

**def** `TGLExt.ARealimentacaoDaRodada.tempoInteiro`

> Polinômio do laço inteiro em `|pacote M s|`: a carga, `2X + 2`, e `(limite M)((c + 1) · X)`.

```lean
noncomputable def tempoInteiro (M : MaquinaDaRodada codigo passo) (c : ℕ) : Polynomial ℕ :=
  Polynomial.X + Polynomial.X + 1 + 1 +
    (limite M).comp (Polynomial.C (c + 1) * Polynomial.X)
```

**def** `TGLExt.ARealimentacaoDaRodada.laco_inteiro_run`

> Da configuração inicial com `pacote M s`, o controlador para com `codigo (passo^[|codigo s| + 1] s)`
> na saída em no máximo `(tempoInteiro M c)(|pacote M s|)` passos, quando a codificação cresce no máximo
> `c` por iteração.

```lean
noncomputable def laco_inteiro_run [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) (s : σ) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).step
      (Turing.initList (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (pacote M s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun (codigo (passo^[(codigo s).length + 1] s)))))
      ((tempoInteiro M c).eval (pacote M s).length) := …
```

**theorem** `TGLExt.ARealimentacaoDaRodada.pacote_map_refl` (proof elided · prova elidida)

> O alfabeto de entrada do controlador é o do pacote.

```lean
theorem pacote_map_refl [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ)
    (l : List (Option (Sum Γ (M.tm.Γ M.tm.k₁)))) :
    List.map (Equiv.refl
      ((Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).Γ
        (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).k₀)).invFun l = l := …
```

**def** `TGLExt.ARealimentacaoDaRodada.laco_computaEmTempoPolinomial`

> O laço inteiro é TM2 de tempo polinomial: `pacote M s ↦ codigo (passo^[|codigo s| + 1] s)`.

```lean
noncomputable def laco_computaEmTempoPolinomial [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    [Fintype (M.tm.Γ M.tm.k₁)] (sep : Γ) (c : ℕ)
    (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    Turing.TM2ComputableInPolyTime (pacote M) codigo
      (fun s => passo^[(codigo s).length + 1] s) where
  tm := Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)
  inputAlphabet := Equiv.refl
    ((Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).Γ
      (Fronteira418.machine M.tm sep M.inputAlphabet.invFun (releitura M)).k₀)
  outputAlphabet := M.outputAlphabet
  time := tempoInteiro M c
  outputsFun s := by
    erw [pacote_map_refl M sep (pacote M s)]
    exact laco_inteiro_run M sep c hc s
```

**theorem** `TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial` (proof elided · prova elidida)

> Dada a máquina da iteração, com a codificação crescendo no máximo `c` por iteração,
> `s ↦ passo^[|codigo s| + 1] s` é TM2 de tempo polinomial com `codigo` na entrada e na saída.

```lean
theorem iterado_computaEmTempoPolinomial [Fintype Γ] (M : MaquinaDaRodada codigo passo)
    (sep : Γ) (c : ℕ) (hc : ∀ s, (codigo (passo s)).length ≤ (codigo s).length + c) :
    Nonempty (Turing.TM2ComputableInPolyTime codigo codigo
      (fun s => passo^[(codigo s).length + 1] s)) := …
```

