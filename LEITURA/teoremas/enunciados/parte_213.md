<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 213 of 224 · parte 213 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_212.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_214.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OGrupoModularPeloResolvente` · v421 · 52 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGrupoModularPeloResolvente.lean)

> # O grupo modular `Δ_ψ^{it}` de TODO estado fiel, construído PELO DOMÍNIO (o resolvente)
>
> Sobre `AFronteiraEODominio`. As potências imaginárias `Δ_ψ^{it}` do operador modular, em geral
> não limitado, entram no cociclo de Connes `(Dψ : Dω)_t = Δ_{ψ,ω}^{it} Δ_ω^{−it}`.
>
> Aqui `Δ_ψ^{it}` é construído SEM teorema espectral ilimitado, só pelo resolvente limitado
> `R = (1 + Δ_ψ)⁻¹` e pelo cálculo funcional contínuo (limitado) da Mathlib:
>
> * `Δ = R⁻¹ − 1`, logo `Δ^{it} = f_t(R)` com `f_t(r) = ((1 − r)/r)^{it}`. A função `f_t` não é
>   contínua nas pontas `0` e `1` do espectro de `R` (lá moram `Δ = ∞` e `Δ = 0`), por isso
>   `f_t(R)` não existe direto;
> * a JANELA `g(r) = r(1 − r)` mata as duas pontas: `h_t = f_t · g` é contínua em `σ(R)`, e
>   `h_t(R)` existe;
> * `|f_t| = 1` dá `‖h_t(R) η‖ = ‖g(R) η‖`: a aplicação `g(R)η ↦ h_t(R)η` é uma isometria na
>   imagem de `g(R)`, que é DENSA (`g(R) = R(1 − R)` é injetivo e auto-adjunto: `R` e `1 − R` não
>   têm núcleo, `AFronteiraEODominio`); ela se estende a todo o espaço: é `U_t = Δ_ψ^{it}`.
>
> ## O que se prova (para toda álgebra de von Neumann e todo `ξ` cíclico e separador)
>
> 1. ★★★★ `o_grupo_na_janela`: `U_t (g(R) η) = h_t(R) η` (a definição pelo domínio).
> 2. ★★★★ `o_grupo_no_zero` (`U_0 = 1`) e `a_lei_do_grupo` (`U_{s+t} = U_s U_t`).
> 3. ★★★★ `o_grupo_e_unitario`: `U_t* U_t = 1 = U_t U_t*`, e `U_t* = U_{−t}`.
> 4. ★★★★ `continuidade_forte`: `t ↦ U_t v` é contínua (`‖h_t(R) − h_s(R)‖ ≤ 6|t − s|`, a janela
>    segura o logaritmo: `cota_do_log`). É um grupo unitário fortemente contínuo a um parâmetro.
> 5. ★★★ `o_grupo_comuta_com_o_resolvente`: `U_t R = R U_t`.
>
> [OPEN] neste módulo: a invariância `U_t A U_t* = A` (teorema de Tomita–Takesaki) e o cociclo de
> Connes `(Dψ : Dω)_t ∈ A`; nenhum dos dois é provado aqui (ver `ACotaDoCocicloNoResolvente`).

**def** `TGLExt.OGrupoModularPeloResolvente.logRazao`

> `log Δ` lido no resolvente: `log((1 − r)/r) = log|1 − r| − log|r|`.

```lean
noncomputable def logRazao (x : ℝ) : ℝ := Real.log |1 - x| - Real.log |x|
```

**def** `TGLExt.OGrupoModularPeloResolvente.fase`

> A FASE `f_t(r) = ((1 − r)/r)^{it} = exp(i t log((1 − r)/r))`.

```lean
noncomputable def fase (t : ℝ) (z : ℂ) : ℂ := Complex.exp (((t * logRazao z.re : ℝ) : ℂ) * Complex.I)
```

**def** `TGLExt.OGrupoModularPeloResolvente.janela`

> A JANELA `g(r) = r(1 − r)`: mata as duas pontas do espectro do resolvente.

```lean
def janela (z : ℂ) : ℂ := z * (1 - z)
```

**def** `TGLExt.OGrupoModularPeloResolvente.faseNaJanela`

> A fase na janela: `h_t = f_t · g`.

```lean
noncomputable def faseNaJanela (t : ℝ) (z : ℂ) : ℂ := fase t z * janela z
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.norma_da_fase` (proof elided · prova elidida)

```lean
theorem norma_da_fase (t : ℝ) (z : ℂ) : ‖fase t z‖ = 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.fase_zero` (proof elided · prova elidida)

```lean
theorem fase_zero (z : ℂ) : fase 0 z = 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.fase_add` (proof elided · prova elidida)

```lean
theorem fase_add (s t : ℝ) (z : ℂ) : fase (s + t) z = fase s z * fase t z := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.estrela_da_fase` (proof elided · prova elidida)

```lean
theorem estrela_da_fase (t : ℝ) (z : ℂ) : star (fase t z) = fase (-t) z := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.fase_vezes_estrela` (proof elided · prova elidida)

```lean
theorem fase_vezes_estrela (t : ℝ) (z : ℂ) : star (fase t z) * fase t z = 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.norma_na_janela` (proof elided · prova elidida)

```lean
theorem norma_na_janela (t : ℝ) (z : ℂ) : ‖faseNaJanela t z‖ = ‖janela z‖ := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.janela_no_zero` (proof elided · prova elidida)

```lean
theorem janela_no_zero : faseNaJanela 0 = janela := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.janela_produto` (proof elided · prova elidida)

```lean
theorem janela_produto (s t : ℝ) (z : ℂ) :
    faseNaJanela s z * faseNaJanela t z = faseNaJanela (s + t) z * janela z := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.janela_estrela` (proof elided · prova elidida)

```lean
theorem janela_estrela (t : ℝ) (z : ℂ) :
    star (faseNaJanela t z) * faseNaJanela t z = star (janela z) * janela z := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.continuous_janela` (proof elided · prova elidida)

```lean
theorem continuous_janela : Continuous janela := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.continua_no_real` (proof elided · prova elidida)

> ★★★ A fase na janela é contínua em todo ponto real (as pontas `0` e `1` são mortas pela
>     janela; fora delas o logaritmo é contínuo).

```lean
theorem continua_no_real (t : ℝ) {z : ℂ} (hz : z = (z.re : ℂ)) :
    ContinuousAt (faseNaJanela t) z := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.cota_ylogy` (proof elided · prova elidida)

> `|y log y| ≤ 2` para `0 ≤ y ≤ 2`.

```lean
theorem cota_ylogy {y : ℝ} (hy0 : 0 ≤ y) (hy : y ≤ 2) : |y * Real.log y| ≤ 2 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.cota_do_log` (proof elided · prova elidida)

> ★★★ A janela segura o logaritmo: `|r(1 − r) log((1 − r)/r)| ≤ 6` para `|r| ≤ 1`.

```lean
theorem cota_do_log {x : ℝ} (hx : |x| ≤ 1) : |x * (1 - x) * logRazao x| ≤ 6 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.cota_da_diferenca` (proof elided · prova elidida)

> ★★★ A fase na janela é lipschitziana em `t`, uniformemente em `|r| ≤ 1`.

```lean
theorem cota_da_diferenca (s t : ℝ) {x : ℝ} (hx : |x| ≤ 1) :
    ‖faseNaJanela t (x : ℂ) - faseNaJanela s (x : ℂ)‖ ≤ 6 * |t - s| := …
```

**instance** `TGLExt.OGrupoModularPeloResolvente.normal_do_resolvente`

```lean
instance normal_do_resolvente : IsStarNormal (resolvente A ξ) :=
  (o_resolvente_e_autoadjunto A ξ).isStarNormal
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.espectro_real` (proof elided · prova elidida)

```lean
theorem espectro_real {z : ℂ} (hz : z ∈ spectrum ℂ (resolvente A ξ)) : z = (z.re : ℂ) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.continua_no_espectro` (proof elided · prova elidida)

```lean
theorem continua_no_espectro (t : ℝ) :
    ContinuousOn (faseNaJanela t) (spectrum ℂ (resolvente A ξ)) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.janela_continua_no_espectro` (proof elided · prova elidida)

```lean
theorem janela_continua_no_espectro :
    ContinuousOn janela (spectrum ℂ (resolvente A ξ)) := …
```

**def** `TGLExt.OGrupoModularPeloResolvente.opJanela`

> O operador da janela `g(R)`.

```lean
noncomputable def opJanela : E →L[ℂ] E := cfc janela (resolvente A ξ)
```

**def** `TGLExt.OGrupoModularPeloResolvente.opFase`

> O operador da fase na janela `h_t(R)`.

```lean
noncomputable def opFase (t : ℝ) : E →L[ℂ] E := cfc (faseNaJanela t) (resolvente A ξ)
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.opJanela_eq` (proof elided · prova elidida)

> `g(R) = R (1 − R)`.

```lean
theorem opJanela_eq : opJanela A ξ = resolvente A ξ * (1 - resolvente A ξ) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.opJanela_zero` (proof elided · prova elidida)

```lean
theorem opJanela_zero (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (h : opJanela A ξ v = 0) : v = 0 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.opJanela_injetivo` (proof elided · prova elidida)

```lean
theorem opJanela_injetivo (hc : Ciclico A ξ) (hs : Separador A ξ) :
    Function.Injective (opJanela A ξ) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.opJanela_autoadjunto` (proof elided · prova elidida)

```lean
theorem opJanela_autoadjunto : IsSelfAdjoint (opJanela A ξ) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.imagem_densa` (proof elided · prova elidida)

> ★★★ Um operador auto-adjunto sem núcleo tem imagem densa.

```lean
theorem imagem_densa {T : E →L[ℂ] E} (hT : IsSelfAdjoint T) (hinj : ∀ v, T v = 0 → v = 0) :
    DenseRange T := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.igual_no_denso` (proof elided · prova elidida)

> Dois operadores contínuos que coincidem numa imagem densa são iguais.

```lean
theorem igual_no_denso {X Y T : E →L[ℂ] E} (hT : DenseRange T) (h : ∀ η, X (T η) = Y (T η)) :
    X = Y := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.norma_da_fase_na_janela` (proof elided · prova elidida)

> ★★★ A FASE NA JANELA PRESERVA A NORMA DA JANELA: `‖h_t(R) η‖ = ‖g(R) η‖` (porque
>     `|f_t| = 1`).

```lean
theorem norma_da_fase_na_janela (t : ℝ) (η : E) :
    ‖opFase A ξ t η‖ = ‖opJanela A ξ η‖ := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.norma_no_espectro` (proof elided · prova elidida)

> O espectro do resolvente está no disco unitário.

```lean
theorem norma_no_espectro {z : ℂ} (hz : z ∈ spectrum ℂ (resolvente A ξ)) : ‖z‖ ≤ 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.cota_do_operador` (proof elided · prova elidida)

> ★★★ `‖h_t(R) − h_s(R)‖ ≤ 6|t − s|`.

```lean
theorem cota_do_operador (s t : ℝ) : ‖opFase A ξ t - opFase A ξ s‖ ≤ 6 * |t - s| := …
```

**abbrev** `TGLExt.OGrupoModularPeloResolvente.imagemJanela`

> A imagem da janela `g(R)`; é densa quando `ξ` é cíclico e separador (`densa`).

```lean
noncomputable abbrev imagemJanela : Submodule ℂ E :=
  LinearMap.range (opJanela A ξ : E →ₗ[ℂ] E)
```

**def** `TGLExt.OGrupoModularPeloResolvente.copia`

> A imagem da janela como cópia de `E` (a janela é injetiva).

```lean
noncomputable def copia : E ≃ₗ[ℂ] imagemJanela A ξ :=
  LinearEquiv.ofInjective (opJanela A ξ : E →ₗ[ℂ] E) (opJanela_injetivo A ξ hc hs)
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.copia_coe` (proof elided · prova elidida)

```lean
theorem copia_coe (η : E) : ((copia hc hs η : imagemJanela A ξ) : E) = opJanela A ξ η := …
```

**def** `TGLExt.OGrupoModularPeloResolvente.naJanela`

> A fase na janela lida na imagem da janela: `g(R)η ↦ h_t(R)η`, isometria.

```lean
noncomputable def naJanela (t : ℝ) : imagemJanela A ξ →L[ℂ] E :=
  LinearMap.mkContinuous ((opFase A ξ t : E →ₗ[ℂ] E) ∘ₗ (copia hc hs).symm.toLinearMap) 1
    (fun w => by
      rw [one_mul]
      apply le_of_eq
      have e : (w : E) = opJanela A ξ ((copia hc hs).symm w) := by
        rw [← copia_coe hc hs, LinearEquiv.apply_symm_apply]
      show ‖opFase A ξ t ((copia hc hs).symm w)‖ = ‖(w : E)‖
      rw [e, norma_da_fase_na_janela])
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.densa` (proof elided · prova elidida)

```lean
theorem densa : DenseRange (imagemJanela A ξ).subtypeL := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.uniforme` (proof elided · prova elidida)

```lean
theorem uniforme : IsUniformInducing (imagemJanela A ξ).subtypeL := …
```

**def** `TGLExt.OGrupoModularPeloResolvente.grupoModular`

> ★★★★ O GRUPO MODULAR `U_t = Δ_ψ^{it}`, construído pelo domínio: a extensão da isometria
>     `g(R)η ↦ h_t(R)η` da imagem (densa) da janela a todo o espaço.

```lean
noncomputable def grupoModular (t : ℝ) : E →L[ℂ] E :=
  (naJanela hc hs t).extend (imagemJanela A ξ).subtypeL
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.o_grupo_na_janela` (proof elided · prova elidida)

> ★★★★ A DEFINIÇÃO PELO DOMÍNIO: `U_t (g(R) η) = h_t(R) η`.

```lean
theorem o_grupo_na_janela (t : ℝ) (η : E) :
    grupoModular hc hs t (opJanela A ξ η) = opFase A ξ t η := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.comuta_fase` (proof elided · prova elidida)

> A janela comuta com a fase na janela e com o resolvente.

```lean
theorem comuta_fase (t : ℝ) (η : E) :
    opFase A ξ t (opJanela A ξ η) = opJanela A ξ (opFase A ξ t η) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.comuta_resolvente_fase` (proof elided · prova elidida)

```lean
theorem comuta_resolvente_fase (t : ℝ) (η : E) :
    resolvente A ξ (opFase A ξ t η) = opFase A ξ t (resolvente A ξ η) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.comuta_resolvente_janela` (proof elided · prova elidida)

```lean
theorem comuta_resolvente_janela (η : E) :
    resolvente A ξ (opJanela A ξ η) = opJanela A ξ (resolvente A ξ η) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.densa_quadrado` (proof elided · prova elidida)

> A janela ao quadrado também tem imagem densa.

```lean
theorem densa_quadrado : DenseRange (opJanela A ξ * opJanela A ξ) := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.o_grupo_no_zero` (proof elided · prova elidida)

> ★★★★ `U_0 = 1`.

```lean
theorem o_grupo_no_zero : grupoModular hc hs 0 = 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.a_lei_do_grupo` (proof elided · prova elidida)

> ★★★★ A LEI DO GRUPO: `U_{s+t} = U_s U_t`.

```lean
theorem a_lei_do_grupo (s t : ℝ) :
    grupoModular hc hs (s + t) = grupoModular hc hs s * grupoModular hc hs t := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.isometria` (proof elided · prova elidida)

> ★★★ `U_t` é uma isometria.

```lean
theorem isometria (t : ℝ) (v : E) : ‖grupoModular hc hs t v‖ = ‖v‖ := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.o_grupo_e_unitario` (proof elided · prova elidida)

> ★★★★ O GRUPO MODULAR É UNITÁRIO: `U_t* U_t = 1`, `U_t* = U_{−t}`, `U_t U_t* = 1`.

```lean
theorem o_grupo_e_unitario (t : ℝ) :
    star (grupoModular hc hs t) * grupoModular hc hs t = 1 ∧
    star (grupoModular hc hs t) = grupoModular hc hs (-t) ∧
    grupoModular hc hs t * star (grupoModular hc hs t) = 1 := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.o_grupo_comuta_com_o_resolvente` (proof elided · prova elidida)

> ★★★ O grupo modular comuta com o resolvente: `U_t R = R U_t`.

```lean
theorem o_grupo_comuta_com_o_resolvente (t : ℝ) :
    resolvente A ξ * grupoModular hc hs t = grupoModular hc hs t * resolvente A ξ := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.continuidade_forte` (proof elided · prova elidida)

> ★★★★ CONTINUIDADE FORTE: `t ↦ U_t v` é contínua para todo `v` (o grupo é um grupo unitário
>     fortemente contínuo a um parâmetro, o objeto do teorema de Stone).

```lean
theorem continuidade_forte (v : E) : Continuous fun t : ℝ => grupoModular hc hs t v := …
```

**theorem** `TGLExt.OGrupoModularPeloResolvente.o_grupo_modular_pelo_dominio` (proof elided · prova elidida)

> ★★★★ O GRUPO MODULAR DE TODO ESTADO FIEL, PELO DOMÍNIO. Para toda álgebra de von Neumann
>     `A` e todo `ξ` cíclico e separador, há uma família `U_t` (`= Δ_ψ^{it}`) de operadores
>     limitados com `U_t (g(R)η) = h_t(R)η` na imagem da janela, `U_0 = 1`, `U_{s+t} = U_s U_t`,
>     unitária com `U_t* = U_{−t}`, fortemente contínua, que comuta com o resolvente
>     `R = (1 + Δ_ψ)⁻¹`.

```lean
theorem o_grupo_modular_pelo_dominio :
    (∀ t η, grupoModular hc hs t (opJanela A ξ η) = opFase A ξ t η) ∧
    grupoModular hc hs 0 = 1 ∧
    (∀ s t, grupoModular hc hs (s + t) = grupoModular hc hs s * grupoModular hc hs t) ∧
    (∀ t, star (grupoModular hc hs t) * grupoModular hc hs t = 1 ∧
      star (grupoModular hc hs t) = grupoModular hc hs (-t) ∧
      grupoModular hc hs t * star (grupoModular hc hs t) = 1) ∧
    (∀ v, Continuous fun t : ℝ => grupoModular hc hs t v) ∧
    (∀ t, resolvente A ξ * grupoModular hc hs t = grupoModular hc hs t * resolvente A ξ) := …
```

### `TGLExt.OH2PorTermoDaLuz` · v421 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OH2PorTermoDaLuz.lean)

> # O contrato H2 do par canônico em todo relógio, e o que o H3 pede ao certificado de Maxwell
>
> Sobre `TGLExt.OPrecoPorTermoDaLuz` e o certificado de Fock da rede física da luz,
> `F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate`. A rede da testemunha canônica
> `TGL.ModularRealization.canonicalFullTGLWitness` é `lightNet` desse certificado
> (`o_par_canonico_e_a_luz`).
>
> 1. A cunha ergódica tem habitante (`a_cunha_ergodica_tem_habitante`): `aCunhaDoFock` do certificado
>    de Fock, com álgebra não abeliana, vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor
>    fora do vácuo e sem operador próprio não escalar. [KNOWN: Connes, 1973: uma álgebra assim é um
>    fator de tipo III₁; essa identificação não é enunciada aqui.]
>
> 2. O contrato H2 (`o_H2_vale_em_todo_relogio`, `o_H2v32_vale_em_todo_relogio`,
>    `a_forma_fechada_do_H2_e_teorema`): para o par canônico (`W₀`, `R₀`) e todo relógio `N`,
>    `ContratoH2 W₀ R₀ N` e `ContratoH2v32 W₀ R₀ N` têm habitante, por `lightH2` e `lightH2v32`; logo
>    `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)`. No relógio `relogioPadrao`, o ponto (0, 1, 0, 0) da
>    cunha, a aceleração própria é κ = 1 (`o_relogio_canonico_tem_aceleracao_um`).
>
> 3. O que o H3 pede (`o_H3_por_termo_pede_so_maxwell`, `a_forma_fechada_do_H3_pede_so_maxwell`): dado
>    um habitante de `MaxwellCertificate physicalFockCertificate`, o par da luz habita, para todo
>    relógio e todo `G > 0`, `ContratoH3`, `ContratoH3v32` e `ContratoImportH3v32`. O certificado de
>    Maxwell pede um domínio com o vácuo, invariante por translações; o tensor de energia-momento do
>    campo livre; o elo da carga modular no plano nulo, k = 2π·(carga no plano nulo)
>    [KNOWN: Casini, Teste e Torroba, 2017; Wall, 2011]; e um estado regular de energia modular não
>    nula [KNOWN: Longo, 2019]. Um habitante dele segue [OPEN]; o tensor identicamente nulo não o
>    habita (`o_tensor_nulo_nao_habita_maxwell_na_luz`).
>
> Alcance: campo livre de Maxwell no espaço-tempo plano, cunha direita. O H2 vale para todo relógio
> `N`; o acoplamento β_TGL não entra nos enunciados.

**abbrev** `TGLExt.OH2PorTermoDaLuz.W₀`

> a primeira componente da testemunha canônica: a rede da luz sobre o certificado de Fock.

```lean
abbrev W₀ : TGLSpecificAQFTWitness := canonicalFullTGLWitness.1
```

**abbrev** `TGLExt.OH2PorTermoDaLuz.R₀`

> a segunda componente: a realização modular da luz.

```lean
abbrev R₀ : TGLModularRealization W₀ := canonicalFullTGLWitness.2
```

**abbrev** `TGLExt.OH2PorTermoDaLuz.N₀`

> o relógio canônico: o ponto (0, 1, 0, 0) da cunha.

```lean
abbrev N₀ : KillingNormalization := relogioPadrao
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_par_canonico_e_a_luz` (proof elided · prova elidida)

> a rede do par canônico é `lightNet physicalFockCertificate` (por definição).

```lean
theorem o_par_canonico_e_a_luz : W₀ = lightNet physicalFockCertificate := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_fock_tem_habitante` (proof elided · prova elidida)

> ★★ o certificado de Fock tem habitante: `physicalFockCertificate`, do kernel.

```lean
theorem o_fock_tem_habitante : ∃ L : LightOneParticle, Nonempty (FockCertificate L) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.a_cunha_ergodica_tem_habitante` (proof elided · prova elidida)

> ★★★★ **A CUNHA ERGÓDICA TEM HABITANTE**: `aCunhaDoFock physicalFockCertificate`.

```lean
theorem a_cunha_ergodica_tem_habitante : Nonempty CunhaErgodica := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.a_cunha_ergodica_e_a_da_luz` (proof elided · prova elidida)

> ★★★ na cunha ergódica do certificado de Fock, o vácuo é o do Fock e o grupo é o boost
>     segundo-quantizado: `V s = Γ(B0 s)`.

```lean
theorem a_cunha_ergodica_e_a_da_luz :
    (aCunhaDoFock physicalFockCertificate).Ω = physicalFockCertificate.Ω ∧
    ∀ s : ℝ, (aCunhaDoFock physicalFockCertificate).V s = physicalFockCertificate.Γ (B0 s) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_H2_vale_em_todo_relogio` (proof elided · prova elidida)

> ★★★★ **O H2 POR TERMO, EM TODO RELÓGIO**: o par canônico habita `ContratoH2` para todo N.

```lean
theorem o_H2_vale_em_todo_relogio (N : KillingNormalization) : Nonempty (ContratoH2 W₀ R₀ N) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_H2v32_vale_em_todo_relogio` (proof elided · prova elidida)

> ★★★★ o mesmo no contrato v3.2 (massa do fóton, helicidade, realização de Tomita do par).

```lean
theorem o_H2v32_vale_em_todo_relogio (N : KillingNormalization) : Nonempty (ContratoH2v32 W₀ R₀ N) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.a_forma_fechada_do_H2_e_teorema` (proof elided · prova elidida)

> ★★★★ **A FORMA FECHADA DO H2**: `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)`, sem hipótese; os
>     habitantes são os do par canônico (`W₀`, `R₀`).

```lean
theorem a_forma_fechada_do_H2_e_teorema :
    ∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W),
      Nonempty (ContratoH2v32 W R N) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.no_par_canonico_todo_operador_proprio_e_escalar` (proof elided · prova elidida)

> ★★★ no par canônico, todo operador próprio do boost na álgebra da cunha, com autovalores de
>     módulo 1, é escalar (`o_fluxo_da_cunha_nao_tem_operador_proprio`, aplicado ao H2 da luz no
>     relógio `N₀`).

```lean
theorem no_par_canonico_todo_operador_proprio_e_escalar (x : W₀.H →L[ℂ] W₀.H)
    (hx : x ∈ W₀.net TGL.SpecificAQFT.rightWedge) (χ : ℝ → ℂ) (hχ : ∀ s, ‖χ s‖ = 1)
    (hxχ : ∀ s, ((lightH2 physicalFockCertificate N₀).boost.V s).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_relogio_canonico_tem_aceleracao_um` (proof elided · prova elidida)

> ★★ o relógio canônico tem aceleração própria 1: κ = 1/√(1² − 0²) = 1.

```lean
theorem o_relogio_canonico_tem_aceleracao_um :
    (lightH2 physicalFockCertificate relogioPadrao).kappa = 1 := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_H3_por_termo_pede_so_maxwell` (proof elided · prova elidida)

> ★★★★ **O QUE O H3 PEDE**: dado um certificado de Maxwell `M` sobre `physicalFockCertificate`, o
>     par da luz habita, para todo relógio `N` e todo `G > 0`, `ContratoH3`, `ContratoH3v32` e
>     `ContratoImportH3v32` (este com o H2 da luz, `lightH2v32`, como índice).

```lean
theorem o_H3_por_termo_pede_so_maxwell (M : MaxwellCertificate physicalFockCertificate)
    (N : KillingNormalization) (G : ℝ) (hG : 0 < G) :
    Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        M.T.toStressTensorData) ∧
    Nonempty (ContratoH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T) ∧
    Nonempty (ContratoImportH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T (lightH2v32 physicalFockCertificate N)) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.a_forma_fechada_do_H3_pede_so_maxwell` (proof elided · prova elidida)

> ★★★★ **A FORMA FECHADA DO H3**: se há um certificado de Maxwell sobre `physicalFockCertificate`,
>     então, para todo relógio `N`, existem `W`, `R`, `B` e `T` com `ContratoH3v32 W R N B T`
>     habitado, e existem também, com um `h2`, com `ContratoImportH3v32 W R N B T h2` habitado.

```lean
theorem a_forma_fechada_do_H3_pede_so_maxwell
    (hM : Nonempty (MaxwellCertificate physicalFockCertificate)) :
    (∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W)
      (B : WedgeBoostRep W) (T : StressTensorDataLocalV32 W B), Nonempty (ContratoH3v32 W R N B T)) ∧
    (∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W)
      (B : WedgeBoostRep W) (T : StressTensorDataLocalV32 W B) (h2 : ContratoH2v32 W R N),
        Nonempty (ContratoImportH3v32 W R N B T h2)) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_tensor_nulo_nao_habita_maxwell_na_luz` (proof elided · prova elidida)

> ★★★ o tensor de um certificado de Maxwell sobre `physicalFockCertificate` não é identicamente
>     nulo (`o_tensor_nulo_nao_habita_maxwell`).

```lean
theorem o_tensor_nulo_nao_habita_maxwell_na_luz (M : MaxwellCertificate physicalFockCertificate) :
    ¬ (∀ (ψ : physicalFockCertificate.F) (x : Fin 4 → ℝ), M.T.T ψ x = 0) := …
```

**theorem** `TGLExt.OH2PorTermoDaLuz.o_balanco_das_tres_bandeiras` (proof elided · prova elidida)

> ★★★★ **O BALANÇO**: `ContratoH2 W₀ R₀ N₀` tem habitante; a cunha ergódica tem habitante; e, se
>     há um certificado de Maxwell sobre `physicalFockCertificate`, então para todo relógio `N` e todo
>     `G > 0` o `ContratoH3` do par da luz, com o tensor do certificado escolhido, tem habitante.

```lean
theorem o_balanco_das_tres_bandeiras :
    Nonempty (ContratoH2 W₀ R₀ N₀) ∧ Nonempty CunhaErgodica ∧
    (∀ (hM : Nonempty (MaxwellCertificate physicalFockCertificate)) (N : KillingNormalization) (G : ℝ), 0 < G →
        Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
          (Classical.choice hM).T.toStressTensorData)) := …
```

### `TGLExt.OInicioNoSeparador` · v421 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OInicioNoSeparador.lean)

> # O começo no separador: os dois casos-base do eixo referencial
>
> Leitura [ONTO]: o começo é o separador do grafo no eixo referencial
> do feixe. O PsiBit usado é o par Palavra + Verbo, não a paridade isolada.
>
> Os dois casos-base ficam explícitos: a fórmula vazia tem Palavra e não tem descida; a cláusula
> vazia não tem Palavra e tem descida positiva. Ambas têm separador vazio em todo ponto do
> percurso. Isto fixa os valores da leitura; não é uma TM2 nem uma cota polinomial.

**theorem** `TGLExt.OInicioNoSeparador.o_inicio_e_o_separador_vazio` (proof elided · prova elidida)

> Antes da primeira cláusula, o separador é vazio.

```lean
theorem o_inicio_e_o_separador_vazio (φ : CNF n) : fronteira φ 0 = ∅ := …
```

**theorem** `TGLExt.OInicioNoSeparador.a_trilha_da_formula_vazia_fica_no_separador` (proof elided · prova elidida)

> A fórmula vazia não cria fronteira em nenhum ponto.

```lean
theorem a_trilha_da_formula_vazia_fica_no_separador (j : ℕ) :
    fronteira ([] : CNF n) j = ∅ := …
```

**theorem** `TGLExt.OInicioNoSeparador.a_trilha_da_clausula_vazia_fica_no_separador` (proof elided · prova elidida)

> A cláusula vazia não cria fronteira em nenhum ponto.

```lean
theorem a_trilha_da_clausula_vazia_fica_no_separador (j : ℕ) :
    fronteira ([[]] : CNF n) j = ∅ := …
```

**theorem** `TGLExt.OInicioNoSeparador.a_formula_vazia_no_eixo` (proof elided · prova elidida)

> Execução-base satisfeita: sem separador, Palavra um e Verbo parado.

```lean
theorem a_formula_vazia_no_eixo (t : ℝ) :
    fronteira ([] : CNF 1) 0 = ∅ ∧ psibitDaFormula ([] : CNF 1) t = (true, 0) := …
```

**theorem** `TGLExt.OInicioNoSeparador.a_clausula_vazia_no_eixo` (proof elided · prova elidida)

> Execução-base contraditória: sem separador, Palavra zero e Verbo ainda lendo.

```lean
theorem a_clausula_vazia_no_eixo (t : ℝ) :
    fronteira ([[]] : CNF 1) 1 = ∅ ∧ psibitDaFormula ([[]] : CNF 1) t = (false, 1) := …
```

### `TGLExt.OInvarianteDeConnesDeCuntz` · v421 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OInvarianteDeConnesDeCuntz.lean)

> # O invariante de Connes de Cuntz, INTRÍNSECO: `S(M) = ⋂_ψ Sp(Δ_ψ)`; `0, 1 ∈ S(M)`,
> # `S(M) ⊆ {0} ∪ {2ᵏ}`, e a parede do cociclo
>
> Sobre `OCentralizadorDeCuntz` e `OTomitaDeCadaEstado`. `S(M)` é o conjunto
> `invarianteS M = ⋂ Sp(Δ_ψ)`, sobre os estados `ψ = ⟨ξ, ·ξ⟩` com `ξ` cíclico e separador, cada um
> com o seu operador modular `Δ_ψ = S_ψ* S̄_ψ`. O vácuo é cíclico e separador, logo `M` está em
> forma padrão e esses são todos os estados normais fiéis de `M` [KNOWN: Haagerup, 1975].
>
> ## O que se prova SEM CONDIÇÃO
>
> 1. ★★★★ `o_espectro_do_vacuo`: o operador modular intrínseco do vácuo tem
>    `Sp(Δ_ω) = {0} ∪ {2ᵏ}`: o resolvente `R = c·T²(c − T²)⁻¹` sai do resolvente de `T²` (o de
>    `OTomitaDeCuntz`), e os monômios `S_μS_ν*Ω` são autovetores (`autovetor_vacuo`).
> 2. ★★★★ `zero_em_todo_estado`: para TODO estado fiel `ψ`, `0 ∈ Sp(Δ_ψ)`. As isometrias de
>    Cuntz dão palavras `μ` com `‖S_μ*ξ‖² ≤ 2^{−n}‖ξ‖²` (`palavra_pequena`) e `‖S_μξ‖ = ‖ξ‖`.
>    Logo `0 ∈ S(M)`. Como `M` é fator, isso é o tipo III (não semifinito) pela
>    classificação de Connes [KNOWN: Connes, 1973]; o tipo III não é tipado no kernel [OPEN].
> 3. ★★★★ `o_invariante_de_connes_de_cuntz`: `0 ∈ S(M)`, `1 ∈ S(M)` e `S(M) ⊆ {0} ∪ {2ᵏ}`.
> 4. ★★★★ `se_e_III_lambda_entao_lambda_e_potencia_de_meio`: se `S(M) ∖ {0} = {qᵏ}` com
>    `0 < q < 1` (tipo III_q), então `q = (1/2)ⁿ` para algum `n ≥ 1`. Pelo item 3, `S(M)` não é `[0, ∞)` (não é III_1); um III_λ com
>    `λ ∈ (0, 1)` tem `λ ∈ {1/2, 1/4, 1/8, …}`; o caso III_0 não é excluído sem condição.
>
> ## A parede, em teorema
>
> `HipoteseDoCociclo`: todo estado normal fiel `ψ` tem, para cada `k`, auto-operadores aproximados
> de razão `2ᵏ` (`AutooperadorAproximado`), uma afirmação sobre `M` e `ψ`, sem operador ilimitado.
> Na literatura, `2ᵏ ∈ Sp(Δ_ψ)` para todo estado normal fiel vem do cociclo de Radon–Nikodym
> `(Dψ : Dω)_t` [KNOWN: Connes, 1973]; o cociclo pede `Δ_ψ^{it}` (teorema de Stone e cálculo
> funcional ilimitado, fora da Mathlib), e a hipótese não é demonstrada aqui [OPEN].
> * ★★★ `o_cociclo_no_vacuo`: ela VALE para `ψ = ω` (auto-operadores exatos `S_μS_ν*`).
> * ★★★★ `a_parede_fora_do_vacuo`: ela VALE também em toda a família `ψ = ω(k u* · u k)`, com
>   `k ∈ M` auto-adjunto e diagonal (`k S_{μ₀} = c S_{μ₀}`, `c ≠ 0` real), `u ∈ M` unitário, e em todo vetor
>   `w u k Ω` com `w ∈ M′` isometria: o auto-operador anda pelo estado, pela órbita unitária e
>   pelos operadores que comutam com ele (`OTomitaDeCadaEstado`, seção 7). Para os estados fiéis
>   que não se escrevem assim, a propriedade fica [OPEN].
> * ★★★★ `o_tipo_III_meio_dado_o_cociclo`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.
> * `hipotese_de_connes_do_cociclo`: ela dá `HipoteseDeConnes (S(M))` e `HipoteseDeConnesGeral (S(M))`.

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.vacuo_ne` (proof elided · prova elidida)

```lean
theorem vacuo_ne : vacuo ≠ 0 := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.separador_vacuo` (proof elided · prova elidida)

```lean
theorem separador_vacuo : Separador M vacuo := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.ciclico_vacuo` (proof elided · prova elidida)

```lean
theorem ciclico_vacuo : Ciclico M vacuo := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.grafoS_vacuo` (proof elided · prova elidida)

```lean
theorem grafoS_vacuo : grafoS M vacuo = grafoTomita (M : Set (HGNS →L[ℂ] HGNS)) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.fecho_vacuo` (proof elided · prova elidida)

> O fecho do operador de Tomita do vácuo é `J Δ^{1/2}` (de `OTomitaDeCuntz`).

```lean
theorem fecho_vacuo : closure (grafoS M vacuo) = grafoJDelta := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.inner_J_dir` (proof elided · prova elidida)

```lean
theorem inner_J_dir (a b : HGNS) : ⟪a, J b⟫_ℂ = ⟪b, J a⟫_ℂ := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.peso_troca_dR` (proof elided · prova elidida)

```lean
theorem peso_troca_dR (m : Mono) : peso (troca m) = dR (lag m) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.adjunto_vacuo` (proof elided · prova elidida)

> `(S_ν S_μ* Ω, 2^{−|μ|+|ν|} S_μ S_ν* Ω)` está no gráfico do adjunto `S*` do vácuo.

```lean
theorem adjunto_vacuo (m : Mono) :
    (vec (troca m), (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m) ∈ grafoAdj M vacuo := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.autovetor_vacuo` (proof elided · prova elidida)

> ★★★ `S_μS_ν*Ω` é autovetor do operador modular intrínseco do vácuo, com autovalor
>     `2^{−(|μ|−|ν|)}`.

```lean
theorem autovetor_vacuo (m : Mono) :
    (vec m, (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m) ∈ grafoModular M vacuo := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.adjunto_caracteriza` (proof elided · prova elidida)

> Se `(J B η₁, ζ)` está no gráfico de `S*` do vácuo, então `T ζ = B² η₁`.

```lean
theorem adjunto_caracteriza {η1 ζ : HGNS} (h : (J (B η1), ζ) ∈ grafoAdj M vacuo) :
    T ζ = B (B η1) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.resolvente_de` (proof elided · prova elidida)

> Um `G` que inverte `B² − z T²` e comuta com `T` dá o resolvente `R = T² G` de `Δ_ω`.

```lean
theorem resolvente_de {z : ℂ} (G : HGNS →L[ℂ] HGNS) (hGT : G * T = T * G)
    (hG : (B * B - z • (T * T)) * G = 1) (hG' : G * (B * B - z • (T * T)) = 1) :
    Resolvente M vacuo z := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.BB_eq` (proof elided · prova elidida)

> `B² = 1 − T²`.

```lean
theorem BB_eq : B * B = 1 - T * T := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.resolvente_vacuo` (proof elided · prova elidida)

> ★★★★ O RESOLVENTE DO VÁCUO: fora de `{0} ∪ {2ᵏ}`, `Δ_ω` tem resolvente limitado.

```lean
theorem resolvente_vacuo {z : ℂ} (hz : z ∉ ({0} ∪ Set.range potDois : Set ℂ)) :
    Resolvente M vacuo z := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.soma_das_letras` (proof elided · prova elidida)

> `‖S₀*w‖² + ‖S₁*w‖² = ‖w‖²` (a relação de Cuntz).

```lean
theorem soma_das_letras (w : HGNS) :
    ‖star (S false) w‖ ^ 2 + ‖star (S true) w‖ ^ 2 = ‖w‖ ^ 2 := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.palavra_pequena` (proof elided · prova elidida)

> ★★★ PALAVRAS PEQUENAS: para todo `ξ` e todo `n` há uma palavra `μ` com
>     `‖S_μ*ξ‖² ≤ 2^{−n}‖ξ‖²`.

```lean
theorem palavra_pequena (ξ : HGNS) (n : ℕ) :
    ∃ μ : List Bool, ‖star (Sw μ) ξ‖ ^ 2 ≤ (1 / 2 : ℝ) ^ n * ‖ξ‖ ^ 2 := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.isometria_palavra` (proof elided · prova elidida)

```lean
theorem isometria_palavra (μ : List Bool) (ξ : HGNS) : ‖Sw μ ξ‖ ^ 2 = ‖ξ‖ ^ 2 := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.zero_em_todo_estado` (proof elided · prova elidida)

> ★★★★ O ZERO EM TODO ESTADO FIEL: para todo `ξ ≠ 0`, `0 ∈ Sp(Δ_ψ)`.

```lean
theorem zero_em_todo_estado {ξ : HGNS} (hξ : ξ ≠ 0) : (0 : ℂ) ∈ espectroDe M ξ := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_espectro_do_vacuo` (proof elided · prova elidida)

> ★★★★ O ESPECTRO DO OPERADOR MODULAR INTRÍNSECO DO VÁCUO: `Sp(Δ_ω) = {0} ∪ {2ᵏ}`.

```lean
theorem o_espectro_do_vacuo : espectroDe M vacuo = {0} ∪ Set.range potDois := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_invariante_de_connes_de_cuntz` (proof elided · prova elidida)

> ★★★★ O INVARIANTE DE CONNES DE CUNTZ, SEM CONDIÇÃO: `0 ∈ S(M)`, `1 ∈ S(M)` e
>     `S(M) ⊆ {0} ∪ {2ᵏ}`.

```lean
theorem o_invariante_de_connes_de_cuntz :
    (0 : ℂ) ∈ invarianteS M ∧ (1 : ℂ) ∈ invarianteS M ∧
    invarianteS M ⊆ {0} ∪ Set.range potDois := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.se_e_III_lambda_entao_lambda_e_potencia_de_meio` (proof elided · prova elidida)

> ★★★★ SE `M` É DO TIPO III_λ, ENTÃO `λ = (1/2)ⁿ`, `n ≥ 1`: de `S(M) ∖ {0} = {qᵏ}` com
>     `0 < q < 1` sai `q = (1/2)ⁿ` (sem condição).

```lean
theorem se_e_III_lambda_entao_lambda_e_potencia_de_meio (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1)
    (h : invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ))) :
    ∃ n : ℕ, 0 < n ∧ q = (1 / 2 : ℝ) ^ n := …
```

**def** `TGLExt.OInvarianteDeConnesDeCuntz.HipoteseDoCociclo`

> PAREDE (o cociclo de Connes). Todo estado normal fiel `ψ = ⟨ξ, ·ξ⟩` de `M` tem, para cada
>     `k ∈ ℤ` e cada `ε > 0`, um auto-operador aproximado de razão `2ᵏ`. Na literatura, o cociclo de Radon–Nikodym
>     `(Dψ : Dω)_t` dá `Γ(σ^ψ) = Γ(σ^ω)`, e `Γ ⊆ log Sp(Δ_ψ)` [KNOWN: Connes, 1973, cap. 3]; o
>     cociclo pede `Δ_ψ^{it}` para `Δ_ψ` ilimitado, e aqui a propriedade é hipótese [OPEN].

```lean
def HipoteseDoCociclo : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∀ k : ℤ, ∀ ε : ℝ, 0 < ε →
    ∃ x, AutooperadorAproximado M ξ ((2 : ℝ) ^ k) ε x
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_cociclo_no_vacuo` (proof elided · prova elidida)

> ★★★ A PAREDE VALE NO VÁCUO: `S_μS_ν*/‖S_μS_ν*Ω‖` é auto-operador exato de razão `2ᵏ`,
>     `k = |ν| − |μ|`.

```lean
theorem o_cociclo_no_vacuo (k : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M vacuo ((2 : ℝ) ^ k) ε x := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.lag_prefixo` (proof elided · prova elidida)

```lean
theorem lag_prefixo (μ0 : List Bool) (m : Mono) :
    lag ((μ0 ++ m.1, μ0 ++ m.2) : Mono) = lag m := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.opM_prefixo` (proof elided · prova elidida)

```lean
theorem opM_prefixo (μ0 : List Bool) (m : Mono) :
    opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) = Sw μ0 * opM m * star (Sw μ0) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_cociclo_nos_estados_diagonais` (proof elided · prova elidida)

> ★★★★ A PAREDE VALE NOS ESTADOS DIAGONAIS: se `k ∈ M` é auto-adjunto e age como o escalar real
>     `c ≠ 0` na imagem de uma palavra `S_{μ₀}` (`k S_{μ₀} = c S_{μ₀}`; por exemplo
>     `k = Σ_{|μ|=n} c_μ S_μS_μ*` com `c_μ` reais não nulos), o estado `ψ = ⟨kΩ, · kΩ⟩ = ω(k · k)` tem,
>     para toda razão `2ʲ` e todo erro `ε > 0`, um auto-operador aproximado; a testemunha é
>     `S_{μ₀α}S_{μ₀β}*` normalizado, que comuta com `k`.

```lean
theorem o_cociclo_nos_estados_diagonais {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (j : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ j) ε x := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.a_parede_fora_do_vacuo` (proof elided · prova elidida)

> ★★★★ A PAREDE DO COCICLO FORA DO VÁCUO: para `k ∈ M` diagonal como acima, `u ∈ M` unitário e
>     `w ∈ M′` isometria, o estado de `ξ = w u k Ω`, isto é `ψ = ω(k u* · u k)`, tem, para toda razão `2ʲ` e
>     todo erro `ε > 0`, um auto-operador aproximado (o de `kΩ`, levado por `x ↦ u x u*`); logo
>     `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)` para todos esses estados.

```lean
theorem a_parede_fora_do_vacuo {k u w : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) :
    (∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x) ∧
    {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo))) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_tipo_III_meio_dado_o_cociclo` (proof elided · prova elidida)

> ★★★★ O TIPO III_½ DADO O COCICLO: com a `HipoteseDoCociclo`, o invariante INTRÍNSECO é
>     `S(M) = {0} ∪ {2ᵏ}`, e o único `λ ∈ (0, 1)` com `S(M) ∖ {0} = {λᵏ}` é `1/2`.

```lean
theorem o_tipo_III_meio_dado_o_cociclo (h : HipoteseDoCociclo) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.hipotese_de_connes_do_cociclo` (proof elided · prova elidida)

> `HipoteseDoCociclo` dá `HipoteseDeConnes` e `HipoteseDeConnesGeral` para o `S(M)` intrínseco.

```lean
theorem hipotese_de_connes_do_cociclo (h : HipoteseDoCociclo) :
    HipoteseDeConnes (invarianteS M) ∧ HipoteseDeConnesGeral (invarianteS M) := …
```

**theorem** `TGLExt.OInvarianteDeConnesDeCuntz.o_invariante_de_cuntz` (proof elided · prova elidida)

> ★★★★ O INVARIANTE DE CONNES DE CUNTZ, NO QUE FECHA E NA PAREDE:
>     (i) `Sp(Δ_ω) = {0} ∪ {2ᵏ}` para o operador modular intrínseco do vácuo;
>     (ii) `0 ∈ Sp(Δ_ξ)` para todo `ξ ≠ 0`, em particular em todo estado fiel;
>     (iii) `0, 1 ∈ S(M) ⊆ {0} ∪ {2ᵏ}`;
>     (iv) tipo III_q ⇒ `q = (1/2)ⁿ`, `n ≥ 1`;
>     (v) a parede do cociclo vale no vácuo, e com ela `S(M) = {0} ∪ {2ᵏ}`.

```lean
theorem o_invariante_de_cuntz :
    espectroDe M vacuo = {0} ∪ Set.range potDois ∧
    (∀ ξ : HGNS, ξ ≠ 0 → (0 : ℂ) ∈ espectroDe M ξ) ∧
    ((0 : ℂ) ∈ invarianteS M ∧ (1 : ℂ) ∈ invarianteS M ∧
      invarianteS M ⊆ {0} ∪ Set.range potDois) ∧
    (∀ q : ℝ, 0 < q → q < 1 →
      invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) →
      ∃ n : ℕ, 0 < n ∧ q = (1 / 2 : ℝ) ^ n) ∧
    (∀ k : ℤ, ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado M vacuo ((2 : ℝ) ^ k) ε x) ∧
    (HipoteseDoCociclo → invarianteS M = {0} ∪ Set.range potDois) := …
```

