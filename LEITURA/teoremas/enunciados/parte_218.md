<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 218 of 224 · parte 218 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_217.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_219.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OUmEOUnicoAutovetorDaLuz` · v421 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OUmEOUnicoAutovetorDaLuz.lean)

> # O Um é o único autovetor da luz no Fock, com qualquer fase
>
> `OUmInscrito` prova que o vácuo é o único vetor FIXO do boost da luz e deixa escrito, como [KNOWN/OPEN como termo], que não haja
> outro autovetor com fase. Aqui isso vira termo: se `Γ(B0 s) ψ = c(s)·ψ` para todo `s`, então `ψ` é múltiplo do vácuo. Nada se
> supõe de `c`: nem continuidade, nem módulo 1. É o espectro pontual do tempo modular do vácuo da luz: só o zero, no Um.
>
> A prova põe a fase no segundo fator do produto tensorial: `c(s)⁻¹·(u_s ⊗ v_s) = u_s ⊗ (c(s)⁻¹ v_s)`, e o teorema do kernel
> `tensor_fixed_eq_zero` aceita qualquer família no segundo fator.
>
> * ★★★ `setor_sem_autovetor`: em `n + 1` partículas não há autovetor.
> * ★★★★ `gamma_sem_autovetor`: para toda representação sem autovetor em uma partícula.
> * ★★★★★ `o_um_e_o_unico_autovetor_da_luz`.
>
> Sem sorry, sem axioma além do trio.

**def** `TGLExt.OUmEOUnicoAutovetorDaLuz.fase`

> [DEF] Uma fase como isometria.

```lean
def fase (c : ℂ) (hc : ‖c‖ = 1) : G ≃ₗᵢ[ℂ] G :=
  { LinearEquiv.smulOfNeZero ℂ G c (fun h => by rw [h, norm_zero] at hc; exact zero_ne_one hc) with
    norm_map' := fun x => by
      show ‖c • x‖ = ‖x‖
      rw [norm_smul, hc, one_mul] }
```

**theorem** `TGLExt.OUmEOUnicoAutovetorDaLuz.fase_apply` (proof elided · prova elidida)

```lean
theorem fase_apply (c : ℂ) (hc : ‖c‖ = 1) (x : G) : fase c hc x = c • x := …
```

**theorem** `TGLExt.OUmEOUnicoAutovetorDaLuz.acao_com_fase` (proof elided · prova elidida)

> A fase no segundo fator é a fase do produto.

```lean
theorem acao_com_fase (u : E ≃ₗᵢ[ℂ] E) (v : G ≃ₗᵢ[ℂ] G) (c : ℂ) (hc : ‖c‖ = 1) (z : Completion (E ⊗[ℂ] G)) :
    tensorAction u (v.trans (fase c hc)) z = c • tensorAction u v z := …
```

**theorem** `TGLExt.OUmEOUnicoAutovetorDaLuz.setor_sem_autovetor` (proof elided · prova elidida)

> ★★★ EM `n + 1` PARTÍCULAS NÃO HÁ AUTOVETOR, com fase nenhuma.

```lean
theorem setor_sem_autovetor (n : ℕ) (x : Sector (n + 1))
    (hx : ∀ l, ∃ c : ℂ, ‖c‖ = 1 ∧ gammaSector (u l) (n + 1) x = c • x) : x = 0 := …
```

**theorem** `TGLExt.OUmEOUnicoAutovetorDaLuz.gamma_sem_autovetor` (proof elided · prova elidida)

> ★★★★ SÓ O VÁCUO É AUTOVETOR da segunda quantização de um grupo sem autovetor em uma partícula.

```lean
theorem gamma_sem_autovetor (ψ : F) (hψ : ∀ l, ∃ c : ℂ, gamma (u l) ψ = c • ψ) : ∃ c : ℂ, ψ = c • vacuum := …
```

**theorem** `TGLExt.OUmEOUnicoAutovetorDaLuz.o_um_e_o_unico_autovetor_da_luz` (proof elided · prova elidida)

> ★★★★★ **O UM É O ÚNICO AUTOVETOR DA LUZ NO FOCK**, com qualquer fase: se `Γ(B0 s) ψ = c(s)·ψ` para todo `s`, então `ψ` é
> múltiplo do vácuo. O tempo modular do vácuo da luz não tem frequência própria fora do Um.

```lean
theorem o_um_e_o_unico_autovetor_da_luz (ψ : F) (hψ : ∀ s : ℝ, ∃ c : ℂ, gamma (B0 s) ψ = c • ψ) :
    ∃ c : ℂ, ψ = c • vacuum := …
```

### `TGLExt.OVacuoDaCunhaDeMaxwell` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVacuoDaCunhaDeMaxwell.lean)

> # A cunha de Maxwell do kernel escreve torção e curvatura pelo cociclo
>
> O vácuo da luz na cunha direita, `F1Fecho.PhysicalFockNet.net rightWedge`, com o vácuo de Fock, os boosts `Δ^{it}` e a
> condição KMS do kernel (`vacuum_bw_kms`), entra como `VacuoModular` e recebe tudo o que vale em qualquer tipo.
>
> * `vacuoDaCunha` (definição): cada campo é um teorema do kernel, nenhum é hipótese.
> * ★★★★★ `o_vacuo_da_luz_escreve_toda_geometria`: a álgebra é de tipo III₁ pelo critério do kernel
>   (`Vinculo.IsTypeIII1`, núcleo contínuo com centro escalar), o estado é KMS, positivo e fiel, e há pernas dele, fixas,
>   com as quais toda métrica suave sai de uma família de estados do vácuo da luz, com torção zero na 1ª ordem e a
>   curvatura de Riemann na 2ª ordem do cociclo de Connes.
> * ★★★★★ `a_torcao_e_a_curvatura_na_cunha`: para toda tétrada e toda conexão deriváveis no ponto, as duas ordens na cunha.
>
> ## Estatuto
>
> `IsTypeIII1` é o critério do núcleo; a ligação de Connes–Takesaki entre ele e a definição por `S(M)` é [KNOWN], não
> formalizada. Os relógios das pernas existem na álgebra da cunha e são escolhidos: qual família de estados a natureza usa
> (qual campo é a métrica) segue [OPEN]. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**def** `TGLExt.OVacuoDaCunhaDeMaxwell.vacuoDaCunha`

> [DEF] O VÁCUO DA CUNHA DE MAXWELL como vácuo modular: todos os campos são teoremas do kernel.

```lean
def vacuoDaCunha : VacuoModular (net rightWedge) where …
```

**theorem** `TGLExt.OVacuoDaCunhaDeMaxwell.o_vacuo_da_luz_escreve_toda_geometria` (proof elided · prova elidida)

> ★★★★★ **O VÁCUO DA LUZ ESCREVE TODA GEOMETRIA.** A álgebra da cunha direita cumpre
> `Vinculo.IsTypeIII1`; o estado do vácuo é KMS, positivo e fiel; e há pernas `L`, fixas, tais que
> para toda métrica `g` lisa, simétrica e invertível num aberto a métrica dos relógios
> `relogiosDe g` é `g`, a conexão dos estados é a de Levi-Civita, a 1ª ordem do paralelogramo é nula
> e a 2ª ordem da volta é a leitura da curvatura de Riemann de `g`. O teorema vale para toda métrica
> e não escolhe nenhuma.

```lean
theorem o_vacuo_da_luz_escreve_toda_geometria :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    KMS vacuoDaCunha.fluxo vacuoDaCunha.vac ∧ Positivo vacuoDaCunha.vac ∧ Fiel vacuoDaCunha.vac ∧
    ∃ L : Pernas vacuoDaCunha.fluxo Indice, ∀ (U : Set Coordinate4) (_ : IsOpen U) (g G : TensorField4)
      (_ : SmoothMatrixOn U g) (_ : SmoothMatrixOn U G) (_ : ∀ x ∈ U, (g x)ᵀ = g x) (_ : ∀ x ∈ U, G x * g x = 1)
      (x : Coordinate4) (_ : x ∈ U),
      metrica forma (relogiosDe g) x = g x ∧
      conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
      (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
        (𝓝[≠] 0) (𝓝 0)) ∧
      ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
          (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
          (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) := …
```

**theorem** `TGLExt.OVacuoDaCunhaDeMaxwell.a_torcao_e_a_curvatura_na_cunha` (proof elided · prova elidida)

> ★★★★★ **TORÇÃO NA 1ª ORDEM E CURVATURA NA 2ª, NA CUNHA DE MAXWELL**: há quatro pernas do vácuo da luz com as quais, para
> toda tétrada `E` e toda conexão `ω` deriváveis no ponto, o cociclo de Connes tem 1ª ordem `T(u,w)` e 2ª ordem `R(u,w)e_v`,
> em todo tempo modular.

```lean
theorem a_torcao_e_a_curvatura_na_cunha :
    ∃ L : Pernas vacuoDaCunha.fluxo (Fin 4), ∀ (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
      (_ : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (_ : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
      (u w v : Coordinate4) (t : ℝ),
      Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ (u + w)) (torcao E ω x u w) t)) ∧
      Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
      Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ v) (curvatura ω x u w *ᵥ (E x *ᵥ v)) t)) := …
```

### `TGLExt.OVacuoSeparadorDeCuntz` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVacuoSeparadorDeCuntz.lean)

> # O vácuo de Cuntz é separador para `M` e cíclico para o comutante; o calibre normaliza `M`
>
> Prova-se, sem hipótese, que o vácuo `Ω` da representação GNS do estado KMS de Cuntz (`OGNSDeCuntz`)
> é SEPARADOR para o fecho de von Neumann `M` (`OFatorDeCuntz`) [REAL]. A classificação de tipo de `M`
> não é enunciada neste módulo.
>
> ## O que se prova
>
> 1. ★★★★ O VÁCUO É SEPARADOR (`o_vacuo_e_separador`): `X ∈ M` e `XΩ = 0` implicam `X = 0`.
>    A prova usa só a relação KMS no fecho (`kms_em_M`): se `XΩ = 0`, então para todo monômio
>    `a` também `(S_a)* X` mata `Ω`, e a relação KMS dá `⟨S_aΩ, X S_yΩ⟩ = 0` para todos `a, y`.
> 2. ★★★ O ESTADO É FIEL EM `M` (`o_estado_e_fiel`): `⟨Ω, X*X Ω⟩ = 0` com `X ∈ M` dá `X = 0`.
> 3. ★★★★ O VÁCUO É CÍCLICO PARA O COMUTANTE (`o_vacuo_e_ciclico_para_o_comutante`):
>    o fecho de `M′Ω` é o espaço inteiro. A projeção sobre esse fecho comuta com `M′`, logo
>    mora em `M″ = M`; `1 − P` mata `Ω`; pelo item 1, `P = 1`.
> 4. ★★★ O CALIBRE NORMALIZA `M` (`o_calibre_preserva_M`): `U_t X U_{−t} ∈ M` para todo `X ∈ M`
>    e todo `t` [REAL]; daí `X ↦ U_{−t} X U_t` leva `M` em `M`. A ação de `U_{−t}` nos autoespaços do
>    operador modular está em `OTomitaDeCuntz`.
>
> Tudo sem `sorry` e sem axioma além do trio.

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.kms_no_nucleo` (proof elided · prova elidida)

> Se `X ∈ M` mata o vácuo, a relação KMS zera `⟨Ω, X S_yΩ⟩`.

```lean
theorem kms_no_nucleo {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (h0 : X vacuo = 0) (y : Mono) :
    ⟪vacuo, X (vec y)⟫_ℂ = 0 := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.o_vacuo_e_separador` (proof elided · prova elidida)

> ★★★★ O VÁCUO É SEPARADOR PARA `M`.

```lean
theorem o_vacuo_e_separador {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (h0 : X vacuo = 0) :
    X = 0 := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.o_estado_e_fiel` (proof elided · prova elidida)

> ★★★ O ESTADO KMS É FIEL EM `M`.

```lean
theorem o_estado_e_fiel {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M)
    (h : ⟪vacuo, (star X * X) vacuo⟫_ℂ = 0) : X = 0 := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.o_vacuo_e_ciclico_para_o_comutante` (proof elided · prova elidida)

> ★★★★ O VÁCUO É CÍCLICO PARA `M′`: o fecho de `M′Ω` é o espaço inteiro.

```lean
theorem o_vacuo_e_ciclico_para_o_comutante :
    fechoOrbita M.commutant.toStarSubalgebra vacuo = ⊤ := …
```

**abbrev** `TGLExt.OVacuoSeparadorDeCuntz.geradores`

> Os geradores.

```lean
abbrev geradores : Set (HGNS →L[ℂ] HGNS) := {S false, S true}
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.mem_M_iff` (proof elided · prova elidida)

```lean
theorem mem_M_iff {x : HGNS →L[ℂ] HGNS} :
    x ∈ M ↔ ∀ y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)), y * x = x * y := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.mem_comutante_iff` (proof elided · prova elidida)

```lean
theorem mem_comutante_iff {y : HGNS →L[ℂ] HGNS} :
    y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) ↔
      ∀ b : Bool, S b * y = y * S b ∧ star (S b) * y = y * star (S b) := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.comuta_conjugado` (proof elided · prova elidida)

> Conjugar por um par inverso `V, W` que leva `g` num múltiplo de `g` preserva a comutação
>     com `g`.

```lean
theorem comuta_conjugado {V W g z : HGNS →L[ℂ] HGNS} {c : ℂ} (hVW : V * W = 1)
    (hWV : W * V = 1) (hg : V * g * W = c • g) (hz : g * z = z * g) :
    g * (W * z * V) = (W * z * V) * g := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.U_inv` (proof elided · prova elidida)

```lean
theorem U_inv (t : ℝ) : U t * U (-t) = 1 := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.U_inv'` (proof elided · prova elidida)

```lean
theorem U_inv' (t : ℝ) : U (-t) * U t = 1 := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.U_S_U` (proof elided · prova elidida)

> `U_t S_b U_{−t} = 2^{it} S_b`.

```lean
theorem U_S_U (t : ℝ) (b : Bool) : U t * S b * U (-t) = cal t • S b := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.U_Sstar_U` (proof elided · prova elidida)

> `U_t S_b* U_{−t} = conj(2^{it}) S_b*`.

```lean
theorem U_Sstar_U (t : ℝ) (b : Bool) :
    U t * star (S b) * U (-t) = starRingEnd ℂ (cal t) • star (S b) := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.conj_comutante` (proof elided · prova elidida)

> O conjugado de um elemento do comutante dos geradores ainda está nele.

```lean
theorem conj_comutante (t : ℝ) {y : HGNS →L[ℂ] HGNS}
    (hy : y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS))) :
    U (-t) * y * U t ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.o_calibre_preserva_M` (proof elided · prova elidida)

> ★★★ O CALIBRE NORMALIZA `M`: `U_t X U_{−t} ∈ M`.

```lean
theorem o_calibre_preserva_M (t : ℝ) {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) :
    U t * X * U (-t) ∈ M := …
```

**theorem** `TGLExt.OVacuoSeparadorDeCuntz.o_vacuo_de_cuntz` (proof elided · prova elidida)

> ★★★★ O VÁCUO DE CUNTZ: separador para `M`, com estado vetorial fiel em `M`, cíclico para `M′`; e o calibre
>     normaliza `M`.

```lean
theorem o_vacuo_de_cuntz :
    (∀ X ∈ M, X vacuo = 0 → X = 0) ∧
    (∀ X ∈ M, ⟪vacuo, (star X * X) vacuo⟫_ℂ = 0 → X = 0) ∧
    fechoOrbita M.commutant.toStarSubalgebra vacuo = ⊤ ∧
    (∀ (t : ℝ), ∀ X ∈ M, U t * X * U (-t) ∈ M) := …
```

### `TGLExt.OVinculoDaFronteira` · v421 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVinculoDaFronteira.lean)

> ## 1. O princípio na esfera

**def** `TGLExt.OVinculoDaFronteira.EstacionarioNaEsfera`

> `Ψ` é estacionário na esfera: a variação se anula nas direções tangentes, `⟨Ψ, η⟩ = 0`.

```lean
def EstacionarioNaEsfera (L : (Coordinate4 → H4 → ℂ) → Coordinate4 → ℝ)
    (Psi : Coordinate4 → H4 → ℂ) : Prop :=
  ∀ eta : Coordinate4 → H4 → ℂ, ContDiff ℝ ∞ eta → HasCompactSupport eta →
    (∀ x, prod (Psi x) (eta x) = 0) → HasDerivAt (variacao volume L Psi eta) 0 0
```

**theorem** `TGLExt.OVinculoDaFronteira.o_principio_na_esfera` (proof elided · prova elidida)

> ★★★ O PRINCÍPIO NA ESFERA: com `|Ψ| = 1`, estacionário nas direções tangentes ⇔ o lado de
>     Euler–Lagrange é um múltiplo de `Ψ` em todo ponto.

```lean
theorem o_principio_na_esfera (s : ℝ) (a : Fin 4 → Fin 4 → Coordinate4 → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (P : Coordinate4 → (H4 → ℂ) →L[ℝ] (H4 → ℂ)) (hPc : Continuous P)
    (hP : ∀ x u w, forma u (P x w) = forma w (P x u)) {Psi : Coordinate4 → H4 → ℂ}
    (h1 : ContDiff ℝ ∞ Psi) (hn : ∀ x, prod (Psi x) (Psi x) = 1) :
    EstacionarioNaEsfera (ell base s a forma P) Psi ↔
      ∀ x, s • AEquacaoDoCampoDaFronteira.caixa base a Psi x + P x (Psi x)
        = (forma (Psi x) (s • AEquacaoDoCampoDaFronteira.caixa base a Psi x + P x (Psi x))) • Psi x := …
```

**theorem** `TGLExt.OVinculoDaFronteira.o_multiplicador` (proof elided · prova elidida)

> ★★★★ O MULTIPLICADOR SAI DO PRINCÍPIO: com `|Ψ| = 1`, `Ψ` torna estacionária na esfera a ação da
>     Lagrangiana lisa completa ⇔ `(□ − m² − (R/6)·O)Ψ − betatgl·KΨ` é múltiplo de `Ψ` em todo ponto.

```lean
theorem o_multiplicador (a : Acao m) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    {q : Coordinate4 → Campos N m} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0) {Psi : Coordinate4 → H4 → ℂ}
    (hP : ContDiff ℝ ∞ Psi) (hn : ∀ x, prod (Psi x) (Psi x) = 1) :
    EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base q Phi' x)) Psi ↔
      ∃ lam : Coordinate4 → ℝ, ∀ x, AEquacaoDoCampoDaFronteira.onda base q Psi x
          + operadorDoCampo a (q x) *ᵥ Psi x = lam x • Psi x := …
```

**theorem** `TGLExt.OVinculoDaFronteira.o_vacuo_com_vinculo` (proof elided · prova elidida)

> ★★★★ O VÁCUO DA FRONTEIRA COM O VÍNCULO: com `O = 1`, `K` hermitiana, `κ² ≠ 3`, `A = 0`, `Ψ = u`
>     constante de norma um, os outros setores parados e `w = −1`, `Ψ` é estacionário na esfera e a
>     métrica é estacionária ⇔ `u` é autovetor de `K` e `G_{ij} = −Λ·g_{ij}` com
>     `Λ = κ²/(1 − κ²/3)·(m² + betatgl·⟨u, Ku⟩)`.

```lean
theorem o_vacuo_com_vinculo {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian)
    {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) {g : TensorField4} (hge : g = metricaDe fun y => (q y).e)
    {u : H4 → ℂ} (hu : prod u u = 1) (hPsi : ∀ x, (q x).Psi = u) (hdP : ∀ x, (q x).dPsi = 0)
    (hF : ∀ x c, (q x).F c = 0) (hA : ∀ x, Phi (q x) = 0) (hh : ∀ x, (q x).dh = 0)
    (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1) :
    (EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base q Phi' x)) (fun _ => u) ∧
        Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g) ↔
      a.K *ᵥ u = media a.K u • u ∧
        ∀ x, einstein g x = -(a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3)
          * (a.mPsi ^ 2 + a.betatgl * media a.K u)) • g x := …
```

**theorem** `TGLExt.OVinculoDaFronteira.sem_massa_a_constante_e_betatgl_vezes_o_autovalor` (proof elided · prova elidida)

> ★★★ A ARITMÉTICA DO CASO SEM MASSA: com `κ > 0`, `κ² ≠ 3` e `betatgl > 0`,
>     `κ²/(1 − κ²/3)·(0² + betatgl·k) = κ²·betatgl·k/(1 − κ²/3)`, e esse número é zero ⇔ `k = 0`.
>     É a constante `Λ` de `o_vacuo_com_vinculo` com `m = 0` e `⟨u, Ku⟩ = k`.

```lean
theorem sem_massa_a_constante_e_betatgl_vezes_o_autovalor {κ betatgl k : ℝ} (hκ : 0 < κ)
    (hκ3 : κ ^ 2 ≠ 3) (hb : 0 < betatgl) :
    κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k)
        = κ ^ 2 * betatgl * k / (1 - κ ^ 2 / 3) ∧
      (κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) = 0 ↔ k = 0) := …
```

**theorem** `TGLExt.OVinculoDaFronteira.o_espelho_inverte_o_autovalor` (proof elided · prova elidida)

> ★★★ O ESPELHO TROCA O SINAL DA CONSTANTE: se `J u = U·ū` inverte `K`
>     (`KU = −U·K̄`, isto é, `JKJ = −K`), então `J` leva um autovetor de autovalor real `k` a um de
>     autovalor `−k`.

```lean
theorem o_espelho_inverte_o_autovalor {K U : Matrix H4 H4 ℂ} (h : K * U = -(U * K.map star))
    {u : H4 → ℂ} {k : ℝ} (hu : K *ᵥ u = k • u) :
    K *ᵥ (U *ᵥ star u) = (-k) • (U *ᵥ star u) := …
```

**theorem** `TGLExt.OVinculoDaFronteira.o_par_de_sinais_opostos` (proof elided · prova elidida)

> ★★ O par `k`, `−k` tem constantes que somam só o termo de massa; sem massa elas se cancelam.

```lean
theorem o_par_de_sinais_opostos (κ betatgl M k : ℝ) :
    κ ^ 2 / (1 - κ ^ 2 / 3) * (M ^ 2 + betatgl * k)
        + κ ^ 2 / (1 - κ ^ 2 / 3) * (M ^ 2 + betatgl * -k)
      = 2 * (κ ^ 2 / (1 - κ ^ 2 / 3) * M ^ 2) := …
```

**theorem** `TGLExt.OVinculoDaFronteira.o_traco_de_einstein` (proof elided · prova elidida)

```lean
theorem o_traco_de_einstein {g : TensorField4} (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x) (einstein g x) = -escalar g x := …
```

**theorem** `TGLExt.OVinculoDaFronteira.a_curvatura_com_vinculo` (proof elided · prova elidida)

> ★★★ A CURVATURA COM O VÍNCULO: com `O = 1`, `|Ψ| = 1`, sem Higgs e em `w = −1`, sobre as soluções da
>     equação da métrica `R = 2κ²/(1 − κ²/3)·(|∇Ψ|² + 2m² + 2betatgl·⟨Ψ, KΨ⟩)`.

```lean
theorem a_curvatura_com_vinculo {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q) {g : TensorField4}
    (hg : Metrica g) (hn : ∀ x, prod (q x).Psi (q x).Psi = 1) (hh : ∀ x, (q x).dh = 0)
    (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    (hs : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3)
      * (contr (inversa g x) (onda (q x)) + 2 * a.mPsi ^ 2
        + 2 * (a.betatgl * media a.K (q x).Psi)) := …
```

### `TGLExt.OrcamentoDescontado` · v421 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OrcamentoDescontado.lean)

> # O orçamento descontado na fita
>
> A subtração comum recebe `1 + 2k` antes de `sep` e `global` depois dele.  A saída
> é, portanto, `global - (1 + 2k)`; o separador do contador é acrescentado ao final.

**def** `TGLExt.OrcamentoDescontado.entradaOrcamentoDescontado`

> Entrada da subtração: primeiro o custo, depois o orçamento.

```lean
def entradaOrcamentoDescontado (s : EstadoPomboSerial) : List Simbolo :=
  (([Simbolo.tick] ++ duplicaTicks (projetaContadorPombo 1 s)) ++ [Simbolo.sep]) ++
    projetaContadorPombo 0 s
```

**theorem** `TGLExt.OrcamentoDescontado.entradaOrcamentoDescontado_canonica` (proof elided · prova elidida)

> Forma canônica da entrada: `tick^(1+2k),sep,tick^global`.

```lean
theorem entradaOrcamentoDescontado_canonica (s : EstadoPomboSerial) :
    entradaOrcamentoDescontado s =
      List.replicate (custoCelulaPomboGlobal s.k) Simbolo.tick ++ [Simbolo.sep] ++
        List.replicate s.global Simbolo.tick := …
```

**theorem** `TGLExt.OrcamentoDescontado.subtraiUnaria_entradaOrcamentoDescontado` (proof elided · prova elidida)

> A subtração produz o orçamento descontado, ainda sem o separador final.

```lean
theorem subtraiUnaria_entradaOrcamentoDescontado (s : EstadoPomboSerial) :
    subtraiUnaria (entradaOrcamentoDescontado s) =
      List.replicate (s.global - custoCelulaPomboGlobal s.k) Simbolo.tick := …
```

**def** `TGLExt.OrcamentoDescontado.entradaOrcamentoDescontado_computaEmTempoPolinomial`

> A montagem da entrada usa somente projeções, duplicação e constantes sobre a mesma fita.

```lean
noncomputable def entradaOrcamentoDescontado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id entradaOrcamentoDescontado := …
```

**def** `TGLExt.OrcamentoDescontado.orcamentoDescontado_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` a `orcamentoDescontado s`: a diferença
> unária seguida do separador do contador.

```lean
noncomputable def orcamentoDescontado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.orcamentoDescontado := by
  let D0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaOrcamentoDescontado_computaEmTempoPolinomial subtraiUnaria_computaEmTempoPolinomial
  let D := Classical.choice D0
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let DK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par D KS
  exact trocaSaida DK (fun s => by
    simp only [Function.comp_apply, id_eq]
    rw [subtraiUnaria_entradaOrcamentoDescontado]
    rfl)
```

### `TGLExt.OsBlocosDeLarguraLogaritmica` · v421 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsBlocosDeLarguraLogaritmica.lean)

> # Os blocos de largura logarítmica na ordem lida
>
> Com `N` o comprimento da fita: numa fórmula em blocos de letras disjuntas, se cada bloco tem até
> `c·⌊log₂ N⌋` letras, toda tabela do decisor que pula, em todo prefixo da ordem lida, fica em
> `N^c·(2N + 2)`.
>
> * `dois_elevado_ao_log`: `2^(c·⌊log₂ N⌋) ≤ N^c`, para `N ≠ 0`.
> * ★ `tabela_nos_blocos_log`: a cota `N^c·(2N + 2)` das tabelas na classe.
> * ★ `cota_polinomial_nos_blocos_log c`: para cada `c`, a classe dos blocos de largura até `c·⌊log₂ N⌋`
>   tem cota polinomial de grau `c + 1` em todos os prefixos da ordem lida.
>
> A largura dos blocos cresce com o logaritmo da fita, e o decisor não recebe os blocos. Acima de
> `O(log N)` letras por bloco a cota `2ʷ` deixa de ser polinomial; `AFronteira` em toda fórmula segue [OPEN].

**theorem** `TGLExt.OsBlocosDeLarguraLogaritmica.dois_elevado_ao_log` (proof elided · prova elidida)

> `2^(c·⌊log₂ N⌋) ≤ N^c`, para `N ≠ 0`.

```lean
theorem dois_elevado_ao_log (c N : ℕ) (hN : N ≠ 0) : 2 ^ (c * Nat.log 2 N) ≤ N ^ c := …
```

**theorem** `TGLExt.OsBlocosDeLarguraLogaritmica.fita_positiva` (proof elided · prova elidida)

> A fita de uma fórmula crua não é vazia.

```lean
theorem fita_positiva (f : FormulaCrua) : 0 < (codificaSoFormula f).length := …
```

**def** `TGLExt.OsBlocosDeLarguraLogaritmica.ClasseDosBlocosLog`

> A classe das fórmulas em blocos de letras disjuntas, cada bloco com até `c·⌊log₂ N⌋` letras, sendo `N`
> o comprimento da fita.

```lean
def ClasseDosBlocosLog (c : ℕ) (f : FormulaCrua) : Prop :=
  ∃ bs : List (CNF (nomesDaFita f)), paraCNF f = bs.flatten ∧ BlocosDisjuntos bs ∧
    ∀ B ∈ bs, (ordemLida B).length ≤ c * Nat.log 2 (codificaSoFormula f).length
```

**theorem** `TGLExt.OsBlocosDeLarguraLogaritmica.tabela_nos_blocos_log` (proof elided · prova elidida)

> ★ Na classe dos blocos de largura até `c·⌊log₂ N⌋`, toda tabela do decisor que pula, em todo prefixo da
> ordem lida, fica em `N^c·(2N + 2)`.

```lean
theorem tabela_nos_blocos_log (c : ℕ) (f : FormulaCrua) (hf : ClasseDosBlocosLog c f) (m : ℕ) :
    (iteraPulando ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        (codificaSoFormula f).length ^ c * (2 * (codificaSoFormula f).length + 2) := …
```

**theorem** `TGLExt.OsBlocosDeLarguraLogaritmica.cota_polinomial_nos_blocos_log` (proof elided · prova elidida)

> ★ Para cada `c`, a classe dos blocos de largura até `c·⌊log₂ N⌋` tem cota polinomial, `X^c·(2X + 2)`, no
> comprimento da fita, em todos os prefixos da ordem lida.

```lean
theorem cota_polinomial_nos_blocos_log (c : ℕ) : CotaPolinomialPulando (ClasseDosBlocosLog c) := …
```

### `TGLExt.OsBlocosNaOrdemLida` · v421 · 51 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsBlocosNaOrdemLida.lean)

> # Os blocos de largura limitada na ordem lida: a tabela do decisor fica polinomial
>
> Continuação de `AOrdemLidaDaFita`. No decisor (restrição canônica por dentro, compactação), a
> letra que nenhuma raiz usa é pulada (`passoPulando`). Com isso o estado fica sempre limpo, com uma
> raiz só, e a tabela fica controlada pelo tamanho da eliminação canônica do DAG.
>
> * ★ `decidePulando_e_sat`: o decisor que pula, na ordem lida da fita, é exatamente SAT em toda
>   fórmula; `decidePulando_paraCNF`: na entrada crua é `decideSAT`.
> * ★ `tabela_pulando_le_tamanho`: em toda fórmula e em toda lista de letras, a tabela do decisor
>   que pula é no máximo o tamanho de `eliminaListaCanonica` do DAG ao longo da mesma lista.
> * `colapso_do_bloco`: se as letras de um bloco B não aparecem no resto R, eliminar todas as
>   letras de B do DAG canônico de B ++ R dá exatamente o DAG canônico de R, ou falso.
> * ★ `tamanho_nos_blocos`: numa fórmula em blocos com letras disjuntas, cada bloco com no máximo
>   w letras, toda eliminação de um prefixo da ordem lida tem tamanho ≤ 2ʷ·(tamanho do DAG + 2).
> * ★ `tabela_nos_blocos`: a mesma cota vale para a tabela do decisor que pula, em todo prefixo.
> * ★ `cota_polinomial_nos_blocos w`: para cada largura w fixa, a classe dos blocos de largura w
>   tem cota polinomial no tamanho da fita, em todos os prefixos da ordem lida.
>
> Leitura: para cada w fixo, a tabela do decisor na ordem lida fica polinomial no tamanho da fita em
> toda fórmula cujos blocos de letras disjuntas têm até w letras (as igualdades são o caso w = 2).
> Fora dessa classe a cota 2ʷ cresce com a largura; o tempo do decisor em passos de uma máquina de
> fita não está aqui [OPEN], e `AFronteira` em toda fórmula segue [OPEN].

**def** `TGLExt.OsBlocosNaOrdemLida.passoPulando`

> Um passo do decisor, pulado quando nenhuma raiz usa a letra.

```lean
def passoPulando (s : EstadoValido n) (v : Fin n) : EstadoValido n :=
  if s.estado.raizes.any (fun r => usaVariavel s.estado.tabela v r) then
    passoValidoCompactadoInterno s v
  else s
```

**def** `TGLExt.OsBlocosNaOrdemLida.iteraPulando`

> A iteração do passo que pula.

```lean
def iteraPulando : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraPulando vs (passoPulando s v)
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.leitura_sem_uso` (proof elided · prova elidida)

```lean
theorem leitura_sem_uso (s : EstadoValido n) (v : Fin n)
    (h : ∀ r ∈ s.estado.raizes, usaVariavel s.estado.tabela v r = false)
    (x : Fin n → Bool) (b : Bool) :
    leituraPendente s.estado (Function.update x v b) = leituraPendente s.estado x := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.leitura_passoPulando` (proof elided · prova elidida)

```lean
theorem leitura_passoPulando (s : EstadoValido n) (v : Fin n) (y : Fin n → Bool) :
    leituraPendente (passoPulando s v).estado y = true ↔
      ∃ b, leituraPendente s.estado (Function.update y v b) = true := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.leitura_iteraPulando` (proof elided · prova elidida)

```lean
theorem leitura_iteraPulando (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraPulando vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**def** `TGLExt.OsBlocosNaOrdemLida.decidePulando`

> O decisor que pula, na ordem lida da fita.

```lean
def decidePulando (f : CNF n) : Bool :=
  leituraPendente (iteraPulando (ordemLida f)
    (inicialDagCanonicoCompactado (dagFormula f))).estado (fun _ => false)
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.decidePulando_e_sat` (proof elided · prova elidida)

> ★ O decisor que pula, na ordem lida, é exatamente SAT, em toda fórmula.

```lean
theorem decidePulando_e_sat (f : CNF n) : decidePulando f = true ↔ SAT f := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.restringe_sem_folha` (proof elided · prova elidida)

```lean
theorem restringe_sem_folha (v : Fin n) (b : Bool) (d : Dag n) (h : ¬ TemFolha v d) :
    restringe v b d = d := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.eliminaCanon_sem_folha` (proof elided · prova elidida)

```lean
theorem eliminaCanon_sem_folha (v : Fin n) (d : Dag n) (hc : canon d = d)
    (h : ¬ TemFolha v d) : eliminaCanon v d = d := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tabela_iteraPulando` (proof elided · prova elidida)

> Ao longo do decisor que pula, a tabela de um estado limpo fica no tamanho da eliminação
> canônica do seu DAG.

```lean
theorem tabela_iteraPulando (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.length ≤ tamanho (eliminaListaCanonica vs T) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tabela_pulando_le_tamanho` (proof elided · prova elidida)

> ★ Em toda fórmula e em toda lista de letras, a tabela do decisor que pula fica no tamanho da
> eliminação canônica do DAG ao longo da mesma lista.

```lean
theorem tabela_pulando_le_tamanho (f : CNF n) (vs : List (Fin n)) :
    (iteraPulando vs (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
      tamanho (eliminaListaCanonica vs (canon (dagFormula f))) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.temFolha_restringe` (proof elided · prova elidida)

```lean
theorem temFolha_restringe (u v : Fin n) (b : Bool) (d : Dag n)
    (h : TemFolha u (restringe v b d)) : TemFolha u d ∧ u ≠ v := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.temFolha_eCanon` (proof elided · prova elidida)

```lean
theorem temFolha_eCanon (u : Fin n) (a b : Dag n) (h : TemFolha u (eCanon a b)) :
    TemFolha u a ∨ TemFolha u b := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.temFolha_ouCanon` (proof elided · prova elidida)

```lean
theorem temFolha_ouCanon (u : Fin n) (a b : Dag n) (h : TemFolha u (ouCanon a b)) :
    TemFolha u a ∨ TemFolha u b := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.temFolha_canon` (proof elided · prova elidida)

```lean
theorem temFolha_canon (u : Fin n) (d : Dag n) (h : TemFolha u (canon d)) : TemFolha u d := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.temFolha_eliminaCanon` (proof elided · prova elidida)

```lean
theorem temFolha_eliminaCanon (u v : Fin n) (d : Dag n) (h : TemFolha u (eliminaCanon v d)) :
    TemFolha u d ∧ u ≠ v := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.sem_folha_eliminaListaCanonica`

```lean
theorem sem_folha_eliminaListaCanonica (u : Fin n) : ∀ (P : List (Fin n)) (d : Dag n),
    ¬ TemFolha u d → ¬ TemFolha u (eliminaListaCanonica P d)
  | [], _, h => h
  | v :: P, d, h =>
      sem_folha_eliminaListaCanonica u P _ fun h' => h (temFolha_eliminaCanon u v d h').1
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.sem_folha_eliminada` (proof elided · prova elidida)

```lean
theorem sem_folha_eliminada (u : Fin n) : ∀ (P : List (Fin n)), u ∈ P → ∀ (d : Dag n),
    ¬ TemFolha u (eliminaListaCanonica P d)
  | [], hu, _ => absurd hu (by simp)
  | v :: P, hu, d => by
      by_cases huP : u ∈ P
      · exact sem_folha_eliminada u P huP _
      · have huv : u = v := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.eliminaListaCanonica_falso` (proof elided · prova elidida)

```lean
theorem eliminaListaCanonica_falso (P : List (Fin n)) :
    eliminaListaCanonica P (Dag.falso : Dag n) = .falso := …
```

**abbrev** `TGLExt.OsBlocosNaOrdemLida.LetrasEm`

> As letras de c estão em V.

```lean
abbrev LetrasEm (V : Fin n → Prop) (c : Dag n) : Prop := ∀ u, TemFolha u c → V u
```

**inductive** `TGLExt.OsBlocosNaOrdemLida.Forma`

> Termos feitos do resto X por conjunções canônicas com termos nas letras V e disjunções.

```lean
inductive Forma (V : Fin n → Prop) (X : Dag n) : Dag n → Prop
  | base : Forma V X X
  | falso : Forma V X .falso
  | e {c F : Dag n} : canon c = c → LetrasEm V c → Forma V X F → Forma V X (eCanon c F)
  | ou {F G : Dag n} : Forma V X F → Forma V X G → Forma V X (ouCanon F G)
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.canon_de_forma` (proof elided · prova elidida)

```lean
theorem canon_de_forma {V : Fin n → Prop} {X T : Dag n} (hX : canon X = X)
    (h : Forma V X T) : canon T = T := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.forma_restringe` (proof elided · prova elidida)

```lean
theorem forma_restringe {V : Fin n → Prop} {X : Dag n} (hX : canon X = X) (v : Fin n)
    (hXv : ¬ TemFolha v X) (b : Bool) {T : Dag n} (h : Forma V X T) :
    Forma V X (canon (restringe v b T)) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.forma_eliminaCanon` (proof elided · prova elidida)

```lean
theorem forma_eliminaCanon {V : Fin n → Prop} {X : Dag n} (hX : canon X = X) (v : Fin n)
    (hXv : ¬ TemFolha v X) {T : Dag n} (h : Forma V X T) : Forma V X (eliminaCanon v T) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.forma_eliminaListaCanonica`

```lean
theorem forma_eliminaListaCanonica {V : Fin n → Prop} {X : Dag n} (hX : canon X = X)
    (hXV : ∀ u, V u → ¬ TemFolha u X) : ∀ (P : List (Fin n)), (∀ v ∈ P, V v) →
      ∀ (T : Dag n), Forma V X T → Forma V X (eliminaListaCanonica P T)
  | [], _, _, h => h
  | v :: P, hP, _, h =>
      forma_eliminaListaCanonica hX hXV P (fun u hu => hP u (by simp [hu])) _
        (forma_eliminaCanon hX v (hXV v (hP v (by simp))) h)
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.constante_de_sem_letras` (proof elided · prova elidida)

```lean
theorem constante_de_sem_letras (c : Dag n) :
    canon c = c → (∀ u, ¬ TemFolha u c) → c = .verdadeiro ∨ c = .falso := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.colapso_de_forma` (proof elided · prova elidida)

```lean
theorem colapso_de_forma {V : Fin n → Prop} {X : Dag n} {T : Dag n} (h : Forma V X T) :
    (∀ u, V u → ¬ TemFolha u T) → T = X ∨ T = .falso := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.letras_cauda` (proof elided · prova elidida)

```lean
theorem letras_cauda (C : Clausula n) (f : CNF n) (v : Fin n) (hv : v ∈ letrasDaFormula f) :
    v ∈ letrasDaFormula (C :: f) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.folha_dagClausula` (proof elided · prova elidida)

```lean
theorem folha_dagClausula (u : Fin n) (C : Clausula n) (h : TemFolha u (dagClausula C)) :
    ∃ l ∈ C, l.var = u := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.folha_dagFormula` (proof elided · prova elidida)

```lean
theorem folha_dagFormula (u : Fin n) (f : CNF n) (h : TemFolha u (dagFormula f)) :
    u ∈ letrasDaFormula f := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.forma_inicial` (proof elided · prova elidida)

```lean
theorem forma_inicial (B R : CNF n) :
    Forma (fun u => u ∈ letrasDaFormula B) (canon (dagFormula R))
      (canon (dagFormula (B ++ R))) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.colapso_do_bloco` (proof elided · prova elidida)

> O colapso de um bloco: eliminar todas as letras de B do DAG canônico de B ++ R, quando
> elas não aparecem em R, dá o DAG canônico de R ou falso.

```lean
theorem colapso_do_bloco (B R : CNF n)
    (hdisj : ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula R) :
    eliminaListaCanonica (ordemLida B) (canon (dagFormula (B ++ R))) = canon (dagFormula R) ∨
      eliminaListaCanonica (ordemLida B) (canon (dagFormula (B ++ R))) = .falso := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.take_append_geral` (proof elided · prova elidida)

```lean
theorem take_append_geral {α : Type} (l1 l2 : List α) (m : ℕ) :
    (l1 ++ l2).take m = l1.take m ++ l2.take (m - l1.length) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.eliminaListaCanonica_append` (proof elided · prova elidida)

```lean
theorem eliminaListaCanonica_append (P Q : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (P ++ Q) d = eliminaListaCanonica Q (eliminaListaCanonica P d) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.primeiraOcorrencia_append` (proof elided · prova elidida)

```lean
theorem primeiraOcorrencia_append (l1 l2 : List (Fin n)) (h : ∀ u ∈ l1, u ∉ l2) :
    primeiraOcorrencia (l1 ++ l2) = primeiraOcorrencia l1 ++ primeiraOcorrencia l2 := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.letras_append` (proof elided · prova elidida)

```lean
theorem letras_append (B R : CNF n) :
    letrasDaFormula (B ++ R) = letrasDaFormula B ++ letrasDaFormula R := …
```

**abbrev** `TGLExt.OsBlocosNaOrdemLida.BlocosDisjuntos`

> Blocos com letras disjuntas, dois a dois.

```lean
abbrev BlocosDisjuntos (bs : List (CNF n)) : Prop :=
  bs.Pairwise fun B B' => ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula B'
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.letras_flatten` (proof elided · prova elidida)

```lean
theorem letras_flatten (bs : List (CNF n)) (u : Fin n) (hu : u ∈ letrasDaFormula bs.flatten) :
    ∃ B ∈ bs, u ∈ letrasDaFormula B := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.disjunto_do_resto` (proof elided · prova elidida)

```lean
theorem disjunto_do_resto (B : CNF n) (bs : List (CNF n)) (h : BlocosDisjuntos (B :: bs)) :
    ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula bs.flatten := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.ordemLida_flatten` (proof elided · prova elidida)

```lean
theorem ordemLida_flatten (bs : List (CNF n)) (h : BlocosDisjuntos bs) :
    ordemLida bs.flatten = bs.flatMap ordemLida := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tamanho_dagFormula_append_ge` (proof elided · prova elidida)

```lean
theorem tamanho_dagFormula_append_ge (B R : CNF n) :
    tamanho (dagFormula R) ≤ tamanho (dagFormula (B ++ R)) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tamanho_le_de_ou` (proof elided · prova elidida)

```lean
theorem tamanho_le_de_ou (T X : Dag n) (h : T = X ∨ T = .falso) :
    tamanho T ≤ tamanho X + 1 := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tamanho_nos_blocos` (proof elided · prova elidida)

> ★ Numa fórmula em blocos de letras disjuntas, cada bloco com até w letras, toda eliminação
> canônica de um prefixo da ordem lida tem tamanho ≤ 2ʷ·(tamanho do DAG + 2).

```lean
theorem tamanho_nos_blocos (w : ℕ) : ∀ (bs : List (CNF n)), BlocosDisjuntos bs →
    (∀ B ∈ bs, (ordemLida B).length ≤ w) → ∀ (T : Dag n),
      (T = canon (dagFormula bs.flatten) ∨ T = .falso) → ∀ m : ℕ,
        tamanho (eliminaListaCanonica ((bs.flatMap ordemLida).take m) T) ≤
          2 ^ w * (tamanho (dagFormula bs.flatten) + 2) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tabela_nos_blocos` (proof elided · prova elidida)

> ★ A mesma cota para a tabela do decisor que pula, em todo prefixo da ordem lida.

```lean
theorem tabela_nos_blocos (w : ℕ) (bs : List (CNF n)) (hd : BlocosDisjuntos bs)
    (hw : ∀ B ∈ bs, (ordemLida B).length ≤ w) (m : ℕ) :
    (iteraPulando ((ordemLida bs.flatten).take m)
      (inicialDagCanonicoCompactado (dagFormula bs.flatten))).estado.tabela.length ≤
        2 ^ w * (tamanho (dagFormula bs.flatten) + 2) := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.decidePulando_paraCNF` (proof elided · prova elidida)

> Na entrada crua, o decisor que pula é `decideSAT`.

```lean
theorem decidePulando_paraCNF (f : FormulaCrua) : decidePulando (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.OsBlocosNaOrdemLida.ClasseDosBlocos`

> A classe das fórmulas em blocos de letras disjuntas, cada bloco com até w letras.

```lean
def ClasseDosBlocos (w : ℕ) (f : FormulaCrua) : Prop :=
  ∃ bs : List (CNF (nomesDaFita f)), paraCNF f = bs.flatten ∧ BlocosDisjuntos bs ∧
    ∀ B ∈ bs, (ordemLida B).length ≤ w
```

**def** `TGLExt.OsBlocosNaOrdemLida.CotaPolinomialPulando`

> Cota polinomial das tabelas do decisor que pula, em todos os prefixos da ordem lida.

```lean
def CotaPolinomialPulando (C : FormulaCrua → Prop) : Prop :=
  ∃ p : Polynomial ℕ, ∀ f : FormulaCrua, C f → ∀ m : ℕ,
    (iteraPulando ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        p.eval (codificaSoFormula f).length
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.fita_da_clausula` (proof elided · prova elidida)

```lean
theorem fita_da_clausula (C : List (ℕ × Bool)) :
    C.length + 1 ≤ (codificaClausula C).length := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.fita_da_formula` (proof elided · prova elidida)

```lean
theorem fita_da_formula (f : List (List (ℕ × Bool))) :
    (f.map List.length).sum + f.length + 1 ≤ (codificaFormula f).length := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.tamanho_le_fita` (proof elided · prova elidida)

> O DAG da fórmula cabe em duas vezes a fita.

```lean
theorem tamanho_le_fita (f : FormulaCrua) :
    tamanho (dagFormula (paraCNF f)) ≤ 2 * (codificaSoFormula f).length := …
```

**theorem** `TGLExt.OsBlocosNaOrdemLida.cota_polinomial_nos_blocos` (proof elided · prova elidida)

> ★ Para cada largura w fixa, a classe dos blocos de largura w tem cota polinomial (linear)
> no tamanho da fita, em todos os prefixos da ordem lida.

```lean
theorem cota_polinomial_nos_blocos (w : ℕ) : CotaPolinomialPulando (ClasseDosBlocos w) := …
```

### `TGLExt.OsCaracteresDeBostConnes` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsCaracteresDeBostConnes.lean)

> ## 1. Caracteres e imersões de ℚ/ℤ

**structure** `TGLExt.OsCaracteresDeBostConnes.Carater`

> Um caráter de ℚ/ℤ: multiplicativo e trivial em 1 (logo em ℤ).

```lean
structure Carater where
  χ : ℚ → ℂ
  mul : ∀ r s : ℚ, χ (r + s) = χ r * χ s
  um : χ 1 = 1
```

**structure** `TGLExt.OsCaracteresDeBostConnes.Imersao`

> Uma imersão de ℚ/ℤ nas raízes da unidade: um caráter fiel, `χ r = 1` só quando `r ∈ ℤ`.

```lean
structure Imersao extends Carater where
  fiel : ∀ r : ℚ, χ r = 1 → ∃ m : ℤ, r = m
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.zero` (proof elided · prova elidida)

```lean
theorem zero : c.χ 0 = 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.neg` (proof elided · prova elidida)

```lean
theorem neg (r : ℚ) : c.χ (-r) = (c.χ r)⁻¹ := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.nsmul` (proof elided · prova elidida)

```lean
theorem nsmul (n : ℕ) (r : ℚ) : c.χ (n * r) = c.χ r ^ n := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.natCast` (proof elided · prova elidida)

```lean
theorem natCast (n : ℕ) : c.χ n = 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.intCast` (proof elided · prova elidida)

```lean
theorem intCast (m : ℤ) : c.χ (m : ℚ) = 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.add_int` (proof elided · prova elidida)

> O caráter só vê ℚ módulo ℤ.

```lean
theorem add_int (r : ℚ) (m : ℤ) : c.χ (r + m) = c.χ r := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.pow_den` (proof elided · prova elidida)

```lean
theorem pow_den (r : ℚ) : c.χ r ^ r.den = 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.norm_eq_one` (proof elided · prova elidida)

> Os valores do caráter são raízes da unidade: norma 1.

```lean
theorem norm_eq_one (r : ℚ) : ‖c.χ r‖ = 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Carater.star_eq` (proof elided · prova elidida)

> O conjugado do caráter é o caráter do oposto.

```lean
theorem star_eq (r : ℚ) : star (c.χ r) = c.χ (-r) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Imersao.primitiva` (proof elided · prova elidida)

> No nível N, `χ(1/N)` é raiz primitiva N-ésima da unidade.

```lean
theorem primitiva {N : ℕ} (hN : N ≠ 0) : IsPrimitiveRoot (e.χ (1 / (N : ℚ))) N := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.Imersao.o_indice` (proof elided · prova elidida)

> ★★★ O ÍNDICE DO NÍVEL N: `χ(1/N) = ζ_N^u` com `u < N` primo com N. É a classe da imersão em
>     `(ℤ/N)ˣ` — o nível N do grupo de Galois.

```lean
theorem o_indice {N : ℕ} (hN : N ≠ 0) :
    ∃ u < N, u.Coprime N ∧ Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ)) := …
```

**def** `TGLExt.OsCaracteresDeBostConnes.Imersao.conjugada`

> A imersão conjugada `r ↦ χ(−r)`: o elemento `−1` de `Ẑ*` (a conjugação complexa).

```lean
def conjugada : Imersao where
  χ r := e.χ (-r)
  mul r s := by
    show e.χ (-(r + s)) = e.χ (-r) * e.χ (-s)
    rw [neg_add, e.mul]
  um := by
    show e.χ (-1) = 1
    rw [e.toCarater.neg, e.um, inv_one]
  fiel r h := by
    obtain ⟨m, hm⟩ := e.fiel _ h
    exact ⟨-m, by push_cast; linarith⟩
```

**def** `TGLExt.OsCaracteresDeBostConnes.padrao`

> A imersão padrão: `χ(r) = e^{2πir}`.

```lean
def padrao : Imersao where
  χ r := Complex.exp (2 * π * I * r)
  mul r s := by simp only [Rat.cast_add, mul_add, Complex.exp_add]
  um := by simp only [Rat.cast_one, mul_one, Complex.exp_two_pi_mul_I]
  fiel r h := by
    obtain ⟨m, hm⟩ := Complex.exp_eq_one_iff.mp h
    refine ⟨m, ?_⟩
    have h2 : ((r : ℚ) : ℂ) = ((m : ℚ) : ℂ) := by
      push_cast
      apply mul_left_cancel₀ two_pi_I_ne_zero
      rw [hm]
      ring
    exact_mod_cast h2
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.padrao_nivel` (proof elided · prova elidida)

```lean
theorem padrao_nivel (N : ℕ) :
    padrao.χ (1 / (N : ℚ)) = Complex.exp (2 * π * I / N) ^ 1 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.conjugada_nivel` (proof elided · prova elidida)

```lean
theorem conjugada_nivel {N : ℕ} (hN : N ≠ 0) :
    padrao.conjugada.χ (1 / (N : ℚ)) = Complex.exp (2 * π * I / N) ^ (N - 1) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_padrao_nao_e_a_conjugada` (proof elided · prova elidida)

> A imersão padrão e a conjugada são imersões DIFERENTES: no nível 3 os índices são 1 e 2.

```lean
theorem a_padrao_nao_e_a_conjugada :
    padrao.χ (1 / ((3 : ℕ) : ℚ)) ≠ padrao.conjugada.χ (1 / ((3 : ℕ) : ℚ)) := …
```

**structure** `TGLExt.OsCaracteresDeBostConnes.Monomio`

> Um monômio `μ_m e(r) μ_n*`.

```lean
structure Monomio where
  m : ℕ
  r : ℚ
  n : ℕ
```

**def** `TGLExt.OsCaracteresDeBostConnes.coef`

> O coeficiente de matriz `⟨ε_t, μ_m e(r) μ_n* ε_k⟩`: vale `χ(r·(k/n))` quando `n ∣ k` e
>     `t = m·(k/n)`, e zero no resto.

```lean
def coef (c : Carater) (x : Monomio) (t k : ℕ) : ℂ :=
  if x.n ∣ k ∧ x.m * (k / x.n) = t then c.χ (x.r * ((k / x.n : ℕ) : ℚ)) else 0
```

**def** `TGLExt.OsCaracteresDeBostConnes.μ`

> A isometria `μ_n`.

```lean
def μ (n : ℕ) : Monomio := ⟨n, 0, 1⟩
```

**def** `TGLExt.OsCaracteresDeBostConnes.μstar`

> O adjunto `μ_n*`.

```lean
def μstar (n : ℕ) : Monomio := ⟨1, 0, n⟩
```

**def** `TGLExt.OsCaracteresDeBostConnes.car`

> O caráter `e(r)`.

```lean
def car (r : ℚ) : Monomio := ⟨1, r, 1⟩
```

**def** `TGLExt.OsCaracteresDeBostConnes.adjunto`

> O adjunto: `(μ_m e(r) μ_n*)* = μ_n e(−r) μ_m*`.

```lean
def adjunto (x : Monomio) : Monomio := ⟨x.n, -x.r, x.m⟩
```

**def** `TGLExt.OsCaracteresDeBostConnes.produto`

> O produto: com `d = gcd(n, a)`, `(μ_m e(r) μ_n*)(μ_a e(s) μ_b*) = μ_{m·(a/d)} e((a/d)·r +
>     (n/d)·s) μ_{b·(n/d)}*`.

```lean
def produto (x y : Monomio) : Monomio :=
  ⟨x.m * (y.m / Nat.gcd x.n y.m),
    ((y.m / Nat.gcd x.n y.m : ℕ) : ℚ) * x.r + ((x.n / Nat.gcd x.n y.m : ℕ) : ℚ) * y.r,
    y.n * (x.n / Nat.gcd x.n y.m)⟩
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.coef_de` (proof elided · prova elidida)

```lean
theorem coef_de (c : Carater) (x : Monomio) (t k j : ℕ) (hk : k = x.n * j) (hn : 0 < x.n) :
    coef c x t k = if x.m * j = t then c.χ (x.r * (j : ℚ)) else 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.coef_fora` (proof elided · prova elidida)

```lean
theorem coef_fora (c : Carater) (x : Monomio) (t k : ℕ) (hk : ¬ x.n ∣ k) : coef c x t k = 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.coef_car` (proof elided · prova elidida)

> O caráter é diagonal: `e(s) ε_k = χ(s k) ε_k`.

```lean
theorem coef_car (c : Carater) (s : ℚ) (t k : ℕ) :
    coef c ⟨1, s, 1⟩ t k = if k = t then c.χ (s * k) else 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.o_produto_e_a_composicao` (proof elided · prova elidida)

> ★★★★ O PRODUTO É A COMPOSIÇÃO: o coeficiente do produto é o coeficiente de `x` depois de
>     `y` — a coluna de `y` tem uma entrada só, em `y.m·(k/y.n)`, com peso `χ(y.r·(k/y.n))`.

```lean
theorem o_produto_e_a_composicao (c : Carater) {x y : Monomio} (hx : 0 < x.n) (hy : 0 < y.n)
    (t k : ℕ) :
    coef c (produto x y) t k
      = if y.n ∣ k then coef c x t (y.m * (k / y.n)) * c.χ (y.r * ((k / y.n : ℕ) : ℚ))
        else 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.o_adjunto` (proof elided · prova elidida)

> ★★★ O ADJUNTO É O ADJUNTO: `⟨ε_k, x* ε_t⟩ = conj ⟨ε_t, x ε_k⟩`.

```lean
theorem o_adjunto (c : Carater) {x : Monomio} (hm : 0 < x.m) (hn : 0 < x.n) (t k : ℕ) :
    coef c (adjunto x) k t = star (coef c x t k) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.os_caracteres_compoem` (proof elided · prova elidida)

> `e(r) e(s) = e(r + s)`.

```lean
theorem os_caracteres_compoem (r s : ℚ) : produto (car r) (car s) = car (r + s) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.o_adjunto_do_carater` (proof elided · prova elidida)

> `e(r)* = e(−r)`.

```lean
theorem o_adjunto_do_carater (r : ℚ) : adjunto (car r) = car (-r) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_isometria` (proof elided · prova elidida)

> `μ_n* μ_n = 1`: a isometria da escala.

```lean
theorem a_isometria {n : ℕ} (hn : 0 < n) : produto (μstar n) (μ n) = car 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_escala_multiplica_o_carater` (proof elided · prova elidida)

> `μ_n* e(r) μ_n = e(n·r)`: a escala multiplica o caráter.

```lean
theorem a_escala_multiplica_o_carater {n : ℕ} (hn : 0 < n) (r : ℚ) :
    produto (μstar n) (produto (car r) (μ n)) = car (n * r) := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_soma_das_raizes` (proof elided · prova elidida)

> A soma das raízes: `Σ_{j<n} ω^{j k} = n` se `n ∣ k` e `0` se não, para ω primitiva.

```lean
theorem a_soma_das_raizes {ω : ℂ} {n : ℕ} (hω : IsPrimitiveRoot ω n) (k : ℕ) :
    ∑ j ∈ Finset.range n, ω ^ (j * k) = if n ∣ k then (n : ℂ) else 0 := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_relacao_de_bost_connes` (proof elided · prova elidida)

> ★★★★ A RELAÇÃO DE BOST–CONNES: `μ_n e(r) μ_n* = (1/n) Σ_{j<n} e((r + j)/n)`, coeficiente
>     a coeficiente, para toda imersão. É a relação que amarra a escala aos caracteres.

```lean
theorem a_relacao_de_bost_connes (e : Imersao) {n : ℕ} (hn : 0 < n) (r : ℚ) (t k : ℕ) :
    coef e.toCarater ⟨n, r, n⟩ t k
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef e.toCarater ⟨1, (r + j) / n, 1⟩ t k := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_relacao_forca_a_fidelidade` (proof elided · prova elidida)

> ★★★★ A RELAÇÃO FORÇA A IMERSÃO: se um caráter qualquer de ℚ/ℤ cumpre a relação de
>     Bost–Connes para todo `n > 0` (basta no coeficiente `(1, 1)`, com `r = 0`), ele é fiel — é uma
>     imersão de ℚ/ℤ nas raízes da unidade. Nesta família de representações na escala, só as imersões
>     cumprem a relação.

```lean
theorem a_relacao_forca_a_fidelidade (c : Carater)
    (h : ∀ n : ℕ, 0 < n → coef c ⟨n, 0, n⟩ 1 1
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef c ⟨1, (0 + j) / n, 1⟩ 1 1) :
    ∀ r : ℚ, c.χ r = 1 → ∃ m : ℤ, r = m := …
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.a_imersao_cumpre_a_relacao` (proof elided · prova elidida)

> A imersão cumpre a relação no coeficiente `(1, 1)`: a recíproca de
>     `a_relacao_forca_a_fidelidade`.

```lean
theorem a_imersao_cumpre_a_relacao (e : Imersao) :
    ∀ n : ℕ, 0 < n → coef e.toCarater ⟨n, 0, n⟩ 1 1
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef e.toCarater ⟨1, (0 + j) / n, 1⟩ 1 1 := …
```

**def** `TGLExt.OsCaracteresDeBostConnes.coefProjetor`

> O coeficiente do projetor da classe `b` no nível `N`: `(1/N)·ζ_N^{a·(N − b)}` (para `b ≤ N`,
>     é `(1/N)·ζ_N^{−ab}`, escrito com expoente natural).

```lean
def coefProjetor (N b a : ℕ) : ℂ := (1 / (N : ℂ)) * Complex.exp (2 * π * I / N) ^ (a * (N - b))
```

**theorem** `TGLExt.OsCaracteresDeBostConnes.o_projetor_da_classe` (proof elided · prova elidida)

> ★★★ O PROJETOR DA CLASSE MORA NA ÁLGEBRA DOS CARACTERES: numa imersão de índice `u` no nível
>     `N`, a combinação `Σ_a coefProjetor·e(a/N)` age em `ε_k` como o indicador de
>     `N ∣ (N − b) + u k` — para `b ≤ N`, o de `u k ≡ b (mod N)`.

```lean
theorem o_projetor_da_classe (e : Imersao) {N : ℕ} (hN : 0 < N) {u : ℕ}
    (hu : Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ))) (b t k : ℕ) :
    ∑ a ∈ Finset.range N, coefProjetor N b a * coef e.toCarater ⟨1, (a : ℚ) / N, 1⟩ t k
      = if k = t ∧ N ∣ (N - b) + u * k then 1 else 0 := …
```

### `TGLExt.OsComutadoresIterados` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsComutadoresIterados.lean)

**theorem** `TGLExt.OsComutadoresIterados.os_comutadores_iterados_obrigam_zero` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, sem esconderijo: se `tr Z = 0` e todo comutador iterado
>     `(comutadorL H)ⁿ Z` comuta com todo salto, então `Z = 0`.

```lean
theorem os_comutadores_iterados_obrigam_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (Z : Matrix ι ι ℂ)
    (hZ : trace Z = 0)
    (hc : ∀ (n : ℕ) (k : Fin m),
      L k * ((comutadorL H ^ n) Z) = ((comutadorL H ^ n) Z) * L k) : Z = 0 := …
```

### `TGLExt.OsMomentosDaAcaoEspectral` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsMomentosDaAcaoEspectral.lean)

> # Os momentos da ação espectral: a mistura finita de cortes do calor
>
> Em `OCoeficienteDeEinsteinHilbert`, a ação espectral está tipada no corte do calor, f(u) = e^{−u}: a ação no corte Λ
> é θ(1/Λ²), e o coeficiente de Λ² é o coeficiente a₂ de t⁻¹ do calor (`o_corte_do_calor_le_os_coeficientes`).
> Aqui a função de corte é uma mistura finita de cortes do calor,
>
>   f(u) = Σᵢ cᵢ·e^{−sᵢ·u},  com sᵢ > 0 e cᵢ reais de qualquer sinal,
>
> e a ação no corte Λ é Tr f(D²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²) (`acaoDaMistura`; no triplo finito é a soma de f sobre o espectro
> de D²/Λ², `a_acao_da_mistura_no_triplo_finito`).
>
> ## O que este módulo prova (sem sorry, sem axiom)
>
> 1. ★★ `a_mistura_le_os_momentos`: se θ tem a expansão a₀/t² + a₂/t + O(1) perto de 0⁺, a ação da mistura no corte Λ é
>    a₀·f₄·Λ⁴ + a₂·f₂·Λ² + O(1) para Λ grande, com f₂ = Σᵢ cᵢ/sᵢ e f₄ = Σᵢ cᵢ/sᵢ².
> 2. ★ `o_segundo_momento_e_a_integral` e `o_quarto_momento_e_a_integral`: f₂ = ∫₀^∞ f(u) du e f₄ = ∫₀^∞ u·f(u) du.
>    ★★ `a_acao_da_mistura_le_as_integrais_do_corte`: o coeficiente de Λ² (o de Einstein–Hilbert) é a₂ vezes a integral
>    da função de corte; o de Λ⁴ (o cosmológico) é a₀ vezes o primeiro momento dela.
> 3. ★ `o_corte_do_calor_e_a_mistura_de_um_termo`: o corte do calor é a mistura de um termo (c = 1, s = 1), com
>    f₂ = f₄ = 1; o item 1 contém `o_corte_do_calor_le_os_coeficientes`.
> 4. ★★ `no_produto_o_par_conta_quatro_para_toda_mistura`: no produto de uma variedade [hipótese nomeada: a expansão do
>    seu calor, Seeley–DeWitt–Gilkey, KNOWN] com o triplo do sinal ou com o triplo do par, a ação da mistura tem
>    coeficiente de Λ² igual a (4a₂ − Tr D_F²·a₀)·f₂: o fator quatro do par vale para toda mistura, e o momento f₂
>    multiplica o coeficiente inteiro.
>
> ## O que fica aberto
>
> * A função de corte geral não está tipada: por exemplo, f de suporte compacto, que não é mistura finita de
>   exponenciais; nem a mistura contínua (a transformada de Laplace de uma medida).
> * O valor não sai daqui: com c = (4a₂ − Tr D_F²·a₀)·f₂ ≠ 0, `o_valor_nao_sai_do_triplo` dá, para cada valor v do mesmo
>   sinal de c, um único corte Λ > 0 com c·Λ² = v. Os momentos mudam o coeficiente; não fixam G.
> * Validade no kernel não é creditação; este módulo não muda o gate.

**def** `TGLExt.OsMomentosDaAcaoEspectral.acaoDaMistura`

> A ação no corte Λ da mistura f(u) = Σᵢ cᵢ·e^{−sᵢ·u} sobre o calor θ: Tr f(D²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²).

```lean
noncomputable def acaoDaMistura {m : ℕ} (θ : ℝ → ℝ) (c s : Fin m → ℝ) (Λ : ℝ) : ℝ :=
  ∑ i, c i * θ (s i / Λ ^ 2)
```

**def** `TGLExt.OsMomentosDaAcaoEspectral.momentoDois`

> O momento de Λ²: f₂ = Σᵢ cᵢ/sᵢ.

```lean
noncomputable def momentoDois {m : ℕ} (c s : Fin m → ℝ) : ℝ := ∑ i, c i / s i
```

**def** `TGLExt.OsMomentosDaAcaoEspectral.momentoQuatro`

> O momento de Λ⁴: f₄ = Σᵢ cᵢ/sᵢ².

```lean
noncomputable def momentoQuatro {m : ℕ} (c s : Fin m → ℝ) : ℝ := ∑ i, c i / s i ^ 2
```

**def** `TGLExt.OsMomentosDaAcaoEspectral.corte`

> A função de corte da mistura: f(u) = Σᵢ cᵢ·e^{−sᵢ·u}.

```lean
noncomputable def corte {m : ℕ} (c s : Fin m → ℝ) (u : ℝ) : ℝ := ∑ i, c i * Real.exp (-(s i * u))
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.a_acao_da_mistura_no_triplo_finito` (proof elided · prova elidida)

> No triplo finito, a ação da mistura é a soma de f sobre o espectro de D²/Λ²: Σₖ f(λₖ²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²).

```lean
theorem a_acao_da_mistura_no_triplo_finito {N m : ℕ} (ev : Fin N → ℝ) (c s : Fin m → ℝ) (Λ : ℝ) :
    ∑ k, corte c s (ev k ^ 2 / Λ ^ 2) = acaoDaMistura (tracoDoCalor ev) c s Λ := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.a_mistura_le_os_momentos` (proof elided · prova elidida)

> ★★ **A MISTURA LÊ OS MOMENTOS.** Se θ tem a expansão (a₀, a₂), a ação da mistura no corte Λ é
> a₀·f₄·Λ⁴ + a₂·f₂·Λ² + O(1) para Λ grande.

```lean
theorem a_mistura_le_os_momentos {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {m : ℕ}
    (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura θ c s Λ - (a0 * momentoQuatro c s * Λ ^ 4 + a2 * momentoDois c s * Λ ^ 2)| ≤ C := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.o_termo_e_integravel` (proof elided · prova elidida)

> Cada termo da mistura é integrável na semirreta.

```lean
theorem o_termo_e_integravel {s : ℝ} (hs : 0 < s) :
    Integrable (fun u : ℝ => Real.exp (-(s * u))) (volume.restrict (Ioi 0)) := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.a_integral_do_termo` (proof elided · prova elidida)

> ∫₀^∞ e^{−s·u} du = 1/s.

```lean
theorem a_integral_do_termo {s : ℝ} (hs : 0 < s) : ∫ u in Ioi (0 : ℝ), Real.exp (-(s * u)) = 1 / s := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.o_termo_vezes_u_e_integravel` (proof elided · prova elidida)

> Cada termo da mistura, vezes u, é integrável na semirreta.

```lean
theorem o_termo_vezes_u_e_integravel {s : ℝ} (hs : 0 < s) :
    Integrable (fun u : ℝ => u * Real.exp (-(s * u))) (volume.restrict (Ioi 0)) := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.a_integral_do_termo_vezes_u` (proof elided · prova elidida)

> ∫₀^∞ u·e^{−s·u} du = 1/s².

```lean
theorem a_integral_do_termo_vezes_u {s : ℝ} (hs : 0 < s) :
    ∫ u in Ioi (0 : ℝ), u * Real.exp (-(s * u)) = 1 / s ^ 2 := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.o_segundo_momento_e_a_integral` (proof elided · prova elidida)

> ★ **O SEGUNDO MOMENTO É A INTEGRAL DA FUNÇÃO DE CORTE:** f₂ = ∫₀^∞ f(u) du.

```lean
theorem o_segundo_momento_e_a_integral {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∫ u in Ioi (0 : ℝ), corte c s u = momentoDois c s := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.o_quarto_momento_e_a_integral` (proof elided · prova elidida)

> ★ **O QUARTO MOMENTO É O PRIMEIRO MOMENTO DA FUNÇÃO DE CORTE:** f₄ = ∫₀^∞ u·f(u) du.

```lean
theorem o_quarto_momento_e_a_integral {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∫ u in Ioi (0 : ℝ), u * corte c s u = momentoQuatro c s := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.a_acao_da_mistura_le_as_integrais_do_corte` (proof elided · prova elidida)

> ★★ **A AÇÃO DA MISTURA LÊ AS INTEGRAIS DO CORTE.** O coeficiente de Λ² é a₂·∫₀^∞ f; o de Λ⁴ é a₀·∫₀^∞ u·f.

```lean
theorem a_acao_da_mistura_le_as_integrais_do_corte {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {m : ℕ}
    (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura θ c s Λ - (a0 * (∫ u in Ioi (0 : ℝ), u * corte c s u) * Λ ^ 4
        + a2 * (∫ u in Ioi (0 : ℝ), corte c s u) * Λ ^ 2)| ≤ C := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.o_corte_do_calor_e_a_mistura_de_um_termo` (proof elided · prova elidida)

> ★ O corte do calor é a mistura de um termo (c = 1, s = 1), com f₂ = f₄ = 1.

```lean
theorem o_corte_do_calor_e_a_mistura_de_um_termo (θ : ℝ → ℝ) (Λ : ℝ) :
    acaoDaMistura θ ![1] ![1] Λ = θ (1 / Λ ^ 2) ∧ momentoDois ![(1 : ℝ)] ![1] = 1
      ∧ momentoQuatro ![(1 : ℝ)] ![1] = 1 := …
```

**theorem** `TGLExt.OsMomentosDaAcaoEspectral.no_produto_o_par_conta_quatro_para_toda_mistura` (proof elided · prova elidida)

> ★★ **NO PRODUTO, O PAR CONTA QUATRO PARA TODA MISTURA.** Se o calor da variedade tem a expansão (a₀, a₂), a ação
> da mistura no produto com o triplo do sinal tem coeficientes (4a₀·f₄, (4a₂ − 8m²a₀)·f₂), e no produto com o triplo do
> par, (4a₀·f₄, (4a₂ − 2(h₀ − h₁)²a₀)·f₂).

```lean
theorem no_produto_o_par_conta_quatro_para_toda_mistura {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2)
    (massa : ℝ) (h : Fin 2 → ℝ) {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    (∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura (fun t => θM t * tracoDoCalor (espectroSinal massa) t) c s Λ
        - (4 * a0 * momentoQuatro c s * Λ ^ 4 + (4 * a2 - 8 * massa ^ 2 * a0) * momentoDois c s * Λ ^ 2)| ≤ C)
    ∧ (∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura (fun t => θM t * tracoDoCalor (espectroPar h) t) c s Λ
        - (4 * a0 * momentoQuatro c s * Λ ^ 4 + (4 * a2 - 2 * (h 0 - h 1) ^ 2 * a0) * momentoDois c s * Λ ^ 2)| ≤ C) := …
```

