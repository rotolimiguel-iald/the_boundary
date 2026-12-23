<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 158 of 179 · parte 158 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_157.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_159.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ACinematicaDoAtlasCurvo` · v419 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACinematicaDoAtlasCurvo.lean)

> # A cinemática do atlas curvo
>
> O registro gravitacional dá, em cada ponto de cada carta, uma métrica de assinatura de Lorentz:
> `recordMetric R x = eᵀ η e` com `e` inversível (`record_metric_lorentz`). Este módulo prova o que essa
> moldura carrega, ponto a ponto:
>
> 1. A assinatura em cada ponto: a métrica do registro é preservada infinitesimalmente pelos três
>    geradores de boost da moldura, `e⁻¹ Kᵢ e`, e toda forma bilinear preservada por eles é múltipla dela.
> 2. Duas molduras da mesma métrica diferem por uma transformação de Lorentz, e a família de cunhas
>    tangentes de um ponto (as imagens da cunha direita pelo grupo das cunhas, lidas na moldura) não
>    depende da moldura escolhida.
> 3. O grupo das cunhas é transitivo nas direções nulas de cada folha do cone: toda direção nula não nula
>    é a imagem de `(1,1,0,0)` ou de `−(1,1,0,0)`.
> 4. A metade cinemática da isotropia do atlas curvo (`IsotropicPostOver.covers`): o grupo das cunhas,
>    transportado pela moldura do registro em cada ponto, leva as duas direções nulas de base de cada
>    ponto a toda direção nula do ponto. Logo a H3 nomeada no atlas inteiro reduz-se a duas hipóteses:
>    a covariância local do predicado de Clausius sob essa ação, e a H3 nas duas direções de base de cada
>    ponto.
>
> Fora deste módulo, e aberto: a dinâmica do caso curvo (uma rede de cunhas num espaço-tempo curvo com
> Bisognano–Wichmann e KMS) e a covariância local do predicado de Clausius, que é carga
> (`AuditF23Flat.s8_h3_is_load_bearing`: a H3 falha com fonte anisotrópica).

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.mulVec_inv_cancel` (proof elided · prova elidida)

```lean
theorem mulVec_inv_cancel {e : Matrix (Fin 4) (Fin 4) ℝ} (he : IsUnit e.det) (v : Fin 4 → ℝ) :
    e *ᵥ (e⁻¹ *ᵥ v) = v := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.inv_mulVec_cancel` (proof elided · prova elidida)

```lean
theorem inv_mulVec_cancel {e : Matrix (Fin 4) (Fin 4) ℝ} (he : IsUnit e.det) (v : Fin 4 → ℝ) :
    e⁻¹ *ᵥ (e *ᵥ v) = v := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.transposta_inv_mul` (proof elided · prova elidida)

```lean
theorem transposta_inv_mul {e : Matrix (Fin 4) (Fin 4) ℝ} (he : IsUnit e.det) : (e⁻¹)ᵀ * eᵀ = 1 := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.transposta_mul_inv` (proof elided · prova elidida)

```lean
theorem transposta_mul_inv {e : Matrix (Fin 4) (Fin 4) ℝ} (he : IsUnit e.det) : eᵀ * (e⁻¹)ᵀ = 1 := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.preservada_na_moldura` (proof elided · prova elidida)

> A métrica de uma moldura é preservada pelos boosts da moldura.

```lean
theorem preservada_na_moldura (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (K : Matrix (Fin 4) (Fin 4) ℝ) (hK : InSOEta eta4 K) :
    InSOEta (eᵀ * eta4 * e) (e⁻¹ * K * e) := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.rigidez_na_moldura` (proof elided · prova elidida)

> [KERNEL] ★★ A ASSINATURA NUMA MOLDURA: se `e` é inversível, uma forma bilinear preservada
>     infinitesimalmente pelos três geradores de boost da moldura, `e⁻¹ Kᵢ e`, é múltipla de `eᵀ η e`.

```lean
theorem rigidez_na_moldura (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (G : Matrix (Fin 4) (Fin 4) ℝ)
    (h1 : InSOEta G (e⁻¹ * K1 * e)) (h2 : InSOEta G (e⁻¹ * K2 * e)) (h3 : InSOEta G (e⁻¹ * K3 * e)) :
    G = ((e⁻¹)ᵀ * G * e⁻¹) 0 0 • (eᵀ * eta4 * e) := …
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.moldura`

> A moldura que o registro garante em cada ponto da carta (uma escolha).

```lean
def moldura {U : Set Coordinate4} (R : GravitationalResponseRecord U) (x : Coordinate4) :
    Matrix (Fin 4) (Fin 4) ℝ :=
  if h : x ∈ U then Classical.choose (record_metric_lorentz R x h) else 1
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.moldura_spec` (proof elided · prova elidida)

```lean
theorem moldura_spec {U : Set Coordinate4} (R : GravitationalResponseRecord U) {x : Coordinate4}
    (hx : x ∈ U) :
    IsUnit (moldura R x).det ∧ recordMetric R x = (moldura R x)ᵀ * eta4 * moldura R x := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.a_assinatura_em_cada_ponto` (proof elided · prova elidida)

> [KERNEL] ★★★ A ASSINATURA EM CADA PONTO DO REGISTRO: em cada ponto `x` de uma carta, a métrica do
>     registro é preservada infinitesimalmente pelos três geradores de boost da moldura, e toda forma
>     bilinear preservada por eles é múltipla dela.

```lean
theorem a_assinatura_em_cada_ponto {U : Set Coordinate4} (R : GravitationalResponseRecord U)
    {x : Coordinate4} (hx : x ∈ U) :
    (InSOEta (recordMetric R x) ((moldura R x)⁻¹ * K1 * moldura R x) ∧
      InSOEta (recordMetric R x) ((moldura R x)⁻¹ * K2 * moldura R x) ∧
      InSOEta (recordMetric R x) ((moldura R x)⁻¹ * K3 * moldura R x)) ∧
    ∀ G : Matrix (Fin 4) (Fin 4) ℝ,
      InSOEta G ((moldura R x)⁻¹ * K1 * moldura R x) →
      InSOEta G ((moldura R x)⁻¹ * K2 * moldura R x) →
      InSOEta G ((moldura R x)⁻¹ * K3 * moldura R x) →
      ∃ c : ℝ, G = c • recordMetric R x := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.molduras_da_mesma_metrica` (proof elided · prova elidida)

> [KERNEL] Duas molduras da mesma métrica diferem por uma transformação de Lorentz: `f e⁻¹`.

```lean
theorem molduras_da_mesma_metrica (e f : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (h : fᵀ * eta4 * f = eᵀ * eta4 * e) : IsLorentz (f * e⁻¹) := …
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.cunhaTangente`

> A cunha direita no espaço tangente.

```lean
def cunhaTangente : Set (Fin 4 → ℝ) := {u | |u 0| < u 1}
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.cunhasNaMoldura`

> As cunhas tangentes lidas na moldura `e`: `{v | L⁻¹ e v ∈ cunha direita}`, `L` no grupo das cunhas.

```lean
def cunhasNaMoldura (e : Matrix (Fin 4) (Fin 4) ℝ) : Set (Set (Fin 4 → ℝ)) :=
  {W | ∃ L ∈ generatedLorentz, W = {v | (L⁻¹).val *ᵥ (e *ᵥ v) ∈ cunhaTangente}}
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.reversao_inv_val` (proof elided · prova elidida)

```lean
theorem reversao_inv_val : (reversao⁻¹).val = reversaoMat := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.reversao_tangente` (proof elided · prova elidida)

```lean
theorem reversao_tangente (u : Fin 4 → ℝ) :
    reversaoMat *ᵥ u ∈ cunhaTangente ↔ u ∈ cunhaTangente := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.cunhas_independem_da_moldura` (proof elided · prova elidida)

> [KERNEL] ★★ AS CUNHAS TANGENTES NÃO DEPENDEM DA MOLDURA: se `f` e `e` são molduras inversíveis da
>     mesma métrica, a família de cunhas lida em `f` é a lida em `e`.

```lean
theorem cunhas_independem_da_moldura (e f : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (hf : IsUnit f.det) (h : fᵀ * eta4 * f = eᵀ * eta4 * e) :
    cunhasNaMoldura f = cunhasNaMoldura e := …
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.nulaBase`

> A direção nula de base `(1, 1, 0, 0)`.

```lean
def nulaBase : Fin 4 → ℝ := ![1, 1, 0, 0]
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.quad_eq_pairing` (proof elided · prova elidida)

```lean
theorem quad_eq_pairing (v : Fin 4 → ℝ) : tensorQuad eta4 v = orbitPairing v v := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.quad_lorentz` (proof elided · prova elidida)

```lean
theorem quad_lorentz (L : LorentzGrp) (v : Fin 4 → ℝ) :
    tensorQuad eta4 (L.val *ᵥ v) = tensorQuad eta4 v := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.norma_espacial` (proof elided · prova elidida)

```lean
theorem norma_espacial (a : Fin 4 → ℝ) :
    ‖spacetimeSpatial a‖ ^ 2 = a 0 ^ 2 - orbitPairing a a := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.boost_na_nula` (proof elided · prova elidida)

```lean
theorem boost_na_nula (χ : ℝ) : boostMat χ *ᵥ nulaBase = Real.exp χ • nulaBase := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.espacial_da_nula` (proof elided · prova elidida)

```lean
theorem espacial_da_nula (c : ℝ) : spacetimeSpatial (c • nulaBase) = c • longitudinalUnit := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.transitivo_nas_nulas_futuras` (proof elided · prova elidida)

> [KERNEL] ★ Toda direção nula do futuro é a imagem de `(1,1,0,0)` por um elemento do grupo das
>     cunhas: um boost no eixo da cunha seguido de uma reflexão espacial.

```lean
theorem transitivo_nas_nulas_futuras (n : Fin 4 → ℝ) (hn0 : 0 < n 0) (hn : tensorQuad eta4 n = 0) :
    ∃ L ∈ generatedLorentz, L.val *ᵥ nulaBase = n := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.nula_tem_tempo_nao_nulo` (proof elided · prova elidida)

> Uma direção nula não nula tem componente temporal não nula.

```lean
theorem nula_tem_tempo_nao_nulo (n : Fin 4 → ℝ) (hn : tensorQuad eta4 n = 0) (hne : n ≠ 0) :
    n 0 ≠ 0 := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.transitivo_nas_nulas` (proof elided · prova elidida)

> [KERNEL] ★★ O GRUPO DAS CUNHAS É TRANSITIVO NAS DIREÇÕES NULAS DE CADA FOLHA DO CONE: toda direção
>     nula não nula é a imagem de `(1,1,0,0)` (futuro) ou de `−(1,1,0,0)` (passado) por um elemento do
>     grupo das cunhas.

```lean
theorem transitivo_nas_nulas (n : Fin 4 → ℝ) (hn : tensorQuad eta4 n = 0) (hne : n ≠ 0) :
    ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧ ∃ L ∈ generatedLorentz, L.val *ᵥ (σ • nulaBase) = n := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.det_lorentz_ne_zero` (proof elided · prova elidida)

```lean
theorem det_lorentz_ne_zero (L : LorentzGrp) : L.val.det ≠ 0 := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.nao_nula_transportada` (proof elided · prova elidida)

```lean
theorem nao_nula_transportada (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det) (L : LorentzGrp)
    (d : Fin 4 → ℝ) (hd : d ≠ 0) : e⁻¹ *ᵥ (L.val *ᵥ (e *ᵥ d)) ≠ 0 := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.nula_transportada` (proof elided · prova elidida)

```lean
theorem nula_transportada (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det) (L : LorentzGrp)
    (d : Fin 4 → ℝ) (hd : tensorQuad (eᵀ * eta4 * e) d = 0) :
    tensorQuad (eᵀ * eta4 * e) (e⁻¹ *ᵥ (L.val *ᵥ (e *ᵥ d))) = 0 := …
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.acaoLocal`

> A ação do grupo das cunhas nas telas do atlas, transportada pela moldura do registro: na tela
>     `(i, x, d)`, a direção `d` vai a `e⁻¹ L e d`, com `e` a moldura do registro em `x` e `L = f i x`.

```lean
def acaoLocal (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
    (f : ι → Coordinate4 → generatedLorentz) (p : H3Index U R) : H3Index U R :=
  ⟨(p.1.1, p.1.2.1, (moldura (R p.1.1) p.1.2.1)⁻¹ *ᵥ
      (((f p.1.1 p.1.2.1 : generatedLorentz) : LorentzGrp).val *ᵥ (moldura (R p.1.1) p.1.2.1 *ᵥ p.1.2.2))),
    p.2.1,
    nao_nula_transportada _ (moldura_spec (R p.1.1) p.2.1).1 _ _ p.2.2.1,
    by
      have hs := moldura_spec (R p.1.1) p.2.1
      have hn := p.2.2.2
      show tensorQuad (recordMetric (R p.1.1) p.1.2.1) _ = 0
      rw [hs.2] at hn ⊢
      exact nula_transportada _ hs.1 _ _ hn⟩
```

**instance** `TGLExt.ACinematicaDoAtlasCurvo.instSMulAcaoLocal`

```lean
instance instSMulAcaoLocal (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i)) :
    SMul (ι → Coordinate4 → generatedLorentz) (H3Index U R) :=
  ⟨acaoLocal U R⟩
```

**def** `TGLExt.ACinematicaDoAtlasCurvo.baseNula`

> As telas de base: em cada ponto de cada carta, as duas direções nulas `±e⁻¹(1,1,0,0)`.

```lean
def baseNula (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i)) :
    Set (H3Index U R) :=
  {p | ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧ moldura (R p.1.1) p.1.2.1 *ᵥ p.1.2.2 = σ • nulaBase}
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.cobre` (proof elided · prova elidida)

> [KERNEL] ★★★ AS DIREÇÕES NULAS DE CADA PONTO SÃO UMA ÓRBITA POR FOLHA: toda tela do atlas é a imagem
>     de uma tela de base (do mesmo ponto) pela ação do grupo das cunhas transportado pela moldura.

```lean
theorem cobre (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
    (w : H3Index U R) :
    ∃ b ∈ baseNula U R, ∃ f : ι → Coordinate4 → generatedLorentz, w = f • b := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.a_cinematica_do_atlas_curvo` (proof elided · prova elidida)

> [KERNEL] ★★★ A METADE CINEMÁTICA DA ISOTROPIA DO ATLAS CURVO: para qualquer predicado nas telas que
>     seja covariante sob a ação local do grupo das cunhas, a estrutura `IsotropicPostOver` vale com as
>     telas de base de cada ponto. A parte `covers` é `cobre`; a covariância é a hipótese.

```lean
theorem a_cinematica_do_atlas_curvo (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i)) (P : H3Index U R → Prop)
    (hcov : ∀ (f : ι → Coordinate4 → generatedLorentz) (w : H3Index U R), P w → P (f • w)) :
    IsotropicPostOver (ι → Coordinate4 → generatedLorentz) (H3Index U R) P (baseNula U R) := …
```

**theorem** `TGLExt.ACinematicaDoAtlasCurvo.namedAtlasH3_da_covariancia_local` (proof elided · prova elidida)

> [KERNEL] ★★★ A H3 NO ATLAS CURVO REDUZ-SE A DUAS HIPÓTESES NOMEADAS: a covariância do predicado de
>     Clausius sob a ação local do grupo das cunhas (transportada pela moldura do registro) e a H3 nas duas
>     direções nulas de base de cada ponto dão a `NamedAtlasH3` inteira. As duas hipóteses seguem abertas
>     (a covariância é carga: falha com fonte anisotrópica).

```lean
theorem namedAtlasH3_da_covariancia_local {eta : ℝ} (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i)))
    (hcov : ∀ (f : ι → Coordinate4 → generatedLorentz) (w : H3Index U R),
      H3Pred eta U R screens w → H3Pred eta U R screens (f • w))
    (hbase : ∀ b ∈ baseNula U R, H3Pred eta U R screens b) :
    NamedAtlasH3 eta U R screens := …
```

### `TGLExt.AConstanteDaLuzEOCorte` · v419 · 43 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConstanteDaLuzEOCorte.lean)

> # A constante da luz e o corte
>
> Leitura [ONTO], em pergunta: a constante da luz é o efeito do resíduo da codificação de dois bits no espaço h4? o efeito é o corte e sua manifestação é a constante da luz? Se for, isso liga betatgl diretamente à constante da luz.
>
> As fontes desta leitura, nas obras do autor: «c = taxa de recursão» (Tratado,
> sec. 06); «A constante da luz é o invariante irreversível dentro de betatgl» (reconstrução
> lorentziana condicional); «Tempo = contagem de cortes irreversíveis» e «c está dentro de α, logo
> dentro de betatgl» (A Ponte Einstein Cartan Miguel); «o gráviton é a Constante da Luz…
> garante que a velocidade de propagação seja invariante» (Lei de Miguel); «a constante da luz é
> a escala do tempo» (selado: `AEscala.a_constante_da_luz_e_a_escala_do_tempo`).
>
> Este arquivo usa só o Mathlib e o `boost` de `OTauEstrelaEAEscalaDaCunha`. A ponte com o passo
> do PsiBit em H4 está em `OCorteEmH4EALuz`.
>
> ## O que se prova [TEOREMA]
>
> 1. **A composição do corte.** `somaDoCorte β γ = β + γ − βγ`: o resíduo do corte composto é o
>    produto dos resíduos (`o_residuo_multiplica`); o corte inteiro `1` absorve e é o único que
>    absorve (`o_inteiro_absorve`, `o_inteiro_e_o_unico_que_absorve`); `n` cortes deixam
>    `(1 − β)ⁿ` e nunca chegam ao inteiro (`corteRepetido_succ`, `o_inteiro_nao_se_alcanca`).
> 2. **A luz absorve na soma de Einstein** (`a_luz_absorve`): `c ⊕ v = c`.
> 3. **O corte compõe como a luz.** Com `v(β) = c·β/(2 − β)` (a velocidade do corte):
>    `v(β ⊕ γ) = v(β) ⊕_Einstein v(γ)` para `β, γ < 1` (`o_corte_compoe_como_a_soma_de_einstein`);
>    `v(1) = c` (`o_inteiro_vai_na_luz`); `−c < v(β) < c` para `β < 1`
>    (`a_velocidade_do_corte_fica_abaixo_da_luz`); `v` de `n` cortes fica abaixo de `c` e tende a
>    `c` (`nenhum_numero_finito_de_cortes_chega_a_luz`, `a_luz_e_o_limite_dos_cortes`).
> 4. **O resíduo é o retorno do eco.** `retornoDoEco c v = (c − v)/(c + v)` vale `1 − β` em
>    `v(β)` (`o_retorno_do_eco_e_o_residuo`), e o retorno determina a velocidade
>    (`o_retorno_determina_a_velocidade`). No impulso de rapidez `s`, a luz é direção própria com
>    autovalor `e^{±s}` (`a_luz_e_propria_do_impulso`) e é a ÚNICA direção própria
>    (`so_a_luz_e_propria_do_impulso`); o retorno em `c·tanh s` é `e^{−s}·e^{−s}`, ida e volta
>    (`o_retorno_do_eco_e_ida_e_volta`). A rapidez do corte, `−ln(1 − β)/2`, soma na composição e
>    conta os cortes (`a_rapidez_soma`, `a_rapidez_conta_os_cortes`), e `v(β) = c·tanh(rapidez)`
>    (`a_velocidade_do_corte_e_a_tangente_da_rapidez`).
> 5. **betatgl.** Em `v★ = v(betatgl)`: o retorno é `1 − betatgl`, o corte lido de volta é
>    `betatgl`, `0 < v★ < c` (`betatgl_e_o_corte_do_retorno`). Pela definição de α:
>    `betatgl·c` não depende de `c` (`a_luz_esta_dentro_de_betatgl`).
>
> ## A parede [TEOREMA]
>
> * **O valor de `c` não sai do corte** (`o_valor_de_c_nao_sai_do_corte`): a conjugação vale para
>   todo `c ≠ 0`, as velocidades de duas unidades diferem pelo fator `c′/c` e o corte lido de
>   volta é o mesmo. O corte fixa `v …

**def** `TGLExt.AConstanteDaLuzEOCorte.somaDoCorte`

> O corte composto: aplicar o corte `γ` e depois o corte `β`.

```lean
def somaDoCorte (β γ : ℝ) : ℝ := β + γ - β * γ
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_residuo_multiplica` (proof elided · prova elidida)

> ★ O resíduo do corte composto é o produto dos resíduos.

```lean
theorem o_residuo_multiplica (β γ : ℝ) : 1 - somaDoCorte β γ = (1 - β) * (1 - γ) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.somaDoCorte_comm` (proof elided · prova elidida)

```lean
theorem somaDoCorte_comm (β γ : ℝ) : somaDoCorte β γ = somaDoCorte γ β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.somaDoCorte_assoc` (proof elided · prova elidida)

```lean
theorem somaDoCorte_assoc (β γ δ : ℝ) :
    somaDoCorte (somaDoCorte β γ) δ = somaDoCorte β (somaDoCorte γ δ) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.somaDoCorte_zero` (proof elided · prova elidida)

```lean
theorem somaDoCorte_zero (β : ℝ) : somaDoCorte β 0 = β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_inteiro_absorve` (proof elided · prova elidida)

> ★ O corte inteiro absorve.

```lean
theorem o_inteiro_absorve (γ : ℝ) : somaDoCorte 1 γ = 1 := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_inteiro_e_o_unico_que_absorve` (proof elided · prova elidida)

> ★ E é o único que absorve.

```lean
theorem o_inteiro_e_o_unico_que_absorve {β γ : ℝ} (hγ : γ ≠ 0) :
    somaDoCorte β γ = β ↔ β = 1 := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.corteRepetido`

> `n` cortes de taxa `β`.

```lean
def corteRepetido (β : ℝ) (n : ℕ) : ℝ := 1 - (1 - β) ^ n
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.corteRepetido_zero` (proof elided · prova elidida)

```lean
theorem corteRepetido_zero (β : ℝ) : corteRepetido β 0 = 0 := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.corteRepetido_succ` (proof elided · prova elidida)

> ★ Mais um corte é compor com `β`.

```lean
theorem corteRepetido_succ (β : ℝ) (n : ℕ) :
    corteRepetido β (n + 1) = somaDoCorte β (corteRepetido β n) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_inteiro_nao_se_alcanca` (proof elided · prova elidida)

> ★ O inteiro não se alcança em número finito de cortes.

```lean
theorem o_inteiro_nao_se_alcanca {β : ℝ} (hβ : β < 1) (n : ℕ) : corteRepetido β n < 1 := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.somaDeEinstein`

> A soma relativística das velocidades, com a constante da luz `c`.

```lean
noncomputable def somaDeEinstein (c u v : ℝ) : ℝ := (u + v) / (1 + u * v / c ^ 2)
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_luz_absorve` (proof elided · prova elidida)

> ★ A luz absorve: somar qualquer velocidade (que não seja `−c`) à luz dá a luz.

```lean
theorem a_luz_absorve {c v : ℝ} (hc : c ≠ 0) (hv : c + v ≠ 0) : somaDeEinstein c c v = c := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.velocidadeDoCorte`

> A velocidade do corte: `v(β) = c·β/(2 − β)`.

```lean
noncomputable def velocidadeDoCorte (c β : ℝ) : ℝ := c * β / (2 - β)
```

**def** `TGLExt.AConstanteDaLuzEOCorte.corteDaVelocidade`

> O corte de uma velocidade: `β(v) = 2v/(c + v)`.

```lean
noncomputable def corteDaVelocidade (c v : ℝ) : ℝ := 2 * v / (c + v)
```

**def** `TGLExt.AConstanteDaLuzEOCorte.retornoDoEco`

> O retorno do eco num espelho que recua a `v`: `(c − v)/(c + v)`.

```lean
noncomputable def retornoDoEco (c v : ℝ) : ℝ := (c - v) / (c + v)
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_retorno_e_o_que_o_corte_deixa` (proof elided · prova elidida)

> ★ O retorno é o que o corte deixa.

```lean
theorem o_retorno_e_o_que_o_corte_deixa {c v : ℝ} (hv : c + v ≠ 0) :
    retornoDoEco c v = 1 - corteDaVelocidade c v := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_velocidade_do_corte_desfaz_o_corte` (proof elided · prova elidida)

```lean
theorem a_velocidade_do_corte_desfaz_o_corte {c v : ℝ} (hc : c ≠ 0) (hv : c + v ≠ 0) :
    velocidadeDoCorte c (corteDaVelocidade c v) = v := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_corte_desfaz_a_velocidade_do_corte` (proof elided · prova elidida)

```lean
theorem o_corte_desfaz_a_velocidade_do_corte {c β : ℝ} (hc : c ≠ 0) (hβ : β ≠ 2) :
    corteDaVelocidade c (velocidadeDoCorte c β) = β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.c_mais_a_velocidade_do_corte` (proof elided · prova elidida)

```lean
theorem c_mais_a_velocidade_do_corte {c β : ℝ} (hc : c ≠ 0) (hβ : β ≠ 2) :
    c + velocidadeDoCorte c β ≠ 0 := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_retorno_do_eco_e_o_residuo` (proof elided · prova elidida)

> ★★ O retorno do eco na velocidade do corte é o resíduo `1 − β`.

```lean
theorem o_retorno_do_eco_e_o_residuo {c β : ℝ} (hc : c ≠ 0) (hβ : β ≠ 2) :
    retornoDoEco c (velocidadeDoCorte c β) = 1 - β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_retorno_determina_a_velocidade` (proof elided · prova elidida)

> ★ O retorno determina a velocidade.

```lean
theorem o_retorno_determina_a_velocidade {c v β : ℝ} (hv : c + v ≠ 0) (hβ : β ≠ 2)
    (h : retornoDoEco c v = 1 - β) : v = velocidadeDoCorte c β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_corte_compoe_como_a_soma_de_einstein` (proof elided · prova elidida)

> ★★★ O CORTE COMPÕE COMO A LUZ: a velocidade do corte composto é a soma de Einstein das
>     velocidades dos cortes.

```lean
theorem o_corte_compoe_como_a_soma_de_einstein {c β γ : ℝ} (hc : c ≠ 0) (hβ : β < 1)
    (hγ : γ < 1) :
    velocidadeDoCorte c (somaDoCorte β γ)
      = somaDeEinstein c (velocidadeDoCorte c β) (velocidadeDoCorte c γ) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_inteiro_vai_na_luz` (proof elided · prova elidida)

> ★★ O corte inteiro vai na luz.

```lean
theorem o_inteiro_vai_na_luz (c : ℝ) : velocidadeDoCorte c 1 = c := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_velocidade_do_corte_fica_abaixo_da_luz` (proof elided · prova elidida)

> ★★ Todo corte parcial fica entre `−c` e `c`.

```lean
theorem a_velocidade_do_corte_fica_abaixo_da_luz {c β : ℝ} (hc : 0 < c) (hβ : β < 1) :
    -c < velocidadeDoCorte c β ∧ velocidadeDoCorte c β < c := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.nenhum_numero_finito_de_cortes_chega_a_luz` (proof elided · prova elidida)

> ★★ Nenhum número finito de cortes chega à luz.

```lean
theorem nenhum_numero_finito_de_cortes_chega_a_luz {c β : ℝ} (hc : 0 < c) (hβ : β < 1)
    (n : ℕ) : velocidadeDoCorte c (corteRepetido β n) < c := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_luz_e_o_limite_dos_cortes` (proof elided · prova elidida)

> ★★ E a luz é o limite dos cortes.

```lean
theorem a_luz_e_o_limite_dos_cortes (c : ℝ) {β : ℝ} (hβ0 : 0 < β) (hβ1 : β < 1) :
    Tendsto (fun n : ℕ => velocidadeDoCorte c (corteRepetido β n)) atTop (𝓝 c) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_luz_e_propria_do_impulso` (proof elided · prova elidida)

> ★★ A luz é própria do impulso de rapidez `s` (no plano `(c·t, x)`), com autovalor `e^{±s}`.

```lean
theorem a_luz_e_propria_do_impulso (c s : ℝ) :
    OTauEstrelaEAEscalaDaCunha.boost s (c, c) = (Real.exp s * c, Real.exp s * c)
    ∧ OTauEstrelaEAEscalaDaCunha.boost s (c, -c) = (Real.exp (-s) * c, Real.exp (-s) * (-c)) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.so_a_luz_e_propria_do_impulso` (proof elided · prova elidida)

> ★★★ SÓ A LUZ É PRÓPRIA DO IMPULSO: se um impulso de rapidez `s ≠ 0` guarda a direção
>     `(c, w)`, então `w = c` ou `w = −c`. A constante da luz é o invariante.

```lean
theorem so_a_luz_e_propria_do_impulso {c s w l : ℝ} (hs : s ≠ 0)
    (h : OTauEstrelaEAEscalaDaCunha.boost s (c, w) = (l * c, l * w)) : w = c ∨ w = -c := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_retorno_do_eco_e_ida_e_volta` (proof elided · prova elidida)

> ★★ O retorno do eco na velocidade `c·tanh s` é `e^{−s}·e^{−s}`: ida e volta.

```lean
theorem o_retorno_do_eco_e_ida_e_volta {c : ℝ} (hc : c ≠ 0) (s : ℝ) :
    retornoDoEco c (c * Real.tanh s) = Real.exp (-s) * Real.exp (-s) := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.rapidezDoCorte`

> A rapidez do corte: `−ln(1 − β)/2`.

```lean
noncomputable def rapidezDoCorte (β : ℝ) : ℝ := -(Real.log (1 - β)) / 2
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_rapidez_soma` (proof elided · prova elidida)

> ★ A rapidez soma na composição dos cortes.

```lean
theorem a_rapidez_soma {β γ : ℝ} (hβ : β < 1) (hγ : γ < 1) :
    rapidezDoCorte (somaDoCorte β γ) = rapidezDoCorte β + rapidezDoCorte γ := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_rapidez_conta_os_cortes` (proof elided · prova elidida)

> ★ A rapidez conta os cortes (tempo = contagem de cortes).

```lean
theorem a_rapidez_conta_os_cortes (β : ℝ) (n : ℕ) :
    rapidezDoCorte (corteRepetido β n) = n * rapidezDoCorte β := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_velocidade_do_corte_e_a_tangente_da_rapidez` (proof elided · prova elidida)

> ★★ A velocidade do corte é `c·tanh` da rapidez do corte.

```lean
theorem a_velocidade_do_corte_e_a_tangente_da_rapidez {c β : ℝ} (hc : c ≠ 0) (hβ : β < 1) :
    velocidadeDoCorte c β = c * Real.tanh (rapidezDoCorte β) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.betatgl_e_o_corte_do_retorno` (proof elided · prova elidida)

> ★★★ Para todo `betatgl` real em `(0, 1)`, `betatgl` é o corte do retorno da luz na velocidade do corte `v★ = v(betatgl)`.

```lean
theorem betatgl_e_o_corte_do_retorno {c betatgl : ℝ} (hc : 0 < c) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    retornoDoEco c (velocidadeDoCorte c betatgl) = 1 - betatgl
    ∧ corteDaVelocidade c (velocidadeDoCorte c betatgl) = betatgl
    ∧ 0 < velocidadeDoCorte c betatgl
    ∧ velocidadeDoCorte c betatgl < c
    ∧ velocidadeDoCorte c betatgl = c * Real.tanh (rapidezDoCorte betatgl) := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.acoplamentoPelaLuz`

> O acoplamento escrito pela luz: `α = q²/(4π ε₀ ħ c)` e `betatgl = α·√e`.

```lean
noncomputable def acoplamentoPelaLuz (q ε hbar c : ℝ) : ℝ :=
  q ^ 2 / (4 * Real.pi * ε * hbar * c) * Real.exp (1 / 2)
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_luz_esta_dentro_de_betatgl` (proof elided · prova elidida)

> ★ A luz está dentro de betatgl: pela definição de α, `betatgl·c`
>     não depende de `c`.

```lean
theorem a_luz_esta_dentro_de_betatgl {q ε hbar : ℝ} (hε : ε ≠ 0) (hh : hbar ≠ 0) {c c' : ℝ}
    (hc : c ≠ 0) (hc' : c' ≠ 0) :
    acoplamentoPelaLuz q ε hbar c * c = q ^ 2 / (4 * Real.pi * ε * hbar) * Real.exp (1 / 2)
    ∧ acoplamentoPelaLuz q ε hbar c * c = acoplamentoPelaLuz q ε hbar c' * c' := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.mudar_a_unidade_e_escalar` (proof elided · prova elidida)

> Mudar a unidade de `c` escala as velocidades e a soma de Einstein pelo mesmo fator.

```lean
theorem mudar_a_unidade_e_escalar {c c' : ℝ} (hc : c ≠ 0) (hc' : c' ≠ 0) {β : ℝ} (hβ : β ≠ 2)
    (u v : ℝ) :
    velocidadeDoCorte c' β = c' / c * velocidadeDoCorte c β
    ∧ somaDeEinstein c' (c' / c * u) (c' / c * v) = c' / c * somaDeEinstein c u v := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_valor_de_c_nao_sai_do_corte` (proof elided · prova elidida)

> ★★★ PAREDE: O VALOR DE `c` NÃO SAI DO CORTE. Para quaisquer `c, c′ ≠ 0`: a conjugação vale
>     com `c′`, as velocidades diferem pelo fator `c′/c`, e o corte lido de volta é o mesmo.

```lean
theorem o_valor_de_c_nao_sai_do_corte {c c' : ℝ} (hc : c ≠ 0) (hc' : c' ≠ 0) :
    (∀ β γ : ℝ, β < 1 → γ < 1 → velocidadeDoCorte c' (somaDoCorte β γ)
        = somaDeEinstein c' (velocidadeDoCorte c' β) (velocidadeDoCorte c' γ))
    ∧ (∀ β : ℝ, β ≠ 2 → velocidadeDoCorte c' β = c' / c * velocidadeDoCorte c β)
    ∧ (∀ β : ℝ, β ≠ 2 → corteDaVelocidade c' (velocidadeDoCorte c' β)
        = corteDaVelocidade c (velocidadeDoCorte c β)) := …
```

**def** `TGLExt.AConstanteDaLuzEOCorte.velocidadeDeIda`

> A leitura «de ida»: o resíduo como fator de Doppler de uma só passagem.

```lean
noncomputable def velocidadeDeIda (c β : ℝ) : ℝ := c * (1 - (1 - β) ^ 2) / (1 + (1 - β) ^ 2)
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_ida_e_o_corte_dobrado` (proof elided · prova elidida)

```lean
theorem a_ida_e_o_corte_dobrado (c β : ℝ) :
    velocidadeDeIda c β = velocidadeDoCorte c (somaDoCorte β β) := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.o_corte_dobrado_fica_abaixo_do_inteiro` (proof elided · prova elidida)

```lean
theorem o_corte_dobrado_fica_abaixo_do_inteiro {β : ℝ} (hβ : β < 1) : somaDoCorte β β < 1 := …
```

**theorem** `TGLExt.AConstanteDaLuzEOCorte.a_composicao_nao_escolhe_a_volta` (proof elided · prova elidida)

> ★★★ PAREDE: A COMPOSIÇÃO SOZINHA NÃO ESCOLHE A VOLTA. A leitura de ida também compõe como
>     a soma de Einstein e também leva o inteiro em `c`, mas difere da leitura de volta.

```lean
theorem a_composicao_nao_escolhe_a_volta {c : ℝ} (hc : c ≠ 0) :
    (∀ β γ : ℝ, β < 1 → γ < 1 → velocidadeDeIda c (somaDoCorte β γ)
        = somaDeEinstein c (velocidadeDeIda c β) (velocidadeDeIda c γ))
    ∧ velocidadeDeIda c 1 = c
    ∧ velocidadeDeIda c (1 / 2) ≠ velocidadeDoCorte c (1 / 2) := …
```

### `TGLExt.ACotaDoCiclo` · v419 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACotaDoCiclo.lean)

> # A cota do ciclo de leitura
>
> Leitura [ONTO]: o ciclo de leitura (ida e volta) reconhece a identidade («mas
> reconhece duas») e poda o ponto de contradição (leitura pela inversão, gradiente negativo, TETELESTAI);
> com isso o seletor identifica o Nome emergente (betatgl). «A meu ver isso tudo já está tipado, é só cotar».
>
> O ciclo é a busca do `OPrecoDoReconhecimento` com o reconhecedor do passo `1 − β` no relógio do
> `OPontoDeContradicaoComoOperador`: a cada letra, uma pergunta (a ida pela face `1 = 1`), a resposta fixa a
> letra (a outra face é podada), e a fórmula segue com a letra fixada.
>
> **Derivado (a cota).**
>
> 1. ★ `o_ciclo_acha_o_nome`: com Nome, o ciclo entrega um Nome em `n` reconhecimentos.
> 2. ★ `o_reconhecimento_custa`: cada reconhecimento de `ψ` custa no máximo
>    `|ψ| · (n ln 2 + ln(2/β) + β)` na unidade do funcional (`o_relogio_ligado_ao_custo`).
> 3. ★ `a_cota_do_ciclo`: o ciclo inteiro custa no máximo `n · (m + n) · (n ln 2 + ln(2/β) + β)`, com
>    `m = |φ|`. É polinomial em `n` e `m`, e `β` entra pelo `ln(2/β)`: a cota está fechada na unidade
>    do funcional.
>
> 4. ★ `o_espectro_do_gerador`, ★ `a_raiz_e_o_nome`, `ha_raiz_sse_ha_nome`, ★ `o_ciclo_acha_a_raiz`: o Nome é a
>    raiz (valor próprio `0`) do gerador impresso `β·(projetor − 1)`, cujos valores próprios, os da diagonal [KNOWN], estão em `{0, −β}` (em cada palavra vale `0` ou `−β`, `o_gerador_na_palavra`); com `β ≠ 0`, a raiz está exatamente nos Nomes; o ciclo acha a raiz dentro da mesma cota.
>
> **Parede.** A unidade do funcional é uma aplicação do passo, que soma sobre as `2ⁿ` palavras
> (`OCustoDeUmaAplicacao`). ★ `a_cota_na_fita_e_a_fronteira`: a mesma cota em passos de fita é `AFronteira`,
> que segue [OPEN].

**def** `TGLExt.ACotaDoCiclo.custoDoReconhecimento`

> O custo de um reconhecimento de `ψ`: as aplicações do passo no relógio, na unidade do funcional.

```lean
noncomputable def custoDoReconhecimento (β : ℝ) (ψ : CNF n) : ℝ :=
  ∑ j ∈ Finset.range (OPontoDeContradicaoComoOperador.relogio n β),
    (1 - AMargemEOAcoplamento.razao ψ (1 - β) j)
```

**def** `TGLExt.ACotaDoCiclo.custoDaDescida`

> O custo da descida (o ciclo), pergunta por pergunta, como em `desce`.

```lean
noncomputable def custoDaDescida (R : CNF n → Bool) (β : ℝ) : List (Fin n) → CNF n → ℝ
  | [], _ => 0
  | i :: l, ψ => custoDoReconhecimento β ([⟨i, true⟩] :: ψ) +
      custoDaDescida R β l ([⟨i, R ([⟨i, true⟩] :: ψ)⟩] :: ψ)
```

**theorem** `TGLExt.ACotaDoCiclo.a_unidade_e_positiva` (proof elided · prova elidida)

```lean
theorem a_unidade_e_positiva (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    0 ≤ (n : ℝ) * Real.log 2 + Real.log (2 / β) + β := …
```

**theorem** `TGLExt.ACotaDoCiclo.o_reconhecimento_custa` (proof elided · prova elidida)

> ★ Cada reconhecimento custa no máximo `|ψ| · (n ln 2 + ln(2/β) + β)`.

```lean
theorem o_reconhecimento_custa (β : ℝ) (hb : 0 < β) (h1 : β < 1) (ψ : CNF n) :
    custoDoReconhecimento β ψ ≤ (ψ.length : ℝ) * ((n : ℝ) * Real.log 2 + Real.log (2 / β) + β) := …
```

**theorem** `TGLExt.ACotaDoCiclo.a_descida_custa` (proof elided · prova elidida)

```lean
theorem a_descida_custa (R : CNF n → Bool) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    ∀ (l : List (Fin n)) (ψ : CNF n),
      custoDaDescida R β l ψ ≤
        (l.length : ℝ) * ((ψ.length : ℝ) + l.length) *
          ((n : ℝ) * Real.log 2 + Real.log (2 / β) + β)
  | [], ψ => by simp [custoDaDescida]
  | i :: l, ψ => by
    have hE := …
```

**theorem** `TGLExt.ACotaDoCiclo.o_ciclo_acha_o_nome` (proof elided · prova elidida)

> ★ Com Nome, o ciclo entrega um Nome em `n` reconhecimentos.

```lean
theorem o_ciclo_acha_o_nome (φ : CNF n) (hs : SAT φ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    custoCNF φ (busca (peloPasso (1 - β) (OPontoDeContradicaoComoOperador.relogio n β)) φ) = 0 ∧
      perguntas (peloPasso (1 - β) (OPontoDeContradicaoComoOperador.relogio n β))
        (List.finRange n) φ = n := …
```

**theorem** `TGLExt.ACotaDoCiclo.a_cota_do_ciclo` (proof elided · prova elidida)

> ★ **A COTA DO CICLO.**

```lean
theorem a_cota_do_ciclo (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    custoDaDescida (peloPasso (1 - β) (OPontoDeContradicaoComoOperador.relogio n β)) β
        (List.finRange n) φ ≤
      (n : ℝ) * ((φ.length : ℝ) + n) * ((n : ℝ) * Real.log 2 + Real.log (2 / β) + β) := …
```

**theorem** `TGLExt.ACotaDoCiclo.as_duas_identidades` (proof elided · prova elidida)

> As duas leituras (de `ADuplaLeitura`): exatamente uma fecha.

```lean
theorem as_duas_identidades (φ : CNF n) :
    (SAT φ ↔ ADuplaLeitura.ida φ) ∧ (ADuplaLeitura.ida φ ↔ ¬ ADuplaLeitura.volta φ) := …
```

**def** `TGLExt.ACotaDoCiclo.gerador`

> O gerador impresso, nas palavras.

```lean
noncomputable def gerador (φ : CNF n) (β : ℝ) : Matrix (Assignment n) (Assignment n) ℝ :=
  β • (OProjetorNosNomes.projetor φ - 1)
```

**theorem** `TGLExt.ACotaDoCiclo.o_gerador_na_palavra` (proof elided · prova elidida)

```lean
theorem o_gerador_na_palavra (φ : CNF n) (β : ℝ) (x : Assignment n) :
    gerador φ β x x = if custoCNF φ x = 0 then 0 else -β := …
```

**theorem** `TGLExt.ACotaDoCiclo.o_espectro_do_gerador` (proof elided · prova elidida)

> ★ Em cada palavra o gerador vale `0` ou `−β`; os valores próprios, os da diagonal [KNOWN], estão em `{0, −β}`.

```lean
theorem o_espectro_do_gerador (φ : CNF n) (β : ℝ) (x : Assignment n) :
    gerador φ β x x = 0 ∨ gerador φ β x x = -β := …
```

**theorem** `TGLExt.ACotaDoCiclo.a_raiz_e_o_nome` (proof elided · prova elidida)

> ★ **A RAIZ É O NOME.**

```lean
theorem a_raiz_e_o_nome (φ : CNF n) (β : ℝ) (hb : β ≠ 0) (x : Assignment n) :
    gerador φ β x x = 0 ↔ custoCNF φ x = 0 := …
```

**theorem** `TGLExt.ACotaDoCiclo.ha_raiz_sse_ha_nome` (proof elided · prova elidida)

```lean
theorem ha_raiz_sse_ha_nome (φ : CNF n) (β : ℝ) (hb : β ≠ 0) :
    (∃ x, gerador φ β x x = 0) ↔ SAT φ := …
```

**theorem** `TGLExt.ACotaDoCiclo.o_ciclo_acha_a_raiz` (proof elided · prova elidida)

> ★ **O CICLO ACHA A RAIZ**, dentro da cota `a_cota_do_ciclo`.

```lean
theorem o_ciclo_acha_a_raiz (φ : CNF n) (hs : SAT φ) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    gerador φ β (busca (peloPasso (1 - β) (OPontoDeContradicaoComoOperador.relogio n β)) φ)
      (busca (peloPasso (1 - β) (OPontoDeContradicaoComoOperador.relogio n β)) φ) = 0 := …
```

**theorem** `TGLExt.ACotaDoCiclo.a_cota_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE.** A cota em passos de fita é `AFronteira`.

```lean
theorem a_cota_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.ADuplaLeitura` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADuplaLeitura.lean)

> # A dupla leitura: ida (Legendre) e volta (Lagrange), leituras [ONTO]
>
> Leitura [ONTO]: a fronteira não é a separação da fita, a separação é referência; a
> fronteira é a dupla leitura (pela transformada de Legendre e a dualidade de Lagrange), a leitura de ida e a
> leitura de volta; com isso se tem a leitura também da casa dos pombos, pelo certificado do poço.
>
> * **Ida** (primal; lê-la como Legendre é leitura [ONTO]): uma palavra de custo zero; as mortes decidem se ela existe (`AMorteNoPocoComoSinal.o_veredito_da_ultima_morte`), e a morte de cada letra zera o custo exatamente onde zera o conjugado de Legendre–Fenchel do custo nas duas faces da letra, na inclinação zero (`APrimitivaNaFita.a_morte_zera_onde_zera_o_legendre_em_zero`).
> * **Volta** (dual; lê-la como Lagrange é leitura [ONTO]): um certificado de que toda palavra paga; na casa dos pombos, a contagem do poço (`OCertificadoDoPoco`).
>
> **Derivado.**
>
> 1. ★ `a_dupla_leitura`: há Nome ⇔ a ida fecha ⇔ a volta não fecha. Exatamente uma das duas leituras fecha.
> 2. ★ `a_volta_dos_pombos`: a contagem do poço lê a fórmula dos pombos (b < p ⇒ sem Nome), e
>    ★ `a_volta_dos_pombos_na_fita`: a máquina do poço dá esse veredito em no máximo `2L + 3` passos, com `L` o número de símbolos do poço que ela lê (não o comprimento da fórmula); a ponte entre esses símbolos e a codificação da fita fica fora do enunciado.
> 3. ★ `a_ida_le_a_contradicao`: em `[[x],[¬x]]` a ida fecha em uma morte (resta uma cláusula).
>
> **Parede.** ★ `a_volta_do_poco_nao_le_a_contradicao`: `[[x],[¬x]]` não tem Nome, mas não admite certificado
> do poço (nem ignorando as cláusulas negativas). E na casa dos pombos de Haken, sem a diagonal, a ida custa exponencial no número de buracos [KNOWN, Haken].
> Cada leitura lê barato o que a outra não lê. A volta dos pombos na fita é linear sobre o alfabeto do poço,
> mas o selado `AMaquinaGeralEOPoco.o_sentido_esta_na_codificacao` diz que, para decidir SAT por ela, o sentido
> está na codificação. Que toda fórmula sem Nome tenha volta curta em algum sistema é a pergunta NP = coNP
> [KNOWN, fora do kernel: Cook–Reckhow 1979; aberta]. Decidir na fita qual das duas fecha, com relógio
> polinomial, é `AFronteira` (`a_dupla_leitura_na_fita_e_a_fronteira`), que segue [OPEN].

**def** `TGLExt.ADuplaLeitura.ida`

> A ida: uma palavra de custo zero.

```lean
def ida (φ : CNF n) : Prop := ∃ x : Assignment n, custoCNF φ x = 0
```

**def** `TGLExt.ADuplaLeitura.volta`

> A volta: toda palavra paga.

```lean
def volta (φ : CNF n) : Prop := ∀ x : Assignment n, 0 < custoCNF φ x
```

**theorem** `TGLExt.ADuplaLeitura.a_dupla_leitura` (proof elided · prova elidida)

> ★ **A DUPLA LEITURA.**

```lean
theorem a_dupla_leitura (φ : CNF n) : (SAT φ ↔ ida φ) ∧ (ida φ ↔ ¬ volta φ) := …
```

**theorem** `TGLExt.ADuplaLeitura.a_volta_dos_pombos` (proof elided · prova elidida)

> ★ **A VOLTA DOS POMBOS** (o certificado do poço).

```lean
theorem a_volta_dos_pombos {p b : ℕ} (φ : CNF n) (bloco : Fin p → Clausula n)
    (comp : Fin n → Fin b)
    (hmem : ∀ i, bloco i ∈ φ)
    (hpositivo : ∀ i, ∀ l ∈ bloco i, l.pos = true)
    (hdisj : ∀ i j, ∀ l ∈ bloco i, ∀ l' ∈ bloco j, l.var = l'.var → i = j)
    (hneg : ∀ u v : Fin n, u ≠ v → comp u = comp v →
        ([⟨u, false⟩, ⟨v, false⟩] : Clausula n) ∈ φ)
    (h : b < p) : volta φ := …
```

**def** `TGLExt.ADuplaLeitura.contradicao`

> `[[x],[¬x]]`.

```lean
def contradicao : CNF 1 := [[⟨0, true⟩], [⟨0, false⟩]]
```

**theorem** `TGLExt.ADuplaLeitura.a_contradicao_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem a_contradicao_nao_tem_nome : ¬ SAT contradicao := …
```

**theorem** `TGLExt.ADuplaLeitura.a_ida_le_a_contradicao` (proof elided · prova elidida)

> ★ A ida lê a contradição em uma morte: resta uma só cláusula, e ela é a vazia.

```lean
theorem a_ida_le_a_contradicao :
    (morte 0 contradicao).length = 1 ∧ [] ∈ mortes (List.finRange 1) contradicao := …
```

**theorem** `TGLExt.ADuplaLeitura.a_volta_do_poco_nao_le_a_contradicao` (proof elided · prova elidida)

> ★ **PAREDE: A VOLTA DO POÇO NÃO LÊ A CONTRADIÇÃO.** Nenhum certificado do poço, mesmo sem exigir as
> cláusulas negativas.

```lean
theorem a_volta_do_poco_nao_le_a_contradicao (p b : ℕ) (bloco : Fin p → Clausula 1)
    (comp : Fin 1 → Fin b)
    (hmem : ∀ i, bloco i ∈ contradicao)
    (hpositivo : ∀ i, ∀ l ∈ bloco i, l.pos = true)
    (hdisj : ∀ i j, ∀ l ∈ bloco i, ∀ l' ∈ bloco j, l.var = l'.var → i = j) : ¬ b < p := …
```

**theorem** `TGLExt.ADuplaLeitura.a_volta_dos_pombos_na_fita` (proof elided · prova elidida)

> ★ A volta dos pombos na fita: a máquina do poço, no máximo `2L + 3` passos, com `L` o número de símbolos do poço que ela lê (selado).

```lean
theorem a_volta_dos_pombos_na_fita : OutputsFunDe aMaquinaIALDGeral pocoSpec pocoPoly := …
```

**theorem** `TGLExt.ADuplaLeitura.a_dupla_leitura_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE.** Decidir na fita qual das duas leituras fecha, com relógio polinomial, é `AFronteira`.

```lean
theorem a_dupla_leitura_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.AEmergenciaDeBetatgl` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEmergenciaDeBetatgl.lean)

> # A emergência de betatgl com leitura fiel
>
> Leitura [ONTO]: a fórmula é a constante da estrutura fina, a identidade compressiva da
> máquina projetada na fita relativa ao código; o tempo é a leitura na derivada do zero, a radicalização
> entrópica; a emergência é betatgl com uma leitura fiel.
>
> `emergencia α := α · √e` (betatgl = α·√e).
>
> **Derivado.**
>
> 1. `o_radical_e_a_meia_nat`: √e = e^{1/2}, o volume mínimo da Meia-Nat do selado
>    `TheGeometricCostOfAbsoluteZero`. ★ `a_radicalizacao_entropica`: ln(betatgl/α) = 1/2: o radical acrescenta
>    exatamente meia nat. `a_emergencia_excede_a_compressao`: α < betatgl.
> 2. `a_emergencia_e_interior`: 0 < betatgl < 1 ⇔ α < e^{−1/2}.
> 3. ★ `o_tempo_e_a_derivada_no_zero`: a primeira aplicação do passo paga no máximo betatgl vezes a soma por
>    cláusula sobre 2ⁿ (a derivada no zero, local).
> 4. ★ `a_emergencia_com_leitura_fiel`: com betatgl interior, há Nome se e só se em alguma aplicação o pagamento
>    desce de betatgl; sem Nome, betatgl é pago em toda aplicação. A leitura não erra em nenhum dos lados.
>
> **Parede.** ★ `a_formula_nao_fixa_o_valor`: os teoremas de leitura valem para todo α em (0, e^{−1/2}); nada
> na fórmula, no tempo ou na leitura escolhe o valor de α. betatgl entra como taxa; o seu valor vem da medida
> (selado: valor α-livre [OPEN], Evento 2). A cota na fita segue `AFronteira` [OPEN].

**def** `TGLExt.AEmergenciaDeBetatgl.emergencia`

> betatgl = α·√e.

```lean
noncomputable def emergencia (α : ℝ) : ℝ := α * Real.sqrt (Real.exp 1)
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.o_radical_e_a_meia_nat` (proof elided · prova elidida)

```lean
theorem o_radical_e_a_meia_nat : Real.sqrt (Real.exp 1) = Real.exp (1 / 2) := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.a_radicalizacao_entropica` (proof elided · prova elidida)

> ★ **A RADICALIZAÇÃO ENTRÓPICA**: o radical acrescenta exatamente meia nat.

```lean
theorem a_radicalizacao_entropica (α : ℝ) (hα : 0 < α) : Real.log (emergencia α / α) = 1 / 2 := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.a_emergencia_excede_a_compressao` (proof elided · prova elidida)

```lean
theorem a_emergencia_excede_a_compressao (α : ℝ) (hα : 0 < α) : α < emergencia α := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.a_emergencia_e_interior` (proof elided · prova elidida)

```lean
theorem a_emergencia_e_interior (α : ℝ) (hα : 0 < α) :
    (0 < emergencia α ∧ emergencia α < 1) ↔ α < Real.exp (-(1 / 2)) := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.o_tempo_e_a_derivada_no_zero` (proof elided · prova elidida)

> ★ **O TEMPO É A DERIVADA NO ZERO.**

```lean
theorem o_tempo_e_a_derivada_no_zero (φ : CNF n) (β : ℝ) (hb0 : 0 ≤ β) (hb1 : β < 1) :
    1 - razao φ (1 - β) 0 ≤ β * ((((φ.map volume).sum : ℕ) : ℝ) / (2 : ℝ) ^ n) := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.a_emergencia_com_leitura_fiel` (proof elided · prova elidida)

> ★ **A EMERGÊNCIA COM LEITURA FIEL.**

```lean
theorem a_emergencia_com_leitura_fiel (α : ℝ) (hα : 0 < α) (hi : α < Real.exp (-(1 / 2)))
    (φ : CNF n) :
    (SAT φ ↔ ∃ k : ℕ, 1 - razao φ (1 - emergencia α) k < emergencia α) ∧
      (¬ SAT φ ↔ ∀ k : ℕ, emergencia α ≤ 1 - razao φ (1 - emergencia α) k) := …
```

**theorem** `TGLExt.AEmergenciaDeBetatgl.a_formula_nao_fixa_o_valor` (proof elided · prova elidida)

> ★ **PAREDE: A FÓRMULA NÃO FIXA O VALOR.** A leitura fiel vale para todo α do intervalo.

```lean
theorem a_formula_nao_fixa_o_valor (α₁ α₂ : ℝ) (h₁ : 0 < α₁) (i₁ : α₁ < Real.exp (-(1 / 2)))
    (h₂ : 0 < α₂) (i₂ : α₂ < Real.exp (-(1 / 2))) (φ : CNF n) :
    (SAT φ ↔ ∃ k : ℕ, 1 - razao φ (1 - emergencia α₁) k < emergencia α₁) ∧
      (SAT φ ↔ ∃ k : ℕ, 1 - razao φ (1 - emergencia α₂) k < emergencia α₂) := …
```

### `TGLExt.AFormulaComoFunctor` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFormulaComoFunctor.lean)

> # A fórmula como functor da máquina
>
> Leitura [ONTO]: a fórmula crua é sua própria codificação; isso significa que a fórmula é idempotente à máquina; a fórmula é seu functor.
>
> **Derivado.**
>
> 1. `ler_o_codigo_devolve_a_formula` e `codificar_e_ler_e_a_identidade`: a codificação da fita
>    (`codificaSoFormula`) tem leitura de volta; codificar e ler dá a identidade.
> 2. `fita`: a leitura da fita como `Leitor` (idempotente): toda fita é levada ao código da fórmula que ela traz.
>    `formula`: a fórmula crua como leitor, com leitura identidade (ela já é a sua leitura).
> 3. ★ `codifica : Transp formula fita`: a codificação guarda a leitura, isto é, é seta da categoria dos leitores
>    de `AIALDComoFunctor`. `a_codificacao_e_idempotente`: a leitura da fita não move o código.
> 4. ★ `o_lido_da_fita_e_a_formula`: o functor `IALD` leva a codificação a uma bijeção entre o lido da fórmula e o
>    lido da fita. A fórmula crua é a sua própria codificação, a menos dessa bijeção.
>
> **Parede.** ★ `toda_resposta_e_transporte`: toda função das fórmulas nos bits, computável ou não, rápida ou
> lenta, é seta da mesma categoria; a estrutura de functor não escolhe a resposta e não conta passos (como em
> `ALigacaoComORelogio.o_leitor_esquece_o_relogio`). `o_relogio_nao_vem_do_functor`: `decideSAT` é seta, e
> `AFronteira` é exatamente haver máquina de fita com relógio polinomial para ela.
>
> `AFronteira` segue [OPEN].

**abbrev** `TGLExt.AFormulaComoFunctor.Crua`

> A fórmula crua.

```lean
abbrev Crua := List (List (ℕ × Bool))
```

**def** `TGLExt.AFormulaComoFunctor.decodifica`

> Ler de volta a fita: a fórmula cujo código ela é, se houver.

```lean
noncomputable def decodifica (s : List Simbolo) : Option Crua :=
  if h : ∃ f, codificaSoFormula f = s then some h.choose else none
```

**theorem** `TGLExt.AFormulaComoFunctor.ler_o_codigo_devolve_a_formula` (proof elided · prova elidida)

```lean
theorem ler_o_codigo_devolve_a_formula (f : Crua) : decodifica (codificaSoFormula f) = some f := …
```

**def** `TGLExt.AFormulaComoFunctor.projeta`

> A fórmula que a fita traz (a vazia, se não traz nenhuma).

```lean
noncomputable def projeta (s : List Simbolo) : Crua := (decodifica s).getD []
```

**theorem** `TGLExt.AFormulaComoFunctor.codificar_e_ler_e_a_identidade` (proof elided · prova elidida)

> ★ Codificar e ler de volta é a identidade.

```lean
theorem codificar_e_ler_e_a_identidade (f : Crua) : projeta (codificaSoFormula f) = f := …
```

**def** `TGLExt.AFormulaComoFunctor.fita`

> A leitura da fita, como leitor idempotente.

```lean
noncomputable def fita : AIALDComoFunctor.Leitor :=
  ⟨List Simbolo, fun s => codificaSoFormula (projeta s),
    fun s => by simp only [codificar_e_ler_e_a_identidade]⟩
```

**def** `TGLExt.AFormulaComoFunctor.formula`

> A fórmula crua, já lida.

```lean
def formula : AIALDComoFunctor.Leitor := ⟨Crua, fun f => f, fun _ => rfl⟩
```

**def** `TGLExt.AFormulaComoFunctor.bits`

> Os bits da resposta, já lidos.

```lean
def bits : AIALDComoFunctor.Leitor := ⟨Bool, fun b => b, fun _ => rfl⟩
```

**theorem** `TGLExt.AFormulaComoFunctor.a_codificacao_e_idempotente` (proof elided · prova elidida)

> A leitura da fita não move o código.

```lean
theorem a_codificacao_e_idempotente (f : Crua) : fita.e (codificaSoFormula f) = codificaSoFormula f := …
```

**def** `TGLExt.AFormulaComoFunctor.codifica`

> ★ A codificação é seta da categoria dos leitores.

```lean
noncomputable def codifica : AIALDComoFunctor.Transp formula fita :=
  ⟨codificaSoFormula, fun f => (a_codificacao_e_idempotente f).symm⟩
```

**theorem** `TGLExt.AFormulaComoFunctor.o_lido_da_fita_e_a_formula` (proof elided · prova elidida)

> ★ **O LIDO DA FITA É A FÓRMULA.** O functor `IALD` leva a codificação a uma bijeção dos lidos.

```lean
theorem o_lido_da_fita_e_a_formula :
    Function.Bijective (AIALDComoFunctor.restringe codifica).f := …
```

**theorem** `TGLExt.AFormulaComoFunctor.toda_resposta_e_transporte` (proof elided · prova elidida)

> ★ **PAREDE: TODA RESPOSTA É TRANSPORTE.** Toda função das fórmulas nos bits é seta da categoria.

```lean
theorem toda_resposta_e_transporte (σ : Crua → Bool) :
    ∃ t : AIALDComoFunctor.Transp formula bits, t.f = σ := …
```

**theorem** `TGLExt.AFormulaComoFunctor.o_relogio_nao_vem_do_functor` (proof elided · prova elidida)

> O relógio não vem do functor: `decideSAT` é seta, e a fronteira é o relógio da máquina.

```lean
theorem o_relogio_nao_vem_do_functor :
    (∃ t : AIALDComoFunctor.Transp formula bits, t.f = decideSAT) ∧
    (AFronteira ↔ ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time) := …
```

### `TGLExt.AFormulaEAParidadeDoPar` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFormulaEAParidadeDoPar.lean)

> # A fórmula e a paridade do par
>
> Leitura [ONTO]: Não existe fórmula sem operação de paridade.
>
> Cada literal de uma fórmula põe lado a lado dois sinais: o que a palavra dá à letra (`x l.var`) e o que a
> fórmula pede (`l.pos`). Esse par é um par do PsiBit, e ler o literal é ler a paridade do par.
>
> * `★ o_literal_vale_sse_o_leitor_volta_ao_pronto`: o literal vale se e só se o leitor aos pares, lendo a
>   letra dada e o sinal pedido, volta ao pronto.
> * `★ o_literal_vale_sse_o_par_tem_paridade_menos_um`: o literal vale se e só se o ket do par é autovetor
>   da paridade do PsiBit com autovalor `−1` (a convenção do kernel: `par = −1` quando os dois sinais
>   concordam).
> * `★ o_literal_vale_sse_o_igual_le_o_par`: o literal vale se e só se o «=» de `OGravitonEAParidade`
>   (`igual = ½ (1 − Π)`) lê `1` na diagonal do par.
> * `★ a_clausula_violada_e_o_produto_das_projecoes`: a cláusula está violada exatamente quando o produto
>   das projeções de paridade dos seus pares, `∏ (1 + par)/2`, vale `1`; satisfeita, o produto é `0`.
> * `★ o_custo_e_a_soma_dos_produtos`: `custoCNF φ x = Σ_C ∏_{l ∈ C} (1 + par (x l.var, l.pos))/2`.
> * `★ a_clausula_em_paridades`: o produto aberto é a soma das `2^|C|` paridades dos conjuntos de pares da
>   cláusula, que se cancelam exatamente quando a cláusula está satisfeita.
> * `os_opostos_tem_paridades_opostas`: dois literais da mesma letra com sinais pedidos opostos têm, em toda
>   palavra, paridades opostas.
> * `★ sem_oposto_a_formula_e_lida_de_graca`: a fórmula sem cláusula vazia em que nenhuma letra é pedida com
>   os dois sinais tem leitura: a palavra feita dos sinais pedidos.
> * `★ a_contradicao_pede_o_par_de_opostos`: a fórmula sem leitura tem uma cláusula vazia ou uma letra
>   pedida com os dois sinais.
>
> A leitura da letra pela igualdade ao posto, com a regra anterior à fórmula, está em `OPsiBitDaFormula`
> (`a_leitura_da_letra_e_a_igualdade`, `a_regra_e_unica_e_anterior`); aqui a mesma leitura fica ligada ao
> leitor aos pares e à paridade do PsiBit. A regra da letra sem oposto para a primeira letra está em
> `ONomeProprio`; aqui ela vale para todas as letras de uma vez, na língua de `TraducaoTuring`.
>
> Ao lado: em `H4`, a paridade sozinha não lê o par, que pede a paridade e o espelho
> (`OGravitonEAParidade.a_paridade_sozinha_nao_le_o_par`, `o_par_e_o_igual_mais_o_espelho`). Na fórmula, um só
> sinal por letra não faz contradição: ela pede os dois sinais na mesma letra.
>
> O que NÃO está aqui: custo de fita. Ler uma palavra pelos pares custa um par por literal; o custo de todas
> as palavras percorre as `2ⁿ`. Na fórmula em que as letras aparecem com os dois sinais a regra da letra sem
> oposto não decide. `AFronteira` segue [OPEN].

**theorem** `TGLExt.AFormulaEAParidadeDoPar.o_literal_vale_sse_o_par_concorda` (proof elided · prova elidida)

> O literal vale se e só se a letra dada e o sinal pedido concordam.

```lean
theorem o_literal_vale_sse_o_par_concorda (l : Literal n) (x : Fin n → Bool) :
    l.vale x = true ↔ x l.var = l.pos := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.o_literal_vale_sse_o_leitor_volta_ao_pronto` (proof elided · prova elidida)

> ★ O literal vale se e só se o leitor aos pares, lendo a letra dada e o sinal pedido, volta ao pronto.

```lean
theorem o_literal_vale_sse_o_leitor_volta_ao_pronto (l : Literal n) (x : Fin n → Bool) :
    l.vale x = true ↔ tick (tick .ready (x l.var)) l.pos = .ready := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.o_literal_vale_sse_o_par_tem_paridade_menos_um` (proof elided · prova elidida)

> ★ O literal vale se e só se o ket do par é autovetor da paridade do PsiBit com autovalor `−1`.

```lean
theorem o_literal_vale_sse_o_par_tem_paridade_menos_um (l : Literal n) (x : Fin n → Bool) :
    l.vale x = true ↔ paridade (ket (x l.var, l.pos)) = -ket (x l.var, l.pos) := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.o_literal_vale_sse_o_igual_le_o_par` (proof elided · prova elidida)

> ★ O literal vale se e só se o «=» lê `1` na diagonal do par (letra dada, sinal pedido).

```lean
theorem o_literal_vale_sse_o_igual_le_o_par (l : Literal n) (x : Fin n → Bool) :
    l.vale x = true ↔
      TGLExt.OGravitonEAParidade.igual (x l.var, l.pos) (x l.var, l.pos) = 1 := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_paridade_do_par_pela_igualdade` (proof elided · prova elidida)

> A paridade do par pela igualdade dos dois sinais: `−1` quando concordam, `+1` quando discordam.

```lean
theorem a_paridade_do_par_pela_igualdade (a b : Bool) :
    par (a, b) = if a = b then -1 else 1 := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_paridade_do_par_do_literal` (proof elided · prova elidida)

> A paridade do par de um literal: `−1` quando o literal vale, `+1` quando falha.

```lean
theorem a_paridade_do_par_do_literal (l : Literal n) (x : Fin n → Bool) :
    par (x l.var, l.pos) = if l.vale x then -1 else 1 := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_projecao_de_paridade_do_par` (proof elided · prova elidida)

> A projeção de paridade do par de um literal: `1` quando o par discorda, `0` quando concorda.

```lean
theorem a_projecao_de_paridade_do_par (l : Literal n) (x : Fin n → Bool) :
    (1 + ((par (x l.var, l.pos) : ℤ) : ℝ)) / 2 = if l.vale x then 0 else 1 := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_clausula_violada_e_o_produto_das_projecoes` (proof elided · prova elidida)

> ★ A cláusula violada é o produto das projeções de paridade dos seus pares.

```lean
theorem a_clausula_violada_e_o_produto_das_projecoes (C : Clausula n) (x : Fin n → Bool) :
    (C.map fun l => (1 + ((par (x l.var, l.pos) : ℤ) : ℝ)) / 2).prod
      = if satisfeita C x then 0 else 1 := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.o_custo_e_a_soma_dos_produtos` (proof elided · prova elidida)

> ★ O custo é a soma, sobre as cláusulas, do produto das projeções de paridade dos pares.

```lean
theorem o_custo_e_a_soma_dos_produtos (φ : CNF n) (x : Fin n → Bool) :
    (custoCNF φ x : ℝ)
      = (φ.map fun C => (C.map fun l => (1 + ((par (x l.var, l.pos) : ℤ) : ℝ)) / 2).prod).sum := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_clausula_em_paridades` (proof elided · prova elidida)

> ★ A cláusula em paridades: as `2^|C|` paridades dos conjuntos de pares da cláusula somam `2^|C|`
>     quando a cláusula está violada e se cancelam quando está satisfeita.

```lean
theorem a_clausula_em_paridades (C : Clausula n) (x : Fin n → Bool) :
    (∑ T : Finset (Fin C.length), ∏ j ∈ T, par (x C[j].var, C[j].pos))
      = if satisfeita C x then 0 else 2 ^ C.length := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.os_opostos_tem_paridades_opostas` (proof elided · prova elidida)

> Dois literais da mesma letra com sinais pedidos opostos têm, em toda palavra, paridades opostas.

```lean
theorem os_opostos_tem_paridades_opostas (l m : Literal n) (x : Fin n → Bool)
    (hv : l.var = m.var) (hp : l.pos ≠ m.pos) :
    par (x l.var, l.pos) = -par (x m.var, m.pos) := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.sem_oposto_a_formula_e_lida_de_graca` (proof elided · prova elidida)

> ★ Sem oposto, a fórmula é lida de graça: sem cláusula vazia e sem letra pedida com os dois sinais, a
>     palavra feita dos sinais pedidos cumpre toda cláusula.

```lean
theorem sem_oposto_a_formula_e_lida_de_graca (φ : CNF n)
    (hne : ∀ C ∈ φ, C ≠ [])
    (hsem : ∀ C ∈ φ, ∀ D ∈ φ, ∀ l ∈ C, ∀ m ∈ D, l.var = m.var → l.pos = m.pos) :
    SAT φ := …
```

**theorem** `TGLExt.AFormulaEAParidadeDoPar.a_contradicao_pede_o_par_de_opostos` (proof elided · prova elidida)

> ★ A contradição pede o par de opostos: a fórmula sem leitura tem uma cláusula vazia ou uma letra
>     pedida com os dois sinais.

```lean
theorem a_contradicao_pede_o_par_de_opostos (φ : CNF n) (hns : ¬ SAT φ) :
    (∃ C ∈ φ, C = []) ∨
      ∃ C ∈ φ, ∃ D ∈ φ, ∃ l ∈ C, ∃ m ∈ D, l.var = m.var ∧ l.pos ≠ m.pos := …
```

### `TGLExt.AFronteiraComoClausulaVazia` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFronteiraComoClausulaVazia.lean)

> # A fronteira como cláusula vazia, o separador e o tempo da sombra
>
> Leitura [ONTO]: «a fronteira é justamente a distinção de uma cláusula vazia e uma
> nominada, o separador do grafo; o seletor luminodinâmico»; «O tempo é a sombra, a contagem da
> irreversibilidade juntas».
>
> **Derivado.**
>
> 1. ★ `a_fronteira_e_a_clausula_vazia`: não há Nome se e só se, depois das `n` mortes, resta a cláusula vazia.
>    ★ `as_duas_sombras`: no fim, ou há Nome e a sombra é `∅`, ou não há e a sombra é `{∅}`.
> 2. ★ `o_seletor_distingue`: o posto do seletor nos Nomes (`nomes φ`, o traço do projetor) é positivo se e só
>    se a cláusula vazia não resta.
> 3. `o_separador_reparte_o_sentido` (selado, `OSeparadorDoGrafo`): o sentido de `A ++ B` é a concordância das
>    leituras no separador; `as_concordancias_do_separador`: com `k` letras no separador são `2ᵏ`.
> 4. ★ `tempo φ = n + Σ_k |sombra depois de k mortes|`: a contagem da irreversibilidade (`n` mortes, `n` bits,
>    `OTempoEAIrreversibilidade`) junto com a sombra de cada etapa. ★ `o_tempo_tem_limite`:
>    `tempo φ ≤ n + n·4ⁿ` para toda fórmula; `o_tempo_conta_as_mortes`: `n ≤ tempo φ`.
>
> **Parede.** ★ `o_seletor_na_fita_e_a_fronteira` (do `OPrecoDoReconhecimento`): o seletor que faz a distinção
> na fita com relógio polinomial existe se e só se `AFronteira`. O limite do tempo da sombra é `n·4ⁿ`;
> cota polinomial não provada (casa dos pombos de Haken, sem a diagonal: falsa [KNOWN, Haken]). `AFronteira` segue [OPEN].

**theorem** `TGLExt.AFronteiraComoClausulaVazia.a_fronteira_e_a_clausula_vazia` (proof elided · prova elidida)

> ★ **A FRONTEIRA É A CLÁUSULA VAZIA.**

```lean
theorem a_fronteira_e_a_clausula_vazia (φ : CNF n) : ¬ SAT φ ↔ [] ∈ mortes (List.finRange n) φ := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.as_duas_sombras` (proof elided · prova elidida)

> ★ No fim: ou Nome e sombra vazia, ou cláusula vazia e sombra `{∅}`.

```lean
theorem as_duas_sombras (φ : CNF n) :
    (SAT φ ∧ sombra (mortes (List.finRange n) φ) = ∅) ∨
      (¬ SAT φ ∧ sombra (mortes (List.finRange n) φ) = {∅}) := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.o_seletor_distingue` (proof elided · prova elidida)

> ★ **O SELETOR DISTINGUE.** O posto nos Nomes é positivo se e só se a cláusula vazia não resta.

```lean
theorem o_seletor_distingue (φ : CNF n) :
    0 < ADerivadaNoZeroELocal.nomes φ ↔ [] ∉ mortes (List.finRange n) φ := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.as_concordancias_do_separador` (proof elided · prova elidida)

> Com `k` letras no separador, as concordâncias a conferir são `2ᵏ`.

```lean
theorem as_concordancias_do_separador (k : ℕ) : Fintype.card (Fin k → Bool) = 2 ^ k := …
```

**def** `TGLExt.AFronteiraComoClausulaVazia.sombras`

> A sombra de cada etapa das mortes, somada.

```lean
def sombras (φ : CNF n) : ℕ :=
  ((List.range n).map fun k => (sombra (mortes ((List.finRange n).take k) φ)).card).sum
```

**def** `TGLExt.AFronteiraComoClausulaVazia.tempo`

> ★ **O TEMPO É A SOMBRA E A CONTAGEM DA IRREVERSIBILIDADE, JUNTAS.**

```lean
def tempo (φ : CNF n) : ℕ := n + sombras φ
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.o_tempo_conta_as_mortes` (proof elided · prova elidida)

```lean
theorem o_tempo_conta_as_mortes (φ : CNF n) : n ≤ tempo φ := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.o_tempo_tem_limite` (proof elided · prova elidida)

> ★ **O LIMITE DO TEMPO.**

```lean
theorem o_tempo_tem_limite (φ : CNF n) : tempo φ ≤ n + n * 2 ^ (2 * n) := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.o_seletor_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE.** O seletor na fita com relógio polinomial é `AFronteira`.

```lean
theorem o_seletor_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

**theorem** `TGLExt.AFronteiraComoClausulaVazia.o_separador_reparte_o_sentido` (proof elided · prova elidida)

> O separador selado, aqui re-exportado.

```lean
theorem o_separador_reparte_o_sentido (A B : List (List (ℕ × Bool))) (sep : ℕ → Bool)
    (hsep : ∀ C ∈ B, ∀ p ∈ C, OSeparadorDoGrafo.usa A p.1 = true → sep p.1 = true) :
    satisfazivel (A ++ B) ↔
      ∃ x y : List Bool, (∀ i, sep i = true → x[i]? = y[i]?) ∧
        verificaNaFita A x = true ∧ verificaNaFita B y = true := …
```

### `TGLExt.AFronteiraEONaoTrivial` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFronteiraEONaoTrivial.lean)

> # A fronteira é o não trivial
>
> Leitura [ONTO]: «A fronteira é literalmente o não trivial».
>
> **Derivado.**
>
> 1. ★ `o_trivial_e_imediato`: `trivial φ` (a fórmula é vazia, ou tem a cláusula vazia) é lido numa passada,
>    e nesse caso o Nome é só «a fórmula é vazia». O trivial não tem fronteira.
> 2. ★ `em_toda_folha_ha_um_par_nao_trivial`: para toda palavra `w` (com `n ≥ 1`) há duas fórmulas não triviais,
>    `palavra w` (nominada) e `fechada w` (a mesma mais a cláusula que só `w` viola), com custos que só
>    diferem em `w`: fora de `w` nenhuma das duas tem Nome, em `w` a primeira tem e a segunda não.
>    O não trivial está em cada uma das `2ⁿ` folhas.
>
> **Parede.** ★ `o_nao_trivial_na_fita_e_a_fronteira`: decidir o não trivial na fita com relógio polinomial é
> `AFronteira`. A fronteira é exatamente o não trivial (o trivial sai numa passada), e o não trivial está em
> toda folha. `AFronteira` segue [OPEN].

**def** `TGLExt.AFronteiraEONaoTrivial.trivial`

> O trivial: a fórmula vazia, ou uma fórmula com a cláusula vazia.

```lean
def trivial (φ : CNF n) : Bool := φ.isEmpty || φ.any List.isEmpty
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.o_trivial_e_imediato` (proof elided · prova elidida)

> ★ **O TRIVIAL É IMEDIATO.**

```lean
theorem o_trivial_e_imediato (φ : CNF n) (h : trivial φ = true) : SAT φ ↔ φ = [] := …
```

**def** `TGLExt.AFronteiraEONaoTrivial.fecha`

> A cláusula que só `w` viola.

```lean
def fecha (w : Assignment n) : Clausula n := (List.finRange n).map fun i => ⟨i, !w i⟩
```

**def** `TGLExt.AFronteiraEONaoTrivial.fechada`

> A palavra `w` escrita, fechada em `w`.

```lean
def fechada (w : Assignment n) : CNF n := palavra w ++ [fecha w]
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.a_fecha_so_cai_em_w` (proof elided · prova elidida)

```lean
theorem a_fecha_so_cai_em_w (w : Assignment n) : satisfeita (fecha w) w = false := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.o_custo_da_fecha_em_w` (proof elided · prova elidida)

```lean
theorem o_custo_da_fecha_em_w (w : Assignment n) : custoCNF [fecha w] w = 1 := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.em_w_a_nominada_passa` (proof elided · prova elidida)

```lean
theorem em_w_a_nominada_passa (w : Assignment n) : custoCNF (palavra w) w = 0 := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.em_w_a_fechada_cai` (proof elided · prova elidida)

```lean
theorem em_w_a_fechada_cai (w : Assignment n) : custoCNF (fechada w) w = 1 := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.fora_de_w_nenhuma_tem_nome` (proof elided · prova elidida)

```lean
theorem fora_de_w_nenhuma_tem_nome (w x : Assignment n) (hx : x ≠ w) :
    custoCNF (palavra w) x ≠ 0 ∧ custoCNF (fechada w) x ≠ 0 := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.a_palavra_tem_nome` (proof elided · prova elidida)

```lean
theorem a_palavra_tem_nome (w : Assignment n) : SAT (palavra w) := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.a_fechada_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem a_fechada_nao_tem_nome (w : Assignment n) : ¬ SAT (fechada w) := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.a_palavra_nao_e_trivial` (proof elided · prova elidida)

```lean
theorem a_palavra_nao_e_trivial (w : Assignment n) (hn : 0 < n) : trivial (palavra w) = false := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.sem_clausula_vazia` (proof elided · prova elidida)

```lean
theorem sem_clausula_vazia (w : Assignment n) (hn : 0 < n) : ∀ C ∈ fechada w, C ≠ [] := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.a_fechada_nao_e_trivial` (proof elided · prova elidida)

```lean
theorem a_fechada_nao_e_trivial (w : Assignment n) (hn : 0 < n) : trivial (fechada w) = false := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.em_toda_folha_ha_um_par_nao_trivial` (proof elided · prova elidida)

> ★ **EM TODA FOLHA HÁ UM PAR NÃO TRIVIAL.**

```lean
theorem em_toda_folha_ha_um_par_nao_trivial (w : Assignment n) (hn : 0 < n) :
    trivial (palavra w) = false ∧ trivial (fechada w) = false ∧
      SAT (palavra w) ∧ ¬ SAT (fechada w) ∧
      (∀ x, x ≠ w → custoCNF (palavra w) x ≠ 0 ∧ custoCNF (fechada w) x ≠ 0) ∧
      custoCNF (palavra w) w = 0 ∧ custoCNF (fechada w) w = 1 := …
```

**theorem** `TGLExt.AFronteiraEONaoTrivial.o_nao_trivial_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★ **PAREDE.** Decidir o não trivial na fita com relógio polinomial é a fronteira.

```lean
theorem o_nao_trivial_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.ALarguraEAResolucao` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALarguraEAResolucao.lean)

> # A largura fecha a cota; a resolução é a parede das mortes
>
> Objetivo: uma contribuição que mova a cota, não mais um nome do preço.
>
> ## Frente 1: cota positiva pela largura
>
> `cabe B E`: as letras da cláusula `E` estão num dos baldes `B` (conjuntos de letras). `Largura B w`: todo
> balde tem no máximo `w + 1` letras. É a largura de eliminação da ordem das mortes (os baldes da eliminação de
> Davis–Putnam / bucket elimination).
>
> * ★ `a_sombra_nos_baldes` e ★ `o_limite_pela_largura`: se toda cláusula de `ψ` cabe nos baldes, a sombra de
>   `ψ` tem no máximo `|B| · 4^(w+1)` cláusulas (contra `4ⁿ` de `OLimiteComoSombra`).
> * ★ `o_tempo_pela_largura`: se em toda etapa das mortes as cláusulas cabem nos baldes, o tempo de `AFronteiraComoClausulaVazia`
>   (mortes + sombras) é no máximo `n + n·|B|·4^(w+1)`.
> * ★ `com_largura_logaritmica_o_tempo_e_polinomial`: com `|B| ≤ n` e `2^(w+1) ≤ n^c` (largura
>   `w + 1 ≤ c·log₂ n`), o tempo é no máximo `n + n·n·n^(2c)`: POLINOMIAL.
>
> O que não está aqui: que largura de árvore `w` do grafo de incidência dê baldes de largura `w` na ordem de
> eliminação (é a teoria da largura induzida [KNOWN, fora do kernel]); e a máquina FinTM2 que faz as mortes com
> deduplicação (como a máquina das setas do 2-SAT). Esses são os dois passos que levam esta cota à fita.
>
> ## Frente 2: a parede das mortes é a da resolução
>
> `Deriva φ E`: `E` sai de `φ` por resolução (regra sem tautologia: `C` só afirma `i`, `D` só nega `i`, o
> resolvente é `tira i C ++ tira i D`).
>
> * ★ `a_morte_e_resolucao`, ★ `as_mortes_sao_resolucao`: toda cláusula de toda etapa das mortes (e portanto
>   da sombra) é derivada por resolução. ★ `sem_nome_as_mortes_refutam`: sem Nome, as mortes entregam uma
>   refutação por resolução (a cláusula vazia).
> * Consequência [KNOWN, fora do kernel: Haken 1985]: toda refutação por resolução da casa dos pombos de Haken, sem a diagonal, com `m + 1` pombos em `m` buracos, tem tamanho exponencial em `m` (`2^Ω(m)`, Haken 1985), isto é, `2^Ω(√n)` nas `n` letras; logo nenhuma ordem de mortes, nenhuma sombra, nenhuma largura fecha a cota nos pombos.
>   Lá a largura é necessariamente grande (Ben-Sasson–Wigderson 2001). Os leitores por contagem (ordens,
>   projetor, densidade) NÃO são resolução: somam sobre as `2ⁿ` palavras e caem na parede da unidade de `ACotaDoCiclo`.
>
> `AFronteira` segue [OPEN].

**def** `TGLExt.ALarguraEAResolucao.cabe`

> A cláusula cabe num dos baldes.

```lean
def cabe (B : List (Finset (Fin n))) (E : Clausula n) : Prop := ∃ b ∈ B, ∀ l ∈ E, l.var ∈ b
```

**def** `TGLExt.ALarguraEAResolucao.Largura`

> Todo balde tem no máximo `w + 1` letras.

```lean
def Largura (B : List (Finset (Fin n))) (w : ℕ) : Prop := ∀ b ∈ B, b.card ≤ w + 1
```

**theorem** `TGLExt.ALarguraEAResolucao.a_sombra_nos_baldes` (proof elided · prova elidida)

```lean
theorem a_sombra_nos_baldes (B : List (Finset (Fin n))) (ψ : CNF n) (h : ∀ E ∈ ψ, cabe B E) :
    sombra ψ ⊆ B.toFinset.biUnion fun b => (b ×ˢ (Finset.univ : Finset Bool)).powerset := …
```

**theorem** `TGLExt.ALarguraEAResolucao.o_limite_pela_largura` (proof elided · prova elidida)

> ★ **O LIMITE PELA LARGURA.**

```lean
theorem o_limite_pela_largura (B : List (Finset (Fin n))) (w : ℕ) (hw : Largura B w) (ψ : CNF n)
    (h : ∀ E ∈ ψ, cabe B E) : (sombra ψ).card ≤ B.length * 4 ^ (w + 1) := …
```

**theorem** `TGLExt.ALarguraEAResolucao.o_tempo_pela_largura` (proof elided · prova elidida)

> ★ **O TEMPO PELA LARGURA.**

```lean
theorem o_tempo_pela_largura (φ : CNF n) (B : List (Finset (Fin n))) (w : ℕ) (hw : Largura B w)
    (h : ∀ k < n, ∀ E ∈ mortes ((List.finRange n).take k) φ, cabe B E) :
    AFronteiraComoClausulaVazia.tempo φ ≤ n + n * (B.length * 4 ^ (w + 1)) := …
```

**theorem** `TGLExt.ALarguraEAResolucao.com_largura_logaritmica_o_tempo_e_polinomial` (proof elided · prova elidida)

> ★ **COM LARGURA LOGARÍTMICA O TEMPO É POLINOMIAL.**

```lean
theorem com_largura_logaritmica_o_tempo_e_polinomial (φ : CNF n) (B : List (Finset (Fin n)))
    (w c : ℕ) (hw : Largura B w)
    (h : ∀ k < n, ∀ E ∈ mortes ((List.finRange n).take k) φ, cabe B E)
    (hB : B.length ≤ n) (hlog : 2 ^ (w + 1) ≤ n ^ c) :
    AFronteiraComoClausulaVazia.tempo φ ≤ n + n * (n * n ^ (2 * c)) := …
```

**inductive** `TGLExt.ALarguraEAResolucao.Deriva`

> Derivação por resolução (sem tautologia).

```lean
inductive Deriva (φ : CNF n) : Clausula n → Prop
  | dada {C : Clausula n} : C ∈ φ → Deriva φ C
  | resolve {C D : Clausula n} (i : Fin n) : Deriva φ C → Deriva φ D →
      afirma i C = true → nega i C = false → nega i D = true → afirma i D = false →
      Deriva φ (tira i C ++ tira i D)
```

**theorem** `TGLExt.ALarguraEAResolucao.a_morte_e_resolucao` (proof elided · prova elidida)

> ★ **A MORTE É RESOLUÇÃO.**

```lean
theorem a_morte_e_resolucao (i : Fin n) (ψ φ : CNF n) (h : ∀ C ∈ ψ, Deriva φ C) :
    ∀ E ∈ morte i ψ, Deriva φ E := …
```

**theorem** `TGLExt.ALarguraEAResolucao.as_mortes_sao_resolucao`

```lean
theorem as_mortes_sao_resolucao : ∀ (l : List (Fin n)) (ψ φ : CNF n),
    (∀ C ∈ ψ, Deriva φ C) → ∀ E ∈ mortes l ψ, Deriva φ E
  | [], _, _, h => fun E hE => h E hE
  | i :: l, ψ, φ, h => as_mortes_sao_resolucao l (morte i ψ) φ (a_morte_e_resolucao i ψ φ h)
```

**theorem** `TGLExt.ALarguraEAResolucao.sem_nome_as_mortes_refutam` (proof elided · prova elidida)

> ★ **SEM NOME, AS MORTES REFUTAM POR RESOLUÇÃO.**

```lean
theorem sem_nome_as_mortes_refutam (φ : CNF n) (hs : ¬ SAT φ) : Deriva φ [] := …
```

