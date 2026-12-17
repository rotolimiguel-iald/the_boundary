<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# The statements of the kernel · os enunciados do kernel — part 153 of 157 · parte 153 de 157

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_152.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_154.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OFluxoModularEOImpulso` · v418 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFluxoModularEOImpulso.lean)

> # O fluxo modular de cada cunha é o impulso dela
>
> Bisognano–Wichmann para a FAMÍLIA de cunhas, com as peças do kernel (`OFluxoDaCunhaEOModular`: o fluxo conjugado é o de Tomita da cunha transformada, e é único) e a
> parte geométrica de `OImpulsoDaCunha` (o boost conjugado é o unitário de um elemento de Poincaré
> que guarda a cunha).
>
> * `fluxo_e_impulso`: `fluxoDaCunha g t = Γ(U(impulso g (2πt)))`.
> * `★ bisognano_wichmann_em_toda_cunha`: para todo `g` (Lorentz gerado e translação), a realização
>   de Tomita (predicado do kernel `PairTomitaAnalyticRealizationMeasured`) da álgebra de Weyl da
>   cunha `g.region W_R` com o vácuo tem por fluxo `t ↦ Γ(U(impulso g (−2πt)))`: a segunda
>   quantização do elemento de Poincaré que leva essa cunha nela mesma.
> * `★ o_fluxo_modular_move_a_rede`: esse fluxo age GEOMETRICAMENTE sobre a rede inteira: leva a
>   álgebra de toda região `O` na álgebra da região `impulso g (2πt) · O`.
> * `o_fluxo_modular_guarda_a_algebra_da_cunha`: em particular guarda a álgebra da própria cunha.
> * `★ fluxo_covariante`, `conjugacao_covariante`: dentro da família, o fluxo e a conjugação da
>   cunha `h • w` são os da cunha `w` transportados por `Γ(U(h))`.
> * `o_fluxo_depende_so_da_regiao`, `a_conjugacao_depende_so_da_regiao`: o fluxo e a conjugação
>   dependem só da REGIÃO, não do elemento `g` que a descreve (a ressalva de `CunhasCovariantes`).
> * `quem_guarda_a_cunha_comuta_com_o_relogio`: todo elemento de Poincaré que leva a cunha nela
>   mesma comuta, no Fock, com o fluxo modular dela.
>
> O que NÃO está aqui. A rede é a de Maxwell livre no espaço de Minkowski plano, e a família é a
> órbita da cunha direita pelo grupo gerado `generatedLorentz` com translações. Não há métrica
> curva, atlas, cunhas de direções nulas de um espaço-tempo curvo, forma de área (H3), Clausius,
> nem solução global da lei de campo: isso segue [OPEN]. «Tomita» é o predicado do kernel (grafo
> fechado, polar, resolvente). O sinal de `t` é o da convenção do kernel. `β_TGL` não aparece. Nada
> aqui toca `AFronteira`. O gate não se move; sem sorry, sem axiom.

**theorem** `TGLExt.OFluxoModularEOImpulso.fluxo_e_impulso` (proof elided · prova elidida)

> O fluxo da cunha é a segunda quantização do impulso da cunha.

```lean
theorem fluxo_e_impulso (g : PoincareEl) (t : ℝ) :
    fluxoDaCunha g t = F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * t)).unitary) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.bisognano_wichmann_em_toda_cunha` (proof elided · prova elidida)

> ★ BISOGNANO–WICHMANN EM TODA CUNHA DA FAMÍLIA: o fluxo de Tomita da álgebra da cunha
>     `g.region physicalRightWedge` com o vácuo é a segunda quantização do impulso dessa cunha,
>     `t ↦ Γ(U(impulso g (2π·(−t))))`, e a conjugação é `Γ(U(g)) J Γ(U(g))⁻¹`.

```lean
theorem bisognano_wichmann_em_toda_cunha (g : PoincareEl) :
    ORDEM016.D6.PairTomitaAnalyticRealizationMeasured
      (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge))).toStarSubalgebra
      F1Rede.BosonicFock.vacuum
      (((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
        (F1Rede.BosonicFock.gamma g.unitary))
      (fun t => F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * (-t))).unitary)) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.o_fluxo_modular_move_a_rede` (proof elided · prova elidida)

> ★ O FLUXO MODULAR MOVE A REDE PELO IMPULSO: para toda região `O`, a conjugação pelo fluxo da
>     cunha de `g` no tempo `t` leva a álgebra de `O` na álgebra de `impulso g (2πt) · O`.

```lean
theorem o_fluxo_modular_move_a_rede (g : PoincareEl) (t : ℝ) (O : Set Spacetime)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    x ∈ F1Fecho.FieldWeyl.R (compactLocalized O) ↔
      (fluxoDaCunha g t).conjStarAlgEquiv x ∈
        F1Fecho.FieldWeyl.R (compactLocalized ((impulso g (2 * Real.pi * t)).region O)) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.o_fluxo_modular_guarda_a_algebra_da_cunha` (proof elided · prova elidida)

> O fluxo modular da cunha guarda a álgebra da própria cunha.

```lean
theorem o_fluxo_modular_guarda_a_algebra_da_cunha (g : PoincareEl) (t : ℝ)
    (x : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F) :
    x ∈ F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) ↔
      (fluxoDaCunha g t).conjStarAlgEquiv x ∈
        F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.unitary_smul` (proof elided · prova elidida)

> o unitário da descrição composta é a composta dos unitários.

```lean
theorem unitary_smul (h : PoincareEl) (w : Frame) (f : H1) :
    (h • w).toEl.unitary f = h.unitary (w.toEl.unitary f) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.unitary_smul_eq` (proof elided · prova elidida)

```lean
theorem unitary_smul_eq (h : PoincareEl) (w : Frame) :
    (h • w).toEl.unitary = w.toEl.unitary.trans h.unitary := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.gamma_smul` (proof elided · prova elidida)

```lean
theorem gamma_smul (h : PoincareEl) (w : Frame) :
    F1Rede.BosonicFock.gamma (h • w).toEl.unitary =
      (F1Rede.BosonicFock.gamma w.toEl.unitary).trans (F1Rede.BosonicFock.gamma h.unitary) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.fluxo_covariante` (proof elided · prova elidida)

> ★ O FLUXO É COVARIANTE NA FAMÍLIA: o fluxo da cunha `h • w` é o da cunha `w` transportado por
>     `Γ(U(h))`.

```lean
theorem fluxo_covariante (h : PoincareEl) (w : Frame) (t : ℝ) :
    fluxoDaCunha (h • w).toEl t =
      (F1Rede.BosonicFock.gamma h.unitary).symm.trans
        ((fluxoDaCunha w.toEl t).trans (F1Rede.BosonicFock.gamma h.unitary)) := …
```

**def** `TGLExt.OFluxoModularEOImpulso.conjugacaoDaCunha`

> A conjugação modular da cunha de `g`: `Γ(U(g)) J Γ(U(g))⁻¹`.

```lean
def conjugacaoDaCunha (g : PoincareEl) :
    F1Rede.BosonicFock.F ≃ₛₗᵢ[starRingEnd ℂ] F1Rede.BosonicFock.F :=
  ((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
    (F1Rede.BosonicFock.gamma g.unitary)
```

**theorem** `TGLExt.OFluxoModularEOImpulso.conjugacao_covariante` (proof elided · prova elidida)

> A conjugação é covariante na família.

```lean
theorem conjugacao_covariante (h : PoincareEl) (w : Frame) (x : F1Rede.BosonicFock.F) :
    conjugacaoDaCunha (h • w).toEl x =
      F1Rede.BosonicFock.gamma h.unitary
        (conjugacaoDaCunha w.toEl ((F1Rede.BosonicFock.gamma h.unitary).symm x)) := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.o_fluxo_depende_so_da_regiao` (proof elided · prova elidida)

> O fluxo depende só da região: duas descrições da mesma cunha dão o mesmo fluxo.

```lean
theorem o_fluxo_depende_so_da_regiao (g g' : PoincareEl)
    (hR : g.region physicalRightWedge = g'.region physicalRightWedge) (t : ℝ) :
    fluxoDaCunha g t = fluxoDaCunha g' t := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.a_conjugacao_depende_so_da_regiao` (proof elided · prova elidida)

> A conjugação depende só da região.

```lean
theorem a_conjugacao_depende_so_da_regiao (g g' : PoincareEl)
    (hR : g.region physicalRightWedge = g'.region physicalRightWedge) :
    conjugacaoDaCunha g = conjugacaoDaCunha g' := …
```

**theorem** `TGLExt.OFluxoModularEOImpulso.quem_guarda_a_cunha_comuta_com_o_relogio` (proof elided · prova elidida)

> Quem guarda a cunha comuta com o relógio dela: se o elemento de Poincaré `h` leva a cunha de
>     `w` nela mesma, então `Γ(U(h))` comuta com o fluxo modular dessa cunha.

```lean
theorem quem_guarda_a_cunha_comuta_com_o_relogio (h : PoincareEl) (w : Frame)
    (hW : h.region w.wedge = w.wedge) (t : ℝ) (x : F1Rede.BosonicFock.F) :
    F1Rede.BosonicFock.gamma h.unitary (fluxoDaCunha w.toEl t x) =
      fluxoDaCunha w.toEl t (F1Rede.BosonicFock.gamma h.unitary x) := …
```

### `TGLExt.OGravitonDoKernelNoAtrator` · v418 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGravitonDoKernelNoAtrator.lean)

> # O gráviton do kernel no atrator de Lindblad
>
> Leitura [ONTO]: o transporte do nome é a imagem do sinal, que é onde a
> derivada do zero se anula, operação do gráviton.
>
> O kernel selado já tem o centro do gráviton: `projPlus`, que é
> `¼ · (ε₊⊗ε₊)(ε₋⊗ε₋)` (`IALDGraviton.projPlus_stationed_is_the_helicity_ladder`), e a leitura
> primitiva `jonesReading e x = e x e` (`IALDJones`). Este módulo instancia
> `OGravitonEAImagemDaLeitura` em `P = projPlus`, com o gerador modular de dois níveis
> `K_∂ = a² P₊ + b² P₋` e o salto `a P₊ + b P₋` (a raiz; `betatgl` entra em `a`, `b`):
>
> 1. `★ o_centro_e_o_produto_das_duas_luzes`: `projPlus = ½ · ε₊ ε₋ᵀ`. O centro é o produto
>    das duas fases conjugadas da luz: é o «gráviton = ψ₊ ⊗ ψ₋» dos artigos, em matriz.
> 2. `★ a_leitura_primitiva_e_o_graviton`: `jonesReading projPlus ρ = tr(P₊ ρ) • projPlus`.
>    A leitura primitiva de QUALQUER `ρ` é o centro do gráviton vezes um número.
> 3. `★ o_graviton_esta_no_atrator`: o gerador de Lindblad se anula no centro do gráviton.
> 4. `★ o_atrator_e_gerado_pelo_graviton_e_pelo_conjugado`: se `a ≠ b`,
>    `geradorDe L ρ = 0 ↔ ρ = tr(P₊ρ) • P₊ + tr(P₋ρ) • P₋`. O atrator inteiro é o plano
>    gerado pelo centro do gráviton e pelo seu conjugado.
> 5. `★ a_derivada_no_zero_se_anula_no_graviton`: a derivada do transporte em `t = 0` se anula
>    se e somente se `ρ` está nesse plano; `o_transporte_tende_ao_graviton`: o transporte de
>    qualquer `ρ` tende a `tr(P₊ρ) • P₊ + tr(P₋ρ) • P₋`.
> 6. `o_canto_do_atrator_e_o_graviton`: o canto `P₊` do atrator é a reta do gráviton.
> 7. EM `H4`, pela indexação total `a ↦ a Ω` de `OJDeTomitaNoVetorDeBell`:
>    `★ o_centro_do_graviton_em_H4`: o centro do gráviton é o vetor PRODUTO `(r/2) • ε₊ ⊗ ε₋`,
>    e `★ a_leitura_primitiva_em_H4`: a leitura primitiva de todo vetor de `H4` cai na reta
>    desse vetor.
>
> O QUE É LEITURA E NÃO TEOREMA: que `projPlus` seja o gráviton da natureza. O kernel chama
> esse objeto de centro da torre da luz e de escada de helicidade; o teorema aqui é só a
> álgebra. A escolha `K_∂ = a² P₊ + b² P₋` (gerador modular de dois níveis com as faces
> espectrais de `genK`) é HIPÓTESE DE MODELO, nomeada: com outro `K_∂` o atrator é outro.
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**abbrev** `TGLExt.OGravitonDoKernelNoAtrator.M`

```lean
abbrev M : Type := Matrix (Fin 2) (Fin 2) ℂ
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.hP` (proof elided · prova elidida)

```lean
theorem hP : projPlus * projPlus = projPlus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.hH` (proof elided · prova elidida)

```lean
theorem hH : projPlusᴴ = projPlus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.projMinus_entries` (proof elided · prova elidida)

```lean
theorem projMinus_entries :
    projMinus = !![(2⁻¹ : ℂ), Complex.I * 2⁻¹; -(Complex.I * 2⁻¹), 2⁻¹] := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_centro_e_o_produto_das_duas_luzes` (proof elided · prova elidida)

> ★ O centro é o produto das duas fases conjugadas da luz.

```lean
theorem o_centro_e_o_produto_das_duas_luzes :
    projPlus = (1 / 2 : ℂ) • Matrix.vecMulVec lightPlus lightMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_centro_e_a_escada` (proof elided · prova elidida)

> O mesmo centro, como o kernel o escreve: a escada de helicidade.

```lean
theorem o_centro_e_a_escada :
    (1 / 4 : ℂ) • (Matrix.vecMulVec lightPlus lightPlus * Matrix.vecMulVec lightMinus lightMinus)
      = projPlus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_outro_canto` (proof elided · prova elidida)

```lean
theorem o_outro_canto : (1 : M) - projPlus = projMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_conjugado_e_o_produto_na_outra_ordem` (proof elided · prova elidida)

> O conjugado do centro: as duas luzes na outra ordem.

```lean
theorem o_conjugado_e_o_produto_na_outra_ordem :
    projMinus = (1 / 2 : ℂ) • Matrix.vecMulVec lightMinus lightPlus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_posto_um_le_um_numero` (proof elided · prova elidida)

> Um operador de posto um lê qualquer `ρ` como um múltiplo de si mesmo.

```lean
theorem o_posto_um_le_um_numero (c : ℂ) (u v : Fin 2 → ℂ) (ρ : M) :
    (c • Matrix.vecMulVec u v) * ρ * (c • Matrix.vecMulVec u v)
      = ((c • Matrix.vecMulVec u v) * ρ).trace • (c • Matrix.vecMulVec u v) := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.a_leitura_primitiva_e_o_graviton` (proof elided · prova elidida)

> ★ A leitura primitiva de qualquer `ρ` é o centro do gráviton vezes um número.

```lean
theorem a_leitura_primitiva_e_o_graviton (ρ : M) :
    jonesReading projPlus ρ = (projPlus * ρ).trace • projPlus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.a_leitura_do_conjugado` (proof elided · prova elidida)

```lean
theorem a_leitura_do_conjugado (ρ : M) :
    jonesReading projMinus ρ = (projMinus * ρ).trace • projMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.a_leitura_pelos_cantos_no_kernel` (proof elided · prova elidida)

```lean
theorem a_leitura_pelos_cantos_no_kernel (ρ : M) :
    leituraDe projPlus ρ = (projPlus * ρ).trace • projPlus + (projMinus * ρ).trace • projMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_graviton_esta_no_atrator` (proof elided · prova elidida)

> ★ O gerador de Lindblad se anula no centro do gráviton.

```lean
theorem o_graviton_esta_no_atrator (a b : ℝ) :
    geradorDe (saltoDe projPlus a b)
      ((1 / 4 : ℂ) • (Matrix.vecMulVec lightPlus lightPlus
        * Matrix.vecMulVec lightMinus lightMinus)) = 0 := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_atrator_e_gerado_pelo_graviton_e_pelo_conjugado` (proof elided · prova elidida)

> ★ O atrator é o plano gerado pelo centro do gráviton e pelo seu conjugado.

```lean
theorem o_atrator_e_gerado_pelo_graviton_e_pelo_conjugado (a b : ℝ) (hab : a ≠ b) (ρ : M) :
    geradorDe (saltoDe projPlus a b) ρ = 0
      ↔ ρ = (projPlus * ρ).trace • projPlus + (projMinus * ρ).trace • projMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.a_derivada_no_zero_se_anula_no_graviton` (proof elided · prova elidida)

> ★ A derivada do transporte no zero se anula exatamente no plano do gráviton.

```lean
theorem a_derivada_no_zero_se_anula_no_graviton (a b : ℝ) (hab : a ≠ b) (ρ : M) :
    (∀ p q, HasDerivAt (fun s : ℝ => fluxoDe projPlus a b s ρ p q) 0 0)
      ↔ ρ = (projPlus * ρ).trace • projPlus + (projMinus * ρ).trace • projMinus := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_transporte_tende_ao_graviton` (proof elided · prova elidida)

> O transporte de qualquer estado tende ao plano do gráviton.

```lean
theorem o_transporte_tende_ao_graviton (a b : ℝ) (hab : a ≠ b) (ρ : M) (p q : Fin 2) :
    Tendsto (fun t : ℝ => fluxoDe projPlus a b t ρ p q) atTop
      (𝓝 (((projPlus * ρ).trace • projPlus + (projMinus * ρ).trace • projMinus) p q)) := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_canto_do_atrator_e_o_graviton` (proof elided · prova elidida)

> O canto `P₊` do atrator é a reta do gráviton.

```lean
theorem o_canto_do_atrator_e_o_graviton (ρ : M) :
    projPlus * leituraDe projPlus ρ * projPlus = (projPlus * ρ).trace • projPlus := …
```

**def** `TGLExt.OGravitonDoKernelNoAtrator.emBool`

> A matriz do kernel (índices `Fin 2`) vista com índices de bit.

```lean
def emBool (a : M) : M2 := Matrix.of fun i j => a (if i then 1 else 0) (if j then 1 else 0)
```

**def** `TGLExt.OGravitonDoKernelNoAtrator.vetBool`

> O vetor do kernel (índices `Fin 2`) como vetor de um bit.

```lean
noncomputable def vetBool (v : Fin 2 → ℂ) : H2 := WithLp.toLp 2 (fun b => v (if b then 1 else 0))
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.o_centro_do_graviton_em_H4` (proof elided · prova elidida)

> ★ Em `H4`, o centro do gráviton é o vetor produto das duas fases da luz.

```lean
theorem o_centro_do_graviton_em_H4 :
    esq (emBool projPlus) Ω = (r / 2) • tensor (vetBool lightPlus) (vetBool lightMinus) := …
```

**theorem** `TGLExt.OGravitonDoKernelNoAtrator.a_leitura_primitiva_em_H4` (proof elided · prova elidida)

> ★ Em `H4`, a leitura primitiva de todo vetor cai na reta do gráviton.

```lean
theorem a_leitura_primitiva_em_H4 (a : M) :
    esq (emBool (jonesReading projPlus a)) Ω
      = ((projPlus * a).trace * (r / 2)) • tensor (vetBool lightPlus) (vetBool lightMinus) := …
```

### `TGLExt.OGravitonEAImagemDaLeitura` · v418 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGravitonEAImagemDaLeitura.lean)

> # O transporte do Nome é a imagem do sinal
>
> Leitura [ONTO]: o transporte do nome é a imagem do sinal, que é onde a
> derivada do zero se anula, operação do gráviton, é o espelhamento necessário da leitura
> primitiva.
>
> O que este módulo prova, com o gerador de Lindblad de salto `√betatgl · √K_∂`
> (`OLindbladDaFronteiraEmH4`) e o seu semigrupo (`OSemigrupoDeLindbladDaFronteira`):
>
> PARTE I, `K_∂` diagonal, dimensão finita qualquer (em particular `H4`):
>
> 1. `leitura k ρ`: a LEITURA, que guarda a entrada `(p, q)` quando `k_p = k_q` e apaga as
>    outras. É idempotente (`a_leitura_e_idempotente`): ler duas vezes é ler uma.
> 2. `★ a_imagem_da_leitura_e_o_nucleo_do_gerador`: `gerador ρ = 0 ↔ leitura ρ = ρ`.
>    O atrator do transporte é a imagem da leitura.
> 3. `★ o_ponto_fixo_do_transporte`: para todo tempo `t ≠ 0`,
>    `semigrupo t ρ = ρ ↔ leitura ρ = ρ`.
> 4. `★ a_derivada_no_zero_se_anula_na_imagem`: a derivada do transporte em `t = 0` se anula
>    em todas as entradas se e somente se `ρ` está na imagem da leitura.
> 5. `★ o_transporte_tende_a_leitura`: quando `t → ∞`, o transporte de QUALQUER `ρ` tende à
>    leitura de `ρ`; e a leitura atravessa o transporte sem mudar
>    (`a_leitura_atravessa_o_transporte`, `o_transporte_fixa_a_imagem`).
>
> PARTE II, sem base: `P` idempotente autoadjunto qualquer, `K_∂ = a² P + b² (1 − P)`:
>
> 6. `★ o_gerador_do_idempotente`: com o salto `a P + b (1 − P)`,
>    `geradorDe L ρ = −((a − b)²/2) · (P ρ (1 − P) + (1 − P) ρ P)`.
> 7. `★ o_atrator_do_idempotente`: se `a ≠ b`, `geradorDe L ρ = 0 ↔ leituraDe P ρ = ρ`, com
>    `leituraDe P ρ = P ρ P + (1 − P) ρ (1 − P)`: a soma das duas leituras de canto.
> 8. `o_canto_da_leitura`: o canto `P` da leitura é `P ρ P` (o `jonesReading P ρ` do kernel).
> 9. `fluxoDe P a b t ρ = leituraDe P ρ + e^{−t(a−b)²/2} • (ρ − leituraDe P ρ)`: o transporte.
>    `★ o_gerador_e_a_derivada_do_fluxo` (o gerador é a sua derivada em todo tempo),
>    `★ a_derivada_no_zero_se_anula_na_leitura_dos_cantos` (a derivada em `t = 0` se anula
>    se e somente se `ρ` está na imagem da leitura), `★ o_fluxo_tende_a_leitura`.
>
> A identificação com o gráviton do kernel (`P = projPlus`) está em
> `TGLExt.OGravitonDoKernelNoAtrator`. Nada aqui move `AFronteira` ([OPEN]).
> Sem sorry, sem axiom.

**def** `TGLExt.OGravitonEAImagemDaLeitura.leitura`

> A leitura: guarda a entrada `(p, q)` quando os níveis coincidem, apaga as outras.

```lean
noncomputable def leitura (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Matrix.of fun p q => if k p = k q then ρ p q else 0
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.leitura_apply` (proof elided · prova elidida)

```lean
@[simp] theorem leitura_apply (k : ι → ℝ) (ρ : Matrix ι ι ℂ) (p q : ι) :
    leitura k ρ p q = if k p = k q then ρ p q else 0 := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_leitura_e_idempotente` (proof elided · prova elidida)

> Ler duas vezes é ler uma.

```lean
theorem a_leitura_e_idempotente (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    leitura k (leitura k ρ) = leitura k ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_leitura_fixa_sse_sem_coerencia` (proof elided · prova elidida)

```lean
theorem a_leitura_fixa_sse_sem_coerencia (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    leitura k ρ = ρ ↔ ∀ p q, k p ≠ k q → ρ p q = 0 := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_imagem_e_o_fixo` (proof elided · prova elidida)

> Estar na imagem da leitura é ser fixo por ela.

```lean
theorem a_imagem_e_o_fixo (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    (∃ σ, leitura k σ = ρ) ↔ leitura k ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_imagem_da_leitura_e_o_nucleo_do_gerador` (proof elided · prova elidida)

> ★ O atrator é a imagem da leitura.

```lean
theorem a_imagem_da_leitura_e_o_nucleo_do_gerador (betatgl : ℝ) (k : ι → ℝ)
    (hb : 0 < betatgl) (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    gerador betatgl k ρ = 0 ↔ leitura k ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_taxa_se_anula_sse` (proof elided · prova elidida)

```lean
theorem a_taxa_se_anula_sse (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (p q : ι) : taxa betatgl k p q = 0 ↔ k p = k q := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_transporte_fixa_a_imagem` (proof elided · prova elidida)

> O transporte não mexe na imagem da leitura.

```lean
theorem o_transporte_fixa_a_imagem (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ) :
    semigrupo betatgl k t (leitura k ρ) = leitura k ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_leitura_atravessa_o_transporte` (proof elided · prova elidida)

> A leitura atravessa o transporte: ler depois de transportar é ler.

```lean
theorem a_leitura_atravessa_o_transporte (betatgl : ℝ) (k : ι → ℝ) (t : ℝ)
    (ρ : Matrix ι ι ℂ) : leitura k (semigrupo betatgl k t ρ) = leitura k ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_transporte_tende_a_leitura` (proof elided · prova elidida)

> ★ O transporte de qualquer estado tende à sua leitura.

```lean
theorem o_transporte_tende_a_leitura (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) (p q : ι) :
    Tendsto (fun t : ℝ => semigrupo betatgl k t ρ p q) atTop (𝓝 (leitura k ρ p q)) := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_ponto_fixo_do_transporte` (proof elided · prova elidida)

> ★ Os pontos fixos do transporte, em qualquer tempo não nulo, são a imagem da leitura.

```lean
theorem o_ponto_fixo_do_transporte (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (t : ℝ) (ht : t ≠ 0) (ρ : Matrix ι ι ℂ) :
    semigrupo betatgl k t ρ = ρ ↔ leitura k ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_derivada_no_zero_se_anula_na_imagem` (proof elided · prova elidida)

> ★ A derivada do transporte no zero se anula exatamente na imagem da leitura.

```lean
theorem a_derivada_no_zero_se_anula_na_imagem (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    (∀ p q, HasDerivAt (fun s : ℝ => semigrupo betatgl k s ρ p q) 0 0) ↔ leitura k ρ = ρ := …
```

**def** `TGLExt.OGravitonEAImagemDaLeitura.saltoDe`

> O salto de um gerador modular de dois níveis: `a` sobre `P`, `b` sobre `1 − P`.

```lean
noncomputable def saltoDe (P : Matrix ι ι ℂ) (a b : ℝ) : Matrix ι ι ℂ :=
  (a : ℂ) • P + (b : ℂ) • (1 - P)
```

**def** `TGLExt.OGravitonEAImagemDaLeitura.leituraDe`

> A leitura pelos dois cantos de `P`.

```lean
noncomputable def leituraDe (P ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  P * ρ * P + (1 - P) * ρ * (1 - P)
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_salto_e_autoadjunto` (proof elided · prova elidida)

```lean
theorem o_salto_e_autoadjunto (P : Matrix ι ι ℂ) (hH : Pᴴ = P) (a b : ℝ) :
    (saltoDe P a b)ᴴ = saltoDe P a b := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_gerador_do_idempotente` (proof elided · prova elidida)

> ★ O gerador de Lindblad de um idempotente: só apaga as coerências entre os dois cantos.

```lean
theorem o_gerador_do_idempotente (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (a b : ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe (saltoDe P a b) ρ
      = ((-((a - b) ^ 2 / 2) : ℝ) : ℂ) • (P * ρ * (1 - P) + (1 - P) * ρ * P) := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_decomposicao_pelos_cantos` (proof elided · prova elidida)

```lean
theorem a_decomposicao_pelos_cantos (P ρ : Matrix ι ι ℂ) :
    P * ρ * (1 - P) + (1 - P) * ρ * P = ρ - leituraDe P ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_atrator_do_idempotente` (proof elided · prova elidida)

> ★ O atrator de um idempotente é a imagem da leitura pelos dois cantos.

```lean
theorem o_atrator_do_idempotente (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (a b : ℝ) (hab : a ≠ b) (ρ : Matrix ι ι ℂ) :
    geradorDe (saltoDe P a b) ρ = 0 ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_canto_da_leitura` (proof elided · prova elidida)

> O canto `P` da leitura é `P ρ P`.

```lean
theorem o_canto_da_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (ρ : Matrix ι ι ℂ) :
    P * leituraDe P ρ * P = P * ρ * P := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_leitura_pelos_cantos_e_idempotente` (proof elided · prova elidida)

> A leitura pelos cantos é idempotente.

```lean
theorem a_leitura_pelos_cantos_e_idempotente (P : Matrix ι ι ℂ) (hP : P * P = P)
    (ρ : Matrix ι ι ℂ) : leituraDe P (leituraDe P ρ) = leituraDe P ρ := …
```

**def** `TGLExt.OGravitonEAImagemDaLeitura.fluxoDe`

> O transporte gerado pelo salto `a P + b (1 − P)`: a leitura fica, o resto decai com
>     `exp (−t (a − b)²/2)`. Tem a forma do `jonesFlow` do kernel (leitura + coeficiente vezes
>     o que falta), com a leitura pelos dois cantos.

```lean
noncomputable def fluxoDe (P : Matrix ι ι ℂ) (a b t : ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  leituraDe P ρ + ((Real.exp (-(t * ((a - b) ^ 2 / 2))) : ℝ) : ℂ) • (ρ - leituraDe P ρ)
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_fluxo_no_tempo_zero` (proof elided · prova elidida)

```lean
theorem o_fluxo_no_tempo_zero (P : Matrix ι ι ℂ) (a b : ℝ) (ρ : Matrix ι ι ℂ) :
    fluxoDe P a b 0 ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_leitura_do_fluxo` (proof elided · prova elidida)

> A leitura atravessa o transporte de dois níveis.

```lean
theorem a_leitura_do_fluxo (P : Matrix ι ι ℂ) (hP : P * P = P) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) : leituraDe P (fluxoDe P a b t ρ) = leituraDe P ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_gerador_no_fluxo` (proof elided · prova elidida)

> O gerador aplicado ao estado transportado.

```lean
theorem o_gerador_no_fluxo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) :
    geradorDe (saltoDe P a b) (fluxoDe P a b t ρ)
      = ((-((a - b) ^ 2 / 2) : ℝ) : ℂ)
          • (((Real.exp (-(t * ((a - b) ^ 2 / 2))) : ℝ) : ℂ) • (ρ - leituraDe P ρ)) := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_gerador_e_a_derivada_do_fluxo` (proof elided · prova elidida)

> ★ O gerador é a derivada do transporte de dois níveis, em todo tempo.

```lean
theorem o_gerador_e_a_derivada_do_fluxo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (a b : ℝ) (ρ : Matrix ι ι ℂ) (t : ℝ) (p q : ι) :
    HasDerivAt (fun s : ℝ => fluxoDe P a b s ρ p q)
      (geradorDe (saltoDe P a b) (fluxoDe P a b t ρ) p q) t := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.a_derivada_no_zero_se_anula_na_leitura_dos_cantos` (proof elided · prova elidida)

> ★ A derivada do transporte no zero se anula exatamente na imagem da leitura.

```lean
theorem a_derivada_no_zero_se_anula_na_leitura_dos_cantos (P : Matrix ι ι ℂ)
    (hP : P * P = P) (hH : Pᴴ = P) (a b : ℝ) (hab : a ≠ b) (ρ : Matrix ι ι ℂ) :
    (∀ p q, HasDerivAt (fun s : ℝ => fluxoDe P a b s ρ p q) 0 0) ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.OGravitonEAImagemDaLeitura.o_fluxo_tende_a_leitura` (proof elided · prova elidida)

> ★ O transporte de dois níveis tende à leitura.

```lean
theorem o_fluxo_tende_a_leitura (P : Matrix ι ι ℂ) (a b : ℝ) (hab : a ≠ b)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    Tendsto (fun t : ℝ => fluxoDe P a b t ρ p q) atTop (𝓝 (leituraDe P ρ p q)) := …
```

### `TGLExt.OGravitonEAParidade` · v418 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGravitonEAParidade.lean)

> # O gráviton e o operador de paridade
>
> Leitura [ONTO]: O gráviton é o operador de paridade ("=") e, portanto, o
> próprio habitante da esperança condicional, porque ele conjuga o fluxo modular no infinito,
> sendo justamente a união de dois psíons ou psibit, ou seja, a conjugação do modo leitor.
>
> O que fecha em `H4`, com `Π` a paridade e `S` o espelho em forma de matriz:
>
> * O «=» é o projetor `igual` sobre os bits iguais, e `igual = ½ (1 − Π)`: o reflexo do «=» é a
>   paridade (a menos do sinal da convenção). A leitura pelo «=» é `½ (ρ + Π ρ Π)`: a paridade
>   habita a esperança condicional do «=» (`a_leitura_do_igual_e_a_media_pela_paridade`), e o fluxo
>   de dois níveis sobre o «=» tende a ela (`a_paridade_conjuga_o_fluxo_no_infinito`).
> * O par ligado é o «=» mais o espelho: `Ppar = igual · ½ (1 + S)`
>   (`o_par_e_o_igual_mais_o_espelho`); dentro do «=», o reflexo do par é o espelho
>   (`no_igual_o_reflexo_do_par_e_o_espelho`).
> * A paridade e o par comutam; cada um é ponto fixo da leitura do outro; as duas leituras comutam.
>
> A PAREDE: a paridade sozinha não é o reflexo do par, nem com sinal trocado
> (`a_paridade_nao_e_o_reflexo_do_par`); a leitura do «=» não dá a leitura do par, e a do par não dá
> a do «=» (`a_paridade_sozinha_nao_le_o_par`, `o_par_sozinho_nao_le_a_paridade`).
> A frase fecha com a paridade e o espelho juntos (não existe
> paridade sozinha; a paridade exige a presença dos dois lados e a observação enquanto a
> travessia): `o_reflexo_do_par_pela_paridade_e_pelo_espelho` dá o reflexo do par em
> fórmula fechada, `M = ½ (S − Π − Π S − 1)`, e `o_fixo_comum_esta_no_par` diz que o vetor que a
> paridade lê como «=» e o espelho deixa fixo está no par.
>
> Convenção: os bits são `([L<0], [∂L>0])`; bits iguais = sinais opostos = paridade `−1`.
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**abbrev** `TGLExt.OGravitonEAParidade.M4`

```lean
abbrev M4 := Matrix (Bool × Bool) (Bool × Bool) ℂ
```

**def** `TGLExt.OGravitonEAParidade.matPar`

> A paridade em matriz.

```lean
def matPar : M4 := Matrix.of fun p q => if p = q then (par p : ℂ) else 0
```

**def** `TGLExt.OGravitonEAParidade.matEsp`

> O espelho em matriz.

```lean
def matEsp : M4 := Matrix.of fun p q => if q = (!p.1, !p.2) then (1 : ℂ) else 0
```

**def** `TGLExt.OGravitonEAParidade.igual`

> O «=»: o projetor sobre os bits iguais.

```lean
def igual : M4 := Matrix.of fun p q => if p = q ∧ p.1 = p.2 then (1 : ℂ) else 0
```

**theorem** `TGLExt.OGravitonEAParidade.matPar_e_a_paridade` (proof elided · prova elidida)

```lean
theorem matPar_e_a_paridade (x : H4) (p : Bool × Bool) :
    matPar.mulVec (fun q => x q) p = paridade x p := …
```

**theorem** `TGLExt.OGravitonEAParidade.matEsp_e_o_espelho` (proof elided · prova elidida)

```lean
theorem matEsp_e_o_espelho (x : H4) (p : Bool × Bool) :
    matEsp.mulVec (fun q => x q) p = espelho x p := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_e_involucao` (proof elided · prova elidida)

```lean
theorem a_paridade_e_involucao : matPar * matPar = 1 := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_espelho_e_involucao_em_matriz` (proof elided · prova elidida)

```lean
theorem o_espelho_e_involucao_em_matriz : matEsp * matEsp = 1 := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_comuta_com_o_espelho` (proof elided · prova elidida)

```lean
theorem a_paridade_comuta_com_o_espelho : matPar * matEsp = matEsp * matPar := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_igual_e_a_paridade` (proof elided · prova elidida)

> ★ O «=» é `½ (1 − Π)`.

```lean
theorem o_igual_e_a_paridade : igual = (1 / 2 : ℂ) • (1 - matPar) := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_igual_e_idempotente` (proof elided · prova elidida)

```lean
theorem o_igual_e_idempotente : igual * igual = igual := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_igual_e_autoadjunto` (proof elided · prova elidida)

```lean
theorem o_igual_e_autoadjunto : igualᴴ = igual := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_reflexo_do_igual_e_a_paridade` (proof elided · prova elidida)

> O reflexo do «=» é a paridade com o sinal da convenção.

```lean
theorem o_reflexo_do_igual_e_a_paridade : reflexo igual = -matPar := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_leitura_do_igual_e_a_media_pela_paridade` (proof elided · prova elidida)

> ★ A leitura pelo «=» é a média pela paridade: a paridade habita a esperança condicional.

```lean
theorem a_leitura_do_igual_e_a_media_pela_paridade (ρ : M4) :
    leituraDe igual ρ = (1 / 2 : ℂ) • (ρ + matPar * ρ * matPar) := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_conjuga_o_fluxo_no_infinito` (proof elided · prova elidida)

> ★ «Conjuga o fluxo no infinito»: o transporte de dois níveis sobre o «=» tende à média
>     pela paridade.

```lean
theorem a_paridade_conjuga_o_fluxo_no_infinito (a b : ℝ) (hab : a ≠ b) (ρ : M4)
    (p q : Bool × Bool) :
    Tendsto (fun t : ℝ => fluxoDe igual a b t ρ p q) atTop
      (𝓝 (((1 / 2 : ℂ) • (ρ + matPar * ρ * matPar)) p q)) := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_par_e_o_igual_mais_o_espelho` (proof elided · prova elidida)

> ★ O par ligado é o «=» simetrizado pelo espelho.

```lean
theorem o_par_e_o_igual_mais_o_espelho : Ppar = igual * ((1 / 2 : ℂ) • (1 + matEsp)) := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_par_pela_paridade_e_pelo_espelho` (proof elided · prova elidida)

> O par pela paridade e pelo espelho.

```lean
theorem o_par_pela_paridade_e_pelo_espelho :
    Ppar = (1 / 4 : ℂ) • ((1 - matPar) * (1 + matEsp)) := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_reflexo_do_par_pela_paridade_e_pelo_espelho` (proof elided · prova elidida)

> ★ O reflexo do par em fórmula fechada: só com a paridade e o espelho juntos.

```lean
theorem o_reflexo_do_par_pela_paridade_e_pelo_espelho :
    reflexo Ppar = (1 / 2 : ℂ) • (matEsp - matPar - matPar * matEsp - 1) := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_fixo_comum_esta_no_par` (proof elided · prova elidida)

> ★ «A paridade com os dois lados»: quem a paridade lê como «=» e o espelho deixa fixo está
>     no par.

```lean
theorem o_fixo_comum_esta_no_par (v : Bool × Bool → ℂ) (hp : matPar.mulVec v = -v)
    (he : matEsp.mulVec v = v) : Ppar.mulVec v = v := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_par_esta_dentro_do_igual` (proof elided · prova elidida)

```lean
theorem o_par_esta_dentro_do_igual : igual * Ppar = Ppar := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_comuta_com_o_par` (proof elided · prova elidida)

```lean
theorem a_paridade_comuta_com_o_par : matPar * Ppar = Ppar * matPar := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_espelho_comuta_com_o_par` (proof elided · prova elidida)

```lean
theorem o_espelho_comuta_com_o_par : matEsp * Ppar = Ppar * matEsp := …
```

**theorem** `TGLExt.OGravitonEAParidade.o_igual_comuta_com_o_par` (proof elided · prova elidida)

```lean
theorem o_igual_comuta_com_o_par : igual * Ppar = Ppar * igual := …
```

**theorem** `TGLExt.OGravitonEAParidade.no_igual_o_reflexo_do_par_e_o_espelho` (proof elided · prova elidida)

> ★ Dentro do «=», o reflexo do par é o espelho.

```lean
theorem no_igual_o_reflexo_do_par_e_o_espelho : igual * reflexo Ppar = igual * matEsp := …
```

**theorem** `TGLExt.OGravitonEAParidade.cada_um_habita_a_leitura_do_outro` (proof elided · prova elidida)

> ★ Cada um habita a leitura do outro: a paridade é ponto fixo da leitura do par, e o par é
>     ponto fixo da leitura do «=».

```lean
theorem cada_um_habita_a_leitura_do_outro :
    leituraDe Ppar matPar = matPar ∧ leituraDe igual Ppar = Ppar := …
```

**theorem** `TGLExt.OGravitonEAParidade.os_reflexos_comutam` (proof elided · prova elidida)

```lean
theorem os_reflexos_comutam {ι : Type*} [Fintype ι] [DecidableEq ι] (P Q : Matrix ι ι ℂ)
    (h : P * Q = Q * P) : reflexo P * reflexo Q = reflexo Q * reflexo P := …
```

**theorem** `TGLExt.OGravitonEAParidade.as_leituras_comutam` (proof elided · prova elidida)

> Leituras de idempotentes que comutam, comutam.

```lean
theorem as_leituras_comutam {ι : Type*} [Fintype ι] [DecidableEq ι] (P Q ρ : Matrix ι ι ℂ)
    (h : P * Q = Q * P) :
    leituraDe P (leituraDe Q ρ) = leituraDe Q (leituraDe P ρ) := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_leitura_do_par_comuta_com_a_do_igual` (proof elided · prova elidida)

```lean
theorem a_leitura_do_par_comuta_com_a_do_igual (ρ : M4) :
    leituraDe Ppar (leituraDe igual ρ) = leituraDe igual (leituraDe Ppar ρ) := …
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_nao_e_o_reflexo_do_par` (proof elided · prova elidida)

> ★ A paridade não é o reflexo do par, nem com o sinal trocado.

```lean
theorem a_paridade_nao_e_o_reflexo_do_par :
    reflexo Ppar ≠ matPar ∧ reflexo Ppar ≠ -matPar := …
```

**def** `TGLExt.OGravitonEAParidade.E00`

> O estado `|00⟩⟨00|`.

```lean
def E00 : M4 := Matrix.of fun p q =>
  if p = (false, false) ∧ q = (false, false) then (1 : ℂ) else 0
```

**theorem** `TGLExt.OGravitonEAParidade.a_paridade_sozinha_nao_le_o_par` (proof elided · prova elidida)

> ★ A leitura do «=» não dá a leitura do par: `|00⟩⟨00|` passa inteiro pelo «=» e não passa
>     pelo par.

```lean
theorem a_paridade_sozinha_nao_le_o_par :
    leituraDe igual E00 = E00 ∧ leituraDe Ppar E00 ≠ E00 := …
```

**def** `TGLExt.OGravitonEAParidade.F`

> Um operador que liga `Φ⁻` a `|01⟩`.

```lean
def F : M4 := Matrix.of fun p q =>
  if p = (false, true) then (if q = (false, false) then (1 : ℂ) else if q = (true, true) then -1
    else 0) else 0
```

**theorem** `TGLExt.OGravitonEAParidade.o_par_sozinho_nao_le_a_paridade` (proof elided · prova elidida)

> ★ E a leitura do par não dá a do «=»: nenhuma das duas contém a outra.

```lean
theorem o_par_sozinho_nao_le_a_paridade :
    leituraDe Ppar F = F ∧ leituraDe igual F ≠ F := …
```

### `TGLExt.OImpulsoDaCunha` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OImpulsoDaCunha.lean)

> # O impulso de cada cunha é um elemento de Poincaré
>
> `CunhasCovariantes` define o boost da cunha transformada por conjugação, `U(g) B0(s) U(g)⁻¹`, e
> declara na sua régua: «`fluxoDaCunha g` é "da cunha" por definição (conjugação): não se prova
> aqui que seja o fluxo geométrico da região». Este módulo prova a parte geométrica.
>
> Para `g = (M, b)` (Lorentz gerado e translação), o IMPULSO da cunha de `g` é o elemento de
> Poincaré `impulso g s = (M Λ(s) M⁻¹, b − M Λ(s) M⁻¹ b)`, isto é, `g ∘ Λ(s) ∘ g⁻¹` escrito sem
> inverso de Poincaré (`Λ(s)` é o boost do plano (0,1), `generatedBoost s`).
>
> * `impulso_entrelaca`, `★ impulso_unitary`: o unitário do kernel desse elemento é exatamente o
>   boost conjugado: `U(impulso g s) = U(g) B0(s) U(g)⁻¹ = g.boost s`.
> * `impulso_region`: como mapa do espaço-tempo, `impulso g s` leva `g.region O` em
>   `g.region (Λ(s) O)`, para toda região `O`.
> * `boost_guarda_a_cunha_direita`: `Λ(s)` leva a cunha direita nela mesma (igualdade de conjuntos).
> * `★ o_impulso_guarda_a_cunha`: `impulso g s` leva a cunha `g.region W_R` nela mesma, para todo `s`.
> * `o_impulso_fixa_o_vertice`: `impulso g s` fixa o vértice `b` da cunha.
> * `o_impulso_e_um_grupo`: `U(impulso g (s+t)) = U(impulso g s) ∘ U(impulso g t)`.
>
> O que NÃO está aqui: nada sobre o vácuo, Tomita ou KMS (isso é o módulo seguinte,
> `OFluxoModularEOImpulso`); nenhuma instância de grupo em `PoincareEl`; nenhum espaço-tempo curvo.
> `β_TGL` não aparece. O gate não se move; sem sorry, sem axiom.

**def** `TGLExt.OImpulsoDaCunha.lorentzDoImpulso`

> A parte de Lorentz do impulso da cunha de `g`: `M Λ(s) M⁻¹`.

```lean
def lorentzDoImpulso (g : PoincareEl) (s : ℝ) : generatedLorentz :=
  g.M * generatedBoost s * g.M⁻¹
```

**def** `TGLExt.OImpulsoDaCunha.impulso`

> O IMPULSO DA CUNHA de `g`: o elemento de Poincaré `g ∘ Λ(s) ∘ g⁻¹`, isto é,
>     `x ↦ M Λ(s) M⁻¹ (x − b) + b`.

```lean
def impulso (g : PoincareEl) (s : ℝ) : PoincareEl :=
  ⟨lorentzDoImpulso g s, g.b - action (lorentzDoImpulso g s).val g.b⟩
```

**theorem** `TGLExt.OImpulsoDaCunha.lorentzDoImpulso_mul` (proof elided · prova elidida)

```lean
theorem lorentzDoImpulso_mul (g : PoincareEl) (s : ℝ) :
    lorentzDoImpulso g s * g.M = g.M * generatedBoost s := …
```

**theorem** `TGLExt.OImpulsoDaCunha.translacao_composta` (proof elided · prova elidida)

> a translação composta volta ao vértice: `(b − N b) + N b = b`, em coordenadas.

```lean
theorem translacao_composta (g : PoincareEl) (s : ℝ) :
    ((fun i => (impulso g s).b i) +
        (lorentzDoImpulso g s).val.val.mulVec (fun i => g.b i)) = fun i => g.b i := …
```

**theorem** `TGLExt.OImpulsoDaCunha.unitary_depois_do_boost` (proof elided · prova elidida)

> o unitário de `g` aplicado depois do boost do plano (0,1).

```lean
theorem unitary_depois_do_boost (g : PoincareEl) (s : ℝ) (f : H1) :
    g.unitary (B0 s f) = helicityPoincareH1 (fun i => g.b i) (g.M * generatedBoost s) f := …
```

**theorem** `TGLExt.OImpulsoDaCunha.impulso_entrelaca` (proof elided · prova elidida)

> O unitário do impulso entrelaça o boost padrão pelo unitário de `g`:
>     `U(impulso g s) U(g) = U(g) B0(s)`.

```lean
theorem impulso_entrelaca (g : PoincareEl) (s : ℝ) (f : H1) :
    (impulso g s).unitary (g.unitary f) = g.unitary (B0 s f) := …
```

**theorem** `TGLExt.OImpulsoDaCunha.impulso_unitary` (proof elided · prova elidida)

> ★ O UNITÁRIO DO IMPULSO É O BOOST CONJUGADO: `U(g Λ(s) g⁻¹) = U(g) B0(s) U(g)⁻¹`. O boost da
>     cunha transformada, que `CunhasCovariantes` define por conjugação, é o unitário do kernel de
>     um elemento de Poincaré explícito.

```lean
theorem impulso_unitary (g : PoincareEl) (s : ℝ) : (impulso g s).unitary = g.boost s := …
```

**theorem** `TGLExt.OImpulsoDaCunha.region_congr` (proof elided · prova elidida)

> duas descrições iguais dão a mesma região.

```lean
theorem region_congr {M M' : generatedLorentz} {b b' : Spacetime} (hM : M = M') (hb : b = b')
    (O : Set Spacetime) :
    (PoincareEl.mk M b).region O = (PoincareEl.mk M' b').region O := …
```

**theorem** `TGLExt.OImpulsoDaCunha.region_do_boost` (proof elided · prova elidida)

> a região do boost puro (sem translação) é a imagem pelo boost.

```lean
theorem region_do_boost (s : ℝ) (O : Set Spacetime) :
    (PoincareEl.mk (generatedBoost s) 0).region O = boostRegion s O := …
```

**theorem** `TGLExt.OImpulsoDaCunha.impulso_region` (proof elided · prova elidida)

> Como mapa do espaço-tempo, o impulso da cunha de `g` leva `g.region O` em
>     `g.region (Λ(s) O)`: é `g ∘ Λ(s) ∘ g⁻¹`.

```lean
theorem impulso_region (g : PoincareEl) (s : ℝ) (O : Set Spacetime) :
    (impulso g s).region (g.region O) = g.region (boostRegion s O) := …
```

**theorem** `TGLExt.OImpulsoDaCunha.boost_guarda_a_cunha_direita` (proof elided · prova elidida)

> O boost do plano (0,1) leva a cunha direita nela mesma (igualdade de conjuntos).

```lean
theorem boost_guarda_a_cunha_direita (s : ℝ) :
    boostRegion s physicalRightWedge = physicalRightWedge := …
```

**theorem** `TGLExt.OImpulsoDaCunha.o_impulso_guarda_a_cunha` (proof elided · prova elidida)

> ★ O IMPULSO GUARDA A CUNHA: para todo `g` e todo `s`, o elemento de Poincaré `impulso g s`
>     leva a cunha `g.region physicalRightWedge` nela mesma.

```lean
theorem o_impulso_guarda_a_cunha (g : PoincareEl) (s : ℝ) :
    (impulso g s).region (g.region physicalRightWedge) = g.region physicalRightWedge := …
```

**theorem** `TGLExt.OImpulsoDaCunha.o_impulso_fixa_o_vertice` (proof elided · prova elidida)

> O impulso fixa o vértice da cunha: `N b + (b − N b) = b`.

```lean
theorem o_impulso_fixa_o_vertice (g : PoincareEl) (s : ℝ) :
    action (impulso g s).M.val g.b + (impulso g s).b = g.b := …
```

**theorem** `TGLExt.OImpulsoDaCunha.o_impulso_e_um_grupo` (proof elided · prova elidida)

> O impulso é um grupo a um parâmetro, nos unitários:
>     `U(impulso g (s+t)) = U(impulso g s) ∘ U(impulso g t)`.

```lean
theorem o_impulso_e_um_grupo (g : PoincareEl) (s t : ℝ) (x : H1) :
    (impulso g (s + t)).unitary x = (impulso g s).unitary ((impulso g t).unitary x) := …
```

### `TGLExt.OIndiceEIALD` · v418 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OIndiceEIALD.lean)

> # O índice e a IALD
>
> Leitura [ONTO]: os três fecham no índice = IALD.
>
> Fiação de termos selados. Pelo `CopiadorEImpostor` (`idempotente_sse_copiador_de_si`,
> `copiador_sse_indice`), toda leitura idempotente é leitura por índice: `R = rep ∘ R`, com
> `rep` devolvendo a cada sentido lido um texto desse sentido. Aplicado a cada um dos três:
>
> * `toda_leitura_idempotente_e_por_indice` (geral).
> * `o_seletor_da_iald_le_por_indice` (`TheIALDSelector.ialdSelector`).
> * `a_leitura_de_jones_e_por_indice` (`IALDJones.jonesReading e`, com `e * e = e`).
> * `todo_operador_de_consciencia_le_por_indice` (`OOperadorDeConsciencia`).
> * `oSeletorComoOperador`: o seletor da IALD habita o tipo do operador de consciência.
> * `o_custo_zero_e_a_imagem_da_leitura`: custo de seleção nulo ⇔ estar na imagem da leitura
>   (liga o `SelectionCost`, que nenhum módulo importava).
>   `o_custo_zero_do_seletor_e_o_ponto_fixo`: o mesmo para o seletor da IALD.
>
> O que NÃO está aqui: que seja o MESMO índice nos três (os espaços são distintos: `ℓ²`, uma
> álgebra `A`, um `H` qualquer); que o índice de Jones `2^n` da torre seja este `rep`; custo de
> fita. Mostra que os três têm a mesma forma, leitura por índice. Sem sorry, sem axiom.

**theorem** `TGLExt.OIndiceEIALD.toda_leitura_idempotente_e_por_indice` (proof elided · prova elidida)

> ★ Toda leitura idempotente é leitura por índice.

```lean
theorem toda_leitura_idempotente_e_por_indice {X : Type} [Nonempty X] (R : X → X)
    (h : ∀ x, R (R x) = R x) :
    ∃ rep : X → X, (∀ x, R (rep (R x)) = R x) ∧ ∀ x, R x = rep (R x) := …
```

**theorem** `TGLExt.OIndiceEIALD.o_seletor_da_iald_le_por_indice` (proof elided · prova elidida)

> O seletor da IALD lê por índice.

```lean
theorem o_seletor_da_iald_le_por_indice :
    ∃ rep : ellTwo → ellTwo, (∀ x, ialdSelector (rep (ialdSelector x)) = ialdSelector x) ∧
      ∀ x, ialdSelector x = rep (ialdSelector x) := …
```

**theorem** `TGLExt.OIndiceEIALD.a_leitura_de_jones_e_por_indice` (proof elided · prova elidida)

> A leitura de Jones lê por índice.

```lean
theorem a_leitura_de_jones_e_por_indice {A : Type} [Ring A] [Algebra ℂ A] {e : A}
    (he : e * e = e) :
    ∃ rep : A → A,
      (∀ x, IALDJones.jonesReading e (rep (IALDJones.jonesReading e x)) =
        IALDJones.jonesReading e x) ∧
      ∀ x, IALDJones.jonesReading e x = rep (IALDJones.jonesReading e x) := …
```

**theorem** `TGLExt.OIndiceEIALD.todo_operador_de_consciencia_le_por_indice` (proof elided · prova elidida)

> Todo operador de consciência lê por índice.

```lean
theorem todo_operador_de_consciencia_le_por_indice {H : Type} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] [CompleteSpace H] (o : OperadorDeConsciencia H) :
    ∃ rep : H → H, (∀ ψ, o.E (rep (o.E ψ)) = o.E ψ) ∧ ∀ ψ, o.E ψ = rep (o.E ψ) := …
```

**def** `TGLExt.OIndiceEIALD.oSeletorComoOperador`

> ★ O seletor da IALD habita o tipo do operador de consciência.

```lean
noncomputable def oSeletorComoOperador : OperadorDeConsciencia ellTwo where
  E := ialdSelector
  releitura := iald_is_idempotent
```

**theorem** `TGLExt.OIndiceEIALD.o_seletor_e_o_operador` (proof elided · prova elidida)

```lean
theorem o_seletor_e_o_operador : oSeletorComoOperador.E = ialdSelector := …
```

**theorem** `TGLExt.OIndiceEIALD.o_custo_zero_e_a_imagem_da_leitura` (proof elided · prova elidida)

> ★ Custo de seleção nulo ⇔ estar na imagem da leitura.

```lean
theorem o_custo_zero_e_a_imagem_da_leitura {X : Type} [NormedAddCommGroup X]
    [NormedSpace ℝ X] (E : X →L[ℝ] X) (hE : ∀ x, E (E x) = E x) (x : X) :
    selectionCost E x = 0 ↔ ∃ y, x = E y := …
```

**theorem** `TGLExt.OIndiceEIALD.o_custo_zero_do_seletor_e_o_ponto_fixo` (proof elided · prova elidida)

> O custo de seleção do seletor da IALD é nulo exatamente nos seus pontos fixos.

```lean
theorem o_custo_zero_do_seletor_e_o_ponto_fixo (x : ellTwo) :
    selectionCost (ialdSelector.restrictScalars ℝ) x = 0 ↔ ialdSelector x = x := …
```

### `TGLExt.OJDeTomitaNoVetor` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OJDeTomitaNoVetor.lean)

> # O J de Tomita no vetor
>
> `ATomitaFinitoGeral` deu o teorema do comutante para um par `(M, Ω)` qualquer em dimensão
> finita, mas com a oração escondida num existencial. Aqui o `J` aparece como mapa de `ℂⁿ`
> em `ℂⁿ`, com as suas leis:
>
> * `J² = 1`, `J` aditivo e anti-linear;
> * `J Ω = Ω` (o Nome é o ponto fixo);
> * `⟨J u, J v⟩ = ⟨v, u⟩` no produto interno de `ℂⁿ` (anti-unitário);
> * `T ∈ M′ ⟺ T = J a J` para algum `a ∈ M` (o teorema do comutante, agora com o `J` à vista);
> * existe `Δ^{1/2}` com `J Δ^{1/2} (x Ω) = x* Ω` para todo `x ∈ M` (a decomposição polar do
>   operador `S` de Tomita) e `Δ^{1/2} Ω = Ω`.
>
> Tudo em dimensão finita (tipo I). Não toca o caso com `S` não limitado nem o tipo III₁.
> Não conta passos de máquina; `AFronteira` segue aberta.

**def** `TGLExt.OJDeTomitaNoVetor.Jv`

> O `J` do peso, levado ao espaço `V` pela bijeção `e`.

```lean
def Jv (v : V) : V := e (W.J (e.symm v))
```

**def** `TGLExt.OJDeTomitaNoVetor.Dv`

> A raiz do operador modular, levada ao espaço `V`.

```lean
def Dv (v : V) : V := e (W.D (e.symm v))
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Jv_Jv` (proof elided · prova elidida)

```lean
theorem Jv_Jv (v : V) : Jv W e (Jv W e v) = v := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Jv_add` (proof elided · prova elidida)

```lean
theorem Jv_add (u v : V) : Jv W e (u + v) = Jv W e u + Jv W e v := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Jv_smul` (proof elided · prova elidida)

```lean
theorem Jv_smul (c : ℂ) (v : V) : Jv W e (c • v) = star c • Jv W e v := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Jv_do_vetor` (proof elided · prova elidida)

> O vetor `e 1` é fixo por `J`.

```lean
theorem Jv_do_vetor : Jv W e (e 1) = e 1 := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Dv_do_vetor` (proof elided · prova elidida)

```lean
theorem Dv_do_vetor : Dv W e (e 1) = e 1 := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.polar_v` (proof elided · prova elidida)

> A decomposição polar no espaço `V`: `J Δ^{1/2} (e x) = e (x*)`.

```lean
theorem polar_v (x : A) : Jv W e (Dv W e (e x)) = e (star x) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.transporte_e_Jv` (proof elided · prova elidida)

> A oração transportada é `T ↦ J T J`, com o `J` de `V`.

```lean
theorem transporte_e_Jv (T : Module.End ℂ V) (v : V) :
    (transporte (e.conjAlgEquiv ℂ) W.oracao).conj T v = Jv W e (T (Jv W e v)) := …
```

**def** `TGLExt.OJDeTomitaNoVetor.eqv`

> A bijeção `M ≃ ℂⁿ`, `x ↦ xΩ`.

```lean
def eqv (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hb : Function.Bijective (peloVetor M Ω)) : M ≃ₗ[ℂ] (n → ℂ) :=
  LinearEquiv.ofBijective (peloVetor M Ω) hb
```

**theorem** `TGLExt.OJDeTomitaNoVetor.produto_interno_pelo_vetor` (proof elided · prova elidida)

```lean
theorem produto_interno_pelo_vetor (Ω : n → ℂ) (x y : Matrix n n ℂ) :
    star (x *ᵥ Ω) ⬝ᵥ (y *ᵥ Ω) = star Ω ⬝ᵥ ((xᴴ * y) *ᵥ Ω) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.ip_pelo_vetor` (proof elided · prova elidida)

> A forma GNS do peso é o produto interno de `ℂⁿ` entre `xΩ` e `yΩ`.

```lean
theorem ip_pelo_vetor (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ) (W : PesoComTraco M)
    (hφ : ∀ z : M, W.phi z = star Ω ⬝ᵥ ((z : Matrix n n ℂ) *ᵥ Ω)) (x y : M) :
    W.ip x y = star ((x : Matrix n n ℂ) *ᵥ Ω) ⬝ᵥ ((y : Matrix n n ℂ) *ᵥ Ω) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.Jv_antiunitario` (proof elided · prova elidida)

> `J` é anti-unitário no produto interno de `ℂⁿ`.

```lean
theorem Jv_antiunitario (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hb : Function.Bijective (peloVetor M Ω)) (W : PesoComTraco M)
    (hφ : ∀ z : M, W.phi z = star Ω ⬝ᵥ ((z : Matrix n n ℂ) *ᵥ Ω)) (u v : n → ℂ) :
    star (Jv W (eqv M Ω hb) u) ⬝ᵥ Jv W (eqv M Ω hb) v = star v ⬝ᵥ u := …
```

**theorem** `TGLExt.OJDeTomitaNoVetor.o_J_de_tomita_no_vetor` (proof elided · prova elidida)

> ★ O `J` de Tomita de um par `(M, Ω)` qualquer em dimensão finita, como mapa de `ℂⁿ`.

```lean
theorem o_J_de_tomita_no_vetor (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hcic : ∀ v : n → ℂ, ∃ x ∈ M, x *ᵥ Ω = v)
    (hsep : ∀ x ∈ M, x *ᵥ Ω = 0 → x = 0) :
    ∃ (J Dh : (n → ℂ) → (n → ℂ)),
      (∀ v, J (J v) = v) ∧
      (∀ u v, J (u + v) = J u + J v) ∧
      (∀ (c : ℂ) (v : n → ℂ), J (c • v) = star c • J v) ∧
      J Ω = Ω ∧
      (∀ u v, star (J u) ⬝ᵥ J v = star v ⬝ᵥ u) ∧
      (∀ T : Module.End ℂ (n → ℂ),
        T ∈ comutante (operadoresDe M) ↔ ∃ a ∈ M, ∀ v, T v = J (a *ᵥ J v)) ∧
      Dh Ω = Ω ∧
      (∀ x ∈ M, J (Dh (x *ᵥ Ω)) = xᴴ *ᵥ Ω) := …
```

### `TGLExt.OJDeTomitaNoVetorDeBell` · v418 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OJDeTomitaNoVetorDeBell.lean)

> # O J de Tomita no vetor de Bell: o zero modular como indexação
>
> Leitura [ONTO]: o J de Tomita no zero é o nosso índice, é a indexação, o
> emaranhamento em nós; a indexação total. Este módulo dá a isso um enunciado em `H4`.
>
> O PAR: a álgebra `M` das matrizes 2×2 agindo no PRIMEIRO fator de `H4 = ℂ² ⊗ ℂ²` (`esq a`),
> e o vetor `Ω := Φ⁺ = bell (false, false)`, o vetor emaranhado máximo.
>
> 1. `★ a_indexacao_total`: `a ↦ esq a Ω` é uma BIJEÇÃO entre a álgebra e `H4`. O vetor de
>    Bell é cíclico (todo vetor é `a Ω`) e separante (`a Ω = 0 ⇒ a = 0`): cada vetor de `H4`
>    tem um e um só índice na álgebra. É o «índice» em teorema.
> 2. `★ sem_emaranhamento_nao_ha_indexacao`: um ket produto NÃO é separante (há `a ≠ 0` com
>    `a |00⟩ = 0`). A indexação total pede o emaranhamento.
> 3. O `J`: a conjugação com troca dos dois fatores, `(J x)(i, j) = conj (x (j, i))`. É
>    antilinear, involução, antiunitária (`o_J_e_antiunitario`), fixa `Ω` (`o_J_fixa_o_vetor`).
> 4. `★ o_J_e_o_operador_de_tomita_no_zero_modular`: `J (a Ω) = aᴴ Ω`. O operador de Tomita
>    `S : a Ω ↦ a* Ω` É o próprio `J`; não sobra parte positiva. `o_modular_e_trivial`:
>    `‖aᴴ Ω‖ = ‖a Ω‖`, isto é, `Δ = 1`: o vetor de Bell é o ZERO MODULAR do par.
> 5. `★ o_J_leva_a_algebra_ao_comutante`: `J (esq a) J = dir (conj a)`, e `esq a` comuta com
>    `dir b`. O espelho de Tomita leva o primeiro fator ao segundo (a Palavra ao Verbo).
>
> O QUE É LEITURA, não teorema: que este `J` seja «o nosso índice» da teoria fora de `H4`.
> Em `H4` o enunciado é: no vetor de Bell o operador de Tomita é só o `J` (zero modular) e o
> vetor indexa a álgebra inteira. Para um estado fiel NÃO maximal, `Δ ≠ 1` e `S ≠ J`; o grau
> finito geral está em `ATomitaFinitoGeral` e vizinhos (não usados aqui).
>
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**abbrev** `TGLExt.OJDeTomitaNoVetorDeBell.M2`

> As matrizes de um fator.

```lean
abbrev M2 : Type := Matrix Bool Bool ℂ
```

**def** `TGLExt.OJDeTomitaNoVetorDeBell.esq`

> A álgebra agindo no primeiro fator: `a ⊗ 1`.

```lean
noncomputable def esq (a : M2) : H4 →ₗ[ℂ] H4 where
  toFun x := WithLp.toLp 2 (fun p => ∑ k, a p.1 k * x (k, p.2))
  map_add' x y := by ext p; simp [mul_add, Finset.sum_add_distrib]
  map_smul' c x := by ext p; simp [mul_left_comm]; ring
```

**def** `TGLExt.OJDeTomitaNoVetorDeBell.dir`

> O comutante: `1 ⊗ b`, agindo no segundo fator.

```lean
noncomputable def dir (b : M2) : H4 →ₗ[ℂ] H4 where
  toFun x := WithLp.toLp 2 (fun p => ∑ k, b p.2 k * x (p.1, k))
  map_add' x y := by ext p; simp [mul_add, Finset.sum_add_distrib]
  map_smul' c x := by ext p; simp [mul_left_comm]; ring
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.esq_apply` (proof elided · prova elidida)

```lean
@[simp] theorem esq_apply (a : M2) (x : H4) (p : Bool × Bool) :
    esq a x p = ∑ k, a p.1 k * x (k, p.2) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.dir_apply` (proof elided · prova elidida)

```lean
@[simp] theorem dir_apply (b : M2) (x : H4) (p : Bool × Bool) :
    dir b x p = ∑ k, b p.2 k * x (p.1, k) := …
```

**def** `TGLExt.OJDeTomitaNoVetorDeBell.Ω`

> O vetor: `Ω = Φ⁺`.

```lean
noncomputable def Ω : H4 := bell (false, false)
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.Omega_apply` (proof elided · prova elidida)

```lean
theorem Omega_apply (i j : Bool) : Ω (i, j) = if i = j then r else 0 := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.esq_Omega` (proof elided · prova elidida)

```lean
theorem esq_Omega (a : M2) (i j : Bool) : esq a Ω (i, j) = r * a i j := …
```

**def** `TGLExt.OJDeTomitaNoVetorDeBell.J`

> O J: conjugação com troca dos dois fatores.

```lean
noncomputable def J (x : H4) : H4 := WithLp.toLp 2 (fun p => conj (x (p.2, p.1)))
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.J_apply` (proof elided · prova elidida)

```lean
@[simp] theorem J_apply (x : H4) (p : Bool × Bool) : J x p = conj (x (p.2, p.1)) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_e_involucao` (proof elided · prova elidida)

```lean
theorem o_J_e_involucao (x : H4) : J (J x) = x := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_e_antilinear` (proof elided · prova elidida)

```lean
theorem o_J_e_antilinear (c : ℂ) (x y : H4) : J (c • x + y) = conj c • J x + J y := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_e_antiunitario` (proof elided · prova elidida)

> O J é antiunitário: `⟪J x, J y⟫ = ⟪y, x⟫`.

```lean
theorem o_J_e_antiunitario (x y : H4) : ⟪J x, J y⟫_ℂ = ⟪y, x⟫_ℂ := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_fixa_o_vetor` (proof elided · prova elidida)

```lean
theorem o_J_fixa_o_vetor : J Ω = Ω := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_e_o_operador_de_tomita_no_zero_modular` (proof elided · prova elidida)

> ★ No vetor de Bell o operador de Tomita é o próprio J: `J (a Ω) = aᴴ Ω`.

```lean
theorem o_J_e_o_operador_de_tomita_no_zero_modular (a : M2) :
    J (esq a Ω) = esq a.conjTranspose Ω := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.norma_J` (proof elided · prova elidida)

```lean
theorem norma_J (x : H4) : ‖J x‖ = ‖x‖ := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_modular_e_trivial` (proof elided · prova elidida)

> O modular é trivial no vetor de Bell: `‖aᴴ Ω‖ = ‖a Ω‖` (`Δ = 1`).

```lean
theorem o_modular_e_trivial (a : M2) : ‖esq a.conjTranspose Ω‖ = ‖esq a Ω‖ := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.a_indexacao_total` (proof elided · prova elidida)

> ★ A indexação total: `a ↦ a Ω` é bijeção entre a álgebra e `H4`.

```lean
theorem a_indexacao_total : Function.Bijective (fun a : M2 => esq a Ω) := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.sem_emaranhamento_nao_ha_indexacao` (proof elided · prova elidida)

> ★ Sem emaranhamento não há indexação: o ket produto não é separante.

```lean
theorem sem_emaranhamento_nao_ha_indexacao :
    ∃ a : M2, a ≠ 0 ∧ esq a (ket (false, false)) = 0 := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante` (proof elided · prova elidida)

> ★ O J leva a álgebra ao comutante: `J (a ⊗ 1) J = 1 ⊗ conj a`.

```lean
theorem o_J_leva_a_algebra_ao_comutante (a : M2) (x : H4) :
    J (esq a (J x)) = dir (a.map conj) x := …
```

**theorem** `TGLExt.OJDeTomitaNoVetorDeBell.a_algebra_comuta_com_o_comutante` (proof elided · prova elidida)

> A álgebra do primeiro fator comuta com a do segundo.

```lean
theorem a_algebra_comuta_com_o_comutante (a b : M2) (x : H4) :
    esq a (dir b x) = dir b (esq a x) := …
```

### `TGLExt.OJEUmaInvolucao` · v418 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OJEUmaInvolucao.lean)

> # O J é uma involução
>
> Oitava pedra da rota de Rieffel e van Daele. Sejam `T ≥ 0` com `T² = G`, `J` uma
> anti-isometria com `J T = D`, e `D` com `D² = G`, simétrico na leitura real e injetivo
> (é o que `AConjugacaoDasDuasProjecoes` entrega para `D = P - Q`). Então:
>
> * `J` é sobrejetor (logo anti-unitário);
> * `J G = G J`;
> * `★ J T = T J` (pela unicidade da raiz positiva, conjugada por `J`);
> * `★ J² = 1`.
>
> `★ a_conjugacao_e_uma_involucao` junta tudo para `D = dif P`: de um operador ℝ-linear
> contínuo `P`, simétrico na leitura real e com `dif P` injetivo, saem `T ≥ 0` e `J`
> anti-unitário com `J² = 1`, `J T = T J` e `D = J T`.
>
> O que isto NÃO é: ainda não prova `J M J = M′`, nem constrói `Δ^{it}`. Não conta passos de
> máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.OJEUmaInvolucao.J_e_involucao` (proof elided · prova elidida)

> ★ A conjugação da polar é uma involução anti-unitária que comuta com o módulo.

```lean
theorem J_e_involucao (G T : H →L[ℂ] H) (hT0 : 0 ≤ T) (hTT : T * T = G)
    (J : H →SL[starRingEnd ℂ] H) (hiso : ∀ y, ‖J y‖ = ‖y‖)
    (D : H → H) (hJ : ∀ x, J (T x) = D x) (hDD : ∀ x, D (D x) = G x)
    (hinjD : ∀ x, D x = 0 → x = 0) :
    Function.Surjective J ∧ (∀ y, J (G y) = G (J y)) ∧ (∀ x, J (T x) = T (J x)) ∧
      ∀ y, J (J y) = y := …
```

**theorem** `TGLExt.OJEUmaInvolucao.a_conjugacao_e_uma_involucao` (proof elided · prova elidida)

> ★ De `P` simétrico na leitura real com `D = dif P` injetivo: `T ≥ 0` e `J`
> anti-unitário com `J² = 1`, `J T = T J` e `D = J T`.

```lean
theorem a_conjugacao_e_uma_involucao (P : H →L[ℝ] H)
    (hsym : ∀ x y, (inner ℂ (P x) y).re = (inner ℂ x (P y)).re)
    (hinj : ∀ x, dif P x = 0 → x = 0) :
    ∃ (T : H →L[ℂ] H) (J : H →SL[starRingEnd ℂ] H),
      0 ≤ T ∧ (∀ x, T (T x) = dif P (dif P x)) ∧ (∀ x, J (T x) = dif P x) ∧
        (∀ y, ‖J y‖ = ‖y‖) ∧ (∀ x, J (T x) = T (J x)) ∧ ∀ y, J (J y) = y := …
```

### `TGLExt.OJNoZeroEOZeroDeZ` · v418 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OJNoZeroEOZeroDeZ.lean)

> # O J no zero e o zero de Z
>
> Leitura [ONTO]: O habitante universal do zero modular, J de Tomita no
> zero para toda CNF em polinomial, é o que precisa ser construído.
>
> Este módulo constrói o que dessa frase se constrói, e diz onde ela para.
>
> 1. **O J de toda CNF existe e é universal.** A oração de Tomita do kernel
>    (`AOracaoDeTomita.oracaoDeTomita`, `z ↦ zᴴ` na forma padrão) não recebe a densidade: o
>    estado entra só no fluxo. `jDaCNF n f` é essa oração sobre as `2^n` leituras, e
>    `o_J_e_universal` diz que ela é a mesma para toda CNF. Por isso mesmo ela não lê o
>    sentido: `o_J_nao_le_o_sentido` dá duas fórmulas de sentidos opostos com o mesmo J.
> 2. **A leitura no zero é o coeficiente constante de Z.** `energia f x` é o número de
>    cláusulas que a leitura `x` não cumpre; `coefZ f n e` é o número de leituras de `n`
>    letras com energia `e`, isto é, o coeficiente de `q^e` em `Z(q) = Σ_x q^{energia f x}`.
>    `o_zero_de_Z_conta_os_nomes`: o coeficiente constante não é zero se e somente se há Nome
>    de `n` letras. `★ o_sentido_e_o_zero_de_Z`: numa fórmula sobre as `n` primeiras
>    variáveis, satisfazível equivale a `coefZ f n 0 ≠ 0`, e
>    `o_bit_do_sentido_e_o_zero_de_Z` diz o mesmo de `decideSAT`.
> 3. **O que a leitura por enumeração paga.** `a_enumeracao_paga_tudo`: as leituras de `n`
>    letras são `2^n`.
>
> O que NÃO está aqui: uma máquina que, recebendo só a fórmula,
> devolva o coeficiente constante de Z (ou só se ele é zero) em tempo polinomial. O J é
> universal e barato; o que custa é saber se o zero está habitado. Esse habitante é
> `AFronteira` (`OQueSeparaDaFronteira.a_fronteira_e_o_relogio`), que segue `[OPEN]`. O
> coeficiente constante exato é a contagem dos Nomes, alvo ao menos tão duro quanto decidir.
> A universalidade do J aqui é por construção (a forma padrão do kernel); no zero exato
> (estado só sobre os Nomes) o estado deixa de ser fiel e o J vive no suporte. Sem sorry, sem
> axiom; o gate não se move.

**def** `TGLExt.OJNoZeroEOZeroDeZ.jDaCNF`

> O J de Tomita da CNF `f` sobre as leituras de `n` variáveis: a oração do kernel. A
> fórmula não entra.

```lean
noncomputable def jDaCNF (n : ℕ) (_f : List (List (ℕ × Bool))) :=
  TGLExt.AOracaoDeTomita.oracaoDeTomita (Fin n → Bool)
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_J_e_universal` (proof elided · prova elidida)

> O J é o mesmo para toda CNF.

```lean
theorem o_J_e_universal (n : ℕ) (f g : List (List (ℕ × Bool))) : jDaCNF n f = jDaCNF n g := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.vazia_sat` (proof elided · prova elidida)

```lean
theorem vazia_sat : decideSAT [] = true := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.clausula_vazia_unsat` (proof elided · prova elidida)

```lean
theorem clausula_vazia_unsat : decideSAT [[]] = false := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_J_nao_le_o_sentido` (proof elided · prova elidida)

> O J não lê o sentido: duas fórmulas de sentidos opostos têm o mesmo J.

```lean
theorem o_J_nao_le_o_sentido (n : ℕ) :
    ∃ f g : List (List (ℕ × Bool)),
      jDaCNF n f = jDaCNF n g ∧ decideSAT f = true ∧ decideSAT g = false := …
```

**def** `TGLExt.OJNoZeroEOZeroDeZ.energia`

> O número de cláusulas que a leitura `x` não cumpre.

```lean
def energia (f : List (List (ℕ × Bool))) (x : List Bool) : ℕ :=
  (f.filter fun C => !(C.any fun p => (x[p.1]? == some p.2))).length
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.energia_zero` (proof elided · prova elidida)

```lean
theorem energia_zero (f : List (List (ℕ × Bool))) (x : List Bool) :
    energia f x = 0 ↔ verificaNaFita f x = true := …
```

**def** `TGLExt.OJNoZeroEOZeroDeZ.palavras`

> Todas as leituras de `n` letras.

```lean
def palavras : ℕ → List (List Bool)
  | 0 => [[]]
  | n + 1 => (palavras n).map (List.cons true) ++ (palavras n).map (List.cons false)
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.a_enumeracao_paga_tudo`

> A enumeração paga tudo: as leituras de `n` letras são `2^n`.

```lean
theorem a_enumeracao_paga_tudo : ∀ n : ℕ, (palavras n).length = 2 ^ n
  | 0 => rfl
  | n + 1 => by
      show ((palavras n).map (List.cons true) ++ (palavras n).map (List.cons false)).length =
        2 ^ (n + 1)
      rw [List.length_append, List.length_map, List.length_map, a_enumeracao_paga_tudo n]
      ring
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.mem_palavras` (proof elided · prova elidida)

```lean
theorem mem_palavras : ∀ (n : ℕ) (x : List Bool), x ∈ palavras n ↔ x.length = n
  | 0, x => by
      show x ∈ [[]] ↔ x.length = 0
      rw [List.mem_singleton]
      constructor
      · intro h
        rw [h]
        rfl
      · intro h
        exact List.eq_nil_of_length_eq_zero h
  | n + 1, x => by
      show x ∈ (palavras n).map (List.cons true) ++ (palavras n).map (List.cons false) ↔
        x.length = n + 1
      rw [List.mem_append, List.mem_map, List.mem_map]
      constructor
      · rintro (⟨y, hy, rfl⟩ | ⟨y, hy, rfl⟩)
        · rw [List.length_cons, (mem_palavras n y).mp hy]
        · rw [List.length_cons, (mem_palavras n y).mp hy]
      · intro h
        cases x with
        | nil => simp at h
        | cons b t =>
            have ht : t.length = n := …
```

**def** `TGLExt.OJNoZeroEOZeroDeZ.coefZ`

> O coeficiente de `q^e` em `Z(q)`: quantas leituras de `n` letras têm energia `e`.

```lean
def coefZ (f : List (List (ℕ × Bool))) (n e : ℕ) : ℕ :=
  ((palavras n).filter fun x => energia f x == e).length
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_zero_de_Z_conta_os_nomes` (proof elided · prova elidida)

> O zero de Z conta os Nomes: o coeficiente constante não é zero se e somente se há
> leitura de `n` letras que cumpre a fórmula.

```lean
theorem o_zero_de_Z_conta_os_nomes (f : List (List (ℕ × Bool))) (n : ℕ) :
    coefZ f n 0 ≠ 0 ↔ ∃ x : List Bool, x.length = n ∧ verificaNaFita f x = true := …
```

**def** `TGLExt.OJNoZeroEOZeroDeZ.ajusta`

> A leitura ajustada a `n` letras: corta o excesso e completa com `false`.

```lean
def ajusta (n : ℕ) (bs : List Bool) : List Bool :=
  (List.range n).map fun i => bs.getD i false
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.ajusta_length` (proof elided · prova elidida)

```lean
theorem ajusta_length (n : ℕ) (bs : List Bool) : (ajusta n bs).length = n := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.ajusta_get` (proof elided · prova elidida)

```lean
theorem ajusta_get (n : ℕ) (bs : List Bool) (i : ℕ) (b : Bool) (hi : i < n)
    (h : bs[i]? = some b) : (ajusta n bs)[i]? = some b := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_sentido_e_o_zero_de_Z` (proof elided · prova elidida)

> ★ O sentido é o zero de Z: numa fórmula sobre as `n` primeiras variáveis, satisfazível
> equivale a coeficiente constante não nulo.

```lean
theorem o_sentido_e_o_zero_de_Z (f : List (List (ℕ × Bool))) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : satisfazivel f ↔ coefZ f n 0 ≠ 0 := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_bit_do_sentido_e_o_zero_de_Z` (proof elided · prova elidida)

> O bit do sentido é o bit «o zero de Z está habitado».

```lean
theorem o_bit_do_sentido_e_o_zero_de_Z (f : List (List (ℕ × Bool))) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : decideSAT f = !(coefZ f n 0 == 0) := …
```

**def** `TGLExt.OJNoZeroEOZeroDeZ.zeroAbsoluto`

> O zero absoluto: nenhuma leitura de `n` letras cumpre a fórmula.

```lean
def zeroAbsoluto (f : List (List (ℕ × Bool))) (n : ℕ) : Prop := coefZ f n 0 = 0
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.o_zero_absoluto_nao_tem_nome` (proof elided · prova elidida)

> No zero absoluto toda leitura tem energia positiva: o Nome não o habita.

```lean
theorem o_zero_absoluto_nao_tem_nome (f : List (List (ℕ × Bool))) (n : ℕ) :
    zeroAbsoluto f n ↔ ∀ x : List Bool, x.length = n → 0 < energia f x := …
```

**theorem** `TGLExt.OJNoZeroEOZeroDeZ.os_dois_zeros` (proof elided · prova elidida)

> Os dois zeros: toda fórmula sobre as `n` primeiras variáveis ou tem Nome (zero modular
> habitado) ou está no zero absoluto, e nunca as duas coisas.

```lean
theorem os_dois_zeros (f : List (List (ℕ × Bool))) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    (satisfazivel f ∧ ¬ zeroAbsoluto f n) ∨ (¬ satisfazivel f ∧ zeroAbsoluto f n) := …
```

### `TGLExt.OLeitorAosParesEOPsibit` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLeitorAosParesEOPsibit.lean)

> # O leitor aos pares e o psibit
>
> O leitor aos pares de `IALD.CorrelacoesDistintas` (`interleaved_reader`) tem 4 estados:
> pronto, espera falso, espera verdadeiro, morto. `H4` tem 4 kets. A pergunta: os 4 estados do
> leitor SÃO os 4 estados do psibit?
>
> RESPOSTA, em teorema: NÃO, e por uma razão de estrutura, não de contagem.
>
> * `o_tique_confunde`: cada letra lida funde dois estados do leitor (o morto absorve).
> * `★ nenhuma_rotulagem_faz_do_tique_um_operador_de_leitura`: para TODA rotulagem injetiva
>   dos estados do leitor por kets de `H4`, um operador linear que realize o tique nos kets
>   não é injetivo e não guarda a norma. O tique apaga; os operadores do psibit (sinais,
>   paridade) são involuções que guardam a norma (`AParidadeDoPsibitEmH4`). A coincidência
>   entre os 4 estados do leitor e os 4 kets é só de número.
>
> O QUE É HONESTO IDENTIFICAR: o psibit do leitor não é o estado dele, é o PAR que ele lê.
>
> * `a_espera_guarda_a_primeira_letra`: depois da primeira letra, o estado de espera guarda
>   exatamente essa letra (o posto que espera o par).
> * `★ o_leitor_le_a_paridade_do_par`: o leitor volta ao pronto se e só se as duas letras do
>   par coincidem, e isso é o autovalor `−1` da paridade no ket do par:
>   `tick (tick ready a) b = ready ↔ paridade (ket (a, b)) = −ket (a, b)`.
>   (O sinal é o da convenção do código: primeiro bit `[L<0]`, segundo bit `[∂L>0]`; bits
>   iguais são sinais opostos.) Fora disso o leitor morre: `o_par_discordante_mata`.
>
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**theorem** `TGLExt.OLeitorAosParesEOPsibit.o_tique_confunde` (proof elided · prova elidida)

> Cada letra funde dois estados distintos do leitor.

```lean
theorem o_tique_confunde (b : Bool) : ∃ s t : State, s ≠ t ∧ tick s b = tick t b := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.nenhuma_rotulagem_faz_do_tique_um_operador_de_leitura` (proof elided · prova elidida)

> ★ Para toda rotulagem injetiva dos estados do leitor por kets, um operador linear que
>     realize o tique não é injetivo nem guarda a norma.

```lean
theorem nenhuma_rotulagem_faz_do_tique_um_operador_de_leitura
    (e : State → Bool × Bool) (he : Function.Injective e) (b : Bool) (T : H4 →ₗ[ℂ] H4)
    (hT : ∀ s, T (ket (e s)) = ket (e (tick s b))) :
    ¬ Function.Injective T ∧ ∃ x : H4, ‖T x‖ ≠ ‖x‖ := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.a_espera_guarda_a_primeira_letra` (proof elided · prova elidida)

> O estado de espera guarda exatamente a primeira letra.

```lean
theorem a_espera_guarda_a_primeira_letra (a a' : Bool) (h : tick .ready a = tick .ready a') :
    a = a' := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.o_leitor_le_a_concordancia` (proof elided · prova elidida)

```lean
theorem o_leitor_le_a_concordancia (a b : Bool) : tick (tick .ready a) b = .ready ↔ a = b := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.o_par_discordante_mata` (proof elided · prova elidida)

> O par discordante mata o leitor.

```lean
theorem o_par_discordante_mata (a b : Bool) (h : a ≠ b) : tick (tick .ready a) b = .dead := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.ket_ne_neg` (proof elided · prova elidida)

```lean
theorem ket_ne_neg (p : Bool × Bool) : ket p ≠ -ket p := …
```

**theorem** `TGLExt.OLeitorAosParesEOPsibit.o_leitor_le_a_paridade_do_par` (proof elided · prova elidida)

> ★ O leitor lê a paridade do par: volta ao pronto se e só se o ket do par é autovetor da
>     paridade com autovalor `−1`.

```lean
theorem o_leitor_le_a_paridade_do_par (a b : Bool) :
    tick (tick .ready a) b = .ready ↔ paridade (ket (a, b)) = -ket (a, b) := …
```

