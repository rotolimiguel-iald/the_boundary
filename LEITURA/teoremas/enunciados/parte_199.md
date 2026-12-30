<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 199 of 224 · parte 199 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_198.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_200.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OAtratorSemEsconderijo` · v421 · 51 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OAtratorSemEsconderijo.lean)

> # O atrator sem esconderijo (o Um Absoluto como teorema de Spohn–Frigerio, em dimensão finita)
>
> Leitura [ONTO]: a unicidade do fim vem da ausência de esconderijo. O Grande Atrator do kernel
> (`TheGreatAttractor`) é o observador único: todo estado é entregue à leitura de um mesmo
> observador. Aqui, quando o ESTADO final é um só, o mesmo para todo estado inicial.
>
> Gerador de Lindblad com Hamiltoniano `H = Hᴴ` e saltos `L k` (`k : Fin m`), escrito com o
> dissipador do kernel (`OSemigrupoDeLindbladDaFronteira.geradorDe`):
> `lind H L ρ = −i[H, ρ] + Σ_k geradorDe (L k) ρ`, e o seu dual pelo traço
> `lindDual H L X = i[H, X] + Σ_k (L_kᴴ X L_k − ½{L_kᴴ L_k, X})`.
>
> * `o_dual_e_o_transposto_pelo_traco`: `tr(X · lind ρ) = tr(lindDual X · ρ)`.
> * `a_dissipacao_e_um_quadrado`: `lindDual(XᴴX) − Xᴴ lindDual X − lindDual(Xᴴ) X =
>   Σ_k [L_k, X]ᴴ [L_k, X]`.
> * `o_estado_fiel_nao_ve_um_quadrado_nulo`: `ρ` positivo definido e `tr(C ρ Cᴴ) = 0` ⇒ `C = 0`.
> * ★★ `os_fixos_do_dual_sao_o_comutante` (Frigerio, finito): havendo um estado estacionário FIEL,
>   `lindDual X = 0` ⇔ `X` comuta com `H`, com cada `L_k` e com cada `L_kᴴ`.
> * `os_nucleos_tem_a_mesma_dimensao`: o núcleo de `lind` e o de `lindDual` têm a mesma dimensão.
> * ★★★ `o_atrator_e_unico_sse_nao_ha_esconderijo`: havendo um estado estacionário fiel `ρ` de
>   traço um, TODO `σ` com `lind σ = 0` e `tr σ = 1` é igual a `ρ` SE E SOMENTE SE todo `X` que
>   comuta com `H`, `L_k`, `L_kᴴ` é múltiplo da identidade.
> * `o_comutante_leva_estacionario_em_estacionario`: `X` no comutante e `ρ` estacionário ⇒ `X ρ`
>   estacionário (de onde sai o “somente se”).
>
> Fiação com o gerador impresso (`AMaquinaEOGeradorImpresso.gerImp`, salto `√(2·betatgl)·(1 − P)`):
>
> * `o_gerador_impresso_e_um_lindblad`: `gerImp P betatgl = lind 0 ![saltoDe P 0 √(2·betatgl)]`.
> * ★★ `a_leitura_do_par_sozinha_tem_esconderijo`: com `P` idempotente autoadjunto, `P` está no
>   comutante do gerador impresso; `P` e `1 − P` são ambos estacionários. Com `0 ≠ P ≠ 1` o fim
>   NÃO é único: há um atrator por setor de `P`.
> * Em `M2` (um psíon): a leitura do bit `Pz` e a leitura da fase `Px`. ★★ `duas_leituras_sem_esconderijo`:
>   o comutante de `{Pz, Px}` só tem múltiplos da identidade. ★★★ `o_um_absoluto_do_psion`: o
>   gerador `gerImp Pz betatgl + gerImp Px betatgl` (betatgl > 0) tem UM só estado estacionário
>   de traço um, e ele é `½·1`.
> * ★★★ `o_um_absoluto_e_o_par_ligado_visto_de_um_lado`: `½·1` é o estado do vetor `Ω = Φ⁺`
>   (`OJDeTomitaNoVetorDeBell`) restrito à álgebra de um lado: `⟪Ω, (a ⊗ 1) Ω⟫ = tr(½·1 · a)`.
>
> O que NÃO está aqui. A convergência (todo estado inicial TENDE ao estado único): para `H` e
> saltos autoadjuntos é teorema em `TGLExt.AConvergenciaSemEsconderijo`; para saltos quaisquer com
> estado estacionário fiel, em `TGLExt.OConvergenciaDeFrigerio`. O que está provado aqui é a
> unicidade do estacionário (e, pela fiação, o caso
> do gerador impresso, cujo fluxo explícito o kernel já tem). O caso de
> dimensão infinita (`K` não limitado) não é tocado. Que `Pz` e `Px` seja …

**def** `TGLExt.OAtratorSemEsconderijo.dualDe`

> O dissipador dual de um salto: `Lᴴ X L − ½ (Lᴴ L X + X Lᴴ L)`.

```lean
noncomputable def dualDe (L X : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Lᴴ * X * L - (1 / 2 : ℂ) • (Lᴴ * L * X + X * (Lᴴ * L))
```

**def** `TGLExt.OAtratorSemEsconderijo.lind`

> O gerador de Lindblad com Hamiltoniano `H` e saltos `L k`.

```lean
noncomputable def lind (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    Matrix ι ι ℂ :=
  (-Complex.I) • (H * ρ - ρ * H) + ∑ k, geradorDe (L k) ρ
```

**def** `TGLExt.OAtratorSemEsconderijo.lindDual`

> O dual do gerador (imagem de Heisenberg).

```lean
noncomputable def lindDual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : Matrix ι ι ℂ) :
    Matrix ι ι ℂ :=
  Complex.I • (H * X - X * H) + ∑ k, dualDe (L k) X
```

**theorem** `TGLExt.OAtratorSemEsconderijo.geradorDe_add` (proof elided · prova elidida)

```lean
theorem geradorDe_add (L ρ σ : Matrix ι ι ℂ) :
    geradorDe L (ρ + σ) = geradorDe L ρ + geradorDe L σ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.geradorDe_smul` (proof elided · prova elidida)

```lean
theorem geradorDe_smul (L ρ : Matrix ι ι ℂ) (c : ℂ) :
    geradorDe L (c • ρ) = c • geradorDe L ρ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.dualDe_add` (proof elided · prova elidida)

```lean
theorem dualDe_add (L X Y : Matrix ι ι ℂ) : dualDe L (X + Y) = dualDe L X + dualDe L Y := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.dualDe_smul` (proof elided · prova elidida)

```lean
theorem dualDe_smul (L X : Matrix ι ι ℂ) (c : ℂ) : dualDe L (c • X) = c • dualDe L X := …
```

**def** `TGLExt.OAtratorSemEsconderijo.lindL`

> `lind` como mapa linear.

```lean
noncomputable def lindL (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := lind H L
  map_add' ρ σ := by
    unfold lind
    simp only [geradorDe_add, Finset.sum_add_distrib, Matrix.mul_add, Matrix.add_mul]
    module
  map_smul' c ρ := by
    unfold lind
    simp only [geradorDe_smul, ← Finset.smul_sum, Matrix.mul_smul, Matrix.smul_mul,
      RingHom.id_apply]
    module
```

**def** `TGLExt.OAtratorSemEsconderijo.lindDualL`

> `lindDual` como mapa linear.

```lean
noncomputable def lindDualL (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := lindDual H L
  map_add' X Y := by
    unfold lindDual
    simp only [dualDe_add, Finset.sum_add_distrib, Matrix.mul_add, Matrix.add_mul]
    module
  map_smul' c X := by
    unfold lindDual
    simp only [dualDe_smul, ← Finset.smul_sum, Matrix.mul_smul, Matrix.smul_mul,
      RingHom.id_apply]
    module
```

**theorem** `TGLExt.OAtratorSemEsconderijo.lindL_apply` (proof elided · prova elidida)

```lean
@[simp] theorem lindL_apply (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    lindL H L ρ = lind H L ρ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.lindDualL_apply` (proof elided · prova elidida)

```lean
@[simp] theorem lindDualL_apply (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) : lindDualL H L X = lindDual H L X := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.traco_do_salto` (proof elided · prova elidida)

> Um salto: o dissipador e o seu dual são transpostos pelo traço.

```lean
theorem traco_do_salto (L X ρ : Matrix ι ι ℂ) :
    trace (X * geradorDe L ρ) = trace (dualDe L X * ρ) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.traco_do_hamiltoniano` (proof elided · prova elidida)

> O Hamiltoniano: `−i[H, ·]` e `i[H, ·]` são transpostos pelo traço.

```lean
theorem traco_do_hamiltoniano (H X ρ : Matrix ι ι ℂ) :
    trace (X * ((-Complex.I) • (H * ρ - ρ * H))) = trace ((Complex.I • (H * X - X * H)) * ρ) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_dual_e_o_transposto_pelo_traco` (proof elided · prova elidida)

> ★ O dual é o transposto pelo traço: `tr(X · lind ρ) = tr(lindDual X · ρ)`.

```lean
theorem o_dual_e_o_transposto_pelo_traco (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X ρ : Matrix ι ι ℂ) : trace (X * lind H L ρ) = trace (lindDual H L X * ρ) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.a_dissipacao_de_um_salto` (proof elided · prova elidida)

```lean
theorem a_dissipacao_de_um_salto (L X : Matrix ι ι ℂ) :
    dualDe L (Xᴴ * X) - Xᴴ * dualDe L X - dualDe L Xᴴ * X
      = (L * X - X * L)ᴴ * (L * X - X * L) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.a_dissipacao_do_hamiltoniano` (proof elided · prova elidida)

```lean
theorem a_dissipacao_do_hamiltoniano (H X : Matrix ι ι ℂ) :
    Complex.I • (H * (Xᴴ * X) - Xᴴ * X * H) - Xᴴ * (Complex.I • (H * X - X * H))
      - Complex.I • (H * Xᴴ - Xᴴ * H) * X = 0 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.a_dissipacao_e_um_quadrado` (proof elided · prova elidida)

> ★ `lindDual(XᴴX) − Xᴴ lindDual X − lindDual(Xᴴ) X = Σ_k [L_k, X]ᴴ [L_k, X]`.

```lean
theorem a_dissipacao_e_um_quadrado (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) :
    lindDual H L (Xᴴ * X) - Xᴴ * lindDual H L X - lindDual H L Xᴴ * X
      = ∑ k, (L k * X - X * L k)ᴴ * (L k * X - X * L k) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_dual_guarda_o_adjunto` (proof elided · prova elidida)

> O dual guarda o adjunto quando `H` é autoadjunto.

```lean
theorem o_dual_guarda_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) : lindDual H L Xᴴ = (lindDual H L X)ᴴ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_estado_fiel_nao_ve_um_quadrado_nulo` (proof elided · prova elidida)

> ★ Com `ρ` positivo definido, `tr(C ρ Cᴴ) = 0` obriga `C = 0`.

```lean
theorem o_estado_fiel_nao_ve_um_quadrado_nulo {ρ C : Matrix ι ι ℂ} (hρ : ρ.PosDef)
    (h : trace (C * ρ * Cᴴ) = 0) : C = 0 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.traco_do_quadrado` (proof elided · prova elidida)

> `tr(CᴴC ρ) = tr(C ρ Cᴴ)`.

```lean
theorem traco_do_quadrado (C ρ : Matrix ι ι ℂ) : trace (Cᴴ * C * ρ) = trace (C * ρ * Cᴴ) := …
```

**def** `TGLExt.OAtratorSemEsconderijo.NoComutante`

> `X` comuta com `H`, com cada salto e com o adjunto de cada salto.

```lean
def NoComutante (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : Matrix ι ι ℂ) : Prop :=
  X * H = H * X ∧ ∀ k, X * L k = L k * X ∧ X * (L k)ᴴ = (L k)ᴴ * X
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_comutante_anula_o_dual` (proof elided · prova elidida)

```lean
theorem o_comutante_anula_o_dual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : lindDual H L X = 0 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.os_fixos_do_dual_sao_o_comutante` (proof elided · prova elidida)

> ★★ FRIGERIO (finito): havendo um estado estacionário fiel, os fixos do dual são
>     exatamente o comutante de `{H, L_k, L_kᴴ}`.

```lean
theorem os_fixos_do_dual_sao_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (X : Matrix ι ι ℂ) : lindDual H L X = 0 ↔ NoComutante H L X := …
```

**def** `TGLExt.OAtratorSemEsconderijo.pareamento`

> O traço como pareamento: `X ↦ (ρ ↦ tr(X ρ))`.

```lean
noncomputable def pareamento : Matrix ι ι ℂ →ₗ[ℂ] Module.Dual ℂ (Matrix ι ι ℂ) :=
  (LinearMap.mul ℂ (Matrix ι ι ℂ)).compr₂ (Matrix.traceLinearMap ι ℂ ℂ)
```

**theorem** `TGLExt.OAtratorSemEsconderijo.pareamento_apply` (proof elided · prova elidida)

```lean
@[simp] theorem pareamento_apply (X ρ : Matrix ι ι ℂ) :
    pareamento X ρ = trace (X * ρ) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.os_nucleos_tem_a_mesma_dimensao` (proof elided · prova elidida)

> ★ Dois mapas transpostos pelo traço têm núcleos da mesma dimensão.

```lean
theorem os_nucleos_tem_a_mesma_dimensao (f g : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (h : ∀ X ρ, trace (X * f ρ) = trace (g X * ρ)) :
    Module.finrank ℂ (LinearMap.ker f) = Module.finrank ℂ (LinearMap.ker g) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.lind_um_dual_da_identidade` (proof elided · prova elidida)

```lean
theorem lind_um_dual_da_identidade (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    lindDual H L 1 = 0 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_comutante_leva_estacionario_em_estacionario` (proof elided · prova elidida)

> ★ O comutante leva estacionário em estacionário: `lind (X ρ) = X · lind ρ`.

```lean
theorem o_comutante_leva_estacionario_em_estacionario (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (X ρ : Matrix ι ι ℂ) (hX : NoComutante H L X) :
    lind H L (X * ρ) = X * lind H L ρ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_atrator_e_unico_sse_nao_ha_esconderijo` (proof elided · prova elidida)

> ★★★ O ATRATOR É ÚNICO SE E SOMENTE SE NÃO HÁ ESCONDERIJO. Havendo um estado estacionário
>     fiel `ρ` de traço um: todo estacionário de traço um é `ρ` ⇔ o comutante de
>     `{H, L_k, L_kᴴ}` só tem múltiplos da identidade.

```lean
theorem o_atrator_e_unico_sse_nao_ha_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    (∀ σ : Matrix ι ι ℂ, lind H L σ = 0 → trace σ = 1 → σ = ρ) ↔
      (∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • 1) := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_gerador_impresso_e_um_lindblad` (proof elided · prova elidida)

> O gerador impresso é o `lind` sem Hamiltoniano com o salto do kernel.

```lean
theorem o_gerador_impresso_e_um_lindblad (P : Matrix ι ι ℂ) (betatgl : ℝ) (ρ : Matrix ι ι ℂ) :
    gerImp P betatgl ρ = lind 0 ![saltoDe P 0 (Real.sqrt (2 * betatgl))] ρ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_salto_comuta_com_o_par` (proof elided · prova elidida)

```lean
theorem o_salto_comuta_com_o_par (P : Matrix ι ι ℂ) (hP : P * P = P) (a b : ℝ) :
    P * saltoDe P a b = saltoDe P a b * P := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.a_leitura_do_par_sozinha_tem_esconderijo` (proof elided · prova elidida)

> ★★ A LEITURA DO PAR SOZINHA TEM ESCONDERIJO: `P` está no comutante do gerador impresso, e
>     `P` e `1 − P` são ambos estacionários.

```lean
theorem a_leitura_do_par_sozinha_tem_esconderijo (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    NoComutante 0 ![saltoDe P 0 (Real.sqrt (2 * betatgl))] P ∧
      gerImp P betatgl P = 0 ∧ gerImp P betatgl (1 - P) = 0 := …
```

**abbrev** `TGLExt.OAtratorSemEsconderijo.M2`

> As matrizes de um psíon (`M2` do kernel).

```lean
abbrev M2 : Type := Matrix Bool Bool ℂ
```

**def** `TGLExt.OAtratorSemEsconderijo.Pz`

> A leitura do bit: o projetor em `false`.

```lean
noncomputable def Pz : M2 := Matrix.of (fun i j => if i = false ∧ j = false then 1 else 0)
```

**def** `TGLExt.OAtratorSemEsconderijo.Px`

> A leitura da fase: o projetor em `(|false⟩ + |true⟩)/√2`.

```lean
noncomputable def Px : M2 := Matrix.of (fun _ _ => (1 / 2 : ℂ))
```

**theorem** `TGLExt.OAtratorSemEsconderijo.Pz_idem` (proof elided · prova elidida)

```lean
theorem Pz_idem : Pz * Pz = Pz := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.Px_idem` (proof elided · prova elidida)

```lean
theorem Px_idem : Px * Px = Px := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.Pz_herm` (proof elided · prova elidida)

```lean
theorem Pz_herm : Pzᴴ = Pz := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.Px_herm` (proof elided · prova elidida)

```lean
theorem Px_herm : Pxᴴ = Px := …
```

**def** `TGLExt.OAtratorSemEsconderijo.duasLeituras`

> Os dois saltos: a leitura do bit e a leitura da fase, com a taxa `betatgl`.

```lean
noncomputable def duasLeituras (betatgl : ℝ) : Fin 2 → M2 :=
  ![saltoDe Pz 0 (Real.sqrt (2 * betatgl)), saltoDe Px 0 (Real.sqrt (2 * betatgl))]
```

**theorem** `TGLExt.OAtratorSemEsconderijo.lind_das_duas_leituras` (proof elided · prova elidida)

```lean
theorem lind_das_duas_leituras (betatgl : ℝ) (ρ : M2) :
    lind 0 (duasLeituras betatgl) ρ = gerImp Pz betatgl ρ + gerImp Px betatgl ρ := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.comuta_com_o_par_do_salto` (proof elided · prova elidida)

> Quem comuta com um salto não nulo de `P` comuta com `P`.

```lean
theorem comuta_com_o_par_do_salto (P X : M2) (s : ℝ) (hs : s ≠ 0)
    (h : X * saltoDe P 0 s = saltoDe P 0 s * X) : X * P = P * X := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.duas_leituras_sem_esconderijo` (proof elided · prova elidida)

> ★★ DUAS LEITURAS SEM ESCONDERIJO: só os múltiplos da identidade comutam com `Pz` e `Px`.

```lean
theorem duas_leituras_sem_esconderijo (X : M2) (hz : X * Pz = Pz * X) (hx : X * Px = Px * X) :
    ∃ c : ℂ, X = c • 1 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_salto_nao_e_nulo` (proof elided · prova elidida)

```lean
theorem o_salto_nao_e_nulo (betatgl : ℝ) (hb : 0 < betatgl) : Real.sqrt (2 * betatgl) ≠ 0 := …
```

**def** `TGLExt.OAtratorSemEsconderijo.umAbsoluto`

> O estado `½·1`.

```lean
noncomputable def umAbsoluto : M2 := (1 / 2 : ℂ) • 1
```

**theorem** `TGLExt.OAtratorSemEsconderijo.umAbsoluto_posDef` (proof elided · prova elidida)

```lean
theorem umAbsoluto_posDef : umAbsoluto.PosDef := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.umAbsoluto_traco` (proof elided · prova elidida)

```lean
theorem umAbsoluto_traco : trace umAbsoluto = 1 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.umAbsoluto_estacionario` (proof elided · prova elidida)

```lean
theorem umAbsoluto_estacionario (betatgl : ℝ) : lind 0 (duasLeituras betatgl) umAbsoluto = 0 := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_um_absoluto_do_psion` (proof elided · prova elidida)

> ★★★ O UM ABSOLUTO DO PSÍON: com as duas leituras e `betatgl > 0`, há UM só estado
>     estacionário de traço um, e ele é `½·1`.

```lean
theorem o_um_absoluto_do_psion (betatgl : ℝ) (hb : 0 < betatgl) (σ : M2)
    (hσ : gerImp Pz betatgl σ + gerImp Px betatgl σ = 0) (hσt : trace σ = 1) :
    σ = umAbsoluto := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.com_uma_leitura_ha_dois_fins` (proof elided · prova elidida)

> ★★ Com UMA só leitura (a do bit) o fim não é único: `Pz` e `1 − Pz` são dois estacionários
>     de traço um, distintos.

```lean
theorem com_uma_leitura_ha_dois_fins (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    gerImp Pz betatgl Pz = 0 ∧ gerImp Pz betatgl (1 - Pz) = 0 ∧
      trace Pz = 1 ∧ trace (1 - Pz) = 1 ∧ Pz ≠ 1 - Pz := …
```

**theorem** `TGLExt.OAtratorSemEsconderijo.o_um_absoluto_e_o_par_ligado_visto_de_um_lado` (proof elided · prova elidida)

> ★★★ O UM ABSOLUTO É O PAR LIGADO VISTO DE UM LADO: o estado do vetor `Ω = Φ⁺` na álgebra
>     de um lado é `tr(½·1 · a)`.

```lean
theorem o_um_absoluto_e_o_par_ligado_visto_de_um_lado (a : M2) :
    inner ℂ TGLExt.OJDeTomitaNoVetorDeBell.Ω (TGLExt.OJDeTomitaNoVetorDeBell.esq a
      TGLExt.OJDeTomitaNoVetorDeBell.Ω) = trace (umAbsoluto * a) := …
```

### `TGLExt.OAutovetorDoComutador` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OAutovetorDoComutador.lean)

**theorem** `TGLExt.OAutovetorDoComutador.o_autovetor_do_comutador_e_multiplo_de_um` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, sem esconderijo: se `[H, Y] = θ • Y` e `Y` comuta com todo
>     salto, então `Y` é múltiplo de `1`.

```lean
theorem o_autovetor_do_comutador_e_multiplo_de_um {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (Y : Matrix ι ι ℂ) (θ : ℂ)
    (hY : H * Y - Y * H = θ • Y) (hYL : ∀ k, L k * Y = Y * L k) :
    ∃ c : ℂ, Y = c • (1 : Matrix ι ι ℂ) := …
```

### `TGLExt.OCalculoDoCalibre` · v421 · 49 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCalculoDoCalibre.lean)

> # O cálculo funcional do número de calibre na GNS de Cuntz
>
> O grupo de calibre `U_t` (`OFatorDeCuntz`) é `2^{itN}`, onde `N` é o número de calibre:
> `N (S_μ S_ν* Ω) = (|μ| − |ν|)·S_μ S_ν* Ω`. O operador `N` não é tipado: `f(N)` designa o operador
> diagonal nos monômios, com desnível `|μ| − |ν| ∈ ℤ`, e TODA função limitada `f : ℤ → ℂ` dá um
> operador limitado `f(N)` [REAL]. É um cálculo funcional diagonal limitado, construído nos monômios; o
> teorema espectral de um operador ilimitado não está aqui [OPEN].
>
> ## O que se prova
>
> 1. `diagF f`: `S_μS_ν* ↦ f(|μ|−|ν|)·S_μS_ν*` nas combinações finitas, com adjunto
>    `diagF (f̄)` (`ipF_diagF`, porque `ω(x*y) ≠ 0` força o mesmo desnível) e a cota
>    `‖f(N) p‖ ≤ C‖p‖` se `|f| ≤ C` (`ipF_diagF_le` e `norma_diagL`, pela raiz de `C² − |f|²`).
> 2. ★★★ `diag f = f(N)` no espaço de Hilbert, para `f` limitada: `f(N)(S_μS_ν*Ω) =
>    f(|μ|−|ν|)·S_μS_ν*Ω` (`diag_vec`), `‖f(N)‖ ≤ sup|f|` (`norma_diag`), multiplicativo
>    (`diag_mul`), aditivo, `f(N)* = f̄(N)` (`star_diag`), `1(N) = 1`.
> 3. O CALIBRE É `2^{itN}` (`U_eq_diag`).
> 4. As projeções espectrais `P_k = 1_{{k}}(N)`: idempotentes, autoadjuntas, ortogonais duas a
>    duas (`P_ortogonal`), `P_k f(N) = f(k) P_k`, e um vetor é determinado pelas suas
>    componentes (`ext_componentes`).
> 5. ★★★★ PARA `f` LIMITADA, O ESPECTRO DE `f(N)` É O FECHO DA IMAGEM DE `f` (`o_espectro_de_f_de_N`):
>    `σ(f(N)) = closure (f(ℤ))`. Cada `f(k)` é autovalor (o autoespaço `H_k` não é nulo) e, fora
>    do fecho, `(λ − f)⁻¹` é limitada e dá o inverso.

**def** `TGLExt.OCalculoDoCalibre.diagF`

> `f(N)` nas combinações finitas.

```lean
noncomputable def diagF (f : ℤ → ℂ) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.linearCombination ℂ (fun m => Finsupp.single m (f (lag m)))
```

**theorem** `TGLExt.OCalculoDoCalibre.diagF_single` (proof elided · prova elidida)

```lean
theorem diagF_single (f : ℤ → ℂ) (m : Mono) (a : ℂ) :
    diagF f (Finsupp.single m a) = Finsupp.single m (a * f (lag m)) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diagF_add` (proof elided · prova elidida)

```lean
theorem diagF_add (f g : ℤ → ℂ) : diagF (f + g) = diagF f + diagF g := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diagF_const` (proof elided · prova elidida)

```lean
theorem diagF_const (c : ℂ) : diagF (fun _ => c) = c • LinearMap.id := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diagF_mul` (proof elided · prova elidida)

```lean
theorem diagF_mul (f g : ℤ → ℂ) : diagF (f * g) = diagF f ∘ₗ diagF g := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ipF_zero_left` (proof elided · prova elidida)

```lean
theorem ipF_zero_left (d : Mono →₀ ℂ) : ipF 0 d = 0 := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ipF_zero_right` (proof elided · prova elidida)

```lean
theorem ipF_zero_right (c : Mono →₀ ℂ) : ipF c 0 = 0 := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ipF_diagF` (proof elided · prova elidida)

> O adjunto de `f(N)` é `f̄(N)`.

```lean
theorem ipF_diagF (f : ℤ → ℂ) (p q : Mono →₀ ℂ) :
    ipF (diagF f p) q = ipF p (diagF (fun k => star (f k)) q) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ipF_smul_right` (proof elided · prova elidida)

```lean
theorem ipF_smul_right (r : ℂ) (c d : Mono →₀ ℂ) : ipF c (r • d) = r * ipF c d := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ipF_diagF_le` (proof elided · prova elidida)

> A cota: se `|f| ≤ C`, então `⟨f(N)p, f(N)p⟩ ≤ C²⟨p, p⟩`.

```lean
theorem ipF_diagF_le (f : ℤ → ℂ) (C : ℝ) (hC : ∀ k, ‖f k‖ ≤ C) (p : Mono →₀ ℂ) :
    (ipF (diagF f p) (diagF f p)).re ≤ C ^ 2 * (ipF p p).re := …
```

**def** `TGLExt.OCalculoDoCalibre.diagL`

```lean
noncomputable def diagL (f : ℤ → ℂ) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ diagF f ∘ₗ toPre.symm.toLinearMap
```

**theorem** `TGLExt.OCalculoDoCalibre.norma_diagL` (proof elided · prova elidida)

```lean
theorem norma_diagL (f : ℤ → ℂ) (C : ℝ) (hC : ∀ k, ‖f k‖ ≤ C) (hC0 : 0 ≤ C) (p : PreGNS) :
    ‖diagL f p‖ ≤ C * ‖p‖ := …
```

**def** `TGLExt.OCalculoDoCalibre.Limitada`

> `f` limitada.

```lean
def Limitada (f : ℤ → ℂ) : Prop := ∃ C : ℝ, ∀ k, ‖f k‖ ≤ C
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_cota` (proof elided · prova elidida)

```lean
theorem limitada_cota {f : ℤ → ℂ} (h : Limitada f) : ∃ C : ℝ, 0 ≤ C ∧ ∀ k, ‖f k‖ ≤ C := …
```

**def** `TGLExt.OCalculoDoCalibre.diagC`

```lean
noncomputable def diagC (f : ℤ → ℂ) (h : Limitada f) : PreGNS →L[ℂ] PreGNS :=
  (diagL f).mkContinuous (limitada_cota h).choose
    (norma_diagL f _ (limitada_cota h).choose_spec.2 (limitada_cota h).choose_spec.1)
```

**def** `TGLExt.OCalculoDoCalibre.diag`

> ★ `f(N)`, para `f` limitada (e `0` se `f` não é limitada).

```lean
noncomputable def diag (f : ℤ → ℂ) : HGNS →L[ℂ] HGNS :=
  if h : Limitada f then (diagC f h).completion else 0
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_emb` (proof elided · prova elidida)

```lean
theorem diag_emb {f : ℤ → ℂ} (hf : Limitada f) (p : Mono →₀ ℂ) :
    diag f (emb p) = emb (diagF f p) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_vec` (proof elided · prova elidida)

> ★★★ `f(N) (S_μS_ν*Ω) = f(|μ|−|ν|)·S_μS_ν*Ω`.

```lean
theorem diag_vec {f : ℤ → ℂ} (hf : Limitada f) (m : Mono) :
    diag f (vec m) = f (lag m) • vec m := …
```

**theorem** `TGLExt.OCalculoDoCalibre.norma_diag` (proof elided · prova elidida)

> ★★★ `‖f(N)‖ ≤ C` se `|f| ≤ C`.

```lean
theorem norma_diag {f : ℤ → ℂ} {C : ℝ} (hC : ∀ k, ‖f k‖ ≤ C) (hC0 : 0 ≤ C) :
    ‖diag f‖ ≤ C := …
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_mul` (proof elided · prova elidida)

```lean
theorem limitada_mul {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) : Limitada (f * g) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_add` (proof elided · prova elidida)

```lean
theorem limitada_add {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) : Limitada (f + g) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_const` (proof elided · prova elidida)

```lean
theorem limitada_const (c : ℂ) : Limitada (fun _ => c) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_star` (proof elided · prova elidida)

```lean
theorem limitada_star {f : ℤ → ℂ} (hf : Limitada f) : Limitada (fun k => star (f k)) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_mul` (proof elided · prova elidida)

> ★★★ `f(N) g(N) = (fg)(N)`.

```lean
theorem diag_mul {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) :
    diag f * diag g = diag (f * g) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_add` (proof elided · prova elidida)

```lean
theorem diag_add {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) :
    diag f + diag g = diag (f + g) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_const` (proof elided · prova elidida)

> `c(N) = c·1`.

```lean
theorem diag_const (c : ℂ) : diag (fun _ => c) = c • (1 : HGNS →L[ℂ] HGNS) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.diag_um` (proof elided · prova elidida)

```lean
theorem diag_um : diag (fun _ => (1 : ℂ)) = 1 := …
```

**theorem** `TGLExt.OCalculoDoCalibre.star_diag` (proof elided · prova elidida)

> ★★★ `f(N)* = f̄(N)`.

```lean
theorem star_diag {f : ℤ → ℂ} (hf : Limitada f) :
    star (diag f) = diag (fun k => star (f k)) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.inner_diag` (proof elided · prova elidida)

> O produto interno passa o `f(N)` para o outro lado como `f̄(N)`.

```lean
theorem inner_diag {f : ℤ → ℂ} (hf : Limitada f) (u w : HGNS) :
    ⟪diag f u, w⟫_ℂ = ⟪u, diag (fun k => star (f k)) w⟫_ℂ := …
```

**def** `TGLExt.OCalculoDoCalibre.calF`

> A função `k ↦ 2^{itk} = e^{itk ln 2}`.

```lean
noncomputable def calF (t : ℝ) (k : ℤ) : ℂ :=
  Complex.exp (((t * (k : ℝ) * Real.log 2 : ℝ) : ℂ) * Complex.I)
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_calF` (proof elided · prova elidida)

```lean
theorem limitada_calF (t : ℝ) : Limitada (calF t) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.U_eq_diag` (proof elided · prova elidida)

> ★★★ O CALIBRE É `2^{itN}`.

```lean
theorem U_eq_diag (t : ℝ) : U t = diag (calF t) := …
```

**def** `TGLExt.OCalculoDoCalibre.ind`

> O indicador de `{k}`.

```lean
noncomputable def ind (k : ℤ) (j : ℤ) : ℂ := if j = k then 1 else 0
```

**theorem** `TGLExt.OCalculoDoCalibre.limitada_ind` (proof elided · prova elidida)

```lean
theorem limitada_ind (k : ℤ) : Limitada (ind k) := …
```

**def** `TGLExt.OCalculoDoCalibre.P`

> ★ A projeção espectral `P_k = 1_{{k}}(N)` sobre o autoespaço `H_k`.

```lean
noncomputable def P (k : ℤ) : HGNS →L[ℂ] HGNS := diag (ind k)
```

**theorem** `TGLExt.OCalculoDoCalibre.P_vec` (proof elided · prova elidida)

```lean
theorem P_vec (k : ℤ) (m : Mono) : P k (vec m) = if lag m = k then vec m else 0 := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_vec_mesmo` (proof elided · prova elidida)

```lean
theorem P_vec_mesmo (m : Mono) : P (lag m) (vec m) = vec m := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_idem` (proof elided · prova elidida)

```lean
theorem P_idem (k : ℤ) : P k * P k = P k := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_ortogonal` (proof elided · prova elidida)

```lean
theorem P_ortogonal {j k : ℤ} (h : j ≠ k) : P j * P k = 0 := …
```

**theorem** `TGLExt.OCalculoDoCalibre.star_P` (proof elided · prova elidida)

```lean
theorem star_P (k : ℤ) : star (P k) = P k := …
```

**theorem** `TGLExt.OCalculoDoCalibre.inner_P` (proof elided · prova elidida)

```lean
theorem inner_P (k : ℤ) (u w : HGNS) : ⟪P k u, w⟫_ℂ = ⟪u, P k w⟫_ℂ := …
```

**theorem** `TGLExt.OCalculoDoCalibre.ext_componentes` (proof elided · prova elidida)

> ★★★ UM VETOR É DETERMINADO PELAS SUAS COMPONENTES `P_k u`.

```lean
theorem ext_componentes {u u' : HGNS} (h : ∀ k, P k u = P k u') : u = u' := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_diag` (proof elided · prova elidida)

> `P_k f(N) = f(k) P_k`.

```lean
theorem P_diag (k : ℤ) {f : ℤ → ℂ} (hf : Limitada f) : P k * diag f = f k • P k := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_diag_apply` (proof elided · prova elidida)

```lean
theorem P_diag_apply (k : ℤ) {f : ℤ → ℂ} (hf : Limitada f) (u : HGNS) :
    P k (diag f u) = f k • P k u := …
```

**theorem** `TGLExt.OCalculoDoCalibre.P_nao_nulo` (proof elided · prova elidida)

> O autoespaço `H_k` não é nulo.

```lean
theorem P_nao_nulo (k : ℤ) : ∃ m : Mono, lag m = k ∧ vec m ≠ 0 ∧ P k (vec m) = vec m := …
```

**theorem** `TGLExt.OCalculoDoCalibre.algebraMap_eq` (proof elided · prova elidida)

```lean
theorem algebraMap_eq (c : ℂ) :
    algebraMap ℂ (HGNS →L[ℂ] HGNS) c = diag (fun _ => c) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.autovalor` (proof elided · prova elidida)

> Cada `f(k)` é autovalor de `f(N)`.

```lean
theorem autovalor {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) :
    ∃ ξ : HGNS, ξ ≠ 0 ∧ diag f ξ = f k • ξ := …
```

**theorem** `TGLExt.OCalculoDoCalibre.imagem_no_espectro` (proof elided · prova elidida)

```lean
theorem imagem_no_espectro {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) :
    f k ∈ spectrum ℂ (diag f) := …
```

**theorem** `TGLExt.OCalculoDoCalibre.o_espectro_de_f_de_N` (proof elided · prova elidida)

> ★★★★ Para `f` limitada, `σ(f(N)) = closure (f(ℤ))` [REAL].

```lean
theorem o_espectro_de_f_de_N {f : ℤ → ℂ} (hf : Limitada f) :
    spectrum ℂ (diag f) = closure (Set.range f) := …
```

### `TGLExt.OCentralizadorDeCuntz` · v421 · 56 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCentralizadorDeCuntz.lean)

> # O centralizador de Cuntz e o espectro de Connes `Γ(σ^ω)`
>
> Em `OTomitaDeCuntz`, `HipoteseDeConnes S` é a igualdade `S = espectroModular`, lida como
> `S(M) = Sp(Δ_ω)` para ESTE par `(M, ω)`.
> Aqui se calculam, sem hipótese, o centralizador de `ω` e o espectro de Connes `Γ(σ^ω)` [REAL], e a
> parede passa a ser o teorema geral de Connes, que vale para todo fator de tipo III e não fala de
> Cuntz [KNOWN: Connes, 1973, cap. 3].
>
> ## O que se prova
>
> 1. O centralizador `M_ω` (os pontos fixos de `σ_t = Ad U_{−t}`, o grupo modular lido em
>    `OTomitaDeCuntz`) e os graus
>    `M_k` (subespaços espectrais: `U_t x U_t* = 2^{ikt} x`), com `M_j M_k ⊆ M_{j+k}`,
>    `M_k* = M_{−k}`, `S_μ ∈ M_{|μ|}`, `S_μ S_ν* ∈ M_{|μ|−|ν|}` (`grau_mul`, `grau_star`,
>    `grau_opM`). Um `x ∈ M_k` leva `Ω` ao autoespaço de `Δ` de autovalor `2^{−k}`
>    (`grau_e_autovetor`).
> 2. ★★★ `ω` é um TRAÇO no núcleo: `ω(X S_μS_ν*) = ω(S_μS_ν* X)` para `|μ| = |ν|` e todo
>    `X ∈ M` (`traco`, pela relação KMS no fecho). As unidades matriciais `S_μS_ν*`
>    (`unidades`, `opM_diag_soma`).
> 3. ★★★★ O NÚCLEO TEM COMUTANTE RELATIVO TRIVIAL NO CENTRALIZADOR (`o_nucleo_e_trivial`): se
>    `z ∈ M_ω` comuta com todo `S_μS_ν*` de `|μ| = |ν|`, então `z = ω(z)·1`. Em particular
>    ★★★★ `o_centralizador_e_fator`: o centro de `M_ω` é `ℂ·1`.
> 4. ★★★★ LIGAÇÃO (`ligacao`): para `f ∈ M_ω` não nulo e `e ≠ 0`, existe `b ∈ M_ω` com
>    `e b f ≠ 0` (a projeção sobre o fecho de `M_ω f H` mora em `M`, comuta com o calibre e
>    com o núcleo, logo é `1`).
> 5. ★★★★ TODO PROJETOR VÊ TODOS OS GRAUS (`todo_grau`): para `e ∈ M_ω` não nulo e todo
>    `k ∈ ℤ`, existe `x ∈ M_k` com `e x e ≠ 0`.
> 6. ★★★★ O ESPECTRO DE CONNES É O ESPECTRO INTEIRO (`o_espectro_de_connes`):
>    `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2` (em unidades de `ln 2`), e o invariante `{0} ∪ exp Γ` é
>    `Sp(Δ) = {0} ∪ {2ᵏ}` (`o_invariante_e_o_espectro_modular`).
>
> ## A parede que sobra
>
> `HipoteseDeConnesGeral S : S = {0} ∪ exp Γ(σ^ω)`, para um conjunto `S`. Com `S = S(M)`, é o
> teorema de Connes para fatores de tipo III, `S(M) ∖ {0} = exp Γ(M)`, com `Γ(M) = Γ(σ^φ)` para
> QUALQUER estado normal fiel `φ` [KNOWN: Connes, 1973, cap. 3]. A independência de `φ` vem do
> cociclo de Radon–Nikodym `(Dψ : Dφ)_t`, e o cociclo pede Tomita para cada `ψ` (operador fechado
> não limitado, decomposição polar), o que a Mathlib não tem. Dela sai `HipoteseDeConnes`
> (`hipotese_de_connes_da_geral`) e, com `S = S(M)`, a leitura III_½
> (`o_tipo_III_meio_dado_connes_geral`); `S(M)` não é tipado [OPEN].

**theorem** `TGLExt.OCentralizadorDeCuntz.calF_add` (proof elided · prova elidida)

```lean
theorem calF_add (t : ℝ) (j k : ℤ) : calF t (j + k) = calF t j * calF t k := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.calF_zero` (proof elided · prova elidida)

```lean
theorem calF_zero (t : ℝ) : calF t 0 = 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.calF_neg_mul` (proof elided · prova elidida)

```lean
theorem calF_neg_mul (t : ℝ) (k : ℤ) : calF t (-k) * calF t k = 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.cal_eq` (proof elided · prova elidida)

```lean
theorem cal_eq (t : ℝ) : cal t = calF t 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.star_calF_neg` (proof elided · prova elidida)

```lean
theorem star_calF_neg (t : ℝ) (k : ℤ) : star (calF (-t) k) = calF t k := …
```

**def** `TGLExt.OCentralizadorDeCuntz.Grau`

> O grau `k`: `x ∈ M` com `U_t x = 2^{ikt} x U_t` (o subespaço espectral do grupo modular).

```lean
def Grau (k : ℤ) (x : HGNS →L[ℂ] HGNS) : Prop :=
  x ∈ M ∧ ∀ t : ℝ, U t * x = calF t k • (x * U t)
```

**def** `TGLExt.OCentralizadorDeCuntz.Centralizador`

> ★ O CENTRALIZADOR `M_ω`: os pontos fixos do grupo modular.

```lean
def Centralizador (x : HGNS →L[ℂ] HGNS) : Prop := x ∈ M ∧ ∀ t : ℝ, U t * x = x * U t
```

**theorem** `TGLExt.OCentralizadorDeCuntz.centralizador_iff` (proof elided · prova elidida)

```lean
theorem centralizador_iff {x : HGNS →L[ℂ] HGNS} : Centralizador x ↔ Grau 0 x := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.comuta_U` (proof elided · prova elidida)

```lean
theorem comuta_U {x : HGNS →L[ℂ] HGNS} (hx : Centralizador x) (t : ℝ) : U t * x = x * U t := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_mul` (proof elided · prova elidida)

```lean
theorem grau_mul {j k : ℤ} {x y : HGNS →L[ℂ] HGNS} (hx : Grau j x) (hy : Grau k y) :
    Grau (j + k) (x * y) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_star` (proof elided · prova elidida)

```lean
theorem grau_star {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) : Grau (-k) (star x) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_um` (proof elided · prova elidida)

```lean
theorem grau_um : Grau 0 (1 : HGNS →L[ℂ] HGNS) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_S` (proof elided · prova elidida)

```lean
theorem grau_S (b : Bool) : Grau 1 (S b) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_Sw` (proof elided · prova elidida)

```lean
theorem grau_Sw (μ : List Bool) : Grau μ.length (Sw μ) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_opM` (proof elided · prova elidida)

```lean
theorem grau_opM (m : Mono) : Grau (lag m) (opM m) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.centralizador_mul` (proof elided · prova elidida)

```lean
theorem centralizador_mul {x y : HGNS →L[ℂ] HGNS} (hx : Centralizador x) (hy : Centralizador y) :
    Centralizador (x * y) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.centralizador_star` (proof elided · prova elidida)

```lean
theorem centralizador_star {x : HGNS →L[ℂ] HGNS} (hx : Centralizador x) :
    Centralizador (star x) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.centralizador_um` (proof elided · prova elidida)

```lean
theorem centralizador_um : Centralizador (1 : HGNS →L[ℂ] HGNS) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.opM_centralizador` (proof elided · prova elidida)

> Os monômios do núcleo (`|μ| = |ν|`) estão no centralizador.

```lean
theorem opM_centralizador {m : Mono} (hm : m.1.length = m.2.length) : Centralizador (opM m) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.componente_de_autovetor` (proof elided · prova elidida)

> Um autovetor do calibre com caráter `2^{ikt}` só tem componentes de desnível `k`.

```lean
theorem componente_de_autovetor {u : HGNS} {k : ℤ} (hu : ∀ t, U t u = calF t k • u) {m : Mono}
    (hm : lag m ≠ k) : ⟪vec m, u⟫_ℂ = 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_no_autoespaco` (proof elided · prova elidida)

> ★★★ Um elemento de grau `k` leva o vácuo ao autoespaço `H_k` do calibre.

```lean
theorem grau_no_autoespaco {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) :
    P k (x vacuo) = x vacuo := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_e_autovetor` (proof elided · prova elidida)

> ★★★★ Um `x ∈ M_k` leva `Ω` a um autovetor de `Δ^{1/2}` de autovalor `2^{−k/2}`
>     (autovalor `2^{−k}` de `Δ`).

```lean
theorem grau_e_autovetor {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) :
    (x vacuo, ((dR k : ℝ) : ℂ) • x vacuo) ∈ grafoDelta ∧ dR k * dR k = (2 : ℝ) ^ (-k) := …
```

**def** `TGLExt.OCentralizadorDeCuntz.estado`

> O estado vetorial `ω(X) = ⟨Ω, XΩ⟩`.

```lean
noncomputable def estado (X : HGNS →L[ℂ] HGNS) : ℂ := ⟪vacuo, X vacuo⟫_ℂ
```

**theorem** `TGLExt.OCentralizadorDeCuntz.estado_um` (proof elided · prova elidida)

```lean
theorem estado_um : estado 1 = 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.traco` (proof elided · prova elidida)

> ★★★ `ω` É UM TRAÇO NO NÚCLEO: `ω(X S_μS_ν*) = ω(S_μS_ν* X)` para `|μ| = |ν|`, `X ∈ M`.

```lean
theorem traco {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) {y : Mono} (hy : y.1.length = y.2.length) :
    estado (X * opM y) = estado (opM y * X) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.iso_comp` (proof elided · prova elidida)

> `S_ν* S_α = [ν = α]` para palavras de mesmo comprimento.

```lean
theorem iso_comp (ν : List Bool) : ∀ α : List Bool, ν.length = α.length →
    star (Sw ν) * Sw α = if ν = α then 1 else 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.unidades` (proof elided · prova elidida)

> As unidades matriciais: `(S_μS_ν*)(S_αS_β*) = [ν = α] S_μS_β*` se `|ν| = |α|`.

```lean
theorem unidades {μ ν α β : List Bool} (h : ν.length = α.length) :
    opM (μ, ν) * opM (α, β) = if ν = α then opM (μ, β) else 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.opM_diag_soma` (proof elided · prova elidida)

> `S_μS_μ* = S_{μ0}S_{μ0}* + S_{μ1}S_{μ1}*` (a relação de Cuntz no fim da palavra).

```lean
theorem opM_diag_soma (μ : List Bool) :
    opM (μ, μ) = opM (μ ++ [false], μ ++ [false]) + opM (μ ++ [true], μ ++ [true]) := …
```

**def** `TGLExt.OCentralizadorDeCuntz.ComutaComNucleo`

> `z` comuta com o núcleo (os monômios `S_μS_ν*` de `|μ| = |ν|`).

```lean
def ComutaComNucleo (z : HGNS →L[ℂ] HGNS) : Prop :=
  ∀ m : Mono, m.1.length = m.2.length → opM m * z = z * opM m
```

**theorem** `TGLExt.OCentralizadorDeCuntz.fora_da_diagonal` (proof elided · prova elidida)

```lean
theorem fora_da_diagonal {μ ν : List Bool} (hl : μ.length = ν.length) :
    estado (opM (μ, ν) * z) = if μ = ν then estado (opM (ν, ν) * z) else 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.diagonal_igual` (proof elided · prova elidida)

```lean
theorem diagonal_igual {μ ν : List Bool} (hl : μ.length = ν.length) :
    estado (opM (μ, μ) * z) = estado (opM (ν, ν) * z) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.diagonal_valor` (proof elided · prova elidida)

> `2^{|μ|} ω(S_μS_μ* z) = ω(z)`.

```lean
theorem diagonal_valor : ∀ (n : ℕ) (μ : List Bool), μ.length = n →
    (2 : ℂ) ^ n * estado (opM (μ, μ) * z) = estado z := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.formula` (proof elided · prova elidida)

> `2^{|μ|} ω(S_νS_μ* z) = [ν = μ] ω(z)` para `|μ| = |ν|`.

```lean
theorem formula {μ ν : List Bool} (hl : μ.length = ν.length) :
    (2 : ℂ) ^ μ.length * estado (opM (ν, μ) * z) = if ν = μ then estado z else 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.inner_vec_z` (proof elided · prova elidida)

```lean
theorem inner_vec_z (z : HGNS →L[ℂ] HGNS) (μ ν : List Bool) :
    ⟪vec (μ, ν), z vacuo⟫_ℂ = estado (opM (ν, μ) * z) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.comuta_um` (proof elided · prova elidida)

```lean
theorem comuta_um : ComutaComNucleo (1 : HGNS →L[ℂ] HGNS) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_nucleo_e_trivial` (proof elided · prova elidida)

> ★★★★ O NÚCLEO TEM COMUTANTE RELATIVO TRIVIAL NO CENTRALIZADOR: se `z ∈ M` é fixo pelo
>     calibre e comuta com todo `S_μS_ν*` de `|μ| = |ν|`, então `z = ω(z)·1`.

```lean
theorem o_nucleo_e_trivial {z : HGNS →L[ℂ] HGNS} (hz : z ∈ M) (hU : ∀ t, U t * z = z * U t)
    (hA : ComutaComNucleo z) : z = estado z • 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_centralizador_e_fator` (proof elided · prova elidida)

> ★★★★ O CENTRALIZADOR É UM FATOR: o centro de `M_ω` é `ℂ·1`.

```lean
theorem o_centralizador_e_fator {z : HGNS →L[ℂ] HGNS} (hz : Centralizador z)
    (hc : ∀ a, Centralizador a → a * z = z * a) : z = estado z • 1 := …
```

**def** `TGLExt.OCentralizadorDeCuntz.geradoresK`

> Os vetores `b f ξ`, com `b ∈ M_ω`.

```lean
noncomputable def geradoresK (f : HGNS →L[ℂ] HGNS) : Set HGNS :=
  {v | ∃ b, Centralizador b ∧ ∃ ξ, v = b (f ξ)}
```

**abbrev** `TGLExt.OCentralizadorDeCuntz.K`

> O fecho de `M_ω f H`.

```lean
noncomputable abbrev K (f : HGNS →L[ℂ] HGNS) : Submodule ℂ HGNS :=
  (Submodule.span ℂ (geradoresK f)).topologicalClosure
```

**theorem** `TGLExt.OCentralizadorDeCuntz.gerador_mem` (proof elided · prova elidida)

```lean
theorem gerador_mem (f : HGNS →L[ℂ] HGNS) {v : HGNS} (hv : v ∈ geradoresK f) : v ∈ K f := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.K_invariante` (proof elided · prova elidida)

```lean
theorem K_invariante (f : HGNS →L[ℂ] HGNS) {T : HGNS →L[ℂ] HGNS}
    (hT : ∀ v ∈ geradoresK f, T v ∈ K f) : ∀ u ∈ K f, T u ∈ K f := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.K_anula` (proof elided · prova elidida)

```lean
theorem K_anula (f : HGNS →L[ℂ] HGNS) {e : HGNS →L[ℂ] HGNS}
    (h : ∀ v ∈ geradoresK f, e v = 0) : ∀ u ∈ K f, e u = 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.ligacao` (proof elided · prova elidida)

> ★★★★ LIGAÇÃO: se `f ∈ M_ω` e `e` não são nulos, existe `b ∈ M_ω` com `e b f ≠ 0`.

```lean
theorem ligacao {e f : HGNS →L[ℂ] HGNS} (hf : Centralizador f) (hf0 : f ≠ 0) (he0 : e ≠ 0) :
    ∃ b, Centralizador b ∧ e * b * f ≠ 0 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.isometria_Sw` (proof elided · prova elidida)

```lean
theorem isometria_Sw (n : ℕ) :
    star (Sw (List.replicate n false)) * Sw (List.replicate n false) = 1 := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.grau_replicate` (proof elided · prova elidida)

```lean
theorem grau_replicate (n : ℕ) : Grau n (Sw (List.replicate n false)) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.todo_grau` (proof elided · prova elidida)

> ★★★★ TODO ELEMENTO NÃO NULO DO CENTRALIZADOR VÊ TODOS OS GRAUS: para `e ∈ M_ω`, `e ≠ 0`,
>     e todo `k ∈ ℤ`, existe `x ∈ M_k` com `e x e ≠ 0`.

```lean
theorem todo_grau {e : HGNS →L[ℂ] HGNS} (he : Centralizador e) (he0 : e ≠ 0) (k : ℤ) :
    ∃ x, Grau k x ∧ e * x * e ≠ 0 := …
```

**def** `TGLExt.OCentralizadorDeCuntz.espectroReduzido`

> O espectro de Arveson do grupo modular restrito a `eMe`, em unidades de `ln 2` (a ação é
>     periódica, de período `2π/ln 2`): os graus `k` com `e M_k e ≠ 0`.

```lean
def espectroReduzido (e : HGNS →L[ℂ] HGNS) : Set ℤ := {k | ∃ x, Grau k x ∧ e * x * e ≠ 0}
```

**def** `TGLExt.OCentralizadorDeCuntz.espectroDeArveson`

> O espectro de Arveson do grupo modular `σ^ω`.

```lean
noncomputable def espectroDeArveson : Set ℤ := espectroReduzido 1
```

**def** `TGLExt.OCentralizadorDeCuntz.espectroDeConnes`

> ★ O ESPECTRO DE CONNES `Γ(σ^ω)`: a interseção dos espectros reduzidos sobre os projetores
>     não nulos do centralizador.

```lean
def espectroDeConnes : Set ℤ :=
  {k | ∀ e : HGNS →L[ℂ] HGNS, Centralizador e → e * e = e → star e = e → e ≠ 0 →
    k ∈ espectroReduzido e}
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_espectro_de_connes` (proof elided · prova elidida)

> ★★★★ O ESPECTRO DE CONNES É O ESPECTRO INTEIRO: `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2`.

```lean
theorem o_espectro_de_connes : espectroDeConnes = Set.univ ∧ espectroDeArveson = Set.univ := …
```

**def** `TGLExt.OCentralizadorDeCuntz.invarianteDeConnes`

> O invariante `{0} ∪ exp Γ`, lido nos autovalores `2^{−k}` de `Δ` (`grau_e_autovetor`).

```lean
def invarianteDeConnes : Set ℂ := {0} ∪ {z | ∃ k ∈ espectroDeConnes, z = potDois (-k)}
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_invariante_e_o_espectro_modular` (proof elided · prova elidida)

> ★★★★ `{0} ∪ exp Γ(σ^ω) = Sp(Δ) = {0} ∪ {2ᵏ}`.

```lean
theorem o_invariante_e_o_espectro_modular : invarianteDeConnes = espectroModular := …
```

**def** `TGLExt.OCentralizadorDeCuntz.HipoteseDeConnesGeral`

> A igualdade `S = {0} ∪ exp Γ(σ^ω)`, para um conjunto `S ⊆ ℂ`. Leitura: `S = S(M)`, com o
>     teorema de Connes para um fator de tipo III, `S(M) = {0} ∪ exp Γ(M)` e `Γ(M) = Γ(σ^φ)` para
>     QUALQUER estado normal fiel `φ`, aqui com `φ = ω` [KNOWN: Connes, 1973, cap. 3]. A independência
>     de `φ` é o cociclo de Radon–Nikodym `(Dψ : Dφ)_t`, que pede Tomita para cada `ψ`, fora da
>     Mathlib; `S(M)` não é tipado [OPEN].

```lean
def HipoteseDeConnesGeral (S : Set ℂ) : Prop := S = invarianteDeConnes
```

**theorem** `TGLExt.OCentralizadorDeCuntz.hipotese_de_connes_da_geral` (proof elided · prova elidida)

> A hipótese de `OTomitaDeCuntz`, própria do par `(M, ω)`, sai da geral.

```lean
theorem hipotese_de_connes_da_geral (S : Set ℂ) (h : HipoteseDeConnesGeral S) :
    HipoteseDeConnes S := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_tipo_III_meio_dado_connes_geral` (proof elided · prova elidida)

> Para um conjunto `S ⊆ ℂ` com `S = {0} ∪ exp Γ(σ^ω)`: `S = {0} ∪ {2ᵏ}` e, para `q ∈ (0, 1)`,
>     `S ∖ {0} = {qᵏ} ⇔ q = 1/2` [REAL]. Com `S = S(M)` e o teorema de Connes, é o tipo III_½ de `M`;
>     `S(M)` não é tipado [OPEN].

```lean
theorem o_tipo_III_meio_dado_connes_geral (S : Set ℂ) (hS : HipoteseDeConnesGeral S) :
    S = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (S \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := …
```

**theorem** `TGLExt.OCentralizadorDeCuntz.o_centralizador_de_cuntz` (proof elided · prova elidida)

> ★★★★ O CENTRALIZADOR DE CUNTZ E O ESPECTRO DE CONNES, SEM CONDIÇÃO:
>     (i) o centro do centralizador `M_ω` é trivial;
>     (ii) todo `e ∈ M_ω` não nulo vê todos os graus;
>     (iii) `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2`;
>     (iv) `{0} ∪ exp Γ(σ^ω) = Sp(Δ) = {0} ∪ {2ᵏ}`.

```lean
theorem o_centralizador_de_cuntz :
    (∀ z, Centralizador z → (∀ a, Centralizador a → a * z = z * a) → z = estado z • 1) ∧
    (∀ e, Centralizador e → e ≠ 0 → ∀ k : ℤ, ∃ x, Grau k x ∧ e * x * e ≠ 0) ∧
    espectroDeConnes = Set.univ ∧ espectroDeArveson = Set.univ ∧
    invarianteDeConnes = {0} ∪ Set.range potDois := …
```

### `TGLExt.OCentroEmDimensaoInfinita` · v421 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCentroEmDimensaoInfinita.lean)

> # O centro em dimensão infinita: o que cai, e o traço que foge
>
> O teorema de `AConvergenciaSemEsconderijo` (e o de `OConvergenciaDeFrigerio`) vale em índice
> finito. Aqui, em teorema, o que acontece com cada peça num exemplo de índice infinito: o salto `S`
> nas funções `ℕ → ℂ` (sem norma; `Sᴴ` é o adjunto na base, `a_matriz_do_adjunto`).
>
> * ★★ `nenhum_multiplo_da_identidade_tem_traco_um`: com índice infinito, `c·1` só tem diagonal
>   somável com `c = 0`; nenhum `c·1` tem traço um. O alvo `(tr σ(0)/n)·1` não existe.
> * ★★ `a_pureza_do_centro` e `o_centro_some_na_norma`: em dimensão `n`, `‖centro‖²_HS = 1/n → 0`
>   com o traço fixo em um: o centro some da norma de Hilbert–Schmidt sem perder o traço.
> * ★★ `o_balanco_tem_traco_nulo`: em dimensão finita, `tr(∑ (L Lᴴ − Lᴴ L)) = 0` sempre.
>   ★★★ `o_balanco_do_salto_tem_traco_menos_um`: em `ℓ(ℕ)` o deslocamento `S` (o salto) é isometria
>   (`SᴴS = 1`), `SSᴴ − SᴴS = −|0⟩⟨0|`, de traço `−1`: impossível em dimensão finita. Que esse
>   traço seja o índice de Fredholm de `S` é [KNOWN] e não é tipado aqui.
> * ★★★ `o_salto_sem_esconderijo`: quem comuta com `S` e com `Sᴴ` é escalar na base. Só com `S`
>   há esconderijo (`so_com_o_salto_ha_esconderijo`): o adjunto conta, como em `NoComutante`.
> * ★★ `o_gerador_do_salto_na_diagonal`: `S D_p Sᴴ − ½(SᴴS D_p + D_p SᴴS) = D_{p'}`, com
>   `p'₀ = −p₀`, `p'ₙ₊₁ = pₙ − pₙ₊₁`: na diagonal, a equação mestra do salto é a cadeia
>   `CadeiaDoSalto`.
> * ★★★★ PAREDE `sem_esconderijo_o_traco_foge`: a solução de Poisson `pₙ(t) = e^{−t} tⁿ/n!` parte de
>   `|0⟩⟨0|`, resolve a cadeia, guarda o traço um em todo tempo, e cada entrada tende a `0`; o limite
>   entrada a entrada é `0`, que não é estado; e a cadeia não tem estado estacionário
>   (`nao_ha_estado_estacionario`). Neste exemplo de índice infinito, a ausência de esconderijo
>   não dá estado limite.
> * ★★ `o_passo_de_bolzano_pede_dimensao_finita` (Riesz): a bola fechada é compacta ⇔ dimensão
>   finita. O passo de `OLimiteInvariante` e de `o_limite_pesado_e_invariante` (órbita limitada tem
>   subsequência convergente) usa essa compacidade.
>
> O que fica [KNOWN, não tipado]: com um estado estacionário fiel e NORMAL numa álgebra de von
> Neumann, a convergência volta em forma fraca (Frigerio 1978; Frigerio–Verri 1982). `AFronteira`
> não é tocada. Sem sorry, sem axiom.

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_diagonal_de_c_vezes_um` (proof elided · prova elidida)

> Em índice infinito, `c·1` só tem diagonal somável com `c = 0`.

```lean
theorem a_diagonal_de_c_vezes_um (ι : Type*) [Infinite ι] (c : ℂ) :
    Summable (fun _ : ι => c) ↔ c = 0 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.nenhum_multiplo_da_identidade_tem_traco_um` (proof elided · prova elidida)

> ★★ Em índice infinito, nenhum `c·1` tem traço um.

```lean
theorem nenhum_multiplo_da_identidade_tem_traco_um (ι : Type*) [Infinite ι] (c : ℂ) :
    ¬ HasSum (fun _ : ι => c) 1 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_pureza_do_centro` (proof elided · prova elidida)

> ★★ A pureza do centro: em dimensão `n`, `‖centro‖²_HS = 1/n`.

```lean
theorem a_pureza_do_centro (n : ℕ) (hn : 0 < n) : normaHS (centro (Fin n)) = 1 / n := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_centro_some_na_norma` (proof elided · prova elidida)

> ★★ O centro some da norma: `‖centro (Fin (n+1))‖²_HS → 0`, com o traço sempre um.

```lean
theorem o_centro_some_na_norma :
    Tendsto (fun n : ℕ => normaHS (centro (Fin (n + 1)))) atTop (𝓝 0) ∧
      ∀ n : ℕ, trace (centro (Fin (n + 1))) = 1 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_balanco_tem_traco_nulo` (proof elided · prova elidida)

> ★★ Em dimensão finita o balanço dos cortes tem traço nulo.

```lean
theorem o_balanco_tem_traco_nulo {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (L : Fin m → Matrix ι ι ℂ) : trace (balanco L) = 0 := …
```

**def** `TGLExt.OCentroEmDimensaoInfinita.salto`

> O salto que desloca, em `ℓ(ℕ)`: `(S f) 0 = 0`, `(S f)(n+1) = f n`.

```lean
def salto : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := if n = 0 then 0 else f (n - 1)
  map_add' f g := by
    funext n
    by_cases h : n = 0 <;> simp [h]
  map_smul' c f := by
    funext n
    by_cases h : n = 0 <;> simp [h]
```

**def** `TGLExt.OCentroEmDimensaoInfinita.saltoAdj`

> O adjunto do salto: `(Sᴴ f) n = f (n+1)`.

```lean
def saltoAdj : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := f (n + 1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
```

**def** `TGLExt.OCentroEmDimensaoInfinita.base`

> A base: `eₙ`.

```lean
def base (n : ℕ) : ℕ → ℂ := fun k => if k = n then 1 else 0
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.salto_base` (proof elided · prova elidida)

```lean
theorem salto_base (n : ℕ) : salto (base n) = base (n + 1) := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.saltoAdj_base_zero` (proof elided · prova elidida)

```lean
theorem saltoAdj_base_zero : saltoAdj (base 0) = 0 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.saltoAdj_base_succ` (proof elided · prova elidida)

```lean
theorem saltoAdj_base_succ (n : ℕ) : saltoAdj (base (n + 1)) = base n := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_matriz_do_adjunto` (proof elided · prova elidida)

> A matriz de `Sᴴ` é a transposta (real) da de `S`: `⟨eₘ, S eₙ⟩ = ⟨eₙ, Sᴴ eₘ⟩`.

```lean
theorem a_matriz_do_adjunto (m n : ℕ) : salto (base n) m = saltoAdj (base m) n := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_salto_e_isometria` (proof elided · prova elidida)

> O salto é isometria: `SᴴS = 1`.

```lean
theorem o_salto_e_isometria (f : ℕ → ℂ) : saltoAdj (salto f) = f := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_balanco_do_salto` (proof elided · prova elidida)

> `SSᴴ − SᴴS = −|0⟩⟨0|`.

```lean
theorem o_balanco_do_salto (f : ℕ → ℂ) :
    salto (saltoAdj f) - saltoAdj (salto f) = -(f 0 • base 0) := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_balanco_do_salto_tem_traco_menos_um` (proof elided · prova elidida)

> ★★★ O balanço do salto tem traço `−1`: `∑ₙ ⟨eₙ, (SSᴴ − SᴴS) eₙ⟩ = −1`. Em dimensão finita o
>     traço do balanço é sempre `0` (`o_balanco_tem_traco_nulo`).

```lean
theorem o_balanco_do_salto_tem_traco_menos_um :
    HasSum (fun n => (salto (saltoAdj (base n)) - saltoAdj (salto (base n))) n) (-1) := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_salto_sem_esconderijo` (proof elided · prova elidida)

> ★★★ O SALTO SEM ESCONDERIJO: quem comuta com `S` e com `Sᴴ` é escalar na base.

```lean
theorem o_salto_sem_esconderijo (T : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ))
    (h1 : ∀ f, T (salto f) = salto (T f)) (h2 : ∀ f, T (saltoAdj f) = saltoAdj (T f)) :
    ∃ c : ℂ, ∀ n, T (base n) = c • base n := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.so_com_o_salto_ha_esconderijo` (proof elided · prova elidida)

> Só com `S` há esconderijo: `S` comuta consigo e não é escalar.

```lean
theorem so_com_o_salto_ha_esconderijo :
    (∀ f, salto (salto f) = salto (salto f)) ∧ ¬ ∃ c : ℂ, ∀ n, salto (base n) = c • base n := …
```

**def** `TGLExt.OCentroEmDimensaoInfinita.diagonalDe`

> A multiplicação por `p`.

```lean
def diagonalDe (p : ℕ → ℂ) : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := p n * f n
  map_add' f g := by
    funext n
    simp [mul_add]
  map_smul' c f := by
    funext n
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring
```

**def** `TGLExt.OCentroEmDimensaoInfinita.derivaDaCadeia`

> A derivada da cadeia: `p'₀ = −p₀`, `p'ₙ₊₁ = pₙ − pₙ₊₁`.

```lean
def derivaDaCadeia (p : ℕ → ℂ) : ℕ → ℂ := fun n => if n = 0 then -p 0 else p (n - 1) - p n
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_gerador_do_salto_na_diagonal` (proof elided · prova elidida)

> ★★ O gerador de Lindblad do salto, na diagonal:
>     `S D_p Sᴴ − ½·(SᴴS D_p + D_p SᴴS) = D_{p'}`.

```lean
theorem o_gerador_do_salto_na_diagonal (p : ℕ → ℂ) (f : ℕ → ℂ) :
    salto (diagonalDe p (saltoAdj f))
      - (1 / 2 : ℂ) • (saltoAdj (salto (diagonalDe p f)) + diagonalDe p (saltoAdj (salto f)))
      = diagonalDe (derivaDaCadeia p) f := …
```

**def** `TGLExt.OCentroEmDimensaoInfinita.CadeiaDoSalto`

> `p` resolve a cadeia do salto em `[0, ∞)`.

```lean
def CadeiaDoSalto (p : ℝ → ℕ → ℝ) : Prop :=
  ∀ t, 0 ≤ t → ∀ n, HasDerivAt (fun s => p s n) (if n = 0 then -p t 0 else p t (n - 1) - p t n) t
```

**def** `TGLExt.OCentroEmDimensaoInfinita.poisson`

> A solução de Poisson: `pₙ(t) = e^{−t} tⁿ/n!`.

```lean
noncomputable def poisson (t : ℝ) (n : ℕ) : ℝ := Real.exp (-t) * t ^ n / n.factorial
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.poisson_no_zero` (proof elided · prova elidida)

```lean
theorem poisson_no_zero (n : ℕ) : poisson 0 n = if n = 0 then 1 else 0 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.poisson_nonneg` (proof elided · prova elidida)

```lean
theorem poisson_nonneg (t : ℝ) (ht : 0 ≤ t) (n : ℕ) : 0 ≤ poisson t n := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_poisson_resolve_a_cadeia` (proof elided · prova elidida)

> A solução de Poisson resolve a cadeia (em todo tempo).

```lean
theorem a_poisson_resolve_a_cadeia : CadeiaDoSalto poisson := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_poisson_soma_um` (proof elided · prova elidida)

> A solução de Poisson guarda o traço: `∑ₙ pₙ(t) = 1` em todo tempo.

```lean
theorem a_poisson_soma_um (t : ℝ) : HasSum (fun n => poisson t n) 1 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.cada_nivel_esvazia` (proof elided · prova elidida)

> Cada nível esvazia: `pₙ(t) → 0`.

```lean
theorem cada_nivel_esvazia (n : ℕ) : Tendsto (fun t => poisson t n) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.a_massa_foge_ao_infinito` (proof elided · prova elidida)

> A massa de todo começo finito esvazia: `∑_{n<N} pₙ(t) → 0`, e o total é sempre um.

```lean
theorem a_massa_foge_ao_infinito (N : ℕ) :
    Tendsto (fun t => ∑ n ∈ Finset.range N, poisson t n) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.nao_ha_estado_estacionario` (proof elided · prova elidida)

> A cadeia não tem estado estacionário: derivada nula obriga `q = 0`.

```lean
theorem nao_ha_estado_estacionario (q : ℕ → ℝ)
    (h : ∀ n, (if n = 0 then -q 0 else q (n - 1) - q n) = 0) : ∀ n, q n = 0 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_limite_nao_e_estado` (proof elided · prova elidida)

> O limite entrada a entrada da solução de Poisson é `0`, que não é estado.

```lean
theorem o_limite_nao_e_estado (q : ℕ → ℝ)
    (hq : ∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 (q n))) : q = 0 ∧ ¬ HasSum q 1 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.sem_esconderijo_o_traco_foge` (proof elided · prova elidida)

> ★★★★ PAREDE: SEM ESCONDERIJO, O TRAÇO FOGE. Nas funções `ℕ → ℂ`, com o salto `S`: quem comuta
>     com `S` e `Sᴴ` é escalar na base; a solução de Poisson resolve a cadeia (a equação mestra do
>     salto na diagonal), parte de `|0⟩⟨0|`, guarda o traço um em todo tempo, e cada entrada tende
>     a `0`; nenhuma sequência de soma um é o limite entrada a entrada, e a cadeia não tem estado
>     estacionário de soma um.

```lean
theorem sem_esconderijo_o_traco_foge :
    (∀ T : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ), (∀ f, T (salto f) = salto (T f)) →
        (∀ f, T (saltoAdj f) = saltoAdj (T f)) → ∃ c : ℂ, ∀ n, T (base n) = c • base n) ∧
      CadeiaDoSalto poisson ∧ (∀ n, poisson 0 n = if n = 0 then 1 else 0) ∧
      (∀ t, HasSum (fun n => poisson t n) 1) ∧
      (∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 0)) ∧
      (¬ ∃ q : ℕ → ℝ, HasSum q 1 ∧ ∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 (q n))) ∧
      ¬ ∃ q : ℕ → ℝ, HasSum q 1 ∧ ∀ n, (if n = 0 then -q 0 else q (n - 1) - q n) = 0 := …
```

**theorem** `TGLExt.OCentroEmDimensaoInfinita.o_passo_de_bolzano_pede_dimensao_finita` (proof elided · prova elidida)

> ★★ (Riesz) A bola fechada é compacta se e somente se a dimensão é finita. O passo de
>     `OLimiteInvariante` (órbita limitada tem subsequência convergente) usa essa compacidade.

```lean
theorem o_passo_de_bolzano_pede_dimensao_finita (E : Type*) [NormedAddCommGroup E]
    [NormedSpace ℂ E] : IsCompact (Metric.closedBall (0 : E) 1) ↔ FiniteDimensional ℂ E := …
```

### `TGLExt.OChaoDeHilbert` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OChaoDeHilbert.lean)

> # O chão de Hilbert: o sinal do comutador e o fantasma
>
> Leitura [ONTO]: o chão do espectro é o chão de Hilbert (`OChaoDoEspectro`). O sinal do comutador
> `[a, a†] = ±1` e o chão do espectro de `N = a†a`: na escada algébrica, com vácuo, os degraus
> são `{0, 1, 2, …}` (sinal +1) ou `{0, −1, −2, …}` (sinal −1); no espaço de Hilbert, o chão vem
> da positividade.
>
> Escada abstrata: `a, ad : M →ₗ[ℂ] M` com `[a, ad] = s` (`Comutador a ad s`), `N = ad ∘ a`.
>
> * `N_desce` e `N_sobe`: `N (a x) = a (N x) − s·a x`, `N (ad x) = ad (N x) + s·ad x`.
> * ★★ `a_escada_do_vacuo`: com `a Ω = 0`, `N (adⁿ Ω) = (s·n)·adⁿ Ω`.
> * ★★ `a_norma_da_escada`: para toda forma `B` (sesquilinear à direita, sem pedir positividade)
>   em que `ad` é o adjunto de `a`, `B(adⁿΩ, adⁿΩ) = sⁿ · n! · B(Ω, Ω)`.
> * ★★★ `o_fantasma`: com `s = −1` e vácuo, a primeira excitação tem `N = −1` e
>   `B(adΩ, adΩ) = −B(Ω, Ω)`: energia que desce sem fundo E norma negativa. É o fantasma.
>
> No espaço de Hilbert (`B = ⟪·,·⟫`, positiva):
>
> * ★★★ `o_chao_e_de_hilbert`: `⟪x, N x⟫ = ‖a x‖² ≥ 0` QUALQUER QUE SEJA o sinal do comutador.
>   O chão vem da positividade do produto interno, não do sinal.
> * ★★ `com_mais_um_o_vacuo_gera_os_naturais`: `s = 1`, `a Ω = 0`: `N (adⁿΩ) = n·adⁿΩ` e
>   `‖adⁿΩ‖² = n!·‖Ω‖²`.
> * ★★★ `os_degraus_sao_naturais`: `s = 1`, `x ≠ 0`, `N x = λ x` com `λ` real ⇒ `λ ∈ ℕ`.
> * ★★★ `em_hilbert_menos_um_nao_tem_vacuo`: `s = −1` ⇒ `‖x‖ ≤ ‖a x‖`; `a x = 0` só para
>   `x = 0`; e `⟪x, N x⟫ ≥ ‖x‖²` (o chão continua lá, em 1). O sinal −1 só troca quem desce.
>
> O sinal do comutador NÃO escolhe sozinho entre haver e não haver chão.
> Num espaço de Hilbert o chão existe sempre (é `X†X`); o que o sinal escolhe, havendo vácuo,
> é se o espaço pode ser de Hilbert. O fantasma é a norma negativa.
>
> Fiação: ★★ `o_chao_do_corte_e_o_mesmo`: o salto do kernel `L = saltoDe P 0 √(2·betatgl)` dá
> `Lᴴ L = betatgl · (1 − reflexo P) = betatgl · K_∂`, positivo semidefinido: o `K = 1 − M` do
> PsiBit tem o chão pela mesma razão que `N = a†a`.
>
> O que NÃO está aqui: operadores não limitados com domínio (a escada é algébrica, num espaço
> pré-Hilbert qualquer, que é o que o argumento usa); a soma das energias de ponto zero
> não é tocada. `AFronteira` segue [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.OChaoDeHilbert.Comutador`

> O comutador `[a, ad] = s`.

```lean
def Comutador (a ad : M →ₗ[ℂ] M) (s : ℂ) : Prop := ∀ x, a (ad x) - ad (a x) = s • x
```

**def** `TGLExt.OChaoDeHilbert.numero`

> O número `N = ad ∘ a`.

```lean
def numero (a ad : M →ₗ[ℂ] M) (x : M) : M := ad (a x)
```

**theorem** `TGLExt.OChaoDeHilbert.N_desce` (proof elided · prova elidida)

```lean
theorem N_desce (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (x : M) :
    numero a ad (a x) = a (numero a ad x) - s • a x := …
```

**theorem** `TGLExt.OChaoDeHilbert.N_sobe` (proof elided · prova elidida)

```lean
theorem N_sobe (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (x : M) :
    numero a ad (ad x) = ad (numero a ad x) + s • ad x := …
```

**theorem** `TGLExt.OChaoDeHilbert.a_escada_do_vacuo` (proof elided · prova elidida)

> ★★ A escada do vácuo: `N (adⁿ Ω) = (s·n)·adⁿ Ω`.

```lean
theorem a_escada_do_vacuo (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (Ω : M)
    (hΩ : a Ω = 0) (n : ℕ) : numero a ad ((⇑ad)^[n] Ω) = (s * n) • (⇑ad)^[n] Ω := …
```

**theorem** `TGLExt.OChaoDeHilbert.a_norma_da_escada` (proof elided · prova elidida)

> ★★ A norma da escada, para toda forma em que `ad` é o adjunto de `a`:
>     `B(adⁿΩ, adⁿΩ) = sⁿ · n! · B(Ω, Ω)`.

```lean
theorem a_norma_da_escada (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s)
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) (n : ℕ) :
    B ((⇑ad)^[n] Ω) ((⇑ad)^[n] Ω) = s ^ n * (n.factorial : ℂ) * B Ω Ω := …
```

**theorem** `TGLExt.OChaoDeHilbert.o_fantasma` (proof elided · prova elidida)

> ★★★ O FANTASMA: com `[a, ad] = −1` e um vácuo, a primeira excitação tem `N = −1` e
>     a forma lhe dá o negativo da norma do vácuo.

```lean
theorem o_fantasma (a ad : M →ₗ[ℂ] M) (h : Comutador a ad (-1))
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) :
    numero a ad (ad Ω) = (-1 : ℂ) • ad Ω ∧ B (ad Ω) (ad Ω) = - B Ω Ω := …
```

**theorem** `TGLExt.OChaoDeHilbert.com_mais_um_a_primeira_excitacao` (proof elided · prova elidida)

> Com `+1` a primeira excitação tem `N = 1` e a mesma norma do vácuo.

```lean
theorem com_mais_um_a_primeira_excitacao (a ad : M →ₗ[ℂ] M) (h : Comutador a ad 1)
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) :
    numero a ad (ad Ω) = ad Ω ∧ B (ad Ω) (ad Ω) = B Ω Ω := …
```

**def** `TGLExt.OChaoDeHilbert.SaoAdjuntos`

> `ad` é o adjunto formal de `a`.

```lean
def SaoAdjuntos (a ad : E →ₗ[ℂ] E) : Prop := ∀ x y, ⟪ad x, y⟫_ℂ = ⟪x, a y⟫_ℂ
```

**def** `TGLExt.OChaoDeHilbert.formaInterna`

> O produto interno como forma linear à direita.

```lean
noncomputable def formaInterna (x : E) : E →ₗ[ℂ] ℂ := innerₛₗ ℂ x
```

**theorem** `TGLExt.OChaoDeHilbert.formaInterna_apply` (proof elided · prova elidida)

```lean
@[simp] theorem formaInterna_apply (x y : E) : formaInterna x y = ⟪x, y⟫_ℂ := …
```

**theorem** `TGLExt.OChaoDeHilbert.o_chao_e_de_hilbert` (proof elided · prova elidida)

> ★★★ O CHÃO É DE HILBERT: `⟪x, N x⟫ = ‖a x‖²`, qualquer que seja o comutador.

```lean
theorem o_chao_e_de_hilbert (a ad : E →ₗ[ℂ] E) (h : SaoAdjuntos a ad) (x : E) :
    ⟪x, numero a ad x⟫_ℂ = ((‖a x‖ ^ 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OChaoDeHilbert.o_chao_e_nao_negativo` (proof elided · prova elidida)

```lean
theorem o_chao_e_nao_negativo (a ad : E →ₗ[ℂ] E) (h : SaoAdjuntos a ad) (x : E) :
    0 ≤ RCLike.re ⟪x, numero a ad x⟫_ℂ := …
```

**theorem** `TGLExt.OChaoDeHilbert.com_mais_um_o_vacuo_gera_os_naturais` (proof elided · prova elidida)

> ★★ Com `+1` o vácuo gera os naturais: `N (adⁿΩ) = n·adⁿΩ` e `‖adⁿΩ‖² = n!·‖Ω‖²`.

```lean
theorem com_mais_um_o_vacuo_gera_os_naturais (a ad : E →ₗ[ℂ] E) (h : Comutador a ad 1)
    (hadj : SaoAdjuntos a ad) (Ω : E) (hΩ : a Ω = 0) (n : ℕ) :
    numero a ad ((⇑ad)^[n] Ω) = (n : ℂ) • (⇑ad)^[n] Ω ∧
      ‖(⇑ad)^[n] Ω‖ ^ 2 = (n.factorial : ℝ) * ‖Ω‖ ^ 2 := …
```

**theorem** `TGLExt.OChaoDeHilbert.em_hilbert_menos_um_nao_tem_vacuo` (proof elided · prova elidida)

> ★★★ Em Hilbert, `−1` não tem vácuo: `‖x‖ ≤ ‖a x‖`, logo `a x = 0` só para `x = 0`, e o
>     chão de `N` fica em `1`.

```lean
theorem em_hilbert_menos_um_nao_tem_vacuo (a ad : E →ₗ[ℂ] E) (h : Comutador a ad (-1))
    (hadj : SaoAdjuntos a ad) (x : E) :
    ‖ad x‖ ^ 2 = ‖a x‖ ^ 2 - ‖x‖ ^ 2 ∧ ‖x‖ ≤ ‖a x‖ ∧ (a x = 0 → x = 0) := …
```

**theorem** `TGLExt.OChaoDeHilbert.os_degraus_sao_naturais` (proof elided · prova elidida)

> ★★★ Os degraus são naturais: com `[a, ad] = 1`, todo autovalor real de `N` (com autovetor
>     não nulo) é um número natural.

```lean
theorem os_degraus_sao_naturais (a ad : E →ₗ[ℂ] E) (h : Comutador a ad 1)
    (hadj : SaoAdjuntos a ad) (x : E) (hx : x ≠ 0) (lam : ℝ)
    (hN : numero a ad x = (lam : ℂ) • x) : ∃ n : ℕ, lam = n := …
```

**theorem** `TGLExt.OChaoDeHilbert.o_chao_do_corte_e_o_mesmo` (proof elided · prova elidida)

> ★★ O CHÃO DO CORTE É O MESMO: o salto do kernel dá `Lᴴ L = betatgl · (1 − reflexo P)`
>     (`= betatgl · K_∂`), e `Lᴴ L` é positivo semidefinido.

```lean
theorem o_chao_do_corte_e_o_mesmo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (saltoDe P 0 (Real.sqrt (2 * betatgl)))ᴴ * saltoDe P 0 (Real.sqrt (2 * betatgl))
        = (betatgl : ℂ) • (1 - reflexo P) ∧
      ((saltoDe P 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe P 0 (Real.sqrt (2 * betatgl))).PosSemidef := …
```

