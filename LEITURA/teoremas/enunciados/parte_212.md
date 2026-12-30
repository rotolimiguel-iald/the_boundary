<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 212 of 224 · parte 212 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_211.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_213.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OFechoDeVonNeumann` · v421 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoDeVonNeumann.lean)

> # O fecho de von Neumann: o bicomutante, o fecho forte e o fecho fraco
>
> A Mathlib define a estrutura `VonNeumannAlgebra H` (uma ⋆-subálgebra de
> `H →L[ℂ] H` igual ao próprio bicomutante) e o comutante de uma álgebra que já é de von Neumann,
> mas não tem o fecho de um conjunto qualquer, nem o teorema do bicomutante de von Neumann
> (“o bicomutante é o fecho forte e o fecho fraco”). Aqui se constroem os dois, em qualquer espaço
> de Hilbert complexo `H`.
>
> ## O que se prova
>
> 1. O COMUTANTE de um conjunto `s` (de `s ∪ s*`) é uma álgebra de von Neumann (`comutante`).
> 2. O FECHO DE VON NEUMANN `fecho s := (s ∪ s*)''` é uma álgebra de von Neumann que contém `s`
>    (`subset_fecho`), é a menor (`fecho_minimo`), fixa as que já são (`fecho_de_von_neumann`), tem
>    comutante `s'` (`comutante_do_fecho`) e não muda ao trocar `s` pela ⋆-álgebra que `s` gera
>    (`fecho_da_algebra_gerada`).
> 3. A PROJEÇÃO sobre um subespaço fechado invariante por `T` e por `T*` comuta com `T`
>    (`comuta_com_a_projecao`).
> 4. UM VETOR: se `x ∈ A''` (com `A` uma ⋆-subálgebra unital), então `x v` está no fecho de `A·v`
>    (`um_vetor`).
> 5. AMPLIFICAÇÃO: `x ↦ x ⊕ ⋯ ⊕ x` em `Hⁿ` leva `A''` em `(A ⊕ ⋯ ⊕ A)''` (`amp_no_bicomutante`);
>    com o passo 4 em `Hⁿ`, todo `x ∈ A''` é aproximado por `A` em qualquer família finita de
>    vetores (`aproxima`).
> 6. ★★★★ O TEOREMA DO BICOMUTANTE (`o_teorema_do_bicomutante`): para `A` ⋆-subálgebra,
>    `x ∈ fecho A ⇔ x é limite forte de A ⇔ x é limite fraco de A`. As vizinhanças são as básicas
>    da topologia forte (`‖(a − x)vᵢ‖ < ε`) e da fraca (`|⟪wᵢ, (a − x)vᵢ⟫| < ε`) de operadores,
>    em famílias finitas.
> 7. ★★★ O FECHO É FECHADO (`o_fecho_e_fechado`): o limite fraco de elementos de `fecho s` está
>    em `fecho s`.
>
> ★★★★ `o_fecho_de_von_neumann` junta tudo.
>
> ## Parede (o que não está aqui)
>
> O fecho ultrafraco (σ-fraco), a normalidade de funcionais e a predual não são tratados. As
> vizinhanças das topologias forte e fraca são escritas por extenso (famílias finitas e `ε`), sem
> passar pelo tipo `E →WOT[ℂ] F` da Mathlib.

**def** `TGLExt.OFechoDeVonNeumann.comutante`

> O comutante de `s ∪ s*`, como álgebra de von Neumann.

```lean
noncomputable def comutante (s : Set (E →L[ℂ] E)) : VonNeumannAlgebra E where
  toStarSubalgebra := StarSubalgebra.centralizer ℂ s
  centralizer_centralizer' := by
    show Set.centralizer (Set.centralizer (StarSubalgebra.centralizer ℂ s : Set (E →L[ℂ] E))) =
      (StarSubalgebra.centralizer ℂ s : Set (E →L[ℂ] E))
    rw [StarSubalgebra.coe_centralizer, Set.centralizer_centralizer_centralizer]
```

**theorem** `TGLExt.OFechoDeVonNeumann.coe_comutante` (proof elided · prova elidida)

```lean
theorem coe_comutante (s : Set (E →L[ℂ] E)) :
    (comutante s : Set (E →L[ℂ] E)) = Set.centralizer (s ∪ star s) := …
```

**def** `TGLExt.OFechoDeVonNeumann.fecho`

> ★ O FECHO DE VON NEUMANN de `s`: o bicomutante `(s ∪ s*)''`.

```lean
noncomputable def fecho (s : Set (E →L[ℂ] E)) : VonNeumannAlgebra E :=
  comutante (comutante s : Set (E →L[ℂ] E))
```

**theorem** `TGLExt.OFechoDeVonNeumann.coe_fecho` (proof elided · prova elidida)

```lean
theorem coe_fecho (s : Set (E →L[ℂ] E)) :
    (fecho s : Set (E →L[ℂ] E)) = Set.centralizer (Set.centralizer (s ∪ star s)) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.subset_fecho` (proof elided · prova elidida)

```lean
theorem subset_fecho (s : Set (E →L[ℂ] E)) : s ⊆ fecho s := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.fecho_minimo` (proof elided · prova elidida)

> O fecho é a menor álgebra de von Neumann que contém `s`.

```lean
theorem fecho_minimo (s : Set (E →L[ℂ] E)) (M : VonNeumannAlgebra E)
    (h : s ⊆ (M : Set (E →L[ℂ] E))) : fecho s ≤ M := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.fecho_de_von_neumann` (proof elided · prova elidida)

```lean
theorem fecho_de_von_neumann (M : VonNeumannAlgebra E) : fecho (M : Set (E →L[ℂ] E)) = M := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.comutante_do_fecho` (proof elided · prova elidida)

```lean
theorem comutante_do_fecho (s : Set (E →L[ℂ] E)) :
    (comutante (fecho s : Set (E →L[ℂ] E)) : Set (E →L[ℂ] E)) = comutante s := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.fecho_da_algebra_gerada` (proof elided · prova elidida)

> Trocar `s` pela ⋆-álgebra que `s` gera não muda o fecho.

```lean
theorem fecho_da_algebra_gerada (s : Set (E →L[ℂ] E)) :
    fecho (StarAlgebra.adjoin ℂ s : Set (E →L[ℂ] E)) = fecho s := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.mem_fecho_iff` (proof elided · prova elidida)

```lean
theorem mem_fecho_iff (A : StarSubalgebra ℂ (E →L[ℂ] E)) (x : E →L[ℂ] E) :
    x ∈ fecho (A : Set (E →L[ℂ] E)) ↔
      x ∈ Set.centralizer (Set.centralizer (A : Set (E →L[ℂ] E))) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.comuta_com_a_projecao` (proof elided · prova elidida)

> Se o subespaço fechado `K` é invariante por `T` e por `T*`, a projeção sobre `K` comuta
>     com `T`.

```lean
theorem comuta_com_a_projecao (K : Submodule ℂ E) [K.HasOrthogonalProjection]
    (T : E →L[ℂ] E) (h1 : ∀ u ∈ K, T u ∈ K)
    (h2 : ∀ u ∈ K, ContinuousLinearMap.adjoint T u ∈ K) :
    T * K.starProjection = K.starProjection * T := …
```

**def** `TGLExt.OFechoDeVonNeumann.orbita`

> A órbita `A·v`.

```lean
def orbita (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) : Submodule ℂ E where
  carrier := {w | ∃ a ∈ A, a v = w}
  add_mem' := by
    rintro _ _ ⟨a, ha, rfl⟩ ⟨b, hb, rfl⟩
    exact ⟨a + b, add_mem ha hb, by simp⟩
  zero_mem' := ⟨0, zero_mem A, by simp⟩
  smul_mem' := by
    rintro c _ ⟨a, ha, rfl⟩
    exact ⟨c • a, SMulMemClass.smul_mem c ha, by simp⟩
```

**abbrev** `TGLExt.OFechoDeVonNeumann.fechoOrbita`

> O fecho da órbita.

```lean
abbrev fechoOrbita (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) : Submodule ℂ E :=
  (orbita A v).topologicalClosure
```

**theorem** `TGLExt.OFechoDeVonNeumann.orbita_invariante` (proof elided · prova elidida)

```lean
theorem orbita_invariante (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) {a : E →L[ℂ] E}
    (ha : a ∈ A) : ∀ u ∈ fechoOrbita A v, a u ∈ fechoOrbita A v := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.um_vetor` (proof elided · prova elidida)

> ★★★ UM VETOR: `x ∈ A''` leva `v` ao fecho de `A·v`.

```lean
theorem um_vetor (A : StarSubalgebra ℂ (E →L[ℂ] E)) {x : E →L[ℂ] E}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (E →L[ℂ] E)))) (v : E) :
    x v ∈ fechoOrbita A v := …
```

**abbrev** `TGLExt.OFechoDeVonNeumann.Amp`

> `Hⁿ` com a norma de Hilbert.

```lean
abbrev Amp (H : Type*) (n : ℕ) : Type _ := PiLp 2 (fun _ : Fin n => H)
```

**def** `TGLExt.OFechoDeVonNeumann.eqv`

> A identificação de `Hⁿ` com as funções `Fin n → H`.

```lean
noncomputable def eqv (n : ℕ) : Amp H n ≃L[ℂ] (Fin n → H) :=
  PiLp.continuousLinearEquiv 2 ℂ (fun _ : Fin n => H)
```

**def** `TGLExt.OFechoDeVonNeumann.amp`

> `x ⊕ ⋯ ⊕ x`.

```lean
noncomputable def amp (n : ℕ) (a : H →L[ℂ] H) : Amp H n →L[ℂ] Amp H n :=
  (eqv n).symm.toContinuousLinearMap ∘L
    ((ContinuousLinearMap.pi fun i => a ∘L ContinuousLinearMap.proj i) ∘L
      (eqv n).toContinuousLinearMap)
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_apply` (proof elided · prova elidida)

```lean
@[simp] theorem amp_apply (n : ℕ) (a : H →L[ℂ] H) (X : Amp H n) (i : Fin n) :
    amp n a X i = a (X i) := …
```

**def** `TGLExt.OFechoDeVonNeumann.inj`

> A inclusão na coordenada `j`.

```lean
noncomputable def inj (n : ℕ) (j : Fin n) : H →L[ℂ] Amp H n :=
  (eqv n).symm.toContinuousLinearMap ∘L
    ContinuousLinearMap.pi (fun k => if k = j then ContinuousLinearMap.id ℂ H else 0)
```

**theorem** `TGLExt.OFechoDeVonNeumann.inj_apply` (proof elided · prova elidida)

```lean
theorem inj_apply (n : ℕ) (j k : Fin n) (h : H) : inj n j h k = if k = j then h else 0 := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.decomp` (proof elided · prova elidida)

```lean
theorem decomp (n : ℕ) (X : Amp H n) : X = ∑ j, inj n j (X j) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.entradas` (proof elided · prova elidida)

```lean
theorem entradas (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (X : Amp H n) (i : Fin n) :
    T X i = ∑ j, (T (inj n j (X j))) i := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.inj_amp` (proof elided · prova elidida)

```lean
theorem inj_amp (n : ℕ) (a : H →L[ℂ] H) (j : Fin n) (h : H) :
    inj n j (a h) = amp n a (inj n j h) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_one` (proof elided · prova elidida)

```lean
theorem amp_one (n : ℕ) : amp n (1 : H →L[ℂ] H) = 1 := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_zero` (proof elided · prova elidida)

```lean
theorem amp_zero (n : ℕ) : amp n (0 : H →L[ℂ] H) = 0 := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_mul` (proof elided · prova elidida)

```lean
theorem amp_mul (n : ℕ) (a b : H →L[ℂ] H) : amp n (a * b) = amp n a * amp n b := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_add` (proof elided · prova elidida)

```lean
theorem amp_add (n : ℕ) (a b : H →L[ℂ] H) : amp n (a + b) = amp n a + amp n b := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_smul` (proof elided · prova elidida)

```lean
theorem amp_smul (n : ℕ) (c : ℂ) (a : H →L[ℂ] H) : amp n (c • a) = c • amp n a := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_star` (proof elided · prova elidida)

```lean
theorem amp_star (n : ℕ) (a : H →L[ℂ] H) : amp n (star a) = star (amp n a) := …
```

**def** `TGLExt.OFechoDeVonNeumann.ampAlg`

> `A ⊕ ⋯ ⊕ A` em `Hⁿ`.

```lean
noncomputable def ampAlg (n : ℕ) (A : StarSubalgebra ℂ (H →L[ℂ] H)) :
    StarSubalgebra ℂ (Amp H n →L[ℂ] Amp H n) where
  carrier := {T | ∃ a ∈ A, amp n a = T}
  mul_mem' := by
    rintro _ _ ⟨a, ha, rfl⟩ ⟨b, hb, rfl⟩
    exact ⟨a * b, mul_mem ha hb, amp_mul n a b⟩
  one_mem' := ⟨1, one_mem A, amp_one n⟩
  add_mem' := by
    rintro _ _ ⟨a, ha, rfl⟩ ⟨b, hb, rfl⟩
    exact ⟨a + b, add_mem ha hb, amp_add n a b⟩
  zero_mem' := ⟨0, zero_mem A, amp_zero n⟩
  algebraMap_mem' r := ⟨algebraMap ℂ (H →L[ℂ] H) r, StarSubalgebra.algebraMap_mem A r, by
    rw [Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one, amp_smul, amp_one]⟩
  star_mem' := by
    rintro _ ⟨a, ha, rfl⟩
    exact ⟨star a, star_mem ha, amp_star n a⟩
```

**def** `TGLExt.OFechoDeVonNeumann.ent`

> A entrada `(i, j)` de um operador em `Hⁿ`.

```lean
noncomputable def ent (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (i j : Fin n) : H →L[ℂ] H :=
  ContinuousLinearMap.proj i ∘L ((eqv n).toContinuousLinearMap ∘L (T ∘L inj n j))
```

**theorem** `TGLExt.OFechoDeVonNeumann.ent_apply` (proof elided · prova elidida)

```lean
theorem ent_apply (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (i j : Fin n) (h : H) :
    ent n T i j h = T (inj n j h) i := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.amp_no_bicomutante` (proof elided · prova elidida)

> ★★★ AMPLIFICAÇÃO: `x ∈ A''` dá `x ⊕ ⋯ ⊕ x ∈ (A ⊕ ⋯ ⊕ A)''`.

```lean
theorem amp_no_bicomutante (n : ℕ) (A : StarSubalgebra ℂ (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (H →L[ℂ] H)))) :
    amp n x ∈ Set.centralizer
      (Set.centralizer (ampAlg n A : Set (Amp H n →L[ℂ] Amp H n))) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.aproxima` (proof elided · prova elidida)

> ★★★ APROXIMAÇÃO EM FAMÍLIAS FINITAS: todo `x ∈ A''` é aproximado por `A` em `n` vetores.

```lean
theorem aproxima (A : StarSubalgebra ℂ (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (H →L[ℂ] H))))
    (n : ℕ) (v : Fin n → H) (ε : ℝ) (hε : 0 < ε) :
    ∃ a ∈ A, ∀ i, ‖a (v i) - x (v i)‖ < ε := …
```

**def** `TGLExt.OFechoDeVonNeumann.AproxForte`

> `x` é limite FORTE de `A`: aproximado em toda família finita de vetores.

```lean
def AproxForte (A : Set (H →L[ℂ] H)) (x : H →L[ℂ] H) : Prop :=
  ∀ (n : ℕ) (v : Fin n → H) (ε : ℝ), 0 < ε → ∃ a ∈ A, ∀ i, ‖a (v i) - x (v i)‖ < ε
```

**def** `TGLExt.OFechoDeVonNeumann.AproxFraca`

> `x` é limite FRACO de `A`: aproximado em toda família finita de pares `(vᵢ, wᵢ)`.

```lean
def AproxFraca (A : Set (H →L[ℂ] H)) (x : H →L[ℂ] H) : Prop :=
  ∀ (n : ℕ) (v w : Fin n → H) (ε : ℝ), 0 < ε →
    ∃ a ∈ A, ∀ i, ‖⟪w i, a (v i) - x (v i)⟫_ℂ‖ < ε
```

**theorem** `TGLExt.OFechoDeVonNeumann.forte_da_fraca` (proof elided · prova elidida)

```lean
theorem forte_da_fraca {A : Set (H →L[ℂ] H)} {x : H →L[ℂ] H} (h : AproxForte A x) :
    AproxFraca A x := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.bicomutante_da_fraca` (proof elided · prova elidida)

> O limite fraco de `A` comuta com o comutante de `A`.

```lean
theorem bicomutante_da_fraca {A : Set (H →L[ℂ] H)} {x : H →L[ℂ] H} (h : AproxFraca A x) :
    x ∈ Set.centralizer (Set.centralizer A) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.o_teorema_do_bicomutante` (proof elided · prova elidida)

> ★★★★ O TEOREMA DO BICOMUTANTE DE VON NEUMANN: para `A` ⋆-subálgebra,
>     `fecho A` = fecho forte de `A` = fecho fraco de `A`.

```lean
theorem o_teorema_do_bicomutante (A : StarSubalgebra ℂ (H →L[ℂ] H)) (x : H →L[ℂ] H) :
    (x ∈ fecho (A : Set (H →L[ℂ] H)) ↔ AproxForte (A : Set (H →L[ℂ] H)) x) ∧
      (x ∈ fecho (A : Set (H →L[ℂ] H)) ↔ AproxFraca (A : Set (H →L[ℂ] H)) x) := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.o_fecho_e_fechado` (proof elided · prova elidida)

> ★★★ O FECHO É FECHADO: limite fraco de elementos de `fecho s` está em `fecho s`.

```lean
theorem o_fecho_e_fechado (s : Set (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (h : AproxFraca (fecho s : Set (H →L[ℂ] H)) x) : x ∈ fecho s := …
```

**theorem** `TGLExt.OFechoDeVonNeumann.o_fecho_de_von_neumann` (proof elided · prova elidida)

> ★★★★ O FECHO DE VON NEUMANN: `fecho s` é álgebra de von Neumann, contém `s`, é a menor,
>     é o fecho forte e o fecho fraco da ⋆-álgebra gerada por `s`, e é fechado.

```lean
theorem o_fecho_de_von_neumann (s : Set (H →L[ℂ] H)) :
    s ⊆ fecho s ∧
    (∀ M : VonNeumannAlgebra H, s ⊆ (M : Set (H →L[ℂ] H)) → fecho s ≤ M) ∧
    (comutante (fecho s : Set (H →L[ℂ] H)) : Set (H →L[ℂ] H)) = comutante s ∧
    (∀ x, (x ∈ fecho s ↔ AproxForte (StarAlgebra.adjoin ℂ s : Set (H →L[ℂ] H)) x) ∧
      (x ∈ fecho s ↔ AproxFraca (StarAlgebra.adjoin ℂ s : Set (H →L[ℂ] H)) x)) ∧
    (∀ x, AproxFraca (fecho s : Set (H →L[ℂ] H)) x → x ∈ fecho s) := …
```

### `TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico` · v421 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFluxoDaCunhaDaLuzNaoEPeriodico.lean)

> # O fluxo da cunha da luz não é periódico
>
> `TGLExt.ACunhaErgodicaDaLuz.aCunhaDaLuz` é a cunha ergódica da luz física
> (`aCunhaDoFock physicalFockCertificate`), e `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico` prova que
> nenhuma `CunhaErgodica` tem fluxo periódico. Juntos, sem hipótese:
>
> * `o_fluxo_da_cunha_da_luz_nao_e_periodico`: `V(T) ≠ 1` para todo `T ≠ 0`.
> * `o_grupo_modular_da_cunha_da_luz_nao_e_periodico`: `Δ(t) ≠ 1` para todo `t ≠ 0`.
> * `a_cunha_da_luz_nao_cabe_no_calibre_de_cuntz`: nenhuma injeção linear do espaço da cunha da luz
>   no GNS de Cuntz entrelaça o fluxo com o calibre `U(κs)`, para nenhum `κ`.
> * `ha_cunha_ergodica_de_fluxo_aperiodico`: existe `CunhaErgodica` com
>   `FluxoAperiodicoForaDeCuntz`.
>
> A álgebra desta cunha cumpre o critério do núcleo contínuo
> (`Vinculo.Controles.a_luz_na_cunha_cumpre_o_criterio_do_nucleo`); que o critério dê o tipo III₁ de
> Connes é [KNOWN: Connes e Takesaki, 1977], citado e não formalizado. `AFronteira` não é tocada:
> [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico.o_fluxo_da_cunha_da_luz_nao_e_periodico` (proof elided · prova elidida)

> O fluxo da cunha da luz não tem período: `V(T) ≠ 1` para todo `T ≠ 0`.

```lean
theorem o_fluxo_da_cunha_da_luz_nao_e_periodico :
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : aCunhaDaLuz.H, aCunhaDaLuz.V T ψ = ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico.o_grupo_modular_da_cunha_da_luz_nao_e_periodico` (proof elided · prova elidida)

> O grupo modular da cunha da luz não tem período: `Δ(t) ≠ 1` para todo `t ≠ 0`.

```lean
theorem o_grupo_modular_da_cunha_da_luz_nao_e_periodico :
    ¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : aCunhaDaLuz.H, aCunhaDaLuz.Δ t ψ = ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico.a_cunha_da_luz_nao_cabe_no_calibre_de_cuntz` (proof elided · prova elidida)

> Nenhuma injeção linear do espaço da cunha da luz no GNS de Cuntz entrelaça o fluxo com o
>     calibre `U(κs)`.

```lean
theorem a_cunha_da_luz_nao_cabe_no_calibre_de_cuntz
    (W : aCunhaDaLuz.H →ₗ[ℂ] TGLExt.OGNSDeCuntz.HGNS) (hW : Function.Injective W) (κ : ℝ) :
    ¬ ∀ (s : ℝ) (ψ : aCunhaDaLuz.H),
      W (aCunhaDaLuz.V s ψ) = TGLExt.OFatorDeCuntz.U (κ * s) (W ψ) := …
```

**theorem** `TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico.ha_cunha_ergodica_de_fluxo_aperiodico` (proof elided · prova elidida)

> Existe cunha ergódica com `FluxoAperiodicoForaDeCuntz`: a da luz.

```lean
theorem ha_cunha_ergodica_de_fluxo_aperiodico :
    ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C := …
```

### `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico` · v421 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFluxoDaCunhaErgodicaNaoEPeriodico.lean)

> # A cunha ergódica não tem fluxo periódico
>
> Sobre `OPrecoPorTermoDaLuz`: todo habitante de `ContratoH2`, de `ContratoH3`, de
> `ContratoImportH3` ou do certificado de Fock dá uma `CunhaErgodica` (álgebra de von Neumann não
> abeliana com vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do vácuo e sem
> operador próprio não escalar). `CunhaErgodica` tem habitante, a cunha da luz física
> (`TGLExt.ACunhaErgodicaDaLuz.a_cunha_ergodica_tem_habitante`).
>
> ## O que se prova (sem hipótese)
>
> 1. ★★★ `todo_vetor_no_vacuo` (teorema geral, só Hilbert e Fourier no círculo): um grupo unitário
>    contínuo e PERIÓDICO que fixa `Ω` e não tem autovetor fora de `ℂΩ` vive em `ℂΩ`: os coeficientes de
>    Fourier vetoriais `ψ_n = ∫₀ᵀ e_{−n}(s) V(s)ψ` são autovetores (`coef_autovetor`), logo nulos para
>    `n ≠ 0`; a série de Fourier de `s ↦ ⟪φ, V(s)ψ⟫` tem um só termo, logo `V(s)ψ = ψ`.
> 2. ★★★★ `o_fluxo_da_cunha_ergodica_nao_e_periodico`: em toda `CunhaErgodica`, `V(T) ≠ 1` para todo
>    `T ≠ 0`; `o_grupo_modular_da_cunha_ergodica_nao_e_periodico`: o mesmo para `Δ^{it}`.
> 3. ★★★★ `o_calibre_de_cuntz_e_periodico`: `U(2π/ln 2) = 1` (o grupo modular do vácuo de Cuntz,
>    `Δ^{it} = U(−t)`, é periódico), e `nenhuma_cunha_ergodica_no_calibre_de_cuntz`: nenhuma cunha
>    ergódica se mergulha (injeção linear que entrelaça o fluxo com `U(κs)`, qualquer `κ`) no GNS de
>    Cuntz.
> 4. ★★★★ `a_parede_de_mautner_em_sintese`: todo habitante de `ContratoH2`, de `ContratoH3`, de
>    `ContratoImportH3` e todo certificado de Fock dá uma cunha ergódica com
>    `FluxoAperiodicoForaDeCuntz`: fluxo e grupo modular sem período, e nenhuma injeção linear que
>    entrelace o fluxo com o calibre de Cuntz.
>
> ## Parede
>
> Uma álgebra não abeliana com estado fiel de centralizador trivial é fator de tipo III₁ [KNOWN:
> Connes, 1973]; o tipo não é tipado [OPEN]. Um modelo de fluxo periódico, como o calibre de Cuntz
> (`S(M) = {0} ∪ {2ᵏ}` dada a hipótese do cociclo, `OInvarianteDeConnesDeCuntz`), não realiza uma
> cunha ergódica (item 3). `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car`

> o caráter `e_n(s) = exp(2πi n s / T)`.

```lean
noncomputable def car (T : ℝ) (n : ℤ) (s : ℝ) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * n * s / T)
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car_add` (proof elided · prova elidida)

```lean
theorem car_add (T : ℝ) (n : ℤ) (r s : ℝ) : car T n (r + s) = car T n r * car T n s := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.norm_car` (proof elided · prova elidida)

```lean
theorem norm_car (T : ℝ) (n : ℤ) (s : ℝ) : ‖car T n s‖ = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car_periodo` (proof elided · prova elidida)

```lean
theorem car_periodo {T : ℝ} (hT : T ≠ 0) (n : ℤ) : car T n T = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car_neg_mul` (proof elided · prova elidida)

```lean
theorem car_neg_mul (T : ℝ) (n : ℤ) (r : ℝ) : car T n r * car T (-n) r = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car_meio` (proof elided · prova elidida)

```lean
theorem car_meio {T : ℝ} (hT : T ≠ 0) {n : ℤ} (hn : n ≠ 0) : car T n (T / (2 * n)) = -1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.car_continuo` (proof elided · prova elidida)

```lean
theorem car_continuo (T : ℝ) (n : ℤ) : Continuous (car T n) := …
```

**def** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.coef`

> o coeficiente de Fourier vetorial `ψ_n = ∫₀ᵀ e_{−n}(s) V(s)ψ ds`.

```lean
noncomputable def coef (T : ℝ) (n : ℤ) (ψ : H) : H :=
  ∫ s in (0 : ℝ)..T, car T (-n) s • V s ψ
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.coef_autovetor` (proof elided · prova elidida)

> ★ num grupo periódico, `ψ_n` é autovetor: `V(r) ψ_n = e_n(r) ψ_n`.

```lean
theorem coef_autovetor {T : ℝ} (hT : T ≠ 0) (hper : ∀ ψ, V T ψ = ψ) (n : ℤ) (ψ : H) (r : ℝ) :
    V r (coef V T n ψ) = car T n r • coef V T n ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.todo_vetor_no_vacuo` (proof elided · prova elidida)

> ★★ GRUPO PERIÓDICO SEM AUTOVETOR FORA DE Ω: se `V` tem período `T > 0`, fixa `Ω`, e todo autovetor
>     (com caráter unimodular) é múltiplo de `Ω`, então TODO vetor é múltiplo de `Ω` (Fourier no círculo).

```lean
theorem todo_vetor_no_vacuo {T : ℝ} (hT : 0 < T) (hper : ∀ ψ, V T ψ = ψ) (V0 : ∀ ψ, V 0 ψ = ψ)
    (Ω : H) (hΩ : ∀ s, V s Ω = Ω)
    (heig : ∀ (ψ : H) (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) → (∀ s, V s ψ = χ s • ψ) → ψ ∈ (ℂ ∙ Ω))
    (ψ : H) : ψ ∈ (ℂ ∙ Ω) := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.V_menos` (proof elided · prova elidida)

```lean
theorem V_menos (C : CunhaErgodica) (T : ℝ) (h : ∀ φ : C.H, C.V T φ = φ) (ψ : C.H) :
    C.V (-T) ψ = ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.o_fluxo_da_cunha_ergodica_nao_e_periodico` (proof elided · prova elidida)

> ★★★★ O FLUXO DA CUNHA ERGÓDICA NÃO É PERIÓDICO: `V(T) ≠ 1` para todo `T ≠ 0`.

```lean
theorem o_fluxo_da_cunha_ergodica_nao_e_periodico (C : CunhaErgodica) :
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : C.H, C.V T ψ = ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.o_grupo_modular_da_cunha_ergodica_nao_e_periodico` (proof elided · prova elidida)

> ★★★★ O GRUPO MODULAR DA CUNHA ERGÓDICA NÃO É PERIÓDICO: `Δ^{it} ≠ 1` para todo `t ≠ 0`.

```lean
theorem o_grupo_modular_da_cunha_ergodica_nao_e_periodico (C : CunhaErgodica) :
    ¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : C.H, C.Δ t ψ = ψ := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.calF_periodo` (proof elided · prova elidida)

```lean
theorem calF_periodo (k : ℤ) : calF (2 * Real.pi / Real.log 2) k = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.o_calibre_de_cuntz_e_periodico` (proof elided · prova elidida)

> ★★★ O CALIBRE DE CUNTZ É PERIÓDICO: `U(2π/ln 2) = 1` (em `OTomitaDeCuntz` lê-se
>     `Δ^{it} = U_{−t}` para o vácuo; `Δ^{it}` não é definido à parte).

```lean
theorem o_calibre_de_cuntz_e_periodico : U (2 * Real.pi / Real.log 2) = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.o_calibre_no_zero` (proof elided · prova elidida)

```lean
theorem o_calibre_no_zero : U 0 = 1 := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.nenhuma_cunha_ergodica_no_calibre_de_cuntz` (proof elided · prova elidida)

> ★★★★ NENHUMA CUNHA ERGÓDICA CABE NO CALIBRE DE CUNTZ: não há injeção linear `W` do espaço da
>     cunha no GNS de Cuntz que entrelace o fluxo com `U(κs)`, para nenhum `κ`.

```lean
theorem nenhuma_cunha_ergodica_no_calibre_de_cuntz (C : CunhaErgodica) (W : C.H →ₗ[ℂ] HGNS)
    (hW : Function.Injective W) (κ : ℝ) (hint : ∀ (s : ℝ) (ψ : C.H), W (C.V s ψ) = U (κ * s) (W ψ)) :
    False := …
```

**def** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.FluxoAperiodicoForaDeCuntz`

> [DEF] O fluxo `V` e o grupo modular `Δ` da cunha não têm período, e nenhuma injeção linear do
>     espaço da cunha no GNS de Cuntz entrelaça o fluxo com o calibre `U(κs)`.

```lean
def FluxoAperiodicoForaDeCuntz (C : CunhaErgodica) : Prop :=
  (¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : C.H, C.V T ψ = ψ) ∧
  (¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : C.H, C.Δ t ψ = ψ) ∧
  ∀ (W : C.H →ₗ[ℂ] TGLExt.OGNSDeCuntz.HGNS), Function.Injective W → ∀ κ : ℝ,
    ¬ ∀ (s : ℝ) (ψ : C.H), W (C.V s ψ) = TGLExt.OFatorDeCuntz.U (κ * s) (W ψ)
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.toda_cunha_ergodica_e_aperiodica` (proof elided · prova elidida)

```lean
theorem toda_cunha_ergodica_e_aperiodica (C : CunhaErgodica) : FluxoAperiodicoForaDeCuntz C := …
```

**theorem** `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico.a_parede_de_mautner_em_sintese` (proof elided · prova elidida)

> ★★★★ A PAREDE DE MAUTNER EM SÍNTESE: todo habitante de `ContratoH2`, de `ContratoH3`, de
>     `ContratoImportH3` e todo certificado de Fock dá uma cunha ergódica com
>     `FluxoAperiodicoForaDeCuntz`.

```lean
theorem a_parede_de_mautner_em_sintese :
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization),
      ContratoH2 W R N → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W), ContratoH3 W R N T → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W) (h2 : ContratoH2 W R N), ContratoImportH3 W R N T h2 →
        ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ L : LightOneParticle, FockCertificate L → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) := …
```

### `TGLExt.OGNSDeCuntz` · v421 · 87 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGNSDeCuntz.lean)

> # A representação GNS do estado KMS de Cuntz e o seu fecho de von Neumann
>
> Aqui se constrói, sem axioma novo, o espaço de Hilbert da representação GNS do
> estado KMS `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` (`OTipoIIIDeCuntz`, `OEstadoKMSDeCuntz`), as
> isometrias de Cuntz nele, o vetor cíclico, e a álgebra de von Neumann que elas geram
> (`OFechoDeVonNeumann`).
>
> ## O que se prova
>
> 1. O PRÉ-GNS: combinações finitas de monômios com `⟨x, y⟩ = ω(x* y)` (`gram`), forma hermitiana
>    (`gram_simetrico`, pelo núcleo do `OEstadoKMSDeCuntz`) e positiva (`ipF_nonneg`, pela
>    positividade `o_estado_kms_e_positivo`).
> 2. O ESPAÇO DE HILBERT `HGNS`: o completamento (Hilbert, completo) do pré-GNS.
> 3. AS ISOMETRIAS DE CUNTZ `S_b`: `S_b (μ, ν) = (bμ, ν)`, estendidas ao completamento;
>    `S_b* S_c = [b = c]` (`cuntz_iso`) e `S₀S₀* + S₁S₁* = 1` (`cuntz_soma`): a representação é da
>    álgebra de Cuntz `O₂`, não da de Toeplitz. O passo que fecha a soma é o vetor nulo
>    `(∅, β) − (0, β0) − (1, β1)` (`vec_nulo`).
> 4. OS MONÔMIOS `S_μ S_ν*` agem como o produto do `OTipoIIIDeCuntz` (`opM_mul`), com adjunto
>    `(S_μ S_ν*)* = S_ν S_μ*` (`star_opM`).
> 5. O ESTADO É VETORIAL E O VÁCUO É CÍCLICO: `⟨Ω, S_μ S_ν* Ω⟩ = ω(S_μ S_ν*)`
>    (`o_estado_e_vetorial`) e o subespaço gerado por `S_μ S_ν* Ω` é denso (`o_vacuo_e_ciclico`).
> 6. A ⋆-ÁLGEBRA DE CUNTZ `algCuntz` (o gerado linear dos monômios) e o FECHO `M`, a álgebra de
>    von Neumann gerada por `S₀, S₁`: `fecho algCuntz = M` (`o_fecho_da_algebra_de_cuntz`).
>
> ★★★★ `a_representacao_gns_de_cuntz` junta tudo.
>
> ## Parede
>
> O fato de `M` ser fator e o grupo de calibre, com espectro pontual `{2ᵏ}`, estão em `OFatorDeCuntz`;
> a ação do calibre nos autoespaços do operador modular está em `OTomitaDeCuntz`, e o invariante
> `S(M)` de Connes segue [OPEN] (parede de `OTomitaDeCuntz`).

**def** `TGLExt.OGNSDeCuntz.gram`

> `gram x y = ω(x* y)`, com `x = S_μ S_ν*` e `x* = S_ν S_μ*`.

```lean
noncomputable def gram (x y : Mono) : ℂ := ((estadoKMS (produto (x.2, x.1) y) : ℝ) : ℂ)
```

**theorem** `TGLExt.OGNSDeCuntz.nucleo_simetrico` (proof elided · prova elidida)

```lean
theorem nucleo_simetrico (x y : Mono) : nucleo x y = nucleo y x := …
```

**theorem** `TGLExt.OGNSDeCuntz.gram_simetrico` (proof elided · prova elidida)

```lean
theorem gram_simetrico (x y : Mono) : gram x y = gram y x := …
```

**theorem** `TGLExt.OGNSDeCuntz.gram_conj` (proof elided · prova elidida)

```lean
theorem gram_conj (x y : Mono) : starRingEnd ℂ (gram x y) = gram x y := …
```

**def** `TGLExt.OGNSDeCuntz.ipF`

> A forma `⟨c, d⟩ = Σ c̄ₓ d_y ω(x* y)`.

```lean
noncomputable def ipF (c d : Mono →₀ ℂ) : ℂ :=
  c.sum fun x a => d.sum fun y b => star a * b * gram x y
```

**theorem** `TGLExt.OGNSDeCuntz.soma_fin` (proof elided · prova elidida)

```lean
theorem soma_fin (s : Finset Mono) (G : Mono → ℂ) :
    ∑ x ∈ s, G x = ∑ i : Fin s.card, G (s.equivFin.symm i) := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_nonneg` (proof elided · prova elidida)

> A forma é positiva: é a positividade do estado KMS.

```lean
theorem ipF_nonneg (c : Mono →₀ ℂ) : 0 ≤ ipF c c := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_add_left` (proof elided · prova elidida)

```lean
theorem ipF_add_left (c c' d : Mono →₀ ℂ) : ipF (c + c') d = ipF c d + ipF c' d := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_smul_left` (proof elided · prova elidida)

```lean
theorem ipF_smul_left (r : ℂ) (c d : Mono →₀ ℂ) : ipF (r • c) d = star r * ipF c d := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_conj` (proof elided · prova elidida)

```lean
theorem ipF_conj (c d : Mono →₀ ℂ) : starRingEnd ℂ (ipF d c) = ipF c d := …
```

**def** `TGLExt.OGNSDeCuntz.PreGNS`

> O pré-GNS: combinações finitas de monômios `S_μ S_ν*`.

```lean
def PreGNS : Type := Mono →₀ ℂ
```

**instance** `(instance)`

```lean
noncomputable instance : AddCommGroup PreGNS := inferInstanceAs (AddCommGroup (Mono →₀ ℂ))
```

**instance** `(instance)`

```lean
noncomputable instance : Module ℂ PreGNS := inferInstanceAs (Module ℂ (Mono →₀ ℂ))
```

**abbrev** `TGLExt.OGNSDeCuntz.nucleoGNS`

> O produto interno semidefinido do pré-GNS.

```lean
noncomputable abbrev nucleoGNS : PreInnerProductSpace.Core ℂ PreGNS where
  inner c d := ipF c d
  conj_inner_symm c d := ipF_conj c d
  re_inner_nonneg c := (RCLike.nonneg_iff.mp (ipF_nonneg c)).1
  add_left c c' d := ipF_add_left c c' d
  smul_left c d r := by
    show ipF (r • c) d = starRingEnd ℂ r * ipF c d
    rw [starRingEnd_apply]
    exact ipF_smul_left r c d
```

**instance** `(instance)`

```lean
noncomputable instance : SeminormedAddCommGroup PreGNS :=
  InnerProductSpace.Core.toSeminormedAddCommGroup (c := nucleoGNS)
```

**instance** `(instance)`

```lean
noncomputable instance : InnerProductSpace ℂ PreGNS := InnerProductSpace.ofCore nucleoGNS
```

**abbrev** `TGLExt.OGNSDeCuntz.HGNS`

> ★ O ESPAÇO DE HILBERT DA REPRESENTAÇÃO GNS do estado KMS.

```lean
abbrev HGNS : Type := Completion PreGNS
```

**def** `TGLExt.OGNSDeCuntz.pre`

> Vista de uma combinação finita no pré-GNS.

```lean
def pre (p : Mono →₀ ℂ) : PreGNS := p
```

**def** `TGLExt.OGNSDeCuntz.emb`

> A imagem de uma combinação finita no espaço de Hilbert.

```lean
noncomputable def emb (p : Mono →₀ ℂ) : HGNS := ((pre p : PreGNS) : HGNS)
```

**def** `TGLExt.OGNSDeCuntz.vec`

> O vetor do monômio `x`.

```lean
noncomputable def vec (x : Mono) : HGNS := emb (Finsupp.single x 1)
```

**theorem** `TGLExt.OGNSDeCuntz.inner_emb` (proof elided · prova elidida)

```lean
theorem inner_emb (p q : Mono →₀ ℂ) : ⟪emb p, emb q⟫_ℂ = ipF p q := …
```

**theorem** `TGLExt.OGNSDeCuntz.emb_add` (proof elided · prova elidida)

```lean
theorem emb_add (p q : Mono →₀ ℂ) : emb (p + q) = emb p + emb q := …
```

**theorem** `TGLExt.OGNSDeCuntz.emb_smul` (proof elided · prova elidida)

```lean
theorem emb_smul (a : ℂ) (p : Mono →₀ ℂ) : emb (a • p) = a • emb p := …
```

**theorem** `TGLExt.OGNSDeCuntz.emb_zero` (proof elided · prova elidida)

```lean
theorem emb_zero : emb 0 = 0 := …
```

**theorem** `TGLExt.OGNSDeCuntz.emb_eq_soma` (proof elided · prova elidida)

```lean
theorem emb_eq_soma (p : Mono →₀ ℂ) : emb p = p.sum fun x a => a • vec x := …
```

**theorem** `TGLExt.OGNSDeCuntz.denso` (proof elided · prova elidida)

> Densidade: uma propriedade fechada que vale nas combinações finitas vale em tudo.

```lean
theorem denso (P : HGNS → Prop) (hP : IsClosed {u | P u}) (h : ∀ p, P (emb p)) (u : HGNS) :
    P u := …
```

**theorem** `TGLExt.OGNSDeCuntz.ext_vec` (proof elided · prova elidida)

> Dois operadores iguais nos monômios são iguais.

```lean
theorem ext_vec {T U : HGNS →L[ℂ] HGNS} (h : ∀ x, T (vec x) = U (vec x)) : T = U := …
```

**theorem** `TGLExt.OGNSDeCuntz.ext_inner_vec` (proof elided · prova elidida)

> Dois vetores com os mesmos produtos com os monômios são iguais.

```lean
theorem ext_inner_vec {u u' : HGNS} (h : ∀ x, ⟪u, vec x⟫_ℂ = ⟪u', vec x⟫_ℂ) : u = u' := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_single` (proof elided · prova elidida)

```lean
theorem ipF_single (x y : Mono) (a b : ℂ) :
    ipF (Finsupp.single x a) (Finsupp.single y b) = star a * b * gram x y := …
```

**theorem** `TGLExt.OGNSDeCuntz.inner_vec` (proof elided · prova elidida)

```lean
theorem inner_vec (x y : Mono) : ⟪vec x, vec y⟫_ℂ = gram x y := …
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_mapDomain` (proof elided · prova elidida)

```lean
theorem ipF_mapDomain (f g : Mono → Mono) (c d : Mono →₀ ℂ) :
    ipF (Finsupp.mapDomain f c) (Finsupp.mapDomain g d) =
      c.sum fun x a => d.sum fun y b => star a * b * gram (f x) (g y) := …
```

**theorem** `TGLExt.OGNSDeCuntz.produto_cons` (proof elided · prova elidida)

```lean
theorem produto_cons (μ ν α β : List Bool) (b c : Bool) :
    produto (μ, b :: ν) (c :: α, β) = if b = c then produto (μ, ν) (α, β) else none := …
```

**theorem** `TGLExt.OGNSDeCuntz.gram_esq` (proof elided · prova elidida)

```lean
theorem gram_esq (x1 x2 y1 y2 : List Bool) (b c : Bool) :
    gram (b :: x1, x2) (c :: y1, y2) = if b = c then gram (x1, x2) (y1, y2) else 0 := …
```

**def** `TGLExt.OGNSDeCuntz.esqF`

> `S_b` nas combinações finitas: `(μ, ν) ↦ (bμ, ν)`.

```lean
noncomputable def esqF (b : Bool) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.lmapDomain ℂ ℂ (fun x : Mono => ((b :: x.1, x.2) : Mono))
```

**theorem** `TGLExt.OGNSDeCuntz.ipF_esq` (proof elided · prova elidida)

```lean
theorem ipF_esq (b c : Bool) (p q : Mono →₀ ℂ) :
    ipF (esqF b p) (esqF c q) = if b = c then ipF p q else 0 := …
```

**def** `TGLExt.OGNSDeCuntz.toPre`

> A identificação das combinações finitas com o pré-GNS.

```lean
noncomputable def toPre : (Mono →₀ ℂ) ≃ₗ[ℂ] PreGNS := LinearEquiv.refl ℂ _
```

**def** `TGLExt.OGNSDeCuntz.esqL`

```lean
noncomputable def esqL (b : Bool) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ esqF b ∘ₗ toPre.symm.toLinearMap
```

**theorem** `TGLExt.OGNSDeCuntz.norm_esq` (proof elided · prova elidida)

```lean
theorem norm_esq (b : Bool) (p : PreGNS) : ‖esqL b p‖ = ‖p‖ := …
```

**def** `TGLExt.OGNSDeCuntz.esqC`

```lean
noncomputable def esqC (b : Bool) : PreGNS →L[ℂ] PreGNS :=
  (esqL b).mkContinuous 1 (fun p => le_of_eq (by rw [norm_esq, one_mul]))
```

**def** `TGLExt.OGNSDeCuntz.S`

> ★ A ISOMETRIA DE CUNTZ `S_b` no espaço de Hilbert.

```lean
noncomputable def S (b : Bool) : HGNS →L[ℂ] HGNS := (esqC b).completion
```

**theorem** `TGLExt.OGNSDeCuntz.S_emb` (proof elided · prova elidida)

```lean
theorem S_emb (b : Bool) (p : Mono →₀ ℂ) : S b (emb p) = emb (esqF b p) := …
```

**theorem** `TGLExt.OGNSDeCuntz.S_vec` (proof elided · prova elidida)

```lean
theorem S_vec (c : Bool) (α β : List Bool) : S c (vec (α, β)) = vec (c :: α, β) := …
```

**theorem** `TGLExt.OGNSDeCuntz.inner_S` (proof elided · prova elidida)

```lean
theorem inner_S (b c : Bool) (u w : HGNS) :
    ⟪S b u, S c w⟫_ℂ = if b = c then ⟪u, w⟫_ℂ else 0 := …
```

**theorem** `TGLExt.OGNSDeCuntz.cuntz_iso` (proof elided · prova elidida)

> ★★★ `S_b* S_c = [b = c]`.

```lean
theorem cuntz_iso (b c : Bool) : star (S b) * S c = if b = c then 1 else 0 := …
```

**def** `TGLExt.OGNSDeCuntz.P`

> A soma `S₀S₀* + S₁S₁*`.

```lean
noncomputable def P : HGNS →L[ℂ] HGNS := S false * star (S false) + S true * star (S true)
```

**theorem** `TGLExt.OGNSDeCuntz.P_S` (proof elided · prova elidida)

```lean
theorem P_S (c : Bool) : P * S c = S c := …
```

**theorem** `TGLExt.OGNSDeCuntz.P_S_apply` (proof elided · prova elidida)

```lean
theorem P_S_apply (c : Bool) (v : HGNS) : P (S c v) = S c v := …
```

**theorem** `TGLExt.OGNSDeCuntz.pot_cons` (proof elided · prova elidida)

```lean
theorem pot_cons (n : ℕ) : (2 : ℝ) ^ (-((n + 1 : ℕ) : ℤ)) = (2 : ℝ) ^ (-(n : ℤ)) / 2 := …
```

**theorem** `TGLExt.OGNSDeCuntz.kms_diag` (proof elided · prova elidida)

```lean
theorem kms_diag (μ : List Bool) : estadoKMS (some (μ, μ)) = (2 : ℝ) ^ (-(μ.length : ℤ)) := …
```

**theorem** `TGLExt.OGNSDeCuntz.kms_snoc` (proof elided · prova elidida)

```lean
theorem kms_snoc (β : List Bool) (b : Bool) :
    estadoKMS (some (β ++ [b], β ++ [b])) = (2 : ℝ) ^ (-(β.length : ℤ)) / 2 := …
```

**theorem** `TGLExt.OGNSDeCuntz.g_aa` (proof elided · prova elidida)

```lean
theorem g_aa (β : List Bool) : gram ([], β) ([], β) = (((2 : ℝ) ^ (-(β.length : ℤ)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.g_ap` (proof elided · prova elidida)

```lean
theorem g_ap (β : List Bool) (b : Bool) :
    gram ([], β) ([b], β ++ [b]) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.g_pa` (proof elided · prova elidida)

```lean
theorem g_pa (β : List Bool) (b : Bool) :
    gram ([b], β ++ [b]) ([], β) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.g_pp` (proof elided · prova elidida)

```lean
theorem g_pp (β : List Bool) (b : Bool) :
    gram ([b], β ++ [b]) ([b], β ++ [b]) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.g_pq` (proof elided · prova elidida)

```lean
theorem g_pq (β : List Bool) {b c : Bool} (h : b ≠ c) :
    gram ([b], β ++ [b]) ([c], β ++ [c]) = 0 := …
```

**theorem** `TGLExt.OGNSDeCuntz.vec_nulo` (proof elided · prova elidida)

> ★★★ O VETOR NULO: `(∅, β) = (0, β0) + (1, β1)` no espaço de Hilbert.

```lean
theorem vec_nulo (β : List Bool) :
    vec ([], β) = vec ([false], β ++ [false]) + vec ([true], β ++ [true]) := …
```

**theorem** `TGLExt.OGNSDeCuntz.P_vec` (proof elided · prova elidida)

```lean
theorem P_vec (x : Mono) : P (vec x) = vec x := …
```

**theorem** `TGLExt.OGNSDeCuntz.cuntz_soma` (proof elided · prova elidida)

> ★★★ `S₀S₀* + S₁S₁* = 1`.

```lean
theorem cuntz_soma : S false * star (S false) + S true * star (S true) = 1 := …
```

**def** `TGLExt.OGNSDeCuntz.Sw`

> `S_μ = S_{μ₁} ⋯ S_{μₖ}`.

```lean
noncomputable def Sw : List Bool → (HGNS →L[ℂ] HGNS)
  | [] => 1
  | b :: μ => S b * Sw μ
```

**theorem** `TGLExt.OGNSDeCuntz.Sw_append` (proof elided · prova elidida)

```lean
theorem Sw_append (μ ν : List Bool) : Sw (μ ++ ν) = Sw μ * Sw ν := …
```

**theorem** `TGLExt.OGNSDeCuntz.Sw_vec` (proof elided · prova elidida)

```lean
theorem Sw_vec (μ α β : List Bool) : Sw μ (vec (α, β)) = vec (μ ++ α, β) := …
```

**theorem** `TGLExt.OGNSDeCuntz.gram_snoc` (proof elided · prova elidida)

```lean
theorem gram_snoc (β y1 y2 : List Bool) (b : Bool) :
    gram ([], β) (b :: y1, y2) = gram ([], β ++ [b]) (y1, y2) := …
```

**theorem** `TGLExt.OGNSDeCuntz.star_S_vec` (proof elided · prova elidida)

```lean
theorem star_S_vec (b : Bool) (β : List Bool) : star (S b) (vec ([], β)) = vec ([], β ++ [b]) := …
```

**theorem** `TGLExt.OGNSDeCuntz.star_Sw_vec` (proof elided · prova elidida)

```lean
theorem star_Sw_vec (ν β : List Bool) : star (Sw ν) (vec ([], β)) = vec ([], β ++ ν) := …
```

**def** `TGLExt.OGNSDeCuntz.opM`

> O operador do monômio `(μ, ν)`: `S_μ S_ν*`.

```lean
noncomputable def opM (m : Mono) : HGNS →L[ℂ] HGNS := Sw m.1 * star (Sw m.2)
```

**def** `TGLExt.OGNSDeCuntz.opO`

> O operador de `Option Mono` (o zero para `none`).

```lean
noncomputable def opO : Option Mono → (HGNS →L[ℂ] HGNS)
  | some m => opM m
  | none => 0
```

**def** `TGLExt.OGNSDeCuntz.opC`

> O operador de `contr`: `S_t`, `S_t*` ou `0`.

```lean
noncomputable def opC : Option (List Bool ⊕ List Bool) → (HGNS →L[ℂ] HGNS)
  | some (Sum.inl t) => Sw t
  | some (Sum.inr t) => star (Sw t)
  | none => 0
```

**theorem** `TGLExt.OGNSDeCuntz.star_Sw_mul_Sw` (proof elided · prova elidida)

```lean
theorem star_Sw_mul_Sw (ν α : List Bool) : star (Sw ν) * Sw α = opC (contr ν α) := …
```

**theorem** `TGLExt.OGNSDeCuntz.opM_mul` (proof elided · prova elidida)

> ★★★ OS MONÔMIOS MULTIPLICAM COMO O PRODUTO DE CUNTZ: `opM x * opM y = op(x·y)`.

```lean
theorem opM_mul (x y : Mono) : opM x * opM y = opO (produto x y) := …
```

**theorem** `TGLExt.OGNSDeCuntz.star_opM` (proof elided · prova elidida)

```lean
theorem star_opM (m : Mono) : star (opM m) = opM (m.2, m.1) := …
```

**theorem** `TGLExt.OGNSDeCuntz.opM_um` (proof elided · prova elidida)

```lean
theorem opM_um : opM ([], []) = 1 := …
```

**theorem** `TGLExt.OGNSDeCuntz.opM_S` (proof elided · prova elidida)

```lean
theorem opM_S (b : Bool) : opM ([b], []) = S b := …
```

**def** `TGLExt.OGNSDeCuntz.vacuo`

> O vetor cíclico `Ω`, imagem de `1 = S_∅ S_∅*`.

```lean
noncomputable def vacuo : HGNS := vec ([], [])
```

**theorem** `TGLExt.OGNSDeCuntz.opM_vacuo` (proof elided · prova elidida)

```lean
theorem opM_vacuo (m : Mono) : opM m vacuo = vec m := …
```

**theorem** `TGLExt.OGNSDeCuntz.inner_vacuo_vec` (proof elided · prova elidida)

```lean
theorem inner_vacuo_vec (m : Mono) : ⟪vacuo, vec m⟫_ℂ = ((estadoKMS (some m) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.o_estado_e_vetorial` (proof elided · prova elidida)

> ★★★ O ESTADO É VETORIAL: `⟨Ω, op(o) Ω⟩ = ω(o)`.

```lean
theorem o_estado_e_vetorial (o : Option Mono) :
    ⟪vacuo, opO o vacuo⟫_ℂ = ((estadoKMS o : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.estado_do_produto` (proof elided · prova elidida)

```lean
theorem estado_do_produto (x y : Mono) :
    ⟪vacuo, opM x (opM y vacuo)⟫_ℂ = ((estadoKMS (produto x y) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OGNSDeCuntz.o_vacuo_e_ciclico` (proof elided · prova elidida)

> ★★★ O VÁCUO É CÍCLICO: os vetores `S_μ S_ν* Ω` geram um subespaço denso.

```lean
theorem o_vacuo_e_ciclico :
    Dense (Submodule.span ℂ (Set.range fun m : Mono => opM m vacuo) : Set HGNS) := …
```

**def** `TGLExt.OGNSDeCuntz.algCuntz`

> A ⋆-álgebra gerada pelos monômios `S_μ S_ν*`.

```lean
noncomputable def algCuntz : StarSubalgebra ℂ (HGNS →L[ℂ] HGNS) where …
```

**theorem** `TGLExt.OGNSDeCuntz.opM_mem_alg` (proof elided · prova elidida)

```lean
theorem opM_mem_alg (m : Mono) : opM m ∈ algCuntz := …
```

**def** `TGLExt.OGNSDeCuntz.M`

> `M`: a álgebra de von Neumann gerada pelas isometrias de Cuntz.

```lean
noncomputable def M : VonNeumannAlgebra HGNS := fecho ({S false, S true} : Set (HGNS →L[ℂ] HGNS))
```

**theorem** `TGLExt.OGNSDeCuntz.S_mem` (proof elided · prova elidida)

```lean
theorem S_mem (b : Bool) : S b ∈ M := …
```

**theorem** `TGLExt.OGNSDeCuntz.Sw_mem` (proof elided · prova elidida)

```lean
theorem Sw_mem (μ : List Bool) : Sw μ ∈ M := …
```

**theorem** `TGLExt.OGNSDeCuntz.opM_mem` (proof elided · prova elidida)

```lean
theorem opM_mem (m : Mono) : opM m ∈ M := …
```

**theorem** `TGLExt.OGNSDeCuntz.alg_le_M` (proof elided · prova elidida)

```lean
theorem alg_le_M {a : HGNS →L[ℂ] HGNS} (ha : a ∈ algCuntz) : a ∈ M := …
```

**theorem** `TGLExt.OGNSDeCuntz.o_fecho_da_algebra_de_cuntz` (proof elided · prova elidida)

> ★★★ O fecho da ⋆-álgebra de Cuntz é `M`.

```lean
theorem o_fecho_da_algebra_de_cuntz :
    fecho (algCuntz : Set (HGNS →L[ℂ] HGNS)) = M := …
```

**theorem** `TGLExt.OGNSDeCuntz.a_representacao_gns_de_cuntz` (proof elided · prova elidida)

> ★★★★ A REPRESENTAÇÃO GNS DE CUNTZ: no espaço de Hilbert `HGNS`, `S₀, S₁` são isometrias de
>     Cuntz (`S_b* S_c = [b = c]`, `S₀S₀* + S₁S₁* = 1`), o estado KMS é o estado vetorial do
>     vácuo, o vácuo é cíclico, e `M`, o fecho de von Neumann de `{S₀, S₁}`, é o fecho da
>     ⋆-álgebra de Cuntz.

```lean
theorem a_representacao_gns_de_cuntz :
    (∀ b c : Bool, star (S b) * S c = if b = c then 1 else 0) ∧
    S false * star (S false) + S true * star (S true) = 1 ∧
    (∀ o : Option Mono, ⟪vacuo, opO o vacuo⟫_ℂ = ((estadoKMS o : ℝ) : ℂ)) ∧
    (∀ x y : Mono, opM x * opM y = opO (produto x y)) ∧
    Dense (Submodule.span ℂ (Set.range fun m : Mono => opM m vacuo) : Set HGNS) ∧
    fecho (algCuntz : Set (HGNS →L[ℂ] HGNS)) = M := …
```

### `TGLExt.OGradienteDaLeitura` · v421 · 30 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OGradienteDaLeitura.lean)

> # O gradiente é o espectro de leitura: H3 inteiro na leitura do PsiBit
>
> Leitura [ONTO]: o gradiente é o espectro de leitura, mas só aparece na leitura do psibit, porque
> exige o chão do hamiltoniano (a transformada de Legendre).
> Leitura [ONTO]: a unidade de fora é a compressão vista de dentro.
>
> O módulo `OCodigoBinarioEAPentada` habitou H3 com `δS = ln 2` e deixou `κ` livre (parede §6 de
> lá). Aqui `κ` deixa de ser posto à mão: é o gradiente `κ/2π = T = ∂E/∂S` da família de Gibbs da
> leitura do PsiBit, e essa família é o estado do passo de `ALuzEOZeroModular`.
>
> 1. O CHÃO DA LEITURA. O hamiltoniano da leitura é `H = ε·(1 − Pz)`: energia `ε` no lock, chão 0
>    no polo puro. ★★★ `o_chao_da_leitura_e_o_salto_do_kernel`: com o salto do kernel que devolve
>    o sinal com tamanho `1 − betatgl` (`saltoDe Pz 0 √(2·betatgl)`), `Lᴴ L = H` com
>    `ε = 2·betatgl`, e `Lᴴ L ≥ 0` (o chão de Hilbert, `OChaoDeHilbert`). ★★
>    `o_chao_e_o_polo_puro`: o chão (o núcleo de `H`) é a reta do polo puro, o núcleo de H1.
>    ★★ `a_energia_e_a_leitura_do_hamiltoniano`: a energia é `Tr(ρ_β H)` no estado do passo de peso
>    `e^{−βε}`.
> 2. A LEGENDRE. `log Z(β) = log(1 + e^{−βε})` (o chão 0 dá o termo 1) e a entropia é a
>    transformada `S = log Z + β·E`. ★★ `a_entropia_e_a_binaria`: é a entropia binária do passo do
>    módulo anterior. ★★★ `a_entropia_e_a_conjugada_de_legendre`: `S(β)` é o mínimo de
>    `log Z(β') + β'·E(β)` sobre `β'` (desigualdade de Gibbs), pela convexidade da exponencial
>    (`a_convexidade_do_bit`).
> 3. O GRADIENTE. ★★★ `o_gradiente_da_leitura`: `dS/dβ = β·dE/dβ`, `dE/dβ < 0`, logo
>    `dE = (1/β)·dS` e `T = ∂E/∂S = (dE/dβ)/(dS/dβ) = 1/β`. ★★★ `sem_leitura_nao_ha_gradiente`:
>    em `β = 0` o estado é `½·1` (o Um inscrito, antes da leitura), `dS/dβ = 0` e `dE/dβ = −ε²/4`:
>    nenhum `T` finito faz `dE = T·dS`. O gradiente só aparece com a leitura (`0 < β`).
> 4. H3 NA LEITURA. ★★★ `horizonteDaLeitura`: `κ = 2π/β`, `δS = −dS/dβ`, `δQ = −dE/dβ`,
>    `δA = 4G·δS`; Clausius sai do gradiente. ★★★★ `o_H3_nasce_na_leitura_do_psibit`: com `bitSusy`
>    (H1) e o frame dos boosts do kernel (H2) a pêntada inteira dispara, com
>    `κ/2π = ∂E/∂S` e `δS, δQ > 0`.
> 5. A UNIDADE DE FORA É A COMPRESSÃO VISTA DE DENTRO. ★★★
>    `a_unidade_de_fora_e_a_compressao_vista_de_dentro`: o estado só vê o produto `βε = 2r`; o peso
>    é `e^{−2r}`, a polarização é `tanh r` (o compressor `c·tanh r`), e `κ·r = π·ε`,
>    `κ/2π = ε/(2r)`: a temperatura na unidade do hamiltoniano é o inverso de duas vezes a rapidez
>    da compressão. Com o salto do kernel (`ε = 2·betatgl`), `κ·r = 2π·betatgl`.
> 6. PAREDE. ★★★ `a_compressao_nao_fixa_a_unidade` e ★★★ `o_estado_de_dentro_nao_fixa_kappa`: trocar
>    `(ε, β)` por `(s·ε, β/s)` deixa o peso, o estado e a entropia iguais e multiplica `κ` por `s`;
>    `κ` assume todo valor positivo com o mesmo estado. De dentro fixa-se `κ/ε`, não `κ` em segundos
>    (a mesma parede do τ★ e da raiz (vi), `state_clock_dichotomy`).
>
> ★★★★ `o_gradiente_e_o_espectro_de_leitura` junta tudo num ter …

**def** `TGLExt.OGradienteDaLeitura.hamiltoniano`

> O hamiltoniano da leitura do PsiBit: energia `ε` no lock, chão 0 no polo puro.

```lean
def hamiltoniano (ε : ℝ) : Matrix Bool Bool ℂ := (ε : ℂ) • lock
```

**theorem** `TGLExt.OGradienteDaLeitura.o_chao_da_leitura_e_o_salto_do_kernel` (proof elided · prova elidida)

> ★★★ O CHÃO DA LEITURA É O SALTO DO KERNEL: o salto que devolve o sinal com `1 − betatgl`
>     dá `Lᴴ L = H` com `ε = 2·betatgl`, e `Lᴴ L` é positivo semidefinido.

```lean
theorem o_chao_da_leitura_e_o_salto_do_kernel (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)) =
      hamiltoniano (2 * betatgl) ∧ (hamiltoniano (2 * betatgl)).PosSemidef := …
```

**theorem** `TGLExt.OGradienteDaLeitura.o_chao_e_o_polo_puro` (proof elided · prova elidida)

> ★★ O CHÃO É O POLO PURO: o núcleo de `H` é a reta do polo puro (o núcleo de H1).

```lean
theorem o_chao_e_o_polo_puro (ε : ℝ) (hε : ε ≠ 0) (v : Bool → ℂ) :
    hamiltoniano ε *ᵥ v = 0 ↔ v ∈ nucleoDoBit := …
```

**def** `TGLExt.OGradienteDaLeitura.pesoDeGibbs`

> O peso de Gibbs do lock na temperatura inversa `β`: `e^{−βε}`.

```lean
def pesoDeGibbs (ε β : ℝ) : ℝ := Real.exp (-(β * ε))
```

**theorem** `TGLExt.OGradienteDaLeitura.peso_pos` (proof elided · prova elidida)

```lean
theorem peso_pos (ε β : ℝ) : 0 < pesoDeGibbs ε β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.um_mais_peso_ne` (proof elided · prova elidida)

```lean
theorem um_mais_peso_ne (ε β : ℝ) : 1 + pesoDeGibbs ε β ≠ 0 := …
```

**def** `TGLExt.OGradienteDaLeitura.logZ`

> `log Z`: o chão 0 dá o termo 1, o lock dá `e^{−βε}`.

```lean
def logZ (ε β : ℝ) : ℝ := Real.log (1 + pesoDeGibbs ε β)
```

**def** `TGLExt.OGradienteDaLeitura.energia`

> A energia média da leitura: `ε·p₁`.

```lean
def energia (ε β : ℝ) : ℝ := ε * ocupacaoDoUm (pesoDeGibbs ε β)
```

**def** `TGLExt.OGradienteDaLeitura.entropia`

> A entropia pela transformada de Legendre: `S = log Z + β·E`.

```lean
def entropia (ε β : ℝ) : ℝ := logZ ε β + β * energia ε β
```

**theorem** `TGLExt.OGradienteDaLeitura.a_energia_e_a_leitura_do_hamiltoniano` (proof elided · prova elidida)

> ★★ A ENERGIA É A LEITURA DO HAMILTONIANO no estado do passo de peso `e^{−βε}`.

```lean
theorem a_energia_e_a_leitura_do_hamiltoniano (ε β : ℝ) :
    trace (estadoDoPasso (pesoDeGibbs ε β) * hamiltoniano ε) = (energia ε β : ℂ) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_entropia_e_a_binaria` (proof elided · prova elidida)

> ★★ A ENTROPIA DA LEGENDRE É A ENTROPIA BINÁRIA do passo (`OCodigoBinarioEAPentada`).

```lean
theorem a_entropia_e_a_binaria (ε β : ℝ) :
    entropia ε β = entropiaDoPasso (pesoDeGibbs ε β) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_convexidade_do_bit` (proof elided · prova elidida)

> ★★ A CONVEXIDADE DO BIT: `p₁·x ≤ log(1 + w·eˣ) − log(1 + w)` (Jensen para a exponencial).

```lean
theorem a_convexidade_do_bit (w x : ℝ) (hw : 0 < w) :
    ocupacaoDoUm w * x ≤ Real.log (1 + w * Real.exp x) - Real.log (1 + w) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_desigualdade_de_gibbs` (proof elided · prova elidida)

> ★★ A DESIGUALDADE DE GIBBS: `S(β) ≤ log Z(β') + β'·E(β)` para todo `β'`.

```lean
theorem a_desigualdade_de_gibbs (ε β b : ℝ) :
    entropia ε β ≤ logZ ε b + b * energia ε β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_entropia_e_a_conjugada_de_legendre` (proof elided · prova elidida)

> ★★★ A ENTROPIA É A CONJUGADA DE LEGENDRE de `log Z`: `S(β) = min_{β'} (log Z(β') + β'·E(β))`,
>     com o mínimo em `β' = β`.

```lean
theorem a_entropia_e_a_conjugada_de_legendre (ε β : ℝ) :
    IsLeast (Set.range fun b => logZ ε b + b * energia ε β) (entropia ε β) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.hasDerivAt_peso` (proof elided · prova elidida)

```lean
theorem hasDerivAt_peso (ε β : ℝ) :
    HasDerivAt (pesoDeGibbs ε) (-(ε * pesoDeGibbs ε β)) β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.hasDerivAt_logZ` (proof elided · prova elidida)

```lean
theorem hasDerivAt_logZ (ε β : ℝ) :
    HasDerivAt (logZ ε) (-(energia ε β)) β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.hasDerivAt_energia` (proof elided · prova elidida)

```lean
theorem hasDerivAt_energia (ε β : ℝ) :
    HasDerivAt (energia ε) (-(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2)) β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.hasDerivAt_entropia` (proof elided · prova elidida)

```lean
theorem hasDerivAt_entropia (ε β : ℝ) :
    HasDerivAt (entropia ε)
      (β * -(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2)) β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.deriv_energia` (proof elided · prova elidida)

```lean
theorem deriv_energia (ε β : ℝ) :
    deriv (energia ε) β = -(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.deriv_entropia` (proof elided · prova elidida)

> ★★ `dS/dβ = β·dE/dβ` (Legendre: o termo `d log Z/dβ = −E` cancela o `E` de `β·E`).

```lean
theorem deriv_entropia (ε β : ℝ) : deriv (entropia ε) β = β * deriv (energia ε) β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.deriv_energia_neg` (proof elided · prova elidida)

```lean
theorem deriv_energia_neg (ε β : ℝ) (hε : ε ≠ 0) : deriv (energia ε) β < 0 := …
```

**theorem** `TGLExt.OGradienteDaLeitura.o_gradiente_da_leitura` (proof elided · prova elidida)

> ★★★ O GRADIENTE DA LEITURA: `dS/dβ = β·dE/dβ`, `dE/dβ < 0`, `dE = (1/β)·dS` e
>     `T = ∂E/∂S = (dE/dβ)/(dS/dβ) = 1/β`.

```lean
theorem o_gradiente_da_leitura (ε β : ℝ) (hε : ε ≠ 0) (hβ : β ≠ 0) :
    deriv (entropia ε) β = β * deriv (energia ε) β ∧ deriv (energia ε) β < 0 ∧
      deriv (energia ε) β = (1 / β) * deriv (entropia ε) β ∧
      deriv (energia ε) β / deriv (entropia ε) β = 1 / β := …
```

**theorem** `TGLExt.OGradienteDaLeitura.sem_leitura_nao_ha_gradiente` (proof elided · prova elidida)

> ★★★ SEM LEITURA NÃO HÁ GRADIENTE: em `β = 0` o estado é o Um inscrito `½·1`, `dS/dβ = 0` e
>     `dE/dβ = −ε²/4`; nenhum `T` faz `dE = T·dS`.

```lean
theorem sem_leitura_nao_ha_gradiente (ε : ℝ) (hε : ε ≠ 0) :
    estadoDoPasso (pesoDeGibbs ε 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      deriv (entropia ε) 0 = 0 ∧ deriv (energia ε) 0 = -(ε ^ 2 / 4) ∧
      ¬ ∃ T : ℝ, deriv (energia ε) 0 = T * deriv (entropia ε) 0 := …
```

**theorem** `TGLExt.OGradienteDaLeitura.kappa_sobre_dois_pi` (proof elided · prova elidida)

```lean
theorem kappa_sobre_dois_pi (β : ℝ) :
    2 * Real.pi / β / (2 * Real.pi) = 1 / β := …
```

**def** `TGLExt.OGradienteDaLeitura.horizonteDaLeitura`

> ★★★ H3 NA LEITURA: `κ = 2π/β`, `δS = −dS/dβ`, `δQ = −dE/dβ`, `δA = 4G·δS`; Clausius sai do
>     gradiente `dS/dβ = β·dE/dβ`.

```lean
def horizonteDaLeitura (ε β G : ℝ) (hβ : β ≠ 0) (hG : 0 < G) : HorizonEquilibriumData where
  kappa := 2 * Real.pi / β
  G := G
  G_pos := hG
  dA := 4 * G * -deriv (entropia ε) β
  dS := -deriv (entropia ε) β
  dQ := -deriv (energia ε) β
  area_entropy := by
    have h4 : (4 : ℝ) * G ≠ 0 := mul_ne_zero four_ne_zero hG.ne'
    exact (mul_div_cancel_left₀ _ h4).symm
  clausius := by
    rw [deriv_entropia, kappa_sobre_dois_pi β, mul_neg, ← mul_assoc, one_div_mul_cancel hβ,
      one_mul]
```

**theorem** `TGLExt.OGradienteDaLeitura.o_H3_nasce_na_leitura_do_psibit` (proof elided · prova elidida)

> ★★★★ H3 NASCE NA LEITURA DO PSIBIT: com H1 = `bitSusy`, H2 = o frame dos boosts do kernel e
>     H3 = `horizonteDaLeitura`, a pêntada inteira dispara; `κ/2π = ∂E/∂S`, `δS > 0`, `δQ > 0`.

```lean
theorem o_H3_nasce_na_leitura_do_psibit (ε β G : ℝ) (hε : ε ≠ 0) (hβ : 0 < β) (hG : 0 < G) :
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDaLeitura ε β G hβ.ne' hG).dQ = (horizonteDaLeitura ε β G hβ.ne' hG).kappa *
        (horizonteDaLeitura ε β G hβ.ne' hG).dA /
          (8 * Real.pi * (horizonteDaLeitura ε β G hβ.ne' hG).G)) ∧
    (horizonteDaLeitura ε β G hβ.ne' hG).kappa / (2 * Real.pi) =
      deriv (energia ε) β / deriv (entropia ε) β ∧
    0 < (horizonteDaLeitura ε β G hβ.ne' hG).dS ∧ 0 < (horizonteDaLeitura ε β G hβ.ne' hG).dQ := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_unidade_de_fora_e_a_compressao_vista_de_dentro` (proof elided · prova elidida)

> ★★★ A UNIDADE DE FORA É A COMPRESSÃO VISTA DE DENTRO: com `r = βε/2`, o peso é `e^{−2r}`, a
>     polarização é `tanh r` (o compressor), e `κ·r = π·ε`, `κ/2π = ε/(2r)`.

```lean
theorem a_unidade_de_fora_e_a_compressao_vista_de_dentro (ε β c : ℝ) :
    pesoDeGibbs ε β = Real.exp (-(2 * (β * ε / 2))) ∧
      polarizacao (pesoDeGibbs ε β) = Real.tanh (β * ε / 2) ∧
      comprime c (β * ε / 2) = c * polarizacao (pesoDeGibbs ε β) ∧
      (β ≠ 0 → 2 * Real.pi / β * (β * ε / 2) = Real.pi * ε) ∧
      (ε ≠ 0 → 2 * Real.pi / β / (2 * Real.pi) = ε / (2 * (β * ε / 2))) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.a_compressao_nao_fixa_a_unidade` (proof elided · prova elidida)

> ★★★ A COMPRESSÃO NÃO FIXA A UNIDADE: `(ε, β) ↦ (s·ε, β/s)` deixa o peso e a entropia iguais,
>     multiplica a energia e `κ` por `s`.

```lean
theorem a_compressao_nao_fixa_a_unidade (ε β s : ℝ) (hs : s ≠ 0) :
    pesoDeGibbs (s * ε) (β / s) = pesoDeGibbs ε β ∧
      entropia (s * ε) (β / s) = entropia ε β ∧
      energia (s * ε) (β / s) = s * energia ε β ∧
      2 * Real.pi / (β / s) = s * (2 * Real.pi / β) := …
```

**theorem** `TGLExt.OGradienteDaLeitura.o_estado_de_dentro_nao_fixa_kappa` (proof elided · prova elidida)

> ★★★ O ESTADO DE DENTRO NÃO FIXA κ: com o mesmo peso e a mesma entropia, `κ` assume todo valor
>     positivo.

```lean
theorem o_estado_de_dentro_nao_fixa_kappa (ε β : ℝ) (hβ : 0 < β) (k : ℝ) (hk : 0 < k) :
    ∃ s : ℝ, 0 < s ∧ pesoDeGibbs (s * ε) (β / s) = pesoDeGibbs ε β ∧
      entropia (s * ε) (β / s) = entropia ε β ∧ 2 * Real.pi / (β / s) = k := …
```

**theorem** `TGLExt.OGradienteDaLeitura.o_gradiente_e_o_espectro_de_leitura` (proof elided · prova elidida)

> ★★★★ O GRADIENTE É O ESPECTRO DE LEITURA: (i) o chão do hamiltoniano da leitura é o salto do
>     kernel, `Lᴴ L = H ≥ 0` com `ε = 2·betatgl`, e o chão é o polo puro; (ii) a entropia é a
>     conjugada de Legendre de `log Z`; (iii) `T = ∂E/∂S = 1/β`; (iv) sem leitura (`½·1`) não há
>     gradiente; (v) H3 nasce na leitura e a pêntada dispara com `κ/2π = ∂E/∂S`; (vi) a unidade de
>     fora é a compressão vista de dentro, `tanh r` = polarização e `κ·r = 2π·betatgl`; (vii) parede:
>     o estado de dentro não fixa `κ`.

```lean
theorem o_gradiente_e_o_espectro_de_leitura (betatgl β G : ℝ) (hb : 0 < betatgl) (hβ : 0 < β)
    (hG : 0 < G) :
    ((saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)) =
      hamiltoniano (2 * betatgl) ∧ (hamiltoniano (2 * betatgl)).PosSemidef ∧
      ∀ v : Bool → ℂ, hamiltoniano (2 * betatgl) *ᵥ v = 0 ↔ v ∈ nucleoDoBit) ∧
    IsLeast (Set.range fun b => logZ (2 * betatgl) b + b * energia (2 * betatgl) β)
      (entropia (2 * betatgl) β) ∧
    deriv (energia (2 * betatgl)) β / deriv (entropia (2 * betatgl)) β = 1 / β ∧
    (¬ ∃ T : ℝ, deriv (energia (2 * betatgl)) 0 = T * deriv (entropia (2 * betatgl)) 0) ∧
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).dQ =
        (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).kappa *
          (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).dA /
            (8 * Real.pi * (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).G)) ∧
    (polarizacao (pesoDeGibbs (2 * betatgl) β) = Real.tanh (β * (2 * betatgl) / 2) ∧
      (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).kappa * (β * (2 * betatgl) / 2) =
        Real.pi * (2 * betatgl)) ∧
    (∀ k : ℝ, 0 < k → ∃ s : ℝ, 0 < s ∧
      pesoDeGibbs (s * (2 * betatgl)) (β / s) = pesoDeGibbs (2 * betatgl) β ∧
      entropia (s * (2 * betatgl)) (β / s) = entropia (2 * betatgl) β ∧
      2 * Real.pi / (β / s) = k) := …
```

