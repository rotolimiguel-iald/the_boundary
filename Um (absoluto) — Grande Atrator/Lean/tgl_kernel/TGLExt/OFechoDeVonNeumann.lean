import Mathlib.Analysis.VonNeumannAlgebra.Basic
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.Basic

/-!
# O fecho de von Neumann: o bicomutante, o fecho forte e o fecho fraco

Pedido do operador (27/12/2026, 21h31 UTC): «consegue construir o fecho de von neumann que o
mathlib não tem». A Mathlib define a estrutura `VonNeumannAlgebra H` (uma ⋆-subálgebra de
`H →L[ℂ] H` igual ao próprio bicomutante) e o comutante de uma álgebra que já é de von Neumann,
mas não tem o fecho de um conjunto qualquer, nem o teorema do bicomutante de von Neumann
(«o bicomutante é o fecho forte e o fecho fraco»). Aqui se constroem os dois, em qualquer espaço
de Hilbert complexo `H`.

## O que se prova

1. O COMUTANTE de um conjunto `s` (de `s ∪ s*`) é uma álgebra de von Neumann (`comutante`).
2. O FECHO DE VON NEUMANN `fecho s := (s ∪ s*)''` é uma álgebra de von Neumann que contém `s`
   (`subset_fecho`), é a menor (`fecho_minimo`), fixa as que já são (`fecho_de_von_neumann`), tem
   comutante `s'` (`comutante_do_fecho`) e não muda ao trocar `s` pela ⋆-álgebra que `s` gera
   (`fecho_da_algebra_gerada`).
3. A PROJEÇÃO sobre um subespaço fechado invariante por `T` e por `T*` comuta com `T`
   (`comuta_com_a_projecao`).
4. UM VETOR: se `x ∈ A''` (com `A` uma ⋆-subálgebra unital), então `x v` está no fecho de `A·v`
   (`um_vetor`).
5. AMPLIFICAÇÃO: `x ↦ x ⊕ ⋯ ⊕ x` em `Hⁿ` leva `A''` em `(A ⊕ ⋯ ⊕ A)''` (`amp_no_bicomutante`);
   com o passo 4 em `Hⁿ`, todo `x ∈ A''` é aproximado por `A` em qualquer família finita de
   vetores (`aproxima`).
6. ★★★★ O TEOREMA DO BICOMUTANTE (`o_teorema_do_bicomutante`): para `A` ⋆-subálgebra,
   `x ∈ fecho A ⇔ x é limite forte de A ⇔ x é limite fraco de A`. As vizinhanças são as básicas
   da topologia forte (`‖(a − x)vᵢ‖ < ε`) e da fraca (`|⟪wᵢ, (a − x)vᵢ⟫| < ε`) de operadores,
   em famílias finitas.
7. ★★★ O FECHO É FECHADO (`o_fecho_e_fechado`): o limite fraco de elementos de `fecho s` está
   em `fecho s`.

★★★★ `o_fecho_de_von_neumann` junta tudo.

## Parede (o que não está aqui)

O fecho ultrafraco (σ-fraco), a normalidade de funcionais e a predual não são tratados. As
vizinhanças das topologias forte e fraca são escritas por extenso (famílias finitas e `ε`), sem
passar pelo tipo `E →WOT[ℂ] F` da Mathlib.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OFechoDeVonNeumann

open scoped InnerProductSpace

/-! ## 1. Comutante e fecho -/

section Fecho

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]

/-- O comutante de `s ∪ s*`, como álgebra de von Neumann. -/
noncomputable def comutante (s : Set (E →L[ℂ] E)) : VonNeumannAlgebra E where
  toStarSubalgebra := StarSubalgebra.centralizer ℂ s
  centralizer_centralizer' := by
    show Set.centralizer (Set.centralizer (StarSubalgebra.centralizer ℂ s : Set (E →L[ℂ] E))) =
      (StarSubalgebra.centralizer ℂ s : Set (E →L[ℂ] E))
    rw [StarSubalgebra.coe_centralizer, Set.centralizer_centralizer_centralizer]

theorem coe_comutante (s : Set (E →L[ℂ] E)) :
    (comutante s : Set (E →L[ℂ] E)) = Set.centralizer (s ∪ star s) :=
  StarSubalgebra.coe_centralizer (R := ℂ) s

/-- ★ O FECHO DE VON NEUMANN de `s`: o bicomutante `(s ∪ s*)''`. -/
noncomputable def fecho (s : Set (E →L[ℂ] E)) : VonNeumannAlgebra E :=
  comutante (comutante s : Set (E →L[ℂ] E))

theorem coe_fecho (s : Set (E →L[ℂ] E)) :
    (fecho s : Set (E →L[ℂ] E)) = Set.centralizer (Set.centralizer (s ∪ star s)) := by
  show (StarSubalgebra.centralizer ℂ (StarSubalgebra.centralizer ℂ s : Set (E →L[ℂ] E)) :
    Set (E →L[ℂ] E)) = _
  exact StarSubalgebra.coe_centralizer_centralizer (R := ℂ) s

theorem subset_fecho (s : Set (E →L[ℂ] E)) : s ⊆ fecho s := by
  intro x hx
  rw [coe_fecho]
  exact Set.subset_centralizer_centralizer (Or.inl hx : x ∈ s ∪ star s)

/-- O fecho é a menor álgebra de von Neumann que contém `s`. -/
theorem fecho_minimo (s : Set (E →L[ℂ] E)) (M : VonNeumannAlgebra E)
    (h : s ⊆ (M : Set (E →L[ℂ] E))) : fecho s ≤ M := by
  intro x hx
  have hx' : x ∈ Set.centralizer (Set.centralizer (s ∪ star s)) := by
    rw [← coe_fecho]
    exact hx
  have h' : s ∪ star s ⊆ (M : Set (E →L[ℂ] E)) := by
    rintro y (hy | hy)
    · exact h hy
    · simpa using star_mem (h (Set.mem_star.mp hy))
  show x ∈ (M : Set (E →L[ℂ] E))
  rw [← M.centralizer_centralizer]
  exact Set.centralizer_subset (Set.centralizer_subset h') hx'

theorem fecho_de_von_neumann (M : VonNeumannAlgebra E) : fecho (M : Set (E →L[ℂ] E)) = M :=
  le_antisymm (fecho_minimo _ M (subset_refl _)) (by
    intro x hx
    exact subset_fecho _ hx)

theorem comutante_do_fecho (s : Set (E →L[ℂ] E)) :
    (comutante (fecho s : Set (E →L[ℂ] E)) : Set (E →L[ℂ] E)) = comutante s := by
  rw [coe_comutante, coe_comutante, StarMemClass.star_coe_eq, Set.union_self, coe_fecho,
    Set.centralizer_centralizer_centralizer]

/-- Trocar `s` pela ⋆-álgebra que `s` gera não muda o fecho. -/
theorem fecho_da_algebra_gerada (s : Set (E →L[ℂ] E)) :
    fecho (StarAlgebra.adjoin ℂ s : Set (E →L[ℂ] E)) = fecho s := by
  apply le_antisymm
  · apply fecho_minimo
    intro x hx
    have hle : StarAlgebra.adjoin ℂ s ≤ (fecho s).toStarSubalgebra :=
      StarAlgebra.adjoin_le (subset_fecho s)
    exact hle hx
  · apply fecho_minimo
    intro x hx
    exact subset_fecho _ (StarAlgebra.subset_adjoin ℂ s hx)

theorem mem_fecho_iff (A : StarSubalgebra ℂ (E →L[ℂ] E)) (x : E →L[ℂ] E) :
    x ∈ fecho (A : Set (E →L[ℂ] E)) ↔
      x ∈ Set.centralizer (Set.centralizer (A : Set (E →L[ℂ] E))) := by
  rw [← SetLike.mem_coe, coe_fecho, StarMemClass.star_coe_eq, Set.union_self]

/-! ## 2. A projeção que comuta -/

/-- Se o subespaço fechado `K` é invariante por `T` e por `T*`, a projeção sobre `K` comuta
    com `T`. -/
theorem comuta_com_a_projecao (K : Submodule ℂ E) [K.HasOrthogonalProjection]
    (T : E →L[ℂ] E) (h1 : ∀ u ∈ K, T u ∈ K)
    (h2 : ∀ u ∈ K, ContinuousLinearMap.adjoint T u ∈ K) :
    T * K.starProjection = K.starProjection * T := by
  ext w
  show T (K.starProjection w) = K.starProjection (T w)
  have hp : K.starProjection w ∈ K := K.starProjection_apply_mem w
  have hq : w - K.starProjection w ∈ Kᗮ := Submodule.sub_starProjection_mem_orthogonal (K := K) w
  have hTq : T (w - K.starProjection w) ∈ Kᗮ := by
    rw [Submodule.mem_orthogonal]
    intro u hu
    rw [← ContinuousLinearMap.adjoint_inner_left]
    exact Submodule.inner_right_of_mem_orthogonal (h2 u hu) hq
  have e : w = K.starProjection w + (w - K.starProjection w) := by abel
  conv_rhs => rw [e]
  rw [map_add, map_add, Submodule.starProjection_eq_self_iff.mpr (h1 _ hp),
    (Submodule.starProjection_apply_eq_zero_iff K).mpr hTq, add_zero]

/-! ## 3. Um vetor -/

/-- A órbita `A·v`. -/
def orbita (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) : Submodule ℂ E where
  carrier := {w | ∃ a ∈ A, a v = w}
  add_mem' := by
    rintro _ _ ⟨a, ha, rfl⟩ ⟨b, hb, rfl⟩
    exact ⟨a + b, add_mem ha hb, by simp⟩
  zero_mem' := ⟨0, zero_mem A, by simp⟩
  smul_mem' := by
    rintro c _ ⟨a, ha, rfl⟩
    exact ⟨c • a, SMulMemClass.smul_mem c ha, by simp⟩

/-- O fecho da órbita. -/
abbrev fechoOrbita (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) : Submodule ℂ E :=
  (orbita A v).topologicalClosure

theorem orbita_invariante (A : StarSubalgebra ℂ (E →L[ℂ] E)) (v : E) {a : E →L[ℂ] E}
    (ha : a ∈ A) : ∀ u ∈ fechoOrbita A v, a u ∈ fechoOrbita A v := by
  have h : fechoOrbita A v ≤ (fechoOrbita A v).comap (a : E →ₗ[ℂ] E) := by
    apply Submodule.topologicalClosure_minimal
    · rintro _ ⟨b, hb, rfl⟩
      exact Submodule.le_topologicalClosure _
        (⟨a * b, mul_mem ha hb, rfl⟩ : (a * b) v ∈ orbita A v)
    · exact (Submodule.isClosed_topologicalClosure _).preimage a.continuous
  exact fun u hu => h hu

/-- ★★★ UM VETOR: `x ∈ A''` leva `v` ao fecho de `A·v`. -/
theorem um_vetor (A : StarSubalgebra ℂ (E →L[ℂ] E)) {x : E →L[ℂ] E}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (E →L[ℂ] E)))) (v : E) :
    x v ∈ fechoOrbita A v := by
  have hP : (fechoOrbita A v).starProjection ∈ Set.centralizer (A : Set (E →L[ℂ] E)) := by
    rw [Set.mem_centralizer_iff]
    intro a ha
    apply comuta_com_a_projecao (fechoOrbita A v) a (orbita_invariante A v ha)
    rw [← ContinuousLinearMap.star_eq_adjoint]
    exact orbita_invariante A v (star_mem ha)
  have hc := (Set.mem_centralizer_iff.mp hx) _ hP
  have hv : v ∈ fechoOrbita A v :=
    Submodule.le_topologicalClosure _ (⟨1, one_mem A, by simp⟩ : v ∈ orbita A v)
  have e : x v = (fechoOrbita A v).starProjection (x v) := by
    calc x v = x ((fechoOrbita A v).starProjection v) := by
          rw [Submodule.starProjection_eq_self_iff.mpr hv]
      _ = (x * (fechoOrbita A v).starProjection) v := rfl
      _ = ((fechoOrbita A v).starProjection * x) v := by rw [hc]
      _ = (fechoOrbita A v).starProjection (x v) := rfl
  rw [e]
  exact (fechoOrbita A v).starProjection_apply_mem (x v)

end Fecho

/-! ## 4. A amplificação `Hⁿ` -/

section Amp

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- `Hⁿ` com a norma de Hilbert. -/
abbrev Amp (H : Type*) (n : ℕ) : Type _ := PiLp 2 (fun _ : Fin n => H)

/-- A identificação de `Hⁿ` com as funções `Fin n → H`. -/
noncomputable def eqv (n : ℕ) : Amp H n ≃L[ℂ] (Fin n → H) :=
  PiLp.continuousLinearEquiv 2 ℂ (fun _ : Fin n => H)

/-- `x ⊕ ⋯ ⊕ x`. -/
noncomputable def amp (n : ℕ) (a : H →L[ℂ] H) : Amp H n →L[ℂ] Amp H n :=
  (eqv n).symm.toContinuousLinearMap ∘L
    ((ContinuousLinearMap.pi fun i => a ∘L ContinuousLinearMap.proj i) ∘L
      (eqv n).toContinuousLinearMap)

@[simp] theorem amp_apply (n : ℕ) (a : H →L[ℂ] H) (X : Amp H n) (i : Fin n) :
    amp n a X i = a (X i) := rfl

/-- A inclusão na coordenada `j`. -/
noncomputable def inj (n : ℕ) (j : Fin n) : H →L[ℂ] Amp H n :=
  (eqv n).symm.toContinuousLinearMap ∘L
    ContinuousLinearMap.pi (fun k => if k = j then ContinuousLinearMap.id ℂ H else 0)

theorem inj_apply (n : ℕ) (j k : Fin n) (h : H) : inj n j h k = if k = j then h else 0 := by
  show (if k = j then ContinuousLinearMap.id ℂ H else 0) h = _
  split_ifs <;> simp

theorem decomp (n : ℕ) (X : Amp H n) : X = ∑ j, inj n j (X j) := by
  ext i
  simp [WithLp.ofLp_sum, Finset.sum_apply, inj_apply]

theorem entradas (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (X : Amp H n) (i : Fin n) :
    T X i = ∑ j, (T (inj n j (X j))) i := by
  conv_lhs => rw [decomp n X]
  rw [map_sum, WithLp.ofLp_sum, Finset.sum_apply]

theorem inj_amp (n : ℕ) (a : H →L[ℂ] H) (j : Fin n) (h : H) :
    inj n j (a h) = amp n a (inj n j h) := by
  ext k
  rw [amp_apply, inj_apply, inj_apply]
  split_ifs <;> simp

theorem amp_one (n : ℕ) : amp n (1 : H →L[ℂ] H) = 1 := by
  ext X i
  simp

theorem amp_zero (n : ℕ) : amp n (0 : H →L[ℂ] H) = 0 := by
  ext X i
  simp

theorem amp_mul (n : ℕ) (a b : H →L[ℂ] H) : amp n (a * b) = amp n a * amp n b := by
  ext X i
  simp

theorem amp_add (n : ℕ) (a b : H →L[ℂ] H) : amp n (a + b) = amp n a + amp n b := by
  ext X i
  simp

theorem amp_smul (n : ℕ) (c : ℂ) (a : H →L[ℂ] H) : amp n (c • a) = c • amp n a := by
  ext X i
  simp

theorem amp_star (n : ℕ) (a : H →L[ℂ] H) : amp n (star a) = star (amp n a) := by
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.star_eq_adjoint,
    ContinuousLinearMap.eq_adjoint_iff]
  intro X Y
  simp only [PiLp.inner_apply, amp_apply, ContinuousLinearMap.adjoint_inner_left]

/-- `A ⊕ ⋯ ⊕ A` em `Hⁿ`. -/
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

/-- A entrada `(i, j)` de um operador em `Hⁿ`. -/
noncomputable def ent (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (i j : Fin n) : H →L[ℂ] H :=
  ContinuousLinearMap.proj i ∘L ((eqv n).toContinuousLinearMap ∘L (T ∘L inj n j))

theorem ent_apply (n : ℕ) (T : Amp H n →L[ℂ] Amp H n) (i j : Fin n) (h : H) :
    ent n T i j h = T (inj n j h) i := rfl

/-- ★★★ AMPLIFICAÇÃO: `x ∈ A''` dá `x ⊕ ⋯ ⊕ x ∈ (A ⊕ ⋯ ⊕ A)''`. -/
theorem amp_no_bicomutante (n : ℕ) (A : StarSubalgebra ℂ (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (H →L[ℂ] H)))) :
    amp n x ∈ Set.centralizer
      (Set.centralizer (ampAlg n A : Set (Amp H n →L[ℂ] Amp H n))) := by
  rw [Set.mem_centralizer_iff]
  intro T hT
  rw [Set.mem_centralizer_iff] at hT
  have hE : ∀ i j, ∀ a ∈ A, a * ent n T i j = ent n T i j * a := by
    intro i j a ha
    have hc := hT (amp n a) ⟨a, ha, rfl⟩
    ext h
    show a (T (inj n j h) i) = T (inj n j (a h)) i
    rw [inj_amp]
    show a (T (inj n j h) i) = (T * amp n a) (inj n j h) i
    rw [← hc]
    rfl
  ext X i
  show T (amp n x X) i = x (T X i)
  rw [entradas n T (amp n x X) i, entradas n T X i, map_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hj := (Set.mem_centralizer_iff.mp hx) (ent n T i j)
    (Set.mem_centralizer_iff.mpr (hE i j))
  calc T (inj n j (amp n x X j)) i = (ent n T i j * x) (X j) := rfl
    _ = (x * ent n T i j) (X j) := by rw [hj]
    _ = x (T (inj n j (X j)) i) := rfl

/-- ★★★ APROXIMAÇÃO EM FAMÍLIAS FINITAS: todo `x ∈ A''` é aproximado por `A` em `n` vetores. -/
theorem aproxima (A : StarSubalgebra ℂ (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (hx : x ∈ Set.centralizer (Set.centralizer (A : Set (H →L[ℂ] H))))
    (n : ℕ) (v : Fin n → H) (ε : ℝ) (hε : 0 < ε) :
    ∃ a ∈ A, ∀ i, ‖a (v i) - x (v i)‖ < ε := by
  have h := um_vetor (ampAlg n A) (amp_no_bicomutante n A hx) (WithLp.toLp 2 v)
  rw [← SetLike.mem_coe, Submodule.topologicalClosure_coe, Metric.mem_closure_iff] at h
  obtain ⟨w, ⟨T, ⟨a, ha, rfl⟩, rfl⟩, hw⟩ := h ε hε
  refine ⟨a, ha, fun i => ?_⟩
  calc ‖a (v i) - x (v i)‖
      = ‖(amp n a (WithLp.toLp 2 v) - amp n x (WithLp.toLp 2 v)) i‖ := rfl
    _ ≤ ‖amp n a (WithLp.toLp 2 v) - amp n x (WithLp.toLp 2 v)‖ := PiLp.norm_apply_le _ i
    _ = dist (amp n x (WithLp.toLp 2 v)) (amp n a (WithLp.toLp 2 v)) := by
        rw [dist_comm, dist_eq_norm]
    _ < ε := hw

/-! ## 5. Forte, fraco e o teorema do bicomutante -/

/-- `x` é limite FORTE de `A`: aproximado em toda família finita de vetores. -/
def AproxForte (A : Set (H →L[ℂ] H)) (x : H →L[ℂ] H) : Prop :=
  ∀ (n : ℕ) (v : Fin n → H) (ε : ℝ), 0 < ε → ∃ a ∈ A, ∀ i, ‖a (v i) - x (v i)‖ < ε

/-- `x` é limite FRACO de `A`: aproximado em toda família finita de pares `(vᵢ, wᵢ)`. -/
def AproxFraca (A : Set (H →L[ℂ] H)) (x : H →L[ℂ] H) : Prop :=
  ∀ (n : ℕ) (v w : Fin n → H) (ε : ℝ), 0 < ε →
    ∃ a ∈ A, ∀ i, ‖⟪w i, a (v i) - x (v i)⟫_ℂ‖ < ε

theorem forte_da_fraca {A : Set (H →L[ℂ] H)} {x : H →L[ℂ] H} (h : AproxForte A x) :
    AproxFraca A x := by
  intro n v w ε hε
  have hC0 : (0 : ℝ) < ∑ i, ‖w i‖ + 1 := by
    have := Finset.sum_nonneg (fun i (_ : i ∈ Finset.univ) => norm_nonneg (w i))
    linarith
  obtain ⟨a, ha, hav⟩ := h n v (ε / (∑ i, ‖w i‖ + 1)) (div_pos hε hC0)
  refine ⟨a, ha, fun i => ?_⟩
  have hwi : ‖w i‖ ≤ ∑ i, ‖w i‖ + 1 := by
    have := Finset.single_le_sum (f := fun i => ‖w i‖) (fun j _ => norm_nonneg (w j))
      (Finset.mem_univ i)
    linarith
  calc ‖⟪w i, a (v i) - x (v i)⟫_ℂ‖ ≤ ‖w i‖ * ‖a (v i) - x (v i)‖ := norm_inner_le_norm _ _
    _ ≤ (∑ i, ‖w i‖ + 1) * ‖a (v i) - x (v i)‖ := mul_le_mul_of_nonneg_right hwi (norm_nonneg _)
    _ < (∑ i, ‖w i‖ + 1) * (ε / (∑ i, ‖w i‖ + 1)) := mul_lt_mul_of_pos_left (hav i) hC0
    _ = ε := mul_div_cancel₀ ε hC0.ne'

/-- O limite fraco de `A` comuta com o comutante de `A`. -/
theorem bicomutante_da_fraca {A : Set (H →L[ℂ] H)} {x : H →L[ℂ] H} (h : AproxFraca A x) :
    x ∈ Set.centralizer (Set.centralizer A) := by
  rw [Set.mem_centralizer_iff]
  intro c hc
  rw [Set.mem_centralizer_iff] at hc
  ext u
  apply ext_inner_left ℂ
  intro w
  set D := ⟪w, c (x u)⟫_ℂ - ⟪w, x (c u)⟫_ℂ with hD
  have key : ∀ ε > 0, ‖D‖ < 2 * ε := by
    intro ε hε
    obtain ⟨a, ha, hav⟩ := h 2 ![u, c u] ![ContinuousLinearMap.adjoint c w, w] ε hε
    have h0 : ‖⟪ContinuousLinearMap.adjoint c w, a u - x u⟫_ℂ‖ < ε := hav 0
    have h1 : ‖⟪w, a (c u) - x (c u)⟫_ℂ‖ < ε := hav 1
    have hac : a (c u) = c (a u) := congrArg (fun f : H →L[ℂ] H => f u) (hc a ha)
    have e : D = ⟪w, a (c u) - x (c u)⟫_ℂ - ⟪ContinuousLinearMap.adjoint c w, a u - x u⟫_ℂ := by
      rw [hD, inner_sub_right, inner_sub_right, ContinuousLinearMap.adjoint_inner_left,
        ContinuousLinearMap.adjoint_inner_left, hac]
      ring
    rw [e]
    calc _ ≤ ‖⟪w, a (c u) - x (c u)⟫_ℂ‖ + ‖⟪ContinuousLinearMap.adjoint c w, a u - x u⟫_ℂ‖ :=
          norm_sub_le _ _
      _ < ε + ε := add_lt_add h1 h0
      _ = 2 * ε := by ring
  have hD0 : ‖D‖ = 0 := by
    apply le_antisymm _ (norm_nonneg _)
    by_contra hneg
    rw [not_le] at hneg
    have := key (‖D‖ / 4) (by positivity)
    linarith
  show ⟪w, c (x u)⟫_ℂ = ⟪w, x (c u)⟫_ℂ
  exact sub_eq_zero.mp (norm_eq_zero.mp hD0)

/-- ★★★★ O TEOREMA DO BICOMUTANTE DE VON NEUMANN: para `A` ⋆-subálgebra,
    `fecho A` = fecho forte de `A` = fecho fraco de `A`. -/
theorem o_teorema_do_bicomutante (A : StarSubalgebra ℂ (H →L[ℂ] H)) (x : H →L[ℂ] H) :
    (x ∈ fecho (A : Set (H →L[ℂ] H)) ↔ AproxForte (A : Set (H →L[ℂ] H)) x) ∧
      (x ∈ fecho (A : Set (H →L[ℂ] H)) ↔ AproxFraca (A : Set (H →L[ℂ] H)) x) := by
  have h1 : x ∈ fecho (A : Set (H →L[ℂ] H)) → AproxForte (A : Set (H →L[ℂ] H)) x :=
    fun hx n v ε hε => aproxima A ((mem_fecho_iff A x).mp hx) n v ε hε
  have h3 : AproxFraca (A : Set (H →L[ℂ] H)) x → x ∈ fecho (A : Set (H →L[ℂ] H)) :=
    fun hw => (mem_fecho_iff A x).mpr (bicomutante_da_fraca hw)
  exact ⟨⟨h1, fun hs => h3 (forte_da_fraca hs)⟩, ⟨fun hx => forte_da_fraca (h1 hx), h3⟩⟩

/-- ★★★ O FECHO É FECHADO: limite fraco de elementos de `fecho s` está em `fecho s`. -/
theorem o_fecho_e_fechado (s : Set (H →L[ℂ] H)) {x : H →L[ℂ] H}
    (h : AproxFraca (fecho s : Set (H →L[ℂ] H)) x) : x ∈ fecho s := by
  have := bicomutante_da_fraca h
  rwa [VonNeumannAlgebra.centralizer_centralizer] at this

/-- ★★★★ O FECHO DE VON NEUMANN: `fecho s` é álgebra de von Neumann, contém `s`, é a menor,
    é o fecho forte e o fecho fraco da ⋆-álgebra gerada por `s`, e é fechado. -/
theorem o_fecho_de_von_neumann (s : Set (H →L[ℂ] H)) :
    s ⊆ fecho s ∧
    (∀ M : VonNeumannAlgebra H, s ⊆ (M : Set (H →L[ℂ] H)) → fecho s ≤ M) ∧
    (comutante (fecho s : Set (H →L[ℂ] H)) : Set (H →L[ℂ] H)) = comutante s ∧
    (∀ x, (x ∈ fecho s ↔ AproxForte (StarAlgebra.adjoin ℂ s : Set (H →L[ℂ] H)) x) ∧
      (x ∈ fecho s ↔ AproxFraca (StarAlgebra.adjoin ℂ s : Set (H →L[ℂ] H)) x)) ∧
    (∀ x, AproxFraca (fecho s : Set (H →L[ℂ] H)) x → x ∈ fecho s) := by
  refine ⟨subset_fecho s, fecho_minimo s, comutante_do_fecho s, fun x => ?_,
    fun x hx => o_fecho_e_fechado s hx⟩
  rw [← fecho_da_algebra_gerada s]
  exact o_teorema_do_bicomutante (StarAlgebra.adjoin ℂ s) x

end Amp

end TGLExt.OFechoDeVonNeumann
