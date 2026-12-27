import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.InvariantBasisNumber
import TGLExt.AMaquinaDeMiguel

/-!
# O tipo III do Nome: a álgebra de Cuntz, o estado KMS em β = ln 2 e o espectro modular

Pedido do operador (27/12/2026, 19h41 UTC): «Consegue tipar o que falta no mathlib». A Mathlib não
tem a álgebra de Cuntz, nem estados KMS, nem a classificação de Connes dos fatores de tipo III.
Aqui se constrói o mínimo, no kernel, e se diz com franqueza onde para.

## O que se prova

1. A FAMÍLIA DE CUNTZ em qualquer anel: `S_b* S_c = [b = c]` e `S₀S₀* + S₁S₁* = 1`. Os operadores
   do Nome (`AMaquinaDeMiguel.cuntz`) formam uma (`familiaDoNome`).
2. SEM TRAÇO: num anel com família de Cuntz, todo funcional tracial anula o 1
   (`sem_traco`); logo não há estado tracial (exclui os tipos finitos I_n e II₁).
3. SEM DIMENSÃO FINITA: num anel Dedekind-finito (matrizes) a família força `1 = 0`
   (`sem_representacao_finita`, `sem_matrizes`).
4. KMS SÓ EM ln 2: para a dinâmica de calibre `σ_t(S_b) = e^{it} S_b`, um funcional com
   `ω(1) = 1` que satisfaz a condição KMS em β nos geradores tem `e^{−β} = 1/2`, isto é,
   `β = ln 2` (`kms_so_em_log_dois`).
5. O ESTADO KMS EXISTE nos monômios `S_μ S_ν*`: `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` satisfaz
   `2^{|β|}·ω(xy) = 2^{|α|}·ω(yx)` para todos os monômios `x` e `y = S_α S_β*`
   (`kms_nos_monomios`), que é a condição KMS em β = ln 2 com `σ_{iβ}(y) = 2^{|β|−|α|}·y`.
6. O ESPECTRO MODULAR: os fatores modulares dos monômios, `(1/2)^{|μ|−|ν|}`, são exatamente as
   potências inteiras de `λ = 1/2` (`o_espectro_modular`).

★★★★ `o_tipo_III_do_nome` junta tudo.

## Parede (o que não está tipado)

O tipo III_λ de Connes pede o fecho fraco (a álgebra de von Neumann da representação GNS), o fato
de ser fator e o invariante `S(M)`, interseção dos espectros modulares de todos os estados normais
fiéis. Nada disso está na Mathlib, e não se constrói aqui. O que está tipado é a assinatura
algébrica: KMS único em β = ln 2, espectro modular `{λⁿ}` com `λ = 1/2`, ausência de traço e de
representação finita. A unicidade do estado KMS, a positividade (que faz do funcional um estado)
e o invariante λ = 1/2 estão em `OEstadoKMSDeCuntz` (27/12, 20h19 UTC).
-/

set_option autoImplicit false

namespace TGLExt.OTipoIIIDeCuntz

open TGLExt.AMaquinaDeMiguel (cuntz cuntzAdj a_relacao_de_cuntz a_soma_de_cuntz)

/-! ## 1. A família de Cuntz -/

/-- Duas isometrias com imagens complementares: `S_b* S_c = [b = c]`, `S₀S₀* + S₁S₁* = 1`. -/
structure FamiliaDeCuntz (A : Type) [Ring A] where
  S : Bool → A
  Sa : Bool → A
  rel : ∀ b c, Sa b * S c = if b = c then 1 else 0
  soma : S false * Sa false + S true * Sa true = 1

namespace FamiliaDeCuntz

variable {A : Type} [Ring A] (F : FamiliaDeCuntz A)

theorem isometria (b : Bool) : F.Sa b * F.S b = 1 := by
  rw [F.rel]
  simp

end FamiliaDeCuntz

/-! ## 2. Sem traço, sem dimensão finita -/

/-- ★★★ SEM TRAÇO: todo funcional tracial anula o 1. -/
theorem sem_traco {A : Type} [Ring A] (F : FamiliaDeCuntz A) (τ : A →+ ℂ)
    (hτ : ∀ x y, τ (x * y) = τ (y * x)) : τ 1 = 0 := by
  have h : τ 1 = τ 1 + τ 1 := by
    conv_lhs => rw [← F.soma]
    rw [map_add, hτ (F.S false), hτ (F.S true), F.isometria, F.isometria]
  linear_combination -h

theorem nao_ha_estado_tracial {A : Type} [Ring A] (F : FamiliaDeCuntz A) :
    ¬ ∃ τ : A →+ ℂ, (∀ x y, τ (x * y) = τ (y * x)) ∧ τ 1 = 1 := by
  rintro ⟨τ, hτ, h1⟩
  have := sem_traco F τ hτ
  rw [h1] at this
  exact one_ne_zero this

/-- ★★★ SEM DIMENSÃO FINITA: num anel Dedekind-finito a família força `1 = 0`. -/
theorem sem_representacao_finita {A : Type} [Ring A] [IsDedekindFiniteMonoid A]
    (F : FamiliaDeCuntz A) : (1 : A) = 0 := by
  have h0 : F.S false * F.Sa false = 1 := mul_eq_one_comm.mp (F.isometria false)
  have h1 : F.S true * F.Sa true = 0 := by
    have h := F.soma
    rw [h0] at h
    simpa using h
  calc (1 : A) = F.Sa true * F.S true := (F.isometria true).symm
    _ = F.Sa true * F.S true * (F.Sa true * F.S true) := by rw [F.isometria, one_mul]
    _ = F.Sa true * (F.S true * F.Sa true) * F.S true := by simp only [mul_assoc]
    _ = 0 := by rw [h1, mul_zero, zero_mul]

theorem sem_matrizes (n : ℕ) (hn : 0 < n) : IsEmpty (FamiliaDeCuntz (Matrix (Fin n) (Fin n) ℂ)) :=
  ⟨fun F => by
    haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
    exact one_ne_zero (sem_representacao_finita F)⟩

/-! ## 3. Os operadores do Nome formam a família -/

/-- `S_b` como operador linear em `ℕ → ℂ`. -/
def cuntzL (b : Bool) : Module.End ℂ (ℕ → ℂ) where
  toFun := cuntz b
  map_add' f g := by
    funext m
    simp only [cuntz, Pi.add_apply]
    split_ifs <;> simp
  map_smul' c f := by
    funext m
    simp only [cuntz, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    split_ifs <;> simp

/-- `S_b*` como operador linear em `ℕ → ℂ`. -/
def cuntzAdjL (b : Bool) : Module.End ℂ (ℕ → ℂ) where
  toFun := cuntzAdj b
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- ★★ OS OPERADORES DO NOME SÃO UMA FAMÍLIA DE CUNTZ. -/
def familiaDoNome : FamiliaDeCuntz (Module.End ℂ (ℕ → ℂ)) where
  S := cuntzL
  Sa := cuntzAdjL
  rel b c := by
    apply LinearMap.ext
    intro f
    show cuntzAdj b (cuntz c f) = _
    rw [a_relacao_de_cuntz]
    by_cases h : b = c
    · subst h
      simp [TGLExt.ALuzEOZeroModular.codigo]
    · simp [h, TGLExt.ALuzEOZeroModular.codigo]
  soma := by
    apply LinearMap.ext
    intro f
    show cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f
    exact a_soma_de_cuntz f

/-! ## 4. KMS só em β = ln 2 -/

/-- ★★★ KMS SÓ EM ln 2: com `σ_{iβ}(S_b) = e^{−β}·S_b`, a condição KMS
    `ω(S_b*·σ_{iβ}(S_b)) = ω(S_b·S_b*)` nos dois geradores força `e^{−β} = 1/2` e `β = ln 2`. -/
theorem kms_so_em_log_dois {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeCuntz A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) (β : ℝ)
    (hkms : ∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) :
    Real.exp (-β) = 1 / 2 ∧ β = Real.log 2 := by
  have e : ∀ b, ω (F.S b * F.Sa b) = (Real.exp (-β) : ℂ) := by
    intro b
    rw [← hkms, mul_smul_comm, F.isometria, map_smul, h1, smul_eq_mul, mul_one]
  have h2 : (1 : ℂ) = 2 * (Real.exp (-β) : ℂ) := by
    rw [← h1, ← F.soma, map_add, e, e]
    ring
  have h3 : ((Real.exp (-β) : ℝ) : ℂ) = (1 / 2 : ℂ) := by
    linear_combination -h2 / 2
  have hr : Real.exp (-β) = 1 / 2 := Complex.ofReal_injective (by rw [h3]; norm_num)
  refine ⟨hr, ?_⟩
  have := congrArg Real.log hr
  rw [Real.log_exp, one_div, Real.log_inv] at this
  linarith

/-! ## 5. O estado KMS nos monômios `S_μ S_ν*` -/

/-- `S_ν* S_α`: `S_t` se `α = ν ++ t`; `S_t*` se `ν = α ++ t` com `t ≠ []`; `0` senão. -/
def contr : List Bool → List Bool → Option (List Bool ⊕ List Bool)
  | [], α => some (Sum.inl α)
  | b :: ν, [] => some (Sum.inr (b :: ν))
  | b :: ν, c :: α => if b = c then contr ν α else none

theorem contr_inl (ν α t : List Bool) : contr ν α = some (Sum.inl t) ↔ α = ν ++ t := by
  induction ν generalizing α with
  | nil => simp [contr]
  | cons b ν ih =>
    cases α with
    | nil => simp [contr]
    | cons c α =>
      by_cases h : b = c
      · subst h
        simp [contr, ih]
      · have h' : c ≠ b := fun e => h e.symm
        simp [contr, h, h']

theorem contr_inr (ν α t : List Bool) :
    contr ν α = some (Sum.inr t) ↔ t ≠ [] ∧ ν = α ++ t := by
  induction ν generalizing α with
  | nil =>
    constructor
    · intro h
      simp [contr] at h
    · rintro ⟨ht, he⟩
      cases t with
      | nil => exact absurd rfl ht
      | cons c t' =>
        have hl := congrArg List.length he
        simp only [List.length_append, List.length_cons, List.length_nil] at hl
        omega
  | cons b ν ih =>
    cases α with
    | nil =>
      constructor
      · intro h
        simp [contr] at h
        subst h
        simp
      · rintro ⟨_, he⟩
        simpa [contr] using he
    | cons c α =>
      by_cases h : b = c
      · subst h
        simp [contr, ih]
      · simp [contr, h]

theorem contr_none {ν α : List Bool} (h : contr ν α = none) :
    (∀ t, α ≠ ν ++ t) ∧ (∀ t, ν ≠ α ++ t) := by
  refine ⟨fun t ht => ?_, fun t ht => ?_⟩
  · have := (contr_inl ν α t).mpr ht
    rw [h] at this
    cases this
  · by_cases h0 : t = []
    · subst h0
      have := (contr_inl ν α []).mpr (by rw [ht]; simp)
      rw [h] at this
      cases this
    · have := (contr_inr ν α t).mpr ⟨h0, ht⟩
      rw [h] at this
      cases this

/-- Um monômio `S_μ S_ν*`, guardado como `(μ, ν)`. -/
abbrev Mono : Type := List Bool × List Bool

/-- O produto de monômios: `(S_μ S_ν*)(S_α S_β*)`. -/
def produto (x y : Mono) : Option Mono :=
  match contr x.2 y.1 with
  | some (Sum.inl a) => some (x.1 ++ a, y.2)
  | some (Sum.inr n) => some (x.1, y.2 ++ n)
  | none => none

/-- O funcional KMS: `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` e `ω(0) = 0`. -/
noncomputable def estadoKMS : Option Mono → ℝ
  | some (μ, ν) => if μ = ν then (2 : ℝ) ^ (-(μ.length : ℤ)) else 0
  | none => 0

theorem estadoKMS_um : estadoKMS (some ([], [])) = 1 := by
  simp [estadoKMS]

theorem pot (p q : ℕ) : (2 : ℝ) ^ p * (2 : ℝ) ^ (-(q : ℤ)) = (2 : ℝ) ^ ((p : ℤ) - q) := by
  rw [← zpow_natCast, ← zpow_add₀ two_ne_zero, sub_eq_add_neg]

theorem ite_igual {c₁ c₂ : Prop} [Decidable c₁] [Decidable c₂] {x y v w : ℝ}
    (h : c₁ ↔ c₂) (hv : c₁ → x * v = y * w) :
    x * (if c₁ then v else 0) = y * (if c₂ then w else 0) := by
  by_cases hc : c₁
  · rw [if_pos hc, if_pos (h.mp hc)]
    exact hv hc
  · rw [if_neg hc, if_neg (fun h2 => hc (h.mpr h2))]
    simp

/-- ★★★★ O ESTADO KMS EXISTE: em todos os pares de monômios, com `y = S_α S_β*`,
    `2^{|β|}·ω(x·y) = 2^{|α|}·ω(y·x)`; é `ω(x·σ_{iβ}(y)) = ω(y·x)` em β = ln 2. -/
theorem kms_nos_monomios (x y : Mono) :
    (2 : ℝ) ^ y.2.length * estadoKMS (produto x y)
      = (2 : ℝ) ^ y.1.length * estadoKMS (produto y x) := by
  obtain ⟨μ, ν⟩ := x
  obtain ⟨α, β⟩ := y
  simp only [produto]
  rcases h1 : contr ν α with _ | (a | n)
  · have hn := contr_none h1
    rcases h2 : contr β μ with _ | (m | b)
    · simp [estadoKMS]
    · obtain rfl := (contr_inl β μ m).mp h2
      simp only [estadoKMS]
      rw [if_neg (fun h => hn.2 m h.symm)]
      simp
    · obtain ⟨-, rfl⟩ := (contr_inr β μ b).mp h2
      simp only [estadoKMS]
      rw [if_neg (fun h => hn.1 b h)]
      simp
  · obtain rfl := (contr_inl ν α a).mp h1
    rcases h2 : contr β μ with _ | (m | b)
    · have hn := contr_none h2
      simp only [estadoKMS]
      rw [if_neg (fun h => hn.2 a h.symm)]
      simp
    · obtain rfl := (contr_inl β μ m).mp h2
      simp only [estadoKMS]
      apply ite_igual
      · simp [and_comm]
      · intro hc
        have hl := congrArg List.length hc
        simp only [List.length_append] at hl
        rw [pot, pot]
        congr 1
        simp only [List.length_append]
        push_cast
        omega
    · obtain ⟨-, rfl⟩ := (contr_inr β μ b).mp h2
      simp only [estadoKMS]
      apply ite_igual
      · simp
      · intro hc
        have hl := congrArg List.length hc
        simp only [List.length_append] at hl
        rw [pot, pot]
        congr 1
        simp only [List.length_append]
        push_cast
        omega
  · obtain ⟨-, rfl⟩ := (contr_inr ν α n).mp h1
    rcases h2 : contr β μ with _ | (m | b)
    · have hn := contr_none h2
      simp only [estadoKMS]
      rw [if_neg (fun h => hn.1 n h)]
      simp
    · obtain rfl := (contr_inl β μ m).mp h2
      simp only [estadoKMS]
      apply ite_igual
      · simp
      · intro hc
        have hl := congrArg List.length hc
        simp only [List.length_append] at hl
        rw [pot, pot]
        congr 1
        simp only [List.length_append]
        push_cast
        omega
    · obtain ⟨hb, rfl⟩ := (contr_inr β μ b).mp h2
      simp only [estadoKMS]
      have e1 : ¬ μ = μ ++ b ++ n := by
        intro h
        have hl := congrArg List.length h
        simp only [List.length_append] at hl
        cases b with
        | nil => exact hb rfl
        | cons c b' =>
          simp only [List.length_cons] at hl
          omega
      have e2 : ¬ α = α ++ n ++ b := by
        intro h
        have hl := congrArg List.length h
        simp only [List.length_append] at hl
        cases b with
        | nil => exact hb rfl
        | cons c b' =>
          simp only [List.length_cons] at hl
          omega
      rw [if_neg e1, if_neg e2]
      simp

/-! ## 6. O espectro modular -/

/-- ★★★ O ESPECTRO MODULAR: os fatores `(1/2)^{|μ|−|ν|}` dos monômios são exatamente as potências
    inteiras de `λ = 1/2`. -/
theorem o_espectro_modular :
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) := by
  ext r
  constructor
  · rintro ⟨m, rfl⟩
    exact ⟨_, rfl⟩
  · rintro ⟨k, rfl⟩
    rcases Int.natAbs_eq k with h | h
    · refine ⟨(List.replicate k.natAbs false, []), ?_⟩
      dsimp only
      conv_rhs => rw [h]
      simp
    · refine ⟨([], List.replicate k.natAbs false), ?_⟩
      dsimp only
      conv_rhs => rw [h]
      simp

/-! ## 7. O tipo III do Nome, no que cabe -/

/-- ★★★★ O TIPO III DO NOME, NO QUE CABE.
    (i) os operadores do Nome são uma família de Cuntz;
    (ii) não há traço nela (todo funcional tracial anula o 1), nem representação em matrizes;
    (iii) a condição KMS nos geradores só vale em β = ln 2;
    (iv) o funcional `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` tem `ω(1) = 1` e é KMS em todos os monômios;
    (v) o espectro modular é `{(1/2)ᵏ : k ∈ ℤ}`: `λ = e^{−ln 2} = 1/2`. -/
theorem o_tipo_III_do_nome :
    Nonempty (FamiliaDeCuntz (Module.End ℂ (ℕ → ℂ))) ∧
    (∀ τ : Module.End ℂ (ℕ → ℂ) →+ ℂ, (∀ x y, τ (x * y) = τ (y * x)) → τ 1 = 0) ∧
    (∀ n : ℕ, 0 < n → IsEmpty (FamiliaDeCuntz (Matrix (Fin n) (Fin n) ℂ))) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : FamiliaDeCuntz A) (ω : A →ₗ[ℂ] ℂ) (β : ℝ),
        ω 1 = 1 → (∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) →
        β = Real.log 2) ∧
    estadoKMS (some ([], [])) = 1 ∧
    (∀ x y : Mono, (2 : ℝ) ^ y.2.length * estadoKMS (produto x y)
      = (2 : ℝ) ^ y.1.length * estadoKMS (produto y x)) ∧
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) :=
  ⟨⟨familiaDoNome⟩, fun τ hτ => sem_traco familiaDoNome τ hτ, sem_matrizes,
    by
      intro A _ _ F ω β h1 hk
      exact (kms_so_em_log_dois F ω h1 β hk).2,
    estadoKMS_um, kms_nos_monomios,
    o_espectro_modular⟩

end TGLExt.OTipoIIIDeCuntz
