import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Order
import Mathlib.Algebra.Star.BigOperators
import TGLExt.OTipoIIIDeCuntz

/-!
# O estado KMS do Nome: único, positivo, e o invariante λ = 1/2

Pedido do operador (27/12/2026, 20h19 UTC): «prossiga com tudo que ainda falta». Em
`OTipoIIIDeCuntz` ficou construído o funcional `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` e a condição KMS em
β = ln 2 em todos os monômios. Faltavam a unicidade, a positividade (que faz de ω um estado) e o
invariante λ. Aqui se fecham os três; a classificação de Connes fica como parede, dita em teorema
onde cabe.

## O que se prova

1. ★★★ `o_estado_kms_e_unico`: todo funcional nos monômios com `φ(0) = 0`, `φ(1) = 1` e a condição
   KMS em β = ln 2 é o `estadoKMS`. A prova usa só a condição KMS: com `x = 1` ela dá a invariância
   de calibre (`φ(S_a) = 0` e `φ(S_n*) = 0` para palavras não vazias), e com `x = S_μ`, `y = S_ν*`
   ela reduz todo monômio ao 1.
2. ★★★★ `o_estado_kms_e_positivo`: para toda combinação `a = Σ cᵢ S_{μᵢ} S_{νᵢ}*` com coeficientes
   complexos, `ω(a* a) = Σᵢⱼ c̄ᵢ cⱼ ω((S_{μᵢ}S_{νᵢ}*)*(S_{μⱼ}S_{νⱼ}*)) ≥ 0`. A prova é uma GNS
   concreta em palavras finitas: o monômio age numa palavra trocando o prefixo ν por μ (`age`);
   `ω(xᵢ* xⱼ)` é a média, sobre todas as palavras de comprimento N, do produto interno de
   `xᵢ·w` com `xⱼ·w` (`partilha`, `kms_e_media`); e para cada palavra a forma `Σ c̄ᵢ cⱼ⟨xᵢw, xⱼw⟩`
   é a norma ao quadrado de `Σ cᵢ xᵢ w` (`forma_de_gram`).
3. ★★★ `o_invariante_lambda`: o único `λ < 1` cujas potências inteiras dão o espectro
   modular `{(1/2)ᵏ}` é `λ = 1/2`.
4. ★★ `o_estado_kms_nao_e_traco`: `ω(S₀S₀*) = 1/2` e `ω(S₀*S₀) = 1`.

★★★★ `o_estado_kms_de_cuntz` junta tudo.

## Parede (o que não está tipado)

A classificação III_λ de Connes, `S(M) = {λⁿ} ∪ {0}`, pede o fecho fraco da representação GNS
(a álgebra de von Neumann), o fato de ser fator e a interseção dos espectros modulares de todos
os estados normais fiéis. A Mathlib não tem álgebras de von Neumann com teoria modular, e isso não
se constrói aqui. Tipado está o que a classificação lê: o estado KMS existe, é único e é
positivo; não é traço; seu espectro modular é `{λᵏ}` e determina `λ = 1/2`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OEstadoKMSDeCuntz

open TGLExt.OTipoIIIDeCuntz
open scoped ComplexOrder
open Classical

/-! ## 1. A condição KMS e a unicidade -/

/-- A condição KMS em β = ln 2 nos monômios. -/
def KMS (φ : Option Mono → ℝ) : Prop :=
  ∀ x y : Mono, (2 : ℝ) ^ y.2.length * φ (produto x y) = (2 : ℝ) ^ y.1.length * φ (produto y x)

theorem estadoKMS_e_KMS : KMS estadoKMS := kms_nos_monomios

theorem produto_de_inl {ν μ α β a : List Bool} (h : contr μ α = some (Sum.inl a)) :
    produto (ν, μ) (α, β) = some (ν ++ a, β) := by
  simp [produto, h]

theorem produto_de_inr {ν μ α β k : List Bool} (h : contr μ α = some (Sum.inr k)) :
    produto (ν, μ) (α, β) = some (ν, β ++ k) := by
  simp [produto, h]

theorem produto_de_none {ν μ α β : List Bool} (h : contr μ α = none) :
    produto (ν, μ) (α, β) = none := by
  simp [produto, h]

theorem produto_um_esq (y : Mono) : produto ([], []) y = some y := by
  obtain ⟨α, β⟩ := y
  simp [produto, contr]

theorem produto_um_dir (x : Mono) : produto x ([], []) = some x := by
  obtain ⟨μ, ν⟩ := x
  cases ν <;> simp [produto, contr]

theorem produto_monomio (μ ν : List Bool) : produto (μ, []) ([], ν) = some (μ, ν) := by
  simp [produto, contr]

theorem dois_pow_ne_um {a : List Bool} (ha : a ≠ []) : (2 : ℝ) ^ a.length ≠ 1 := by
  cases a with
  | nil => exact absurd rfl ha
  | cons _ _ =>
    simp only [List.length_cons]
    exact (one_lt_pow₀ (by norm_num : (1 : ℝ) < 2) (Nat.succ_ne_zero _)).ne'

/-- Invariância de calibre à esquerda: `φ(S_a) = 0` para `a ≠ []`. -/
theorem calibre_esq (φ : Option Mono → ℝ) (hk : KMS φ) {a : List Bool} (ha : a ≠ []) :
    φ (some (a, [])) = 0 := by
  have h := hk ([], []) (a, [])
  rw [produto_um_esq, produto_um_dir] at h
  simp only [List.length_nil, pow_zero, one_mul] at h
  have h' : ((2 : ℝ) ^ a.length - 1) * φ (some (a, [])) = 0 := by linarith
  exact (mul_eq_zero.mp h').resolve_left (sub_ne_zero.mpr (dois_pow_ne_um ha))

/-- Invariância de calibre à direita: `φ(S_n*) = 0` para `n ≠ []`. -/
theorem calibre_dir (φ : Option Mono → ℝ) (hk : KMS φ) {n : List Bool} (hn : n ≠ []) :
    φ (some ([], n)) = 0 := by
  have h := hk ([], []) ([], n)
  rw [produto_um_esq, produto_um_dir] at h
  simp only [List.length_nil, pow_zero, one_mul] at h
  have h' : ((2 : ℝ) ^ n.length - 1) * φ (some ([], n)) = 0 := by linarith
  exact (mul_eq_zero.mp h').resolve_left (sub_ne_zero.mpr (dois_pow_ne_um hn))

theorem nao_prefixo_proprio {ν a : List Bool} (ha : a ≠ []) : ν ++ a ≠ ν := by
  intro h
  have hl := congrArg List.length h
  simp only [List.length_append] at hl
  cases a with
  | nil => exact ha rfl
  | cons c a' =>
    simp only [List.length_cons] at hl
    omega

/-- ★★★ O ESTADO KMS É ÚNICO. -/
theorem o_estado_kms_e_unico (φ : Option Mono → ℝ) (h0 : φ none = 0)
    (h1 : φ (some ([], [])) = 1) (hk : KMS φ) : φ = estadoKMS := by
  funext o
  rcases o with _ | ⟨μ, ν⟩
  · simp [estadoKMS, h0]
  · have key := hk (μ, []) ([], ν)
    rw [produto_monomio] at key
    simp only [List.length_nil, pow_zero, one_mul] at key
    have hp : (2 : ℝ) ^ ν.length ≠ 0 := by positivity
    rcases h : contr ν μ with _ | (a | n)
    · rw [produto_de_none h, h0] at key
      have hne : μ ≠ ν := fun hmn => (contr_none h).1 [] (by rw [hmn, List.append_nil])
      show φ (some (μ, ν)) = if μ = ν then (2 : ℝ) ^ (-(μ.length : ℤ)) else 0
      rw [if_neg hne]
      exact (mul_eq_zero.mp key).resolve_left hp
    · obtain rfl := (contr_inl ν μ a).mp h
      rw [produto_de_inl h, List.nil_append] at key
      by_cases ha : a = []
      · subst ha
        rw [h1] at key
        simp only [List.append_nil] at key ⊢
        show φ (some (ν, ν)) = if ν = ν then (2 : ℝ) ^ (-(ν.length : ℤ)) else 0
        rw [if_pos rfl, zpow_neg, zpow_natCast]
        exact eq_inv_of_mul_eq_one_right key
      · rw [calibre_esq φ hk ha] at key
        show φ (some (ν ++ a, ν)) = if ν ++ a = ν then (2 : ℝ) ^ (-((ν ++ a).length : ℤ)) else 0
        rw [if_neg (nao_prefixo_proprio (ν := ν) ha)]
        exact (mul_eq_zero.mp key).resolve_left hp
    · obtain ⟨hn, rfl⟩ := (contr_inr ν μ n).mp h
      rw [produto_de_inr h, List.nil_append, calibre_dir φ hk hn] at key
      show φ (some (μ, μ ++ n)) = if μ = μ ++ n then (2 : ℝ) ^ (-(μ.length : ℤ)) else 0
      rw [if_neg (fun e => nao_prefixo_proprio hn e.symm)]
      exact (mul_eq_zero.mp key).resolve_left hp

/-! ## 2. A positividade: uma GNS concreta em palavras finitas -/

/-- A média de `F` sobre todas as palavras de comprimento `N`. -/
def media {K : Type} [Field K] : ℕ → (List Bool → K) → K
  | 0, F => F []
  | N + 1, F => (media N (fun w => F (false :: w)) + media N (fun w => F (true :: w))) / 2

section Media

variable {K : Type} [Field K] [CharZero K]

theorem media_const (N : ℕ) (c : K) : media N (fun _ => c) = c := by
  induction N with
  | zero => rfl
  | succ N ih =>
    simp only [media, ih]
    ring

theorem media_add (N : ℕ) (F G : List Bool → K) :
    media N (fun w => F w + G w) = media N F + media N G := by
  induction N generalizing F G with
  | zero => rfl
  | succ N ih =>
    simp only [media, ih]
    ring

theorem media_mul (N : ℕ) (c : K) (F : List Bool → K) :
    media N (fun w => c * F w) = c * media N F := by
  induction N generalizing F with
  | zero => rfl
  | succ N ih =>
    simp only [media, ih]
    ring

theorem media_sum {ι : Type} (s : Finset ι) (N : ℕ) (F : ι → List Bool → K) :
    media N (fun w => ∑ i ∈ s, F i w) = ∑ i ∈ s, media N (F i) := by
  induction N generalizing F with
  | zero => rfl
  | succ N ih =>
    simp only [media, ih]
    rw [← Finset.sum_add_distrib, Finset.sum_div]

end Media

theorem media_nonneg (N : ℕ) (F : List Bool → ℝ) (h : ∀ w, 0 ≤ F w) : 0 ≤ media N F := by
  induction N generalizing F with
  | zero => exact h []
  | succ N ih =>
    simp only [media]
    exact div_nonneg (add_nonneg (ih _ fun w => h _) (ih _ fun w => h _)) (by norm_num)

theorem media_ofReal (N : ℕ) (F : List Bool → ℝ) :
    media N (fun w => ((F w : ℝ) : ℂ)) = ((media N F : ℝ) : ℂ) := by
  induction N generalizing F with
  | zero => rfl
  | succ N ih =>
    simp only [media, ih, Complex.ofReal_div, Complex.ofReal_add, Complex.ofReal_ofNat]

/-- Uma fração `2^{−|p|}` das palavras de comprimento `N ≥ |p|` começa por `p`. -/
theorem media_prefixo (N : ℕ) (p : List Bool) (h : p.length ≤ N) :
    media N (fun w => if p <+: w then (1 : ℝ) else 0) = ((2 : ℝ) ^ p.length)⁻¹ := by
  induction N generalizing p with
  | zero =>
    cases p with
    | nil => simp [media]
    | cons b p =>
      simp only [List.length_cons] at h
      omega
  | succ N ih =>
    cases p with
    | nil => simp [media_const]
    | cons b p =>
      have h' : p.length ≤ N := by
        simp only [List.length_cons] at h
        omega
      cases b <;> simp [media, List.cons_prefix_cons, media_const, ih p h'] <;> ring

/-- A ação de `S_μ S_ν*` numa palavra finita: troca o prefixo `ν` por `μ` (ou zera). -/
def age (m : Mono) (w : List Bool) : Option (List Bool) :=
  match contr m.2 w with
  | some (Sum.inl t) => some (m.1 ++ t)
  | _ => none

theorem age_par {μ ν w u : List Bool} : age (μ, ν) w = some u ↔ ∃ t, w = ν ++ t ∧ u = μ ++ t := by
  constructor
  · intro h
    unfold age at h
    rcases hc : contr ν w with _ | (t | t)
    · simp [hc] at h
    · obtain rfl := (contr_inl ν w t).mp hc
      simp only [hc] at h
      exact ⟨t, rfl, by simpa using h.symm⟩
    · simp [hc] at h
  · rintro ⟨t, rfl, rfl⟩
    have hc := (contr_inl ν (ν ++ t) t).mpr rfl
    unfold age
    simp only [hc]

theorem contr_de_append {μ α t1 t2 : List Bool} (h : μ ++ t1 = α ++ t2) : contr μ α ≠ none := by
  induction μ generalizing α with
  | nil => simp [contr]
  | cons b μ ih =>
    cases α with
    | nil => simp [contr]
    | cons c α =>
      simp only [List.cons_append, List.cons.injEq] at h
      obtain ⟨rfl, h⟩ := h
      simpa [contr] using ih h

/-- Onde `ω(xᵢ* xⱼ)` mede: o produto `xᵢ* xⱼ` é diagonal e a palavra começa pelo seu índice. -/
def diag : Option Mono → List Bool → Prop
  | some (x, y), w => x = y ∧ y <+: w
  | none, _ => False

/-- ★★★ A PARTILHA: `xᵢ·w = xⱼ·w ≠ 0` exatamente quando `xᵢ* xⱼ` é diagonal e mede `w`. -/
theorem partilha (μ ν α β w : List Bool) :
    (age (μ, ν) w = age (α, β) w ∧ age (μ, ν) w ≠ none) ↔ diag (produto (ν, μ) (α, β)) w := by
  rcases hc : contr μ α with _ | (a | k)
  · rw [produto_de_none hc]
    simp only [diag, iff_false, not_and]
    intro he hn
    obtain ⟨u, hu⟩ : ∃ u, age (μ, ν) w = some u := by
      cases h : age (μ, ν) w with
      | none => exact absurd h hn
      | some u => exact ⟨u, rfl⟩
    have hu' : age (α, β) w = some u := by
      rw [← he]
      exact hu
    obtain ⟨t1, -, rfl⟩ := age_par.mp hu
    obtain ⟨t2, -, h2⟩ := age_par.mp hu'
    exact contr_de_append h2 hc
  · obtain rfl := (contr_inl μ α a).mp hc
    rw [produto_de_inl hc]
    simp only [diag]
    constructor
    · rintro ⟨he, hn⟩
      obtain ⟨u, hu⟩ : ∃ u, age (μ, ν) w = some u := by
        cases h : age (μ, ν) w with
        | none => exact absurd h hn
        | some u => exact ⟨u, rfl⟩
      have hu' : age (μ ++ a, β) w = some u := by
        rw [← he]
        exact hu
      obtain ⟨t1, rfl, rfl⟩ := age_par.mp hu
      obtain ⟨t2, hw2, h2⟩ := age_par.mp hu'
      have h3' : μ ++ t1 = μ ++ (a ++ t2) := by
        rw [← List.append_assoc]
        exact h2
      have h3 : t1 = a ++ t2 := List.append_cancel_left h3'
      subst h3
      have h4' : ν ++ a ++ t2 = β ++ t2 := by
        rw [List.append_assoc]
        exact hw2
      have h4 : ν ++ a = β := List.append_cancel_right h4'
      exact ⟨h4, t2, hw2.symm⟩
    · rintro ⟨rfl, t, rfl⟩
      have e1 : age (μ, ν) (ν ++ a ++ t) = some (μ ++ (a ++ t)) :=
        age_par.mpr ⟨a ++ t, List.append_assoc _ _ _, rfl⟩
      have e2 : age (μ ++ a, ν ++ a) (ν ++ a ++ t) = some (μ ++ a ++ t) :=
        age_par.mpr ⟨t, rfl, rfl⟩
      rw [e1, e2, List.append_assoc]
      exact ⟨rfl, Option.some_ne_none _⟩
  · obtain ⟨-, rfl⟩ := (contr_inr μ α k).mp hc
    rw [produto_de_inr hc]
    simp only [diag]
    constructor
    · rintro ⟨he, hn⟩
      obtain ⟨u, hu⟩ : ∃ u, age (α ++ k, ν) w = some u := by
        cases h : age (α ++ k, ν) w with
        | none => exact absurd h hn
        | some u => exact ⟨u, rfl⟩
      have hu' : age (α, β) w = some u := by
        rw [← he]
        exact hu
      obtain ⟨t1, rfl, rfl⟩ := age_par.mp hu
      obtain ⟨t2, hw2, h2⟩ := age_par.mp hu'
      have h3' : α ++ (k ++ t1) = α ++ t2 := by
        rw [← List.append_assoc]
        exact h2
      have h3 : k ++ t1 = t2 := List.append_cancel_left h3'
      subst h3
      have h4' : ν ++ t1 = β ++ k ++ t1 := by
        rw [List.append_assoc]
        exact hw2
      have h4 : ν = β ++ k := List.append_cancel_right h4'
      refine ⟨h4, t1, ?_⟩
      rw [h4]
    · rintro ⟨rfl, t, rfl⟩
      have e1 : age (α ++ k, β ++ k) (β ++ k ++ t) = some (α ++ k ++ t) :=
        age_par.mpr ⟨t, rfl, rfl⟩
      have e2 : age (α, β) (β ++ k ++ t) = some (α ++ (k ++ t)) :=
        age_par.mpr ⟨k ++ t, List.append_assoc _ _ _, rfl⟩
      rw [e1, e2, List.append_assoc]
      exact ⟨rfl, Option.some_ne_none _⟩

theorem media_diag (N : ℕ) (o : Option Mono) (h : ∀ x y, o = some (x, y) → y.length ≤ N) :
    media N (fun w => if diag o w then (1 : ℝ) else 0) = estadoKMS o := by
  rcases o with _ | ⟨x, y⟩
  · simp [diag, estadoKMS, media_const]
  · by_cases hxy : x = y
    · subst hxy
      have e : (fun w => if diag (some (x, x)) w then (1 : ℝ) else 0)
          = fun w => if x <+: w then 1 else 0 := by
        funext w
        simp [diag]
      rw [e, media_prefixo N x (h x x rfl)]
      simp [estadoKMS, zpow_neg, zpow_natCast]
    · have e : (fun w => if diag (some (x, y)) w then (1 : ℝ) else 0) = fun _ => 0 := by
        funext w
        simp [diag, hxy]
      rw [e, media_const]
      simp [estadoKMS, hxy]

theorem comprimento_do_produto (μ ν α β x y : List Bool)
    (hp : produto (ν, μ) (α, β) = some (x, y)) : y.length ≤ μ.length + β.length := by
  rcases hc : contr μ α with _ | (a | k)
  · rw [produto_de_none hc] at hp
    simp at hp
  · rw [produto_de_inl hc] at hp
    simp only [Option.some.injEq, Prod.mk.injEq] at hp
    rw [← hp.2]
    omega
  · obtain ⟨-, rfl⟩ := (contr_inr μ α k).mp hc
    rw [produto_de_inr hc] at hp
    simp only [Option.some.injEq, Prod.mk.injEq] at hp
    rw [← hp.2]
    simp only [List.length_append]
    omega

/-- O núcleo da GNS: `⟨xᵢ·w, xⱼ·w⟩ ∈ {0, 1}`. -/
def nucleo (x y : Mono) (w : List Bool) : ℝ :=
  if age x w = age y w ∧ age x w ≠ none then 1 else 0

/-- ★★★ `ω(xᵢ* xⱼ)` é a média do núcleo sobre as palavras de comprimento N. -/
theorem kms_e_media (x y : Mono) (N : ℕ) (hN : x.1.length + y.2.length ≤ N) :
    estadoKMS (produto (x.2, x.1) y) = media N (nucleo x y) := by
  obtain ⟨μ, ν⟩ := x
  obtain ⟨α, β⟩ := y
  have hN' : μ.length + β.length ≤ N := hN
  have e : nucleo (μ, ν) (α, β) = fun w => if diag (produto (ν, μ) (α, β)) w then 1 else 0 := by
    funext w
    unfold nucleo
    by_cases hP : age (μ, ν) w = age (α, β) w ∧ age (μ, ν) w ≠ none
    · rw [if_pos hP, if_pos ((partilha μ ν α β w).mp hP)]
    · rw [if_neg hP, if_neg (fun h => hP ((partilha μ ν α β w).mpr h))]
  rw [e]
  refine (media_diag N _ fun x' y' hp => ?_).symm
  have := comprimento_do_produto μ ν α β x' y' hp
  omega

/-- O vetor de uma classe: a soma dos coeficientes que levam a palavra ao mesmo lugar. -/
def fibra {n : ℕ} (A : Fin n → Option (List Bool)) (c : Fin n → ℂ) (v : Option (List Bool)) : ℂ :=
  ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j

/-- ★★★ A FORMA DE GRAM: `Σ c̄ᵢ cⱼ [Aᵢ = Aⱼ ≠ 0] = Σ_v |Σ_{Aᵢ = v} cᵢ|² ≥ 0`. -/
theorem forma_de_gram {n : ℕ} (A : Fin n → Option (List Bool)) (c : Fin n → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j
      * (((if A i = A j ∧ A i ≠ none then (1 : ℝ) else 0) : ℝ) : ℂ) := by
  classical
  have h1 : ∀ i, ∑ j, star (c i) * c j
      * (((if A i = A j ∧ A i ≠ none then (1 : ℝ) else 0) : ℝ) : ℂ)
      = if A i ≠ none then star (c i) * fibra A c (A i) else 0 := by
    intro i
    by_cases hi : A i = none
    · simp [hi]
    · rw [if_pos (show A i ≠ none from hi)]
      simp only [fibra, Finset.sum_filter, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hj : A j = A i
      · rw [if_pos (show A i = A j ∧ A i ≠ none from ⟨hj.symm, hi⟩), Complex.ofReal_one, mul_one,
          if_pos hj]
      · rw [if_neg (show ¬ (A i = A j ∧ A i ≠ none) from fun h => hj h.1.symm),
          Complex.ofReal_zero, mul_zero, if_neg hj, mul_zero]
  rw [Finset.sum_congr rfl fun i _ => h1 i]
  rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (g := A) (t := Finset.univ.image A)
    (fun i _ => Finset.mem_image_of_mem A (Finset.mem_univ i))]
  refine Finset.sum_nonneg fun v _ => ?_
  have h2 : ∑ i ∈ Finset.univ.filter (fun i => A i = v),
      (if A i ≠ none then star (c i) * fibra A c (A i) else 0)
      = if v ≠ none then star (fibra A c v) * fibra A c v else 0 := by
    by_cases hv : v = none
    · rw [if_neg (show ¬ (v ≠ none) from not_not.mpr hv)]
      refine Finset.sum_eq_zero fun i hi => ?_
      rw [(Finset.mem_filter.mp hi).2, if_neg (show ¬ (v ≠ none) from not_not.mpr hv)]
    · rw [if_pos (show v ≠ none from hv)]
      rw [show fibra A c v = ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j from rfl, star_sum,
        Finset.sum_mul]
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [(Finset.mem_filter.mp hi).2, if_pos (show v ≠ none from hv)]
      rfl
  rw [h2]
  split_ifs
  · exact star_mul_self_nonneg _
  · exact le_refl 0

theorem eh_real {z : ℂ} (h : 0 ≤ z) : z = ((z.re : ℝ) : ℂ) := by
  obtain ⟨-, him⟩ := Complex.le_def.mp h
  apply Complex.ext
  · exact (Complex.ofReal_re _).symm
  · rw [Complex.ofReal_im]
    exact him.symm.trans Complex.zero_im

/-- A forma quadrática `Σ c̄ᵢ cⱼ ⟨xᵢ·w, xⱼ·w⟩` numa palavra. -/
noncomputable def quadratica {n : ℕ} (m : Fin n → Mono) (c : Fin n → ℂ) : List Bool → ℂ :=
  fun w => ∑ i, ∑ j, star (c i) * c j * ((nucleo (m i) (m j) w : ℝ) : ℂ)

/-- ★★★★ O ESTADO KMS É POSITIVO: `ω(a* a) ≥ 0` para toda `a = Σ cᵢ S_{μᵢ} S_{νᵢ}*`. -/
theorem o_estado_kms_e_positivo {n : ℕ} (m : Fin n → Mono) (c : Fin n → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ) := by
  obtain ⟨N, hle⟩ : ∃ N, ∀ i, (m i).1.length + (m i).2.length ≤ N :=
    ⟨∑ i, ((m i).1.length + (m i).2.length), fun i =>
      Finset.single_le_sum (f := fun i => (m i).1.length + (m i).2.length)
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)⟩
  have key : ∀ i j, ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ)
      = media (N + N) (fun w => ((nucleo (m i) (m j) w : ℝ) : ℂ)) := by
    intro i j
    have hi := hle i
    have hj := hle j
    rw [kms_e_media (m i) (m j) (N + N) (by omega), media_ofReal]
  have hsum : media (N + N) (quadratica m c)
      = ∑ i, ∑ j, star (c i) * c j * ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ) := by
    simp only [key]
    show media (N + N)
        (fun w => ∑ i, ∑ j, star (c i) * c j * ((nucleo (m i) (m j) w : ℝ) : ℂ)) = _
    simp only [media_sum, media_mul]
  rw [← hsum]
  have hS : ∀ w, 0 ≤ quadratica m c w := fun w => forma_de_gram (fun i => age (m i) w) c
  have e : quadratica m c = fun w => (((quadratica m c w).re : ℝ) : ℂ) :=
    funext fun w => eh_real (hS w)
  rw [e, media_ofReal]
  exact Complex.zero_le_real.mpr (media_nonneg _ _ fun w => (Complex.le_def.mp (hS w)).1)

/-! ## 3. O invariante λ e a falta de traço -/

/-- ★★★ O INVARIANTE λ: o único `λ < 1` com `{λᵏ : k ∈ ℤ} = {(1/2)ᵏ : k ∈ ℤ}` é `λ = 1/2`. -/
theorem o_invariante_lambda (μ : ℝ) (h1 : μ < 1)
    (h : Set.range (fun k : ℤ => μ ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k)) :
    μ = 1 / 2 := by
  have hm : (1 / 2 : ℝ) ∈ Set.range (fun k : ℤ => μ ^ k) := by
    rw [h]
    exact ⟨1, zpow_one _⟩
  have hn : μ ∈ Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k) := by
    rw [← h]
    exact ⟨1, zpow_one _⟩
  obtain ⟨a, ha⟩ := hm
  obtain ⟨b, hb⟩ := hn
  have ha' : μ ^ a = 1 / 2 := ha
  have hb' : (1 / 2 : ℝ) ^ b = μ := hb
  have e : (1 / 2 : ℝ) ^ (b * a) = (1 / 2 : ℝ) ^ (1 : ℤ) := by
    rw [zpow_mul, hb', ha', zpow_one]
  have hba : b * a = 1 := zpow_right_injective₀ (by norm_num) (by norm_num) e
  rcases Int.eq_one_or_neg_one_of_mul_eq_one hba with h' | h'
  · rw [← hb', h', zpow_one]
  · rw [h'] at hb'
    norm_num at hb'
    linarith

/-- ★★ O ESTADO KMS NÃO É TRAÇO: `ω(S₀S₀*) = 1/2 ≠ 1 = ω(S₀*S₀)`. -/
theorem o_estado_kms_nao_e_traco :
    estadoKMS (produto ([false], []) ([], [false])) = 1 / 2 ∧
    estadoKMS (produto ([], [false]) ([false], [])) = 1 := by
  constructor
  · simp [produto, contr, estadoKMS]
  · simp [produto, contr, estadoKMS]

/-- ★★★★ O ESTADO KMS DO NOME.
    (i) existe: é KMS em β = ln 2 em todos os monômios, com ω(1) = 1;
    (ii) é único com essas propriedades;
    (iii) é positivo: ω(a* a) ≥ 0 para toda combinação complexa de monômios;
    (iv) não é traço;
    (v) o espectro modular é {(1/2)ᵏ} e determina λ = 1/2. -/
theorem o_estado_kms_de_cuntz :
    KMS estadoKMS ∧ estadoKMS (some ([], [])) = 1 ∧ estadoKMS none = 0 ∧
    (∀ φ : Option Mono → ℝ, φ none = 0 → φ (some ([], [])) = 1 → KMS φ → φ = estadoKMS) ∧
    (∀ (n : ℕ) (m : Fin n → Mono) (c : Fin n → ℂ),
      0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estadoKMS (produto ((m i).2, (m i).1) (m j)) : ℝ) : ℂ)) ∧
    estadoKMS (produto ([false], []) ([], [false]))
      ≠ estadoKMS (produto ([], [false]) ([false], [])) ∧
    Set.range (fun m : Mono => ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length))
      = Set.range (fun k : ℤ => ((1 : ℝ) / 2) ^ k) ∧
    (∀ μ : ℝ, 0 < μ → μ < 1 →
      Set.range (fun k : ℤ => μ ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k) → μ = 1 / 2) := by
  refine ⟨estadoKMS_e_KMS, estadoKMS_um, rfl, o_estado_kms_e_unico,
    fun _ m c => o_estado_kms_e_positivo m c, ?_, o_espectro_modular,
    fun μ _ h1 h => o_invariante_lambda μ h1 h⟩
  rw [o_estado_kms_nao_e_traco.1, o_estado_kms_nao_e_traco.2]
  norm_num

end TGLExt.OEstadoKMSDeCuntz
