import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Algebra.BigOperators.Field

/-!
# Os multiplicadores de Legendre: o estado de Gibbs, a entropia máxima e o sinal de cada carga

Leitura [ONTO]: os multiplicadores de uma fórmula, que dão a coordenada de Lagrange, viriam da
decoerência; a passagem das médias aos multiplicadores é a transformada de Legendre.
Leitura [INPUT]: as cargas `H k` são funções reais num conjunto finito de configurações; o estado de
Gibbs de multiplicadores `μ` é `gibbs H μ x = exp(−Σₖ μₖ·Hₖ(x)) / Z(μ)`. (`λ` é palavra reservada do
Lean 4; os multiplicadores chamam-se `μ`, como na Lagrangiana da TGL.)

Este módulo é só a matemática da Legendre, sem dinâmica; a dinâmica que leva ao Gibbs está em
`TGLExt.ADecoerenciaDeDavies`.

**1. O Gibbs é o máximo da entropia (Jaynes).** Para todo estado `q` (pesos não negativos de soma 1)
e todo `μ`:

* ★★★ `a_desigualdade_de_gibbs`: `S(q) ≤ log Z(μ) + Σₖ μₖ·⟨Hₖ⟩_q`;
* ★★ `a_entropia_do_gibbs`: no próprio Gibbs vale a igualdade, `S(gibbs μ) = log Z(μ) + Σₖ μₖ·⟨Hₖ⟩_μ`;
* ★★★ `o_gibbs_maximiza_a_entropia`: entre os estados com as mesmas médias `⟨Hₖ⟩` do Gibbs, o Gibbs
  tem a maior entropia. Os `μₖ` são exatamente os multiplicadores de Lagrange desse vínculo;
* ★★★ `a_energia_livre_e_a_legendre_da_entropia`: `log Z(μ)` é o máximo de `S(q) − Σₖ μₖ·⟨Hₖ⟩_q`,
  atingido no Gibbs;
* ★★★ `a_entropia_e_a_legendre_da_energia_livre`: `S(gibbs μ)` é o mínimo, sobre todo `μ'`, de
  `log Z(μ') + Σₖ μ'ₖ·⟨Hₖ⟩_μ`, atingido em `μ' = μ`. As duas juntas são a dualidade de Legendre
  entre `log Z` (função dos multiplicadores) e a entropia (função das médias).

**2. O multiplicador é a derivada da entropia na média.** Ao longo de qualquer reta de multiplicadores
`μ + t·v`:

* ★★★★ `a_relacao_de_gibbs`: `dS/dt = Σₖ (μₖ + t·vₖ)·d⟨Hₖ⟩/dt`, isto é `dS = Σₖ μₖ·d⟨Hₖ⟩`. Cada
  multiplicador é a derivada parcial da entropia na média da sua carga: o conjugado de Legendre.

**3. O sinal do multiplicador, numa carga só.** Com uma carga `H` não constante:

* ★★★ `a_media_cai_com_o_multiplicador`: `d⟨H⟩/dμ = −Var_μ(H) < 0`;
* ★★★★ `o_multiplicador_e_a_razao`: `(dS/dμ) / (d⟨H⟩/dμ) = μ`;
* ★★★★ `positivo_sse_a_media_fica_abaixo_da_uniforme`: `0 < μ ⇔ ⟨H⟩_μ < ⟨H⟩_0`, a média de
  temperatura infinita (o estado uniforme). O multiplicador é positivo exatamente quando a entropia
  cresce com a carga, e isso é a média do estado ficar abaixo da média uniforme.

**4. Uma letra (dois níveis).** Carga `1` no `true` e `0` no `false`:

* ★★ `a_letra_e_um_gibbs`: a média do Gibbs é `1/(1 + e^μ)`;
* ★★★ `o_multiplicador_e_a_derivada_da_entropia_binaria`: `μ = log(1−u) − log u = h′(u)`, com `h`
  a entropia binária e `u` a média (`multiplicadorDaMedia`);
* ★★★ `a_media_do_multiplicador` e `o_multiplicador_da_media`: as duas passagens são inversas;
* ★★★★ `positivo_sse_abaixo_do_meio`: `0 < μ ⇔ u < ½`;
* ★★★★ `distintos_sse_medias_distintas`: multiplicadores distintos ⇔ médias distintas. Os
  multiplicadores não carregam nada além das médias do estado: a Legendre é uma bijeção.

`AFronteira` não é tocada aqui. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OsMultiplicadoresDeLegendre

open Real Finset Filter Topology

/-! ## 0. O estado de Gibbs de multiplicadores `μ` -/

section Gibbs

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- O expoente `Σₖ μₖ·Hₖ(x)` (a Lagrangiana linear nas cargas). -/
def expoente (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) : ℝ := ∑ k, μ k * H k x

/-- O peso de Boltzmann `exp(−Σₖ μₖ·Hₖ(x))`. -/
noncomputable def peso (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) : ℝ := Real.exp (-(expoente H μ x))

/-- A função de partição. -/
noncomputable def particao (H : κ → ι → ℝ) (μ : κ → ℝ) : ℝ := ∑ x, peso H μ x

/-- O estado de Gibbs. -/
noncomputable def gibbs (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) : ℝ := peso H μ x / particao H μ

/-- A média de `f` no estado `q`. -/
def media (q : ι → ℝ) (f : ι → ℝ) : ℝ := ∑ x, q x * f x

/-- A entropia de von Neumann–Shannon `−Σ q log q`. -/
noncomputable def entropia (q : ι → ℝ) : ℝ := ∑ x, Real.negMulLog (q x)

/-- Um estado: pesos não negativos de soma um. -/
def EhEstado (q : ι → ℝ) : Prop := (∀ x, 0 ≤ q x) ∧ ∑ x, q x = 1

theorem peso_pos (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) : 0 < peso H μ x := Real.exp_pos _

theorem particao_pos [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) : 0 < particao H μ :=
  Finset.sum_pos (fun x _ => peso_pos H μ x) Finset.univ_nonempty

theorem gibbs_pos [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) : 0 < gibbs H μ x :=
  div_pos (peso_pos H μ x) (particao_pos H μ)

theorem gibbs_soma_um [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) : ∑ x, gibbs H μ x = 1 := by
  unfold gibbs
  rw [← Finset.sum_div]
  exact div_self (particao_pos H μ).ne'

/-- ★ O Gibbs é um estado. -/
theorem o_gibbs_e_um_estado [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) : EhEstado (gibbs H μ) :=
  ⟨fun x => (gibbs_pos H μ x).le, gibbs_soma_um H μ⟩

theorem log_gibbs [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (x : ι) :
    Real.log (gibbs H μ x) = -(expoente H μ x) - Real.log (particao H μ) := by
  unfold gibbs peso
  rw [Real.log_div (Real.exp_pos _).ne' (particao_pos H μ).ne', Real.log_exp]

/-- A média do expoente é a combinação das médias das cargas. -/
theorem media_do_expoente (q : ι → ℝ) (H : κ → ι → ℝ) (μ : κ → ℝ) :
    ∑ x, q x * expoente H μ x = ∑ k, μ k * media q (H k) := by
  unfold expoente media
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun x _ => ?_
  ring

/-! ## 1. O Gibbs é o máximo da entropia -/

/-- A parcela de cada configuração na desigualdade de Gibbs. -/
theorem parcela_de_gibbs [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (q : ι → ℝ) (x : ι)
    (hq : 0 ≤ q x) :
    Real.negMulLog (q x) - q x * (expoente H μ x + Real.log (particao H μ)) ≤
      gibbs H μ x - q x := by
  rcases hq.lt_or_eq with hpos | hzero
  · have hg := gibbs_pos H μ x
    have hlog : Real.log (gibbs H μ x / q x) ≤ gibbs H μ x / q x - 1 :=
      Real.log_le_sub_one_of_pos (div_pos hg hpos)
    rw [Real.log_div hg.ne' hpos.ne', log_gibbs] at hlog
    have key : Real.negMulLog (q x) - q x * (expoente H μ x + Real.log (particao H μ)) =
        q x * (-(expoente H μ x) - Real.log (particao H μ) - Real.log (q x)) := by
      unfold Real.negMulLog
      ring
    rw [key]
    calc q x * (-(expoente H μ x) - Real.log (particao H μ) - Real.log (q x))
        ≤ q x * (gibbs H μ x / q x - 1) := mul_le_mul_of_nonneg_left hlog hpos.le
      _ = gibbs H μ x - q x := by field_simp
  · rw [← hzero]
    simp only [Real.negMulLog_zero, zero_mul, sub_zero]
    exact (gibbs_pos H μ x).le

/-- ★★★ A DESIGUALDADE DE GIBBS: para todo estado `q` e todos os multiplicadores `μ`,
`S(q) ≤ log Z(μ) + Σₖ μₖ·⟨Hₖ⟩_q`. -/
theorem a_desigualdade_de_gibbs [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (q : ι → ℝ)
    (hq : EhEstado q) :
    entropia q ≤ Real.log (particao H μ) + ∑ k, μ k * media q (H k) := by
  have hsum := Finset.sum_le_sum fun x (_ : x ∈ Finset.univ) =>
    parcela_de_gibbs H μ q x (hq.1 x)
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, gibbs_soma_um, hq.2, sub_self] at hsum
  have hsplit : ∑ x, q x * (expoente H μ x + Real.log (particao H μ)) =
      ∑ k, μ k * media q (H k) + Real.log (particao H μ) := by
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib, media_do_expoente, ← Finset.sum_mul, hq.2, one_mul]
  rw [hsplit] at hsum
  unfold entropia
  linarith

/-- ★★ No próprio Gibbs a desigualdade é igualdade: `S(gibbs μ) = log Z(μ) + Σₖ μₖ·⟨Hₖ⟩_μ`. -/
theorem a_entropia_do_gibbs [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) :
    entropia (gibbs H μ) = Real.log (particao H μ) + ∑ k, μ k * media (gibbs H μ) (H k) := by
  unfold entropia Real.negMulLog
  simp_rw [log_gibbs]
  have h : ∑ x, -gibbs H μ x * (-(expoente H μ x) - Real.log (particao H μ)) =
      ∑ x, gibbs H μ x * expoente H μ x + (∑ x, gibbs H μ x) * Real.log (particao H μ) := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    ring
  rw [h, media_do_expoente, gibbs_soma_um, one_mul, add_comm]

/-- ★★★ JAYNES: entre os estados com as mesmas médias das cargas que o Gibbs, o Gibbs tem a maior
entropia. Os `μₖ` são os multiplicadores de Lagrange do vínculo das médias. -/
theorem o_gibbs_maximiza_a_entropia [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (q : ι → ℝ)
    (hq : EhEstado q) (hm : ∀ k, media q (H k) = media (gibbs H μ) (H k)) :
    entropia q ≤ entropia (gibbs H μ) := by
  rw [a_entropia_do_gibbs]
  have h := a_desigualdade_de_gibbs H μ q hq
  simp_rw [hm] at h
  exact h

/-- ★★★ A energia livre `log Z(μ)` é o máximo de `S(q) − Σₖ μₖ·⟨Hₖ⟩_q` sobre os estados, e o
máximo é atingido no Gibbs. -/
theorem a_energia_livre_e_a_legendre_da_entropia [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) :
    IsGreatest {r | ∃ q, EhEstado q ∧ r = entropia q - ∑ k, μ k * media q (H k)}
      (Real.log (particao H μ)) := by
  refine ⟨⟨gibbs H μ, o_gibbs_e_um_estado H μ, ?_⟩, ?_⟩
  · rw [a_entropia_do_gibbs]
    ring
  · rintro r ⟨q, hq, rfl⟩
    have h := a_desigualdade_de_gibbs H μ q hq
    linarith

/-- ★★★ A entropia do Gibbs é o mínimo, sobre todos os multiplicadores `μ'`, de
`log Z(μ') + Σₖ μ'ₖ·⟨Hₖ⟩_μ`, atingido em `μ' = μ`: a entropia é a conjugada de Legendre da energia
livre, lida nas médias do estado. -/
theorem a_entropia_e_a_legendre_da_energia_livre [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) :
    IsLeast {r | ∃ μ' : κ → ℝ,
        r = Real.log (particao H μ') + ∑ k, μ' k * media (gibbs H μ) (H k)}
      (entropia (gibbs H μ)) := by
  refine ⟨⟨μ, a_entropia_do_gibbs H μ⟩, ?_⟩
  rintro r ⟨μ', rfl⟩
  exact a_desigualdade_de_gibbs H μ' (gibbs H μ) (o_gibbs_e_um_estado H μ)

end Gibbs

/-! ## 2. A relação de Gibbs: `dS = Σₖ μₖ·d⟨Hₖ⟩` -/

section Relacao

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [Nonempty ι]

/-- A reta de multiplicadores `μ + t·v`. -/
def reta (μ v : κ → ℝ) (t : ℝ) : κ → ℝ := fun k => μ k + t * v k

/-- O numerador da média de `Hₖ` ao longo da reta. -/
noncomputable def numerador (H : κ → ι → ℝ) (μ v : κ → ℝ) (k : κ) (t : ℝ) : ℝ :=
  ∑ x, H k x * peso H (reta μ v t) x

theorem expoente_da_reta (H : κ → ι → ℝ) (μ v : κ → ℝ) (t : ℝ) (x : ι) :
    expoente H (reta μ v t) x = expoente H μ x + t * expoente H v x := by
  unfold expoente reta
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

theorem hasDerivAt_peso_da_reta (H : κ → ι → ℝ) (μ v : κ → ℝ) (x : ι) (t : ℝ) :
    HasDerivAt (fun s => peso H (reta μ v s) x)
      (-(expoente H v x) * peso H (reta μ v t) x) t := by
  have h1 : HasDerivAt (fun s => expoente H μ x + s * expoente H v x) (expoente H v x) t := by
    simpa using ((hasDerivAt_id t).mul_const (expoente H v x)).const_add (expoente H μ x)
  have h2 := h1.neg.exp
  have heq : (fun s => peso H (reta μ v s) x) =
      fun s => Real.exp (-(expoente H μ x + s * expoente H v x)) := by
    funext s
    unfold peso
    rw [expoente_da_reta]
  rw [heq]
  simp only [Pi.neg_apply] at h2
  refine h2.congr_deriv ?_
  unfold peso
  rw [expoente_da_reta]
  ring

theorem hasDerivAt_particao_da_reta (H : κ → ι → ℝ) (μ v : κ → ℝ) (t : ℝ) :
    HasDerivAt (fun s => particao H (reta μ v s))
      (-(∑ x, expoente H v x * peso H (reta μ v t) x)) t := by
  unfold particao
  rw [← Finset.sum_neg_distrib]
  apply HasDerivAt.fun_sum
  intro x _
  simpa [neg_mul] using hasDerivAt_peso_da_reta H μ v x t

theorem hasDerivAt_numerador (H : κ → ι → ℝ) (μ v : κ → ℝ) (k : κ) (t : ℝ) :
    HasDerivAt (fun s => numerador H μ v k s)
      (∑ x, H k x * (-(expoente H v x) * peso H (reta μ v t) x)) t := by
  unfold numerador
  apply HasDerivAt.fun_sum
  intro x _
  exact (hasDerivAt_peso_da_reta H μ v x t).const_mul (H k x)

theorem media_ao_longo_da_reta (H : κ → ι → ℝ) (μ v : κ → ℝ) (k : κ) (t : ℝ) :
    media (gibbs H (reta μ v t)) (H k) = numerador H μ v k t / particao H (reta μ v t) := by
  unfold media numerador gibbs
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun x _ => ?_
  ring

/-- A média de `Hₖ` é derivável ao longo da reta. -/
theorem existe_a_derivada_da_media (H : κ → ι → ℝ) (μ v : κ → ℝ) (k : κ) (t : ℝ) :
    HasDerivAt (fun s => media (gibbs H (reta μ v s)) (H k))
      (deriv (fun s => media (gibbs H (reta μ v s)) (H k)) t) t := by
  have hd : DifferentiableAt ℝ (fun s => media (gibbs H (reta μ v s)) (H k)) t := by
    have h := (hasDerivAt_numerador H μ v k t).div (hasDerivAt_particao_da_reta H μ v t)
      (particao_pos H (reta μ v t)).ne'
    have heq : (fun s => media (gibbs H (reta μ v s)) (H k)) =
        fun s => numerador H μ v k s / particao H (reta μ v s) := by
      funext s
      exact media_ao_longo_da_reta H μ v k s
    rw [heq]
    exact h.differentiableAt
  exact hd.hasDerivAt

/-- ★★★★ A RELAÇÃO DE GIBBS: ao longo de toda reta de multiplicadores,
`dS/dt = Σₖ (μₖ + t·vₖ)·d⟨Hₖ⟩/dt`. É `dS = Σₖ μₖ·d⟨Hₖ⟩`: cada multiplicador é a derivada parcial
da entropia na média da sua carga, o conjugado de Legendre. -/
theorem a_relacao_de_gibbs (H : κ → ι → ℝ) (μ v : κ → ℝ) (t : ℝ) :
    HasDerivAt (fun s => entropia (gibbs H (reta μ v s)))
      (∑ k, reta μ v t k * deriv (fun s => media (gibbs H (reta μ v s)) (H k)) t) t := by
  -- a entropia ao longo da reta, pela igualdade de Gibbs
  have hS : (fun s => entropia (gibbs H (reta μ v s))) = fun s =>
      Real.log (particao H (reta μ v s)) +
        ∑ k, reta μ v s k * media (gibbs H (reta μ v s)) (H k) := by
    funext s
    exact a_entropia_do_gibbs H (reta μ v s)
  rw [hS]
  have hZ := hasDerivAt_particao_da_reta H μ v t
  have hlogZ := hZ.log (particao_pos H (reta μ v t)).ne'
  have hsoma : HasDerivAt
      (fun s => ∑ k, reta μ v s k * media (gibbs H (reta μ v s)) (H k))
      (∑ k, (v k * media (gibbs H (reta μ v t)) (H k) +
        reta μ v t k * deriv (fun s => media (gibbs H (reta μ v s)) (H k)) t)) t := by
    apply HasDerivAt.fun_sum
    intro k _
    have hr : HasDerivAt (fun s => reta μ v s k) (v k) t := by
      unfold reta
      simpa using ((hasDerivAt_id t).mul_const (v k)).const_add (μ k)
    exact hr.mul (existe_a_derivada_da_media H μ v k t)
  refine (hlogZ.add hsoma).congr_deriv ?_
  rw [Finset.sum_add_distrib]
  -- os termos de `log Z` e de `Σ vₖ⟨Hₖ⟩` se cancelam
  have hcancel : ∑ k, v k * media (gibbs H (reta μ v t)) (H k) =
      (∑ x, expoente H v x * peso H (reta μ v t) x) / particao H (reta μ v t) := by
    have h1 : ∑ k, v k * media (gibbs H (reta μ v t)) (H k) =
        ∑ x, gibbs H (reta μ v t) x * expoente H v x :=
      (media_do_expoente (gibbs H (reta μ v t)) H v).symm
    rw [h1, Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    unfold gibbs
    ring
  rw [hcancel, neg_div]
  ring

end Relacao

/-! ## 3. Uma carga: o sinal do multiplicador -/

section UmaCarga

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Uma carga só, vista como família de cargas indexada por `Unit`. -/
def umaCarga (h : ι → ℝ) : Unit → ι → ℝ := fun _ => h

/-- O multiplicador escalar `t`. -/
def escalar (t : ℝ) : Unit → ℝ := fun _ => t

/-- A média da carga no Gibbs de multiplicador `t`. -/
noncomputable def mediaDe (h : ι → ℝ) (t : ℝ) : ℝ := media (gibbs (umaCarga h) (escalar t)) h

/-- A entropia do Gibbs de multiplicador `t`. -/
noncomputable def entropiaDe (h : ι → ℝ) (t : ℝ) : ℝ := entropia (gibbs (umaCarga h) (escalar t))

/-- A variância da carga no Gibbs de multiplicador `t`. -/
noncomputable def variancia (h : ι → ℝ) (t : ℝ) : ℝ :=
  ∑ x, gibbs (umaCarga h) (escalar t) x * (h x - mediaDe h t) ^ 2

theorem reta_escalar (t : ℝ) : reta (escalar 0) (escalar 1) t = escalar t := by
  funext k
  simp [reta, escalar]

theorem expoente_escalar (h : ι → ℝ) (t : ℝ) (x : ι) :
    expoente (umaCarga h) (escalar t) x = t * h x := by
  simp [expoente, umaCarga, escalar]

/-- A variância é positiva quando a carga não é constante. -/
theorem variancia_pos (h : ι → ℝ) (hh : ∃ x y, h x ≠ h y) (t : ℝ) : 0 < variancia h t := by
  obtain ⟨x, y, hxy⟩ := hh
  have hne : h x - mediaDe h t ≠ 0 ∨ h y - mediaDe h t ≠ 0 := by
    by_contra hc
    rw [not_or, not_not, not_not] at hc
    exact hxy (by linarith [hc.1, hc.2])
  unfold variancia
  have hterm : ∀ z, 0 ≤ gibbs (umaCarga h) (escalar t) z * (h z - mediaDe h t) ^ 2 :=
    fun z => mul_nonneg (gibbs_pos _ _ z).le (sq_nonneg _)
  rcases hne with hx | hx
  · exact lt_of_lt_of_le (mul_pos (gibbs_pos _ _ x) (pow_pos_of_ne_zero hx))
      (Finset.single_le_sum (fun z _ => hterm z) (Finset.mem_univ x))
  · exact lt_of_lt_of_le (mul_pos (gibbs_pos _ _ y) (pow_pos_of_ne_zero hx))
      (Finset.single_le_sum (fun z _ => hterm z) (Finset.mem_univ y))
where
  pow_pos_of_ne_zero {a : ℝ} (ha : a ≠ 0) : 0 < a ^ 2 := by positivity

/-- A álgebra da variância: com pesos `w` de soma `A ≠ 0`, a variância normalizada é
`(Σ h²w)/A − ((Σ h w)/A)²`. -/
theorem variancia_algebra (w h : ι → ℝ) (A : ℝ) (hA : ∑ x, w x = A) (hA0 : A ≠ 0) :
    ∑ x, w x / A * (h x - ∑ y, w y / A * h y) ^ 2 =
      (∑ x, h x ^ 2 * w x) / A - ((∑ x, h x * w x) / A) ^ 2 := by
  have hm : ∑ y, w y / A * h y = (∑ x, h x * w x) / A := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    ring
  have hC : ∑ x, w x / A * h x ^ 2 = (∑ x, h x ^ 2 * w x) / A := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    ring
  have h1 : ∑ x, w x / A = 1 := by rw [← Finset.sum_div, hA, div_self hA0]
  rw [hm]
  set m := (∑ x, h x * w x) / A
  have hexp : ∀ x, w x / A * (h x - m) ^ 2 =
      w x / A * h x ^ 2 - 2 * m * (w x / A * h x) + m ^ 2 * (w x / A) := fun x => by ring
  simp_rw [hexp]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hC,
    h1, hm]
  ring

/-- ★★★ A média cai com o multiplicador: `d⟨H⟩/dμ = −Var_μ(H)`. -/
theorem a_derivada_da_media (h : ι → ℝ) (t : ℝ) :
    HasDerivAt (mediaDe h) (-(variancia h t)) t := by
  have hN := hasDerivAt_numerador (umaCarga h) (escalar 0) (escalar 1) () t
  have hZ := hasDerivAt_particao_da_reta (umaCarga h) (escalar 0) (escalar 1) t
  have hq := hN.div hZ (particao_pos _ _).ne'
  have heq : mediaDe h = fun s => numerador (umaCarga h) (escalar 0) (escalar 1) () s /
      particao (umaCarga h) (reta (escalar 0) (escalar 1) s) := by
    funext s
    unfold mediaDe
    rw [← media_ao_longo_da_reta, reta_escalar]
    rfl
  rw [heq]
  refine hq.congr_deriv ?_
  have hexp1 : ∀ x, expoente (umaCarga h) (escalar 1) x = h x := by
    intro x
    simp [expoente, umaCarga, escalar]
  simp only [numerador, reta_escalar, hexp1]
  unfold variancia mediaDe media gibbs
  have hZpos := particao_pos (umaCarga h) (escalar t)
  set A := particao (umaCarga h) (escalar t)
  set P := peso (umaCarga h) (escalar t)
  have hvar := variancia_algebra P h A rfl hZpos.ne'
  have e1 : ∑ x, h x * (-h x * P x) = -(∑ x, h x ^ 2 * P x) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    ring
  have hu : ∀ x, umaCarga h () x = h x := fun x => rfl
  simp only [hu]
  rw [hvar, e1]
  field_simp
  ring

/-- ★★★ A média cai estritamente com o multiplicador quando a carga não é constante. -/
theorem a_media_cai_com_o_multiplicador (h : ι → ℝ) (hh : ∃ x y, h x ≠ h y) :
    StrictAnti (mediaDe h) := by
  apply strictAnti_of_deriv_neg
  intro t
  rw [(a_derivada_da_media h t).deriv]
  exact neg_lt_zero.mpr (variancia_pos h hh t)

/-- A derivada da entropia numa carga: `dS/dμ = μ·d⟨H⟩/dμ`. -/
theorem a_derivada_da_entropia (h : ι → ℝ) (t : ℝ) :
    HasDerivAt (entropiaDe h) (t * deriv (mediaDe h) t) t := by
  have hR := a_relacao_de_gibbs (umaCarga h) (escalar 0) (escalar 1) t
  have heS : entropiaDe h = fun s => entropia (gibbs (umaCarga h) (reta (escalar 0) (escalar 1) s)) := by
    funext s
    rw [reta_escalar]
    rfl
  have heM : (fun s => media (gibbs (umaCarga h) (reta (escalar 0) (escalar 1) s)) (umaCarga h ())) =
      mediaDe h := by
    funext s
    rw [reta_escalar]
    rfl
  rw [heS]
  convert hR using 1
  rw [Fintype.sum_unique, heM, reta_escalar]
  rfl

/-- ★★★★ O multiplicador é a razão das derivadas: `(dS/dμ)/(d⟨H⟩/dμ) = μ`. É o conjugado de
Legendre: a derivada da entropia na média. -/
theorem o_multiplicador_e_a_razao (h : ι → ℝ) (hh : ∃ x y, h x ≠ h y) (t : ℝ) :
    deriv (entropiaDe h) t / deriv (mediaDe h) t = t := by
  rw [(a_derivada_da_entropia h t).deriv, (a_derivada_da_media h t).deriv]
  have hv : -(variancia h t) ≠ 0 := neg_ne_zero.mpr (variancia_pos h hh t).ne'
  rw [mul_div_assoc, div_self hv, mul_one]

/-- A média de multiplicador zero é a média uniforme. -/
theorem a_media_no_zero_e_a_uniforme (h : ι → ℝ) :
    mediaDe h 0 = (∑ x, h x) / Fintype.card ι := by
  unfold mediaDe media gibbs particao peso
  simp only [expoente_escalar, zero_mul, neg_zero, Real.exp_zero, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul, mul_one]
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun x _ => ?_
  ring

/-- ★★★★ O multiplicador é positivo exatamente quando a média do estado fica abaixo da média
uniforme (a de temperatura infinita): é quando a entropia cresce com a carga. -/
theorem positivo_sse_a_media_fica_abaixo_da_uniforme (h : ι → ℝ) (hh : ∃ x y, h x ≠ h y)
    (t : ℝ) : 0 < t ↔ mediaDe h t < (∑ x, h x) / Fintype.card ι := by
  rw [← a_media_no_zero_e_a_uniforme]
  exact (a_media_cai_com_o_multiplicador h hh).lt_iff_gt.symm

/-- ★★★★ E com a entropia: o multiplicador é positivo exatamente quando a entropia e a média
andam no mesmo sentido (a entropia cresce com a carga). -/
theorem positivo_sse_a_entropia_cresce_com_a_carga (h : ι → ℝ) (hh : ∃ x y, h x ≠ h y)
    (t : ℝ) : 0 < t ↔ 0 < deriv (entropiaDe h) t / deriv (mediaDe h) t := by
  rw [o_multiplicador_e_a_razao h hh t]

end UmaCarga

/-! ## 4. Uma letra: dois níveis -/

section Letra

/-- A carga da letra: `1` no `true`, `0` no `false`. -/
def cargaDaLetra (b : Bool) : ℝ := if b then 1 else 0

/-- A média de uma letra de multiplicador `μ`: `1/(1 + e^μ)`. -/
noncomputable def mediaDaLetra (μ : ℝ) : ℝ := 1 / (1 + Real.exp μ)

/-- O multiplicador de uma média `u ∈ (0,1)`: `log(1−u) − log u`. -/
noncomputable def multiplicadorDaMedia (u : ℝ) : ℝ := Real.log (1 - u) - Real.log u

/-- ★★ A letra é um Gibbs: a média da carga no Gibbs de multiplicador `μ` é `1/(1 + e^μ)`. -/
theorem a_letra_e_um_gibbs (μ : ℝ) :
    media (gibbs (umaCarga cargaDaLetra) (escalar μ)) cargaDaLetra = mediaDaLetra μ := by
  unfold media gibbs particao peso mediaDaLetra
  simp only [expoente_escalar, Fintype.univ_bool, Finset.mem_singleton, Finset.sum_insert,
    Finset.sum_singleton, cargaDaLetra, if_true, Bool.false_eq_true, if_false, mul_one,
    mul_zero, neg_zero, Real.exp_zero, reduceCtorEq, not_false_eq_true]
  have h1 : 0 < Real.exp (-μ) := Real.exp_pos _
  have h2 : Real.exp (-μ) * Real.exp μ = 1 := by rw [← Real.exp_add]; simp
  field_simp
  nlinarith [Real.exp_pos μ]

theorem mediaDaLetra_mem (μ : ℝ) : 0 < mediaDaLetra μ ∧ mediaDaLetra μ < 1 := by
  unfold mediaDaLetra
  have h := Real.exp_pos μ
  constructor
  · positivity
  · rw [div_lt_one (by linarith)]
    linarith

/-- ★★★ A média do multiplicador: as duas passagens são inversas (lado das médias). -/
theorem a_media_do_multiplicador {u : ℝ} (h0 : 0 < u) (h1 : u < 1) :
    mediaDaLetra (multiplicadorDaMedia u) = u := by
  unfold mediaDaLetra multiplicadorDaMedia
  rw [Real.exp_sub, Real.exp_log (by linarith), Real.exp_log h0]
  field_simp
  ring

/-- ★★★ O multiplicador da média: as duas passagens são inversas (lado dos multiplicadores). -/
theorem o_multiplicador_da_media (μ : ℝ) : multiplicadorDaMedia (mediaDaLetra μ) = μ := by
  unfold multiplicadorDaMedia mediaDaLetra
  have h := Real.exp_pos μ
  have hden : (0 : ℝ) < 1 + Real.exp μ := by linarith
  have h1 : 1 - 1 / (1 + Real.exp μ) = Real.exp μ / (1 + Real.exp μ) := by
    field_simp
    ring
  rw [h1, Real.log_div h.ne' hden.ne', Real.log_div one_ne_zero hden.ne', Real.log_exp,
    Real.log_one]
  ring

/-- ★★★ O multiplicador da letra é a derivada da entropia binária na média: `μ = h′(u)`. -/
theorem o_multiplicador_e_a_derivada_da_entropia_binaria {u : ℝ} (h0 : 0 < u) (h1 : u < 1) :
    HasDerivAt Real.binEntropy (multiplicadorDaMedia u) u := by
  have h := Real.hasDerivAt_binEntropy h0.ne' (by linarith : u ≠ 1)
  unfold multiplicadorDaMedia
  exact h

/-- O multiplicador cai estritamente com a média. -/
theorem o_multiplicador_cai_com_a_media :
    StrictAntiOn multiplicadorDaMedia (Set.Ioo 0 1) := by
  intro a ha b hb hab
  unfold multiplicadorDaMedia
  have h1 : Real.log (1 - b) < Real.log (1 - a) :=
    Real.log_lt_log (by linarith [hb.2]) (by linarith)
  have h2 : Real.log a < Real.log b := Real.log_lt_log ha.1 hab
  linarith

/-- ★★★★ O multiplicador é positivo exatamente quando a média fica abaixo do meio. -/
theorem positivo_sse_abaixo_do_meio {u : ℝ} (h0 : 0 < u) (h1 : u < 1) :
    0 < multiplicadorDaMedia u ↔ u < 1 / 2 := by
  unfold multiplicadorDaMedia
  rw [sub_pos]
  constructor
  · intro h
    have := (Real.log_lt_log_iff h0 (by linarith)).mp h
    linarith
  · intro h
    exact Real.log_lt_log h0 (by linarith)

/-- ★★★★ Multiplicadores distintos ⇔ médias distintas: a Legendre da letra é uma bijeção, e os
multiplicadores não carregam nada além das médias do estado. -/
theorem distintos_sse_medias_distintas {ι : Type*} (u : ι → ℝ) (hu : ∀ i, 0 < u i ∧ u i < 1) :
    Function.Injective (fun i => multiplicadorDaMedia (u i)) ↔ Function.Injective u := by
  constructor
  · intro h i j hij
    exact h (by simp only [hij])
  · intro h i j hij
    apply h
    exact o_multiplicador_cai_com_a_media.injOn (hu i) (hu j) hij

/-- ★★★★ Síntese da Legendre: o Gibbs maximiza a entropia sob as médias; a entropia é a Legendre da
energia livre; `dS = Σₖ μₖ·d⟨Hₖ⟩`; numa carga, `μ > 0 ⇔ média abaixo da uniforme`; numa letra,
`μ = h′(u)`, `μ > 0 ⇔ u < ½`, e multiplicadores distintos ⇔ médias distintas. -/
theorem os_multiplicadores_sao_os_conjugados_das_medias :
    (∀ {ι κ : Type} [Fintype ι] [Fintype κ] [Nonempty ι] (H : κ → ι → ℝ) (μ : κ → ℝ) (q : ι → ℝ),
      EhEstado q → (∀ k, media q (H k) = media (gibbs H μ) (H k)) →
        entropia q ≤ entropia (gibbs H μ)) ∧
    (∀ {ι κ : Type} [Fintype ι] [Fintype κ] [Nonempty ι] (H : κ → ι → ℝ) (μ v : κ → ℝ) (t : ℝ),
      HasDerivAt (fun s => entropia (gibbs H (reta μ v s)))
        (∑ k, reta μ v t k * deriv (fun s => media (gibbs H (reta μ v s)) (H k)) t) t) ∧
    (∀ u : ℝ, 0 < u → u < 1 →
      HasDerivAt Real.binEntropy (multiplicadorDaMedia u) u ∧
      (0 < multiplicadorDaMedia u ↔ u < 1 / 2)) :=
  ⟨fun H μ q hq hm => o_gibbs_maximiza_a_entropia H μ q hq hm,
    fun H μ v t => a_relacao_de_gibbs H μ v t,
    fun _ h0 h1 => ⟨o_multiplicador_e_a_derivada_da_entropia_binaria h0 h1,
      positivo_sse_abaixo_do_meio h0 h1⟩⟩

end Letra

end TGLExt.OsMultiplicadoresDeLegendre
