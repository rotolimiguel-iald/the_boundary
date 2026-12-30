import TGLExt.Cocycle

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O cociclo de Connes em ordens

O cociclo é o de `TGLExt.Cocycle` (`TGLExt.cocycle`): `[Dφ : Dψ]_t = φ^{it} ψ^{−it}`, com o relógio
`K_ρ = −log ρ` e o gerador `h = −i·(d/dt)u(0)` (E3). Aqui ele é aberto em ordens, sem supor que
os estados comutem.

* ★ `o_gerador_e_a_diferenca_dos_relogios` (E3): o gerador de `[Dφ : Dψ]` é `K_ψ − K_φ`.
* ★ `a_primeira_ordem_e_o_salto_de_relogio` (E8): numa volta de cociclos, o gerador é a soma dos saltos de relógio.
* ★ `a_segunda_ordem_e_o_comutador` (E11): com os dois defeitos pareados a primeira ordem some e
  `(W(t) − 1)/t² → ½[M, K_d − K_c]`.
* ★★★ `o_cociclo_e_o_canto_do_estado_equilibrado`: é o cociclo pela definição de Connes, o canto `e_ab ⊗ 1` levado pelo
  fluxo modular do estado `⊕_a ρ_a` de todas as cartas.
* ★★★ `o_estado_global_nao_tem_volta` (E4): com um estado por carta, todo caminho fechado de cociclos dá `1`.
* ★★ `a_fase_e_calibre` (E12): mudar a normalização do estado só muda o cociclo por uma fase.
* `duhamel` e ★★★ `a_ordem_do_cociclo_inteiro`: a ordem do cociclo inteiro, em todo `t`, é a média modular
  `−i ∫₀ᵗ σ_r(X) dr` da ordem do gerador.

O cálculo de ordens (`Jato f a b c`, isto é, `f(s) = a + s·b + s²·c + o(s²)`) é feito uma vez aqui e usado nos outros
módulos. Dimensão finita. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OCocicloDeConnesEmOrdens

open Filter Topology Asymptotics NormedSpace

/-! ## 1. O jato de segunda ordem -/

section Jato

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- [DEF] `f(s) = a + s·b + s²·c + o(s²)` quando `s → 0`: a ordem zero é `a`, a primeira é `b`, a segunda é `c`. -/
def Jato (f : ℝ → F) (a b c : F) : Prop :=
  (fun s : ℝ => f s - (a + s • b + s ^ 2 • c)) =o[𝓝 0] fun s : ℝ => s ^ 2

theorem Jato.congr {f g : ℝ → F} {a b c : F} (h : Jato f a b c) (e : ∀ s, g s = f s) : Jato g a b c := by
  have : g = f := funext e
  rw [this]; exact h

theorem Jato.cast {f : ℝ → F} {a b c a' b' c' : F} (h : Jato f a b c) (ha : a = a') (hb : b = b')
    (hc : c = c') : Jato f a' b' c' := by
  subst ha hb hc; exact h

theorem jato_poli (a b c : F) : Jato (fun s : ℝ => a + s • b + s ^ 2 • c) a b c := by
  unfold Jato
  simp

theorem jato_const (a : F) : Jato (fun _ : ℝ => a) a 0 0 :=
  (jato_poli a 0 0).congr (by simp)

theorem jato_reta (b : F) : Jato (fun s : ℝ => s • b) 0 b 0 :=
  (jato_poli 0 b 0).congr (by simp)

theorem Jato.add {f g : ℝ → F} {a b c a' b' c' : F} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s + g s) (a + a') (b + b') (c + c') := by
  refine (IsLittleO.add hf hg).congr_left fun s => ?_
  simp only [smul_add]; abel

theorem Jato.neg {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : Jato (fun s => -f s) (-a) (-b) (-c) := by
  refine (IsLittleO.neg_left hf).congr_left fun s => ?_
  simp only [smul_neg]; abel

theorem Jato.sub {f g : ℝ → F} {a b c a' b' c' : F} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s - g s) (a - a') (b - b') (c - c') :=
  ((hf.add hg.neg).cast (sub_eq_add_neg _ _).symm (sub_eq_add_neg _ _).symm (sub_eq_add_neg _ _).symm).congr
    fun _ => sub_eq_add_neg _ _

theorem Jato.map {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] (L : F →L[ℝ] G) {f : ℝ → F} {a b c : F}
    (hf : Jato f a b c) : Jato (fun s => L (f s)) (L a) (L b) (L c) := by
  refine ((L.isBigO_comp (fun s : ℝ => f s - (a + s • b + s ^ 2 • c)) (𝓝 0)).trans_isLittleO hf).congr_left
    fun s => ?_
  simp only [map_sub, map_add, map_smul]

/-- O que resta depois da ordem zero é `O(s)`. -/
theorem Jato.isBigO_one {f : ℝ → F} {a b c : F} (hf : Jato f a b c) :
    (fun s => f s - a) =O[𝓝 0] fun s : ℝ => s := by
  have h1 : (fun s : ℝ => s ^ 2) =O[𝓝 0] fun s : ℝ => s := by
    simpa using (isLittleO_pow_id (𝕜 := ℝ) one_lt_two).isBigO
  have h2 : (fun s : ℝ => s • b) =O[𝓝 0] fun s : ℝ => s :=
    IsBigO.of_bound ‖b‖ (Eventually.of_forall fun _ => by rw [norm_smul, mul_comm])
  have h3 : (fun s : ℝ => s ^ 2 • c) =O[𝓝 0] fun s : ℝ => s :=
    (IsBigO.of_bound ‖c‖ (Eventually.of_forall fun _ => by rw [norm_smul, mul_comm])).trans h1
  refine (((IsLittleO.isBigO hf).trans h1).add (h2.add h3)).congr_left fun s => ?_
  abel

theorem Jato.valor {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : f 0 = a := by
  obtain ⟨C, hC⟩ := hf.isBigO_one.bound
  have h := hC.self_of_nhds
  simp only [norm_zero, mul_zero] at h
  exact sub_eq_zero.mp (norm_le_zero_iff.mp h)

/-- ★ A primeira ordem do jato É a derivada. -/
theorem Jato.derivada {f : ℝ → F} {a b c : F} (hf : Jato f a b c) : HasDerivAt f b 0 := by
  rw [hasDerivAt_iff_isLittleO, hf.valor]
  have h1 : (fun s : ℝ => s ^ 2) =o[𝓝 0] fun s : ℝ => s := by
    simpa using (isLittleO_pow_id (𝕜 := ℝ) one_lt_two)
  have h3 : (fun s : ℝ => s ^ 2 • c) =o[𝓝 0] fun s : ℝ => s :=
    (IsBigO.of_bound ‖c‖ (Eventually.of_forall fun _ => by rw [norm_smul, mul_comm])).trans_isLittleO h1
  have h := ((IsLittleO.trans hf h1).add h3)
  simp only [sub_zero]
  refine h.congr_left fun s => ?_
  abel

/-- ★ Sem primeira ordem, a segunda é o limite de `(f(s) − f(0))/s²`. -/
theorem Jato.segunda {f : ℝ → F} {a c : F} (hf : Jato f a 0 c) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (f s - a)) (𝓝[≠] 0) (𝓝 c) := by
  have h : (fun s : ℝ => f s - a - s ^ 2 • c) =o[𝓝[≠] 0] fun s : ℝ => s ^ 2 := by
    refine (IsLittleO.mono hf nhdsWithin_le_nhds).congr_left fun s => ?_
    rw [smul_zero]; abel
  have h2 : Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (f s - a - s ^ 2 • c)) (𝓝[≠] 0) (𝓝 0) := h.tendsto_inv_smul_nhds_zero
  have h3 := h2.add_const c
  rw [zero_add] at h3
  refine h3.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with s hs
  have hs2 : s ^ 2 ≠ 0 := pow_ne_zero 2 hs
  rw [smul_sub, smul_smul, inv_mul_cancel₀ hs2, one_smul, sub_add_cancel]

/-- ★ As três ordens de um jato são únicas. -/
theorem Jato.unico {f : ℝ → F} {a b c a' b' c' : F} (h : Jato f a b c) (h' : Jato f a' b' c') :
    a = a' ∧ b = b' ∧ c = c' := by
  have ha : a = a' := h.valor.symm.trans h'.valor
  have hb : b = b' := h.derivada.unique h'.derivada
  subst ha hb
  refine ⟨rfl, rfl, ?_⟩
  have k := ((h.sub h').cast (sub_self a) (sub_self b) rfl).segunda
  have k0 : Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (f s - f s - 0)) (𝓝[≠] 0) (𝓝 0) := by simp
  exact sub_eq_zero.mp (tendsto_nhds_unique k k0)

/-- Um deslocamento `s·N(s)` com `N` derivável só na origem já tem jato de segunda ordem. -/
theorem jato_deslocamento {N : ℝ → F} {N1 : F} (h : HasDerivAt N N1 0) :
    Jato (fun s => s • N s) 0 (N 0) N1 := by
  rw [hasDerivAt_iff_isLittleO] at h
  simp only [sub_zero] at h
  have k : (fun s : ℝ => s • (N s - N 0 - s • N1)) =o[𝓝 0] fun s : ℝ => s * s := by
    have := (isBigO_refl (fun s : ℝ => s) (𝓝 0)).smul_isLittleO h
    simpa only [smul_eq_mul] using this
  refine (k.congr_left fun s => ?_).congr_right fun s => (pow_two s).symm
  simp only [smul_sub, smul_smul, zero_add, pow_two]; abel

/-- ★ PRODUTO DE JATOS, para qualquer produto bilinear contínuo. -/
theorem Jato.bilin {G H : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] [NormedAddCommGroup H] [NormedSpace ℝ H]
    (B : F →L[ℝ] G →L[ℝ] H) {f : ℝ → F} {g : ℝ → G} {a b c : F} {a' b' c' : G}
    (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => B (f s) (g s)) (B a a') (B a b' + B b a') (B a c' + B b b' + B c a') := by
  have one : (fun s : ℝ => s) =O[𝓝 0] fun _ : ℝ => (1:ℝ) := by
    refine IsBigO.of_bound 1 ?_
    filter_upwards [Metric.ball_mem_nhds (0:ℝ) one_pos] with s hs
    rw [mem_ball_zero_iff] at hs
    simpa using hs.le
  have bil : ∀ (u : ℝ → F) (v : ℝ → G) (p q : ℝ → ℝ), u =o[𝓝 0] p → v =O[𝓝 0] q →
      (fun s => B (u s) (v s)) =o[𝓝 0] fun s => p s * q s := by
    intro u v p q hu hv
    have h1 : (fun s => B (u s) (v s)) =O[𝓝 0] fun s => ‖u s‖ * ‖v s‖ :=
      IsBigO.of_bound ‖B‖ (Eventually.of_forall fun s => by
        have := B.le_opNorm₂ (u s) (v s)
        rw [Real.norm_of_nonneg (by positivity)]; linarith)
    exact h1.trans_isLittleO (hu.norm_left.mul_isBigO hv.norm_left)
  have bil' : ∀ (u : ℝ → F) (v : ℝ → G) (p q : ℝ → ℝ), u =O[𝓝 0] p → v =o[𝓝 0] q →
      (fun s => B (u s) (v s)) =o[𝓝 0] fun s => p s * q s := by
    intro u v p q hu hv
    have h1 : (fun s => B (u s) (v s)) =O[𝓝 0] fun s => ‖u s‖ * ‖v s‖ :=
      IsBigO.of_bound ‖B‖ (Eventually.of_forall fun s => by
        have := B.le_opNorm₂ (u s) (v s)
        rw [Real.norm_of_nonneg (by positivity)]; linarith)
    exact h1.trans_isLittleO (hu.norm_left.mul_isLittleO hv.norm_left)
  have gO : g =O[𝓝 0] fun _ : ℝ => (1:ℝ) :=
    ((hg.isBigO_one.trans one).add (isBigO_const_const a' one_ne_zero _)).congr_left fun s => sub_add_cancel _ _
  have pO : (fun s : ℝ => a + s • b + s ^ 2 • c) =O[𝓝 0] fun _ : ℝ => (1:ℝ) :=
    (((jato_poli a b c).isBigO_one.trans one).add (isBigO_const_const a one_ne_zero _)).congr_left fun s => sub_add_cancel _ _
  have e1 := bil _ _ _ _ hf gO
  have e2 := bil' _ _ _ _ pO hg
  simp only [mul_one, one_mul] at e1 e2
  have e3 : (fun s : ℝ => s ^ 3 • (B b c' + B c b' + s • B c c')) =o[𝓝 0] fun s : ℝ => s ^ 2 := by
    have q : (fun s : ℝ => B b c' + B c b' + s • B c c') =O[𝓝 0] fun _ : ℝ => (1:ℝ) := by
      refine (isBigO_const_const _ one_ne_zero _).add ?_
      exact (IsBigO.of_bound ‖B c c'‖ (Eventually.of_forall fun s => by
        rw [norm_smul, mul_comm])).trans one
    have r : (fun s : ℝ => s ^ 3) =o[𝓝 0] fun s : ℝ => s ^ 2 := isLittleO_pow_pow (by norm_num)
    simpa using r.smul_isBigO q
  refine ((e1.add e2).add e3).congr_left fun s => ?_
  simp only [map_sub, map_add, map_smul, sub_apply, add_apply, smul_apply, smul_add, smul_smul]
  module

end Jato

section Algebra

variable {A : Type*} [NormedRing A] [NormedAlgebra ℝ A]

/-- ★ REGRA DE LEIBNIZ de segunda ordem, em qualquer álgebra normada. -/
theorem Jato.mul {f g : ℝ → A} {a b c a' b' c' : A} (hf : Jato f a b c) (hg : Jato g a' b' c') :
    Jato (fun s => f s * g s) (a * a') (a * b' + b * a') (a * c' + b * b' + c * a') :=
  Jato.bilin (ContinuousLinearMap.mul ℝ A) hf hg

/-- Produto de dois jatos que partem da identidade. -/
theorem Jato.mul_um {f g : ℝ → A} {b c b' c' : A} (hf : Jato f 1 b c) (hg : Jato g 1 b' c') :
    Jato (fun s => f s * g s) 1 (b + b') (c + c' + b * b') := by
  refine (hf.mul hg).cast (one_mul 1) ?_ ?_
  · rw [one_mul, mul_one, add_comm]
  · rw [one_mul, mul_one]; abel

variable [CompleteSpace A]

/-- ★ A EXPONENCIAL DE UM JATO: `exp(s·b + s²·c + o(s²)) = 1 + s·b + s²(c + ½b²) + o(s²)`. -/
theorem Jato.exp {f : ℝ → A} {b c : A} (hf : Jato f 0 b c) :
    Jato (fun s => NormedSpace.exp (f s)) 1 b (c + (1 / 2 : ℝ) • (b * b)) := by
  letI : NormedAlgebra ℚ A := NormedAlgebra.restrictScalars ℚ ℝ A
  have h0 := (exp_hasFPowerSeriesAt_zero (𝕂 := ℝ) (𝔸 := A)).isBigO_sub_partialSum_pow 3
  have hO : f =O[𝓝 0] fun s : ℝ => s := by simpa using hf.isBigO_one
  have ht : Tendsto f (𝓝 0) (𝓝 0) := by
    have := hf.derivada.continuousAt.tendsto
    rwa [hf.valor] at this
  have h1 := h0.comp_tendsto ht
  have h2 : (fun s => NormedSpace.exp (f s) - (1 + f s + (1 / 2 : ℝ) • (f s * f s))) =o[𝓝 0] fun s : ℝ => s ^ 2 := by
    have k1 : (fun s : ℝ => ‖f s‖ ^ 3) =O[𝓝 0] fun s : ℝ => s ^ 3 := hO.norm_left.pow 3
    have k2 : (fun s : ℝ => s ^ 3) =o[𝓝 0] fun s : ℝ => s ^ 2 := isLittleO_pow_pow (by norm_num)
    refine ((h1.trans k1).trans_isLittleO k2).congr_left fun s => ?_
    simp only [Function.comp, zero_add, FormalMultilinearSeries.partialSum, Finset.sum_range_succ,
      Finset.sum_range_zero, expSeries_apply_eq, pow_zero, pow_one, pow_two]
    norm_num
  have h3 := ((jato_const (1:A)).add hf).add
    (Jato.map ((1 / 2 : ℝ) • ContinuousLinearMap.id ℝ A) (hf.mul hf))
  have h4 : Jato (fun s => 1 + f s + (1 / 2 : ℝ) • (f s * f s)) 1 b (c + (1 / 2 : ℝ) • (b * b)) :=
    (h3.cast (by simp) (by simp) (by simp)).congr fun s => by simp
  refine (IsLittleO.add h2 h4).congr_left fun s => ?_
  module

theorem jato_exp_reta (X : A) : Jato (fun s : ℝ => NormedSpace.exp (s • X)) 1 X ((1 / 2 : ℝ) • (X * X)) :=
  (jato_reta X).exp.cast rfl rfl (zero_add _)

end Algebra

section Definicoes

open scoped Matrix.Norms.Operator

variable {n : Type} [Fintype n] [DecidableEq n]

/-- [DEF] O RELÓGIO de um estado: `K = −log ρ`. -/
noncomputable def relogioDe (ρ : Matrix n n ℂ) : Matrix n n ℂ := -logRho ρ

/-- [DEF] O GERADOR de um cociclo: `h = −i·u′(0)`. -/
noncomputable def gerador (u : ℝ → Matrix n n ℂ) : Matrix n n ℂ := (-Complex.I) • deriv u 0

theorem gerador_de_derivada {u : ℝ → Matrix n n ℂ} {h : Matrix n n ℂ} (hu : HasDerivAt u (Complex.I • h) 0) :
    gerador u = h := by
  have e : (-Complex.I) • (Complex.I • h) = h := by
    rw [smul_smul, neg_mul, Complex.I_mul_I, neg_neg, one_smul]
  exact (congrArg (fun X : Matrix n n ℂ => (-Complex.I) • X) hu.deriv).trans e

end Definicoes

section JatoDoCociclo

open Matrix
open scoped Matrix.Norms.Operator

variable {n : Type} [Fintype n] [DecidableEq n]

theorem modPow_reta (ρ : Matrix n n ℂ) (t : ℝ) :
    modPow ρ t = NormedSpace.exp (t • (Complex.I • logRho ρ)) := by
  unfold modPow
  rw [mul_smul, ← Complex.coe_smul]

theorem jato_modPow (ρ : Matrix n n ℂ) :
    Jato (modPow ρ) 1 (Complex.I • logRho ρ) ((-(1 / 2) : ℝ) • (logRho ρ * logRho ρ)) := by
  refine ((jato_exp_reta (Complex.I • logRho ρ)).congr (modPow_reta ρ)).cast rfl rfl ?_
  rw [smul_mul_smul_comm, Complex.I_mul_I, neg_one_smul, smul_neg, neg_smul]

theorem jato_modPow_neg (ρ : Matrix n n ℂ) :
    Jato (fun t => modPow ρ (-t)) 1 (-(Complex.I • logRho ρ)) ((-(1 / 2) : ℝ) • (logRho ρ * logRho ρ)) := by
  refine ((jato_exp_reta (-(Complex.I • logRho ρ))).congr fun t => ?_).cast rfl rfl ?_
  · rw [modPow_reta, neg_smul, smul_neg]
    rfl
  · rw [neg_mul_neg, smul_mul_smul_comm, Complex.I_mul_I, neg_one_smul, smul_neg, neg_smul]

/-- ★★ O COCICLO ATÉ A SEGUNDA ORDEM: `[Dφ:Dψ]_t = 1 + it(log φ − log ψ) + t²(log φ·log ψ − ½log²φ − ½log²ψ) + o(t²)`. -/
theorem jato_do_cociclo (φ ψ : Matrix n n ℂ) :
    Jato (cocycle φ ψ) 1 (Complex.I • (logRho φ - logRho ψ))
      (logRho φ * logRho ψ - (1 / 2 : ℝ) • (logRho φ * logRho φ) - (1 / 2 : ℝ) • (logRho ψ * logRho ψ)) := by
  refine ((jato_modPow φ).mul_um (jato_modPow_neg ψ)).cast rfl ?_ ?_
  · rw [smul_sub, sub_eq_add_neg]
  · rw [mul_neg, smul_mul_smul_comm, Complex.I_mul_I, neg_one_smul, neg_neg]
    module

/-- Um laço de cociclos: o produto `Π_j [Dα_j : Dβ_j]_t` ao longo de uma lista de pares de leituras. -/
noncomputable def laco : List (Matrix n n ℂ × Matrix n n ℂ) → ℝ → Matrix n n ℂ
  | [], _ => 1
  | (p :: l), t => cocycle p.1 p.2 t * laco l t

/-- O salto total de relógio do laço: `Σ_j (K_{β_j} − K_{α_j})`. -/
noncomputable def salto : List (Matrix n n ℂ × Matrix n n ℂ) → Matrix n n ℂ
  | [] => 0
  | (p :: l) => (relogioDe p.2 - relogioDe p.1) + salto l

theorem jato_do_laco (l : List (Matrix n n ℂ × Matrix n n ℂ)) :
    ∃ c, Jato (laco l) 1 (Complex.I • salto l) c := by
  induction l with
  | nil => exact ⟨0, (jato_const 1).cast rfl (smul_zero _).symm rfl⟩
  | cons p l ih =>
    obtain ⟨c, hc⟩ := ih
    refine ⟨_, ((jato_do_cociclo p.1 p.2).mul_um hc).cast rfl ?_ rfl⟩
    simp only [salto, relogioDe, smul_add, smul_sub, smul_neg]
    abel

/-- A volta de quatro cartas em que a carta `c` é lida como `c'` por quem chega e a `d` como `d'`:
`W(t) = u_ab · u_{bc'} · u_{cd'} · u_da` (a holonomia de E5, E8 e E11). -/
noncomputable def voltaDeQuatro (a b c c' d d' : Matrix n n ℂ) (t : ℝ) : Matrix n n ℂ :=
  cocycle a b t * cocycle b c' t * cocycle c d' t * cocycle d a t

theorem jato_da_volta (a b c c' d d' M : Matrix n n ℂ) (hc : logRho c' = logRho c + M)
    (hd : logRho d' = logRho d - M) :
    Jato (voltaDeQuatro a b c c' d d') 1 0
      ((1 / 2 : ℝ) • (M * (relogioDe d - relogioDe c) - (relogioDe d - relogioDe c) * M)) := by
  refine ((((jato_do_cociclo a b).mul_um (jato_do_cociclo b c')).mul_um (jato_do_cociclo c d')).mul_um
    (jato_do_cociclo d a)).cast rfl ?_ ?_
  · rw [hc, hd]; module
  · rw [hc, hd]
    simp only [relogioDe, smul_mul_smul_comm, ← smul_add, Complex.I_mul_I, neg_one_smul]
    simp only [mul_add, add_mul, mul_sub, sub_mul, mul_neg, neg_mul]
    module

end JatoDoCociclo

section Cociclo

open Matrix
open scoped Matrix.Norms.Operator

variable {n : Type} [Fintype n] [DecidableEq n]

/-- ★★★ E3, SEM HIPÓTESE DE COMUTAÇÃO: `u′_{ab}(0) = i(K_b − K_a)`. -/
theorem a_derivada_do_cociclo (φ ψ : Matrix n n ℂ) :
    HasDerivAt (cocycle φ ψ) (Complex.I • (relogioDe ψ - relogioDe φ)) 0 := by
  have h := (jato_do_cociclo φ ψ).derivada
  have e : logRho φ - logRho ψ = relogioDe ψ - relogioDe φ := by unfold relogioDe; abel
  rw [e] at h
  exact h

/-- ★★★ O GERADOR É A DIFERENÇA DOS RELÓGIOS: `h_ab = −i·u′_ab(0) = K_b − K_a`. -/
theorem o_gerador_e_a_diferenca_dos_relogios (φ ψ : Matrix n n ℂ) :
    gerador (cocycle φ ψ) = relogioDe ψ - relogioDe φ :=
  gerador_de_derivada (a_derivada_do_cociclo φ ψ)

/-- ★★★ 1ª ORDEM (E8, para todo laço): o gerador de um laço de cociclos é o SALTO DE RELÓGIO acumulado. -/
theorem a_primeira_ordem_e_o_salto_de_relogio (l : List (Matrix n n ℂ × Matrix n n ℂ)) :
    gerador (laco l) = salto l := by
  obtain ⟨c, hc⟩ := jato_do_laco l
  exact gerador_de_derivada hc.derivada

/-- ★★★ 2ª ORDEM (E11): com defeitos pareados o linear cancela e sobra o comutador do defeito com a diferença de
relógios, `W(t) = 1 + (t²/2)[M, K_d − K_c] + o(t²)`. -/
theorem a_segunda_ordem_e_o_comutador (a b c c' d d' M : Matrix n n ℂ) (hc : logRho c' = logRho c + M)
    (hd : logRho d' = logRho d - M) :
    gerador (voltaDeQuatro a b c c' d d') = 0 ∧
    Tendsto (fun t : ℝ => (t ^ 2)⁻¹ • (voltaDeQuatro a b c c' d d' t - 1)) (𝓝[≠] 0)
      (𝓝 ((1 / 2 : ℝ) • (M * (relogioDe d - relogioDe c) - (relogioDe d - relogioDe c) * M))) := by
  have h := jato_da_volta a b c c' d d' M hc hd
  refine ⟨gerador_de_derivada ?_, h.segunda⟩
  rw [smul_zero]
  exact h.derivada

end Cociclo

/-! ## 4. O cociclo inteiro: a fórmula de Duhamel e as ordens para todo `t` -/

section Duhamel

open Matrix MeasureTheory
open scoped Matrix.Norms.Operator

variable {n : Type} [Fintype n] [DecidableEq n]

theorem derivada_modPow (ρ : Matrix n n ℂ) (r : ℝ) :
    HasDerivAt (modPow ρ) (modPow ρ r * (Complex.I • logRho ρ)) r := by
  have h := hasDerivAt_exp_smul_const (𝕂 := ℝ) (Complex.I • logRho ρ) r
  have e : modPow ρ = fun t : ℝ => NormedSpace.exp (t • (Complex.I • logRho ρ)) := funext (modPow_reta ρ)
  rw [e]; exact h

theorem derivada_modPow_neg (ρ : Matrix n n ℂ) (r : ℝ) :
    HasDerivAt (fun t => modPow ρ (-t)) (-((Complex.I • logRho ρ) * modPow ρ (-r))) r := by
  have h := hasDerivAt_exp_smul_const' (𝕂 := ℝ) (-(Complex.I • logRho ρ)) r
  have e : (fun t => modPow ρ (-t)) = fun t : ℝ => NormedSpace.exp (t • (-(Complex.I • logRho ρ))) := by
    funext t; rw [modPow_reta, neg_smul, smul_neg]
  have e' : NormedSpace.exp (r • (-(Complex.I • logRho ρ))) = modPow ρ (-r) := (congrFun e r).symm
  rw [e]
  refine h.congr_deriv ?_
  rw [neg_mul]
  exact congrArg (fun Y => -((Complex.I • logRho ρ) * Y)) e'

theorem continua_modPow (ρ : Matrix n n ℂ) : Continuous (modPow ρ) :=
  continuous_iff_continuousAt.mpr fun r => (derivada_modPow ρ r).continuousAt

/-- ★★★★ DUHAMEL: o cociclo inteiro sai do gerador,
`[Dφ:Dψ]_t = 1 + i ∫₀ᵗ φ^{ir} (K_ψ − K_φ) ψ^{−ir} dr`, para todo `t`. -/
theorem duhamel (φ ψ : Matrix n n ℂ) (t : ℝ) :
    cocycle φ ψ t = 1 + Complex.I • ∫ r in (0:ℝ)..t, modPow φ r * (relogioDe ψ - relogioDe φ) * modPow ψ (-r) := by
  have hd : ∀ r ∈ Set.uIcc 0 t, HasDerivAt (cocycle φ ψ)
      (Complex.I • (modPow φ r * (relogioDe ψ - relogioDe φ) * modPow ψ (-r))) r := by
    intro r _
    refine ((derivada_modPow φ r).mul (derivada_modPow_neg ψ r)).congr_deriv ?_
    have e : relogioDe ψ - relogioDe φ = logRho φ - logRho ψ := by unfold relogioDe; abel
    rw [e]
    simp only [mul_sub, sub_mul, smul_sub, mul_smul_comm, smul_mul_assoc, mul_neg, mul_assoc]
    abel
  have hc : Continuous fun r => Complex.I • (modPow φ r * (relogioDe ψ - relogioDe φ) * modPow ψ (-r)) :=
    (((continua_modPow φ).mul continuous_const).mul ((continua_modPow ψ).comp continuous_neg)).const_smul _
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 t)
  rw [cocycle_zero, intervalIntegral.integral_smul] at h
  rw [h, add_sub_cancel]

/-- A média modular `∫₀ᵗ σ_r(X) dr` de um operador ao longo do fluxo modular de `ρ`. -/
noncomputable def mediaModular (ρ X : Matrix n n ℂ) (t : ℝ) : Matrix n n ℂ := ∫ r in (0:ℝ)..t, sigma ρ r X

theorem derivada_da_mediaModular (ρ X : Matrix n n ℂ) (t : ℝ) :
    HasDerivAt (mediaModular ρ X) (sigma ρ t X) t := by
  have hc : Continuous fun r => sigma ρ r X := by
    unfold sigma
    exact ((continua_modPow ρ).mul continuous_const).mul ((continua_modPow ρ).comp continuous_neg)
  exact (hc.integral_hasStrictDerivAt 0 t).hasDerivAt

/-- A média modular é nula para todo `t` se e só se o operador é nulo. -/
theorem mediaModular_nula_sse (ρ X : Matrix n n ℂ) : (∀ t, mediaModular ρ X t = 0) ↔ X = 0 := by
  constructor
  · intro h
    have e : mediaModular ρ X = fun _ => 0 := funext h
    have d := derivada_da_mediaModular ρ X 0
    rw [e] at d
    have := d.unique (hasDerivAt_const (0:ℝ) (0 : Matrix n n ℂ))
    simpa [sigma] using this
  · intro h t
    subst h
    simp [mediaModular, sigma]

/-- ★★★★★ AS ORDENS PARA TODO `t`: se dois estados `φ_s, ψ_s` tendem ao mesmo `ρ` (em logaritmo) e a diferença dos
relógios é `p(s)·X + o(p(s))`, então o cociclo inteiro é `1 − i·p(s)·∫₀ᵗ σ^ρ_r(X) dr + o(p(s))`. -/
theorem a_ordem_do_cociclo_inteiro {φ ψ : ℝ → Matrix n n ℂ} {ρ X : Matrix n n ℂ} {p : ℝ → ℝ} {l : Filter ℝ}
    (hφ : Tendsto (fun s => logRho (φ s)) l (𝓝 (logRho ρ))) (hψ : Tendsto (fun s => logRho (ψ s)) l (𝓝 (logRho ρ)))
    (hX : Tendsto (fun s => (p s)⁻¹ • (relogioDe (φ s) - relogioDe (ψ s))) l (𝓝 X)) (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (cocycle (φ s) (ψ s) t - 1)) l (𝓝 ((-Complex.I) • mediaModular ρ X t)) := by
  let f : (Matrix n n ℂ × Matrix n n ℂ × Matrix n n ℂ) → ℝ → Matrix n n ℂ := fun q r =>
    NormedSpace.exp (r • (Complex.I • q.1)) * q.2.2 * NormedSpace.exp ((-r) • (Complex.I • q.2.1))
  letI : NormedAlgebra ℚ (Matrix n n ℂ) := NormedAlgebra.restrictScalars ℚ ℝ _
  have hf : Continuous (Function.uncurry f) := by
    have ce : Continuous (NormedSpace.exp : Matrix n n ℂ → Matrix n n ℂ) := NormedSpace.exp_continuous
    refine ((ce.comp ?_).mul ?_).mul (ce.comp ?_)
    · exact continuous_snd.smul ((continuous_fst.comp continuous_fst).const_smul _)
    · exact continuous_snd.comp (continuous_snd.comp continuous_fst)
    · exact continuous_snd.neg.smul ((continuous_fst.comp (continuous_snd.comp continuous_fst)).const_smul _)
  have hI : Continuous fun q => ∫ r in (0:ℝ)..t, f q r :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hf 0 t
  have hq := (hI.tendsto (logRho ρ, logRho ρ, X)).comp (hφ.prodMk_nhds (hψ.prodMk_nhds hX))
  have h2 := hq.const_smul (-Complex.I)
  have e2 : (-Complex.I) • mediaModular ρ X t = (-Complex.I) • ∫ r in (0:ℝ)..t, f (logRho ρ, logRho ρ, X) r := by
    unfold mediaModular
    congr 1
    refine intervalIntegral.integral_congr fun r _ => ?_
    simp only [sigma, modPow_reta, f]
  rw [e2]
  refine h2.congr fun s => ?_
  have k : ∫ r in (0:ℝ)..t, f (logRho (φ s), logRho (ψ s), (p s)⁻¹ • (relogioDe (φ s) - relogioDe (ψ s))) r =
      -((p s)⁻¹ • ∫ r in (0:ℝ)..t, modPow (φ s) r * (relogioDe (ψ s) - relogioDe (φ s)) * modPow (ψ s) (-r)) := by
    rw [← intervalIntegral.integral_smul, ← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr fun r _ => ?_
    simp only [f, modPow_reta]
    rw [← neg_sub (relogioDe (φ s)) (relogioDe (ψ s))]
    simp only [mul_neg, neg_mul, smul_neg, neg_neg, mul_smul_comm, smul_mul_assoc]
  simp only [Function.comp]
  rw [k, duhamel, add_sub_cancel_left, neg_smul, smul_neg, neg_neg, smul_comm]

end Duhamel

/-! ## 5. A família de estados por cartas: definição de Connes, estado global, fase -/

section Familia

open Matrix

variable {n : Type} [Fintype n] [DecidableEq n]

section Norma
open scoped Matrix.Norms.L2Operator ComplexOrder

/-- O logaritmo de `e^H`, `H` hermitiana, é `H`. -/
theorem logRho_exp {H : Matrix n n ℂ} (h : H.IsHermitian) : logRho (NormedSpace.exp H) = H :=
  CFC.log_exp H h.isSelfAdjoint

theorem exp_posDef {H : Matrix n n ℂ} (h : H.IsHermitian) : (NormedSpace.exp H).PosDef := by
  have h2 : ((1 / 2 : ℝ) • H).IsHermitian := h.smul (by simp [IsSelfAdjoint] : IsSelfAdjoint (1 / 2 : ℝ))
  have e : NormedSpace.exp H = (NormedSpace.exp ((1 / 2 : ℝ) • H))ᴴ * NormedSpace.exp ((1 / 2 : ℝ) • H) := by
    rw [h2.exp.eq, ← Matrix.exp_add_of_commute _ _ (Commute.refl _), ← add_smul]
    norm_num
  rw [e]
  exact Matrix.PosDef.conjTranspose_mul_self _ (Matrix.mulVec_injective_of_isUnit (Matrix.isUnit_exp _))

end Norma

/-- [DEF] A unidade matricial de cartas `e_ab ⊗ X`. -/
def entreCartas {m : Type} [DecidableEq m] (a b : m) (X : Matrix n n ℂ) : Matrix (n × m) (n × m) ℂ :=
  fun p q => if p.2 = a ∧ q.2 = b then X p.1 q.1 else 0

open scoped Matrix.Norms.Operator in
theorem exp_das_cartas {m : Type} [Fintype m] [DecidableEq m] (H : m → Matrix n n ℂ) :
    NormedSpace.exp (blockDiagonal H) = blockDiagonal fun a => NormedSpace.exp (H a) := by
  rw [Matrix.exp_blockDiagonal]
  exact congrArg blockDiagonal (funext fun a => Pi.coe_exp H a)

open scoped ComplexOrder in
theorem logRho_das_cartas {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ) (h : ∀ a, (ρ a).PosDef) :
    logRho (blockDiagonal ρ) = blockDiagonal fun a => logRho (ρ a) := by
  have hH : (blockDiagonal fun a => logRho (ρ a)).IsHermitian := by
    unfold Matrix.IsHermitian
    rw [blockDiagonal_conjTranspose]
    congr 1
    funext a
    exact logRho_conjTranspose (ρ a)
  have e : blockDiagonal ρ = NormedSpace.exp (blockDiagonal fun a => logRho (ρ a)) := by
    rw [exp_das_cartas]
    congr 1
    funext a
    exact (exp_logRho (ρ a) (h a)).symm
  rw [e, logRho_exp hH]

open scoped ComplexOrder in
theorem modPow_das_cartas {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ) (h : ∀ a, (ρ a).PosDef)
    (t : ℝ) : modPow (blockDiagonal ρ) t = blockDiagonal fun a => modPow (ρ a) t := by
  unfold modPow
  rw [logRho_das_cartas ρ h, ← blockDiagonal_smul, exp_das_cartas]
  rfl

theorem bloco_entreCartas {m : Type} [Fintype m] [DecidableEq m] (U V : m → Matrix n n ℂ) (a b : m)
    (X : Matrix n n ℂ) :
    blockDiagonal U * entreCartas a b X * blockDiagonal V = entreCartas a b (U a * X * V b) := by
  ext ⟨i, k⟩ ⟨j, l⟩
  simp only [Matrix.mul_apply, Fintype.sum_prod_type, blockDiagonal_apply, entreCartas, ite_mul, mul_ite, zero_mul,
    mul_zero]
  by_cases hk : k = a <;> by_cases hl : l = b <;>
    simp [hk, hl, Finset.sum_ite_eq', ite_and, Finset.sum_mul]

open scoped ComplexOrder in
/-- ★★★ É O COCICLO DE CONNES, PELA DEFINIÇÃO DELE [KNOWN: Connes 1973]: com cada `ρ_a` positivo
definido, no estado equilibrado de todas as cartas, `⊕_a ρ_a`, o fluxo modular leva a unidade
matricial `e_ab ⊗ 1` em `e_ab ⊗ [Dρ_a : Dρ_b]_t`. -/
theorem o_cociclo_e_o_canto_do_estado_equilibrado {m : Type} [Fintype m] [DecidableEq m] (ρ : m → Matrix n n ℂ)
    (h : ∀ a, (ρ a).PosDef) (a b : m) (t : ℝ) :
    sigma (blockDiagonal ρ) t (entreCartas a b 1) = entreCartas a b (cocycle (ρ a) (ρ b) t) := by
  unfold sigma cocycle
  rw [modPow_das_cartas ρ h, modPow_das_cartas ρ h, bloco_entreCartas, mul_one]

/-- [DEF] O produto dos cociclos ao longo de um caminho de estados `a → b₁ → b₂ → …`. -/
noncomputable def aoLongoDosEstados (a : Matrix n n ℂ) : List (Matrix n n ℂ) → ℝ → Matrix n n ℂ
  | [], _ => 1
  | (b :: l), t => cocycle a b t * aoLongoDosEstados b l t

theorem o_caminho_so_ve_os_extremos (a : Matrix n n ℂ) (l : List (Matrix n n ℂ)) (t : ℝ) :
    aoLongoDosEstados a l t = cocycle a (l.getLast?.getD a) t := by
  induction l generalizing a with
  | nil => simp [aoLongoDosEstados, cocycle_self]
  | cons b l ih =>
    simp only [aoLongoDosEstados]
    rw [ih b, cocycle_chain]
    cases l with
    | nil => simp
    | cons c l => simp [List.getLast?_cons]

/-- ★★★ O ESTADO GLOBAL NÃO TEM VOLTA (E4, para todo polígono): se cada carta tem UM estado, o produto dos cociclos
ao longo de qualquer caminho fechado de estados é `1`, para todo `t`. -/
theorem o_estado_global_nao_tem_volta (a : Matrix n n ℂ) (l : List (Matrix n n ℂ)) (t : ℝ) :
    aoLongoDosEstados a (l ++ [a]) t = 1 := by
  rw [o_caminho_so_ve_os_extremos]
  simp [cocycle_self]

/-- ★★ A FASE É CALIBRE (E12): se o logaritmo muda por um escalar `z`, o cociclo muda pela fase global `e^{itz}`. -/
theorem a_fase_e_calibre (φ φ' ψ : Matrix n n ℂ) (z : ℝ) (h : logRho φ' = logRho φ + (z : ℂ) • 1) (t : ℝ) :
    cocycle φ' ψ t = Complex.exp ((t : ℂ) * Complex.I * z) • cocycle φ ψ t := by
  have e : modPow φ' t = Complex.exp ((t : ℂ) * Complex.I * z) • modPow φ t := by
    open scoped Matrix.Norms.Operator in
    unfold modPow
    rw [h, smul_add, smul_smul, Matrix.exp_add_of_commute _ _ ((Commute.one_right _).smul_right _)]
    have k := algebraMap_exp_comm (𝕂 := ℂ) (𝔸 := Matrix n n ℂ) ((t : ℂ) * Complex.I * z)
    rw [Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one] at k
    rw [Complex.exp_eq_exp_ℂ]
    refine (congrArg (fun Y => NormedSpace.exp (((t : ℂ) * Complex.I) • logRho φ) * Y) k.symm).trans ?_
    rw [mul_smul_comm, mul_one]
  unfold cocycle
  rw [e, smul_mul_assoc]

open scoped ComplexOrder in
/-- Normalizar o estado (`φ ↦ c·φ`, `c > 0`) só soma um escalar ao logaritmo. -/
theorem logRho_da_escala (φ : Matrix n n ℂ) (hφ : φ.PosDef) (c : ℝ) (hc : 0 < c) :
    logRho ((c : ℂ) • φ) = logRho φ + (Real.log c : ℂ) • 1 := by
  have hH : (logRho φ + (Real.log c : ℂ) • (1 : Matrix n n ℂ)).IsHermitian := by
    unfold Matrix.IsHermitian
    rw [conjTranspose_add, logRho_conjTranspose, conjTranspose_smul, conjTranspose_one]
    simp
  have e : (c : ℂ) • φ = NormedSpace.exp (logRho φ + (Real.log c : ℂ) • (1 : Matrix n n ℂ)) := by
    open scoped Matrix.Norms.Operator in
    rw [Matrix.exp_add_of_commute _ _ ((Commute.one_right _).smul_right _), exp_logRho φ hφ]
    have k := algebraMap_exp_comm (𝕂 := ℂ) (𝔸 := Matrix n n ℂ) (Real.log c : ℂ)
    rw [Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one, ← Complex.exp_eq_exp_ℂ,
      ← Complex.ofReal_exp, Real.exp_log hc] at k
    refine Eq.trans ?_ (congrArg (fun Y => φ * Y) k)
    rw [mul_smul_comm, mul_one]
  rw [e, logRho_exp hH]

end Familia

end TGLExt.OCocicloDeConnesEmOrdens
