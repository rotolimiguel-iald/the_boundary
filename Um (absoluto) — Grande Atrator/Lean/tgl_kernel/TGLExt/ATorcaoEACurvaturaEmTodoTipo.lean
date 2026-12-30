import TGLExt.AOrdemDoCocicloEmTodoTipo
import TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Torção na 1ª ordem e curvatura na 2ª, em álgebra de qualquer tipo

`ATorcaoEACurvaturaPeloCociclo` prova o enunciado com estados em matrizes (tipo I finito). Aqui o
dado é um fluxo numa C*-álgebra e relógios autoadjuntos inteiros independentes (`Pernas`). Leitura
[INPUT]: o fluxo é lido como o do vácuo, e o cociclo entre as pernas como o cociclo de Connes entre
os estados perturbados; o estado perturbado, quando há um vácuo KMS, está em
`OEstadoPerturbadoPeloRelogio`.

* ★★★★★ `a_primeira_ordem_e_a_torcao`: 1ª ordem do cociclo do paralelogramo `= −i∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`.
* ★★★★★ `a_segunda_ordem_e_a_curvatura`: 1ª ordem da volta nula, 2ª ordem `= −i∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`.
* ★★★★ `a_primeira_ordem_nula_sse`, `a_segunda_ordem_nula_sse`, `as_ordens_determinam`: o cociclo lê `T` e `R` sem perda.
* ★★★★ `o_cociclo_le_o_tangente`, `a_familia_nao_tem_torcao`; ★★★★★ `a_segunda_ordem_da_familia`: para uma só família de
  estados, a torção é zero e a 2ª ordem é a curvatura da conexão que a própria família define.
* ★★★★★ `o_vacuo_escreve_toda_geometria`: com `Pernas F Indice`, toda métrica suave, simétrica e
  invertível sai de uma família de estados do vácuo. O teorema vale para toda métrica e não escolhe
  nenhuma.

## Estatuto

A existência das pernas num vácuo concreto está em `OsRelogiosInteirosDoVacuo`. Qual família é a do mundo segue [OPEN].
`AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ATorcaoEACurvaturaEmTodoTipo

open Matrix Filter Topology ChatgptAudit
open TGLExt.OCocicloDeConnesEmOrdens TGLExt.ATetradaEAConexaoDeSpin TGLExt.ATorcaoEACurvaturaPeloCociclo
open TGLExt.ALeiDeCampoPelasDuasOrdens TGLExt.AConexaoSaiDosEstados TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo OEstadoPerturbadoPeloRelogio AOrdemDoCocicloEmTodoTipo

noncomputable section

variable {A : Type*} [CStarAlgebra A] {F : Fluxo A} {ι : Type} [Fintype ι]

/-! ## 1. As pernas numa álgebra de qualquer tipo -/

theorem relogio_somatorio {κ : Type*} (S : Finset κ) (f : κ → A) (h : ∀ a, Relogio F (f a)) :
    Relogio F (∑ a ∈ S, f a) := by
  classical
  induction S using Finset.induction_on with
  | empty => rw [Finset.sum_empty]; exact Relogio.zero
  | insert a S ha ih => rw [Finset.sum_insert ha]; exact (h a).soma ih

/-- [DEF] AS PERNAS: relógios independentes (autoadjuntos e inteiros para o fluxo do vácuo). -/
structure Pernas (F : Fluxo A) (ι : Type) [Fintype ι] where
  P : ι → A
  rel : ∀ a, Relogio F (P a)
  indep : LinearIndependent ℝ P

namespace Pernas

variable (L : Pernas F ι)

/-- [DEF] O RELÓGIO de componentes `c`: `K(c) = Σ c_a P_a`. -/
def relogio : (ι → ℝ) →ₗ[ℝ] A := Fintype.linearCombination ℝ L.P

theorem relogio_apply (c : ι → ℝ) : L.relogio c = ∑ a, c a • L.P a := rfl

theorem e_relogio (c : ι → ℝ) : Relogio F (L.relogio c) := by
  rw [relogio_apply]; exact relogio_somatorio _ _ fun a => (L.rel a).escala _

theorem relogio_injetivo : Function.Injective L.relogio :=
  linearIndependent_iff_injective_fintypeLinearCombination.mp L.indep

theorem relogio_eq_zero {c : ι → ℝ} : L.relogio c = 0 ↔ c = 0 :=
  ⟨fun h => L.relogio_injetivo (h.trans (map_zero _).symm), fun h => by rw [h, map_zero]⟩

/-- [DEF] O COCICLO DE CONNES entre as pernas `c` e `d`: `[Dω^{K(c)} : Dω^{K(d)}]_t`. -/
def cociclo (c d : ι → ℝ) : ℝ → A := entre F (L.relogio c) (L.relogio d)

/-- [DEF] A LEITURA de um relógio `c` ao longo do fluxo da perna `d`: `−i·∫₀ᵗ σ^{K(d)}_r(K(c)) dr`. -/
def leitura (d c : ι → ℝ) (t : ℝ) : A :=
  (-Complex.I) • ∫ r in (0:ℝ)..t, (perturbado (L.e_relogio d)).σ r (L.relogio c)

theorem leitura_media (d c : ι → ℝ) (t : ℝ) :
    L.leitura d c t = (-Complex.I) • media (perturbado (L.e_relogio d)) (L.relogio c) t := by
  unfold leitura
  rw [media_e_a_integral ((L.e_relogio d).perturba (L.e_relogio c)).inteiro]

@[simp] theorem leitura_zero (d : ι → ℝ) (t : ℝ) : L.leitura d 0 t = 0 := by
  unfold leitura
  simp

/-- ★★★ A LEITURA NÃO PERDE NADA: ela é nula em todo tempo só quando o relógio lido é zero. -/
theorem leitura_nula_sse (d c : ι → ℝ) : (∀ t, L.leitura d c t = 0) ↔ c = 0 := by
  constructor
  · intro h
    refine L.relogio_eq_zero.mp ((media_nula_sse ((L.e_relogio d).perturba (L.e_relogio c)).inteiro).mp fun t => ?_)
    have h1 := h t
    rw [leitura_media] at h1
    exact (smul_eq_zero.mp h1).resolve_left (neg_ne_zero.mpr Complex.I_ne_zero)
  · rintro rfl t
    exact L.leitura_zero d t

theorem leitura_sub (d c c' : ι → ℝ) (t : ℝ) : L.leitura d (c - c') t = L.leitura d c t - L.leitura d c' t := by
  have h1 := media_soma ((L.e_relogio d).perturba (L.e_relogio (c - c'))).inteiro
    ((L.e_relogio d).perturba (L.e_relogio c')).inteiro (t:ℂ)
  rw [← map_add, sub_add_cancel] at h1
  rw [leitura_media, leitura_media, leitura_media, h1, ← smul_sub, add_sub_cancel_right]

theorem cociclo_trivial (c : ι → ℝ) (t : ℝ) : L.cociclo c c t = 1 :=
  (trivial_sse (L.e_relogio c) (L.e_relogio c)).mpr rfl t

/-- ★★★ O cociclo entre duas pernas é trivial só quando elas coincidem. -/
theorem cociclo_trivial_sse (c d : ι → ℝ) : (∀ t, L.cociclo c d t = 1) ↔ c = d :=
  (trivial_sse (L.e_relogio c) (L.e_relogio d)).trans L.relogio_injetivo.eq_iff

/-- ★★★★ A ORDEM ENTRE DUAS PERNAS, em qualquer tipo. -/
theorem a_ordem_entre_pernas {c d : ℝ → ι → ℝ} {c0 X : ι → ℝ} {p : ℝ → ℝ} {l : Filter ℝ}
    (hc : Tendsto c l (𝓝 c0)) (hd : Tendsto d l (𝓝 c0)) (hX : Tendsto (fun s => (p s)⁻¹ • (c s - d s)) l (𝓝 X))
    (t : ℝ) : Tendsto (fun s => (p s)⁻¹ • (L.cociclo (c s) (d s) t - 1)) l (𝓝 (L.leitura c0 X t)) := by
  have cont : Continuous L.relogio := L.relogio.continuous_of_finiteDimensional
  rw [leitura_media]
  refine a_ordem_entre_estados (fun s => L.e_relogio (c s)) (fun s => L.e_relogio (d s)) (L.e_relogio c0)
    (L.e_relogio X) ((cont.tendsto _).comp hc) ((cont.tendsto _).comp hd) ?_ t
  refine ((cont.tendsto _).comp hX).congr fun s => ?_
  simp only [Function.comp, map_smul, map_sub]

end Pernas

/-! ## 2. Torção na 1ª ordem e curvatura na 2ª, em qualquer tipo -/

section Tetrada

open scoped Matrix.Norms.Operator

variable (L : Pernas F (Fin 4))

/-- [DEF] O cociclo do paralelogramo: `u` depois `w` contra `w` depois `u`, lidos em `x`. -/
def cocicloDoParalelogramo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (caminho E ω x u w s) (caminho E ω x w u s)

/-- [DEF] O cociclo da volta: a perna `v` depois de uma volta fechada de lado `s`, contra ela mesma. -/
def cocicloDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (volta ω x u w s *ᵥ (E x *ᵥ v)) (E x *ᵥ v)

/-- ★★★★★ **A PRIMEIRA ORDEM DO COCICLO É A TORÇÃO DE CARTAN, EM ÁLGEBRA DE QUALQUER TIPO.** Para todo tempo modular,
`s⁻¹([Dω(u,w):Dω(w,u)]_t − 1) → −i∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`, com o fluxo do vácuo perturbado pela perna `E(u+w)`. -/
theorem a_primeira_ordem_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (t : ℝ) :
    cocicloDoParalelogramo L E ω x u w 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ (u + w)) (torcao E ω x u w) t)) := by
  have k : ∀ u w, Tendsto (caminho E ω x u w) (𝓝[≠] 0) (𝓝 (E x *ᵥ (u + w))) := fun u w => by
    have h := (derivada_do_caminho E ω x u w hE).continuousAt.tendsto
    rw [caminho_na_origem] at h
    exact h.mono_left nhdsWithin_le_nhds
  obtain ⟨h0, h1⟩ := o_hiato_e_a_torcao E ω x u w hE
  refine ⟨(L.cociclo_trivial_sse _ _).mpr h0 t, ?_⟩
  refine L.a_ordem_entre_pernas (k u w) (by have := k w u; rwa [add_comm w u] at this) (p := fun s => s) ?_ t
  refine h1.tendsto_slope_zero.congr fun s => ?_
  simp only [zero_add]
  rw [h0, sub_self, sub_zero]

/-- ★★★★★ **A SEGUNDA ORDEM DO COCICLO É A CURVATURA, EM ÁLGEBRA DE QUALQUER TIPO.** A ordem zero é `1`, a primeira é
nula, e a segunda é `−i∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`, para todo tempo modular. -/
theorem a_segunda_ordem_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (t : ℝ) :
    cocicloDaVolta L E ω x u w v 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) (curvatura ω x u w *ᵥ (E x *ᵥ v)) t)) := by
  have hk := (a_volta_e_a_curvatura ω x u w hω).map (aplica (E x *ᵥ v))
  have o : aplica (E x *ᵥ v) 1 = E x *ᵥ v := by rw [aplica_apply]; exact Matrix.one_mulVec _
  have hk := hk.cast o (map_zero _) rfl
  have h : Tendsto (fun s => volta ω x u w s *ᵥ (E x *ᵥ v)) (𝓝[≠] 0) (𝓝 (E x *ᵥ v)) := by
    have h := hk.derivada.continuousAt.tendsto
    rw [hk.valor] at h
    exact h.mono_left nhdsWithin_le_nhds
  refine ⟨(L.cociclo_trivial_sse _ _).mpr hk.valor t, ?_, ?_⟩
  · have h1 := L.a_ordem_entre_pernas h (d := fun _ => E x *ᵥ v) tendsto_const_nhds (p := fun s => s) (X := 0) ?_ t
    · rwa [L.leitura_zero] at h1
    · refine hk.derivada.tendsto_slope_zero.congr fun s => ?_
      simp only [zero_add]
      rw [hk.valor]; rfl
  · exact L.a_ordem_entre_pernas h (d := fun _ => E x *ᵥ v) tendsto_const_nhds (p := fun s => s ^ 2) hk.segunda t

/-- ★★★★ A PRIMEIRA ORDEM É NULA se e só se a torção é nula. -/
theorem a_primeira_ordem_nula_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    (∀ t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)) ↔
      torcao E ω x u w = 0 := by
  rw [← L.leitura_nula_sse (E x *ᵥ (u + w))]
  constructor
  · intro h t; exact tendsto_nhds_unique (a_primeira_ordem_e_a_torcao L E ω x u w hE t).2 (h t)
  · intro h t; rw [← h t]; exact (a_primeira_ordem_e_a_torcao L E ω x u w hE t).2

/-- ★★★★ A SEGUNDA ORDEM É NULA em todas as pernas se e só se a curvatura é nula. -/
theorem a_segunda_ordem_nula_sse (E D : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hED : E x * D x = 1) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0)) ↔
      curvatura ω x u w = 0 := by
  constructor
  · intro h
    have k : ∀ v, curvatura ω x u w *ᵥ (E x *ᵥ v) = 0 := fun v =>
      (L.leitura_nula_sse (E x *ᵥ v) _).mp fun t =>
        tendsto_nhds_unique (a_segunda_ordem_e_a_curvatura L E ω x u w v hω t).2.2 (h v t)
    have k2 : ∀ v, curvatura ω x u w *ᵥ v = 0 := fun v => by
      have := k (D x *ᵥ v)
      rwa [Matrix.mulVec_mulVec v (E x) (D x), hED, Matrix.one_mulVec] at this
    exact Matrix.ext_of_mulVec_single fun i => by rw [k2, Matrix.zero_mulVec]
  · intro h v t
    have := (a_segunda_ordem_e_a_curvatura L E ω x u w v hω t).2.2
    rwa [h, Matrix.zero_mulVec, L.leitura_zero] at this

/-- ★★★★ AS DUAS ORDENS DETERMINAM AS DUAS FORMAS: o que o cociclo lê é exatamente `T` e exatamente `R(u,w)e_v`. -/
theorem as_ordens_determinam (E : TensorField4) (ω : ConnectionField4) (x u w v Θ Q : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
    (h1 : ∀ t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ (u + w)) Θ t)))
    (h2 : ∀ t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) Q t))) :
    Θ = torcao E ω x u w ∧ Q = curvatura ω x u w *ᵥ (E x *ᵥ v) := by
  constructor
  · refine sub_eq_zero.mp ((L.leitura_nula_sse (E x *ᵥ (u + w)) _).mp fun t => ?_)
    rw [L.leitura_sub, tendsto_nhds_unique (h1 t) (a_primeira_ordem_e_a_torcao L E ω x u w hE t).2, sub_self]
  · refine sub_eq_zero.mp ((L.leitura_nula_sse (E x *ᵥ v) _).mp fun t => ?_)
    rw [L.leitura_sub, tendsto_nhds_unique (h2 t) (a_segunda_ordem_e_a_curvatura L E ω x u w v hω t).2.2, sub_self]

end Tetrada

/-! ## 3. Uma só família de estados do vácuo escreve toda geometria -/

section Familia

open scoped ContDiff Matrix.Norms.Operator

variable [DecidableEq ι] (L : Pernas F ι)

/-- [DEF] O cociclo entre os estados da família em dois pontos vizinhos: `[Dφ_{x+su} : Dφ_x]_t`, com `φ_x = φ^{K(X(x))}`. -/
def cocicloEntrePontos (X : Coordinate4 → ι → ℝ) (x u : Coordinate4) (s : ℝ) : ℝ → A := L.cociclo (X (x + s • u)) (X x)

/-- [DEF] O cociclo da volta na família: o relógio tangente `J(x)v` transportado por uma volta fechada pela conexão dos
próprios estados, contra ele mesmo. -/
def cocicloDaVoltaDaFamilia (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x u w v : Coordinate4)
    (s : ℝ) : ℝ → A :=
  L.cociclo (tangente X x *ᵥ (volta (conexaoDosEstados B X G) x u w s *ᵥ v)) (tangente X x *ᵥ v)

/-- [DEF] O cociclo do paralelogramo na família: `J(x)u + J(x+su)w` contra `J(x)w + J(x+sw)u`. -/
def cocicloDoParalelogramoDaFamilia (X : Coordinate4 → ι → ℝ) (x u w : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (tangente X x *ᵥ u + tangente X (x + s • u) *ᵥ w) (tangente X x *ᵥ w + tangente X (x + s • w) *ᵥ u)

theorem derivada_na_direcao {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) (u : Coordinate4) :
    HasDerivAt (fun s : ℝ => f (x + s • u)) (∑ i, u i * coordinatePartial f x i) 0 := by
  have hl : HasDerivAt (fun s : ℝ => x + s • u) u 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).smul_const u).const_add x
  have h1 : HasFDerivAt f (fderiv ℝ f x) (x + (0:ℝ) • u) := by
    rw [zero_smul, add_zero]; exact hf.hasFDerivAt
  refine (h1.comp_hasDerivAt (0:ℝ) hl).congr_deriv ?_
  conv_lhs => rw [show u = ∑ i, u i • (Pi.single i 1 : Coordinate4) from by
    ext j; simp [Finset.sum_apply, Pi.single_apply]]
  rw [map_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [map_smul, smul_eq_mul]; rfl

/-- ★★★★ A PRIMEIRA ORDEM ENTRE PONTOS VIZINHOS É O RELÓGIO TANGENTE: `[Dφ_{x+su}:Dφ_x]_t = 1 + s·leitura(J(x)u) + o(s)`. -/
theorem o_cociclo_le_o_tangente {X : Coordinate4 → ι → ℝ} {x : Coordinate4}
    (hX : ∀ a, DifferentiableAt ℝ (fun y => X y a) x) (u : Coordinate4) (t : ℝ) :
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloEntrePontos L X x u s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (X x) (tangente X x *ᵥ u) t)) := by
  have hd : HasDerivAt (fun s : ℝ => X (x + s • u)) (tangente X x *ᵥ u) 0 := by
    refine hasDerivAt_pi.mpr fun a => (derivada_na_direcao (hX a) u).congr_deriv ?_
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have h0 := hd.continuousAt.tendsto
  simp only [zero_smul, add_zero] at h0
  refine L.a_ordem_entre_pernas (h0.mono_left nhdsWithin_le_nhds) (d := fun _ => X x) tendsto_const_nhds
    (p := fun s => s) ?_ t
  refine hd.tendsto_slope_zero.congr fun s => ?_
  simp only [zero_add, zero_smul, add_zero]

variable {U : Set Coordinate4} (hU : IsOpen U) {X : Coordinate4 → ι → ℝ} (hX : ∀ a, ContDiffOn ℝ ∞ (fun y => X y a) U)

include hU hX in
theorem derivada_do_tangente {x : Coordinate4} (hx : x ∈ U) (u w : Coordinate4) :
    HasDerivAt (fun s : ℝ => tangente X (x + s • u) *ᵥ w) (∑ i, u i • (parcial (tangente X) x i *ᵥ w)) 0 := by
  refine hasDerivAt_pi.mpr fun a => ?_
  have h1 : HasDerivAt (fun s : ℝ => ∑ j, tangente X (x + s • u) a j * w j)
      (∑ j, (∑ i, u i * parcial (tangente X) x i a j) * w j) 0 :=
    HasDerivAt.fun_sum fun j _ =>
      (derivada_na_direcao ((suave_tangente hU hX).derivavel hU hx a j) u).mul_const (w j)
  refine h1.congr_deriv ?_
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

include hU hX in
/-- ★★★★ UMA FAMÍLIA DE ESTADOS NÃO TEM TORÇÃO: a primeira ordem do seu paralelogramo é nula, em qualquer tipo. -/
theorem a_familia_nao_tem_torcao {x : Coordinate4} (hx : x ∈ U) (u w : Coordinate4) (t : ℝ) :
    cocicloDoParalelogramoDaFamilia L X x u w 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L X x u w s t - 1)) (𝓝[≠] 0) (𝓝 0) := by
  have d : ∀ u w, HasDerivAt (fun s : ℝ => tangente X x *ᵥ u + tangente X (x + s • u) *ᵥ w)
      (∑ i, u i • (parcial (tangente X) x i *ᵥ w)) 0 := fun u w => (derivada_do_tangente hU hX hx u w).const_add _
  have e : ∑ i, u i • (parcial (tangente X) x i *ᵥ w) = ∑ i, w i • (parcial (tangente X) x i *ᵥ u) := by
    ext a
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [a_segunda_derivada_comuta hU hX hx a j i]; ring
  have z : tangente X x *ᵥ u + tangente X (x + (0:ℝ) • u) *ᵥ w = tangente X x *ᵥ w + tangente X (x + (0:ℝ) • w) *ᵥ u := by
    simp only [zero_smul, add_zero]; exact add_comm _ _
  refine ⟨(L.cociclo_trivial_sse _ _).mpr z t, ?_⟩
  have c1 := (d u w).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
  have c2 := (d w u).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
  rw [← z] at c2
  have h1 := L.a_ordem_entre_pernas c1 c2 (p := fun s => s) (X := 0) ?_ t
  · rwa [L.leitura_zero] at h1
  · have h2 := ((d u w).sub (d w u)).tendsto_slope_zero
    rw [e, sub_self] at h2
    refine h2.congr fun s => ?_
    simp only [zero_add, Pi.sub_apply]
    rw [z, sub_self, sub_zero]

include hU hX in
/-- ★★★★★ **A SEGUNDA ORDEM DA FAMÍLIA É A CURVATURA DA CONEXÃO QUE ELA MESMA DEFINE**, em qualquer tipo. -/
theorem a_segunda_ordem_da_familia (B : Matrix ι ι ℝ) {G : TensorField4} (hG : SmoothMatrixOn U G) {x : Coordinate4}
    (hx : x ∈ U) (u w v : Coordinate4) (t : ℝ) :
    cocicloDaVoltaDaFamilia L B X G x u w v 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVoltaDaFamilia L B X G x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVoltaDaFamilia L B X G x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (tangente X x *ᵥ v) (tangente X x *ᵥ (curvatura (conexaoDosEstados B X G) x u w *ᵥ v)) t)) := by
  let J : Coordinate4 →L[ℝ] (ι → ℝ) := LinearMap.toContinuousLinearMap (Matrix.mulVecLin (tangente X x))
  have hd := derivavel_da_conexao U hU _ (suave_conexaoDosEstados hU B hX hG) x hx
  have hk := ((a_volta_e_a_curvatura (conexaoDosEstados B X G) x u w hd).map (aplica v)).map J
  have o : J (aplica v 1) = tangente X x *ᵥ v := by
    show tangente X x *ᵥ ((1 : Tensor4) *ᵥ v) = _
    rw [Matrix.one_mulVec]
  have o0 : J (aplica v 0) = 0 := by rw [map_zero, map_zero]
  have hk := hk.cast o o0 rfl
  have h : Tendsto (fun s => tangente X x *ᵥ (volta (conexaoDosEstados B X G) x u w s *ᵥ v)) (𝓝[≠] 0)
      (𝓝 (tangente X x *ᵥ v)) := by
    have h := hk.derivada.continuousAt.tendsto
    rw [hk.valor] at h
    exact h.mono_left nhdsWithin_le_nhds
  refine ⟨(L.cociclo_trivial_sse _ _).mpr hk.valor t, ?_, ?_⟩
  · have h1 := L.a_ordem_entre_pernas h (d := fun _ => tangente X x *ᵥ v) tendsto_const_nhds (p := fun s => s)
      (X := 0) ?_ t
    · rwa [L.leitura_zero] at h1
    · refine hk.derivada.tendsto_slope_zero.congr fun s => ?_
      simp only [zero_add]
      rw [hk.valor]; rfl
  · exact L.a_ordem_entre_pernas h (d := fun _ => tangente X x *ᵥ v) tendsto_const_nhds (p := fun s => s ^ 2)
      hk.segunda t

end Familia

/-- ★★★★★ **O VÁCUO ESCREVE TODA GEOMETRIA.** Dado um vácuo com pernas suficientes (numa álgebra de qualquer tipo), toda
métrica suave `g` do aberto `U` (de qualquer assinatura) é a de uma família de estados `x ↦ φ^{K(X(x))}`, e os cociclos
de Connes entre os estados dessa família leem: na 1ª ordem, torção zero; na 2ª, a curvatura de Riemann de `g`. A regra de
transporte não é dada: é a conexão dos estados, que é a de Levi-Civita. -/
theorem o_vacuo_escreve_toda_geometria (L : Pernas F Indice) (U : Set Coordinate4) (hU : IsOpen U)
    (g G : TensorField4) (hg : SmoothMatrixOn U g) (hG : SmoothMatrixOn U G) (hs : ∀ x ∈ U, (g x)ᵀ = g x)
    (hGg : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4) (hx : x ∈ U) :
    metrica forma (relogiosDe g) x = g x ∧
    conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
    (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
      (𝓝[≠] 0) (𝓝 0)) ∧
    ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
        (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
        (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) := by
  obtain ⟨h1, h2⟩ := toda_geometria_sai_de_uma_familia U hU g G hg hs hGg x hx
  refine ⟨a_metrica_dos_relogios U hU g hg hs x hx, h1,
    fun u w t => (a_familia_nao_tem_torcao L hU (relogios_suaves hg) hx u w t).2, fun i j v t => ?_⟩
  have h3 := (a_segunda_ordem_da_familia L hU (relogios_suaves hg) forma hG hx (Pi.single i 1) (Pi.single j 1) v t).2.2
  rwa [curvatura_base, h2 i j] at h3

end

end TGLExt.ATorcaoEACurvaturaEmTodoTipo
