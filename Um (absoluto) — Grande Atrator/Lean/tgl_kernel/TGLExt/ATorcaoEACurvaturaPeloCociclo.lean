import TGLExt.OCocicloDeConnesEmOrdens
import TGLExt.ATetradaEAConexaoDeSpin

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A torção na 1ª ordem e a curvatura na 2ª, pelo cociclo de Connes

Para os estados construídos da tétrada e da conexão pela leitura linear `K` (as definições
abaixo), a torção é a 1ª ordem do gerador do cociclo do paralelogramo, e a curvatura é a 2ª ordem
do gerador do cociclo da volta.

## Definições

* `Leitura`: quatro relógios hermitianos `P_a` independentes numa álgebra de matrizes. A perna de componentes `c` tem o
  relógio `K(c) = Σ_a c^a P_a` e o estado fiel `ρ(c) = e^{−K(c)}`. A direção `v` no ponto `x` tem o estado da perna `E(x)v`.
* O transporte entre pontos vizinhos é o elo `e^{s·ω_u}` da conexão.
* `cocicloDoParalelogramo`: `[Dρ : Dρ']_t` entre os dois caminhos, `u` depois `w` e `w` depois
  `u`, lidos em `x`.
* `cocicloDaVolta`: `[Dρ : Dρ']_t` entre a perna `v` levada por uma volta fechada de lado `s` e a própria perna `v`.

O parâmetro das ordens é o lado `s` do deslocamento; o gerador é em `t`. No paralelogramo as pernas são lidas por unidade de
lado: a ordem `s·T` delas é o hiato `s²·T` do deslocamento, a conta usual de Cartan. (As ordens em `t`: `AsDuasOrdensNoTempoModular`.)

## Teoremas (toda tétrada e toda conexão deriváveis no ponto, sem outra hipótese)

* ★★★★★ `a_primeira_ordem_e_a_torcao`: em `s = 0` o cociclo é `1`, e a 1ª ordem é o relógio de `−T(u,w)`.
* ★★★★★ `a_segunda_ordem_e_a_curvatura`: em `s = 0` o cociclo é `1`, a 1ª ordem é zero, e a 2ª é o relógio de
  `−R(u,w)e_v`.
* ★★★★ `a_torcao_no_cociclo_inteiro`, `a_curvatura_no_cociclo_inteiro`: o mesmo para o cociclo em todo `t`.
* ★★★ `a_primeira_ordem_nula_sse`, `a_segunda_ordem_nula_sse`, `a_primeira_ordem_determina`,
  `a_segunda_ordem_determina`: as ordens determinam `T` e `R`, sem perda.

## Estatuto

Estados em álgebras de matrizes (tipo I finito). O mesmo em álgebra de qualquer tipo, com o vácuo KMS perturbado, está em
`ATorcaoEACurvaturaEmTodoTipo`, e na cunha de Maxwell do kernel em `OVacuoDaCunhaDeMaxwell`. `AFronteira` não se move. Sem
sorry, sem axioma além do trio.
-/

namespace TGLExt.ATorcaoEACurvaturaPeloCociclo

open Matrix Filter Topology ChatgptAudit
open TGLExt.OCocicloDeConnesEmOrdens TGLExt.ATetradaEAConexaoDeSpin

noncomputable section

/-! ## 1. A leitura: quatro pernas de relógio numa álgebra de matrizes -/

section Estados

variable {n : Type} [Fintype n] [DecidableEq n]

/-- [DEF] Uma LEITURA: quatro matrizes hermitianas `P_a` linearmente independentes sobre `ℝ` (as pernas da moldura). -/
structure Leitura (n : Type) [Fintype n] [DecidableEq n] where
  P : Fin 4 → Matrix n n ℂ
  herm : ∀ a, (P a).IsHermitian
  indep : LinearIndependent ℝ P

namespace Leitura

variable (L : Leitura n)

/-- [DEF] O RELÓGIO da perna de componentes `c`: `K(c) = Σ_a c^a P_a`. -/
def relogio : Coordinate4 →ₗ[ℝ] Matrix n n ℂ := Fintype.linearCombination ℝ L.P

theorem relogio_apply (c : Coordinate4) : L.relogio c = ∑ a, c a • L.P a := rfl

theorem relogio_herm (c : Coordinate4) : (L.relogio c).IsHermitian := by
  rw [relogio_apply]
  unfold Matrix.IsHermitian
  rw [Matrix.conjTranspose_sum]
  exact Finset.sum_congr rfl fun a _ => by rw [Matrix.conjTranspose_smul, (L.herm a).eq, star_trivial]

theorem relogio_injetivo : Function.Injective L.relogio :=
  linearIndependent_iff_injective_fintypeLinearCombination.mp L.indep

theorem relogio_eq_zero {c : Coordinate4} : L.relogio c = 0 ↔ c = 0 :=
  ⟨fun h => L.relogio_injetivo (h.trans (map_zero _).symm), fun h => by rw [h, map_zero]⟩

/-- [DEF] O ESTADO da perna: o funcional fiel positivo de densidade `ρ(c) = e^{−K(c)}`. -/
def estado (c : Coordinate4) : Matrix n n ℂ := NormedSpace.exp (-(L.relogio c))

open scoped ComplexOrder in
/-- O estado de cada perna é fiel (densidade positiva definida). -/
theorem estado_fiel (c : Coordinate4) : (L.estado c).PosDef := exp_posDef (L.relogio_herm c).neg

/-- ★ O relógio modular `−log ρ` do estado da perna é o relógio da perna. -/
theorem relogioDe_estado (c : Coordinate4) : relogioDe (L.estado c) = L.relogio c := by
  unfold relogioDe estado
  rw [logRho_exp (L.relogio_herm c).neg, neg_neg]

/-- [DEF] O COCICLO DE CONNES entre duas pernas: `[Dρ(c) : Dρ(d)]_t = ρ(c)^{it} ρ(d)^{−it}` (o `cocycle` do kernel). -/
def cociclo (c d : Coordinate4) : ℝ → Matrix n n ℂ := cocycle (L.estado c) (L.estado d)

/-- ★★ O gerador do cociclo entre duas pernas é o relógio da diferença. -/
theorem gerador_do_cociclo (c d : Coordinate4) : gerador (L.cociclo c d) = L.relogio (d - c) := by
  unfold cociclo
  rw [o_gerador_e_a_diferenca_dos_relogios, relogioDe_estado, relogioDe_estado, map_sub]

/-- O cociclo é trivial (para todo `t`) se e só se as pernas coincidem. -/
theorem cociclo_trivial_sse (c d : Coordinate4) : (∀ t, L.cociclo c d t = 1) ↔ c = d := by
  constructor
  · intro h
    have e : L.cociclo c d = fun _ => 1 := funext h
    have g := L.gerador_do_cociclo c d
    rw [e] at g
    have z : gerador (fun _ : ℝ => (1 : Matrix n n ℂ)) = 0 := by
      unfold gerador; simp
    rw [z] at g
    exact (sub_eq_zero.mp (L.relogio_eq_zero.mp g.symm)).symm
  · intro h t
    subst h
    exact cocycle_self _ t

end Leitura

end Estados

/-! ## 2. O transporte e os caminhos -/

section Transporte

open scoped Matrix.Norms.Operator

/-- [DEF] O ELO: transporte de moldura de `x + s·u` até `x` pela conexão `ω`, `e^{s·ω_u(x)}`. -/
def elo (ω : ConnectionField4) (x u : Coordinate4) (s : ℝ) : Tensor4 := NormedSpace.exp (s • conexaoEm ω u x)

/-- [DEF] O CAMINHO QUEBRADO `u` depois `w`: a perna `u` em `x` mais a perna `w` em `x + s·u`, trazida a `x`. -/
def caminho (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : Coordinate4 :=
  E x *ᵥ u + (elo ω x u s * E (x + s • u)) *ᵥ w

/-- [DEF] A VOLTA FECHADA de lado `s` no plano `(u, w)`: o produto dos quatro elos do paralelogramo. -/
def volta (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : Tensor4 :=
  NormedSpace.exp (s • conexaoEm ω u x) * NormedSpace.exp (s • conexaoEm ω w (x + s • u)) *
    NormedSpace.exp (-(s • conexaoEm ω u (x + s • w))) * NormedSpace.exp (-(s • conexaoEm ω w x))

theorem derivada_ao_longo (A : TensorField4) (x u : Coordinate4)
    (hA : ∀ i j, DifferentiableAt ℝ (fun y => A y i j) x) :
    HasDerivAt (fun s : ℝ => A (x + s • u)) (aoLongo A x u) 0 := by
  have hl : HasDerivAt (fun s : ℝ => x + s • u) u 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).smul_const u).const_add x
  have hij : ∀ i j, HasDerivAt (fun s : ℝ => A (x + s • u) i j) (aoLongo A x u i j) 0 := by
    intro i j
    have h0 : HasFDerivAt (fun y => A y i j) (fderiv ℝ (fun y => A y i j) x) (x + (0:ℝ) • u) := by
      rw [zero_smul, add_zero]; exact (hA i j).hasFDerivAt
    have h1 := h0.comp_hasDerivAt (0:ℝ) hl
    have e : fderiv ℝ (fun y => A y i j) x u = aoLongo A x u i j := by
      conv_lhs => rw [show u = ∑ μ, u μ • (Pi.single μ 1 : Coordinate4) from by
        funext k; simp [Finset.sum_apply, Pi.single_apply]]
      rw [map_sum]
      simp only [aoLongo, Matrix.sum_apply, Matrix.smul_apply, map_smul]
      rfl
    rw [← e]; exact h1
  have hs : HasDerivAt (fun s : ℝ => ∑ i, ∑ j, A (x + s • u) i j • (Matrix.single i j (1:ℝ) : Tensor4))
      (∑ i, ∑ j, aoLongo A x u i j • (Matrix.single i j (1:ℝ) : Tensor4)) 0 :=
    HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (hij i j).smul_const _
  have r : ∀ M : Tensor4, ∑ i, ∑ j, M i j • (Matrix.single i j (1:ℝ) : Tensor4) = M := by
    intro M
    conv_rhs => rw [Matrix.matrix_eq_sum_single M]
    simp [Matrix.smul_single]
  simp only [r] at hs
  exact hs

/-- A aplicação linear contínua `M ↦ M w`. -/
def aplica (w : Coordinate4) : Tensor4 →L[ℝ] Coordinate4 :=
  LinearMap.toContinuousLinearMap
    { toFun := fun M => M *ᵥ w
      map_add' := fun M N => Matrix.add_mulVec M N w
      map_smul' := fun r M => Matrix.smul_mulVec r M w }

@[simp] theorem aplica_apply (w : Coordinate4) (M : Tensor4) : aplica w M = M *ᵥ w := rfl

theorem conexaoEm_derivavel (ω : ConnectionField4) (x w : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (i j : Fin 4) :
    DifferentiableAt ℝ (fun y => conexaoEm ω w y i j) x := by
  simp only [conexaoEm, Matrix.sum_apply, Matrix.smul_apply]
  exact DifferentiableAt.fun_sum fun μ _ => (hω μ i j).const_smul (w μ)

theorem derivada_do_caminho (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (caminho E ω x u w) ((aoLongo E x u + conexaoEm ω u x * E x) *ᵥ w) 0 := by
  have h1 : HasDerivAt (elo ω x u) (conexaoEm ω u x) 0 := (jato_exp_reta (conexaoEm ω u x)).derivada
  have h2 := h1.mul (derivada_ao_longo E x u hE)
  have h3 := ((aplica w).hasFDerivAt.comp_hasDerivAt (0:ℝ) h2).const_add (E x *ᵥ u)
  refine (h3.congr_deriv ?_)
  have e0 : elo ω x u 0 = 1 := by unfold elo; rw [zero_smul, NormedSpace.exp_zero]
  simp only [e0, zero_smul, add_zero, Matrix.one_mul]
  rw [add_comm]
  rfl

theorem caminho_na_origem (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    caminho E ω x u w 0 = E x *ᵥ (u + w) := by
  unfold caminho elo
  simp only [zero_smul, NormedSpace.exp_zero, add_zero, Matrix.one_mul, Matrix.mulVec_add]

/-- ★★★ O HIATO DO PARALELOGRAMO: na origem os dois caminhos coincidem, e a primeira ordem da diferença é a torção
de Cartan. -/
theorem o_hiato_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    caminho E ω x u w 0 = caminho E ω x w u 0 ∧
    HasDerivAt (fun s => caminho E ω x u w s - caminho E ω x w u s) (torcao E ω x u w) 0 :=
  ⟨by rw [caminho_na_origem, caminho_na_origem, add_comm],
    (derivada_do_caminho E ω x u w hE).sub (derivada_do_caminho E ω x w u hE)⟩

/-- ★★★ A VOLTA FECHADA ATÉ A SEGUNDA ORDEM: `1 + s²·R(u,w) + o(s²)`; a primeira ordem é zero. -/
theorem a_volta_e_a_curvatura (ω : ConnectionField4) (x u w : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    Jato (volta ω x u w) 1 0 (curvatura ω x u w) := by
  have d : ∀ u w : Coordinate4, HasDerivAt (fun s : ℝ => conexaoEm ω w (x + s • u))
      (aoLongo (conexaoEm ω w) x u) 0 := fun u w =>
    derivada_ao_longo (conexaoEm ω w) x u (conexaoEm_derivavel ω x w hω)
  have v : ∀ u w : Coordinate4, conexaoEm ω w (x + (0:ℝ) • u) = conexaoEm ω w x := by
    intro u w; rw [zero_smul, add_zero]
  have f1 := jato_exp_reta (conexaoEm ω u x)
  have f2 := (jato_deslocamento (d u w)).exp
  have f3 := (jato_deslocamento (d w u)).neg.cast neg_zero rfl rfl
  have f3 := f3.exp
  have f4 := ((jato_reta (conexaoEm ω w x)).neg.cast neg_zero rfl rfl).exp
  rw [v] at f2 f3
  refine (((f1.mul_um f2).mul_um f3).mul_um f4).cast rfl ?_ ?_
  · abel
  · unfold curvatura
    simp only [add_mul, mul_neg, neg_mul, neg_neg]
    module

end Transporte

/-! ## 3. O teorema -/

section Teorema

open scoped Matrix.Norms.Operator

variable {n : Type} [Fintype n] [DecidableEq n] (L : Leitura n)

/-- O relógio como aplicação contínua. -/
def relogioC : Coordinate4 →L[ℝ] Matrix n n ℂ := LinearMap.toContinuousLinearMap L.relogio

@[simp] theorem relogioC_apply (c : Coordinate4) : relogioC L c = L.relogio c := rfl

/-- [DEF] O COCICLO DO PARALELOGRAMO: `[Dρ(u depois w) : Dρ(w depois u)]_t`, os dois caminhos lidos em `x`. -/
def cocicloDoParalelogramo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) :
    ℝ → Matrix n n ℂ := L.cociclo (caminho E ω x u w s) (caminho E ω x w u s)

/-- [DEF] O COCICLO DA VOLTA: `[Dρ_v(depois da volta) : Dρ_v]_t`, a perna `v` comparada consigo mesma depois de uma
volta fechada de lado `s`. -/
def cocicloDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4) (s : ℝ) :
    ℝ → Matrix n n ℂ := L.cociclo (volta ω x u w s *ᵥ (E x *ᵥ v)) (E x *ᵥ v)

/-- ★★★★★ **A PRIMEIRA ORDEM DO COCICLO É A TORÇÃO DE CARTAN.** Em `s = 0` o cociclo do paralelogramo é trivial; a
primeira ordem do seu gerador é `−Σ_a T^a(u,w) P_a`. -/
theorem a_primeira_ordem_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    (∀ t, cocicloDoParalelogramo L E ω x u w 0 t = 1) ∧
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio (torcao E ω x u w))) 0 := by
  obtain ⟨h0, h1⟩ := o_hiato_e_a_torcao E ω x u w hE
  refine ⟨(L.cociclo_trivial_sse _ _).mpr h0, ?_⟩
  have e : (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) =
      fun s => -(relogioC L (caminho E ω x u w s - caminho E ω x w u s)) := by
    funext s
    unfold cocicloDoParalelogramo
    rw [L.gerador_do_cociclo, relogioC_apply, ← map_neg, neg_sub]
  rw [e]
  exact ((relogioC L).hasFDerivAt.comp_hasDerivAt (0:ℝ) h1).neg

/-- ★★★★★ **A SEGUNDA ORDEM DO COCICLO É A CURVATURA.** Em `s = 0` o cociclo da volta é trivial, a primeira ordem do
gerador é zero, e a segunda é `−Σ_a (R(u,w) e_v)^a P_a`. -/
theorem a_segunda_ordem_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ t, cocicloDaVolta L E ω x u w v 0 t = 1) ∧
    HasDerivAt (fun s => gerador (cocicloDaVolta L E ω x u w v s)) 0 0 ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))))) := by
  have hj := a_volta_e_a_curvatura ω x u w hω
  have hk := ((hj.map (aplica (E x *ᵥ v))).map (relogioC L)).neg
  have e : ∀ s, gerador (cocicloDaVolta L E ω x u w v s) =
      -(relogioC L (aplica (E x *ᵥ v) (volta ω x u w s))) - -(L.relogio (E x *ᵥ v)) := by
    intro s
    unfold cocicloDaVolta
    rw [L.gerador_do_cociclo, map_sub, relogioC_apply, aplica_apply]
    abel
  have hg : Jato (fun s => gerador (cocicloDaVolta L E ω x u w v s)) 0 0
      (-(L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v)))) := by
    refine ((hk.sub (jato_const (-(L.relogio (E x *ᵥ v))))).cast ?_ ?_ ?_).congr e
    · have o : aplica (E x *ᵥ v) 1 = E x *ᵥ v := by
        rw [aplica_apply]; exact Matrix.one_mulVec _
      exact sub_eq_zero.mpr (congrArg (fun c => -(L.relogio c)) o)
    · simp only [map_zero, neg_zero, sub_zero]
    · exact sub_zero _
  refine ⟨(L.cociclo_trivial_sse _ _).mpr ?_, hg.derivada, ?_⟩
  · rw [hj.valor, Matrix.one_mulVec]
  · exact hg.segunda.congr fun s => by rw [sub_zero]

/-- ★★★★★ **A TORÇÃO NA 1ª ORDEM E A CURVATURA NA 2ª**, num só enunciado: os dois geradores, em todo ponto onde a tétrada e a
conexão são deriváveis, em todo plano `(u, w)` e em toda perna `v`. -/
theorem a_torcao_na_primeira_e_a_curvatura_na_segunda (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (u w v : Coordinate4) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio (torcao E ω x u w))) 0 ∧
    HasDerivAt (fun s => gerador (cocicloDaVolta L E ω x u w v s)) 0 0 ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))))) :=
  ⟨(a_primeira_ordem_e_a_torcao L E ω x u w hE).2, (a_segunda_ordem_e_a_curvatura L E ω x u w v hω).2⟩

/-! ## 4. O cociclo inteiro, em todo tempo modular -/

theorem relogio_contrario (c d : Coordinate4) :
    relogioDe (L.estado c) - relogioDe (L.estado d) = L.relogio (c - d) := by
  rw [L.relogioDe_estado, L.relogioDe_estado, map_sub]

theorem logRho_estado (c : Coordinate4) : logRho (L.estado c) = -(relogioC L c) := by
  have h := L.relogioDe_estado c
  unfold relogioDe at h
  rw [relogioC_apply, ← h, neg_neg]

/-- Ordem `p(s)` do cociclo entre duas pernas que tendem à mesma perna `c₀`, para todo `t`. -/
theorem a_ordem_entre_pernas {c d : ℝ → Coordinate4} {c0 X : Coordinate4} {p : ℝ → ℝ} {l : Filter ℝ}
    (hc : Tendsto c l (𝓝 c0)) (hd : Tendsto d l (𝓝 c0)) (hX : Tendsto (fun s => (p s)⁻¹ • (c s - d s)) l (𝓝 X))
    (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (L.cociclo (c s) (d s) t - 1)) l
      (𝓝 ((-Complex.I) • mediaModular (L.estado c0) (L.relogio X) t)) := by
  refine a_ordem_do_cociclo_inteiro (φ := fun s => L.estado (c s)) (ψ := fun s => L.estado (d s)) ?_ ?_ ?_ t
  · simp only [logRho_estado]
    exact (((relogioC L).continuous.tendsto c0).comp hc).neg
  · simp only [logRho_estado]
    exact (((relogioC L).continuous.tendsto c0).comp hd).neg
  · refine (((relogioC L).continuous.tendsto X).comp hX).congr fun s => ?_
    rw [relogio_contrario]
    simp only [Function.comp, map_smul]
    rfl

/-- ★★★★ A TORÇÃO NO COCICLO INTEIRO: para todo `t`, `(u_s(t) − 1)/s → −i ∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`, com `σ` o fluxo
modular do estado da perna `u + w` em `x`. -/
theorem a_torcao_no_cociclo_inteiro (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (t : ℝ) :
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 ((-Complex.I) • mediaModular (L.estado (E x *ᵥ (u + w))) (L.relogio (torcao E ω x u w)) t)) := by
  have k : ∀ u w, Tendsto (caminho E ω x u w) (𝓝[≠] 0) (𝓝 (E x *ᵥ (u + w))) := fun u w => by
    have h := (derivada_do_caminho E ω x u w hE).continuousAt.tendsto
    rw [caminho_na_origem] at h
    exact h.mono_left nhdsWithin_le_nhds
  obtain ⟨h0, h1⟩ := o_hiato_e_a_torcao E ω x u w hE
  refine a_ordem_entre_pernas L (k u w) (by have := k w u; rwa [add_comm w u] at this) (p := fun s => s) ?_ t
  have h2 := h1.tendsto_slope_zero
  refine h2.congr fun s => ?_
  simp only [zero_add]
  rw [h0, sub_self, sub_zero]

/-- ★★★★ A CURVATURA NO COCICLO INTEIRO: para todo `t`, `(u_s(t) − 1)/s² → −i ∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`. -/
theorem a_curvatura_no_cociclo_inteiro (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (t : ℝ) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 ((-Complex.I) • mediaModular (L.estado (E x *ᵥ v)) (L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))) t)) := by
  have hj := a_volta_e_a_curvatura ω x u w hω
  have hk := hj.map (aplica (E x *ᵥ v))
  have o : aplica (E x *ᵥ v) 1 = E x *ᵥ v := by rw [aplica_apply]; exact Matrix.one_mulVec _
  have hk := hk.cast o (map_zero _) rfl
  refine a_ordem_entre_pernas L (d := fun _ => E x *ᵥ v) (p := fun s => s ^ 2) ?_ tendsto_const_nhds
    hk.segunda t
  have h := hk.derivada.continuousAt.tendsto
  rw [hk.valor] at h
  exact h.mono_left nhdsWithin_le_nhds

/-! ## 5. As duas ordens determinam as duas formas -/

/-- ★★★ A PRIMEIRA ORDEM É NULA se e só se a torção é nula. -/
theorem a_primeira_ordem_nula_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) 0 0 ↔ torcao E ω x u w = 0 := by
  have h := (a_primeira_ordem_e_a_torcao L E ω x u w hE).2
  constructor
  · intro h0
    exact L.relogio_eq_zero.mp (neg_eq_zero.mp (h.unique h0))
  · intro h0
    rw [h0, map_zero, neg_zero] at h
    exact h

/-- ★★★ A SEGUNDA ORDEM É NULA em todas as pernas se e só se a curvatura é nula. -/
theorem a_segunda_ordem_nula_sse (E D : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hED : E x * D x = 1) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ v, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0) (𝓝 0)) ↔
      curvatura ω x u w = 0 := by
  constructor
  · intro h
    have k : ∀ v, curvatura ω x u w *ᵥ (E x *ᵥ v) = 0 := fun v =>
      L.relogio_eq_zero.mp (neg_eq_zero.mp
        (tendsto_nhds_unique (a_segunda_ordem_e_a_curvatura L E ω x u w v hω).2.2 (h v)))
    refine Matrix.ext_of_mulVec_single fun j => ?_
    have e : E x *ᵥ (D x *ᵥ Pi.single j 1) = Pi.single j 1 := by
      rw [Matrix.mulVec_mulVec, hED, Matrix.one_mulVec]
    have := k (D x *ᵥ Pi.single j 1)
    rw [e] at this
    rw [this, Matrix.zero_mulVec]
  · intro h v
    have := (a_segunda_ordem_e_a_curvatura L E ω x u w v hω).2.2
    rwa [h, Matrix.zero_mulVec, map_zero, neg_zero] at this

/-- ★★★ A TORÇÃO É LIDA DE VOLTA: se a primeira ordem é o relógio de `−Θ`, então `Θ` é a torção. -/
theorem a_primeira_ordem_determina (E : TensorField4) (ω : ConnectionField4) (x u w Θ : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (h : HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio Θ)) 0) :
    Θ = torcao E ω x u w :=
  L.relogio_injetivo (neg_injective (h.unique (a_primeira_ordem_e_a_torcao L E ω x u w hE).2))

/-- ★★★ A CURVATURA É LIDA DE VOLTA: se a segunda ordem é o relógio de `−Q`, então `Q = R(u,w)e_v`. -/
theorem a_segunda_ordem_determina (E : TensorField4) (ω : ConnectionField4) (x u w v Q : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
    (h : Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio Q)))) :
    Q = curvatura ω x u w *ᵥ (E x *ᵥ v) :=
  L.relogio_injetivo (neg_injective
    (tendsto_nhds_unique h (a_segunda_ordem_e_a_curvatura L E ω x u w v hω).2.2))

end Teorema

end

end TGLExt.ATorcaoEACurvaturaPeloCociclo
