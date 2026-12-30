import TGLExt.ATorcaoEACurvaturaPeloCociclo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# As duas ordens no tempo modular, num só objeto

Em `ATorcaoEACurvaturaPeloCociclo` o parâmetro das ordens é o deslocamento. Aqui é o próprio tempo
modular `t` do cociclo, como em E8 e E11.

O objeto é um só: a volta fechada `W(s,t)` de quatro arcos, cada arco sendo o elo da conexão levantada vezes o cociclo de
Connes `[Dτ : Dρ]_t` do traço ao estado da perna daquele lado. As pernas são de Clifford (`P_a P_b + P_b P_a = 2δ_ab`), o que
permite levantar a conexão a `S(ω) = ¼ Σ ω_ab P_a P_b`.

* ★★★★★ `a_volta_do_cociclo_transportado`: `W(s,t) = 1 + s²·F(t) + o(s²)`, com
  `F(t) = S(R) + i t·K(T) − t²·[K_u, K_w]`.
* ★★★★★ `o_gerador_da_volta_e_a_torcao`: o gerador em `t` da forma `F` da 2ª ordem da volta é o
  relógio da torção de Cartan.
* ★★★★★ `a_segunda_ordem_em_t_e_a_curvatura`: num ponto e num plano, com a conexão antissimétrica
  perto do ponto e `t ≠ 0`, a volta fecha em `±t` (a identidade da cadeia do estado global) se e
  só se `T = 0` e `R(u,w) = 4t²·(e_u ∧ e_w)`. Quando a volta fecha, a curvatura da conexão nesse
  plano é a 2ª ordem em `t`.
* `leituraDeH4`: a leitura de Clifford é habitada em `H₄ = ℂ² ⊗ ℂ²`.

## A 1ª ordem e a 2ª ordem em `t`

Em `t`, a 1ª ordem de `F` é a torção sem condição. A 2ª ordem em `t` é sempre o comutador dos
relógios; ela é a curvatura da conexão no plano exatamente quando a volta fecha, e então essa
curvatura é `4t²·(e_u ∧ e_w)`. Para uma geometria qualquer a curvatura inteira é a 2ª ordem no
deslocamento (`ATorcaoEACurvaturaPeloCociclo`). Como os quatro relógios são hermitianos e a
conexão é antissimétrica, a moldura aqui é euclidiana; a assinatura de Lorentz entra pela
condição `DeLorentz` de `ATetradaEAConexaoDeSpin`.

Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.AsDuasOrdensNoTempoModular

open Matrix Filter Topology ChatgptAudit
open TGLExt.OCocicloDeConnesEmOrdens TGLExt.ATetradaEAConexaoDeSpin TGLExt.ATorcaoEACurvaturaPeloCociclo

noncomputable section

/-! ## 1. A leitura de Clifford e o levantamento da conexão de spin -/

variable {n : Type} [Fintype n] [DecidableEq n]

/-- [DEF] LEITURA DE CLIFFORD: quatro relógios hermitianos que anticomutam e têm quadrado `1`. -/
structure LeituraDeClifford (n : Type) [Fintype n] [DecidableEq n] extends Leitura n where
  clifford : ∀ a b, P a * P b + P b * P a = (if a = b then (2:ℝ) else 0) • (1 : Matrix n n ℂ)

namespace LeituraDeClifford

variable (L : LeituraDeClifford n)

/-- [DEF] O LEVANTAMENTO `S(A) = ¼ Σ_{ab} A_{ab} P_a P_b`. -/
def levanta : Tensor4 →ₗ[ℝ] Matrix n n ℂ where
  toFun A := (1 / 4 : ℝ) • ∑ a, ∑ b, A a b • (L.P a * L.P b)
  map_add' A B := by simp only [Matrix.add_apply, add_smul, Finset.sum_add_distrib, smul_add]
  map_smul' r A := by
    simp only [Matrix.smul_apply, smul_eq_mul, mul_smul, ← Finset.smul_sum, RingHom.id_apply]
    rw [smul_comm]

theorem levanta_apply (A : Tensor4) : L.levanta A = (1 / 4 : ℝ) • ∑ a, ∑ b, A a b • (L.P a * L.P b) := rfl

theorem perna_relogio (a : Fin 4) (c : Coordinate4) :
    L.P a * L.relogio c + L.relogio c * L.P a = (2 * c a) • (1 : Matrix n n ℂ) := by
  rw [Leitura.relogio_apply, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
  have e : ∀ b, L.P a * c b • L.P b + c b • L.P b * L.P a =
      (if a = b then 2 * c a else 0) • (1 : Matrix n n ℂ) := by
    intro b
    rw [mul_smul_comm, smul_mul_assoc, ← smul_add, L.clifford, smul_smul]
    by_cases h : a = b
    · subst h; simp [mul_comm]
    · simp [h]
  rw [Finset.sum_congr rfl fun b _ => e b, ← Finset.sum_smul]
  simp

theorem comuta_par (a b : Fin 4) (c : Coordinate4) :
    L.P a * L.P b * L.relogio c - L.relogio c * (L.P a * L.P b) = (2 * c b) • L.P a - (2 * c a) • L.P b := by
  have hb := L.perna_relogio b c
  have ha := L.perna_relogio a c
  have h1 : L.P a * (L.P b * L.relogio c + L.relogio c * L.P b) = (2 * c b) • L.P a := by
    rw [hb, mul_smul_comm, mul_one]
  have h2 : (L.P a * L.relogio c + L.relogio c * L.P a) * L.P b = (2 * c a) • L.P b := by
    rw [ha, smul_mul_assoc, one_mul]
  rw [← h1, ← h2]
  noncomm_ring

/-- ★★★ O LEVANTAMENTO AGE COMO A CONEXÃO: `[S(A), K(c)] = K(A c)`, `A` antissimétrica. -/
theorem levanta_age (A : Tensor4) (hA : Aᵀ = -A) (c : Coordinate4) :
    L.levanta A * L.relogio c - L.relogio c * L.levanta A = L.relogio (A *ᵥ c) := by
  have e1 : L.levanta A * L.relogio c - L.relogio c * L.levanta A =
      (1 / 4 : ℝ) • ∑ a, ∑ b, A a b • ((2 * c b) • L.P a - (2 * c a) • L.P b) := by
    rw [levanta_apply, smul_mul_assoc, mul_smul_comm, ← smul_sub, Finset.sum_mul, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [smul_mul_assoc, mul_smul_comm, ← smul_sub, comuta_par]
  have s1 : ∑ a, ∑ b, A a b • ((2 * c b) • L.P a) = (2:ℝ) • L.relogio (A *ᵥ c) := by
    rw [Leitura.relogio_apply, Finset.smul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Matrix.mulVec, dotProduct, Finset.sum_smul, Finset.smul_sum]
    exact Finset.sum_congr rfl fun b _ => by module
  have s2 : ∑ a, ∑ b, A a b • ((2 * c a) • L.P b) = -((2:ℝ) • L.relogio (A *ᵥ c)) := by
    rw [Finset.sum_comm, ← s1, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    have h : A b a = -A a b := congrFun (congrFun hA a) b
    rw [h]
    module
  rw [e1]
  simp only [smul_sub, Finset.sum_sub_distrib]
  rw [s1, s2]
  module

/-- ★★ O COMUTADOR DOS RELÓGIOS É UM LEVANTAMENTO: `[K(c), K(d)] = 4·S(c dᵀ − d cᵀ)`. -/
theorem o_comutador_dos_relogios (c d : Coordinate4) :
    L.relogio c * L.relogio d - L.relogio d * L.relogio c =
      (4:ℝ) • L.levanta (Matrix.vecMulVec c d - Matrix.vecMulVec d c) := by
  have h : ∀ c d : Coordinate4, L.relogio c * L.relogio d = (4:ℝ) • L.levanta (Matrix.vecMulVec c d) := by
    intro c d
    rw [levanta_apply, smul_smul, Leitura.relogio_apply, Leitura.relogio_apply, Finset.sum_mul,
      show (4:ℝ) * (1 / 4) = 1 by norm_num, one_smul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Matrix.vecMulVec_apply, smul_mul_smul_comm]
  rw [h, h, map_sub, smul_sub]

theorem levanta_injetivo (A : Tensor4) (hA : Aᵀ = -A) (h : L.levanta A = 0) : A = 0 := by
  refine Matrix.ext_of_mulVec_single fun j => ?_
  have e := L.levanta_age A hA (Pi.single j 1)
  rw [h, zero_mul, mul_zero, sub_zero] at e
  rw [L.relogio_eq_zero.mp e.symm, Matrix.zero_mulVec]

/-- ★★ O LEVANTAMENTO GUARDA O COMUTADOR: `S([A,B]) = [S(A), S(B)]`. -/
theorem levanta_comutador (A B : Tensor4) (hA : Aᵀ = -A) :
    L.levanta (A * B - B * A) = L.levanta A * L.levanta B - L.levanta B * L.levanta A := by
  have hP : ∀ a, L.P a = L.relogio (Pi.single a 1) := by
    intro a
    rw [Leitura.relogio_apply]
    simp [Pi.single_apply]
  have hc : ∀ a, L.levanta A * L.P a - L.P a * L.levanta A = ∑ k, A k a • L.P k := by
    intro a
    have := L.levanta_age A hA (Pi.single a 1)
    rw [← hP] at this
    rw [this, Leitura.relogio_apply]
    simp
  have e : ∀ a b, L.levanta A * (L.P a * L.P b) - L.P a * L.P b * L.levanta A =
      (∑ k, A k a • L.P k) * L.P b + L.P a * ∑ k, A k b • L.P k := by
    intro a b
    rw [← hc a, ← hc b]
    noncomm_ring
  have e1 : L.levanta A * L.levanta B - L.levanta B * L.levanta A =
      (1 / 4 : ℝ) • ∑ a, ∑ b, B a b • ((∑ k, A k a • L.P k) * L.P b + L.P a * ∑ k, A k b • L.P k) := by
    conv_lhs => rw [L.levanta_apply B, smul_mul_assoc, mul_smul_comm, ← smul_sub, Finset.sum_mul, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [smul_mul_assoc, mul_smul_comm, ← smul_sub, e]
  have s1 : ∑ a, ∑ b, B a b • ((∑ k, A k a • L.P k) * L.P b) = ∑ k, ∑ b, (A * B) k b • (L.P k * L.P b) := by
    simp only [Finset.sum_mul, Finset.smul_sum, Matrix.mul_apply, Finset.sum_smul]
    refine (Finset.sum_congr rfl fun a _ => Finset.sum_comm).trans (Finset.sum_comm.trans ?_)
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => ?_
    rw [smul_mul_assoc, smul_smul, mul_comm]
  have s2 : ∑ a, ∑ b, B a b • (L.P a * ∑ k, A k b • L.P k) = -∑ a, ∑ k, (B * A) a k • (L.P a * L.P k) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    simp only [Finset.mul_sum, Finset.smul_sum, Matrix.mul_apply, Finset.sum_smul]
    rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    have h : A k b = -A b k := congrFun (congrFun hA b) k
    rw [mul_smul_comm, smul_smul, h]
    module
  rw [e1]
  simp only [smul_add, Finset.sum_add_distrib]
  rw [s1, s2, map_sub, levanta_apply, levanta_apply, smul_neg, sub_eq_add_neg]

end LeituraDeClifford

/-! ## 2. A volta do cociclo transportado -/

section Volta

open scoped Matrix.Norms.Operator

/-- A volta de quatro lados com dois fatores por lado (elo e cociclo), até a segunda ordem. -/
theorem jato_da_volta_vestida {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] [CompleteSpace A]
    {Wu Ww Nu Nw : ℝ → A} {Wu' Ww' Nu' Nw' : A} (h1 : HasDerivAt Wu Wu' 0) (h2 : HasDerivAt Ww Ww' 0)
    (h3 : HasDerivAt Nu Nu' 0) (h4 : HasDerivAt Nw Nw' 0) :
    Jato (fun s : ℝ =>
      (NormedSpace.exp (s • Wu 0) * NormedSpace.exp (s • Nu 0)) *
      (NormedSpace.exp (s • Ww s) * NormedSpace.exp (s • Nw s)) *
      (NormedSpace.exp (-(s • Nu s)) * NormedSpace.exp (-(s • Wu s))) *
      (NormedSpace.exp (-(s • Nw 0)) * NormedSpace.exp (-(s • Ww 0)))) 1 0
      (Ww' + Nw' - (Wu' + Nu') + (Wu 0 + Nu 0) * (Ww 0 + Nw 0) - (Ww 0 + Nw 0) * (Wu 0 + Nu 0)) := by
  have r : ∀ X : A, Jato (fun s : ℝ => -(s • X)) 0 (-X) 0 := fun X => (jato_reta X).neg.cast neg_zero rfl neg_zero
  have d : ∀ {N : ℝ → A} {N1 : A}, HasDerivAt N N1 0 → Jato (fun s : ℝ => -(s • N s)) 0 (-(N 0)) (-N1) :=
    fun h => (jato_deslocamento h).neg.cast neg_zero rfl rfl
  have a1 := (jato_exp_reta (Wu 0)).mul_um (jato_exp_reta (Nu 0))
  have a2 := (jato_deslocamento h2).exp.mul_um (jato_deslocamento h4).exp
  have a3 := (d h3).exp.mul_um (d h1).exp
  have a4 := (r (Nw 0)).exp.mul_um (r (Ww 0)).exp
  refine (((a1.mul_um a2).mul_um a3).mul_um a4).cast rfl ?_ ?_
  · abel
  · simp only [add_mul, mul_add, mul_neg, neg_mul, neg_neg]
    module

variable (L : LeituraDeClifford n)

/-- [DEF] O ARCO: o elo da conexão levantada vezes o cociclo de Connes `[Dτ : Dρ]_t` do traço `τ` ao estado da perna `u`
de lado `s`, tudo no ponto `y`. -/
def arco (E : TensorField4) (ω : ConnectionField4) (y u : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  NormedSpace.exp (s • L.levanta (conexaoEm ω u y)) * L.cociclo 0 (s • (E y *ᵥ u)) t

/-- [DEF] O ARCO DE VOLTA, na ordem contrária. -/
def arcoDeVolta (E : TensorField4) (ω : ConnectionField4) (y u : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  L.cociclo (s • (E y *ᵥ u)) 0 t * NormedSpace.exp (-(s • L.levanta (conexaoEm ω u y)))

/-- [DEF] A VOLTA DO COCICLO TRANSPORTADO no paralelogramo de lado `s`, no tempo modular `t`. -/
def voltaDoCociclo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s t : ℝ) : Matrix n n ℂ :=
  arco L E ω x u s t * arco L E ω (x + s • u) w s t * arcoDeVolta L E ω (x + s • w) u s t *
    arcoDeVolta L E ω x w s t

theorem estado_zero (K : Leitura n) : K.estado 0 = 1 := by
  unfold Leitura.estado
  rw [map_zero, neg_zero, NormedSpace.exp_zero]

theorem logRho_estado' (K : Leitura n) (c : Coordinate4) : logRho (K.estado c) = -(K.relogio c) := by
  have h := K.relogioDe_estado c
  unfold relogioDe at h
  rw [← h, neg_neg]

theorem cociclo_do_traco (K : Leitura n) (c : Coordinate4) (s t : ℝ) :
    K.cociclo 0 (s • c) t = NormedSpace.exp (s • (((t : ℂ) * Complex.I) • K.relogio c)) := by
  unfold Leitura.cociclo cocycle modPow
  rw [logRho_estado', logRho_estado', map_zero, neg_zero, smul_zero, NormedSpace.exp_zero, one_mul, map_smul]
  congr 1
  push_cast
  module

theorem cociclo_ao_traco (K : Leitura n) (c : Coordinate4) (s t : ℝ) :
    K.cociclo (s • c) 0 t = NormedSpace.exp (-(s • (((t : ℂ) * Complex.I) • K.relogio c))) := by
  unfold Leitura.cociclo cocycle modPow
  rw [logRho_estado', logRho_estado', map_zero, neg_zero, smul_zero, NormedSpace.exp_zero, mul_one, map_smul]
  congr 1
  module

/-- [DEF] A FORMA DA VOLTA no tempo modular `t`:
`F(t) = S(R(u,w)) + i t·K(T(u,w)) − t²·[K(E u), K(E w)]`. -/
def formaDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (t : ℝ) : Matrix n n ℂ :=
  L.levanta (curvatura ω x u w) + ((t : ℂ) * Complex.I) • L.relogio (torcao E ω x u w) -
    ((t : ℂ) ^ 2) • (L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u))

/-- ★★★★★ **A VOLTA DO COCICLO TRANSPORTADO.** Num paralelogramo de lado `s`, o produto dos cociclos de Connes
transportados é `1 + s²·F(t) + o(s²)`, com `F(t) = S(R) + i t·K(T) − t²·[K_u, K_w]`: num só objeto, a primeira ordem em `t` é
a torção de Cartan. -/
theorem a_volta_do_cociclo_transportado (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) (t : ℝ) :
    Jato (fun s => voltaDoCociclo L E ω x u w s t) 1 0 (formaDaVolta L E ω x u w t) := by
  let Sc : Tensor4 →L[ℝ] Matrix n n ℂ := LinearMap.toContinuousLinearMap L.levanta
  let Kc : Coordinate4 →L[ℝ] Matrix n n ℂ := LinearMap.toContinuousLinearMap L.relogio
  let J : ℂ := (t : ℂ) * Complex.I
  have z : ∀ u : Coordinate4, x + (0:ℝ) • u = x := fun u => by rw [zero_smul, add_zero]
  have dS : ∀ u w : Coordinate4, HasDerivAt (fun s : ℝ => L.levanta (conexaoEm ω w (x + s • u)))
      (L.levanta (aoLongo (conexaoEm ω w) x u)) 0 := fun u w =>
    Sc.hasFDerivAt.comp_hasDerivAt (0:ℝ) (derivada_ao_longo (conexaoEm ω w) x u (conexaoEm_derivavel ω x w hω))
  have dK : ∀ u w : Coordinate4, HasDerivAt (fun s : ℝ => J • L.relogio (E (x + s • u) *ᵥ w))
      (J • L.relogio (aoLongo E x u *ᵥ w)) 0 := fun u w =>
    ((Kc.comp (aplica w)).hasFDerivAt.comp_hasDerivAt (0:ℝ) (derivada_ao_longo E x u hE)).const_smul J
  have k := jato_da_volta_vestida (dS w u) (dS u w) (dK w u) (dK u w)
  have ant : ∀ u, (conexaoEm ω u x)ᵀ = -conexaoEm ω u x := by
    intro u
    unfold conexaoEm
    rw [Matrix.transpose_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun μ _ => by rw [Matrix.transpose_smul, hA μ, smul_neg]
  refine (k.congr fun s => ?_).cast rfl rfl ?_
  · unfold voltaDoCociclo arco arcoDeVolta
    simp only [cociclo_do_traco, cociclo_ao_traco, z]
    rfl
  · simp only [z]
    have a1 := L.levanta_age (conexaoEm ω u x) (ant u) (E x *ᵥ w)
    have a2 := L.levanta_age (conexaoEm ω w x) (ant w) (E x *ᵥ u)
    have a3 := L.levanta_comutador (conexaoEm ω u x) (conexaoEm ω w x) (ant u)
    have cR : L.levanta (curvatura ω x u w) = L.levanta (aoLongo (conexaoEm ω w) x u) -
        L.levanta (aoLongo (conexaoEm ω u) x w) + (L.levanta (conexaoEm ω u x) * L.levanta (conexaoEm ω w x) -
          L.levanta (conexaoEm ω w x) * L.levanta (conexaoEm ω u x)) := by
      unfold curvatura
      rw [← a3, ← map_sub, ← map_add, add_sub_assoc]
    have cT : L.relogio (torcao E ω x u w) = L.relogio (aoLongo E x u *ᵥ w) - L.relogio (aoLongo E x w *ᵥ u) +
        (L.levanta (conexaoEm ω u x) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.levanta (conexaoEm ω u x)) -
        (L.levanta (conexaoEm ω w x) * L.relogio (E x *ᵥ u) - L.relogio (E x *ᵥ u) * L.levanta (conexaoEm ω w x)) := by
      unfold torcao
      rw [a1, a2, Matrix.add_mulVec, Matrix.add_mulVec, map_sub, map_add, map_add, Matrix.mulVec_mulVec,
        Matrix.mulVec_mulVec]
      abel
    have jj : ((t : ℂ) ^ 2) = -(J * J) := by
      show _ = -((t : ℂ) * Complex.I * ((t : ℂ) * Complex.I))
      linear_combination ((t : ℂ) ^ 2) * Complex.I_sq
    unfold formaDaVolta
    rw [cR, cT, jj]
    change _ = _ + J • _ - _
    simp only [add_mul, mul_add, smul_mul_assoc, mul_smul_comm]
    module

/-! ## 3. As ordens em `t` da volta -/

/-- ★★★★ AS TRÊS ORDENS NO TEMPO MODULAR: a forma da volta é `S(R) + t·(i·K(T)) − t²·[K_u, K_w]`. -/
theorem as_tres_ordens (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    Jato (formaDaVolta L E ω x u w) (L.levanta (curvatura ω x u w))
      (Complex.I • L.relogio (torcao E ω x u w))
      (-(L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u))) := by
  refine (jato_poli _ _ _).congr fun t => ?_
  unfold formaDaVolta
  rw [← Complex.coe_smul t, ← Complex.coe_smul (t ^ 2)]
  push_cast
  module

/-- ★★★★★ **EM `t`, A PRIMEIRA ORDEM É SEMPRE A TORÇÃO**: o gerador em `t` da forma `F` (a 2ª ordem
no lado da volta do cociclo transportado, `formaDaVolta`) é o relógio da torção de Cartan. -/
theorem o_gerador_da_volta_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    gerador (formaDaVolta L E ω x u w) = L.relogio (torcao E ω x u w) :=
  gerador_de_derivada (as_tres_ordens L E ω x u w).derivada

/-- [DEF] A VOLTA FECHA no tempo modular `t`, até a segunda ordem no lado: é a identidade da cadeia, a do estado global. -/
def Fecha (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (t : ℝ) : Prop :=
  Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (voltaDoCociclo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)

theorem fecha_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) (t : ℝ) :
    Fecha L E ω x u w t ↔ formaDaVolta L E ω x u w t = 0 := by
  have h := (a_volta_do_cociclo_transportado L E ω x u w hE hω hA t).segunda
  constructor
  · exact fun k => tendsto_nhds_unique h k
  · intro k
    rw [k] at h
    exact h

/-- ★★★★ A VOLTA FECHA EM `±t` SE E SÓ SE a primeira ordem é nula e a curvatura é a segunda ordem:
`S(R(u,w)) = t²·[K_u, K_w]`. -/
theorem a_volta_fecha_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ μ, (ω x μ)ᵀ = -ω x μ) {t : ℝ} (ht : t ≠ 0) :
    (Fecha L E ω x u w t ∧ Fecha L E ω x u w (-t)) ↔
      torcao E ω x u w = 0 ∧ L.levanta (curvatura ω x u w) =
        (t ^ 2) • (L.relogio (E x *ᵥ u) * L.relogio (E x *ᵥ w) - L.relogio (E x *ᵥ w) * L.relogio (E x *ᵥ u)) := by
  rw [fecha_sse L E ω x u w hE hω hA, fecha_sse L E ω x u w hE hω hA]
  have q : ∀ X : Matrix n n ℂ, ((t : ℂ) ^ 2) • X = (t ^ 2) • X := by
    intro X
    rw [← Complex.coe_smul (t ^ 2)]
    push_cast
    rfl
  unfold formaDaVolta
  constructor
  · rintro ⟨h1, h2⟩
    have hT : ((2 * t : ℂ) * Complex.I) • L.relogio (torcao E ω x u w) = 0 := by
      have := congrArg₂ (fun a b => a - b) h1 h2
      push_cast at this
      rw [sub_zero] at this
      rw [← this]
      module
    have hT := (smul_eq_zero.mp hT).resolve_left (by simp [ht])
    refine ⟨L.relogio_eq_zero.mp hT, ?_⟩
    rw [hT, smul_zero, add_zero, q] at h1
    exact sub_eq_zero.mp h1
  · rintro ⟨hT, hR⟩
    rw [hT, map_zero, smul_zero, smul_zero, add_zero, hR]
    push_cast
    rw [neg_sq, q, sub_self]
    exact ⟨rfl, rfl⟩

/-- A curvatura de uma conexão antissimétrica é antissimétrica. -/
theorem curvatura_antissimetrica (ω : ConnectionField4) (x u w : Coordinate4)
    (hA : ∀ᶠ y in 𝓝 x, ∀ μ, (ω y μ)ᵀ = -ω y μ) : (curvatura ω x u w)ᵀ = -curvatura ω x u w := by
  have ant : ∀ᶠ y in 𝓝 x, ∀ u, (conexaoEm ω u y)ᵀ = -conexaoEm ω u y := by
    filter_upwards [hA] with y hy u
    unfold conexaoEm
    rw [Matrix.transpose_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun μ _ => by rw [Matrix.transpose_smul, hy μ, smul_neg]
  have dj : ∀ u w, (aoLongo (conexaoEm ω w) x u)ᵀ = -aoLongo (conexaoEm ω w) x u := by
    intro u w
    ext i j
    simp only [aoLongo, Matrix.transpose_apply, Matrix.sum_apply, Matrix.smul_apply, Matrix.neg_apply,
      ← Finset.sum_neg_distrib, ← smul_neg]
    refine Finset.sum_congr rfl fun μ _ => ?_
    congr 1
    have e : (fun y => conexaoEm ω w y j i) =ᶠ[𝓝 x] fun y => -(conexaoEm ω w y i j) := by
      filter_upwards [ant] with y hy
      exact congrFun (congrFun (hy w) i) j
    show fderiv ℝ (fun y => conexaoEm ω w y j i) x _ = -(fderiv ℝ (fun y => conexaoEm ω w y i j) x _)
    rw [e.fderiv_eq, fderiv_fun_neg]
    rfl
  have a := ant.self_of_nhds
  unfold curvatura
  rw [Matrix.transpose_sub, Matrix.transpose_add, Matrix.transpose_sub, dj, dj, Matrix.transpose_mul,
    Matrix.transpose_mul, a, a]
  simp only [Matrix.neg_mul, Matrix.mul_neg, neg_neg]
  abel

/-- ★★★★★ **EM `t`, A SEGUNDA ORDEM É A CURVATURA QUANDO A VOLTA FECHA.** Num ponto e num plano
`(u, w)`, com a tétrada e a conexão deriváveis no ponto, a conexão antissimétrica perto dele e
`t ≠ 0`, o cociclo transportado fecha em `±t` se e só se a torção é nula e a curvatura da conexão
é `R(u,w) = 4t²·(e_u ∧ e_w)`. Leitura [ONTO]: é a curvatura constante `4t²`, a da esfera de raio
`1/(2|t|)`, a seção euclidiana de de Sitter. -/
theorem a_segunda_ordem_em_t_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (hA : ∀ᶠ y in 𝓝 x, ∀ μ, (ω y μ)ᵀ = -ω y μ)
    {t : ℝ} (ht : t ≠ 0) :
    (Fecha L E ω x u w t ∧ Fecha L E ω x u w (-t)) ↔
      torcao E ω x u w = 0 ∧ curvatura ω x u w =
        (4 * t ^ 2) • (Matrix.vecMulVec (E x *ᵥ u) (E x *ᵥ w) - Matrix.vecMulVec (E x *ᵥ w) (E x *ᵥ u)) := by
  rw [a_volta_fecha_sse L E ω x u w hE hω hA.self_of_nhds ht]
  refine and_congr_right fun _ => ?_
  rw [L.o_comutador_dos_relogios, smul_smul, mul_comm (t ^ 2), ← map_smul]
  constructor
  · intro h
    refine sub_eq_zero.mp (L.levanta_injetivo _ ?_ (by rw [map_sub, h, sub_self]))
    rw [Matrix.transpose_sub, curvatura_antissimetrica ω x u w hA, Matrix.transpose_smul, Matrix.transpose_sub,
      Matrix.transpose_vecMulVec, Matrix.transpose_vecMulVec]
    module
  · intro h
    rw [h]

end Volta

/-! ## 4. A leitura de Clifford é habitada: `H₄ = ℂ² ⊗ ℂ²` -/

/-- Quatro matrizes hermitianas de Clifford formam uma leitura: a independência é consequência. -/
def deClifford [Nonempty n] (P : Fin 4 → Matrix n n ℂ) (herm : ∀ a, (P a).IsHermitian)
    (cl : ∀ a b, P a * P b + P b * P a = (if a = b then (2:ℝ) else 0) • (1 : Matrix n n ℂ)) :
    LeituraDeClifford n where
  P := P
  herm := herm
  clifford := cl
  indep := by
    rw [Fintype.linearIndependent_iff]
    intro c h a
    have e : P a * (∑ b, c b • P b) + (∑ b, c b • P b) * P a = (2 * c a) • (1 : Matrix n n ℂ) := by
      rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
      have k : ∀ b, P a * c b • P b + c b • P b * P a = (if a = b then 2 * c a else 0) • (1 : Matrix n n ℂ) := by
        intro b
        rw [mul_smul_comm, smul_mul_assoc, ← smul_add, cl, smul_smul]
        by_cases h : a = b
        · subst h; simp [mul_comm]
        · simp [h]
      rw [Finset.sum_congr rfl fun b _ => k b, ← Finset.sum_smul]
      simp
    rw [h, mul_zero, zero_mul, add_zero] at e
    have := (smul_eq_zero.mp e.symm).resolve_right one_ne_zero
    linarith

/-- As três matrizes de Pauli. -/
def s1 : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
@[inherit_doc s1] def s2 : Matrix (Fin 2) (Fin 2) ℂ := !![0, -Complex.I; Complex.I, 0]
@[inherit_doc s1] def s3 : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]

theorem pauli_herm : s1ᴴ = s1 ∧ s2ᴴ = s2 ∧ s3ᴴ = s3 := by
  refine ⟨?_, ?_, ?_⟩ <;> · ext i j; fin_cases i <;> fin_cases j <;> simp [s1, s2, s3]

theorem pauli_quadrado : s1 * s1 = 1 ∧ s2 * s2 = 1 ∧ s3 * s3 = 1 := by
  refine ⟨?_, ?_, ?_⟩ <;> · ext i j; fin_cases i <;> fin_cases j <;> simp [s1, s2, s3]

theorem pauli_anticomuta : s2 * s1 = -(s1 * s2) ∧ s3 * s1 = -(s1 * s3) ∧ s3 * s2 = -(s2 * s3) := by
  refine ⟨?_, ?_, ?_⟩ <;> · ext i j; fin_cases i <;> fin_cases j <;> simp [s1, s2, s3]

/-- [DEF] O produto de Kronecker em `ℂ² ⊗ ℂ²`. -/
def duplo (A B : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ := Matrix.kronecker A B

theorem duplo_mul (A B C D : Matrix (Fin 2) (Fin 2) ℂ) : duplo A C * duplo B D = duplo (A * B) (C * D) :=
  (Matrix.mul_kronecker_mul A B C D).symm

theorem duplo_um : duplo 1 1 = 1 := Matrix.one_kronecker_one

theorem duplo_menos (A B : Matrix (Fin 2) (Fin 2) ℂ) : duplo (-A) B = -duplo A B ∧ duplo A (-B) = -duplo A B := by
  constructor <;> · ext i j; simp [duplo, Matrix.kroneckerMap_apply]

theorem duplo_herm (A B : Matrix (Fin 2) (Fin 2) ℂ) : (duplo A B)ᴴ = duplo Aᴴ Bᴴ := Matrix.conjTranspose_kronecker A B

/-- [DEF] As quatro pernas em `ℂ² ⊗ ℂ²`: `σ₁⊗1, σ₂⊗1, σ₃⊗σ₁, σ₃⊗σ₂`. -/
def pernasDeH4 : Fin 4 → Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  ![duplo s1 1, duplo s2 1, duplo s3 s1, duplo s3 s2]

/-- [DEF] A LEITURA EM `H₄`, um termo de `LeituraDeClifford`. -/
def leituraDeH4 : LeituraDeClifford (Fin 2 × Fin 2) :=
  deClifford pernasDeH4
    (by
      obtain ⟨h1, h2, h3⟩ := pauli_herm
      intro a
      unfold Matrix.IsHermitian
      fin_cases a <;> simp [pernasDeH4, duplo_herm, h1, h2, h3])
    (by
      obtain ⟨q1, q2, q3⟩ := pauli_quadrado
      obtain ⟨a1, a2, a3⟩ := pauli_anticomuta
      have d : (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) + 1 = (2:ℝ) • 1 := by module
      intro a b
      fin_cases a <;> fin_cases b <;>
        simp [pernasDeH4, duplo_mul, q1, q2, q3, a1, a2, a3, duplo_menos, duplo_um, d])

end

end TGLExt.AsDuasOrdensNoTempoModular
