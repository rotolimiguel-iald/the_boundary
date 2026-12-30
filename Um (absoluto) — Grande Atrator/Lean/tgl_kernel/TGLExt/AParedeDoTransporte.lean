import TGLExt.ALeiDeCampoPelasDuasOrdens
import TGLExt.AsDuasOrdensNoTempoModular
import TGLExt.CartanTracialSupplier

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A parede do transporte: o que o cociclo sozinho não dá

Os teoremas da torção e da curvatura usam dois dados: os estados das pernas e a regra que transporta uma perna de um ponto
ao vizinho. Este módulo mostra que o segundo não sai do primeiro, e isola a hipótese que o fixa.

* ★★★★ `sem_transporte_a_volta_e_um`, `a_familia_global_nao_tem_volta`: sem transporte, toda volta de cociclos é `1`; não há
  2ª ordem.
* ★★★★★ `os_mesmos_estados_duas_geometrias`: a mesma tétrada e os mesmos estados admitem duas conexões suaves de Lorentz: numa
  tudo é torção e a 2ª ordem é zero; na outra a 1ª ordem é zero e a 2ª é o Riemann da métrica.
* ★★★★★ `os_estados_sozinhos_nao_decidem`: onde o Riemann não é zero, nenhuma leitura só dos estados é a curvatura.
* ★★★★★ `a_primeira_ordem_nula_fixa_o_transporte`: a hipótese que falta é a regra de transporte, e
  a 1ª ordem nula a fixa: entre as conexões de Lorentz, a conexão é a de spin da tétrada, e só
  ela.
* ★★★★ `as_duas_ordens_sao_livres`: todo par (torção, curvatura) num ponto é realizado; uma ordem não dá a outra.
* ★★★★ `a_volta_fecha_em_alguma_geometria`: o fecho em `±t` de `AsDuasOrdensNoTempoModular` acontece.
* ★★★★ `a_escala_dos_relogios_e_a_torcao_tracial`: reescalar os relógios por `√F` sem mudar o transporte dá, na 1ª ordem, a
  torção tracial do kernel com `A = dF/(2F)` (`CartanTracialSupplier`).

Quando os estados são UMA família com os relógios na mesma álgebra, a regra sai dela: `AConexaoSaiDosEstados`. O que resta
(o sinal do tempo no espaço dos relógios) está em `OSinalDoTempoNosRelogios`; ele sai do fluxo modular das cunhas em
`OSinalDoTempoSaiDoFluxo`.

Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.AParedeDoTransporte

open Matrix Filter Topology ChatgptAudit
open TGLExt.OCocicloDeConnesEmOrdens TGLExt.ATetradaEAConexaoDeSpin TGLExt.ATorcaoEACurvaturaPeloCociclo
open TGLExt.ALeiDeCampoPelasDuasOrdens TGLExt.AsDuasOrdensNoTempoModular

noncomputable section

open scoped Matrix.Norms.Operator

/-! ## 1. Sem transporte não há curvatura -/

/-- [DEF] SEM TRANSPORTE: a conexão nula, cada perna comparada como está. -/
def semTransporte : ConnectionField4 := fun _ _ => 0

theorem conexaoEm_sem (u y : Coordinate4) : conexaoEm semTransporte u y = 0 := by
  simp [conexaoEm, semTransporte]

theorem curvatura_sem (x u w : Coordinate4) : curvatura semTransporte x u w = 0 := by
  have h : ∀ u, conexaoEm semTransporte u = fun _ => 0 := fun u => funext fun y => conexaoEm_sem u y
  have k : ∀ μ, tensorFieldJet (fun _ => 0) x μ = 0 := fun μ => by
    ext i j
    simp [tensorFieldJet, coordinatePartial]
  unfold curvatura aoLongo
  rw [h, h]
  simp [k]

theorem torcao_sem (E : TensorField4) (x u w : Coordinate4) :
    torcao E semTransporte x u w = aoLongo E x u *ᵥ w - aoLongo E x w *ᵥ u := by
  unfold torcao
  rw [conexaoEm_sem, conexaoEm_sem, Matrix.zero_mul, add_zero, add_zero]

variable {n : Type} [Fintype n] [DecidableEq n] (L : Leitura n)

/-- ★★★★ A PAREDE, PRIMEIRA FACE: sem transporte, o cociclo da volta é `1` para todo lado `s` e todo `t`. O estado
global sozinho não tem segunda ordem. -/
theorem sem_transporte_a_volta_e_um (E : TensorField4) (x u w v : Coordinate4) (s t : ℝ) :
    cocicloDaVolta L E semTransporte x u w v s t = 1 := by
  refine (L.cociclo_trivial_sse _ _).mpr ?_ t
  unfold volta
  simp only [conexaoEm_sem, smul_zero, neg_zero, NormedSpace.exp_zero, Matrix.mul_one, Matrix.one_mulVec]

/-- ★★★★ O MESMO PARA QUALQUER FAMÍLIA GLOBAL DE ESTADOS e qualquer polígono fechado de pontos: o produto dos cociclos é
`1` em todo `t`. -/
theorem a_familia_global_nao_tem_volta {X : Type} (ρ : X → Matrix n n ℂ) (a : X) (l : List X) (t : ℝ) :
    aoLongoDosEstados (ρ a) (l.map ρ ++ [ρ a]) t = 1 := o_estado_global_nao_tem_volta _ _ t

/-! ## 2. Os mesmos estados, duas geometrias -/

theorem sem_transporte_e_de_lorentz (U : Set Coordinate4) :
    SmoothConnectionOn U semTransporte ∧ DeLorentz U semTransporte := by
  constructor
  · intro μ i j
    exact contDiffOn_const
  · intro x _ μ
    simp [semTransporte]

/-- ★★★★ SEM TRANSPORTE, A GEOMETRIA FICA NA PRIMEIRA ORDEM: a primeira ordem do cociclo é o relógio de `−dE(u,w)`. -/
theorem sem_transporte_so_ha_torcao (E : TensorField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E semTransporte x u w s))
      (-(L.relogio (aoLongo E x u *ᵥ w - aoLongo E x w *ᵥ u))) 0 := by
  rw [← torcao_sem]
  exact (a_primeira_ordem_e_a_torcao L E semTransporte x u w hE).2

/-- ★★★★ A CURVATURA NÃO SOME, MUDA DE ORDEM: se sem transporte a primeira ordem também é nula no aberto, o Riemann da
métrica é zero ali. -/
theorem as_duas_ordens_nao_somem_juntas (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (h : PrimeiraOrdemNula L U E semTransporte) (x : Coordinate4) (hx : x ∈ U)
    (i j : Fin 4) : coordinateCurvature (frameLeviCivita E D) x i j = 0 := by
  obtain ⟨hS, hL⟩ := sem_transporte_e_de_lorentz U
  have hLC := (a_primeira_ordem_nula_sse_levi_civita L U hU E D semTransporte hE hED hDE hL).mp h
  have hc := a_curvatura_afim U hU E D semTransporte hE hD hS hED hDE x hx i j
  rw [curvatura_so_ve_o_aberto U hU _ _ hLC x hx, ← curvatura_base semTransporte, curvatura_sem, Matrix.mul_zero,
    Matrix.zero_mul] at hc
  exact hc

/-- ★★★★★ **A PAREDE**: a mesma tétrada, os mesmos estados, e duas conexões suaves de Lorentz. Numa a segunda ordem é zero em
toda volta e tudo está na primeira; na outra a primeira é zero e a segunda é o tensor de Riemann da métrica. -/
theorem os_mesmos_estados_duas_geometrias (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    (SmoothConnectionOn U semTransporte ∧ DeLorentz U semTransporte ∧
      ∀ x u w v s t, cocicloDaVolta L E semTransporte x u w v s t = 1) ∧
    (SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
      PrimeiraOrdemNula L U E (conexaoDeSpin E D) ∧
      SegundaOrdemLida L U E (conexaoDeSpin E D) fun x i j => coordinateCurvature (frameLeviCivita E D) x i j) := by
  obtain ⟨a, b⟩ := sem_transporte_e_de_lorentz U
  obtain ⟨c, d, e⟩ := toda_tetrada_tem_a_primeira_ordem_nula L U hU E D hE hD hED hDE
  exact ⟨⟨a, b, sem_transporte_a_volta_e_um L E⟩, c, d, e, fun x hx i j v =>
    a_segunda_ordem_e_riemann L U hU E D _ hE hD c hED hDE d e x hx i j v⟩

/-- ★★★★★ **OS ESTADOS SOZINHOS NÃO DECIDEM A CURVATURA**: onde o Riemann da métrica não é zero, nenhuma matriz `R` lida só dos
estados é a curvatura de toda conexão de Lorentz deles. -/
theorem os_estados_sozinhos_nao_decidem (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4)
    (hR : coordinateCurvature (frameLeviCivita E D) x i j ≠ 0) :
    ¬ ∃ R : Tensor4, ∀ ω : ConnectionField4, SmoothConnectionOn U ω → DeLorentz U ω →
      curvatura ω x (Pi.single i 1) (Pi.single j 1) = R := by
  rintro ⟨R, h⟩
  obtain ⟨a, b⟩ := sem_transporte_e_de_lorentz U
  obtain ⟨c, d, -, k⟩ := a_conexao_de_spin_da_tetrada U hU E D hE hD hED hDE
  have h0 := h _ a b
  have h1 := h _ c d
  rw [curvatura_sem] at h0
  rw [← h0, curvatura_base] at h1
  have := k x hx i j
  rw [h1, Matrix.zero_mul] at this
  apply hR
  have e := congrArg (fun M => D x * M) this
  simpa only [Matrix.mul_zero, ← Matrix.mul_assoc, hDE x hx, Matrix.one_mul] using e.symm

/-! ## 3. A hipótese que falta, e só ela -/

/-- ★★★★★ **A HIPÓTESE QUE FALTA É A REGRA DE TRANSPORTE, E A PRIMEIRA ORDEM NULA A FIXA**: entre as conexões de Lorentz, a
primeira ordem do cociclo é nula em `U` se e só se a conexão é a conexão de spin da tétrada. -/
theorem a_primeira_ordem_nula_fixa_o_transporte (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    PrimeiraOrdemNula L U E ω ↔ ∀ x ∈ U, ω x = conexaoDeSpin E D x := by
  rw [a_primeira_ordem_nula_sse_levi_civita L U hU E D ω hE hED hDE hL]
  refine forall₂_congr fun x hx => ?_
  constructor
  · intro h
    funext i
    have e := congrFun h i
    unfold conexaoAfim at e
    unfold conexaoDeSpin
    rw [← e, ← Matrix.mul_assoc, hED x hx, Matrix.one_mul, add_sub_cancel_left, Matrix.mul_assoc, hED x hx,
      Matrix.mul_one]
  · intro h
    rw [← conexaoAfim_de_spin E D x (hDE x hx)]
    unfold conexaoAfim
    rw [h]

/-! ## 4. As duas ordens são livres uma da outra -/

/-- [DEF] O campo afim `C + ½ Σ_ν y^ν M_ν`. -/
def campoRadial (C : Tensor4) (M : Fin 4 → Tensor4) : TensorField4 := fun y => C + (1 / 2 : ℝ) • ∑ ν, y ν • M ν

theorem campoRadial_derivada (C : Tensor4) (M : Fin 4 → Tensor4) (x : Coordinate4) (a b : Fin 4) :
    HasFDerivAt (fun y => campoRadial C M y a b)
      ((1 / 2 : ℝ) • ∑ ν, (M ν a b) • (ContinuousLinearMap.proj ν : Coordinate4 →L[ℝ] ℝ)) x := by
  have e : (fun y => campoRadial C M y a b) = fun y =>
      C a b + ((1 / 2 : ℝ) • ∑ ν, (M ν a b) • (ContinuousLinearMap.proj ν : Coordinate4 →L[ℝ] ℝ)) y := by
    funext y
    simp [campoRadial, Matrix.sum_apply, mul_comm]
  rw [e]
  exact (ContinuousLinearMap.hasFDerivAt _).const_add _

theorem campoRadial_jato (C : Tensor4) (M : Fin 4 → Tensor4) (x : Coordinate4) (i : Fin 4) :
    tensorFieldJet (campoRadial C M) x i = (1 / 2 : ℝ) • M i := by
  ext a b
  unfold tensorFieldJet coordinatePartial
  rw [(campoRadial_derivada C M x a b).fderiv]
  simp [Pi.single_apply]

theorem campoRadial_suave (U : Set Coordinate4) (C : Tensor4) (M : Fin 4 → Tensor4) :
    SmoothMatrixOn U (campoRadial C M) := by
  intro a b
  have e : (fun y => campoRadial C M y a b) = fun y =>
      C a b + ((1 / 2 : ℝ) • ∑ ν, (M ν a b) • (ContinuousLinearMap.proj ν : Coordinate4 →L[ℝ] ℝ)) y := by
    funext y
    simp [campoRadial, Matrix.sum_apply, mul_comm]
  rw [e]
  exact (contDiff_const.add (ContinuousLinearMap.contDiff _)).contDiffOn

/-- ★★★★ TODO PAR (TORÇÃO, CURVATURA) É REALIZADO: dados `T₀(i,j)` antissimétrico e `R₀(i,j)` antissimétrico, existem tétrada e
conexão suaves, com `E(0) = 1`, cuja primeira ordem na origem é `T₀` e cuja segunda ordem é `R₀`. Uma ordem não dá a outra. -/
theorem as_duas_ordens_sao_livres (T0 : Fin 4 → Fin 4 → Coordinate4) (R0 : Fin 4 → Fin 4 → Tensor4)
    (hT : ∀ i j, T0 j i = -T0 i j) (hR : ∀ i j, R0 j i = -R0 i j) :
    ∃ (E : TensorField4) (ω : ConnectionField4), SmoothMatrixOn Set.univ E ∧ SmoothConnectionOn Set.univ ω ∧
      E 0 = 1 ∧ (∀ y μ, ω y μ ∈ Submodule.span ℝ (Set.range fun p : Fin 4 × Fin 4 => R0 p.1 p.2)) ∧
      (∀ i j, torcao E ω 0 (Pi.single i 1) (Pi.single j 1) = T0 i j) ∧
      ∀ i j, curvatura ω 0 (Pi.single i 1) (Pi.single j 1) = R0 i j := by
  let E : TensorField4 := campoRadial 1 fun ν => Matrix.of fun a μ => T0 ν μ a
  let ω : ConnectionField4 := fun y μ => campoRadial 0 (fun ν => R0 ν μ) y
  have w0 : ∀ μ, ω 0 μ = 0 := fun μ => by simp [ω, campoRadial]
  refine ⟨E, ω, campoRadial_suave _ _ _, fun μ => campoRadial_suave _ _ _, by simp [E, campoRadial], ?_, ?_, ?_⟩
  · intro y μ
    simp only [ω, campoRadial, zero_add]
    exact Submodule.smul_mem _ _ (Submodule.sum_mem _ fun ν _ => Submodule.smul_mem _ _
      (Submodule.subset_span ⟨(ν, μ), rfl⟩))
  · intro i j
    rw [torcao_base]
    funext a
    have h1 : tensorFieldJet E 0 i a j = (1 / 2 : ℝ) * T0 i j a := by
      rw [show tensorFieldJet E 0 i = _ from campoRadial_jato _ _ _ _]
      rfl
    have h2 : tensorFieldJet E 0 j a i = (1 / 2 : ℝ) * T0 j i a := by
      rw [show tensorFieldJet E 0 j = _ from campoRadial_jato _ _ _ _]
      rfl
    simp only [w0, Matrix.zero_mul, add_zero, h1, h2, hT i j, Pi.neg_apply]
    ring
  · intro i j
    rw [curvatura_base]
    unfold coordinateCurvature connectionFirstJet connectionCurvatureJet
    simp only [w0]
    have h1 : tensorFieldJet (fun y => ω y j) 0 i = (1 / 2 : ℝ) • R0 i j := campoRadial_jato _ _ _ _
    have h2 : tensorFieldJet (fun y => ω y i) 0 j = (1 / 2 : ℝ) • R0 j i := campoRadial_jato _ _ _ _
    simp only [h1, h2, hR i j, Matrix.zero_mul]
    module

/-- ★★★★ HÁ GEOMETRIA ONDE A VOLTA FECHA: para todo `t ≠ 0` existem tétrada e conexão suaves com a volta do cociclo
transportado fechada em `±t` na origem, em todos os planos coordenados. A curvatura ali é `4t²·(e_i ∧ e_j)`. -/
theorem a_volta_fecha_em_alguma_geometria (K : LeituraDeClifford n) {t : ℝ} (ht : t ≠ 0) :
    ∃ (E : TensorField4) (ω : ConnectionField4), SmoothMatrixOn Set.univ E ∧ SmoothConnectionOn Set.univ ω ∧
      E 0 = 1 ∧ (∀ y μ, (ω y μ)ᵀ = -ω y μ) ∧
      (∀ i j, Fecha K E ω 0 (Pi.single i 1) (Pi.single j 1) t ∧ Fecha K E ω 0 (Pi.single i 1) (Pi.single j 1) (-t)) ∧
      ∀ i j, curvatura ω 0 (Pi.single i 1) (Pi.single j 1) =
        (4 * t ^ 2) • (Matrix.vecMulVec (Pi.single i 1) (Pi.single j 1) -
          Matrix.vecMulVec (Pi.single j 1) (Pi.single i 1)) := by
  obtain ⟨E, ω, hE, hω, hE0, hs, hT, hR⟩ := as_duas_ordens_sao_livres (fun _ _ => 0)
    (fun i j => (4 * t ^ 2) • (Matrix.vecMulVec (Pi.single i 1) (Pi.single j 1) -
          Matrix.vecMulVec (Pi.single j 1) (Pi.single i 1))) (fun _ _ => by simp) (fun i j => by module)
  have ant : ∀ y μ, (ω y μ)ᵀ = -ω y μ := by
    intro y μ
    refine Submodule.span_induction (p := fun M _ => Mᵀ = -M) ?_ (by simp) ?_ ?_ (hs y μ)
    · rintro _ ⟨p, rfl⟩
      simp only [Matrix.transpose_smul, Matrix.transpose_sub, Matrix.transpose_vecMulVec]
      module
    · intro M N _ _ hM hN
      rw [Matrix.transpose_add, hM, hN, neg_add]
    · intro r M _ hM
      rw [Matrix.transpose_smul, hM, smul_neg]
  refine ⟨E, ω, hE, hω, hE0, ant, fun i j => ?_, hR⟩
  refine (a_segunda_ordem_em_t_e_a_curvatura K E ω 0 _ _
    (derivavel_da_tetrada Set.univ isOpen_univ E hE 0 trivial)
    (derivavel_da_conexao Set.univ isOpen_univ ω hω 0 trivial) (Filter.Eventually.of_forall ant) ht).mpr ⟨hT i j, ?_⟩
  rw [hR, hE0, Matrix.one_mulVec, Matrix.one_mulVec]

/-! ## 5. A escala dos relógios é a torção tracial -/

/-- ★★★★ A TORÇÃO TRACIAL DA TGL É PRIMEIRA ORDEM: se os relógios são reescalados por `√F` e o transporte não muda, a
primeira ordem do cociclo é a torção tracial do kernel com `A = dF/(2F)`. -/
theorem a_escala_dos_relogios_e_a_torcao_tracial (E D : TensorField4) (ω : ConnectionField4) (F : Coordinate4 → ℝ)
    (x : Coordinate4) (hED : D x * E x = 1) (hF : 0 < F x) (dF : DifferentiableAt ℝ F x)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (hT : ∀ u w, torcao E ω x u w = 0) (b c a : Fin 4) :
    (((Real.sqrt (F x))⁻¹ • D x) *ᵥ
      torcao (fun y => Real.sqrt (F y) • E y) ω x (Pi.single b 1) (Pi.single c 1)) a =
      TracialTorsion.torsion (CartanTracialSupplier.cartanA (F x) fun μ => coordinatePartial F x μ) a c b := by
  have hf : DifferentiableAt ℝ (fun y => Real.sqrt (F y)) x := dF.sqrt hF.ne'
  have pf : ∀ μ, coordinatePartial (fun y => Real.sqrt (F y)) x μ =
      Real.sqrt (F x) * CartanTracialSupplier.cartanA (F x) (fun μ => coordinatePartial F x μ) μ := by
    intro μ
    unfold coordinatePartial CartanTracialSupplier.cartanA
    rw [(dF.hasFDerivAt.sqrt hF.ne').fderiv]
    have h2 : Real.sqrt (F x) ≠ 0 := (Real.sqrt_pos.mpr hF).ne'
    simp only [_root_.smul_apply, smul_eq_mul]
    have h3 : Real.sqrt (F x) * Real.sqrt (F x) = F x := Real.mul_self_sqrt hF.le
    field_simp
    rw [pow_two, h3, mul_comm]
  have pj : ∀ μ, tensorFieldJet (fun y => Real.sqrt (F y) • E y) x μ =
      (Real.sqrt (F x) * CartanTracialSupplier.cartanA (F x) (fun μ => coordinatePartial F x μ) μ) • E x +
        Real.sqrt (F x) • tensorFieldJet E x μ := by
    intro μ
    rw [← pf, tensorFieldJet_smul _ E x hf hE]
  have t0 := (torcao_nula_sse_base E ω x).mp hT
  set A := CartanTracialSupplier.cartanA (F x) (fun μ => coordinatePartial F x μ) with hAdef
  set f := Real.sqrt (F x) with hfdef
  have h2 : f ≠ 0 := (Real.sqrt_pos.mpr hF).ne'
  have e : torcao (fun y => Real.sqrt (F y) • E y) ω x (Pi.single b 1) (Pi.single c 1) =
      f • (A b • (E x *ᵥ Pi.single c 1) - A c • (E x *ᵥ Pi.single b 1)) := by
    rw [torcao_base]
    funext k
    have r : ∀ μ ν, (tensorFieldJet (fun y => Real.sqrt (F y) • E y) x μ + ω x μ * (Real.sqrt (F x) • E x)) k ν =
        f * A μ * E x k ν + f * (tensorFieldJet E x μ + ω x μ * E x) k ν := by
      intro μ ν
      rw [pj, Matrix.mul_smul]
      simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
      ring
    have q := t0 b c k
    simp only [r]
    rw [q]
    simp only [Matrix.mulVec_single_one, Pi.smul_apply, Pi.sub_apply, Matrix.col_apply, smul_eq_mul]
    ring
  rw [e, Matrix.smul_mulVec, Matrix.mulVec_smul, smul_smul, inv_mul_cancel₀ h2, one_smul, Matrix.mulVec_sub,
    Matrix.mulVec_smul, Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, hED, Matrix.one_mulVec,
    Matrix.one_mulVec]
  unfold TracialTorsion.torsion TracialTorsion.kd
  simp [Pi.single_apply]

end

end TGLExt.AParedeDoTransporte
