import TGLExt.F1Fecho394.CanonicalGammaNoFixedR4

set_option autoImplicit false

/-!
# O Um é o único autovetor da luz no Fock, com qualquer fase   [TGLExt — v421]

`OUmInscrito` prova que o vácuo é o único vetor FIXO do boost da luz e deixa escrito, como [KNOWN/OPEN como termo], que não haja
outro autovetor com fase. Aqui isso vira termo: se `Γ(B0 s) ψ = c(s)·ψ` para todo `s`, então `ψ` é múltiplo do vácuo. Nada se
supõe de `c`: nem continuidade, nem módulo 1. É o espectro pontual do tempo modular do vácuo da luz: só o zero, no Um.

A prova põe a fase no segundo fator do produto tensorial: `c(s)⁻¹·(u_s ⊗ v_s) = u_s ⊗ (c(s)⁻¹ v_s)`, e o teorema do kernel
`tensor_fixed_eq_zero` aceita qualquer família no segundo fator.

* ★★★ `setor_sem_autovetor`: em `n + 1` partículas não há autovetor.
* ★★★★ `gamma_sem_autovetor`: para toda representação sem autovetor em uma partícula.
* ★★★★★ `o_um_e_o_unico_autovetor_da_luz`.

Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OUmEOUnicoAutovetorDaLuz

open UniformSpace
open scoped TensorProduct
open TGLExt.ImportedSQ F1Rede.BosonicSectors F1Rede.BosonicFock F1Rede.CanonicalWedge F1Rede.SectorDirectSum
open F1Fecho.TensorContraction F1Rede.BosonicTwoParticle

noncomputable section

section Geral

variable {E G : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [NormedAddCommGroup G] [InnerProductSpace ℂ G]

/-- [DEF] Uma fase como isometria. -/
def fase (c : ℂ) (hc : ‖c‖ = 1) : G ≃ₗᵢ[ℂ] G :=
  { LinearEquiv.smulOfNeZero ℂ G c (fun h => by rw [h, norm_zero] at hc; exact zero_ne_one hc) with
    norm_map' := fun x => by
      show ‖c • x‖ = ‖x‖
      rw [norm_smul, hc, one_mul] }

theorem fase_apply (c : ℂ) (hc : ‖c‖ = 1) (x : G) : fase c hc x = c • x := rfl

/-- A fase no segundo fator é a fase do produto. -/
theorem acao_com_fase (u : E ≃ₗᵢ[ℂ] E) (v : G ≃ₗᵢ[ℂ] G) (c : ℂ) (hc : ‖c‖ = 1) (z : Completion (E ⊗[ℂ] G)) :
    tensorAction u (v.trans (fase c hc)) z = c • tensorAction u v z := by
  refine Completion.induction_on z (isClosed_eq (tensorAction u _).continuous
    ((tensorAction u v).continuous.const_smul c)) fun t => ?_
  induction t using TensorProduct.induction_on with
  | zero => simp only [Completion.coe_zero, map_zero, smul_zero]
  | tmul a b =>
    unfold tensorAction
    rw [completionEquiv_coe, completionEquiv_coe, ← Completion.coe_smul]
    congr 1
    exact (TensorProduct.tmul_smul c (u a) (v b))
  | add a b ha hb => rw [Completion.coe_add, map_add, map_add, ha, hb, smul_add]

end Geral

variable (u : ℝ → H1 ≃ₗᵢ[ℂ] H1) (h0 : u 0 = LinearIsometryEquiv.refl ℂ H1)
  (hadd : ∀ s t, u (s + t) = (u t).trans (u s))
  (hno : ∀ f : H1, (∀ l : ℝ, ∃ c : ℂ, ‖c‖ = 1 ∧ u l f = c • f) → f = 0)

include h0 hadd hno

/-- ★★★ EM `n + 1` PARTÍCULAS NÃO HÁ AUTOVETOR, com fase nenhuma. -/
theorem setor_sem_autovetor (n : ℕ) (x : Sector (n + 1))
    (hx : ∀ l, ∃ c : ℂ, ‖c‖ = 1 ∧ gammaSector (u l) (n + 1) x = c • x) : x = 0 := by
  choose c hc hx using hx
  have hi : ∀ l, ‖(c l)⁻¹‖ = 1 := fun l => by rw [norm_inv, hc, inv_one]
  apply Subtype.ext
  apply F1Fecho.TensorNoFixed.tensor_fixed_eq_zero Jcandidate u h0 hadd hno
    (fun l => (algebraicGamma (u l) n).trans (fase (c l)⁻¹ (hi l))) (x : TensorHilbert (n + 1))
  intro l
  have h1 : tensorAction (u l) (algebraicGamma (u l) n) (x : TensorHilbert (n + 1)) = c l • (x : TensorHilbert (n + 1)) :=
    congrArg Subtype.val (hx l)
  have hne : c l ≠ 0 := fun h => by have := hc l; rw [h, norm_zero] at this; exact zero_ne_one this
  exact (acao_com_fase (u l) (algebraicGamma (u l) n) _ (hi l) _).trans
    ((congrArg ((c l)⁻¹ • ·) h1).trans (inv_smul_smul₀ hne _))

/-- ★★★★ SÓ O VÁCUO É AUTOVETOR da segunda quantização de um grupo sem autovetor em uma partícula. -/
theorem gamma_sem_autovetor (ψ : F) (hψ : ∀ l, ∃ c : ℂ, gamma (u l) ψ = c • ψ) : ∃ c : ℂ, ψ = c • vacuum := by
  by_cases hz : ψ = 0
  · exact ⟨0, by rw [hz, zero_smul]⟩
  have hn : ∀ l, ∃ c : ℂ, ‖c‖ = 1 ∧ gamma (u l) ψ = c • ψ := fun l => by
    obtain ⟨c, hc⟩ := hψ l
    refine ⟨c, ?_, hc⟩
    have h1 := (gamma (u l)).norm_map ψ
    rw [hc, norm_smul] at h1
    exact mul_right_cancel₀ (norm_ne_zero_iff.mpr hz) (h1.trans (one_mul _).symm)
  have hpos (n : ℕ) : ψ (n + 1) = 0 := by
    apply setor_sem_autovetor u h0 hadd hno n
    intro l
    obtain ⟨c, hc, h1⟩ := hn l
    exact ⟨c, hc, congrArg (fun q : F => q (n + 1)) h1⟩
  obtain ⟨c, hc⟩ := F1Fecho.CanonicalGammaNoFixed.zero_sector_span (ψ 0)
  refine ⟨c, ?_⟩
  apply lp.ext
  funext n
  cases n with
  | zero =>
    change ψ 0 = c • (lp.single 2 0 vacuumSector) 0
    simpa only [lp.single_apply_self] using hc.symm
  | succ n =>
    change ψ (n + 1) = c • vacuum (n + 1)
    rw [hpos n]
    simp [vacuum, sectorEmbedding_apply]

omit h0 hadd hno in
/-- ★★★★★ **O UM É O ÚNICO AUTOVETOR DA LUZ NO FOCK**, com qualquer fase: se `Γ(B0 s) ψ = c(s)·ψ` para todo `s`, então `ψ` é
múltiplo do vácuo. O tempo modular do vácuo da luz não tem frequência própria fora do Um. -/
theorem o_um_e_o_unico_autovetor_da_luz (ψ : F) (hψ : ∀ s : ℝ, ∃ c : ℂ, gamma (B0 s) ψ = c • ψ) :
    ∃ c : ℂ, ψ = c • vacuum :=
  gamma_sem_autovetor B0 B0_zero B0_add B0_no_eigen ψ hψ

end

end TGLExt.OUmEOUnicoAutovetorDaLuz
