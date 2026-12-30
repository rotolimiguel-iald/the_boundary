import TGLExt.OClausiusLocalEALeiNoPonto
import TGLExt.AInclusaoModularMeioLateral

/-!
# A rede de cunhas tangentes do atlas curvo, com Bisognano–Wichmann e KMS

Caso curvo da ponte com Einstein. Sobre `OClausiusLocalEALeiNoPonto` e `AInclusaoModularMeioLateral`.
Em cada ponto `x` de cada carta do registro gravitacional, a moldura `e` do ponto
(`ACinematicaDoAtlasCurvo.moldura`) lê o espaço tangente como o espaço de Minkowski. Este módulo lê, em
cada ponto, as cunhas desse espaço tangente como cunhas da rede do campo de Maxwell livre no espaço
plano. As álgebras são as dessa única rede plana, com translação nula: cada uma depende só de `L`, não
de `x`, do registro nem da fonte.

1. Toda cunha de Lorentz tangente, de qualquer das quatro componentes, lida na moldura, está na família
   de cunhas tangentes do ponto (`toda_cunha_de_lorentz_na_moldura`), e a cunha tangente lida na moldura
   é a cunha `L·W_R` da rede plana, ponto a ponto nas coordenadas (`a_cunha_tangente_e_a_da_rede`).
2. A rede de cunhas tangentes: a cada cunha tangente de cada ponto a rede plana de Maxwell dá a álgebra
   da cunha `L·W_R`, com o vácuo cíclico e separador, a condição KMS a `β = 1` para o fluxo da cunha,
   a forma de Bisognano–Wichmann (o fluxo modular é o impulso da cunha) e a mesma temperatura em toda
   cunha (`a_rede_de_cunhas_tangentes`).
3. O horizonte local de Rindler de toda tela: para toda tela `(i, x, d)` do atlas há uma cunha tangente
   `L·W_R` em `x` com `L⁻¹ e d = (1, 1, 0, 0)`, o gerador do horizonte da cunha direita; o
   gerador está na borda da cunha, é nulo e é limite de pontos da cunha; e a rede dá a essa cunha as
   três pernas, KMS e BW (`toda_tela_e_horizonte_de_uma_cunha_tangente`).
4. Parede (`a_rede_tangente_nao_decide_clausius`): a moldura de um ponto só lê a métrica do ponto
   (`a_moldura_so_le_a_metrica`). O vácuo plano e o feixe de luz (`OClausiusLocalEALeiNoPonto`) têm a
   mesma métrica, logo as mesmas molduras, as mesmas cunhas tangentes e, em toda tela, a mesma cunha
   da rede com as três pernas, KMS e BW; no vácuo a H3 nomeada vale, no feixe ela falha. A rede de
   cunhas tangentes com BW e KMS não decide o predicado de Clausius: o que falta é a lei de campo no
   ponto (`OClausiusLocalEALeiNoPonto.a_h3_nomeada_sse_a_lei_no_ponto`).

Estatuto: [REAL] o compilado. A rede é a do espaço tangente (a rede de Minkowski lida pela moldura em
cada ponto), não uma rede de álgebras sobre o espaço-tempo curvo: Bisognano–Wichmann e KMS são os do
campo livre no espaço plano. [OPEN]: a rede sobre a variedade curva, com estados de Hadamard (a
dinâmica do caso curvo); a covariância local do predicado de Clausius; a solução global da lei de
campo.
-/
set_option autoImplicit false
set_option maxHeartbeats 2400000

namespace TGLExt.ARedeDeCunhasTangentes

open Matrix Set TGLExt ChatgptAudit
open ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius ChatgptAudit.GravitationalRecord
open ChatgptAudit.F23CurvedFieldLigand
open TGLExt.ImportedSQ F1Fecho.MaxwellGlobal F1Fecho.MaxwellLocalization F1Fecho.OrbitalSpatial
open F1Fecho.OrbitalScreen F1Fecho.SpacetimeLorentz TGLExt.CunhasCovariantes
open TGLExt.OImpulsoDaCunha TGLExt.OFluxoModularEOImpulso TGLExt.OVacuoNaCunhaTransformada
open ChatgptAudit.WignerOrbit016 ChatgptAudit.WignerRapidityMeasure016
open TGLExt.AAssinaturaEOGrupoDasCunhas TGLExt.ACinematicaDoAtlasCurvo TGLExt.QuedaSemGeometria
open TGLExt.OClausiusLocalEALeiNoPonto

noncomputable section

/-! ## 1. As cunhas tangentes e as cunhas da rede plana -/

/-- A cunha tangente `L·W_R` lida na moldura `e`: `{v | L⁻¹ e v ∈ cunha direita}`. -/
def cunhaNaMoldura (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp) : Set (Fin 4 → ℝ) :=
  {v | (L⁻¹).val *ᵥ (e *ᵥ v) ∈ cunhaTangente}

/-- [KERNEL] ★★ TODA CUNHA DE LORENTZ TANGENTE ESTÁ NA FAMÍLIA DO PONTO: para todo `L` de Lorentz (das
    quatro componentes), a cunha `L·W_R` lida na moldura `e` é uma cunha tangente da família
    `cunhasNaMoldura e`. Se `L₀₀ < 0`, é a mesma cunha de `L·T`, que é ortócrona. -/
theorem toda_cunha_de_lorentz_na_moldura (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp) :
    cunhaNaMoldura e L ∈ cunhasNaMoldura e := by
  rcases lt_or_gt_of_ne (entrada_temporal_nao_nula L) with hneg | hpos
  · have hval : (L * reversao).val 0 0 = - L.val 0 0 := by
      rw [lorentzGrp_mul_val]
      simp [reversao, reversaoMat, Matrix.mul_diagonal]
    refine ⟨L * reversao, (o_grupo_das_cunhas_e_o_ortocrono _).2 (by rw [hval]; linarith), ?_⟩
    ext v
    simp only [cunhaNaMoldura, Set.mem_setOf_eq]
    rw [_root_.mul_inv_rev L reversao, lorentzGrp_mul_val reversao⁻¹ L⁻¹, ← Matrix.mulVec_mulVec,
      reversao_inv_val, reversao_tangente]
  · exact ⟨L, (o_grupo_das_cunhas_e_o_ortocrono L).2 hpos, rfl⟩

theorem mulVec_lorentz_inv (L : LorentzGrp) (v : Fin 4 → ℝ) :
    L.val *ᵥ ((L⁻¹).val *ᵥ v) = v := by
  rw [Matrix.mulVec_mulVec, ← lorentzGrp_mul_val, mul_inv_cancel, lorentzGrp_one_val,
    Matrix.one_mulVec]

/-- [KERNEL] ★ A cunha da rede plana `L·W_R`, nas coordenadas: `x ∈ L·W_R ↔ L⁻¹ x ∈ cunha direita`. -/
theorem cunha_da_rede_nas_coordenadas (L : LorentzGrp) (x : Spacetime) :
    x ∈ action L '' physicalRightWedge ↔ (L⁻¹).val *ᵥ (fun i => x i) ∈ cunhaTangente := by
  constructor
  · rintro ⟨y, hy, rfl⟩
    have h1 : (fun i => action L y i) = L.val *ᵥ (fun i => y i) := action_apply L y
    show |((L⁻¹).val *ᵥ (fun i => action L y i)) 0| < ((L⁻¹).val *ᵥ (fun i => action L y i)) 1
    rw [h1, inv_mulVec_lorentz]
    exact hy
  · intro h
    refine ⟨action L⁻¹ x, ?_, ?_⟩
    · have h1 : (fun i => action L⁻¹ x i) = (L⁻¹).val *ᵥ (fun i => x i) := action_apply L⁻¹ x
      show |action L⁻¹ x 0| < action L⁻¹ x 1
      rw [show action L⁻¹ x 0 = ((L⁻¹).val *ᵥ (fun i => x i)) 0 from congrFun h1 0,
        show action L⁻¹ x 1 = ((L⁻¹).val *ᵥ (fun i => x i)) 1 from congrFun h1 1]
      exact h
    · have h2 : (fun i => action L (action L⁻¹ x) i) = (fun i => x i) := by
        rw [action_apply L (action L⁻¹ x), action_apply L⁻¹ x, mulVec_lorentz_inv]
      exact PiLp.ext (fun i => congrFun h2 i)

/-- [KERNEL] ★★ A CUNHA TANGENTE É A CUNHA DA REDE: `v` está na cunha tangente `L·W_R` lida na
    moldura `e` se e só se o ponto de coordenadas `e v` está na cunha `L·W_R` da rede plana. -/
theorem a_cunha_tangente_e_a_da_rede (e : Matrix (Fin 4) (Fin 4) ℝ) (L : LorentzGrp)
    (v : Fin 4 → ℝ) :
    v ∈ cunhaNaMoldura e L ↔ coordinateEquiv.symm (e *ᵥ v) ∈ action L '' physicalRightWedge := by
  rw [cunha_da_rede_nas_coordenadas]
  rfl

/-! ## 2. A rede de cunhas tangentes -/

/-- O elemento da rede plana para a cunha `L·W_R` com o vértice no ponto (translação nula). -/
def elementoDaRede (L : generatedLorentz) : PoincareEl := ⟨L, 0⟩

theorem regiao_do_elemento (L : generatedLorentz) :
    (elementoDaRede L).region physicalRightWedge = action L.val '' physicalRightWedge := by
  ext x
  show x - 0 ∈ action L.val '' physicalRightWedge ↔ x ∈ action L.val '' physicalRightWedge
  rw [sub_zero]

/-- As três pernas, KMS, Bisognano–Wichmann e a temperatura do impulso, para a cunha
    `g.region W_R` da rede plana de Maxwell. -/
def PernasKMSEBW (g : PoincareEl) : Prop :=
  (Dense ((Submodule.span ℂ
      ((fun A : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F => A F1Rede.BosonicFock.vacuum) ''
        (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) :
          Set (F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F))) :
        Submodule ℂ F1Rede.BosonicFock.F) : Set F1Rede.BosonicFock.F) ∧
    (∀ B : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
      B ∈ F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) →
        B F1Rede.BosonicFock.vacuum = 0 → B = 0) ∧
    KMSBody (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)))
      F1Rede.BosonicFock.vacuum (fluxoDaCunha g) 1) ∧
  ORDEM016.D6.PairTomitaAnalyticRealizationMeasured
    (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge))).toStarSubalgebra
    F1Rede.BosonicFock.vacuum
    (((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
      (F1Rede.BosonicFock.gamma g.unitary))
    (fun t => F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * (-t))).unitary)) ∧
  KMSBody (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)))
    F1Rede.BosonicFock.vacuum
    (fun t => F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * t)).unitary)) 1

/-- [KERNEL] Toda cunha da família da rede plana tem as três pernas, KMS, BW e a temperatura do
    impulso. -/
theorem pernas_kms_e_bw (g : PoincareEl) : PernasKMSEBW g :=
  ⟨as_tres_pernas_em_toda_cunha g, bisognano_wichmann_em_toda_cunha g,
    TGLExt.AInclusaoModularMeioLateral.a_temperatura_e_a_mesma_em_toda_cunha g⟩

/-- [KERNEL] ★★★ A REDE DE CUNHAS TANGENTES DO ATLAS CURVO: em todo ponto `x` de toda carta, para todo
    `L` do grupo das cunhas, a cunha tangente `L·W_R` lida na moldura do ponto está na família de cunhas
    tangentes do ponto, é a cunha `L·W_R` da rede plana nas coordenadas da moldura, e a rede dá a ela o
    vácuo cíclico e separador, KMS a `β = 1`, Bisognano–Wichmann e a mesma temperatura do impulso. -/
theorem a_rede_de_cunhas_tangentes {ι : Type} (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i)) (i : ι) (x : Coordinate4) (L : generatedLorentz) :
    cunhaNaMoldura (moldura (R i) x) L.val ∈ cunhasNaMoldura (moldura (R i) x) ∧
      (∀ v, v ∈ cunhaNaMoldura (moldura (R i) x) L.val ↔
        coordinateEquiv.symm (moldura (R i) x *ᵥ v) ∈
          (elementoDaRede L).region physicalRightWedge) ∧
      PernasKMSEBW (elementoDaRede L) := by
  refine ⟨toda_cunha_de_lorentz_na_moldura _ _, ?_, pernas_kms_e_bw _⟩
  intro v
  rw [regiao_do_elemento]
  exact a_cunha_tangente_e_a_da_rede _ _ v

/-! ## 3. O horizonte local de Rindler de toda tela -/

/-- A reflexão `diag(−1, −1, 1, 1)`: leva `−(1, 1, 0, 0)` a `(1, 1, 0, 0)`. -/
def reflexaoMat : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![-1, -1, 1, 1]

theorem reflexao_isLorentz : IsLorentz reflexaoMat := by
  unfold IsLorentz reflexaoMat eta4
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Matrix.diagonal_apply]

def reflexao : LorentzGrp := ⟨reflexaoMat, reflexao_isLorentz⟩

theorem reflexao_inv_val : (reflexao⁻¹).val = reflexaoMat := by
  show lorentzInv reflexaoMat = reflexaoMat
  unfold lorentzInv reflexaoMat eta4
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Matrix.diagonal_apply]

theorem reflexao_da_nula_passada : reflexaoMat *ᵥ (-nulaBase) = nulaBase := by
  ext i
  fin_cases i <;> simp [reflexaoMat, nulaBase, Matrix.mulVec_diagonal]

/-- O gerador `(1, 1, 0, 0)` está na borda da cunha direita: não está nela, é nulo, e é limite de
    pontos dela (`(1, 1 + ε, 0, 0)`, `ε > 0`). -/
theorem o_gerador_e_borda :
    nulaBase ∉ cunhaTangente ∧ tensorQuad eta4 nulaBase = 0 ∧
      ∀ ε : ℝ, 0 < ε → nulaBase + ε • (Pi.single 1 1 : Fin 4 → ℝ) ∈ cunhaTangente := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have h' : |nulaBase 0| < nulaBase 1 := h
    simp [nulaBase] at h'
  · simp [tensorQuad, eta4, nulaBase, Matrix.mulVec, dotProduct, Fin.sum_univ_four,
      Matrix.diagonal_apply]
  · intro ε hε
    show |(nulaBase + ε • (Pi.single 1 1 : Fin 4 → ℝ)) 0| <
      (nulaBase + ε • (Pi.single 1 1 : Fin 4 → ℝ)) 1
    simp [nulaBase]
    linarith

/-- [KERNEL] ★★★ A DIREÇÃO DE TODA TELA DO ATLAS É UM GERADOR DO HORIZONTE DE UMA CUNHA
    TANGENTE COM BW E KMS: para toda tela `(i, x, d)` (direção nula não nula `d` no ponto `x`), há `L`
    de Lorentz tal que `L⁻¹ e d = (1, 1, 0, 0)`, com `e` a moldura do ponto, isto é, `e d` é a imagem
    por `L` do gerador do horizonte da cunha direita; essa cunha está na família do ponto, é a cunha `L·W_R` da rede plana nas
    coordenadas, e a rede dá a ela as três pernas, KMS, BW e a temperatura do impulso. -/
theorem toda_tela_e_horizonte_de_uma_cunha_tangente {ι : Type} (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i)) (p : H3Index U R) :
    ∃ L : LorentzGrp,
      (L⁻¹).val *ᵥ (moldura (R p.1.1) p.1.2.1 *ᵥ p.1.2.2) = nulaBase ∧
      cunhaNaMoldura (moldura (R p.1.1) p.1.2.1) L ∈ cunhasNaMoldura (moldura (R p.1.1) p.1.2.1) ∧
      (∀ v, v ∈ cunhaNaMoldura (moldura (R p.1.1) p.1.2.1) L ↔
        coordinateEquiv.symm (moldura (R p.1.1) p.1.2.1 *ᵥ v) ∈ action L '' physicalRightWedge) ∧
      ∃ g : PoincareEl, g.region physicalRightWedge = action L '' physicalRightWedge ∧
        PernasKMSEBW g := by
  obtain ⟨⟨i, x, d⟩, hx, hd, hn⟩ := p
  change x ∈ U i at hx
  change d ≠ 0 at hd
  change tensorQuad (recordMetric (R i) x) d = 0 at hn
  obtain ⟨he, hg⟩ := moldura_spec (R i) hx
  have hnull : tensorQuad eta4 (moldura (R i) x *ᵥ d) = 0 := by
    rw [← tensorQuad_congruence, ← hg]
    exact hn
  have hne : moldura (R i) x *ᵥ d ≠ 0 := by
    intro h
    exact hd (Matrix.eq_zero_of_mulVec_eq_zero he.ne_zero h)
  obtain ⟨σ, hσ, L₀, -, hL₀⟩ := transitivo_nas_nulas _ hnull hne
  have hgen : ∀ L : LorentzGrp, (L⁻¹).val *ᵥ (moldura (R i) x *ᵥ d) = nulaBase →
      ∃ L' : LorentzGrp,
        (L'⁻¹).val *ᵥ (moldura (R i) x *ᵥ d) = nulaBase ∧
        cunhaNaMoldura (moldura (R i) x) L' ∈ cunhasNaMoldura (moldura (R i) x) ∧
        (∀ v, v ∈ cunhaNaMoldura (moldura (R i) x) L' ↔
          coordinateEquiv.symm (moldura (R i) x *ᵥ v) ∈ action L' '' physicalRightWedge) ∧
        ∃ g : PoincareEl, g.region physicalRightWedge = action L' '' physicalRightWedge ∧
          PernasKMSEBW g := by
    intro L hL
    refine ⟨L, hL, toda_cunha_de_lorentz_na_moldura _ L, a_cunha_tangente_e_a_da_rede _ L, ?_⟩
    obtain ⟨g, hreg⟩ := toda_cunha_de_lorentz_esta_na_familia L 0
    refine ⟨g, ?_, pernas_kms_e_bw g⟩
    rw [hreg]
    ext y
    show y - 0 ∈ action L '' physicalRightWedge ↔ y ∈ action L '' physicalRightWedge
    rw [sub_zero]
  rcases hσ with rfl | rfl
  · apply hgen L₀
    rw [← hL₀, inv_mulVec_lorentz, one_smul]
  · apply hgen (L₀ * reflexao)
    rw [← hL₀, _root_.mul_inv_rev, lorentzGrp_mul_val, ← Matrix.mulVec_mulVec, inv_mulVec_lorentz,
      reflexao_inv_val, neg_one_smul, reflexao_da_nula_passada]

/-! ## 4. Parede: a rede tangente não decide Clausius -/

/-- [KERNEL] ★★ A MOLDURA SÓ LÊ A MÉTRICA: dois registros com a mesma métrica no ponto `x`, com `x` nos dois
    domínios, têm a mesma moldura em `x`, logo as mesmas cunhas tangentes e a mesma rede de cunhas em `x`. -/
theorem a_moldura_so_le_a_metrica {U U' : Set Coordinate4} (R : GravitationalResponseRecord U)
    (R' : GravitationalResponseRecord U') {x : Coordinate4} (hx : x ∈ U) (hx' : x ∈ U')
    (h : recordMetric R x = recordMetric R' x) : moldura R x = moldura R' x := by
  have key : ∀ (g g' : Matrix (Fin 4) (Fin 4) ℝ) (hg : LorentzByCongruence g)
      (hg' : LorentzByCongruence g'), g = g' → Classical.choose hg = Classical.choose hg' := by
    intro g g' hg hg' hgg
    subst hgg
    rfl
  simp only [moldura, dif_pos hx, dif_pos hx']
  exact key _ _ _ _ h

/-- [KERNEL] ★★★ PAREDE — A REDE TANGENTE NÃO DECIDE CLAUSIUS: o vácuo plano e o feixe de luz têm a
    mesma moldura em todo ponto (logo as mesmas cunhas tangentes e a mesma rede de cunhas); em toda
    tela do feixe há a cunha tangente do horizonte local com as três pernas, KMS e BW; no vácuo a H3
    nomeada vale e no feixe ela falha (para todo `η`). -/
theorem a_rede_tangente_nao_decide_clausius (eta : ℝ) :
    (∀ x : Coordinate4, moldura (AuditF23Flat.flatRecordS 0) x =
      moldura (AuditF23Flat.flatRecordS sLuz) x) ∧
    (∀ p : H3Index (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz),
      ∃ L : LorentzGrp,
        (L⁻¹).val *ᵥ (moldura (AuditF23Flat.flatRecordS sLuz) p.1.2.1 *ᵥ p.1.2.2) = nulaBase ∧
        ∃ g : PoincareEl, g.region physicalRightWedge = action L '' physicalRightWedge ∧
          PernasKMSEBW g) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS 0) (fun _ => AuditF23Flat.flatScreensS 0) ∧
    ¬ NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) := by
  refine ⟨?_, ?_, AuditF23Flat.vacuum_h3 eta, (o_feixe_de_luz eta).2.2.2.2.2.1⟩
  · intro x
    exact a_moldura_so_le_a_metrica _ _ (mem_univ x) (mem_univ x)
      (by rw [metrica_plana, metrica_plana])
  · intro p
    obtain ⟨L, hL, -, -, hg⟩ := toda_tela_e_horizonte_de_uma_cunha_tangente
      (fun _ : Unit => (univ : Set Coordinate4)) (fun _ => AuditF23Flat.flatRecordS sLuz) p
    exact ⟨L, hL, hg⟩

end

end TGLExt.ARedeDeCunhasTangentes
