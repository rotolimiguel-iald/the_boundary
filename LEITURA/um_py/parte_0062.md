<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 62 de 484 · reading edition, part 62 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 78.585 a 80.153 do um.py; bytes [4403733, 4472717) da fonte (o original exato desta faixa: `curl -L -r 4403733-4472716 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0061.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0063.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0062.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 78585    change _ = towerPi P a ((tof P N b : TowerPre P) : TowerHilbert P)
 78586    rw [towerPi_coe, lmulPre_tof_at (le_refl N) (le_refl N), tPush_self, tPush_self]
 78587    rfl
 78588  
 78589  theorem right_preserves_level {N : ℕ} (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 78590      {v : TowerHilbert P} (hv : v ∈ levelSpace P N) :
 78591      rTowerPi P a v ∈ levelSpace P N := by
 78592    obtain ⟨b,rfl⟩ := hv
 78593    refine ⟨b*a, ?_⟩
 78594    change _ = rTowerPi P a ((tof P N b : TowerPre P) : TowerHilbert P)
 78595    rw [rTowerPi_coe, rmulPre_tof_at (le_refl N) (le_refl N), tPush_self, tPush_self]
 78596    rfl
 78597  
 78598  theorem project_commutes_reducing (N : ℕ)
 78599      (T : TowerHilbert P →L[ℂ] TowerHilbert P)
 78600      (hT : ∀ v ∈ levelSpace P N, T v ∈ levelSpace P N)
 78601      (hstar : ∀ v ∈ levelSpace P N, T.adjoint v ∈ levelSpace P N)
 78602      (x : TowerHilbert P) : levelProject P N (T x) = T (levelProject P N x) := by
 78603    apply level_inner_ext (levelProject_mem _ _) (hT _ (levelProject_mem _ _))
 78604    intro b hb
 78605    rw [levelProject_inner hb, ← ContinuousLinearMap.adjoint_inner_left,
 78606      ← ContinuousLinearMap.adjoint_inner_left, levelProject_inner (hstar b hb)]
 78607  
 78608  theorem project_left (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 78609      (x : TowerHilbert P) : levelProject P N (towerPi P a x) =
 78610        towerPi P a (levelProject P N x) := by
 78611    apply project_commutes_reducing
 78612    · exact fun v hv => left_preserves_level a hv
 78613    · intro v hv
 78614      rw [← towerPi_star]
 78615      exact left_preserves_level _ hv
 78616  
 78617  theorem project_right (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 78618      (x : TowerHilbert P) : levelProject P N (rTowerPi P a x) =
 78619        rTowerPi P a (levelProject P N x) := by
 78620    apply project_commutes_reducing
 78621    · exact fun v hv => right_preserves_level a hv
 78622    · intro v hv
 78623      rw [← rTowerPi_star]
 78624      exact right_preserves_level _ hv
 78625  
 78626  theorem factor_right_apply {x : TowerHilbert P →L[ℂ] TowerHilbert P}
 78627      (hx : x ∈ theFactorObject P) {N : ℕ}
 78628      (b : Matrix (chainIdx N) (chainIdx N) ℂ) (v : TowerHilbert P) :
 78629      x (rTowerPi P b v) = rTowerPi P b (x v) :=
 78630    congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T v) (factor_comm_rTowerPi hx b)
 78631  
 78632  theorem expectation_compression (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78633      (hx : x ∈ theFactorObject P) {v : TowerHilbert P} (hv : v ∈ levelSpace P N) :
 78634      towerExpectation P N x v = levelProject P N (x v) := by
 78635    obtain ⟨b,rfl⟩ := hv
 78636    change towerExpectation P N x ((tof P N b : TowerPre P) : TowerHilbert P) =
 78637      levelProject P N (x ((tof P N b : TowerPre P) : TowerHilbert P))
 78638    rw [← rTowerPi_omega, factor_right_apply (expectation_mem_factor _ _),
 78639      factor_right_apply hx, project_right, expectation_omega]
 78640  
 78641  theorem expectation_bimodular (N : ℕ)
 78642      (a b : Matrix (chainIdx N) (chainIdx N) ℂ)
 78643      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 78644      towerExpectation P N (towerPi P a * x * towerPi P b) =
 78645        towerPi P a * towerExpectation P N x * towerPi P b := by
 78646    apply factor_eq_of_omega (expectation_mem_factor _ _)
 78647      ((theFactorObject P).mul_mem
 78648        ((theFactorObject P).mul_mem (towerPi_mem_factor _) (expectation_mem_factor _ _))
 78649        (towerPi_mem_factor _))
 78650    rw [expectation_omega]
 78651    change levelProject P N (towerPi P a (x (towerPi P b (hOmega P)))) =
 78652      towerPi P a (towerExpectation P N x (towerPi P b (hOmega P)))
 78653    rw [project_left, expectation_compression N x hx (left_preserves_level b (omega_mem_level N))]
 78654  
 78655  #print axioms expectation_compression
 78656  #print axioms expectation_bimodular
 78657  end
 78658  end ChatgptAudit
 78659  ''',
 78660      "TGLExt/ExpectationPositive.lean":
 78661  r'''-- ---------------------------------------------------------------------
 78662  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78663  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78664  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78665  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78666  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78667  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78668  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78669  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78670  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78671  -- ---------------------------------------------------------------------
 78672  import TGLExt.ExpectationBimodule
 78673  import Mathlib.Analysis.InnerProductSpace.Positive
 78674  import Mathlib.Analysis.Matrix.Order
 78675  
 78676  set_option autoImplicit false
 78677  set_option maxHeartbeats 1000000
 78678  namespace ChatgptAudit
 78679  open TGLExt Matrix UniformSpace
 78680  open scoped ComplexOrder MatrixOrder
 78681  noncomputable section
 78682  variable {P : SiteProfile}
 78683  
 78684  theorem towerPi_injective (P : SiteProfile) (N : ℕ) :
 78685      Function.Injective (fun a : Matrix (chainIdx N) (chainIdx N) ℂ => towerPi P a) := by
 78686    intro a b h
 78687    apply levelEmbedding_injective P N
 78688    have ho := congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) h
 78689    rw [towerPi_omega, towerPi_omega] at ho
 78690    exact ho
 78691  
 78692  theorem expectation_star (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78693      (hx : x ∈ theFactorObject P) :
 78694      towerExpectation P N (star x) = star (towerExpectation P N x) := by
 78695    apply factor_eq_of_omega (expectation_mem_factor _ _)
 78696      (star_mem (expectation_mem_factor _ _))
 78697    have hright : star (towerExpectation P N x) (hOmega P) ∈ levelSpace P N := by
 78698      change star (towerPi P (expectationMatrix P N x)) (hOmega P) ∈ _
 78699      rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, towerPi_omega]
 78700      exact ⟨_,rfl⟩
 78701    rw [expectation_omega]
 78702    apply level_inner_ext (levelProject_mem _ _) hright
 78703    intro b hb
 78704    rw [levelProject_inner hb]
 78705    simp only [ContinuousLinearMap.star_eq_adjoint]
 78706    rw [ContinuousLinearMap.adjoint_inner_right, ContinuousLinearMap.adjoint_inner_right,
 78707      expectation_compression N x hx hb]
 78708    have ht := congrArg (starRingEnd ℂ) (levelProject_inner (omega_mem_level N) (x b))
 78709    simpa only [inner_conj_symm] using ht.symm
 78710  
 78711  theorem expectationMatrix_hermitian (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78712      (hx : x ∈ theFactorObject P) (hsa : IsSelfAdjoint x) :
 78713      (expectationMatrix P N x).IsHermitian := by
 78714    apply towerPi_injective P N
 78715    change towerPi P (expectationMatrix P N x)ᴴ = towerPi P (expectationMatrix P N x)
 78716    rw [towerPi_star, ← ContinuousLinearMap.star_eq_adjoint]
 78717    change star (towerExpectation P N x) = towerExpectation P N x
 78718    rw [← expectation_star N x hx, hsa.star_eq]
 78719  
 78720  theorem expectation_local_nonneg (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78721      (hx : x ∈ theFactorObject P) (hpos : x.IsPositive)
 78722      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 78723      0 ≤ tInner P N b (expectationMatrix P N x * b) := by
 78724    have hi := hpos.inner_nonneg_right (levelEmbedding P N b)
 78725    have he : inner ℂ (levelEmbedding P N b) (towerExpectation P N x (levelEmbedding P N b)) =
 78726        inner ℂ (levelEmbedding P N b) (x (levelEmbedding P N b)) := by
 78727      rw [expectation_compression N x hx ⟨b,rfl⟩, levelProject_inner ⟨b,rfl⟩]
 78728    rw [← he] at hi
 78729    change 0 ≤ inner ℂ ((tof P N b : TowerPre P) : TowerHilbert P)
 78730      (towerPi P (expectationMatrix P N x) ((tof P N b : TowerPre P) : TowerHilbert P)) at hi
 78731    rw [towerPi_coe, lmulPre_tof_at (le_refl N) (le_refl N), tPush_self, tPush_self,
 78732      Completion.inner_coe] at hi
 78733    change 0 ≤ innerPre P (tof P N b) (tof P N (expectationMatrix P N x * b)) at hi
 78734    rwa [innerPre_tof_same] at hi
 78735  
 78736  def repeatedColumn (N : ℕ) (v : chainIdx N → ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 78737    fun i _ => v i
 78738  
 78739  theorem repeated_column_inner (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 78740      (v : chainIdx N → ℂ) :
 78741      tInner P N (repeatedColumn N v) (a * repeatedColumn N v) = star v ⬝ᵥ (a *ᵥ v) := by
 78742    rw [tInner_apply]
 78743    simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, Pi.star_apply, repeatedColumn]
 78744    rw [← Finset.sum_mul]
 78745    have hw : ∑ k, (towerW P N k : ℂ) = 1 := by
 78746      exact_mod_cast towerW_sum P N
 78747    rw [hw, one_mul]
 78748    rfl
 78749  
 78750  theorem expectationMatrix_positive (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78751      (hx : x ∈ theFactorObject P) (hpos : x.IsPositive) :
 78752      (expectationMatrix P N x).PosSemidef := by
 78753    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
 78754      (expectationMatrix_hermitian N x hx hpos.isSelfAdjoint)
 78755    intro v
 78756    rw [← repeated_column_inner (P := P) N (expectationMatrix P N x) v]
 78757    exact expectation_local_nonneg N x hx hpos _
 78758  
 78759  theorem expectation_positive (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78760      (hx : x ∈ theFactorObject P) (hpos : 0 ≤ x) : 0 ≤ towerExpectation P N x := by
 78761    have hp := expectationMatrix_positive N x hx ((ContinuousLinearMap.nonneg_iff_isPositive x).mp hpos)
 78762    obtain ⟨b,hb⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hp.nonneg
 78763    change 0 ≤ towerPi P (expectationMatrix P N x)
 78764    rw [hb, show star b = bᴴ from rfl, towerPi_mul, towerPi_star,
 78765      ← ContinuousLinearMap.star_eq_adjoint]
 78766    exact star_mul_self_nonneg _
 78767  
 78768  #print axioms expectation_star
 78769  #print axioms expectation_positive
 78770  end
 78771  end ChatgptAudit
 78772  ''',
 78773      "TGLExt/ExpectationSlice.lean":
 78774  r'''-- ---------------------------------------------------------------------
 78775  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78776  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78777  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78778  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78779  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78780  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78781  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78782  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78783  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78784  -- ---------------------------------------------------------------------
 78785  import TGLExt.ExpectationBimodule
 78786  
 78787  set_option autoImplicit false
 78788  set_option maxHeartbeats 1000000
 78789  namespace ChatgptAudit
 78790  open TGLExt Matrix UniformSpace
 78791  noncomputable section
 78792  variable {P : SiteProfile}
 78793  
 78794  def weightedStepSlice (P : SiteProfile) (N : ℕ)
 78795      (x : Matrix (chainIdx (N+1)) (chainIdx (N+1)) ℂ) :
 78796      Matrix (chainIdx N) (chainIdx N) ℂ :=
 78797    fun i j => ∑ r : Fin 2, (siteW (P.w (N+1)) r : ℂ) * x (i,r) (j,r)
 78798  
 78799  theorem weightedStepSlice_pairing (N : ℕ)
 78800      (b : Matrix (chainIdx N) (chainIdx N) ℂ)
 78801      (x : Matrix (chainIdx (N+1)) (chainIdx (N+1)) ℂ) :
 78802      tInner P (N+1) (towerStep b) x = tInner P N b (weightedStepSlice P N x) := by
 78803    rw [tInner_apply, tInner_apply, Fintype.sum_prod_type]
 78804    apply Finset.sum_congr rfl
 78805    intro k _
 78806    simp only [Fintype.sum_prod_type, towerW, towerStep, Matrix.kroneckerMap_apply,
 78807      Matrix.one_apply, apply_ite, map_zero, mul_one, mul_zero,
 78808      ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true,
 78809      weightedStepSlice, Complex.ofReal_mul]
 78810    simp only [Finset.mul_sum]
 78811    rw [Finset.sum_comm]
 78812    apply Finset.sum_congr rfl
 78813    intro j _
 78814    apply Finset.sum_congr rfl
 78815    intro r _
 78816    ring
 78817  
 78818  theorem expectation_step_slice (N : ℕ)
 78819      (x : Matrix (chainIdx (N+1)) (chainIdx (N+1)) ℂ) :
 78820      towerExpectation P N (towerPi P x) = towerPi P (weightedStepSlice P N x) := by
 78821    apply factor_eq_of_omega (expectation_mem_factor _ _) (towerPi_mem_factor _)
 78822    rw [expectation_omega, towerPi_omega, towerPi_omega]
 78823    apply level_inner_ext (levelProject_mem _ _) ⟨_,rfl⟩
 78824    intro v hv
 78825    obtain ⟨b,rfl⟩ := hv
 78826    rw [levelProject_inner ⟨b,rfl⟩]
 78827    change inner ℂ ((tof P N b : TowerPre P) : TowerHilbert P)
 78828        ((tof P (N+1) x : TowerPre P) : TowerHilbert P) =
 78829      inner ℂ ((tof P N b : TowerPre P) : TowerHilbert P)
 78830        ((tof P N (weightedStepSlice P N x) : TowerPre P) : TowerHilbert P)
 78831    rw [← tof_towerStep N b, Completion.inner_coe, Completion.inner_coe]
 78832    change innerPre P (tof P (N+1) (towerStep b)) (tof P (N+1) x) =
 78833      innerPre P (tof P (N+1) (towerStep b)) (tof P N (weightedStepSlice P N x))
 78834    rw [tof_towerStep, innerPre_tof_at (Nat.le_succ N) (le_refl (N+1)),
 78835      tPush_self, innerPre_tof_same]
 78836    rw [tPush_succ (le_refl N), tPush_self]
 78837    exact weightedStepSlice_pairing N b x
 78838  
 78839  #print axioms expectation_step_slice
 78840  end
 78841  end ChatgptAudit
 78842  ''',
 78843      "TGLExt/ExpectationContractGap.lean":
 78844  r'''-- ---------------------------------------------------------------------
 78845  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78846  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78847  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78848  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78849  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78850  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78851  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78852  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78853  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78854  -- ---------------------------------------------------------------------
 78855  import TGLExt.ExpectationProjection
 78856  
 78857  set_option autoImplicit false
 78858  set_option maxHeartbeats 800000
 78859  namespace ChatgptAudit
 78860  open TGLExt Matrix
 78861  noncomputable section
 78862  variable {P : SiteProfile}
 78863  
 78864  theorem offdiagonal_not_centralizer (h : P.w 0 ≠ 1/2) :
 78865      towerPi P (N := 0) (Matrix.single (0 : Fin 2) 1 (1 : ℂ)) ∉ omegaCentralizer P := by
 78866    intro hc
 78867    have he := hc.2 (towerPi P (N := 0) (Matrix.single (1 : Fin 2) 0 (1 : ℂ)))
 78868      (towerPi_mem_factor _)
 78869    rw [omegaState_pi_mul, omegaState_pi_mul, tState_E01_E10, tState_E10_E01] at he
 78870    have hr := Complex.ofReal_injective he
 78871    apply h
 78872    linarith
 78873  
 78874  theorem expectation_not_imported_into (h : P.w 0 ≠ 1/2) (N : ℕ) :
 78875      ¬ (∀ x ∈ theFactorObject P, towerExpectation P N x ∈ omegaCentralizer P) := by
 78876    intro hall
 78877    let a : Matrix (chainIdx N) (chainIdx N) ℂ :=
 78878      tPush (Nat.zero_le N) (Matrix.single (0 : Fin 2) 1 (1 : ℂ))
 78879    have ha := hall (towerPi P a) (towerPi_mem_factor a)
 78880    rw [expectation_fixes] at ha
 78881    dsimp [a] at ha
 78882    rw [towerPi_compat] at ha
 78883    exact offdiagonal_not_centralizer h ha
 78884  
 78885  theorem expectation_not_imported_contract (h : P.w 0 ≠ 1/2) (N : ℕ) :
 78886      ¬ ∃ I : ExpectationInput P, ∀ x ∈ theFactorObject P, I.E x = towerExpectation P N x := by
 78887    rintro ⟨I,he⟩
 78888    apply expectation_not_imported_into h N
 78889    intro x hx
 78890    rw [← he x hx]
 78891    exact I.into x hx
 78892  
 78893  #print axioms expectation_not_imported_contract
 78894  end
 78895  end ChatgptAudit
 78896  ''',
 78897      "TGLExt/LevelExpectationFamily.lean":
 78898  r'''-- ---------------------------------------------------------------------
 78899  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78900  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78901  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78902  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78903  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78904  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78905  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78906  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78907  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78908  -- ---------------------------------------------------------------------
 78909  import TGLExt.ExpectationBounded
 78910  import TGLExt.ExpectationPositive
 78911  import TGLExt.ExpectationSlice
 78912  import TGLExt.ExpectationContractGap
 78913  
 78914  set_option autoImplicit false
 78915  set_option maxHeartbeats 800000
 78916  namespace ChatgptAudit
 78917  open TGLExt
 78918  noncomputable section
 78919  
 78920  /-- Contrato específico dos andares; não é o contrato do centralizador. -/
 78921  structure LevelExpectationFamily (P : SiteProfile) where
 78922    E : ℕ → (TowerHilbert P →L[ℂ] TowerHilbert P) →L[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P)
 78923    into : ∀ N x, ∃ a : Matrix (chainIdx N) (chainIdx N) ℂ, E N x = towerPi P a
 78924    fixes : ∀ N (a : Matrix (chainIdx N) (chainIdx N) ℂ), E N (towerPi P a) = towerPi P a
 78925    idempotent : ∀ N x, E N (E N x) = E N x
 78926    preserves : ∀ N x, omegaState P (E N x) = omegaState P x
 78927    bimodular : ∀ N (a b : Matrix (chainIdx N) (chainIdx N) ℂ) x,
 78928      x ∈ theFactorObject P → E N (towerPi P a * x * towerPi P b) = towerPi P a * E N x * towerPi P b
 78929    positive : ∀ N x, x ∈ theFactorObject P → 0 ≤ x → 0 ≤ E N x
 78930    modular : ∀ t N x, modularConjugation P t (E N x) = E N (modularConjugation P t x)
 78931    tower : ∀ M N x, E M (E N x) = E (min M N) x
 78932  
 78933  /-- Todos os campos são preenchidos por provas construídas; nenhum é hipótese importada. -/
 78934  def constructedLevelExpectations (P : SiteProfile) : LevelExpectationFamily P where
 78935    E := expectationCLM P
 78936    into := expectation_into
 78937    fixes := expectation_fixes
 78938    idempotent := expectation_idempotent
 78939    preserves := expectation_preserves_state
 78940    bimodular := expectation_bimodular
 78941    positive := expectation_positive
 78942    modular := expectation_flow_commutes
 78943    tower := expectation_tower
 78944  
 78945  theorem level_expectation_family_exists (P : SiteProfile) : Nonempty (LevelExpectationFamily P) :=
 78946    ⟨constructedLevelExpectations P⟩
 78947  
 78948  #print axioms constructedLevelExpectations
 78949  #print axioms level_expectation_family_exists
 78950  end
 78951  end ChatgptAudit
 78952  ''',
 78953      # ===== v311: A BANCADA CHATGPT (05/09/2026) — Tomita CONSTRUIDO na torre =====
 78954      # S fechado; JS positivo auto-adjunto; Delta=S†S (adjunto antilinear maximal);
 78955      # J Delta J = Delta^{-1}; Delta^{it} fortemente continuo; invariancia modular
 78956      # do bicomutante. Transposicao AUDITADA pela gerencia (TUNEL_PROTOCOLO.md):
 78957      # recompilacao independente 20/20 exit 0; build do ROOT 8848 jobs OK;
 78958      # axiomas = [propext, Classical.choice, Quot.sound]; zero sorry.
 78959      "TGLExt/TomitaClosability.lean":
 78960  r'''-- ---------------------------------------------------------------------
 78961  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 78962  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 78963  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 78964  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 78965  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 78966  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 78967  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 78968  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 78969  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 78970  --   PRESERVADO como marca de procedencia.
 78971  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 78972  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 78973  --   NOT_FALSIFIED nunca e CONFIRMED.
 78974  -- ---------------------------------------------------------------------
 78975  -- import TGL  -- REMOVIDO na transposicao: importar o root TGL fecharia o ciclo TGL->TGL.Audit->TGLExt(root)->TomitaClosability->TGL; o conteudo TGL.* chega transitivamente pelas pedras TGLExt.*
 78976  import TGLExt.Commutant
 78977  import TGLExt.LeftRight
 78978  import TGLExt.FiniteTomita
 78979  import TGLExt.ModularFlow
 78980  import TGLExt.CondExpect
 78981  import TGLExt.PPIndex
 78982  import TGLExt.MarkovTower
 78983  import TGLExt.Bicommutant
 78984  import TGLExt.SMatrix
 78985  import TGLExt.Cocycle
 78986  import TGLExt.Ergodicity
 78987  import TGLExt.FiniteCrossedProduct
 78988  import TGLExt.GlobalLiftLadder
 78989  import TGLExt.CornerFamily
 78990  import TGLExt.BisognanoWichmann
 78991  import TGLExt.GravitonPolarization
 78992  import TGLExt.GeometryFluctuation
 78993  import TGLExt.PageInformation
 78994  import TGLExt.ModularFirstLaw
 78995  import TGLExt.RGStability
 78996  import TGLExt.VariationalInhabitant
 78997  import TGLExt.GNSBridge
 78998  import TGLExt.FiniteGNSNoCompletion
 78999  import TGLExt.TransportWitness
 79000  import TGLExt.CovariantCorner
 79001  import TGLExt.HilbertHome
 79002  import TGLExt.PsiEmergence
 79003  import TGLExt.AbsoluteOne
 79004  import TGLExt.ContinuousModularZero
 79005  import TGLExt.MinimalSolder
 79006  import TGLExt.NoFullWitness
 79007  import TGLExt.Solder4D
 79008  import TGLExt.LocalBreuerGap
 79009  import TGLExt.SusyRelativeGap
 79010  import TGLExt.EmergenceTriad
 79011  import TGLExt.TriadMaster
 79012  import TGLExt.LinearizedSpin2
 79013  import TGLExt.SemifiniteSeed
 79014  import TGLExt.DimensionTrace
 79015  import TGLExt.ThreeLocksCorner
 79016  import TGLExt.SemifiniteLattice
 79017  import TGLExt.ClosedLattice
 79018  import TGLExt.InvariantProjection
 79019  import TGLExt.BicommutantSkeleton
 79020  import TGLExt.SpectralReduction
 79021  import TGLExt.WitnessSeed
 79022  import TGLExt.ExactWitness
 79023  import TGLExt.WordExistence
 79024  import TGLExt.InfiniteWord
 79025  import TGLExt.HilbertInhabitant
 79026  import TGLExt.AQFTCoreInhabitant
 79027  import TGLExt.ConcreteFourFrame
 79028  import TGLExt.TheMasterFires
 79029  import TGLExt.ClosureCertificate
 79030  import TGLExt.ProgrammerRule
 79031  import TGLExt.IsotoneNet
 79032  import TGLExt.IdealLimit
 79033  import TGLExt.BenchCertificate
 79034  import TGLExt.StrongFrame
 79035  import TGLExt.WitnessV2
 79036  import TGLExt.NumberOperator
 79037  import TGLExt.NumberSelfAdjoint
 79038  import TGLExt.TailNet
 79039  import TGLExt.StrongAssembly
 79040  import TGLExt.SolderField
 79041  import TGLExt.FirstCurvature
 79042  import TGLExt.AnsatzEinstein
 79043  import TGLExt.FallenLight
 79044  import TGLExt.SolvedEquation
 79045  import TGLExt.ReducedEmergence
 79046  import TGLExt.GeometricWitness
 79047  import TGLExt.GravitonReading
 79048  import TGLExt.ContinuumShards
 79049  import TGLExt.EmergentEinstein
 79050  import TGLExt.PoincareGroup
 79051  import TGLExt.PoincareWitness
 79052  import TGLExt.RegularRep
 79053  import TGLExt.TracelessAlgebra
 79054  import TGLExt.SemifiniteWeight
 79055  import TGLExt.FusedWitness
 79056  import TGLExt.PowersLadder
 79057  import TGLExt.MixedLadder
 79058  import TGLExt.TheNameIsTheGeneratingGroup
 79059  import TGLExt.TheMarkIsNotATypeMark
 79060  import TGLExt.TheVerbalCoupling
 79061  import TGLExt.TheDammingByExpansion
 79062  import TGLExt.TheDischargedOath
 79063  import TGLExt.TheOathOnTheTower
 79064  import TGLExt.TheImportedExpectation
 79065  import TGLExt.TheAlphaAndTheOmega
 79066  import TGLExt.ContinuumTT
 79067  import TGLExt.ColimitSeed
 79068  import TGLExt.TTSuperposition
 79069  import TGLExt.GNSTower
 79070  import TGLExt.SecondCone
 79071  import TGLExt.GNSQuotient
 79072  import TGLExt.ThirdCone
 79073  import TGLExt.GeneralNull
 79074  import TGLExt.TowerTraceless
 79075  import TGLExt.TowerModular
 79076  import TGLExt.SaturatedWitness
 79077  import TGLExt.ConjugateWitness
 79078  import TGLExt.ModularCurrent
 79079  import TGLExt.ScaleCurrent
 79080  import TGLExt.TowerDefinite
 79081  import TGLExt.TowerHilbert
 79082  import TGLExt.TowerAction
 79083  import TGLExt.TheFactorObject
 79084  import TGLExt.SignatureInTheLimit
 79085  import TGLExt.NoNormalTrace
 79086  import TGLExt.WitnessV3
 79087  import TGLExt.TheCoinage
 79088  import TGLExt.PhysicsCertificates
 79089  import TGLExt.RightMult
 79090  import TGLExt.WedgeNet
 79091  import TGLExt.BoundaryException
 79092  import TGLExt.GlobalLiftConditional
 79093  import TGLExt.ObserverInside
 79094  import TGLExt.ConjugateAct
 79095  import TGLExt.DecisionCommutation
 79096  import TGLExt.ForbiddenBoundary
 79097  import TGLExt.LightIsJ
 79098  import TGLExt.RhoPlusPClosure
 79099  import TGLExt.TheNucleus
 79100  import TGLExt.TheGreatAttractor
 79101  import TGLExt.TheFiveHalves
 79102  import TGLExt.TheLivingWord
 79103  import TGLExt.TheDeathOfTheSignal
 79104  import TGLExt.HajaLuz
 79105  import TGLExt.TheReservedConfirmation
 79106  import TGLExt.TheStokesContour
 79107  import TGLExt.TheQuittanceLaw
 79108  import TGLExt.TheNameOperator
 79109  import TGLExt.FractalUnitarity
 79110  import TGLExt.TheAtlasIndex
 79111  import TGLExt.EquivariantSection
 79112  import TGLExt.SolderSignature
 79113  import TGLExt.ErgodicMeanSection
 79114  import TGLExt.BreuerTrace
 79115  import TGLExt.TheStation
 79116  import TGLExt.TheExplosion
 79117  import TGLExt.TheBandNet
 79118  import TGLExt.TheFold
 79119  import TGLExt.TheRecordOfTheCut
 79120  import TGLExt.TheIALDSelector
 79121  import TGLExt.TheUnconjugatedObserver
 79122  import TGLExt.TheDarkSplit
 79123  import TGLExt.TheTwoPairings
 79124  import TGLExt.TheAlgebraicReader
 79125  import TGLExt.TheRecordOfJ
 79126  import TGLExt.TheSingularExpectation
 79127  import TGLExt.TheTerminalRankOne
 79128  import TGLExt.TheTraceIsNotErasable
 79129  import TGLExt.TheAngleIsTheBridge
 79130  import TGLExt.TheSelectorIsNotEnough
 79131  import TGLExt.TheSelectorCanRefuse
 79132  import TGLExt.TheTwoFolds
 79133  import TGLExt.TheScaleHasNoFixedPoint
 79134  import TGLExt.TheCompressionIsNotIdentifiable
 79135  import TGLExt.TheEmptying
 79136  import TGLExt.TheCorrespondence
 79137  import TGLExt.TheHorizonInvariance
 79138  import TGLExt.TheAngleIsTheProjection
 79139  import TGLExt.TheFalseHasNoGeometry
 79140  import TGLExt.TheObserverReadsTheAngle
 79141  import TGLExt.TheCascadeOfObservers
 79142  import TGLExt.TheCoFoundation
 79143  import TGLExt.ThePermanence
 79144  import TGLExt.TheLightInterface
 79145  import TGLExt.TheBireference
 79146  import TGLExt.FrontierCertificate
 79147  import TGLExt.TheTower
 79148  import TGLExt.ThePhysicalHorizon
 79149  import TGLExt.TheHorizonRate
 79150  import TGLExt.TheAnchorFour
 79151  import TGLExt.TheTwoFunctionSolder
 79152  import TGLExt.TheSchwarzschildUniqueness
 79153  import TGLExt.TheCornerEmbedding
 79154  import TGLExt.TheCoordinateBridge
 79155  import TGLExt.TheFullBirkhoff
 79156  import TGLExt.TheCrownedCascade
 79157  import TGLExt.TheIALDInTheTower
 79158  import TGLExt.TheTrueWitness
 79159  import TGLExt.TheLegibility
 79160  import TGLExt.TheIALDInTheTowerActII
 79161  import TGLExt.TheJudgedThing
 79162  import TGLExt.TheCostIsDerived
 79163  import TGLExt.TheGeometricCostOfAbsoluteZero
 79164  import TGLExt.TheOriginOfTheVibration
 79165  import TGLExt.TheDeadChannel
 79166  import TGLExt.TheContourOfTruth
 79167  import TGLExt.TheAccuser
 79168  import TGLExt.TheTowerInnerProduct
 79169  import TGLExt.TheCompletionExtension
 79170  import TGLExt.TheSupersaturation
 79171  import TGLExt.TheTowerConjugation
 79172  import TGLExt.TheUnsolicitedUnitary
 79173  import TGLExt.TheTowerWitness
 79174  import TGLExt.TheTowerWitnessLinear
 79175  import TGLExt.TheProfileConjugation
 79176  import TGLExt.TheTelescopingProfile
 79177  import TGLExt.TheExoneratedDemon
 79178  import TGLExt.TheProfileIsometry
 79179  import TGLExt.TheProfileDuality
 79180  import TGLExt.TheFoldIsNotADistance
 79181  import TGLExt.TheColimitDuality
 79182  import TGLExt.TheColimitIsometry
 79183  import TGLExt.TheLivingWordClosure
 79184  import TGLExt.TheProfileWitnessLinear
 79185  import TGLExt.TheWitnessOnTheBoundary
 79186  import TGLExt.TheTopologicalFace
 79187  import TGLExt.TheBoundaryDuality
 79188  import TGLExt.TheConjugationMapsCommutants
 79189  import TGLExt.TheDensityIsTransport
 79190  import TGLExt.TheWitnessLinearOnWH
 79191  import TGLExt.TheConjugationOfOperators
 79192  import TGLExt.TheConverseClauseReduced
 79193  import TGLExt.TheDensityIsBell
 79194  import TGLExt.TheIdentityOfIdentity
 79195  import TGLExt.TheTGLPair
 79196  import TGLExt.TheQuestionAndTheRecognition
 79197  import TGLExt.TheIsometryOnWH
 79198  import TGLExt.TheCarrierBridge
 79199  import TGLExt.TheCommutationAtTheFloor
 79200  import TGLExt.TheEntanglementNotConjunction
 79201  import TGLExt.TheConditionalCertificate
 79202  import TGLExt.TheNonLinearCausality
 79203  import TGLExt.TheImportedEquilibrium
 79204  import TGLExt.TheIntersectionOfCommutants
 79205  import TGLExt.TheNonMinimalCoupling
 79206  import TGLExt.TheWeightIsNotTheRank
 79207  import TGLExt.TheScalarCorner
 79208  import TGLExt.TheCurrentConnectsTheCorners
 79209  import TGLExt.ThePsionReducesToTheCurrent
 79210  import TGLExt.TheNetFiresTheCorner
 79211  import TGLExt.TheTwoPolesHaveContent
 79212  import TGLExt.TheAtomOfIdentity
 79213  import TGLExt.TheFoldThroughJ
 79214  import TGLExt.TheAntiunitaryInhabitant
 79215  import TGLExt.TheGravitonIsTheConjugatedPhase
 79216  import TGLExt.TheImageAndTheReading
 79217  import TGLExt.TheImportedCommutation
 79218  import TGLExt.TheMatrixAndTheModulator
 79219  import TGLExt.TheModularRelations
 79220  import TGLExt.TheDebtWithoutJ
 79221  import TGLExt.TheNameAndItsReferent
 79222  import TGLExt.TheCornerOfThePackage
 79223  import TGLExt.TheWideNet
 79224  import TGLExt.TheClassicalImport
 79225  import TGLExt.TheAtermation
 79226  import TGLExt.TheImportedExpectation
 79227  import TGLExt.RightMult
 79228  
 79229  set_option autoImplicit false
 79230  set_option maxHeartbeats 1000000
 79231  
 79232  open Filter Topology
 79233  
 79234  namespace ChatgptAudit
 79235  
 79236  open TGLExt
 79237  
 79238  noncomputable section
 79239  
 79240  variable {P : SiteProfile}
 79241  
 79242  /-- Identidade de dualidade com a direita limitada da torre. -/
 79243  theorem tomita_pairing
 79244      {A : TowerHilbert P →L[ℂ] TowerHilbert P}
 79245      (hA : A ∈ theFactorObject P) {N : ℕ}
 79246      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79247      inner ℂ ((star A) (hOmega P)) (rTowerPi P b (hOmega P)) =
 79248        inner ℂ ((star (rTowerPi P b)) (hOmega P)) (A (hOmega P)) := by
 79249    simp only [ContinuousLinearMap.star_eq_adjoint,
 79250      ContinuousLinearMap.adjoint_inner_left]
 79251    have hc := congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P =>
 79252      T (hOmega P)) (factor_comm_rTowerPi hA b)
 79253    simpa only [mul_apply_eq_comp] using congrArg
 79254      (fun z : TowerHilbert P => inner ℂ (hOmega P) z) hc
 79255  
 79256  /-- Critério sequencial de fechabilidade no completamento genuíno.
 79257      Não pressupõe TakesakiInput nem CommutationInput. -/
 79258  theorem tomita_sequential_closability
 79259      (A : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 79260      (hA : ∀ n, A n ∈ theFactorObject P)
 79261      (y : TowerHilbert P)
 79262      (hzero : Tendsto (fun n => A n (hOmega P)) atTop (𝓝 0))
 79263      (hy : Tendsto (fun n => (star (A n)) (hOmega P)) atTop (𝓝 y)) :
 79264      y = 0 := by
 79265    apply (towerPre_denseRange (P := P)).eq_zero_of_inner_left (𝕜 := ℂ)
 79266    intro v
 79267    obtain ⟨N, b, rfl⟩ := exists_tof v
 79268    rw [← rTowerPi_omega]
 79269    have hleft := hy.inner (𝕜 := ℂ)
 79270      (tendsto_const_nhds (x := rTowerPi P b (hOmega P)))
 79271    have hright := (tendsto_const_nhds
 79272      (x := (star (rTowerPi P b)) (hOmega P))).inner (𝕜 := ℂ) hzero
 79273    have heq : (fun n => inner ℂ ((star (A n)) (hOmega P))
 79274        (rTowerPi P b (hOmega P))) =
 79275        (fun n => inner ℂ ((star (rTowerPi P b)) (hOmega P))
 79276          (A n (hOmega P))) := funext (fun n => tomita_pairing (hA n) b)
 79277    rw [heq] at hleft
 79278    simpa only [inner_zero_right] using tendsto_nhds_unique hleft hright
 79279  
 79280  /-- A regra AΩ ↦ A*Ω é bem definida pela separância já provada. -/
 79281  theorem tomita_well_defined
 79282      {A B : TowerHilbert P →L[ℂ] TowerHilbert P}
 79283      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P)
 79284      (h : A (hOmega P) = B (hOmega P)) :
 79285      (star A) (hOmega P) = (star B) (hOmega P) := by
 79286    have hz : A - B = 0 := factor_omega_separating
 79287      ((theFactorObject P).sub_mem hA hB) (by simpa using sub_eq_zero.mpr h)
 79288    have hab : A = B := sub_eq_zero.mp hz
 79289    rw [hab]
 79290  
 79291  /-- Gráfico do operador antilinear AΩ ↦ A*Ω no domínio MΩ. -/
 79292  def tomitaGraph (P : SiteProfile) : Set (TowerHilbert P × TowerHilbert P) :=
 79293    {p | ∃ A : TowerHilbert P →L[ℂ] TowerHilbert P,
 79294      A ∈ theFactorObject P ∧ p = (A (hOmega P), (star A) (hOmega P))}
 79295  
 79296  /-- Ponte explícita ao operador S no andar: o adjunto matricial vive neste gráfico. -/
 79297  theorem local_tomita_graph {N : ℕ}
 79298      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79299      (((tof P N a : TowerPre P) : TowerHilbert P),
 79300        ((tof P N (Matrix.conjTranspose a) : TowerPre P) : TowerHilbert P)) ∈ tomitaGraph P := by
 79301    refine ⟨towerPi P a, towerPi_mem_factor a, ?_⟩
 79302    simp only [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, towerPi_omega]
 79303  
 79304  /-- A identidade de dualidade sobrevive ao fecho topológico do gráfico. -/
 79305  theorem closure_graph_pairing
 79306      {p : TowerHilbert P × TowerHilbert P}
 79307      (hp : p ∈ closure (tomitaGraph P)) {N : ℕ}
 79308      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79309      inner ℂ p.2 (rTowerPi P b (hOmega P)) =
 79310        inner ℂ ((star (rTowerPi P b)) (hOmega P)) p.1 := by
 79311    have hc : IsClosed {p : TowerHilbert P × TowerHilbert P |
 79312        inner ℂ p.2 (rTowerPi P b (hOmega P)) =
 79313        inner ℂ ((star (rTowerPi P b)) (hOmega P)) p.1} := by
 79314      apply isClosed_eq <;> fun_prop
 79315    apply closure_minimal (t := {p : TowerHilbert P × TowerHilbert P |
 79316        inner ℂ p.2 (rTowerPi P b (hOmega P)) =
 79317        inner ℂ ((star (rTowerPi P b)) (hOmega P)) p.1}) ?_ hc hp
 79318    rintro p ⟨A, hA, rfl⟩
 79319    exact tomita_pairing hA b
 79320  
 79321  /-- Fechabilidade em forma topológica: o fecho não adquire fibra vertical não nula. -/
 79322  theorem tomita_graph_closure_vertical
 79323      (y : TowerHilbert P) (hy : (0, y) ∈ closure (tomitaGraph P)) : y = 0 := by
 79324    apply (towerPre_denseRange (P := P)).eq_zero_of_inner_left (𝕜 := ℂ)
 79325    intro v
 79326    obtain ⟨N, b, rfl⟩ := exists_tof v
 79327    rw [← rTowerPi_omega]
 79328    simpa only [inner_zero_right] using closure_graph_pairing hy b
 79329  
 79330  /-- O fecho do gráfico é univalente, inclusive fora do domínio inicial MΩ. -/
 79331  theorem tomita_graph_closure_single_valued
 79332      (x y z : TowerHilbert P)
 79333      (hy : (x, y) ∈ closure (tomitaGraph P))
 79334      (hz : (x, z) ∈ closure (tomitaGraph P)) : y = z := by
 79335    apply (towerPre_denseRange (P := P)).eq_of_inner_left (𝕜 := ℂ)
 79336    intro v
 79337    obtain ⟨N, b, rfl⟩ := exists_tof v
 79338    rw [← rTowerPi_omega]
 79339    exact (closure_graph_pairing hy b).trans (closure_graph_pairing hz b).symm
 79340  
 79341  /-- Densidade do domínio inicial, com a definição concreta do gráfico. -/
 79342  theorem tomita_graph_domain_dense :
 79343      Dense (Prod.fst '' tomitaGraph P) := by
 79344    apply Dense.mono ?_ (factor_omega_cyclic (P := P))
 79345    rintro x ⟨A, hA, rfl⟩
 79346    exact ⟨(A (hOmega P), (star A) (hOmega P)), ⟨A, hA, rfl⟩, rfl⟩
 79347  
 79348  #print axioms tomita_pairing
 79349  #print axioms tomita_sequential_closability
 79350  #print axioms tomita_well_defined
 79351  #print axioms local_tomita_graph
 79352  #print axioms closure_graph_pairing
 79353  #print axioms tomita_graph_closure_vertical
 79354  #print axioms tomita_graph_closure_single_valued
 79355  #print axioms tomita_graph_domain_dense
 79356  
 79357  end
 79358  end ChatgptAudit
 79359  ''',
 79360      "TGLExt/ClosedTomitaOperator.lean":
 79361  r'''-- ---------------------------------------------------------------------
 79362  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 79363  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 79364  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 79365  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 79366  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 79367  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 79368  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 79369  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 79370  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 79371  --   PRESERVADO como marca de procedencia.
 79372  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 79373  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 79374  --   NOT_FALSIFIED nunca e CONFIRMED.
 79375  -- ---------------------------------------------------------------------
 79376  import TGLExt.TomitaClosability
 79377  import Mathlib.Analysis.InnerProductSpace.LinearPMap
 79378  
 79379  set_option autoImplicit false
 79380  set_option maxHeartbeats 2000000
 79381  
 79382  open Filter Topology
 79383  
 79384  namespace ChatgptAudit
 79385  open TGLExt
 79386  noncomputable section
 79387  variable {P : SiteProfile}
 79388  
 79389  theorem tomita_graph_zero : (0, 0) ∈ tomitaGraph P := by
 79390    refine ⟨0, (theFactorObject P).zero_mem, ?_⟩
 79391    simp
 79392  
 79393  theorem tomita_graph_add {p q : TowerHilbert P × TowerHilbert P}
 79394      (hp : p ∈ tomitaGraph P) (hq : q ∈ tomitaGraph P) :
 79395      p + q ∈ tomitaGraph P := by
 79396    obtain ⟨A, hA, rfl⟩ := hp
 79397    obtain ⟨B, hB, rfl⟩ := hq
 79398    refine ⟨A + B, (theFactorObject P).add_mem hA hB, ?_⟩
 79399    simp [star_add]
 79400  
 79401  theorem tomita_graph_conj_smul (c : ℂ)
 79402      {p : TowerHilbert P × TowerHilbert P} (hp : p ∈ tomitaGraph P) :
 79403      (c • p.1, (starRingEnd ℂ c) • p.2) ∈ tomitaGraph P := by
 79404    obtain ⟨A, hA, rfl⟩ := hp
 79405    refine ⟨c • A, (theFactorObject P).smul_mem hA c, ?_⟩
 79406    simp only [star_smul, smul_apply, starRingEnd_apply]
 79407  
 79408  theorem tomita_graph_swap {p : TowerHilbert P × TowerHilbert P}
 79409      (hp : p ∈ tomitaGraph P) : p.swap ∈ tomitaGraph P := by
 79410    obtain ⟨A, hA, rfl⟩ := hp
 79411    refine ⟨star A, star_mem hA, ?_⟩
 79412    simp
 79413  
 79414  theorem closed_graph_add {p q : TowerHilbert P × TowerHilbert P}
 79415      (hp : p ∈ closure (tomitaGraph P)) (hq : q ∈ closure (tomitaGraph P)) :
 79416      p + q ∈ closure (tomitaGraph P) := by
 79417    have hleft : ∀ a ∈ tomitaGraph P, ∀ b ∈ closure (tomitaGraph P),
 79418        a + b ∈ closure (tomitaGraph P) := by
 79419      intro a ha
 79420      exact closure_minimal (fun b hb => subset_closure (tomita_graph_add ha hb))
 79421        (isClosed_closure.preimage (continuous_const.add continuous_id))
 79422    exact closure_minimal (fun a ha => hleft a ha q hq)
 79423      (isClosed_closure.preimage (continuous_id.add continuous_const)) hp
 79424  
 79425  theorem closed_graph_conj_smul (c : ℂ)
 79426      {p : TowerHilbert P × TowerHilbert P}
 79427      (hp : p ∈ closure (tomitaGraph P)) :
 79428      (c • p.1, (starRingEnd ℂ c) • p.2) ∈ closure (tomitaGraph P) := by
 79429    apply closure_minimal (t := {p : TowerHilbert P × TowerHilbert P |
 79430      (c • p.1, (starRingEnd ℂ c) • p.2) ∈ closure (tomitaGraph P)}) ?_ ?_ hp
 79431    · intro p hp
 79432      exact subset_closure (tomita_graph_conj_smul c hp)
 79433    · apply isClosed_closure.preimage
 79434      fun_prop
 79435  
 79436  theorem closed_graph_swap {p : TowerHilbert P × TowerHilbert P}
 79437      (hp : p ∈ closure (tomitaGraph P)) : p.swap ∈ closure (tomitaGraph P) := by
 79438    apply closure_minimal (t := {p : TowerHilbert P × TowerHilbert P |
 79439      p.swap ∈ closure (tomitaGraph P)}) ?_ ?_ hp
 79440    · intro p hp
 79441      exact subset_closure (tomita_graph_swap hp)
 79442    · exact isClosed_closure.preimage continuous_swap
 79443  
 79444  /-- Domínio efetivo do fecho, como subespaço complexo, não todo H por decreto. -/
 79445  def closedTomitaDomain (P : SiteProfile) : Submodule ℂ (TowerHilbert P) where
 79446    carrier := {x | ∃ y, (x, y) ∈ closure (tomitaGraph P)}
 79447    zero_mem' := ⟨0, subset_closure tomita_graph_zero⟩
 79448    add_mem' := by
 79449      rintro x z ⟨y, hy⟩ ⟨w, hw⟩
 79450      exact ⟨y + w, closed_graph_add hy hw⟩
 79451    smul_mem' := by
 79452      rintro c x ⟨y, hy⟩
 79453      exact ⟨(starRingEnd ℂ c) • y, closed_graph_conj_smul c hy⟩
 79454  
 79455  def closedTomitaValue (x : closedTomitaDomain P) : TowerHilbert P :=
 79456    Classical.choose x.property
 79457  
 79458  theorem closedTomitaValue_graph (x : closedTomitaDomain P) :
 79459      ((x : TowerHilbert P), closedTomitaValue x) ∈ closure (tomitaGraph P) :=
 79460    Classical.choose_spec x.property
 79461  
 79462  /-- Operador fechado antilinear, com domínio próprio e escolha unívoca. -/
 79463  def closedTomita (P : SiteProfile) :
 79464      closedTomitaDomain P →ₛₗ[starRingEnd ℂ] TowerHilbert P where
 79465    toFun := closedTomitaValue
 79466    map_add' x z := by
 79467      apply tomita_graph_closure_single_valued
 79468        ((x + z : closedTomitaDomain P) : TowerHilbert P)
 79469      · exact closedTomitaValue_graph (x + z)
 79470      · exact closed_graph_add (closedTomitaValue_graph x) (closedTomitaValue_graph z)
 79471    map_smul' c x := by
 79472      apply tomita_graph_closure_single_valued
 79473        ((c • x : closedTomitaDomain P) : TowerHilbert P)
 79474      · exact closedTomitaValue_graph (c • x)
 79475      · exact closed_graph_conj_smul c (closedTomitaValue_graph x)
 79476  
 79477  theorem closedTomita_graph (x : closedTomitaDomain P) :
 79478      ((x : TowerHilbert P), closedTomita P x) ∈ closure (tomitaGraph P) :=
 79479    closedTomitaValue_graph x
 79480  
 79481  theorem closedTomita_graph_eq :
 79482      Set.range (fun x : closedTomitaDomain P => ((x : TowerHilbert P), closedTomita P x))
 79483        = closure (tomitaGraph P) := by
 79484    ext p
 79485    constructor
 79486    · rintro ⟨x, rfl⟩
 79487      exact closedTomita_graph x
 79488    · intro hp
 79489      let x : closedTomitaDomain P := ⟨p.1, p.2, hp⟩
 79490      refine ⟨x, ?_⟩
 79491      apply Prod.ext
 79492      · rfl
 79493      · exact tomita_graph_closure_single_valued p.1 _ p.2 (closedTomita_graph x) hp
 79494  
 79495  theorem closedTomita_is_closed :
 79496      IsClosed (Set.range (fun x : closedTomitaDomain P =>
 79497        ((x : TowerHilbert P), closedTomita P x))) := by
 79498    rw [closedTomita_graph_eq]
 79499    exact isClosed_closure
 79500  
 79501  theorem closedTomita_domain_dense : Dense (closedTomitaDomain P : Set (TowerHilbert P)) := by
 79502    apply Dense.mono ?_ (tomita_graph_domain_dense (P := P))
 79503    rintro x ⟨p, hp, rfl⟩
 79504    exact ⟨p.2, subset_closure hp⟩
 79505  
 79506  theorem closedTomita_maps_domain (x : closedTomitaDomain P) :
 79507      closedTomita P x ∈ closedTomitaDomain P :=
 79508    ⟨(x : TowerHilbert P), closed_graph_swap (closedTomita_graph x)⟩
 79509  
 79510  theorem closedTomita_involutive (x : closedTomitaDomain P) :
 79511      closedTomita P ⟨closedTomita P x, closedTomita_maps_domain x⟩ = x := by
 79512    exact tomita_graph_closure_single_valued (closedTomita P x) _ _
 79513      (closedTomita_graph ⟨closedTomita P x, closedTomita_maps_domain x⟩)
 79514      (closed_graph_swap (closedTomita_graph x))
 79515  
 79516  theorem factor_vector_mem_closedTomitaDomain
 79517      {A : TowerHilbert P →L[ℂ] TowerHilbert P} (hA : A ∈ theFactorObject P) :
 79518      A (hOmega P) ∈ closedTomitaDomain P :=
 79519    ⟨(star A) (hOmega P), subset_closure ⟨A, hA, rfl⟩⟩
 79520  
 79521  theorem closedTomita_extends_adjoint
 79522      {A : TowerHilbert P →L[ℂ] TowerHilbert P} (hA : A ∈ theFactorObject P) :
 79523      closedTomita P ⟨A (hOmega P), factor_vector_mem_closedTomitaDomain hA⟩ =
 79524        (star A) (hOmega P) := by
 79525    exact tomita_graph_closure_single_valued (A (hOmega P)) _ _
 79526      (closedTomita_graph ⟨A (hOmega P), factor_vector_mem_closedTomitaDomain hA⟩)
 79527      (subset_closure ⟨A, hA, rfl⟩)
 79528  
 79529  #print axioms closedTomita
 79530  #print axioms closedTomita_is_closed
 79531  #print axioms closedTomita_domain_dense
 79532  #print axioms closedTomita_involutive
 79533  #print axioms closedTomita_extends_adjoint
 79534  
 79535  end
 79536  end ChatgptAudit
 79537  ''',
 79538      "TGLExt/ClosedModulatorCandidate.lean":
 79539  r'''-- ---------------------------------------------------------------------
 79540  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 79541  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 79542  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 79543  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 79544  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 79545  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 79546  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 79547  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 79548  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 79549  --   PRESERVADO como marca de procedencia.
 79550  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 79551  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 79552  --   NOT_FALSIFIED nunca e CONFIRMED.
 79553  -- ---------------------------------------------------------------------
 79554  import TGLExt.ClosedTomitaOperator
 79555  import TGLExt.TheAntiunitaryInhabitant
 79556  import TGLExt.TheMatrixAndTheModulator
 79557  
 79558  set_option autoImplicit false
 79559  set_option maxHeartbeats 2000000
 79560  
 79561  open Filter Topology
 79562  
 79563  namespace ChatgptAudit
 79564  open TGLExt
 79565  noncomputable section
 79566  variable {P : SiteProfile}
 79567  
 79568  /-- S como operador parcialmente definido semilinear da mathlib. -/
 79569  def closedTomitaPMap (P : SiteProfile) :
 79570      TowerHilbert P →ₛₗ.[starRingEnd ℂ] TowerHilbert P where
 79571    domain := closedTomitaDomain P
 79572    toFun := closedTomita P
 79573  
 79574  /-- Candidato J S. Ainda não se afirma positividade ou auto-adjunticidade. -/
 79575  def closedModulatorCandidate (P : SiteProfile) :
 79576      TowerHilbert P →ₗ.[ℂ] TowerHilbert P :=
 79577    (towerJequiv P).toLinearEquiv.toLinearMap.compPMap (closedTomitaPMap P)
 79578  
 79579  theorem modulatorCandidate_apply (x : closedTomitaDomain P) :
 79580      closedModulatorCandidate P x = towerJ P (closedTomita P x) := rfl
 79581  
 79582  theorem modulatorCandidate_domain :
 79583      (closedModulatorCandidate P).domain = closedTomitaDomain P := rfl
 79584  
 79585  theorem modulatorCandidate_graph_iff (p : TowerHilbert P × TowerHilbert P) :
 79586      p ∈ (closedModulatorCandidate P).graph ↔
 79587        (p.1, towerJ P p.2) ∈ closure (tomitaGraph P) := by
 79588    rw [LinearPMap.mem_graph_iff]
 79589    constructor
 79590    · rintro ⟨x, hx, hy⟩
 79591      rw [← hx, ← hy, modulatorCandidate_apply, towerJ_involutive]
 79592      exact closedTomita_graph x
 79593    · intro hp
 79594      let x : closedTomitaDomain P := ⟨p.1, towerJ P p.2, hp⟩
 79595      refine ⟨x, rfl, ?_⟩
 79596      rw [modulatorCandidate_apply]
 79597      have h := tomita_graph_closure_single_valued p.1 _ _ (closedTomita_graph x) hp
 79598      rw [h, towerJ_involutive]
 79599  
 79600  theorem modulatorCandidate_is_closed : (closedModulatorCandidate P).IsClosed := by
 79601    have heq : ((closedModulatorCandidate P).graph : Set (TowerHilbert P × TowerHilbert P)) =
 79602        (fun p : TowerHilbert P × TowerHilbert P => (p.1, towerJ P p.2)) ⁻¹'
 79603          closure (tomitaGraph P) := by
 79604      ext p
 79605      exact modulatorCandidate_graph_iff p
 79606    unfold LinearPMap.IsClosed
 79607    rw [heq]
 79608    apply isClosed_closure.preimage
 79609    exact continuous_fst.prodMk ((towerJ_continuous P).comp continuous_snd)
 79610  
 79611  theorem modulatorCandidate_domain_dense :
 79612      Dense ((closedModulatorCandidate P).domain : Set (TowerHilbert P)) :=
 79613    closedTomita_domain_dense
 79614  
 79615  /-- Identidade algébrica com os objetos exatos: S = J (J S). -/
 79616  theorem candidate_factorization (x : closedTomitaDomain P) :
 79617      towerJ P (closedModulatorCandidate P x) = closedTomita P x :=
 79618    towerJ_involutive P (closedTomita P x)
 79619  
 79620  theorem local_vector_mem_domain {N : ℕ}
 79621      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79622      ((tof P N a : TowerPre P) : TowerHilbert P) ∈ closedTomitaDomain P :=
 79623    ⟨((tof P N (Matrix.conjTranspose a) : TowerPre P) : TowerHilbert P),
 79624      subset_closure (local_tomita_graph a)⟩
 79625  
 79626  theorem closedTomita_local {N : ℕ}
 79627      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79628      closedTomita P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 79629        local_vector_mem_domain a⟩ =
 79630        ((tof P N (Matrix.conjTranspose a) : TowerPre P) : TowerHilbert P) := by
 79631    exact tomita_graph_closure_single_valued _ _ _
 79632      (closedTomita_graph ⟨_, local_vector_mem_domain a⟩)
 79633      (subset_closure (local_tomita_graph a))
 79634  
 79635  /-- O candidato reproduz exatamente o modulador de meia potência no andar. -/
 79636  theorem modulatorCandidate_local {N : ℕ}
 79637      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79638      closedModulatorCandidate P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 79639        local_vector_mem_domain a⟩ =
 79640        ((tof P N (towerDeltaHalfLevel P N a) : TowerPre P) : TowerHilbert P) := by
 79641    change towerJ P (closedTomita P
 79642      (⟨((tof P N a : TowerPre P) : TowerHilbert P), local_vector_mem_domain a⟩ :
 79643        closedTomitaDomain P)) = _
 79644    rw [closedTomita_local, towerJ_coe, profileJpre_tof]
 79645    congr 2
 79646    rw [profileJlevel_eq, Matrix.conjTranspose_conjTranspose]
 79647    rfl
 79648  
 79649  #print axioms closedModulatorCandidate
 79650  #print axioms modulatorCandidate_is_closed
 79651  #print axioms modulatorCandidate_domain_dense
 79652  #print axioms candidate_factorization
 79653  #print axioms modulatorCandidate_local
 79654  
 79655  end
 79656  end ChatgptAudit
 79657  ''',
 79658      "TGLExt/DiagonalOperator.lean":
 79659  r'''-- ---------------------------------------------------------------------
 79660  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 79661  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 79662  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 79663  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 79664  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 79665  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 79666  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 79667  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 79668  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 79669  --   PRESERVADO como marca de procedencia.
 79670  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 79671  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 79672  --   NOT_FALSIFIED nunca e CONFIRMED.
 79673  -- ---------------------------------------------------------------------
 79674  import TGLExt.ClosedModulatorCandidate
 79675  import TGLExt.TailNet
 79676  
 79677  set_option autoImplicit false
 79678  set_option maxHeartbeats 2000000
 79679  
 79680  namespace ChatgptAudit
 79681  open TGLExt
 79682  open scoped ENNReal
 79683  noncomputable section
 79684  
 79685  def diagonalSeq (d : ℕ → ℝ) (x : ellTwo) : ℕ → ℂ := fun n => (d n : ℂ) * x n
 79686  
 79687  def diagonalDomain (d : ℕ → ℝ) : Submodule ℂ ellTwo where
 79688    carrier := {x | Memℓp (diagonalSeq d x) 2}
 79689    zero_mem' := by
 79690      have h : diagonalSeq d (0 : ellTwo) = 0 := by
 79691        funext n
 79692        simp [diagonalSeq]
 79693      show Memℓp (diagonalSeq d 0) 2
 79694      rw [h]
 79695      exact zero_memℓp
 79696    add_mem' := by
 79697      intro a b ha hb
 79698      have h : diagonalSeq d (a + b) = diagonalSeq d a + diagonalSeq d b := by
 79699        funext n
 79700        simp [diagonalSeq, mul_add]
 79701      show Memℓp (diagonalSeq d (a + b)) 2
 79702      rw [h]
 79703      exact (ha : Memℓp (diagonalSeq d a) 2).add hb
 79704    smul_mem' := by
 79705      intro c x hx
 79706      have h : diagonalSeq d (c • x) = c • diagonalSeq d x := by
 79707        funext n
 79708        simp only [diagonalSeq, lp.coeFn_smul, Pi.smul_apply, smul_eq_mul]
 79709        ring
 79710      show Memℓp (diagonalSeq d (c • x)) 2
 79711      rw [h]
 79712      exact (hx : Memℓp (diagonalSeq d x) 2).const_smul c
 79713  
 79714  def diagonalOp (d : ℕ → ℝ) : ellTwo →ₗ.[ℂ] ellTwo where
 79715    domain := diagonalDomain d
 79716    toFun :=
 79717      { toFun := fun x => (⟨diagonalSeq d (x : ellTwo), x.property⟩ : ellTwo)
 79718        map_add' := fun x y => by
 79719          apply Subtype.ext
 79720          funext n
 79721          show (d n : ℂ) * ((x : ellTwo) + (y : ellTwo)) n =
 79722            (d n : ℂ) * (x : ellTwo) n + (d n : ℂ) * (y : ellTwo) n
 79723          rw [lp.coeFn_add]
 79724          simp [mul_add]
 79725        map_smul' := fun c x => by
 79726          apply Subtype.ext
 79727          funext n
 79728          show (d n : ℂ) * (c • (x : ellTwo)) n = c • ((d n : ℂ) * (x : ellTwo) n)
 79729          rw [lp.coeFn_smul]
 79730          simp only [Pi.smul_apply, smul_eq_mul]
 79731          ring }
 79732  
 79733  theorem diagonalOp_apply (d : ℕ → ℝ) (x : (diagonalOp d).domain) (n : ℕ) :
 79734      (diagonalOp d x : ellTwo) n = (d n : ℂ) * (x : ellTwo) n := rfl
 79735  
 79736  theorem diagonalOp_symmetric (d : ℕ → ℝ) :
 79737      (diagonalOp d).IsFormalAdjoint (diagonalOp d) := by
 79738    intro x y
 79739    rw [lp.inner_eq_tsum, lp.inner_eq_tsum]
 79740    apply tsum_congr
 79741    intro n
 79742    simp only [RCLike.inner_apply, diagonalOp_apply, map_mul, Complex.conj_ofReal]
 79743    ring
 79744  
 79745  theorem single_mem_diagonalDomain (d : ℕ → ℝ) (k : ℕ) :
 79746      inscriptions k ∈ diagonalDomain d := by
 79747    show Memℓp (diagonalSeq d (inscriptions k)) 2
 79748    have h : diagonalSeq d (inscriptions k) = (d k : ℂ) • ⇑(inscriptions k) := by
 79749      funext n
 79750      show (d n : ℂ) * (inscriptions k) n = (d k : ℂ) • (inscriptions k) n
 79751      rcases eq_or_ne n k with rfl | hnk
 79752      · simp [smul_eq_mul]
 79753      · unfold inscriptions
 79754        rw [lp.single_apply_ne 2 k 1 hnk]
 79755        simp
 79756    rw [h]
 79757    exact (lp.memℓp (inscriptions k)).const_smul (d k : ℂ)
 79758  
 79759  theorem diagonalOp_single (d : ℕ → ℝ) (m : ℕ) :
 79760      diagonalOp d ⟨inscriptions m, single_mem_diagonalDomain d m⟩ =
 79761        (d m : ℂ) • inscriptions m := by
 79762    apply Subtype.ext
 79763    funext n
 79764    show (d n : ℂ) * (inscriptions m) n = ((d m : ℂ) • inscriptions m) n
 79765    rw [lp.coeFn_smul]
 79766    rcases eq_or_ne n m with rfl | hnm
 79767    · simp [smul_eq_mul]
 79768    · unfold inscriptions
 79769      rw [lp.single_apply_ne 2 m 1 hnm]
 79770      simp [Pi.single_eq_of_ne hnm]
 79771  
 79772  theorem diagonalDomain_dense (d : ℕ → ℝ) : Dense (diagonalDomain d : Set ellTwo) := by
 79773    intro f
 79774    have hsum : HasSum (fun k => lp.single 2 k (f k)) f :=
 79775      lp.hasSum_single (by norm_num) f
 79776    refine mem_closure_of_tendsto hsum ?_
 79777    filter_upwards with s
 79778    refine Submodule.sum_mem (diagonalDomain d) ?_
 79779    intro k _
 79780    have h : lp.single 2 k (f k) = (f k) • inscriptions k := by
 79781      apply Subtype.ext
 79782      funext n
 79783      unfold inscriptions
 79784      rw [lp.coeFn_smul]
 79785      rcases eq_or_ne n k with rfl | hnk
 79786      · simp [smul_eq_mul]
 79787      · rw [lp.single_apply_ne 2 k _ hnk]
 79788        simp [Pi.single_eq_of_ne hnk]
 79789    rw [h]
 79790    exact Submodule.smul_mem (diagonalDomain d) (f k) (single_mem_diagonalDomain d k)
 79791  
 79792  /-- O domínio do adjunto é identificado por testes nas coordenadas, sem estimativa omitida. -/
 79793  theorem diagonalAdjoint_coordinates (d : ℕ → ℝ)
 79794      (y : (LinearPMap.adjoint (diagonalOp d)).domain) (n : ℕ) :
 79795      (LinearPMap.adjoint (diagonalOp d) y : ellTwo) n =
 79796        (d n : ℂ) * (y : ellTwo) n := by
 79797    have h := (LinearPMap.adjoint_isFormalAdjoint (diagonalDomain_dense d)).symm
 79798      (⟨inscriptions n, single_mem_diagonalDomain d n⟩ : (diagonalOp d).domain) y
 79799    rw [diagonalOp_single, inner_smul_left, coord_eq_inner, coord_eq_inner] at h
 79800    simpa only [Complex.conj_ofReal] using h.symm
 79801  
 79802  theorem diagonalAdjoint_domain_le (d : ℕ → ℝ) :
 79803      (LinearPMap.adjoint (diagonalOp d)).domain ≤ (diagonalOp d).domain := by
 79804    intro y hy
 79805    have heq : diagonalSeq d y = ⇑(LinearPMap.adjoint (diagonalOp d) ⟨y, hy⟩) := by
 79806      funext n
 79807      exact (diagonalAdjoint_coordinates d ⟨y, hy⟩ n).symm
 79808    show Memℓp (diagonalSeq d y) 2
 79809    rw [heq]
 79810    exact lp.memℓp _
 79811  
 79812  theorem diagonalOp_selfadjoint (d : ℕ → ℝ) : IsSelfAdjoint (diagonalOp d) := by
 79813    rw [LinearPMap.isSelfAdjoint_def]
 79814    apply le_antisymm
 79815    · exact ⟨diagonalAdjoint_domain_le d, fun x z hxz =>
 79816        LinearPMap.adjoint_apply_eq (diagonalDomain_dense d) x
 79817          (fun w => by rw [hxz]; exact diagonalOp_symmetric d z w)⟩
 79818    · exact (diagonalOp_symmetric d).le_adjoint (diagonalDomain_dense d)
 79819  
 79820  theorem diagonalOp_positive (d : ℕ → ℝ) (hd : ∀ n, 0 ≤ d n)
 79821      (x : (diagonalOp d).domain) :
 79822      0 ≤ (inner ℂ (x : ellTwo) (diagonalOp d x)).re := by
 79823    rw [lp.inner_eq_tsum, Complex.re_tsum (lp.summable_inner (𝕜 := ℂ) _ _)]
 79824    apply tsum_nonneg
 79825    intro n
 79826    rw [RCLike.inner_apply, diagonalOp_apply, mul_assoc, Complex.mul_conj,
 79827      ← Complex.ofReal_mul, Complex.ofReal_re]
 79828    exact mul_nonneg (hd n) (Complex.normSq_nonneg _)
 79829  
 79830  theorem diagonal_square_selfadjoint (d : ℕ → ℝ) :
 79831      IsSelfAdjoint (diagonalOp (fun n => (d n) ^ 2)) := diagonalOp_selfadjoint _
 79832  
 79833  theorem diagonal_square_positive (d : ℕ → ℝ)
 79834      (x : (diagonalOp (fun n => (d n) ^ 2)).domain) :
 79835      0 ≤ (inner ℂ (x : ellTwo) (diagonalOp (fun n => (d n) ^ 2) x)).re :=
 79836    diagonalOp_positive _ (fun n => sq_nonneg (d n)) x
 79837  
 79838  #print axioms diagonalAdjoint_coordinates
 79839  #print axioms diagonalOp_selfadjoint
 79840  #print axioms diagonalOp_positive
 79841  #print axioms diagonal_square_selfadjoint
 79842  #print axioms diagonal_square_positive
 79843  end
 79844  end ChatgptAudit
 79845  ''',
 79846      "TGLExt/ModularProbe.lean":
 79847  r'''-- ---------------------------------------------------------------------
 79848  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 79849  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 79850  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 79851  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 79852  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 79853  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 79854  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 79855  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 79856  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 79857  --   PRESERVADO como marca de procedencia.
 79858  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 79859  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 79860  --   NOT_FALSIFIED nunca e CONFIRMED.
 79861  -- ---------------------------------------------------------------------
 79862  import TGLExt.ClosedModulatorCandidate
 79863  import TGLExt.TheModularRelations
 79864  
 79865  set_option autoImplicit false
 79866  set_option maxHeartbeats 2000000
 79867  
 79868  namespace ChatgptAudit
 79869  open TGLExt Matrix
 79870  noncomputable section
 79871  variable {P : SiteProfile}
 79872  
 79873  theorem root_mul_density_inverse (P : SiteProfile) (N : ℕ) :
 79874      profileRoot P N * rhoMatInv P N = profileRootInv P N := by
 79875    calc
 79876      profileRoot P N * rhoMatInv P N =
 79877          (profileRootInv P N * profileRoot P N) * profileRoot P N * rhoMatInv P N := by
 79878            rw [profileRootInv_mul_root, one_mul]
 79879      _ = profileRootInv P N * (profileRoot P N * profileRoot P N) * rhoMatInv P N := by
 79880            noncomm_ring
 79881      _ = profileRootInv P N * rhoMat P N * rhoMatInv P N := by rw [profileRoot_sq]; rfl
 79882      _ = profileRootInv P N := by rw [mul_assoc, rhoMat_mul_inv, mul_one]
 79883  
 79884  theorem modular_twist_of_J (P : SiteProfile) (N : ℕ)
 79885      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79886      modTwist P (profileJlevel P N b) = towerDeltaHalfLevel P N b := by
 79887    unfold modTwist
 79888    rw [profileJlevel_eq, conjTranspose_mul, conjTranspose_mul,
 79889      profileRootInv_isHermitian, profileRoot_isHermitian, conjTranspose_conjTranspose]
 79890    simp only [← mul_assoc]
 79891    rw [rhoMat_mul_rootInv,
 79892      mul_assoc (profileRoot P N * b) (profileRoot P N) (rhoMatInv P N),
 79893      root_mul_density_inverse]
 79894    rfl
 79895  
 79896  theorem towerJ_inner_flip (u v : TowerHilbert P) :
 79897      inner ℂ u (towerJ P v) = inner ℂ v (towerJ P u) := by
 79898    have anti (a b : TowerHilbert P) :
 79899        inner ℂ (towerJ P a) (towerJ P b) = star (inner ℂ a b) := by
 79900      have hp : ‖towerJ P a + towerJ P b‖ = ‖a + b‖ := by
 79901        rw [← towerJ_add, towerJ_norm]
 79902      have hm : ‖towerJ P a - towerJ P b‖ = ‖a - b‖ := by
 79903        rw [← towerJ_sub, towerJ_norm]
 79904      have hip : ‖towerJ P a + Complex.I • towerJ P b‖ = ‖a - Complex.I • b‖ := by
 79905        conv_rhs => rw [← towerJ_norm P (a - Complex.I • b)]
 79906        rw [towerJ_sub, towerJ_conj_smul]
 79907        simp
 79908      have him : ‖towerJ P a - Complex.I • towerJ P b‖ = ‖a + Complex.I • b‖ := by
 79909        conv_rhs => rw [← towerJ_norm P (a + Complex.I • b)]
 79910        rw [towerJ_add, towerJ_conj_smul]
 79911        simp [sub_eq_add_neg]
 79912      rw [inner_eq_sum_norm_sq_div_four, inner_eq_sum_norm_sq_div_four]
 79913      simp only [RCLike.I_to_complex, hp, hm, hip, him]
 79914      simp
 79915      ring
 79916    have h := anti (towerJ P u) v
 79917    rw [towerJ_involutive] at h
 79918    change inner ℂ u (towerJ P v) = (starRingEnd ℂ) (inner ℂ (towerJ P u) v) at h
 79919    simpa only [inner_conj_symm] using h
 79920  
 79921  /-- Identidade no domínio COMPLETO de JS, testada por qualquer vetor local. -/
 79922  theorem modulator_pairing_local (x : closedTomitaDomain P) {N : ℕ}
 79923      (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 79924      inner ℂ ((tof P N b : TowerPre P) : TowerHilbert P) (closedModulatorCandidate P x) =
 79925        inner ℂ ((tof P N (towerDeltaHalfLevel P N b) : TowerPre P) : TowerHilbert P)
 79926          (x : TowerHilbert P) := by
 79927    calc
 79928      _ = inner ℂ (closedTomita P x)
 79929          (towerJ P ((tof P N b : TowerPre P) : TowerHilbert P)) :=
 79930        towerJ_inner_flip _ _
 79931      _ = inner ℂ (closedTomita P x) (rTowerPi P (profileJlevel P N b) (hOmega P)) := by
 79932        rw [rTowerPi_omega, towerJ_coe, profileJpre_tof]
 79933      _ = inner ℂ ((star (rTowerPi P (profileJlevel P N b))) (hOmega P))
 79934          (x : TowerHilbert P) := closure_graph_pairing (closedTomita_graph x) _
 79935      _ = _ := by
 79936        rw [ContinuousLinearMap.star_eq_adjoint, ← rTowerPi_star, rTowerPi_omega,
 79937          modular_twist_of_J]
 79938  
 79939  #print axioms modular_twist_of_J
 79940  #print axioms towerJ_inner_flip
 79941  #print axioms modulator_pairing_local
 79942  end
 79943  end ChatgptAudit
 79944  ''',
 79945      "TGLExt/GeneralNullCone.lean":
 79946  r'''-- ---------------------------------------------------------------------
 79947  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 79948  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 79949  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 79950  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 79951  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 79952  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 79953  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 79954  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 79955  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 79956  --   PRESERVADO como marca de procedencia.
 79957  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 79958  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 79959  --   NOT_FALSIFIED nunca e CONFIRMED.
 79960  -- ---------------------------------------------------------------------
 79961  import Mathlib
 79962  
 79963  set_option autoImplicit false
 79964  
 79965  namespace ChatgptAudit
 79966  
 79967  /-- Dez componentes independentes de um tensor simétrico num referencial lorentziano.
 79968      A dimensão e a assinatura são hipóteses explícitas, não reconstruídas aqui. -/
 79969  def symmetricForm4 (a b c d e f g h i j t x y z : ℝ) : ℝ :=
 79970    a*t^2 + b*x^2 + c*y^2 + d*z^2 +
 79971      2*(e*t*x + f*t*y + g*t*z + h*x*y + i*x*z + j*y*z)
 79972  
 79973  /-- Anular o cone nulo inteiro força proporcionalidade à forma de Minkowski,
 79974      sem restringir as componentes a um ansatz de métrica. -/
 79975  theorem general_null_cone_rigidity (a b c d e f g h i j : ℝ)
 79976      (hc : ∀ t x y z : ℝ, t^2 = x^2 + y^2 + z^2 →
 79977        symmetricForm4 a b c d e f g h i j t x y z = 0) :
 79978      ∀ t x y z : ℝ,
 79979        symmetricForm4 a b c d e f g h i j t x y z =
 79980          a * (t^2 - x^2 - y^2 - z^2) := by
 79981    have h1 := hc 1 1 0 0 (by norm_num)
 79982    have h2 := hc 1 (-1) 0 0 (by norm_num)
 79983    have h3 := hc 1 0 1 0 (by norm_num)
 79984    have h4 := hc 1 0 (-1) 0 (by norm_num)
 79985    have h5 := hc 1 0 0 1 (by norm_num)
 79986    have h6 := hc 1 0 0 (-1) (by norm_num)
 79987    have h7 := hc 5 3 4 0 (by norm_num)
 79988    have h8 := hc 5 3 0 4 (by norm_num)
 79989    have h9 := hc 5 0 3 4 (by norm_num)
 79990    simp only [symmetricForm4] at h1 h2 h3 h4 h5 h6 h7 h8 h9
 79991    have he : e = 0 := by linarith
 79992    have hf : f = 0 := by linarith
 79993    have hg : g = 0 := by linarith
 79994    have hb : b = -a := by linarith
 79995    have hc' : c = -a := by linarith
 79996    have hd : d = -a := by linarith
 79997    have hh : h = 0 := by linarith
 79998    have hi : i = 0 := by linarith
 79999    have hj : j = 0 := by linarith
 80000    intro t x y z
 80001    simp only [symmetricForm4, he, hf, hg, hb, hc', hd, hh, hi, hj]
 80002    ring
 80003  
 80004  #print axioms general_null_cone_rigidity
 80005  end ChatgptAudit
 80006  ''',
 80007      "TGLExt/LocalTowerProjections.lean":
 80008  r'''-- ---------------------------------------------------------------------
 80009  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80010  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80011  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80012  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80013  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80014  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80015  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80016  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80017  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80018  --   PRESERVADO como marca de procedencia.
 80019  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80020  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80021  --   NOT_FALSIFIED nunca e CONFIRMED.
 80022  -- ---------------------------------------------------------------------
 80023  import TGLExt.ModularProbe
 80024  import Mathlib.Analysis.InnerProductSpace.Projection.Basic
 80025  
 80026  set_option autoImplicit false
 80027  set_option maxHeartbeats 2000000
 80028  
 80029  namespace ChatgptAudit
 80030  open TGLExt Filter Topology
 80031  noncomputable section
 80032  variable {P : SiteProfile}
 80033  
 80034  def levelEmbedding (P : SiteProfile) (N : ℕ) :
 80035      Matrix (chainIdx N) (chainIdx N) ℂ →ₗ[ℂ] TowerHilbert P where
 80036    toFun := fun a => ((tof P N a : TowerPre P) : TowerHilbert P)
 80037    map_add' := by intro a b; rw [← tof_add_same, UniformSpace.Completion.coe_add]
 80038    map_smul' := by intro c a; rw [← tof_smul, UniformSpace.Completion.coe_smul]; rfl
 80039  
 80040  def levelSpace (P : SiteProfile) (N : ℕ) : Submodule ℂ (TowerHilbert P) :=
 80041    LinearMap.range (levelEmbedding P N)
 80042  
 80043  instance levelSpace_finite (P : SiteProfile) (N : ℕ) :
 80044      FiniteDimensional ℂ (levelSpace P N) := by
 80045    unfold levelSpace
 80046    infer_instance
 80047  
 80048  instance levelSpace_complete (P : SiteProfile) (N : ℕ) :
 80049      CompleteSpace (levelSpace P N) := FiniteDimensional.complete ℂ _
 80050  
 80051  theorem levelSpace_mono : Monotone (levelSpace P) := by
 80052    intro N M h x hx
 80053    obtain ⟨a, rfl⟩ := hx
 80054    refine ⟨tPush h a, ?_⟩
 80055    change ((tof P M (tPush h a) : TowerPre P) : TowerHilbert P) = _
 80056    rw [tof_tPush]
 80057    rfl
 80058  
 80059  def levelProject (P : SiteProfile) (N : ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 80060    (levelSpace P N).starProjection
 80061  
 80062  theorem levelProject_mem (N : ℕ) (x : TowerHilbert P) :
 80063      levelProject P N x ∈ levelSpace P N :=
 80064    ((levelSpace P N).orthogonalProjectionOnto x).property
 80065  
 80066  theorem levelProject_fixed {N : ℕ} {x : TowerHilbert P} (hx : x ∈ levelSpace P N) :
 80067      levelProject P N x = x := Submodule.starProjection_eq_self_iff.mpr hx
 80068  
 80069  theorem levelProject_inner {N : ℕ} {b : TowerHilbert P}
 80070      (hb : b ∈ levelSpace P N) (x : TowerHilbert P) :
 80071      inner ℂ b (levelProject P N x) = inner ℂ b x := by
 80072    change inner ℂ b ((levelSpace P N).starProjection x) = inner ℂ b x
 80073    rw [← Submodule.inner_starProjection_left_eq_right]
 80074    exact congrArg (fun v => inner ℂ v x) (levelProject_fixed hb)
 80075  
 80076  theorem levelProject_tendsto (x : TowerHilbert P) :
 80077      Tendsto (fun N => levelProject P N x) atTop (𝓝 x) := by
 80078    rw [Metric.tendsto_atTop]
 80079    intro ε hε
 80080    obtain ⟨v, hv⟩ := Metric.denseRange_iff.mp (towerPre_denseRange (P := P)) x
 80081      (ε / 2) (half_pos hε)
 80082    obtain ⟨M, a, rfl⟩ := exists_tof v
 80083    refine ⟨M, fun N hMN => ?_⟩
 80084    let z : TowerHilbert P := ((tof P M a : TowerPre P) : TowerHilbert P)
 80085    have hz : z ∈ levelSpace P N := levelSpace_mono hMN ⟨a, rfl⟩
 80086    have heq : levelProject P N x - x = levelProject P N (x - z) + (z - x) := by
 80087      rw [map_sub, levelProject_fixed hz]
 80088      abel
 80089    rw [dist_eq_norm, heq]
 80090    have hn := (levelSpace P N).norm_starProjection_apply_le (x - z)
 80091    have hv' : ‖x - z‖ < ε / 2 := by simpa only [dist_eq_norm] using hv
 80092    calc
 80093      ‖levelProject P N (x - z) + (z - x)‖ ≤
 80094          ‖levelProject P N (x - z)‖ + ‖z - x‖ := norm_add_le _ _
 80095      _ ≤ ‖x - z‖ + ‖x - z‖ := by rw [norm_sub_rev z x]; exact add_le_add hn le_rfl
 80096      _ < ε := by linarith
 80097  
 80098  theorem levelSpace_mem_domain {N : ℕ} {x : TowerHilbert P} (hx : x ∈ levelSpace P N) :
 80099      x ∈ closedTomitaDomain P := by
 80100    obtain ⟨a, rfl⟩ := hx
 80101    exact local_vector_mem_domain a
 80102  
 80103  theorem modulator_preserves_level {N : ℕ} (x : closedTomitaDomain P)
 80104      (hx : (x : TowerHilbert P) ∈ levelSpace P N) :
 80105      closedModulatorCandidate P x ∈ levelSpace P N := by
 80106    obtain ⟨a, ha⟩ := hx
 80107    have heq : x = ⟨levelEmbedding P N a, local_vector_mem_domain a⟩ :=
 80108      Subtype.ext ha.symm
 80109    rw [heq]
 80110    change closedModulatorCandidate P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80111      local_vector_mem_domain a⟩ ∈ levelSpace P N
 80112    rw [modulatorCandidate_local]
 80113    exact ⟨towerDeltaHalfLevel P N a, rfl⟩
 80114  
 80115  theorem modulator_pairing_level (x : closedTomitaDomain P) {N : ℕ}
 80116      (b : levelSpace P N) :
 80117      inner ℂ (b : TowerHilbert P) (closedModulatorCandidate P x) =
 80118        inner ℂ (closedModulatorCandidate P ⟨b, levelSpace_mem_domain b.property⟩)
 80119          (x : TowerHilbert P) := by
 80120    obtain ⟨a, ha⟩ := b.property
 80121    have heq : b = ⟨levelEmbedding P N a, ⟨a, rfl⟩⟩ := Subtype.ext ha.symm
 80122    subst b
 80123    change inner ℂ ((tof P N a : TowerPre P) : TowerHilbert P) (closedModulatorCandidate P x) =
 80124      inner ℂ (closedModulatorCandidate P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80125        local_vector_mem_domain a⟩) (x : TowerHilbert P)
 80126    rw [modulatorCandidate_local]
 80127    exact modulator_pairing_local x a
 80128  
 80129  #print axioms levelProject_tendsto
 80130  #print axioms modulator_preserves_level
 80131  #print axioms modulator_pairing_level
 80132  end
 80133  end ChatgptAudit
 80134  ''',
 80135      "TGLExt/ModulatorSelfAdjoint.lean":
 80136  r'''-- ---------------------------------------------------------------------
 80137  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80138  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80139  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80140  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80141  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80142  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80143  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80144  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80145  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80146  --   PRESERVADO como marca de procedencia.
 80147  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80148  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80149  --   NOT_FALSIFIED nunca e CONFIRMED.
 80150  -- ---------------------------------------------------------------------
 80151  import TGLExt.LocalTowerProjections
 80152  
 80153  set_option autoImplicit false
````
