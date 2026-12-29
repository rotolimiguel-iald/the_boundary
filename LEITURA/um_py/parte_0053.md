<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 53 de 484 · reading edition, part 53 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 66.565 a 67.981 do um.py; bytes [3768138, 3838192) da fonte (o original exato desta faixa: `curl -L -r 3768138-3838191 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0052.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0054.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0053.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 66565  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66566  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66567  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66568  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66569  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66570  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66571  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66572  -- ---------------------------------------------------------------------
 66573  import TGLExt.CovariantVectorCalculus
 66574  
 66575  set_option autoImplicit false
 66576  set_option maxHeartbeats 2400000
 66577  namespace ChatgptAudit
 66578  open Matrix Filter Topology
 66579  open scoped ContDiff
 66580  noncomputable section
 66581  
 66582  theorem covariant_vector_commutator (U : Set Coordinate4) (hU : IsOpen U)
 66583      (Gamma : ConnectionField4) (V : VectorField4)
 66584      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 66585      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 66586      covariantVectorDerivative Gamma (fun y => covariantVectorDerivative Gamma V y j) x i-
 66587        covariantVectorDerivative Gamma (fun y => covariantVectorDerivative Gamma V y i) x j=
 66588        (coordinateCurvature Gamma x i j).mulVec (V x) := by
 66589    have hdiff (W : VectorField4) (hW : SmoothVectorOn U W) :=
 66590      smooth_vector_differentiableAt U hU W hW x hx
 66591    have hdV := hdiff V hV
 66592    have hdGi := smooth_matrix_differentiableAt U hU _ (hG i) x hx
 66593    have hdGj := smooth_matrix_differentiableAt U hU _ (hG j) x hx
 66594    change (vectorPartial (fun y => vectorPartial V y j+(Gamma y j).mulVec (V y)) x i+
 66595        (Gamma x i).mulVec (vectorPartial V x j+(Gamma x j).mulVec (V x)))-
 66596      (vectorPartial (fun y => vectorPartial V y i+(Gamma y i).mulVec (V y)) x j+
 66597        (Gamma x j).mulVec (vectorPartial V x i+(Gamma x i).mulVec (V x)))=_
 66598    rw [vectorPartial_add _ _ x (hdiff _ (vectorPartial_smooth U hU V hV j))
 66599        (hdiff _ (matrix_mulVec_smooth U _ V (hG j) hV)) i,
 66600      vectorPartial_add _ _ x (hdiff _ (vectorPartial_smooth U hU V hV i))
 66601        (hdiff _ (matrix_mulVec_smooth U _ V (hG i) hV)) j,
 66602      vectorPartial_mulVec _ V x hdGj hdV i,vectorPartial_mulVec _ V x hdGi hdV j,
 66603      vectorPartial_commute U hU V hV x hx i j]
 66604    simp only [coordinateCurvature,connectionCurvatureJet,connectionFirstJet,
 66605      Matrix.add_mulVec,Matrix.sub_mulVec,Matrix.mulVec_add,Matrix.mulVec_mulVec]
 66606    abel
 66607  
 66608  theorem mixed_gradient_component (Gamma : ConnectionField4) (V : VectorField4)
 66609      (x : Coordinate4) (i j a : Fin 4) :
 66610      mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x i a j=
 66611        covariantVectorDerivative Gamma (fun y => covariantVectorDerivative Gamma V y j) x i a-
 66612          ∑ l, Gamma x i l j*covariantVectorDerivative Gamma V x l a := by
 66613    simp only [mixedCovariantDerivative,Matrix.sub_apply,Matrix.add_apply,Matrix.mul_apply,
 66614      tensorFieldJet,covariantVectorGradient,covariantVectorDerivative,vectorPartial,
 66615      Matrix.mulVec,dotProduct,Pi.add_apply,mul_comm]
 66616  
 66617  theorem mixed_gradient_commutator (U : Set Coordinate4) (hU : IsOpen U)
 66618      (Gamma : ConnectionField4) (V : VectorField4)
 66619      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 66620      (x : Coordinate4) (hx : x∈U)
 66621      (ht : ∀ i j a, Gamma x i a j=Gamma x j a i) (i j a : Fin 4) :
 66622      mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x i a j-
 66623        mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x j a i=
 66624        (coordinateCurvature Gamma x i j).mulVec (V x) a := by
 66625    rw [mixed_gradient_component,mixed_gradient_component]
 66626    have he : (∑ l, Gamma x i l j*covariantVectorDerivative Gamma V x l a)=
 66627        ∑ l, Gamma x j l i*covariantVectorDerivative Gamma V x l a := by
 66628      apply Finset.sum_congr rfl
 66629      intro l _
 66630      rw [ht i j l]
 66631    rw [he]
 66632    have hc := congrArg (fun v : Coordinate4 => v a)
 66633      (covariant_vector_commutator U hU Gamma V hG hV x hx i j)
 66634    simp only [Pi.sub_apply] at hc
 66635    linarith
 66636  
 66637  theorem covariant_vector_matrix_product (Gamma : ConnectionField4)
 66638      (A : TensorField4) (V : VectorField4) (x : Coordinate4)
 66639      (hA : ∀ a b, DifferentiableAt ℝ (fun y => A y a b) x)
 66640      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) (i : Fin 4) :
 66641      covariantVectorDerivative Gamma (fun y => (A y).mulVec (V y)) x i=
 66642        (mixedCovariantDerivative Gamma A x i).mulVec (V x)+
 66643          (A x).mulVec (covariantVectorDerivative Gamma V x i) := by
 66644    unfold covariantVectorDerivative
 66645    rw [vectorPartial_mulVec A V x hA hV i]
 66646    simp only [mixedCovariantDerivative,Matrix.add_mulVec,Matrix.sub_mulVec,
 66647      Matrix.mulVec_add,Matrix.mulVec_mulVec]
 66648    abel
 66649  
 66650  theorem mixed_covariant_trace (Gamma : ConnectionField4) (A : TensorField4)
 66651      (x : Coordinate4) (hA : ∀ a b, DifferentiableAt ℝ (fun y => A y a b) x) (i : Fin 4) :
 66652      Matrix.trace (mixedCovariantDerivative Gamma A x i)=
 66653        coordinatePartial (fun y => Matrix.trace (A y)) x i := by
 66654    rw [coordinatePartial_trace A x hA i]
 66655    unfold mixedCovariantDerivative
 66656    rw [Matrix.trace_sub,Matrix.trace_add,Matrix.trace_mul_comm (Gamma x i) (A x)]
 66657    abel
 66658  
 66659  #print axioms covariant_vector_commutator
 66660  #print axioms mixed_gradient_component
 66661  #print axioms mixed_gradient_commutator
 66662  #print axioms covariant_vector_matrix_product
 66663  #print axioms mixed_covariant_trace
 66664  end
 66665  end ChatgptAudit
 66666  ''',
 66667      "TGLExt/BoundaryEntropyBridge.lean":
 66668  r'''-- ---------------------------------------------------------------------
 66669  -- PEDRA DA BANCADA CHATGPT — ENTREGA_011 (05-06/09/2026), transposta em 06/09/2026
 66670  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66671  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66672  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66673  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66674  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66675  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66676  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66677  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66678  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66679  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66680  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66681  -- ---------------------------------------------------------------------
 66682  import TGLExt.TowerEntropyScaling
 66683  import TGLExt.SchmidtCutPurification
 66684  
 66685  set_option autoImplicit false
 66686  set_option maxHeartbeats 2200000
 66687  namespace ChatgptAudit
 66688  open Matrix TGLExt
 66689  open scoped Kronecker ComplexOrder
 66690  noncomputable section
 66691  
 66692  def towerCutDensity (P : SiteProfile) (N : ℕ) :
 66693      Matrix (chainIdx N × chainIdx N) (chainIdx N × chainIdx N) ℂ :=
 66694    pureCutDensity (towerW P N)
 66695  
 66696  def reducedDiagonalEntropy {ι : Type} [Fintype ι]
 66697      (rho : Matrix (ι × ι) (ι × ι) ℂ) : ℝ :=
 66698    finiteEntropy (fun i => (partialTraceRight rho i i).re)
 66699  
 66700  theorem tower_cut_density_properties (P : SiteProfile) (N : ℕ) :
 66701      (towerCutDensity P N).PosSemidef ∧
 66702      Matrix.trace (towerCutDensity P N)=1 ∧
 66703      towerCutDensity P N*towerCutDensity P N=towerCutDensity P N := by
 66704    exact ⟨pure_cut_positive _, pure_cut_trace_one _ (fun i => (towerW_pos P N i).le) (towerW_sum P N),
 66705      pure_cut_idempotent _ (fun i => (towerW_pos P N i).le) (towerW_sum P N)⟩
 66706  
 66707  theorem tower_cut_marginals (P : SiteProfile) (N : ℕ) :
 66708      partialTraceRight (towerCutDensity P N)=Matrix.diagonal (fun i => (towerW P N i:ℂ)) ∧
 66709      partialTraceLeft (towerCutDensity P N)=Matrix.diagonal (fun i => (towerW P N i:ℂ)) :=
 66710    ⟨pure_cut_right_reduction _ (fun i => (towerW_pos P N i).le),
 66711      pure_cut_left_reduction _ (fun i => (towerW_pos P N i).le)⟩
 66712  
 66713  theorem tower_cut_expectation (P : SiteProfile) (N : ℕ)
 66714      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 66715      Matrix.trace (towerCutDensity P N*(a ⊗ₖ (1:Matrix (chainIdx N) (chainIdx N) ℂ)))=
 66716        tState P N a :=
 66717    pure_cut_left_expectation _ (fun i => (towerW_pos P N i).le) a
 66718  
 66719  theorem tower_cut_prefix_coherence (P : SiteProfile) (N : ℕ)
 66720      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 66721      Matrix.trace (towerCutDensity P (N+1)*
 66722        (towerStep a ⊗ₖ (1:Matrix (chainIdx (N+1)) (chainIdx (N+1)) ℂ)))=
 66723      Matrix.trace (towerCutDensity P N*(a ⊗ₖ (1:Matrix (chainIdx N) (chainIdx N) ℂ))) := by
 66724    rw [tower_cut_expectation,tower_cut_expectation,tState_towerStep]
 66725  
 66726  theorem tower_cut_reduced_entropy (P : SiteProfile) (N : ℕ) :
 66727      reducedDiagonalEntropy (towerCutDensity P N)=towerEntropy P N := by
 66728    unfold reducedDiagonalEntropy
 66729    rw [(tower_cut_marginals P N).1]
 66730    simp only [Matrix.diagonal_apply_eq,Complex.ofReal_re]
 66731    rfl
 66732  
 66733  theorem tower_cut_entropy_sum (P : SiteProfile) (N : ℕ) :
 66734      reducedDiagonalEntropy (towerCutDensity P N)=
 66735        ∑ n∈Finset.range (N+1), Real.binEntropy (P.w n) := by
 66736    rw [tower_cut_reduced_entropy,tower_entropy_sum]
 66737  
 66738  theorem tower_cut_modular_entropy (P : SiteProfile) (N : ℕ) :
 66739      Matrix.trace (towerCutDensity P N*
 66740        (diagonalModularGenerator (towerW P N) ⊗ₖ (1:Matrix (chainIdx N) (chainIdx N) ℂ)))=
 66741          (reducedDiagonalEntropy (towerCutDensity P N):ℂ) := by
 66742    rw [tower_cut_expectation,tower_cut_reduced_entropy]
 66743    exact (tower_entropy_modular_expectation P N).symm
 66744  
 66745  theorem tower_cut_left_faithful (P : SiteProfile) (N : ℕ)
 66746      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 66747      (hz : Matrix.trace (towerCutDensity P N*
 66748        ((aᴴ*a) ⊗ₖ (1:Matrix (chainIdx N) (chainIdx N) ℂ)))=0) : a=0 := by
 66749    rw [tower_cut_expectation] at hz
 66750    exact tInner_self_definite P N hz
 66751  
 66752  theorem chain_indices_distinct (N : ℕ) : ∃ i j : chainIdx N, i≠j := by
 66753    induction N with
 66754    | zero => exact ⟨(0:Fin 2), (1:Fin 2), by decide⟩
 66755    | succ N ih =>
 66756      obtain ⟨i,j,hij⟩ := ih
 66757      exact ⟨(i,(0:Fin 2)),(j,(0:Fin 2)), fun h => hij (congrArg Prod.fst h)⟩
 66758  
 66759  theorem tower_cut_full_not_faithful (P : SiteProfile) (N : ℕ) :
 66760      ∃ a : Matrix (chainIdx N × chainIdx N) (chainIdx N × chainIdx N) ℂ,
 66761        a≠0 ∧ Matrix.trace (towerCutDensity P N*(aᴴ*a))=0 := by
 66762    obtain ⟨i,j,hij⟩ := chain_indices_distinct N
 66763    obtain ⟨hne,hzero⟩ := pure_cut_annihilated_projection (towerW P N) i j hij
 66764    refine ⟨Matrix.single (i,j) (i,j) 1,hne,?_⟩
 66765    simpa only [towerCutDensity,Matrix.conjTranspose_single,star_one,Matrix.single_mul_single_same,one_mul] using hzero
 66766  
 66767  theorem tower_cut_chosen_area (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p)
 66768      (areaUnit : ℝ) (ha : areaUnit≠0) (N : ℕ) :
 66769      reducedDiagonalEntropy (towerCutDensity P N)=
 66770        (Real.binEntropy p/areaUnit)*countArea areaUnit N := by
 66771    rw [tower_cut_reduced_entropy]
 66772    exact entropy_as_chosen_count_area P p hp areaUnit ha N
 66773  
 66774  #print axioms tower_cut_density_properties
 66775  #print axioms tower_cut_marginals
 66776  #print axioms tower_cut_expectation
 66777  #print axioms tower_cut_prefix_coherence
 66778  #print axioms tower_cut_reduced_entropy
 66779  #print axioms tower_cut_entropy_sum
 66780  #print axioms tower_cut_modular_entropy
 66781  #print axioms tower_cut_left_faithful
 66782  #print axioms chain_indices_distinct
 66783  #print axioms tower_cut_full_not_faithful
 66784  #print axioms tower_cut_chosen_area
 66785  end
 66786  end ChatgptAudit
 66787  ''',
 66788      "TGLExt/EntropyGeometryControls.lean":
 66789  r'''-- ---------------------------------------------------------------------
 66790  -- PEDRA DA BANCADA CHATGPT — ENTREGA_011 (05-06/09/2026), transposta em 06/09/2026
 66791  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66792  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66793  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66794  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66795  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66796  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66797  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66798  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66799  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66800  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66801  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66802  -- ---------------------------------------------------------------------
 66803  import TGLExt.BoundaryEntropyBridge
 66804  
 66805  set_option autoImplicit false
 66806  set_option maxHeartbeats 2200000
 66807  namespace ChatgptAudit
 66808  open Matrix TGLExt
 66809  open scoped Kronecker ComplexOrder
 66810  noncomputable section
 66811  variable {ι : Type} [DecidableEq ι]
 66812  
 66813  theorem pure_cut_coherence_entry (p : ι → ℝ) (i j : ι) :
 66814      pureCutDensity p (i,i) (j,j)=(Real.sqrt (p i):ℂ)*(Real.sqrt (p j):ℂ) := by
 66815    simp [pureCutDensity,Matrix.vecMulVec,schmidtAmplitude]
 66816  
 66817  theorem pure_cut_not_product (p : ι → ℝ) (i j : ι) (hij : i≠j)
 66818      (hi : 0<p i) (hj : 0<p j) :
 66819      pureCutDensity p≠
 66820        (Matrix.diagonal (fun k => (p k:ℂ)) ⊗ₖ Matrix.diagonal (fun k => (p k:ℂ))) := by
 66821    intro heq
 66822    have he := congrArg (fun A : Matrix (ι × ι) (ι × ι) ℂ => A (i,i) (j,j)) heq
 66823    rw [pure_cut_coherence_entry] at he
 66824    have hd : (Matrix.diagonal (fun k => (p k:ℂ)) ⊗ₖ
 66825        Matrix.diagonal (fun k => (p k:ℂ))) (i,i) (j,j)=0 := by
 66826      simp only [Matrix.kroneckerMap_apply,Matrix.diagonal_apply_ne _ hij,zero_mul]
 66827    rw [hd] at he
 66828    exact (mul_ne_zero (Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.2 hi)))
 66829      (Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.2 hj)))) he
 66830  
 66831  theorem half_cut_positive_normalized_pure :
 66832      (pureCutDensity (siteW (1/2))).PosSemidef ∧
 66833      Matrix.trace (pureCutDensity (siteW (1/2)))=1 ∧
 66834      pureCutDensity (siteW (1/2))*pureCutDensity (siteW (1/2))=
 66835        pureCutDensity (siteW (1/2)) := by
 66836    have hp : ∀ i : Fin 2, 0 ≤ siteW (1/2) i :=
 66837      fun i => (siteW_pos (by norm_num) (by norm_num) i).le
 66838    exact ⟨pure_cut_positive _,pure_cut_trace_one _ hp (siteW_sum _),
 66839      pure_cut_idempotent _ hp (siteW_sum _)⟩
 66840  
 66841  theorem half_cut_entropy :
 66842      reducedDiagonalEntropy (pureCutDensity (siteW (1/2)))=Real.log 2 := by
 66843    have hp : ∀ i : Fin 2, 0 ≤ siteW (1/2) i :=
 66844      fun i => (siteW_pos (by norm_num) (by norm_num) i).le
 66845    unfold reducedDiagonalEntropy
 66846    rw [pure_cut_right_reduction _ hp]
 66847    simp only [Matrix.diagonal_apply_eq,Complex.ofReal_re]
 66848    rw [site_entropy_binary]
 66849    simpa only [one_div] using Real.binEntropy_two_inv
 66850  
 66851  theorem half_cut_not_product :
 66852      pureCutDensity (siteW (1/2))≠
 66853        (Matrix.diagonal (fun k => (siteW (1/2) k:ℂ)) ⊗ₖ
 66854         Matrix.diagonal (fun k => (siteW (1/2) k:ℂ))) := by
 66855    exact pure_cut_not_product _ (0:Fin 2) (1:Fin 2) (by decide)
 66856      (by norm_num [siteW]) (by norm_num [siteW])
 66857  
 66858  theorem product_control_information :
 66859      diagonalMutualInformation (productWeights (siteW (1/2)) (siteW (1/2)))=0 :=
 66860    product_mutual_information_zero _ _ (siteW_sum _) (siteW_sum _)
 66861  
 66862  theorem complement_entropy_invariance (p : ℝ) :
 66863      finiteEntropy (siteW (1-p))=finiteEntropy (siteW p) := by
 66864    rw [site_entropy_binary,site_entropy_binary,Real.binEntropy_one_sub]
 66865  
 66866  theorem two_area_calibrations (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p) (N : ℕ) :
 66867      reducedDiagonalEntropy (towerCutDensity P N)=Real.binEntropy p*countArea 1 N ∧
 66868      reducedDiagonalEntropy (towerCutDensity P N)=(Real.binEntropy p/2)*countArea 2 N ∧
 66869      countArea 1 N≠countArea 2 N := by
 66870    refine ⟨?_,tower_cut_chosen_area P p hp 2 (by norm_num) N,?_⟩
 66871    · simpa using tower_cut_chosen_area P p hp 1 (by norm_num) N
 66872    · unfold countArea
 66873      have hn : (0:ℝ)≤N := Nat.cast_nonneg N
 66874      intro he
 66875      linarith
 66876  
 66877  theorem chosen_area_rescales_einstein_coefficient (p areaUnit scale : ℝ) :
 66878      2*Real.pi/(Real.binEntropy p/(scale*areaUnit))=
 66879        scale*(2*Real.pi/(Real.binEntropy p/areaUnit)) := by
 66880    simp only [div_eq_mul_inv,_root_.mul_inv_rev,_root_.inv_inv]
 66881    ring
 66882  
 66883  #print axioms pure_cut_coherence_entry
 66884  #print axioms pure_cut_not_product
 66885  #print axioms half_cut_positive_normalized_pure
 66886  #print axioms half_cut_entropy
 66887  #print axioms half_cut_not_product
 66888  #print axioms product_control_information
 66889  #print axioms complement_entropy_invariance
 66890  #print axioms two_area_calibrations
 66891  #print axioms chosen_area_rescales_einstein_coefficient
 66892  end
 66893  end ChatgptAudit
 66894  ''',
 66895      "TGLExt/FiniteEntropyAlgebra.lean":
 66896  r'''-- ---------------------------------------------------------------------
 66897  -- PEDRA DA BANCADA CHATGPT — ENTREGA_011 (05-06/09/2026), transposta em 06/09/2026
 66898  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66899  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66900  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66901  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66902  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66903  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66904  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66905  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66906  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66907  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66908  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66909  -- ---------------------------------------------------------------------
 66910  import TGLExt.TowerDefinite
 66911  import TGLExt.ModularFirstLaw
 66912  import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
 66913  
 66914  set_option autoImplicit false
 66915  set_option maxHeartbeats 1800000
 66916  namespace ChatgptAudit
 66917  open Matrix TGLExt
 66918  noncomputable section
 66919  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 66920  
 66921  def entropyAtom (x : ℝ) : ℝ := -(x*Real.log x)
 66922  def finiteEntropy (p : ι → ℝ) : ℝ := ∑ i, entropyAtom (p i)
 66923  def productWeights (p : ι → ℝ) (q : κ → ℝ) : ι × κ → ℝ := fun x => p x.1*q x.2
 66924  
 66925  def leftMarginal (w : ι × κ → ℝ) : ι → ℝ := fun i => ∑ j, w (i,j)
 66926  def rightMarginal (w : ι × κ → ℝ) : κ → ℝ := fun j => ∑ i, w (i,j)
 66927  def diagonalMutualInformation (w : ι × κ → ℝ) : ℝ :=
 66928    finiteEntropy (leftMarginal w)+finiteEntropy (rightMarginal w)-finiteEntropy w
 66929  
 66930  def diagonalModularGenerator [DecidableEq ι] (p : ι → ℝ) : Matrix ι ι ℂ :=
 66931    Matrix.diagonal (fun i => ((-Real.log (p i) : ℝ) : ℂ))
 66932  
 66933  theorem entropyAtom_zero : entropyAtom 0=0 := by simp [entropyAtom]
 66934  theorem entropyAtom_one : entropyAtom 1=0 := by simp [entropyAtom]
 66935  
 66936  theorem entropyAtom_mul (x y : ℝ) :
 66937      entropyAtom (x*y)=y*entropyAtom x+x*entropyAtom y := by
 66938    by_cases hx : x=0
 66939    · simp [hx,entropyAtom_zero]
 66940    by_cases hy : y=0
 66941    · simp [hy,entropyAtom_zero]
 66942    unfold entropyAtom
 66943    rw [Real.log_mul hx hy]
 66944    ring
 66945  
 66946  theorem finiteEntropy_neg_sum (p : ι → ℝ) :
 66947      finiteEntropy p= -(∑ i, p i*Real.log (p i)) := by
 66948    simp [finiteEntropy,entropyAtom,Finset.sum_neg_distrib]
 66949  
 66950  theorem product_weights_sum (p : ι → ℝ) (q : κ → ℝ)
 66951      (hp : ∑ i, p i=1) (hq : ∑ j, q j=1) :
 66952      ∑ x, productWeights p q x=1 := by
 66953    simp only [productWeights,Fintype.sum_prod_type,← Finset.mul_sum,hq,mul_one,hp]
 66954  
 66955  theorem finiteEntropy_product (p : ι → ℝ) (q : κ → ℝ)
 66956      (hp : ∑ i, p i=1) (hq : ∑ j, q j=1) :
 66957      finiteEntropy (productWeights p q)=finiteEntropy p+finiteEntropy q := by
 66958    simp only [finiteEntropy,productWeights,Fintype.sum_prod_type,entropyAtom_mul,Finset.sum_add_distrib]
 66959    simp only [← Finset.sum_mul,← Finset.mul_sum,hp,hq,one_mul]
 66960  
 66961  omit [Fintype ι] in
 66962  theorem product_left_marginal (p : ι → ℝ) (q : κ → ℝ) (hq : ∑ j, q j=1) :
 66963      leftMarginal (productWeights p q)=p := by
 66964    funext i
 66965    simp only [leftMarginal,productWeights,← Finset.mul_sum,hq,mul_one]
 66966  
 66967  omit [Fintype κ] in
 66968  theorem product_right_marginal (p : ι → ℝ) (q : κ → ℝ) (hp : ∑ i, p i=1) :
 66969      rightMarginal (productWeights p q)=q := by
 66970    funext j
 66971    simp only [rightMarginal,productWeights,← Finset.sum_mul,hp,one_mul]
 66972  
 66973  theorem product_mutual_information_zero (p : ι → ℝ) (q : κ → ℝ)
 66974      (hp : ∑ i, p i=1) (hq : ∑ j, q j=1) :
 66975      diagonalMutualInformation (productWeights p q)=0 := by
 66976    rw [diagonalMutualInformation,product_left_marginal p q hq,product_right_marginal p q hp,
 66977      finiteEntropy_product p q hp hq]
 66978    ring
 66979  
 66980  theorem site_entropy_binary (p : ℝ) :
 66981      finiteEntropy (siteW p)=Real.binEntropy p := by
 66982    rw [Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub]
 66983    norm_num [finiteEntropy,siteW,Fin.sum_univ_two,entropyAtom,Real.negMulLog]
 66984    ring
 66985  
 66986  theorem entropy_diagonal_modular_expectation [DecidableEq ι] (p : ι → ℝ) :
 66987      (finiteEntropy p : ℂ)=∑ i, (p i : ℂ)*diagonalModularGenerator p i i := by
 66988    simp only [finiteEntropy,Complex.ofReal_sum,diagonalModularGenerator,Matrix.diagonal_apply_eq]
 66989    apply Finset.sum_congr rfl
 66990    intro i _
 66991    unfold entropyAtom
 66992    push_cast
 66993    ring
 66994  
 66995  theorem finite_entropy_first_law (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∑ i, q i=0) :
 66996      HasDerivAt (fun e : ℝ => finiteEntropy (fun i => p i+e*q i))
 66997        (∑ i, q i*(-Real.log (p i))) 0 := by
 66998    classical
 66999    simpa only [finiteEntropy_neg_sum] using first_law_diagonal p q hp hq
 67000  
 67001  #print axioms entropyAtom_zero
 67002  #print axioms entropyAtom_one
 67003  #print axioms entropyAtom_mul
 67004  #print axioms finiteEntropy_neg_sum
 67005  #print axioms product_weights_sum
 67006  #print axioms finiteEntropy_product
 67007  #print axioms product_left_marginal
 67008  #print axioms product_right_marginal
 67009  #print axioms product_mutual_information_zero
 67010  #print axioms site_entropy_binary
 67011  #print axioms entropy_diagonal_modular_expectation
 67012  #print axioms finite_entropy_first_law
 67013  end
 67014  end ChatgptAudit
 67015  ''',
 67016      "TGLExt/SchmidtCutPurification.lean":
 67017  r'''-- ---------------------------------------------------------------------
 67018  -- PEDRA DA BANCADA CHATGPT — ENTREGA_011 (05-06/09/2026), transposta em 06/09/2026
 67019  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67020  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67021  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67022  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67023  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67024  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67025  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67026  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67027  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67028  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67029  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67030  -- ---------------------------------------------------------------------
 67031  import TGLExt.FiniteEntropyAlgebra
 67032  import Mathlib.LinearAlgebra.Matrix.PosDef
 67033  import Mathlib.Analysis.Complex.Order
 67034  
 67035  set_option autoImplicit false
 67036  set_option maxHeartbeats 2600000
 67037  namespace ChatgptAudit
 67038  open Matrix
 67039  open scoped Kronecker ComplexOrder
 67040  noncomputable section
 67041  variable {ι : Type} [Fintype ι] [DecidableEq ι]
 67042  
 67043  def schmidtAmplitude (p : ι → ℝ) : ι × ι → ℂ :=
 67044    fun x => if x.1=x.2 then (Real.sqrt (p x.1) : ℂ) else 0
 67045  
 67046  def pureCutDensity (p : ι → ℝ) : Matrix (ι × ι) (ι × ι) ℂ :=
 67047    Matrix.vecMulVec (schmidtAmplitude p) (star (schmidtAmplitude p))
 67048  
 67049  def partialTraceRight (rho : Matrix (ι × ι) (ι × ι) ℂ) : Matrix ι ι ℂ :=
 67050    fun i k => ∑ j, rho (i,j) (k,j)
 67051  
 67052  def partialTraceLeft (rho : Matrix (ι × ι) (ι × ι) ℂ) : Matrix ι ι ℂ :=
 67053    fun j l => ∑ i, rho (i,j) (i,l)
 67054  
 67055  theorem sqrt_weight_product (x : ℝ) (hx : 0≤x) :
 67056      (Real.sqrt x : ℂ)*star (Real.sqrt x : ℂ)=(x:ℂ) := by
 67057    simp only [Complex.star_def,Complex.conj_ofReal,← Complex.ofReal_mul,Real.mul_self_sqrt hx]
 67058  
 67059  omit [Fintype ι] in
 67060  theorem schmidt_amplitude_norm (p : ι → ℝ) (hp : ∀ i, 0≤p i) (i j : ι) :
 67061      schmidtAmplitude p (i,j)*star (schmidtAmplitude p (i,j))=
 67062        if i=j then (p i:ℂ) else 0 := by
 67063    by_cases h : i=j
 67064    · subst j
 67065      simpa only [schmidtAmplitude,ite_true] using sqrt_weight_product (p i) (hp i)
 67066    · simp [schmidtAmplitude,h]
 67067  
 67068  theorem schmidt_amplitude_normalized (p : ι → ℝ) (hp : ∀ i, 0≤p i) (hs : ∑ i, p i=1) :
 67069      ∑ x, schmidtAmplitude p x*star (schmidtAmplitude p x)=1 := by
 67070    rw [Fintype.sum_prod_type]
 67071    simp only [schmidt_amplitude_norm p hp]
 67072    simpa [eq_comm,← Complex.ofReal_sum] using congrArg (fun r : ℝ => (r:ℂ)) hs
 67073  
 67074  theorem pure_cut_positive (p : ι → ℝ) : (pureCutDensity p).PosSemidef :=
 67075    Matrix.posSemidef_vecMulVec_self_star _
 67076  
 67077  theorem pure_cut_trace_one (p : ι → ℝ) (hp : ∀ i, 0≤p i) (hs : ∑ i, p i=1) :
 67078      Matrix.trace (pureCutDensity p)=1 := by
 67079    change (∑ x, schmidtAmplitude p x*star (schmidtAmplitude p x))=1
 67080    exact schmidt_amplitude_normalized p hp hs
 67081  
 67082  theorem pure_cut_idempotent (p : ι → ℝ) (hp : ∀ i, 0≤p i) (hs : ∑ i, p i=1) :
 67083      pureCutDensity p*pureCutDensity p=pureCutDensity p := by
 67084    ext a b
 67085    change (∑ c, (schmidtAmplitude p a*star (schmidtAmplitude p c))*
 67086      (schmidtAmplitude p c*star (schmidtAmplitude p b)))=
 67087        schmidtAmplitude p a*star (schmidtAmplitude p b)
 67088    calc
 67089      _=schmidtAmplitude p a*(∑ c, schmidtAmplitude p c*star (schmidtAmplitude p c))*
 67090          star (schmidtAmplitude p b) := by
 67091        simp only [Finset.mul_sum,Finset.sum_mul]
 67092        apply Finset.sum_congr rfl
 67093        intro c _
 67094        ring
 67095      _=_ := by rw [schmidt_amplitude_normalized p hp hs]; ring
 67096  
 67097  theorem pure_cut_right_reduction (p : ι → ℝ) (hp : ∀ i, 0≤p i) :
 67098      partialTraceRight (pureCutDensity p)=Matrix.diagonal (fun i => (p i:ℂ)) := by
 67099    ext i k
 67100    by_cases hik : i=k
 67101    · subst k
 67102      change (∑ j, schmidtAmplitude p (i,j)*star (schmidtAmplitude p (i,j)))=_
 67103      simp only [schmidt_amplitude_norm p hp]
 67104      simp
 67105    · rw [Matrix.diagonal_apply_ne _ hik]
 67106      apply Finset.sum_eq_zero
 67107      intro j _
 67108      change schmidtAmplitude p (i,j)*star (schmidtAmplitude p (k,j))=0
 67109      by_cases hij : i=j
 67110      · subst j
 67111        simp [schmidtAmplitude,Ne.symm hik]
 67112      · simp [schmidtAmplitude,hij]
 67113  
 67114  theorem pure_cut_left_reduction (p : ι → ℝ) (hp : ∀ i, 0≤p i) :
 67115      partialTraceLeft (pureCutDensity p)=Matrix.diagonal (fun i => (p i:ℂ)) := by
 67116    ext j l
 67117    by_cases hjl : j=l
 67118    · subst l
 67119      change (∑ i, schmidtAmplitude p (i,j)*star (schmidtAmplitude p (i,j)))=_
 67120      simp only [schmidt_amplitude_norm p hp]
 67121      simp
 67122    · rw [Matrix.diagonal_apply_ne _ hjl]
 67123      apply Finset.sum_eq_zero
 67124      intro i _
 67125      change schmidtAmplitude p (i,j)*star (schmidtAmplitude p (i,l))=0
 67126      by_cases hij : i=j
 67127      · subst i
 67128        simp [schmidtAmplitude,hjl]
 67129      · simp [schmidtAmplitude,hij]
 67130  
 67131  theorem trace_partial_right (rho : Matrix (ι × ι) (ι × ι) ℂ) (a : Matrix ι ι ℂ) :
 67132      Matrix.trace (rho*(a ⊗ₖ (1:Matrix ι ι ℂ)))=Matrix.trace (partialTraceRight rho*a) := by
 67133    simp only [Matrix.trace,Matrix.diag,Matrix.mul_apply,Fintype.sum_prod_type,
 67134      Matrix.kroneckerMap_apply,Matrix.one_apply,partialTraceRight]
 67135    simp only [mul_ite,mul_one,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,if_true,Finset.sum_mul]
 67136    apply Finset.sum_congr rfl
 67137    intro i _
 67138    exact Finset.sum_comm
 67139  
 67140  theorem pure_cut_left_expectation (p : ι → ℝ) (hp : ∀ i, 0≤p i) (a : Matrix ι ι ℂ) :
 67141      Matrix.trace (pureCutDensity p*(a ⊗ₖ (1:Matrix ι ι ℂ)))=∑ i, (p i:ℂ)*a i i := by
 67142    rw [trace_partial_right,pure_cut_right_reduction p hp]
 67143    simp [Matrix.trace,Matrix.diag,Matrix.diagonal_mul]
 67144  
 67145  omit [Fintype ι] in
 67146  theorem pure_cut_off_diagonal_zero (p : ι → ℝ) (i j : ι) (hij : i≠j) :
 67147      pureCutDensity p (i,j) (i,j)=0 := by
 67148    simp [pureCutDensity,Matrix.vecMulVec,schmidtAmplitude,hij]
 67149  
 67150  theorem pure_cut_annihilated_projection (p : ι → ℝ) (i j : ι) (hij : i≠j) :
 67151      (Matrix.single (i,j) (i,j) (1:ℂ) : Matrix (ι × ι) (ι × ι) ℂ)≠0 ∧
 67152      Matrix.trace (pureCutDensity p*Matrix.single (i,j) (i,j) 1)=0 := by
 67153    constructor
 67154    · intro hz
 67155      have he := congrArg (fun A : Matrix (ι × ι) (ι × ι) ℂ => A (i,j) (i,j)) hz
 67156      simp at he
 67157    · rw [Matrix.trace_mul_single,pure_cut_off_diagonal_zero p i j hij]
 67158      simp
 67159  
 67160  #print axioms sqrt_weight_product
 67161  #print axioms schmidt_amplitude_norm
 67162  #print axioms schmidt_amplitude_normalized
 67163  #print axioms pure_cut_positive
 67164  #print axioms pure_cut_trace_one
 67165  #print axioms pure_cut_idempotent
 67166  #print axioms pure_cut_right_reduction
 67167  #print axioms pure_cut_left_reduction
 67168  #print axioms trace_partial_right
 67169  #print axioms pure_cut_left_expectation
 67170  #print axioms pure_cut_off_diagonal_zero
 67171  #print axioms pure_cut_annihilated_projection
 67172  end
 67173  end ChatgptAudit
 67174  ''',
 67175      "TGLExt/TowerEntropyScaling.lean":
 67176  r'''-- ---------------------------------------------------------------------
 67177  -- PEDRA DA BANCADA CHATGPT — ENTREGA_011 (05-06/09/2026), transposta em 06/09/2026
 67178  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67179  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67180  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67181  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67182  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67183  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67184  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67185  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67186  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67187  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67188  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67189  -- ---------------------------------------------------------------------
 67190  import TGLExt.FiniteEntropyAlgebra
 67191  import TGLExt.ChainVolumePositive
 67192  
 67193  set_option autoImplicit false
 67194  set_option maxHeartbeats 2200000
 67195  namespace ChatgptAudit
 67196  open Matrix TGLExt Filter Topology
 67197  noncomputable section
 67198  
 67199  def towerEntropy (P : SiteProfile) (N : ℕ) : ℝ := finiteEntropy (towerW P N)
 67200  def countArea (areaUnit : ℝ) (N : ℕ) : ℝ := areaUnit*((N:ℝ)+1)
 67201  
 67202  theorem tower_entropy_zero (P : SiteProfile) :
 67203      towerEntropy P 0=Real.binEntropy (P.w 0) := site_entropy_binary (P.w 0)
 67204  
 67205  theorem tower_entropy_succ (P : SiteProfile) (N : ℕ) :
 67206      towerEntropy P (N+1)=towerEntropy P N+Real.binEntropy (P.w (N+1)) := by
 67207    change finiteEntropy (productWeights (towerW P N) (siteW (P.w (N+1))))=_
 67208    rw [finiteEntropy_product _ _ (towerW_sum P N) (siteW_sum _),site_entropy_binary]
 67209    rfl
 67210  
 67211  theorem tower_entropy_sum (P : SiteProfile) (N : ℕ) :
 67212      towerEntropy P N=∑ n∈Finset.range (N+1), Real.binEntropy (P.w n) := by
 67213    induction N with
 67214    | zero => simp [tower_entropy_zero]
 67215    | succ N ih =>
 67216      rw [tower_entropy_succ,Finset.sum_range_succ,ih]
 67217  
 67218  theorem tower_entropy_uniform (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p) (N : ℕ) :
 67219      towerEntropy P N=((N:ℝ)+1)*Real.binEntropy p := by
 67220    rw [tower_entropy_sum]
 67221    simp only [hp,Finset.sum_const,Finset.card_range,nsmul_eq_mul,Nat.cast_add,Nat.cast_one]
 67222  
 67223  theorem tower_entropy_positive (P : SiteProfile) (N : ℕ) : 0<towerEntropy P N := by
 67224    induction N with
 67225    | zero => rw [tower_entropy_zero]; exact Real.binEntropy_pos (P.pos 0) (P.lt_one 0)
 67226    | succ N ih =>
 67227      rw [tower_entropy_succ]
 67228      exact add_pos ih (Real.binEntropy_pos (P.pos (N+1)) (P.lt_one (N+1)))
 67229  
 67230  theorem tower_entropy_modular_expectation (P : SiteProfile) (N : ℕ) :
 67231      (towerEntropy P N : ℂ)=tState P N (diagonalModularGenerator (towerW P N)) :=
 67232    entropy_diagonal_modular_expectation (towerW P N)
 67233  
 67234  theorem tower_product_information_zero (P : SiteProfile) (N : ℕ) :
 67235      diagonalMutualInformation (productWeights (towerW P N) (siteW (P.w (N+1))))=0 :=
 67236    product_mutual_information_zero _ _ (towerW_sum P N) (siteW_sum _)
 67237  
 67238  theorem entropy_normalized_volume (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p) (N : ℕ) :
 67239      towerEntropy P N=Real.binEntropy p*
 67240        (omegaState P (normalizedVolumeObject P (Finset.range (N+1)))).re := by
 67241    rw [tower_entropy_uniform P p hp N,normalizedVolume_state]
 67242    simp
 67243    ring
 67244  
 67245  theorem tower_entropy_density (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p) (N : ℕ) :
 67246      towerEntropy P N/((N:ℝ)+1)=Real.binEntropy p := by
 67247    rw [tower_entropy_uniform P p hp N]
 67248    have hn : (N:ℝ)+1≠0 := by positivity
 67249    field_simp
 67250  
 67251  theorem tower_entropy_density_limit (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p) :
 67252      Tendsto (fun N : ℕ => towerEntropy P N/((N:ℝ)+1)) atTop (𝓝 (Real.binEntropy p)) := by
 67253    simp only [tower_entropy_density P p hp]
 67254    exact tendsto_const_nhds
 67255  
 67256  theorem no_sublinear_area_entropy (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p)
 67257      (area : ℕ → ℝ) (eta : ℝ)
 67258      (harea : Tendsto (fun N : ℕ => area N/((N:ℝ)+1)) atTop (𝓝 0)) :
 67259      ¬ (∀ N, towerEntropy P N=eta*area N) := by
 67260    intro he
 67261    have hz : Tendsto (fun N : ℕ => towerEntropy P N/((N:ℝ)+1)) atTop (𝓝 0) := by
 67262      have hf : (fun N : ℕ => towerEntropy P N/((N:ℝ)+1))=
 67263          (fun N : ℕ => eta*(area N/((N:ℝ)+1))) := by
 67264        funext N
 67265        rw [he N]
 67266        ring
 67267      rw [hf]
 67268      simpa using (tendsto_const_nhds.mul harea : Tendsto
 67269        (fun N : ℕ => eta*(area N/((N:ℝ)+1))) atTop (𝓝 (eta*0)))
 67270    have hzero := tendsto_nhds_unique (tower_entropy_density_limit P p hp) hz
 67271    have hpos : 0<Real.binEntropy p := by
 67272      rw [← hp 0]
 67273      exact Real.binEntropy_pos (P.pos 0) (P.lt_one 0)
 67274    exact (ne_of_gt hpos) hzero
 67275  
 67276  theorem entropy_as_chosen_count_area (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p)
 67277      (areaUnit : ℝ) (ha : areaUnit≠0) (N : ℕ) :
 67278      towerEntropy P N=(Real.binEntropy p/areaUnit)*countArea areaUnit N := by
 67279    rw [tower_entropy_uniform P p hp N]
 67280    unfold countArea
 67281    field_simp
 67282  
 67283  #print axioms tower_entropy_zero
 67284  #print axioms tower_entropy_succ
 67285  #print axioms tower_entropy_sum
 67286  #print axioms tower_entropy_uniform
 67287  #print axioms tower_entropy_positive
 67288  #print axioms tower_entropy_modular_expectation
 67289  #print axioms tower_product_information_zero
 67290  #print axioms entropy_normalized_volume
 67291  #print axioms tower_entropy_density
 67292  #print axioms tower_entropy_density_limit
 67293  #print axioms no_sublinear_area_entropy
 67294  #print axioms entropy_as_chosen_count_area
 67295  end
 67296  end ChatgptAudit
 67297  ''',
 67298      "TGLExt/GeometricAreaHorizon.lean":
 67299  r'''-- ---------------------------------------------------------------------
 67300  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 67301  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67302  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67303  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67304  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67305  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67306  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67307  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67308  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67309  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67310  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67311  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67312  -- ---------------------------------------------------------------------
 67313  import TGLExt.GeometricScreenTransport
 67314  import TGLExt.HorizonEinsteinReconstruction
 67315  
 67316  set_option autoImplicit false
 67317  set_option maxHeartbeats 4000000
 67318  namespace ChatgptAudit
 67319  open Matrix Filter Topology
 67320  open scoped ContDiff
 67321  noncomputable section
 67322  
 67323  def inducedArea (g : TensorField4) (curve : ℝ → Coordinate4) (S : ℝ → ScreenVectors) : ℝ → ℝ :=
 67324    fun t => screenArea (screenGram (g (curve t)) (S t))
 67325  
 67326  structure NullScreenAt (g B : Tensor4) (v : Coordinate4) (S : ScreenVectors) where
 67327    frame : Tensor4
 67328    inverse : Tensor4
 67329    metric : ScreenMatrix
 67330    right_inverse : frame*inverse=1
 67331    gram : frameᵀ*g*frame=nullScreenGram metric
 67332    first_column : ∀ a, frame a 0=v a
 67333    columns : S=screenColumns frame
 67334    first_screen_negative : metric 0 0 < 0
 67335    determinant_positive : 0 < metric.det
 67336    preserves_null_pairing : (frameᵀ*g*B*frame) 0 1=0
 67337  
 67338  structure GeometricScreenAlong (g : TensorField4) (Gamma : ConnectionField4)
 67339      (V : VectorField4) (curve : ℝ → Coordinate4) where
 67340    vectors : ℝ → ScreenVectors
 67341    continuous_zero : ∀ a i, ContinuousAt (fun t => vectors t a i) 0
 67342    curve_tangent : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt curve (V (curve t)) t
 67343    frames : ∀ᶠ t in 𝓝[<] (0:ℝ), Nonempty
 67344      (NullScreenAt (g (curve t)) (covariantVectorGradient Gamma V (curve t))
 67345        (V (curve t)) (vectors t))
 67346    transport : ∀ᶠ t in 𝓝[<] (0:ℝ), HasMatrixDerivAt vectors
 67347      ((covariantVectorGradient Gamma V (curve t)-connectionAlong Gamma (curve t) (V (curve t)))*vectors t) t
 67348  
 67349  structure GeometricHorizonPencil (U : Set Coordinate4) (g : TensorField4)
 67350      (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ) (x v : Coordinate4) where
 67351    neighborhood : Set Coordinate4
 67352    neighborhood_open : IsOpen neighborhood
 67353    neighborhood_subset : neighborhood ⊆ U
 67354    point_mem : x∈neighborhood
 67355    velocity : VectorField4
 67356    velocity_smooth : SmoothVectorOn neighborhood velocity
 67357    velocity_at_point : velocity x=v
 67358    velocity_null : ∀ y∈neighborhood, tensorQuad (g y) (velocity y)=0
 67359    geodesic : Set.EqOn (vectorAcceleration Gamma velocity) (fun _ => 0) neighborhood
 67360    equilibrium_gradient : covariantVectorGradient Gamma velocity x=0
 67361    curve : ℝ → Coordinate4
 67362    curve_zero : curve 0=x
 67363    curve_tangent : HasDerivAt curve v 0
 67364    rate : ℝ
 67365    rate_nonzero : rate≠0
 67366    screen : GeometricScreenAlong g Gamma velocity curve
 67367    area_positive_zero : 0<(screenGram (g x) (screen.vectors 0)).det
 67368    heat : ℝ → ℝ
 67369    heat_continuous : ContinuousAt heat 0
 67370    heat_zero : heat 0=0
 67371    heat_rate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt heat
 67372      (-rate*t*tensorQuad (T (curve t)) (velocity (curve t))*inducedArea g curve screen.vectors t) t
 67373    clausius_to_second_order : Tendsto
 67374      (fun t => horizonBalancePrimitive rate eta (inducedArea g curve screen.vectors) heat t/t^2)
 67375        (𝓝[<] 0) (𝓝 0)
 67376  
 67377  theorem null_screen_geodesic_column (g B : Tensor4) (v : Coordinate4) (S : ScreenVectors)
 67378      (F : NullScreenAt g B v S) (ha : B.mulVec v=0) :
 67379      ∀ a, (B*F.frame) a 0=0 := by
 67380    intro a
 67381    rw [Matrix.mul_apply]
 67382    simp only [F.first_column]
 67383    exact congrArg (fun w : Coordinate4 => w a) ha
 67384  
 67385  theorem induced_area_continuous (g : TensorField4) (curve : ℝ → Coordinate4)
 67386      (S : ℝ → ScreenVectors) (t : ℝ)
 67387      (hg : ∀ a b, ContinuousAt (fun s => g (curve s) a b) t)
 67388      (hS : ∀ a i, ContinuousAt (fun s => S s a i) t) :
 67389      ContinuousAt (inducedArea g curve S) t := by
 67390    have hcol (i : Fin 4) (a : Fin 2) :
 67391        ContinuousAt (fun s => ((S s)ᵀ*g (curve s)) a i) t := by
 67392      simp only [Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four]
 67393      exact ((((hS 0 a).mul (hg 0 i)).add ((hS 1 a).mul (hg 1 i))).add
 67394        ((hS 2 a).mul (hg 2 i))).add ((hS 3 a).mul (hg 3 i))
 67395    have hgram (a b : Fin 2) :
 67396        ContinuousAt (fun s => screenGram (g (curve s)) (S s) a b) t := by
 67397      change ContinuousAt (fun s => ∑ i, ((S s)ᵀ*g (curve s)) a i*S s i b) t
 67398      simp only [Fin.sum_univ_four]
 67399      exact ((((hcol 0 a).mul (hS 0 b)).add ((hcol 1 a).mul (hS 1 b))).add
 67400        ((hcol 2 a).mul (hS 2 b))).add ((hcol 3 a).mul (hS 3 b))
 67401    unfold inducedArea screenArea
 67402    apply Real.continuous_sqrt.continuousAt.comp
 67403    simp only [Matrix.det_fin_two]
 67404    exact ((hgram 0 0).mul (hgram 1 1)).sub ((hgram 0 1).mul (hgram 1 0))
 67405  
 67406  theorem geometric_pencil_area_continuous (U : Set Coordinate4) (hU : IsOpen U)
 67407      (g : TensorField4) (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ)
 67408      (hg : SmoothMatrixOn U g) (x v : Coordinate4)
 67409      (P : GeometricHorizonPencil U g Gamma T eta x v) :
 67410      ContinuousAt (inducedArea g P.curve P.screen.vectors) 0 := by
 67411    apply induced_area_continuous g P.curve P.screen.vectors 0
 67412    · intro a b
 67413      have hd := smooth_matrix_differentiableAt U hU g hg x (P.neighborhood_subset P.point_mem) a b
 67414      have hdc : ContinuousAt (fun y => g y a b) (P.curve 0) := by
 67415        rw [P.curve_zero]
 67416        exact hd.continuousAt
 67417      exact hdc.comp P.curve_tangent.continuousAt
 67418    · exact P.screen.continuous_zero
 67419  
 67420  theorem geometric_pencil_area_rate (U : Set Coordinate4) (hU : IsOpen U)
 67421      (g : TensorField4) (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ)
 67422      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma) (x v : Coordinate4)
 67423      (P : GeometricHorizonPencil U g Gamma T eta x v) :
 67424      ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (inducedArea g P.curve P.screen.vectors)
 67425        (vectorExpansion Gamma P.velocity (P.curve t)*inducedArea g P.curve P.screen.vectors t) t := by
 67426    have hmem : P.neighborhood∈𝓝 (P.curve 0) := by
 67427      rw [P.curve_zero]
 67428      exact P.neighborhood_open.mem_nhds P.point_mem
 67429    have hc := P.curve_tangent.continuousAt.eventually hmem
 67430    have hmn : MetricCompatibleOn P.neighborhood g Gamma :=
 67431      fun y hy => hm y (P.neighborhood_subset hy)
 67432    filter_upwards [hc.filter_mono nhdsWithin_le_nhds,P.screen.curve_tangent,
 67433      P.screen.frames,P.screen.transport] with t ht hct hf hst
 67434    obtain ⟨F⟩ := hf
 67435    have hk := null_screen_geodesic_column _ _ _ _ F (P.geodesic ht)
 67436    exact coordinate_screen_area_derivative P.neighborhood g Gamma P.velocity hmn (P.curve t) ht
 67437      (smooth_matrix_differentiableAt U hU g hg (P.curve t) (P.neighborhood_subset ht))
 67438      P.curve t hct rfl P.screen.vectors F.inverse F.frame F.metric F.right_inverse F.gram
 67439      F.columns F.determinant_positive hk F.preserves_null_pairing hst
 67440  
 67441  def geometricHorizonToLocal (U : Set Coordinate4) (hU : IsOpen U)
 67442      (g : TensorField4) (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ)
 67443      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma) (x v : Coordinate4)
 67444      (P : GeometricHorizonPencil U g Gamma T eta x v) :
 67445      LocalHorizonPencil U g Gamma T eta x v where
 67446    neighborhood := P.neighborhood
 67447    neighborhood_open := P.neighborhood_open
 67448    neighborhood_subset := P.neighborhood_subset
 67449    point_mem := P.point_mem
 67450    velocity := P.velocity
 67451    velocity_smooth := P.velocity_smooth
 67452    velocity_at_point := P.velocity_at_point
 67453    velocity_null := P.velocity_null
 67454    geodesic := P.geodesic
 67455    equilibrium_gradient := P.equilibrium_gradient
 67456    curve := P.curve
 67457    curve_zero := P.curve_zero
 67458    curve_tangent := P.curve_tangent
 67459    rate := P.rate
 67460    rate_nonzero := P.rate_nonzero
 67461    area := inducedArea g P.curve P.screen.vectors
 67462    area_continuous := geometric_pencil_area_continuous U hU g Gamma T eta hg x v P
 67463    area_nonzero := by
 67464      unfold inducedArea
 67465      rw [P.curve_zero]
 67466      exact ne_of_gt (screen_area_positive _ P.area_positive_zero)
 67467    heat := P.heat
 67468    heat_continuous := P.heat_continuous
 67469    heat_zero := P.heat_zero
 67470    area_rate := geometric_pencil_area_rate U hU g Gamma T eta hg hm x v P
 67471    heat_rate := P.heat_rate
 67472    clausius_to_second_order := P.clausius_to_second_order
 67473  
 67474  theorem geometric_area_einstein_reconstruction (U : Set Coordinate4) (hU : IsOpen U)
 67475      (hconn : IsPreconnected U) (E D T : TensorField4) (eta : ℝ) (heta : eta≠0)
 67476      (hED : ∀ x∈U, E x*D x=1) (hDE : ∀ x∈U, D x*E x=1)
 67477      (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
 67478      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 67479      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 67480      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 67481        (frameLeviCivita E D) T x j=0)
 67482      (pencils : ∀ x∈U, ∀ v, v≠0 → tensorQuad (frameMetricField E x) v=0 →
 67483        Nonempty (GeometricHorizonPencil U (frameMetricField E) (frameLeviCivita E D) T eta x v)) :
 67484      ∃ cosmological : ℝ, ∀ x∈U,
 67485        frameEinsteinTensor E D x+cosmological • frameMetricField E x=(2*Real.pi/eta) • T x := by
 67486    let g := frameMetricField E
 67487    let gi := inverseFrameMetricField D
 67488    let Gamma := frameLeviCivita E D
 67489    have hg : SmoothMatrixOn U g := frame_metric_smooth U E hE
 67490    have hgi : SmoothMatrixOn U gi := inverse_frame_metric_smooth U D hD
 67491    have hG : SmoothConnectionOn U Gamma := levi_civita_field_smooth U hU g gi hg hgi
 67492    have hgs : ∀ x∈U, (g x)ᵀ=g x := fun x _ => frame_metric_symmetric E x
 67493    have hm : MetricCompatibleOn U g Gamma := levi_civita_field_metric_compatible U hU g gi hgs
 67494      (fun x hx => inverse_frame_metric_left E D x (hED x hx) (hDE x hx))
 67495      (fun x hx => inverse_frame_metric_right E D x (hED x hx) (hDE x hx))
 67496    have ht := levi_civita_field_torsion_free U hU g gi hgs
 67497    apply geometric_einstein_equation_from_ricci_null_balance U hU hconn E D T (2*Real.pi/eta)
 67498      hED hDE hE hD hT hsT
 67499    · intro x hx v hv
 67500      by_cases hz : v=0
 67501      · subst v
 67502        simp [tensorQuad,Matrix.mulVec,dotProduct]
 67503      · obtain ⟨P⟩ := pencils x hx v hz hv
 67504        have hr := pencil_ricci_balance U hU g Gamma T eta heta hG hT x v (ht x hx)
 67505          (geometricHorizonToLocal U hU g Gamma T eta hg hm x v P)
 67506        rw [tensorQuad_sub_smul,hr]
 67507        ring
 67508    · exact hdT
 67509  
 67510  #print axioms null_screen_geodesic_column
 67511  #print axioms induced_area_continuous
 67512  #print axioms geometric_pencil_area_continuous
 67513  #print axioms geometric_pencil_area_rate
 67514  #print axioms geometricHorizonToLocal
 67515  #print axioms geometric_area_einstein_reconstruction
 67516  end
 67517  end ChatgptAudit
 67518  ''',
 67519      "TGLExt/GeometricScreenControls.lean":
 67520  r'''-- ---------------------------------------------------------------------
 67521  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 67522  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67523  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67524  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67525  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67526  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67527  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67528  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67529  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67530  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67531  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67532  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67533  -- ---------------------------------------------------------------------
 67534  import TGLExt.GeometricAreaHorizon
 67535  import TGLExt.ScreenEntropyObstruction
 67536  import TGLExt.HorizonBalanceControls
 67537  
 67538  set_option autoImplicit false
 67539  set_option maxHeartbeats 4000000
 67540  set_option maxRecDepth 4096
 67541  namespace ChatgptAudit
 67542  open Matrix TGLExt Filter Topology
 67543  open scoped ContDiff
 67544  noncomputable section
 67545  
 67546  def flatNullFrame : Tensor4 := !![1,-1/2,0,0;1,1/2,0,0;0,0,1,0;0,0,0,1]
 67547  def flatNullInverse : Tensor4 := !![1/2,1/2,0,0;-1,1,0,0;0,0,1,0;0,0,0,1]
 67548  def flatScreenVectors : ScreenVectors := screenColumns flatNullFrame
 67549  def stretchedScreen (t : ℝ) : ScreenVectors := (1+t) • flatScreenVectors
 67550  
 67551  theorem flat_null_inverse : flatNullFrame*flatNullInverse=1 := by
 67552    ext i j
 67553    fin_cases i <;> fin_cases j <;>
 67554      norm_num [flatNullFrame,flatNullInverse,Matrix.mul_apply,Fin.sum_univ_four,
 67555        Matrix.cons_val_zero,Matrix.cons_val_one,Matrix.cons_val_two,Matrix.cons_val_three,
 67556        Matrix.vecHead,Matrix.vecTail]
 67557  
 67558  theorem flat_null_gram : flatNullFrameᵀ*eta4*flatNullFrame=nullScreenGram (-1) := by
 67559    ext i j
 67560    fin_cases i <;> fin_cases j <;>
 67561      norm_num [flatNullFrame,eta4,nullScreenGram,Matrix.mul_apply,Matrix.diagonal_apply,Fin.sum_univ_four,
 67562        Matrix.cons_val_zero,Matrix.cons_val_one,Matrix.cons_val_two,Matrix.cons_val_three,
 67563        Matrix.vecHead,Matrix.vecTail]
 67564  
 67565  theorem flat_screen_metric : screenGram eta4 flatScreenVectors= -1 := by
 67566    rw [flatScreenVectors,screen_gram_in_frame,flat_null_gram,null_gram_screen_block]
 67567  
 67568  theorem flat_screen_area : screenArea (screenGram eta4 flatScreenVectors)=1 := by
 67569    rw [flat_screen_metric]
 67570    norm_num [screenArea,Matrix.det_neg]
 67571  
 67572  theorem flat_induced_area (curve : ℝ → Coordinate4) (t : ℝ) :
 67573      inducedArea (fun _ => eta4) curve (fun _ => flatScreenVectors) t=1 :=
 67574    flat_screen_area
 67575  
 67576  def flatScreenWitness : NullScreenAt eta4 0 horizonControlDirection flatScreenVectors where
 67577    frame := flatNullFrame
 67578    inverse := flatNullInverse
 67579    metric := -1
 67580    right_inverse := flat_null_inverse
 67581    gram := flat_null_gram
 67582    first_column := by
 67583      intro a
 67584      fin_cases a <;> rfl
 67585    columns := rfl
 67586    first_screen_negative := by norm_num
 67587    determinant_positive := by norm_num [Matrix.det_neg]
 67588    preserves_null_pairing := by simp
 67589  
 67590  def flatGeometricScreen :
 67591      GeometricScreenAlong (fun _ => eta4) (fun _ _ => 0)
 67592        (fun _ => horizonControlDirection) (fun t => t • horizonControlDirection) where
 67593    vectors := fun _ => flatScreenVectors
 67594    continuous_zero := fun _ _ => continuousAt_const
 67595    curve_tangent := by
 67596      filter_upwards [] with t
 67597      simpa using (hasDerivAt_id t).smul_const horizonControlDirection
 67598    frames := by
 67599      filter_upwards [] with t
 67600      rw [flat_constant_gradient]
 67601      exact ⟨flatScreenWitness⟩
 67602    transport := by
 67603      filter_upwards [] with t
 67604      rw [flat_constant_gradient]
 67605      intro a i
 67606      simpa [connectionAlong] using hasDerivAt_const t (flatScreenVectors a i)
 67607  
 67608  def flatGeometricHorizon (eta : ℝ) :
 67609      GeometricHorizonPencil Set.univ (fun _ => eta4) (fun _ _ => 0) (fun _ => 0)
 67610        eta 0 horizonControlDirection where
 67611    neighborhood := Set.univ
 67612    neighborhood_open := isOpen_univ
 67613    neighborhood_subset := Set.Subset.refl _
 67614    point_mem := Set.mem_univ _
 67615    velocity := fun _ => horizonControlDirection
 67616    velocity_smooth := fun _ => contDiffOn_const
 67617    velocity_at_point := rfl
 67618    velocity_null := by
 67619      intro _ _
 67620      simpa [controlConformalMetric,controlConformalFactor] using curved_control_direction_null
 67621    geodesic := by
 67622      intro y _
 67623      simp [vectorAcceleration,flat_constant_gradient]
 67624    equilibrium_gradient := flat_constant_gradient horizonControlDirection 0
 67625    curve := fun t => t • horizonControlDirection
 67626    curve_zero := zero_smul ℝ horizonControlDirection
 67627    curve_tangent := by
 67628      simpa using (hasDerivAt_id (0:ℝ)).smul_const horizonControlDirection
 67629    rate := 1
 67630    rate_nonzero := one_ne_zero
 67631    screen := flatGeometricScreen
 67632    area_positive_zero := by
 67633      change 0<(screenGram eta4 flatScreenVectors).det
 67634      rw [flat_screen_metric]
 67635      norm_num [Matrix.det_neg]
 67636    heat := fun _ => 0
 67637    heat_continuous := continuousAt_const
 67638    heat_zero := rfl
 67639    heat_rate := by
 67640      filter_upwards [] with t
 67641      simp only [tensorQuad,Matrix.zero_mulVec,dotProduct_zero,mul_zero,zero_mul]
 67642      exact hasDerivAt_const t (0:ℝ)
 67643    clausius_to_second_order := by
 67644      have ha : inducedArea (fun _ => eta4) (fun t => t • horizonControlDirection)
 67645          flatGeometricScreen.vectors=(fun _ => 1) := by
 67646        funext t
 67647        exact flat_induced_area _ t
 67648      rw [ha]
 67649      simp only [horizonBalancePrimitive,sub_self,mul_zero,zero_div]
 67650      exact tendsto_const_nhds
 67651  
 67652  theorem flat_geometric_nonzero_inhabitant (eta : ℝ) :
 67653      horizonControlDirection≠0 ∧
 67654      Nonempty (GeometricHorizonPencil Set.univ (fun _ => eta4) (fun _ _ => 0)
 67655        (fun _ => 0) eta 0 horizonControlDirection) := by
 67656    exact ⟨(flat_nonzero_pencil_exists eta).1,⟨flatGeometricHorizon eta⟩⟩
 67657  
 67658  theorem screen_area_signature_flip (h : ScreenMatrix) : screenArea (-h)=screenArea h := by
 67659    simp [screenArea,Matrix.det_neg]
 67660  
 67661  theorem screen_gram_rescale (g : Tensor4) (S : ScreenVectors) (r : ℝ) :
 67662      screenGram g (r • S)=r^2 • screenGram g S := by
 67663    unfold screenGram
 67664    rw [Matrix.transpose_smul,Matrix.smul_mul,Matrix.smul_mul,Matrix.mul_smul,smul_smul]
 67665    congr 1
 67666    ring
 67667  
 67668  theorem stretched_screen_area (t : ℝ) :
 67669      screenArea (screenGram eta4 (stretchedScreen t))=(1+t)^2 := by
 67670    rw [stretchedScreen,screen_gram_rescale,flat_screen_metric]
 67671    have hd : (((1+t)^2) • (-1:ScreenMatrix)).det=(((1+t)^2)^2) := by
 67672      simp [Matrix.det_neg]
 67673    rw [screenArea,hd,Real.sqrt_sq_eq_abs,abs_of_nonneg (sq_nonneg (1+t))]
 67674  
 67675  theorem stretched_screen_area_rate :
 67676      HasDerivAt (fun t => screenArea (screenGram eta4 (stretchedScreen t))) 2 0 := by
 67677    have he : (fun t => screenArea (screenGram eta4 (stretchedScreen t)))=
 67678        (fun t : ℝ => (1+t)^2) := funext stretched_screen_area
 67679    rw [he]
 67680    have hp : (fun t : ℝ => (1+t)^2)=(fun t : ℝ => 1+t)^2 := rfl
 67681    rw [hp]
 67682    have hd := ((hasDerivAt_id (0:ℝ)).const_add 1).pow 2
 67683    norm_num only [id_eq,pow_one,add_zero,mul_one] at hd
 67684    exact hd
 67685  
 67686  theorem stretched_cut_refuses_fixed_entropy (P : SiteProfile) (N : ℕ)
 67687      (eta : ℝ) (heta : eta≠0) :
 67688      ¬ (reducedDiagonalEntropy (towerCutDensity P N)=eta ∧
 67689        ∀ᶠ t in 𝓝[<] (0:ℝ), reducedDiagonalEntropy (towerCutDensity P N)=
 67690          eta*screenArea (screenGram eta4 (stretchedScreen t))) := by
 67691    rintro ⟨h0,he⟩
 67692    have hz := constant_entropy_forces_zero_area_rate
 67693      (reducedDiagonalEntropy (towerCutDensity P N)) eta
 67694      (fun t => screenArea (screenGram eta4 (stretchedScreen t))) 0 2 heta
 67695      stretched_screen_area_rate (by simpa [stretched_screen_area] using h0) he
 67696    norm_num at hz
 67697  
 67698  #print axioms flat_null_inverse
 67699  #print axioms flat_null_gram
 67700  #print axioms flat_screen_metric
 67701  #print axioms flat_screen_area
 67702  #print axioms flat_induced_area
 67703  #print axioms flatScreenWitness
 67704  #print axioms flatGeometricScreen
 67705  #print axioms flatGeometricHorizon
 67706  #print axioms flat_geometric_nonzero_inhabitant
 67707  #print axioms screen_area_signature_flip
 67708  #print axioms screen_gram_rescale
 67709  #print axioms stretched_screen_area
 67710  #print axioms stretched_screen_area_rate
 67711  #print axioms stretched_cut_refuses_fixed_entropy
 67712  end
 67713  end ChatgptAudit
 67714  ''',
 67715      "TGLExt/GeometricScreenTransport.lean":
 67716  r'''-- ---------------------------------------------------------------------
 67717  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 67718  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67719  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67720  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67721  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67722  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67723  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67724  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67725  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67726  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67727  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67728  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67729  -- ---------------------------------------------------------------------
 67730  import TGLExt.NullScreenAlgebra
 67731  
 67732  set_option autoImplicit false
 67733  set_option maxHeartbeats 3600000
 67734  namespace ChatgptAudit
 67735  open Matrix Filter Topology
 67736  noncomputable section
 67737  
 67738  def connectionAlong (Gamma : ConnectionField4) (x v : Coordinate4) : Tensor4 :=
 67739    ∑ i, v i • Gamma x i
 67740  
 67741  theorem connection_metric_sum (Gamma : ConnectionField4) (x v : Coordinate4) (g : Tensor4) :
 67742      (∑ i, v i • ((Gamma x i)ᵀ*g+g*Gamma x i))=
 67743        (connectionAlong Gamma x v)ᵀ*g+g*connectionAlong Gamma x v := by
 67744    have ht : (∑ i, v i • Gamma x i)ᵀ=∑ i, v i • (Gamma x i)ᵀ := by
 67745      ext a b
 67746      simp only [Matrix.transpose_apply,Matrix.sum_apply,Matrix.smul_apply,smul_eq_mul]
 67747    simp [connectionAlong,ht,Finset.sum_add_distrib,Matrix.sum_mul,Matrix.mul_sum]
 67748  
 67749  theorem metric_along_curve_derivative (U : Set Coordinate4) (g : TensorField4)
 67750      (Gamma : ConnectionField4) (hm : MetricCompatibleOn U g Gamma)
 67751      (x v : Coordinate4) (hx : x∈U)
 67752      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 67753      (curve : ℝ → Coordinate4) (t : ℝ) (hc : HasDerivAt curve v t) (hec : curve t=x) :
 67754      HasMatrixDerivAt (fun s => g (curve s))
 67755        ((connectionAlong Gamma x v)ᵀ*g x+g x*connectionAlong Gamma x v) t := by
 67756    intro a b
 67757    have hga : DifferentiableAt ℝ (fun y => g y a b) (curve t) := by
 67758      rw [hec]
 67759      exact hg a b
 67760    have hd := hga.hasFDerivAt.comp_hasDerivAt t hc
 67761    have he : fderiv ℝ (fun y => g y a b) (curve t) v=
 67762        ((connectionAlong Gamma x v)ᵀ*g x+g x*connectionAlong Gamma x v) a b := by
 67763      rw [hec,← scalarAlong_eq_fderiv (fun _ => v) (fun y => g y a b) x]
 67764      have hm' : (∑ i, v i • tensorFieldJet g x i)=
 67765          (connectionAlong Gamma x v)ᵀ*g x+g x*connectionAlong Gamma x v := by
 67766        simp only [metric_compatibility_formula U g Gamma hm x hx]
 67767        exact connection_metric_sum Gamma x v (g x)
 67768      simpa only [scalarAlong,tensorFieldJet,Matrix.sum_apply,Matrix.smul_apply,smul_eq_mul] using
 67769        congrArg (fun A : Tensor4 => A a b) hm'
 67770    rw [he] at hd
 67771    exact hd
 67772  
 67773  theorem lie_screen_gram_derivative (g : ℝ → Tensor4) (S : ℝ → ScreenVectors)
 67774      (L B : Tensor4) (t : ℝ)
 67775      (hg : HasMatrixDerivAt g (Lᵀ*g t+g t*L) t)
 67776      (hS : HasMatrixDerivAt S ((B-L)*S t) t) :
 67777      HasMatrixDerivAt (fun s => screenGram (g s) (S s))
 67778        ((S t)ᵀ*(Bᵀ*g t+g t*B)*S t) t := by
 67779    have hd := screen_gram_derivative g S _ _ t hg hS
 67780    have he :
 67781        (((B-L)*S t)ᵀ*g t+(S t)ᵀ*(Lᵀ*g t+g t*L))*S t+
 67782          ((S t)ᵀ*g t)*((B-L)*S t)=
 67783        (S t)ᵀ*(Bᵀ*g t+g t*B)*S t := by
 67784      simp only [Matrix.transpose_mul,Matrix.transpose_sub,Matrix.sub_mul,Matrix.mul_sub,
 67785        Matrix.add_mul,Matrix.mul_add,Matrix.mul_assoc]
 67786      abel
 67787    rw [he] at hd
 67788    exact hd
 67789  
 67790  theorem geometric_screen_area_derivative (g : ℝ → Tensor4) (S : ℝ → ScreenVectors)
 67791      (D B F L : Tensor4) (h : ScreenMatrix) (t : ℝ)
 67792      (hFD : F*D=1) (hgram : Fᵀ*g t*F=nullScreenGram h)
 67793      (hcols : S t=screenColumns F) (hp : 0<h.det)
 67794      (hk : ∀ a, (B*F) a 0=0) (hn : (Fᵀ*g t*B*F) 0 1=0)
 67795      (hg : HasMatrixDerivAt g (Lᵀ*g t+g t*L) t)
 67796      (hS : HasMatrixDerivAt S ((B-L)*S t) t) :
 67797      HasDerivAt (fun s => screenArea (screenGram (g s) (S s)))
 67798        (Matrix.trace B*screenArea (screenGram (g t) (S t))) t := by
 67799    have hvalue : screenGram (g t) (S t)=h := by
 67800      rw [hcols,screen_gram_in_frame,hgram,null_gram_screen_block]
 67801    have hd := lie_screen_gram_derivative g S L B t hg hS
 67802    rw [hcols,screen_metric_variation (g t) D B F h hFD hgram] at hd
 67803    have hh : HasMatrixDerivAt (fun s => screenGram (g s) (S s))
 67804        ((screenBlock (inNullFrame D B F))ᵀ*screenGram (g t) (S t)+
 67805          screenGram (g t) (S t)*screenBlock (inNullFrame D B F)) t := by
 67806      rw [hvalue]
 67807      exact hd
 67808    have ha := screen_area_derivative (fun s => screenGram (g s) (S s))
 67809      (screenBlock (inNullFrame D B F)) t (by rw [hvalue]; exact hp) hh
 67810    rw [← ambient_expansion_is_screen_trace (g t) D B F h hFD hgram hk hn] at ha
 67811    exact ha
 67812  
 67813  theorem coordinate_screen_area_derivative (U : Set Coordinate4) (g : TensorField4)
 67814      (Gamma : ConnectionField4) (V : VectorField4)
 67815      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U)
 67816      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 67817      (curve : ℝ → Coordinate4) (t : ℝ) (hc : HasDerivAt curve (V x) t) (hec : curve t=x)
 67818      (S : ℝ → ScreenVectors) (D F : Tensor4) (h : ScreenMatrix)
 67819      (hFD : F*D=1) (hgram : Fᵀ*g x*F=nullScreenGram h)
 67820      (hcols : S t=screenColumns F) (hp : 0<h.det)
 67821      (hk : ∀ a, (covariantVectorGradient Gamma V x*F) a 0=0)
 67822      (hn : (Fᵀ*g x*covariantVectorGradient Gamma V x*F) 0 1=0)
 67823      (hS : HasMatrixDerivAt S
 67824        ((covariantVectorGradient Gamma V x-connectionAlong Gamma x (V x))*S t) t) :
 67825      HasDerivAt (fun s => screenArea (screenGram (g (curve s)) (S s)))
 67826        (vectorExpansion Gamma V x*screenArea (screenGram (g x) (S t))) t := by
 67827    have hd := geometric_screen_area_derivative (fun s => g (curve s)) S D
 67828      (covariantVectorGradient Gamma V x) F (connectionAlong Gamma x (V x)) h t
 67829      hFD (by rw [hec]; exact hgram) hcols hp hk (by rw [hec]; exact hn)
 67830      (by simpa only [hec] using metric_along_curve_derivative U g Gamma hm x (V x) hx hg curve t hc hec) hS
 67831    simpa only [hec,vectorExpansion] using hd
 67832  
 67833  #print axioms connection_metric_sum
 67834  #print axioms metric_along_curve_derivative
 67835  #print axioms lie_screen_gram_derivative
 67836  #print axioms geometric_screen_area_derivative
 67837  #print axioms coordinate_screen_area_derivative
 67838  end
 67839  end ChatgptAudit
 67840  ''',
 67841      "TGLExt/NullScreenAlgebra.lean":
 67842  r'''-- ---------------------------------------------------------------------
 67843  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 67844  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67845  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67846  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67847  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67848  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67849  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67850  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67851  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67852  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67853  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67854  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67855  -- ---------------------------------------------------------------------
 67856  import TGLExt.ScreenAreaCalculus
 67857  
 67858  set_option autoImplicit false
 67859  set_option maxHeartbeats 3600000
 67860  namespace ChatgptAudit
 67861  open Matrix
 67862  noncomputable section
 67863  
 67864  def screenIndex (i : Fin 2) : Fin 4 := if i=0 then 2 else 3
 67865  def screenBlock (A : Tensor4) : ScreenMatrix := A.submatrix screenIndex screenIndex
 67866  def screenColumns (F : Tensor4) : ScreenVectors := F.submatrix id screenIndex
 67867  def nullScreenGram (h : ScreenMatrix) : Tensor4 :=
 67868    !![0,-1,0,0; -1,0,0,0; 0,0,h 0 0,h 0 1; 0,0,h 1 0,h 1 1]
 67869  def inNullFrame (D B F : Tensor4) : Tensor4 := D*B*F
 67870  
 67871  theorem null_gram_screen_block (h : ScreenMatrix) :
 67872      screenBlock (nullScreenGram h)=h := by
 67873    ext i j
 67874    fin_cases i <;> fin_cases j <;> rfl
 67875  
 67876  theorem screen_gram_in_frame (g F : Tensor4) :
 67877      screenGram g (screenColumns F)=screenBlock (Fᵀ*g*F) := by
 67878    rfl
 67879  
 67880  theorem null_screen_variation_block (h : ScreenMatrix) (b : Tensor4) :
 67881      screenBlock (bᵀ*nullScreenGram h+nullScreenGram h*b)=
 67882        (screenBlock b)ᵀ*h+h*screenBlock b := by
 67883    ext i j
 67884    fin_cases i <;> fin_cases j <;>
 67885      simp [screenBlock,screenIndex,nullScreenGram,Matrix.mul_apply,Fin.sum_univ_succ] <;>
 67886      simp [Matrix.vecMul,dotProduct,Fin.sum_univ_succ]
 67887  
 67888  theorem null_frame_trace (D B F : Tensor4) (hFD : F*D=1) :
 67889      Matrix.trace (inNullFrame D B F)=Matrix.trace B := by
 67890    unfold inNullFrame
 67891    rw [Matrix.trace_mul_comm,← Matrix.mul_assoc,hFD,one_mul]
 67892  
 67893  theorem null_frame_first_diagonal (D B F : Tensor4)
 67894      (hk : ∀ a, (B*F) a 0=0) : inNullFrame D B F 0 0=0 := by
 67895    unfold inNullFrame
 67896    rw [Matrix.mul_assoc,Matrix.mul_apply]
 67897    simp only [hk,mul_zero,Finset.sum_const_zero]
 67898  
 67899  theorem null_frame_metric_product (g D B F : Tensor4) (hFD : F*D=1) :
 67900      (Fᵀ*g*F)*inNullFrame D B F=Fᵀ*g*B*F := by
 67901    unfold inNullFrame
 67902    calc
 67903      _=(Fᵀ*g)*(F*D)*(B*F) := by noncomm_ring
 67904      _=_ := by rw [hFD,mul_one]; simp only [Matrix.mul_assoc]
 67905  
 67906  theorem null_frame_second_diagonal (g D B F : Tensor4) (h : ScreenMatrix)
 67907      (hFD : F*D=1) (hgram : Fᵀ*g*F=nullScreenGram h)
 67908      (hn : (Fᵀ*g*B*F) 0 1=0) : inNullFrame D B F 1 1=0 := by
 67909    have he : (nullScreenGram h*inNullFrame D B F) 0 1=0 := by
 67910      rw [← hgram,null_frame_metric_product g D B F hFD]
 67911      exact hn
 67912    simpa [nullScreenGram,Matrix.mul_apply,Fin.sum_univ_succ] using he
 67913  
 67914  theorem ambient_expansion_is_screen_trace (g D B F : Tensor4) (h : ScreenMatrix)
 67915      (hFD : F*D=1) (hgram : Fᵀ*g*F=nullScreenGram h)
 67916      (hk : ∀ a, (B*F) a 0=0) (hn : (Fᵀ*g*B*F) 0 1=0) :
 67917      Matrix.trace B=Matrix.trace (screenBlock (inNullFrame D B F)) := by
 67918    have hz0 := null_frame_first_diagonal D B F hk
 67919    have hz1 := null_frame_second_diagonal g D B F h hFD hgram hn
 67920    have ht : Matrix.trace (inNullFrame D B F)=Matrix.trace (screenBlock (inNullFrame D B F)) := by
 67921      simp [Matrix.trace,Matrix.diag,screenBlock,screenIndex,Fin.sum_univ_succ,hz0,hz1]
 67922    exact (null_frame_trace D B F hFD).symm.trans ht
 67923  
 67924  theorem frame_metric_variation (g D B F : Tensor4) (hFD : F*D=1) :
 67925      Fᵀ*(Bᵀ*g+g*B)*F=
 67926        (inNullFrame D B F)ᵀ*(Fᵀ*g*F)+(Fᵀ*g*F)*inNullFrame D B F := by
 67927    have hTF : Dᵀ*Fᵀ=1 := by rw [← Matrix.transpose_mul,hFD,Matrix.transpose_one]
 67928    symm
 67929    unfold inNullFrame
 67930    calc
 67931      _=(Fᵀ*Bᵀ)*(Dᵀ*Fᵀ)*g*F+(Fᵀ*g)*(F*D)*(B*F) := by
 67932        simp only [Matrix.transpose_mul]
 67933        noncomm_ring
 67934      _=_ := by rw [hTF,hFD]; noncomm_ring
 67935  
 67936  theorem screen_metric_variation (g D B F : Tensor4) (h : ScreenMatrix)
 67937      (hFD : F*D=1) (hgram : Fᵀ*g*F=nullScreenGram h) :
 67938      (screenColumns F)ᵀ*(Bᵀ*g+g*B)*screenColumns F=
 67939        (screenBlock (inNullFrame D B F))ᵀ*h+h*screenBlock (inNullFrame D B F) := by
 67940    change screenGram (Bᵀ*g+g*B) (screenColumns F)=_
 67941    rw [screen_gram_in_frame,frame_metric_variation g D B F hFD,hgram]
 67942    exact null_screen_variation_block h (inNullFrame D B F)
 67943  
 67944  #print axioms null_gram_screen_block
 67945  #print axioms screen_gram_in_frame
 67946  #print axioms null_screen_variation_block
 67947  #print axioms null_frame_trace
 67948  #print axioms null_frame_first_diagonal
 67949  #print axioms null_frame_metric_product
 67950  #print axioms null_frame_second_diagonal
 67951  #print axioms ambient_expansion_is_screen_trace
 67952  #print axioms frame_metric_variation
 67953  #print axioms screen_metric_variation
 67954  end
 67955  end ChatgptAudit
 67956  ''',
 67957      "TGLExt/ScreenAreaCalculus.lean":
 67958  r'''-- ---------------------------------------------------------------------
 67959  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 67960  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 67961  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 67962  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 67963  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 67964  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 67965  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 67966  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 67967  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 67968  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 67969  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 67970  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 67971  -- ---------------------------------------------------------------------
 67972  import TGLExt.CovariantVectorCalculus
 67973  import Mathlib.Analysis.SpecialFunctions.Sqrt
 67974  
 67975  set_option autoImplicit false
 67976  set_option maxHeartbeats 2400000
 67977  namespace ChatgptAudit
 67978  open Matrix
 67979  noncomputable section
 67980  
 67981  abbrev ScreenMatrix := Matrix (Fin 2) (Fin 2) ℝ
````
