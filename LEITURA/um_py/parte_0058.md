<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 58 de 484 · reading edition, part 58 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 73.182 a 74.518 do um.py; bytes [4121678, 4192290) da fonte (o original exato desta faixa: `curl -L -r 4121678-4192289 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0057.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0059.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0058.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 73182  theorem gradient_action_derivative (Gamma : ConnectionField4) (V : VectorField4)
 73183      (p : Coordinate4) (hV : DifferentiableAt ℝ V p) (w : Coordinate4) :
 73184      (covariantVectorGradient Gamma V p).mulVec w=
 73185        fderiv ℝ V p w+(connectionAlong Gamma p w).mulVec (V p) := by
 73186    have hw : w=∑ i : Fin 4, w i • Pi.single i (1:ℝ) := by
 73187      ext j
 73188      simp [Pi.single_apply]
 73189    have hf : fderiv ℝ V p w=∑ i : Fin 4, w i • vectorPartial V p i := by
 73190      conv_lhs => rw [hw,map_sum]
 73191      simp only [map_smul,vector_partial_of_derivative V p _ hV.hasFDerivAt]
 73192    rw [hf]
 73193    ext a
 73194    simp only [covariantVectorGradient,covariantVectorDerivative,connectionAlong,Matrix.mulVec,
 73195      dotProduct,Pi.add_apply,Matrix.add_apply,Matrix.smul_apply,Pi.smul_apply,smul_eq_mul,Fin.sum_univ_four]
 73196    ring
 73197  
 73198  theorem derivative_of_zero_covariant_gradient (Gamma : ConnectionField4) (V : VectorField4)
 73199      (p : Coordinate4) (hV : DifferentiableAt ℝ V p)
 73200      (hz : covariantVectorGradient Gamma V p=0) :
 73201      HasFDerivAt V (connectionInitialJet Gamma p (V p)) p := by
 73202    have he : fderiv ℝ V p=connectionInitialJet Gamma p (V p) := by
 73203      apply ContinuousLinearMap.ext
 73204      intro w
 73205      have h := gradient_action_derivative Gamma V p hV w
 73206      rw [hz,Matrix.zero_mulVec] at h
 73207      rw [connection_initial_jet_apply]
 73208      exact (eq_neg_iff_add_eq_zero).2 h.symm
 73209    simpa only [he] using hV.hasFDerivAt
 73210  
 73211  theorem affine_seed_initial (Gamma : ConnectionField4) (p v : Coordinate4) :
 73212      affineInitialSeed Gamma p v p=v := by
 73213    simp [affineInitialSeed]
 73214  
 73215  theorem affine_seed_smooth (Gamma : ConnectionField4) (p v : Coordinate4) :
 73216      ContDiff ℝ ∞ (affineInitialSeed Gamma p v) :=
 73217    contDiff_const.add ((connectionInitialJet Gamma p v).contDiff.comp (contDiff_id.sub contDiff_const))
 73218  
 73219  theorem affine_seed_derivative (Gamma : ConnectionField4) (p v x : Coordinate4) :
 73220      HasFDerivAt (affineInitialSeed Gamma p v) (connectionInitialJet Gamma p v) x := by
 73221    convert ((connectionInitialJet Gamma p v).hasFDerivAt.comp x
 73222      ((hasFDerivAt_id x).sub_const p)).const_add v using 1 <;> rfl
 73223  
 73224  theorem affine_seed_covariant_derivative_zero (Gamma : ConnectionField4) (p v : Coordinate4)
 73225      (i : Fin 4) : covariantVectorDerivative Gamma (affineInitialSeed Gamma p v) p i=0 := by
 73226    unfold covariantVectorDerivative
 73227    rw [vector_partial_of_derivative _ _ _ (affine_seed_derivative Gamma p v p) i,
 73228      affine_seed_initial,connection_initial_jet_apply]
 73229    have he : connectionAlong Gamma p (Pi.single i 1)=Gamma p i := by
 73230      fin_cases i <;> simp [connectionAlong,Pi.single_apply]
 73231    rw [he]
 73232    exact neg_add_cancel _
 73233  
 73234  theorem affine_seed_gradient_zero (Gamma : ConnectionField4) (p v : Coordinate4) :
 73235      covariantVectorGradient Gamma (affineInitialSeed Gamma p v) p=0 := by
 73236    ext a i
 73237    change covariantVectorDerivative Gamma (affineInitialSeed Gamma p v) p i a=0
 73238    rw [affine_seed_covariant_derivative_zero]
 73239    rfl
 73240  
 73241  theorem affine_seed_energy_derivative_zero (U : Set Coordinate4) (hU : IsOpen U)
 73242      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 73243      (hm : MetricCompatibleOn U g Gamma) (p v : Coordinate4) (hp : p∈U)
 73244      (hgs : (g p)ᵀ=g p) :
 73245      HasFDerivAt (fun x => tensorQuad (g x) (affineInitialSeed Gamma p v x)) (0 : Coordinate4 →L[ℝ] ℝ) p := by
 73246    let R := affineInitialSeed Gamma p v
 73247    have hR : SmoothVectorOn U R := contDiffOn_pi.1 (affine_seed_smooth Gamma p v).contDiffOn
 73248    have hq := tensor_pair_smooth U g R R hg hR hR
 73249    apply scalar_derivative_zero_from_partials _ p
 73250      (((hq p hp).contDiffAt (hU.mem_nhds hp)).differentiableAt (by simp))
 73251    intro i
 73252    change coordinatePartial (fun x => tensorQuad (g x) (R x)) p i=0
 73253    rw [metric_compatible_quad_derivative U g Gamma R hm p hp hgs
 73254      (smooth_matrix_differentiableAt U hU g hg p hp)
 73255      (smooth_vector_differentiableAt U hU R hR p hp) i]
 73256    rw [affine_seed_covariant_derivative_zero]
 73257    simp [tensorPair]
 73258  
 73259  #print axioms connection_initial_jet_apply
 73260  #print axioms vector_partial_of_derivative
 73261  #print axioms gradient_action_derivative
 73262  #print axioms derivative_of_zero_covariant_gradient
 73263  #print axioms affine_seed_initial
 73264  #print axioms affine_seed_smooth
 73265  #print axioms affine_seed_derivative
 73266  #print axioms affine_seed_covariant_derivative_zero
 73267  #print axioms affine_seed_gradient_zero
 73268  #print axioms affine_seed_energy_derivative_zero
 73269  end
 73270  end ChatgptAudit.Flow019
 73271  ''',
 73272      "TGLExt/ShootingJetTransfer.lean":
 73273  r'''-- ---------------------------------------------------------------------
 73274  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 73275  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73276  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73277  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73278  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73279  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73280  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73281  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73282  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73283  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73284  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73285  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73286  -- ---------------------------------------------------------------------
 73287  import TGLExt.NullSeedWithJet
 73288  
 73289  set_option autoImplicit false
 73290  set_option maxHeartbeats 8000000
 73291  namespace ChatgptAudit.Flow019
 73292  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017
 73293    ChatgptAudit.Flow018 ChatgptAudit.Screen014 ChatgptAudit.Screen015
 73294  open scoped ContDiff Matrix.Norms.Elementwise
 73295  noncomputable section
 73296  
 73297  variable {U : Set Coordinate4} {Gamma : ConnectionField4} {p v : Coordinate4}
 73298    (F : LipschitzLocalFlow (variationalField (geodesicSpray Gamma))
 73299      (variationalDomain (regularPhaseDomain U)) ((p,v),ContinuousLinearMap.id ℝ Phase4))
 73300    (ell : Coordinate4 →L[ℝ] ℝ) (W : VectorField4)
 73301  
 73302  theorem shooting_velocity_derivative_zero (hU : IsOpen U) (hG : SmoothConnectionOn U Gamma)
 73303      (hWp : W p=v) (J : Coordinate4 →L[ℝ] Coordinate4) (hJ : HasFDerivAt W J p)
 73304      (hJv : J v=sprayAcceleration Gamma p v) :
 73305      HasFDerivAt (shootingVelocity F ell W) J 0 := by
 73306    let P := transverseProjection v ell
 73307    let L := (P.prod (J.comp P)).prod ell
 73308    have hP : HasFDerivAt (initialPosition p v ell) P 0 := P.hasFDerivAt.const_add p
 73309    have hWd : HasFDerivAt W J (initialPosition p v ell 0) := by
 73310      simpa only [initialPosition,map_zero,add_zero] using hJ
 73311    have hI : HasFDerivAt (shootingInput p v ell W) L 0 :=
 73312      (hP.prodMk (hWd.comp 0 hP)).prodMk ell.hasFDerivAt
 73313    have hbase : (p,v)∈Metric.ball (p,v) F.radius := Metric.mem_ball_self F.radius_positive
 73314    have hzero : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 73315      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 73316    have hFlow : HasFDerivAt (fun z : Phase4 × ℝ => flowSolution F z.1 z.2)
 73317        (flowJointDerivative F (p,v) 0) (shootingInput p v ell W 0) := by
 73318      rw [shooting_input_zero p v ell W hWp]
 73319      exact (flow_joint_hasStrictFDerivAt F (regular_phase_domain_open U hU)
 73320        ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1)) (p,v) hbase 0 hzero).hasFDerivAt
 73321    have hd : HasFDerivAt (shootingVelocity F ell W)
 73322        ((ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4).comp
 73323          ((flowJointDerivative F (p,v) 0).comp L)) 0 :=
 73324      (ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4).hasFDerivAt.comp 0 (hFlow.comp 0 hI)
 73325    have he : (ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4).comp
 73326        ((flowJointDerivative F (p,v) 0).comp L)=J := by
 73327      apply ContinuousLinearMap.ext
 73328      intro h
 73329      change ((flowJointDerivative F (p,v) 0) (L h)).2=J h
 73330      simp only [flowJointDerivative,ContinuousLinearMap.coprod_apply,
 73331        flow_variation_initial F (p,v) hbase,flow_solution_initial F (p,v) hbase]
 73332      change J (P h)+ell h • sprayAcceleration Gamma p v=J h
 73333      rw [←hJv,←map_smul,←map_add,transverse_projection_decomposition]
 73334    rwa [he] at hd
 73335  
 73336  variable (C : SmoothLocalChart (shootingPosition F ell W) (shootingDomain F ell W) 0)
 73337  
 73338  theorem shooting_inverse_base_zero (hWp : W p=v) : C.chart.symm p=0 := by
 73339    have hxp : shootingPosition F ell W 0=p :=
 73340      congrArg Prod.fst (shooting_phase_zero F ell W hWp)
 73341    have hpC : C.chart (0:Coordinate4)=p := by rw [C.map_eq]; exact hxp
 73342    simpa only [hpC] using C.chart.left_inv C.base_mem
 73343  
 73344  theorem shooting_inverse_derivative_base (hWp : W p=v)
 73345      (hX : HasFDerivAt (shootingPosition F ell W) (ContinuousLinearMap.id ℝ Coordinate4) 0) :
 73346      HasFDerivAt C.chart.symm (ContinuousLinearMap.id ℝ Coordinate4) p := by
 73347    have hd : HasFDerivAt (C.chart : Coordinate4 → Coordinate4)
 73348        (ContinuousLinearMap.id ℝ Coordinate4) (C.chart.symm p) := by
 73349      rw [shooting_inverse_base_zero F ell W C hWp]
 73350      simpa only [C.map_eq] using hX
 73351    exact C.chart.hasFDerivAt_symm (f' := ContinuousLinearEquiv.refl ℝ Coordinate4)
 73352      (congruence_base_mem F ell W C hWp) hd
 73353  
 73354  theorem congruence_derivative_base (hWp : W p=v)
 73355      (hX : HasFDerivAt (shootingPosition F ell W) (ContinuousLinearMap.id ℝ Coordinate4) 0)
 73356      (J : Coordinate4 →L[ℝ] Coordinate4) (hY : HasFDerivAt (shootingVelocity F ell W) J 0) :
 73357      HasFDerivAt (shootingCongruence F ell W C) J p := by
 73358    have hYi : HasFDerivAt (shootingVelocity F ell W) J (C.chart.symm p) := by
 73359      simpa only [shooting_inverse_base_zero F ell W C hWp] using hY
 73360    have hh := hYi.comp p (shooting_inverse_derivative_base F ell W C hWp hX)
 73361    convert hh using 1 <;> rfl
 73362  
 73363  theorem congruence_prescribed_gradient_zero (hU : IsOpen U)
 73364      (hG : SmoothConnectionOn U Gamma) (hW : ContDiffOn ℝ ∞ W U) (hp : p∈U)
 73365      (hWp : W p=v) (hJ : HasFDerivAt W (connectionInitialJet Gamma p v) p) :
 73366      covariantVectorGradient Gamma (shootingCongruence F ell W C) p=0 := by
 73367    have hJv : connectionInitialJet Gamma p v v=sprayAcceleration Gamma p v :=
 73368      connection_initial_jet_apply Gamma p v v
 73369    have hY := shooting_velocity_derivative_zero F ell W hU hG hWp _ hJ hJv
 73370    have hX := shooting_position_derivative_zero F ell W hU hG hW hp hWp
 73371    have hd := congruence_derivative_base F ell W C hWp hX _ hY
 73372    have he : covariantVectorGradient Gamma (shootingCongruence F ell W C) p=
 73373        covariantVectorGradient Gamma (affineInitialSeed Gamma p v) p := by
 73374      ext a i
 73375      simp only [covariantVectorGradient,covariantVectorDerivative,
 73376        vector_partial_of_derivative _ p _ hd,
 73377        vector_partial_of_derivative _ p _ (affine_seed_derivative Gamma p v p),
 73378        congruence_base_value F ell W C hWp,affine_seed_initial]
 73379    rw [he,affine_seed_gradient_zero]
 73380  
 73381  #print axioms shooting_velocity_derivative_zero
 73382  #print axioms shooting_inverse_base_zero
 73383  #print axioms shooting_inverse_derivative_base
 73384  #print axioms congruence_derivative_base
 73385  #print axioms congruence_prescribed_gradient_zero
 73386  end
 73387  end ChatgptAudit.Flow019
 73388  ''',
 73389      "TGLExt/ConstructedClausiusControls.lean":
 73390  r'''-- ---------------------------------------------------------------------
 73391  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73392  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73393  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73394  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73395  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73396  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73397  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73398  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73399  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73400  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73401  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73402  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73403  -- ---------------------------------------------------------------------
 73404  import TGLExt.ConstructedEinsteinReconstruction
 73405  
 73406  set_option autoImplicit false
 73407  set_option maxHeartbeats 8000000
 73408  namespace ChatgptAudit.Flow020
 73409  open Matrix Filter Topology Set ChatgptAudit.Flow019 ChatgptAudit.Flow018 ChatgptAudit.Screen014 TGLExt
 73410  open scoped ContDiff Matrix.Norms.Elementwise
 73411  noncomputable section
 73412  
 73413  def flatSolder (_x : Coordinate4) : Tensor4 := 1
 73414  
 73415  theorem flat_solder_inverse : ∀ x∈(univ : Set Coordinate4), flatSolder x*flatSolder x=1 := by
 73416    intro x _
 73417    simp [flatSolder]
 73418  
 73419  theorem flat_solder_smooth : SmoothMatrixOn univ flatSolder :=
 73420    fun _ _ => contDiffOn_const
 73421  
 73422  theorem flat_control_null :
 73423      tensorQuad (frameMetricField flatSolder 0) horizonControlDirection=0 := by
 73424    norm_num [frameMetricField,flatSolder,horizonControlDirection,tensorQuad,eta4,Matrix.mulVec,
 73425      dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 73426  
 73427  theorem flat_connection_zero :
 73428      frameLeviCivita flatSolder flatSolder=(fun _ _ => 0) := by
 73429    funext x i
 73430    have hjet : tensorFieldJet (frameMetricField flatSolder) x=0 := by
 73431      ext k a b
 73432      simp [tensorFieldJet,coordinatePartial,frameMetricField,flatSolder]
 73433    have hl : lowerChristoffelJet (tensorFieldJet (frameMetricField flatSolder) x) i=0 := by
 73434      ext a b
 73435      simp [hjet,lowerChristoffelJet]
 73436    change inverseFrameMetricField flatSolder x *
 73437      lowerChristoffelJet (tensorFieldJet (frameMetricField flatSolder) x) i=0
 73438    rw [hl,Matrix.mul_zero]
 73439  
 73440  theorem flat_ricci_zero (x : Coordinate4) :
 73441      coordinateRicci (frameLeviCivita flatSolder flatSolder) x=0 := by
 73442    rw [flat_connection_zero]
 73443    ext a b
 73444    simp [coordinateRicci,coordinateCurvature,connectionCurvatureJet,connectionFirstJet,
 73445      tensorFieldJet,coordinatePartial]
 73446  
 73447  def flatConstructedScreen :
 73448      EquilibriumScreenData univ (frameMetricField flatSolder)
 73449        (frameLeviCivita flatSolder flatSolder) 0 horizonControlDirection :=
 73450    localEquilibriumScreen univ isOpen_univ flatSolder flatSolder
 73451      flat_solder_inverse flat_solder_inverse flat_solder_smooth flat_solder_smooth
 73452      0 horizonControlDirection (mem_univ _) control_direction_nonzero flat_control_null
 73453  
 73454  def controlMatter (_x : Coordinate4) : Tensor4 := Matrix.diagonal ![1,0,0,0]
 73455  
 73456  theorem control_matter_differentiable :
 73457      ∀ a b, DifferentiableOn ℝ (fun x => controlMatter x a b) univ :=
 73458    fun _ _ => differentiableOn_const _
 73459  
 73460  theorem control_matter_symmetric : ∀ x∈(univ : Set Coordinate4), (controlMatter x)ᵀ=controlMatter x := by
 73461    intro x _
 73462    ext a b
 73463    by_cases h : a=b
 73464    · subst b
 73465      rfl
 73466    · simp [controlMatter,Matrix.transpose_apply,h,Ne.symm h]
 73467  
 73468  theorem control_matter_conserved : ∀ x∈(univ : Set Coordinate4), ∀ j,
 73469      tensorFieldDivergence (inverseFrameMetricField flatSolder)
 73470        (frameLeviCivita flatSolder flatSolder) controlMatter x j=0 := by
 73471    intro x _ j
 73472    rw [flat_connection_zero]
 73473    simp [tensorFieldDivergence,tensorJetDivergence,covariantTensorJet,tensorFieldJet,
 73474      coordinatePartial,controlMatter]
 73475  
 73476  theorem control_matter_null_value :
 73477      tensorQuad (controlMatter 0) horizonControlDirection=1 := by
 73478    norm_num [controlMatter,horizonControlDirection,tensorQuad,Matrix.mulVec,dotProduct,
 73479      Fin.sum_univ_four,Matrix.diagonal_apply,Matrix.cons_val_two,Matrix.cons_val_three]
 73480  
 73481  def flatConstructedResidual (T : TensorField4)
 73482      (hT : ∀ a b, DifferentiableOn ℝ (fun x => T x a b) univ) : ℝ → ℝ :=
 73483    horizonBalancePrimitive 1 (2*Real.pi)
 73484      (inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve flatConstructedScreen.screen.vectors)
 73485      (constructedHeat flatConstructedScreen T 1 isOpen_univ
 73486        (frame_metric_smooth univ flatSolder flat_solder_smooth) hT)
 73487  
 73488  theorem flat_constructed_residual_coefficient (T : TensorField4)
 73489      (hT : ∀ a b, DifferentiableOn ℝ (fun x => T x a b) univ) :
 73490      Tendsto (fun t => flatConstructedResidual T hT t/t^2) (𝓝[<] 0)
 73491        (𝓝 (-tensorQuad (T 0) horizonControlDirection/2)) := by
 73492    have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 73493      rw [flat_connection_zero]
 73494      exact fun _ _ _ => contDiffOn_const
 73495    have ht : ∀ i j a, (frameLeviCivita flatSolder flatSolder) 0 i a j=
 73496        (frameLeviCivita flatSolder flatSolder) 0 j a i := by
 73497      simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 73498    have hh := screen_clausius_coefficient flatConstructedScreen T 1 (2*Real.pi)
 73499      isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth) hG hT ht
 73500      (screenHeatExtension flatConstructedScreen T 1 isOpen_univ
 73501        (frame_metric_smooth univ flatSolder flat_solder_smooth) hT)
 73502    simpa [flatConstructedResidual,constructedHeat,flat_ricci_zero,clausiusCoefficient,
 73503      tensorQuad,Matrix.zero_mulVec,dotProduct_zero,div_eq_mul_inv,mul_comm] using hh
 73504  
 73505  theorem flat_nonzero_matter_residual :
 73506      Tendsto (fun t => flatConstructedResidual controlMatter control_matter_differentiable t/t^2)
 73507        (𝓝[<] 0) (𝓝 (-(1:ℝ)/2)) := by
 73508    simpa only [control_matter_null_value] using
 73509      flat_constructed_residual_coefficient controlMatter control_matter_differentiable
 73510  
 73511  theorem flat_nonzero_matter_not_clausius :
 73512      ¬ Tendsto (fun t => flatConstructedResidual controlMatter control_matter_differentiable t/t^2)
 73513        (𝓝[<] 0) (𝓝 0) := by
 73514    intro hh
 73515    have hz := (past_zero_limit_iff _ _ flat_nonzero_matter_residual).mp hh
 73516    norm_num at hz
 73517  
 73518  theorem flat_vacuum_clausius :
 73519      Tendsto (fun t => flatConstructedResidual (fun _ => 0)
 73520        (fun _ _ => differentiableOn_const _) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 73521    simpa [tensorQuad] using
 73522      flat_constructed_residual_coefficient (fun _ => 0) (fun _ _ => differentiableOn_const _)
 73523  
 73524  theorem conserved_matter_does_not_force_constructed_clausius :
 73525      (∀ x∈(univ : Set Coordinate4), (controlMatter x)ᵀ=controlMatter x) ∧
 73526      (∀ x∈(univ : Set Coordinate4), ∀ j, tensorFieldDivergence (inverseFrameMetricField flatSolder)
 73527        (frameLeviCivita flatSolder flatSolder) controlMatter x j=0) ∧
 73528      ¬ ConstructedClausiusAt univ isOpen_univ flatSolder flatSolder
 73529        flat_solder_inverse flat_solder_inverse flat_solder_smooth flat_solder_smooth
 73530        controlMatter control_matter_differentiable 1 (2*Real.pi)
 73531        0 horizonControlDirection (mem_univ _) control_direction_nonzero flat_control_null :=
 73532    ⟨control_matter_symmetric,control_matter_conserved,flat_nonzero_matter_not_clausius⟩
 73533  
 73534  #print axioms flat_solder_inverse
 73535  #print axioms flat_solder_smooth
 73536  #print axioms flat_control_null
 73537  #print axioms flat_connection_zero
 73538  #print axioms flat_ricci_zero
 73539  #print axioms flatConstructedScreen
 73540  #print axioms control_matter_differentiable
 73541  #print axioms control_matter_symmetric
 73542  #print axioms control_matter_conserved
 73543  #print axioms control_matter_null_value
 73544  #print axioms flat_constructed_residual_coefficient
 73545  #print axioms flat_nonzero_matter_residual
 73546  #print axioms flat_nonzero_matter_not_clausius
 73547  #print axioms flat_vacuum_clausius
 73548  #print axioms conserved_matter_does_not_force_constructed_clausius
 73549  end
 73550  end ChatgptAudit.Flow020
 73551  ''',
 73552      "TGLExt/ConstructedEinsteinReconstruction.lean":
 73553  r'''-- ---------------------------------------------------------------------
 73554  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73555  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73556  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73557  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73558  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73559  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73560  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73561  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73562  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73563  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73564  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73565  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73566  -- ---------------------------------------------------------------------
 73567  import TGLExt.ConstructedHorizonPencil
 73568  
 73569  set_option autoImplicit false
 73570  set_option maxHeartbeats 8000000
 73571  namespace ChatgptAudit.Flow020
 73572  open Matrix Filter Topology Set ChatgptAudit.Flow019
 73573  open scoped ContDiff Matrix.Norms.Elementwise
 73574  noncomputable section
 73575  
 73576  variable (U : Set Coordinate4) (hU : IsOpen U) (A B : TensorField4)
 73577    (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 73578    (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 73579    (T : TensorField4) (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73580    (rate eta : ℝ)
 73581  
 73582  def ConstructedClausiusAt (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 73583      (hn : tensorQuad (frameMetricField A p) v=0) : Prop :=
 73584    let P := localEquilibriumScreen U hU A B hAB hBA hA hB p v hp hv hn
 73585    let hg := frame_metric_smooth U A hA
 73586    Tendsto (fun t => horizonBalancePrimitive rate eta
 73587      (inducedArea (frameMetricField A) P.curve P.screen.vectors)
 73588      (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0)
 73589  
 73590  theorem constructed_clausius_at_iff (hrate : rate≠0) (heta : eta≠0)
 73591      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 73592      (hn : tensorQuad (frameMetricField A p) v=0) :
 73593      ConstructedClausiusAt U hU A B hAB hBA hA hB T hT rate eta p v hp hv hn ↔
 73594        tensorQuad (coordinateRicci (frameLeviCivita A B) p) v=
 73595          (2*Real.pi/eta)*tensorQuad (T p) v := by
 73596    let P := localEquilibriumScreen U hU A B hAB hBA hA hB p v hp hv hn
 73597    have hg := frame_metric_smooth U A hA
 73598    have hG : SmoothConnectionOn U (frameLeviCivita A B) :=
 73599      levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 73600        hg (inverse_frame_metric_smooth U B hB)
 73601    have ht := levi_civita_field_torsion_free U hU (frameMetricField A) (inverseFrameMetricField B)
 73602      (fun x _ => frame_metric_symmetric A x)
 73603    exact constructed_clausius_iff_null_balance P T rate eta hU hg hG hT (ht p hp) hrate heta
 73604  
 73605  theorem einstein_from_constructed_clausius (hconn : IsPreconnected U)
 73606      (hrate : rate≠0) (heta : eta≠0)
 73607      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 73608      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField B)
 73609        (frameLeviCivita A B) T x j=0)
 73610      (hbalance : ∀ p (hp : p∈U) v (hv : v≠0) (hn : tensorQuad (frameMetricField A p) v=0),
 73611        ConstructedClausiusAt U hU A B hAB hBA hA hB T hT rate eta p v hp hv hn) :
 73612      ∃ cosmological : ℝ, ∀ x∈U,
 73613        frameEinsteinTensor A B x+cosmological • frameMetricField A x=(2*Real.pi/eta) • T x := by
 73614    apply geometric_area_einstein_reconstruction U hU hconn A B T eta heta
 73615      hAB hBA hA hB hT hsT hdT
 73616    intro p hp v hv hn
 73617    let P := localEquilibriumScreen U hU A B hAB hBA hA hB p v hp hv hn
 73618    exact ⟨horizonPencilFromScreen P T rate eta hU (frame_metric_smooth U A hA) hT hrate
 73619      (hbalance p hp v hv hn)⟩
 73620  
 73621  #print axioms ConstructedClausiusAt
 73622  #print axioms constructed_clausius_at_iff
 73623  #print axioms einstein_from_constructed_clausius
 73624  end
 73625  end ChatgptAudit.Flow020
 73626  ''',
 73627      "TGLExt/ConstructedHeatPrimitive.lean":
 73628  r'''-- ---------------------------------------------------------------------
 73629  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73630  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73631  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73632  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73633  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73634  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73635  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73636  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73637  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73638  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73639  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73640  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73641  -- ---------------------------------------------------------------------
 73642  import TGLExt.PastContinuousExtension
 73643  import TGLExt.EquilibriumAreaExpansion
 73644  
 73645  set_option autoImplicit false
 73646  set_option maxHeartbeats 7500000
 73647  namespace ChatgptAudit.Flow020
 73648  open Matrix Filter Topology Set ChatgptAudit.Flow019
 73649  open scoped ContDiff Matrix.Norms.Elementwise
 73650  noncomputable section
 73651  
 73652  variable {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {p v : Coordinate4}
 73653    (P : EquilibriumScreenData U g Gamma p v) (T : TensorField4) (rate : ℝ)
 73654  
 73655  def screenHeatFlux (t : ℝ) : ℝ :=
 73656    -rate*t*tensorQuad (T (P.curve t)) (P.velocity (P.curve t))*
 73657      inducedArea g P.curve P.screen.vectors t
 73658  
 73659  theorem screen_heat_flux_zero : screenHeatFlux P T rate 0=0 := by
 73660    simp [screenHeatFlux]
 73661  
 73662  theorem screen_heat_flux_continuous_zero (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73663      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73664      ContinuousAt (screenHeatFlux P T rate) 0 := by
 73665    have hm := screen_matter_continuous_zero U hU g T Gamma hT p v P
 73666    have hA := screen_area_continuous_zero U hU g Gamma hg p v P
 73667    exact ((continuousAt_const.mul continuousAt_id).mul hm).mul hA
 73668  
 73669  theorem screen_heat_flux_continuous_past (hU : IsOpen U)
 73670      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73671      ∀ᶠ t in 𝓝[<] (0:ℝ), ContinuousAt (screenHeatFlux P T rate) t := by
 73672    filter_upwards [screen_matter_continuous_past U hU g T Gamma hT p v P,P.area_rate] with t hm hA
 73673    exact ((continuousAt_const.mul continuousAt_id).mul hm).mul hA.continuousAt
 73674  
 73675  def screenHeatExtension (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73676      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73677      PastContinuousExtension (screenHeatFlux P T rate) :=
 73678    pastContinuousExtension (screenHeatFlux P T rate)
 73679      (screen_heat_flux_continuous_zero P T rate hU hg hT)
 73680      (screen_heat_flux_continuous_past P T rate hU hT)
 73681  
 73682  def constructedHeat (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73683      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) : ℝ → ℝ :=
 73684    pastIntegral (screenHeatExtension P T rate hU hg hT)
 73685  
 73686  theorem constructed_heat_continuous (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73687      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73688      Continuous (constructedHeat P T rate hU hg hT) :=
 73689    past_integral_continuous _
 73690  
 73691  theorem constructed_heat_zero (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73692      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73693      constructedHeat P T rate hU hg hT 0=0 :=
 73694    past_integral_zero _
 73695  
 73696  theorem constructed_heat_rate (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73697      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73698      ∀ᶠ t in 𝓝[<] (0:ℝ),
 73699        HasDerivAt (constructedHeat P T rate hU hg hT) (screenHeatFlux P T rate t) t :=
 73700    past_integral_matches_flux _
 73701  
 73702  theorem screen_heat_flux_linear_limit (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73703      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73704      Tendsto (fun t => screenHeatFlux P T rate t/t) (𝓝[<] 0)
 73705        (𝓝 (-rate*tensorQuad (T p) v)) := by
 73706    have hm : Tendsto (fun t => tensorQuad (T (P.curve t)) (P.velocity (P.curve t)))
 73707        (𝓝[<] (0:ℝ)) (𝓝 (tensorQuad (T (P.curve 0)) (P.velocity (P.curve 0)))) :=
 73708      (screen_matter_continuous_zero U hU g T Gamma hT p v P).tendsto.mono_left nhdsWithin_le_nhds
 73709    have hA : Tendsto (inducedArea g P.curve P.screen.vectors) (𝓝[<] (0:ℝ))
 73710        (𝓝 (inducedArea g P.curve P.screen.vectors 0)) :=
 73711      (screen_area_continuous_zero U hU g Gamma hg p v P).tendsto.mono_left nhdsWithin_le_nhds
 73712    have hl : Tendsto
 73713        (fun t => -rate*tensorQuad (T (P.curve t)) (P.velocity (P.curve t))*
 73714          inducedArea g P.curve P.screen.vectors t)
 73715        (𝓝[<] (0:ℝ)) (𝓝 (-rate*tensorQuad (T p) v)) := by
 73716      simpa only [P.curve_zero,P.velocity_at_point,
 73717        equilibrium_screen_area_initial U g Gamma p v P,mul_one] using
 73718        (tendsto_const_nhds.mul hm).mul hA
 73719    have he : (fun t => screenHeatFlux P T rate t/t) =ᶠ[𝓝[<] (0:ℝ)]
 73720        (fun t => -rate*tensorQuad (T (P.curve t)) (P.velocity (P.curve t))*
 73721          inducedArea g P.curve P.screen.vectors t) := by
 73722      filter_upwards [self_mem_nhdsWithin] with t ht
 73723      have hn : t≠0 := ne_of_lt ht
 73724      unfold screenHeatFlux
 73725      field_simp [hn]
 73726    exact hl.congr' he.symm
 73727  
 73728  theorem screen_heat_quadratic_limit (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73729      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73730      (E : PastContinuousExtension (screenHeatFlux P T rate)) :
 73731      Tendsto (fun t => pastIntegral E t/t^2) (𝓝[<] 0)
 73732        (𝓝 (-rate*tensorQuad (T p) v/2)) :=
 73733    primitive_quadratic_limit (screenHeatFlux P T rate) (pastIntegral E) _
 73734      (past_integral_matches_flux E) (past_integral_continuous E).continuousAt (past_integral_zero E)
 73735      (screen_heat_flux_linear_limit P T rate hU hg hT)
 73736  
 73737  theorem constructed_heat_quadratic_limit (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73738      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) :
 73739      Tendsto (fun t => constructedHeat P T rate hU hg hT t/t^2) (𝓝[<] 0)
 73740        (𝓝 (-rate*tensorQuad (T p) v/2)) :=
 73741    screen_heat_quadratic_limit P T rate hU hg hT _
 73742  
 73743  theorem heat_extension_difference_quadratic_zero (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73744      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73745      (E F : PastContinuousExtension (screenHeatFlux P T rate)) :
 73746      Tendsto (fun t => (pastIntegral E t-pastIntegral F t)/t^2) (𝓝[<] 0) (𝓝 0) := by
 73747    have he := (screen_heat_quadratic_limit P T rate hU hg hT E).sub
 73748      (screen_heat_quadratic_limit P T rate hU hg hT F)
 73749    simpa only [sub_div,sub_self] using he
 73750  
 73751  #print axioms screen_heat_flux_zero
 73752  #print axioms screen_heat_flux_continuous_zero
 73753  #print axioms screen_heat_flux_continuous_past
 73754  #print axioms screenHeatExtension
 73755  #print axioms constructedHeat
 73756  #print axioms constructed_heat_continuous
 73757  #print axioms constructed_heat_zero
 73758  #print axioms constructed_heat_rate
 73759  #print axioms screen_heat_flux_linear_limit
 73760  #print axioms screen_heat_quadratic_limit
 73761  #print axioms constructed_heat_quadratic_limit
 73762  #print axioms heat_extension_difference_quadratic_zero
 73763  end
 73764  end ChatgptAudit.Flow020
 73765  ''',
 73766      "TGLExt/ConstructedHorizonPencil.lean":
 73767  r'''-- ---------------------------------------------------------------------
 73768  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73769  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73770  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73771  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73772  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73773  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73774  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73775  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73776  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73777  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73778  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73779  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73780  -- ---------------------------------------------------------------------
 73781  import TGLExt.ScreenClausiusCoefficient
 73782  
 73783  set_option autoImplicit false
 73784  set_option maxHeartbeats 7500000
 73785  namespace ChatgptAudit.Flow020
 73786  open Matrix Filter Topology Set ChatgptAudit.Flow019
 73787  open scoped ContDiff Matrix.Norms.Elementwise
 73788  noncomputable section
 73789  
 73790  variable {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {p v : Coordinate4}
 73791    (P : EquilibriumScreenData U g Gamma p v) (T : TensorField4) (rate eta : ℝ)
 73792  
 73793  def horizonPencilFromScreen (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73794      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73795      (hrate : rate≠0)
 73796      (hbalance : Tendsto (fun t => horizonBalancePrimitive rate eta
 73797          (inducedArea g P.curve P.screen.vectors) (constructedHeat P T rate hU hg hT) t/t^2)
 73798        (𝓝[<] 0) (𝓝 0)) :
 73799      GeometricHorizonPencil U g Gamma T eta p v where
 73800    neighborhood := P.neighborhood
 73801    neighborhood_open := P.neighborhood_open
 73802    neighborhood_subset := P.neighborhood_subset
 73803    point_mem := P.point_mem
 73804    velocity := P.velocity
 73805    velocity_smooth := P.velocity_smooth
 73806    velocity_at_point := P.velocity_at_point
 73807    velocity_null := P.velocity_null
 73808    geodesic := P.geodesic
 73809    equilibrium_gradient := P.equilibrium_gradient
 73810    curve := P.curve
 73811    curve_zero := P.curve_zero
 73812    curve_tangent := P.curve_tangent
 73813    rate := rate
 73814    rate_nonzero := hrate
 73815    screen := P.screen
 73816    area_positive_zero := by
 73817      rw [P.screen_gram_zero]
 73818      norm_num [Matrix.det_fin_two]
 73819    heat := constructedHeat P T rate hU hg hT
 73820    heat_continuous := (constructed_heat_continuous P T rate hU hg hT).continuousAt
 73821    heat_zero := constructed_heat_zero P T rate hU hg hT
 73822    heat_rate := constructed_heat_rate P T rate hU hg hT
 73823    clausius_to_second_order := hbalance
 73824  
 73825  include P in
 73826  theorem null_balance_produces_pencil (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 73827      (hG : SmoothConnectionOn U Gamma)
 73828      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73829      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i)
 73830      (hrate : rate≠0) (heta : eta≠0)
 73831      (hbalance : tensorQuad (coordinateRicci Gamma p) v=(2*Real.pi/eta)*tensorQuad (T p) v) :
 73832      Nonempty (GeometricHorizonPencil U g Gamma T eta p v) :=
 73833    ⟨horizonPencilFromScreen P T rate eta hU hg hT hrate
 73834      ((constructed_clausius_iff_null_balance P T rate eta hU hg hG hT ht hrate heta).mpr hbalance)⟩
 73835  
 73836  #print axioms horizonPencilFromScreen
 73837  #print axioms null_balance_produces_pencil
 73838  end
 73839  end ChatgptAudit.Flow020
 73840  ''',
 73841      "TGLExt/EquilibriumAreaExpansion.lean":
 73842  r'''-- ---------------------------------------------------------------------
 73843  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73844  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73845  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73846  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73847  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73848  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73849  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73850  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73851  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73852  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73853  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73854  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73855  -- ---------------------------------------------------------------------
 73856  import TGLExt.EquilibriumCongruenceControls
 73857  
 73858  set_option autoImplicit false
 73859  set_option maxHeartbeats 7000000
 73860  namespace ChatgptAudit.Flow020
 73861  open Matrix Filter Topology Set ChatgptAudit.Flow019
 73862  open scoped ContDiff Matrix.Norms.Elementwise
 73863  noncomputable section
 73864  
 73865  theorem screen_area_continuous_zero (U : Set Coordinate4) (hU : IsOpen U)
 73866      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 73867      (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 73868      ContinuousAt (inducedArea g P.curve P.screen.vectors) 0 := by
 73869    apply induced_area_continuous g P.curve P.screen.vectors 0
 73870    · intro a b
 73871      have hd := smooth_matrix_differentiableAt U hU g hg p
 73872        (P.neighborhood_subset P.point_mem) a b
 73873      have hc : ContinuousAt (fun y => g y a b) (P.curve 0) := by
 73874        simpa only [P.curve_zero] using hd.continuousAt
 73875      exact hc.comp P.curve_tangent.continuousAt
 73876    · exact P.screen.continuous_zero
 73877  
 73878  theorem screen_curve_eventually_neighborhood (U : Set Coordinate4) (g : TensorField4)
 73879      (Gamma : ConnectionField4) (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 73880      ∀ᶠ t in 𝓝[<] (0:ℝ), P.curve t∈P.neighborhood := by
 73881    have hmem : P.neighborhood∈𝓝 (P.curve 0) := by
 73882      rw [P.curve_zero]
 73883      exact P.neighborhood_open.mem_nhds P.point_mem
 73884    exact (P.curve_tangent.continuousAt.eventually hmem).filter_mono nhdsWithin_le_nhds
 73885  
 73886  theorem screen_matter_continuous_at (U : Set Coordinate4) (hU : IsOpen U)
 73887      (g T : TensorField4) (Gamma : ConnectionField4)
 73888      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73889      (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v)
 73890      (t : ℝ) (ht : P.curve t∈P.neighborhood) (hc : ContinuousAt P.curve t) :
 73891      ContinuousAt (fun s => tensorQuad (T (P.curve s)) (P.velocity (P.curve s))) t := by
 73892    have hV := smooth_vector_differentiableAt P.neighborhood P.neighborhood_open
 73893      P.velocity P.velocity_smooth (P.curve t) ht
 73894    have hq := tensor_quad_field_continuous T P.velocity (P.curve t)
 73895      (fun a b => ((hT a b).differentiableAt
 73896        (hU.mem_nhds (P.neighborhood_subset ht))).continuousAt)
 73897      (fun a => (hV a).continuousAt)
 73898    exact hq.comp hc
 73899  
 73900  theorem screen_matter_continuous_zero (U : Set Coordinate4) (hU : IsOpen U)
 73901      (g T : TensorField4) (Gamma : ConnectionField4)
 73902      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73903      (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 73904      ContinuousAt (fun s => tensorQuad (T (P.curve s)) (P.velocity (P.curve s))) 0 :=
 73905    screen_matter_continuous_at U hU g T Gamma hT p v P 0
 73906      (by rw [P.curve_zero]; exact P.point_mem) P.curve_tangent.continuousAt
 73907  
 73908  theorem screen_matter_continuous_past (U : Set Coordinate4) (hU : IsOpen U)
 73909      (g T : TensorField4) (Gamma : ConnectionField4)
 73910      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 73911      (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 73912      ∀ᶠ t in 𝓝[<] (0:ℝ),
 73913        ContinuousAt (fun s => tensorQuad (T (P.curve s)) (P.velocity (P.curve s))) t := by
 73914    filter_upwards [screen_curve_eventually_neighborhood U g Gamma p v P,
 73915      P.screen.curve_tangent] with t ht hc
 73916    exact screen_matter_continuous_at U hU g T Gamma hT p v P t ht hc.continuousAt
 73917  
 73918  theorem area_quadratic_limit (theta area : ℝ → ℝ) (thetaPrime : ℝ)
 73919      (htheta : HasDerivAt theta thetaPrime 0) (htheta0 : theta 0=0)
 73920      (harea : ContinuousAt area 0)
 73921      (hrate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt area (theta t*area t) t) :
 73922      Tendsto (fun t => (area t-area 0)/t^2) (𝓝[<] 0) (𝓝 (thetaPrime*area 0/2)) := by
 73923    apply primitive_quadratic_limit (fun t => theta t*area t) (fun t => area t-area 0)
 73924      (thetaPrime*area 0)
 73925    · filter_upwards [hrate] with t ht
 73926      exact ht.sub_const (area 0)
 73927    · exact harea.sub continuousAt_const
 73928    · simp
 73929    · have hs : Tendsto (fun t => theta t/t) (𝓝[<] 0) (𝓝 thetaPrime) := by
 73930        simpa only [zero_add,htheta0,sub_zero,smul_eq_mul,div_eq_mul_inv,mul_comm]
 73931          using htheta.tendsto_slope_zero_left
 73932      have ha : Tendsto area (𝓝[<] (0:ℝ)) (𝓝 (area 0)) :=
 73933        harea.tendsto.mono_left nhdsWithin_le_nhds
 73934      simpa only [div_mul_eq_mul_div] using hs.mul ha
 73935  
 73936  theorem screen_area_quadratic_limit (U : Set Coordinate4) (hU : IsOpen U)
 73937      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 73938      (hG : SmoothConnectionOn U Gamma) (p v : Coordinate4)
 73939      (P : EquilibriumScreenData U g Gamma p v)
 73940      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i) :
 73941      Tendsto (fun t => (inducedArea g P.curve P.screen.vectors t-1)/t^2)
 73942        (𝓝[<] 0) (𝓝 (-tensorQuad (coordinateRicci Gamma p) v/2)) := by
 73943    have hz : vectorExpansion Gamma P.velocity (P.curve 0)=0 := by
 73944      rw [P.curve_zero]
 73945      exact equilibrium_screen_expansion_zero U g Gamma p v P
 73946    have hlim := area_quadratic_limit
 73947      (fun t => vectorExpansion Gamma P.velocity (P.curve t))
 73948      (inducedArea g P.curve P.screen.vectors) _
 73949      (equilibrium_screen_focusing U g Gamma hG p v P ht) hz
 73950      (screen_area_continuous_zero U hU g Gamma hg p v P) P.area_rate
 73951    simpa only [equilibrium_screen_area_initial U g Gamma p v P,mul_one] using hlim
 73952  
 73953  #print axioms screen_area_continuous_zero
 73954  #print axioms screen_curve_eventually_neighborhood
 73955  #print axioms screen_matter_continuous_at
 73956  #print axioms screen_matter_continuous_zero
 73957  #print axioms screen_matter_continuous_past
 73958  #print axioms area_quadratic_limit
 73959  #print axioms screen_area_quadratic_limit
 73960  end
 73961  end ChatgptAudit.Flow020
 73962  ''',
 73963      "TGLExt/PastContinuousExtension.lean":
 73964  r'''-- ---------------------------------------------------------------------
 73965  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 73966  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73967  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73968  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73969  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73970  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73971  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73972  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73973  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73974  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73975  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73976  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73977  -- ---------------------------------------------------------------------
 73978  import TGLExt.EquilibriumCongruenceControls
 73979  import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
 73980  
 73981  set_option autoImplicit false
 73982  set_option maxHeartbeats 7000000
 73983  namespace ChatgptAudit.Flow020
 73984  open Matrix Filter Topology Set ChatgptAudit.Flow019
 73985  open scoped ContDiff Matrix.Norms.Elementwise
 73986  noncomputable section
 73987  
 73988  def pastClamp (a t : ℝ) : ℝ := max a (min t 0)
 73989  
 73990  theorem past_clamp_continuous (a : ℝ) : Continuous (pastClamp a) := by
 73991    unfold pastClamp
 73992    fun_prop
 73993  
 73994  theorem past_clamp_mem (a : ℝ) (ha : a≤0) (t : ℝ) : pastClamp a t∈Icc a 0 :=
 73995    ⟨le_max_left _ _,max_le ha (min_le_right _ _)⟩
 73996  
 73997  theorem past_clamp_fixes (a t : ℝ) (ht : t∈Icc a 0) : pastClamp a t=t := by
 73998    simp only [pastClamp,min_eq_left ht.2,max_eq_right ht.1]
 73999  
 74000  structure PastContinuousExtension (f : ℝ → ℝ) where
 74001    value : ℝ → ℝ
 74002    continuous : Continuous value
 74003    at_zero : value 0=f 0
 74004    matches_past : value =ᶠ[𝓝[<] 0] f
 74005  
 74006  def pastContinuousExtension (f : ℝ → ℝ) (hf0 : ContinuousAt f 0)
 74007      (hf : ∀ᶠ t in 𝓝[<] (0:ℝ), ContinuousAt f t) : PastContinuousExtension f :=
 74008    Classical.choice (by
 74009      obtain ⟨l,hl,hsub⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hf
 74010      change l<0 at hl
 74011      let a := l/2
 74012      have ha : a<0 := by dsimp only [a]; linarith
 74013      have hla : l<a := by dsimp only [a]; linarith
 74014      have hI : ContinuousOn f (Icc a 0) := by
 74015        intro t ht
 74016        by_cases hzero : t=0
 74017        · subst t
 74018          exact hf0.continuousWithinAt
 74019        · have ht0 : t<0 := lt_of_le_of_ne ht.2 hzero
 74020          exact (hsub ⟨lt_of_lt_of_le hla ht.1,ht0⟩).continuousWithinAt
 74021      refine ⟨{
 74022        value := f ∘ pastClamp a
 74023        continuous := hI.comp_continuous (past_clamp_continuous a) (past_clamp_mem a ha.le)
 74024        at_zero := ?_
 74025        matches_past := ?_ }⟩
 74026      · simp only [Function.comp_apply,past_clamp_fixes a 0 ⟨ha.le,le_rfl⟩]
 74027      · filter_upwards [Ioo_mem_nhdsLT ha] with t ht
 74028        exact congrArg f (past_clamp_fixes a t ⟨ht.1.le,ht.2.le⟩))
 74029  
 74030  def pastIntegral {f : ℝ → ℝ} (E : PastContinuousExtension f) (t : ℝ) : ℝ :=
 74031    ∫ s in (0:ℝ)..t, E.value s
 74032  
 74033  theorem past_integral_derivative {f : ℝ → ℝ} (E : PastContinuousExtension f) (t : ℝ) :
 74034      HasDerivAt (pastIntegral E) (E.value t) t :=
 74035    (E.continuous.integral_hasStrictDerivAt 0 t).hasDerivAt
 74036  
 74037  theorem past_integral_continuous {f : ℝ → ℝ} (E : PastContinuousExtension f) :
 74038      Continuous (pastIntegral E) :=
 74039    continuous_iff_continuousAt.2 (fun t => (past_integral_derivative E t).continuousAt)
 74040  
 74041  theorem past_integral_zero {f : ℝ → ℝ} (E : PastContinuousExtension f) :
 74042      pastIntegral E 0=0 := by
 74043    simp [pastIntegral]
 74044  
 74045  theorem past_integral_initial_derivative {f : ℝ → ℝ} (E : PastContinuousExtension f) :
 74046      HasDerivAt (pastIntegral E) (f 0) 0 := by
 74047    rw [←E.at_zero]
 74048    exact past_integral_derivative E 0
 74049  
 74050  theorem past_integral_matches_flux {f : ℝ → ℝ} (E : PastContinuousExtension f) :
 74051      ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (pastIntegral E) (f t) t := by
 74052    filter_upwards [E.matches_past] with t ht
 74053    rw [←ht]
 74054    exact past_integral_derivative E t
 74055  
 74056  #print axioms past_clamp_continuous
 74057  #print axioms past_clamp_mem
 74058  #print axioms past_clamp_fixes
 74059  #print axioms pastContinuousExtension
 74060  #print axioms past_integral_derivative
 74061  #print axioms past_integral_continuous
 74062  #print axioms past_integral_zero
 74063  #print axioms past_integral_initial_derivative
 74064  #print axioms past_integral_matches_flux
 74065  end
 74066  end ChatgptAudit.Flow020
 74067  ''',
 74068      "TGLExt/ScreenClausiusCoefficient.lean":
 74069  r'''-- ---------------------------------------------------------------------
 74070  -- PEDRA DA BANCADA CHATGPT — ENTREGA_020 (05-06/09/2026), transposta em 06/09/2026
 74071  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74072  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74073  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74074  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74075  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74076  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74077  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74078  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74079  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74080  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74081  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74082  -- ---------------------------------------------------------------------
 74083  import TGLExt.ConstructedHeatPrimitive
 74084  
 74085  set_option autoImplicit false
 74086  set_option maxHeartbeats 7500000
 74087  namespace ChatgptAudit.Flow020
 74088  open Matrix Filter Topology Set ChatgptAudit.Flow019
 74089  open scoped ContDiff Matrix.Norms.Elementwise
 74090  noncomputable section
 74091  
 74092  def clausiusCoefficient (rate eta ricci matter : ℝ) : ℝ :=
 74093    rate/2*(eta*ricci/(2*Real.pi)-matter)
 74094  
 74095  theorem residual_quadratic_coefficient (rate eta ricci matter : ℝ) (area heat : ℝ → ℝ)
 74096      (hA : Tendsto (fun t => (area t-area 0)/t^2) (𝓝[<] 0) (𝓝 (-ricci/2)))
 74097      (hQ : Tendsto (fun t => heat t/t^2) (𝓝[<] 0) (𝓝 (-rate*matter/2))) :
 74098      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0)
 74099        (𝓝 (clausiusCoefficient rate eta ricci matter)) := by
 74100    have hk : Tendsto (fun _ : ℝ => (rate/(2*Real.pi))*eta) (𝓝[<] 0)
 74101        (𝓝 ((rate/(2*Real.pi))*eta)) := tendsto_const_nhds
 74102    have hh := hQ.sub (hk.mul hA)
 74103    have hf : (fun t => horizonBalancePrimitive rate eta area heat t/t^2)=
 74104        (fun t => heat t/t^2-((rate/(2*Real.pi))*eta)*((area t-area 0)/t^2)) := by
 74105      funext t
 74106      unfold horizonBalancePrimitive
 74107      ring
 74108    have hc : -rate*matter/2-((rate/(2*Real.pi))*eta)*(-ricci/2)=
 74109        clausiusCoefficient rate eta ricci matter := by
 74110      unfold clausiusCoefficient
 74111      ring
 74112    rwa [←hf,hc] at hh
 74113  
 74114  theorem clausius_coefficient_zero_iff (rate eta ricci matter : ℝ)
 74115      (hrate : rate≠0) (heta : eta≠0) :
 74116      clausiusCoefficient rate eta ricci matter=0 ↔ ricci=(2*Real.pi/eta)*matter := by
 74117    constructor
 74118    · intro h
 74119      have hh : rate/2≠0 := div_ne_zero hrate (by norm_num)
 74120      have hz : eta*ricci/(2*Real.pi)-matter=0 :=
 74121        (mul_eq_zero.mp h).resolve_left hh
 74122      have he : eta*ricci=matter*(2*Real.pi) :=
 74123        (div_eq_iff (mul_ne_zero (by norm_num) Real.pi_ne_zero)).mp (sub_eq_zero.mp hz)
 74124      rw [div_mul_eq_mul_div]
 74125      apply (eq_div_iff heta).mpr
 74126      nlinarith only [he]
 74127    · intro h
 74128      unfold clausiusCoefficient
 74129      rw [h]
 74130      field_simp [heta,Real.pi_ne_zero]
 74131      ring
 74132  
 74133  theorem past_zero_limit_iff (f : ℝ → ℝ) (c : ℝ)
 74134      (hf : Tendsto f (𝓝[<] 0) (𝓝 c)) :
 74135      Tendsto f (𝓝[<] 0) (𝓝 0) ↔ c=0 := by
 74136    constructor
 74137    · intro hz
 74138      exact tendsto_nhds_unique hf hz
 74139    · intro hz
 74140      simpa only [hz] using hf
 74141  
 74142  variable {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {p v : Coordinate4}
 74143    (P : EquilibriumScreenData U g Gamma p v) (T : TensorField4) (rate eta : ℝ)
 74144  
 74145  theorem screen_clausius_coefficient (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 74146      (hG : SmoothConnectionOn U Gamma)
 74147      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74148      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i)
 74149      (E : PastContinuousExtension (screenHeatFlux P T rate)) :
 74150      Tendsto (fun t => horizonBalancePrimitive rate eta
 74151          (inducedArea g P.curve P.screen.vectors) (pastIntegral E) t/t^2)
 74152        (𝓝[<] 0)
 74153        (𝓝 (clausiusCoefficient rate eta (tensorQuad (coordinateRicci Gamma p) v) (tensorQuad (T p) v))) := by
 74154    apply residual_quadratic_coefficient
 74155    · simpa only [equilibrium_screen_area_initial U g Gamma p v P] using
 74156        screen_area_quadratic_limit U hU g Gamma hg hG p v P ht
 74157    · exact screen_heat_quadratic_limit P T rate hU hg hT E
 74158  
 74159  theorem screen_clausius_iff_null_balance (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 74160      (hG : SmoothConnectionOn U Gamma)
 74161      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74162      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i)
 74163      (hrate : rate≠0) (heta : eta≠0)
 74164      (E : PastContinuousExtension (screenHeatFlux P T rate)) :
 74165      Tendsto (fun t => horizonBalancePrimitive rate eta
 74166          (inducedArea g P.curve P.screen.vectors) (pastIntegral E) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 74167        tensorQuad (coordinateRicci Gamma p) v=(2*Real.pi/eta)*tensorQuad (T p) v := by
 74168    exact (past_zero_limit_iff _ _
 74169      (screen_clausius_coefficient P T rate eta hU hg hG hT ht E)).trans
 74170      (clausius_coefficient_zero_iff rate eta _ _ hrate heta)
 74171  
 74172  theorem constructed_clausius_iff_null_balance (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 74173      (hG : SmoothConnectionOn U Gamma)
 74174      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74175      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i)
 74176      (hrate : rate≠0) (heta : eta≠0) :
 74177      Tendsto (fun t => horizonBalancePrimitive rate eta
 74178          (inducedArea g P.curve P.screen.vectors) (constructedHeat P T rate hU hg hT) t/t^2)
 74179        (𝓝[<] 0) (𝓝 0) ↔
 74180        tensorQuad (coordinateRicci Gamma p) v=(2*Real.pi/eta)*tensorQuad (T p) v :=
 74181    screen_clausius_iff_null_balance P T rate eta hU hg hG hT ht hrate heta _
 74182  
 74183  #print axioms residual_quadratic_coefficient
 74184  #print axioms clausius_coefficient_zero_iff
 74185  #print axioms past_zero_limit_iff
 74186  #print axioms screen_clausius_coefficient
 74187  #print axioms screen_clausius_iff_null_balance
 74188  #print axioms constructed_clausius_iff_null_balance
 74189  end
 74190  end ChatgptAudit.Flow020
 74191  ''',
 74192      "TGLExt/DiagonalRelativeEntropy.lean":
 74193  r'''-- ---------------------------------------------------------------------
 74194  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74195  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74196  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74197  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74198  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74199  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74200  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74201  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74202  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74203  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74204  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74205  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74206  -- ---------------------------------------------------------------------
 74207  import TGLExt.ConstructedClausiusControls
 74208  
 74209  set_option autoImplicit false
 74210  set_option maxHeartbeats 4000000
 74211  namespace ChatgptAudit.Micro021
 74212  open Matrix Filter Topology Set
 74213  noncomputable section
 74214  variable {ι : Type} [Fintype ι]
 74215  
 74216  def diagonalRelativeEntropy (r p : ι → ℝ) : ℝ :=
 74217    ∑ i, r i*(Real.log (r i)-Real.log (p i))
 74218  
 74219  def modularIncrement (p r : ι → ℝ) : ℝ :=
 74220    ∑ i, (r i-p i)*(-Real.log (p i))
 74221  
 74222  def diagonalFisher (p q : ι → ℝ) : ℝ := ∑ i, q i^2/p i
 74223  
 74224  theorem relative_entropy_identity (r p : ι → ℝ) :
 74225      diagonalRelativeEntropy r p=modularIncrement p r-(finiteEntropy r-finiteEntropy p) := by
 74226    unfold diagonalRelativeEntropy modularIncrement finiteEntropy entropyAtom
 74227    simp only [←Finset.sum_sub_distrib]
 74228    apply Finset.sum_congr rfl
 74229    intro i _
 74230    ring
 74231  
 74232  theorem relative_entropy_self (p : ι → ℝ) : diagonalRelativeEntropy p p=0 := by
 74233    simp [diagonalRelativeEntropy]
 74234  
 74235  theorem modular_increment_self (p : ι → ℝ) : modularIncrement p p=0 := by
 74236    simp [modularIncrement]
 74237  
 74238  theorem diagonal_fisher_nonneg (p q : ι → ℝ) (hp : ∀ i, 0<p i) :
 74239      0≤diagonalFisher p q := by
 74240    apply Finset.sum_nonneg
 74241    intro i _
 74242    exact div_nonneg (sq_nonneg _) (le_of_lt (hp i))
 74243  
 74244  theorem diagonal_fisher_zero_iff (p q : ι → ℝ) (hp : ∀ i, 0<p i) :
 74245      diagonalFisher p q=0 ↔ q=0 := by
 74246    constructor
 74247    · intro h
 74248      funext i
 74249      by_contra hn
 74250      have hi : 0<q i^2/p i := div_pos (sq_pos_of_ne_zero hn) (hp i)
 74251      have hs : q i^2/p i≤diagonalFisher p q :=
 74252        Finset.single_le_sum (fun j _ => div_nonneg (sq_nonneg _) (le_of_lt (hp j))) (Finset.mem_univ i)
 74253      rw [h] at hs
 74254      linarith
 74255    · intro h
 74256      simp [h,diagonalFisher]
 74257  
 74258  theorem diagonal_fisher_pos_iff (p q : ι → ℝ) (hp : ∀ i, 0<p i) :
 74259      0<diagonalFisher p q ↔ q≠0 := by
 74260    constructor
 74261    · intro hf hq
 74262      have hz := (diagonal_fisher_zero_iff p q hp).mpr hq
 74263      linarith
 74264    · intro hq
 74265      have hf := diagonal_fisher_nonneg p q hp
 74266      have hn := (diagonal_fisher_zero_iff p q hp).not.mpr hq
 74267      rcases lt_or_eq_of_le hf with h|h
 74268      · exact h
 74269      · exact False.elim (hn h.symm)
 74270  
 74271  #print axioms relative_entropy_identity
 74272  #print axioms relative_entropy_self
 74273  #print axioms modular_increment_self
 74274  #print axioms diagonal_fisher_nonneg
 74275  #print axioms diagonal_fisher_zero_iff
 74276  #print axioms diagonal_fisher_pos_iff
 74277  end
 74278  end ChatgptAudit.Micro021
 74279  ''',
 74280      "TGLExt/DiagonalStateCurve.lean":
 74281  r'''-- ---------------------------------------------------------------------
 74282  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74283  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74284  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74285  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74286  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74287  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74288  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74289  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74290  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74291  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74292  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74293  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74294  -- ---------------------------------------------------------------------
 74295  import TGLExt.DiagonalRelativeEntropy
 74296  
 74297  set_option autoImplicit false
 74298  set_option maxHeartbeats 5000000
 74299  namespace ChatgptAudit.Micro021
 74300  open Matrix Filter Topology Set
 74301  noncomputable section
 74302  variable {ι : Type} [Fintype ι]
 74303  
 74304  structure DiagonalStateCurve (p : ι → ℝ) where
 74305    weights : ℝ → ι → ℝ
 74306    tangent : ℝ → ι → ℝ
 74307    at_zero : ∀ i, weights 0 i=p i
 74308    trace_one : ∀ t, ∑ i, weights t i=1
 74309    derivative_zero : ∀ i, HasDerivAt (fun t => weights t i) (tangent 0 i) 0
 74310    derivative_past : ∀ᶠ t in 𝓝[<] (0:ℝ), ∀ i,
 74311      HasDerivAt (fun s => weights s i) (tangent t i) t
 74312    tangent_continuous : ∀ i, ContinuousAt (fun t => tangent t i) 0
 74313  
 74314  variable {p : ι → ℝ} (X : DiagonalStateCurve p)
 74315  
 74316  def relativeEntropyRate (t : ℝ) : ℝ :=
 74317    ∑ i, X.tangent t i*(Real.log (X.weights t i)-Real.log (p i))
 74318  
 74319  include X in
 74320  theorem state_curve_base_normalized : ∑ i, p i=1 := by
 74321    simpa only [X.at_zero] using X.trace_one 0
 74322  
 74323  theorem state_curve_positive_near (hp : ∀ i, 0<p i) :
 74324      ∀ᶠ t in 𝓝 (0:ℝ), ∀ i, 0<X.weights t i := by
 74325    apply Filter.eventually_all.mpr
 74326    intro i
 74327    apply (X.derivative_zero i).continuousAt.eventually
 74328    exact Ioi_mem_nhds (by change 0<X.weights 0 i; rw [X.at_zero]; exact hp i)
 74329  
 74330  theorem state_curve_tangent_trace (t : ℝ)
 74331      (hd : ∀ i, HasDerivAt (fun s => X.weights s i) (X.tangent t i) t) :
 74332      ∑ i, X.tangent t i=0 := by
 74333    have hs : HasDerivAt (fun s => ∑ i, X.weights s i) (∑ i, X.tangent t i) t := by
 74334      have hh := HasDerivAt.sum (u := Finset.univ) (fun i _ => hd i)
 74335      have hf : (∑ i, fun s => X.weights s i)=(fun s => ∑ i, X.weights s i) := by
 74336        funext s
 74337        simp only [Finset.sum_apply]
 74338      rw [hf] at hh
 74339      exact hh
 74340    have he : (fun s => ∑ i, X.weights s i)=(fun _ : ℝ => 1) := funext X.trace_one
 74341    rw [he] at hs
 74342    exact hs.unique (hasDerivAt_const t (1:ℝ))
 74343  
 74344  theorem relative_curve_derivative (t : ℝ) (hw : ∀ i, 0<X.weights t i)
 74345      (hd : ∀ i, HasDerivAt (fun s => X.weights s i) (X.tangent t i) t) :
 74346      HasDerivAt (fun s => diagonalRelativeEntropy (X.weights s) p) (relativeEntropyRate X t) t := by
 74347    have hterm : ∀ i, HasDerivAt
 74348        (fun s => X.weights s i*(Real.log (X.weights s i)-Real.log (p i)))
 74349        (X.tangent t i*(Real.log (X.weights t i)-Real.log (p i))+X.tangent t i) t := by
 74350      intro i
 74351      have hn : X.weights t i≠0 := ne_of_gt (hw i)
 74352      have hh := (hd i).mul (((hd i).log hn).sub_const (Real.log (p i)))
 74353      convert hh using 1 <;> first | rfl | field_simp [hn]
 74354    have hs := HasDerivAt.sum (u := Finset.univ) (fun i _ => hterm i)
 74355    have hf : (∑ i, fun s => X.weights s i*(Real.log (X.weights s i)-Real.log (p i)))=
 74356        (fun s => ∑ i, X.weights s i*(Real.log (X.weights s i)-Real.log (p i))) := by
 74357      funext s
 74358      simp only [Finset.sum_apply]
 74359    rw [hf] at hs
 74360    simpa only [Finset.sum_apply,Finset.sum_add_distrib,state_curve_tangent_trace X t hd,add_zero,
 74361      diagonalRelativeEntropy,relativeEntropyRate] using hs
 74362  
 74363  theorem relative_curve_derivative_zero (hp : ∀ i, 0<p i) :
 74364      HasDerivAt (fun t => diagonalRelativeEntropy (X.weights t) p) 0 0 := by
 74365    have hh := relative_curve_derivative X 0 (fun i => by rw [X.at_zero]; exact hp i) X.derivative_zero
 74366    simpa only [relativeEntropyRate,X.at_zero,sub_self,mul_zero,Finset.sum_const_zero] using hh
 74367  
 74368  theorem relative_curve_continuous_zero (hp : ∀ i, 0<p i) :
 74369      ContinuousAt (fun t => diagonalRelativeEntropy (X.weights t) p) 0 :=
 74370    (relative_curve_derivative_zero X hp).continuousAt
 74371  
 74372  theorem relative_curve_derivative_past (hp : ∀ i, 0<p i) :
 74373      ∀ᶠ t in 𝓝[<] (0:ℝ),
 74374        HasDerivAt (fun s => diagonalRelativeEntropy (X.weights s) p) (relativeEntropyRate X t) t := by
 74375    filter_upwards [(state_curve_positive_near X hp).filter_mono nhdsWithin_le_nhds,
 74376      X.derivative_past] with t hw hd
 74377    exact relative_curve_derivative X t hw hd
 74378  
 74379  #print axioms state_curve_base_normalized
 74380  #print axioms state_curve_positive_near
 74381  #print axioms state_curve_tangent_trace
 74382  #print axioms relative_curve_derivative
 74383  #print axioms relative_curve_derivative_zero
 74384  #print axioms relative_curve_continuous_zero
 74385  #print axioms relative_curve_derivative_past
 74386  end
 74387  end ChatgptAudit.Micro021
 74388  ''',
 74389      "TGLExt/MicroscopicClausiusBridge.lean":
 74390  r'''-- ---------------------------------------------------------------------
 74391  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74392  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74393  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74394  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74395  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74396  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74397  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74398  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74399  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74400  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74401  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74402  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74403  -- ---------------------------------------------------------------------
 74404  import TGLExt.QuadraticStateResponse
 74405  
 74406  set_option autoImplicit false
 74407  set_option maxHeartbeats 7000000
 74408  namespace ChatgptAudit.Micro021
 74409  open Matrix Filter Topology Set ChatgptAudit.Flow019 ChatgptAudit.Flow020
 74410  open scoped ContDiff Matrix.Norms.Elementwise
 74411  noncomputable section
 74412  variable {ι : Type} [Fintype ι] {p : ι → ℝ} (X : DiagonalStateCurve p)
 74413  
 74414  def microscopicAreaError (eta : ℝ) (area : ℝ → ℝ) (t : ℝ) : ℝ :=
 74415    (finiteEntropy (X.weights t)-finiteEntropy p)-eta*(area t-area 0)
 74416  
 74417  def microscopicHeatError (rate : ℝ) (heat : ℝ → ℝ) (t : ℝ) : ℝ :=
 74418    heat t-rate/(2*Real.pi)*modularIncrement p (X.weights t)
 74419  
 74420  theorem residual_entropy_decomposition (rate eta : ℝ) (area heat : ℝ → ℝ) (t : ℝ) :
 74421      horizonBalancePrimitive rate eta area heat t=
 74422        microscopicHeatError X rate heat t+
 74423          rate/(2*Real.pi)*diagonalRelativeEntropy (X.weights t) p+
 74424          rate/(2*Real.pi)*microscopicAreaError X eta area t := by
 74425    unfold horizonBalancePrimitive microscopicHeatError microscopicAreaError
 74426    rw [relative_entropy_identity]
 74427    ring
 74428  
 74429  theorem microscopic_residual_coefficient (hp : ∀ i, 0<p i) (rate eta : ℝ) (area heat : ℝ → ℝ)
 74430      (hheat : Tendsto (fun t => microscopicHeatError X rate heat t/t^2) (𝓝[<] 0) (𝓝 0))
 74431      (harea : Tendsto (fun t => microscopicAreaError X eta area t/t^2) (𝓝[<] 0) (𝓝 0)) :
 74432      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0)
 74433        (𝓝 (rate/(2*Real.pi)*(diagonalFisher p (X.tangent 0)/2))) := by
 74434    have hc : Tendsto (fun _ : ℝ => rate/(2*Real.pi)) (𝓝[<] 0) (𝓝 (rate/(2*Real.pi))) :=
 74435      tendsto_const_nhds
 74436    have hl := (hheat.add (hc.mul (relative_entropy_curve_quadratic_limit X hp))).add (hc.mul harea)
 74437    have hf : (fun t => horizonBalancePrimitive rate eta area heat t/t^2)=
 74438        (fun t => microscopicHeatError X rate heat t/t^2+
 74439          rate/(2*Real.pi)*(diagonalRelativeEntropy (X.weights t) p/t^2)+
 74440          rate/(2*Real.pi)*(microscopicAreaError X eta area t/t^2)) := by
 74441      funext t
 74442      rw [residual_entropy_decomposition X rate eta area heat t]
 74443      ring
 74444    simpa only [←hf,zero_add,mul_zero,add_zero] using hl
 74445  
 74446  theorem microscopic_clausius_iff_zero_tangent (hp : ∀ i, 0<p i) (rate eta : ℝ) (hrate : rate≠0)
 74447      (area heat : ℝ → ℝ)
 74448      (hheat : Tendsto (fun t => microscopicHeatError X rate heat t/t^2) (𝓝[<] 0) (𝓝 0))
 74449      (harea : Tendsto (fun t => microscopicAreaError X eta area t/t^2) (𝓝[<] 0) (𝓝 0)) :
 74450      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 74451        X.tangent 0=0 := by
 74452    rw [past_zero_limit_iff _ _ (microscopic_residual_coefficient X hp rate eta area heat hheat harea)]
 74453    constructor
 74454    · intro hh
 74455      have hc : rate/(2*Real.pi)≠0 := div_ne_zero hrate (mul_ne_zero (by norm_num) Real.pi_ne_zero)
 74456      have hf := (mul_eq_zero.mp hh).resolve_left hc
 74457      apply (diagonal_fisher_zero_iff p (X.tangent 0) hp).mp
 74458      linarith
 74459    · intro hq
 74460      rw [(diagonal_fisher_zero_iff p (X.tangent 0) hp).mpr hq]
 74461      simp
 74462  
 74463  theorem quadratic_matching_gives_clausius (p q : ι → ℝ)
 74464      (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) (hp : ∀ i, 0<p i)
 74465      (rate eta : ℝ) (area heat : ℝ → ℝ)
 74466      (hheat : Tendsto (fun t => microscopicHeatError (quadraticStateCurve p q hs hq) rate heat t/t^2)
 74467        (𝓝[<] 0) (𝓝 0))
 74468      (harea : Tendsto (fun t => microscopicAreaError (quadraticStateCurve p q hs hq) eta area t/t^2)
 74469        (𝓝[<] 0) (𝓝 0)) :
 74470      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0) (𝓝 0) := by
 74471    have hh := microscopic_residual_coefficient (quadraticStateCurve p q hs hq) hp rate eta area heat hheat harea
 74472    simpa [quadraticStateCurve,diagonalFisher] using hh
 74473  
 74474  theorem geometric_microscopic_compatibility
 74475      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 74476      (T : TensorField4) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 74477      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74478      (x v : Coordinate4) (P : EquilibriumScreenData U g Gamma x v)
 74479      (ht : ∀ i j a, Gamma x i a j=Gamma x j a i)
 74480      (hp : ∀ i, 0<p i) (rate eta : ℝ) (hrate : rate≠0)
 74481      (hheat : Tendsto (fun t => microscopicHeatError X rate
 74482        (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0))
 74483      (harea : Tendsto (fun t => microscopicAreaError X eta
 74484        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 74485      eta*tensorQuad (coordinateRicci Gamma x) v=
 74486        2*Real.pi*tensorQuad (T x) v+diagonalFisher p (X.tangent 0) := by
 74487    have hm := microscopic_residual_coefficient X hp rate eta
 74488      (inducedArea g P.curve P.screen.vectors) (constructedHeat P T rate hU hg hT) hheat harea
 74489    have hgq := screen_clausius_coefficient P T rate eta hU hg hG hT ht
 74490      (screenHeatExtension P T rate hU hg hT)
 74491    have he := tendsto_nhds_unique hgq hm
 74492    unfold clausiusCoefficient at he
 74493    have hc : rate/(2*Real.pi)*(diagonalFisher p (X.tangent 0)/2)=
 74494        rate/2*(diagonalFisher p (X.tangent 0)/(2*Real.pi)) := by ring
 74495    rw [hc] at he
 74496    have hh := mul_left_cancel₀ (div_ne_zero hrate (by norm_num : (2:ℝ)≠0)) he
 74497    field_simp [Real.pi_ne_zero] at hh
 74498    nlinarith only [hh]
 74499  
 74500  #print axioms residual_entropy_decomposition
 74501  #print axioms microscopic_residual_coefficient
 74502  #print axioms microscopic_clausius_iff_zero_tangent
 74503  #print axioms quadratic_matching_gives_clausius
 74504  #print axioms geometric_microscopic_compatibility
 74505  end
 74506  end ChatgptAudit.Micro021
 74507  ''',
 74508      "TGLExt/MicroscopicEinsteinBridge.lean":
 74509  r'''-- ---------------------------------------------------------------------
 74510  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74511  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74512  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74513  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74514  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74515  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74516  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74517  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74518  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
````
