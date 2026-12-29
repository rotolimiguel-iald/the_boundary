<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 60 de 484 · reading edition, part 60 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 75.848 a 77.131 do um.py; bytes [4262974, 4333958) da fonte (o original exato desta faixa: `curl -L -r 4262974-4333957 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0059.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0061.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0060.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 75848  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75849  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75850  -- ---------------------------------------------------------------------
 75851  import TGLExt.UnitaryClausiusBridge
 75852  
 75853  set_option autoImplicit false
 75854  set_option maxHeartbeats 7000000
 75855  namespace ChatgptAudit.Unitary022
 75856  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.Flow019 ChatgptAudit.Flow020
 75857  open scoped ContDiff Matrix.Norms.Elementwise
 75858  noncomputable section
 75859  
 75860  theorem transfer_coefficient_expanded (a b u v : ℝ) (h : a^2+b^2=1) :
 75861      transferCoefficient a b u v=b^2*(v^2-u^2)+2*a*b*u*v := by
 75862    unfold transferCoefficient
 75863    linear_combination u^2*h
 75864  
 75865  theorem control_initial_normalized : ((3:ℝ)/5)^2+((4:ℝ)/5)^2=1 := by norm_num
 75866  theorem positive_axis_normalized : (0:ℝ)^2+1^2=1 := by norm_num
 75867  theorem negative_axis_normalized : ((-3:ℝ)/5)^2+((4:ℝ)/5)^2=1 := by norm_num
 75868  
 75869  theorem positive_control_transfer : transferCoefficient 0 1 (3/5) (4/5)=7/25 := by
 75870    norm_num [transferCoefficient]
 75871  
 75872  theorem negative_control_transfer : transferCoefficient (-3/5) (4/5) (3/5) (4/5)= -176/625 := by
 75873    norm_num [transferCoefficient]
 75874  
 75875  theorem control_log_positive : 0<Real.log ((16:ℝ)/9) :=
 75876    Real.log_pos (by norm_num)
 75877  
 75878  theorem positive_control_response :
 75879      unitaryResponse 0 1 1 (3/5) (4/5)=7/25*Real.log (16/9) := by
 75880    norm_num [unitaryResponse,positive_control_transfer]
 75881  
 75882  theorem negative_control_response :
 75883      unitaryResponse (-3/5) (4/5) 1 (3/5) (4/5)= -176/625*Real.log (16/9) := by
 75884    norm_num [unitaryResponse,transferCoefficient]
 75885  
 75886  theorem positive_control_response_strict : 0<unitaryResponse 0 1 1 (3/5) (4/5) := by
 75887    rw [positive_control_response]
 75888    exact mul_pos (by norm_num) control_log_positive
 75889  
 75890  theorem negative_control_response_strict : unitaryResponse (-3/5) (4/5) 1 (3/5) (4/5)<0 := by
 75891    rw [negative_control_response]
 75892    exact mul_neg_of_neg_of_pos (by norm_num) control_log_positive
 75893  
 75894  theorem positive_control_entropy_limit :
 75895      Tendsto (fun t => (finiteEntropy (pairWeights 0 1 1 (3/5) (4/5) t)-
 75896        finiteEntropy (baseWeights (3/5) (4/5)))/t^2) (𝓝[<] (0:ℝ)) (𝓝 (7/25*Real.log (16/9))) := by
 75897    simpa only [positive_control_response] using
 75898      unitary_entropy_quadratic_limit 0 1 1 (3/5) (4/5) control_initial_normalized
 75899        (by norm_num) (by norm_num)
 75900  
 75901  theorem negative_control_entropy_limit :
 75902      Tendsto (fun t => (finiteEntropy (pairWeights (-3/5) (4/5) 1 (3/5) (4/5) t)-
 75903        finiteEntropy (baseWeights (3/5) (4/5)))/t^2) (𝓝[<] (0:ℝ)) (𝓝 (-176/625*Real.log (16/9))) := by
 75904    simpa only [negative_control_response] using
 75905      unitary_entropy_quadratic_limit (-3/5) (4/5) 1 (3/5) (4/5) control_initial_normalized
 75906        (by norm_num) (by norm_num)
 75907  
 75908  theorem negative_control_required_matter_positive :
 75909      0< -unitaryResponse (-3/5) (4/5) 1 (3/5) (4/5)/Real.pi :=
 75910    div_pos (neg_pos.mpr negative_control_response_strict) Real.pi_pos
 75911  
 75912  theorem diagonal_axis_stationary (frequency u v t : ℝ) :
 75913      pairWeights 1 0 frequency u v t=baseWeights u v := by
 75914    simp [pairWeights,baseWeights,transferCoefficient]
 75915  
 75916  theorem tracial_reference_response_zero (a b frequency u : ℝ) (hu : 0<u) :
 75917      unitaryResponse a b frequency u u=0 := by
 75918    simp [unitaryResponse,div_self (pow_ne_zero 2 (ne_of_gt hu))]
 75919  
 75920  def flatUnitaryVacuumMatching : UnitaryScreenMatching flatConstructedScreen (fun _ => 0)
 75921      1 (2*Real.pi) isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 75922      (fun _ _ => differentiableOn_const _) where
 75923    axis_a := 1
 75924    axis_b := 0
 75925    frequency := 1
 75926    initial_u := 3/5
 75927    initial_v := 4/5
 75928    axis_normalized := by norm_num
 75929    initial_normalized := control_initial_normalized
 75930    positive_u := by norm_num
 75931    positive_v := by norm_num
 75932    heat_matching := by
 75933      let Q := constructedHeat flatConstructedScreen (fun _ => 0) 1 isOpen_univ
 75934        (frame_metric_smooth univ flatSolder flat_solder_smooth) (fun _ _ => differentiableOn_const _)
 75935      have hQ : Tendsto (fun t => Q t/t^2) (𝓝[<] 0) (𝓝 0) := by
 75936        simpa [Q,tensorQuad] using constructed_heat_quadratic_limit flatConstructedScreen (fun _ => 0)
 75937          1 isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 75938          (fun _ _ => differentiableOn_const _)
 75939      change Tendsto (fun t => microscopicHeatError
 75940        (unitaryStateCurve 1 0 1 (3/5) (4/5) control_initial_normalized) 1 Q t/t^2) _ _
 75941      simpa only [microscopicHeatError,unitaryStateCurve,diagonal_axis_stationary,
 75942        modularIncrement,sub_self,zero_mul,mul_zero,Finset.sum_const_zero,sub_zero] using hQ
 75943    area_matching := by
 75944      let A := inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 75945        flatConstructedScreen.screen.vectors
 75946      have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 75947        rw [flat_connection_zero]
 75948        exact fun _ _ _ => contDiffOn_const
 75949      have ht : ∀ i j a, (frameLeviCivita flatSolder flatSolder) 0 i a j=
 75950          (frameLeviCivita flatSolder flatSolder) 0 j a i := by
 75951        simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 75952      have hA0 : A 0=1 :=
 75953        ChatgptAudit.Flow019.equilibrium_screen_area_initial _ _ _ _ _ flatConstructedScreen
 75954      have hA : Tendsto (fun t => (A t-A 0)/t^2) (𝓝[<] 0) (𝓝 0) := by
 75955        rw [hA0]
 75956        have hh := screen_area_quadratic_limit univ isOpen_univ (frameMetricField flatSolder)
 75957          (frameLeviCivita flatSolder flatSolder) (frame_metric_smooth univ flatSolder flat_solder_smooth)
 75958          hG 0 horizonControlDirection flatConstructedScreen ht
 75959        simpa only [flat_ricci_zero,tensorQuad,Matrix.zero_mulVec,dotProduct_zero,neg_zero,zero_div] using hh
 75960      change Tendsto (fun t => microscopicAreaError
 75961        (unitaryStateCurve 1 0 1 (3/5) (4/5) control_initial_normalized) (2*Real.pi) A t/t^2) _ _
 75962      have he : (fun t => microscopicAreaError
 75963        (unitaryStateCurve 1 0 1 (3/5) (4/5) control_initial_normalized) (2*Real.pi) A t/t^2)=
 75964          (fun t => -(2*Real.pi)*((A t-A 0)/t^2)) := by
 75965        funext t
 75966        dsimp only [microscopicAreaError,unitaryStateCurve]
 75967        rw [diagonal_axis_stationary]
 75968        ring
 75969      rw [he]
 75970      simpa only [mul_zero] using hA.const_mul (-(2*Real.pi))
 75971  
 75972  theorem flat_incompatible_matter_has_no_unitary_matching :
 75973      ¬Nonempty (UnitaryScreenMatching flatConstructedScreen controlMatter 1 (2*Real.pi)
 75974        isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth) control_matter_differentiable) := by
 75975    rintro ⟨M⟩
 75976    have hh := unitary_screen_matching_produces_clausius flatConstructedScreen controlMatter 1 (2*Real.pi)
 75977      isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth) control_matter_differentiable M
 75978    exact flat_nonzero_matter_not_clausius hh
 75979  
 75980  #print axioms flatUnitaryVacuumMatching
 75981  #print axioms flat_incompatible_matter_has_no_unitary_matching
 75982  
 75983  #print axioms transfer_coefficient_expanded
 75984  #print axioms control_initial_normalized
 75985  #print axioms positive_axis_normalized
 75986  #print axioms negative_axis_normalized
 75987  #print axioms positive_control_transfer
 75988  #print axioms negative_control_transfer
 75989  #print axioms control_log_positive
 75990  #print axioms positive_control_response
 75991  #print axioms negative_control_response
 75992  #print axioms positive_control_response_strict
 75993  #print axioms negative_control_response_strict
 75994  #print axioms positive_control_entropy_limit
 75995  #print axioms negative_control_entropy_limit
 75996  #print axioms negative_control_required_matter_positive
 75997  #print axioms diagonal_axis_stationary
 75998  #print axioms tracial_reference_response_zero
 75999  end
 76000  end ChatgptAudit.Unitary022
 76001  ''',
 76002      "TGLExt/CoherentEinsteinBridge.lean":
 76003  r'''-- ---------------------------------------------------------------------
 76004  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76005  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76006  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76007  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76008  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76009  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76010  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76011  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76012  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76013  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76014  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76015  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76016  -- ---------------------------------------------------------------------
 76017  import TGLExt.CoherentHeatMatching
 76018  
 76019  set_option autoImplicit false
 76020  set_option maxHeartbeats 9000000
 76021  namespace ChatgptAudit.Coherent023
 76022  open Matrix Filter Topology Set ChatgptAudit.Unitary022 ChatgptAudit.Micro021
 76023    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 76024  open scoped ContDiff Matrix.Norms.Elementwise
 76025  noncomputable section
 76026  
 76027  def frameCovectorStress (A B : TensorField4) (w : CovectorField4) (coupling : ℝ) : TensorField4 :=
 76028    covectorStressField (frameMetricField A) (inverseFrameMetricField B) w coupling
 76029  
 76030  theorem frame_covector_stress_smooth (U : Set Coordinate4) (A B : TensorField4)
 76031      (w : CovectorField4) (coupling : ℝ)
 76032      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w) :
 76033      SmoothMatrixOn U (frameCovectorStress A B w coupling) :=
 76034    covector_stress_field_smooth U _ _ w coupling
 76035      (frame_metric_smooth U A hA) (inverse_frame_metric_smooth U B hB) hw
 76036  
 76037  theorem frame_covector_stress_conserved (U : Set Coordinate4) (hU : IsOpen U)
 76038      (A B : TensorField4) (w : CovectorField4) (coupling : ℝ)
 76039      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 76040      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w)
 76041      (hclosed : ClosedCovectorOn U w)
 76042      (hwave : CovectorWaveOn U (inverseFrameMetricField B) (frameLeviCivita A B) w) :
 76043      ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField B) (frameLeviCivita A B)
 76044        (frameCovectorStress A B w coupling) x j=0 := by
 76045    have hl : ∀ x∈U, inverseFrameMetricField B x*frameMetricField A x=1 :=
 76046      fun x hx => inverse_frame_metric_left A B x (hAB x hx) (hBA x hx)
 76047    have hr : ∀ x∈U, frameMetricField A x*inverseFrameMetricField B x=1 :=
 76048      fun x hx => inverse_frame_metric_right A B x (hAB x hx) (hBA x hx)
 76049    have hs : ∀ x∈U, (frameMetricField A x)ᵀ=frameMetricField A x :=
 76050      fun x _ => frame_metric_symmetric A x
 76051    exact covector_stress_conserved_on U hU _ _ _ w coupling
 76052      (frame_metric_smooth U A hA) (inverse_frame_metric_smooth U B hB) hw
 76053      (levi_civita_field_metric_compatible U hU _ _ hs hl hr) hs hl hr
 76054      (levi_civita_field_torsion_free U hU _ _ hs) hclosed hwave
 76055  
 76056  theorem coherent_heat_matching_determines_null
 76057      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 76058      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4) (w : CovectorField4)
 76059      (a b u v rate : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) (hrate : rate≠0)
 76060      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 76061      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 76062      (hheat : Tendsto (fun t => microscopicHeatError (coherentStateCurve a b u v hs w x direction)
 76063        rate (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 76064      tensorQuad (T x) direction=coherentCoupling a b u v*(covectorRead (w x) direction)^2 := by
 76065    have hh := unitary_heat_matching_requires_matter P T hU hg hT a b
 76066      (covectorRead (w x) direction) u v rate hs hu hv hrate hheat
 76067    rw [hh,response_coupling_identity a b (covectorRead (w x) direction) u v]
 76068    field_simp [Real.pi_ne_zero]
 76069  
 76070  theorem frame_covector_source_unique (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 76071      (A B T : TensorField4) (w : CovectorField4) (coupling : ℝ)
 76072      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 76073      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w)
 76074      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U) (hsT : ∀ x∈U, (T x)ᵀ=T x)
 76075      (hclosed : ClosedCovectorOn U w)
 76076      (hwave : CovectorWaveOn U (inverseFrameMetricField B) (frameLeviCivita A B) w)
 76077      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField B) (frameLeviCivita A B) T x j=0)
 76078      (hn : ∀ x∈U, ∀ d, tensorQuad (frameMetricField A x) d=0 →
 76079        tensorQuad (T x) d=coupling*(covectorRead (w x) d)^2) :
 76080      ∃ c : ℝ, ∀ x∈U, T x+c • frameMetricField A x=frameCovectorStress A B w coupling x := by
 76081    let S := frameCovectorStress A B w coupling
 76082    have hS := frame_covector_stress_smooth U A B w coupling hA hB hw
 76083    have hds : ∀ i j, DifferentiableOn ℝ (fun y => S y i j) U :=
 76084      fun i j => (hS i j).differentiableOn (by simp)
 76085    have hsS : ∀ x∈U, (S x)ᵀ=S x :=
 76086      fun x _ => covector_stress_symmetric _ _ _ _ (frame_metric_symmetric A x)
 76087    have hnull : ∀ x∈U, ∀ d, tensorQuad (frameMetricField A x) d=0 →
 76088        tensorQuad (T x-(1:ℝ) • S x) d=0 := by
 76089      intro x hx d hd
 76090      rw [tensorQuad_sub_smul,hn x hx d hd]
 76091      have hh : tensorQuad (S x) d=coupling*(covectorRead (w x) d)^2 :=
 76092        covector_stress_null _ _ _ _ _ hd
 76093      rw [hh,one_mul,sub_self]
 76094    obtain ⟨c,hc⟩ := conserved_null_balance_has_constant_term U hU hconn A B T S 1 hAB hBA
 76095      (fun i j => (hA i j).differentiableOn (by simp))
 76096      (fun i j => (hB i j).differentiableOn (by simp)) hT hds hsT hsS hnull hdT
 76097      (frame_covector_stress_conserved U hU A B w coupling hAB hBA hA hB hw hclosed hwave)
 76098    exact ⟨c,fun x hx => by simpa only [one_smul] using hc x hx⟩
 76099  
 76100  theorem einstein_from_coherent_area_matching
 76101      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 76102      (A B : TensorField4) (w : CovectorField4) (a b u v rate eta : ℝ)
 76103      (haxis : a^2+b^2=1) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v)
 76104      (hrate : rate≠0) (heta : eta≠0)
 76105      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 76106      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w)
 76107      (hclosed : ClosedCovectorOn U w)
 76108      (hwave : CovectorWaveOn U (inverseFrameMetricField B) (frameLeviCivita A B) w)
 76109      (harea : ∀ x (hx : x∈U) direction (hd : direction≠0)
 76110        (hn : tensorQuad (frameMetricField A x) direction=0),
 76111        let P := localEquilibriumScreen U hU A B hAB hBA hA hB x direction hx hd hn
 76112        Tendsto (fun t => microscopicAreaError (coherentStateCurve a b u v hs w x direction) eta
 76113          (inducedArea (frameMetricField A) P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 76114      ∃ cosmological : ℝ, ∀ x∈U,
 76115        frameEinsteinTensor A B x+cosmological • frameMetricField A x=
 76116          (2*Real.pi/eta) • frameCovectorStress A B w (coherentCoupling a b u v) x := by
 76117    let T := frameCovectorStress A B w (coherentCoupling a b u v)
 76118    have hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U :=
 76119      covector_stress_field_differentiable U _ _ w _ (frame_metric_smooth U A hA)
 76120        (inverse_frame_metric_smooth U B hB) hw
 76121    have hsT : ∀ x∈U, (T x)ᵀ=T x :=
 76122      fun x _ => covector_stress_symmetric _ _ _ _ (frame_metric_symmetric A x)
 76123    apply einstein_from_unitary_microscopic_matching U hU hconn A B T rate eta hrate heta
 76124      hAB hBA hA hB hT hsT
 76125      (frame_covector_stress_conserved U hU A B w _ hAB hBA hA hB hw hclosed hwave)
 76126    intro x hx direction hd hn
 76127    exact ⟨coherentScreenMatching
 76128      (localEquilibriumScreen U hU A B hAB hBA hA hB x direction hx hd hn)
 76129      (inverseFrameMetricField B) w a b u v rate eta haxis hs hu hv hU
 76130      (frame_metric_smooth U A hA) hT hn (harea x hx direction hd hn)⟩
 76131  
 76132  #print axioms frame_covector_stress_smooth
 76133  #print axioms frame_covector_stress_conserved
 76134  #print axioms coherent_heat_matching_determines_null
 76135  #print axioms frame_covector_source_unique
 76136  #print axioms einstein_from_coherent_area_matching
 76137  end
 76138  end ChatgptAudit.Coherent023
 76139  ''',
 76140      "TGLExt/CoherentHeatMatching.lean":
 76141  r'''-- ---------------------------------------------------------------------
 76142  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76143  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76144  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76145  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76146  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76147  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76148  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76149  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76150  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76151  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76152  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76153  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76154  -- ---------------------------------------------------------------------
 76155  import TGLExt.ScalarStressConservation
 76156  
 76157  set_option autoImplicit false
 76158  set_option maxHeartbeats 9000000
 76159  namespace ChatgptAudit.Coherent023
 76160  open Matrix Filter Topology Set ChatgptAudit.Unitary022 ChatgptAudit.Micro021
 76161    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 76162  open scoped ContDiff Matrix.Norms.Elementwise
 76163  noncomputable section
 76164  
 76165  def coherentStateCurve (a b u v : ℝ) (hs : u^2+v^2=1)
 76166      (w : CovectorField4) (x direction : Coordinate4) : DiagonalStateCurve (baseWeights u v) :=
 76167    unitaryStateCurve a b (covectorRead (w x) direction) u v hs
 76168  
 76169  theorem covector_stress_field_differentiable (U : Set Coordinate4) (g gInv : TensorField4)
 76170      (w : CovectorField4) (coupling : ℝ) (hg : SmoothMatrixOn U g)
 76171      (hgi : SmoothMatrixOn U gInv) (hw : SmoothVectorOn U w) :
 76172      ∀ i j, DifferentiableOn ℝ (fun y => covectorStressField g gInv w coupling y i j) U :=
 76173    fun i j => ((covector_stress_field_smooth U g gInv w coupling hg hgi hw) i j).differentiableOn (by simp)
 76174  
 76175  theorem coherent_heat_matching
 76176      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 76177      (P : EquilibriumScreenData U g Gamma x direction) (gInv : TensorField4) (w : CovectorField4)
 76178      (a b u v rate : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v)
 76179      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 76180      (hT : ∀ i j, DifferentiableOn ℝ
 76181        (fun y => covectorStressField g gInv w (coherentCoupling a b u v) y i j) U)
 76182      (hn : tensorQuad (g x) direction=0) :
 76183      Tendsto (fun t => microscopicHeatError (coherentStateCurve a b u v hs w x direction) rate
 76184        (constructedHeat P (covectorStressField g gInv w (coherentCoupling a b u v)) rate hU hg hT) t/t^2)
 76185        (𝓝[<] 0) (𝓝 0) := by
 76186    let T := covectorStressField g gInv w (coherentCoupling a b u v)
 76187    have he : unitaryResponse a b (covectorRead (w x) direction) u v=
 76188        -Real.pi*tensorQuad (T x) direction :=
 76189      response_equals_negative_null_stress a b u v (g x) (gInv x) (w x) direction hn
 76190    have hl := unitary_heat_error_limit a b (covectorRead (w x) direction) u v rate hs hu hv
 76191      (constructedHeat P T rate hU hg hT) (-rate*tensorQuad (T x) direction/2)
 76192      (constructed_heat_quadratic_limit P T rate hU hg hT)
 76193    rw [he] at hl
 76194    have hz : -rate*tensorQuad (T x) direction/2-
 76195        rate/(2*Real.pi)*(-Real.pi*tensorQuad (T x) direction)=0 := by
 76196      field_simp [Real.pi_ne_zero]
 76197      ring
 76198    rw [hz] at hl
 76199    exact hl
 76200  
 76201  theorem coherent_area_error_limit
 76202      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 76203      (P : EquilibriumScreenData U g Gamma x direction) (w : CovectorField4)
 76204      (a b u v eta : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v)
 76205      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 76206      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) :
 76207      Tendsto (fun t => microscopicAreaError (coherentStateCurve a b u v hs w x direction) eta
 76208        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0)
 76209        (𝓝 (unitaryResponse a b (covectorRead (w x) direction) u v+
 76210          eta*tensorQuad (coordinateRicci Gamma x) direction/2)) := by
 76211    let X := coherentStateCurve a b u v hs w x direction
 76212    let A := inducedArea g P.curve P.screen.vectors
 76213    have hS : Tendsto (fun t => (finiteEntropy (X.weights t)-finiteEntropy (baseWeights u v))/t^2)
 76214        (𝓝[<] 0) (𝓝 (unitaryResponse a b (covectorRead (w x) direction) u v)) :=
 76215      unitary_entropy_quadratic_limit a b (covectorRead (w x) direction) u v hs hu hv
 76216    have hA0 : A 0=1 := equilibrium_screen_area_initial _ _ _ _ _ P
 76217    have hA : Tendsto (fun t => (A t-A 0)/t^2) (𝓝[<] 0)
 76218        (𝓝 (-tensorQuad (coordinateRicci Gamma x) direction/2)) := by
 76219      rw [hA0]
 76220      exact screen_area_quadratic_limit U hU g Gamma hg hG x direction P ht
 76221    have hl := hS.sub (hA.const_mul eta)
 76222    have he : (fun t => microscopicAreaError X eta A t/t^2)=
 76223        (fun t => (finiteEntropy (X.weights t)-finiteEntropy (baseWeights u v))/t^2-
 76224          eta*((A t-A 0)/t^2)) := by
 76225      funext t
 76226      unfold microscopicAreaError
 76227      ring
 76228    change Tendsto (fun t => microscopicAreaError X eta A t/t^2) _ _
 76229    rw [he]
 76230    have hc : unitaryResponse a b (covectorRead (w x) direction) u v-
 76231        eta*(-tensorQuad (coordinateRicci Gamma x) direction/2)=
 76232        unitaryResponse a b (covectorRead (w x) direction) u v+
 76233          eta*tensorQuad (coordinateRicci Gamma x) direction/2 := by ring
 76234    rw [hc] at hl
 76235    exact hl
 76236  
 76237  theorem coherent_area_matching_iff_ricci
 76238      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 76239      (P : EquilibriumScreenData U g Gamma x direction) (gInv : TensorField4) (w : CovectorField4)
 76240      (a b u v eta : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v)
 76241      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 76242      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) (hn : tensorQuad (g x) direction=0) :
 76243      Tendsto (fun t => microscopicAreaError (coherentStateCurve a b u v hs w x direction) eta
 76244        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 76245      eta*tensorQuad (coordinateRicci Gamma x) direction=
 76246        2*Real.pi*tensorQuad (covectorStressField g gInv w (coherentCoupling a b u v) x) direction := by
 76247    rw [past_zero_limit_iff _ _ (coherent_area_error_limit P w a b u v eta hs hu hv hU hg hG ht),
 76248      response_equals_negative_null_stress a b u v (g x) (gInv x) (w x) direction hn]
 76249    change -Real.pi*tensorQuad (covectorStressField g gInv w (coherentCoupling a b u v) x) direction+
 76250      eta*tensorQuad (coordinateRicci Gamma x) direction/2=0 ↔ _
 76251    constructor <;> intro hh <;> nlinarith only [hh]
 76252  
 76253  def coherentScreenMatching
 76254      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 76255      (P : EquilibriumScreenData U g Gamma x direction) (gInv : TensorField4) (w : CovectorField4)
 76256      (a b u v rate eta : ℝ) (haxis : a^2+b^2=1) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v)
 76257      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 76258      (hT : ∀ i j, DifferentiableOn ℝ
 76259        (fun y => covectorStressField g gInv w (coherentCoupling a b u v) y i j) U)
 76260      (hn : tensorQuad (g x) direction=0)
 76261      (harea : Tendsto (fun t => microscopicAreaError (coherentStateCurve a b u v hs w x direction) eta
 76262        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 76263      UnitaryScreenMatching P (covectorStressField g gInv w (coherentCoupling a b u v)) rate eta hU hg hT where
 76264    axis_a := a
 76265    axis_b := b
 76266    frequency := covectorRead (w x) direction
 76267    initial_u := u
 76268    initial_v := v
 76269    axis_normalized := haxis
 76270    initial_normalized := hs
 76271    positive_u := hu
 76272    positive_v := hv
 76273    heat_matching := coherent_heat_matching P gInv w a b u v rate hs hu hv hU hg hT hn
 76274    area_matching := harea
 76275  
 76276  #print axioms covector_stress_field_differentiable
 76277  #print axioms coherent_heat_matching
 76278  #print axioms coherent_area_error_limit
 76279  #print axioms coherent_area_matching_iff_ricci
 76280  #print axioms coherentScreenMatching
 76281  end
 76282  end ChatgptAudit.Coherent023
 76283  ''',
 76284      "TGLExt/CoherentMatterControls.lean":
 76285  r'''-- ---------------------------------------------------------------------
 76286  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76287  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76288  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76289  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76290  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76291  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76292  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76293  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76294  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76295  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76296  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76297  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76298  -- ---------------------------------------------------------------------
 76299  import TGLExt.CoherentEinsteinBridge
 76300  
 76301  set_option autoImplicit false
 76302  set_option maxHeartbeats 12000000
 76303  namespace ChatgptAudit.Coherent023
 76304  open Matrix Filter Topology Set TGLExt ChatgptAudit.Unitary022 ChatgptAudit.Micro021
 76305    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Screen014
 76306  open scoped ContDiff Matrix.Norms.Elementwise
 76307  noncomputable section
 76308  
 76309  def timeCovector : Coordinate4 := ![1,0,0,0]
 76310  def constantTimeCovector (_x : Coordinate4) : Coordinate4 := timeCovector
 76311  def growingTimeCovector (x : Coordinate4) : Coordinate4 := x 0 • timeCovector
 76312  def growingPotential (x : Coordinate4) : ℝ := (x 0)^2/2
 76313  def positiveControlCoupling : ℝ := coherentCoupling (-3/5) (4/5) (3/5) (4/5)
 76314  def coherentFlatMatter : TensorField4 :=
 76315    frameCovectorStress flatSolder flatSolder constantTimeCovector positiveControlCoupling
 76316  
 76317  theorem coordinate_partial_coordinate (x : Coordinate4) (i j : Fin 4) :
 76318      coordinatePartial (fun y : Coordinate4 => y j) x i=if i=j then 1 else 0 := by
 76319    unfold coordinatePartial
 76320    rw [(hasFDerivAt_apply j x).fderiv]
 76321    simp [Pi.single_apply,eq_comm]
 76322  
 76323  theorem constant_time_smooth : SmoothVectorOn univ constantTimeCovector :=
 76324    fun _ => contDiffOn_const
 76325  
 76326  theorem constant_time_closed : ClosedCovectorOn univ constantTimeCovector := by
 76327    intro x _ i j
 76328    simp [constantTimeCovector,coordinatePartial]
 76329  
 76330  theorem constant_time_wave : CovectorWaveOn univ (inverseFrameMetricField flatSolder)
 76331      (frameLeviCivita flatSolder flatSolder) constantTimeCovector := by
 76332    intro x _
 76333    simp [covectorDivergence,covectorDerivative,vectorPartial,constantTimeCovector,
 76334      coordinatePartial,flat_connection_zero]
 76335  
 76336  theorem growing_time_smooth : SmoothVectorOn univ growingTimeCovector := by
 76337    intro j
 76338    change ContDiffOn ℝ ∞ (fun x : Coordinate4 => x 0*timeCovector j) univ
 76339    fun_prop
 76340  
 76341  theorem growing_time_partial (x : Coordinate4) (i j : Fin 4) :
 76342      coordinatePartial (fun y => growingTimeCovector y j) x i=timeCovector i*timeCovector j := by
 76343    change coordinatePartial (fun y : Coordinate4 => y 0*timeCovector j) x i=_
 76344    rw [coordinatePartial_mul _ _ x (by fun_prop) (differentiableAt_const _) i,
 76345      coordinate_partial_coordinate]
 76346    fin_cases i <;> simp [coordinatePartial,timeCovector]
 76347  
 76348  theorem growing_potential_covector : potentialCovector growingPotential=growingTimeCovector := by
 76349    funext x i
 76350    change coordinatePartial (fun y : Coordinate4 => (y 0)^2/2) x i=x 0*timeCovector i
 76351    rw [coordinate_partial_half _ x (by fun_prop) i]
 76352    have he : (fun y : Coordinate4 => (y 0)^2)=(fun y : Coordinate4 => y 0*y 0) := by
 76353      funext y
 76354      ring
 76355    rw [he,coordinatePartial_mul _ _ x (by fun_prop) (by fun_prop) i,
 76356      coordinate_partial_coordinate]
 76357    fin_cases i <;> simp [timeCovector]
 76358  
 76359  theorem growing_time_closed : ClosedCovectorOn univ growingTimeCovector := by
 76360    intro x _ i j
 76361    rw [growing_time_partial,growing_time_partial,mul_comm]
 76362  
 76363  theorem growing_time_covariant (x : Coordinate4) (i j : Fin 4) :
 76364      covectorDerivative (frameLeviCivita flatSolder flatSolder) growingTimeCovector x i j=
 76365        timeCovector i*timeCovector j := by
 76366    simp only [covectorDerivative,flat_connection_zero,Matrix.transpose_zero,Matrix.zero_mulVec,
 76367      sub_zero,vectorPartial,growing_time_partial]
 76368  
 76369  theorem growing_time_divergence (x : Coordinate4) :
 76370      covectorDivergence (inverseFrameMetricField flatSolder)
 76371        (frameLeviCivita flatSolder flatSolder) growingTimeCovector x=1 := by
 76372    norm_num [covectorDivergence,growing_time_covariant,inverseFrameMetricField,flatSolder,
 76373      eta4,timeCovector,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 76374  
 76375  theorem growing_time_stress_divergence (coupling : ℝ) (x : Coordinate4) (j : Fin 4) :
 76376      tensorFieldDivergence (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder)
 76377        (frameCovectorStress flatSolder flatSolder growingTimeCovector coupling) x j=
 76378          coupling*x 0*timeCovector j := by
 76379    have hm : ∀ i, covariantTensorJet (frameMetricField flatSolder x)
 76380        (tensorFieldJet (frameMetricField flatSolder) x) (frameLeviCivita flatSolder flatSolder x) i=0 := by
 76381      intro i
 76382      ext a b
 76383      simp [covariantTensorJet,tensorFieldJet,coordinatePartial,flat_connection_zero,
 76384        frameMetricField,flatSolder]
 76385    have hd : ∀ i, tensorFieldJet (inverseFrameMetricField flatSolder) x i=
 76386        -(frameLeviCivita flatSolder flatSolder) x i*inverseFrameMetricField flatSolder x-
 76387          inverseFrameMetricField flatSolder x*((frameLeviCivita flatSolder flatSolder) x i)ᵀ := by
 76388      intro i
 76389      ext a b
 76390      simp [tensorFieldJet,coordinatePartial,inverseFrameMetricField,flatSolder,flat_connection_zero]
 76391    have hW : ∀ i k, covectorDerivative (frameLeviCivita flatSolder flatSolder) growingTimeCovector x i k=
 76392        covectorDerivative (frameLeviCivita flatSolder flatSolder) growingTimeCovector x k i := by
 76393      intro i k
 76394      rw [growing_time_covariant,growing_time_covariant,mul_comm]
 76395    have hh := covector_stress_divergence_closed (frameMetricField flatSolder)
 76396      (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder) growingTimeCovector coupling x
 76397      (smooth_matrix_differentiableAt univ isOpen_univ _
 76398        (frame_metric_smooth univ flatSolder flat_solder_smooth) x (mem_univ _))
 76399      (smooth_matrix_differentiableAt univ isOpen_univ _
 76400        (inverse_frame_metric_smooth univ flatSolder flat_solder_smooth) x (mem_univ _))
 76401      (smooth_vector_differentiableAt univ isOpen_univ _ growing_time_smooth x (mem_univ _))
 76402      (inverse_frame_metric_left flatSolder flatSolder x
 76403        (flat_solder_inverse x (mem_univ _)) (flat_solder_inverse x (mem_univ _)))
 76404      (by simp [inverseFrameMetricField,flatSolder,eta4_symm]) hm hd hW j
 76405    rw [growing_time_divergence,one_mul] at hh
 76406    simpa only [frameCovectorStress,growingTimeCovector,Pi.smul_apply,smul_eq_mul,mul_assoc] using hh
 76407  
 76408  theorem growing_time_not_conserved :
 76409      tensorFieldDivergence (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder)
 76410        (frameCovectorStress flatSolder flatSolder growingTimeCovector positiveControlCoupling)
 76411        timeCovector 0≠0 := by
 76412    rw [growing_time_stress_divergence]
 76413    simpa only [positiveControlCoupling,timeCovector,Matrix.cons_val_zero,mul_one] using
 76414      ne_of_gt coherent_negative_control_coupling_positive
 76415  
 76416  theorem coherent_flat_matter_smooth : SmoothMatrixOn univ coherentFlatMatter :=
 76417    frame_covector_stress_smooth univ flatSolder flatSolder constantTimeCovector positiveControlCoupling
 76418      flat_solder_smooth flat_solder_smooth constant_time_smooth
 76419  
 76420  theorem coherent_flat_matter_conserved : ∀ x∈(univ : Set Coordinate4), ∀ j,
 76421      tensorFieldDivergence (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder)
 76422        coherentFlatMatter x j=0 :=
 76423    frame_covector_stress_conserved univ isOpen_univ flatSolder flatSolder constantTimeCovector
 76424      positiveControlCoupling flat_solder_inverse flat_solder_inverse flat_solder_smooth
 76425      flat_solder_smooth constant_time_smooth constant_time_closed constant_time_wave
 76426  
 76427  theorem coherent_flat_matter_matrix (x : Coordinate4) :
 76428      coherentFlatMatter x=(positiveControlCoupling/2) • (1 : Tensor4) := by
 76429    ext i j
 76430    fin_cases i <;> fin_cases j <;>
 76431      norm_num [coherentFlatMatter,frameCovectorStress,covectorStressField,covectorStress,
 76432        frameMetricField,inverseFrameMetricField,flatSolder,constantTimeCovector,timeCovector,
 76433        tensorQuad,Matrix.mulVec,dotProduct,Fin.sum_univ_four,eta4,Matrix.vecMulVec,
 76434        Matrix.cons_val_two,Matrix.cons_val_three] <;> ring
 76435  
 76436  theorem coherent_flat_null_value :
 76437      tensorQuad (coherentFlatMatter 0) horizonControlDirection=positiveControlCoupling := by
 76438    change tensorQuad (covectorStress _ _ _ _) horizonControlDirection=_
 76439    rw [covector_stress_null _ _ _ _ _ flat_control_null]
 76440    norm_num [covectorRead,constantTimeCovector,timeCovector,horizonControlDirection,dotProduct,Fin.sum_univ_four,
 76441      Matrix.cons_val_two,Matrix.cons_val_three]
 76442  
 76443  theorem coherent_flat_heat_matching :
 76444      Tendsto (fun t => microscopicHeatError
 76445        (coherentStateCurve (-3/5) (4/5) (3/5) (4/5) (by norm_num) constantTimeCovector 0 horizonControlDirection)
 76446        1 (constructedHeat flatConstructedScreen coherentFlatMatter 1 isOpen_univ
 76447          (frame_metric_smooth univ flatSolder flat_solder_smooth)
 76448          (fun i j => (coherent_flat_matter_smooth i j).differentiableOn (by simp))) t/t^2)
 76449        (𝓝[<] 0) (𝓝 0) :=
 76450    coherent_heat_matching flatConstructedScreen (inverseFrameMetricField flatSolder) constantTimeCovector
 76451      (-3/5) (4/5) (3/5) (4/5) 1 (by norm_num) (by norm_num) (by norm_num) isOpen_univ
 76452      (frame_metric_smooth univ flatSolder flat_solder_smooth)
 76453      (fun i j => (coherent_flat_matter_smooth i j).differentiableOn (by simp)) flat_control_null
 76454  
 76455  theorem coherent_flat_area_not_matching (eta : ℝ) :
 76456      ¬Tendsto (fun t => microscopicAreaError
 76457        (coherentStateCurve (-3/5) (4/5) (3/5) (4/5) (by norm_num) constantTimeCovector 0 horizonControlDirection)
 76458        eta (inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 76459          flatConstructedScreen.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 76460    have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 76461      rw [flat_connection_zero]
 76462      exact fun _ _ _ => contDiffOn_const
 76463    have ht : ∀ i j k, frameLeviCivita flatSolder flatSolder 0 i k j=
 76464        frameLeviCivita flatSolder flatSolder 0 j k i := by
 76465      simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 76466    intro hh
 76467    have he := (coherent_area_matching_iff_ricci flatConstructedScreen
 76468      (inverseFrameMetricField flatSolder) constantTimeCovector (-3/5) (4/5) (3/5) (4/5) eta
 76469      (by norm_num) (by norm_num) (by norm_num) isOpen_univ
 76470      (frame_metric_smooth univ flatSolder flat_solder_smooth) hG ht flat_control_null).mp hh
 76471    change eta*tensorQuad (coordinateRicci (frameLeviCivita flatSolder flatSolder) 0)
 76472      horizonControlDirection=2*Real.pi*tensorQuad (coherentFlatMatter 0) horizonControlDirection at he
 76473    rw [flat_ricci_zero,coherent_flat_null_value] at he
 76474    have hp : 0<positiveControlCoupling := coherent_negative_control_coupling_positive
 76475    have hpos : 0<2*Real.pi*positiveControlCoupling := by positivity
 76476    have hz : tensorQuad (0 : Tensor4) horizonControlDirection=0 := by
 76477      simp [tensorQuad]
 76478    rw [hz,mul_zero] at he
 76479    linarith
 76480  
 76481  #print axioms coordinate_partial_coordinate
 76482  #print axioms constant_time_smooth
 76483  #print axioms constant_time_closed
 76484  #print axioms constant_time_wave
 76485  #print axioms growing_time_smooth
 76486  #print axioms growing_time_partial
 76487  #print axioms growing_potential_covector
 76488  #print axioms growing_time_closed
 76489  #print axioms growing_time_covariant
 76490  #print axioms growing_time_divergence
 76491  #print axioms growing_time_stress_divergence
 76492  #print axioms growing_time_not_conserved
 76493  #print axioms coherent_flat_matter_smooth
 76494  #print axioms coherent_flat_matter_conserved
 76495  #print axioms coherent_flat_matter_matrix
 76496  #print axioms coherent_flat_null_value
 76497  #print axioms coherent_flat_heat_matching
 76498  #print axioms coherent_flat_area_not_matching
 76499  end
 76500  end ChatgptAudit.Coherent023
 76501  ''',
 76502      "TGLExt/CoherentScalarStress.lean":
 76503  r'''-- ---------------------------------------------------------------------
 76504  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76505  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76506  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76507  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76508  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76509  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76510  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76511  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76512  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76513  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76514  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76515  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76516  -- ---------------------------------------------------------------------
 76517  import TGLExt.DirectionalUnitaryFamily
 76518  
 76519  set_option autoImplicit false
 76520  set_option maxHeartbeats 7500000
 76521  namespace ChatgptAudit.Coherent023
 76522  open Matrix Filter Topology Set ChatgptAudit.Unitary022
 76523  open scoped ContDiff
 76524  noncomputable section
 76525  
 76526  def coherentCoupling (a b u v : ℝ) : ℝ := -unitaryResponse a b 1 u v/Real.pi
 76527  
 76528  def covectorStress (g gInv : Tensor4) (w : Coordinate4) (coupling : ℝ) : Tensor4 :=
 76529    coupling • (Matrix.vecMulVec w w-(tensorQuad gInv w/2) • g)
 76530  
 76531  def covectorStressField (g gInv : TensorField4) (w : CovectorField4) (coupling : ℝ) : TensorField4 :=
 76532    fun x => covectorStress (g x) (gInv x) (w x) coupling
 76533  
 76534  theorem response_coupling_identity (a b frequency u v : ℝ) :
 76535      unitaryResponse a b frequency u v= -Real.pi*coherentCoupling a b u v*frequency^2 := by
 76536    rw [unitary_response_frequency_square a b frequency u v]
 76537    unfold coherentCoupling
 76538    field_simp [Real.pi_ne_zero]
 76539  
 76540  theorem coherent_negative_control_coupling_positive : 0<coherentCoupling (-3/5) (4/5) (3/5) (4/5) :=
 76541    negative_control_required_matter_positive
 76542  
 76543  theorem covector_stress_symmetric (g gInv : Tensor4) (w : Coordinate4) (coupling : ℝ)
 76544      (hg : gᵀ=g) : (covectorStress g gInv w coupling)ᵀ=covectorStress g gInv w coupling := by
 76545    simp only [covectorStress,Matrix.transpose_smul,Matrix.transpose_sub,outer_tensor_symmetric,hg]
 76546  
 76547  theorem covector_stress_quad (g gInv : Tensor4) (w direction : Coordinate4) (coupling : ℝ) :
 76548      tensorQuad (covectorStress g gInv w coupling) direction=
 76549        coupling*((covectorRead w direction)^2-(tensorQuad gInv w/2)*tensorQuad g direction) := by
 76550    simp only [covectorStress,tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 76551    change coupling*tensorQuad (Matrix.vecMulVec w w-(tensorQuad gInv w/2) • g) direction=_
 76552    rw [tensorQuad_sub_smul,outer_tensor_quad]
 76553    rfl
 76554  
 76555  theorem covector_stress_null (g gInv : Tensor4) (w direction : Coordinate4) (coupling : ℝ)
 76556      (hn : tensorQuad g direction=0) :
 76557      tensorQuad (covectorStress g gInv w coupling) direction=coupling*(covectorRead w direction)^2 := by
 76558    rw [covector_stress_quad,hn,mul_zero,sub_zero]
 76559  
 76560  theorem covector_stress_null_nonnegative (g gInv : Tensor4) (w direction : Coordinate4) (coupling : ℝ)
 76561      (hc : 0≤coupling) (hn : tensorQuad g direction=0) :
 76562      0≤tensorQuad (covectorStress g gInv w coupling) direction := by
 76563    rw [covector_stress_null g gInv w direction coupling hn]
 76564    exact mul_nonneg hc (sq_nonneg _)
 76565  
 76566  theorem response_equals_negative_null_stress (a b u v : ℝ) (g gInv : Tensor4)
 76567      (w direction : Coordinate4) (hn : tensorQuad g direction=0) :
 76568      unitaryResponse a b (covectorRead w direction) u v=
 76569        -Real.pi*tensorQuad (covectorStress g gInv w (coherentCoupling a b u v)) direction := by
 76570    rw [covector_stress_null g gInv w direction _ hn,response_coupling_identity]
 76571    ring
 76572  
 76573  theorem covector_stress_field_smooth (U : Set Coordinate4) (g gInv : TensorField4)
 76574      (w : CovectorField4) (coupling : ℝ) (hg : SmoothMatrixOn U g)
 76575      (hgi : SmoothMatrixOn U gInv) (hw : SmoothVectorOn U w) :
 76576      SmoothMatrixOn U (covectorStressField g gInv w coupling) := by
 76577    unfold SmoothMatrixOn at hg hgi ⊢
 76578    unfold SmoothVectorOn at hw
 76579    intro i j
 76580    simp only [covectorStressField,covectorStress,Matrix.smul_apply,Matrix.sub_apply,
 76581      Matrix.vecMulVec,Matrix.of_apply,smul_eq_mul,tensorQuad,Matrix.mulVec,dotProduct]
 76582    fun_prop
 76583  
 76584  theorem covector_stress_zero (g gInv : Tensor4) (coupling : ℝ) :
 76585      covectorStress g gInv 0 coupling=0 := by
 76586    ext i j
 76587    simp [covectorStress,tensorQuad,Matrix.vecMulVec]
 76588  
 76589  #print axioms response_coupling_identity
 76590  #print axioms coherent_negative_control_coupling_positive
 76591  #print axioms covector_stress_symmetric
 76592  #print axioms covector_stress_quad
 76593  #print axioms covector_stress_null
 76594  #print axioms covector_stress_null_nonnegative
 76595  #print axioms response_equals_negative_null_stress
 76596  #print axioms covector_stress_field_smooth
 76597  #print axioms covector_stress_zero
 76598  end
 76599  end ChatgptAudit.Coherent023
 76600  ''',
 76601      "TGLExt/CovectorStressCalculus.lean":
 76602  r'''-- ---------------------------------------------------------------------
 76603  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76604  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76605  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76606  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76607  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76608  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76609  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76610  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76611  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76612  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76613  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76614  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76615  -- ---------------------------------------------------------------------
 76616  import TGLExt.CoherentScalarStress
 76617  
 76618  set_option autoImplicit false
 76619  set_option maxHeartbeats 10000000
 76620  namespace ChatgptAudit.Coherent023
 76621  open Matrix Filter Topology Set
 76622  open scoped ContDiff
 76623  noncomputable section
 76624  
 76625  def covectorDerivative (Gamma : ConnectionField4) (w : CovectorField4)
 76626      (x : Coordinate4) (i : Fin 4) : Coordinate4 :=
 76627    vectorPartial w x i-(Gamma x i)ᵀ *ᵥ w x
 76628  
 76629  def covectorDivergence (gInv : TensorField4) (Gamma : ConnectionField4)
 76630      (w : CovectorField4) (x : Coordinate4) : ℝ :=
 76631    ∑ i, ∑ k, gInv x i k*covectorDerivative Gamma w x i k
 76632  
 76633  theorem outer_field_jet (w : CovectorField4) (x : Coordinate4)
 76634      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x) (i : Fin 4) :
 76635      tensorFieldJet (fun y => Matrix.vecMulVec (w y) (w y)) x i=
 76636        Matrix.vecMulVec (vectorPartial w x i) (w x)+
 76637          Matrix.vecMulVec (w x) (vectorPartial w x i) := by
 76638    ext j k
 76639    exact coordinatePartial_mul (fun y => w y j) (fun y => w y k) x (hw j) (hw k) i
 76640  
 76641  theorem outer_field_covariant (Gamma : ConnectionField4) (w : CovectorField4) (x : Coordinate4)
 76642      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x) (i : Fin 4) :
 76643      covariantTensorJet (Matrix.vecMulVec (w x) (w x))
 76644        (tensorFieldJet (fun y => Matrix.vecMulVec (w y) (w y)) x) (Gamma x) i=
 76645        Matrix.vecMulVec (covectorDerivative Gamma w x i) (w x)+
 76646          Matrix.vecMulVec (w x) (covectorDerivative Gamma w x i) := by
 76647    unfold covariantTensorJet
 76648    rw [outer_field_jet w x hw i]
 76649    ext j k
 76650    simp only [covectorDerivative,Matrix.sub_apply,Matrix.add_apply,Matrix.mul_apply,
 76651      Matrix.transpose_apply,Matrix.vecMulVec,Matrix.of_apply,Pi.sub_apply,
 76652      Matrix.mulVec,dotProduct,Fin.sum_univ_four]
 76653    ring
 76654  
 76655  theorem outer_field_divergence (gInv : TensorField4) (Gamma : ConnectionField4)
 76656      (w : CovectorField4) (x : Coordinate4)
 76657      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x) (j : Fin 4) :
 76658      tensorFieldDivergence gInv Gamma (fun y => Matrix.vecMulVec (w y) (w y)) x j=
 76659        covectorDivergence gInv Gamma w x*w x j+
 76660          ∑ i, ∑ k, gInv x i k*w x k*covectorDerivative Gamma w x i j := by
 76661    simp only [tensorFieldDivergence,tensorJetDivergence]
 76662    simp only [outer_field_covariant Gamma w x hw]
 76663    simp only [covectorDivergence,Matrix.add_apply,Matrix.vecMulVec,Matrix.of_apply,Fin.sum_univ_four]
 76664    ring
 76665  
 76666  theorem covector_squared_differentiable (gInv : TensorField4) (w : CovectorField4) (x : Coordinate4)
 76667      (hgi : ∀ i j, DifferentiableAt ℝ (fun y => gInv y i j) x)
 76668      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x) :
 76669      DifferentiableAt ℝ (fun y => tensorQuad (gInv y) (w y)) x := by
 76670    simp only [tensorQuad,Matrix.mulVec,dotProduct]
 76671    fun_prop
 76672  
 76673  theorem covector_squared_derivative (gInv : TensorField4) (Gamma : ConnectionField4)
 76674      (w : CovectorField4) (x : Coordinate4)
 76675      (hgi : ∀ i j, DifferentiableAt ℝ (fun y => gInv y i j) x)
 76676      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x)
 76677      (hs : (gInv x)ᵀ=gInv x) (i : Fin 4)
 76678      (hd : tensorFieldJet gInv x i= -Gamma x i*gInv x-gInv x*(Gamma x i)ᵀ) :
 76679      coordinatePartial (fun y => tensorQuad (gInv y) (w y)) x i=
 76680        2*(∑ j, ∑ k, gInv x j k*w x k*covectorDerivative Gamma w x i j) := by
 76681    rw [quad_coordinate_derivative gInv w x hgi hw i,hd]
 76682    have hs' (j k : Fin 4) : gInv x k j=gInv x j k :=
 76683      congrArg (fun A : Tensor4 => A j k) hs
 76684    simp only [tensorPair,covectorDerivative,Matrix.sub_apply,Matrix.neg_apply,
 76685      Matrix.mul_apply,Matrix.transpose_apply,Pi.sub_apply,Matrix.mulVec,dotProduct,
 76686      Fin.sum_univ_four,hs' 0 1,hs' 0 2,hs' 0 3,hs' 1 2,hs' 1 3,hs' 2 3]
 76687    ring
 76688  
 76689  theorem coordinate_partial_half (f : Coordinate4 → ℝ) (x : Coordinate4)
 76690      (hf : DifferentiableAt ℝ f x) (i : Fin 4) :
 76691      coordinatePartial (fun y => f y/2) x i=coordinatePartial f x i/2 := by
 76692    have he : (fun y => f y/2)=(fun y => (1/2:ℝ)*f y) := by
 76693      funext y
 76694      ring
 76695    rw [he,coordinatePartial_mul (fun _ => (1/2:ℝ)) f x (differentiableAt_const _) hf i]
 76696    simp [coordinatePartial,div_eq_mul_inv,mul_comm]
 76697  
 76698  #print axioms outer_field_jet
 76699  #print axioms outer_field_covariant
 76700  #print axioms outer_field_divergence
 76701  #print axioms covector_squared_differentiable
 76702  #print axioms covector_squared_derivative
 76703  #print axioms coordinate_partial_half
 76704  end
 76705  end ChatgptAudit.Coherent023
 76706  ''',
 76707      "TGLExt/DirectionalUnitaryFamily.lean":
 76708  r'''-- ---------------------------------------------------------------------
 76709  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76710  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76711  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76712  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76713  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76714  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76715  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76716  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76717  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76718  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76719  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76720  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76721  -- ---------------------------------------------------------------------
 76722  import TGLExt.UnitaryResponseControls
 76723  
 76724  set_option autoImplicit false
 76725  set_option maxHeartbeats 7500000
 76726  namespace ChatgptAudit.Coherent023
 76727  open Matrix Filter Topology Set ChatgptAudit.Unitary022
 76728  noncomputable section
 76729  
 76730  abbrev CovectorField4 := Coordinate4 → Coordinate4
 76731  
 76732  def covectorRead (w direction : Coordinate4) : ℝ := w ⬝ᵥ direction
 76733  
 76734  def directionalHamiltonian (a b : ℝ) (w direction : Coordinate4) : PairMatrix :=
 76735    pairHamiltonian a b (covectorRead w direction)
 76736  
 76737  def directionalFlow (a b : ℝ) (w direction : Coordinate4) (t : ℝ) : PairMatrix :=
 76738    pairFlow a b (covectorRead w direction) t
 76739  
 76740  def responseTensor (a b u v : ℝ) (w : Coordinate4) : Tensor4 :=
 76741    unitaryResponse a b 1 u v • Matrix.vecMulVec w w
 76742  
 76743  theorem covector_read_add (w direction other : Coordinate4) :
 76744      covectorRead w (direction+other)=covectorRead w direction+covectorRead w other :=
 76745    dotProduct_add _ _ _
 76746  
 76747  theorem covector_read_smul (w direction : Coordinate4) (c : ℝ) :
 76748      covectorRead w (c • direction)=c*covectorRead w direction := by
 76749    simp [covectorRead,dotProduct_smul,smul_eq_mul]
 76750  
 76751  theorem directional_hamiltonian_add (a b : ℝ) (w direction other : Coordinate4) :
 76752      directionalHamiltonian a b w (direction+other)=
 76753        directionalHamiltonian a b w direction+directionalHamiltonian a b w other := by
 76754    simp [directionalHamiltonian,pairHamiltonian,covector_read_add,add_smul]
 76755  
 76756  theorem pair_flow_reparameterized (a b frequency t : ℝ) :
 76757      pairFlow a b frequency t=pairFlow a b 1 (frequency*t) := by
 76758    simp [pairFlow]
 76759  
 76760  theorem directional_flow_add (a b : ℝ) (h : a^2+b^2=1)
 76761      (w direction other : Coordinate4) (t : ℝ) :
 76762      directionalFlow a b w (direction+other) t=
 76763        directionalFlow a b w direction t*directionalFlow a b w other t := by
 76764    unfold directionalFlow
 76765    rw [pair_flow_reparameterized a b (covectorRead w (direction+other)) t,
 76766      pair_flow_reparameterized a b (covectorRead w direction) t,
 76767      pair_flow_reparameterized a b (covectorRead w other) t,
 76768      pair_flow_group a b 1 _ _ h,covector_read_add,add_mul]
 76769  
 76770  theorem directional_flow_unitary (a b : ℝ) (h : a^2+b^2=1)
 76771      (w direction : Coordinate4) (t : ℝ) :
 76772      (directionalFlow a b w direction t)ᴴ*directionalFlow a b w direction t=1 :=
 76773    pair_flow_adjoint_mul a b (covectorRead w direction) t h
 76774  
 76775  theorem directional_kernel_trivial_flow (a b : ℝ) (w direction : Coordinate4) (t : ℝ)
 76776      (h : covectorRead w direction=0) : directionalFlow a b w direction t=1 := by
 76777    simp [directionalFlow,h,pairFlow]
 76778  
 76779  theorem unitary_response_frequency_square (a b frequency u v : ℝ) :
 76780      unitaryResponse a b frequency u v=frequency^2*unitaryResponse a b 1 u v := by
 76781    unfold unitaryResponse
 76782    ring
 76783  
 76784  theorem outer_tensor_symmetric (w : Coordinate4) : (Matrix.vecMulVec w w)ᵀ=Matrix.vecMulVec w w := by
 76785    ext i j
 76786    simp only [Matrix.transpose_apply,Matrix.vecMulVec,Matrix.of_apply]
 76787    ring
 76788  
 76789  theorem outer_tensor_quad (w direction : Coordinate4) :
 76790      tensorQuad (Matrix.vecMulVec w w) direction=(covectorRead w direction)^2 := by
 76791    simp only [tensorQuad,covectorRead,Matrix.mulVec,dotProduct,Matrix.vecMulVec,Matrix.of_apply,Fin.sum_univ_four]
 76792    ring
 76793  
 76794  theorem response_tensor_symmetric (a b u v : ℝ) (w : Coordinate4) :
 76795      (responseTensor a b u v w)ᵀ=responseTensor a b u v w := by
 76796    rw [responseTensor,Matrix.transpose_smul,outer_tensor_symmetric]
 76797  
 76798  theorem response_tensor_quad (a b u v : ℝ) (w direction : Coordinate4) :
 76799      tensorQuad (responseTensor a b u v w) direction=
 76800        unitaryResponse a b (covectorRead w direction) u v := by
 76801    simp only [responseTensor,tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 76802    change unitaryResponse a b 1 u v*tensorQuad (Matrix.vecMulVec w w) direction=_
 76803    rw [outer_tensor_quad,unitary_response_frequency_square a b (covectorRead w direction) u v]
 76804    ring
 76805  
 76806  theorem covector_read_change_basis (E : Tensor4) (w direction : Coordinate4) :
 76807      covectorRead (Eᵀ *ᵥ w) direction=covectorRead w (E *ᵥ direction) := by
 76808    simp only [covectorRead,Matrix.mulVec,dotProduct,Matrix.transpose_apply,Fin.sum_univ_four]
 76809    ring
 76810  
 76811  theorem outer_tensor_change_basis (E : Tensor4) (w : Coordinate4) :
 76812      Matrix.vecMulVec (Eᵀ *ᵥ w) (Eᵀ *ᵥ w)=Eᵀ*Matrix.vecMulVec w w*E := by
 76813    apply symmetric_tensor_ext (outer_tensor_symmetric _) (congruence_symmetric E _ (outer_tensor_symmetric w))
 76814    intro direction
 76815    rw [outer_tensor_quad,tensorQuad_congruence,outer_tensor_quad,covector_read_change_basis]
 76816  
 76817  #print axioms covector_read_add
 76818  #print axioms covector_read_smul
 76819  #print axioms directional_hamiltonian_add
 76820  #print axioms pair_flow_reparameterized
 76821  #print axioms directional_flow_add
 76822  #print axioms directional_flow_unitary
 76823  #print axioms directional_kernel_trivial_flow
 76824  #print axioms unitary_response_frequency_square
 76825  #print axioms outer_tensor_symmetric
 76826  #print axioms outer_tensor_quad
 76827  #print axioms response_tensor_symmetric
 76828  #print axioms response_tensor_quad
 76829  #print axioms covector_read_change_basis
 76830  #print axioms outer_tensor_change_basis
 76831  end
 76832  end ChatgptAudit.Coherent023
 76833  ''',
 76834      "TGLExt/ScalarStressConservation.lean":
 76835  r'''-- ---------------------------------------------------------------------
 76836  -- PEDRA DA BANCADA CHATGPT — ENTREGA_023 (05-06/09/2026), transposta em 06/09/2026
 76837  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 76838  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 76839  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 76840  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 76841  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 76842  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 76843  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 76844  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 76845  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 76846  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 76847  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 76848  -- ---------------------------------------------------------------------
 76849  import TGLExt.CovectorStressCalculus
 76850  
 76851  set_option autoImplicit false
 76852  set_option maxHeartbeats 10000000
 76853  namespace ChatgptAudit.Coherent023
 76854  open Matrix Filter Topology Set
 76855  open scoped ContDiff
 76856  noncomputable section
 76857  
 76858  def ClosedCovectorOn (U : Set Coordinate4) (w : CovectorField4) : Prop :=
 76859    ∀ x∈U, ∀ i j, coordinatePartial (fun y => w y j) x i=coordinatePartial (fun y => w y i) x j
 76860  
 76861  def CovectorWaveOn (U : Set Coordinate4) (gInv : TensorField4) (Gamma : ConnectionField4)
 76862      (w : CovectorField4) : Prop := ∀ x∈U, covectorDivergence gInv Gamma w x=0
 76863  
 76864  def potentialCovector (potential : Coordinate4 → ℝ) : CovectorField4 :=
 76865    fun x i => coordinatePartial potential x i
 76866  
 76867  theorem covector_stress_divergence_point (g gInv : TensorField4) (Gamma : ConnectionField4)
 76868      (w : CovectorField4) (coupling : ℝ) (x : Coordinate4)
 76869      (hg : ∀ i j, DifferentiableAt ℝ (fun y => g y i j) x)
 76870      (hgi : ∀ i j, DifferentiableAt ℝ (fun y => gInv y i j) x)
 76871      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x)
 76872      (hl : gInv x*g x=1) (hs : (gInv x)ᵀ=gInv x)
 76873      (hm : ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0)
 76874      (hd : ∀ i, tensorFieldJet gInv x i= -Gamma x i*gInv x-gInv x*(Gamma x i)ᵀ) (j : Fin 4) :
 76875      tensorFieldDivergence gInv Gamma (covectorStressField g gInv w coupling) x j=
 76876        coupling*(covectorDivergence gInv Gamma w x*w x j+
 76877          ∑ i, ∑ k, gInv x i k*w x k*(covectorDerivative Gamma w x i j-covectorDerivative Gamma w x j i)) := by
 76878    have hq := covector_squared_differentiable gInv w x hgi hw
 76879    have hhalf : DifferentiableAt ℝ (fun y => tensorQuad (gInv y) (w y)/2) x := by
 76880      have he : (fun y => tensorQuad (gInv y) (w y)/2)=
 76881          (fun y => (1/2:ℝ)*tensorQuad (gInv y) (w y)) := by
 76882        funext y
 76883        ring
 76884      rw [he]
 76885      exact hq.const_mul (1/2:ℝ)
 76886    have ho : ∀ i k, DifferentiableAt ℝ (fun y => Matrix.vecMulVec (w y) (w y) i k) x :=
 76887      fun i k => (hw i).mul (hw k)
 76888    have ht : ∀ i k, DifferentiableAt ℝ
 76889        (fun y => (Matrix.vecMulVec (w y) (w y)-(tensorQuad (gInv y) (w y)/2) • g y) i k) x :=
 76890      fun i k => (ho i k).sub (hhalf.mul (hg i k))
 76891    change tensorFieldDivergence gInv Gamma
 76892      (fun y => coupling • (Matrix.vecMulVec (w y) (w y)-(tensorQuad (gInv y) (w y)/2) • g y)) x j=_
 76893    rw [tensorFieldDivergence_const_smul gInv Gamma coupling _ x ht j,
 76894      tensorFieldDivergence_sub gInv Gamma (fun y => Matrix.vecMulVec (w y) (w y))
 76895        (fun y => (tensorQuad (gInv y) (w y)/2) • g y) x ho (fun i k => hhalf.mul (hg i k)) j,
 76896      outer_field_divergence gInv Gamma w x hw j,
 76897      pure_trace_field_divergence g gInv Gamma (fun y => tensorQuad (gInv y) (w y)/2) x
 76898        hhalf hg hl hm j,
 76899      coordinate_partial_half _ x hq j,
 76900      covector_squared_derivative gInv Gamma w x hgi hw hs j (hd j)]
 76901    simp only [mul_sub,Finset.sum_sub_distrib]
 76902    ring
 76903  
 76904  theorem covector_derivative_symmetric (Gamma : ConnectionField4) (w : CovectorField4) (x : Coordinate4)
 76905      (hclosed : ∀ i j, coordinatePartial (fun y => w y j) x i=coordinatePartial (fun y => w y i) x j)
 76906      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) (i j : Fin 4) :
 76907      covectorDerivative Gamma w x i j=covectorDerivative Gamma w x j i := by
 76908    simp only [covectorDerivative,vectorPartial,Pi.sub_apply,Matrix.mulVec,dotProduct,Matrix.transpose_apply]
 76909    rw [hclosed i j]
 76910    congr 1
 76911    apply Finset.sum_congr rfl
 76912    intro k _
 76913    rw [ht i j k]
 76914  
 76915  theorem covector_stress_divergence_closed (g gInv : TensorField4) (Gamma : ConnectionField4)
 76916      (w : CovectorField4) (coupling : ℝ) (x : Coordinate4)
 76917      (hg : ∀ i j, DifferentiableAt ℝ (fun y => g y i j) x)
 76918      (hgi : ∀ i j, DifferentiableAt ℝ (fun y => gInv y i j) x)
 76919      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x)
 76920      (hl : gInv x*g x=1) (hs : (gInv x)ᵀ=gInv x)
 76921      (hm : ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0)
 76922      (hd : ∀ i, tensorFieldJet gInv x i= -Gamma x i*gInv x-gInv x*(Gamma x i)ᵀ)
 76923      (hW : ∀ i j, covectorDerivative Gamma w x i j=covectorDerivative Gamma w x j i) (j : Fin 4) :
 76924      tensorFieldDivergence gInv Gamma (covectorStressField g gInv w coupling) x j=
 76925        coupling*(covectorDivergence gInv Gamma w x*w x j) := by
 76926    have hh := covector_stress_divergence_point g gInv Gamma w coupling x hg hgi hw hl hs hm hd j
 76927    have hz : (∑ i, ∑ k, gInv x i k*w x k*
 76928        (covectorDerivative Gamma w x i j-covectorDerivative Gamma w x j i))=0 := by
 76929      apply Finset.sum_eq_zero
 76930      intro i _
 76931      apply Finset.sum_eq_zero
 76932      intro k _
 76933      rw [hW i j,sub_self,mul_zero]
 76934    simpa only [hz,add_zero] using hh
 76935  
 76936  theorem covector_stress_conservation_iff_wave_at (g gInv : TensorField4) (Gamma : ConnectionField4)
 76937      (w : CovectorField4) (coupling : ℝ) (x : Coordinate4)
 76938      (hg : ∀ i j, DifferentiableAt ℝ (fun y => g y i j) x)
 76939      (hgi : ∀ i j, DifferentiableAt ℝ (fun y => gInv y i j) x)
 76940      (hw : ∀ j, DifferentiableAt ℝ (fun y => w y j) x)
 76941      (hl : gInv x*g x=1) (hs : (gInv x)ᵀ=gInv x)
 76942      (hm : ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0)
 76943      (hd : ∀ i, tensorFieldJet gInv x i= -Gamma x i*gInv x-gInv x*(Gamma x i)ᵀ)
 76944      (hW : ∀ i j, covectorDerivative Gamma w x i j=covectorDerivative Gamma w x j i)
 76945      (hc : coupling≠0) (hw0 : w x≠0) :
 76946      (∀ j, tensorFieldDivergence gInv Gamma (covectorStressField g gInv w coupling) x j=0) ↔
 76947        covectorDivergence gInv Gamma w x=0 := by
 76948    constructor
 76949    · intro hh
 76950      by_contra hn
 76951      apply hw0
 76952      funext j
 76953      have hj := hh j
 76954      rw [covector_stress_divergence_closed g gInv Gamma w coupling x hg hgi hw hl hs hm hd hW j] at hj
 76955      exact (mul_eq_zero.mp ((mul_eq_zero.mp hj).resolve_left hc)).resolve_left hn
 76956    · intro hh j
 76957      rw [covector_stress_divergence_closed g gInv Gamma w coupling x hg hgi hw hl hs hm hd hW j,
 76958        hh,zero_mul,mul_zero]
 76959  
 76960  theorem covector_stress_conserved_on (U : Set Coordinate4) (hU : IsOpen U)
 76961      (g gInv : TensorField4) (Gamma : ConnectionField4) (w : CovectorField4) (coupling : ℝ)
 76962      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) (hw : SmoothVectorOn U w)
 76963      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 76964      (hl : ∀ x∈U, gInv x*g x=1) (hr : ∀ x∈U, g x*gInv x=1)
 76965      (ht : ∀ x∈U, ∀ i j k, Gamma x i k j=Gamma x j k i)
 76966      (hclosed : ClosedCovectorOn U w) (hwave : CovectorWaveOn U gInv Gamma w) :
 76967      ∀ x∈U, ∀ j, tensorFieldDivergence gInv Gamma (covectorStressField g gInv w coupling) x j=0 := by
 76968    intro x hx j
 76969    rw [covector_stress_divergence_closed g gInv Gamma w coupling x
 76970      (smooth_matrix_differentiableAt U hU g hg x hx)
 76971      (smooth_matrix_differentiableAt U hU gInv hgi x hx)
 76972      (smooth_vector_differentiableAt U hU w hw x hx) (hl x hx)
 76973      (inverse_symmetric_of_symmetric (g x) (gInv x) (hs x hx) (hl x hx))
 76974      (hm x hx) (fun i => inverse_metric_derivative U hU g gInv Gamma hg hgi hm hl hr x hx i)
 76975      (covector_derivative_symmetric Gamma w x (hclosed x hx) (ht x hx)) j,
 76976      hwave x hx,zero_mul,mul_zero]
 76977  
 76978  theorem potential_covector_smooth (U : Set Coordinate4) (hU : IsOpen U)
 76979      (potential : Coordinate4 → ℝ) (hp : ContDiffOn ℝ ∞ potential U) :
 76980      SmoothVectorOn U (potentialCovector potential) := by
 76981    intro i
 76982    exact coordinatePartial_smooth U hU potential hp i
 76983  
 76984  theorem potential_covector_closed (U : Set Coordinate4) (hU : IsOpen U)
 76985      (potential : Coordinate4 → ℝ) (hp : ContDiffOn ℝ ∞ potential U) :
 76986      ClosedCovectorOn U (potentialCovector potential) := by
 76987    intro x hx i j
 76988    exact coordinate_partials_commute potential x (hp.contDiffAt (hU.mem_nhds hx)) i j
 76989  
 76990  #print axioms covector_stress_divergence_point
 76991  #print axioms covector_derivative_symmetric
 76992  #print axioms covector_stress_divergence_closed
 76993  #print axioms covector_stress_conservation_iff_wave_at
 76994  #print axioms covector_stress_conserved_on
 76995  #print axioms potential_covector_smooth
 76996  #print axioms potential_covector_closed
 76997  end
 76998  end ChatgptAudit.Coherent023
 76999  ''',
 77000      # ===== v316: ENTREGA_006 DA BANCADA CHATGPT (05/09/2026) =====
 77001      # A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching de cada andar no
 77002      # centralizador GLOBAL; into/fixes/ortho; unico), habitante TRACIAL do contrato
 77003      # original (w=1/2: E=id), invariancia de sitios sob sigma_t para TODO t (a cauda
 77004      # NUNCA comprime estritamente: o parabolico de BW nao nasce do shift), e a ponte:
 77005      # todo habitante global restringe-se ao pinching. Auditoria: 14/14; 34/34 trio.
 77006      # [OPEN]: habitante global nao tracial (operador medio do periodo + E_N).
 77007      "TGLExt/CentralizerLocal.lean":
 77008  r'''-- ---------------------------------------------------------------------
 77009  -- PEDRA DA BANCADA CHATGPT — ENTREGA_006 (05/09/2026), transposta em 05/09/2026
 77010  -- A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching espectral de cada
 77011  --   andar entra no centralizador GLOBAL de omega; into/fixes/ortho; unico) e
 77012  --   habitante TRACIAL do contrato original (w=1/2: M_omega = M, E = id);
 77013  --   invariancia de sitios sob sigma_t para TODO t (caudas nunca comprimem
 77014  --   estritamente); ponte: todo habitante global RESTRINGE-SE ao pinching.
 77015  -- Auditoria da gerencia (sessao d554e796): hashes 14/14 + manifesto 408/408;
 77016  --   recompilacao independente 5/5 exit 0; 34/34 no trio
 77017  --   [propext, Classical.choice, Quot.sound]; zero sorry/warning.
 77018  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 77019  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 77020  -- [OPEN] declarados pela bancada: habitante global NAO tracial (parede exata:
 77021  --   operador medio do periodo + comutacao da media com E_N); nao-ciclicidade
 77022  --   da cauda em Lean; translacao de energia positiva nao trivial.
 77023  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 77024  -- ---------------------------------------------------------------------
 77025  import TGLExt.ExpectationPositive
 77026  import TGLExt.EquivariantSection
 77027  import TGLExt.TheOathOnTheTower
 77028  import TGLExt.TheProfileIsometry
 77029  
 77030  set_option autoImplicit false
 77031  set_option maxHeartbeats 1000000
 77032  namespace ChatgptAudit
 77033  open TGLExt Matrix
 77034  noncomputable section
 77035  variable {P : SiteProfile}
 77036  
 77037  theorem state_local_left (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77038      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 77039      omegaState P (towerPi P a * x) = tState P N (a * expectationMatrix P N x) := by
 77040    have he := expectation_bimodular N a 1 x hx
 77041    simp only [towerPi_one,mul_one] at he
 77042    rw [← expectation_preserves_state N (towerPi P a*x),he]
 77043    exact omegaState_pi_mul a _
 77044  
 77045  theorem state_local_right (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77046      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 77047      omegaState P (x * towerPi P a) = tState P N (expectationMatrix P N x * a) := by
 77048    have he := expectation_bimodular N 1 a x hx
 77049    simp only [towerPi_one,one_mul] at he
 77050    rw [← expectation_preserves_state N (x*towerPi P a),he]
 77051    exact omegaState_pi_mul _ a
 77052  
 77053  theorem density_commuting_local_is_global_centralizer (N : ℕ)
 77054      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77055      (ha : Commute (rhoD (towerW P N)) a) : towerPi P a ∈ omegaCentralizer P := by
 77056    refine ⟨towerPi_mem_factor _,?_⟩
 77057    intro x hx
 77058    rw [state_local_left N a x hx,state_local_right N a x hx]
 77059    simpa only [gibbs,rhoD,← tState_eq_trace] using
 77060      gibbs_tracial_on_centralizer (rhoD (towerW P N)) a (expectationMatrix P N x) ha
 77061  
 77062  theorem pinching_into_global_centralizer (N : ℕ)
 77063      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 77064      towerPi P (specExpect (towerW P N) a) ∈ omegaCentralizer P :=
 77065    density_commuting_local_is_global_centralizer N _ (rhoD_commute_specExpect _ _)
 77066  
 77067  theorem state_mul_single (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 77068      tState P N (a * Matrix.single j i 1) = (towerW P N i : ℂ) * a i j := by
 77069    simp [tState,Matrix.mul_apply,Matrix.single_apply,ite_and]
 77070  
 77071  theorem state_single_mul (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 77072      tState P N (Matrix.single j i 1 * a) = (towerW P N j : ℂ) * a i j := by
 77073    simp [tState,Matrix.mul_apply,Matrix.single_apply,ite_and]
 77074  
 77075  theorem centralizer_local_blocks (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77076      (ha : towerPi P a ∈ omegaCentralizer P) (i j : chainIdx N)
 77077      (hd : towerW P N i ≠ towerW P N j) : a i j = 0 := by
 77078    have he := ha.2 (towerPi P (Matrix.single j i 1)) (towerPi_mem_factor _)
 77079    rw [omegaState_pi_mul,omegaState_pi_mul,state_mul_single,state_single_mul] at he
 77080    have hz : ((towerW P N i : ℂ) - (towerW P N j : ℂ))*a i j = 0 := by
 77081      rw [sub_mul,he,sub_self]
 77082    exact (mul_eq_zero.mp hz).resolve_left (sub_ne_zero.mpr (fun h => hd (Complex.ofReal_injective h)))
 77083  
 77084  theorem pinching_fixes_global_local (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77085      (ha : towerPi P a ∈ omegaCentralizer P) : specExpect (towerW P N) a = a := by
 77086    ext i j
 77087    by_cases h : towerW P N i = towerW P N j
 77088    · simp [h]
 77089    · simp [h,centralizer_local_blocks N a ha i j h]
 77090  
 77091  theorem expectation_of_centralizer_is_centralizer (N : ℕ)
 77092      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ omegaCentralizer P) :
 77093      towerExpectation P N x ∈ omegaCentralizer P := by
 77094    apply density_commuting_local_is_global_centralizer
 77095    ext i j
 77096    have he := hx.2 (towerPi P (Matrix.single j i 1)) (towerPi_mem_factor _)
 77097    rw [state_local_right N _ x hx.1,state_local_left N _ x hx.1,
 77098      state_mul_single,state_single_mul] at he
 77099    simpa only [rhoD,Matrix.diagonal_mul,Matrix.mul_diagonal,mul_comm] using he
 77100  
 77101  theorem pinching_state_ortho (N : ℕ) (a b : Matrix (chainIdx N) (chainIdx N) ℂ)
 77102      (hb : towerPi P b ∈ omegaCentralizer P) :
 77103      tState P N (bᴴ * (a-specExpect (towerW P N) a)) = 0 := by
 77104    unfold tState
 77105    apply Finset.sum_eq_zero
 77106    intro i _
 77107    have hz : (bᴴ * (a-specExpect (towerW P N) a)) i i = 0 := by
 77108      rw [Matrix.mul_apply]
 77109      apply Finset.sum_eq_zero
 77110      intro j _
 77111      by_cases h : towerW P N j = towerW P N i
 77112      · simp [Matrix.sub_apply,h]
 77113      · simp [Matrix.conjTranspose_apply,centralizer_local_blocks N b hb j i h]
 77114    rw [hz,mul_zero]
 77115  
 77116  #print axioms state_local_left
 77117  #print axioms state_local_right
 77118  #print axioms density_commuting_local_is_global_centralizer
 77119  #print axioms pinching_into_global_centralizer
 77120  #print axioms state_mul_single
 77121  #print axioms state_single_mul
 77122  #print axioms centralizer_local_blocks
 77123  #print axioms pinching_fixes_global_local
 77124  #print axioms expectation_of_centralizer_is_centralizer
 77125  #print axioms pinching_state_ortho
 77126  end
 77127  end ChatgptAudit
 77128  ''',
 77129      "TGLExt/LocalCentralizerExpectation.lean":
 77130  r'''-- ---------------------------------------------------------------------
 77131  -- PEDRA DA BANCADA CHATGPT — ENTREGA_006 (05/09/2026), transposta em 05/09/2026
````
