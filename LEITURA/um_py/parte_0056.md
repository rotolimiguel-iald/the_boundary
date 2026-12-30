<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 56 de 542 · reading edition, part 56 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 70.657 a 71.916 do um.py; bytes [3986524, 4057697) da fonte (o original exato desta faixa: `curl -L -r 3986524-4057696 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0055.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0057.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0056.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 70657  theorem flow_initial_hasFDerivAt_nonpositive (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70658      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : T ≤ 0) (hTl : -F.radius < T) :
 70659      HasFDerivAt (fun q => flowSolution F q T) (flowVariation F r T) r := by
 70660    have hsub : Icc T 0 ⊆ Ioo (-F.radius) F.radius := by
 70661      intro s hs
 70662      constructor <;> linarith [F.radius_positive,hs.1,hs.2]
 70663    obtain ⟨M,hM⟩ := flow_derivative_norm_bounded F hQ hf r hr T 0 hsub
 70664    rw [hasFDerivAt_iff_isLittleO,Asymptotics.isLittleO_iff]
 70665    intro c hc
 70666    let B := (F.constant:ℝ)*gronwallBound 0 M 1 (-T)
 70667    let epsilon := c/(|B|+1)
 70668    have hden : 0 < |B|+1 := by positivity
 70669    have hepsilon : 0 < epsilon := div_pos hc hden
 70670    have hbound : epsilon*B ≤ c := by
 70671      calc
 70672        epsilon*B ≤ epsilon*(|B|+1) :=
 70673          mul_le_mul_of_nonneg_left (le_trans (le_abs_self B) (by linarith)) hepsilon.le
 70674        _ = c := by dsimp [epsilon]; field_simp
 70675    have htaylor := flow_taylor_uniform F hQ hf r hr T 0 hsub epsilon hepsilon
 70676    have hball : ∀ᶠ q in 𝓝 r, q∈Metric.ball p F.radius := Metric.isOpen_ball.mem_nhds hr
 70677    filter_upwards [htaylor,hball] with q hqt hq
 70678    change ‖flowRemainder F q r T‖ ≤ c*‖q-r‖
 70679    exact (flow_remainder_normalized_bound_nonpositive F q r hq hr T M epsilon hT hTl
 70680      hepsilon.le hM hqt).trans (mul_le_mul_of_nonneg_right hbound (norm_nonneg _))
 70681  
 70682  theorem flow_initial_hasFDerivAt (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70683      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : T∈Ioo (-F.radius) F.radius) :
 70684      HasFDerivAt (fun q => flowSolution F q T) (flowVariation F r T) r := by
 70685    rcases le_total 0 T with ht | ht
 70686    · exact flow_initial_hasFDerivAt_nonnegative F hQ hf r hr T ht hT.2
 70687    · exact flow_initial_hasFDerivAt_nonpositive F hQ hf r hr T ht hT.1
 70688  
 70689  #print axioms flow_remainder_normalized_bound_nonpositive
 70690  #print axioms flow_initial_hasFDerivAt_nonpositive
 70691  #print axioms flow_initial_hasFDerivAt
 70692  
 70693  #print axioms taylor_remainder_eventually
 70694  #print axioms flow_taylor_uniform
 70695  #print axioms flow_derivative_norm_bounded
 70696  #print axioms flow_initial_hasFDerivAt_nonnegative
 70697  end
 70698  end ChatgptAudit.Flow016
 70699  ''',
 70700      "TGLExt/FlowDifferentiabilityControls.lean":
 70701  r'''-- ---------------------------------------------------------------------
 70702  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 70703  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70704  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70705  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70706  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70707  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70708  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70709  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70710  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70711  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70712  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70713  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70714  -- ---------------------------------------------------------------------
 70715  import TGLExt.GeodesicInitialRegularity
 70716  
 70717  set_option autoImplicit false
 70718  set_option maxHeartbeats 5000000
 70719  namespace ChatgptAudit.Flow016
 70720  open Filter Topology Set ChatgptAudit.Screen015 TGLExt
 70721  open scoped ContDiff Matrix.Norms.Elementwise
 70722  noncomputable section
 70723  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 70724  
 70725  theorem linear_taylor_remainder_zero (L : E →L[ℝ] E) (x y : E) :
 70726      firstOrderRemainder (L : E → E) x y=0 := by
 70727    simp only [firstOrderRemainder,L.hasFDerivAt.fderiv,map_sub,sub_self]
 70728  
 70729  theorem zero_field_flow_constant {p : E}
 70730      (V : LipschitzLocalFlow (variationalField (fun _ : E => 0)) (variationalDomain univ)
 70731        (p,ContinuousLinearMap.id ℝ E))
 70732      (q : E) (hq : q∈Metric.ball p V.radius) (t : ℝ) (ht : t∈Ioo (-V.radius) V.radius) :
 70733      flowSolution V q t=q := by
 70734    have hd (s : ℝ) (hs : s∈Ioo (-V.radius) V.radius) :
 70735        HasDerivAt (flowSolution V q) 0 s := flow_solution_derivative V q hq s hs
 70736    have h0 : (0:ℝ)∈Ioo (-V.radius) V.radius :=
 70737      ⟨neg_neg_of_pos V.radius_positive,V.radius_positive⟩
 70738    have he := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 70739      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 70740      (fun s hs => (hd s hs).deriv) ht h0
 70741    exact he.trans (flow_solution_initial V q hq)
 70742  
 70743  theorem zero_field_variation_identity {p : E}
 70744      (V : LipschitzLocalFlow (variationalField (fun _ : E => 0)) (variationalDomain univ)
 70745        (p,ContinuousLinearMap.id ℝ E))
 70746      (q : E) (hq : q∈Metric.ball p V.radius) (t : ℝ) (ht : t∈Ioo (-V.radius) V.radius) :
 70747      flowVariation V q t=ContinuousLinearMap.id ℝ E := by
 70748    have he : (fun r => flowSolution V r t) =ᶠ[𝓝 q] (fun r : E => r) := by
 70749      filter_upwards [Metric.isOpen_ball.mem_nhds hq] with r hr
 70750      exact zero_field_flow_constant V r hr t ht
 70751    exact (flow_initial_hasFDerivAt V isOpen_univ contDiffOn_const q hq t ht).unique
 70752      ((hasFDerivAt_id q).congr_of_eventuallyEq he)
 70753  
 70754  def flatPhaseDerivative (t : ℝ) : Phase4 →L[ℝ] Phase4 :=
 70755    ((ContinuousLinearMap.fst ℝ Coordinate4 Coordinate4)+
 70756        t • (ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4)).prod
 70757      (ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4)
 70758  
 70759  theorem flat_geodesic_initial_derivative (p : Phase4)
 70760      (V : LocalPhaseFlow (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) p)
 70761      (q : Phase4) (hq : q∈Metric.ball p V.radius) (t : ℝ) (ht : t∈Ioo (-V.radius) V.radius) :
 70762      HasFDerivAt (fun r => V.flow (r,t)) (flatPhaseDerivative t) q := by
 70763    apply (flatPhaseDerivative t).hasFDerivAt.congr_of_eventuallyEq
 70764    filter_upwards [Metric.isOpen_ball.mem_nhds hq] with r hr
 70765    exact Prod.ext (zero_connection_position_affine p V r hr t ht)
 70766      (zero_connection_velocity_constant p V r hr t ht)
 70767  
 70768  theorem flat_variation_block (p : Phase4)
 70769      (V : LipschitzLocalFlow (variationalField (geodesicSpray (fun _ => 0)))
 70770        (variationalDomain (regularPhaseDomain univ)) (p,ContinuousLinearMap.id ℝ Phase4))
 70771      (q : Phase4) (hq : q∈Metric.ball p V.radius) (t : ℝ) (ht : t∈Ioo (-V.radius) V.radius) :
 70772      flowVariation V q t=flatPhaseDerivative t := by
 70773    have hs : ContDiffOn ℝ ∞ (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) :=
 70774      (geodesic_spray_smooth univ isOpen_univ (fun _ => 0)
 70775        (fun _ _ _ => contDiffOn_const)).mono (fun _ hz => hz.1)
 70776    exact (flow_initial_hasFDerivAt V (regular_phase_domain_open univ isOpen_univ) hs q hq t ht).unique
 70777      (flat_geodesic_initial_derivative p (phaseFlowOfVariational V) q hq t ht)
 70778  
 70779  theorem flat_variation_on_perturbation (p : Phase4)
 70780      (V : LipschitzLocalFlow (variationalField (geodesicSpray (fun _ => 0)))
 70781        (variationalDomain (regularPhaseDomain univ)) (p,ContinuousLinearMap.id ℝ Phase4))
 70782      (q : Phase4) (hq : q∈Metric.ball p V.radius) (t : ℝ) (ht : t∈Ioo (-V.radius) V.radius)
 70783      (h : Phase4) :
 70784      flowVariation V q t h=(h.1+t • h.2,h.2) := by
 70785    rw [flat_variation_block p V q hq t ht]
 70786    rfl
 70787  
 70788  theorem curved_c1_null_flow_control :
 70789      ∃ V : LocalPhaseFlow (geodesicSpray controlConformalConnection) (regularPhaseDomain univ)
 70790        (0,horizonControlDirection),
 70791        ContDiffOn ℝ 1 V.flow
 70792          (Metric.ball (0,horizonControlDirection) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 70793        (∀ t∈Ioo (-V.radius) V.radius,
 70794          tensorQuad (controlConformalMetric (V.flow ((0,horizonControlDirection),t)).1)
 70795            (V.flow ((0,horizonControlDirection),t)).2=0) ∧
 70796        HasDerivAt (fun t => (V.flow ((0,horizonControlDirection),t)).2)
 70797          ((-2:ℝ) • horizonControlDirection) 0 := by
 70798    have hv : horizonControlDirection≠0 := by
 70799      intro he
 70800      have h0 := congrArg (fun v : Coordinate4 => v 0) he
 70801      norm_num [horizonControlDirection] at h0
 70802    let V := c1GeodesicFlow univ isOpen_univ controlConformalConnection
 70803      Screen014.expanding_connection_smooth 0 horizonControlDirection (mem_univ _) hv
 70804    have hp : ((0:Coordinate4),horizonControlDirection)∈
 70805        Metric.ball ((0:Coordinate4),horizonControlDirection) V.radius :=
 70806      Metric.mem_ball_self V.radius_positive
 70807    have hn : tensorQuad (controlConformalMetric 0) horizonControlDirection=0 := by
 70808      simpa [Screen014.expandingNullVelocity,Screen014.expandingFactor] using
 70809        Screen014.expanding_velocity_null 0
 70810    refine ⟨V,c1_geodesic_flow_joint_c1 univ isOpen_univ controlConformalConnection
 70811      Screen014.expanding_connection_smooth 0 horizonControlDirection (mem_univ _) hv,?_,?_⟩
 70812    · intro t ht
 70813      exact geodesic_flow_null_preserved univ isOpen_univ controlConformalMetric
 70814        controlConformalConnection Screen014.expanding_metric_smooth Screen014.expanding_connection_compatible
 70815        (0,horizonControlDirection) V (0,horizonControlDirection) hp hn t ht
 70816    · have hd := geodesic_flow_velocity_derivative univ controlConformalConnection
 70817        (0,horizonControlDirection) V (0,horizonControlDirection) hp 0
 70818        ⟨neg_neg_of_pos V.radius_positive,V.radius_positive⟩
 70819      rw [V.initial _ hp,conformal_spray_acceleration_zero] at hd
 70820      exact hd
 70821  
 70822  #print axioms linear_taylor_remainder_zero
 70823  #print axioms zero_field_flow_constant
 70824  #print axioms zero_field_variation_identity
 70825  #print axioms flat_geodesic_initial_derivative
 70826  #print axioms flat_variation_block
 70827  #print axioms flat_variation_on_perturbation
 70828  #print axioms curved_c1_null_flow_control
 70829  end
 70830  end ChatgptAudit.Flow016
 70831  ''',
 70832      "TGLExt/FlowLinearizationError.lean":
 70833  r'''-- ---------------------------------------------------------------------
 70834  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 70835  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70836  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70837  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70838  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70839  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70840  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70841  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70842  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70843  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70844  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70845  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70846  -- ---------------------------------------------------------------------
 70847  import TGLExt.VariationalFlow
 70848  
 70849  set_option autoImplicit false
 70850  set_option maxHeartbeats 5000000
 70851  namespace ChatgptAudit.Flow016
 70852  open Filter Topology Set
 70853  open scoped ContDiff
 70854  noncomputable section
 70855  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 70856  
 70857  def firstOrderRemainder (f : E → E) (x y : E) : E :=
 70858    f y-f x-fderiv ℝ f x (y-x)
 70859  
 70860  def flowRemainder {f : E → E} {Q : Set E} {p : E}
 70861      (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 70862      (q r : E) (t : ℝ) : E :=
 70863    flowSolution F q t-flowSolution F r t-flowVariation F r t (q-r)
 70864  
 70865  variable {f : E → E} {Q : Set E} {p : E}
 70866    (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 70867  
 70868  theorem flow_remainder_initial (q r : E)
 70869      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius) :
 70870      flowRemainder F q r 0=0 := by
 70871    simp only [flowRemainder,flow_solution_initial F q hq,flow_solution_initial F r hr,
 70872      flow_variation_initial F r hr,ContinuousLinearMap.id_apply,sub_self]
 70873  
 70874  theorem flow_remainder_derivative (q r : E)
 70875      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 70876      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70877      HasDerivAt (flowRemainder F q r)
 70878        (fderiv ℝ f (flowSolution F r t) (flowRemainder F q r t)+
 70879          firstOrderRemainder f (flowSolution F r t) (flowSolution F q t)) t := by
 70880    have hd := ((flow_solution_derivative F q hq t ht).sub
 70881      (flow_solution_derivative F r hr t ht)).sub
 70882        (flow_variation_apply_derivative F r (q-r) hr t ht)
 70883    have he :
 70884        f (flowSolution F q t)-f (flowSolution F r t)-
 70885            fderiv ℝ f (flowSolution F r t) (flowVariation F r t (q-r)) =
 70886        fderiv ℝ f (flowSolution F r t) (flowRemainder F q r t)+
 70887          firstOrderRemainder f (flowSolution F r t) (flowSolution F q t) := by
 70888      simp only [flowRemainder,firstOrderRemainder,map_sub]
 70889      abel
 70890    rw [he] at hd
 70891    exact hd
 70892  
 70893  theorem flow_remainder_gronwall (q r : E)
 70894      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 70895      (T M epsilon : ℝ) (hT : 0 ≤ T) (hTr : T < F.radius) (hepsilon : 0 ≤ epsilon)
 70896      (hM : ∀ s∈Icc 0 T, ‖fderiv ℝ f (flowSolution F r s)‖ ≤ M)
 70897      (hTaylor : ∀ s∈Icc 0 T,
 70898        ‖firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)‖ ≤
 70899          epsilon*‖flowSolution F q s-flowSolution F r s‖) :
 70900      ∀ t∈Icc 0 T, ‖flowRemainder F q r t‖ ≤
 70901        gronwallBound 0 M (epsilon*F.constant*‖q-r‖) t := by
 70902    have hsub : Icc 0 T ⊆ Ioo (-F.radius) F.radius := by
 70903      intro s hs
 70904      constructor <;> linarith [F.radius_positive,hs.1,hs.2]
 70905    let rhs := fun s => fderiv ℝ f (flowSolution F r s) (flowRemainder F q r s)+
 70906        firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)
 70907    have hd (s : ℝ) (hs : s∈Icc 0 T) : HasDerivAt (flowRemainder F q r) (rhs s) s :=
 70908      flow_remainder_derivative F q r hq hr s (hsub hs)
 70909    have hc : ContinuousOn (flowRemainder F q r) (Icc 0 T) :=
 70910      fun s hs => (hd s hs).continuousAt.continuousWithinAt
 70911    have hb (s : ℝ) (hs : s∈Ico 0 T) :
 70912        ‖rhs s‖ ≤ M*‖flowRemainder F q r s‖+epsilon*F.constant*‖q-r‖ := by
 70913      have hs' : s∈Icc 0 T := ⟨hs.1,hs.2.le⟩
 70914      have hlin := (fderiv ℝ f (flowSolution F r s)).le_opNorm (flowRemainder F q r s)
 70915      have hlin' := hlin.trans (mul_le_mul_of_nonneg_right (hM s hs') (norm_nonneg _))
 70916      have hrest := (hTaylor s hs').trans (mul_le_mul_of_nonneg_left
 70917        (flow_solution_distance_bound F q r hq hr s (hsub hs')) hepsilon)
 70918      calc
 70919        ‖rhs s‖ ≤ ‖fderiv ℝ f (flowSolution F r s) (flowRemainder F q r s)‖+
 70920            ‖firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)‖ := norm_add_le _ _
 70921        _ ≤ M*‖flowRemainder F q r s‖+epsilon*(F.constant*‖q-r‖) := add_le_add hlin' hrest
 70922        _ = _ := by ring
 70923    have hbound := norm_le_gronwallBound_of_norm_deriv_right_le hc
 70924      (fun s hs => (hd s ⟨hs.1,hs.2.le⟩).hasDerivWithinAt)
 70925      (show ‖flowRemainder F q r 0‖ ≤ (0:ℝ) by rw [flow_remainder_initial F q r hq hr,norm_zero])
 70926      hb
 70927    intro t ht
 70928    simpa only [sub_zero] using hbound t ht
 70929  
 70930  theorem gronwall_zero_scaling (M a b t : ℝ) :
 70931      gronwallBound 0 M (a*b) t=a*gronwallBound 0 M b t := by
 70932    by_cases hM : M=0
 70933    · simp [gronwallBound,hM]
 70934      ring
 70935    · simp only [gronwallBound,if_neg hM,zero_mul,zero_add]
 70936      ring
 70937  
 70938  theorem flow_remainder_normalized_bound (q r : E)
 70939      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 70940      (T M epsilon : ℝ) (hT : 0 ≤ T) (hTr : T < F.radius) (hepsilon : 0 ≤ epsilon)
 70941      (hM : ∀ s∈Icc 0 T, ‖fderiv ℝ f (flowSolution F r s)‖ ≤ M)
 70942      (hTaylor : ∀ s∈Icc 0 T,
 70943        ‖firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)‖ ≤
 70944          epsilon*‖flowSolution F q s-flowSolution F r s‖) :
 70945      ∀ t∈Icc 0 T, ‖flowRemainder F q r t‖ ≤
 70946        epsilon*(F.constant*gronwallBound 0 M 1 t)*‖q-r‖ := by
 70947    intro t ht
 70948    have hb := flow_remainder_gronwall F q r hq hr T M epsilon hT hTr hepsilon hM hTaylor t ht
 70949    have he : gronwallBound 0 M (epsilon*F.constant*‖q-r‖) t =
 70950        epsilon*(F.constant*gronwallBound 0 M 1 t)*‖q-r‖ := by
 70951      calc
 70952        gronwallBound 0 M (epsilon*F.constant*‖q-r‖) t =
 70953            (epsilon*F.constant*‖q-r‖)*gronwallBound 0 M 1 t := by
 70954          simpa only [mul_one] using gronwall_zero_scaling M (epsilon*F.constant*‖q-r‖) 1 t
 70955        _ = _ := by ring
 70956    rwa [he] at hb
 70957  
 70958  #print axioms flow_remainder_initial
 70959  #print axioms flow_remainder_derivative
 70960  #print axioms flow_remainder_gronwall
 70961  #print axioms gronwall_zero_scaling
 70962  #print axioms flow_remainder_normalized_bound
 70963  end
 70964  end ChatgptAudit.Flow016
 70965  ''',
 70966      "TGLExt/GeodesicInitialRegularity.lean":
 70967  r'''-- ---------------------------------------------------------------------
 70968  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 70969  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70970  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70971  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70972  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70973  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70974  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70975  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70976  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70977  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70978  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70979  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70980  -- ---------------------------------------------------------------------
 70981  import TGLExt.FlowDifferentiability
 70982  import Mathlib.Analysis.Calculus.FDeriv.Partial
 70983  
 70984  set_option autoImplicit false
 70985  set_option maxHeartbeats 5000000
 70986  namespace ChatgptAudit.Flow016
 70987  open Filter Topology Set
 70988  open scoped ContDiff
 70989  noncomputable section
 70990  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 70991  variable {f : E → E} {Q : Set E} {p : E}
 70992    (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 70993  
 70994  def flowJointDerivative (q : E) (t : ℝ) : E × ℝ →L[ℝ] E :=
 70995    (flowVariation F q t).coprod ((ContinuousLinearMap.id ℝ ℝ).smulRight (f (flowSolution F q t)))
 70996  
 70997  theorem flow_time_derivative_continuous (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70998      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : T∈Ioo (-F.radius) F.radius) :
 70999      ContinuousAt (fun z : E × ℝ =>
 71000        (ContinuousLinearMap.id ℝ ℝ).smulRight (f (flowSolution F z.1 z.2))) (r,T) := by
 71001    have hx := flow_solution_stays F r hr T hT
 71002    have hfc : ContinuousAt f (flowSolution F r T) :=
 71003      ((hf _ hx).contDiffAt (hQ.mem_nhds hx)).continuousAt
 71004    have hc : ContinuousAt (fun z : E × ℝ => f (flowSolution F z.1 z.2)) (r,T) :=
 71005      hfc.comp (f := fun z : E × ℝ => flowSolution F z.1 z.2)
 71006        (solution_and_variation_continuous F r hr T hT).fst
 71007    exact (ContinuousLinearMap.smulRightL ℝ ℝ E (ContinuousLinearMap.id ℝ ℝ)).continuous.continuousAt.comp hc
 71008  
 71009  theorem flow_joint_hasStrictFDerivAt (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71010      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : T∈Ioo (-F.radius) F.radius) :
 71011      HasStrictFDerivAt (fun z : E × ℝ => flowSolution F z.1 z.2) (flowJointDerivative F r T) (r,T) := by
 71012    have hdom : Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius∈𝓝 (r,T) :=
 71013      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hr,hT⟩
 71014    unfold flowJointDerivative
 71015    apply hasStrictFDerivAt_uncurry_coprod (f := flowSolution F) (u := (r,T))
 71016      (f₁ := flowVariation F)
 71017      (f₂ := fun q t => (ContinuousLinearMap.id ℝ ℝ).smulRight (f (flowSolution F q t)))
 71018    · filter_upwards [hdom] with z hz
 71019      exact flow_initial_hasFDerivAt F hQ hf z.1 hz.1 z.2 hz.2
 71020    · filter_upwards [hdom] with z hz
 71021      exact (flow_solution_derivative F z.1 hz.1 z.2 hz.2).hasFDerivAt
 71022    · exact (solution_and_variation_continuous F r hr T hT).snd
 71023    · exact flow_time_derivative_continuous F hQ hf r hr T hT
 71024  
 71025  theorem flow_joint_derivative_continuous (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71026      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : T∈Ioo (-F.radius) F.radius) :
 71027      ContinuousAt (fun z : E × ℝ => flowJointDerivative F z.1 z.2) (r,T) :=
 71028    (solution_and_variation_continuous F r hr T hT).snd.continuousLinearMapCoprod
 71029      (flow_time_derivative_continuous F hQ hf r hr T hT)
 71030  
 71031  theorem flow_joint_c1 (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q) :
 71032      ContDiffOn ℝ 1 (fun z : E × ℝ => flowSolution F z.1 z.2)
 71033        (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) := by
 71034    have hopen : IsOpen (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) :=
 71035      Metric.isOpen_ball.prod isOpen_Ioo
 71036    apply (contDiffOn_succ_iff_hasFDerivWithinAt_of_uniqueDiffOn (n := 0) hopen.uniqueDiffOn).2
 71037    refine ⟨by simp,fun z => flowJointDerivative F z.1 z.2,?_,?_⟩
 71038    · rw [contDiffOn_zero]
 71039      intro z hz
 71040      exact (flow_joint_derivative_continuous F hQ hf z.1 hz.1 z.2 hz.2).continuousWithinAt
 71041    · intro z hz
 71042      exact (flow_joint_hasStrictFDerivAt F hQ hf z.1 hz.1 z.2 hz.2).hasFDerivAt.hasFDerivWithinAt
 71043  
 71044  
 71045  open ChatgptAudit.Screen015
 71046  open scoped Matrix.Norms.Elementwise
 71047  
 71048  def phaseFlowOfVariational {f : Phase4 → Phase4} {Q : Set Phase4} {p : Phase4}
 71049      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71050        (p,ContinuousLinearMap.id ℝ Phase4)) : LocalPhaseFlow f Q p where
 71051    radius := V.radius
 71052    radius_positive := V.radius_positive
 71053    flow := fun z => flowSolution V z.1 z.2
 71054    initial := flow_solution_initial V
 71055    derivative := flow_solution_derivative V
 71056    stays := flow_solution_stays V
 71057    continuous := fun z hz =>
 71058      (solution_and_variation_continuous V z.1 hz.1 z.2 hz.2).fst.continuousWithinAt
 71059  
 71060  theorem phase_flow_of_variational_c1 {f : Phase4 → Phase4} {Q : Set Phase4} {p : Phase4}
 71061      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71062        (p,ContinuousLinearMap.id ℝ Phase4)) (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q) :
 71063      ContDiffOn ℝ 1 (phaseFlowOfVariational V).flow
 71064        (Metric.ball p (phaseFlowOfVariational V).radius ×ˢ
 71065          Ioo (-(phaseFlowOfVariational V).radius) (phaseFlowOfVariational V).radius) :=
 71066    flow_joint_c1 V hQ hf
 71067  
 71068  def c1GeodesicFlow (U : Set Coordinate4) (hU : IsOpen U)
 71069      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 71070      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71071      LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) (x,v) :=
 71072    phaseFlowOfVariational (variationalLocalFlow (regularPhaseDomain U)
 71073      (regular_phase_domain_open U hU) (geodesicSpray Gamma)
 71074      ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1)) (x,v) ⟨hx,hv⟩)
 71075  
 71076  theorem c1_geodesic_flow_joint_c1 (U : Set Coordinate4) (hU : IsOpen U)
 71077      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 71078      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71079      let V := c1GeodesicFlow U hU Gamma hG x v hx hv
 71080      ContDiffOn ℝ 1 V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) := by
 71081    dsimp only [c1GeodesicFlow]
 71082    exact phase_flow_of_variational_c1 _ (regular_phase_domain_open U hU)
 71083      ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1))
 71084  
 71085  theorem local_c1_metric_null_geodesics (U : Set Coordinate4) (hU : IsOpen U)
 71086      (g : TensorField4) (Gamma : ConnectionField4)
 71087      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma) (hm : MetricCompatibleOn U g Gamma)
 71088      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71089      ∃ V : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) (x,v),
 71090        ContDiffOn ℝ 1 V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 71091        ∀ q∈Metric.ball (x,v) V.radius, tensorQuad (g q.1) q.2=0 →
 71092          ∀ t∈Ioo (-V.radius) V.radius, tensorQuad (g (V.flow (q,t)).1) (V.flow (q,t)).2=0 := by
 71093    let V := c1GeodesicFlow U hU Gamma hG x v hx hv
 71094    refine ⟨V,c1_geodesic_flow_joint_c1 U hU Gamma hG x v hx hv,?_⟩
 71095    intro q hq hn t ht
 71096    exact geodesic_flow_null_preserved U hU g Gamma hg hm (x,v) V q hq hn t ht
 71097  
 71098  theorem local_c1_levi_civita_null_geodesics (U : Set Coordinate4) (hU : IsOpen U)
 71099      (A B : TensorField4) (hAB : ∀ y∈U, A y*B y=1) (hBA : ∀ y∈U, B y*A y=1)
 71100      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 71101      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71102      ∃ V : LocalPhaseFlow (geodesicSpray (frameLeviCivita A B)) (regularPhaseDomain U) (x,v),
 71103        ContDiffOn ℝ 1 V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 71104        ∀ q∈Metric.ball (x,v) V.radius, tensorQuad (frameMetricField A q.1) q.2=0 →
 71105          ∀ t∈Ioo (-V.radius) V.radius,
 71106            tensorQuad (frameMetricField A (V.flow (q,t)).1) (V.flow (q,t)).2=0 := by
 71107    have hg := frame_metric_smooth U A hA
 71108    have hm : MetricCompatibleOn U (frameMetricField A) (frameLeviCivita A B) :=
 71109      levi_civita_field_metric_compatible U hU (frameMetricField A) (inverseFrameMetricField B)
 71110        (fun y _ => frame_metric_symmetric A y)
 71111        (fun y hy => inverse_frame_metric_left A B y (hAB y hy) (hBA y hy))
 71112        (fun y hy => inverse_frame_metric_right A B y (hAB y hy) (hBA y hy))
 71113    exact local_c1_metric_null_geodesics U hU (frameMetricField A) (frameLeviCivita A B) hg
 71114      (levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 71115        hg (inverse_frame_metric_smooth U B hB)) hm x v hx hv
 71116  
 71117  #print axioms phaseFlowOfVariational
 71118  #print axioms phase_flow_of_variational_c1
 71119  #print axioms c1GeodesicFlow
 71120  #print axioms c1_geodesic_flow_joint_c1
 71121  #print axioms local_c1_metric_null_geodesics
 71122  #print axioms local_c1_levi_civita_null_geodesics
 71123  
 71124  #print axioms flow_time_derivative_continuous
 71125  #print axioms flow_joint_hasStrictFDerivAt
 71126  #print axioms flow_joint_derivative_continuous
 71127  #print axioms flow_joint_c1
 71128  end
 71129  end ChatgptAudit.Flow016
 71130  ''',
 71131      "TGLExt/VariationalFlow.lean":
 71132  r'''-- ---------------------------------------------------------------------
 71133  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 71134  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71135  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71136  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71137  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71138  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71139  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71140  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71141  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71142  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71143  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71144  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71145  -- ---------------------------------------------------------------------
 71146  import TGLExt.DifferentialFlowExistence
 71147  
 71148  set_option autoImplicit false
 71149  set_option maxHeartbeats 5000000
 71150  namespace ChatgptAudit.Flow016
 71151  open Filter Topology Set
 71152  open scoped ContDiff
 71153  noncomputable section
 71154  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
 71155  
 71156  abbrev VariationalState (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] :=
 71157    E × (E →L[ℝ] E)
 71158  
 71159  def variationalDomain (Q : Set E) : Set (VariationalState E) := {z | z.1∈Q}
 71160  
 71161  def variationalField (f : E → E) (z : VariationalState E) : VariationalState E :=
 71162    (f z.1,(fderiv ℝ f z.1).comp z.2)
 71163  
 71164  omit [CompleteSpace E] in
 71165  theorem variational_domain_open (Q : Set E) (hQ : IsOpen Q) :
 71166      IsOpen (variationalDomain Q) := hQ.preimage continuous_fst
 71167  
 71168  omit [CompleteSpace E] in
 71169  theorem variational_field_smooth (Q : Set E) (hQ : IsOpen Q)
 71170      (f : E → E) (hf : ContDiffOn ℝ ∞ f Q) :
 71171      ContDiffOn ℝ ∞ (variationalField f) (variationalDomain Q) := by
 71172    have hdf : ContDiffOn ℝ ∞ (fderiv ℝ f) Q := hf.fderiv_of_isOpen hQ (by simp)
 71173    have hmaps : MapsTo (Prod.fst : VariationalState E → E) (variationalDomain Q) Q :=
 71174      fun _ hz => hz
 71175    exact (hf.comp contDiffOn_fst hmaps).prodMk
 71176      ((hdf.comp contDiffOn_fst hmaps).clm_comp contDiffOn_snd)
 71177  
 71178  def variationalLocalFlow (Q : Set E) (hQ : IsOpen Q)
 71179      (f : E → E) (hf : ContDiffOn ℝ ∞ f Q) (p : E) (hp : p∈Q) :
 71180      LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E) :=
 71181    lipschitzLocalFlow (variationalDomain Q) (variational_domain_open Q hQ)
 71182      (variationalField f) (p,ContinuousLinearMap.id ℝ E) hp
 71183      ((((variational_field_smooth Q hQ f hf) (p,ContinuousLinearMap.id ℝ E) hp).contDiffAt
 71184        ((variational_domain_open Q hQ).mem_nhds hp)).of_le (by simp))
 71185  
 71186  def flowSolution {f : E → E} {Q : Set E} {p : E}
 71187      (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 71188      (q : E) (t : ℝ) : E :=
 71189    (F.flow ((q,ContinuousLinearMap.id ℝ E),t)).1
 71190  
 71191  def flowVariation {f : E → E} {Q : Set E} {p : E}
 71192      (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 71193      (q : E) (t : ℝ) : E →L[ℝ] E :=
 71194    (F.flow ((q,ContinuousLinearMap.id ℝ E),t)).2
 71195  
 71196  omit [CompleteSpace E] in
 71197  theorem diagonal_initial_mem (p q : E) (radius : ℝ) (hq : q∈Metric.ball p radius) :
 71198      (q,ContinuousLinearMap.id ℝ E)∈Metric.ball (p,ContinuousLinearMap.id ℝ E) radius := by
 71199    simpa only [Metric.mem_ball,Prod.dist_eq,dist_self,max_eq_left dist_nonneg] using hq
 71200  
 71201  variable {f : E → E} {Q : Set E} {p : E}
 71202    (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 71203  
 71204  omit [CompleteSpace E] in
 71205  theorem flow_solution_initial (q : E) (hq : q∈Metric.ball p F.radius) :
 71206      flowSolution F q 0=q :=
 71207    congrArg Prod.fst (F.initial _ (diagonal_initial_mem p q F.radius hq))
 71208  
 71209  omit [CompleteSpace E] in
 71210  theorem flow_variation_initial (q : E) (hq : q∈Metric.ball p F.radius) :
 71211      flowVariation F q 0=ContinuousLinearMap.id ℝ E :=
 71212    congrArg Prod.snd (F.initial _ (diagonal_initial_mem p q F.radius hq))
 71213  
 71214  omit [CompleteSpace E] in
 71215  theorem flow_solution_derivative (q : E) (hq : q∈Metric.ball p F.radius)
 71216      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 71217      HasDerivAt (flowSolution F q) (f (flowSolution F q t)) t :=
 71218    (ContinuousLinearMap.fst ℝ E (E →L[ℝ] E)).hasFDerivAt.comp_hasDerivAt t
 71219      (F.derivative _ (diagonal_initial_mem p q F.radius hq) t ht)
 71220  
 71221  omit [CompleteSpace E] in
 71222  theorem flow_variation_derivative (q : E) (hq : q∈Metric.ball p F.radius)
 71223      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 71224      HasDerivAt (flowVariation F q)
 71225        ((fderiv ℝ f (flowSolution F q t)).comp (flowVariation F q t)) t :=
 71226    (ContinuousLinearMap.snd ℝ E (E →L[ℝ] E)).hasFDerivAt.comp_hasDerivAt t
 71227      (F.derivative _ (diagonal_initial_mem p q F.radius hq) t ht)
 71228  
 71229  omit [CompleteSpace E] in
 71230  theorem flow_variation_apply_derivative (q h : E) (hq : q∈Metric.ball p F.radius)
 71231      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 71232      HasDerivAt (fun s => flowVariation F q s h)
 71233        (fderiv ℝ f (flowSolution F q t) (flowVariation F q t h)) t :=
 71234    (ContinuousLinearMap.apply ℝ E h).hasFDerivAt.comp_hasDerivAt t
 71235      (flow_variation_derivative F q hq t ht)
 71236  
 71237  omit [CompleteSpace E] in
 71238  theorem flow_solution_stays (q : E) (hq : q∈Metric.ball p F.radius)
 71239      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) : flowSolution F q t∈Q :=
 71240    F.stays _ (diagonal_initial_mem p q F.radius hq) t ht
 71241  
 71242  omit [CompleteSpace E] in
 71243  theorem flow_solution_distance_bound (q r : E)
 71244      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 71245      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 71246      ‖flowSolution F q t-flowSolution F r t‖ ≤ F.constant*‖q-r‖ := by
 71247    have hd := (F.lipschitz t ht).dist_le_mul
 71248      (q,ContinuousLinearMap.id ℝ E) (diagonal_initial_mem p q F.radius hq)
 71249      (r,ContinuousLinearMap.id ℝ E) (diagonal_initial_mem p r F.radius hr)
 71250    simp only [Prod.dist_eq,dist_self,max_eq_left dist_nonneg] at hd
 71251    convert (le_max_left _ _).trans hd using 1 <;> first | rfl | simp only [flowSolution,dist_eq_norm]
 71252  
 71253  omit [CompleteSpace E] in
 71254  theorem solution_and_variation_continuous (q : E) (hq : q∈Metric.ball p F.radius)
 71255      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 71256      ContinuousAt (fun z : E × ℝ => (flowSolution F z.1 z.2,flowVariation F z.1 z.2)) (q,t) := by
 71257    have hi : ContinuousAt (fun z : E × ℝ => ((z.1,ContinuousLinearMap.id ℝ E),z.2)) (q,t) := by
 71258      fun_prop
 71259    change ContinuousAt (fun z : E × ℝ => F.flow ((z.1,ContinuousLinearMap.id ℝ E),z.2)) (q,t)
 71260    exact (flow_joint_continuous_at _ _ _ F _ (diagonal_initial_mem p q F.radius hq) t ht).comp
 71261      (f := fun z : E × ℝ => ((z.1,ContinuousLinearMap.id ℝ E),z.2)) hi
 71262  
 71263  #print axioms variational_domain_open
 71264  #print axioms variational_field_smooth
 71265  #print axioms variationalLocalFlow
 71266  #print axioms diagonal_initial_mem
 71267  #print axioms flow_solution_initial
 71268  #print axioms flow_variation_initial
 71269  #print axioms flow_solution_derivative
 71270  #print axioms flow_variation_derivative
 71271  #print axioms flow_variation_apply_derivative
 71272  #print axioms flow_solution_stays
 71273  #print axioms flow_solution_distance_bound
 71274  #print axioms solution_and_variation_continuous
 71275  end
 71276  end ChatgptAudit.Flow016
 71277  ''',
 71278      "TGLExt/FlowGermUniqueness.lean":
 71279  r'''-- ---------------------------------------------------------------------
 71280  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71281  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71282  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71283  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71284  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71285  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71286  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71287  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71288  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71289  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71290  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71291  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71292  -- ---------------------------------------------------------------------
 71293  import TGLExt.FlowDifferentiabilityControls
 71294  
 71295  set_option autoImplicit false
 71296  set_option maxHeartbeats 5000000
 71297  namespace ChatgptAudit.Flow017
 71298  open Filter Topology Set ChatgptAudit.Flow016
 71299  open scoped ContDiff
 71300  noncomputable section
 71301  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 71302  variable {f : E → E} {Q R : Set E} {p r : E}
 71303  
 71304  theorem flow_germ_eq_at_initial
 71305      (F : LipschitzLocalFlow f Q p) (G : LipschitzLocalFlow f R r)
 71306      (q : E) (hqF : q∈Metric.ball p F.radius) (hqG : q∈Metric.ball r G.radius)
 71307      (hf : ContDiffAt ℝ 1 f q) :
 71308      F.flow =ᶠ[𝓝 (q,(0:ℝ))] G.flow := by
 71309    obtain ⟨K,S,hS,hL⟩ := hf.exists_lipschitzOnWith
 71310    have h0F : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 71311      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 71312    have h0G : (0:ℝ)∈Ioo (-G.radius) G.radius :=
 71313      ⟨neg_neg_of_pos G.radius_positive,G.radius_positive⟩
 71314    have hFc := flow_joint_continuous_at f Q p F q hqF 0 h0F
 71315    have hGc := flow_joint_continuous_at f R r G q hqG 0 h0G
 71316    have hFS : ∀ᶠ z in 𝓝 (q,(0:ℝ)), F.flow z∈S := by
 71317      apply hFc.eventually
 71318      rwa [F.initial q hqF]
 71319    have hGS : ∀ᶠ z in 𝓝 (q,(0:ℝ)), G.flow z∈S := by
 71320      apply hGc.eventually
 71321      rwa [G.initial q hqG]
 71322    have hDF : Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius∈𝓝 (q,(0:ℝ)) :=
 71323      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hqF,h0F⟩
 71324    have hDG : Metric.ball r G.radius ×ˢ Ioo (-G.radius) G.radius∈𝓝 (q,(0:ℝ)) :=
 71325      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hqG,h0G⟩
 71326    have hgood : ∀ᶠ z in 𝓝 (q,(0:ℝ)),
 71327        z∈Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius ∧
 71328        z∈Metric.ball r G.radius ×ˢ Ioo (-G.radius) G.radius ∧
 71329        F.flow z∈S ∧ G.flow z∈S := by
 71330      filter_upwards [hDF,hDG,hFS,hGS] with z hzF hzG hzFS hzGS
 71331      exact ⟨hzF,hzG,hzFS,hzGS⟩
 71332    obtain ⟨radius,hradius,hrect⟩ := eventually_flow_rectangle q _ hgood
 71333    have h0 : (0:ℝ)∈Ioo (-radius) radius :=
 71334      ⟨neg_neg_of_pos hradius,hradius⟩
 71335    have hdom : Metric.ball q radius ×ˢ Ioo (-radius) radius∈𝓝 (q,(0:ℝ)) :=
 71336      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨Metric.mem_ball_self hradius,h0⟩
 71337    filter_upwards [hdom] with z hz
 71338    have hi := hrect z.1 hz.1 0 h0
 71339    have he := ODE_solution_unique_of_mem_Ioo
 71340      (v := fun _ : ℝ => f) (s := fun _ : ℝ => S)
 71341      (fun _ _ => hL) h0
 71342      (fun t ht => ⟨F.derivative z.1 (hrect z.1 hz.1 t ht).1.1 t
 71343        (hrect z.1 hz.1 t ht).1.2,(hrect z.1 hz.1 t ht).2.2.1⟩)
 71344      (fun t ht => ⟨G.derivative z.1 (hrect z.1 hz.1 t ht).2.1.1 t
 71345        (hrect z.1 hz.1 t ht).2.1.2,(hrect z.1 hz.1 t ht).2.2.2⟩)
 71346      ((F.initial z.1 hi.1.1).trans (G.initial z.1 hi.2.1.1).symm)
 71347    exact he hz.2
 71348  
 71349  #print axioms flow_germ_eq_at_initial
 71350  end
 71351  end ChatgptAudit.Flow017
 71352  ''',
 71353      "TGLExt/FlowRegularityInduction.lean":
 71354  r'''-- ---------------------------------------------------------------------
 71355  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71356  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71357  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71358  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71359  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71360  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71361  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71362  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71363  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71364  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71365  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71366  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71367  -- ---------------------------------------------------------------------
 71368  import TGLExt.FlowGermUniqueness
 71369  
 71370  set_option autoImplicit false
 71371  set_option maxHeartbeats 5000000
 71372  namespace ChatgptAudit.Flow017
 71373  open Filter Topology Set ChatgptAudit.Flow016
 71374  open scoped ContDiff
 71375  noncomputable section
 71376  universe u
 71377  variable {E : Type u} [NormedAddCommGroup E] [NormedSpace ℝ E]
 71378  variable {f : E → E} {Q : Set E} {p : E}
 71379  
 71380  def projectedVariationalFlow
 71381      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71382        (p,ContinuousLinearMap.id ℝ E)) : LipschitzLocalFlow f Q p where
 71383    radius := V.radius
 71384    radius_positive := V.radius_positive
 71385    constant := V.constant
 71386    flow := fun z => flowSolution V z.1 z.2
 71387    initial := flow_solution_initial V
 71388    derivative := flow_solution_derivative V
 71389    stays := flow_solution_stays V
 71390    continuous := fun z hz =>
 71391      (solution_and_variation_continuous V z.1 hz.1 z.2 hz.2).fst.continuousWithinAt
 71392    lipschitz := by
 71393      intro t ht
 71394      apply LipschitzOnWith.of_dist_le_mul
 71395      intro q hq r hr
 71396      simpa only [dist_eq_norm] using flow_solution_distance_bound V q r hq hr t ht
 71397  
 71398  theorem variational_projection_contDiffAt
 71399      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71400        (p,ContinuousLinearMap.id ℝ E)) (n : ℕ)
 71401      (hV : ContDiffAt ℝ n V.flow ((p,ContinuousLinearMap.id ℝ E),(0:ℝ))) :
 71402      ContDiffAt ℝ n (fun z : E × ℝ => flowSolution V z.1 z.2) (p,(0:ℝ)) ∧
 71403      ContDiffAt ℝ n (fun z : E × ℝ => flowVariation V z.1 z.2) (p,(0:ℝ)) := by
 71404    have hi : ContDiffAt ℝ n
 71405        (fun z : E × ℝ => ((z.1,ContinuousLinearMap.id ℝ E),z.2)) (p,(0:ℝ)) := by
 71406      fun_prop
 71407    have hc : ContDiffAt ℝ n
 71408        (fun z : E × ℝ => V.flow ((z.1,ContinuousLinearMap.id ℝ E),z.2)) (p,(0:ℝ)) :=
 71409      hV.comp (p,(0:ℝ)) hi
 71410    exact ⟨hc.fst,hc.snd⟩
 71411  
 71412  theorem variational_regular_flow_successor
 71413      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71414        (p,ContinuousLinearMap.id ℝ E)) (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71415      (hp : p∈Q) (n : ℕ)
 71416      (hV : ContDiffAt ℝ n V.flow ((p,ContinuousLinearMap.id ℝ E),(0:ℝ))) :
 71417      ContDiffAt ℝ (n+1) (projectedVariationalFlow V).flow (p,(0:ℝ)) := by
 71418    obtain ⟨hPhi,hJ⟩ := variational_projection_contDiffAt V n hV
 71419    have hpball : p∈Metric.ball p V.radius := Metric.mem_ball_self V.radius_positive
 71420    have h0 : (0:ℝ)∈Ioo (-V.radius) V.radius :=
 71421      ⟨neg_neg_of_pos V.radius_positive,V.radius_positive⟩
 71422    have hdom : Metric.ball p V.radius ×ˢ Ioo (-V.radius) V.radius∈𝓝 (p,(0:ℝ)) :=
 71423      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hpball,h0⟩
 71424    have hfc : ContDiffAt ℝ n f (flowSolution V p 0) := by
 71425      rw [flow_solution_initial V p hpball]
 71426      exact contDiffAt_infty.1 ((hf p hp).contDiffAt (hQ.mem_nhds hp)) n
 71427    have htime : ContDiffAt ℝ n (fun z : E × ℝ =>
 71428        (ContinuousLinearMap.id ℝ ℝ).smulRight (f (flowSolution V z.1 z.2))) (p,(0:ℝ)) :=
 71429      contDiffAt_const.smulRight (hfc.comp (p,(0:ℝ)) hPhi)
 71430    have hD : ContDiffAt ℝ n (fun z : E × ℝ => flowJointDerivative V z.1 z.2) (p,(0:ℝ)) := by
 71431      simp only [flowJointDerivative,←ContinuousLinearMap.comp_fst_add_comp_snd]
 71432      exact (hJ.clm_comp contDiffAt_const).add (htime.clm_comp contDiffAt_const)
 71433    apply contDiffAt_succ_iff_hasFDerivAt.2
 71434    refine ⟨fun z => flowJointDerivative V z.1 z.2,⟨_,hdom,?_⟩,hD⟩
 71435    intro z hz
 71436    exact (flow_joint_hasStrictFDerivAt V hQ hf z.1 hz.1 z.2 hz.2).hasFDerivAt
 71437  
 71438  theorem exists_finite_regular_flow (n : ℕ) :
 71439      ∀ (E : Type u) [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E],
 71440        ∀ (Q : Set E) (_ : IsOpen Q) (f : E → E) (_ : ContDiffOn ℝ ∞ f Q)
 71441          (p : E), p∈Q →
 71442          ∃ F : LipschitzLocalFlow f Q p, ContDiffAt ℝ n F.flow (p,(0:ℝ)) := by
 71443    induction n with
 71444    | zero =>
 71445      intro E _ _ _ Q hQ f hf p hp
 71446      let F := lipschitzLocalFlow Q hQ f p hp
 71447        (((hf p hp).contDiffAt (hQ.mem_nhds hp)).of_le (by simp))
 71448      refine ⟨F,?_⟩
 71449      rw [Nat.cast_zero,contDiffAt_zero]
 71450      exact ⟨Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius,
 71451        (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds
 71452          ⟨Metric.mem_ball_self F.radius_positive,neg_neg_of_pos F.radius_positive,F.radius_positive⟩,
 71453        F.continuous⟩
 71454    | succ n ih =>
 71455      intro E _ _ _ Q hQ f hf p hp
 71456      obtain ⟨V,hV⟩ := ih (VariationalState E) (variationalDomain Q) (variational_domain_open Q hQ)
 71457        (variationalField f) (variational_field_smooth Q hQ f hf) (p,ContinuousLinearMap.id ℝ E) hp
 71458      exact ⟨projectedVariationalFlow V,variational_regular_flow_successor V hQ hf hp n hV⟩
 71459  
 71460  #print axioms projectedVariationalFlow
 71461  #print axioms variational_projection_contDiffAt
 71462  #print axioms variational_regular_flow_successor
 71463  #print axioms exists_finite_regular_flow
 71464  end
 71465  end ChatgptAudit.Flow017
 71466  ''',
 71467      "TGLExt/FlowSmoothGerm.lean":
 71468  r'''-- ---------------------------------------------------------------------
 71469  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71470  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71471  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71472  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71473  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71474  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71475  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71476  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71477  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71478  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71479  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71480  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71481  -- ---------------------------------------------------------------------
 71482  import TGLExt.FlowRegularityInduction
 71483  
 71484  set_option autoImplicit false
 71485  set_option maxHeartbeats 5000000
 71486  namespace ChatgptAudit.Flow017
 71487  open Filter Topology Set ChatgptAudit.Flow016
 71488  open scoped ContDiff
 71489  noncomputable section
 71490  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
 71491  variable {f : E → E} {Q : Set E} {p : E}
 71492  
 71493  theorem flow_finite_regular_at_initial (F : LipschitzLocalFlow f Q p)
 71494      (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71495      (q : E) (hq : q∈Metric.ball p F.radius) (n : ℕ) :
 71496      ContDiffAt ℝ n F.flow (q,(0:ℝ)) := by
 71497    have h0 : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 71498      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 71499    have hqQ : q∈Q := by
 71500      simpa only [F.initial q hq] using F.stays q hq 0 h0
 71501    obtain ⟨V,hV⟩ := exists_finite_regular_flow n E Q hQ f hf q hqQ
 71502    have heq := flow_germ_eq_at_initial F V q hq (Metric.mem_ball_self V.radius_positive)
 71503      (((hf q hqQ).contDiffAt (hQ.mem_nhds hqQ)).of_le (by simp))
 71504    exact hV.congr_of_eventuallyEq heq
 71505  
 71506  theorem flow_smooth_at_initial (F : LipschitzLocalFlow f Q p)
 71507      (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71508      (q : E) (hq : q∈Metric.ball p F.radius) :
 71509      ContDiffAt ℝ ∞ F.flow (q,(0:ℝ)) :=
 71510    contDiffAt_infty.2 (flow_finite_regular_at_initial F hQ hf q hq)
 71511  
 71512  omit [CompleteSpace E] in
 71513  theorem flow_finite_regular_times_open (F : E × ℝ → E) (q : E) (n : ℕ) :
 71514      IsOpen {t : ℝ | ContDiffAt ℝ n F (q,t)} := by
 71515    apply isOpen_iff_mem_nhds.2
 71516    intro t ht
 71517    change ContDiffAt ℝ n F (q,t) at ht
 71518    have hc : ContinuousAt (fun s : ℝ => (q,s)) t := by fun_prop
 71519    exact hc.eventually (ht.eventually (by simp))
 71520  
 71521  #print axioms flow_finite_regular_at_initial
 71522  #print axioms flow_smooth_at_initial
 71523  #print axioms flow_finite_regular_times_open
 71524  end
 71525  end ChatgptAudit.Flow017
 71526  ''',
 71527      "TGLExt/FlowTimePropagation.lean":
 71528  r'''-- ---------------------------------------------------------------------
 71529  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71530  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71531  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71532  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71533  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71534  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71535  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71536  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71537  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71538  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71539  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71540  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71541  -- ---------------------------------------------------------------------
 71542  import TGLExt.FlowSmoothGerm
 71543  import Mathlib.Topology.Connected.Basic
 71544  
 71545  set_option autoImplicit false
 71546  set_option maxHeartbeats 8000000
 71547  namespace ChatgptAudit.Flow017
 71548  open Filter Topology Set ChatgptAudit.Flow016
 71549  open scoped ContDiff
 71550  noncomputable section
 71551  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
 71552  variable {f : E → E} {Q : Set E} {p : E}
 71553  
 71554  omit [CompleteSpace E] [NormedSpace ℝ E] in
 71555  theorem eventually_flow_time_box (q : E) (T : ℝ) (P : E → ℝ → ℝ → Prop)
 71556      (hP : ∀ᶠ z : (E × ℝ) × ℝ in 𝓝 ((q,T),T), P z.1.1 z.1.2 z.2) :
 71557      ∃ radius > (0:ℝ), ∀ a∈Metric.ball q radius,
 71558        ∀ b∈Ioo (T-radius) (T+radius), ∀ c∈Ioo (T-radius) (T+radius), P a b c := by
 71559    obtain ⟨radius,hr,hball⟩ := Metric.mem_nhds_iff.mp hP
 71560    refine ⟨radius,hr,?_⟩
 71561    intro a ha b hb c hc
 71562    apply hball (a := ((a,b),c))
 71563    rw [Metric.mem_ball,Prod.dist_eq,Prod.dist_eq]
 71564    have hb' : dist b T < radius := by
 71565      rw [Real.dist_eq,abs_lt]
 71566      constructor <;> linarith [hb.1,hb.2]
 71567    have hc' : dist c T < radius := by
 71568      rw [Real.dist_eq,abs_lt]
 71569      constructor <;> linarith [hc.1,hc.2]
 71570    exact max_lt (max_lt ha hb') hc'
 71571  
 71572  theorem flow_finite_regular_nearby_transfer (F : LipschitzLocalFlow f Q p)
 71573      (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 71574      (q : E) (hq : q∈Metric.ball p F.radius) (T : ℝ) (hT : T∈Ioo (-F.radius) F.radius) (n : ℕ) :
 71575      ∃ radius > (0:ℝ), ∀ t₀∈Ioo (T-radius) (T+radius),
 71576        ContDiffAt ℝ n F.flow (q,t₀) → ContDiffAt ℝ n F.flow (q,T) := by
 71577    let y := F.flow (q,T)
 71578    have hy : y∈Q := F.stays q hq T hT
 71579    have hfy : ContDiffAt ℝ 1 f y := ((hf y hy).contDiffAt (hQ.mem_nhds hy)).of_le (by simp)
 71580    obtain ⟨K,S,hS,hL⟩ := hfy.exists_lipschitzOnWith
 71581    obtain ⟨G,hG⟩ := exists_finite_regular_flow n E Q hQ f hf y hy
 71582    have hGball : y∈Metric.ball y G.radius := Metric.mem_ball_self G.radius_positive
 71583    have hGzero : (0:ℝ)∈Ioo (-G.radius) G.radius :=
 71584      ⟨neg_neg_of_pos G.radius_positive,G.radius_positive⟩
 71585    have hFc := flow_joint_continuous_at f Q p F q hq T hT
 71586    have hGc := flow_joint_continuous_at f Q y G y hGball 0 hGzero
 71587    have hFD : Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius∈𝓝 (q,T) :=
 71588      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hq,hT⟩
 71589    have hGD : Metric.ball y G.radius ×ˢ Ioo (-G.radius) G.radius∈𝓝 (y,(0:ℝ)) :=
 71590      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hGball,hGzero⟩
 71591    have hFS : ∀ᶠ z in 𝓝 (q,T), F.flow z∈S := hFc.eventually hS
 71592    have hGS : ∀ᶠ z in 𝓝 (y,(0:ℝ)), G.flow z∈S := by
 71593      apply hGc.eventually
 71594      rwa [G.initial y hGball]
 71595    have hGgood : ∀ᶠ z in 𝓝 (y,(0:ℝ)),
 71596        z∈Metric.ball y G.radius ×ˢ Ioo (-G.radius) G.radius ∧
 71597        G.flow z∈S ∧ ContDiffAt ℝ n G.flow z := by
 71598      filter_upwards [hGD,hGS,hG.eventually (by simp)] with z hz hs hn
 71599      exact ⟨hz,hs,hn⟩
 71600    have htarget : ContinuousAt
 71601        (fun z : (E × ℝ) × ℝ => (z.1.1,z.2)) ((q,T),T) := by fun_prop
 71602    have hinit : ContinuousAt (fun z : (E × ℝ) × ℝ => F.flow z.1) ((q,T),T) :=
 71603      hFc.comp (f := Prod.fst) continuousAt_fst
 71604    have hargs : ContinuousAt
 71605        (fun z : (E × ℝ) × ℝ => (F.flow z.1,z.2-z.1.2)) ((q,T),T) :=
 71606      hinit.prodMk (continuousAt_snd.sub continuousAt_fst.snd)
 71607    have hFgood : ∀ᶠ z in 𝓝 (q,T),
 71608        z∈Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius ∧ F.flow z∈S := by
 71609      filter_upwards [hFD,hFS] with z hz hs
 71610      exact ⟨hz,hs⟩
 71611    have hFpull := htarget.eventually hFgood
 71612    have hGpull : ∀ᶠ z : (E × ℝ) × ℝ in 𝓝 ((q,T),T),
 71613        (F.flow z.1,z.2-z.1.2)∈Metric.ball y G.radius ×ˢ Ioo (-G.radius) G.radius ∧
 71614        G.flow (F.flow z.1,z.2-z.1.2)∈S ∧
 71615        ContDiffAt ℝ n G.flow (F.flow z.1,z.2-z.1.2) := by
 71616      have ha : Tendsto (fun z : (E × ℝ) × ℝ => (F.flow z.1,z.2-z.1.2))
 71617          (𝓝 ((q,T),T)) (𝓝 (y,(0:ℝ))) := by
 71618        simpa only [sub_self,y] using hargs.tendsto
 71619      exact ha.eventually hGgood
 71620    let P := fun (a : E) (b c : ℝ) =>
 71621      (a,c)∈Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius ∧ F.flow (a,c)∈S ∧
 71622      (F.flow (a,b),c-b)∈Metric.ball y G.radius ×ˢ Ioo (-G.radius) G.radius ∧
 71623      G.flow (F.flow (a,b),c-b)∈S ∧ ContDiffAt ℝ n G.flow (F.flow (a,b),c-b)
 71624    have hP : ∀ᶠ z : (E × ℝ) × ℝ in 𝓝 ((q,T),T), P z.1.1 z.1.2 z.2 := by
 71625      filter_upwards [hFpull,hGpull] with z hzF hzG
 71626      exact ⟨hzF.1,hzF.2,hzG.1,hzG.2.1,hzG.2.2⟩
 71627    obtain ⟨radius,hr,hbox⟩ := eventually_flow_time_box q T P hP
 71628    have hcenter : T∈Ioo (T-radius) (T+radius) := by constructor <;> linarith
 71629    refine ⟨radius,hr,?_⟩
 71630    intro t₀ ht₀ hregular
 71631    have hbase := hbox q (Metric.mem_ball_self hr) t₀ ht₀ T hcenter
 71632    have hGat : ContDiffAt ℝ n G.flow (F.flow (q,t₀),T-t₀) := hbase.2.2.2.2
 71633    have hmap : ContDiffAt ℝ n
 71634        (fun z : E × ℝ => (F.flow (z.1,t₀),z.2-t₀)) (q,T) :=
 71635      (hregular.comp (q,T) (contDiffAt_fst.prodMk contDiffAt_const)).prodMk
 71636        (contDiffAt_snd.sub contDiffAt_const)
 71637    have hcomposition := hGat.comp (q,T) hmap
 71638    apply hcomposition.congr_of_eventuallyEq
 71639    have hdom : Metric.ball q radius ×ˢ Ioo (T-radius) (T+radius)∈𝓝 (q,T) :=
 71640      (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨Metric.mem_ball_self hr,hcenter⟩
 71641    filter_upwards [hdom] with z hz
 71642    have hderF (s : ℝ) (hs : s∈Ioo (T-radius) (T+radius)) :
 71643        HasDerivAt (fun a => F.flow (z.1,a)) (f (F.flow (z.1,s))) s ∧ F.flow (z.1,s)∈S := by
 71644      obtain ⟨hd,hfs,_,_,_⟩ := hbox z.1 hz.1 t₀ ht₀ s hs
 71645      exact ⟨F.derivative z.1 hd.1 s hd.2,hfs⟩
 71646    have hderG (s : ℝ) (hs : s∈Ioo (T-radius) (T+radius)) :
 71647        HasDerivAt (fun a => G.flow (F.flow (z.1,t₀),a-t₀))
 71648          (f (G.flow (F.flow (z.1,t₀),s-t₀))) s ∧ G.flow (F.flow (z.1,t₀),s-t₀)∈S := by
 71649      obtain ⟨_,_,hd,hgs,_⟩ := hbox z.1 hz.1 t₀ ht₀ s hs
 71650      refine ⟨?_,hgs⟩
 71651      convert (G.derivative (F.flow (z.1,t₀)) hd.1 (s-t₀) hd.2).scomp s
 71652        ((hasDerivAt_id s).sub_const t₀) using 1 <;> first | rfl | simp only [one_smul]
 71653    have hinitEq : F.flow (z.1,t₀)=G.flow (F.flow (z.1,t₀),t₀-t₀) := by
 71654      have hi := hbox z.1 hz.1 t₀ ht₀ t₀ ht₀
 71655      simpa only [sub_self] using (G.initial (F.flow (z.1,t₀)) hi.2.2.1.1).symm
 71656    have he := ODE_solution_unique_of_mem_Ioo (v := fun _ : ℝ => f) (s := fun _ : ℝ => S)
 71657      (fun _ _ => hL) ht₀ hderF hderG hinitEq
 71658    exact he hz.2
 71659  
 71660  
 71661  theorem flow_finite_regular_on_domain (F : LipschitzLocalFlow f Q p)
 71662      (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q) (n : ℕ) :
 71663      ContDiffOn ℝ n F.flow (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) := by
 71664    intro z hz
 71665    let A : Set ℝ := {t | ContDiffAt ℝ n F.flow (z.1,t)}
 71666    have hA : IsOpen A := flow_finite_regular_times_open F.flow z.1 n
 71667    have h0 : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 71668      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 71669    have hinitial : (0:ℝ)∈A := flow_finite_regular_at_initial F hQ hf z.1 hz.1 n
 71670    have hclosed : closure A ∩ Ioo (-F.radius) F.radius ⊆ A := by
 71671      intro T hTs
 71672      obtain ⟨radius,hr,htransfer⟩ := flow_finite_regular_nearby_transfer F hQ hf z.1 hz.1 T hTs.2 n
 71673      obtain ⟨t₀,ht₀,hdist⟩ := Metric.mem_closure_iff.1 hTs.1 radius hr
 71674      have ht₀I : t₀∈Ioo (T-radius) (T+radius) := by
 71675        rw [Real.dist_eq,abs_lt] at hdist
 71676        constructor <;> linarith [hdist.1,hdist.2]
 71677      exact htransfer t₀ ht₀I ht₀
 71678    have hall : Ioo (-F.radius) F.radius ⊆ A :=
 71679      isPreconnected_Ioo.subset_of_closure_inter_subset hA ⟨0,h0,hinitial⟩ hclosed
 71680    have hc : ContDiffAt ℝ n F.flow (z.1,z.2) := hall hz.2
 71681    exact hc.contDiffWithinAt
 71682  
 71683  theorem flow_smooth_on_domain (F : LipschitzLocalFlow f Q p)
 71684      (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q) :
 71685      ContDiffOn ℝ ∞ F.flow (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) :=
 71686    contDiffOn_infty.2 (flow_finite_regular_on_domain F hQ hf)
 71687  
 71688  #print axioms flow_finite_regular_on_domain
 71689  #print axioms flow_smooth_on_domain
 71690  
 71691  #print axioms eventually_flow_time_box
 71692  #print axioms flow_finite_regular_nearby_transfer
 71693  end
 71694  end ChatgptAudit.Flow017
 71695  ''',
 71696      "TGLExt/SmoothFlowControls.lean":
 71697  r'''-- ---------------------------------------------------------------------
 71698  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71699  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71700  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71701  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71702  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71703  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71704  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71705  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71706  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71707  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71708  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71709  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71710  -- ---------------------------------------------------------------------
 71711  import TGLExt.SmoothGeodesicFlow
 71712  
 71713  set_option autoImplicit false
 71714  set_option maxHeartbeats 5000000
 71715  namespace ChatgptAudit.Flow017
 71716  open Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Screen015 TGLExt
 71717  open scoped ContDiff Matrix.Norms.Elementwise
 71718  noncomputable section
 71719  
 71720  theorem zero_field_smooth_flow_control {E : Type*} [NormedAddCommGroup E]
 71721      [NormedSpace ℝ E] [CompleteSpace E] (p : E) :
 71722      ∃ F : LipschitzLocalFlow (fun _ : E => 0) univ p,
 71723        ContDiffOn ℝ ∞ F.flow (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) ∧
 71724        ∀ q∈Metric.ball p F.radius, ∀ t∈Ioo (-F.radius) F.radius, F.flow (q,t)=q := by
 71725    let V := variationalLocalFlow univ isOpen_univ (fun _ : E => 0) contDiffOn_const p (mem_univ p)
 71726    let F := projectedVariationalFlow V
 71727    refine ⟨F,flow_smooth_on_domain F isOpen_univ contDiffOn_const,?_⟩
 71728    intro q hq t ht
 71729    exact zero_field_flow_constant V q hq t ht
 71730  
 71731  theorem flat_geodesic_smooth_control (p : Phase4)
 71732      (F : LocalPhaseFlow (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) p) :
 71733      ContDiffOn ℝ ∞ F.flow (Metric.ball p F.radius ×ˢ Ioo (-F.radius) F.radius) := by
 71734    have hpoly : ContDiff ℝ ∞
 71735        (fun z : Phase4 × ℝ => (z.1.1+z.2 • z.1.2,z.1.2)) := by fun_prop
 71736    apply hpoly.contDiffOn.congr
 71737    intro z hz
 71738    exact Prod.ext (zero_connection_position_affine p F z.1 hz.1 z.2 hz.2)
 71739      (zero_connection_velocity_constant p F z.1 hz.1 z.2 hz.2)
 71740  
 71741  theorem curved_smooth_null_flow_control :
 71742      ∃ V : LocalPhaseFlow (geodesicSpray controlConformalConnection) (regularPhaseDomain univ)
 71743        (0,horizonControlDirection),
 71744        ContDiffOn ℝ ∞ V.flow
 71745          (Metric.ball (0,horizonControlDirection) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 71746        (∀ t∈Ioo (-V.radius) V.radius,
 71747          tensorQuad (controlConformalMetric (V.flow ((0,horizonControlDirection),t)).1)
 71748            (V.flow ((0,horizonControlDirection),t)).2=0) ∧
 71749        HasDerivAt (fun t => (V.flow ((0,horizonControlDirection),t)).2)
 71750          ((-2:ℝ) • horizonControlDirection) 0 := by
 71751    have hv : horizonControlDirection≠0 := by
 71752      intro he
 71753      have h0 := congrArg (fun v : Coordinate4 => v 0) he
 71754      norm_num [horizonControlDirection] at h0
 71755    let V := c1GeodesicFlow univ isOpen_univ controlConformalConnection
 71756      Screen014.expanding_connection_smooth 0 horizonControlDirection (mem_univ _) hv
 71757    have hp : ((0:Coordinate4),horizonControlDirection)∈
 71758        Metric.ball ((0:Coordinate4),horizonControlDirection) V.radius :=
 71759      Metric.mem_ball_self V.radius_positive
 71760    have hn : tensorQuad (controlConformalMetric 0) horizonControlDirection=0 := by
 71761      simpa [Screen014.expandingNullVelocity,Screen014.expandingFactor] using
 71762        Screen014.expanding_velocity_null 0
 71763    refine ⟨V,c1_geodesic_flow_smooth univ isOpen_univ controlConformalConnection
 71764      Screen014.expanding_connection_smooth 0 horizonControlDirection (mem_univ _) hv,?_,?_⟩
 71765    · intro t ht
 71766      exact geodesic_flow_null_preserved univ isOpen_univ controlConformalMetric
 71767        controlConformalConnection Screen014.expanding_metric_smooth Screen014.expanding_connection_compatible
 71768        (0,horizonControlDirection) V (0,horizonControlDirection) hp hn t ht
 71769    · have hd := geodesic_flow_velocity_derivative univ controlConformalConnection
 71770        (0,horizonControlDirection) V (0,horizonControlDirection) hp 0
 71771        ⟨neg_neg_of_pos V.radius_positive,V.radius_positive⟩
 71772      rw [V.initial _ hp,conformal_spray_acceleration_zero] at hd
 71773      exact hd
 71774  
 71775  #print axioms zero_field_smooth_flow_control
 71776  #print axioms flat_geodesic_smooth_control
 71777  #print axioms curved_smooth_null_flow_control
 71778  end
 71779  end ChatgptAudit.Flow017
 71780  ''',
 71781      "TGLExt/SmoothGeodesicFlow.lean":
 71782  r'''-- ---------------------------------------------------------------------
 71783  -- PEDRA DA BANCADA CHATGPT — ENTREGA_017 (05-06/09/2026), transposta em 06/09/2026
 71784  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71785  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71786  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71787  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71788  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71789  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71790  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71791  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71792  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71793  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71794  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71795  -- ---------------------------------------------------------------------
 71796  import TGLExt.FlowTimePropagation
 71797  
 71798  set_option autoImplicit false
 71799  set_option maxHeartbeats 5000000
 71800  namespace ChatgptAudit.Flow017
 71801  open Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Screen015
 71802  open scoped ContDiff Matrix.Norms.Elementwise
 71803  noncomputable section
 71804  
 71805  theorem phase_flow_of_variational_smooth {f : Phase4 → Phase4} {Q : Set Phase4} {p : Phase4}
 71806      (V : LipschitzLocalFlow (variationalField f) (variationalDomain Q)
 71807        (p,ContinuousLinearMap.id ℝ Phase4)) (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q) :
 71808      ContDiffOn ℝ ∞ (phaseFlowOfVariational V).flow
 71809        (Metric.ball p (phaseFlowOfVariational V).radius ×ˢ
 71810          Ioo (-(phaseFlowOfVariational V).radius) (phaseFlowOfVariational V).radius) :=
 71811    flow_smooth_on_domain (projectedVariationalFlow V) hQ hf
 71812  
 71813  theorem c1_geodesic_flow_smooth (U : Set Coordinate4) (hU : IsOpen U)
 71814      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 71815      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71816      let V := c1GeodesicFlow U hU Gamma hG x v hx hv
 71817      ContDiffOn ℝ ∞ V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) := by
 71818    dsimp only [c1GeodesicFlow]
 71819    exact phase_flow_of_variational_smooth _ (regular_phase_domain_open U hU)
 71820      ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1))
 71821  
 71822  theorem local_smooth_metric_null_geodesics (U : Set Coordinate4) (hU : IsOpen U)
 71823      (g : TensorField4) (Gamma : ConnectionField4)
 71824      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma) (hm : MetricCompatibleOn U g Gamma)
 71825      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71826      ∃ V : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) (x,v),
 71827        ContDiffOn ℝ ∞ V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 71828        ∀ q∈Metric.ball (x,v) V.radius, tensorQuad (g q.1) q.2=0 →
 71829          ∀ t∈Ioo (-V.radius) V.radius, tensorQuad (g (V.flow (q,t)).1) (V.flow (q,t)).2=0 := by
 71830    let V := c1GeodesicFlow U hU Gamma hG x v hx hv
 71831    refine ⟨V,c1_geodesic_flow_smooth U hU Gamma hG x v hx hv,?_⟩
 71832    intro q hq hn t ht
 71833    exact geodesic_flow_null_preserved U hU g Gamma hg hm (x,v) V q hq hn t ht
 71834  
 71835  theorem local_smooth_levi_civita_null_geodesics (U : Set Coordinate4) (hU : IsOpen U)
 71836      (A B : TensorField4) (hAB : ∀ y∈U, A y*B y=1) (hBA : ∀ y∈U, B y*A y=1)
 71837      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 71838      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 71839      ∃ V : LocalPhaseFlow (geodesicSpray (frameLeviCivita A B)) (regularPhaseDomain U) (x,v),
 71840        ContDiffOn ℝ ∞ V.flow (Metric.ball (x,v) V.radius ×ˢ Ioo (-V.radius) V.radius) ∧
 71841        ∀ q∈Metric.ball (x,v) V.radius, tensorQuad (frameMetricField A q.1) q.2=0 →
 71842          ∀ t∈Ioo (-V.radius) V.radius,
 71843            tensorQuad (frameMetricField A (V.flow (q,t)).1) (V.flow (q,t)).2=0 := by
 71844    have hg := frame_metric_smooth U A hA
 71845    have hm : MetricCompatibleOn U (frameMetricField A) (frameLeviCivita A B) :=
 71846      levi_civita_field_metric_compatible U hU (frameMetricField A) (inverseFrameMetricField B)
 71847        (fun y _ => frame_metric_symmetric A y)
 71848        (fun y hy => inverse_frame_metric_left A B y (hAB y hy) (hBA y hy))
 71849        (fun y hy => inverse_frame_metric_right A B y (hAB y hy) (hBA y hy))
 71850    exact local_smooth_metric_null_geodesics U hU (frameMetricField A) (frameLeviCivita A B) hg
 71851      (levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 71852        hg (inverse_frame_metric_smooth U B hB)) hm x v hx hv
 71853  
 71854  #print axioms phase_flow_of_variational_smooth
 71855  #print axioms c1_geodesic_flow_smooth
 71856  #print axioms local_smooth_metric_null_geodesics
 71857  #print axioms local_smooth_levi_civita_null_geodesics
 71858  end
 71859  end ChatgptAudit.Flow017
 71860  ''',
 71861      "TGLExt/CongruenceScreenIntegration.lean":
 71862  r'''-- ---------------------------------------------------------------------
 71863  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 71864  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71865  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71866  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71867  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71868  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71869  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71870  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71871  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71872  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71873  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71874  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71875  -- ---------------------------------------------------------------------
 71876  import TGLExt.ConstructedNullCongruence
 71877  
 71878  set_option autoImplicit false
 71879  set_option maxHeartbeats 7000000
 71880  namespace ChatgptAudit.Flow018
 71881  open Matrix Filter Topology Set ChatgptAudit.Screen014
 71882  open scoped ContDiff Matrix.Norms.Elementwise
 71883  noncomputable section
 71884  
 71885  theorem constructed_congruence_transported_screen (U : Set Coordinate4) (hU : IsOpen U)
 71886      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 71887      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 71888      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 71889      (hn : tensorQuad (frameMetricField A p) v=0) :
 71890      ∃ N : Set Coordinate4, IsOpen N ∧ N⊆U ∧ p∈N ∧
 71891        ∃ V : VectorField4, SmoothVectorOn N V ∧ V p=v ∧
 71892          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (frameMetricField A x) (V x)=0) ∧
 71893          EqOn (vectorAcceleration (frameLeviCivita A B) V) (fun _ => 0) N ∧
 71894          ∃ curve : ℝ → Coordinate4, curve 0=p ∧ HasDerivAt curve v 0 ∧
 71895            ∃ S : GeometricScreenAlong (frameMetricField A) (frameLeviCivita A B) V curve,
 71896              screenGram (frameMetricField A p) (S.vectors 0)=-1 ∧
 71897              ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (inducedArea (frameMetricField A) curve S.vectors)
 71898                (vectorExpansion (frameLeviCivita A B) V (curve t)*
 71899                  inducedArea (frameMetricField A) curve S.vectors t) t := by
 71900    obtain ⟨N,hN,hNU,hpN,V,hV,hVp,hvN,hnN,hgeo⟩ :=
 71901      local_levi_civita_null_congruence U hU A B hAB hBA hA hB p v hp hv hn
 71902    refine ⟨N,hN,hNU,hpN,V,hV,hVp,hvN,hnN,hgeo,?_⟩
 71903    obtain ⟨curve,hcp,hcv,S,hGram,hArea⟩ :=
 71904      local_levi_civita_transported_screen N hN A B V
 71905        (fun x hx => hAB x (hNU hx)) (fun x hx => hBA x (hNU hx))
 71906        (fun a b => (hA a b).mono hNU) (fun a b => (hB a b).mono hNU)
 71907        hV hnN hgeo p hpN (hvN p hpN)
 71908    exact ⟨curve,hcp,by simpa only [hVp] using hcv,S,hGram,hArea⟩
 71909  
 71910  #print axioms constructed_congruence_transported_screen
 71911  end
 71912  end ChatgptAudit.Flow018
 71913  ''',
 71914      "TGLExt/ConstructedNullCongruence.lean":
 71915  r'''-- ---------------------------------------------------------------------
 71916  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
````
