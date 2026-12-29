<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 57 de 484 · reading edition, part 57 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 71.917 a 73.181 do um.py; bytes [4050538, 4121678) da fonte (o original exato desta faixa: `curl -L -r 4050538-4121677 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0056.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0058.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0057.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 71917  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71918  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71919  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71920  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71921  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71922  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 71923  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 71924  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 71925  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 71926  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 71927  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 71928  -- ---------------------------------------------------------------------
 71929  import TGLExt.NullCongruenceField
 71930  
 71931  set_option autoImplicit false
 71932  set_option maxHeartbeats 7000000
 71933  namespace ChatgptAudit.Flow018
 71934  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017
 71935    ChatgptAudit.Screen014 ChatgptAudit.Screen015
 71936  open scoped ContDiff Matrix.Norms.Elementwise
 71937  noncomputable section
 71938  
 71939  theorem local_null_congruence_from_seed (U : Set Coordinate4) (hU : IsOpen U)
 71940      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 71941      (hG : SmoothConnectionOn U Gamma) (hm : MetricCompatibleOn U g Gamma)
 71942      (W : VectorField4) (hW : ContDiffOn ℝ ∞ W U)
 71943      (hn : ∀ x∈U, tensorQuad (g x) (W x)=0)
 71944      (p v : Coordinate4) (hp : p∈U) (hv : v≠0) (hWp : W p=v) :
 71945      ∃ N : Set Coordinate4, IsOpen N ∧ N⊆U ∧ p∈N ∧
 71946        ∃ V : VectorField4, SmoothVectorOn N V ∧ V p=v ∧
 71947          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (g x) (V x)=0) ∧
 71948          EqOn (vectorAcceleration Gamma V) (fun _ => 0) N := by
 71949    obtain ⟨ell,hell⟩ := exists_normalized_covector v hv
 71950    let F := variationalLocalFlow (regularPhaseDomain U) (regular_phase_domain_open U hU)
 71951      (geodesicSpray Gamma) ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1))
 71952      (p,v) ⟨hp,hv⟩
 71953    let C := smoothLocalChart (shootingPosition F ell W) (shootingDomain F ell W)
 71954      (shooting_domain_open F ell W) (shooting_phase_smooth F ell W hU hG hW).fst 0
 71955      (shooting_domain_zero F ell W hU hW hp hWp)
 71956      (shooting_position_derivative_zero F ell W hU hG hW hp hWp)
 71957    refine ⟨C.chart.target,C.chart.open_target,congruence_target_subset F ell W C,
 71958      congruence_base_mem F ell W C hWp,shootingCongruence F ell W C,
 71959      congruence_smooth F ell W C hU hG hW,congruence_base_value F ell W C hWp,
 71960      congruence_nonzero F ell W C,congruence_null F ell W C g hU hg hm hn,
 71961      congruence_geodesic F ell W C hell hU hG hW⟩
 71962  
 71963  theorem local_levi_civita_null_congruence (U : Set Coordinate4) (hU : IsOpen U)
 71964      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 71965      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 71966      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 71967      (hn : tensorQuad (frameMetricField A p) v=0) :
 71968      ∃ N : Set Coordinate4, IsOpen N ∧ N⊆U ∧ p∈N ∧
 71969        ∃ V : VectorField4, SmoothVectorOn N V ∧ V p=v ∧
 71970          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (frameMetricField A x) (V x)=0) ∧
 71971          EqOn (vectorAcceleration (frameLeviCivita A B) V) (fun _ => 0) N := by
 71972    have hg := frame_metric_smooth U A hA
 71973    have hG : SmoothConnectionOn U (frameLeviCivita A B) :=
 71974      levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 71975        hg (inverse_frame_metric_smooth U B hB)
 71976    have hm : MetricCompatibleOn U (frameMetricField A) (frameLeviCivita A B) :=
 71977      levi_civita_field_metric_compatible U hU (frameMetricField A) (inverseFrameMetricField B)
 71978        (fun x _ => frame_metric_symmetric A x)
 71979        (fun x hx => inverse_frame_metric_left A B x (hAB x hx) (hBA x hx))
 71980        (fun x hx => inverse_frame_metric_right A B x (hAB x hx) (hBA x hx))
 71981    exact local_null_congruence_from_seed U hU (frameMetricField A) (frameLeviCivita A B)
 71982      hg hG hm (transportedNullSeed A B p v) (transported_seed_smooth U A B hB p v)
 71983      (fun x hx => transported_seed_null A B p v x (hAB x hx) hn)
 71984      p v hp hv (transported_seed_initial A B p v (hBA p hp))
 71985  
 71986  #print axioms local_null_congruence_from_seed
 71987  #print axioms local_levi_civita_null_congruence
 71988  end
 71989  end ChatgptAudit.Flow018
 71990  ''',
 71991      "TGLExt/GeodesicShooting.lean":
 71992  r'''-- ---------------------------------------------------------------------
 71993  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 71994  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 71995  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 71996  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 71997  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 71998  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 71999  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72000  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72001  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72002  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72003  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72004  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72005  -- ---------------------------------------------------------------------
 72006  import TGLExt.TransverseInitialData
 72007  
 72008  set_option autoImplicit false
 72009  set_option maxHeartbeats 7000000
 72010  namespace ChatgptAudit.Flow018
 72011  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017 ChatgptAudit.Screen015
 72012  open scoped ContDiff Matrix.Norms.Elementwise
 72013  noncomputable section
 72014  
 72015  def shootingInput (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ) (W : VectorField4)
 72016      (z : Coordinate4) : Phase4 × ℝ :=
 72017    ((initialPosition p v ell z,W (initialPosition p v ell z)),ell z)
 72018  
 72019  variable {U : Set Coordinate4} {Gamma : ConnectionField4} {p v : Coordinate4}
 72020    (F : LipschitzLocalFlow (variationalField (geodesicSpray Gamma))
 72021      (variationalDomain (regularPhaseDomain U)) ((p,v),ContinuousLinearMap.id ℝ Phase4))
 72022    (ell : Coordinate4 →L[ℝ] ℝ) (W : VectorField4)
 72023  
 72024  def shootingPhase (z : Coordinate4) : Phase4 :=
 72025    flowSolution F (shootingInput p v ell W z).1 (shootingInput p v ell W z).2
 72026  
 72027  def shootingPosition (z : Coordinate4) : Coordinate4 := (shootingPhase F ell W z).1
 72028  def shootingVelocity (z : Coordinate4) : Coordinate4 := (shootingPhase F ell W z).2
 72029  
 72030  def shootingDomain : Set Coordinate4 :=
 72031    interior {z | initialPosition p v ell z∈U ∧
 72032      shootingInput p v ell W z∈Metric.ball (p,v) F.radius ×ˢ Ioo (-F.radius) F.radius}
 72033  
 72034  theorem shooting_input_zero (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72035      (W : VectorField4) (hWp : W p=v) :
 72036      shootingInput p v ell W 0=((p,v),(0:ℝ)) := by
 72037    simp [shootingInput,initialPosition,hWp]
 72038  
 72039  theorem shooting_phase_zero (hWp : W p=v) : shootingPhase F ell W 0=(p,v) := by
 72040    simp only [shootingPhase,shooting_input_zero p v ell W hWp]
 72041    exact flow_solution_initial F (p,v) (Metric.mem_ball_self F.radius_positive)
 72042  
 72043  theorem shooting_domain_open : IsOpen (shootingDomain F ell W) := isOpen_interior
 72044  
 72045  theorem shooting_domain_zero (hU : IsOpen U) (hW : ContDiffOn ℝ ∞ W U)
 72046      (hp : p∈U) (hWp : W p=v) : (0:Coordinate4)∈shootingDomain F ell W := by
 72047    have hP := (initial_position_smooth p v ell).continuous.continuousAt (x := (0:Coordinate4))
 72048    have hWpC : ContinuousAt W (initialPosition p v ell 0) := by
 72049      simpa only [initialPosition,map_zero,add_zero] using
 72050        ((hW p hp).contDiffAt (hU.mem_nhds hp)).continuousAt
 72051    have hI : ContinuousAt (shootingInput p v ell W) 0 :=
 72052      (hP.prodMk (hWpC.comp (f := initialPosition p v ell) hP)).prodMk ell.continuous.continuousAt
 72053    have hDU : U∈𝓝 (initialPosition p v ell 0) := by
 72054      simpa only [initialPosition,map_zero,add_zero] using hU.mem_nhds hp
 72055    have hDF : Metric.ball (p,v) F.radius ×ˢ Ioo (-F.radius) F.radius∈𝓝 (shootingInput p v ell W 0) := by
 72056      rw [shooting_input_zero p v ell W hWp]
 72057      exact (Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds
 72058        ⟨Metric.mem_ball_self F.radius_positive,neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 72059    apply mem_interior_iff_mem_nhds.2
 72060    filter_upwards [hP.eventually hDU,hI.eventually hDF] with z hzU hzF
 72061    exact ⟨hzU,hzF⟩
 72062  
 72063  theorem shooting_input_smooth (hW : ContDiffOn ℝ ∞ W U) :
 72064      ContDiffOn ℝ ∞ (shootingInput p v ell W) (shootingDomain F ell W) := by
 72065    have hP : ContDiffOn ℝ ∞ (initialPosition p v ell) (shootingDomain F ell W) :=
 72066      (initial_position_smooth p v ell).contDiffOn
 72067    exact (hP.prodMk (hW.comp hP (fun _ hz => (interior_subset hz).1))).prodMk ell.contDiff.contDiffOn
 72068  
 72069  theorem shooting_phase_smooth (hU : IsOpen U) (hG : SmoothConnectionOn U Gamma)
 72070      (hW : ContDiffOn ℝ ∞ W U) :
 72071      ContDiffOn ℝ ∞ (shootingPhase F ell W) (shootingDomain F ell W) := by
 72072    have hs := flow_smooth_on_domain (projectedVariationalFlow F) (regular_phase_domain_open U hU)
 72073      ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1))
 72074    exact hs.comp (shooting_input_smooth F ell W hW) (fun _ hz => (interior_subset hz).2)
 72075  
 72076  theorem shooting_regular (z : Coordinate4) (hz : z∈shootingDomain F ell W) :
 72077      shootingPosition F ell W z∈U ∧ shootingVelocity F ell W z≠0 := by
 72078    have hd := (interior_subset hz).2
 72079    exact flow_solution_stays F (shootingInput p v ell W z).1 hd.1 (shootingInput p v ell W z).2 hd.2
 72080  
 72081  theorem shooting_null (g : TensorField4) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 72082      (hm : MetricCompatibleOn U g Gamma)
 72083      (hn : ∀ x∈U, tensorQuad (g x) (W x)=0)
 72084      (z : Coordinate4) (hz : z∈shootingDomain F ell W) :
 72085      tensorQuad (g (shootingPosition F ell W z)) (shootingVelocity F ell W z)=0 := by
 72086    have hd := (interior_subset hz).2
 72087    exact geodesic_flow_null_preserved U hU g Gamma hg hm (p,v) (phaseFlowOfVariational F)
 72088      (shootingInput p v ell W z).1 hd.1
 72089      (hn (initialPosition p v ell z) (interior_subset hz).1)
 72090      (shootingInput p v ell W z).2 hd.2
 72091  
 72092  
 72093  theorem shooting_position_derivative_zero (hU : IsOpen U) (hG : SmoothConnectionOn U Gamma)
 72094      (hW : ContDiffOn ℝ ∞ W U) (hp : p∈U) (hWp : W p=v) :
 72095      HasFDerivAt (shootingPosition F ell W) (ContinuousLinearMap.id ℝ Coordinate4) 0 := by
 72096    let P := transverseProjection v ell
 72097    let L := (P.prod ((fderiv ℝ W p).comp P)).prod ell
 72098    have hP : HasFDerivAt (initialPosition p v ell) P 0 := P.hasFDerivAt.const_add p
 72099    have hWd : HasFDerivAt W (fderiv ℝ W p) (initialPosition p v ell 0) := by
 72100      simpa only [initialPosition,map_zero,add_zero] using
 72101        (((hW p hp).contDiffAt (hU.mem_nhds hp)).differentiableAt (by simp)).hasFDerivAt
 72102    have hI : HasFDerivAt (shootingInput p v ell W) L 0 :=
 72103      (hP.prodMk (hWd.comp 0 hP)).prodMk ell.hasFDerivAt
 72104    have hbase : (p,v)∈Metric.ball (p,v) F.radius := Metric.mem_ball_self F.radius_positive
 72105    have hzero : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 72106      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 72107    have hFlow : HasFDerivAt (fun z : Phase4 × ℝ => flowSolution F z.1 z.2)
 72108        (flowJointDerivative F (p,v) 0) (shootingInput p v ell W 0) := by
 72109      rw [shooting_input_zero p v ell W hWp]
 72110      exact (flow_joint_hasStrictFDerivAt F (regular_phase_domain_open U hU)
 72111        ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1)) (p,v) hbase 0 hzero).hasFDerivAt
 72112    have hd : HasFDerivAt (shootingPosition F ell W)
 72113        ((ContinuousLinearMap.fst ℝ Coordinate4 Coordinate4).comp
 72114          ((flowJointDerivative F (p,v) 0).comp L)) 0 :=
 72115      (ContinuousLinearMap.fst ℝ Coordinate4 Coordinate4).hasFDerivAt.comp 0 (hFlow.comp 0 hI)
 72116    have he : (ContinuousLinearMap.fst ℝ Coordinate4 Coordinate4).comp
 72117        ((flowJointDerivative F (p,v) 0).comp L)=ContinuousLinearMap.id ℝ Coordinate4 := by
 72118      apply ContinuousLinearMap.ext
 72119      intro h
 72120      change ((flowJointDerivative F (p,v) 0) (L h)).1=h
 72121      simp only [flowJointDerivative,ContinuousLinearMap.coprod_apply,
 72122        flow_variation_initial F (p,v) hbase,flow_solution_initial F (p,v) hbase]
 72123      change P h+ell h • v=h
 72124      exact transverse_projection_decomposition v ell h
 72125    rwa [he] at hd
 72126  
 72127  theorem shooting_position_along_time (hell : ell v=1)
 72128      (z : Coordinate4) (hz : z∈shootingDomain F ell W) :
 72129      HasDerivAt (fun s : ℝ => shootingPosition F ell W (z+s • v))
 72130        (shootingVelocity F ell W z) 0 := by
 72131    have hd := (interior_subset hz).2
 72132    have hder := geodesic_flow_position_derivative U Gamma (p,v) (phaseFlowOfVariational F)
 72133      (shootingInput p v ell W z).1 hd.1 (ell z) hd.2
 72134    have ht : HasDerivAt (fun s : ℝ => ell z+s) 1 0 :=
 72135      (hasDerivAt_id 0).const_add (ell z)
 72136    have hh := hder.scomp_of_eq 0 ht (by simp)
 72137    have heq : (fun s : ℝ => shootingPosition F ell W (z+s • v)) =
 72138        (fun s : ℝ => (flowSolution F (shootingInput p v ell W z).1 (ell z+s)).1) := by
 72139      funext s
 72140      simp only [shootingPosition,shootingPhase,shootingInput,
 72141        initial_position_shift p v ell hell z s,initial_time_shift v ell hell z s]
 72142    rw [heq]
 72143    convert hh using 1 <;> first | rfl | (simp only [one_smul]; rfl)
 72144  
 72145  theorem shooting_velocity_along_time (hell : ell v=1)
 72146      (z : Coordinate4) (hz : z∈shootingDomain F ell W) :
 72147      HasDerivAt (fun s : ℝ => shootingVelocity F ell W (z+s • v))
 72148        (sprayAcceleration Gamma (shootingPosition F ell W z) (shootingVelocity F ell W z)) 0 := by
 72149    have hd := (interior_subset hz).2
 72150    have hder := geodesic_flow_velocity_derivative U Gamma (p,v) (phaseFlowOfVariational F)
 72151      (shootingInput p v ell W z).1 hd.1 (ell z) hd.2
 72152    have ht : HasDerivAt (fun s : ℝ => ell z+s) 1 0 :=
 72153      (hasDerivAt_id 0).const_add (ell z)
 72154    have hh := hder.scomp_of_eq 0 ht (by simp)
 72155    have heq : (fun s : ℝ => shootingVelocity F ell W (z+s • v)) =
 72156        (fun s : ℝ => (flowSolution F (shootingInput p v ell W z).1 (ell z+s)).2) := by
 72157      funext s
 72158      simp only [shootingVelocity,shootingPhase,shootingInput,
 72159        initial_position_shift p v ell hell z s,initial_time_shift v ell hell z s]
 72160    rw [heq]
 72161    convert hh using 1 <;> first | rfl | (simp only [one_smul]; rfl)
 72162  
 72163  #print axioms shooting_position_derivative_zero
 72164  #print axioms shooting_position_along_time
 72165  #print axioms shooting_velocity_along_time
 72166  
 72167  #print axioms shooting_input_zero
 72168  #print axioms shooting_phase_zero
 72169  #print axioms shooting_domain_open
 72170  #print axioms shooting_domain_zero
 72171  #print axioms shooting_input_smooth
 72172  #print axioms shooting_phase_smooth
 72173  #print axioms shooting_regular
 72174  #print axioms shooting_null
 72175  end
 72176  end ChatgptAudit.Flow018
 72177  ''',
 72178      "TGLExt/NullCongruenceControls.lean":
 72179  r'''-- ---------------------------------------------------------------------
 72180  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 72181  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72182  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72183  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72184  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72185  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72186  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72187  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72188  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72189  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72190  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72191  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72192  -- ---------------------------------------------------------------------
 72193  import TGLExt.CongruenceScreenIntegration
 72194  
 72195  set_option autoImplicit false
 72196  set_option maxHeartbeats 7000000
 72197  namespace ChatgptAudit.Flow018
 72198  open Matrix Filter Topology Set ChatgptAudit.Screen014 ChatgptAudit.Screen015 TGLExt
 72199  open scoped ContDiff Matrix.Norms.Elementwise
 72200  noncomputable section
 72201  
 72202  theorem control_direction_nonzero : horizonControlDirection≠0 := by
 72203    intro he
 72204    have h0 := congrArg (fun v : Coordinate4 => v 0) he
 72205    norm_num [horizonControlDirection] at h0
 72206  
 72207  theorem flat_constructed_congruence_control :
 72208      ∃ N : Set Coordinate4, IsOpen N ∧ (0:Coordinate4)∈N ∧
 72209        ∃ V : VectorField4, SmoothVectorOn N V ∧ V 0=horizonControlDirection ∧
 72210          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad eta4 (V x)=0) ∧
 72211          EqOn (vectorAcceleration (frameLeviCivita (fun _ => 1) (fun _ => 1)) V)
 72212            (fun _ => 0) N := by
 72213    have hn : tensorQuad (frameMetricField (fun _ => 1) 0) horizonControlDirection=0 := by
 72214      norm_num [frameMetricField,horizonControlDirection,tensorQuad,eta4,Matrix.mulVec,
 72215        dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 72216    obtain ⟨N,hN,_,h0,V,hV,hVp,hvN,hnN,hgeo⟩ :=
 72217      local_levi_civita_null_congruence univ isOpen_univ (fun _ => 1) (fun _ => 1)
 72218        (fun _ _ => by simp) (fun _ _ => by simp)
 72219        (fun _ _ => contDiffOn_const) (fun _ _ => contDiffOn_const)
 72220        0 horizonControlDirection (mem_univ _) control_direction_nonzero hn
 72221    refine ⟨N,hN,h0,V,hV,hVp,hvN,?_,hgeo⟩
 72222    intro x hx
 72223    simpa only [frameMetricField,Matrix.transpose_one,one_mul,mul_one] using hnN x hx
 72224  
 72225  theorem curved_constructed_congruence_control :
 72226      (∃ N : Set Coordinate4, IsOpen N ∧ (0:Coordinate4)∈N ∧
 72227        ∃ V : VectorField4, SmoothVectorOn N V ∧ V 0=horizonControlDirection ∧
 72228          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (controlConformalMetric x) (V x)=0) ∧
 72229          EqOn (vectorAcceleration controlConformalConnection V) (fun _ => 0) N) ∧
 72230      coordinateCurvature controlConformalConnection (0:Coordinate4) 1 2 1 2=1 := by
 72231    have hseed : expandingNullVelocity (0:Coordinate4)=horizonControlDirection := by
 72232      simp [expandingNullVelocity,expandingFactor]
 72233    obtain ⟨N,hN,_,h0,V,hV,hVp,hvN,hnN,hgeo⟩ :=
 72234      local_null_congruence_from_seed univ isOpen_univ controlConformalMetric
 72235        controlConformalConnection expanding_metric_smooth expanding_connection_smooth
 72236        expanding_connection_compatible expandingNullVelocity (contDiffOn_pi.2 expanding_velocity_smooth)
 72237        (fun x _ => expanding_velocity_null x) 0 horizonControlDirection (mem_univ _)
 72238        control_direction_nonzero hseed
 72239    exact ⟨⟨N,hN,h0,V,hV,hVp,hvN,hnN,hgeo⟩,expanding_background_curvature⟩
 72240  
 72241  theorem geodesic_nullity_does_not_force_zero_expansion :
 72242      SmoothVectorOn univ expandingNullVelocity ∧
 72243      (∀ x, expandingNullVelocity x≠0) ∧
 72244      (∀ x, tensorQuad (controlConformalMetric x) (expandingNullVelocity x)=0) ∧
 72245      (∀ x, vectorAcceleration controlConformalConnection expandingNullVelocity x=0) ∧
 72246      vectorExpansion controlConformalConnection expandingNullVelocity 0=2 := by
 72247    refine ⟨expanding_velocity_smooth,?_,expanding_velocity_null,expanding_velocity_geodesic,?_⟩
 72248    · intro x
 72249      exact smul_ne_zero (Real.exp_ne_zero _) control_direction_nonzero
 72250    · rw [expanding_velocity_expansion]
 72251      simp [expandingFactor]
 72252  
 72253  #print axioms control_direction_nonzero
 72254  #print axioms flat_constructed_congruence_control
 72255  #print axioms curved_constructed_congruence_control
 72256  #print axioms geodesic_nullity_does_not_force_zero_expansion
 72257  end
 72258  end ChatgptAudit.Flow018
 72259  ''',
 72260      "TGLExt/NullCongruenceField.lean":
 72261  r'''-- ---------------------------------------------------------------------
 72262  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 72263  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72264  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72265  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72266  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72267  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72268  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72269  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72270  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72271  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72272  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72273  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72274  -- ---------------------------------------------------------------------
 72275  import TGLExt.GeodesicShooting
 72276  import TGLExt.ShootingLocalInverse
 72277  
 72278  set_option autoImplicit false
 72279  set_option maxHeartbeats 7000000
 72280  namespace ChatgptAudit.Flow018
 72281  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017
 72282    ChatgptAudit.Screen014 ChatgptAudit.Screen015
 72283  open scoped ContDiff Matrix.Norms.Elementwise
 72284  noncomputable section
 72285  
 72286  variable {U : Set Coordinate4} {Gamma : ConnectionField4} {p v : Coordinate4}
 72287    (F : LipschitzLocalFlow (variationalField (geodesicSpray Gamma))
 72288      (variationalDomain (regularPhaseDomain U)) ((p,v),ContinuousLinearMap.id ℝ Phase4))
 72289    (ell : Coordinate4 →L[ℝ] ℝ) (W : VectorField4)
 72290    (C : SmoothLocalChart (shootingPosition F ell W) (shootingDomain F ell W) 0)
 72291  
 72292  def shootingCongruence (x : Coordinate4) : Coordinate4 :=
 72293    shootingVelocity F ell W (C.chart.symm x)
 72294  
 72295  theorem chart_position_inverse (x : Coordinate4) (hx : x∈C.chart.target) :
 72296      shootingPosition F ell W (C.chart.symm x)=x := by
 72297    simpa only [C.map_eq] using C.chart.right_inv hx
 72298  
 72299  theorem congruence_smooth (hU : IsOpen U) (hG : SmoothConnectionOn U Gamma)
 72300      (hW : ContDiffOn ℝ ∞ W U) :
 72301      SmoothVectorOn C.chart.target (shootingCongruence F ell W C) := by
 72302    have hs := (shooting_phase_smooth F ell W hU hG hW).snd
 72303    have hv : ContDiffOn ℝ ∞ (shootingCongruence F ell W C) C.chart.target :=
 72304      hs.comp C.inverse_smooth (fun _ hx => C.source_subset (C.chart.map_target hx))
 72305    exact contDiffOn_pi.1 hv
 72306  
 72307  theorem congruence_target_subset : C.chart.target ⊆ U := by
 72308    intro x hx
 72309    have hr := (shooting_regular F ell W (C.chart.symm x)
 72310      (C.source_subset (C.chart.map_target hx))).1
 72311    rwa [chart_position_inverse F ell W C x hx] at hr
 72312  
 72313  theorem congruence_nonzero (x : Coordinate4) (hx : x∈C.chart.target) :
 72314      shootingCongruence F ell W C x≠0 :=
 72315    (shooting_regular F ell W (C.chart.symm x)
 72316      (C.source_subset (C.chart.map_target hx))).2
 72317  
 72318  theorem congruence_base_mem (hWp : W p=v) : p∈C.chart.target := by
 72319    have hxp : shootingPosition F ell W 0=p :=
 72320      congrArg Prod.fst (shooting_phase_zero F ell W hWp)
 72321    have hpC : C.chart (0:Coordinate4)=p := by rw [C.map_eq]; exact hxp
 72322    simpa only [hpC] using C.chart.map_source C.base_mem
 72323  
 72324  theorem congruence_base_value (hWp : W p=v) :
 72325      shootingCongruence F ell W C p=v := by
 72326    have hxp : shootingPosition F ell W 0=p :=
 72327      congrArg Prod.fst (shooting_phase_zero F ell W hWp)
 72328    change shootingVelocity F ell W (C.chart.symm p)=v
 72329    have hpC : C.chart (0:Coordinate4)=p := by rw [C.map_eq]; exact hxp
 72330    have hi : C.chart.symm p=0 := by
 72331      simpa only [hpC] using C.chart.left_inv C.base_mem
 72332    rw [hi]
 72333    exact congrArg Prod.snd (shooting_phase_zero F ell W hWp)
 72334  
 72335  theorem congruence_null (g : TensorField4) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 72336      (hm : MetricCompatibleOn U g Gamma) (hn : ∀ x∈U, tensorQuad (g x) (W x)=0)
 72337      (x : Coordinate4) (hx : x∈C.chart.target) :
 72338      tensorQuad (g x) (shootingCongruence F ell W C x)=0 := by
 72339    have hn' := shooting_null F ell W g hU hg hm hn (C.chart.symm x)
 72340      (C.source_subset (C.chart.map_target hx))
 72341    rwa [chart_position_inverse F ell W C x hx] at hn'
 72342  
 72343  theorem congruence_geodesic (hell : ell v=1) (hU : IsOpen U)
 72344      (hG : SmoothConnectionOn U Gamma) (hW : ContDiffOn ℝ ∞ W U) :
 72345      EqOn (vectorAcceleration Gamma (shootingCongruence F ell W C)) (fun _ => 0)
 72346        C.chart.target := by
 72347    intro x hx
 72348    let V := shootingCongruence F ell W C
 72349    let z := C.chart.symm x
 72350    have hz : z∈C.chart.source := C.chart.map_target hx
 72351    have hzD : z∈shootingDomain F ell W := C.source_subset hz
 72352    let c := fun s : ℝ => shootingPosition F ell W (z+s • v)
 72353    have hcx : c 0=x := by
 72354      simpa only [c,zero_smul,add_zero] using chart_position_inverse F ell W C x hx
 72355    have hc : HasDerivAt c (V (c 0)) 0 := by
 72356      rw [hcx]
 72357      exact shooting_position_along_time F ell W hell z hzD
 72358    have hVD : ∀ a, DifferentiableAt ℝ (fun y => V y a) (c 0) := by
 72359      rw [hcx]
 72360      exact smooth_vector_differentiableAt C.chart.target C.chart.open_target V
 72361        (congruence_smooth F ell W C hU hG hW) x hx
 72362    have h1 := velocity_along_flow_derivative Gamma V c 0 hVD hc
 72363    have heq : (fun s : ℝ => V (c s)) =ᶠ[𝓝 0]
 72364        (fun s : ℝ => shootingVelocity F ell W (z+s • v)) := by
 72365      have ht : ContinuousAt (fun s : ℝ => z+s • v) 0 := by fun_prop
 72366      have he : ∀ᶠ s : ℝ in 𝓝 0, z+s • v∈C.chart.source :=
 72367        ht.eventually (by simpa only [zero_smul,add_zero] using C.chart.open_source.eventually_mem hz)
 72368      filter_upwards [he] with s hs
 72369      change shootingVelocity F ell W
 72370        (C.chart.symm (shootingPosition F ell W (z+s • v)))=_
 72371      have hi : C.chart.symm (shootingPosition F ell W (z+s • v))=z+s • v := by
 72372        simpa only [C.map_eq] using C.chart.left_inv hs
 72373      exact congrArg (shootingVelocity F ell W) hi
 72374    have h2 := shooting_velocity_along_time F ell W hell z hzD
 72375    have hid := h1.unique (h2.congr_of_eventuallyEq heq)
 72376    rw [hcx] at hid
 72377    change (transportGenerator Gamma V x).mulVec (V x)=
 72378      sprayAcceleration Gamma (shootingPosition F ell W z) (V x) at hid
 72379    rw [chart_position_inverse F ell W C x hx] at hid
 72380    change (transportGenerator Gamma V x).mulVec (V x)=
 72381      -((connectionAlong Gamma x (V x)).mulVec (V x)) at hid
 72382    rw [transportGenerator,Matrix.sub_mulVec] at hid
 72383    change (covariantVectorGradient Gamma V x).mulVec (V x)=0
 72384    simpa only [neg_add_cancel] using (sub_eq_iff_eq_add).mp hid
 72385  
 72386  #print axioms chart_position_inverse
 72387  #print axioms congruence_smooth
 72388  #print axioms congruence_target_subset
 72389  #print axioms congruence_nonzero
 72390  #print axioms congruence_base_mem
 72391  #print axioms congruence_base_value
 72392  #print axioms congruence_null
 72393  #print axioms congruence_geodesic
 72394  end
 72395  end ChatgptAudit.Flow018
 72396  ''',
 72397      "TGLExt/ShootingLocalInverse.lean":
 72398  r'''-- ---------------------------------------------------------------------
 72399  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 72400  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72401  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72402  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72403  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72404  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72405  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72406  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72407  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72408  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72409  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72410  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72411  -- ---------------------------------------------------------------------
 72412  import TGLExt.SmoothFlowControls
 72413  import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
 72414  import Mathlib.Topology.OpenPartialHomeomorph.IsImage
 72415  
 72416  set_option autoImplicit false
 72417  set_option maxHeartbeats 5000000
 72418  namespace ChatgptAudit.Flow018
 72419  open Filter Topology Set
 72420  open scoped ContDiff
 72421  noncomputable section
 72422  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
 72423  
 72424  structure SmoothLocalChart (X : E → E) (D : Set E) (a : E) where
 72425    chart : OpenPartialHomeomorph E E
 72426    map_eq : (chart : E → E)=X
 72427    source_subset : chart.source ⊆ D
 72428    base_mem : a∈chart.source
 72429    inverse_smooth : ContDiffOn ℝ ∞ chart.symm chart.target
 72430  
 72431  def smoothLocalChart (X : E → E) (D : Set E) (hD : IsOpen D)
 72432      (hf : ContDiffOn ℝ ∞ X D) (a : E) (ha : a∈D)
 72433      (hd : HasFDerivAt X (ContinuousLinearMap.id ℝ E) a) : SmoothLocalChart X D a := by
 72434    have hfa : ContDiffAt ℝ ∞ X a := (hf a ha).contDiffAt (hD.mem_nhds ha)
 72435    have hu0 : IsUnit (fderiv ℝ X a) := by
 72436      rw [hd.fderiv]
 72437      exact isUnit_one
 72438    have hunits : ∀ᶠ z in 𝓝 a, IsUnit (fderiv ℝ X z) :=
 72439      (hfa.continuousAt_fderiv (by simp)).eventually (Units.isOpen.mem_nhds hu0)
 72440    let S := interior (D ∩ {z | IsUnit (fderiv ℝ X z)})
 72441    have haS : a∈S := by
 72442      apply mem_interior_iff_mem_nhds.2
 72443      filter_upwards [hD.mem_nhds ha,hunits] with z hz hu
 72444      exact ⟨hz,hu⟩
 72445    let e := hfa.toOpenPartialHomeomorph X (f' := ContinuousLinearEquiv.refl ℝ E) hd (by simp)
 72446    let k := e.restrOpen S isOpen_interior
 72447    have haE : a∈e.source :=
 72448      hfa.mem_toOpenPartialHomeomorph_source (f' := ContinuousLinearEquiv.refl ℝ E) hd (by simp)
 72449    refine {
 72450      chart := k
 72451      map_eq := rfl
 72452      source_subset := ?_
 72453      base_mem := ⟨haE,haS⟩
 72454      inverse_smooth := ?_ }
 72455    · intro z hz
 72456      exact (interior_subset hz.2).1
 72457    · intro y hy
 72458      let z := k.symm y
 72459      have hz : z∈k.source := k.map_target hy
 72460      have hzD : z∈D := (interior_subset hz.2).1
 72461      have hzu : IsUnit (fderiv ℝ X z) := (interior_subset hz.2).2
 72462      obtain ⟨u,hu⟩ := hzu
 72463      let eD : E ≃L[ℝ] E := ContinuousLinearEquiv.ofUnit u
 72464      have hXz : ContDiffAt ℝ ∞ X z := (hf z hzD).contDiffAt (hD.mem_nhds hzD)
 72465      have hdz : HasFDerivAt (k : E → E) (eD : E →L[ℝ] E) z := by
 72466        change HasFDerivAt X (u : E →L[ℝ] E) z
 72467        rw [hu]
 72468        exact (hXz.differentiableAt (by simp)).hasFDerivAt
 72469      exact (k.contDiffAt_symm (f₀' := eD) hy hdz hXz).contDiffWithinAt
 72470  
 72471  #print axioms smoothLocalChart
 72472  end
 72473  end ChatgptAudit.Flow018
 72474  ''',
 72475      "TGLExt/TransverseInitialData.lean":
 72476  r'''-- ---------------------------------------------------------------------
 72477  -- PEDRA DA BANCADA CHATGPT — ENTREGA_018 (05-06/09/2026), transposta em 06/09/2026
 72478  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72479  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72480  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72481  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72482  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72483  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72484  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72485  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72486  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72487  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72488  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72489  -- ---------------------------------------------------------------------
 72490  import TGLExt.SmoothFlowControls
 72491  
 72492  set_option autoImplicit false
 72493  set_option maxHeartbeats 5000000
 72494  namespace ChatgptAudit.Flow018
 72495  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017 ChatgptAudit.Screen015
 72496  open scoped ContDiff Matrix.Norms.Elementwise
 72497  noncomputable section
 72498  
 72499  def transverseProjection (v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ) :
 72500      Coordinate4 →L[ℝ] Coordinate4 :=
 72501    ContinuousLinearMap.id ℝ Coordinate4-ell.smulRight v
 72502  
 72503  def initialPosition (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ) (z : Coordinate4) :
 72504      Coordinate4 := p+transverseProjection v ell z
 72505  
 72506  theorem exists_normalized_covector (v : Coordinate4) (hv : v≠0) :
 72507      ∃ ell : Coordinate4 →L[ℝ] ℝ, ell v=1 := by
 72508    have hex : ∃ j : Fin 4, v j≠0 := by
 72509      by_contra h
 72510      push Not at h
 72511      exact hv (funext h)
 72512    obtain ⟨j,hj⟩ := hex
 72513    refine ⟨(v j)⁻¹ • (ContinuousLinearMap.proj j : Coordinate4 →L[ℝ] ℝ),?_⟩
 72514    simp [hj]
 72515  
 72516  theorem transverse_projection_decomposition (v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72517      (z : Coordinate4) : transverseProjection v ell z+ell z • v=z := by
 72518    simp [transverseProjection]
 72519  
 72520  theorem transverse_projection_velocity (v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72521      (hell : ell v=1) : transverseProjection v ell v=0 := by
 72522    simp [transverseProjection,hell]
 72523  
 72524  theorem initial_position_in_section (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72525      (hell : ell v=1) (z : Coordinate4) : ell (initialPosition p v ell z-p)=0 := by
 72526    simp [initialPosition,transverseProjection,map_sub,hell]
 72527  
 72528  theorem initial_position_shift (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72529      (hell : ell v=1) (z : Coordinate4) (s : ℝ) :
 72530      initialPosition p v ell (z+s • v)=initialPosition p v ell z := by
 72531    simp only [initialPosition,map_add,map_smul,transverse_projection_velocity v ell hell,smul_zero,add_zero]
 72532  
 72533  theorem initial_time_shift (v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ)
 72534      (hell : ell v=1) (z : Coordinate4) (s : ℝ) : ell (z+s • v)=ell z+s := by
 72535    simp [map_add,map_smul,hell]
 72536  
 72537  theorem initial_position_smooth (p v : Coordinate4) (ell : Coordinate4 →L[ℝ] ℝ) :
 72538      ContDiff ℝ ∞ (initialPosition p v ell) :=
 72539    contDiff_const.add (transverseProjection v ell).contDiff
 72540  
 72541  def transportedNullSeed (A B : TensorField4) (p v : Coordinate4) (x : Coordinate4) : Coordinate4 :=
 72542    (B x).mulVec ((A p).mulVec v)
 72543  
 72544  theorem transported_seed_initial (A B : TensorField4) (p v : Coordinate4)
 72545      (hBA : B p*A p=1) : transportedNullSeed A B p v p=v := by
 72546    simp only [transportedNullSeed,Matrix.mulVec_mulVec,hBA,Matrix.one_mulVec]
 72547  
 72548  theorem transported_seed_null (A B : TensorField4) (p v x : Coordinate4)
 72549      (hAB : A x*B x=1) (hn : tensorQuad (frameMetricField A p) v=0) :
 72550      tensorQuad (frameMetricField A x) (transportedNullSeed A B p v x)=0 := by
 72551    rw [frameMetricField,tensorQuad_congruence,transportedNullSeed,Matrix.mulVec_mulVec,hAB,Matrix.one_mulVec]
 72552    simpa only [frameMetricField,tensorQuad_congruence] using hn
 72553  
 72554  theorem transported_seed_nonzero (A B : TensorField4) (p v x : Coordinate4)
 72555      (hBA : B p*A p=1) (hAB : A x*B x=1) (hv : v≠0) :
 72556      transportedNullSeed A B p v x≠0 := by
 72557    intro hz
 72558    have hh := congrArg (fun w : Coordinate4 => (A x).mulVec w) hz
 72559    rw [transportedNullSeed,Matrix.mulVec_mulVec,hAB,Matrix.one_mulVec,Matrix.mulVec_zero] at hh
 72560    have hv0 := congrArg (fun w : Coordinate4 => (B p).mulVec w) hh
 72561    rw [Matrix.mulVec_mulVec,hBA,Matrix.one_mulVec,Matrix.mulVec_zero] at hv0
 72562    exact hv hv0
 72563  
 72564  theorem transported_seed_smooth (U : Set Coordinate4) (A B : TensorField4)
 72565      (hB : SmoothMatrixOn U B) (p v : Coordinate4) :
 72566      ContDiffOn ℝ ∞ (transportedNullSeed A B p v) U := by
 72567    apply contDiffOn_pi.2
 72568    exact matrix_mulVec_smooth U B (fun _ => (A p).mulVec v) hB (fun _ => contDiffOn_const)
 72569  
 72570  #print axioms exists_normalized_covector
 72571  #print axioms transverse_projection_decomposition
 72572  #print axioms transverse_projection_velocity
 72573  #print axioms initial_position_in_section
 72574  #print axioms initial_position_shift
 72575  #print axioms initial_time_shift
 72576  #print axioms initial_position_smooth
 72577  #print axioms transported_seed_initial
 72578  #print axioms transported_seed_null
 72579  #print axioms transported_seed_nonzero
 72580  #print axioms transported_seed_smooth
 72581  end
 72582  end ChatgptAudit.Flow018
 72583  ''',
 72584      "TGLExt/EquilibriumCongruenceControls.lean":
 72585  r'''-- ---------------------------------------------------------------------
 72586  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 72587  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72588  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72589  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72590  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72591  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72592  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72593  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72594  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72595  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72596  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72597  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72598  -- ---------------------------------------------------------------------
 72599  import TGLExt.EquilibriumScreenIntegration
 72600  
 72601  set_option autoImplicit false
 72602  set_option maxHeartbeats 8000000
 72603  namespace ChatgptAudit.Flow019
 72604  open Matrix Filter Topology Set ChatgptAudit.Flow018 ChatgptAudit.Screen014 TGLExt
 72605  open scoped ContDiff Matrix.Norms.Elementwise
 72606  noncomputable section
 72607  
 72608  def controlNullCompanion : Coordinate4 := ![-(1/2:ℝ),(1/2:ℝ),0,0]
 72609  
 72610  theorem control_companion_null (x : Coordinate4) :
 72611      tensorQuad (controlConformalMetric x) controlNullCompanion=0 := by
 72612    simp [controlConformalMetric,controlNullCompanion,tensorQuad,eta4,Matrix.mulVec,
 72613      dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 72614  
 72615  theorem control_companion_pair :
 72616      tensorPair (controlConformalMetric 0) horizonControlDirection controlNullCompanion= -1 := by
 72617    norm_num [controlConformalMetric,controlConformalFactor,controlNullCompanion,
 72618      horizonControlDirection,tensorPair,eta4,Matrix.mulVec,dotProduct,
 72619      Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 72620  
 72621  theorem zero_gradient_differs_from_expanding_field (V : VectorField4)
 72622      (hV : covariantVectorGradient controlConformalConnection V 0=0) :
 72623      V≠expandingNullVelocity := by
 72624    intro he
 72625    have hz : vectorExpansion controlConformalConnection expandingNullVelocity 0=0 := by
 72626      rw [←he]
 72627      simp [vectorExpansion,hV]
 72628    have ht : vectorExpansion controlConformalConnection expandingNullVelocity 0=2 := by
 72629      rw [expanding_velocity_expansion]
 72630      simp [expandingFactor]
 72631    linarith
 72632  
 72633  theorem flat_equilibrium_congruence_control :
 72634      ∃ N : Set Coordinate4, IsOpen N ∧ (0:Coordinate4)∈N ∧
 72635        ∃ V : VectorField4, SmoothVectorOn N V ∧ V 0=horizonControlDirection ∧
 72636          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad eta4 (V x)=0) ∧
 72637          EqOn (vectorAcceleration (frameLeviCivita (fun _ => 1) (fun _ => 1)) V)
 72638            (fun _ => 0) N ∧
 72639          covariantVectorGradient (frameLeviCivita (fun _ => 1) (fun _ => 1)) V 0=0 := by
 72640    have hn : tensorQuad (frameMetricField (fun _ => 1) 0) horizonControlDirection=0 := by
 72641      norm_num [frameMetricField,horizonControlDirection,tensorQuad,eta4,Matrix.mulVec,
 72642        dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 72643    obtain ⟨N,hN,_,h0,V,hV,hVp,hvN,hnN,hgeo,hgrad⟩ :=
 72644      local_levi_civita_equilibrium_congruence univ isOpen_univ (fun _ => 1) (fun _ => 1)
 72645        (fun _ _ => by simp) (fun _ _ => by simp)
 72646        (fun _ _ => contDiffOn_const) (fun _ _ => contDiffOn_const)
 72647        0 horizonControlDirection (mem_univ _) control_direction_nonzero hn
 72648    refine ⟨N,hN,h0,V,hV,hVp,hvN,?_,hgeo,hgrad⟩
 72649    intro x hx
 72650    simpa only [frameMetricField,Matrix.transpose_one,one_mul,mul_one] using hnN x hx
 72651  
 72652  theorem curved_equilibrium_congruence_control :
 72653      (∃ N : Set Coordinate4, IsOpen N ∧ (0:Coordinate4)∈N ∧
 72654        ∃ V : VectorField4, SmoothVectorOn N V ∧ V 0=horizonControlDirection ∧
 72655          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (controlConformalMetric x) (V x)=0) ∧
 72656          EqOn (vectorAcceleration controlConformalConnection V) (fun _ => 0) N ∧
 72657          covariantVectorGradient controlConformalConnection V 0=0 ∧
 72658          V≠expandingNullVelocity) ∧
 72659      coordinateCurvature controlConformalConnection (0:Coordinate4) 1 2 1 2=1 := by
 72660    have hn : tensorQuad (controlConformalMetric 0) horizonControlDirection=0 := by
 72661      simpa [expandingNullVelocity,expandingFactor] using expanding_velocity_null 0
 72662    obtain ⟨D,hD,hDU,h0D,W,hW,hWp,hnW,hJ,_⟩ :=
 72663      null_seed_with_companion univ isOpen_univ controlConformalMetric controlConformalConnection
 72664        expanding_metric_smooth expanding_connection_compatible (fun x _ => expanding_metric_symmetric x)
 72665        (fun _ => controlNullCompanion) (fun _ => contDiffOn_const)
 72666        (fun x _ => control_companion_null x) 0 horizonControlDirection (mem_univ _) hn
 72667        (by rw [control_companion_pair]; norm_num)
 72668    obtain ⟨N,hN,_,h0,V,hV,hVp,hvN,hnN,hgeo,hgrad⟩ :=
 72669      local_equilibrium_congruence_from_seed D hD controlConformalMetric controlConformalConnection
 72670        (fun a b => (expanding_metric_smooth a b).mono hDU)
 72671        (fun i a b => (expanding_connection_smooth i a b).mono hDU)
 72672        (fun x hx => expanding_connection_compatible x (hDU hx))
 72673        W (contDiffOn_pi.2 hW) hnW 0 horizonControlDirection h0D control_direction_nonzero hWp hJ
 72674    exact ⟨⟨N,hN,h0,V,hV,hVp,hvN,hnN,hgeo,hgrad,
 72675      zero_gradient_differs_from_expanding_field V hgrad⟩,expanding_background_curvature⟩
 72676  
 72677  #print axioms control_companion_null
 72678  #print axioms control_companion_pair
 72679  #print axioms zero_gradient_differs_from_expanding_field
 72680  #print axioms flat_equilibrium_congruence_control
 72681  #print axioms curved_equilibrium_congruence_control
 72682  end
 72683  end ChatgptAudit.Flow019
 72684  ''',
 72685      "TGLExt/EquilibriumNullCongruence.lean":
 72686  r'''-- ---------------------------------------------------------------------
 72687  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 72688  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72689  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72690  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72691  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72692  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72693  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72694  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72695  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72696  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72697  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72698  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72699  -- ---------------------------------------------------------------------
 72700  import TGLExt.ShootingJetTransfer
 72701  
 72702  set_option autoImplicit false
 72703  set_option maxHeartbeats 8000000
 72704  namespace ChatgptAudit.Flow019
 72705  open Matrix Filter Topology Set ChatgptAudit.Flow016 ChatgptAudit.Flow017
 72706    ChatgptAudit.Flow018 ChatgptAudit.Screen014 ChatgptAudit.Screen015
 72707  open scoped ContDiff Matrix.Norms.Elementwise
 72708  noncomputable section
 72709  
 72710  theorem local_equilibrium_congruence_from_seed (U : Set Coordinate4) (hU : IsOpen U)
 72711      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 72712      (hG : SmoothConnectionOn U Gamma) (hm : MetricCompatibleOn U g Gamma)
 72713      (W : VectorField4) (hW : ContDiffOn ℝ ∞ W U)
 72714      (hn : ∀ x∈U, tensorQuad (g x) (W x)=0)
 72715      (p v : Coordinate4) (hp : p∈U) (hv : v≠0) (hWp : W p=v)
 72716      (hJ : HasFDerivAt W (connectionInitialJet Gamma p v) p) :
 72717      ∃ N : Set Coordinate4, IsOpen N ∧ N⊆U ∧ p∈N ∧
 72718        ∃ V : VectorField4, SmoothVectorOn N V ∧ V p=v ∧
 72719          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (g x) (V x)=0) ∧
 72720          EqOn (vectorAcceleration Gamma V) (fun _ => 0) N ∧
 72721          covariantVectorGradient Gamma V p=0 := by
 72722    obtain ⟨ell,hell⟩ := exists_normalized_covector v hv
 72723    let F := variationalLocalFlow (regularPhaseDomain U) (regular_phase_domain_open U hU)
 72724      (geodesicSpray Gamma) ((geodesic_spray_smooth U hU Gamma hG).mono (fun _ hz => hz.1))
 72725      (p,v) ⟨hp,hv⟩
 72726    let C := smoothLocalChart (shootingPosition F ell W) (shootingDomain F ell W)
 72727      (shooting_domain_open F ell W) (shooting_phase_smooth F ell W hU hG hW).fst 0
 72728      (shooting_domain_zero F ell W hU hW hp hWp)
 72729      (shooting_position_derivative_zero F ell W hU hG hW hp hWp)
 72730    exact ⟨C.chart.target,C.chart.open_target,congruence_target_subset F ell W C,
 72731      congruence_base_mem F ell W C hWp,shootingCongruence F ell W C,
 72732      congruence_smooth F ell W C hU hG hW,congruence_base_value F ell W C hWp,
 72733      congruence_nonzero F ell W C,congruence_null F ell W C g hU hg hm hn,
 72734      congruence_geodesic F ell W C hell hU hG hW,
 72735      congruence_prescribed_gradient_zero F ell W C hU hG hW hp hWp hJ⟩
 72736  
 72737  theorem local_levi_civita_equilibrium_congruence (U : Set Coordinate4) (hU : IsOpen U)
 72738      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 72739      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 72740      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 72741      (hn : tensorQuad (frameMetricField A p) v=0) :
 72742      ∃ N : Set Coordinate4, IsOpen N ∧ N⊆U ∧ p∈N ∧
 72743        ∃ V : VectorField4, SmoothVectorOn N V ∧ V p=v ∧
 72744          (∀ x∈N, V x≠0) ∧ (∀ x∈N, tensorQuad (frameMetricField A x) (V x)=0) ∧
 72745          EqOn (vectorAcceleration (frameLeviCivita A B) V) (fun _ => 0) N ∧
 72746          covariantVectorGradient (frameLeviCivita A B) V p=0 := by
 72747    obtain ⟨D,hD,hDU,hpD,W,hW,hWp,hnW,hJ,_⟩ :=
 72748      local_null_seed_with_zero_covariant_jet U hU A B hAB hBA hA hB p v hp hv hn
 72749    have hg := frame_metric_smooth U A hA
 72750    have hG : SmoothConnectionOn U (frameLeviCivita A B) :=
 72751      levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 72752        hg (inverse_frame_metric_smooth U B hB)
 72753    have hm : MetricCompatibleOn U (frameMetricField A) (frameLeviCivita A B) :=
 72754      levi_civita_field_metric_compatible U hU (frameMetricField A) (inverseFrameMetricField B)
 72755        (fun x _ => frame_metric_symmetric A x)
 72756        (fun x hx => inverse_frame_metric_left A B x (hAB x hx) (hBA x hx))
 72757        (fun x hx => inverse_frame_metric_right A B x (hAB x hx) (hBA x hx))
 72758    obtain ⟨N,hN,hND,hpN,V,hV,hVp,hvN,hnN,hgeo,hgrad⟩ :=
 72759      local_equilibrium_congruence_from_seed D hD (frameMetricField A) (frameLeviCivita A B)
 72760        (fun a b => (hg a b).mono hDU) (fun i a b => (hG i a b).mono hDU)
 72761        (fun x hx => hm x (hDU hx)) W (contDiffOn_pi.2 hW) hnW p v hpD hv hWp hJ
 72762    exact ⟨N,hN,fun _ hx => hDU (hND hx),hpN,V,hV,hVp,hvN,hnN,hgeo,hgrad⟩
 72763  
 72764  #print axioms local_equilibrium_congruence_from_seed
 72765  #print axioms local_levi_civita_equilibrium_congruence
 72766  end
 72767  end ChatgptAudit.Flow019
 72768  ''',
 72769      "TGLExt/EquilibriumScreenIntegration.lean":
 72770  r'''-- ---------------------------------------------------------------------
 72771  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 72772  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72773  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72774  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72775  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72776  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72777  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72778  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72779  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72780  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72781  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72782  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72783  -- ---------------------------------------------------------------------
 72784  import TGLExt.EquilibriumNullCongruence
 72785  
 72786  set_option autoImplicit false
 72787  set_option maxHeartbeats 8000000
 72788  namespace ChatgptAudit.Flow019
 72789  open Matrix Filter Topology Set ChatgptAudit.Screen014
 72790  open scoped ContDiff Matrix.Norms.Elementwise
 72791  noncomputable section
 72792  
 72793  structure EquilibriumScreenData (U : Set Coordinate4) (g : TensorField4)
 72794      (Gamma : ConnectionField4) (p v : Coordinate4) where
 72795    neighborhood : Set Coordinate4
 72796    neighborhood_open : IsOpen neighborhood
 72797    neighborhood_subset : neighborhood⊆U
 72798    point_mem : p∈neighborhood
 72799    velocity : VectorField4
 72800    velocity_smooth : SmoothVectorOn neighborhood velocity
 72801    velocity_at_point : velocity p=v
 72802    velocity_nonzero : ∀ x∈neighborhood, velocity x≠0
 72803    velocity_null : ∀ x∈neighborhood, tensorQuad (g x) (velocity x)=0
 72804    geodesic : EqOn (vectorAcceleration Gamma velocity) (fun _ => 0) neighborhood
 72805    equilibrium_gradient : covariantVectorGradient Gamma velocity p=0
 72806    curve : ℝ → Coordinate4
 72807    curve_zero : curve 0=p
 72808    curve_tangent : HasDerivAt curve v 0
 72809    screen : GeometricScreenAlong g Gamma velocity curve
 72810    screen_gram_zero : screenGram (g p) (screen.vectors 0)= -1
 72811    area_rate : ∀ᶠ t in 𝓝[<] (0:ℝ),
 72812      HasDerivAt (inducedArea g curve screen.vectors)
 72813        (vectorExpansion Gamma velocity (curve t)*inducedArea g curve screen.vectors t) t
 72814  
 72815  def localEquilibriumScreen (U : Set Coordinate4) (hU : IsOpen U)
 72816      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 72817      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 72818      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 72819      (hn : tensorQuad (frameMetricField A p) v=0) :
 72820      EquilibriumScreenData U (frameMetricField A) (frameLeviCivita A B) p v := Classical.choice (by
 72821    obtain ⟨N,hN,hNU,hpN,V,hV,hVp,hvN,hnN,hgeo,hgrad⟩ :=
 72822      local_levi_civita_equilibrium_congruence U hU A B hAB hBA hA hB p v hp hv hn
 72823    obtain ⟨curve,hcp,hcv,S,hGram,hArea⟩ :=
 72824      local_levi_civita_transported_screen N hN A B V
 72825        (fun x hx => hAB x (hNU hx)) (fun x hx => hBA x (hNU hx))
 72826        (fun a b => (hA a b).mono hNU) (fun a b => (hB a b).mono hNU)
 72827        hV hnN hgeo p hpN (hvN p hpN)
 72828    exact ⟨{
 72829      neighborhood := N
 72830      neighborhood_open := hN
 72831      neighborhood_subset := hNU
 72832      point_mem := hpN
 72833      velocity := V
 72834      velocity_smooth := hV
 72835      velocity_at_point := hVp
 72836      velocity_nonzero := hvN
 72837      velocity_null := hnN
 72838      geodesic := hgeo
 72839      equilibrium_gradient := hgrad
 72840      curve := curve
 72841      curve_zero := hcp
 72842      curve_tangent := by simpa only [hVp] using hcv
 72843      screen := S
 72844      screen_gram_zero := hGram
 72845      area_rate := hArea }⟩)
 72846  
 72847  theorem equilibrium_screen_expansion_zero (U : Set Coordinate4) (g : TensorField4)
 72848      (Gamma : ConnectionField4) (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 72849      vectorExpansion Gamma P.velocity p=0 := by
 72850    simp [vectorExpansion,P.equilibrium_gradient]
 72851  
 72852  theorem equilibrium_screen_optical_form_zero (U : Set Coordinate4) (g : TensorField4)
 72853      (Gamma : ConnectionField4) (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 72854      (P.screen.vectors 0)ᵀ*g p*covariantVectorGradient Gamma P.velocity p*P.screen.vectors 0=0 := by
 72855    simp only [P.equilibrium_gradient,Matrix.mul_zero,Matrix.zero_mul]
 72856  
 72857  theorem equilibrium_screen_area_initial (U : Set Coordinate4) (g : TensorField4)
 72858      (Gamma : ConnectionField4) (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v) :
 72859      inducedArea g P.curve P.screen.vectors 0=1 := by
 72860    rw [inducedArea,P.curve_zero,P.screen_gram_zero,screenArea]
 72861    norm_num [Matrix.det_fin_two]
 72862  
 72863  theorem equilibrium_screen_focusing (U : Set Coordinate4) (g : TensorField4)
 72864      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 72865      (p v : Coordinate4) (P : EquilibriumScreenData U g Gamma p v)
 72866      (ht : ∀ i j a, Gamma p i a j=Gamma p j a i) :
 72867      HasDerivAt (fun t => vectorExpansion Gamma P.velocity (P.curve t))
 72868        (-tensorQuad (coordinateRicci Gamma p) v) 0 := by
 72869    have hh := curve_expansion_focusing P.neighborhood P.neighborhood_open Gamma P.velocity
 72870      (fun i a b => (hG i a b).mono P.neighborhood_subset) P.velocity_smooth P.geodesic
 72871      p P.point_mem ht P.equilibrium_gradient P.curve P.curve_zero
 72872      (by simpa only [P.velocity_at_point] using P.curve_tangent)
 72873    simpa only [P.velocity_at_point] using hh
 72874  
 72875  theorem local_equilibrium_screen_with_focusing (U : Set Coordinate4) (hU : IsOpen U)
 72876      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 72877      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 72878      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 72879      (hn : tensorQuad (frameMetricField A p) v=0) :
 72880      ∃ P : EquilibriumScreenData U (frameMetricField A) (frameLeviCivita A B) p v,
 72881        vectorExpansion (frameLeviCivita A B) P.velocity p=0 ∧
 72882        inducedArea (frameMetricField A) P.curve P.screen.vectors 0=1 ∧
 72883        HasDerivAt (fun t => vectorExpansion (frameLeviCivita A B) P.velocity (P.curve t))
 72884          (-tensorQuad (coordinateRicci (frameLeviCivita A B) p) v) 0 := by
 72885    let P := localEquilibriumScreen U hU A B hAB hBA hA hB p v hp hv hn
 72886    have hg := frame_metric_smooth U A hA
 72887    have hG : SmoothConnectionOn U (frameLeviCivita A B) :=
 72888      levi_civita_field_smooth U hU (frameMetricField A) (inverseFrameMetricField B)
 72889        hg (inverse_frame_metric_smooth U B hB)
 72890    have ht := levi_civita_field_torsion_free U hU (frameMetricField A) (inverseFrameMetricField B)
 72891      (fun x _ => frame_metric_symmetric A x)
 72892    exact ⟨P,equilibrium_screen_expansion_zero _ _ _ p v P,
 72893      equilibrium_screen_area_initial _ _ _ p v P,
 72894      equilibrium_screen_focusing U _ _ hG p v P (ht p hp)⟩
 72895  
 72896  #print axioms localEquilibriumScreen
 72897  #print axioms equilibrium_screen_expansion_zero
 72898  #print axioms equilibrium_screen_optical_form_zero
 72899  #print axioms equilibrium_screen_area_initial
 72900  #print axioms equilibrium_screen_focusing
 72901  #print axioms local_equilibrium_screen_with_focusing
 72902  end
 72903  end ChatgptAudit.Flow019
 72904  ''',
 72905      "TGLExt/NullJetAlgebra.lean":
 72906  r'''-- ---------------------------------------------------------------------
 72907  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 72908  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 72909  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 72910  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 72911  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 72912  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 72913  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 72914  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 72915  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 72916  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 72917  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 72918  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 72919  -- ---------------------------------------------------------------------
 72920  import TGLExt.NullCongruenceControls
 72921  
 72922  set_option autoImplicit false
 72923  set_option maxHeartbeats 7000000
 72924  namespace ChatgptAudit.Flow019
 72925  open Matrix Filter Topology Set ChatgptAudit.Flow018 ChatgptAudit.Screen014
 72926  open scoped ContDiff Matrix.Norms.Elementwise
 72927  noncomputable section
 72928  
 72929  def nullCorrection (g : Tensor4) (u n : Coordinate4) : Coordinate4 :=
 72930    u-(tensorQuad g u/(2*tensorPair g u n)) • n
 72931  
 72932  theorem quadratic_sub_null_direction (g : Tensor4) (u n : Coordinate4) (c : ℝ) :
 72933      tensorQuad g (u-c • n)=tensorQuad g u-
 72934        c*(tensorPair g u n+tensorPair g n u)+c^2*tensorQuad g n := by
 72935    simp only [tensorQuad,tensorPair,Matrix.mulVec,dotProduct,Pi.sub_apply,Pi.smul_apply,
 72936      smul_eq_mul,Fin.sum_univ_four]
 72937    ring
 72938  
 72939  theorem null_correction_null (g : Tensor4) (u n : Coordinate4) (hg : gᵀ=g)
 72940      (hn : tensorQuad g n=0) (hd : tensorPair g u n≠0) :
 72941      tensorQuad g (nullCorrection g u n)=0 := by
 72942    rw [nullCorrection,quadratic_sub_null_direction,tensor_pair_symmetric g hg n u,hn]
 72943    field_simp
 72944    ring
 72945  
 72946  theorem null_correction_fixes_null (g : Tensor4) (u n : Coordinate4)
 72947      (hu : tensorQuad g u=0) : nullCorrection g u n=u := by
 72948    simp [nullCorrection,hu]
 72949  
 72950  theorem tensor_pair_smooth (U : Set Coordinate4) (g : TensorField4) (V W : VectorField4)
 72951      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V) (hW : SmoothVectorOn U W) :
 72952      ContDiffOn ℝ ∞ (fun x => tensorPair (g x) (V x) (W x)) U := by
 72953    change ContDiffOn ℝ ∞ (fun x => ∑ a, V x a*(∑ b, g x a b*W x b)) U
 72954    unfold SmoothMatrixOn at hg
 72955    unfold SmoothVectorOn at hV hW
 72956    fun_prop
 72957  
 72958  theorem null_correction_smooth (U : Set Coordinate4) (g : TensorField4) (V W : VectorField4)
 72959      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V) (hW : SmoothVectorOn U W)
 72960      (hd : ∀ x∈U, tensorPair (g x) (V x) (W x)≠0) :
 72961      SmoothVectorOn U (fun x => nullCorrection (g x) (V x) (W x)) := by
 72962    have hq := tensor_pair_smooth U g V V hg hV hV
 72963    have hb := tensor_pair_smooth U g V W hg hV hW
 72964    have hc : ContDiffOn ℝ ∞ (fun x => tensorQuad (g x) (V x)/(2*tensorPair (g x) (V x) (W x))) U :=
 72965      hq.div (contDiffOn_const.mul hb) (fun x hx => mul_ne_zero (by norm_num) (hd x hx))
 72966    intro a
 72967    exact (hV a).sub (hc.mul (hW a))
 72968  
 72969  theorem scalar_derivative_zero_from_partials (f : Coordinate4 → ℝ) (p : Coordinate4)
 72970      (hf : DifferentiableAt ℝ f p) (hp : ∀ i, coordinatePartial f p i=0) :
 72971      HasFDerivAt f (0 : Coordinate4 →L[ℝ] ℝ) p := by
 72972    have hz : fderiv ℝ f p=0 := by
 72973      apply ContinuousLinearMap.ext
 72974      intro w
 72975      rw [←scalarAlong_eq_fderiv (fun _ => w) f p]
 72976      simp only [scalarAlong,hp,mul_zero,Finset.sum_const_zero,_root_.zero_apply]
 72977    simpa only [hz] using hf.hasFDerivAt
 72978  
 72979  theorem zero_jet_quotient (f d : Coordinate4 → ℝ) (p : Coordinate4)
 72980      (hf : HasFDerivAt f (0 : Coordinate4 →L[ℝ] ℝ) p) (hf0 : f p=0) (hd : DifferentiableAt ℝ d p) (hd0 : d p≠0) :
 72981      HasFDerivAt (fun x => f x/d x) (0 : Coordinate4 →L[ℝ] ℝ) p := by
 72982    convert hf.mul (hd.inv hd0).hasFDerivAt using 1 <;> first | rfl | simp [hf0]
 72983  
 72984  theorem null_correction_preserves_derivative (g : TensorField4) (V W : VectorField4)
 72985      (p : Coordinate4) (L : Coordinate4 →L[ℝ] Coordinate4) (hV : HasFDerivAt V L p)
 72986      (hW : DifferentiableAt ℝ W p)
 72987      (hq : HasFDerivAt (fun x => tensorQuad (g x) (V x)) (0 : Coordinate4 →L[ℝ] ℝ) p)
 72988      (hq0 : tensorQuad (g p) (V p)=0)
 72989      (hb : DifferentiableAt ℝ (fun x => 2*tensorPair (g x) (V x) (W x)) p)
 72990      (hb0 : 2*tensorPair (g p) (V p) (W p)≠0) :
 72991      HasFDerivAt (fun x => nullCorrection (g x) (V x) (W x)) L p := by
 72992    have hc := zero_jet_quotient (fun x => tensorQuad (g x) (V x))
 72993      (fun x => 2*tensorPair (g x) (V x) (W x)) p hq hq0 hb hb0
 72994    have hh := hc.smul hW.hasFDerivAt
 72995    have hz : HasFDerivAt
 72996        (fun x => (tensorQuad (g x) (V x)/(2*tensorPair (g x) (V x) (W x))) • W x) (0 : Coordinate4 →L[ℝ] Coordinate4) p := by
 72997      simpa [hq0] using hh
 72998    convert hV.sub hz using 1 <;> first | rfl | simp only [sub_zero]
 72999  
 73000  #print axioms quadratic_sub_null_direction
 73001  #print axioms null_correction_null
 73002  #print axioms null_correction_fixes_null
 73003  #print axioms tensor_pair_smooth
 73004  #print axioms null_correction_smooth
 73005  #print axioms scalar_derivative_zero_from_partials
 73006  #print axioms zero_jet_quotient
 73007  #print axioms null_correction_preserves_derivative
 73008  end
 73009  end ChatgptAudit.Flow019
 73010  ''',
 73011      "TGLExt/NullSeedWithJet.lean":
 73012  r'''-- ---------------------------------------------------------------------
 73013  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 73014  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73015  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73016  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73017  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73018  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73019  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73020  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73021  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73022  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73023  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73024  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73025  -- ---------------------------------------------------------------------
 73026  import TGLExt.PrescribedCovariantJet
 73027  
 73028  set_option autoImplicit false
 73029  set_option maxHeartbeats 8000000
 73030  namespace ChatgptAudit.Flow019
 73031  open Matrix Filter Topology Set ChatgptAudit.Flow018 ChatgptAudit.Screen014
 73032  open scoped ContDiff Matrix.Norms.Elementwise
 73033  noncomputable section
 73034  
 73035  theorem null_companion_of_frame (g : Tensor4) (v : Coordinate4)
 73036      (F : Screen013.NormalizedNullFrame g v) :
 73037      ∃ n : Coordinate4, tensorQuad g n=0 ∧ tensorPair g v n= -1 := by
 73038    let n := fun a => F.frame a 1
 73039    refine ⟨n,?_,?_⟩
 73040    · have h := congrArg (fun M : Tensor4 => M 1 1) F.gram
 73041      rw [frame_pair_entry] at h
 73042      change tensorQuad g n=0 at h
 73043      exact h
 73044    · simpa [nullScreenGram] using normalized_initial_pair g v F 1
 73045  
 73046  theorem null_seed_with_companion (U : Set Coordinate4) (hU : IsOpen U)
 73047      (g : TensorField4) (Gamma : ConnectionField4) (hg : SmoothMatrixOn U g)
 73048      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ x∈U, (g x)ᵀ=g x)
 73049      (n : VectorField4) (hns : SmoothVectorOn U n)
 73050      (hnn : ∀ x∈U, tensorQuad (g x) (n x)=0)
 73051      (p v : Coordinate4) (hp : p∈U) (hnv : tensorQuad (g p) v=0)
 73052      (hpair : tensorPair (g p) v (n p)≠0) :
 73053      ∃ D : Set Coordinate4, IsOpen D ∧ D⊆U ∧ p∈D ∧
 73054        ∃ W : VectorField4, SmoothVectorOn D W ∧ W p=v ∧
 73055          (∀ x∈D, tensorQuad (g x) (W x)=0) ∧
 73056          HasFDerivAt W (connectionInitialJet Gamma p v) p ∧
 73057          covariantVectorGradient Gamma W p=0 := by
 73058    let R := affineInitialSeed Gamma p v
 73059    have hRp : R p=v := affine_seed_initial Gamma p v
 73060    let D := interior {x | x∈U ∧ tensorPair (g x) (R x) (n x)≠0}
 73061    let W := fun x => nullCorrection (g x) (R x) (n x)
 73062    have hR : SmoothVectorOn U R := contDiffOn_pi.1 (affine_seed_smooth Gamma p v).contDiffOn
 73063    have hb := tensor_pair_smooth U g R n hg hR hns
 73064    have hbp : tensorPair (g p) (R p) (n p)≠0 := by
 73065      simpa only [R,affine_seed_initial] using hpair
 73066    have hbc := ((hb p hp).contDiffAt (hU.mem_nhds hp)).continuousAt
 73067    have hpD : p∈D := by
 73068      apply mem_interior_iff_mem_nhds.2
 73069      have he : ∀ᶠ x in 𝓝 p, tensorPair (g x) (R x) (n x)≠0 :=
 73070        hbc.eventually_ne hbp
 73071      filter_upwards [hU.mem_nhds hp,he] with x hx hn
 73072      exact ⟨hx,hn⟩
 73073    have hDU : D⊆U := fun _ hx => (interior_subset hx).1
 73074    have hWp : W p=v := by
 73075      change nullCorrection (g p) (R p) (n p)=v
 73076      rw [hRp]
 73077      exact null_correction_fixes_null (g p) v (n p) hnv
 73078    have hDW : HasFDerivAt W (connectionInitialJet Gamma p v) p :=
 73079      null_correction_preserves_derivative g R n p (connectionInitialJet Gamma p v)
 73080        (affine_seed_derivative Gamma p v p)
 73081        ((((contDiffOn_pi.2 hns) p hp).contDiffAt (hU.mem_nhds hp)).differentiableAt (by simp))
 73082        (affine_seed_energy_derivative_zero U hU g Gamma hg hm p v hp (hgs p hp))
 73083        (by simpa only [R,affine_seed_initial] using hnv)
 73084        ((((contDiffOn_const.mul hb) p hp).contDiffAt (hU.mem_nhds hp)).differentiableAt (by simp))
 73085        (mul_ne_zero (by norm_num) hbp)
 73086    refine ⟨D,isOpen_interior,hDU,hpD,W,?_,hWp,?_,hDW,?_⟩
 73087    · exact null_correction_smooth D g R n
 73088        (fun a b => (hg a b).mono hDU) (fun a => (hR a).mono hDU)
 73089        (fun a => (hns a).mono hDU) (fun _ hx => (interior_subset hx).2)
 73090    · intro x hx
 73091      exact null_correction_null (g x) (R x) (n x) (hgs x (hDU hx))
 73092        (hnn x (hDU hx)) (interior_subset hx).2
 73093    · have he : covariantVectorGradient Gamma W p=covariantVectorGradient Gamma R p := by
 73094        ext a i
 73095        simp only [covariantVectorGradient,covariantVectorDerivative,
 73096          vector_partial_of_derivative W p _ hDW,
 73097          vector_partial_of_derivative R p _ (affine_seed_derivative Gamma p v p),
 73098          hWp,hRp]
 73099      exact he.trans (affine_seed_gradient_zero Gamma p v)
 73100  
 73101  theorem local_null_seed_with_zero_covariant_jet (U : Set Coordinate4) (hU : IsOpen U)
 73102      (A B : TensorField4) (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 73103      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 73104      (p v : Coordinate4) (hp : p∈U) (hv : v≠0)
 73105      (hn : tensorQuad (frameMetricField A p) v=0) :
 73106      ∃ D : Set Coordinate4, IsOpen D ∧ D⊆U ∧ p∈D ∧
 73107        ∃ W : VectorField4, SmoothVectorOn D W ∧ W p=v ∧
 73108          (∀ x∈D, tensorQuad (frameMetricField A x) (W x)=0) ∧
 73109          HasFDerivAt W (connectionInitialJet (frameLeviCivita A B) p v) p ∧
 73110          covariantVectorGradient (frameLeviCivita A B) W p=0 := by
 73111    let F := Screen013.solderedNullFrame (A p) (B p) (hAB p hp) (hBA p hp) v hv hn
 73112    obtain ⟨n0,hn0,hpair⟩ := null_companion_of_frame (frameMetricField A p) v F
 73113    let n := transportedNullSeed A B p n0
 73114    have hns : SmoothVectorOn U n := contDiffOn_pi.1 (transported_seed_smooth U A B hB p n0)
 73115    have hnp : n p=n0 := transported_seed_initial A B p n0 (hBA p hp)
 73116    have hm : MetricCompatibleOn U (frameMetricField A) (frameLeviCivita A B) :=
 73117      levi_civita_field_metric_compatible U hU (frameMetricField A) (inverseFrameMetricField B)
 73118        (fun x _ => frame_metric_symmetric A x)
 73119        (fun x hx => inverse_frame_metric_left A B x (hAB x hx) (hBA x hx))
 73120        (fun x hx => inverse_frame_metric_right A B x (hAB x hx) (hBA x hx))
 73121    apply null_seed_with_companion U hU (frameMetricField A) (frameLeviCivita A B)
 73122      (frame_metric_smooth U A hA) hm (fun x _ => frame_metric_symmetric A x) n hns
 73123      (fun x hx => transported_seed_null A B p n0 x (hAB x hx) hn0) p v hp hn
 73124    rw [hnp,hpair]
 73125    norm_num
 73126  
 73127  #print axioms null_companion_of_frame
 73128  #print axioms null_seed_with_companion
 73129  #print axioms local_null_seed_with_zero_covariant_jet
 73130  end
 73131  end ChatgptAudit.Flow019
 73132  ''',
 73133      "TGLExt/PrescribedCovariantJet.lean":
 73134  r'''-- ---------------------------------------------------------------------
 73135  -- PEDRA DA BANCADA CHATGPT — ENTREGA_019 (05-06/09/2026), transposta em 06/09/2026
 73136  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 73137  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 73138  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 73139  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 73140  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 73141  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 73142  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 73143  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 73144  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 73145  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 73146  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 73147  -- ---------------------------------------------------------------------
 73148  import TGLExt.NullJetAlgebra
 73149  
 73150  set_option autoImplicit false
 73151  set_option maxHeartbeats 7000000
 73152  namespace ChatgptAudit.Flow019
 73153  open Matrix Filter Topology Set ChatgptAudit.Flow018 ChatgptAudit.Screen014
 73154  open scoped ContDiff Matrix.Norms.Elementwise
 73155  noncomputable section
 73156  
 73157  def connectionInitialJet (Gamma : ConnectionField4) (p v : Coordinate4) :
 73158      Coordinate4 →L[ℝ] Coordinate4 :=
 73159    -∑ i : Fin 4, (ContinuousLinearMap.proj i).smulRight ((Gamma p i).mulVec v)
 73160  
 73161  def affineInitialSeed (Gamma : ConnectionField4) (p v x : Coordinate4) : Coordinate4 :=
 73162    v+connectionInitialJet Gamma p v (x-p)
 73163  
 73164  theorem connection_initial_jet_apply (Gamma : ConnectionField4) (p v w : Coordinate4) :
 73165      connectionInitialJet Gamma p v w= -((connectionAlong Gamma p w).mulVec v) := by
 73166    ext a
 73167    simp [connectionInitialJet,connectionAlong,Matrix.mulVec,dotProduct,Fin.sum_univ_four]
 73168    ring
 73169  
 73170  theorem vector_partial_of_derivative (V : VectorField4) (p : Coordinate4)
 73171      (L : Coordinate4 →L[ℝ] Coordinate4) (hV : HasFDerivAt V L p) (i : Fin 4) :
 73172      vectorPartial V p i=L (Pi.single i 1) := by
 73173    funext a
 73174    have hc := (ContinuousLinearMap.proj a : Coordinate4 →L[ℝ] ℝ).hasFDerivAt.comp p hV
 73175    have hd : HasFDerivAt (fun y => V y a)
 73176        ((ContinuousLinearMap.proj a : Coordinate4 →L[ℝ] ℝ).comp L) p := by
 73177      convert hc using 1 <;> rfl
 73178    unfold vectorPartial coordinatePartial
 73179    rw [hd.fderiv]
 73180    rfl
 73181  
````
