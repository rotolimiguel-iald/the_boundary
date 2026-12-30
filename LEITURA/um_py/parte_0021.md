<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 21 de 542 · reading edition, part 21 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 24.101 a 25.368 do um.py; bytes [1513928, 1585050) da fonte (o original exato desta faixa: `curl -L -r 1513928-1585049 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0020.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0022.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0021.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 24101    mixedCurve (recordState R.metric.data x) (record_state_normalized R.metric.data x)
 24102      (jointUnitaryCurve calibrationLabelData (unifiedFrequency R x d))
 24103  
 24104  def unifiedFlow {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24105      (x d : Coordinate4) (t : ℝ) : Matrix UnifiedAmplitudeIndex UnifiedAmplitudeIndex ℂ :=
 24106    mixedBlockFlow calibrationLabelData (unifiedFrequency R x d) t
 24107  
 24108  def unifiedInitialAmplitude {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24109      (x : Coordinate4) : UnifiedAmplitudeIndex → ℂ :=
 24110    mixedInitialAmplitude (recordState R.metric.data x) calibrationLabelData
 24111  
 24112  def unifiedAmplitude {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24113      (x d : Coordinate4) (t : ℝ) : UnifiedAmplitudeIndex → ℂ :=
 24114    mixedBlockAmplitude (recordState R.metric.data x) calibrationLabelData (unifiedFrequency R x d) t
 24115  
 24116  theorem unified_flow_unitary {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24117      (x d : Coordinate4) (t : ℝ) :
 24118      (unifiedFlow R x d t)ᴴ * unifiedFlow R x d t = 1 ∧
 24119        unifiedFlow R x d t * (unifiedFlow R x d t)ᴴ = 1 :=
 24120    mixed_block_flow_unitary calibrationLabelData (unifiedFrequency R x d) t
 24121  
 24122  theorem unified_flow_prepares {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24123      (x d : Coordinate4) (t : ℝ) :
 24124      unifiedFlow R x d t *ᵥ unifiedInitialAmplitude R x = unifiedAmplitude R x d t :=
 24125    mixed_block_flow_prepares_amplitude (recordState R.metric.data x)
 24126      calibrationLabelData (unifiedFrequency R x d) t
 24127  
 24128  theorem unified_flow_readout {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24129      (x d : Coordinate4) (hx : x ∈ U) (t : ℝ) (k : UnifiedAmplitudeIndex) :
 24130      (unifiedFlow R x d t *ᵥ unifiedInitialAmplitude R x) k *
 24131        star ((unifiedFlow R x d t *ᵥ unifiedInitialAmplitude R x) k) =
 24132        (((unifiedPreparation R x d).weights t (mixedLabelEquiv k)) : ℂ) :=
 24133    mixed_flow_diagonal_readout (recordState R.metric.data x)
 24134      (record_state_normalized R.metric.data x) (fun i => (record_state_positive R.metric.data x hx i).le)
 24135      calibrationLabelData (unifiedFrequency R x d) t k
 24136  
 24137  theorem unified_amplitude_normalized {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24138      (x d : Coordinate4) (hx : x ∈ U) (t : ℝ) :
 24139      ∑ k, unifiedAmplitude R x d t k * star (unifiedAmplitude R x d t k) = (1 : ℂ) :=
 24140    mixed_block_amplitude_normalized (recordState R.metric.data x)
 24141      (record_state_normalized R.metric.data x) (fun i => (record_state_positive R.metric.data x hx i).le)
 24142      calibrationLabelData (unifiedFrequency R x d) t
 24143  
 24144  theorem unified_weights_normalized {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24145      (x d : Coordinate4) (t : ℝ) :
 24146      ∑ k, (unifiedPreparation R x d).weights t k = 1 :=
 24147    (unifiedPreparation R x d).trace_one t
 24148  
 24149  theorem unified_weights_nonnegative {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24150      (x d : Coordinate4) (hx : x ∈ U) (t : ℝ) :
 24151      ∀ k, 0 ≤ (unifiedPreparation R x d).weights t k :=
 24152    mixed_joint_weights_nonnegative (recordState R.metric.data x)
 24153      (record_state_normalized R.metric.data x) (fun i => (record_state_positive R.metric.data x hx i).le)
 24154      calibrationLabelData (unifiedFrequency R x d) t
 24155  
 24156  theorem unified_weights_positive_near {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24157      (x d : Coordinate4) (hx : x ∈ U) :
 24158      ∀ᶠ t in 𝓝 (0 : ℝ), ∀ k, 0 < (unifiedPreparation R x d).weights t k :=
 24159    mixed_curve_positive_near (recordState R.metric.data x)
 24160      (record_state_normalized R.metric.data x)
 24161      (jointUnitaryCurve calibrationLabelData (unifiedFrequency R x d))
 24162      (record_state_positive R.metric.data x hx) calibration_base_positive
 24163  
 24164  def unifiedStaticReadout {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24165      (x d : Coordinate4) (t : ℝ) : StateIndex → ℝ :=
 24166    fun k => 2 * (unifiedPreparation R x d).weights t (Sum.inl k)
 24167  
 24168  theorem unified_static_state_recovered {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24169      (x d : Coordinate4) (t : ℝ) :
 24170      unifiedStaticReadout R x d t = recordState R.metric.data x := by
 24171    funext k
 24172    exact mixed_static_readout (recordState R.metric.data x)
 24173      (jointWeights calibrationLabelData (unifiedFrequency R x d) (Real.sqrt 2*t)) k
 24174  
 24175  theorem unified_metric_recovered {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24176      (d : Coordinate4) (t : ℝ) :
 24177      decodeTensorField (stateProbabilityField (fun x => unifiedStaticReadout R x d t)) = recordMetric R := by
 24178    have h : (fun x => unifiedStaticReadout R x d t) = recordState R.metric.data := by
 24179      funext x
 24180      exact unified_static_state_recovered R x d t
 24181    rw [h]
 24182    exact record_metric_recovered_from_labelled_state R
 24183  
 24184  theorem unified_entropy_quadratic_limit {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24185      (x d : Coordinate4) :
 24186      Tendsto (fun t => (finiteEntropy ((unifiedPreparation R x d).weights t) -
 24187        finiteEntropy (unifiedBase R x))/t^2) (𝓝[<] (0 : ℝ))
 24188          (𝓝 (calibrationSourceResponse (recordMetric R) (recordSource R) x d)) :=
 24189    mixed_entropy_quadratic_limit (recordState R.metric.data x)
 24190      (record_state_normalized R.metric.data x) (recordPreparation R x d) _
 24191      (calibration_source_entropy_quadratic_limit (recordMetric R) (recordSource R) x d)
 24192  
 24193  theorem unified_modular_quadratic_limit {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24194      (x d : Coordinate4) :
 24195      Tendsto (fun t => modularIncrement (unifiedBase R x)
 24196        ((unifiedPreparation R x d).weights t)/t^2) (𝓝[<] (0 : ℝ))
 24197          (𝓝 (calibrationSourceResponse (recordMetric R) (recordSource R) x d)) :=
 24198    mixed_modular_quadratic_limit (recordState R.metric.data x)
 24199      (record_state_normalized R.metric.data x) (recordPreparation R x d) calibration_base_positive _
 24200      (calibration_source_modular_quadratic_limit (recordMetric R) (recordSource R) x d)
 24201  
 24202  theorem unified_ten_responses_reconstruct {U : Set Coordinate4}
 24203      (R : GravitationalResponseRecord U) (x : Coordinate4) (hx : x ∈ U) (s : ResponseSamples)
 24204      (hs : ∀ i, Tendsto (fun t => (finiteEntropy ((unifiedPreparation R x (probeDirections i)).weights t) -
 24205        finiteEntropy (unifiedBase R x))/t^2) (𝓝[<] (0 : ℝ)) (𝓝 (s i))) :
 24206      s = R.responses x ∧
 24207        decodeSource (recordMetric R x) (metricInverse (recordMetric R) x) s = recordSource R x := by
 24208    have he : s = R.responses x := by
 24209      funext i
 24210      have hc := tendsto_nhds_unique (hs i) (unified_entropy_quadratic_limit R x (probeDirections i))
 24211      exact hc.trans (congrFun (record_declared_responses_recovered R x hx) i)
 24212    refine ⟨he, ?_⟩
 24213    rw [he]
 24214    rfl
 24215  
 24216  theorem unified_area_matching_iff {U : Set Coordinate4}
 24217      (R : GravitationalResponseRecord U) (x d : Coordinate4) (eta : ℝ) (A : ℝ → ℝ) :
 24218      Tendsto (fun t => microscopicAreaError (unifiedPreparation R x d) eta A t/t^2)
 24219        (𝓝[<] (0 : ℝ)) (𝓝 0) ↔
 24220      Tendsto (fun t => microscopicAreaError (recordPreparation R x d) eta A t/t^2)
 24221        (𝓝[<] (0 : ℝ)) (𝓝 0) := by
 24222    have hd : Tendsto (fun t =>
 24223        microscopicAreaError (unifiedPreparation R x d) eta A t/t^2 -
 24224          microscopicAreaError (recordPreparation R x d) eta A t/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0) := by
 24225      have hl := (unified_entropy_quadratic_limit R x d).sub
 24226        (calibration_source_entropy_quadratic_limit (recordMetric R) (recordSource R) x d)
 24227      have he : (fun t =>
 24228          microscopicAreaError (unifiedPreparation R x d) eta A t/t^2 -
 24229            microscopicAreaError (recordPreparation R x d) eta A t/t^2) =
 24230        (fun t => (finiteEntropy ((unifiedPreparation R x d).weights t) -
 24231            finiteEntropy (unifiedBase R x))/t^2 -
 24232          (finiteEntropy ((recordPreparation R x d).weights t) -
 24233            finiteEntropy (jointBase calibrationLabelData))/t^2) := by
 24234        funext t
 24235        unfold microscopicAreaError
 24236        ring
 24237      rw [he]
 24238      simpa only [sub_self, recordPreparation] using hl
 24239    constructor
 24240    · intro hm
 24241      simpa only [sub_sub_cancel, sub_self] using hm.sub hd
 24242    · intro hx
 24243      simpa only [sub_add_cancel, zero_add] using hd.add hx
 24244  
 24245  theorem unified_einstein_from_area
 24246      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 24247      (R : GravitationalResponseRecord U)
 24248      (screens : MetricScreenFamily U (recordMetric R)) (eta : ℝ) (heta : eta ≠ 0)
 24249      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
 24250        (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j = 0)
 24251      (harea : ∀ x (hx : x ∈ U) d (hv : d ≠ 0) (hn : tensorQuad (recordMetric R x) d = 0),
 24252        Tendsto (fun t => microscopicAreaError (unifiedPreparation R x d) eta
 24253          (inducedArea (recordMetric R) (screens x hx d hv hn).curve
 24254            (screens x hx d hv hn).screen.vectors) t/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 24255      ∃ cosmological : ℝ, ∀ x ∈ U,
 24256        geometricEinsteinTensor (recordMetric R) (metricInverse (recordMetric R))
 24257          (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) x +
 24258          cosmological • recordMetric R x = (2*Real.pi/eta) • recordSource R x := by
 24259    apply record_einstein_from_area U hU hconn R screens eta heta hd
 24260    intro x hx d hv hn
 24261    exact (unified_area_matching_iff R x d eta _).mp (harea x hx d hv hn)
 24262  
 24263  #print axioms UnifiedStateIndex
 24264  #print axioms UnifiedAmplitudeIndex
 24265  #print axioms unified_state_cardinality
 24266  #print axioms unified_amplitude_cardinality
 24267  #print axioms unifiedFrequency
 24268  #print axioms unifiedBase
 24269  #print axioms unifiedPreparation
 24270  #print axioms unifiedFlow
 24271  #print axioms unifiedInitialAmplitude
 24272  #print axioms unifiedAmplitude
 24273  #print axioms unified_flow_unitary
 24274  #print axioms unified_flow_prepares
 24275  #print axioms unified_flow_readout
 24276  #print axioms unified_amplitude_normalized
 24277  #print axioms unified_weights_normalized
 24278  #print axioms unified_weights_nonnegative
 24279  #print axioms unified_weights_positive_near
 24280  #print axioms unifiedStaticReadout
 24281  #print axioms unified_static_state_recovered
 24282  #print axioms unified_metric_recovered
 24283  #print axioms unified_entropy_quadratic_limit
 24284  #print axioms unified_modular_quadratic_limit
 24285  #print axioms unified_ten_responses_reconstruct
 24286  #print axioms unified_area_matching_iff
 24287  #print axioms unified_einstein_from_area
 24288  end
 24289  end ChatgptAudit.UnifiedRecorded
 24290  ''',
 24291      "TGLExt/ScalarEinsteinLieNaturality.lean":
 24292  r'''-- ---------------------------------------------------------------------
 24293  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 24294  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 24295  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 24296  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 24297  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 24298  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 24299  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 24300  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 24301  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 24302  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 24303  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 24304  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 24305  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 24306  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 24307  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 24308  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 24309  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 24310  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 24311  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 24312  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 24313  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 24314  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 24315  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 24316  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 24317  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 24318  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 24319  -- ---------------------------------------------------------------------
 24320  import TGLExt.MetricEinsteinVariation
 24321  import TGLExt.RicciLieNaturality
 24322  
 24323  set_option autoImplicit false
 24324  set_option maxHeartbeats 1600000
 24325  namespace ChatgptAudit.EinsteinLie
 24326  open Matrix Filter Topology Set ChatgptAudit.Boost044
 24327    ChatgptAudit.MetricVariation ChatgptAudit.MetricRicci
 24328    ChatgptAudit.MetricLie ChatgptAudit.MetricLieConnection
 24329    ChatgptAudit.RicciLie ChatgptAudit.MetricEinsteinVariation ChatgptAudit.CurvedConnection
 24330  noncomputable section
 24331  open scoped ContDiff
 24332  
 24333  def tensorPair (A B : Tensor4) : ℝ := ∑ i : Fin 4, ∑ j : Fin 4, A i j*B i j
 24334  
 24335  theorem tensor_pair_add_left (A B C : Tensor4) :
 24336      tensorPair (A+B) C=tensorPair A C+tensorPair B C := by
 24337    simp [tensorPair,add_mul,Finset.sum_add_distrib]
 24338  
 24339  theorem tensor_pair_add_right (A B C : Tensor4) :
 24340      tensorPair A (B+C)=tensorPair A B+tensorPair A C := by
 24341    simp [tensorPair,mul_add,Finset.sum_add_distrib]
 24342  
 24343  theorem tensor_pair_sub_left (A B C : Tensor4) :
 24344      tensorPair (A-B) C=tensorPair A C-tensorPair B C := by
 24345    simp [tensorPair,sub_mul,Finset.sum_sub_distrib]
 24346  
 24347  theorem tensor_pair_transpose_left (A P R : Tensor4) :
 24348      tensorPair A (Pᵀ*R)=tensorPair (P*A) R := by
 24349    simp only [tensorPair,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four]
 24350    ring
 24351  
 24352  theorem tensor_pair_transpose_right (A P R : Tensor4) :
 24353      tensorPair A (R*P)=tensorPair (A*Pᵀ) R := by
 24354    simp only [tensorPair,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four]
 24355    ring
 24356  
 24357  theorem tensor_pair_scalar_transport (U : Set Coordinate4) (hU : IsOpen U)
 24358      (A B : TensorField4) (V : VectorField4)
 24359      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 24360      (x : Coordinate4) (hx : x∈U) :
 24361      scalarAlong V (fun y => tensorPair (A y) (B y)) x =
 24362        tensorPair (matrixTransport V A x) (B x) +
 24363        tensorPair (A x) (matrixTransport V B x) := by
 24364    have hprod (i j : Fin 4) : DifferentiableAt ℝ (fun y => A y i j*B y i j) x :=
 24365      (smooth_matrix_differentiableAt U hU A hA x hx i j).mul
 24366        (smooth_matrix_differentiableAt U hU B hB x hx i j)
 24367    have hsum (i : Fin 4) : DifferentiableAt ℝ (fun y => ∑ j : Fin 4, A y i j*B y i j) x :=
 24368      DifferentiableAt.fun_sum (fun j _ => hprod i j)
 24369    have hj (k : Fin 4) :
 24370        coordinatePartial (fun y => tensorPair (A y) (B y)) x k =
 24371          ∑ i : Fin 4, ∑ j : Fin 4,
 24372            (tensorFieldJet A x k i j*B x i j+A x i j*tensorFieldJet B x k i j) := by
 24373      unfold tensorPair
 24374      rw [coordinatePartial_sum _ x hsum k]
 24375      apply Finset.sum_congr rfl
 24376      intro i _
 24377      rw [coordinatePartial_sum _ x (hprod i) k]
 24378      apply Finset.sum_congr rfl
 24379      intro j _
 24380      exact coordinatePartial_mul _ _ x
 24381        (smooth_matrix_differentiableAt U hU A hA x hx i j)
 24382        (smooth_matrix_differentiableAt U hU B hB x hx i j) k
 24383    unfold scalarAlong
 24384    simp_rw [hj]
 24385    simp only [tensorPair,matrixTransport,Fin.sum_univ_four,
 24386      Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 24387    ring
 24388  
 24389  theorem inverse_metric_lie_variation (U : Set Coordinate4) (hU : IsOpen U)
 24390      (g : TensorField4) (V : VectorField4) (hg : SmoothMatrixOn U g)
 24391      (hi : ∀ x∈U, IsUnit (g x)) (x : Coordinate4) (hx : x∈U) :
 24392      -(g x)⁻¹*coordinateMetricLie g V x*(g x)⁻¹ =
 24393        matrixTransport V (fun y => (g y)⁻¹) x -
 24394          vectorJacobian V x*(g x)⁻¹ - (g x)⁻¹*(vectorJacobian V x)ᵀ := by
 24395    rw [coordinate_metric_lie_matrix_formula]
 24396    unfold matrixTransport
 24397    simp_rw [matrix_inverse_spatial_jet U hU g hg hi x hx]
 24398    simp only [Fin.sum_univ_four,Matrix.add_mul,Matrix.mul_add,Matrix.smul_mul,
 24399      Matrix.mul_smul,neg_mul,mul_assoc]
 24400    have hL (M : Tensor4) : (g x)⁻¹*(g x*M)=M := by
 24401      rw [←mul_assoc,actual_inverse_left (g x) (hi x hx),one_mul]
 24402    simp only [hL,actual_inverse_right (g x) (hi x hx),mul_one]
 24403    module
 24404  
 24405  theorem metric_lie_ricci_operator (U : Set Coordinate4) (hU : IsOpen U)
 24406      (g : TensorField4) (V : VectorField4)
 24407      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 24408      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 24409      (x : Coordinate4) (hx : x∈U) :
 24410      ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 24411        (metricConnectionVariation g (coordinateMetricLie g V)) x =
 24412        coordinateMetricLie (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹))) V x := by
 24413    ext i j
 24414    exact (metric_ricci_first_variation U hU g (coordinateMetricLie g V)
 24415      hg (coordinate_metric_lie_smooth U hU V g hV hg) hi x hx i j).unique
 24416        (metric_lie_ricci_naturality U hU g V hg hV hs hi x hx i j)
 24417  
 24418  theorem metric_lie_scalar_operator (U : Set Coordinate4) (hU : IsOpen U)
 24419      (g : TensorField4) (V : VectorField4)
 24420      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 24421      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 24422      (x : Coordinate4) (hx : x∈U) :
 24423      scalarMetricVariation g (coordinateMetricLie g V) x =
 24424        scalarAlong V (coordinateScalarCurvature (fun y => (g y)⁻¹)
 24425          (leviCivitaField g (fun y => (g y)⁻¹))) x := by
 24426    have hR := coordinate_ricci_smooth U hU _ (actual_levi_civita_smooth U hU g hg hi)
 24427    simp only [scalarMetricVariation,Finset.sum_add_distrib]
 24428    change tensorPair (-(g x)⁻¹*coordinateMetricLie g V x*(g x)⁻¹)
 24429        (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹)) x) +
 24430      tensorPair ((g x)⁻¹) (ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 24431        (metricConnectionVariation g (coordinateMetricLie g V)) x) = _
 24432    rw [metric_lie_ricci_operator U hU g V hg hV hs hi x hx,
 24433      inverse_metric_lie_variation U hU g V hg hi x hx,
 24434      coordinate_metric_lie_matrix_formula]
 24435    change _ = scalarAlong V (fun y => tensorPair ((g y)⁻¹)
 24436      (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹)) y)) x
 24437    rw [tensor_pair_scalar_transport U hU _ _ V
 24438      (smooth_matrix_inverse U g hg hi) hR x hx]
 24439    simp only [tensor_pair_add_right,tensor_pair_sub_left]
 24440    rw [tensor_pair_transpose_left ((g x)⁻¹) (vectorJacobian V x)
 24441        (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹)) x),
 24442      tensor_pair_transpose_right ((g x)⁻¹) (vectorJacobian V x)
 24443        (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹)) x)]
 24444    ring
 24445  
 24446  theorem metric_lie_scalar_naturality (U : Set Coordinate4) (hU : IsOpen U)
 24447      (g : TensorField4) (V : VectorField4)
 24448      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 24449      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 24450      (x : Coordinate4) (hx : x∈U) :
 24451      HasDerivAt (fun t => coordinateScalarCurvature
 24452        (perturbedMetricInverse g (coordinateMetricLie g V) t)
 24453        (perturbedLeviCivita g (coordinateMetricLie g V) t) x)
 24454        (scalarAlong V (coordinateScalarCurvature (fun y => (g y)⁻¹)
 24455          (leviCivitaField g (fun y => (g y)⁻¹))) x) 0 := by
 24456    rw [←metric_lie_scalar_operator U hU g V hg hV hs hi x hx]
 24457    exact metric_scalar_first_variation U hU g (coordinateMetricLie g V)
 24458      hg (coordinate_metric_lie_smooth U hU V g hV hg) hi x hx
 24459  
 24460  
 24461  theorem scalar_along_div_two (U : Set Coordinate4) (hU : IsOpen U)
 24462      (f : Coordinate4 → ℝ) (V : VectorField4) (hf : ContDiffOn ℝ ∞ f U)
 24463      (x : Coordinate4) (hx : x∈U) :
 24464      scalarAlong V (fun y => f y/2) x=scalarAlong V f x/2 := by
 24465    have hd := (hf.differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 24466    have hJ (k : Fin 4) : coordinatePartial (fun y => f y/2) x k=
 24467        coordinatePartial f x k/2 := by
 24468      change coordinatePartial (fun y => f y*(2:ℝ)⁻¹) x k=
 24469        coordinatePartial f x k*(2:ℝ)⁻¹
 24470      rw [coordinatePartial_mul f (fun _ => (2:ℝ)⁻¹) x hd
 24471        (differentiableAt_const _) k]
 24472      have hc : coordinatePartial (fun _ : Coordinate4 => (2:ℝ)⁻¹) x k=0 := by
 24473        unfold coordinatePartial
 24474        rw [(hasFDerivAt_const ((2:ℝ)⁻¹) x).fderiv]
 24475        rfl
 24476      rw [hc,mul_zero,add_zero]
 24477    unfold scalarAlong
 24478    simp_rw [hJ]
 24479    simp only [Fin.sum_univ_four]
 24480    ring
 24481  
 24482  theorem coordinate_metric_lie_subtract (U : Set Coordinate4) (hU : IsOpen U)
 24483      (A B : TensorField4) (V : VectorField4)
 24484      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 24485      (x : Coordinate4) (hx : x∈U) :
 24486      coordinateMetricLie (fun y => A y-B y) V x=
 24487        coordinateMetricLie A V x-coordinateMetricLie B V x := by
 24488    ext i j
 24489    have hJ (k : Fin 4) := coordinatePartial_sub (fun y => A y i j) (fun y => B y i j)
 24490      x (smooth_matrix_differentiableAt U hU A hA x hx i j)
 24491        (smooth_matrix_differentiableAt U hU B hB x hx i j) k
 24492    simp only [coordinateMetricLie,scalarAlong,Matrix.sub_apply]
 24493    simp_rw [hJ]
 24494    simp only [Fin.sum_univ_four]
 24495    ring
 24496  
 24497  theorem coordinate_metric_lie_scalar_product (U : Set Coordinate4) (hU : IsOpen U)
 24498      (f : Coordinate4 → ℝ) (A : TensorField4) (V : VectorField4)
 24499      (hf : ContDiffOn ℝ ∞ f U) (hA : SmoothMatrixOn U A)
 24500      (x : Coordinate4) (hx : x∈U) :
 24501      coordinateMetricLie (fun y => f y • A y) V x=
 24502        scalarAlong V f x • A x+f x • coordinateMetricLie A V x := by
 24503    simp_rw [coordinate_metric_lie_matrix_formula]
 24504    unfold matrixTransport
 24505    simp_rw [tensor_jet_scalar_product U hU f A hf hA x hx]
 24506    simp only [Fin.sum_univ_four,Matrix.smul_mul,Matrix.mul_smul,scalarAlong]
 24507    module
 24508  
 24509  theorem metric_lie_einstein_operator (U : Set Coordinate4) (hU : IsOpen U)
 24510      (g : TensorField4) (V : VectorField4)
 24511      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 24512      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 24513      (x : Coordinate4) (hx : x∈U) :
 24514      einsteinMetricVariation g (coordinateMetricLie g V) x =
 24515        coordinateMetricLie (geometricEinsteinTensor g (fun y => (g y)⁻¹)
 24516          (leviCivitaField g (fun y => (g y)⁻¹))) V x := by
 24517    have hG := actual_levi_civita_smooth U hU g hg hi
 24518    have hR := coordinate_ricci_smooth U hU _ hG
 24519    have hsc := scalar_curvature_smooth U hU _ _ (smooth_matrix_inverse U g hg hi) hG
 24520    have hsg : SmoothMatrixOn U (fun y =>
 24521        (coordinateScalarCurvature (fun z => (g z)⁻¹)
 24522          (leviCivitaField g (fun z => (g z)⁻¹)) y/2) • g y) := by
 24523      intro i j
 24524      exact (hsc.div_const 2).mul (hg i j)
 24525    unfold einsteinMetricVariation
 24526    rw [metric_lie_ricci_operator U hU g V hg hV hs hi x hx,
 24527      metric_lie_scalar_operator U hU g V hg hV hs hi x hx]
 24528    unfold geometricEinsteinTensor
 24529    rw [coordinate_metric_lie_subtract U hU _ _ V hR hsg x hx,
 24530      coordinate_metric_lie_scalar_product U hU _ g V (hsc.div_const 2) hg x hx,
 24531      scalar_along_div_two U hU _ V hsc x hx]
 24532    abel
 24533  
 24534  theorem metric_lie_einstein_naturality (U : Set Coordinate4) (hU : IsOpen U)
 24535      (g : TensorField4) (V : VectorField4)
 24536      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 24537      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 24538      (x : Coordinate4) (hx : x∈U) :
 24539      HasDerivAt (fun t => geometricEinsteinTensor
 24540        (metricPerturbation g (coordinateMetricLie g V) t)
 24541        (perturbedMetricInverse g (coordinateMetricLie g V) t)
 24542        (perturbedLeviCivita g (coordinateMetricLie g V) t) x)
 24543        (coordinateMetricLie (geometricEinsteinTensor g (fun y => (g y)⁻¹)
 24544          (leviCivitaField g (fun y => (g y)⁻¹))) V x) 0 := by
 24545    rw [←metric_lie_einstein_operator U hU g V hg hV hs hi x hx]
 24546    exact metric_einstein_first_variation U hU g (coordinateMetricLie g V)
 24547      hg (coordinate_metric_lie_smooth U hU V g hV hg) hi x hx
 24548  
 24549  
 24550  #print axioms tensorPair
 24551  #print axioms tensor_pair_add_left
 24552  #print axioms tensor_pair_add_right
 24553  #print axioms tensor_pair_sub_left
 24554  #print axioms tensor_pair_transpose_left
 24555  #print axioms tensor_pair_transpose_right
 24556  #print axioms tensor_pair_scalar_transport
 24557  #print axioms inverse_metric_lie_variation
 24558  #print axioms metric_lie_ricci_operator
 24559  #print axioms metric_lie_scalar_operator
 24560  #print axioms metric_lie_scalar_naturality
 24561  #print axioms scalar_along_div_two
 24562  #print axioms coordinate_metric_lie_subtract
 24563  #print axioms coordinate_metric_lie_scalar_product
 24564  #print axioms metric_lie_einstein_operator
 24565  #print axioms metric_lie_einstein_naturality
 24566  end
 24567  end ChatgptAudit.EinsteinLie
 24568  ''',
 24569      "TGLExt/PauliCocycleGenerator.lean":
 24570  r'''-- ---------------------------------------------------------------------
 24571  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 24572  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 24573  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 24574  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 24575  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 24576  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 24577  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 24578  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 24579  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 24580  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 24581  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 24582  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 24583  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 24584  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 24585  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 24586  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 24587  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 24588  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 24589  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 24590  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 24591  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 24592  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 24593  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 24594  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 24595  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 24596  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 24597  -- ---------------------------------------------------------------------
 24598  import TGLExt.PauliInteractionCocycle
 24599  import TGLExt.DerivativeFromLinearCutoffError
 24600  import TGLExt.CanonicalCocycleDerivative
 24601  
 24602  set_option autoImplicit false
 24603  set_option maxHeartbeats 700000
 24604  namespace ChatgptAudit.PauliGenerator
 24605  open TGLExt Filter Topology Set ChatgptAudit ChatgptAudit.UnitaryDuhamel
 24606    ChatgptAudit.SummableInteraction ChatgptAudit.AdmissibleInteraction
 24607    ChatgptAudit.PauliCocycle ChatgptAudit.CutoffDerivative ChatgptAudit.CocycleDerivative
 24608  noncomputable section
 24609  
 24610  theorem cutoff_generators_tendsto (P : SiteProfile) (c : SummableCouplingData) :
 24611      Tendsto (fun N => Complex.I • certifiedPrefix P c N) atTop
 24612        (𝓝 (Complex.I • certifiedInteraction P c)) :=
 24613    tendsto_const_nhds.smul (certified_prefix_converges P c)
 24614  
 24615  /-- The derivative of the infinite cocycle is derived from its linear cutoff error. -/
 24616  theorem pauli_cocycle_generator_zero (P : SiteProfile) (c : SummableCouplingData) :
 24617      HasDerivAt (pauliCocycle P c) (Complex.I • certifiedInteraction P c) 0 :=
 24618    hasDerivAt_of_linear_cutoff_error_auto_base
 24619      (pauliCocycle P c) (pauliCutoffCocycle P c)
 24620      (fun N => Complex.I • certifiedPrefix P c N) (Complex.I • certifiedInteraction P c)
 24621      (pauliCutoffError c) (pauli_cutoff_generator P c) (cutoff_generators_tendsto P c)
 24622      (pauli_cutoff_error_nonnegative c) (pauli_cutoff_error_tendsto c)
 24623      (pauli_cocycle_cutoff_bound P c)
 24624  
 24625  theorem pauli_cocycle_generator_equation (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 24626      HasDerivAt (pauliCocycle P c)
 24627        (pauliCocycle P c t * (Complex.I • modularConjugation P t (certifiedInteraction P c))) t :=
 24628    canonical_cocycle_generator_equation P (pauliCocycle P c) (certifiedInteraction P c)
 24629      (pauli_cocycle_twisted P c) (pauli_cocycle_generator_zero P c) t
 24630  
 24631  theorem pauli_cocycle_differentiable (P : SiteProfile) (c : SummableCouplingData) :
 24632      Differentiable ℝ (pauliCocycle P c) :=
 24633    fun t => (pauli_cocycle_generator_equation P c t).differentiableAt
 24634  
 24635  theorem constant_cocycle_forces_zero_interaction (P : SiteProfile) (c : SummableCouplingData)
 24636      (h : ∀ t, pauliCocycle P c t = 1) : certifiedInteraction P c = 0 := by
 24637    have he : pauliCocycle P c = (fun _ : ℝ => (1 : Operator P)) := funext h
 24638    have hd := pauli_cocycle_generator_zero P c
 24639    rw [he] at hd
 24640    have hz := hd.unique (hasDerivAt_const (0 : ℝ) (1 : Operator P))
 24641    have hn := congrArg norm hz
 24642    simp only [norm_smul, Complex.norm_I, one_mul, norm_zero] at hn
 24643    exact norm_eq_zero.mp hn
 24644  
 24645  theorem single_bond_interaction_ne_zero (P : SiteProfile) :
 24646      certifiedInteraction P singleBondData ≠ 0 := by
 24647    intro h
 24648    have hc := certified_single_bond_interacts P
 24649    apply hc
 24650    rw [h]
 24651    simp
 24652  
 24653  theorem single_bond_cocycle_nontrivial (P : SiteProfile) :
 24654      ¬ ∀ t : ℝ, pauliCocycle P singleBondData t = 1 := by
 24655    intro h
 24656    exact single_bond_interaction_ne_zero P
 24657      (constant_cocycle_forces_zero_interaction P singleBondData h)
 24658  
 24659  #print axioms cutoff_generators_tendsto
 24660  #print axioms pauli_cocycle_generator_zero
 24661  #print axioms pauli_cocycle_generator_equation
 24662  #print axioms pauli_cocycle_differentiable
 24663  #print axioms constant_cocycle_forces_zero_interaction
 24664  #print axioms single_bond_interaction_ne_zero
 24665  #print axioms single_bond_cocycle_nontrivial
 24666  end
 24667  end ChatgptAudit.PauliGenerator
 24668  ''',
 24669      "TGLExt/PauliPerturbedDynamics.lean":
 24670  r'''-- ---------------------------------------------------------------------
 24671  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 24672  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 24673  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 24674  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 24675  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 24676  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 24677  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 24678  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 24679  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 24680  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 24681  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 24682  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 24683  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 24684  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 24685  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 24686  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 24687  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 24688  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 24689  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 24690  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 24691  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 24692  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 24693  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 24694  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 24695  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 24696  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 24697  -- ---------------------------------------------------------------------
 24698  import TGLExt.PauliInteractionCocycle
 24699  import Mathlib.Algebra.Star.UnitaryStarAlgAut
 24700  
 24701  set_option autoImplicit false
 24702  set_option maxHeartbeats 800000
 24703  namespace ChatgptAudit.PerturbedDynamics
 24704  open TGLExt Filter Topology Set ChatgptAudit
 24705    ChatgptAudit.UnitaryDuhamel ChatgptAudit.PauliCocycle
 24706    ChatgptAudit.SummableInteraction ChatgptAudit.AdmissibleInteraction
 24707    ChatgptAudit.InteractionOrbit
 24708  noncomputable section
 24709  
 24710  def pauliCocycleUnitary (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 24711      unitary (Operator P) := ⟨pauliCocycle P c t,pauli_cocycle_unitary P c t⟩
 24712  
 24713  def perturbedAction (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 24714      Operator P ≃⋆ₐ[ℂ] Operator P :=
 24715    (modularConjugation P t).trans
 24716      (Unitary.conjStarAlgAut ℂ (Operator P) (pauliCocycleUnitary P c t))
 24717  
 24718  theorem perturbed_action_formula (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24719      (A : Operator P) :
 24720      perturbedAction P c t A =
 24721        pauliCocycle P c t * modularConjugation P t A * star (pauliCocycle P c t) := rfl
 24722  
 24723  theorem perturbed_action_zero (P : SiteProfile) (c : SummableCouplingData) (A : Operator P) :
 24724      perturbedAction P c 0 A=A := by
 24725    rw [perturbed_action_formula,pauli_cocycle_zero,canonical_conjugation_zero,star_one,
 24726      one_mul,mul_one]
 24727  
 24728  theorem perturbed_action_zero_equiv (P : SiteProfile) (c : SummableCouplingData) :
 24729      perturbedAction P c 0=(StarAlgEquiv.refl : Operator P ≃⋆ₐ[ℂ] Operator P) := by
 24730    apply StarAlgEquiv.ext
 24731    intro A
 24732    exact perturbed_action_zero P c A
 24733  
 24734  theorem perturbed_action_group (P : SiteProfile) (c : SummableCouplingData) (s t : ℝ)
 24735      (A : Operator P) :
 24736      perturbedAction P c s (perturbedAction P c t A)=perturbedAction P c (s+t) A := by
 24737    change pauliCocycle P c s *
 24738      modularConjugation P s (pauliCocycle P c t * modularConjugation P t A *
 24739        star (pauliCocycle P c t)) * star (pauliCocycle P c s) =
 24740      pauliCocycle P c (s+t) * modularConjugation P (s+t) A * star (pauliCocycle P c (s+t))
 24741    rw [map_mul,map_mul,map_star,canonical_conjugation_group]
 24742    rw [pauli_cocycle_twisted P c s t]
 24743    simp only [star_mul,mul_assoc]
 24744  
 24745  theorem perturbed_action_inverse_left (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24746      (A : Operator P) :
 24747      perturbedAction P c (-t) (perturbedAction P c t A)=A := by
 24748    rw [perturbed_action_group,neg_add_cancel,perturbed_action_zero]
 24749  
 24750  theorem perturbed_action_inverse_right (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24751      (A : Operator P) :
 24752      perturbedAction P c t (perturbedAction P c (-t) A)=A := by
 24753    rw [perturbed_action_group,add_neg_cancel,perturbed_action_zero]
 24754  
 24755  theorem perturbed_action_symm (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 24756      (perturbedAction P c t).symm=perturbedAction P c (-t) := by
 24757    apply StarAlgEquiv.ext
 24758    intro A
 24759    apply (perturbedAction P c t).injective
 24760    change perturbedAction P c t ((perturbedAction P c t).symm A)=
 24761      perturbedAction P c t (perturbedAction P c (-t) A)
 24762    rw [StarAlgEquiv.apply_symm_apply,perturbed_action_inverse_right]
 24763  
 24764  theorem perturbed_action_mul (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24765      (A B : Operator P) :
 24766      perturbedAction P c t (A*B)=perturbedAction P c t A*perturbedAction P c t B :=
 24767    map_mul _ A B
 24768  
 24769  theorem perturbed_action_star (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24770      (A : Operator P) :
 24771      perturbedAction P c t (star A)=star (perturbedAction P c t A) :=
 24772    map_star _ A
 24773  
 24774  theorem perturbed_action_mem_factor (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24775      (A : Operator P) (hA : A∈theFactorObject P) :
 24776      perturbedAction P c t A∈theFactorObject P := by
 24777    rw [perturbed_action_formula]
 24778    exact (theFactorObject P).mul_mem
 24779      ((theFactorObject P).mul_mem (pauli_cocycle_mem_factor P c t)
 24780        ((modularConjugation_preserves_factor P t A).mp hA))
 24781      ((theFactorObject P).toStarSubalgebra.star_mem' (pauli_cocycle_mem_factor P c t))
 24782  
 24783  theorem perturbed_action_factor_iff (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24784      (A : Operator P) :
 24785      A∈theFactorObject P ↔ perturbedAction P c t A∈theFactorObject P := by
 24786    constructor
 24787    · exact perturbed_action_mem_factor P c t A
 24788    · intro h
 24789      have hb := perturbed_action_mem_factor P c (-t) (perturbedAction P c t A) h
 24790      rwa [perturbed_action_inverse_left] at hb
 24791  
 24792  theorem perturbed_action_norm (P : SiteProfile) (c : SummableCouplingData) (t : ℝ)
 24793      (A : Operator P) :
 24794      ‖perturbedAction P c t A‖=‖A‖ := by
 24795    rw [perturbed_action_formula,
 24796      CStarRing.norm_mul_mem_unitary _ (Unitary.star_mem (pauli_cocycle_unitary P c t)),
 24797      CStarRing.norm_mem_unitary_mul _ (pauli_cocycle_unitary P c t),
 24798      canonical_conjugation_norm]
 24799  
 24800  theorem perturbed_action_isometry (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 24801      Isometry (perturbedAction P c t) := by
 24802    apply isometry_iff_dist_eq.mpr
 24803    intro A B
 24804    rw [dist_eq_norm,dist_eq_norm,←map_sub,perturbed_action_norm]
 24805  
 24806  theorem perturbed_action_operator_continuous (P : SiteProfile) (c : SummableCouplingData)
 24807      (t : ℝ) : Continuous (perturbedAction P c t) :=
 24808    (perturbed_action_isometry P c t).continuous
 24809  
 24810  theorem perturbed_orbit_continuous_of_canonical (P : SiteProfile) (c : SummableCouplingData)
 24811      (A : Operator P) (hA : Continuous (fun t : ℝ => modularConjugation P t A)) :
 24812      Continuous (fun t : ℝ => perturbedAction P c t A) := by
 24813    simp only [perturbed_action_formula]
 24814    exact ((pauli_cocycle_continuous P c).mul hA).mul
 24815      (pauli_cocycle_continuous P c).star
 24816  
 24817  theorem perturbed_potential_orbit_continuous (P : SiteProfile) (c : SummableCouplingData) :
 24818      Continuous (fun t : ℝ => perturbedAction P c t (certifiedInteraction P c)) :=
 24819    perturbed_orbit_continuous_of_canonical P c _ (interaction_orbit_continuous P c)
 24820  
 24821  
 24822  #print axioms pauliCocycleUnitary
 24823  #print axioms perturbedAction
 24824  #print axioms perturbed_action_formula
 24825  #print axioms perturbed_action_zero
 24826  #print axioms perturbed_action_zero_equiv
 24827  #print axioms perturbed_action_group
 24828  #print axioms perturbed_action_inverse_left
 24829  #print axioms perturbed_action_inverse_right
 24830  #print axioms perturbed_action_symm
 24831  #print axioms perturbed_action_mul
 24832  #print axioms perturbed_action_star
 24833  #print axioms perturbed_action_mem_factor
 24834  #print axioms perturbed_action_factor_iff
 24835  #print axioms perturbed_action_norm
 24836  #print axioms perturbed_action_isometry
 24837  #print axioms perturbed_action_operator_continuous
 24838  #print axioms perturbed_orbit_continuous_of_canonical
 24839  #print axioms perturbed_potential_orbit_continuous
 24840  end
 24841  end ChatgptAudit.PerturbedDynamics
 24842  ''',
 24843      "TGLExt/FiniteLeviCivita.lean":
 24844  r'''-- ---------------------------------------------------------------------
 24845  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 24846  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 24847  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 24848  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 24849  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 24850  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 24851  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 24852  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 24853  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 24854  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 24855  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 24856  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 24857  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 24858  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 24859  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 24860  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 24861  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 24862  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 24863  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 24864  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 24865  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 24866  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 24867  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 24868  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 24869  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 24870  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 24871  -- ---------------------------------------------------------------------
 24872  import TGLExt.FiniteCoordinateMap
 24873  
 24874  set_option autoImplicit false
 24875  set_option maxHeartbeats 1600000
 24876  namespace ChatgptAudit.FiniteLeviCivita
 24877  open Matrix Filter Topology Set TGLExt ChatgptAudit.FiniteCoordinates
 24878    ChatgptAudit.GeneralMetric ChatgptAudit.MetricLie
 24879  open scoped ContDiff Matrix.Norms.Elementwise
 24880  noncomputable section
 24881  variable {U W : Set Coordinate4}
 24882  
 24883  def connectionPullbackJet (J D : Tensor4) (H Gamma : ConnectionMatrix4)
 24884      (i : Fin 4) : Tensor4 :=
 24885    D * ((∑ a : Fin 4, J a i • Gamma a) * J + H i)
 24886  
 24887  def pullbackConnection (C : SmoothCoordinateChange U W) (Gamma : ConnectionField4) :
 24888      ConnectionField4 :=
 24889    fun x => connectionPullbackJet (changeJacobian C x) (inverseChangeJacobian C x)
 24890      (tensorFieldJet (changeJacobian C) x) (Gamma (C.forward x))
 24891  
 24892  theorem metric_torsion_free_connection_unique (g gi : Tensor4)
 24893      (dg Gamma : ConnectionMatrix4) (hg : gᵀ = g) (hi : gi*g = 1)
 24894      (hm : ∀ i, dg i = (Gamma i)ᵀ*g + g*Gamma i)
 24895      (ht : ∀ i j a, Gamma i a j = Gamma j a i) :
 24896      Gamma = leviCivitaJet gi dg := by
 24897    have hl (i j k : Fin 4) : (g*Gamma i) j k = (g*Gamma k) j i := by
 24898      simp only [Matrix.mul_apply]
 24899      apply Finset.sum_congr rfl
 24900      intro a _
 24901      rw [ht i k a]
 24902    have hc (i j k : Fin 4) : dg i j k = (g*Gamma i) k j + (g*Gamma i) j k := by
 24903      rw [hm i]
 24904      have he : (Gamma i)ᵀ*g = (g*Gamma i)ᵀ := by rw [Matrix.transpose_mul,hg]
 24905      rw [he]
 24906      rfl
 24907    have hh (i : Fin 4) : lowerChristoffelJet dg i = g*Gamma i := by
 24908      ext j k
 24909      unfold lowerChristoffelJet
 24910      rw [hc i j k,hc k i j,hc j i k,hl k j i,hl k i j,hl j k i]
 24911      ring
 24912    funext i
 24913    rw [leviCivitaJet,hh i,← Matrix.mul_assoc,hi,one_mul]
 24914  
 24915  theorem connection_pullback_torsion_free (J D : Tensor4) (H Gamma : ConnectionMatrix4)
 24916      (hH : ∀ i a j, H i a j = H j a i)
 24917      (hG : ∀ i j a, Gamma i a j = Gamma j a i) :
 24918      ∀ i j a, connectionPullbackJet J D H Gamma i a j =
 24919        connectionPullbackJet J D H Gamma j a i := by
 24920    have hin (i j b : Fin 4) :
 24921        ((∑ a : Fin 4, J a i • Gamma a)*J + H i) b j =
 24922          ((∑ a : Fin 4, J a j • Gamma a)*J + H j) b i := by
 24923      simp only [Matrix.add_apply,Matrix.mul_apply,Matrix.sum_apply,Matrix.smul_apply,
 24924        smul_eq_mul,Finset.sum_mul]
 24925      rw [hH i b j]
 24926      congr 1
 24927      calc
 24928        (∑ a : Fin 4, ∑ k : Fin 4, (J a i * Gamma a b k) * J k j) =
 24929          ∑ k : Fin 4, ∑ a : Fin 4, (J a i * Gamma a b k) * J k j :=
 24930            Finset.sum_comm
 24931        _ = ∑ a : Fin 4, ∑ k : Fin 4, (J a j * Gamma a b k) * J k i := by
 24932          apply Finset.sum_congr rfl
 24933          intro k _
 24934          apply Finset.sum_congr rfl
 24935          intro a _
 24936          rw [hG a k b]
 24937          ring
 24938    intro i j a
 24939    unfold connectionPullbackJet
 24940    simp only [Matrix.mul_apply]
 24941    apply Finset.sum_congr rfl
 24942    intro b _
 24943    rw [hin i j b]
 24944  
 24945  theorem connection_pullback_metric_identity (g J D : Tensor4)
 24946      (dg H Gamma : ConnectionMatrix4) (hJD : J*D = 1)
 24947      (hm : ∀ a, dg a = (Gamma a)ᵀ*g + g*Gamma a) (i : Fin 4) :
 24948      (H i)ᵀ*g*J + Jᵀ*(∑ a : Fin 4, J a i • dg a)*J + Jᵀ*g*H i =
 24949        (connectionPullbackJet J D H Gamma i)ᵀ*(Jᵀ*g*J) +
 24950          (Jᵀ*g*J)*connectionPullbackJet J D H Gamma i := by
 24951    let A : Tensor4 := ∑ a : Fin 4, J a i • Gamma a
 24952    have ht : Dᵀ*Jᵀ = 1 := by rw [← Matrix.transpose_mul,hJD,Matrix.transpose_one]
 24953    have hd : (∑ a : Fin 4, J a i • dg a) = Aᵀ*g + g*A := by
 24954      simp_rw [hm]
 24955      exact connection_metric_sum (fun _ => Gamma) 0 (fun a => J a i) g
 24956    have hl : (connectionPullbackJet J D H Gamma i)ᵀ*(Jᵀ*g*J) =
 24957        Jᵀ*Aᵀ*g*J + (H i)ᵀ*g*J := by
 24958      change (D*(A*J+H i))ᵀ*(Jᵀ*g*J) = _
 24959      calc
 24960        _ = ((Jᵀ*Aᵀ+(H i)ᵀ)*(Dᵀ*Jᵀ))*g*J := by
 24961          simp only [Matrix.transpose_mul,Matrix.transpose_add]
 24962          noncomm_ring
 24963        _ = _ := by rw [ht]; noncomm_ring
 24964    have hr : (Jᵀ*g*J)*connectionPullbackJet J D H Gamma i =
 24965        Jᵀ*g*A*J + Jᵀ*g*H i := by
 24966      change (Jᵀ*g*J)*(D*(A*J+H i)) = _
 24967      calc
 24968        _ = Jᵀ*g*(J*D)*(A*J+H i) := by noncomm_ring
 24969        _ = _ := by rw [hJD]; noncomm_ring
 24970    rw [hd,hl,hr]
 24971    noncomm_ring
 24972  
 24973  theorem pullback_metric_jet (C : SmoothCoordinateChange U W) (g : TensorField4)
 24974      (hg : SmoothMatrixOn W g) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
 24975      tensorFieldJet (pullbackMetric C g) x i =
 24976        (tensorFieldJet (changeJacobian C) x i)ᵀ * g (C.forward x) * changeJacobian C x +
 24977          (changeJacobian C x)ᵀ * (∑ a : Fin 4,
 24978            changeJacobian C x a i • tensorFieldJet g (C.forward x) a) * changeJacobian C x +
 24979          (changeJacobian C x)ᵀ * g (C.forward x) * tensorFieldJet (changeJacobian C) x i := by
 24980    have hJ := change_jacobian_smooth C
 24981    have hJt := SmoothMatrixOn.transpose U _ hJ
 24982    have hGc := matrix_composition_smooth C g hg
 24983    have hdiff (A : TensorField4) (hA : SmoothMatrixOn U A) :=
 24984      smooth_matrix_differentiableAt U C.source_open A hA x hx
 24985    unfold pullbackMetric
 24986    rw [tensorFieldJet_mul _ _ x (hdiff _ (SmoothMatrixOn.mul U _ _ hJt hGc))
 24987      (hdiff _ hJ) i]
 24988    rw [tensorFieldJet_mul _ _ x (hdiff _ hJt) (hdiff _ hGc) i]
 24989    rw [tensorFieldJet_transpose,tensor_jet_composition C g hg x hx i]
 24990    noncomm_ring
 24991  
 24992  theorem pullback_connection_metric_formula (C : SmoothCoordinateChange U W)
 24993      (g : TensorField4) (Gamma : ConnectionField4)
 24994      (hg : SmoothMatrixOn W g) (hm : MetricCompatibleOn W g Gamma)
 24995      (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
 24996      tensorFieldJet (pullbackMetric C g) x i =
 24997        (pullbackConnection C Gamma x i)ᵀ * pullbackMetric C g x +
 24998          pullbackMetric C g x * pullbackConnection C Gamma x i := by
 24999    rw [pullback_metric_jet C g hg x hx i]
 25000    exact connection_pullback_metric_identity (g (C.forward x)) (changeJacobian C x)
 25001      (inverseChangeJacobian C x) (tensorFieldJet g (C.forward x))
 25002      (tensorFieldJet (changeJacobian C) x) (Gamma (C.forward x))
 25003      (jacobian_mul_inverse_jacobian C x hx)
 25004      (metric_compatibility_formula W g Gamma hm (C.forward x) (C.forward_maps hx)) i
 25005  
 25006  theorem pullback_connection_metric_compatible (C : SmoothCoordinateChange U W)
 25007      (g : TensorField4) (Gamma : ConnectionField4)
 25008      (hg : SmoothMatrixOn W g) (hm : MetricCompatibleOn W g Gamma) :
 25009      MetricCompatibleOn U (pullbackMetric C g) (pullbackConnection C Gamma) := by
 25010    intro x hx i
 25011    rw [covariantTensorJet,pullback_connection_metric_formula C g Gamma hg hm x hx i]
 25012    abel
 25013  
 25014  theorem pullback_connection_torsion_free (C : SmoothCoordinateChange U W)
 25015      (Gamma : ConnectionField4)
 25016      (ht : ∀ y ∈ W, ∀ i j a, Gamma y i a j = Gamma y j a i)
 25017      (x : Coordinate4) (hx : x ∈ U) :
 25018      ∀ i j a, pullbackConnection C Gamma x i a j = pullbackConnection C Gamma x j a i :=
 25019    connection_pullback_torsion_free _ _ _ _
 25020      (change_jacobian_hessian_symmetry C x hx) (ht (C.forward x) (C.forward_maps hx))
 25021  
 25022  theorem levi_civita_finite_coordinate_transformation (C : SmoothCoordinateChange U W)
 25023      (g : TensorField4) (hg : SmoothMatrixOn W g)
 25024      (hl : ∀ y ∈ W, LorentzByCongruence (g y))
 25025      (x : Coordinate4) (hx : x ∈ U) :
 25026      leviCivitaField (pullbackMetric C g) (metricInverse (pullbackMetric C g)) x =
 25027        pullbackConnection C (leviCivitaField g (metricInverse g)) x := by
 25028    have hs : ∀ y ∈ W, (g y)ᵀ = g y :=
 25029      fun y hy => lorentz_metric_symmetric (g y) (hl y hy)
 25030    have hi : ∀ y ∈ W, metricInverse g y * g y = 1 :=
 25031      fun y hy => constructed_metric_inverse_left g y (hl y hy)
 25032    have hir : ∀ y ∈ W, g y * metricInverse g y = 1 :=
 25033      fun y hy => constructed_metric_inverse_right g y (hl y hy)
 25034    have hm := levi_civita_field_metric_compatible W C.target_open g (metricInverse g) hs hi hir
 25035    have ht := levi_civita_field_torsion_free W C.target_open g (metricInverse g) hs
 25036    have hpg := pullback_metric_lorentz C g x hx (hl (C.forward x) (C.forward_maps hx))
 25037    exact (metric_torsion_free_connection_unique (pullbackMetric C g x)
 25038      (metricInverse (pullbackMetric C g) x) (tensorFieldJet (pullbackMetric C g) x)
 25039      (pullbackConnection C (leviCivitaField g (metricInverse g)) x)
 25040      (lorentz_metric_symmetric _ hpg)
 25041      (constructed_metric_inverse_left (pullbackMetric C g) x hpg)
 25042      (pullback_connection_metric_formula C g _ hg hm x hx)
 25043      (pullback_connection_torsion_free C _ ht x hx)).symm
 25044  
 25045  #print axioms connectionPullbackJet
 25046  #print axioms pullbackConnection
 25047  #print axioms metric_torsion_free_connection_unique
 25048  #print axioms connection_pullback_torsion_free
 25049  #print axioms connection_pullback_metric_identity
 25050  #print axioms pullback_metric_jet
 25051  #print axioms pullback_connection_metric_formula
 25052  #print axioms pullback_connection_metric_compatible
 25053  #print axioms pullback_connection_torsion_free
 25054  #print axioms levi_civita_finite_coordinate_transformation
 25055  end
 25056  end ChatgptAudit.FiniteLeviCivita
 25057  ''',
 25058      "TGLExt/GravitationalChartGluing.lean":
 25059  r'''-- ---------------------------------------------------------------------
 25060  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 25061  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 25062  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 25063  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 25064  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 25065  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 25066  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 25067  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 25068  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 25069  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 25070  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 25071  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 25072  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 25073  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 25074  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 25075  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 25076  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 25077  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 25078  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 25079  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 25080  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 25081  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 25082  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 25083  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 25084  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 25085  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 25086  -- ---------------------------------------------------------------------
 25087  import TGLExt.UnifiedRecordedPreparation
 25088  import TGLExt.JointPreparationCovariance
 25089  import Mathlib.Logic.Relation
 25090  
 25091  set_option autoImplicit false
 25092  set_option maxHeartbeats 600000
 25093  namespace ChatgptAudit.ChartGluing
 25094  open Matrix Set Filter Topology TGLExt
 25095    ChatgptAudit.JointCovariance ChatgptAudit.GeneralMetric
 25096    ChatgptAudit.GeneralClausius ChatgptAudit.GravitationalRecord
 25097    ChatgptAudit.UnifiedRecorded ChatgptAudit.Micro021
 25098  noncomputable section
 25099  
 25100  def recordEinstein {U : Set Coordinate4} (R : GravitationalResponseRecord U) : TensorField4 :=
 25101    geometricEinsteinTensor (recordMetric R) (metricInverse (recordMetric R))
 25102      (leviCivitaField (recordMetric R) (metricInverse (recordMetric R)))
 25103  
 25104  theorem record_metric_ne_zero {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 25105      (x : Coordinate4) (hx : x ∈ U) : recordMetric R x ≠ 0 := by
 25106    intro hz
 25107    have hn := lorentz_metric_det_negative (recordMetric R x) (record_metric_lorentz R x hx)
 25108    rw [hz, Matrix.det_zero (by infer_instance : Nonempty (Fin 4))] at hn
 25109    exact (lt_irrefl 0) hn
 25110  
 25111  theorem einstein_scalar_unique (g E T : Tensor4) (k a b : ℝ) (hg : g ≠ 0)
 25112      (ha : E + a • g = k • T) (hb : E + b • g = k • T) : a = b := by
 25113    exact smul_left_injective ℝ hg (add_left_cancel (ha.trans hb.symm))
 25114  
 25115  theorem frame_equation_transport (F g E T : Tensor4) (k a : ℝ)
 25116      (h : E + a • g = k • T) :
 25117      frameMetric F E + a • frameMetric F g = k • frameMetric F T := by
 25118    have ht := congrArg (frameMetric F) h
 25119    simpa only [frameMetric, Matrix.mul_add, Matrix.add_mul,
 25120      Matrix.mul_smul, Matrix.smul_mul] using ht
 25121  
 25122  /-- Tensorial matching at an overlap. The equality for the geometric Einstein tensor
 25123  is an explicit naturality obligation, not inferred from a change of labels. -/
 25124  def RecordOverlap {ι : Type} (U : ι → Set Coordinate4)
 25125      (R : ∀ i, GravitationalResponseRecord (U i)) (i j : ι) : Prop :=
 25126    ∃ x ∈ U i, ∃ y ∈ U j, ∃ F : Tensor4,
 25127      F.det ≠ 0 ∧
 25128      recordMetric (R j) y = frameMetric F (recordMetric (R i) x) ∧
 25129      recordSource (R j) y = frameMetric F (recordSource (R i) x) ∧
 25130      recordEinstein (R j) y = frameMetric F (recordEinstein (R i) x)
 25131  
 25132  theorem overlap_cosmological_equal {ι : Type} (U : ι → Set Coordinate4)
 25133      (R : ∀ i, GravitationalResponseRecord (U i)) (k : ℝ) (a : ι → ℝ)
 25134      (hlocal : ∀ i x, x ∈ U i →
 25135        recordEinstein (R i) x + a i • recordMetric (R i) x = k • recordSource (R i) x)
 25136      (i j : ι) (hij : RecordOverlap U R i j) : a i = a j := by
 25137    rcases hij with ⟨x, hx, y, hy, F, _hF, hg, hT, hE⟩
 25138    have ht := frame_equation_transport F (recordMetric (R i) x)
 25139      (recordEinstein (R i) x) (recordSource (R i) x) k (a i) (hlocal i x hx)
 25140    rw [← hg, ← hT, ← hE] at ht
 25141    exact einstein_scalar_unique _ _ _ k (a i) (a j)
 25142      (record_metric_ne_zero (R j) y hy) ht (hlocal j y hy)
 25143  
 25144  theorem overlap_chain_cosmological_equal {ι : Type} (U : ι → Set Coordinate4)
 25145      (R : ∀ i, GravitationalResponseRecord (U i)) (k : ℝ) (a : ι → ℝ)
 25146      (hlocal : ∀ i x, x ∈ U i →
 25147        recordEinstein (R i) x + a i • recordMetric (R i) x = k • recordSource (R i) x)
 25148      (i j : ι) (hij : Relation.EqvGen (RecordOverlap U R) i j) : a i = a j := by
 25149    induction hij with
 25150    | rel i j h => exact overlap_cosmological_equal U R k a hlocal i j h
 25151    | refl => rfl
 25152    | symm i j _ ih => exact ih.symm
 25153    | trans i j l _ _ hij hjl => exact hij.trans hjl
 25154  
 25155  theorem local_equations_glue {ι : Type} (U : ι → Set Coordinate4)
 25156      (R : ∀ i, GravitationalResponseRecord (U i)) (k : ℝ) (anchor : ι)
 25157      (hconnected : ∀ i, Relation.EqvGen (RecordOverlap U R) anchor i)
 25158      (hlocal : ∀ i, ∃ a : ℝ, ∀ x ∈ U i,
 25159        recordEinstein (R i) x + a • recordMetric (R i) x = k • recordSource (R i) x) :
 25160      ∃ a : ℝ, ∀ i x, x ∈ U i →
 25161        recordEinstein (R i) x + a • recordMetric (R i) x = k • recordSource (R i) x := by
 25162    choose a ha using hlocal
 25163    refine ⟨a anchor, ?_⟩
 25164    intro i x hx
 25165    rw [overlap_chain_cosmological_equal U R k a ha anchor i (hconnected i)]
 25166    exact ha i x hx
 25167  
 25168  theorem global_cosmological_unique {ι : Type} (U : ι → Set Coordinate4)
 25169      (R : ∀ i, GravitationalResponseRecord (U i)) (k a b : ℝ)
 25170      (hnonempty : ∃ i, (U i).Nonempty)
 25171      (ha : ∀ i x, x ∈ U i →
 25172        recordEinstein (R i) x + a • recordMetric (R i) x = k • recordSource (R i) x)
 25173      (hb : ∀ i x, x ∈ U i →
 25174        recordEinstein (R i) x + b • recordMetric (R i) x = k • recordSource (R i) x) :
 25175      a = b := by
 25176    rcases hnonempty with ⟨i, x, hx⟩
 25177    exact einstein_scalar_unique _ _ _ k a b (record_metric_ne_zero (R i) x hx)
 25178      (ha i x hx) (hb i x hx)
 25179  
 25180  /-- Local physical premises applied to the actual 48-outcome preparation.
 25181  It contains no Einstein equation as a field. -/
 25182  structure AreaChart (eta : ℝ) where
 25183    domain : Set Coordinate4
 25184    open_domain : IsOpen domain
 25185    connected_domain : IsPreconnected domain
 25186    record : GravitationalResponseRecord domain
 25187    screens : MetricScreenFamily domain (recordMetric record)
 25188    conserved : ∀ x ∈ domain, ∀ j,
 25189      tensorFieldDivergence (metricInverse (recordMetric record))
 25190        (leviCivitaField (recordMetric record) (metricInverse (recordMetric record)))
 25191        (recordSource record) x j = 0
 25192    area : ∀ x (hx : x ∈ domain) d (hv : d ≠ 0)
 25193      (hn : tensorQuad (recordMetric record x) d = 0),
 25194      Tendsto (fun t => microscopicAreaError (unifiedPreparation record x d) eta
 25195        (inducedArea (recordMetric record) (screens x hx d hv hn).curve
 25196          (screens x hx d hv hn).screen.vectors) t / t^2) (𝓝[<] (0 : ℝ)) (𝓝 0)
 25197  
 25198  theorem area_chart_einstein {eta : ℝ} (C : AreaChart eta) (heta : eta ≠ 0) :
 25199      ∃ a : ℝ, ∀ x ∈ C.domain,
 25200        recordEinstein C.record x + a • recordMetric C.record x =
 25201          (2*Real.pi/eta) • recordSource C.record x :=
 25202    unified_einstein_from_area C.domain C.open_domain C.connected_domain
 25203      C.record C.screens eta heta C.conserved C.area
 25204  
 25205  theorem area_atlas_global_einstein {ι : Type} (eta : ℝ) (heta : eta ≠ 0)
 25206      (C : ι → AreaChart eta) (anchor : ι)
 25207      (hconnected : ∀ i, Relation.EqvGen
 25208        (RecordOverlap (fun i => (C i).domain) (fun i => (C i).record)) anchor i) :
 25209      ∃ a : ℝ, ∀ i x, x ∈ (C i).domain →
 25210        recordEinstein (C i).record x + a • recordMetric (C i).record x =
 25211          (2*Real.pi/eta) • recordSource (C i).record x := by
 25212    apply local_equations_glue (fun i => (C i).domain) (fun i => (C i).record)
 25213      (2*Real.pi/eta) anchor hconnected
 25214    intro i
 25215    exact area_chart_einstein (C i) heta
 25216  
 25217  theorem area_atlas_unique_global_einstein {ι : Type} (eta : ℝ) (heta : eta ≠ 0)
 25218      (C : ι → AreaChart eta) (anchor : ι)
 25219      (hnonempty : ∃ i, (C i).domain.Nonempty)
 25220      (hconnected : ∀ i, Relation.EqvGen
 25221        (RecordOverlap (fun i => (C i).domain) (fun i => (C i).record)) anchor i) :
 25222      ∃! a : ℝ, ∀ i x, x ∈ (C i).domain →
 25223        recordEinstein (C i).record x + a • recordMetric (C i).record x =
 25224          (2*Real.pi/eta) • recordSource (C i).record x := by
 25225    rcases area_atlas_global_einstein eta heta C anchor hconnected with ⟨a, ha⟩
 25226    refine ⟨a, ha, ?_⟩
 25227    intro b hb
 25228    exact global_cosmological_unique (fun i => (C i).domain) (fun i => (C i).record)
 25229      (2*Real.pi/eta) b a hnonempty hb ha
 25230  
 25231  #print axioms recordEinstein
 25232  #print axioms record_metric_ne_zero
 25233  #print axioms einstein_scalar_unique
 25234  #print axioms frame_equation_transport
 25235  #print axioms RecordOverlap
 25236  #print axioms overlap_cosmological_equal
 25237  #print axioms overlap_chain_cosmological_equal
 25238  #print axioms local_equations_glue
 25239  #print axioms global_cosmological_unique
 25240  #print axioms AreaChart
 25241  #print axioms area_chart_einstein
 25242  #print axioms area_atlas_global_einstein
 25243  #print axioms area_atlas_unique_global_einstein
 25244  end
 25245  end ChatgptAudit.ChartGluing
 25246  ''',
 25247      "TGLExt/SelectedGravitationalAtlas.lean":
 25248  r'''-- ---------------------------------------------------------------------
 25249  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 25250  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 25251  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 25252  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 25253  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 25254  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 25255  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 25256  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 25257  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 25258  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 25259  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 25260  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 25261  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 25262  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 25263  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 25264  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 25265  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 25266  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 25267  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 25268  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 25269  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 25270  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 25271  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 25272  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 25273  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 25274  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 25275  -- ---------------------------------------------------------------------
 25276  import TGLExt.UnifiedRecordedPreparation
 25277  import TGLExt.TheNameIsTheCharacterization
 25278  import Mathlib.Data.Rat.Encodable
 25279  import Mathlib.Data.Quot
 25280  import Mathlib.Topology.DenseEmbedding
 25281  import Mathlib.Topology.Bases
 25282  
 25283  set_option autoImplicit false
 25284  set_option maxHeartbeats 800000
 25285  namespace ChatgptAudit.SelectedAtlas
 25286  open Matrix Filter Topology Set TGLExt
 25287    ChatgptAudit.GravitationalRecord ChatgptAudit.UnifiedRecorded
 25288    ChatgptAudit.AngularTensorCodec ChatgptAudit.ProbabilityRecordState
 25289    ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius
 25290    ChatgptAudit.FullSourceResponse ChatgptAudit.GeneralSourceUnitary
 25291    ChatgptAudit.UnitaryCalibration ChatgptAudit.JointUnitary
 25292    ChatgptAudit.CocycleRealization ChatgptAudit.Micro021
 25293    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.StaticDynamic
 25294  noncomputable section
 25295  variable {U : Set Coordinate4}
 25296  
 25297  abbrev RecordComponent := (Fin 4 × Fin 4) ⊕ Fin 10
 25298  abbrev RationalProbe := ℕ × RecordComponent × ℚ
 25299  
 25300  def recordValue (R : GravitationalResponseRecord U) (x : U) : RecordComponent → ℝ :=
 25301    Sum.elim (fun a => R.metric.data.probabilities x.1 a.1 a.2) (fun i => R.responses x.1 i)
 25302  
 25303  def recordsEquivalent (R S : GravitationalResponseRecord U) : Prop :=
 25304    ∀ (x : U) k, recordValue R x k = recordValue S x k
 25305  
 25306  theorem records_equivalent_iff (R S : GravitationalResponseRecord U) :
 25307      recordsEquivalent R S ↔
 25308        EqOn R.metric.data.probabilities S.metric.data.probabilities U ∧
 25309          EqOn R.responses S.responses U := by
 25310    constructor
 25311    · intro h
 25312      constructor
 25313      · intro x hx
 25314        funext i j
 25315        exact h ⟨x,hx⟩ (Sum.inl (i,j))
 25316      · intro x hx
 25317        funext i
 25318        exact h ⟨x,hx⟩ (Sum.inr i)
 25319    · rintro ⟨hp,hr⟩ x k
 25320      cases k with
 25321      | inl a => exact congrFun (congrFun (hp x.property) a.1) a.2
 25322      | inr i => exact congrFun (hr x.property) i
 25323  
 25324  theorem record_value_continuous (R : GravitationalResponseRecord U) (k : RecordComponent) :
 25325      Continuous (fun x : U => recordValue R x k) := by
 25326    cases k with
 25327    | inl a => exact (R.metric.data.smooth a.1 a.2).continuousOn.restrict
 25328    | inr i => exact (R.smooth_responses i).continuousOn.restrict
 25329  
 25330  theorem dense_observations_complete [Nonempty U] (R S : GravitationalResponseRecord U)
 25331      (h : ∀ n k, recordValue R (TopologicalSpace.denseSeq U n) k =
 25332        recordValue S (TopologicalSpace.denseSeq U n) k) :
 25333      recordsEquivalent R S := by
 25334    intro x k
 25335    have he := (TopologicalSpace.denseRange_denseSeq U).equalizer
 25336      (record_value_continuous R k) (record_value_continuous S k) (funext (fun n => h n k))
 25337    exact congrFun he x
 25338  
 25339  theorem real_eq_of_rational_cuts (a b : ℝ)
 25340      (h : ∀ q : ℚ, a < (q : ℝ) ↔ b < (q : ℝ)) : a = b := by
 25341    apply le_antisymm
 25342    · by_contra hn
 25343      obtain ⟨q,hbq,hqa⟩ := exists_rat_btwn (lt_of_not_ge hn)
 25344      exact (not_lt_of_ge (le_of_lt hqa)) ((h q).mpr hbq)
 25345    · by_contra hn
 25346      obtain ⟨q,haq,hqb⟩ := exists_rat_btwn (lt_of_not_ge hn)
 25347      exact (not_lt_of_ge (le_of_lt hqb)) ((h q).mp haq)
 25348  
 25349  def recordBits [Nonempty U] (R : GravitationalResponseRecord U) : ℕ → Bool := by
 25350    classical
 25351    exact fun n => match Encodable.decode (α := RationalProbe) n with
 25352      | none => false
 25353      | some p => decide (recordValue R (TopologicalSpace.denseSeq U p.1) p.2.1 < (p.2.2 : ℝ))
 25354  
 25355  theorem record_bit_at_probe [Nonempty U] (R : GravitationalResponseRecord U)
 25356      (n : ℕ) (k : RecordComponent) (q : ℚ) :
 25357      recordBits R (Encodable.encode (n,k,q)) =
 25358        decide (recordValue R (TopologicalSpace.denseSeq U n) k < (q : ℝ)) := by
 25359    classical
 25360    simp only [recordBits, Encodable.encodek]
 25361  
 25362  theorem record_bits_characterize_configuration [Nonempty U]
 25363      (R S : GravitationalResponseRecord U) :
 25364      recordBits R = recordBits S ↔ recordsEquivalent R S := by
 25365    classical
 25366    constructor
 25367    · intro h
 25368      apply dense_observations_complete R S
````
