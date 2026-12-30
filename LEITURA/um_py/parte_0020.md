<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 20 de 542 · reading edition, part 20 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 22.842 a 24.100 do um.py; bytes [1442811, 1513928) da fonte (o original exato desta faixa: `curl -L -r 1442811-1513927 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0019.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0021.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0020.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 22842      (V : VectorField4) (hV : SmoothVectorOn U V) (x : Coordinate4) (hx : x ∈ U) :
 22843      ∀ᶠ t in 𝓝 (0 : ℝ), eulerMap V t x ∈ U ∧
 22844        0 < (eulerJacobian V t x).det ∧
 22845        HasFDerivAt (eulerMap V t) (boostMatrixAction (eulerJacobian V t x)) x := by
 22846    filter_upwards [euler_map_mem_near U hU V x hx,euler_jacobian_det_positive_near V x]
 22847      with t ht hd
 22848    exact ⟨ht,hd,euler_map_hasFDerivAt V x t (smooth_vector_differentiableAt U hU V hV x hx)⟩
 22849  
 22850  #print axioms eulerMap
 22851  #print axioms eulerJacobian
 22852  #print axioms eulerMetricPullback
 22853  #print axioms euler_map_zero
 22854  #print axioms euler_jacobian_zero
 22855  #print axioms euler_pullback_zero
 22856  #print axioms vector_fderiv_is_jacobian
 22857  #print axioms euler_map_hasFDerivAt
 22858  #print axioms euler_jacobian_is_spatial_derivative
 22859  #print axioms euler_map_hasDerivAt
 22860  #print axioms euler_jacobian_hasDerivAt
 22861  #print axioms euler_metric_transport_derivative
 22862  #print axioms euler_metric_pullback_matrix_derivative
 22863  #print axioms euler_metric_pullback_hasDerivAt
 22864  #print axioms euler_jacobian_det_positive_near
 22865  #print axioms euler_map_mem_near
 22866  #print axioms smooth_euler_pullback_realizes_lie
 22867  #print axioms smooth_euler_local_certificate
 22868  end
 22869  end ChatgptAudit.EulerPullback
 22870  ''',
 22871      "TGLExt/CocycleNormLimit.lean":
 22872  r'''-- ---------------------------------------------------------------------
 22873  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 22874  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 22875  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 22876  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 22877  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 22878  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 22879  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 22880  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 22881  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 22882  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 22883  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 22884  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 22885  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 22886  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 22887  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 22888  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 22889  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 22890  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 22891  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 22892  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 22893  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 22894  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 22895  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 22896  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 22897  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 22898  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 22899  -- ---------------------------------------------------------------------
 22900  import TGLExt.SummableInteractionModularOrbit
 22901  import Mathlib.Topology.UniformSpace.UniformApproximation
 22902  import Mathlib.Topology.UniformSpace.LocallyUniformConvergence
 22903  import Mathlib.Analysis.Normed.Group.Bounded
 22904  import Mathlib.Topology.Algebra.Star.Unitary
 22905  
 22906  set_option autoImplicit false
 22907  set_option maxHeartbeats 1000000
 22908  namespace ChatgptAudit.CocycleLimit
 22909  open TGLExt Filter Topology Set
 22910    ChatgptAudit ChatgptAudit.SummableInteraction
 22911    ChatgptAudit.InteractionOrbit ChatgptAudit.Cocycle030
 22912  noncomputable section
 22913  
 22914  /-- Finite certificates are input; a limiting cocycle is not a field of this record. -/
 22915  structure CocycleApproximation (P : SiteProfile) where
 22916    cutoff : ℕ → ℝ → InteractionOperator P
 22917    error : ℕ → ℝ
 22918    error_nonnegative : ∀ N, 0≤error N
 22919    error_tendsto : Tendsto error atTop (𝓝 0)
 22920    difference_bound : ∀ N M t, ‖cutoff N t-cutoff M t‖≤|t| *error (min N M)
 22921    cutoff_continuous : ∀ N, Continuous (cutoff N)
 22922    cutoff_unitary : ∀ N t, cutoff N t∈unitary _
 22923    cutoff_factor : ∀ N t, cutoff N t∈theFactorObject P
 22924    cutoff_twisted : ∀ N s t,
 22925      cutoff N (s+t)=cutoff N s*modularConjugation P s (cutoff N t)
 22926  
 22927  theorem cutoff_cauchy {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 22928      CauchySeq (fun N => D.cutoff N t) := by
 22929    apply Metric.cauchySeq_iff.mpr
 22930    intro ε hε
 22931    have hδ : 0<ε/(|t|+1) := div_pos hε (by positivity)
 22932    have hev := D.error_tendsto.eventually (gt_mem_nhds hδ)
 22933    obtain ⟨N,hN⟩ := eventually_atTop.mp hev
 22934    refine ⟨N,fun m hm n hn => ?_⟩
 22935    have he := hN (min m n) (le_min hm hn)
 22936    have hmul : (|t|+1)*D.error (min m n)<ε :=
 22937      by simpa only [mul_comm] using (lt_div_iff₀ (by positivity : 0 < |t|+1)).mp he
 22938    have hb := D.difference_bound m n t
 22939    rw [dist_eq_norm]
 22940    nlinarith [D.error_nonnegative (min m n)]
 22941  
 22942  theorem cutoff_limit_exists {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 22943      ∃ A : InteractionOperator P, Tendsto (fun N => D.cutoff N t) atTop (𝓝 A) :=
 22944    cauchySeq_tendsto_of_complete (cutoff_cauchy D t)
 22945  
 22946  def limitCocycle {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 22947      InteractionOperator P := Classical.choose (cutoff_limit_exists D t)
 22948  
 22949  theorem cutoff_tendsto_limit {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 22950      Tendsto (fun N => D.cutoff N t) atTop (𝓝 (limitCocycle D t)) :=
 22951    Classical.choose_spec (cutoff_limit_exists D t)
 22952  
 22953  theorem limit_cocycle_unique {P : SiteProfile} (D : CocycleApproximation P)
 22954      (v : ℝ → InteractionOperator P)
 22955      (hv : ∀ t, Tendsto (fun N => D.cutoff N t) atTop (𝓝 (v t))) :
 22956      v=limitCocycle D := by
 22957    funext t
 22958    exact tendsto_nhds_unique (hv t) (cutoff_tendsto_limit D t)
 22959  
 22960  theorem limit_cutoff_bound {P : SiteProfile} (D : CocycleApproximation P) (N : ℕ) (t : ℝ) :
 22961      ‖limitCocycle D t-D.cutoff N t‖≤|t| *D.error N := by
 22962    have hl := ((cutoff_tendsto_limit D t).sub_const (D.cutoff N t)).norm
 22963    apply le_of_tendsto hl
 22964    filter_upwards [eventually_ge_atTop N] with M hM
 22965    simpa only [min_eq_right hM] using D.difference_bound M N t
 22966  
 22967  theorem limit_uniform_error {P : SiteProfile} (D : CocycleApproximation P)
 22968      (T : ℝ) (hT : 0≤T) (ε : ℝ) (hε : 0<ε) :
 22969      ∃ N : ℕ, ∀ n≥N, ∀ t : ℝ, |t|≤T →
 22970        ‖limitCocycle D t-D.cutoff n t‖<ε := by
 22971    have hδ : 0<ε/(T+1) := div_pos hε (by positivity)
 22972    obtain ⟨N,hN⟩ := eventually_atTop.mp
 22973      (D.error_tendsto.eventually (gt_mem_nhds hδ))
 22974    refine ⟨N,fun n hn t ht => ?_⟩
 22975    have he := hN n hn
 22976    have he' : (T+1)*D.error n<ε :=
 22977      by simpa only [mul_comm] using (lt_div_iff₀ (by positivity : 0<T+1)).mp he
 22978    have hb := (limit_cutoff_bound D n t).trans
 22979      (mul_le_mul_of_nonneg_right ht (D.error_nonnegative n))
 22980    nlinarith [D.error_nonnegative n]
 22981  
 22982  theorem cutoff_uniform_on_bounded {P : SiteProfile} (D : CocycleApproximation P)
 22983      (K : Set ℝ) (T : ℝ) (hT : 0≤T) (hK : ∀ t∈K, |t|≤T) :
 22984      TendstoUniformlyOn D.cutoff (limitCocycle D) atTop K := by
 22985    apply Metric.tendstoUniformlyOn_iff.mpr
 22986    intro ε hε
 22987    obtain ⟨N,hN⟩ := limit_uniform_error D T hT ε hε
 22988    filter_upwards [eventually_ge_atTop N] with n hn
 22989    intro t ht
 22990    rw [dist_eq_norm]
 22991    exact hN n hn t (hK t ht)
 22992  
 22993  theorem cutoff_uniform_on_compact {P : SiteProfile} (D : CocycleApproximation P)
 22994      (K : Set ℝ) (hK : IsCompact K) :
 22995      TendstoUniformlyOn D.cutoff (limitCocycle D) atTop K := by
 22996    obtain ⟨T,hT,hbound⟩ := hK.isBounded.exists_pos_norm_le
 22997    exact cutoff_uniform_on_bounded D K T hT.le (fun t ht => by
 22998      simpa only [Real.norm_eq_abs] using hbound t ht)
 22999  
 23000  theorem cutoff_locally_uniform {P : SiteProfile} (D : CocycleApproximation P) :
 23001      TendstoLocallyUniformly D.cutoff (limitCocycle D) atTop :=
 23002    tendstoLocallyUniformly_iff_forall_isCompact.mpr (cutoff_uniform_on_compact D)
 23003  
 23004  theorem limit_cocycle_continuous {P : SiteProfile} (D : CocycleApproximation P) :
 23005      Continuous (limitCocycle D) :=
 23006    (cutoff_locally_uniform D).continuous
 23007      (Filter.Eventually.frequently (Filter.Eventually.of_forall D.cutoff_continuous))
 23008  
 23009  theorem limit_cocycle_unitary {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 23010      limitCocycle D t∈unitary _ :=
 23011    isClosed_unitary.mem_of_tendsto (cutoff_tendsto_limit D t)
 23012      (Filter.Eventually.of_forall (fun N => D.cutoff_unitary N t))
 23013  
 23014  theorem limit_cocycle_factor {P : SiteProfile} (D : CocycleApproximation P) (t : ℝ) :
 23015      limitCocycle D t∈theFactorObject P :=
 23016    (factor_norm_closed P).mem_of_tendsto (cutoff_tendsto_limit D t)
 23017      (Filter.Eventually.of_forall (fun N => D.cutoff_factor N t))
 23018  
 23019  theorem limit_cocycle_twisted {P : SiteProfile} (D : CocycleApproximation P) (s t : ℝ) :
 23020      limitCocycle D (s+t)=
 23021        limitCocycle D s*modularConjugation P s (limitCocycle D t) := by
 23022    have hr := (cutoff_tendsto_limit D s).mul
 23023      (((canonical_conjugation_isometry P s).continuous.tendsto _).comp
 23024        (cutoff_tendsto_limit D t))
 23025    apply tendsto_nhds_unique (cutoff_tendsto_limit D (s+t))
 23026    simpa only [Function.comp_def,←D.cutoff_twisted] using hr
 23027  
 23028  theorem finite_cocycle_zero {P : SiteProfile} (D : CocycleApproximation P) (N : ℕ) :
 23029      D.cutoff N 0=1 := by
 23030    have he := D.cutoff_twisted N 0 0
 23031    rw [zero_add,canonical_conjugation_zero] at he
 23032    have hu : star (D.cutoff N 0)*D.cutoff N 0=1 :=
 23033      (Unitary.mem_iff.mp (D.cutoff_unitary N 0)).1
 23034    have h := congrArg (fun A : InteractionOperator P => star (D.cutoff N 0)*A) he
 23035    rw [hu,←mul_assoc,hu,one_mul] at h
 23036    exact h.symm
 23037  
 23038  theorem limit_cocycle_zero {P : SiteProfile} (D : CocycleApproximation P) :
 23039      limitCocycle D 0=1 := by
 23040    apply tendsto_nhds_unique (cutoff_tendsto_limit D 0)
 23041    simpa only [finite_cocycle_zero] using
 23042      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : InteractionOperator P)) atTop (𝓝 1))
 23043  
 23044  
 23045  #print axioms CocycleApproximation
 23046  #print axioms cutoff_cauchy
 23047  #print axioms cutoff_limit_exists
 23048  #print axioms limitCocycle
 23049  #print axioms cutoff_tendsto_limit
 23050  #print axioms limit_cocycle_unique
 23051  #print axioms limit_cutoff_bound
 23052  #print axioms limit_uniform_error
 23053  #print axioms cutoff_uniform_on_bounded
 23054  #print axioms cutoff_uniform_on_compact
 23055  #print axioms cutoff_locally_uniform
 23056  #print axioms limit_cocycle_continuous
 23057  #print axioms limit_cocycle_unitary
 23058  #print axioms limit_cocycle_factor
 23059  #print axioms limit_cocycle_twisted
 23060  #print axioms finite_cocycle_zero
 23061  #print axioms limit_cocycle_zero
 23062  end
 23063  end ChatgptAudit.CocycleLimit
 23064  ''',
 23065      "TGLExt/GravitationalResponseRecord.lean":
 23066  r'''-- ---------------------------------------------------------------------
 23067  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 23068  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 23069  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 23070  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 23071  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 23072  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 23073  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 23074  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 23075  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 23076  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 23077  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 23078  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 23079  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 23080  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 23081  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 23082  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 23083  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 23084  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 23085  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 23086  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 23087  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 23088  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 23089  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 23090  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 23091  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 23092  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 23093  -- ---------------------------------------------------------------------
 23094  import TGLExt.ProbabilityRecordState
 23095  import TGLExt.GeneralSourceResponseReconstruction
 23096  import TGLExt.GeneralSourceEinsteinBridge
 23097  
 23098  set_option autoImplicit false
 23099  set_option maxHeartbeats 600000
 23100  namespace ChatgptAudit.GravitationalRecord
 23101  open Matrix Filter Topology Set TGLExt
 23102    ChatgptAudit.AngularTensorCodec ChatgptAudit.ProbabilityRecordState
 23103    ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius
 23104    ChatgptAudit.SignedCoverage ChatgptAudit.FiniteResponseRecord
 23105    ChatgptAudit.FullSourceResponse ChatgptAudit.GeneralSourceUnitary
 23106    ChatgptAudit.GeneralSourceEinstein ChatgptAudit.JointUnitary ChatgptAudit.Micro021
 23107  open scoped ContDiff
 23108  noncomputable section
 23109  
 23110  /-- The record stores probabilities and response coefficients, with explicit regularity.
 23111  It does not assert that a physical selection realizes these data. -/
 23112  structure GravitationalResponseRecord (U : Set Coordinate4) where
 23113    metric : LorentzProbabilityRecord U
 23114    responses : Coordinate4 → ResponseSamples
 23115    smooth_responses : ∀ i, ContDiffOn ℝ ∞ (fun x => responses x i) U
 23116  
 23117  def recordMetric {U : Set Coordinate4} (R : GravitationalResponseRecord U) : TensorField4 :=
 23118    decodeRecord R.metric.data
 23119  
 23120  def recordSource {U : Set Coordinate4} (R : GravitationalResponseRecord U) : TensorField4 :=
 23121    fun x => decodeSource (recordMetric R x) (metricInverse (recordMetric R) x) (R.responses x)
 23122  
 23123  def recordPreparation {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 23124      (x d : Coordinate4) : DiagonalStateCurve (jointBase calibrationLabelData) :=
 23125    calibrationSourceCurve (recordMetric R) (recordSource R) x d
 23126  
 23127  theorem record_metric_smooth {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23128      SmoothMatrixOn U (recordMetric R) :=
 23129    decoded_record_smooth R.metric.data
 23130  
 23131  theorem record_metric_lorentz {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23132      ∀ x ∈ U, LorentzByCongruence (recordMetric R x) :=
 23133    R.metric.lorentz
 23134  
 23135  theorem record_metric_symmetric {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23136      ∀ x ∈ U, (recordMetric R x)ᵀ=recordMetric R x :=
 23137    fun x hx => lorentz_metric_symmetric _ (record_metric_lorentz R x hx)
 23138  
 23139  theorem response_tensor_smooth {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23140      SmoothMatrixOn U (fun x => decodeResponse (normalizedSamples (R.responses x))) := by
 23141    have hs (i : Fin 10) :
 23142        ContDiffOn ℝ ∞ (fun x => normalizedSamples (R.responses x) i) U :=
 23143      (R.smooth_responses i).div_const (-Real.pi)
 23144    intro i j
 23145    fin_cases i <;> fin_cases j
 23146    · exact hs 0
 23147    · exact (((hs 4).sub (hs 0)).sub (hs 1)).div_const 2
 23148    · exact (((hs 5).sub (hs 0)).sub (hs 2)).div_const 2
 23149    · exact (((hs 6).sub (hs 0)).sub (hs 3)).div_const 2
 23150    · exact (((hs 4).sub (hs 0)).sub (hs 1)).div_const 2
 23151    · exact hs 1
 23152    · exact (((hs 7).sub (hs 1)).sub (hs 2)).div_const 2
 23153    · exact (((hs 8).sub (hs 1)).sub (hs 3)).div_const 2
 23154    · exact (((hs 5).sub (hs 0)).sub (hs 2)).div_const 2
 23155    · exact (((hs 7).sub (hs 1)).sub (hs 2)).div_const 2
 23156    · exact hs 2
 23157    · exact (((hs 9).sub (hs 2)).sub (hs 3)).div_const 2
 23158    · exact (((hs 6).sub (hs 0)).sub (hs 3)).div_const 2
 23159    · exact (((hs 8).sub (hs 1)).sub (hs 3)).div_const 2
 23160    · exact (((hs 9).sub (hs 2)).sub (hs 3)).div_const 2
 23161    · exact hs 3
 23162  
 23163  theorem record_source_smooth {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23164      SmoothMatrixOn U (recordSource R) :=
 23165    trace_reverse_field_smooth U (recordMetric R) (metricInverse (recordMetric R))
 23166      (fun x => decodeResponse (normalizedSamples (R.responses x)))
 23167      (record_metric_smooth R)
 23168      (constructed_metric_inverse_smooth U (recordMetric R)
 23169        (record_metric_smooth R) (record_metric_lorentz R))
 23170      (response_tensor_smooth R)
 23171  
 23172  theorem record_source_symmetric {U : Set Coordinate4} (R : GravitationalResponseRecord U) :
 23173      ∀ x ∈ U, (recordSource R x)ᵀ=recordSource R x := by
 23174    intro x hx
 23175    exact trace_reverse_symmetric _ _ _ (record_metric_symmetric R x hx)
 23176      (decoded_response_symmetric _)
 23177  
 23178  theorem record_metric_recovered_from_labelled_state {U : Set Coordinate4}
 23179      (R : GravitationalResponseRecord U) :
 23180      decodeTensorField (stateProbabilityField (recordState R.metric.data))=recordMetric R :=
 23181    decode_record_from_state R.metric.data
 23182  
 23183  theorem record_source_recovered_from_preparation {U : Set Coordinate4}
 23184      (R : GravitationalResponseRecord U) (x : Coordinate4) (hx : x∈U) :
 23185      decodeSource (recordMetric R x) (metricInverse (recordMetric R) x)
 23186        (sampleResponse (calibrationSourceResponse (recordMetric R) (recordSource R) x)) =
 23187          recordSource R x :=
 23188    ten_responses_reconstruct_source_field (recordMetric R) (recordSource R) x
 23189      (record_metric_lorentz R x hx) (record_source_symmetric R x hx)
 23190  
 23191  theorem record_preparation_normalized {U : Set Coordinate4}
 23192      (R : GravitationalResponseRecord U) (x d : Coordinate4) (t : ℝ) :
 23193      ∑ k, (recordPreparation R x d).weights t k = 1 :=
 23194    calibration_source_weights_normalized (recordMetric R) (recordSource R) x d t
 23195  
 23196  theorem record_preparation_nonnegative {U : Set Coordinate4}
 23197      (R : GravitationalResponseRecord U) (x d : Coordinate4) (t : ℝ) :
 23198      ∀ k, 0 ≤ (recordPreparation R x d).weights t k :=
 23199    calibration_source_weights_nonnegative (recordMetric R) (recordSource R) x d t
 23200  
 23201  theorem record_preparation_entropy_null {U : Set Coordinate4}
 23202      (R : GravitationalResponseRecord U) (x d : Coordinate4) (hx : x∈U)
 23203      (hn : tensorQuad (recordMetric R x) d=0) :
 23204      Tendsto (fun t => (finiteEntropy ((recordPreparation R x d).weights t) -
 23205        finiteEntropy (jointBase calibrationLabelData))/t^2)
 23206        (𝓝[<] (0 : ℝ)) (𝓝 (-Real.pi * tensorQuad (recordSource R x) d)) :=
 23207    calibration_source_entropy_null_limit (recordMetric R) (recordSource R) x d
 23208      (record_metric_lorentz R x hx) (record_source_symmetric R x hx) hn
 23209  
 23210  
 23211  /-- The preparation recovers exactly the ten response coefficients stored in this record. -/
 23212  theorem record_declared_responses_recovered {U : Set Coordinate4}
 23213      (R : GravitationalResponseRecord U) (x : Coordinate4) (hx : x∈U) :
 23214      sampleResponse (calibrationSourceResponse (recordMetric R) (recordSource R) x)=
 23215        R.responses x := by
 23216    change sampleResponse (calibratedPointResponse (recordMetric R x)
 23217      (metricInverse (recordMetric R) x)
 23218      (decodeSource (recordMetric R x) (metricInverse (recordMetric R) x) (R.responses x)))=_
 23219    exact source_response_samples_roundtrip (recordMetric R x)
 23220      (metricInverse (recordMetric R) x)
 23221      (constructed_metric_inverse_left (recordMetric R) x (record_metric_lorentz R x hx))
 23222      (record_metric_symmetric R x hx) (R.responses x)
 23223  
 23224  /-- Conditional sufficiency: the area law, total conservation and screens are explicit inputs. -/
 23225  theorem record_einstein_from_area
 23226      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 23227      (R : GravitationalResponseRecord U)
 23228      (screens : MetricScreenFamily U (recordMetric R)) (eta : ℝ) (heta : eta ≠ 0)
 23229      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
 23230        (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j=0)
 23231      (harea : ∀ x (hx : x∈U) d (hv : d≠0) (hn : tensorQuad (recordMetric R x) d=0),
 23232        Tendsto (fun t => microscopicAreaError (recordPreparation R x d) eta
 23233          (inducedArea (recordMetric R) (screens x hx d hv hn).curve
 23234            (screens x hx d hv hn).screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 23235      ∃ cosmological : ℝ, ∀ x∈U,
 23236        geometricEinsteinTensor (recordMetric R) (metricInverse (recordMetric R))
 23237          (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) x +
 23238          cosmological • recordMetric R x = (2*Real.pi/eta) • recordSource R x :=
 23239    general_source_einstein_from_area U hU hconn (recordMetric R) (recordSource R)
 23240      (record_metric_smooth R) (record_source_smooth R)
 23241      (record_metric_lorentz R) (record_source_symmetric R) screens eta heta hd harea
 23242  
 23243  #print axioms GravitationalResponseRecord
 23244  #print axioms recordMetric
 23245  #print axioms recordSource
 23246  #print axioms recordPreparation
 23247  #print axioms record_metric_smooth
 23248  #print axioms record_metric_lorentz
 23249  #print axioms record_metric_symmetric
 23250  #print axioms response_tensor_smooth
 23251  #print axioms record_source_smooth
 23252  #print axioms record_source_symmetric
 23253  #print axioms record_metric_recovered_from_labelled_state
 23254  #print axioms record_source_recovered_from_preparation
 23255  #print axioms record_preparation_normalized
 23256  #print axioms record_preparation_nonnegative
 23257  #print axioms record_preparation_entropy_null
 23258  #print axioms record_declared_responses_recovered
 23259  #print axioms record_einstein_from_area
 23260  end
 23261  end ChatgptAudit.GravitationalRecord
 23262  ''',
 23263      "TGLExt/RicciLieNaturality.lean":
 23264  r'''-- ---------------------------------------------------------------------
 23265  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 23266  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 23267  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 23268  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 23269  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 23270  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 23271  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 23272  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 23273  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 23274  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 23275  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 23276  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 23277  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 23278  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 23279  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 23280  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 23281  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 23282  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 23283  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 23284  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 23285  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 23286  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 23287  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 23288  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 23289  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 23290  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 23291  -- ---------------------------------------------------------------------
 23292  import TGLExt.LeviCivitaLieVariation
 23293  
 23294  set_option autoImplicit false
 23295  set_option maxHeartbeats 2200000
 23296  namespace ChatgptAudit.RicciLie
 23297  open Matrix Filter Topology Set ChatgptAudit.Boost044
 23298    ChatgptAudit.MetricVariation ChatgptAudit.MetricRicci ChatgptAudit.MetricLie
 23299    ChatgptAudit.MetricLieConnection ChatgptAudit.CurvedConnection
 23300  noncomputable section
 23301  open scoped ContDiff
 23302  
 23303  def baseConnectionLie (Gamma : ConnectionField4) (V : VectorField4) :
 23304      ConnectionField4 := fun x i =>
 23305    matrixTransport V (fun y => Gamma y i) x +
 23306      ∑ k : Fin 4, vectorJacobian V x k i • Gamma x k
 23307  
 23308  #print axioms baseConnectionLie
 23309  
 23310  theorem base_connection_lie_smooth (U : Set Coordinate4) (hU : IsOpen U)
 23311      (Gamma : ConnectionField4) (V : VectorField4)
 23312      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V) :
 23313      SmoothConnectionOn U (baseConnectionLie Gamma V) := by
 23314    intro i
 23315    apply SmoothMatrixOn.add U _ _ (matrix_transport_smooth U hU V _ hV (hG i))
 23316    intro a b
 23317    change ContDiffOn ℝ ∞ (fun x => ∑ k : Fin 4, vectorJacobian V x k i*Gamma x k a b) U
 23318    exact ContDiffOn.sum (fun k _ =>
 23319      (vector_jacobian_smooth U hU V hV k i).mul (hG k a b))
 23320  
 23321  #print axioms base_connection_lie_smooth
 23322  
 23323  theorem connection_lie_split (Gamma : ConnectionField4) (V : VectorField4) :
 23324      coordinateConnectionLie Gamma V = fun x i =>
 23325        baseConnectionLie Gamma V x i + connectionGaugeDirection Gamma (vectorJacobian V) x i := by
 23326    funext x i
 23327    unfold coordinateConnectionLie baseConnectionLie connectionGaugeDirection mixedCovariantDerivative
 23328    abel
 23329  
 23330  #print axioms connection_lie_split
 23331  
 23332  theorem connection_lie_smooth (U : Set Coordinate4) (hU : IsOpen U)
 23333      (Gamma : ConnectionField4) (V : VectorField4)
 23334      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V) :
 23335      SmoothConnectionOn U (coordinateConnectionLie Gamma V) := by
 23336    rw [connection_lie_split]
 23337    intro i
 23338    exact SmoothMatrixOn.add U _ _ (base_connection_lie_smooth U hU Gamma V hG hV i)
 23339      (gauge_direction_smooth U hU Gamma (vectorJacobian V) hG
 23340        (vector_jacobian_smooth U hU V hV) i)
 23341  
 23342  #print axioms connection_lie_smooth
 23343  
 23344  theorem curvature_variation_add (U : Set Coordinate4) (hU : IsOpen U)
 23345      (Gamma C D : ConnectionField4)
 23346      (hC : SmoothConnectionOn U C) (hD : SmoothConnectionOn U D)
 23347      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 23348      curvatureVariation Gamma (fun y k => C y k+D y k) x i j =
 23349        curvatureVariation Gamma C x i j + curvatureVariation Gamma D x i j := by
 23350    have hJ (a b : Fin 4) : connectionFirstJet (fun y k => C y k+D y k) x a b =
 23351        connectionFirstJet C x a b+connectionFirstJet D x a b := by
 23352      exact congrArg (fun J => J a) (tensorFieldJet_add _ _ x
 23353        (smooth_matrix_differentiableAt U hU _ (hC b) x hx)
 23354        (smooth_matrix_differentiableAt U hU _ (hD b) x hx))
 23355    unfold curvatureVariation
 23356    rw [hJ i j,hJ j i]
 23357    noncomm_ring
 23358  
 23359  #print axioms curvature_variation_add
 23360  
 23361  theorem base_connection_lie_jet (U : Set Coordinate4) (hU : IsOpen U)
 23362      (Gamma : ConnectionField4) (V : VectorField4)
 23363      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 23364      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 23365      connectionFirstJet (baseConnectionLie Gamma V) x i j =
 23366        (∑ k : Fin 4, vectorJacobian V x k i • connectionFirstJet Gamma x k j) +
 23367        (∑ k : Fin 4, V x k • connectionSecondJet Gamma x i k j) +
 23368        (∑ k : Fin 4, tensorFieldJet (vectorJacobian V) x i k j • Gamma x k) +
 23369        ∑ k : Fin 4, vectorJacobian V x k j • connectionFirstJet Gamma x i k := by
 23370    have hP := vector_jacobian_smooth U hU V hV
 23371    have hterm (k : Fin 4) :
 23372        SmoothMatrixOn U (fun y => vectorJacobian V y k j • Gamma y k) := by
 23373      intro a b
 23374      exact (hP k j).mul (hG k a b)
 23375    have hsum : SmoothMatrixOn U (fun y =>
 23376        ∑ k : Fin 4, vectorJacobian V y k j • Gamma y k) := by
 23377      intro a b
 23378      change ContDiffOn ℝ ∞ (fun y => ∑ k : Fin 4, vectorJacobian V y k j*Gamma y k a b) U
 23379      exact ContDiffOn.sum (fun k _ => (hP k j).mul (hG k a b))
 23380    change tensorFieldJet (fun y => matrixTransport V (fun z => Gamma z j) y +
 23381      ∑ k : Fin 4, vectorJacobian V y k j • Gamma y k) x i = _
 23382    rw [tensorFieldJet_add _ _ x
 23383      (smooth_matrix_differentiableAt U hU _
 23384        (matrix_transport_smooth U hU V _ hV (hG j)) x hx)
 23385      (smooth_matrix_differentiableAt U hU _ hsum x hx)]
 23386    simp only [Pi.add_apply]
 23387    rw [matrix_transport_jet U hU V _ hV (hG j) x hx i,
 23388      tensor_jet_sum U hU (fun k y => vectorJacobian V y k j • Gamma y k) hterm x hx i]
 23389    have hprod (k : Fin 4) := tensor_jet_scalar_product U hU
 23390      (fun y => vectorJacobian V y k j) (fun y => Gamma y k)
 23391      (hP k j) (hG k) x hx i
 23392    simp_rw [hprod]
 23393    simp only [Finset.sum_add_distrib,connectionFirstJet,connectionSecondJet,tensorFieldJet]
 23394    abel
 23395  
 23396  #print axioms base_connection_lie_jet
 23397  
 23398  theorem base_curvature_lie_variation (U : Set Coordinate4) (hU : IsOpen U)
 23399      (Gamma : ConnectionField4) (V : VectorField4)
 23400      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 23401      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 23402      curvatureVariation Gamma (baseConnectionLie Gamma V) x i j =
 23403        matrixTransport V (fun y => coordinateCurvature Gamma y i j) x +
 23404        (∑ k : Fin 4, vectorJacobian V x k i • coordinateCurvature Gamma x k j) +
 23405        ∑ k : Fin 4, vectorJacobian V x k j • coordinateCurvature Gamma x i k := by
 23406    unfold curvatureVariation
 23407    rw [base_connection_lie_jet U hU Gamma V hG hV x hx i j,
 23408      base_connection_lie_jet U hU Gamma V hG hV x hx j i]
 23409    have hdd (a b c : Fin 4) :
 23410        connectionSecondJet Gamma x a b c=connectionSecondJet Gamma x b a c :=
 23411      tensorFieldJet_commute U hU (fun y => Gamma y c) (hG c) x hx a b
 23412    have hH := vector_jacobian_hessian_symmetry U hU V hV x hx
 23413    unfold baseConnectionLie matrixTransport
 23414    simp_rw [coordinate_curvature_derivative U hU Gamma hG x hx]
 23415    simp only [coordinateCurvature,connectionCurvatureJet,curvatureDerivativeJet,
 23416      Fin.sum_univ_four,Matrix.add_mul,Matrix.mul_add,
 23417      Matrix.smul_mul,Matrix.mul_smul]
 23418    simp only [hdd,hH,connectionFirstJet]
 23419    module
 23420  
 23421  #print axioms base_curvature_lie_variation
 23422  
 23423  theorem curvature_connection_lie_variation (U : Set Coordinate4) (hU : IsOpen U)
 23424      (Gamma : ConnectionField4) (V : VectorField4)
 23425      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 23426      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 23427      curvatureVariation Gamma (coordinateConnectionLie Gamma V) x i j =
 23428        matrixTransport V (fun y => coordinateCurvature Gamma y i j) x +
 23429        (∑ k : Fin 4, vectorJacobian V x k i • coordinateCurvature Gamma x k j) +
 23430        (∑ k : Fin 4, vectorJacobian V x k j • coordinateCurvature Gamma x i k) +
 23431        coordinateCurvature Gamma x i j*vectorJacobian V x -
 23432        vectorJacobian V x*coordinateCurvature Gamma x i j := by
 23433    rw [connection_lie_split,curvature_variation_add U hU Gamma _ _
 23434      (base_connection_lie_smooth U hU Gamma V hG hV)
 23435      (gauge_direction_smooth U hU Gamma _ hG (vector_jacobian_smooth U hU V hV)) x hx i j,
 23436      base_curvature_lie_variation U hU Gamma V hG hV x hx i j,
 23437      curvature_gauge_variation U hU Gamma _ hG (vector_jacobian_smooth U hU V hV) x hx i j]
 23438    abel
 23439  
 23440  #print axioms curvature_connection_lie_variation
 23441  
 23442  theorem ricci_connection_lie_variation (U : Set Coordinate4) (hU : IsOpen U)
 23443      (Gamma : ConnectionField4) (V : VectorField4)
 23444      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 23445      (x : Coordinate4) (hx : x∈U) :
 23446      ricciVariation Gamma (coordinateConnectionLie Gamma V) x =
 23447        coordinateMetricLie (coordinateRicci Gamma) V x := by
 23448    ext b j
 23449    rw [coordinate_metric_lie_matrix_formula]
 23450    simp only [ricciVariation,curvature_connection_lie_variation U hU Gamma V hG hV x hx]
 23451    simp only [matrixTransport,Matrix.add_apply,Matrix.sub_apply,Matrix.mul_apply,
 23452      Matrix.transpose_apply,Fin.sum_univ_four,Matrix.smul_apply,smul_eq_mul]
 23453    simp_rw [ricci_derivative_trace U hU Gamma hG x hx]
 23454    simp only [coordinateRicci,Fin.sum_univ_four]
 23455    ring
 23456  
 23457  #print axioms ricci_connection_lie_variation
 23458  
 23459  theorem actual_levi_civita_smooth (U : Set Coordinate4) (hU : IsOpen U)
 23460      (g : TensorField4) (hg : SmoothMatrixOn U g)
 23461      (hi : ∀ x∈U, IsUnit (g x)) :
 23462      SmoothConnectionOn U (leviCivitaField g (fun y => (g y)⁻¹)) := by
 23463    intro i
 23464    exact SmoothMatrixOn.mul U _ _ (smooth_matrix_inverse U g hg hi)
 23465      (fun a b => lower_metric_jet_smooth U hU g hg i a b)
 23466  
 23467  #print axioms actual_levi_civita_smooth
 23468  
 23469  /-- Infinitesimal naturality for the real metric-induced Ricci, on an arbitrary curved chart. -/
 23470  theorem metric_lie_ricci_naturality
 23471      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (V : VectorField4)
 23472      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 23473      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 23474      (x : Coordinate4) (hx : x∈U) (b j : Fin 4) :
 23475      HasDerivAt (fun t => coordinateRicci
 23476        (perturbedLeviCivita g (coordinateMetricLie g V) t) x b j)
 23477        (coordinateMetricLie
 23478          (coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹))) V x b j) 0 := by
 23479    have H := metric_lie_ricci_reduced_to_connection U hU g V hg hV hs hi x hx b j
 23480    rw [ricci_connection_lie_variation U hU _ V
 23481      (actual_levi_civita_smooth U hU g hg hi) hV x hx] at H
 23482    exact H
 23483  
 23484  #print axioms metric_lie_ricci_naturality
 23485  
 23486  end
 23487  end ChatgptAudit.RicciLie
 23488  ''',
 23489      "TGLExt/PauliInteractionCocycle.lean":
 23490  r'''-- ---------------------------------------------------------------------
 23491  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 23492  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 23493  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 23494  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 23495  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 23496  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 23497  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 23498  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 23499  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 23500  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 23501  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 23502  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 23503  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 23504  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 23505  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 23506  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 23507  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 23508  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 23509  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 23510  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 23511  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 23512  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 23513  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 23514  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 23515  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 23516  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 23517  -- ---------------------------------------------------------------------
 23518  import TGLExt.SpectatorCancellation
 23519  import TGLExt.FiniteModularHamiltonian
 23520  import TGLExt.FiniteLevelExponentials
 23521  import TGLExt.CocycleNormLimit
 23522  
 23523  set_option autoImplicit false
 23524  set_option maxHeartbeats 1200000
 23525  namespace ChatgptAudit.PauliCocycle
 23526  open TGLExt Matrix Filter Topology Set ChatgptAudit ChatgptAudit.Observable035
 23527    ChatgptAudit.UnitaryDuhamel ChatgptAudit.BoundedPerturbation
 23528    ChatgptAudit.SpectatorCancellation ChatgptAudit.FiniteModular ChatgptAudit.FiniteLevel
 23529    ChatgptAudit.SummableInteraction ChatgptAudit.AdmissibleInteraction
 23530    ChatgptAudit.InteractionOrbit ChatgptAudit.CocycleLimit
 23531  noncomputable section
 23532  
 23533  theorem site_x_mem_level (P : SiteProfile) {j N : ℕ} (h : j ≤ N) :
 23534      sitePauliX P j ∈ levelOperatorAlgebra P N := by
 23535    refine ⟨tPush h (lastSiteMatrix j pauliXMatrix), ?_⟩
 23536    exact towerPi_compat h (lastSiteMatrix j pauliXMatrix)
 23537  
 23538  theorem pauli_bond_mem_level (P : SiteProfile) {j N : ℕ} (h : j < N) :
 23539      pauliBond P j ∈ levelOperatorAlgebra P N :=
 23540    (levelOperatorAlgebra P N).mul_mem (site_x_mem_level P (Nat.le_of_lt h))
 23541      (site_x_mem_level P (Nat.succ_le_of_lt h))
 23542  
 23543  theorem certified_prefix_mem_level (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 23544      certifiedPrefix P c N ∈ levelOperatorAlgebra P N := by
 23545    unfold certifiedPrefix interactionPrefix
 23546    apply (levelOperatorAlgebra P N).sum_mem
 23547    intro j hj
 23548    exact (levelOperatorAlgebra P N).smul_mem
 23549      (pauli_bond_mem_level P (Finset.mem_range.mp hj)) _
 23550  
 23551  theorem certified_prefix_selfadjoint (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 23552      IsSelfAdjoint (certifiedPrefix P c N) :=
 23553    interaction_prefix_selfadjoint P c.value N
 23554  
 23555  def pauliCutoffCocycle (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23556      Operator P := boundedCocycle (finiteModularHamiltonian P N) (certifiedPrefix P c N) t
 23557  
 23558  theorem pauli_cutoff_zero (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 23559      pauliCutoffCocycle P c N 0 = 1 := bounded_cocycle_zero _ _
 23560  
 23561  theorem pauli_cutoff_unitary (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23562      pauliCutoffCocycle P c N t ∈ unitary _ :=
 23563    bounded_cocycle_unitary _ _ (finite_hamiltonian_selfadjoint P N)
 23564      (certified_prefix_selfadjoint P c N) t
 23565  
 23566  theorem pauli_cutoff_continuous (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 23567      Continuous (pauliCutoffCocycle P c N) := bounded_cocycle_continuous _ _
 23568  
 23569  theorem pauli_cutoff_mem_level (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23570      pauliCutoffCocycle P c N t ∈ levelOperatorAlgebra P N := by
 23571    simpa only [pauliCutoffCocycle, boundedCocycle, evolution, Complex.ofReal_neg] using
 23572      finite_level_cocycle_mem P N _ _ (finite_hamiltonian_mem_level P N)
 23573        (certified_prefix_mem_level P c N) t
 23574  
 23575  theorem pauli_cutoff_mem_factor (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23576      pauliCutoffCocycle P c N t ∈ theFactorObject P := by
 23577    obtain ⟨a,ha⟩ := pauli_cutoff_mem_level P c N t
 23578    rw [← ha]
 23579    exact towerPi_mem_factor a
 23580  
 23581  theorem finite_inner_action_is_canonical (P : SiteProfile) (N : ℕ) (t : ℝ)
 23582      (A : Operator P) (hA : A ∈ levelOperatorAlgebra P N) :
 23583      innerAction (finiteModularHamiltonian P N) t A = modularConjugation P t A :=
 23584    finite_modular_action_eq_canonical P N t A hA
 23585  
 23586  /-- The finite certificate uses the canonical modular action, not a substituted action. -/
 23587  theorem pauli_cutoff_twisted (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (s t : ℝ) :
 23588      pauliCutoffCocycle P c N (s+t) =
 23589        pauliCutoffCocycle P c N s * modularConjugation P s (pauliCutoffCocycle P c N t) := by
 23590    calc
 23591      _ = pauliCutoffCocycle P c N s *
 23592          innerAction (finiteModularHamiltonian P N) s (pauliCutoffCocycle P c N t) :=
 23593        bounded_cocycle_twisted _ _ s t
 23594      _ = _ := by rw [finite_inner_action_is_canonical P N s _ (pauli_cutoff_mem_level P c N t)]
 23595  
 23596  theorem pauli_cutoff_derivative (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23597      HasDerivAt (pauliCutoffCocycle P c N)
 23598        (pauliCutoffCocycle P c N t *
 23599          modularConjugation P t (Complex.I • certifiedPrefix P c N)) t := by
 23600    have h := bounded_cocycle_derivative_right (finiteModularHamiltonian P N)
 23601      (certifiedPrefix P c N) t
 23602    rw [finite_inner_action_is_canonical P N t _
 23603      ((levelOperatorAlgebra P N).smul_mem (certified_prefix_mem_level P c N) Complex.I)] at h
 23604    exact h
 23605  
 23606  theorem pauli_cutoff_generator (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 23607      HasDerivAt (pauliCutoffCocycle P c N) (Complex.I • certifiedPrefix P c N) 0 :=
 23608    bounded_cocycle_generator _ _
 23609  
 23610  theorem coupling_tail_as_remainder (c : SummableCouplingData) (N : ℕ) :
 23611      couplingTail c.value N = (∑' j, |c.value j|) - ∑ j ∈ Finset.range N, |c.value j| := by
 23612    have h := c.norm_summable.sum_add_tsum_nat_add N
 23613    change (∑ j ∈ Finset.range N, |c.value j|) + couplingTail c.value N = _ at h
 23614    linarith
 23615  
 23616  theorem coupling_tail_antitone (c : SummableCouplingData) : Antitone (couplingTail c.value) := by
 23617    intro N M hNM
 23618    rw [coupling_tail_as_remainder, coupling_tail_as_remainder]
 23619    apply sub_le_sub_left
 23620    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hNM)
 23621      (fun j _ _ => abs_nonneg (c.value j))
 23622  
 23623  theorem certified_prefix_difference (P : SiteProfile) (c : SummableCouplingData)
 23624      (N M : ℕ) (hNM : N ≤ M) :
 23625      ‖certifiedPrefix P c N - certifiedPrefix P c M‖ ≤ 2 * couplingTail c.value N := by
 23626    have hn : ‖certifiedPrefix P c N - certifiedInteraction P c‖ ≤ couplingTail c.value N := by
 23627      rw [norm_sub_rev]
 23628      exact certified_cutoff_error P c N
 23629    have hm := certified_cutoff_error P c M
 23630    have ht := coupling_tail_antitone c hNM
 23631    have he : certifiedPrefix P c N - certifiedPrefix P c M =
 23632        (certifiedPrefix P c N - certifiedInteraction P c) +
 23633          (certifiedInteraction P c - certifiedPrefix P c M) := by abel
 23634    rw [he]
 23635    exact (norm_add_le _ _).trans (by linarith)
 23636  
 23637  theorem pauli_cutoff_ordered_bound (P : SiteProfile) (c : SummableCouplingData)
 23638      (N M : ℕ) (hNM : N ≤ M) (t : ℝ) :
 23639      ‖pauliCutoffCocycle P c N t - pauliCutoffCocycle P c M t‖ ≤
 23640        (2 * couplingTail c.value N) * |t| := by
 23641    have h := varying_background_duhamel
 23642      (finiteModularHamiltonian P N) (finiteModularHamiltonian P M)
 23643      (certifiedPrefix P c N) (certifiedPrefix P c M)
 23644      (finite_hamiltonian_selfadjoint P M) (certified_prefix_selfadjoint P c N)
 23645      (certified_prefix_selfadjoint P c M) (finite_spectator_commutes_base P hNM)
 23646      (finite_spectator_commutes P hNM _ (certified_prefix_mem_level P c N)) t
 23647    exact h.trans (mul_le_mul_of_nonneg_right (certified_prefix_difference P c N M hNM)
 23648      (abs_nonneg t))
 23649  
 23650  def pauliCutoffError (c : SummableCouplingData) (N : ℕ) : ℝ := 2 * couplingTail c.value N
 23651  
 23652  theorem pauli_cutoff_error_nonnegative (c : SummableCouplingData) (N : ℕ) :
 23653      0 ≤ pauliCutoffError c N := mul_nonneg (by norm_num) (coupling_tail_nonnegative c.value N)
 23654  
 23655  theorem pauli_cutoff_error_tendsto (c : SummableCouplingData) :
 23656      Tendsto (pauliCutoffError c) atTop (𝓝 0) := by
 23657    change Tendsto (fun N : ℕ => (2 : ℝ) * couplingTail c.value N) atTop (𝓝 0)
 23658    convert! (certified_tail_vanishes c).const_mul (2 : ℝ) using 1
 23659    norm_num
 23660  
 23661  theorem pauli_cutoff_difference_bound (P : SiteProfile) (c : SummableCouplingData)
 23662      (N M : ℕ) (t : ℝ) :
 23663      ‖pauliCutoffCocycle P c N t - pauliCutoffCocycle P c M t‖ ≤
 23664        |t| * pauliCutoffError c (min N M) := by
 23665    rcases le_total N M with h | h
 23666    · simpa only [min_eq_left h, pauliCutoffError, mul_comm] using
 23667        pauli_cutoff_ordered_bound P c N M h t
 23668    · rw [norm_sub_rev, min_eq_right h]
 23669      simpa only [pauliCutoffError, mul_comm] using pauli_cutoff_ordered_bound P c M N h t
 23670  
 23671  /-- Every finite hypothesis is discharged by the concrete XX construction. -/
 23672  def pauliApproximation (P : SiteProfile) (c : SummableCouplingData) : CocycleApproximation P where
 23673    cutoff := pauliCutoffCocycle P c
 23674    error := pauliCutoffError c
 23675    error_nonnegative := pauli_cutoff_error_nonnegative c
 23676    error_tendsto := pauli_cutoff_error_tendsto c
 23677    difference_bound := pauli_cutoff_difference_bound P c
 23678    cutoff_continuous := pauli_cutoff_continuous P c
 23679    cutoff_unitary := pauli_cutoff_unitary P c
 23680    cutoff_factor := pauli_cutoff_mem_factor P c
 23681    cutoff_twisted := pauli_cutoff_twisted P c
 23682  
 23683  def pauliCocycle (P : SiteProfile) (c : SummableCouplingData) : ℝ → Operator P :=
 23684    limitCocycle (pauliApproximation P c)
 23685  
 23686  theorem pauli_cocycle_zero (P : SiteProfile) (c : SummableCouplingData) :
 23687      pauliCocycle P c 0 = 1 := limit_cocycle_zero (pauliApproximation P c)
 23688  
 23689  theorem pauli_cocycle_unitary (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 23690      pauliCocycle P c t ∈ unitary _ := limit_cocycle_unitary (pauliApproximation P c) t
 23691  
 23692  theorem pauli_cocycle_mem_factor (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 23693      pauliCocycle P c t ∈ theFactorObject P := limit_cocycle_factor (pauliApproximation P c) t
 23694  
 23695  theorem pauli_cocycle_continuous (P : SiteProfile) (c : SummableCouplingData) :
 23696      Continuous (pauliCocycle P c) := limit_cocycle_continuous (pauliApproximation P c)
 23697  
 23698  theorem pauli_cocycle_twisted (P : SiteProfile) (c : SummableCouplingData) (s t : ℝ) :
 23699      pauliCocycle P c (s+t) = pauliCocycle P c s * modularConjugation P s (pauliCocycle P c t) :=
 23700    limit_cocycle_twisted (pauliApproximation P c) s t
 23701  
 23702  theorem pauli_cutoff_tendsto (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 23703      Tendsto (fun N => pauliCutoffCocycle P c N t) atTop (𝓝 (pauliCocycle P c t)) :=
 23704    cutoff_tendsto_limit (pauliApproximation P c) t
 23705  
 23706  theorem pauli_cutoff_uniform_on_compact (P : SiteProfile) (c : SummableCouplingData)
 23707      (K : Set ℝ) (hK : IsCompact K) :
 23708      TendstoUniformlyOn (pauliCutoffCocycle P c) (pauliCocycle P c) atTop K :=
 23709    cutoff_uniform_on_compact (pauliApproximation P c) K hK
 23710  
 23711  theorem pauli_cocycle_cutoff_bound (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 23712      ‖pauliCocycle P c t - pauliCutoffCocycle P c N t‖ ≤ |t| * pauliCutoffError c N :=
 23713    limit_cutoff_bound (pauliApproximation P c) N t
 23714  
 23715  #print axioms site_x_mem_level
 23716  #print axioms pauli_bond_mem_level
 23717  #print axioms certified_prefix_mem_level
 23718  #print axioms certified_prefix_selfadjoint
 23719  #print axioms pauliCutoffCocycle
 23720  #print axioms pauli_cutoff_zero
 23721  #print axioms pauli_cutoff_unitary
 23722  #print axioms pauli_cutoff_continuous
 23723  #print axioms pauli_cutoff_mem_level
 23724  #print axioms pauli_cutoff_mem_factor
 23725  #print axioms finite_inner_action_is_canonical
 23726  #print axioms pauli_cutoff_twisted
 23727  #print axioms pauli_cutoff_derivative
 23728  #print axioms pauli_cutoff_generator
 23729  #print axioms coupling_tail_as_remainder
 23730  #print axioms coupling_tail_antitone
 23731  #print axioms certified_prefix_difference
 23732  #print axioms pauli_cutoff_ordered_bound
 23733  #print axioms pauliCutoffError
 23734  #print axioms pauli_cutoff_error_nonnegative
 23735  #print axioms pauli_cutoff_error_tendsto
 23736  #print axioms pauli_cutoff_difference_bound
 23737  #print axioms pauliApproximation
 23738  #print axioms pauliCocycle
 23739  #print axioms pauli_cocycle_zero
 23740  #print axioms pauli_cocycle_unitary
 23741  #print axioms pauli_cocycle_mem_factor
 23742  #print axioms pauli_cocycle_continuous
 23743  #print axioms pauli_cocycle_twisted
 23744  #print axioms pauli_cutoff_tendsto
 23745  #print axioms pauli_cutoff_uniform_on_compact
 23746  #print axioms pauli_cocycle_cutoff_bound
 23747  end
 23748  end ChatgptAudit.PauliCocycle
 23749  ''',
 23750      "TGLExt/FiniteCoordinateMap.lean":
 23751  r'''-- ---------------------------------------------------------------------
 23752  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 23753  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 23754  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 23755  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 23756  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 23757  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 23758  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 23759  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 23760  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 23761  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 23762  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 23763  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 23764  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 23765  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 23766  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 23767  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 23768  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 23769  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 23770  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 23771  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 23772  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 23773  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 23774  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 23775  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 23776  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 23777  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 23778  -- ---------------------------------------------------------------------
 23779  import TGLExt.EulerMetricPullback
 23780  import TGLExt.GeneralMetricEinstein
 23781  
 23782  set_option autoImplicit false
 23783  set_option maxHeartbeats 1200000
 23784  namespace ChatgptAudit.FiniteCoordinates
 23785  open Matrix Filter Topology Set TGLExt ChatgptAudit.Boost044
 23786    ChatgptAudit.MetricLie ChatgptAudit.EulerPullback ChatgptAudit.GeneralMetric
 23787  open scoped ContDiff Matrix.Norms.Elementwise
 23788  noncomputable section
 23789  variable {U W : Set Coordinate4}
 23790  
 23791  structure SmoothCoordinateChange (U W : Set Coordinate4) where
 23792    forward : VectorField4
 23793    inverse : VectorField4
 23794    source_open : IsOpen U
 23795    target_open : IsOpen W
 23796    forward_maps : MapsTo forward U W
 23797    inverse_maps : MapsTo inverse W U
 23798    left_inverse : ∀ x ∈ U, inverse (forward x) = x
 23799    right_inverse : ∀ y ∈ W, forward (inverse y) = y
 23800    forward_smooth : SmoothVectorOn U forward
 23801    inverse_smooth : SmoothVectorOn W inverse
 23802  
 23803  def changeJacobian (C : SmoothCoordinateChange U W) : TensorField4 :=
 23804    vectorJacobian C.forward
 23805  
 23806  def inverseChangeJacobian (C : SmoothCoordinateChange U W) : TensorField4 :=
 23807    fun x => vectorJacobian C.inverse (C.forward x)
 23808  
 23809  def pullbackMetric (C : SmoothCoordinateChange U W) (g : TensorField4) : TensorField4 :=
 23810    fun x => (changeJacobian C x)ᵀ * g (C.forward x) * changeJacobian C x
 23811  
 23812  def pullbackInverse (C : SmoothCoordinateChange U W) (g : TensorField4) : TensorField4 :=
 23813    fun x => inverseChangeJacobian C x * metricInverse g (C.forward x) *
 23814      (inverseChangeJacobian C x)ᵀ
 23815  
 23816  theorem matrix_action_mul (A B : Tensor4) :
 23817      boostMatrixAction (A*B) = (boostMatrixAction A).comp (boostMatrixAction B) := by
 23818    ext v
 23819    simp only [ContinuousLinearMap.comp_apply,boost_matrix_action_apply,Matrix.mulVec_mulVec]
 23820  
 23821  theorem coordinate_jacobian_comp (f h : VectorField4) (x : Coordinate4)
 23822      (hf : ∀ a, DifferentiableAt ℝ (fun y => f y a) (h x))
 23823      (hh : ∀ a, DifferentiableAt ℝ (fun y => h y a) x) :
 23824      vectorJacobian (fun y => f (h y)) x = vectorJacobian f (h x) * vectorJacobian h x := by
 23825    have hff : HasFDerivAt f (boostMatrixAction (vectorJacobian f (h x))) (h x) := by
 23826      rw [← vector_fderiv_is_jacobian f (h x) hf]
 23827      exact (differentiableAt_pi.mpr hf).hasFDerivAt
 23828    have hhh : HasFDerivAt h (boostMatrixAction (vectorJacobian h x)) x := by
 23829      rw [← vector_fderiv_is_jacobian h x hh]
 23830      exact (differentiableAt_pi.mpr hh).hasFDerivAt
 23831    have hd := hff.comp x hhh
 23832    rw [← matrix_action_mul] at hd
 23833    simp only [Function.comp_def] at hd
 23834    ext a b
 23835    have hda := hasFDerivAt_pi'.mp hd a
 23836    change fderiv ℝ (fun y => f (h y) a) x (Pi.single b 1) = _
 23837    rw [hda.fderiv]
 23838    change (boostMatrixAction (vectorJacobian f (h x) * vectorJacobian h x)
 23839      (Pi.single b 1)) a = _
 23840    rw [boost_matrix_action_apply,Matrix.mulVec_single_one]
 23841    rfl
 23842  
 23843  theorem coordinate_jacobian_congr_on (S : Set Coordinate4) (hS : IsOpen S)
 23844      (f h : VectorField4) (he : EqOn f h S) (x : Coordinate4) (hx : x ∈ S) :
 23845      vectorJacobian f x = vectorJacobian h x := by
 23846    ext a b
 23847    have he' : (fun y => f y a) =ᶠ[𝓝 x] (fun y => h y a) := by
 23848      filter_upwards [hS.mem_nhds hx] with y hy
 23849      rw [he hy]
 23850    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single b 1)) he'.fderiv_eq
 23851  
 23852  theorem coordinate_jacobian_identity (x : Coordinate4) :
 23853      vectorJacobian (fun y : Coordinate4 => y) x = 1 := by
 23854    ext a b
 23855    change fderiv ℝ (fun y : Coordinate4 => y a) x (Pi.single b 1) = (1 : Tensor4) a b
 23856    rw [(hasFDerivAt_apply a x).fderiv]
 23857    simp only [ContinuousLinearMap.proj_apply,Pi.single_apply,Matrix.one_apply]
 23858  
 23859  theorem change_hasFDerivAt (C : SmoothCoordinateChange U W) (x : Coordinate4)
 23860      (hx : x ∈ U) :
 23861      HasFDerivAt C.forward (boostMatrixAction (changeJacobian C x)) x := by
 23862    have hd := smooth_vector_differentiableAt U C.source_open C.forward C.forward_smooth x hx
 23863    rw [changeJacobian,← vector_fderiv_is_jacobian C.forward x hd]
 23864    exact (differentiableAt_pi.mpr hd).hasFDerivAt
 23865  
 23866  theorem inverse_change_hasFDerivAt (C : SmoothCoordinateChange U W) (x : Coordinate4)
 23867      (hx : x ∈ U) :
 23868      HasFDerivAt C.inverse (boostMatrixAction (inverseChangeJacobian C x)) (C.forward x) := by
 23869    have hd := smooth_vector_differentiableAt W C.target_open C.inverse C.inverse_smooth
 23870      (C.forward x) (C.forward_maps hx)
 23871    rw [inverseChangeJacobian,← vector_fderiv_is_jacobian C.inverse (C.forward x) hd]
 23872    exact (differentiableAt_pi.mpr hd).hasFDerivAt
 23873  
 23874  theorem inverse_jacobian_mul_jacobian (C : SmoothCoordinateChange U W)
 23875      (x : Coordinate4) (hx : x ∈ U) :
 23876      inverseChangeJacobian C x * changeJacobian C x = 1 := by
 23877    have he := coordinate_jacobian_congr_on U C.source_open
 23878      (fun y => C.inverse (C.forward y)) (fun y => y) C.left_inverse x hx
 23879    rw [coordinate_jacobian_comp C.inverse C.forward x
 23880      (smooth_vector_differentiableAt W C.target_open C.inverse C.inverse_smooth
 23881        (C.forward x) (C.forward_maps hx))
 23882      (smooth_vector_differentiableAt U C.source_open C.forward C.forward_smooth x hx),
 23883      coordinate_jacobian_identity] at he
 23884    exact he
 23885  
 23886  theorem jacobian_mul_inverse_jacobian (C : SmoothCoordinateChange U W)
 23887      (x : Coordinate4) (hx : x ∈ U) :
 23888      changeJacobian C x * inverseChangeJacobian C x = 1 := by
 23889    have hy := C.forward_maps hx
 23890    have he := coordinate_jacobian_congr_on W C.target_open
 23891      (fun y => C.forward (C.inverse y)) (fun y => y) C.right_inverse (C.forward x) hy
 23892    rw [coordinate_jacobian_comp C.forward C.inverse (C.forward x)
 23893      (smooth_vector_differentiableAt U C.source_open C.forward C.forward_smooth
 23894        (C.inverse (C.forward x)) (C.inverse_maps hy))
 23895      (smooth_vector_differentiableAt W C.target_open C.inverse C.inverse_smooth
 23896        (C.forward x) hy),coordinate_jacobian_identity,C.left_inverse x hx] at he
 23897    exact he
 23898  
 23899  theorem change_jacobian_det_ne_zero (C : SmoothCoordinateChange U W)
 23900      (x : Coordinate4) (hx : x ∈ U) : (changeJacobian C x).det ≠ 0 := by
 23901    have he := congrArg Matrix.det (inverse_jacobian_mul_jacobian C x hx)
 23902    rw [Matrix.det_mul,Matrix.det_one] at he
 23903    intro hz
 23904    rw [hz,mul_zero] at he
 23905    exact zero_ne_one he
 23906  
 23907  theorem inverse_change_jacobian_eq_matrix_inverse (C : SmoothCoordinateChange U W)
 23908      (x : Coordinate4) (hx : x ∈ U) :
 23909      inverseChangeJacobian C x = (changeJacobian C x)⁻¹ :=
 23910    (Matrix.inv_eq_left_inv (inverse_jacobian_mul_jacobian C x hx)).symm
 23911  
 23912  theorem change_jacobian_smooth (C : SmoothCoordinateChange U W) :
 23913      SmoothMatrixOn U (changeJacobian C) :=
 23914    vector_jacobian_smooth U C.source_open C.forward C.forward_smooth
 23915  
 23916  theorem matrix_composition_smooth (C : SmoothCoordinateChange U W) (g : TensorField4)
 23917      (hg : SmoothMatrixOn W g) : SmoothMatrixOn U (fun x => g (C.forward x)) := by
 23918    have hf : ContDiffOn ℝ ∞ C.forward U := contDiffOn_pi.mpr C.forward_smooth
 23919    intro a b
 23920    exact (hg a b).comp hf C.forward_maps
 23921  
 23922  theorem inverse_change_jacobian_smooth (C : SmoothCoordinateChange U W) :
 23923      SmoothMatrixOn U (inverseChangeJacobian C) :=
 23924    matrix_composition_smooth C (vectorJacobian C.inverse)
 23925      (vector_jacobian_smooth W C.target_open C.inverse C.inverse_smooth)
 23926  
 23927  theorem pullback_metric_smooth (C : SmoothCoordinateChange U W) (g : TensorField4)
 23928      (hg : SmoothMatrixOn W g) : SmoothMatrixOn U (pullbackMetric C g) :=
 23929    SmoothMatrixOn.mul U _ _
 23930      (SmoothMatrixOn.mul U _ _ (SmoothMatrixOn.transpose U _ (change_jacobian_smooth C))
 23931        (matrix_composition_smooth C g hg)) (change_jacobian_smooth C)
 23932  
 23933  theorem pullback_metric_symmetric (C : SmoothCoordinateChange U W) (g : TensorField4)
 23934      (x : Coordinate4) (hg : (g (C.forward x))ᵀ = g (C.forward x)) :
 23935      (pullbackMetric C g x)ᵀ = pullbackMetric C g x :=
 23936    congruence_symmetric _ _ hg
 23937  
 23938  theorem pullback_metric_lorentz (C : SmoothCoordinateChange U W) (g : TensorField4)
 23939      (x : Coordinate4) (hx : x ∈ U) (hg : LorentzByCongruence (g (C.forward x))) :
 23940      LorentzByCongruence (pullbackMetric C g x) := by
 23941    obtain ⟨F,hF,he⟩ := hg
 23942    refine ⟨F * changeJacobian C x, ?_, ?_⟩
 23943    · rw [Matrix.det_mul]
 23944      exact hF.mul (isUnit_iff_ne_zero.mpr (change_jacobian_det_ne_zero C x hx))
 23945    · unfold pullbackMetric
 23946      rw [he,Matrix.transpose_mul]
 23947      simp only [Matrix.mul_assoc]
 23948  
 23949  theorem pullback_inverse_left (C : SmoothCoordinateChange U W) (g : TensorField4)
 23950      (x : Coordinate4) (hx : x ∈ U) (hg : LorentzByCongruence (g (C.forward x))) :
 23951      pullbackInverse C g x * pullbackMetric C g x = 1 := by
 23952    have hDJ := inverse_jacobian_mul_jacobian C x hx
 23953    have hJD := jacobian_mul_inverse_jacobian C x hx
 23954    have ht : (inverseChangeJacobian C x)ᵀ * (changeJacobian C x)ᵀ = 1 := by
 23955      rw [← Matrix.transpose_mul,hJD,Matrix.transpose_one]
 23956    have hi := constructed_metric_inverse_left g (C.forward x) hg
 23957    unfold pullbackInverse pullbackMetric
 23958    calc
 23959      _ = inverseChangeJacobian C x * metricInverse g (C.forward x) *
 23960          ((inverseChangeJacobian C x)ᵀ * (changeJacobian C x)ᵀ) *
 23961          g (C.forward x) * changeJacobian C x := by noncomm_ring
 23962      _ = inverseChangeJacobian C x * (metricInverse g (C.forward x) * g (C.forward x)) *
 23963          changeJacobian C x := by rw [ht]; simp only [mul_one,Matrix.mul_assoc]
 23964      _ = 1 := by rw [hi,mul_one,hDJ]
 23965  
 23966  theorem constructed_pullback_inverse (C : SmoothCoordinateChange U W) (g : TensorField4)
 23967      (x : Coordinate4) (hx : x ∈ U) (hg : LorentzByCongruence (g (C.forward x))) :
 23968      metricInverse (pullbackMetric C g) x = pullbackInverse C g x :=
 23969    Matrix.inv_eq_left_inv (pullback_inverse_left C g x hx hg)
 23970  
 23971  theorem pullback_inverse_smooth (C : SmoothCoordinateChange U W) (g : TensorField4)
 23972      (hg : SmoothMatrixOn W g) (hl : ∀ y ∈ W, LorentzByCongruence (g y)) :
 23973      SmoothMatrixOn U (pullbackInverse C g) :=
 23974    SmoothMatrixOn.mul U _ _
 23975      (SmoothMatrixOn.mul U _ _ (inverse_change_jacobian_smooth C)
 23976        (matrix_composition_smooth C (metricInverse g) (constructed_metric_inverse_smooth W g hg hl)))
 23977      (SmoothMatrixOn.transpose U _ (inverse_change_jacobian_smooth C))
 23978  
 23979  theorem coordinate_partial_comp (f : Coordinate4 → ℝ) (h : VectorField4)
 23980      (x : Coordinate4) (hf : DifferentiableAt ℝ f (h x))
 23981      (hh : ∀ a, DifferentiableAt ℝ (fun y => h y a) x) (i : Fin 4) :
 23982      coordinatePartial (fun y => f (h y)) x i =
 23983        ∑ a : Fin 4, vectorJacobian h x a i * coordinatePartial f (h x) a := by
 23984    have hd := hf.hasFDerivAt.comp x (differentiableAt_pi.mpr hh).hasFDerivAt
 23985    simp only [Function.comp_def] at hd
 23986    unfold coordinatePartial
 23987    rw [hd.fderiv]
 23988    change fderiv ℝ f (h x) (fderiv ℝ h x (Pi.single i 1)) = _
 23989    rw [vector_fderiv_is_jacobian h x hh,boost_matrix_action_apply,Matrix.mulVec_single_one]
 23990    exact (scalarAlong_eq_fderiv (fun _ a => vectorJacobian h x a i) f (h x)).symm
 23991  
 23992  theorem tensor_jet_composition (C : SmoothCoordinateChange U W) (g : TensorField4)
 23993      (hg : SmoothMatrixOn W g) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
 23994      tensorFieldJet (fun y => g (C.forward y)) x i =
 23995        ∑ a : Fin 4, changeJacobian C x a i • tensorFieldJet g (C.forward x) a := by
 23996    ext j k
 23997    exact coordinate_partial_comp (fun y => g y j k) C.forward x
 23998      (smooth_matrix_differentiableAt W C.target_open g hg (C.forward x) (C.forward_maps hx) j k)
 23999      (smooth_vector_differentiableAt U C.source_open C.forward C.forward_smooth x hx) i
 24000  
 24001  theorem change_jacobian_hessian_symmetry (C : SmoothCoordinateChange U W)
 24002      (x : Coordinate4) (hx : x ∈ U) (i a b : Fin 4) :
 24003      tensorFieldJet (changeJacobian C) x i a b = tensorFieldJet (changeJacobian C) x b a i :=
 24004    vector_jacobian_hessian_symmetry U C.source_open C.forward C.forward_smooth x hx i a b
 24005  
 24006  #print axioms SmoothCoordinateChange
 24007  #print axioms changeJacobian
 24008  #print axioms inverseChangeJacobian
 24009  #print axioms pullbackMetric
 24010  #print axioms pullbackInverse
 24011  #print axioms matrix_action_mul
 24012  #print axioms coordinate_jacobian_comp
 24013  #print axioms coordinate_jacobian_congr_on
 24014  #print axioms coordinate_jacobian_identity
 24015  #print axioms change_hasFDerivAt
 24016  #print axioms inverse_change_hasFDerivAt
 24017  #print axioms inverse_jacobian_mul_jacobian
 24018  #print axioms jacobian_mul_inverse_jacobian
 24019  #print axioms change_jacobian_det_ne_zero
 24020  #print axioms inverse_change_jacobian_eq_matrix_inverse
 24021  #print axioms change_jacobian_smooth
 24022  #print axioms matrix_composition_smooth
 24023  #print axioms inverse_change_jacobian_smooth
 24024  #print axioms pullback_metric_smooth
 24025  #print axioms pullback_metric_symmetric
 24026  #print axioms pullback_metric_lorentz
 24027  #print axioms pullback_inverse_left
 24028  #print axioms constructed_pullback_inverse
 24029  #print axioms pullback_inverse_smooth
 24030  #print axioms coordinate_partial_comp
 24031  #print axioms tensor_jet_composition
 24032  #print axioms change_jacobian_hessian_symmetry
 24033  end
 24034  end ChatgptAudit.FiniteCoordinates
 24035  ''',
 24036      "TGLExt/UnifiedRecordedPreparation.lean":
 24037  r'''-- ---------------------------------------------------------------------
 24038  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 24039  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 24040  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 24041  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 24042  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 24043  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 24044  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 24045  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 24046  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 24047  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 24048  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 24049  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 24050  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 24051  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 24052  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 24053  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 24054  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 24055  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 24056  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 24057  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 24058  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 24059  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 24060  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 24061  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 24062  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 24063  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 24064  -- ---------------------------------------------------------------------
 24065  import TGLExt.StaticDynamicUnitary
 24066  import TGLExt.GravitationalResponseRecord
 24067  
 24068  set_option autoImplicit false
 24069  set_option maxHeartbeats 600000
 24070  namespace ChatgptAudit.UnifiedRecorded
 24071  open Matrix Filter Topology Set TGLExt
 24072    ChatgptAudit.AngularTensorCodec ChatgptAudit.ProbabilityRecordState
 24073    ChatgptAudit.StaticDynamic ChatgptAudit.StaticDynamicUnitary
 24074    ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius
 24075    ChatgptAudit.UnitaryCalibration ChatgptAudit.GeneralSourceUnitary
 24076    ChatgptAudit.GravitationalRecord ChatgptAudit.FiniteResponseRecord
 24077    ChatgptAudit.FullSourceResponse ChatgptAudit.JointUnitary
 24078    ChatgptAudit.Micro021 ChatgptAudit.Coherent023
 24079    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 24080  noncomputable section
 24081  
 24082  abbrev UnifiedStateIndex := StateIndex ⊕ (CalibrationIndex × Fin 2)
 24083  abbrev UnifiedAmplitudeIndex := StateIndex ⊕ (Fin 2 × CalibrationIndex)
 24084  
 24085  theorem unified_state_cardinality : Fintype.card UnifiedStateIndex = 48 := by
 24086    norm_num [UnifiedStateIndex, StateIndex, CalibrationIndex]
 24087  
 24088  theorem unified_amplitude_cardinality : Fintype.card UnifiedAmplitudeIndex = 48 := by
 24089    norm_num [UnifiedAmplitudeIndex, StateIndex, CalibrationIndex]
 24090  
 24091  def unifiedFrequency {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24092      (x d : Coordinate4) : CalibrationIndex → ℝ :=
 24093    fun j => covectorRead (calibrationSourceCovectors (recordMetric R) (recordSource R) j x) d
 24094  
 24095  def unifiedBase {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24096      (x : Coordinate4) : UnifiedStateIndex → ℝ :=
 24097    mixedWeights (recordState R.metric.data x) (jointBase calibrationLabelData)
 24098  
 24099  def unifiedPreparation {U : Set Coordinate4} (R : GravitationalResponseRecord U)
 24100      (x d : Coordinate4) : DiagonalStateCurve (unifiedBase R x) :=
````
