<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 35 de 484 · reading edition, part 35 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 42.471 a 43.868 do um.py; bytes [2497543, 2567685) da fonte (o original exato desta faixa: `curl -L -r 2497543-2567684 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0034.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0036.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0035.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 42471          (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) x d)
 42472        (fun _ => (0:Tensor4)) U := by
 42473      intro x hx
 42474      change tensorFieldJet
 42475        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) x d=0
 42476      rw [tensorFieldJet_congr_on U hU
 42477        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate))
 42478        (fun _ => (0:Tensor4)) (fun y hy => hK y hy) x hx]
 42479      ext i j
 42480      simp [tensorFieldJet,coordinatePartial]
 42481    have hS (d : Fin 4) :
 42482        tensorFieldJet
 42483          (fun x => tensorFieldJet
 42484            (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) x d)
 42485          0 d=0 := by
 42486      rw [tensorFieldJet_congr_on U hU _ (fun _ => (0:Tensor4)) (hJ d) 0 h0]
 42487      ext i j
 42488      simp [tensorFieldJet,coordinatePartial]
 42489    rcases hac with ha | hc
 42490    · have hz := congrArg (fun K : Tensor4 => K 0 0) (hS 1)
 42491      rw [boost_metric_lie_second_one] at hz
 42492      norm_num [Matrix.smul_apply,Matrix.vecMulVec,waveCovector] at hz
 42493      exact hz.elim hRate ha
 42494    · have hz := congrArg (fun K : Tensor4 => K 0 0) (hS 2)
 42495      rw [boost_metric_lie_second_two] at hz
 42496      norm_num [Matrix.smul_apply,Matrix.vecMulVec,waveCovector] at hz
 42497      exact hz.elim hRate hc
 42498  
 42499  #print axioms scalar_fixed_tensor_jet
 42500  #print axioms boost_metric_lie_first
 42501  #print axioms boost_metric_lie_second
 42502  #print axioms boost_metric_lie_second_one
 42503  #print axioms boost_metric_lie_second_two
 42504  #print axioms boost_metric_lie_central
 42505  #print axioms boost_metric_lie_first_central
 42506  #print axioms boost_metric_pullback_central
 42507  #print axioms boost_metric_lie_zero_rate
 42508  #print axioms boost_metric_lie_flat
 42509  #print axioms boost_metric_pullback_zero_rate
 42510  #print axioms boost_metric_pullback_flat
 42511  #print axioms boost_not_killing_near_origin
 42512  end
 42513  end ChatgptAudit.Boost044
 42514  ''',
 42515      "TGLExt/BoostHeatConstruction.lean":
 42516  r'''-- ---------------------------------------------------------------------
 42517  -- PEDRA DA BANCADA CHATGPT — ENTREGA_044 (06/09/2026), transposta em 06/09/2026
 42518  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 42519  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 42520  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 42521  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 42522  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 42523  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 42524  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 42525  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 42526  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 42527  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 42528  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 42529  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 42530  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 42531  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 42532  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 42533  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 42534  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 42535  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 42536  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 42537  -- ---------------------------------------------------------------------
 42538  import TGLExt.BoostMetricJets
 42539  
 42540  set_option autoImplicit false
 42541  set_option maxHeartbeats 4000000
 42542  namespace ChatgptAudit.Boost044
 42543  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Flow019 ChatgptAudit.Flow020
 42544    ChatgptAudit.Wave029 ChatgptAudit.Optical036 ChatgptAudit.Heat041 ChatgptAudit.Optical043
 42545  open scoped Topology
 42546  noncomputable section
 42547  
 42548  /-- Boost energy flux on the literal central Jacobi pencil. -/
 42549  def boostEnergyFlux (a c rate : ℝ) (T : TensorField4) (t : ℝ) : ℝ :=
 42550    tensorPair (T (centralNullCurve t)) (boostField rate (centralNullCurve t))
 42551      centralNullDirection * geometricJacobiArea a c t
 42552  
 42553  theorem boost_energy_contraction (rate t : ℝ) (A : Tensor4) :
 42554      tensorPair A (boostField rate (centralNullCurve t)) centralNullDirection =
 42555        (-rate*t)*tensorQuad A centralNullDirection := by
 42556    rw [boost_field_central]
 42557    simp only [tensorPair,tensorQuad,dotProduct,Pi.smul_apply,smul_eq_mul,
 42558      Finset.mul_sum,mul_assoc]
 42559  
 42560  theorem boost_energy_flux_formula (a c rate : ℝ) (T : TensorField4) (t : ℝ) :
 42561      boostEnergyFlux a c rate T t =
 42562        -rate*t*tensorQuad (T (centralNullCurve t)) centralNullDirection *
 42563          geometricJacobiArea a c t := by
 42564    unfold boostEnergyFlux
 42565    rw [boost_energy_contraction]
 42566  
 42567  /-- The current agrees with the existing screen flux for every tensor field. -/
 42568  theorem boost_energy_flux_constructed (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42569      (rate : ℝ) (T : TensorField4) (t : ℝ) :
 42570      boostEnergyFlux a c rate T t =
 42571        screenHeatFlux (opticalEquilibriumScreen a c ha hc) T rate t := by
 42572    unfold screenHeatFlux
 42573    rw [optical_equilibrium_velocity_central a c ha hc t]
 42574    change boostEnergyFlux a c rate T t =
 42575      -rate*t*tensorQuad (T (centralNullCurve t)) centralNullDirection *
 42576        geometricJacobiArea a c t
 42577    exact boost_energy_flux_formula a c rate T t
 42578  
 42579  theorem wave_matter_pair (a c mass : ℝ) (x u v : Coordinate4) :
 42580      tensorPair (waveMatter a c mass x) u v =
 42581        mass*(dotProduct waveCovector u)*(dotProduct waveCovector v) := by
 42582    rw [wave_matter_formula]
 42583    simp [tensorPair,Matrix.mulVec,dotProduct,vecMulVec,waveCovector,
 42584      Fin.sum_univ_four,Matrix.smul_apply,Matrix.cons_val_two,Matrix.cons_val_three]
 42585    ring
 42586  
 42587  /-- This contraction holds off the central ray for the special null source;
 42588  it does not identify the two vector fields there. -/
 42589  theorem boost_wave_contraction (a c rate mass : ℝ) (x : Coordinate4) :
 42590      tensorPair (waveMatter a c mass x) (boostField rate x) (opticalNullVelocity a c x) =
 42591        -rate*opticalPhaseCoordinate x*mass := by
 42592    have hV : dotProduct waveCovector (opticalNullVelocity a c x) = 1 := by
 42593      simpa [dotProduct,waveCovector,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 42594        using optical_null_velocity_frequency a c x
 42595    rw [wave_matter_pair,boost_field_frequency,hV]
 42596    ring
 42597  
 42598  theorem boost_energy_flux_wave (a c rate mass t : ℝ) :
 42599      boostEnergyFlux a c rate (waveMatter a c mass) t =
 42600        opticalHeatFlux a c rate mass t := by
 42601    rw [boost_energy_flux_formula,wave_matter_quad]
 42602    have hw : ChatgptAudit.Coherent023.covectorRead waveCovector centralNullDirection = 1 :=
 42603      central_direction_frequency
 42604    simp only [hw,one_pow,mul_one,opticalHeatFlux]
 42605  
 42606  def boostEnergyHeat (a c rate : ℝ) (T : TensorField4) (t : ℝ) : ℝ :=
 42607    ∫ s in (0:ℝ)..t, boostEnergyFlux a c rate T s
 42608  
 42609  theorem boost_energy_heat_wave (a c rate mass t : ℝ) :
 42610      boostEnergyHeat a c rate (waveMatter a c mass) t = opticalHeat a c rate mass t := by
 42611    unfold boostEnergyHeat opticalHeat
 42612    apply intervalIntegral.integral_congr
 42613    intro s _
 42614    exact boost_energy_flux_wave a c rate mass s
 42615  
 42616  theorem boost_energy_heat_constructed (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42617      (rate mass : ℝ) :
 42618      boostEnergyHeat a c rate (waveMatter a c mass) =ᶠ[𝓝[<] (0:ℝ)]
 42619        opticalScreenHeat a c ha hc rate mass := by
 42620    filter_upwards [optical_screen_heat_germ a c ha hc rate mass] with t ht
 42621    rw [boost_energy_heat_wave]
 42622    exact ht.symm
 42623  
 42624  /-- Orientation from the past endpoint to the origin, as in a physical segment integral. -/
 42625  def boostSegmentHeat (a c rate : ℝ) (T : TensorField4) (t : ℝ) : ℝ :=
 42626    ∫ s in t..(0:ℝ), boostEnergyFlux a c rate T s
 42627  
 42628  theorem boost_segment_heat_orientation (a c rate : ℝ) (T : TensorField4) (t : ℝ) :
 42629      boostSegmentHeat a c rate T t = -boostEnergyHeat a c rate T t := by
 42630    unfold boostSegmentHeat boostEnergyHeat
 42631    exact intervalIntegral.integral_symm (0:ℝ) t
 42632  
 42633  theorem boost_segment_heat_wave (a c rate mass t : ℝ) :
 42634      boostSegmentHeat a c rate (waveMatter a c mass) t = -opticalHeat a c rate mass t := by
 42635    rw [boost_segment_heat_orientation,boost_energy_heat_wave]
 42636  
 42637  theorem boost_segment_heat_constructed (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42638      (rate mass : ℝ) :
 42639      boostSegmentHeat a c rate (waveMatter a c mass) =ᶠ[𝓝[<] (0:ℝ)]
 42640        (fun t => -opticalScreenHeat a c ha hc rate mass t) := by
 42641    filter_upwards [boost_energy_heat_constructed a c ha hc rate mass] with t ht
 42642    rw [boost_segment_heat_orientation,ht]
 42643  
 42644  theorem boost_energy_flux_nonnegative (a c rate mass t : ℝ)
 42645      (hrate : 0 ≤ rate) (hmass : 0 ≤ mass) (ht : t ≤ 0) :
 42646      0≤boostEnergyFlux a c rate (waveMatter a c mass) t := by
 42647    rw [boost_energy_flux_wave]
 42648    unfold opticalHeatFlux
 42649    have hp : 0≤ -rate*t :=
 42650      mul_nonneg_of_nonpos_of_nonpos (neg_nonpos.mpr hrate) ht
 42651    have hA : 0≤geometricJacobiArea a c t := by
 42652      rw [geometric_jacobi_area_abs]
 42653      exact abs_nonneg _
 42654    exact mul_nonneg (mul_nonneg hp hmass) hA
 42655  
 42656  theorem boost_segment_heat_nonnegative (a c rate mass t : ℝ)
 42657      (hrate : 0 ≤ rate) (hmass : 0 ≤ mass) (ht : t ≤ 0) :
 42658      0≤boostSegmentHeat a c rate (waveMatter a c mass) t := by
 42659    unfold boostSegmentHeat
 42660    apply intervalIntegral.integral_nonneg ht
 42661    intro s hs
 42662    exact boost_energy_flux_nonnegative a c rate mass s hrate hmass hs.2
 42663  
 42664  /-- Both heat and area use the same past-to-origin orientation. -/
 42665  def boostSegmentArea (a c t : ℝ) : ℝ :=
 42666    geometricJacobiArea a c 0-geometricJacobiArea a c t
 42667  
 42668  /-- The normalization rate/(2*pi) is inherited, not derived as a temperature. -/
 42669  def boostSegmentDefect (a c rate mass eta t : ℝ) : ℝ :=
 42670    boostSegmentHeat a c rate (waveMatter a c mass) t -
 42671      (rate/(2*Real.pi)*eta)*boostSegmentArea a c t
 42672  
 42673  theorem boost_segment_defect_orientation (a c rate mass eta t : ℝ) :
 42674      boostSegmentDefect a c rate mass eta t = -opticalClausiusDefect a c rate mass eta t := by
 42675    unfold boostSegmentDefect boostSegmentArea
 42676    rw [boost_segment_heat_wave,geometric_jacobi_area_zero]
 42677    unfold opticalClausiusDefect
 42678    ring
 42679  
 42680  theorem boost_segment_defect_constructed (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42681      (rate mass eta : ℝ) :
 42682      boostSegmentDefect a c rate mass eta =ᶠ[𝓝[<] (0:ℝ)]
 42683        (fun t => -opticalScreenClausiusDefect a c ha hc rate mass eta t) := by
 42684    filter_upwards [optical_screen_clausius_germ a c ha hc rate mass eta] with t ht
 42685    rw [boost_segment_defect_orientation,ht]
 42686  
 42687  theorem boost_segment_quadratic_limit (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42688      (rate mass eta : ℝ) :
 42689      Tendsto (fun t => boostSegmentDefect a c rate mass eta t/t^2) (𝓝[<] 0)
 42690        (𝓝 (-(rate*(eta*(a+c)-2*Real.pi*mass)/(4*Real.pi)))) := by
 42691    have h := (optical_screen_clausius_quadratic_limit a c ha hc rate mass eta).neg
 42692    have he : (fun t => boostSegmentDefect a c rate mass eta t/t^2) =ᶠ[𝓝[<] (0:ℝ)]
 42693        (fun t => -(opticalScreenClausiusDefect a c ha hc rate mass eta t/t^2)) := by
 42694      filter_upwards [boost_segment_defect_constructed a c ha hc rate mass eta] with t ht
 42695      simp only [ht,neg_div]
 42696    exact (tendsto_congr' he).2 h
 42697  
 42698  theorem boost_segment_quadratic_balance_iff (a c : ℝ) (ha : 0≤a) (hc : 0≤c)
 42699      (rate mass eta : ℝ) (hrate : rate≠0) :
 42700      Tendsto (fun t => boostSegmentDefect a c rate mass eta t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 42701        eta*(a+c)=2*Real.pi*mass := by
 42702    have he : (fun t => boostSegmentDefect a c rate mass eta t/t^2) =ᶠ[𝓝[<] (0:ℝ)]
 42703        (fun t => -(opticalScreenClausiusDefect a c ha hc rate mass eta t/t^2)) := by
 42704      filter_upwards [boost_segment_defect_constructed a c ha hc rate mass eta] with t ht
 42705      simp only [ht,neg_div]
 42706    rw [← optical_screen_quadratic_balance_iff a c ha hc rate mass eta hrate]
 42707    constructor
 42708    · intro h
 42709      have hn := ((tendsto_congr' he).1 h).neg
 42710      simpa only [neg_neg,neg_zero] using hn
 42711    · intro h
 42712      apply (tendsto_congr' he).2
 42713      simpa only [neg_zero] using h.neg
 42714  
 42715  #print axioms boostEnergyFlux
 42716  #print axioms boost_energy_contraction
 42717  #print axioms boost_energy_flux_formula
 42718  #print axioms boost_energy_flux_constructed
 42719  #print axioms wave_matter_pair
 42720  #print axioms boost_wave_contraction
 42721  #print axioms boost_energy_flux_wave
 42722  #print axioms boostEnergyHeat
 42723  #print axioms boost_energy_heat_wave
 42724  #print axioms boost_energy_heat_constructed
 42725  #print axioms boostSegmentHeat
 42726  #print axioms boost_segment_heat_orientation
 42727  #print axioms boost_segment_heat_wave
 42728  #print axioms boost_segment_heat_constructed
 42729  #print axioms boost_energy_flux_nonnegative
 42730  #print axioms boost_segment_heat_nonnegative
 42731  #print axioms boostSegmentArea
 42732  #print axioms boostSegmentDefect
 42733  #print axioms boost_segment_defect_orientation
 42734  #print axioms boost_segment_defect_constructed
 42735  #print axioms boost_segment_quadratic_limit
 42736  #print axioms boost_segment_quadratic_balance_iff
 42737  end
 42738  end ChatgptAudit.Boost044
 42739  ''',
 42740      "TGLExt/FiniteSitePermutations.lean":
 42741  r'''-- ---------------------------------------------------------------------
 42742  -- PEDRA DA BANCADA CHATGPT — ENTREGA_045 (06/09/2026), transposta em 06/09/2026
 42743  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 42744  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 42745  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 42746  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 42747  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 42748  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 42749  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 42750  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 42751  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 42752  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 42753  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 42754  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 42755  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 42756  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 42757  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 42758  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 42759  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 42760  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 42761  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 42762  -- ---------------------------------------------------------------------
 42763  import TGLExt.ChainSiteOperators
 42764  import TGLExt.CentralizerLocal
 42765  import Mathlib.LinearAlgebra.Matrix.Permutation
 42766  import Mathlib.Data.Fin.Tuple.Basic
 42767  import Mathlib.Algebra.BigOperators.Fin
 42768  
 42769  set_option autoImplicit false
 42770  set_option maxHeartbeats 1200000
 42771  
 42772  namespace ChatgptAudit.Horizons045
 42773  
 42774  open TGLExt Matrix
 42775  open scoped Kronecker
 42776  noncomputable section
 42777  
 42778  /-- Level N contains exactly N+1 binary sites, in their original order. -/
 42779  def chainWord : (N : ℕ) → chainIdx N → (Fin (N+1) → Fin 2)
 42780    | 0, x => fun _ => x
 42781    | N+1, x => Fin.snoc (chainWord N x.1) x.2
 42782  
 42783  def chainUnword : (N : ℕ) → (Fin (N+1) → Fin 2) → chainIdx N
 42784    | 0, f => f 0
 42785    | N+1, f => (chainUnword N (Fin.init f), f (Fin.last (N+1)))
 42786  
 42787  theorem chain_unword_word (N : ℕ) (x : chainIdx N) :
 42788      chainUnword N (chainWord N x) = x := by
 42789    induction N with
 42790    | zero => rfl
 42791    | succ N ih =>
 42792      rcases x with ⟨x,y⟩
 42793      simp only [chainWord, chainUnword, Fin.init_snoc, Fin.snoc_last, ih]
 42794  
 42795  theorem chain_word_unword (N : ℕ) (f : Fin (N+1) → Fin 2) :
 42796      chainWord N (chainUnword N f) = f := by
 42797    induction N with
 42798    | zero =>
 42799      funext i
 42800      have hi : i = 0 := by apply Fin.ext; omega
 42801      subst i
 42802      rfl
 42803    | succ N ih =>
 42804      simp only [chainWord, chainUnword, ih, Fin.snoc_init_self]
 42805  
 42806  def chainWordEquiv (N : ℕ) : chainIdx N ≃ (Fin (N+1) → Fin 2) where
 42807    toFun := chainWord N
 42808    invFun := chainUnword N
 42809    left_inv := chain_unword_word N
 42810    right_inv := chain_word_unword N
 42811  
 42812  theorem chain_word_injective (N : ℕ) : Function.Injective (chainWord N) :=
 42813    (chainWordEquiv N).injective
 42814  
 42815  /-- The row permutation is contravariant; its permutation matrix acts covariantly. -/
 42816  def siteIndexPermutation (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 42817      Equiv.Perm (chainIdx N) where
 42818    toFun x := chainUnword N (fun n => chainWord N x (σ n))
 42819    invFun x := chainUnword N (fun n => chainWord N x (σ.symm n))
 42820    left_inv x := by simp only [chain_word_unword, Equiv.apply_symm_apply,
 42821      chain_unword_word]
 42822    right_inv x := by simp only [chain_word_unword, Equiv.symm_apply_apply,
 42823      chain_unword_word]
 42824  
 42825  theorem site_index_permutation_word (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 42826      (x : chainIdx N) (n : Fin (N+1)) :
 42827      chainWord N (siteIndexPermutation N σ x) n = chainWord N x (σ n) := by
 42828    change chainWord N (chainUnword N _) n = _
 42829    rw [chain_word_unword]
 42830  
 42831  theorem site_index_permutation_one (N : ℕ) :
 42832      siteIndexPermutation N 1 = 1 := by
 42833    ext x
 42834    apply chain_word_injective N
 42835    funext n
 42836    simp only [site_index_permutation_word, Equiv.Perm.one_apply]
 42837  
 42838  theorem site_index_permutation_mul (N : ℕ) (σ τ : Equiv.Perm (Fin (N+1))) :
 42839      siteIndexPermutation N (σ * τ) =
 42840        siteIndexPermutation N τ * siteIndexPermutation N σ := by
 42841    ext x
 42842    apply chain_word_injective N
 42843    funext n
 42844    simp only [Equiv.Perm.mul_apply, site_index_permutation_word]
 42845  
 42846  def finiteSiteMatrix (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 42847      Matrix (chainIdx N) (chainIdx N) ℂ :=
 42848    (siteIndexPermutation N σ).permMatrix ℂ
 42849  
 42850  theorem finite_site_matrix_one (N : ℕ) : finiteSiteMatrix N 1 = 1 := by
 42851    simp only [finiteSiteMatrix, site_index_permutation_one, Matrix.permMatrix_one]
 42852  
 42853  theorem finite_site_matrix_mul (N : ℕ) (σ τ : Equiv.Perm (Fin (N+1))) :
 42854      finiteSiteMatrix N (σ * τ) = finiteSiteMatrix N σ * finiteSiteMatrix N τ := by
 42855    simp only [finiteSiteMatrix, site_index_permutation_mul, Matrix.permMatrix_mul]
 42856  
 42857  theorem finite_site_matrix_unitary_left (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 42858      (finiteSiteMatrix N σ)ᴴ * finiteSiteMatrix N σ = 1 := by
 42859    unfold finiteSiteMatrix
 42860    rw [Matrix.conjTranspose_permMatrix, ← Matrix.permMatrix_mul, mul_inv_cancel,
 42861      Matrix.permMatrix_one]
 42862  
 42863  theorem finite_site_matrix_unitary_right (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 42864      finiteSiteMatrix N σ * (finiteSiteMatrix N σ)ᴴ = 1 := by
 42865    unfold finiteSiteMatrix
 42866    rw [Matrix.conjTranspose_permMatrix, ← Matrix.permMatrix_mul, inv_mul_cancel,
 42867      Matrix.permMatrix_one]
 42868  
 42869  theorem finite_site_matrix_inverse (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 42870      finiteSiteMatrix N σ⁻¹ = (finiteSiteMatrix N σ)ᴴ := by
 42871    have h := finite_site_matrix_mul N σ⁻¹ σ
 42872    rw [inv_mul_cancel, finite_site_matrix_one] at h
 42873    calc
 42874      finiteSiteMatrix N σ⁻¹ =
 42875          finiteSiteMatrix N σ⁻¹ * (finiteSiteMatrix N σ *
 42876            (finiteSiteMatrix N σ)ᴴ) := by
 42877              rw [finite_site_matrix_unitary_right, mul_one]
 42878      _ = (finiteSiteMatrix N σ⁻¹ * finiteSiteMatrix N σ) *
 42879          (finiteSiteMatrix N σ)ᴴ := (mul_assoc _ _ _).symm
 42880      _ = (finiteSiteMatrix N σ)ᴴ := by rw [← h, one_mul]
 42881  
 42882  theorem finite_site_matrix_conjugation (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 42883      (A : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 42884      (finiteSiteMatrix N σ * A * (finiteSiteMatrix N σ)ᴴ) i j =
 42885        A (siteIndexPermutation N σ i) (siteIndexPermutation N σ j) := by
 42886    unfold finiteSiteMatrix
 42887    rw [Matrix.conjTranspose_permMatrix]
 42888    simp only [Equiv.Perm.permMatrix, PEquiv.toMatrix_toPEquiv_mul,
 42889      PEquiv.mul_toMatrix_toPEquiv]
 42890    rfl
 42891  
 42892  /-- Entries of the literal tensor of all N+1 site matrices. -/
 42893  def siteTensorMatrix (N : ℕ)
 42894      (A : Fin (N+1) → Matrix (Fin 2) (Fin 2) ℂ) :
 42895      Matrix (chainIdx N) (chainIdx N) ℂ :=
 42896    fun i j => ∏ n, A n (chainWord N i n) (chainWord N j n)
 42897  
 42898  theorem site_tensor_matrix_succ (N : ℕ)
 42899      (A : Fin (N+2) → Matrix (Fin 2) (Fin 2) ℂ) :
 42900      siteTensorMatrix (N+1) A =
 42901        siteTensorMatrix N (fun n => A n.castSucc) ⊗ₖ A (Fin.last (N+1)) := by
 42902    ext i j
 42903    simp only [siteTensorMatrix, Fin.prod_univ_castSucc, chainWord,
 42904      Fin.snoc_castSucc, Fin.snoc_last, Matrix.kroneckerMap_apply]
 42905  
 42906  theorem site_tensor_matrix_one (N : ℕ) :
 42907      siteTensorMatrix N (fun _ => 1) = 1 := by
 42908    induction N with
 42909    | zero =>
 42910      ext i j
 42911      change (∏ _ : Fin 1, (1 : Matrix (Fin 2) (Fin 2) ℂ) i j) =
 42912        (1 : Matrix (Fin 2) (Fin 2) ℂ) i j
 42913      simp
 42914    | succ N ih =>
 42915      rw [site_tensor_matrix_succ, ih, Matrix.one_kronecker_one]
 42916  
 42917  def singleSiteTensor (N : ℕ) (n : Fin (N+1))
 42918      (a : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 42919    siteTensorMatrix N (fun k => if k = n then a else 1)
 42920  
 42921  theorem single_site_tensor_last (N : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 42922      singleSiteTensor (N+1) (Fin.last (N+1)) a = lastSiteMatrix (N+1) a := by
 42923    unfold singleSiteTensor
 42924    rw [site_tensor_matrix_succ]
 42925    have h : (fun n : Fin (N+1) =>
 42926        if n.castSucc = Fin.last (N+1) then a else 1) = fun _ => 1 := by
 42927      funext n
 42928      simp
 42929    rw [h, site_tensor_matrix_one]
 42930    simp only [ite_true, lastSiteMatrix]
 42931  
 42932  theorem single_site_tensor_castSucc (N : ℕ) (n : Fin (N+1))
 42933      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 42934      singleSiteTensor (N+1) n.castSucc a = towerStep (singleSiteTensor N n a) := by
 42935    unfold singleSiteTensor
 42936    rw [site_tensor_matrix_succ]
 42937    have h : (fun k : Fin (N+1) =>
 42938        if k.castSucc = n.castSucc then a else 1) =
 42939        (fun k => if k = n then a else 1) := by
 42940      funext k
 42941      simp only [Fin.castSucc_inj]
 42942    rw [h]
 42943    have hlast : Fin.last (N+1) ≠ n.castSucc := by
 42944      intro he
 42945      have hv := congrArg Fin.val he
 42946      simp only [Fin.val_last, Fin.val_castSucc] at hv
 42947      omega
 42948    simp only [hlast, ite_false, towerStep]
 42949  
 42950  theorem single_site_tensor_pi (P : SiteProfile) (N : ℕ) (n : Fin (N+1))
 42951      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 42952      towerPi P (singleSiteTensor N n a) = siteOperator P n.val a := by
 42953    induction N with
 42954    | zero =>
 42955      have hn : n = 0 := by apply Fin.ext; omega
 42956      subst n
 42957      change towerPi P (singleSiteTensor 0 0 a) = towerPi P (lastSiteMatrix 0 a)
 42958      congr 1
 42959      ext i j
 42960      simp [singleSiteTensor, siteTensorMatrix, chainWord, lastSiteMatrix]
 42961    | succ N ih =>
 42962      induction n using Fin.lastCases with
 42963      | last => rw [single_site_tensor_last]; rfl
 42964      | cast n =>
 42965        rw [single_site_tensor_castSucc, towerPi_step, ih]
 42966        rfl
 42967  
 42968  theorem finite_site_matrix_tensor_action (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 42969      (A : Fin (N+1) → Matrix (Fin 2) (Fin 2) ℂ) :
 42970      finiteSiteMatrix N σ * siteTensorMatrix N A * (finiteSiteMatrix N σ)ᴴ =
 42971        siteTensorMatrix N (fun n => A (σ.symm n)) := by
 42972    ext i j
 42973    rw [finite_site_matrix_conjugation]
 42974    simp only [siteTensorMatrix, site_index_permutation_word]
 42975    apply Fintype.prod_equiv σ
 42976    intro n
 42977    simp only [Equiv.symm_apply_apply]
 42978  
 42979  theorem finite_site_matrix_site_action (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 42980      (n : Fin (N+1)) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 42981      finiteSiteMatrix N σ * singleSiteTensor N n a * (finiteSiteMatrix N σ)ᴴ =
 42982        singleSiteTensor N (σ n) a := by
 42983    unfold singleSiteTensor
 42984    rw [finite_site_matrix_tensor_action]
 42985    congr 1
 42986    funext k
 42987    have h : σ.symm k = n ↔ k = σ n := by
 42988      constructor
 42989      · intro hk
 42990        simpa only [Equiv.apply_symm_apply] using congrArg σ hk
 42991      · intro hk
 42992        rw [hk, Equiv.symm_apply_apply]
 42993    simp only [h]
 42994  
 42995  theorem tower_weight_word_product (P : SiteProfile) (N : ℕ) (i : chainIdx N) :
 42996      towerW P N i = ∏ n : Fin (N+1), siteW (P.w n.val) (chainWord N i n) := by
 42997    induction N with
 42998    | zero => simp [towerW, chainWord]
 42999    | succ N ih =>
 43000      rw [Fin.prod_univ_castSucc]
 43001      simp only [chainWord, Fin.snoc_castSucc, Fin.snoc_last, Fin.val_castSucc,
 43002        Fin.val_last, towerW, ih]
 43003  
 43004  theorem stationary_weight_permutation (P : SiteProfile) (p : ℝ)
 43005      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43006      (i : chainIdx N) :
 43007      towerW P N (siteIndexPermutation N σ i) = towerW P N i := by
 43008    simp only [tower_weight_word_product, site_index_permutation_word, hp]
 43009    exact Equiv.prod_comp σ (fun n => siteW p (chainWord N i n))
 43010  
 43011  theorem finite_site_matrix_entry (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43012      (i j : chainIdx N) :
 43013      finiteSiteMatrix N σ i j = if j = siteIndexPermutation N σ i then 1 else 0 := by
 43014    simp [finiteSiteMatrix, Equiv.Perm.permMatrix, PEquiv.toMatrix_apply,
 43015      Equiv.toPEquiv_apply, eq_comm]
 43016  
 43017  theorem stationary_density_commutes (P : SiteProfile) (p : ℝ)
 43018      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 43019      Commute (rhoD (towerW P N)) (finiteSiteMatrix N σ) := by
 43020    change rhoD (towerW P N) * finiteSiteMatrix N σ =
 43021      finiteSiteMatrix N σ * rhoD (towerW P N)
 43022    ext i j
 43023    simp only [rhoD, Matrix.diagonal_mul, Matrix.mul_diagonal,
 43024      finite_site_matrix_entry]
 43025    by_cases h : j = siteIndexPermutation N σ i
 43026    · subst j
 43027      rw [stationary_weight_permutation P p hp]
 43028      simp
 43029    · simp [h]
 43030  
 43031  #print axioms chainWord
 43032  #print axioms chainUnword
 43033  #print axioms chain_unword_word
 43034  #print axioms chain_word_unword
 43035  #print axioms chainWordEquiv
 43036  #print axioms chain_word_injective
 43037  #print axioms siteIndexPermutation
 43038  #print axioms site_index_permutation_word
 43039  #print axioms site_index_permutation_one
 43040  #print axioms site_index_permutation_mul
 43041  #print axioms finiteSiteMatrix
 43042  #print axioms finite_site_matrix_one
 43043  #print axioms finite_site_matrix_mul
 43044  #print axioms finite_site_matrix_unitary_left
 43045  #print axioms finite_site_matrix_unitary_right
 43046  #print axioms finite_site_matrix_inverse
 43047  #print axioms finite_site_matrix_conjugation
 43048  #print axioms siteTensorMatrix
 43049  #print axioms site_tensor_matrix_succ
 43050  #print axioms site_tensor_matrix_one
 43051  #print axioms singleSiteTensor
 43052  #print axioms single_site_tensor_last
 43053  #print axioms single_site_tensor_castSucc
 43054  #print axioms single_site_tensor_pi
 43055  #print axioms finite_site_matrix_tensor_action
 43056  #print axioms finite_site_matrix_site_action
 43057  #print axioms tower_weight_word_product
 43058  #print axioms stationary_weight_permutation
 43059  #print axioms finite_site_matrix_entry
 43060  #print axioms stationary_density_commutes
 43061  
 43062  end
 43063  end ChatgptAudit.Horizons045
 43064  ''',
 43065      "TGLExt/FiniteSiteHorizons.lean":
 43066  r'''-- ---------------------------------------------------------------------
 43067  -- PEDRA DA BANCADA CHATGPT — ENTREGA_045 (06/09/2026), transposta em 06/09/2026
 43068  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 43069  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 43070  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 43071  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 43072  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 43073  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 43074  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 43075  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 43076  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 43077  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 43078  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 43079  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 43080  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 43081  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 43082  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 43083  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 43084  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 43085  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 43086  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 43087  -- ---------------------------------------------------------------------
 43088  import TGLExt.FiniteSitePermutations
 43089  import TGLExt.ChainPrefix
 43090  import TGLExt.AffineClockAndRegion
 43091  import TGLExt.ChainSiteFlow
 43092  import TGLExt.TheLiftFiresOnThePeriodicTower
 43093  import TGLExt.TheModularFlowIsAHorizon
 43094  
 43095  set_option autoImplicit false
 43096  set_option maxHeartbeats 1200000
 43097  
 43098  namespace ChatgptAudit.Horizons045
 43099  
 43100  open TGLExt Matrix
 43101  noncomputable section
 43102  
 43103  /-- A finite permutation is implemented inside the actual tower factor. -/
 43104  def finiteSiteUnitary (P : SiteProfile) (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 43105      TowerHilbert P →L[ℂ] TowerHilbert P := towerPi P (finiteSiteMatrix N σ)
 43106  
 43107  theorem finite_site_unitary_mem (P : SiteProfile) (N : ℕ)
 43108      (σ : Equiv.Perm (Fin (N+1))) :
 43109      finiteSiteUnitary P N σ ∈ theFactorObject P :=
 43110    towerPi_mem_factor _
 43111  
 43112  theorem finite_site_unitary_left (P : SiteProfile) (N : ℕ)
 43113      (σ : Equiv.Perm (Fin (N+1))) :
 43114      star (finiteSiteUnitary P N σ) * finiteSiteUnitary P N σ = 1 := by
 43115    unfold finiteSiteUnitary
 43116    rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, ← towerPi_mul,
 43117      finite_site_matrix_unitary_left, towerPi_one]
 43118  
 43119  theorem finite_site_unitary_right (P : SiteProfile) (N : ℕ)
 43120      (σ : Equiv.Perm (Fin (N+1))) :
 43121      finiteSiteUnitary P N σ * star (finiteSiteUnitary P N σ) = 1 := by
 43122    unfold finiteSiteUnitary
 43123    rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, ← towerPi_mul,
 43124      finite_site_matrix_unitary_right, towerPi_one]
 43125  
 43126  theorem finite_site_unitary_one (P : SiteProfile) (N : ℕ) :
 43127      finiteSiteUnitary P N 1 = 1 := by
 43128    rw [finiteSiteUnitary, finite_site_matrix_one, towerPi_one]
 43129  
 43130  theorem finite_site_unitary_mul (P : SiteProfile) (N : ℕ)
 43131      (σ τ : Equiv.Perm (Fin (N+1))) :
 43132      finiteSiteUnitary P N (σ * τ) = finiteSiteUnitary P N σ * finiteSiteUnitary P N τ := by
 43133    simp only [finiteSiteUnitary, finite_site_matrix_mul, towerPi_mul]
 43134  
 43135  theorem finite_site_unitary_inverse (P : SiteProfile) (N : ℕ)
 43136      (σ : Equiv.Perm (Fin (N+1))) :
 43137      finiteSiteUnitary P N σ⁻¹ = star (finiteSiteUnitary P N σ) := by
 43138    rw [finiteSiteUnitary, finite_site_matrix_inverse, towerPi_star]
 43139    rfl
 43140  
 43141  theorem finite_site_unitary_centralizer (P : SiteProfile) (p : ℝ)
 43142      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 43143      finiteSiteUnitary P N σ ∈ omegaCentralizer P :=
 43144    density_commuting_local_is_global_centralizer N _
 43145      (stationary_density_commutes P p hp N σ)
 43146  
 43147  theorem finite_site_unitary_preserves_state (P : SiteProfile) (p : ℝ)
 43148      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43149      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 43150      omegaState P (finiteSiteUnitary P N σ * A * star (finiteSiteUnitary P N σ)) =
 43151        omegaState P A := by
 43152    have hc := finite_site_unitary_centralizer P p hp N σ
 43153    have hs : star (finiteSiteUnitary P N σ) ∈ theFactorObject P := star_mem hc.1
 43154    rw [mul_assoc, hc.2 (A * star (finiteSiteUnitary P N σ)) (mul_mem hA hs),
 43155      mul_assoc, finite_site_unitary_left, mul_one]
 43156  
 43157  /-- Stationarity is the proved density invariance, rather than an assumed horizon. -/
 43158  def finiteSiteHorizon (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n = p)
 43159      (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) : TowerHorizon P where
 43160    U := finiteSiteUnitary P N σ
 43161    unitary_left := finite_site_unitary_left P N σ
 43162    unitary_right := finite_site_unitary_right P N σ
 43163    normalizes _ hA := mul_mem (mul_mem (finite_site_unitary_mem P N σ) hA)
 43164      (star_mem (finite_site_unitary_mem P N σ))
 43165    normalizes_inv _ hA := mul_mem (mul_mem
 43166      (star_mem (finite_site_unitary_mem P N σ)) hA) (finite_site_unitary_mem P N σ)
 43167    preserves A hA := finite_site_unitary_preserves_state P p hp N σ A hA
 43168  
 43169  theorem finite_site_unitary_site_action (P : SiteProfile) (N : ℕ)
 43170      (σ : Equiv.Perm (Fin (N+1))) (n : Fin (N+1))
 43171      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43172      finiteSiteUnitary P N σ * siteOperator P n.val a * star (finiteSiteUnitary P N σ) =
 43173        siteOperator P (σ n).val a := by
 43174    have h := congrArg (fun A : Matrix (chainIdx N) (chainIdx N) ℂ => towerPi P A)
 43175      (finite_site_matrix_site_action N σ n a)
 43176    rw [towerPi_mul, towerPi_mul, towerPi_star] at h
 43177    simpa only [single_site_tensor_pi, finiteSiteUnitary,
 43178      ContinuousLinearMap.star_eq_adjoint] using h
 43179  
 43180  theorem finite_site_horizon_site_action (P : SiteProfile) (p : ℝ)
 43181      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43182      (n : Fin (N+1)) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43183      adT (finiteSiteHorizon P p hp N σ) (siteOperator P n.val a) =
 43184        siteOperator P (σ n).val a :=
 43185    finite_site_unitary_site_action P N σ n a
 43186  
 43187  theorem finite_site_unitary_tail_commutes (P : SiteProfile) (N m : ℕ)
 43188      (hm : N < m) (σ : Equiv.Perm (Fin (N+1))) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43189      finiteSiteUnitary P N σ * siteOperator P m a =
 43190        siteOperator P m a * finiteSiteUnitary P N σ := by
 43191    have hd : Disjoint (Set.Iic N) ({m} : Set ℕ) := by
 43192      apply Set.disjoint_left.mpr
 43193      intro k hk hkm
 43194      have he : k = m := Set.mem_singleton_iff.mp hkm
 43195      subst k
 43196      exact (not_le_of_gt hm) hk
 43197    have hU : finiteSiteUnitary P N σ ∈ chainLocalAlgebra P (Set.Iic N) :=
 43198      towerPi_mem_chain_prefix N _
 43199    have ha : siteOperator P m a ∈ chainLocalAlgebra P {m} :=
 43200      StarAlgebra.subset_adjoin ℂ (chainGenerators P {m}) ⟨m,rfl,a,rfl⟩
 43201    exact chain_locality hd hU ha
 43202  
 43203  theorem finite_site_horizon_tail_fixed (P : SiteProfile) (p : ℝ)
 43204      (hp : ∀ n, P.w n = p) (N m : ℕ) (hm : N < m)
 43205      (σ : Equiv.Perm (Fin (N+1))) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43206      adT (finiteSiteHorizon P p hp N σ) (siteOperator P m a) = siteOperator P m a := by
 43207    change finiteSiteUnitary P N σ * siteOperator P m a * star (finiteSiteUnitary P N σ) = _
 43208    rw [finite_site_unitary_tail_commutes P N m hm σ a, mul_assoc,
 43209      finite_site_unitary_right, mul_one]
 43210  
 43211  theorem finite_site_horizon_swap_left (P : SiteProfile) (p : ℝ)
 43212      (hp : ∀ n, P.w n = p) (N : ℕ) (i j : Fin (N+1))
 43213      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43214      adT (finiteSiteHorizon P p hp N (Equiv.swap i j)) (siteOperator P i.val a) =
 43215        siteOperator P j.val a := by
 43216    rw [finite_site_horizon_site_action, Equiv.swap_apply_left]
 43217  
 43218  theorem finite_site_horizon_swap_right (P : SiteProfile) (p : ℝ)
 43219      (hp : ∀ n, P.w n = p) (N : ℕ) (i j : Fin (N+1))
 43220      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43221      adT (finiteSiteHorizon P p hp N (Equiv.swap i j)) (siteOperator P j.val a) =
 43222        siteOperator P i.val a := by
 43223    rw [finite_site_horizon_site_action, Equiv.swap_apply_right]
 43224  
 43225  theorem finite_site_horizon_stationary_covariance (P : SiteProfile) (p : ℝ)
 43226      (hp : ∀ n, P.w n = p) (hne : p ≠ 1/2) (N : ℕ)
 43227      (σ : Equiv.Perm (Fin (N+1))) :
 43228      ∀ A ∈ theFactorObject P,
 43229        adT (finiteSiteHorizon P p hp N σ) ((stationaryExpectationInput P p hp hne).E A) =
 43230          (stationaryExpectationInput P p hp hne).E (adT (finiteSiteHorizon P p hp N σ) A) :=
 43231    the_lift_fires_on_the_stationary_tower p hp hne (finiteSiteHorizon P p hp N σ)
 43232  
 43233  theorem finite_site_horizon_tracial_covariance (P : SiteProfile)
 43234      (hp : ∀ n, P.w n = 1/2) (N : ℕ) (σ : Equiv.Perm (Fin (N+1))) :
 43235      ∀ A ∈ theFactorObject P,
 43236        adT (finiteSiteHorizon P (1/2) hp N σ) ((tracialExpectationInput P hp).E A) =
 43237          (tracialExpectationInput P hp).E (adT (finiteSiteHorizon P (1/2) hp N σ) A) :=
 43238    the_lift_fires_on_the_tracial_tower hp (finiteSiteHorizon P (1/2) hp N σ)
 43239  
 43240  theorem finite_site_horizon_covariance (P : SiteProfile) (p : ℝ)
 43241      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43242      (I : ExpectationInput P) :
 43243      ∀ A ∈ theFactorObject P,
 43244        adT (finiteSiteHorizon P p hp N σ) (I.E A) =
 43245          I.E (adT (finiteSiteHorizon P p hp N σ) A) :=
 43246    the_lift_on_the_tower I (finiteSiteHorizon P p hp N σ)
 43247  
 43248  /-- Modular conjugation fixes each local diagonal projection individually. -/
 43249  theorem modular_site_projection_fixed (P : SiteProfile) (s : ℝ) (n : ℕ) :
 43250      modularConjugation P s (siteOperator P n (Matrix.single 0 0 1)) =
 43251        siteOperator P n (Matrix.single 0 0 1) := by
 43252    rw [modularConjugation_site]
 43253    congr 1
 43254    ext i j
 43255    fin_cases i <;> fin_cases j <;>
 43256      simp [siteFlow, modularPhase]
 43257  
 43258  theorem different_site_projections (P : SiteProfile) (n m : ℕ) (hnm : n ≠ m) :
 43259      siteOperator P n (Matrix.single 0 0 1) ≠ siteOperator P m (Matrix.single 0 0 1) := by
 43260    intro he
 43261    have hc := siteOperators_commute (P := P) hnm.symm
 43262      (Matrix.single 0 0 1) (Matrix.single 0 1 1)
 43263    rw [← he] at hc
 43264    exact ChatgptAudit.Clock040.region_site_noncommutation n hc
 43265  
 43266  /-- A moved site provides an explicit observable separating this action from every modular time. -/
 43267  theorem finite_site_horizon_nonmodular (P : SiteProfile) (p : ℝ)
 43268      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43269      (n : Fin (N+1)) (hn : σ n ≠ n) (s : ℝ) :
 43270      ∃ A ∈ theFactorObject P,
 43271        adT (finiteSiteHorizon P p hp N σ) A ≠ modularConjugation P s A := by
 43272    refine ⟨siteOperator P n.val (Matrix.single 0 0 1), siteOperator_mem_factor _ _, ?_⟩
 43273    rw [finite_site_horizon_site_action, modular_site_projection_fixed]
 43274    apply different_site_projections P
 43275    intro he
 43276    exact hn (Fin.ext he)
 43277  
 43278  theorem finite_site_horizon_ne_modular_horizon (P : SiteProfile) (p : ℝ)
 43279      (hp : ∀ n, P.w n = p) (N : ℕ) (σ : Equiv.Perm (Fin (N+1)))
 43280      (n : Fin (N+1)) (hn : σ n ≠ n) (s : ℝ) :
 43281      finiteSiteHorizon P p hp N σ ≠ modularHorizon P s := by
 43282    intro he
 43283    obtain ⟨A, _, hA⟩ := finite_site_horizon_nonmodular P p hp N σ n hn s
 43284    apply hA
 43285    rw [he, adT_modularHorizon]
 43286  
 43287  
 43288  /-- Natural-site interface: the finite containing prefix is chosen explicitly as max i j. -/
 43289  def swapHorizon (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n = p) (i j : ℕ) :
 43290      TowerHorizon P :=
 43291    finiteSiteHorizon P p hp (max i j)
 43292      (Equiv.swap ⟨i, Nat.lt_succ_of_le (Nat.le_max_left i j)⟩
 43293        ⟨j, Nat.lt_succ_of_le (Nat.le_max_right i j)⟩)
 43294  
 43295  theorem swap_horizon_left (P : SiteProfile) (p : ℝ)
 43296      (hp : ∀ n, P.w n = p) (i j : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43297      adT (swapHorizon P p hp i j) (siteOperator P i a) = siteOperator P j a :=
 43298    finite_site_horizon_swap_left P p hp (max i j)
 43299      ⟨i, Nat.lt_succ_of_le (Nat.le_max_left i j)⟩
 43300      ⟨j, Nat.lt_succ_of_le (Nat.le_max_right i j)⟩ a
 43301  
 43302  theorem swap_horizon_right (P : SiteProfile) (p : ℝ)
 43303      (hp : ∀ n, P.w n = p) (i j : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 43304      adT (swapHorizon P p hp i j) (siteOperator P j a) = siteOperator P i a :=
 43305    finite_site_horizon_swap_right P p hp (max i j)
 43306      ⟨i, Nat.lt_succ_of_le (Nat.le_max_left i j)⟩
 43307      ⟨j, Nat.lt_succ_of_le (Nat.le_max_right i j)⟩ a
 43308  
 43309  theorem expectation_commutes_with_site_swap (P : SiteProfile) (p : ℝ)
 43310      (hp : ∀ n, P.w n = p) (i j : ℕ) (I : ExpectationInput P) :
 43311      ∀ A ∈ theFactorObject P,
 43312        adT (swapHorizon P p hp i j) (I.E A) =
 43313          I.E (adT (swapHorizon P p hp i j) A) :=
 43314    the_lift_on_the_tower I (swapHorizon P p hp i j)
 43315  
 43316  theorem swap_horizon_nonmodular (P : SiteProfile) (p : ℝ)
 43317      (hp : ∀ n, P.w n = p) (i j : ℕ) (hij : i ≠ j) (s : ℝ) :
 43318      ∃ A ∈ theFactorObject P,
 43319        adT (swapHorizon P p hp i j) A ≠ modularConjugation P s A := by
 43320    refine ⟨siteOperator P i (Matrix.single 0 0 1), siteOperator_mem_factor _ _, ?_⟩
 43321    rw [swap_horizon_left, modular_site_projection_fixed]
 43322    exact different_site_projections P j i hij.symm
 43323  
 43324  #print axioms finiteSiteUnitary
 43325  #print axioms finite_site_unitary_mem
 43326  #print axioms finite_site_unitary_left
 43327  #print axioms finite_site_unitary_right
 43328  #print axioms finite_site_unitary_one
 43329  #print axioms finite_site_unitary_mul
 43330  #print axioms finite_site_unitary_inverse
 43331  #print axioms finite_site_unitary_centralizer
 43332  #print axioms finite_site_unitary_preserves_state
 43333  #print axioms finiteSiteHorizon
 43334  #print axioms finite_site_unitary_site_action
 43335  #print axioms finite_site_horizon_site_action
 43336  #print axioms finite_site_unitary_tail_commutes
 43337  #print axioms finite_site_horizon_tail_fixed
 43338  #print axioms finite_site_horizon_swap_left
 43339  #print axioms finite_site_horizon_swap_right
 43340  #print axioms finite_site_horizon_stationary_covariance
 43341  #print axioms finite_site_horizon_tracial_covariance
 43342  #print axioms finite_site_horizon_covariance
 43343  #print axioms modular_site_projection_fixed
 43344  #print axioms different_site_projections
 43345  #print axioms finite_site_horizon_nonmodular
 43346  #print axioms finite_site_horizon_ne_modular_horizon
 43347  #print axioms swapHorizon
 43348  #print axioms swap_horizon_left
 43349  #print axioms swap_horizon_right
 43350  #print axioms expectation_commutes_with_site_swap
 43351  #print axioms swap_horizon_nonmodular
 43352  
 43353  end
 43354  end ChatgptAudit.Horizons045
 43355  ''',
 43356      "TGLExt/StateClockDichotomy.lean":
 43357  r'''-- ---------------------------------------------------------------------
 43358  -- PEDRA DA BANCADA CHATGPT — ENTREGA_045 (06/09/2026), transposta em 06/09/2026
 43359  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 43360  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 43361  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 43362  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 43363  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 43364  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 43365  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 43366  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 43367  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 43368  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 43369  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 43370  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 43371  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 43372  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 43373  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 43374  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 43375  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 43376  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 43377  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 43378  -- ---------------------------------------------------------------------
 43379  import TGLExt.StateClockMatchingControls
 43380  import TGLExt.StateClockObstruction
 43381  
 43382  set_option autoImplicit false
 43383  set_option maxHeartbeats 1800000
 43384  
 43385  namespace ChatgptAudit.Clock045
 43386  
 43387  open Filter TGLExt ChatgptAudit.Response028 ChatgptAudit.Quartic037
 43388    ChatgptAudit.Clock040 ChatgptAudit.Optical036 ChatgptAudit.Thermal025
 43389    ChatgptAudit.Profile026 ChatgptAudit.Transport027
 43390  open scoped Topology
 43391  
 43392  noncomputable section
 43393  
 43394  /-- An oriented reparametrization of a state curve, with a reference at zero.
 43395  This structure does not assert that the clock is determined by an instantaneous
 43396  state. Its cubic jet is a regularity hypothesis, not a matching conclusion. -/
 43397  structure StateClock where
 43398    time : ℝ → ℝ
 43399    coefficient : ℝ
 43400    origin : time 0 = 0
 43401    normalized : HasDerivAt time 1 0
 43402    cubic_jet : Tendsto (fun t => (time t - t) / t^3)
 43403      (𝓝[≠] 0) (𝓝 coefficient)
 43404  
 43405  theorem cubic_clock_jet_limit (lam : ℝ) :
 43406      Tendsto (fun t => (cubicClock lam t - t) / t^3)
 43407        (𝓝[≠] 0) (𝓝 lam) := by
 43408    have h : Tendsto (fun _ : ℝ => lam) (𝓝[≠] 0) (𝓝 lam) := tendsto_const_nhds
 43409    apply h.congr'
 43410    filter_upwards [quartic_punctured_time_nonzero] with t ht
 43411    dsimp [cubicClock]
 43412    field_simp [ht]
 43413    ring
 43414  
 43415  /-- A nonempty class of normalized clocks, independent of any optical screen. -/
 43416  def cubicStateClock (lam : ℝ) : StateClock where
 43417    time := cubicClock lam
 43418    coefficient := lam
 43419    origin := cubic_clock_zero lam
 43420    normalized := cubic_clock_hasDerivAt_zero lam
 43421    cubic_jet := cubic_clock_jet_limit lam
 43422  
 43423  theorem state_clock_ratio (clock : StateClock) :
 43424      Tendsto (fun t => clock.time t / t) (𝓝[≠] 0) (𝓝 1) :=
 43425    clock_jet_ratio clock.cubic_jet
 43426  
 43427  /-- Positive ratio fixes the local orientation on both punctured branches. -/
 43428  theorem state_clock_positive_ratio (clock : StateClock) :
 43429      ∀ᶠ t : ℝ in 𝓝[≠] 0, 0 < clock.time t / t :=
 43430    (state_clock_ratio clock).eventually (lt_mem_nhds (by norm_num))
 43431  
 43432  /-- Actual entropy and Jacobi-area increments, using the already defined residual. -/
 43433  def FourthOrderMatch (b : SummableAmplitude) (eta sigma : ℝ)
 43434      (g : ℝ → ℝ) : Prop :=
 43435    Tendsto (fun t => actualClockStateAreaDefect b eta sigma g t / t^4)
 43436      (𝓝[≠] 0) (𝓝 0)
 43437  
 43438  theorem two_screen_anisotropies_admissible (b : SummableAmplitude) (eta : ℝ)
 43439      (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43440      |(0 : ℝ)| < quarticMatchedRicci b eta / 2 ∧
 43441        |quarticMatchedRicci b eta / 4| < quarticMatchedRicci b eta / 2 := by
 43442    have hr := quartic_matched_ricci_positive b eta heta hB
 43443    constructor
 43444    · rw [abs_zero]
 43445      linarith
 43446    · rw [abs_of_pos (by positivity)]
 43447      linarith
 43448  
 43449  theorem tidal_quartic_coefficient_gap (b : SummableAmplitude) (eta : ℝ) :
 43450      quarticMatchingCoefficient b eta (quarticMatchedRicci b eta / 4) -
 43451        quarticMatchingCoefficient b eta 0 = eta * (quarticMatchedRicci b eta)^2 / 96 := by
 43452    unfold quarticMatchingCoefficient
 43453    ring
 43454  
 43455  /-- The state contribution cancels for every function g, including clocks without
 43456  continuity or a cubic jet. The optical parameter is the same t in both tests. -/
 43457  theorem common_clock_residual_difference (b : SummableAmplitude) (eta sigma : ℝ)
 43458      (g : ℝ → ℝ) (t : ℝ) :
 43459      actualClockStateAreaDefect b eta sigma g t / t^4 -
 43460        actualClockStateAreaDefect b eta 0 g t / t^4 =
 43461      quarticStateAreaDefect b eta sigma t / t^4 -
 43462        quarticStateAreaDefect b eta 0 t / t^4 := by
 43463    unfold actualClockStateAreaDefect quarticStateAreaDefect
 43464    ring
 43465  
 43466  theorem common_clock_residual_gap_limit (b : SummableAmplitude) (eta : ℝ)
 43467      (g : ℝ → ℝ) (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43468      Tendsto (fun t =>
 43469        actualClockStateAreaDefect b eta (quarticMatchedRicci b eta / 4) g t / t^4 -
 43470          actualClockStateAreaDefect b eta 0 g t / t^4)
 43471        (𝓝[≠] 0) (𝓝 (eta * (quarticMatchedRicci b eta)^2 / 96)) := by
 43472    obtain ⟨hs0, hs1⟩ := two_screen_anisotropies_admissible b eta heta hB
 43473    have h := (quartic_state_area_defect_limit b eta (quarticMatchedRicci b eta / 4)
 43474      (ne_of_gt heta) hs1).sub
 43475        (quartic_state_area_defect_limit b eta 0 (ne_of_gt heta) hs0)
 43476    rw [tidal_quartic_coefficient_gap] at h
 43477    apply h.congr'
 43478    exact Filter.Eventually.of_forall (fun t =>
 43479      (common_clock_residual_difference b eta (quarticMatchedRicci b eta / 4) g t).symm)
 43480  
 43481  /-- Stronger than the cubic-jet obstruction in 040: no regularity of g is needed. -/
 43482  theorem arbitrary_common_clock_pair_incompatible (b : SummableAmplitude) (eta : ℝ)
 43483      (g : ℝ → ℝ) (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43484      ¬ (FourthOrderMatch b eta 0 g ∧
 43485        FourthOrderMatch b eta (quarticMatchedRicci b eta / 4) g) := by
 43486    rintro ⟨h0, h1⟩
 43487    unfold FourthOrderMatch at h0 h1
 43488    have hz : Tendsto (fun t =>
 43489        actualClockStateAreaDefect b eta (quarticMatchedRicci b eta / 4) g t / t^4 -
 43490          actualClockStateAreaDefect b eta 0 g t / t^4)
 43491        (𝓝[≠] 0) (𝓝 0) := by
 43492      simpa only [sub_self] using h1.sub h0
 43493    have he := tendsto_nhds_unique (common_clock_residual_gap_limit b eta g heta hB) hz
 43494    have hr := quartic_matched_ricci_positive b eta heta hB
 43495    have hp : 0 < eta * (quarticMatchedRicci b eta)^2 / 96 := by positivity
 43496    linarith
 43497  
 43498  /-- For each common clock, at least one of the two screens fails fourth-order
 43499  matching. This does not say that each clock fails for every screen. -/
 43500  theorem arbitrary_common_clock_dichotomy (b : SummableAmplitude) (eta : ℝ)
 43501      (g : ℝ → ℝ) (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43502      ¬ FourthOrderMatch b eta 0 g ∨
 43503        ¬ FourthOrderMatch b eta (quarticMatchedRicci b eta / 4) g := by
 43504    classical
 43505    by_cases h0 : FourthOrderMatch b eta 0 g
 43506    · exact Or.inr (fun h1 => arbitrary_common_clock_pair_incompatible b eta g heta hB ⟨h0, h1⟩)
 43507    · exact Or.inl h0
 43508  
 43509  theorem state_clock_dichotomy (b : SummableAmplitude) (eta : ℝ)
 43510      (clock : StateClock) (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43511      ¬ FourthOrderMatch b eta 0 clock.time ∨
 43512        ¬ FourthOrderMatch b eta (quarticMatchedRicci b eta / 4) clock.time :=
 43513    arbitrary_common_clock_dichotomy b eta clock.time heta hB
 43514  
 43515  /-- A rule may read the entire parametrized state history, including a fixed
 43516  reference and orientation. It receives no geometry argument; both screens use
 43517  the very same state history. No regularity of the rule is assumed. -/
 43518  theorem state_history_rule_dichotomy (b : SummableAmplitude) (eta : ℝ)
 43519      (rule : (ℝ → ((TowerHilbert thirdThermalReference →L[ℂ]
 43520        TowerHilbert thirdThermalReference) → ℂ)) → ℝ → ℝ)
 43521      (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43522      ¬ FourthOrderMatch b eta 0 (rule (amplitudeState b)) ∨
 43523        ¬ FourthOrderMatch b eta (quarticMatchedRicci b eta / 4)
 43524          (rule (amplitudeState b)) :=
 43525    arbitrary_common_clock_dichotomy b eta (rule (amplitudeState b)) heta hB
 43526  
 43527  /-- A normalized bilateral clock cannot factor through the instantaneous state
 43528  of the even amplitude curve. Oriented branch/history readings are not excluded. -/
 43529  theorem state_clock_not_instantaneous (b : SummableAmplitude) (clock : StateClock) :
 43530      ¬ ∃ reading : ((TowerHilbert thirdThermalReference →L[ℂ]
 43531        TowerHilbert thirdThermalReference) → ℂ) → ℝ,
 43532        ∀ t : ℝ, clock.time t = reading (amplitudeState b t) := by
 43533    rintro ⟨reading, hreading⟩
 43534    have he : clock.time = (fun t => reading (amplitudeState b t)) := funext hreading
 43535    apply no_normalized_instantaneous_state_clock b reading
 43536    rw [← he]
 43537    exact clock.normalized
 43538  
 43539  /-- Stationary modular evolution does not instantiate a normalized clock for
 43540  the nonconstant amplitude curve. Modular and state-curve parameters stay distinct. -/
 43541  theorem state_clock_not_modular_reparametrization (b : SummableAmplitude) (n : ℕ)
 43542      (hn : 0 < b.value n) (clock : StateClock) (sigma : ℝ → ℝ) :
 43543      ¬ (∀ᶠ t : ℝ in 𝓝 0,
 43544        amplitudeState b (clock.time t) =
 43545          (fun A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference =>
 43546            amplitudeState b 0
 43547              (profileFlowConjugation thirdThermalReference (amplitudeProfile b 0)
 43548                (amplitude_profile_affinity_positive b 0) (sigma t) A))) :=
 43549    no_normalized_modular_reparametrization b n hn clock.time sigma clock.normalized
 43550  
 43551  /-- The residual is the one already paid in 040, now applied to an explicit clock. -/
 43552  theorem state_clock_quartic_residual (b : SummableAmplitude) (eta sigma : ℝ)
 43553      (clock : StateClock) (heta : eta ≠ 0)
 43554      (hs : |sigma| < quarticMatchedRicci b eta / 2) :
 43555      Tendsto (fun t => actualClockStateAreaDefect b eta sigma clock.time t / t^4)
 43556        (𝓝[≠] 0) (𝓝 (quarticMatchingCoefficient b eta sigma -
 43557          2 * clock.coefficient * Real.log 2 * amplitudeMass b)) :=
 43558    actual_clock_state_area_limit b eta sigma clock.coefficient clock.time heta hs clock.cubic_jet
 43559  
 43560  /-- Failure in fourth order does not remove the already matched quadratic limit. -/
 43561  theorem state_clock_preserves_quadratic_matching (b : SummableAmplitude) (eta sigma : ℝ)
 43562      (clock : StateClock) (heta : eta ≠ 0)
 43563      (hs : |sigma| < quarticMatchedRicci b eta / 2) :
 43564      Tendsto (fun t => actualClockStateAreaDefect b eta sigma clock.time t / t^2)
 43565        (𝓝[≠] 0) (𝓝 0) :=
 43566    actual_clock_quadratic_matching b eta sigma clock.coefficient clock.time heta hs clock.cubic_jet
 43567  
 43568  theorem state_clock_matching_iff_coefficient (b : SummableAmplitude) (eta sigma : ℝ)
 43569      (clock : StateClock) (heta : eta ≠ 0) (hB : 0 < amplitudeMass b)
 43570      (hs : |sigma| < quarticMatchedRicci b eta / 2) :
 43571      FourthOrderMatch b eta sigma clock.time ↔
 43572        clock.coefficient = cancellingStateClock b eta sigma := by
 43573    constructor
 43574    · intro hm
 43575      exact actual_clock_matching_requires_coefficient b eta sigma clock.coefficient clock.time
 43576        heta hB hs clock.cubic_jet hm
 43577    · intro he
 43578      have h := state_clock_quartic_residual b eta sigma clock heta hs
 43579      rw [he, cancelling_state_clock_identity b eta sigma hB] at h
 43580      exact h
 43581  
 43582  /-- Separate screen-dependent choices do match; this controls the quantifiers
 43583  and does not select a physical clock from the state. -/
 43584  theorem each_screen_has_a_matching_state_clock (b : SummableAmplitude) (eta sigma : ℝ)
 43585      (heta : eta ≠ 0) (hB : 0 < amplitudeMass b)
 43586      (hs : |sigma| < quarticMatchedRicci b eta / 2) :
 43587      ∃ clock : StateClock, FourthOrderMatch b eta sigma clock.time := by
 43588    refine ⟨cubicStateClock (cancellingStateClock b eta sigma), ?_⟩
 43589    exact (state_clock_matching_iff_coefficient b eta sigma
 43590      (cubicStateClock (cancellingStateClock b eta sigma)) heta hB hs).2 rfl
 43591  
 43592  theorem required_state_clock_gap_positive (b : SummableAmplitude) (eta : ℝ)
 43593      (heta : 0 < eta) (hB : 0 < amplitudeMass b) :
 43594      cancellingStateClock b eta (quarticMatchedRicci b eta / 4) -
 43595          cancellingStateClock b eta 0 = quarticMatchedRicci b eta / 96 ∧
 43596        0 < cancellingStateClock b eta (quarticMatchedRicci b eta / 4) -
 43597          cancellingStateClock b eta 0 := by
 43598    have he := required_clock_tidal_gap b eta (ne_of_gt heta) hB
 43599    refine ⟨he, ?_⟩
 43600    rw [he]
 43601    have hr := quartic_matched_ricci_positive b eta heta hB
 43602    positivity
 43603  
 43604  #print axioms StateClock
 43605  #print axioms cubic_clock_jet_limit
 43606  #print axioms cubicStateClock
 43607  #print axioms state_clock_ratio
 43608  #print axioms state_clock_positive_ratio
 43609  #print axioms FourthOrderMatch
 43610  #print axioms two_screen_anisotropies_admissible
 43611  #print axioms tidal_quartic_coefficient_gap
 43612  #print axioms common_clock_residual_difference
 43613  #print axioms common_clock_residual_gap_limit
 43614  #print axioms arbitrary_common_clock_pair_incompatible
 43615  #print axioms arbitrary_common_clock_dichotomy
 43616  #print axioms state_clock_dichotomy
 43617  #print axioms state_history_rule_dichotomy
 43618  #print axioms state_clock_not_instantaneous
 43619  #print axioms state_clock_not_modular_reparametrization
 43620  #print axioms state_clock_quartic_residual
 43621  #print axioms state_clock_preserves_quadratic_matching
 43622  #print axioms state_clock_matching_iff_coefficient
 43623  #print axioms each_screen_has_a_matching_state_clock
 43624  #print axioms required_state_clock_gap_positive
 43625  
 43626  end
 43627  end ChatgptAudit.Clock045
 43628  ''',
 43629      "TGLExt/HorizonAreaScale.lean":
 43630  r'''-- ---------------------------------------------------------------------
 43631  -- PEDRA DA BANCADA CHATGPT — ENTREGA_045 (06/09/2026), transposta em 06/09/2026
 43632  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 43633  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 43634  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 43635  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 43636  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 43637  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 43638  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 43639  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 43640  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 43641  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 43642  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 43643  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 43644  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 43645  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 43646  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 43647  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 43648  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 43649  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 43650  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 43651  -- ---------------------------------------------------------------------
 43652  import TGLExt.AngularScreenMetric
 43653  
 43654  set_option autoImplicit false
 43655  set_option maxHeartbeats 1200000
 43656  
 43657  namespace ChatgptAudit.Area045
 43658  open Matrix TGLExt ChatgptAudit ChatgptAudit.Angular034 ChatgptAudit.Thermal025
 43659  noncomputable section
 43660  
 43661  variable {E H : Type*}
 43662  variable [instAddCommGroupE : AddCommGroup E] [instModuleE : Module ℝ E]
 43663  
 43664  /-- Invariance under an explicitly supplied family of linear operators.
 43665  No action of a tower horizon on a physical screen is postulated. -/
 43666  def FormInvariant (rho : H → E →ₗ[ℝ] E) (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) : Prop :=
 43667    ∀ g v w, h (rho g v) (rho g w)=h v w
 43668  
 43669  def FormSymmetric (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) : Prop :=
 43670    ∀ v w, h v w=h w v
 43671  
 43672  def FormPositive (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) : Prop :=
 43673    ∀ v, v≠0 → 0<h v v
 43674  
 43675  def formGram (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (v w : E) : ScreenMatrix :=
 43676    !![h v v,h v w;h w v,h w w]
 43677  
 43678  /-- Area density evaluated on a fixed ordered pair of vectors. -/
 43679  def formArea (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (v w : E) : ℝ :=
 43680    screenArea (formGram h v w)
 43681  
 43682  theorem form_invariant_scale (rho : H → E →ₗ[ℝ] E)
 43683      (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hinv : FormInvariant rho h) (alpha : ℝ) :
 43684      FormInvariant rho (alpha • h) := by
 43685    intro g v w
 43686    change alpha*h (rho g v) (rho g w)=alpha*h v w
 43687    rw [hinv g v w]
 43688  
 43689  theorem form_symmetric_scale (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43690      (hsym : FormSymmetric h) (alpha : ℝ) :
 43691      FormSymmetric (alpha • h) := by
 43692    intro v w
 43693    change alpha*h v w=alpha*h w v
 43694    rw [hsym v w]
 43695  
 43696  theorem form_positive_scale (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43697      (hpos : FormPositive h) (alpha : ℝ) (halpha : 0<alpha) :
 43698      FormPositive (alpha • h) := by
 43699    intro v hv
 43700    change 0<alpha*h v v
 43701    exact mul_pos halpha (hpos v hv)
 43702  
 43703  theorem form_gram_invariant (rho : H → E →ₗ[ℝ] E)
 43704      (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hinv : FormInvariant rho h)
 43705      (g : H) (v w : E) :
 43706      formGram h (rho g v) (rho g w)=formGram h v w := by
 43707    simp only [formGram,hinv g]
 43708  
 43709  theorem form_area_invariant (rho : H → E →ₗ[ℝ] E)
 43710      (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hinv : FormInvariant rho h)
 43711      (g : H) (v w : E) :
 43712      formArea h (rho g v) (rho g w)=formArea h v w := by
 43713    simp only [formArea,form_gram_invariant rho h hinv]
 43714  
 43715  theorem form_gram_scale (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43716      (v w : E) (alpha : ℝ) :
 43717      formGram (alpha • h) v w=alpha • formGram h v w := by
 43718    ext i j
 43719    fin_cases i <;> fin_cases j <;> simp [formGram]
 43720  
 43721  theorem screen_determinant_scale (G : ScreenMatrix) (alpha : ℝ) :
 43722      (alpha • G).det=alpha^2*G.det := by
 43723    simp only [Matrix.det_fin_two,Matrix.smul_apply,smul_eq_mul]
 43724    ring
 43725  
 43726  theorem screen_area_scale (G : ScreenMatrix) (alpha : ℝ) (halpha : 0≤alpha) :
 43727      screenArea (alpha • G)=alpha*screenArea G := by
 43728    simp only [screenArea,screen_determinant_scale,Real.sqrt_mul (sq_nonneg alpha),
 43729      Real.sqrt_sq_eq_abs,abs_of_nonneg halpha]
 43730  
 43731  theorem form_determinant_scale (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43732      (v w : E) (alpha : ℝ) :
 43733      (formGram (alpha • h) v w).det=alpha^2*(formGram h v w).det := by
 43734    rw [form_gram_scale,screen_determinant_scale]
 43735  
 43736  theorem form_area_scale (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43737      (v w : E) (alpha : ℝ) (halpha : 0≤alpha) :
 43738      formArea (alpha • h) v w=alpha*formArea h v w := by
 43739    simp only [formArea,form_gram_scale,screen_area_scale _ alpha halpha]
 43740  
 43741  theorem form_area_positive (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43742      (v w : E) (hdet : 0<(formGram h v w).det) :
 43743      0<formArea h v w :=
 43744    screen_area_positive _ hdet
 43745  
 43746  theorem scaled_form_areas_distinct (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43747      (v w : E) (alpha beta : ℝ) (halpha : 0<alpha) (hbeta : 0<beta)
 43748      (hne : alpha≠beta) (hdet : 0<(formGram h v w).det) :
 43749      formArea (alpha • h) v w≠formArea (beta • h) v w := by
 43750    rw [form_area_scale h v w alpha halpha.le,form_area_scale h v w beta hbeta.le]
 43751    intro he
 43752    exact hne (mul_right_cancel₀ (ne_of_gt (form_area_positive h v w hdet)) he)
 43753  
 43754  theorem scaled_forms_distinct (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
 43755      (v w : E) (alpha beta : ℝ) (halpha : 0<alpha) (hbeta : 0<beta)
 43756      (hne : alpha≠beta) (hdet : 0<(formGram h v w).det) :
 43757      alpha • h≠beta • h := by
 43758    intro he
 43759    apply scaled_form_areas_distinct h v w alpha beta halpha hbeta hne hdet
 43760    rw [he]
 43761  
 43762  /-- For the same operator family and the same vectors, covariance, symmetry and
 43763  strict positivity permit a second form with a different area. -/
 43764  theorem invariant_positive_area_nonunique (rho : H → E →ₗ[ℝ] E)
 43765      (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hinv : FormInvariant rho h)
 43766      (hsym : FormSymmetric h) (hpos : FormPositive h)
 43767      (v w : E) (hdet : 0<(formGram h v w).det) :
 43768      ∃ k : E →ₗ[ℝ] E →ₗ[ℝ] ℝ,
 43769        FormInvariant rho k ∧ FormSymmetric k ∧ FormPositive k ∧
 43770          formArea h v w≠formArea k v w := by
 43771    refine ⟨(2:ℝ) • h,form_invariant_scale rho h hinv 2,
 43772      form_symmetric_scale h hsym 2,form_positive_scale h hpos 2 (by norm_num),?_⟩
 43773    simpa only [one_smul] using scaled_form_areas_distinct h v w 1 2
 43774      (by norm_num) (by norm_num) (by norm_num) hdet
 43775  
 43776  /-- Covariance alone cannot select a common area value across its positive symmetric
 43777  forms. An additional normalization is absent from the stated selection criterion.
 43778  The supplied operators are not identified here with physical screen transformations. -/
 43779  theorem invariance_does_not_fix_area (rho : H → E →ₗ[ℝ] E)
 43780      (h : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (hinv : FormInvariant rho h)
 43781      (hsym : FormSymmetric h) (hpos : FormPositive h)
 43782      (v w : E) (hdet : 0<(formGram h v w).det) :
 43783      ¬ ∃ area : ℝ, ∀ k : E →ₗ[ℝ] E →ₗ[ℝ] ℝ,
 43784        FormInvariant rho k → FormSymmetric k → FormPositive k →
 43785          formArea k v w=area := by
 43786    rintro ⟨area,harea⟩
 43787    obtain ⟨k,hki,hks,hkp,hne⟩ :=
 43788      invariant_positive_area_nonunique rho h hinv hsym hpos v w hdet
 43789    exact hne ((harea h hinv hsym hpos).trans (harea k hki hks hkp).symm)
 43790  
 43791  /-- Direct homogeneity of the existing stage034 Gram area; no spacetime or horizon
 43792  action on this protocol is inferred. -/
 43793  theorem scaled_reference_angular_area (alpha : ℝ) (halpha : 0≤alpha) :
 43794      screenArea (alpha • angularScreenGram thirdThermalReference 0 1)=alpha*(2/9) := by
 43795    rw [screen_area_scale _ alpha halpha]
 43796    change alpha*angularScreenArea thirdThermalReference 0 1=alpha*(2/9)
 43797    rw [reference_angular_screen_area]
 43798  
 43799  theorem reference_angular_scales_distinct (alpha beta : ℝ)
 43800      (halpha : 0<alpha) (hbeta : 0<beta) (hne : alpha≠beta) :
 43801      screenArea (alpha • angularScreenGram thirdThermalReference 0 1)≠
 43802        screenArea (beta • angularScreenGram thirdThermalReference 0 1) := by
 43803    rw [scaled_reference_angular_area alpha halpha.le,
 43804      scaled_reference_angular_area beta hbeta.le]
 43805    intro he
 43806    apply hne
 43807    linarith
 43808  
 43809  #print axioms FormInvariant
 43810  #print axioms FormSymmetric
 43811  #print axioms FormPositive
 43812  #print axioms formGram
 43813  #print axioms formArea
 43814  #print axioms form_invariant_scale
 43815  #print axioms form_symmetric_scale
 43816  #print axioms form_positive_scale
 43817  #print axioms form_gram_invariant
 43818  #print axioms form_area_invariant
 43819  #print axioms form_gram_scale
 43820  #print axioms screen_determinant_scale
 43821  #print axioms screen_area_scale
 43822  #print axioms form_determinant_scale
 43823  #print axioms form_area_scale
 43824  #print axioms form_area_positive
 43825  #print axioms scaled_form_areas_distinct
 43826  #print axioms scaled_forms_distinct
 43827  #print axioms invariant_positive_area_nonunique
 43828  #print axioms invariance_does_not_fix_area
 43829  #print axioms scaled_reference_angular_area
 43830  #print axioms reference_angular_scales_distinct
 43831  end
 43832  end ChatgptAudit.Area045
 43833  ''',
 43834      # ===== v329: PEDRAS DA GERENCIA (Claude, 06/09/2026) — 2 pedras =====
 43835      # O LEVANTAMENTO DO LEMA 3 DISPARA: `the_lift_on_the_tower` (v308) tinha o contrato da esperanca como
 43836      # HIPOTESE; com os habitantes CONSTRUIDOS pela bancada (periodico v317, estacionario, tracial v316) a
 43837      # covariancia Ad(h) o E = E o Ad(h) e TEOREMA para todo horizonte omega-invariante; unicidade + covariancia;
 43838      # o funcional de resposta E o K transporta covariante (a forma do G_munu global condicional, na torre).
 43839      # E O PRIMEIRO HORIZONTE NAO TRIVIAL: Delta^{it} e um TowerHorizon (unitario, normaliza M, preserva omega)
 43840      # => a esperanca de Takesaki comuta com o fluxo modular: E(sigma_t A) = sigma_t(E A). Composicao pura de
 43841      # teoremas do kernel; nenhum axioma novo. [OPEN]: horizontes nao modulares concretos (trocas de sitios);
 43842      # perfil aperiodico. Compilacao independente: 2/2, trio, 0 sorryAx. NAO move gate.
 43843      "TGLExt/TheLiftFiresOnThePeriodicTower.lean":
 43844  r'''-- ---------------------------------------------------------------------
 43845  -- PEDRA DA GERENCIA (Claude, sessao d554e796) — 06/09/2026 — v329
 43846  -- O LEVANTAMENTO DISPARA NA TORRE PERIODICA: a implicacao do Lema 3 no continuo
 43847  -- (`the_lift_on_the_tower`, v308: contrato da esperanca + horizonte omega-invariante
 43848  -- ⟹ esperanca COVARIANTE sobre M) ganha ANTECEDENTE CONSTRUIDO — o habitante
 43849  -- `periodicExpectationInput` da bancada (ENTREGA_007, v317) para todo perfil com
 43850  -- periodo comum, e `stationaryExpectationInput` para perfil constante nao tracial;
 43851  -- e o habitante tracial `tracialExpectationInput` (ENTREGA_006, v316) em w = 1/2.
 43852  -- Composicao PURA de teoremas ja no kernel: nenhum axioma novo, nenhuma hipotese
 43853  -- nova. O que fica de hipotese e SO o horizonte omega-invariante (o juramento
 43854  -- constitutivo do operador, 20/07/2026, tipado como `TowerHorizon`) e a
 43855  -- periodicidade do perfil (a esperanca APERIODICA segue [OPEN]).
 43856  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED.
 43857  -- ---------------------------------------------------------------------
 43858  import TGLExt.PeriodicCentralizerExpectation
 43859  import TGLExt.TracialCentralizerExpectation
 43860  import TGLExt.TheOathOnTheTower
 43861  
 43862  set_option autoImplicit false
 43863  set_option maxHeartbeats 400000
 43864  namespace TGLExt
 43865  open ChatgptAudit
 43866  noncomputable section
 43867  variable {P : SiteProfile}
 43868  
````
