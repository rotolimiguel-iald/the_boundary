<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 55 de 484 · reading edition, part 55 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 69.362 a 70.656 do um.py; bytes [3908467, 3979365) da fonte (o original exato desta faixa: `curl -L -r 3908467-3979364 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0054.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0056.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0055.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 69362  theorem expanding_velocity_smooth : SmoothVectorOn univ expandingNullVelocity := by
 69363    intro a
 69364    change ContDiffOn ℝ ∞ (fun x : Coordinate4 => Real.exp (-2*x 0)*horizonControlDirection a) univ
 69365    fun_prop
 69366  
 69367  theorem expanding_metric_smooth : SmoothMatrixOn univ controlConformalMetric := by
 69368    intro a b
 69369    change ContDiffOn ℝ ∞ (fun x : Coordinate4 => Real.exp (2*x 0)*eta4 a b) univ
 69370    fun_prop
 69371  
 69372  theorem expanding_connection_smooth : SmoothConnectionOn univ controlConformalConnection := by
 69373    intro i a b
 69374    exact contDiffOn_const
 69375  
 69376  theorem expanding_metric_symmetric (x : Coordinate4) :
 69377      (controlConformalMetric x)ᵀ=controlConformalMetric x := by
 69378    simp [controlConformalMetric,eta4,Matrix.transpose_smul]
 69379  
 69380  theorem expanding_metric_inverse (x : Coordinate4) :
 69381      controlConformalInverse x*controlConformalMetric x=1 := by
 69382    have hf : controlConformalFactor x≠0 := Real.exp_ne_zero _
 69383    ext a b
 69384    fin_cases a <;> fin_cases b <;>
 69385      norm_num [controlConformalInverse,controlConformalMetric,eta4,Matrix.mul_apply,
 69386        Fin.sum_univ_four,Matrix.diagonal_apply,Fin.isValue,Matrix.cons_val_two,Matrix.cons_val_three] <;> field_simp [hf]
 69387  
 69388  theorem expanding_connection_compatible :
 69389      MetricCompatibleOn univ controlConformalMetric controlConformalConnection := by
 69390    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection :=
 69391      funext control_conformal_levi_civita
 69392    rw [← he]
 69393    exact levi_civita_field_metric_compatible univ isOpen_univ
 69394      controlConformalMetric controlConformalInverse (fun x _ => expanding_metric_symmetric x)
 69395      (fun x _ => expanding_metric_inverse x)
 69396      (fun x _ => mul_eq_one_comm.mp (expanding_metric_inverse x))
 69397  
 69398  def expandingInitialFrame :
 69399      Screen013.NormalizedNullFrame (controlConformalMetric 0) (expandingNullVelocity 0) := by
 69400    have hg0 : controlConformalMetric 0=eta4 := by
 69401      simp [controlConformalMetric,controlConformalFactor]
 69402    have hv0 : expandingNullVelocity 0=horizonControlDirection := by
 69403      simp [expandingNullVelocity,expandingFactor]
 69404    rw [hg0,hv0]
 69405    refine {
 69406      frame := ChatgptAudit.flatNullFrame
 69407      inverse := flatNullInverse
 69408      right_inverse := flat_null_inverse
 69409      gram := flat_null_gram
 69410      first_column := ?_ }
 69411    intro a
 69412    fin_cases a <;> rfl
 69413  
 69414  theorem expanding_screen_nonconstant :
 69415      ∃ curve : ℝ → Coordinate4, curve 0=0 ∧
 69416        ∃ S : GeometricScreenAlong controlConformalMetric controlConformalConnection expandingNullVelocity curve,
 69417          inducedArea controlConformalMetric curve S.vectors 0=1 ∧
 69418          HasDerivAt (inducedArea controlConformalMetric curve S.vectors) 2 0 ∧
 69419          ¬ (∀ᶠ t in 𝓝 (0:ℝ), inducedArea controlConformalMetric curve S.vectors t=1) := by
 69420    let F := expandingInitialFrame
 69421    let P := localFrameFlow univ isOpen_univ expandingNullVelocity
 69422      (transportGenerator controlConformalConnection expandingNullVelocity) expanding_velocity_smooth
 69423      (transport_generator_smooth univ isOpen_univ controlConformalConnection expandingNullVelocity
 69424        expanding_connection_smooth expanding_velocity_smooth) 0 (mem_univ _) F.frame
 69425    let S := geometricScreenFromFlow univ isOpen_univ controlConformalMetric controlConformalConnection
 69426      expandingNullVelocity expanding_connection_compatible (fun x _ => expanding_metric_symmetric x)
 69427      expanding_metric_smooth expanding_velocity_smooth (fun x _ => expanding_velocity_null x)
 69428      (fun x _ => expanding_velocity_geodesic x) 0 (mem_univ _) F P
 69429    have hd := flow_screen_area_derivative_zero univ isOpen_univ controlConformalMetric controlConformalConnection
 69430      expandingNullVelocity expanding_connection_compatible (fun x _ => expanding_metric_symmetric x)
 69431      expanding_metric_smooth expanding_velocity_smooth (fun x _ => expanding_velocity_null x)
 69432      (fun x _ => expanding_velocity_geodesic x) 0 (mem_univ _) F P
 69433    rw [expanding_velocity_expansion] at hd
 69434    norm_num [expandingFactor] at hd
 69435    have hder : HasDerivAt (inducedArea controlConformalMetric P.curve S.vectors) 2 0 := hd
 69436    have hinit : inducedArea controlConformalMetric P.curve S.vectors 0=1 := by
 69437      change screenArea (screenGram (controlConformalMetric (P.curve 0))
 69438        (screenColumns (P.frame 0)))=1
 69439      rw [P.curve_zero,P.frame_zero,Screen013.normalized_frame_screen_gram,
 69440        Screen013.negative_identity_screen_area]
 69441    refine ⟨P.curve,P.curve_zero,S,hinit,hder,?_⟩
 69442    intro hconst
 69443    have hz : HasDerivAt (inducedArea controlConformalMetric P.curve S.vectors) 0 0 :=
 69444      (hasDerivAt_const 0 (1:ℝ)).congr_of_eventuallyEq hconst
 69445    have hbad := hder.unique hz
 69446    norm_num at hbad
 69447  
 69448  theorem expanding_background_curvature :
 69449      coordinateCurvature controlConformalConnection (0:Coordinate4) 1 2 1 2=1 := by
 69450    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection :=
 69451      funext control_conformal_levi_civita
 69452    rw [← he]
 69453    exact control_conformal_curvature_nonzero 0
 69454  
 69455  #print axioms zero_generator_frames_constant
 69456  #print axioms flat_frame_flow_control
 69457  #print axioms expanding_factor_partial
 69458  #print axioms expanding_velocity_partial
 69459  #print axioms expanding_velocity_gradient
 69460  #print axioms expanding_velocity_null
 69461  #print axioms expanding_velocity_geodesic
 69462  #print axioms expanding_velocity_expansion
 69463  #print axioms expanding_velocity_smooth
 69464  #print axioms expanding_metric_smooth
 69465  #print axioms expanding_connection_smooth
 69466  #print axioms expanding_metric_symmetric
 69467  #print axioms expanding_metric_inverse
 69468  #print axioms expanding_connection_compatible
 69469  #print axioms expandingInitialFrame
 69470  #print axioms expanding_screen_nonconstant
 69471  #print axioms expanding_background_curvature
 69472  end
 69473  end ChatgptAudit.Screen014
 69474  ''',
 69475      "TGLExt/TransportedScreenExistence.lean":
 69476  r'''-- ---------------------------------------------------------------------
 69477  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 69478  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 69479  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 69480  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 69481  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 69482  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 69483  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 69484  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 69485  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 69486  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 69487  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 69488  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 69489  -- ---------------------------------------------------------------------
 69490  import TGLExt.ScreenPairTransport
 69491  import TGLExt.ScreenFrameCompletion
 69492  
 69493  set_option autoImplicit false
 69494  set_option maxHeartbeats 5000000
 69495  namespace ChatgptAudit.Screen014
 69496  open Matrix Filter Topology Set
 69497  open scoped Matrix.Norms.Elementwise
 69498  noncomputable section
 69499  
 69500  def frameWithVelocity (v : Coordinate4) (F : Tensor4) : Tensor4 :=
 69501    fun a => ![v a,F a 1,F a 2,F a 3]
 69502  
 69503  theorem velocity_frame_first (v : Coordinate4) (F : Tensor4) :
 69504      ∀ a, frameWithVelocity v F a 0=v a := fun _ => rfl
 69505  
 69506  theorem velocity_frame_screen (v : Coordinate4) (F : Tensor4) :
 69507      screenColumns (frameWithVelocity v F)=screenColumns F := by
 69508    ext a i
 69509    fin_cases i <;> rfl
 69510  
 69511  theorem screen_gram_symmetric (g : Tensor4) (hg : gᵀ=g) (S : ScreenVectors) :
 69512      (screenGram g S)ᵀ=screenGram g S := by
 69513    simp only [screenGram,Matrix.transpose_mul,Matrix.transpose_transpose,hg,Matrix.mul_assoc]
 69514  
 69515  theorem screen_gram_continuous_components (g : ℝ → Tensor4) (S : ℝ → ScreenVectors) (t : ℝ)
 69516      (hg : ∀ a b, ContinuousAt (fun s => g s a b) t)
 69517      (hS : ∀ a i, ContinuousAt (fun s => S s a i) t) :
 69518      ∀ i j, ContinuousAt (fun s => screenGram (g s) (S s) i j) t := by
 69519    have hcol (i : Fin 4) (a : Fin 2) :
 69520        ContinuousAt (fun s => ((S s)ᵀ*g s) a i) t := by
 69521      simp only [Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four]
 69522      exact ((((hS 0 a).mul (hg 0 i)).add ((hS 1 a).mul (hg 1 i))).add
 69523        ((hS 2 a).mul (hg 2 i))).add ((hS 3 a).mul (hg 3 i))
 69524    intro a b
 69525    change ContinuousAt (fun s => ∑ i, ((S s)ᵀ*g s) a i*S s i b) t
 69526    simp only [Fin.sum_univ_four]
 69527    exact ((((hcol 0 a).mul (hS 0 b)).add ((hcol 1 a).mul (hS 1 b))).add
 69528      ((hcol 2 a).mul (hS 2 b))).add ((hcol 3 a).mul (hS 3 b))
 69529  
 69530  theorem normalized_initial_pair (g : Tensor4) (v : Coordinate4)
 69531      (F : Screen013.NormalizedNullFrame g v) (j : Fin 4) :
 69532      tensorPair g v (fun a => F.frame a j)=(nullScreenGram (-1)) 0 j := by
 69533    have h := congrArg (fun M : Tensor4 => M 0 j) F.gram
 69534    rw [frame_pair_entry] at h
 69535    have hv : (fun a => F.frame a 0)=v := funext F.first_column
 69536    rwa [hv] at h
 69537  
 69538  theorem flow_raw_gram_row (U : Set Coordinate4) (hU : IsOpen U)
 69539      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69540      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ y∈U, (g y)ᵀ=g y)
 69541      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69542      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 69543      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69544      (x : Coordinate4) (F : Screen013.NormalizedNullFrame (g x) (V x))
 69545      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F.frame)
 69546      (t : ℝ) (ht : t∈Ioo (-P.radius) P.radius) :
 69547      ∀ j, ((frameWithVelocity (V (P.curve t)) (P.frame t))ᵀ*g (P.curve t)*
 69548        frameWithVelocity (V (P.curve t)) (P.frame t)) 0 j=(nullScreenGram (-1)) 0 j := by
 69549    have hp (j : Fin 4) := (frame_flow_pair_preserved U hU g Gamma V hm hgs hg hV hn hgeo
 69550      x F.frame P j t ht).trans (normalized_initial_pair (g x) (V x) F j)
 69551    intro j
 69552    rw [frame_pair_entry]
 69553    fin_cases j
 69554    · change tensorQuad (g (P.curve t)) (V (P.curve t))=0
 69555      exact hn _ (P.curve_mem t ht)
 69556    · exact hp 1
 69557    · exact hp 2
 69558    · exact hp 3
 69559  
 69560  def flowScreenCertificate (U : Set Coordinate4) (hU : IsOpen U)
 69561      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69562      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ y∈U, (g y)ᵀ=g y)
 69563      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69564      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 69565      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69566      (x : Coordinate4) (F : Screen013.NormalizedNullFrame (g x) (V x))
 69567      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F.frame)
 69568      (t : ℝ) (ht : t∈Ioo (-P.radius) P.radius)
 69569      (hnegative : screenGram (g (P.curve t)) (screenColumns (P.frame t)) 0 0 < 0)
 69570      (hdet : 0 < (screenGram (g (P.curve t)) (screenColumns (P.frame t))).det) :
 69571      NullScreenAt (g (P.curve t)) (covariantVectorGradient Gamma V (P.curve t))
 69572        (V (P.curve t)) (screenColumns (P.frame t)) := by
 69573    let Ft := frameWithVelocity (V (P.curve t)) (P.frame t)
 69574    let G := Ftᵀ*g (P.curve t)*Ft
 69575    let h := screenGram (g (P.curve t)) (screenColumns (P.frame t))
 69576    have hGt : Gᵀ=G := by
 69577      simp only [G,Matrix.transpose_mul,Matrix.transpose_transpose,hgs _ (P.curve_mem t ht),Matrix.mul_assoc]
 69578    have hh : screenBlock G=h := by
 69579      change screenBlock (Ftᵀ*g (P.curve t)*Ft)=h
 69580      rw [← screen_gram_in_frame,velocity_frame_screen]
 69581    have hr := flow_raw_gram_row U hU g Gamma V hm hgs hg hV hn hgeo x F P t ht
 69582    have hshape : G=rawScreenGram (G 1 1) (G 1 2) (G 1 3) h := by
 69583      rw [← hh]
 69584      exact raw_gram_shape G hGt (hr 0) (hr 1) (hr 2) (hr 3)
 69585    have hs : hᵀ=h := screen_gram_symmetric _ (hgs _ (P.curve_mem t ht)) _
 69586    have hcert := completedNullScreen (g (P.curve t)) (covariantVectorGradient Gamma V (P.curve t))
 69587      (V (P.curve t)) Ft (G 1 1) (G 1 2) (G 1 3) h hs hshape
 69588      (velocity_frame_first _ _) hnegative hdet
 69589      (null_field_direction_pairing U hU g Gamma V hm (P.curve t) (P.curve_mem t ht)
 69590        (hgs _ (P.curve_mem t ht))
 69591        (smooth_matrix_differentiableAt U hU g hg _ (P.curve_mem t ht))
 69592        (smooth_vector_differentiableAt U hU V hV _ (P.curve_mem t ht)) hn)
 69593    rw [velocity_frame_screen] at hcert
 69594    exact hcert
 69595  
 69596  theorem flow_screen_positive_near_zero (U : Set Coordinate4) (hU : IsOpen U)
 69597      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69598      (hg : SmoothMatrixOn U g) (x : Coordinate4) (hx : x∈U)
 69599      (F : Screen013.NormalizedNullFrame (g x) (V x))
 69600      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F.frame) :
 69601      ∀ᶠ t in 𝓝 (0:ℝ),
 69602        screenGram (g (P.curve t)) (screenColumns (P.frame t)) 0 0 < 0 ∧
 69603        0 < (screenGram (g (P.curve t)) (screenColumns (P.frame t))).det := by
 69604    have hc := local_frame_flow_continuous_zero U V _ x F.frame P
 69605    have hg' (a b : Fin 4) : ContinuousAt (fun s => g (P.curve s) a b) 0 := by
 69606      have hga : ContinuousAt (fun y => g y a b) (P.curve 0) := by
 69607        rw [P.curve_zero]
 69608        exact (smooth_matrix_differentiableAt U hU g hg x hx a b).continuousAt
 69609      exact hga.comp hc.1
 69610    have hs (a : Fin 4) (i : Fin 2) :
 69611        ContinuousAt (fun s => screenColumns (P.frame s) a i) 0 := hc.2 a (screenIndex i)
 69612    have hh := screen_gram_continuous_components (fun s => g (P.curve s))
 69613      (fun s => screenColumns (P.frame s)) 0 hg' hs
 69614    have hinit : screenGram (g (P.curve 0)) (screenColumns (P.frame 0))=-1 := by
 69615      rw [P.curve_zero,P.frame_zero,Screen013.normalized_frame_screen_gram]
 69616    have hd : ContinuousAt (fun s => (screenGram (g (P.curve s)) (screenColumns (P.frame s))).det) 0 := by
 69617      simp only [Matrix.det_fin_two]
 69618      exact ((hh 0 0).mul (hh 1 1)).sub ((hh 0 1).mul (hh 1 0))
 69619    have hneg := (hh 0 0).eventually (isOpen_Iio.mem_nhds
 69620      (show screenGram (g (P.curve 0)) (screenColumns (P.frame 0)) 0 0 < 0 by rw [hinit]; norm_num))
 69621    have hpos := hd.eventually (isOpen_Ioi.mem_nhds
 69622      (show 0 < (screenGram (g (P.curve 0)) (screenColumns (P.frame 0))).det by
 69623        rw [hinit]; norm_num [Matrix.det_fin_two]))
 69624    filter_upwards [hneg,hpos] with t ht hp
 69625    exact ⟨ht,hp⟩
 69626  
 69627  def geometricScreenFromFlow (U : Set Coordinate4) (hU : IsOpen U)
 69628      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69629      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ y∈U, (g y)ᵀ=g y)
 69630      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69631      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 69632      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69633      (x : Coordinate4) (hx : x∈U) (F : Screen013.NormalizedNullFrame (g x) (V x))
 69634      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F.frame) :
 69635      GeometricScreenAlong g Gamma V P.curve := by
 69636    have hi0 : ∀ᶠ t in 𝓝 (0:ℝ), t∈Ioo (-P.radius) P.radius :=
 69637      Ioo_mem_nhds (neg_neg_of_pos P.radius_positive) P.radius_positive
 69638    have hi := hi0.filter_mono (nhdsWithin_le_nhds (s := Iio (0:ℝ)))
 69639    have hp := (flow_screen_positive_near_zero U hU g Gamma V hg x hx F P).filter_mono (nhdsWithin_le_nhds (s := Iio (0:ℝ)))
 69640    refine {
 69641      vectors := fun t => screenColumns (P.frame t)
 69642      continuous_zero := fun a i => (local_frame_flow_continuous_zero U V _ x F.frame P).2 a (screenIndex i)
 69643      curve_tangent := ?_
 69644      frames := ?_
 69645      transport := ?_ }
 69646    · filter_upwards [hi] with t ht
 69647      exact P.tangent t ht
 69648    · filter_upwards [hi,hp] with t ht hpos
 69649      exact ⟨flowScreenCertificate U hU g Gamma V hm hgs hg hV hn hgeo x F P t ht hpos.1 hpos.2⟩
 69650    · filter_upwards [hi] with t ht
 69651      intro a i
 69652      exact P.transport t ht a (screenIndex i)
 69653  
 69654  theorem flow_screen_area_derivative_zero (U : Set Coordinate4) (hU : IsOpen U)
 69655      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69656      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ y∈U, (g y)ᵀ=g y)
 69657      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69658      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 69659      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69660      (x : Coordinate4) (_hx : x∈U) (F : Screen013.NormalizedNullFrame (g x) (V x))
 69661      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F.frame) :
 69662      HasDerivAt (inducedArea g P.curve (fun t => screenColumns (P.frame t)))
 69663        (vectorExpansion Gamma V x) 0 := by
 69664    have h0 : (0:ℝ)∈Ioo (-P.radius) P.radius :=
 69665      ⟨neg_neg_of_pos P.radius_positive,P.radius_positive⟩
 69666    have hinit : screenGram (g (P.curve 0)) (screenColumns (P.frame 0))=-1 := by
 69667      rw [P.curve_zero,P.frame_zero,Screen013.normalized_frame_screen_gram]
 69668    have hn0 : screenGram (g (P.curve 0)) (screenColumns (P.frame 0)) 0 0 < 0 := by
 69669      rw [hinit]; norm_num
 69670    have hd0 : 0 < (screenGram (g (P.curve 0)) (screenColumns (P.frame 0))).det := by
 69671      rw [hinit]; norm_num [Matrix.det_fin_two]
 69672    have Fc := flowScreenCertificate U hU g Gamma V hm hgs hg hV hn hgeo x F P 0 h0 hn0 hd0
 69673    have hk := null_screen_geodesic_column _ _ _ _ Fc (hgeo (P.curve_mem 0 h0))
 69674    have htr : HasMatrixDerivAt (fun t => screenColumns (P.frame t))
 69675        ((covariantVectorGradient Gamma V (P.curve 0)-connectionAlong Gamma (P.curve 0) (V (P.curve 0)))*
 69676          screenColumns (P.frame 0)) 0 := fun a i => P.transport 0 h0 a (screenIndex i)
 69677    have hd := coordinate_screen_area_derivative U g Gamma V hm (P.curve 0) (P.curve_mem 0 h0)
 69678      (smooth_matrix_differentiableAt U hU g hg _ (P.curve_mem 0 h0))
 69679      P.curve 0 (P.tangent 0 h0) rfl (fun t => screenColumns (P.frame t))
 69680      Fc.inverse Fc.frame Fc.metric Fc.right_inverse Fc.gram Fc.columns Fc.determinant_positive
 69681      hk Fc.preserves_null_pairing htr
 69682    rw [hinit,Screen013.negative_identity_screen_area,mul_one,P.curve_zero] at hd
 69683    exact hd
 69684  
 69685  theorem geometric_screen_area_rate (U : Set Coordinate4) (hU : IsOpen U)
 69686      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69687      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma)
 69688      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69689      (curve : ℝ → Coordinate4) (S : GeometricScreenAlong g Gamma V curve)
 69690      (hmem : ∀ᶠ t in 𝓝[<] (0:ℝ), curve t∈U) :
 69691      ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (inducedArea g curve S.vectors)
 69692        (vectorExpansion Gamma V (curve t)*inducedArea g curve S.vectors t) t := by
 69693    filter_upwards [hmem,S.curve_tangent,S.frames,S.transport] with t ht hc hf hs
 69694    obtain ⟨F⟩ := hf
 69695    have hk := null_screen_geodesic_column _ _ _ _ F (hgeo ht)
 69696    exact coordinate_screen_area_derivative U g Gamma V hm (curve t) ht
 69697      (smooth_matrix_differentiableAt U hU g hg (curve t) ht)
 69698      curve t hc rfl S.vectors F.inverse F.frame F.metric F.right_inverse F.gram
 69699      F.columns F.determinant_positive hk F.preserves_null_pairing hs
 69700  
 69701  theorem local_levi_civita_transported_screen (U : Set Coordinate4) (hU : IsOpen U)
 69702      (E D : TensorField4) (V : VectorField4)
 69703      (hED : ∀ y∈U, E y*D y=1) (hDE : ∀ y∈U, D y*E y=1)
 69704      (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hV : SmoothVectorOn U V)
 69705      (hn : ∀ y∈U, tensorQuad (frameMetricField E y) (V y)=0)
 69706      (hgeo : Set.EqOn (vectorAcceleration (frameLeviCivita E D) V) (fun _ => 0) U)
 69707      (x : Coordinate4) (hx : x∈U) (hv : V x≠0) :
 69708      ∃ curve : ℝ → Coordinate4, curve 0=x ∧ HasDerivAt curve (V x) 0 ∧
 69709        ∃ S : GeometricScreenAlong (frameMetricField E) (frameLeviCivita E D) V curve,
 69710          screenGram (frameMetricField E x) (S.vectors 0)=-1 ∧
 69711          ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (inducedArea (frameMetricField E) curve S.vectors)
 69712            (vectorExpansion (frameLeviCivita E D) V (curve t)*
 69713              inducedArea (frameMetricField E) curve S.vectors t) t := by
 69714    let g := frameMetricField E
 69715    let gi := inverseFrameMetricField D
 69716    let Gamma := frameLeviCivita E D
 69717    have hg : SmoothMatrixOn U g := frame_metric_smooth U E hE
 69718    have hgi : SmoothMatrixOn U gi := inverse_frame_metric_smooth U D hD
 69719    have hG : SmoothConnectionOn U Gamma := levi_civita_field_smooth U hU g gi hg hgi
 69720    have hgs : ∀ y∈U, (g y)ᵀ=g y := fun y _ => frame_metric_symmetric E y
 69721    have hm : MetricCompatibleOn U g Gamma := levi_civita_field_metric_compatible U hU g gi hgs
 69722      (fun y hy => inverse_frame_metric_left E D y (hED y hy) (hDE y hy))
 69723      (fun y hy => inverse_frame_metric_right E D y (hED y hy) (hDE y hy))
 69724    let F := Screen013.solderedNullFrame (E x) (D x) (hED x hx) (hDE x hx) (V x) hv (hn x hx)
 69725    let P := localFrameFlow U hU V (transportGenerator Gamma V) hV
 69726      (transport_generator_smooth U hU Gamma V hG hV) x hx F.frame
 69727    let S := geometricScreenFromFlow U hU g Gamma V hm hgs hg hV hn hgeo x hx F P
 69728    have h0 : (0:ℝ)∈Ioo (-P.radius) P.radius :=
 69729      ⟨neg_neg_of_pos P.radius_positive,P.radius_positive⟩
 69730    have hc0 : HasDerivAt P.curve (V x) 0 := by
 69731      have hd := P.tangent 0 h0
 69732      rwa [P.curve_zero] at hd
 69733    have hinit : screenGram (g x) (S.vectors 0)=-1 := by
 69734      change screenGram (g x) (screenColumns (P.frame 0))=-1
 69735      rw [P.frame_zero,Screen013.normalized_frame_screen_gram]
 69736    have hmem : ∀ᶠ t in 𝓝[<] (0:ℝ), P.curve t∈U := by
 69737      have hi0 : ∀ᶠ t in 𝓝 (0:ℝ), t∈Ioo (-P.radius) P.radius := Ioo_mem_nhds h0.1 h0.2
 69738      have hi := hi0.filter_mono (nhdsWithin_le_nhds (s := Iio (0:ℝ)))
 69739      filter_upwards [hi] with t ht
 69740      exact P.curve_mem t ht
 69741    exact ⟨P.curve,P.curve_zero,hc0,S,hinit,
 69742      geometric_screen_area_rate U hU g Gamma V hg hm hgeo P.curve S hmem⟩
 69743  
 69744  #print axioms velocity_frame_first
 69745  #print axioms velocity_frame_screen
 69746  #print axioms screen_gram_symmetric
 69747  #print axioms screen_gram_continuous_components
 69748  #print axioms normalized_initial_pair
 69749  #print axioms flow_raw_gram_row
 69750  #print axioms flowScreenCertificate
 69751  #print axioms flow_screen_positive_near_zero
 69752  #print axioms geometricScreenFromFlow
 69753  #print axioms flow_screen_area_derivative_zero
 69754  #print axioms geometric_screen_area_rate
 69755  #print axioms local_levi_civita_transported_screen
 69756  end
 69757  end ChatgptAudit.Screen014
 69758  ''',
 69759      "TGLExt/GeodesicFlowControls.lean":
 69760  r'''-- ---------------------------------------------------------------------
 69761  -- PEDRA DA BANCADA CHATGPT — ENTREGA_015 (05-06/09/2026), transposta em 06/09/2026
 69762  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 69763  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 69764  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 69765  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 69766  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 69767  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 69768  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 69769  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 69770  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 69771  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 69772  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 69773  -- ---------------------------------------------------------------------
 69774  import TGLExt.GeodesicFlowRegularity
 69775  import TGLExt.TransportedScreenControls
 69776  
 69777  set_option autoImplicit false
 69778  set_option maxHeartbeats 5000000
 69779  namespace ChatgptAudit.Screen015
 69780  open Matrix TGLExt Filter Topology Set
 69781  open scoped ContDiff Matrix.Norms.Elementwise
 69782  noncomputable section
 69783  
 69784  theorem zero_connection_velocity_constant (p : Phase4)
 69785      (F : LocalPhaseFlow (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) p)
 69786      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 69787      (F.flow (q,t)).2=q.2 := by
 69788    have hd (s : ℝ) (hs : s∈Ioo (-F.radius) F.radius) :
 69789        HasDerivAt (fun a => (F.flow (q,a)).2) 0 s := by
 69790      have hv := geodesic_flow_velocity_derivative univ (fun _ => 0) p F q hq s hs
 69791      simpa [sprayAcceleration,connectionAlong] using hv
 69792    have h0 : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 69793      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 69794    have he := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 69795      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 69796      (fun s hs => (hd s hs).deriv) ht h0
 69797    simpa only [F.initial q hq] using he
 69798  
 69799  theorem zero_connection_position_affine (p : Phase4)
 69800      (F : LocalPhaseFlow (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) p)
 69801      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 69802      (F.flow (q,t)).1=q.1+t • q.2 := by
 69803    ext j
 69804    have hd (s : ℝ) (hs : s∈Ioo (-F.radius) F.radius) :
 69805        HasDerivAt (fun a => (F.flow (q,a)).1 j-a*q.2 j) 0 s := by
 69806      have hp := geodesic_flow_position_derivative univ (fun _ => 0) p F q hq s hs
 69807      rw [zero_connection_velocity_constant p F q hq s hs] at hp
 69808      have ht' : HasDerivAt (fun a : ℝ => a*q.2 j) (q.2 j) s := by
 69809        simpa only [one_mul,id_eq] using (hasDerivAt_id s).mul_const (q.2 j)
 69810      convert (hasDerivAt_pi.mp hp j).sub ht' using 1 <;> first | rfl | simp only [sub_self]
 69811    have h0 : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 69812      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 69813    have he := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 69814      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 69815      (fun s hs => (hd s hs).deriv) ht h0
 69816    have hdiff : (F.flow (q,t)).1 j-t*q.2 j=q.1 j := by
 69817      simpa only [F.initial q hq,zero_mul,sub_zero] using he
 69818    exact sub_eq_iff_eq_add.mp hdiff
 69819  
 69820  theorem flat_geodesic_flow_control (x v : Coordinate4) (hv : v≠0) :
 69821      ∃ F : LocalPhaseFlow (geodesicSpray (fun _ => 0)) (regularPhaseDomain univ) (x,v),
 69822        ∀ q∈Metric.ball (x,v) F.radius, ∀ t∈Ioo (-F.radius) F.radius,
 69823          F.flow (q,t)=(q.1+t • q.2,q.2) := by
 69824    let F := localGeodesicFlow univ isOpen_univ (fun _ => 0)
 69825      (fun _ _ _ => contDiffOn_const) x v (mem_univ _) hv
 69826    refine ⟨F,?_⟩
 69827    intro q hq t ht
 69828    exact Prod.ext (zero_connection_position_affine (x,v) F q hq t ht)
 69829      (zero_connection_velocity_constant (x,v) F q hq t ht)
 69830  
 69831  theorem phase_flow_cannot_assign_one_field (f : Phase4 → Phase4) (Q : Set Phase4)
 69832      (p : Phase4) (F : LocalPhaseFlow f Q p) :
 69833      ¬ ∃ V : VectorField4, ∀ q∈Metric.ball p F.radius,
 69834        V (F.flow (q,0)).1=(F.flow (q,0)).2 := by
 69835    let q : Phase4 := (p.1,p.2+Pi.single (0:Fin 4) (F.radius/2))
 69836    have hq : q∈Metric.ball p F.radius := by
 69837      rw [Metric.mem_ball,Prod.dist_eq]
 69838      apply max_lt
 69839      · simpa only [q,dist_self] using F.radius_positive
 69840      · rw [dist_pi_lt_iff F.radius_positive]
 69841        intro i
 69842        by_cases hi : i=0
 69843        · subst i
 69844          simp only [q,Pi.add_apply,Pi.single_eq_same,Real.dist_eq,add_sub_cancel_left,
 69845            abs_of_pos (half_pos F.radius_positive)]
 69846          linarith [F.radius_positive]
 69847        · simp [q,hi,F.radius_positive]
 69848    have hv : p.2≠q.2 := by
 69849      intro he
 69850      have ha := congrArg (fun w : Coordinate4 => w 0) he
 69851      simp only [q,Pi.add_apply,Pi.single_eq_same] at ha
 69852      linarith [F.radius_positive]
 69853    rintro ⟨V,hV⟩
 69854    exact phase_initial_data_obstruction f Q p F p q
 69855      (Metric.mem_ball_self F.radius_positive) hq rfl hv
 69856      ⟨V,hV p (Metric.mem_ball_self F.radius_positive),hV q hq⟩
 69857  
 69858  theorem conformal_spray_acceleration_zero :
 69859      sprayAcceleration controlConformalConnection 0 horizonControlDirection=
 69860        (-2:ℝ) • horizonControlDirection := by
 69861    ext a
 69862    fin_cases a <;>
 69863      norm_num [sprayAcceleration,connectionAlong,horizonControlDirection,controlConformalConnection,
 69864        Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.add_apply,Matrix.smul_apply,
 69865        Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 69866  
 69867  theorem conformal_spray_acceleration_nonzero :
 69868      sprayAcceleration controlConformalConnection 0 horizonControlDirection≠0 := by
 69869    rw [conformal_spray_acceleration_zero]
 69870    intro he
 69871    have h0 := congrArg (fun v : Coordinate4 => v 0) he
 69872    norm_num [horizonControlDirection] at h0
 69873  
 69874  theorem curved_null_geodesic_flow_control :
 69875      ∃ F : LocalPhaseFlow (geodesicSpray controlConformalConnection) (regularPhaseDomain univ)
 69876        (0,horizonControlDirection),
 69877        (∀ t∈Ioo (-F.radius) F.radius,
 69878          tensorQuad (controlConformalMetric (F.flow ((0,horizonControlDirection),t)).1)
 69879            (F.flow ((0,horizonControlDirection),t)).2=0) ∧
 69880        HasDerivAt (fun t => (F.flow ((0,horizonControlDirection),t)).2)
 69881          ((-2:ℝ) • horizonControlDirection) 0 := by
 69882    have hv : horizonControlDirection≠0 := by
 69883      intro he
 69884      have h0 := congrArg (fun v : Coordinate4 => v 0) he
 69885      norm_num [horizonControlDirection] at h0
 69886    let F := localGeodesicFlow univ isOpen_univ controlConformalConnection
 69887      Screen014.expanding_connection_smooth 0 horizonControlDirection (mem_univ _) hv
 69888    have hp : ((0:Coordinate4),horizonControlDirection)∈Metric.ball ((0:Coordinate4),horizonControlDirection) F.radius :=
 69889      Metric.mem_ball_self F.radius_positive
 69890    have hn : tensorQuad (controlConformalMetric 0) horizonControlDirection=0 := by
 69891      simpa [Screen014.expandingNullVelocity,Screen014.expandingFactor] using
 69892        Screen014.expanding_velocity_null 0
 69893    refine ⟨F,?_,?_⟩
 69894    · intro t ht
 69895      exact geodesic_flow_null_preserved univ isOpen_univ controlConformalMetric
 69896        controlConformalConnection Screen014.expanding_metric_smooth Screen014.expanding_connection_compatible
 69897        (0,horizonControlDirection) F (0,horizonControlDirection) hp hn t ht
 69898    · have hd := geodesic_flow_velocity_derivative univ controlConformalConnection
 69899        (0,horizonControlDirection) F (0,horizonControlDirection) hp 0
 69900        ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 69901      rw [F.initial _ hp,conformal_spray_acceleration_zero] at hd
 69902      exact hd
 69903  
 69904  theorem curved_flow_background_nonzero :
 69905      coordinateCurvature controlConformalConnection (0:Coordinate4) 1 2 1 2=1 :=
 69906    Screen014.expanding_background_curvature
 69907  
 69908  #print axioms zero_connection_velocity_constant
 69909  #print axioms zero_connection_position_affine
 69910  #print axioms flat_geodesic_flow_control
 69911  #print axioms phase_flow_cannot_assign_one_field
 69912  #print axioms conformal_spray_acceleration_zero
 69913  #print axioms conformal_spray_acceleration_nonzero
 69914  #print axioms curved_null_geodesic_flow_control
 69915  #print axioms curved_flow_background_nonzero
 69916  end
 69917  end ChatgptAudit.Screen015
 69918  ''',
 69919      "TGLExt/GeodesicFlowRegularity.lean":
 69920  r'''-- ---------------------------------------------------------------------
 69921  -- PEDRA DA BANCADA CHATGPT — ENTREGA_015 (05-06/09/2026), transposta em 06/09/2026
 69922  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 69923  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 69924  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 69925  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 69926  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 69927  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 69928  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 69929  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 69930  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 69931  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 69932  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 69933  -- ---------------------------------------------------------------------
 69934  import TGLExt.NullGeodesicConservation
 69935  
 69936  set_option autoImplicit false
 69937  set_option maxHeartbeats 5000000
 69938  namespace ChatgptAudit.Screen015
 69939  open Matrix Filter Topology Set
 69940  open scoped ContDiff Matrix.Norms.Elementwise
 69941  noncomputable section
 69942  
 69943  theorem geodesic_flow_smooth_Icc (U : Set Coordinate4) (hU : IsOpen U)
 69944      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 69945      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 69946      (q : Phase4) (hq : q∈Metric.ball p F.radius) (a b : ℝ)
 69947      (hab : Icc a b ⊆ Ioo (-F.radius) F.radius) :
 69948      ContDiffOn ℝ ∞ (fun t => F.flow (q,t)) (Icc a b) := by
 69949    have hf : ContDiffOn ℝ ∞ (fun z : ℝ × Phase4 => geodesicSpray Gamma z.2)
 69950        (Icc a b ×ˢ phaseDomain U) :=
 69951      (geodesic_spray_smooth U hU Gamma hG).comp contDiffOn_snd (fun _ hz => hz.2)
 69952    exact ODE.contDiffOn_enat_Icc_of_hasDerivWithinAt (n := (⊤:ℕ∞))
 69953      (f := fun (_ : ℝ) (z : Phase4) => geodesicSpray Gamma z)
 69954      (u := phaseDomain U) (α := fun t => F.flow (q,t)) hf
 69955      (fun t ht => (F.derivative q hq t (hab ht)).hasDerivWithinAt)
 69956      (fun t ht => (geodesic_flow_regular U Gamma p F q hq t (hab ht)).1)
 69957  
 69958  theorem geodesic_flow_smooth_time (U : Set Coordinate4) (hU : IsOpen U)
 69959      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 69960      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 69961      (q : Phase4) (hq : q∈Metric.ball p F.radius) :
 69962      ContDiffOn ℝ ∞ (fun t => F.flow (q,t)) (Ioo (-F.radius) F.radius) := by
 69963    intro t ht
 69964    let a := (t-F.radius)/2
 69965    let b := (t+F.radius)/2
 69966    have hat : a < t := by dsimp [a]; linarith [ht.1]
 69967    have htb : t < b := by dsimp [b]; linarith [ht.2]
 69968    have hsub : Icc a b ⊆ Ioo (-F.radius) F.radius := by
 69969      intro s hs
 69970      dsimp [a,b] at hs
 69971      constructor <;> linarith [ht.1,ht.2,hs.1,hs.2]
 69972    have hd := geodesic_flow_smooth_Icc U hU Gamma hG p F q hq a b hsub
 69973    exact ((hd t ⟨hat.le,htb.le⟩).contDiffAt (Icc_mem_nhds hat htb)).contDiffWithinAt
 69974  
 69975  theorem geodesic_flow_position_smooth (U : Set Coordinate4) (hU : IsOpen U)
 69976      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 69977      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 69978      (q : Phase4) (hq : q∈Metric.ball p F.radius) :
 69979      ContDiffOn ℝ ∞ (fun t => (F.flow (q,t)).1) (Ioo (-F.radius) F.radius) :=
 69980    contDiff_fst.comp_contDiffOn (geodesic_flow_smooth_time U hU Gamma hG p F q hq)
 69981  
 69982  theorem geodesic_flow_velocity_smooth (U : Set Coordinate4) (hU : IsOpen U)
 69983      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 69984      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 69985      (q : Phase4) (hq : q∈Metric.ball p F.radius) :
 69986      ContDiffOn ℝ ∞ (fun t => (F.flow (q,t)).2) (Ioo (-F.radius) F.radius) :=
 69987    contDiff_snd.comp_contDiffOn (geodesic_flow_smooth_time U hU Gamma hG p F q hq)
 69988  
 69989  theorem phase_flow_jointly_continuous_at (f : Phase4 → Phase4) (Q : Set Phase4)
 69990      (p : Phase4) (F : LocalPhaseFlow f Q p) (q : Phase4)
 69991      (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 69992      ContinuousAt F.flow (q,t) :=
 69993    F.continuous.continuousAt ((Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hq,ht⟩)
 69994  
 69995  theorem phase_initial_data_obstruction (f : Phase4 → Phase4) (Q : Set Phase4)
 69996      (p : Phase4) (F : LocalPhaseFlow f Q p) (q r : Phase4)
 69997      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 69998      (hposition : q.1=r.1) (hvelocity : q.2≠r.2) :
 69999      ¬ ∃ V : VectorField4,
 70000        V (F.flow (q,0)).1=(F.flow (q,0)).2 ∧
 70001        V (F.flow (r,0)).1=(F.flow (r,0)).2 := by
 70002    rw [F.initial q hq,F.initial r hr]
 70003    rintro ⟨V,hqv,hrv⟩
 70004    exact hvelocity (hqv.symm.trans ((congrArg V hposition).trans hrv))
 70005  
 70006  #print axioms geodesic_flow_smooth_Icc
 70007  #print axioms geodesic_flow_smooth_time
 70008  #print axioms geodesic_flow_position_smooth
 70009  #print axioms geodesic_flow_velocity_smooth
 70010  #print axioms phase_flow_jointly_continuous_at
 70011  #print axioms phase_initial_data_obstruction
 70012  end
 70013  end ChatgptAudit.Screen015
 70014  ''',
 70015      "TGLExt/GeodesicSpray.lean":
 70016  r'''-- ---------------------------------------------------------------------
 70017  -- PEDRA DA BANCADA CHATGPT — ENTREGA_015 (05-06/09/2026), transposta em 06/09/2026
 70018  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70019  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70020  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70021  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70022  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70023  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70024  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70025  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70026  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70027  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70028  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70029  -- ---------------------------------------------------------------------
 70030  import TGLExt.TransportedScreenExistence
 70031  
 70032  set_option autoImplicit false
 70033  set_option maxHeartbeats 5000000
 70034  namespace ChatgptAudit.Screen015
 70035  open Matrix Filter Topology Set
 70036  open scoped ContDiff Matrix.Norms.Elementwise
 70037  noncomputable section
 70038  
 70039  abbrev Phase4 := Coordinate4 × Coordinate4
 70040  
 70041  def phaseDomain (U : Set Coordinate4) : Set Phase4 := {p | p.1∈U}
 70042  
 70043  def sprayAcceleration (Gamma : ConnectionField4) (x v : Coordinate4) : Coordinate4 :=
 70044    -((connectionAlong Gamma x v).mulVec v)
 70045  
 70046  def geodesicSpray (Gamma : ConnectionField4) (p : Phase4) : Phase4 :=
 70047    (p.2,sprayAcceleration Gamma p.1 p.2)
 70048  
 70049  theorem phase_domain_open (U : Set Coordinate4) (hU : IsOpen U) :
 70050      IsOpen (phaseDomain U) := hU.preimage continuous_fst
 70051  
 70052  theorem geodesic_spray_smooth (U : Set Coordinate4) (hU : IsOpen U)
 70053      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma) :
 70054      ContDiffOn ℝ ∞ (geodesicSpray Gamma) (phaseDomain U) := by
 70055    intro p hp
 70056    apply ContDiffAt.contDiffWithinAt
 70057    have hg (i a b : Fin 4) :
 70058        ContDiffAt ℝ ∞ (fun q : Phase4 => Gamma q.1 i a b) p :=
 70059      ((hG i a b p.1 hp).contDiffAt (hU.mem_nhds hp)).comp p contDiffAt_fst
 70060    have hv (a : Fin 4) : ContDiffAt ℝ ∞ (fun q : Phase4 => q.2 a) p := by
 70061      fun_prop
 70062    apply ContDiffAt.prodMk contDiffAt_snd
 70063    apply contDiffAt_pi.2
 70064    intro a
 70065    change ContDiffAt ℝ ∞ (fun q : Phase4 => sprayAcceleration Gamma q.1 q.2 a) p
 70066    simp only [sprayAcceleration,connectionAlong,Matrix.mulVec,dotProduct,
 70067      Pi.neg_apply,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul,Fin.sum_univ_four]
 70068    have hL (b : Fin 4) : ContDiffAt ℝ ∞ (fun q : Phase4 =>
 70069        q.2 0*Gamma q.1 0 a b+q.2 1*Gamma q.1 1 a b+
 70070        q.2 2*Gamma q.1 2 a b+q.2 3*Gamma q.1 3 a b) p :=
 70071      ((((hv 0).mul (hg 0 a b)).add ((hv 1).mul (hg 1 a b))).add
 70072        ((hv 2).mul (hg 2 a b))).add ((hv 3).mul (hg 3 a b))
 70073    exact (((((hL 0).mul (hv 0)).add ((hL 1).mul (hv 1))).add
 70074      ((hL 2).mul (hv 2))).add ((hL 3).mul (hv 3))).neg
 70075  
 70076  theorem geodesic_spray_c1 (U : Set Coordinate4) (hU : IsOpen U)
 70077      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 70078      (x v : Coordinate4) (hx : x∈U) :
 70079      ContDiffAt ℝ 1 (geodesicSpray Gamma) (x,v) :=
 70080    (((geodesic_spray_smooth U hU Gamma hG) (x,v) hx).contDiffAt
 70081      ((phase_domain_open U hU).mem_nhds hx)).of_le (by simp)
 70082  
 70083  theorem spray_position_component (Gamma : ConnectionField4) (p : Phase4) :
 70084      (geodesicSpray Gamma p).1=p.2 := rfl
 70085  
 70086  theorem spray_zero_velocity (Gamma : ConnectionField4) (x : Coordinate4) :
 70087      geodesicSpray Gamma (x,0)=0 := by
 70088    simp [geodesicSpray,sprayAcceleration]
 70089  
 70090  theorem geodesic_energy_algebra (g L : Tensor4) (v : Coordinate4) :
 70091      tensorPair g (-(L.mulVec v)) v+tensorPair (Lᵀ*g+g*L) v v+
 70092        tensorPair g v (-(L.mulVec v))=0 := by
 70093    simp only [tensorPair,Matrix.mulVec,dotProduct,Matrix.mul_apply,Matrix.transpose_apply,
 70094      Matrix.add_apply,Pi.neg_apply,Fin.sum_univ_four]
 70095    ring
 70096  
 70097  theorem eventually_phase_rectangle (p : Phase4) (P : Phase4 × ℝ → Prop)
 70098      (hP : ∀ᶠ z in 𝓝 (p,(0:ℝ)), P z) :
 70099      ∃ radius > (0:ℝ), ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius, P (q,t) := by
 70100    obtain ⟨radius,hr,hball⟩ := Metric.mem_nhds_iff.mp hP
 70101    refine ⟨radius,hr,?_⟩
 70102    intro q hq t ht
 70103    apply hball
 70104    rw [Metric.mem_ball,Prod.dist_eq]
 70105    apply max_lt
 70106    · exact hq
 70107    · simpa only [Real.dist_eq,sub_zero,abs_lt,Set.mem_Ioo] using ht
 70108  
 70109  #print axioms phase_domain_open
 70110  #print axioms geodesic_spray_smooth
 70111  #print axioms geodesic_spray_c1
 70112  #print axioms spray_position_component
 70113  #print axioms spray_zero_velocity
 70114  #print axioms geodesic_energy_algebra
 70115  #print axioms eventually_phase_rectangle
 70116  end
 70117  end ChatgptAudit.Screen015
 70118  ''',
 70119      "TGLExt/LocalGeodesicFlow.lean":
 70120  r'''-- ---------------------------------------------------------------------
 70121  -- PEDRA DA BANCADA CHATGPT — ENTREGA_015 (05-06/09/2026), transposta em 06/09/2026
 70122  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70123  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70124  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70125  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70126  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70127  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70128  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70129  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70130  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70131  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70132  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70133  -- ---------------------------------------------------------------------
 70134  import TGLExt.GeodesicSpray
 70135  
 70136  set_option autoImplicit false
 70137  set_option maxHeartbeats 5000000
 70138  namespace ChatgptAudit.Screen015
 70139  open Matrix Filter Topology Set
 70140  open scoped ContDiff Matrix.Norms.Elementwise
 70141  noncomputable section
 70142  
 70143  structure LocalPhaseFlow (f : Phase4 → Phase4) (Q : Set Phase4) (p : Phase4) where
 70144    radius : ℝ
 70145    radius_positive : 0 < radius
 70146    flow : Phase4 × ℝ → Phase4
 70147    initial : ∀ q∈Metric.ball p radius, flow (q,0)=q
 70148    derivative : ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius,
 70149      HasDerivAt (fun s => flow (q,s)) (f (flow (q,t))) t
 70150    stays : ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius, flow (q,t)∈Q
 70151    continuous : ContinuousOn flow (Metric.ball p radius ×ˢ Ioo (-radius) radius)
 70152  
 70153  def localPhaseFlow (Q : Set Phase4) (hQ : IsOpen Q) (f : Phase4 → Phase4)
 70154      (p : Phase4) (hp : p∈Q) (hf : ContDiffAt ℝ 1 f p) : LocalPhaseFlow f Q p := by
 70155    apply Classical.choice
 70156    obtain ⟨epsilon,hepsilon,a,r,L,K,hr,hpl⟩ := IsPicardLindelof.of_contDiffAt_one hf
 70157    obtain ⟨alpha,halpha,hcont⟩ :=
 70158      (hpl 0).exists_forall_mem_closedBall_eq_hasDerivWithinAt_continuousOn
 70159    simp only [zero_sub,zero_add] at halpha hcont
 70160    have h0 : (0:ℝ)∈Ioo (-epsilon) epsilon :=
 70161      ⟨neg_neg_of_pos hepsilon,hepsilon⟩
 70162    have hc : p∈Metric.closedBall p (r:ℝ) := Metric.mem_closedBall_self hr.le
 70163    have ha0 : alpha (p,0)=p := (halpha p hc).1
 70164    have hbase : (p,(0:ℝ))∈Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon :=
 70165      ⟨Metric.mem_ball_self hr,h0⟩
 70166    have hopen : IsOpen (Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon) :=
 70167      Metric.isOpen_ball.prod isOpen_Ioo
 70168    have hdom : Metric.closedBall p (r:ℝ) ×ˢ Icc (-epsilon) epsilon∈𝓝 (p,(0:ℝ)) :=
 70169      Filter.mem_of_superset (hopen.mem_nhds hbase)
 70170        (Set.prod_mono Metric.ball_subset_closedBall Ioo_subset_Icc_self)
 70171    have hca : ContinuousAt alpha (p,(0:ℝ)) := hcont.continuousAt hdom
 70172    have hst : ∀ᶠ z in 𝓝 (p,(0:ℝ)), alpha z∈Q := by
 70173      apply hca.eventually
 70174      rw [ha0]
 70175      exact hQ.mem_nhds hp
 70176    have hgood : ∀ᶠ z in 𝓝 (p,(0:ℝ)),
 70177        z∈Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon ∧ alpha z∈Q := by
 70178      filter_upwards [hopen.mem_nhds hbase,hst] with z hz hq
 70179      exact ⟨hz,hq⟩
 70180    obtain ⟨radius,hradius,hrect⟩ := eventually_phase_rectangle p _ hgood
 70181    have hz : (0:ℝ)∈Ioo (-radius) radius :=
 70182      ⟨neg_neg_of_pos hradius,hradius⟩
 70183    refine ⟨{
 70184      radius := radius
 70185      radius_positive := hradius
 70186      flow := alpha
 70187      initial := ?_
 70188      derivative := ?_
 70189      stays := ?_
 70190      continuous := ?_ }⟩
 70191    · intro q hq
 70192      exact (halpha q (Metric.ball_subset_closedBall (hrect q hq 0 hz).1.1)).1
 70193    · intro q hq t ht
 70194      have hd := hrect q hq t ht
 70195      have ha := (halpha q (Metric.ball_subset_closedBall hd.1.1)).2 t
 70196        (Ioo_subset_Icc_self hd.1.2)
 70197      exact ha.hasDerivAt (Icc_mem_nhds hd.1.2.1 hd.1.2.2)
 70198    · intro q hq t ht
 70199      exact (hrect q hq t ht).2
 70200    · apply hcont.mono
 70201      intro z hz'
 70202      have hg := (hrect z.1 hz'.1 z.2 hz'.2).1
 70203      exact ⟨Metric.ball_subset_closedBall hg.1,Ioo_subset_Icc_self hg.2⟩
 70204  
 70205  def regularPhaseDomain (U : Set Coordinate4) : Set Phase4 :=
 70206    phaseDomain U ∩ {p | p.2≠0}
 70207  
 70208  theorem regular_phase_domain_open (U : Set Coordinate4) (hU : IsOpen U) :
 70209      IsOpen (regularPhaseDomain U) :=
 70210    (phase_domain_open U hU).inter (isOpen_ne_fun continuous_snd continuous_const)
 70211  
 70212  def localGeodesicFlow (U : Set Coordinate4) (hU : IsOpen U)
 70213      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 70214      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 70215      LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) (x,v) :=
 70216    localPhaseFlow (regularPhaseDomain U) (regular_phase_domain_open U hU)
 70217      (geodesicSpray Gamma) (x,v) ⟨hx,hv⟩ (geodesic_spray_c1 U hU Gamma hG x v hx)
 70218  
 70219  theorem geodesic_flow_position_derivative (U : Set Coordinate4) (Gamma : ConnectionField4)
 70220      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 70221      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70222      HasDerivAt (fun s => (F.flow (q,s)).1) (F.flow (q,t)).2 t :=
 70223    (ContinuousLinearMap.fst ℝ Coordinate4 Coordinate4).hasFDerivAt.comp_hasDerivAt t
 70224      (F.derivative q hq t ht)
 70225  
 70226  theorem geodesic_flow_velocity_derivative (U : Set Coordinate4) (Gamma : ConnectionField4)
 70227      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 70228      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70229      HasDerivAt (fun s => (F.flow (q,s)).2)
 70230        (sprayAcceleration Gamma (F.flow (q,t)).1 (F.flow (q,t)).2) t :=
 70231    (ContinuousLinearMap.snd ℝ Coordinate4 Coordinate4).hasFDerivAt.comp_hasDerivAt t
 70232      (F.derivative q hq t ht)
 70233  
 70234  theorem geodesic_flow_regular (U : Set Coordinate4) (Gamma : ConnectionField4)
 70235      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 70236      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70237      (F.flow (q,t)).1∈U ∧ (F.flow (q,t)).2≠0 := F.stays q hq t ht
 70238  
 70239  #print axioms localPhaseFlow
 70240  #print axioms regular_phase_domain_open
 70241  #print axioms localGeodesicFlow
 70242  #print axioms geodesic_flow_position_derivative
 70243  #print axioms geodesic_flow_velocity_derivative
 70244  #print axioms geodesic_flow_regular
 70245  end
 70246  end ChatgptAudit.Screen015
 70247  ''',
 70248      "TGLExt/NullGeodesicConservation.lean":
 70249  r'''-- ---------------------------------------------------------------------
 70250  -- PEDRA DA BANCADA CHATGPT — ENTREGA_015 (05-06/09/2026), transposta em 06/09/2026
 70251  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70252  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70253  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70254  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70255  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70256  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70257  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70258  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70259  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70260  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70261  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70262  -- ---------------------------------------------------------------------
 70263  import TGLExt.LocalGeodesicFlow
 70264  
 70265  set_option autoImplicit false
 70266  set_option maxHeartbeats 5000000
 70267  namespace ChatgptAudit.Screen015
 70268  open Matrix Filter Topology Set
 70269  open scoped ContDiff Matrix.Norms.Elementwise
 70270  noncomputable section
 70271  
 70272  theorem geodesic_energy_derivative (U : Set Coordinate4) (hU : IsOpen U)
 70273      (g : TensorField4) (Gamma : ConnectionField4)
 70274      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma)
 70275      (curve velocity : ℝ → Coordinate4) (t : ℝ) (ht : curve t∈U)
 70276      (hc : HasDerivAt curve (velocity t) t)
 70277      (hv : HasDerivAt velocity (sprayAcceleration Gamma (curve t) (velocity t)) t) :
 70278      HasDerivAt (fun s => tensorQuad (g (curve s)) (velocity s)) 0 t := by
 70279    let L := connectionAlong Gamma (curve t) (velocity t)
 70280    have hdg := metric_along_curve_derivative U g Gamma hm (curve t) (velocity t) ht
 70281      (smooth_matrix_differentiableAt U hU g hg (curve t) ht) curve t hc rfl
 70282    have hd := Screen014.pair_curve_derivative (fun s => g (curve s)) velocity velocity
 70283      (Lᵀ*g (curve t)+g (curve t)*L) (-(L.mulVec (velocity t))) (-(L.mulVec (velocity t)))
 70284      t hdg hv hv
 70285    rw [geodesic_energy_algebra] at hd
 70286    exact hd
 70287  
 70288  theorem geodesic_flow_energy_conserved (U : Set Coordinate4) (hU : IsOpen U)
 70289      (g : TensorField4) (Gamma : ConnectionField4)
 70290      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma)
 70291      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 70292      (q : Phase4) (hq : q∈Metric.ball p F.radius) (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70293      tensorQuad (g (F.flow (q,t)).1) (F.flow (q,t)).2=tensorQuad (g q.1) q.2 := by
 70294    let energy := fun s => tensorQuad (g (F.flow (q,s)).1) (F.flow (q,s)).2
 70295    have hd (s : ℝ) (hs : s∈Ioo (-F.radius) F.radius) : HasDerivAt energy 0 s :=
 70296      geodesic_energy_derivative U hU g Gamma hg hm
 70297        (fun a => (F.flow (q,a)).1) (fun a => (F.flow (q,a)).2) s
 70298        (geodesic_flow_regular U Gamma p F q hq s hs).1
 70299        (geodesic_flow_position_derivative U Gamma p F q hq s hs)
 70300        (geodesic_flow_velocity_derivative U Gamma p F q hq s hs)
 70301    have h0 : (0:ℝ)∈Ioo (-F.radius) F.radius :=
 70302      ⟨neg_neg_of_pos F.radius_positive,F.radius_positive⟩
 70303    have he : energy t=energy 0 := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 70304      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 70305      (fun s hs => (hd s hs).deriv) ht h0
 70306    simpa only [energy,F.initial q hq] using he
 70307  
 70308  theorem geodesic_flow_null_preserved (U : Set Coordinate4) (hU : IsOpen U)
 70309      (g : TensorField4) (Gamma : ConnectionField4)
 70310      (hg : SmoothMatrixOn U g) (hm : MetricCompatibleOn U g Gamma)
 70311      (p : Phase4) (F : LocalPhaseFlow (geodesicSpray Gamma) (regularPhaseDomain U) p)
 70312      (q : Phase4) (hq : q∈Metric.ball p F.radius) (hn : tensorQuad (g q.1) q.2=0)
 70313      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70314      tensorQuad (g (F.flow (q,t)).1) (F.flow (q,t)).2=0 :=
 70315    (geodesic_flow_energy_conserved U hU g Gamma hg hm p F q hq t ht).trans hn
 70316  
 70317  def leviCivitaGeodesicFlow (U : Set Coordinate4) (hU : IsOpen U)
 70318      (E D : TensorField4) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
 70319      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 70320      LocalPhaseFlow (geodesicSpray (frameLeviCivita E D)) (regularPhaseDomain U) (x,v) :=
 70321    localGeodesicFlow U hU (frameLeviCivita E D)
 70322      (levi_civita_field_smooth U hU (frameMetricField E) (inverseFrameMetricField D)
 70323        (frame_metric_smooth U E hE) (inverse_frame_metric_smooth U D hD)) x v hx hv
 70324  
 70325  theorem local_levi_civita_null_geodesics (U : Set Coordinate4) (hU : IsOpen U)
 70326      (E D : TensorField4) (hED : ∀ y∈U, E y*D y=1) (hDE : ∀ y∈U, D y*E y=1)
 70327      (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
 70328      (x v : Coordinate4) (hx : x∈U) (hv : v≠0) :
 70329      ∃ F : LocalPhaseFlow (geodesicSpray (frameLeviCivita E D)) (regularPhaseDomain U) (x,v),
 70330        ∀ q∈Metric.ball (x,v) F.radius, tensorQuad (frameMetricField E q.1) q.2=0 →
 70331          ∀ t∈Ioo (-F.radius) F.radius,
 70332            tensorQuad (frameMetricField E (F.flow (q,t)).1) (F.flow (q,t)).2=0 := by
 70333    let F := leviCivitaGeodesicFlow U hU E D hE hD x v hx hv
 70334    have hm : MetricCompatibleOn U (frameMetricField E) (frameLeviCivita E D) :=
 70335      levi_civita_field_metric_compatible U hU (frameMetricField E) (inverseFrameMetricField D)
 70336        (fun y _ => frame_metric_symmetric E y)
 70337        (fun y hy => inverse_frame_metric_left E D y (hED y hy) (hDE y hy))
 70338        (fun y hy => inverse_frame_metric_right E D y (hED y hy) (hDE y hy))
 70339    refine ⟨F,?_⟩
 70340    intro q hq hn t ht
 70341    exact geodesic_flow_null_preserved U hU (frameMetricField E) (frameLeviCivita E D)
 70342      (frame_metric_smooth U E hE) hm (x,v) F q hq hn t ht
 70343  
 70344  #print axioms geodesic_energy_derivative
 70345  #print axioms geodesic_flow_energy_conserved
 70346  #print axioms geodesic_flow_null_preserved
 70347  #print axioms leviCivitaGeodesicFlow
 70348  #print axioms local_levi_civita_null_geodesics
 70349  end
 70350  end ChatgptAudit.Screen015
 70351  ''',
 70352      "TGLExt/DifferentialFlowExistence.lean":
 70353  r'''-- ---------------------------------------------------------------------
 70354  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 70355  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70356  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70357  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70358  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70359  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70360  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70361  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70362  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70363  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70364  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70365  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70366  -- ---------------------------------------------------------------------
 70367  import TGLExt.GeodesicFlowControls
 70368  
 70369  set_option autoImplicit false
 70370  set_option maxHeartbeats 5000000
 70371  namespace ChatgptAudit.Flow016
 70372  open Filter Topology Set
 70373  open scoped ContDiff
 70374  noncomputable section
 70375  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
 70376  
 70377  omit [NormedSpace ℝ E] [CompleteSpace E] in
 70378  theorem eventually_flow_rectangle (p : E) (P : E × ℝ → Prop)
 70379      (hP : ∀ᶠ z in 𝓝 (p,(0:ℝ)), P z) :
 70380      ∃ radius > (0:ℝ), ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius, P (q,t) := by
 70381    obtain ⟨radius,hr,hball⟩ := Metric.mem_nhds_iff.mp hP
 70382    refine ⟨radius,hr,?_⟩
 70383    intro q hq t ht
 70384    apply hball
 70385    rw [Metric.mem_ball,Prod.dist_eq]
 70386    apply max_lt
 70387    · exact hq
 70388    · simpa only [Real.dist_eq,sub_zero,abs_lt,Set.mem_Ioo] using ht
 70389  
 70390  structure LipschitzLocalFlow (f : E → E) (Q : Set E) (p : E) where
 70391    radius : ℝ
 70392    radius_positive : 0 < radius
 70393    constant : NNReal
 70394    flow : E × ℝ → E
 70395    initial : ∀ q∈Metric.ball p radius, flow (q,0)=q
 70396    derivative : ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius,
 70397      HasDerivAt (fun s => flow (q,s)) (f (flow (q,t))) t
 70398    stays : ∀ q∈Metric.ball p radius, ∀ t∈Ioo (-radius) radius, flow (q,t)∈Q
 70399    continuous : ContinuousOn flow (Metric.ball p radius ×ˢ Ioo (-radius) radius)
 70400    lipschitz : ∀ t∈Ioo (-radius) radius,
 70401      LipschitzOnWith constant (fun q => flow (q,t)) (Metric.ball p radius)
 70402  
 70403  def lipschitzLocalFlow (Q : Set E) (hQ : IsOpen Q) (f : E → E)
 70404      (p : E) (hp : p∈Q) (hf : ContDiffAt ℝ 1 f p) : LipschitzLocalFlow f Q p := by
 70405    apply Classical.choice
 70406    obtain ⟨epsilon,hepsilon,a,r,L,K,hr,hpl⟩ := IsPicardLindelof.of_contDiffAt_one hf
 70407    obtain ⟨alpha,halpha,constant,hlip⟩ :=
 70408      (hpl 0).exists_forall_mem_closedBall_eq_hasDerivWithinAt_lipschitzOnWith
 70409    simp only [zero_sub,zero_add] at halpha hlip
 70410    have hcont : ContinuousOn (Function.uncurry alpha)
 70411        (Metric.closedBall p (r:ℝ) ×ˢ Icc (-epsilon) epsilon) := by
 70412      apply continuousOn_prod_of_continuousOn_lipschitzOnWith _ constant _ hlip
 70413      exact fun q hq => HasDerivWithinAt.continuousOn (halpha q hq).2
 70414    let flow : E × ℝ → E := Function.uncurry alpha
 70415    have h0 : (0:ℝ)∈Ioo (-epsilon) epsilon :=
 70416      ⟨neg_neg_of_pos hepsilon,hepsilon⟩
 70417    have hc : p∈Metric.closedBall p (r:ℝ) := Metric.mem_closedBall_self hr.le
 70418    have ha0 : flow (p,0)=p := (halpha p hc).1
 70419    have hbase : (p,(0:ℝ))∈Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon :=
 70420      ⟨Metric.mem_ball_self hr,h0⟩
 70421    have hopen : IsOpen (Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon) :=
 70422      Metric.isOpen_ball.prod isOpen_Ioo
 70423    have hdom : Metric.closedBall p (r:ℝ) ×ˢ Icc (-epsilon) epsilon∈𝓝 (p,(0:ℝ)) :=
 70424      Filter.mem_of_superset (hopen.mem_nhds hbase)
 70425        (Set.prod_mono Metric.ball_subset_closedBall Ioo_subset_Icc_self)
 70426    have hca : ContinuousAt flow (p,(0:ℝ)) := hcont.continuousAt hdom
 70427    have hst : ∀ᶠ z in 𝓝 (p,(0:ℝ)), flow z∈Q := by
 70428      apply hca.eventually
 70429      rw [ha0]
 70430      exact hQ.mem_nhds hp
 70431    have hgood : ∀ᶠ z in 𝓝 (p,(0:ℝ)),
 70432        z∈Metric.ball p (r:ℝ) ×ˢ Ioo (-epsilon) epsilon ∧ flow z∈Q := by
 70433      filter_upwards [hopen.mem_nhds hbase,hst] with z hz hq
 70434      exact ⟨hz,hq⟩
 70435    obtain ⟨radius,hradius,hrect⟩ := eventually_flow_rectangle p _ hgood
 70436    have hz : (0:ℝ)∈Ioo (-radius) radius :=
 70437      ⟨neg_neg_of_pos hradius,hradius⟩
 70438    refine ⟨{
 70439      radius := radius
 70440      radius_positive := hradius
 70441      constant := constant
 70442      flow := flow
 70443      initial := ?_
 70444      derivative := ?_
 70445      stays := ?_
 70446      continuous := ?_
 70447      lipschitz := ?_ }⟩
 70448    · intro q hq
 70449      exact (halpha q (Metric.ball_subset_closedBall (hrect q hq 0 hz).1.1)).1
 70450    · intro q hq t ht
 70451      have hd := hrect q hq t ht
 70452      have ha := (halpha q (Metric.ball_subset_closedBall hd.1.1)).2 t
 70453        (Ioo_subset_Icc_self hd.1.2)
 70454      exact ha.hasDerivAt (Icc_mem_nhds hd.1.2.1 hd.1.2.2)
 70455    · intro q hq t ht
 70456      exact (hrect q hq t ht).2
 70457    · apply hcont.mono
 70458      intro z hz'
 70459      have hg := (hrect z.1 hz'.1 z.2 hz'.2).1
 70460      exact ⟨Metric.ball_subset_closedBall hg.1,Ioo_subset_Icc_self hg.2⟩
 70461    · intro t ht
 70462      have htt := (hrect p (Metric.mem_ball_self hradius) t ht).1.2
 70463      apply (hlip t (Ioo_subset_Icc_self htt)).mono
 70464      intro q hq
 70465      exact Metric.ball_subset_closedBall (hrect q hq 0 hz).1.1
 70466  
 70467  omit [CompleteSpace E] in
 70468  theorem flow_initial_distance_bound (f : E → E) (Q : Set E) (p : E)
 70469      (F : LipschitzLocalFlow f Q p) (q r : E)
 70470      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 70471      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) :
 70472      ‖F.flow (q,t)-F.flow (r,t)‖ ≤ F.constant*‖q-r‖ := by
 70473    simpa only [dist_eq_norm] using (F.lipschitz t ht).dist_le_mul q hq r hr
 70474  
 70475  omit [CompleteSpace E] in
 70476  theorem flow_joint_continuous_at (f : E → E) (Q : Set E) (p : E)
 70477      (F : LipschitzLocalFlow f Q p) (q : E) (hq : q∈Metric.ball p F.radius)
 70478      (t : ℝ) (ht : t∈Ioo (-F.radius) F.radius) : ContinuousAt F.flow (q,t) :=
 70479    F.continuous.continuousAt ((Metric.isOpen_ball.prod isOpen_Ioo).mem_nhds ⟨hq,ht⟩)
 70480  
 70481  #print axioms eventually_flow_rectangle
 70482  #print axioms lipschitzLocalFlow
 70483  #print axioms flow_initial_distance_bound
 70484  #print axioms flow_joint_continuous_at
 70485  end
 70486  end ChatgptAudit.Flow016
 70487  ''',
 70488      "TGLExt/FlowDifferentiability.lean":
 70489  r'''-- ---------------------------------------------------------------------
 70490  -- PEDRA DA BANCADA CHATGPT — ENTREGA_016 (05-06/09/2026), transposta em 06/09/2026
 70491  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 70492  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 70493  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 70494  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 70495  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 70496  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 70497  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 70498  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 70499  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 70500  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 70501  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 70502  -- ---------------------------------------------------------------------
 70503  import TGLExt.FlowLinearizationError
 70504  import Mathlib.Analysis.Calculus.ContDiff.RCLike
 70505  import Mathlib.Topology.Compactness.Compact
 70506  
 70507  set_option autoImplicit false
 70508  set_option maxHeartbeats 5000000
 70509  namespace ChatgptAudit.Flow016
 70510  open Filter Topology Set
 70511  open scoped ContDiff
 70512  noncomputable section
 70513  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 70514  
 70515  theorem taylor_remainder_eventually (f : E → E) (x : E)
 70516      (hf : ContDiffAt ℝ ∞ f x) (epsilon : ℝ) (hepsilon : 0 < epsilon) :
 70517      ∀ᶠ z : E × E in 𝓝 (x,x),
 70518        ‖firstOrderRemainder f z.2 z.1‖ ≤ epsilon*‖z.1-z.2‖ := by
 70519    have hs := (hf.hasStrictFDerivAt (by simp)).isLittleO.bound (half_pos hepsilon)
 70520    have hdc : ContinuousAt (fun z : E × E => fderiv ℝ f z.2) (x,x) :=
 70521      (hf.continuousAt_fderiv (by simp)).comp (f := Prod.snd) continuousAt_snd
 70522    have hD : ∀ᶠ z : E × E in 𝓝 (x,x),
 70523        ‖fderiv ℝ f z.2-fderiv ℝ f x‖ < epsilon/2 := by
 70524      simpa only [dist_eq_norm] using Metric.tendsto_nhds.1 hdc.tendsto (epsilon/2) (half_pos hepsilon)
 70525    filter_upwards [hs,hD] with z hz hdz
 70526    have he : firstOrderRemainder f z.2 z.1 =
 70527        (f z.1-f z.2-fderiv ℝ f x (z.1-z.2))+
 70528          (fderiv ℝ f x-fderiv ℝ f z.2) (z.1-z.2) := by
 70529      simp only [firstOrderRemainder,sub_apply]
 70530      abel
 70531    rw [he]
 70532    have hlinear := (fderiv ℝ f x-fderiv ℝ f z.2).le_opNorm (z.1-z.2)
 70533    have hb : ‖fderiv ℝ f x-fderiv ℝ f z.2‖ ≤ epsilon/2 := by
 70534      rw [norm_sub_rev]
 70535      exact hdz.le
 70536    calc
 70537      ‖(f z.1-f z.2-fderiv ℝ f x (z.1-z.2))+
 70538          (fderiv ℝ f x-fderiv ℝ f z.2) (z.1-z.2)‖
 70539        ≤ ‖f z.1-f z.2-fderiv ℝ f x (z.1-z.2)‖+
 70540          ‖(fderiv ℝ f x-fderiv ℝ f z.2) (z.1-z.2)‖ := norm_add_le _ _
 70541      _ ≤ (epsilon/2)*‖z.1-z.2‖+(epsilon/2)*‖z.1-z.2‖ :=
 70542        add_le_add hz (hlinear.trans (mul_le_mul_of_nonneg_right hb (norm_nonneg _)))
 70543      _ = _ := by ring
 70544  
 70545  variable {f : E → E} {Q : Set E} {p : E}
 70546    (F : LipschitzLocalFlow (variationalField f) (variationalDomain Q) (p,ContinuousLinearMap.id ℝ E))
 70547  
 70548  theorem flow_taylor_uniform (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70549      (r : E) (hr : r∈Metric.ball p F.radius) (a b : ℝ)
 70550      (hab : Icc a b ⊆ Ioo (-F.radius) F.radius) (epsilon : ℝ) (hepsilon : 0 < epsilon) :
 70551      ∀ᶠ q in 𝓝 r, ∀ s∈Icc a b,
 70552        ‖firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)‖ ≤
 70553          epsilon*‖flowSolution F q s-flowSolution F r s‖ := by
 70554    apply isCompact_Icc.eventually_forall_of_forall_eventually
 70555    intro s hs
 70556    have hst := hab hs
 70557    have hx := flow_solution_stays F r hr s hst
 70558    have hfx : ContDiffAt ℝ ∞ f (flowSolution F r s) := (hf _ hx).contDiffAt (hQ.mem_nhds hx)
 70559    have hleft : ContinuousAt (fun z : E × ℝ => flowSolution F z.1 z.2) (r,s) :=
 70560      (solution_and_variation_continuous F r hr s hst).fst
 70561    have hright : ContinuousAt (fun z : E × ℝ => flowSolution F r z.2) (r,s) :=
 70562      (flow_solution_derivative F r hr s hst).continuousAt.comp
 70563        (f := (Prod.snd : E × ℝ → ℝ)) (x := (r,s)) continuousAt_snd
 70564    exact (hleft.prodMk hright).tendsto.eventually
 70565      (taylor_remainder_eventually f (flowSolution F r s) hfx epsilon hepsilon)
 70566  
 70567  theorem flow_derivative_norm_bounded (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70568      (r : E) (hr : r∈Metric.ball p F.radius) (a b : ℝ)
 70569      (hab : Icc a b ⊆ Ioo (-F.radius) F.radius) :
 70570      ∃ M : ℝ, ∀ s∈Icc a b, ‖fderiv ℝ f (flowSolution F r s)‖ ≤ M := by
 70571    have hc : ContinuousOn (fun s => ‖fderiv ℝ f (flowSolution F r s)‖) (Icc a b) := by
 70572      intro s hs
 70573      have hx := flow_solution_stays F r hr s (hab hs)
 70574      have hfx : ContDiffAt ℝ ∞ f (flowSolution F r s) := (hf _ hx).contDiffAt (hQ.mem_nhds hx)
 70575      exact ((hfx.continuousAt_fderiv (by simp)).comp
 70576        (f := flowSolution F r) (flow_solution_derivative F r hr s (hab hs)).continuousAt).norm.continuousWithinAt
 70577    have hcompact : IsCompact ((fun s : ℝ => ‖fderiv ℝ f (flowSolution F r s)‖) '' Icc a b) :=
 70578      isCompact_Icc.image_of_continuousOn hc
 70579    obtain ⟨M,hM⟩ := hcompact.bddAbove
 70580    exact ⟨M,fun s hs => hM ⟨s,hs,rfl⟩⟩
 70581  
 70582  theorem flow_initial_hasFDerivAt_nonnegative (hQ : IsOpen Q) (hf : ContDiffOn ℝ ∞ f Q)
 70583      (r : E) (hr : r∈Metric.ball p F.radius) (T : ℝ) (hT : 0 ≤ T) (hTr : T < F.radius) :
 70584      HasFDerivAt (fun q => flowSolution F q T) (flowVariation F r T) r := by
 70585    have hsub : Icc 0 T ⊆ Ioo (-F.radius) F.radius := by
 70586      intro s hs
 70587      constructor <;> linarith [F.radius_positive,hs.1,hs.2]
 70588    obtain ⟨M,hM⟩ := flow_derivative_norm_bounded F hQ hf r hr 0 T hsub
 70589    rw [hasFDerivAt_iff_isLittleO,Asymptotics.isLittleO_iff]
 70590    intro c hc
 70591    let B := (F.constant:ℝ)*gronwallBound 0 M 1 T
 70592    let epsilon := c/(|B|+1)
 70593    have hden : 0 < |B|+1 := by positivity
 70594    have hepsilon : 0 < epsilon := div_pos hc hden
 70595    have hbound : epsilon*B ≤ c := by
 70596      calc
 70597        epsilon*B ≤ epsilon*(|B|+1) :=
 70598          mul_le_mul_of_nonneg_left (le_trans (le_abs_self B) (by linarith)) hepsilon.le
 70599        _ = c := by dsimp [epsilon]; field_simp
 70600    have htaylor := flow_taylor_uniform F hQ hf r hr 0 T hsub epsilon hepsilon
 70601    have hball : ∀ᶠ q in 𝓝 r, q∈Metric.ball p F.radius := Metric.isOpen_ball.mem_nhds hr
 70602    filter_upwards [htaylor,hball] with q hqt hq
 70603    change ‖flowRemainder F q r T‖ ≤ c*‖q-r‖
 70604    exact (flow_remainder_normalized_bound F q r hq hr T M epsilon hT hTr hepsilon.le hM hqt
 70605      T ⟨hT,le_rfl⟩).trans (mul_le_mul_of_nonneg_right hbound (norm_nonneg _))
 70606  
 70607  theorem flow_remainder_normalized_bound_nonpositive (q r : E)
 70608      (hq : q∈Metric.ball p F.radius) (hr : r∈Metric.ball p F.radius)
 70609      (T M epsilon : ℝ) (hT : T ≤ 0) (hTl : -F.radius < T) (hepsilon : 0 ≤ epsilon)
 70610      (hM : ∀ s∈Icc T 0, ‖fderiv ℝ f (flowSolution F r s)‖ ≤ M)
 70611      (hTaylor : ∀ s∈Icc T 0,
 70612        ‖firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)‖ ≤
 70613          epsilon*‖flowSolution F q s-flowSolution F r s‖) :
 70614      ‖flowRemainder F q r T‖ ≤ epsilon*(F.constant*gronwallBound 0 M 1 (-T))*‖q-r‖ := by
 70615    have hsub : Icc T 0 ⊆ Ioo (-F.radius) F.radius := by
 70616      intro s hs
 70617      constructor <;> linarith [F.radius_positive,hs.1,hs.2]
 70618    have hneg (s : ℝ) (hs : s∈Icc 0 (-T)) : -s∈Icc T 0 := by
 70619      constructor <;> linarith [hs.1,hs.2]
 70620    let rhs := fun s => fderiv ℝ f (flowSolution F r s) (flowRemainder F q r s)+
 70621        firstOrderRemainder f (flowSolution F r s) (flowSolution F q s)
 70622    have hd (s : ℝ) (hs : s∈Icc 0 (-T)) :
 70623        HasDerivAt (fun a => flowRemainder F q r (-a)) (-rhs (-s)) s := by
 70624      have hh := (flow_remainder_derivative F q r hq hr (-s) (hsub (hneg s hs))).scomp s
 70625        (hasDerivAt_id s).neg
 70626      convert hh using 1 <;> first | rfl | simp only [rhs,neg_one_smul]
 70627    have hc : ContinuousOn (fun s => flowRemainder F q r (-s)) (Icc 0 (-T)) :=
 70628      fun s hs => (hd s hs).continuousAt.continuousWithinAt
 70629    have hb (s : ℝ) (hs : s∈Ico 0 (-T)) :
 70630        ‖-rhs (-s)‖ ≤ M*‖flowRemainder F q r (-s)‖+epsilon*F.constant*‖q-r‖ := by
 70631      have hs' := hneg s ⟨hs.1,hs.2.le⟩
 70632      have hlin := (fderiv ℝ f (flowSolution F r (-s))).le_opNorm (flowRemainder F q r (-s))
 70633      have hlin' := hlin.trans (mul_le_mul_of_nonneg_right (hM (-s) hs') (norm_nonneg _))
 70634      have hrest := (hTaylor (-s) hs').trans (mul_le_mul_of_nonneg_left
 70635        (flow_solution_distance_bound F q r hq hr (-s) (hsub hs')) hepsilon)
 70636      rw [norm_neg]
 70637      calc
 70638        ‖rhs (-s)‖ ≤ ‖fderiv ℝ f (flowSolution F r (-s)) (flowRemainder F q r (-s))‖+
 70639            ‖firstOrderRemainder f (flowSolution F r (-s)) (flowSolution F q (-s))‖ := norm_add_le _ _
 70640        _ ≤ M*‖flowRemainder F q r (-s)‖+epsilon*(F.constant*‖q-r‖) := add_le_add hlin' hrest
 70641        _ = _ := by ring
 70642    have hbound := norm_le_gronwallBound_of_norm_deriv_right_le hc
 70643      (fun s hs => (hd s ⟨hs.1,hs.2.le⟩).hasDerivWithinAt)
 70644      (show ‖flowRemainder F q r (-(0:ℝ))‖ ≤ (0:ℝ) by
 70645        rw [neg_zero,flow_remainder_initial F q r hq hr,norm_zero]) hb
 70646    have hh := hbound (-T) ⟨neg_nonneg.mpr hT,le_rfl⟩
 70647    simp only [neg_neg,sub_zero] at hh
 70648    have he : gronwallBound 0 M (epsilon*F.constant*‖q-r‖) (-T) =
 70649        epsilon*(F.constant*gronwallBound 0 M 1 (-T))*‖q-r‖ := by
 70650      calc
 70651        gronwallBound 0 M (epsilon*F.constant*‖q-r‖) (-T) =
 70652            (epsilon*F.constant*‖q-r‖)*gronwallBound 0 M 1 (-T) := by
 70653          simpa only [mul_one] using gronwall_zero_scaling M (epsilon*F.constant*‖q-r‖) 1 (-T)
 70654        _ = _ := by ring
 70655    rwa [he] at hh
 70656  
````
