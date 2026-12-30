<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 45 de 542 · reading edition, part 45 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 56.090 a 57.343 do um.py; bytes [3208916, 3280118) da fonte (o original exato desta faixa: `curl -L -r 3208916-3280117 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0044.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0046.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0045.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 56090  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 56091  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 56092  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 56093  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 56094  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 56095  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 56096  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 56097  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 56098  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 56099  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56100  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56101  -- ---------------------------------------------------------------------
 56102  import TGLExt.PlaneWaveConnection
 56103  
 56104  set_option autoImplicit false
 56105  set_option maxHeartbeats 12000000
 56106  set_option maxRecDepth 4096
 56107  namespace ChatgptAudit.Wave029
 56108  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56109  open scoped ContDiff Matrix.Norms.Elementwise
 56110  noncomputable section
 56111  
 56112  theorem wave_connection_linear (a c : ℝ) (x : Coordinate4) (i r j : Fin 4) :
 56113      waveConnection a c x i r j=
 56114        waveConnection a c (Pi.single 1 1) i r j*x 1+
 56115        waveConnection a c (Pi.single 2 1) i r j*x 2 := by
 56116    fin_cases i <;> fin_cases r <;> fin_cases j <;>
 56117      norm_num [waveConnection,waveTransverse,waveCovector,waveRaised,Pi.single_apply,
 56118        Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue] <;> norm_num [Fin.ext_iff]
 56119  
 56120  theorem wave_connection_jet (a c : ℝ) (x : Coordinate4) (k i : Fin 4) :
 56121      connectionFirstJet (waveConnection a c) x k i=
 56122        waveConnection a c (Pi.single k 1) i := by
 56123    ext r j
 56124    have he : (fun y => waveConnection a c y i r j)=
 56125        fun y => waveConnection a c (Pi.single 1 1) i r j*y 1+
 56126          waveConnection a c (Pi.single 2 1) i r j*y 2 := by
 56127      funext y
 56128      exact wave_connection_linear a c y i r j
 56129    have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 1 x).const_mul
 56130      (waveConnection a c (Pi.single 1 1) i r j)).add
 56131      ((hasFDerivAt_apply (𝕜 := ℝ) 2 x).const_mul (waveConnection a c (Pi.single 2 1) i r j))
 56132    change HasFDerivAt (fun y : Coordinate4 =>
 56133      waveConnection a c (Pi.single 1 1) i r j*y 1+
 56134      waveConnection a c (Pi.single 2 1) i r j*y 2) _ x at hf
 56135    change fderiv ℝ (fun y => waveConnection a c y i r j) x (Pi.single k 1)=_
 56136    rw [he,hf.fderiv,wave_connection_linear a c (Pi.single k 1) i r j]
 56137    simp only [_root_.add_apply,_root_.smul_apply,smul_eq_mul,ContinuousLinearMap.proj_apply]
 56138  
 56139  theorem wave_connection_commute (a c : ℝ) (x : Coordinate4) (i j : Fin 4) :
 56140      waveConnection a c x i*waveConnection a c x j=
 56141        waveConnection a c x j*waveConnection a c x i := by
 56142    ext r s
 56143    fin_cases i <;> fin_cases j <;> fin_cases r <;> fin_cases s <;>
 56144      norm_num [Matrix.mul_apply,Fin.sum_univ_four,waveConnection,waveTransverse,
 56145        waveCovector,waveRaised,Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 56146  
 56147  theorem wave_curvature_formula (a c : ℝ) (x : Coordinate4) (i j : Fin 4) :
 56148      coordinateCurvature (waveConnection a c) x i j=
 56149        waveConnection a c (Pi.single i 1) j-waveConnection a c (Pi.single j 1) i := by
 56150    unfold coordinateCurvature connectionCurvatureJet
 56151    rw [wave_connection_jet,wave_connection_jet,wave_connection_commute a c x i j]
 56152    abel
 56153  
 56154  theorem wave_ricci (a c : ℝ) (x : Coordinate4) :
 56155      coordinateRicci (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x=
 56156        (a+c) • Matrix.vecMulVec waveCovector waveCovector := by
 56157    rw [wave_levi_civita]
 56158    ext i j
 56159    simp only [coordinateRicci,wave_curvature_formula]
 56160    fin_cases i <;> fin_cases j <;>
 56161      norm_num [Fin.sum_univ_four,waveConnection,waveTransverse,waveCovector,waveRaised,
 56162        Pi.single_apply,Matrix.vecMulVec,Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 56163  
 56164  theorem wave_scalar_curvature (a c : ℝ) (x : Coordinate4) :
 56165      coordinateScalarCurvature (inverseFrameMetricField (waveInverseSolder a c))
 56166        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x=0 := by
 56167    simp only [coordinateScalarCurvature,wave_ricci,wave_inverse_metric_formula]
 56168    norm_num [Fin.sum_univ_four,eta4,Matrix.vecMulVec,waveCovector,waveRaised,
 56169      Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue]
 56170    norm_num [Fin.ext_iff]
 56171    ring
 56172  
 56173  theorem wave_einstein (a c : ℝ) (x : Coordinate4) :
 56174      frameEinsteinTensor (waveSolder a c) (waveInverseSolder a c) x=
 56175        (a+c) • Matrix.vecMulVec waveCovector waveCovector := by
 56176    unfold frameEinsteinTensor geometricEinsteinTensor
 56177    rw [wave_scalar_curvature,wave_ricci]
 56178    simp only [zero_div,zero_smul,sub_zero]
 56179  
 56180  theorem wave_first_curvature (a c : ℝ) (x : Coordinate4) :
 56181      coordinateCurvature (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x 1 0 1 0=a := by
 56182    rw [wave_levi_civita,wave_curvature_formula]
 56183    norm_num [waveConnection,waveTransverse,waveCovector,waveRaised,Pi.single_apply,
 56184      Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 56185  
 56186  theorem wave_second_curvature (a c : ℝ) (x : Coordinate4) :
 56187      coordinateCurvature (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x 2 0 2 0=c := by
 56188    rw [wave_levi_civita,wave_curvature_formula]
 56189    norm_num [waveConnection,waveTransverse,waveCovector,waveRaised,Pi.single_apply,
 56190      Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 56191  
 56192  theorem wave_curvature_nonzero (a c : ℝ) (ha : a≠0) (x : Coordinate4) :
 56193      coordinateCurvature (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x 1 0≠0 := by
 56194    intro h
 56195    have hh := congrArg (fun M : Tensor4 => M 1 0) h
 56196    apply ha
 56197    simpa only [wave_first_curvature,Matrix.zero_apply] using hh
 56198  
 56199  #print axioms wave_connection_linear
 56200  #print axioms wave_connection_jet
 56201  #print axioms wave_connection_commute
 56202  #print axioms wave_curvature_formula
 56203  #print axioms wave_ricci
 56204  #print axioms wave_scalar_curvature
 56205  #print axioms wave_einstein
 56206  #print axioms wave_first_curvature
 56207  #print axioms wave_second_curvature
 56208  #print axioms wave_curvature_nonzero
 56209  end
 56210  end ChatgptAudit.Wave029
 56211  ''',
 56212      "TGLExt/PlaneWaveEntropyMatching.lean":
 56213  r'''-- ---------------------------------------------------------------------
 56214  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 56215  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 56216  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
 56217  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 56218  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 56219  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 56220  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 56221  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 56222  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 56223  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 56224  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 56225  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 56226  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56227  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56228  -- ---------------------------------------------------------------------
 56229  import TGLExt.PlaneWaveMatter
 56230  
 56231  set_option autoImplicit false
 56232  set_option maxHeartbeats 8000000
 56233  set_option maxRecDepth 4096
 56234  namespace ChatgptAudit.Wave029
 56235  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56236    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Micro021 ChatgptAudit.Profile026 ChatgptAudit.Thermal025
 56237  open scoped ContDiff Matrix.Norms.Elementwise
 56238  noncomputable section
 56239  
 56240  def waveRicciScale (b : SummableAmplitude) (eta : ℝ) : ℝ :=
 56241    2*Real.pi*amplitudeCoupling b/eta
 56242  def matchedLeft (b : SummableAmplitude) (eta shear : ℝ) : ℝ := waveRicciScale b eta/2+shear
 56243  def matchedRight (b : SummableAmplitude) (eta shear : ℝ) : ℝ := waveRicciScale b eta/2-shear
 56244  def matchedSolder (b : SummableAmplitude) (eta shear : ℝ) : TensorField4 :=
 56245    waveSolder (matchedLeft b eta shear) (matchedRight b eta shear)
 56246  def matchedInverseSolder (b : SummableAmplitude) (eta shear : ℝ) : TensorField4 :=
 56247    waveInverseSolder (matchedLeft b eta shear) (matchedRight b eta shear)
 56248  
 56249  theorem matched_parameter_sum (b : SummableAmplitude) (eta shear : ℝ) :
 56250      matchedLeft b eta shear+matchedRight b eta shear=waveRicciScale b eta := by
 56251    unfold matchedLeft matchedRight
 56252    ring
 56253  
 56254  theorem wave_ricci_quad (a c : ℝ) (x d : Coordinate4) :
 56255      tensorQuad (coordinateRicci (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x) d=
 56256        (a+c)*(covectorRead waveCovector d)^2 := by
 56257    rw [wave_ricci]
 56258    simp only [tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 56259    change (a+c)*tensorQuad (Matrix.vecMulVec waveCovector waveCovector) d=_
 56260    rw [outer_tensor_quad]
 56261  
 56262  theorem wave_matter_quad (a c coupling : ℝ) (x d : Coordinate4) :
 56263      tensorQuad (waveMatter a c coupling x) d=coupling*(covectorRead waveCovector d)^2 := by
 56264    rw [wave_matter_formula]
 56265    simp only [tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 56266    change coupling*tensorQuad (Matrix.vecMulVec waveCovector waveCovector) d=_
 56267    rw [outer_tensor_quad]
 56268  
 56269  theorem wave_area_matching_of_sum (a c : ℝ) (b : SummableAmplitude) (eta : ℝ)
 56270      (heta : eta≠0) (hac : a+c=waveRicciScale b eta) (x d : Coordinate4)
 56271      (P : EquilibriumScreenData univ (frameMetricField (waveSolder a c))
 56272        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x d)
 56273      (hn : tensorQuad (frameMetricField (waveSolder a c) x) d=0) :
 56274      Tendsto (fun t => amplitudeAreaDefect b (covectorRead waveCovector d) eta
 56275        (inducedArea (frameMetricField (waveSolder a c)) P.curve P.screen.vectors) t/t^2)
 56276        (𝓝[<] 0) (𝓝 0) := by
 56277    have hG : SmoothConnectionOn univ (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) := by
 56278      rw [wave_levi_civita]
 56279      exact wave_connection_smooth a c
 56280    have ht : ∀ i j k, frameLeviCivita (waveSolder a c) (waveInverseSolder a c) x i k j=
 56281        frameLeviCivita (waveSolder a c) (waveInverseSolder a c) x j k i := by
 56282      rw [wave_levi_civita]
 56283      exact wave_connection_torsion_free a c x
 56284    apply (amplitude_area_matching_iff_ricci P
 56285      (inverseFrameMetricField (waveInverseSolder a c)) waveCovectorField b eta isOpen_univ
 56286      (frame_metric_smooth univ _ (wave_solder_smooth a c)) hG ht hn).2
 56287    change eta*tensorQuad (coordinateRicci
 56288      (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x) d=
 56289        2*Real.pi*tensorQuad (waveMatter a c (amplitudeCoupling b) x) d
 56290    rw [wave_ricci_quad,wave_matter_quad,hac]
 56291    unfold waveRicciScale
 56292    field_simp [heta]
 56293  
 56294  theorem matched_wave_area (b : SummableAmplitude) (eta shear : ℝ) (heta : eta≠0)
 56295      (x d : Coordinate4)
 56296      (P : EquilibriumScreenData univ (frameMetricField (matchedSolder b eta shear))
 56297        (frameLeviCivita (matchedSolder b eta shear) (matchedInverseSolder b eta shear)) x d)
 56298      (hn : tensorQuad (frameMetricField (matchedSolder b eta shear) x) d=0) :
 56299      Tendsto (fun t => amplitudeAreaDefect b (covectorRead waveCovector d) eta
 56300        (inducedArea (frameMetricField (matchedSolder b eta shear)) P.curve P.screen.vectors) t/t^2)
 56301        (𝓝[<] 0) (𝓝 0) :=
 56302    wave_area_matching_of_sum _ _ b eta heta (matched_parameter_sum b eta shear) x d P hn
 56303  
 56304  def matchedScreen (b : SummableAmplitude) (eta shear : ℝ) (x d : Coordinate4) (hd : d≠0)
 56305      (hn : tensorQuad (frameMetricField (matchedSolder b eta shear) x) d=0) :
 56306      EquilibriumScreenData univ (frameMetricField (matchedSolder b eta shear))
 56307        (frameLeviCivita (matchedSolder b eta shear) (matchedInverseSolder b eta shear)) x d :=
 56308    localEquilibriumScreen univ isOpen_univ _ _
 56309      (fun y _ => wave_solder_inverse _ _ y) (fun y _ => wave_inverse_solder _ _ y)
 56310      (wave_solder_smooth _ _) (wave_inverse_solder_smooth _ _) x d (mem_univ _) hd hn
 56311  
 56312  theorem matched_constructed_area (b : SummableAmplitude) (eta shear : ℝ) (heta : eta≠0)
 56313      (x d : Coordinate4) (hd : d≠0)
 56314      (hn : tensorQuad (frameMetricField (matchedSolder b eta shear) x) d=0) :
 56315      let P := matchedScreen b eta shear x d hd hn
 56316      Tendsto (fun t => amplitudeAreaDefect b (covectorRead waveCovector d) eta
 56317        (inducedArea (frameMetricField (matchedSolder b eta shear)) P.curve P.screen.vectors) t/t^2)
 56318        (𝓝[<] 0) (𝓝 0) :=
 56319    matched_wave_area b eta shear heta x d (matchedScreen b eta shear x d hd hn) hn
 56320  
 56321  theorem wave_heat_matching (a c : ℝ) (b : SummableAmplitude) (rate : ℝ) (x d : Coordinate4)
 56322      (P : EquilibriumScreenData univ (frameMetricField (waveSolder a c))
 56323        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x d)
 56324      (hn : tensorQuad (frameMetricField (waveSolder a c) x) d=0) :
 56325      Tendsto (fun t => amplitudeHeatDefect b (covectorRead waveCovector d) rate
 56326        (constructedHeat P (waveMatter a c (amplitudeCoupling b)) rate isOpen_univ
 56327          (frame_metric_smooth univ _ (wave_solder_smooth a c))
 56328          (fun i j => (wave_matter_smooth a c (amplitudeCoupling b) i j).differentiableOn (by simp))) t/t^2)
 56329        (𝓝[<] 0) (𝓝 0) :=
 56330    amplitude_heat_matching P (inverseFrameMetricField (waveInverseSolder a c)) waveCovectorField b rate
 56331      isOpen_univ (frame_metric_smooth univ _ (wave_solder_smooth a c))
 56332      (fun i j => (wave_matter_smooth a c (amplitudeCoupling b) i j).differentiableOn (by simp)) hn
 56333  
 56334  theorem matched_wave_einstein (b : SummableAmplitude) (eta shear : ℝ) (x : Coordinate4) :
 56335      frameEinsteinTensor (matchedSolder b eta shear) (matchedInverseSolder b eta shear) x=
 56336        (2*Real.pi/eta) • frameCovectorStress (matchedSolder b eta shear)
 56337          (matchedInverseSolder b eta shear) waveCovectorField (amplitudeCoupling b) x := by
 56338    change frameEinsteinTensor (waveSolder _ _) (waveInverseSolder _ _) x=
 56339      (2*Real.pi/eta) • waveMatter _ _ (amplitudeCoupling b) x
 56340    rw [wave_einstein,wave_matter_formula,matched_parameter_sum,smul_smul]
 56341    congr 1
 56342    unfold waveRicciScale
 56343    ring
 56344  
 56345  theorem matched_wave_einstein_from_area (b : SummableAmplitude) (eta shear : ℝ) (heta : eta≠0) :
 56346      ∃ cosmological : ℝ, ∀ x∈(univ : Set Coordinate4),
 56347        frameEinsteinTensor (matchedSolder b eta shear) (matchedInverseSolder b eta shear) x+
 56348          cosmological • frameMetricField (matchedSolder b eta shear) x=
 56349        (2*Real.pi/eta) • frameCovectorStress (matchedSolder b eta shear)
 56350          (matchedInverseSolder b eta shear) waveCovectorField (amplitudeCoupling b) x := by
 56351    apply einstein_from_summable_area_matching univ isOpen_univ isPreconnected_univ
 56352      (matchedSolder b eta shear) (matchedInverseSolder b eta shear) waveCovectorField b
 56353      1 eta one_ne_zero heta
 56354      (fun x _ => wave_solder_inverse _ _ x) (fun x _ => wave_inverse_solder _ _ x)
 56355      (wave_solder_smooth _ _) (wave_inverse_solder_smooth _ _) wave_covector_smooth
 56356      wave_covector_closed (wave_covector_wave _ _)
 56357    intro x hx d hd hn
 56358    exact matched_constructed_area b eta shear heta x d hd hn
 56359  
 56360  theorem wave_read_entropy_joint {α : Type} {l : Filter α}
 56361      (b : SummableAmplitude) (d : Coordinate4) (cutoff : α → ℕ) (time : α → ℝ)
 56362      (hN : Tendsto cutoff l atTop) (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ y in l, time y≠0) :
 56363      Tendsto (fun y =>
 56364        (finiteEntropy (amplitudeReadWeights b (covectorRead waveCovector d*time y) (cutoff y))-
 56365          finiteEntropy (towerW thirdThermalReference (cutoff y)))/(time y)^2) l
 56366        (𝓝 (amplitudeResponse b (covectorRead waveCovector d))) := by
 56367    simpa only [amplitude_read_entropy] using
 56368      amplitude_prefix_entropy_joint b (covectorRead waveCovector d) cutoff time hN ht hne
 56369  
 56370  theorem matched_read_area_joint {α : Type} {l : Filter α}
 56371      (b : SummableAmplitude) (eta shear : ℝ) (heta : eta≠0) (x d : Coordinate4)
 56372      (P : EquilibriumScreenData univ (frameMetricField (matchedSolder b eta shear))
 56373        (frameLeviCivita (matchedSolder b eta shear) (matchedInverseSolder b eta shear)) x d)
 56374      (hn : tensorQuad (frameMetricField (matchedSolder b eta shear) x) d=0)
 56375      (cutoff : α → ℕ) (time : α → ℝ) (hN : Tendsto cutoff l atTop)
 56376      (ht : Tendsto time l (𝓝[<] 0)) :
 56377      Tendsto (fun y =>
 56378        (finiteEntropy (amplitudeReadWeights b (covectorRead waveCovector d*time y) (cutoff y))-
 56379          finiteEntropy (towerW thirdThermalReference (cutoff y))-
 56380          eta*(inducedArea (frameMetricField (matchedSolder b eta shear)) P.curve P.screen.vectors (time y)-
 56381            inducedArea (frameMetricField (matchedSolder b eta shear)) P.curve P.screen.vectors 0))/
 56382          (time y)^2) l (𝓝 0) := by
 56383    have hread := wave_read_entropy_joint b d cutoff time hN (ht.mono_right nhdsWithin_le_nhds)
 56384      (ht.eventually past_time_nonzero)
 56385    have hglobal := (amplitude_entropy_quadratic_limit b (covectorRead waveCovector d)).comp ht
 56386    have harea := (matched_wave_area b eta shear heta x d P hn).comp ht
 56387    have h := (hread.sub hglobal).add harea
 56388    simp only [sub_self,add_zero] at h
 56389    convert h using 1
 56390    funext y
 56391    simp only [Function.comp_apply,amplitudeAreaDefect]
 56392    ring
 56393  
 56394  #print axioms matched_read_area_joint
 56395  
 56396  #print axioms waveRicciScale
 56397  #print axioms matchedSolder
 56398  #print axioms matchedInverseSolder
 56399  #print axioms matchedScreen
 56400  #print axioms matched_parameter_sum
 56401  #print axioms wave_ricci_quad
 56402  #print axioms wave_matter_quad
 56403  #print axioms wave_area_matching_of_sum
 56404  #print axioms matched_wave_area
 56405  #print axioms matched_constructed_area
 56406  #print axioms wave_heat_matching
 56407  #print axioms matched_wave_einstein
 56408  #print axioms matched_wave_einstein_from_area
 56409  #print axioms wave_read_entropy_joint
 56410  end
 56411  end ChatgptAudit.Wave029
 56412  ''',
 56413      "TGLExt/PlaneWaveMatter.lean":
 56414  r'''-- ---------------------------------------------------------------------
 56415  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 56416  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 56417  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
 56418  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 56419  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 56420  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 56421  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 56422  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 56423  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 56424  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 56425  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 56426  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 56427  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56428  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56429  -- ---------------------------------------------------------------------
 56430  import TGLExt.PlaneWaveCurvature
 56431  
 56432  set_option autoImplicit false
 56433  set_option maxHeartbeats 8000000
 56434  set_option maxRecDepth 4096
 56435  namespace ChatgptAudit.Wave029
 56436  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56437  open scoped ContDiff Matrix.Norms.Elementwise
 56438  noncomputable section
 56439  
 56440  def waveCovectorField (_x : Coordinate4) : Coordinate4 := waveCovector
 56441  def waveMatter (a c coupling : ℝ) : TensorField4 :=
 56442    frameCovectorStress (waveSolder a c) (waveInverseSolder a c) waveCovectorField coupling
 56443  
 56444  theorem wave_covector_smooth : SmoothVectorOn univ waveCovectorField :=
 56445    fun _ => contDiffOn_const
 56446  
 56447  theorem wave_covector_closed : ClosedCovectorOn univ waveCovectorField := by
 56448    intro x _ i j
 56449    simp [waveCovectorField,coordinatePartial]
 56450  
 56451  theorem wave_covector_parallel (a c : ℝ) (x : Coordinate4) (i : Fin 4) :
 56452      covectorDerivative (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 56453        waveCovectorField x i=0 := by
 56454    rw [wave_levi_civita]
 56455    ext j
 56456    simp only [covectorDerivative,vectorPartial,waveCovectorField,Pi.sub_apply]
 56457    simp only [coordinatePartial]
 56458    fin_cases i <;> fin_cases j <;>
 56459      norm_num [Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.transpose_apply,
 56460        waveConnection,waveTransverse,waveCovector,waveRaised,
 56461        Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 56462  
 56463  theorem wave_covector_wave (a c : ℝ) :
 56464      CovectorWaveOn univ (inverseFrameMetricField (waveInverseSolder a c))
 56465        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) waveCovectorField := by
 56466    intro x _
 56467    simp only [covectorDivergence,wave_covector_parallel,Pi.zero_apply,mul_zero,
 56468      Finset.sum_const_zero]
 56469  
 56470  theorem wave_matter_formula (a c coupling : ℝ) (x : Coordinate4) :
 56471      waveMatter a c coupling x=coupling • Matrix.vecMulVec waveCovector waveCovector := by
 56472    change coupling • (Matrix.vecMulVec waveCovector waveCovector-
 56473      (tensorQuad (inverseFrameMetricField (waveInverseSolder a c) x) waveCovector/2) •
 56474        frameMetricField (waveSolder a c) x)=_
 56475    rw [wave_inverse_metric_null]
 56476    simp only [zero_div,zero_smul,sub_zero]
 56477  
 56478  theorem wave_matter_smooth (a c coupling : ℝ) :
 56479      SmoothMatrixOn univ (waveMatter a c coupling) := by
 56480    have he : waveMatter a c coupling=
 56481        fun _ => coupling • Matrix.vecMulVec waveCovector waveCovector := by
 56482      funext x
 56483      exact wave_matter_formula a c coupling x
 56484    rw [he]
 56485    exact fun _ _ => contDiffOn_const
 56486  
 56487  theorem wave_matter_conserved (a c coupling : ℝ) :
 56488      ∀ x∈(univ : Set Coordinate4), ∀ j,
 56489        tensorFieldDivergence (inverseFrameMetricField (waveInverseSolder a c))
 56490          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) (waveMatter a c coupling) x j=0 :=
 56491    frame_covector_stress_conserved univ isOpen_univ (waveSolder a c) (waveInverseSolder a c)
 56492      waveCovectorField coupling
 56493      (fun x _ => wave_solder_inverse a c x) (fun x _ => wave_inverse_solder a c x)
 56494      (wave_solder_smooth a c) (wave_inverse_solder_smooth a c) wave_covector_smooth
 56495      wave_covector_closed (wave_covector_wave a c)
 56496  
 56497  theorem wave_matter_independent (a c a' c' coupling : ℝ) :
 56498      waveMatter a c coupling=waveMatter a' c' coupling := by
 56499    funext x
 56500    rw [wave_matter_formula,wave_matter_formula]
 56501  
 56502  theorem wave_matter_nonzero (a c coupling : ℝ) (hc : coupling≠0) (x : Coordinate4) :
 56503      waveMatter a c coupling x≠0 := by
 56504    intro h
 56505    have hh := congrArg (fun M : Tensor4 => M 0 0) h
 56506    rw [wave_matter_formula] at hh
 56507    apply hc
 56508    simpa [Matrix.vecMulVec,waveCovector] using hh
 56509  
 56510  theorem wave_covector_potential :
 56511      potentialCovector (fun x : Coordinate4 => x 0+x 3)=waveCovectorField := by
 56512    funext x i
 56513    have hf := (hasFDerivAt_apply (𝕜 := ℝ) 0 x).add (hasFDerivAt_apply (𝕜 := ℝ) 3 x)
 56514    change HasFDerivAt (fun y : Coordinate4 => y 0+y 3) _ x at hf
 56515    change fderiv ℝ (fun y : Coordinate4 => y 0+y 3) x (Pi.single i 1)=_
 56516    rw [hf.fderiv]
 56517    fin_cases i <;>
 56518      norm_num [waveCovectorField,waveCovector,_root_.add_apply,ContinuousLinearMap.proj_apply,
 56519        Pi.single_apply,Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue] <;> norm_num [Fin.ext_iff]
 56520  
 56521  #print axioms waveCovectorField
 56522  #print axioms waveMatter
 56523  #print axioms wave_covector_smooth
 56524  #print axioms wave_covector_closed
 56525  #print axioms wave_covector_parallel
 56526  #print axioms wave_covector_wave
 56527  #print axioms wave_matter_formula
 56528  #print axioms wave_matter_smooth
 56529  #print axioms wave_matter_conserved
 56530  #print axioms wave_matter_independent
 56531  #print axioms wave_matter_nonzero
 56532  #print axioms wave_covector_potential
 56533  end
 56534  end ChatgptAudit.Wave029
 56535  ''',
 56536      "TGLExt/PlaneWaveReconstructionControls.lean":
 56537  r'''-- ---------------------------------------------------------------------
 56538  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 56539  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 56540  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
 56541  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 56542  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 56543  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 56544  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 56545  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 56546  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 56547  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 56548  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 56549  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 56550  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56551  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56552  -- ---------------------------------------------------------------------
 56553  import TGLExt.PlaneWaveEntropyMatching
 56554  
 56555  set_option autoImplicit false
 56556  set_option maxHeartbeats 8000000
 56557  set_option maxRecDepth 4096
 56558  namespace ChatgptAudit.Wave029
 56559  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56560    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Micro021 ChatgptAudit.Profile026 ChatgptAudit.Thermal025
 56561  open scoped ContDiff Matrix.Norms.Elementwise
 56562  noncomputable section
 56563  
 56564  def waveTestDirection : Coordinate4 := ![1,1,0,0]
 56565  
 56566  theorem wave_test_nonzero : waveTestDirection≠0 := by
 56567    intro h
 56568    have hh := congrArg (fun v : Coordinate4 => v 0) h
 56569    norm_num [waveTestDirection] at hh
 56570  
 56571  theorem wave_test_null (a c : ℝ) :
 56572      tensorQuad (frameMetricField (waveSolder a c) 0) waveTestDirection=0 := by
 56573    rw [wave_metric_at_origin]
 56574    norm_num [waveTestDirection,eta4,tensorQuad,Matrix.mulVec,dotProduct,Fin.sum_univ_four,
 56575      Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue]
 56576  
 56577  theorem wave_test_frequency : covectorRead waveCovector waveTestDirection=1 := by
 56578    norm_num [covectorRead,waveCovector,waveTestDirection,dotProduct,Fin.sum_univ_four,
 56579      Matrix.cons_val_two,Matrix.cons_val_three]
 56580  
 56581  def waveOriginScreen (a c : ℝ) :
 56582      EquilibriumScreenData univ (frameMetricField (waveSolder a c))
 56583        (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) 0 waveTestDirection :=
 56584    localEquilibriumScreen univ isOpen_univ _ _
 56585      (fun x _ => wave_solder_inverse a c x) (fun x _ => wave_inverse_solder a c x)
 56586      (wave_solder_smooth a c) (wave_inverse_solder_smooth a c)
 56587      0 waveTestDirection (mem_univ _) wave_test_nonzero (wave_test_null a c)
 56588  
 56589  theorem wave_origin_area_iff (a c : ℝ) (b : SummableAmplitude) (eta : ℝ) :
 56590      Tendsto (fun t => amplitudeAreaDefect b 1 eta
 56591        (inducedArea (frameMetricField (waveSolder a c)) (waveOriginScreen a c).curve
 56592          (waveOriginScreen a c).screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 56593        eta*(a+c)=2*Real.pi*amplitudeCoupling b := by
 56594    have hG : SmoothConnectionOn univ (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) := by
 56595      rw [wave_levi_civita]
 56596      exact wave_connection_smooth a c
 56597    have ht : ∀ i j k, frameLeviCivita (waveSolder a c) (waveInverseSolder a c) 0 i k j=
 56598        frameLeviCivita (waveSolder a c) (waveInverseSolder a c) 0 j k i := by
 56599      rw [wave_levi_civita]
 56600      exact wave_connection_torsion_free a c 0
 56601    have h := amplitude_area_matching_iff_ricci (waveOriginScreen a c)
 56602      (inverseFrameMetricField (waveInverseSolder a c)) waveCovectorField b eta isOpen_univ
 56603      (frame_metric_smooth univ _ (wave_solder_smooth a c)) hG ht (wave_test_null a c)
 56604    change (Tendsto (fun t => amplitudeAreaDefect b (covectorRead waveCovector waveTestDirection) eta
 56605        (inducedArea (frameMetricField (waveSolder a c)) (waveOriginScreen a c).curve
 56606          (waveOriginScreen a c).screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 56607      eta*tensorQuad (coordinateRicci (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) 0)
 56608        waveTestDirection=2*Real.pi*tensorQuad (waveMatter a c (amplitudeCoupling b) 0) waveTestDirection) at h
 56609    simpa only [wave_ricci_quad,wave_matter_quad,wave_test_frequency,one_pow,mul_one] using h
 56610  
 56611  theorem wave_wrong_trace_refused (a c : ℝ) (b : SummableAmplitude) (eta : ℝ)
 56612      (hbad : eta*(a+c)≠2*Real.pi*amplitudeCoupling b) :
 56613      ¬Tendsto (fun t => amplitudeAreaDefect b 1 eta
 56614        (inducedArea (frameMetricField (waveSolder a c)) (waveOriginScreen a c).curve
 56615          (waveOriginScreen a c).screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) :=
 56616    fun h => hbad ((wave_origin_area_iff a c b eta).mp h)
 56617  
 56618  theorem matched_ricci_independent (b : SummableAmplitude) (eta s s' : ℝ) :
 56619      coordinateRicci (frameLeviCivita (matchedSolder b eta s) (matchedInverseSolder b eta s))=
 56620        coordinateRicci (frameLeviCivita (matchedSolder b eta s') (matchedInverseSolder b eta s')) := by
 56621    funext x
 56622    change coordinateRicci (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x=
 56623      coordinateRicci (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x
 56624    rw [wave_ricci,wave_ricci,matched_parameter_sum,matched_parameter_sum]
 56625  
 56626  theorem matched_curvature_difference (b : SummableAmplitude) (eta shear : ℝ) (x : Coordinate4) :
 56627      coordinateCurvature (frameLeviCivita (matchedSolder b eta shear) (matchedInverseSolder b eta shear)) x 1 0 1 0-
 56628        coordinateCurvature (frameLeviCivita (matchedSolder b eta shear) (matchedInverseSolder b eta shear)) x 2 0 2 0=
 56629        2*shear := by
 56630    change coordinateCurvature (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x 1 0 1 0-
 56631      coordinateCurvature (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x 2 0 2 0=_
 56632    rw [wave_first_curvature,wave_second_curvature]
 56633    unfold matchedLeft matchedRight
 56634    ring
 56635  
 56636  theorem matched_curvature_distinguishes (b : SummableAmplitude) (eta s s' : ℝ) (hs : s≠s')
 56637      (x : Coordinate4) :
 56638      coordinateCurvature (frameLeviCivita (matchedSolder b eta s) (matchedInverseSolder b eta s)) x 1 0 1 0≠
 56639        coordinateCurvature (frameLeviCivita (matchedSolder b eta s') (matchedInverseSolder b eta s')) x 1 0 1 0 := by
 56640    change coordinateCurvature (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x 1 0 1 0≠
 56641      coordinateCurvature (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x 1 0 1 0
 56642    rw [wave_first_curvature,wave_first_curvature]
 56643    unfold matchedLeft
 56644    exact fun h => hs (by linarith)
 56645  
 56646  theorem matched_metrics_agree_at_origin (b : SummableAmplitude) (eta s s' : ℝ) :
 56647      frameMetricField (matchedSolder b eta s) 0=frameMetricField (matchedSolder b eta s') 0 := by
 56648    change frameMetricField (waveSolder _ _) 0=frameMetricField (waveSolder _ _) 0
 56649    rw [wave_metric_at_origin,wave_metric_at_origin]
 56650  
 56651  theorem zero_wave_ricci_scale (eta : ℝ) : waveRicciScale zeroAmplitude eta=0 := by
 56652    simp [waveRicciScale,amplitudeCoupling,amplitudeMass,zeroAmplitude]
 56653  
 56654  theorem zero_wave_vacuum (eta shear : ℝ) (x : Coordinate4) :
 56655      coordinateRicci (frameLeviCivita (matchedSolder zeroAmplitude eta shear)
 56656        (matchedInverseSolder zeroAmplitude eta shear)) x=0 := by
 56657    change coordinateRicci (frameLeviCivita (waveSolder _ _) (waveInverseSolder _ _)) x=0
 56658    rw [wave_ricci,matched_parameter_sum,zero_wave_ricci_scale,zero_smul]
 56659  
 56660  theorem zero_wave_nonflat (eta shear : ℝ) (hs : shear≠0) (x : Coordinate4) :
 56661      coordinateCurvature (frameLeviCivita (matchedSolder zeroAmplitude eta shear)
 56662        (matchedInverseSolder zeroAmplitude eta shear)) x 1 0≠0 := by
 56663    apply wave_curvature_nonzero
 56664    simpa only [matchedLeft,zero_wave_ricci_scale,zero_div,zero_add] using hs
 56665  
 56666  theorem geometric_wave_matter_nonzero (eta shear : ℝ) (x : Coordinate4) :
 56667      frameCovectorStress (matchedSolder geometricAmplitude eta shear)
 56668        (matchedInverseSolder geometricAmplitude eta shear) waveCovectorField
 56669          (amplitudeCoupling geometricAmplitude) x≠0 :=
 56670    wave_matter_nonzero _ _ _ geometric_coupling_positive.ne' x
 56671  
 56672  theorem geometric_wave_curved (eta : ℝ) (heta : eta≠0) (x : Coordinate4) :
 56673      coordinateCurvature (frameLeviCivita (matchedSolder geometricAmplitude eta 0)
 56674        (matchedInverseSolder geometricAmplitude eta 0)) x 1 0≠0 := by
 56675    apply wave_curvature_nonzero
 56676    change waveRicciScale geometricAmplitude eta/2+0≠0
 56677    rw [add_zero]
 56678    apply div_ne_zero
 56679    · exact div_ne_zero
 56680        (mul_ne_zero (mul_ne_zero (by norm_num) Real.pi_ne_zero) geometric_coupling_positive.ne') heta
 56681    · norm_num
 56682  
 56683  theorem state_alone_not_curvature_coordinate (b : SummableAmplitude) (eta t : ℝ) :
 56684      ¬∃ F : ((TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) → ℂ) → ℝ,
 56685        ∀ shear : ℝ, F (amplitudeState b t)=
 56686          coordinateCurvature (frameLeviCivita (matchedSolder b eta shear)
 56687            (matchedInverseSolder b eta shear)) 0 1 0 1 0 := by
 56688    rintro ⟨F,hF⟩
 56689    have h := (hF 0).symm.trans (hF 1)
 56690    exact matched_curvature_distinguishes b eta 0 1 (by norm_num) 0 h
 56691  
 56692  theorem zero_eta_nonzero_source_refused (a c : ℝ) (b : SummableAmplitude)
 56693      (hb : amplitudeCoupling b≠0) :
 56694      ¬Tendsto (fun t => amplitudeAreaDefect b 1 0
 56695        (inducedArea (frameMetricField (waveSolder a c)) (waveOriginScreen a c).curve
 56696          (waveOriginScreen a c).screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 56697    apply wave_wrong_trace_refused
 56698    rw [zero_mul]
 56699    exact Ne.symm (mul_ne_zero (mul_ne_zero (by norm_num) Real.pi_ne_zero) hb)
 56700  
 56701  #print axioms zero_eta_nonzero_source_refused
 56702  
 56703  #print axioms waveOriginScreen
 56704  #print axioms wave_test_nonzero
 56705  #print axioms wave_test_null
 56706  #print axioms wave_test_frequency
 56707  #print axioms wave_origin_area_iff
 56708  #print axioms wave_wrong_trace_refused
 56709  #print axioms matched_ricci_independent
 56710  #print axioms matched_curvature_difference
 56711  #print axioms matched_curvature_distinguishes
 56712  #print axioms matched_metrics_agree_at_origin
 56713  #print axioms zero_wave_ricci_scale
 56714  #print axioms zero_wave_vacuum
 56715  #print axioms zero_wave_nonflat
 56716  #print axioms geometric_wave_matter_nonzero
 56717  #print axioms geometric_wave_curved
 56718  #print axioms state_alone_not_curvature_coordinate
 56719  end
 56720  end ChatgptAudit.Wave029
 56721  ''',
 56722      "TGLExt/PlaneWaveSolder.lean":
 56723  r'''-- ---------------------------------------------------------------------
 56724  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 56725  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 56726  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
 56727  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 56728  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 56729  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 56730  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 56731  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 56732  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 56733  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 56734  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 56735  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 56736  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56737  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56738  -- ---------------------------------------------------------------------
 56739  import TGLExt.SummableGravityControls
 56740  
 56741  set_option autoImplicit false
 56742  set_option maxHeartbeats 8000000
 56743  set_option maxRecDepth 4096
 56744  namespace ChatgptAudit.Wave029
 56745  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56746  open scoped ContDiff Matrix.Norms.Elementwise
 56747  noncomputable section
 56748  
 56749  def waveCovector : Coordinate4 := ![1,0,0,1]
 56750  def waveRaised : Coordinate4 := ![1,0,0,-1]
 56751  def waveNilpotent : Tensor4 := Matrix.vecMulVec waveRaised waveCovector
 56752  def waveProfile (a c : ℝ) (x : Coordinate4) : ℝ := a*(x 1)^2+c*(x 2)^2
 56753  def waveSolder (a c : ℝ) (x : Coordinate4) : Tensor4 :=
 56754    1+(waveProfile a c x/2) • waveNilpotent
 56755  def waveInverseSolder (a c : ℝ) (x : Coordinate4) : Tensor4 :=
 56756    1-(waveProfile a c x/2) • waveNilpotent
 56757  
 56758  theorem wave_covector_nonzero : waveCovector ≠ 0 := by
 56759    intro h
 56760    have hh := congrArg (fun v : Coordinate4 => v 0) h
 56761    norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,waveCovector] at hh
 56762  
 56763  theorem wave_nilpotent_square : waveNilpotent*waveNilpotent=0 := by
 56764    ext i j
 56765    fin_cases i <;> fin_cases j <;>
 56766      norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,waveNilpotent,waveCovector,waveRaised,Matrix.vecMulVec,Matrix.mul_apply,Fin.sum_univ_four]
 56767  
 56768  theorem wave_solder_inverse (a c : ℝ) (x : Coordinate4) :
 56769      waveSolder a c x*waveInverseSolder a c x=1 := by
 56770    unfold waveSolder waveInverseSolder
 56771    rw [add_mul,mul_sub,one_mul,one_mul,mul_sub,mul_one,Matrix.smul_mul,Matrix.mul_smul,
 56772      wave_nilpotent_square,smul_zero,smul_zero,sub_zero]
 56773    abel
 56774  
 56775  theorem wave_inverse_solder (a c : ℝ) (x : Coordinate4) :
 56776      waveInverseSolder a c x*waveSolder a c x=1 := by
 56777    unfold waveSolder waveInverseSolder
 56778    rw [sub_mul,one_mul,mul_add,mul_one,Matrix.smul_mul,Matrix.mul_smul,
 56779      wave_nilpotent_square,smul_zero,smul_zero,add_zero]
 56780    abel
 56781  
 56782  theorem wave_metric_formula (a c : ℝ) (x : Coordinate4) :
 56783      frameMetricField (waveSolder a c) x=
 56784        eta4+waveProfile a c x • Matrix.vecMulVec waveCovector waveCovector := by
 56785    ext i j
 56786    fin_cases i <;> fin_cases j <;>
 56787      norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,frameMetricField,waveSolder,waveNilpotent,waveCovector,waveRaised,
 56788        eta4,Matrix.mul_apply,Fin.sum_univ_four,Matrix.vecMulVec] <;> norm_num [Fin.ext_iff] <;> ring
 56789  
 56790  theorem wave_inverse_metric_formula (a c : ℝ) (x : Coordinate4) :
 56791      inverseFrameMetricField (waveInverseSolder a c) x=
 56792        eta4-waveProfile a c x • Matrix.vecMulVec waveRaised waveRaised := by
 56793    ext i j
 56794    fin_cases i <;> fin_cases j <;>
 56795      norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,inverseFrameMetricField,waveInverseSolder,waveNilpotent,waveCovector,waveRaised,
 56796        eta4,Matrix.mul_apply,Fin.sum_univ_four,Matrix.vecMulVec] <;> norm_num [Fin.ext_iff] <;> ring
 56797  
 56798  theorem wave_profile_smooth (a c : ℝ) : ContDiff ℝ ∞ (waveProfile a c) := by
 56799    unfold waveProfile
 56800    fun_prop
 56801  
 56802  theorem wave_solder_smooth (a c : ℝ) : SmoothMatrixOn univ (waveSolder a c) := by
 56803    intro i j
 56804    change ContDiffOn ℝ ∞ (fun x => (1 : Tensor4) i j+
 56805      waveProfile a c x/2*waveNilpotent i j) univ
 56806    have h : ContDiffOn ℝ ∞ (waveProfile a c) univ := (wave_profile_smooth a c).contDiffOn
 56807    fun_prop
 56808  
 56809  theorem wave_inverse_solder_smooth (a c : ℝ) : SmoothMatrixOn univ (waveInverseSolder a c) := by
 56810    intro i j
 56811    change ContDiffOn ℝ ∞ (fun x => (1 : Tensor4) i j-
 56812      waveProfile a c x/2*waveNilpotent i j) univ
 56813    have h : ContDiffOn ℝ ∞ (waveProfile a c) univ := (wave_profile_smooth a c).contDiffOn
 56814    fun_prop
 56815  
 56816  theorem wave_profile_partial (a c : ℝ) (x : Coordinate4) (i : Fin 4) :
 56817      coordinatePartial (waveProfile a c) x i=
 56818        2*a*x 1*(Pi.single i (1:ℝ) : Coordinate4) 1+
 56819        2*c*x 2*(Pi.single i (1:ℝ) : Coordinate4) 2 := by
 56820    have hf := (((hasFDerivAt_apply (𝕜 := ℝ) 1 x).pow 2).const_mul a).add
 56821      (((hasFDerivAt_apply (𝕜 := ℝ) 2 x).pow 2).const_mul c)
 56822    change HasFDerivAt (fun y : Coordinate4 => a*(y 1)^2+c*(y 2)^2) _ x at hf
 56823    unfold coordinatePartial waveProfile
 56824    rw [hf.fderiv]
 56825    simp only [_root_.add_apply,_root_.smul_apply,smul_eq_mul,
 56826      ContinuousLinearMap.proj_apply]
 56827    norm_num
 56828    ring
 56829  
 56830  theorem wave_metric_at_origin (a c : ℝ) :
 56831      frameMetricField (waveSolder a c) 0=eta4 := by
 56832    rw [wave_metric_formula]
 56833    simp [waveProfile]
 56834  
 56835  theorem wave_inverse_metric_null (a c : ℝ) (x : Coordinate4) :
 56836      tensorQuad (inverseFrameMetricField (waveInverseSolder a c) x) waveCovector=0 := by
 56837    rw [wave_inverse_metric_formula]
 56838    norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,tensorQuad,Matrix.mulVec,dotProduct,Fin.sum_univ_four,eta4,
 56839      Matrix.vecMulVec,waveCovector,waveRaised]
 56840    norm_num [Fin.ext_iff]
 56841  
 56842  #print axioms waveCovector
 56843  #print axioms waveRaised
 56844  #print axioms waveSolder
 56845  #print axioms waveInverseSolder
 56846  #print axioms wave_covector_nonzero
 56847  #print axioms wave_nilpotent_square
 56848  #print axioms wave_solder_inverse
 56849  #print axioms wave_inverse_solder
 56850  #print axioms wave_metric_formula
 56851  #print axioms wave_inverse_metric_formula
 56852  #print axioms wave_profile_smooth
 56853  #print axioms wave_solder_smooth
 56854  #print axioms wave_inverse_solder_smooth
 56855  #print axioms wave_profile_partial
 56856  #print axioms wave_metric_at_origin
 56857  #print axioms wave_inverse_metric_null
 56858  end
 56859  end ChatgptAudit.Wave029
 56860  ''',
 56861      # ===== v319: ENTREGAS 027..028 DA BANCADA CHATGPT (06/09/2026) — 16 pedras =====
 56862      # 027: equivalencia unitaria entre GNS de perfis com afinidade positiva; TRANSPORTE MODULAR com dominios
 56863      # (Tomita de Phi no Hilbert original: S, J, Delta, JS = Delta^{1/2}; grupo modular fortemente continuo que
 56864      # preserva fator e estado; instancia nao trivial: autovalor 5/7 no perfil gradual). 028: resposta global
 56865      # finita sem corte (amplitude somavel, estado fiel), limite conjunto corte/tempo, contraexemplo HARMONICO
 56866      # (entropia relativa finita, incremento modular e entropia divergentes), einstein_from_summable_area_matching.
 56867      # [REAL/INPUT/OPEN]: lei de area microscopica NAO derivada da torre; selecao fisica, H3, assinatura, globalizacao.
 56868      # Auditoria: hashes 100%; 2/2 auditores; recompilacao independente 16/16 trio; guarda de colisao.
 56869      "TGLExt/ProfileFactorTransport.lean":
 56870  r'''-- ---------------------------------------------------------------------
 56871  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 56872  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 56873  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 56874  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 56875  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 56876  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 56877  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 56878  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 56879  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 56880  --   assinatura e globalizacao seguem INPUT/OPEN.
 56881  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 56882  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 56883  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56884  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56885  -- ---------------------------------------------------------------------
 56886  import TGLExt.ProfileGNSUnitary
 56887  
 56888  set_option autoImplicit false
 56889  set_option maxHeartbeats 16000000
 56890  namespace ChatgptAudit.Transport027
 56891  open Matrix Filter Topology Set TGLExt ChatgptAudit.Profile026
 56892  noncomputable section
 56893  
 56894  theorem star_equiv_centralizer_transport
 56895      {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
 56896      [NormedAddCommGroup F] [InnerProductSpace ℂ F] [CompleteSpace F]
 56897      (e : (E →L[ℂ] E) ≃⋆ₐ[ℂ] (F →L[ℂ] F))
 56898      (s : Set (E →L[ℂ] E)) (t : Set (F →L[ℂ] F))
 56899      (hst : ∀ a, a∈s ↔ e a∈t) (a : E →L[ℂ] E) :
 56900      a∈StarSubalgebra.centralizer ℂ s ↔ e a∈StarSubalgebra.centralizer ℂ t := by
 56901    simp only [StarSubalgebra.mem_centralizer_iff]
 56902    constructor
 56903    · intro ha b hb
 56904      have hpre : e.symm b∈s := (hst _).mpr (by simpa only [StarAlgEquiv.apply_symm_apply] using hb)
 56905      obtain ⟨h1,h2⟩ := ha (e.symm b) hpre
 56906      exact ⟨by simpa only [map_mul,StarAlgEquiv.apply_symm_apply] using congrArg e h1,
 56907        by simpa only [map_mul,map_star,StarAlgEquiv.apply_symm_apply] using congrArg e h2⟩
 56908    · intro ha b hb
 56909      obtain ⟨h1,h2⟩ := ha (e b) ((hst b).mp hb)
 56910      constructor
 56911      · apply e.injective
 56912        change e (b*a)=e (a*b)
 56913        simpa only [map_mul] using h1
 56914      · apply e.injective
 56915        change e (star b*a)=e (a*star b)
 56916        simpa only [map_mul,map_star] using h2
 56917  
 56918  def profileFactorConjugation (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 56919      (TowerHilbert Q →L[ℂ] TowerHilbert Q) ≃⋆ₐ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 56920    (profileGNSUnitary P Q hpos).conjStarAlgEquiv
 56921  
 56922  theorem profile_factor_conjugation_apply (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56923      (A : TowerHilbert Q →L[ℂ] TowerHilbert Q) (x : TowerHilbert P) :
 56924      profileFactorConjugation P Q hpos A x=
 56925        profileGNSUnitary P Q hpos (A ((profileGNSUnitary P Q hpos).symm x)) := rfl
 56926  
 56927  theorem profile_factor_conjugation_local (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56928      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 56929      profileFactorConjugation P Q hpos (towerPi Q a)=towerPi P a := by
 56930    ext x
 56931    rw [profile_factor_conjugation_apply,profile_gns_unitary_intertwines,
 56932      LinearIsometryEquiv.apply_symm_apply]
 56933  
 56934  theorem profile_factor_conjugation_tower (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56935      (A : TowerHilbert Q →L[ℂ] TowerHilbert Q) :
 56936      A∈towerImage Q ↔ profileFactorConjugation P Q hpos A∈towerImage P := by
 56937    constructor
 56938    · rintro ⟨N,a,rfl⟩
 56939      rw [profile_factor_conjugation_local]
 56940      exact towerPi_mem_towerImage _
 56941    · rintro ⟨N,a,ha⟩
 56942      refine ⟨N,a,?_⟩
 56943      apply (profileFactorConjugation P Q hpos).injective
 56944      change profileFactorConjugation P Q hpos A=profileFactorConjugation P Q hpos (towerPi Q a)
 56945      rw [ha,profile_factor_conjugation_local]
 56946  
 56947  theorem profile_factor_conjugation_iff (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56948      (A : TowerHilbert Q →L[ℂ] TowerHilbert Q) :
 56949      A∈theFactorObject Q ↔ profileFactorConjugation P Q hpos A∈theFactorObject P :=
 56950    star_equiv_centralizer_transport (profileFactorConjugation P Q hpos) _ _
 56951      (star_equiv_centralizer_transport (profileFactorConjugation P Q hpos) _ _
 56952        (profile_factor_conjugation_tower P Q hpos)) A
 56953  
 56954  theorem profile_factor_inverse_mem (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56955      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P) :
 56956      (profileFactorConjugation P Q hpos).symm A∈theFactorObject Q := by
 56957    apply (profile_factor_conjugation_iff P Q hpos _).mpr
 56958    simpa only [StarAlgEquiv.apply_symm_apply] using hA
 56959  
 56960  theorem profile_factor_conjugation_vector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56961      (A : TowerHilbert Q →L[ℂ] TowerHilbert Q) :
 56962      profileFactorConjugation P Q hpos A (globalProfileVector P Q hpos)=
 56963        profileGNSUnitary P Q hpos (A (hOmega Q)) := by
 56964    rw [profile_factor_conjugation_apply,←profile_gns_unitary_omega,
 56965      LinearIsometryEquiv.symm_apply_apply]
 56966  
 56967  theorem profile_factor_state_transport (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 56968      (A : TowerHilbert Q →L[ℂ] TowerHilbert Q) :
 56969      globalProfileState P Q hpos (profileFactorConjugation P Q hpos A)=omegaState Q A := by
 56970    change inner ℂ (globalProfileVector P Q hpos)
 56971      (profileFactorConjugation P Q hpos A (globalProfileVector P Q hpos))=_
 56972    rw [profile_factor_conjugation_vector,←profile_gns_unitary_omega,
 56973      LinearIsometryEquiv.inner_map_map]
 56974    rfl
 56975  
 56976  #print axioms star_equiv_centralizer_transport
 56977  #print axioms profileFactorConjugation
 56978  #print axioms profile_factor_conjugation_apply
 56979  #print axioms profile_factor_conjugation_local
 56980  #print axioms profile_factor_conjugation_tower
 56981  #print axioms profile_factor_conjugation_iff
 56982  #print axioms profile_factor_inverse_mem
 56983  #print axioms profile_factor_conjugation_vector
 56984  #print axioms profile_factor_state_transport
 56985  end
 56986  end ChatgptAudit.Transport027
 56987  ''',
 56988      "TGLExt/ProfileFlowTransport.lean":
 56989  r'''-- ---------------------------------------------------------------------
 56990  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 56991  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 56992  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 56993  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 56994  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 56995  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 56996  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 56997  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 56998  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 56999  --   assinatura e globalizacao seguem INPUT/OPEN.
 57000  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57001  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57002  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57003  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57004  -- ---------------------------------------------------------------------
 57005  import TGLExt.ProfileModularTransport
 57006  
 57007  set_option autoImplicit false
 57008  set_option maxHeartbeats 600000
 57009  namespace ChatgptAudit.Transport027
 57010  open Matrix Filter Topology Set TGLExt ChatgptAudit.Profile026
 57011  noncomputable section
 57012  
 57013  def profileModularFlow (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (t : ℝ) :
 57014      TowerHilbert P ≃ₗᵢ[ℂ] TowerHilbert P :=
 57015    (profileGNSUnitary P Q hpos).symm.trans ((modularFlowUnitary Q t).trans (profileGNSUnitary P Q hpos))
 57016  
 57017  theorem profile_flow_apply (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57018      (t : ℝ) (x : TowerHilbert P) :
 57019      profileModularFlow P Q hpos t x=profileGNSUnitary P Q hpos
 57020        (modularFlow Q t ((profileGNSUnitary P Q hpos).symm x)) := rfl
 57021  
 57022  theorem profile_flow_on_unitary (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57023      (t : ℝ) (x : TowerHilbert Q) :
 57024      profileModularFlow P Q hpos t (profileGNSUnitary P Q hpos x)=
 57025        profileGNSUnitary P Q hpos (modularFlow Q t x) := by
 57026    rw [profile_flow_apply,LinearIsometryEquiv.symm_apply_apply]
 57027  
 57028  theorem profile_flow_group (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57029      (s t : ℝ) (x : TowerHilbert P) :
 57030      profileModularFlow P Q hpos s (profileModularFlow P Q hpos t x)=profileModularFlow P Q hpos (s+t) x := by
 57031    simp only [profile_flow_apply,LinearIsometryEquiv.symm_apply_apply,modularFlow_group]
 57032  
 57033  theorem profile_flow_zero (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57034      (x : TowerHilbert P) : profileModularFlow P Q hpos 0 x=x := by
 57035    rw [profile_flow_apply,modularFlow_zero_time,LinearIsometryEquiv.apply_symm_apply]
 57036  
 57037  theorem profile_flow_fixes_vector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (t : ℝ) :
 57038      profileModularFlow P Q hpos t (globalProfileVector P Q hpos)=globalProfileVector P Q hpos := by
 57039    rw [←profile_gns_unitary_omega,profile_flow_on_unitary,modularFlow_fixes_omega]
 57040  
 57041  theorem profile_flow_strongly_continuous (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57042      (x : TowerHilbert P) : Continuous (fun t : ℝ => profileModularFlow P Q hpos t x) := by
 57043    change Continuous (fun t => profileGNSUnitary P Q hpos (modularFlow Q t ((profileGNSUnitary P Q hpos).symm x)))
 57044    exact (profileGNSUnitary P Q hpos).continuous.comp (modularFlow_strongly_continuous _)
 57045  
 57046  def profileFlowConjugation (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (t : ℝ) :
 57047      (TowerHilbert P →L[ℂ] TowerHilbert P) ≃⋆ₐ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 57048    (profileModularFlow P Q hpos t).conjStarAlgEquiv
 57049  
 57050  theorem profile_flow_conjugation_eq (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57051      (t : ℝ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 57052      profileFlowConjugation P Q hpos t A=
 57053        profileFactorConjugation P Q hpos
 57054          (modularConjugation Q t ((profileFactorConjugation P Q hpos).symm A)) := by
 57055    ext x
 57056    rfl
 57057  
 57058  theorem profile_flow_preserves_factor (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57059      (t : ℝ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 57060      A∈theFactorObject P ↔ profileFlowConjugation P Q hpos t A∈theFactorObject P := by
 57061    rw [profile_flow_conjugation_eq,←profile_factor_conjugation_iff,←modularConjugation_preserves_factor]
 57062    simpa only [StarAlgEquiv.apply_symm_apply] using
 57063      (profile_factor_conjugation_iff P Q hpos ((profileFactorConjugation P Q hpos).symm A)).symm
 57064  
 57065  theorem profile_flow_preserves_state (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57066      (t : ℝ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 57067      globalProfileState P Q hpos (profileFlowConjugation P Q hpos t A)=globalProfileState P Q hpos A := by
 57068    rw [profile_flow_conjugation_eq,profile_factor_state_transport,modularConjugation_preserves_state]
 57069    simpa only [StarAlgEquiv.apply_symm_apply] using
 57070      (profile_factor_state_transport P Q hpos ((profileFactorConjugation P Q hpos).symm A)).symm
 57071  
 57072  theorem profile_flow_local_conjugation (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57073      (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57074      profileFlowConjugation P Q hpos t (towerPi P a)=towerPi P (flowLevel Q t N a) := by
 57075    rw [profile_flow_conjugation_eq,←profile_factor_conjugation_local P Q hpos N a,
 57076      StarAlgEquiv.symm_apply_apply,modularConjugation_local,profile_factor_conjugation_local]
 57077  
 57078  theorem profile_flow_local_vector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57079      (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57080      profileModularFlow P Q hpos t (towerPi P a (globalProfileVector P Q hpos))=
 57081        towerPi P (flowLevel Q t N a) (globalProfileVector P Q hpos) := by
 57082    rw [←profile_gns_unitary_local P Q hpos N a,profile_flow_on_unitary,
 57083      modularFlow_coe,flowPre_tof,profile_gns_unitary_local]
 57084  
 57085  def profileEigenvector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57086      (N : ℕ) (i j : chainIdx N) : TowerHilbert P :=
 57087    profileGNSUnitary P Q hpos (localEigenvector Q N i j)
 57088  
 57089  theorem profile_eigenvector_mem_delta (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57090      (N : ℕ) (i j : chainIdx N) :
 57091      profileEigenvector P Q hpos N i j∈(profileDeltaOperator P Q hpos).domain := by
 57092    change (profileGNSUnitary P Q hpos).symm
 57093      (profileGNSUnitary P Q hpos (localEigenvector Q N i j))∈modularSquareDomain Q
 57094    rw [LinearIsometryEquiv.symm_apply_apply]
 57095    exact localEigenvector_mem N i j
 57096  
 57097  theorem profile_delta_eigenvector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57098      (N : ℕ) (i j : chainIdx N) :
 57099      profileDeltaOperator P Q hpos ⟨profileEigenvector P Q hpos N i j,profile_eigenvector_mem_delta P Q hpos N i j⟩=
 57100        (localEigenvalue Q N i j:ℂ) • profileEigenvector P Q hpos N i j := by
 57101    have hi : unitaryPartialInput (profileGNSUnitary P Q hpos) (towerDeltaClosed Q)
 57102        ⟨profileEigenvector P Q hpos N i j,profile_eigenvector_mem_delta P Q hpos N i j⟩=
 57103        (⟨localEigenvector Q N i j,localEigenvector_mem N i j⟩ : modularSquareDomain Q) := by
 57104      apply Subtype.ext
 57105      exact (profileGNSUnitary P Q hpos).symm_apply_apply _
 57106    change profileGNSUnitary P Q hpos (towerDeltaClosed Q
 57107      (unitaryPartialInput (profileGNSUnitary P Q hpos) (towerDeltaClosed Q)
 57108        ⟨profileEigenvector P Q hpos N i j,profile_eigenvector_mem_delta P Q hpos N i j⟩))=_
 57109    rw [hi]
 57110    exact (congrArg (profileGNSUnitary P Q hpos) (delta_eigenvector (P := Q) N i j)).trans
 57111      ((profileGNSUnitary P Q hpos).map_smul (localEigenvalue Q N i j : ℂ) (localEigenvector Q N i j))
 57112  
 57113  theorem profile_flow_eigenvector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57114      (t : ℝ) (N : ℕ) (i j : chainIdx N) :
 57115      profileModularFlow P Q hpos t (profileEigenvector P Q hpos N i j)=
 57116        modularPhase t (Real.log (localEigenvalue Q N i j)) • profileEigenvector P Q hpos N i j := by
 57117    rw [profileEigenvector,profile_flow_on_unitary,modularFlow_eigenvector,map_smul]
 57118  
 57119  theorem profile_flow_spectral_unique (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57120      (t : ℝ) (T : TowerHilbert P →L[ℂ] TowerHilbert P)
 57121      (hT : ∀ (N : ℕ) (i j : chainIdx N), T (profileEigenvector P Q hpos N i j)=
 57122        modularPhase t (Real.log (localEigenvalue Q N i j)) • profileEigenvector P Q hpos N i j)
 57123      (x : TowerHilbert P) : T x=profileModularFlow P Q hpos t x := by
 57124    let e := profileGNSUnitary P Q hpos
 57125    let R := (profileFactorConjugation P Q hpos).symm T
 57126    have hr : ∀ (N : ℕ) (i j : chainIdx N), R (localEigenvector Q N i j)=
 57127        modularPhase t (Real.log (localEigenvalue Q N i j)) • localEigenvector Q N i j := by
 57128      intro N i j
 57129      apply e.injective
 57130      change e (e.symm (T (e (localEigenvector Q N i j))))=
 57131        e (modularPhase t (Real.log (localEigenvalue Q N i j)) • localEigenvector Q N i j)
 57132      rw [e.apply_symm_apply,e.map_smul]
 57133      exact hT N i j
 57134    calc
 57135      T x=profileFactorConjugation P Q hpos R x := by
 57136        change T x=profileFactorConjugation P Q hpos ((profileFactorConjugation P Q hpos).symm T) x
 57137        rw [StarAlgEquiv.apply_symm_apply]
 57138      _=e (R (e.symm x)) := profile_factor_conjugation_apply P Q hpos R x
 57139      _=e (modularFlow Q t (e.symm x)) := by rw [modularFlow_spectral_unique t R hr]
 57140      _=profileModularFlow P Q hpos t x := rfl
 57141  
 57142  #print axioms profileModularFlow
 57143  #print axioms profile_flow_apply
 57144  #print axioms profile_flow_on_unitary
 57145  #print axioms profile_flow_group
 57146  #print axioms profile_flow_zero
 57147  #print axioms profile_flow_fixes_vector
 57148  #print axioms profile_flow_strongly_continuous
 57149  #print axioms profileFlowConjugation
 57150  #print axioms profile_flow_conjugation_eq
 57151  #print axioms profile_flow_preserves_factor
 57152  #print axioms profile_flow_preserves_state
 57153  #print axioms profile_flow_local_conjugation
 57154  #print axioms profile_flow_local_vector
 57155  #print axioms profile_eigenvector_mem_delta
 57156  #print axioms profile_delta_eigenvector
 57157  #print axioms profile_flow_eigenvector
 57158  #print axioms profile_flow_spectral_unique
 57159  end
 57160  end ChatgptAudit.Transport027
 57161  ''',
 57162      "TGLExt/ProfileGNSPre.lean":
 57163  r'''-- ---------------------------------------------------------------------
 57164  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57165  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57166  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57167  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57168  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57169  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57170  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57171  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57172  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57173  --   assinatura e globalizacao seguem INPUT/OPEN.
 57174  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57175  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57176  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57177  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57178  -- ---------------------------------------------------------------------
 57179  import TGLExt.GlobalProfileControls
 57180  import TGLExt.NoNormalTrace
 57181  
 57182  set_option autoImplicit false
 57183  set_option maxHeartbeats 16000000
 57184  namespace ChatgptAudit.Transport027
 57185  open Matrix Filter Topology Set TGLExt ChatgptAudit.Profile026
 57186  noncomputable section
 57187  
 57188  def profileGNSPre (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57189      TowerPre Q → TowerHilbert P :=
 57190    Quotient.lift (fun p : TowerPt => towerPi P p.2 (globalProfileVector P Q hpos)) (by
 57191      intro x y h
 57192      obtain ⟨K,hx,hy,he⟩ := h
 57193      rw [←towerPi_compat hx x.2,he,towerPi_compat])
 57194  
 57195  theorem profile_gns_pre_tof (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57196      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57197      profileGNSPre P Q hpos (tof Q N a)=towerPi P a (globalProfileVector P Q hpos) := rfl
 57198  
 57199  theorem profile_gns_pre_add (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57200      (x y : TowerPre Q) :
 57201      profileGNSPre P Q hpos (x+y)=profileGNSPre P Q hpos x+profileGNSPre P Q hpos y := by
 57202    obtain ⟨N,a,rfl⟩ := exists_tof x
 57203    obtain ⟨M,b,rfl⟩ := exists_tof y
 57204    rw [tof_add_at (show N≤N⊔M from le_sup_left) (show M≤N⊔M from le_sup_right),
 57205      profile_gns_pre_tof,towerPi_add,towerPi_compat,towerPi_compat,
 57206      profile_gns_pre_tof,profile_gns_pre_tof]
 57207    rfl
 57208  
 57209  theorem profile_gns_pre_smul (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57210      (c : ℂ) (x : TowerPre Q) :
 57211      profileGNSPre P Q hpos (c • x)=c • profileGNSPre P Q hpos x := by
 57212    obtain ⟨N,a,rfl⟩ := exists_tof x
 57213    rw [tof_smul,profile_gns_pre_tof,towerPi_smul,profile_gns_pre_tof]
 57214    rfl
 57215  
 57216  theorem profile_gns_local_inner (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57217      (N : ℕ) (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57218      inner ℂ (towerPi P a (globalProfileVector P Q hpos))
 57219        (towerPi P b (globalProfileVector P Q hpos))=tInner Q N a b := by
 57220    have hh := global_profile_state_local P Q hpos N (aᴴ*b)
 57221    change inner ℂ (globalProfileVector P Q hpos)
 57222      (towerPi P (aᴴ*b) (globalProfileVector P Q hpos))=tState Q N (aᴴ*b) at hh
 57223    rw [towerPi_mul,towerPi_star,mul_apply_eq_comp,ContinuousLinearMap.adjoint_inner_right] at hh
 57224    exact hh
 57225  
 57226  theorem profile_gns_pre_inner (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57227      (x y : TowerPre Q) :
 57228      inner ℂ (profileGNSPre P Q hpos x) (profileGNSPre P Q hpos y)=inner ℂ x y := by
 57229    obtain ⟨N,a,rfl⟩ := exists_tof x
 57230    obtain ⟨M,b,rfl⟩ := exists_tof y
 57231    rw [profile_gns_pre_tof,profile_gns_pre_tof,towerPre_inner_def,
 57232      innerPre_tof_at (show N≤N⊔M from le_sup_left) (show M≤N⊔M from le_sup_right),
 57233      ←profile_gns_local_inner P Q hpos (N⊔M),towerPi_compat,towerPi_compat]
 57234  
 57235  theorem profile_gns_pre_norm (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57236      (x : TowerPre Q) : ‖profileGNSPre P Q hpos x‖=‖x‖ := by
 57237    have hs : ‖profileGNSPre P Q hpos x‖^2=‖x‖^2 := by
 57238      rw [norm_sq_eq_re_inner (𝕜 := ℂ),norm_sq_eq_re_inner (𝕜 := ℂ),profile_gns_pre_inner]
 57239    nlinarith [norm_nonneg (profileGNSPre P Q hpos x),norm_nonneg x]
 57240  
 57241  def profileGNSPreIsometry (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57242      TowerPre Q →ₗᵢ[ℂ] TowerHilbert P where
 57243    toFun := profileGNSPre P Q hpos
 57244    map_add' := profile_gns_pre_add P Q hpos
 57245    map_smul' := profile_gns_pre_smul P Q hpos
 57246    norm_map' := profile_gns_pre_norm P Q hpos
 57247  
 57248  theorem profile_gns_pre_left (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57249      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (x : TowerPre Q) :
 57250      profileGNSPre P Q hpos (lmulPre Q a x)=towerPi P a (profileGNSPre P Q hpos x) := by
 57251    obtain ⟨M,b,rfl⟩ := exists_tof x
 57252    rw [lmulPre_tof_at (show N≤N⊔M from le_sup_left) (show M≤N⊔M from le_sup_right),
 57253      profile_gns_pre_tof,towerPi_mul,towerPi_compat,towerPi_compat,
 57254      mul_apply_eq_comp,profile_gns_pre_tof]
 57255  
 57256  #print axioms profileGNSPre
 57257  #print axioms profile_gns_pre_tof
 57258  #print axioms profile_gns_pre_add
 57259  #print axioms profile_gns_pre_smul
 57260  #print axioms profile_gns_local_inner
 57261  #print axioms profile_gns_pre_inner
 57262  #print axioms profile_gns_pre_norm
 57263  #print axioms profileGNSPreIsometry
 57264  #print axioms profile_gns_pre_left
 57265  end
 57266  end ChatgptAudit.Transport027
 57267  ''',
 57268      "TGLExt/ProfileGNSUnitary.lean":
 57269  r'''-- ---------------------------------------------------------------------
 57270  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57271  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57272  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57273  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57274  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57275  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57276  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57277  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57278  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57279  --   assinatura e globalizacao seguem INPUT/OPEN.
 57280  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57281  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57282  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57283  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57284  -- ---------------------------------------------------------------------
 57285  import TGLExt.ProfileGNSPre
 57286  
 57287  set_option autoImplicit false
 57288  set_option maxHeartbeats 16000000
 57289  namespace ChatgptAudit.Transport027
 57290  open Matrix Filter Topology Set TGLExt UniformSpace ChatgptAudit.Profile026
 57291  noncomputable section
 57292  
 57293  def profileGNSMap (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57294      TowerHilbert Q → TowerHilbert P :=
 57295    Completion.extension (profileGNSPre P Q hpos)
 57296  
 57297  theorem profile_gns_map_coe (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57298      (x : TowerPre Q) :
 57299      profileGNSMap P Q hpos (x : TowerHilbert Q)=profileGNSPre P Q hpos x :=
 57300    Completion.extension_coe (profileGNSPreIsometry P Q hpos).isometry.uniformContinuous x
 57301  
 57302  theorem profile_gns_map_continuous (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57303      Continuous (profileGNSMap P Q hpos) := Completion.continuous_extension
 57304  
 57305  theorem profile_gns_map_add (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57306      (x y : TowerHilbert Q) :
 57307      profileGNSMap P Q hpos (x+y)=profileGNSMap P Q hpos x+profileGNSMap P Q hpos y := by
 57308    refine Completion.induction_on₂ x y (isClosed_eq
 57309      ((profile_gns_map_continuous P Q hpos).comp (continuous_fst.add continuous_snd))
 57310      (((profile_gns_map_continuous P Q hpos).comp continuous_fst).add
 57311        ((profile_gns_map_continuous P Q hpos).comp continuous_snd))) ?_
 57312    intro a b
 57313    rw [←Completion.coe_add,profile_gns_map_coe,profile_gns_pre_add,
 57314      profile_gns_map_coe,profile_gns_map_coe]
 57315  
 57316  theorem profile_gns_map_smul (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57317      (c : ℂ) (x : TowerHilbert Q) :
 57318      profileGNSMap P Q hpos (c • x)=c • profileGNSMap P Q hpos x := by
 57319    refine Completion.induction_on x (isClosed_eq
 57320      ((profile_gns_map_continuous P Q hpos).comp (continuous_const.smul continuous_id))
 57321      (continuous_const.smul (profile_gns_map_continuous P Q hpos))) ?_
 57322    intro a
 57323    rw [←Completion.coe_smul,profile_gns_map_coe,profile_gns_pre_smul,profile_gns_map_coe]
 57324  
 57325  theorem profile_gns_map_norm (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57326      (x : TowerHilbert Q) : ‖profileGNSMap P Q hpos x‖=‖x‖ := by
 57327    refine Completion.induction_on x (isClosed_eq
 57328      (continuous_norm.comp (profile_gns_map_continuous P Q hpos)) continuous_norm) ?_
 57329    intro a
 57330    rw [profile_gns_map_coe,profile_gns_pre_norm,Completion.norm_coe]
 57331  
 57332  def profileGNSIsometry (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57333      TowerHilbert Q →ₗᵢ[ℂ] TowerHilbert P where
 57334    toFun := profileGNSMap P Q hpos
 57335    map_add' := profile_gns_map_add P Q hpos
 57336    map_smul' := profile_gns_map_smul P Q hpos
 57337    norm_map' := profile_gns_map_norm P Q hpos
 57338  
 57339  theorem profile_gns_map_intertwines (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57340      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (x : TowerHilbert Q) :
 57341      profileGNSMap P Q hpos (towerPi Q a x)=towerPi P a (profileGNSMap P Q hpos x) := by
 57342    refine Completion.induction_on x (isClosed_eq
 57343      ((profile_gns_map_continuous P Q hpos).comp (towerPi Q a).continuous)
````
