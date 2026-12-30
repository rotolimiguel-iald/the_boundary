<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 47 de 542 · reading edition, part 47 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 58.654 a 59.913 do um.py; bytes [3350884, 3422042) da fonte (o original exato desta faixa: `curl -L -r 3350884-3422041 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0046.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0048.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0047.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 58654      (b : SummableAmplitude) (eta : ℝ) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 58655      (hG : SmoothConnectionOn U Gamma) (ht : ∀ i j k, Gamma x i k j=Gamma x j k i)
 58656      (hn : tensorQuad (g x) d=0) :
 58657      Tendsto (fun t => amplitudeAreaDefect b (covectorRead (w x) d) eta
 58658        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 58659        eta*tensorQuad (coordinateRicci Gamma x) d=
 58660          2*Real.pi*tensorQuad (covectorStressField g gInv w (amplitudeCoupling b) x) d := by
 58661    rw [past_zero_limit_iff _ _ (amplitude_area_defect_limit P b (covectorRead (w x) d) eta hU hg hG ht),
 58662      amplitude_response_null_stress b (g x) (gInv x) (w x) d hn]
 58663    change -Real.pi*tensorQuad (covectorStressField g gInv w (amplitudeCoupling b) x) d+
 58664      eta*tensorQuad (coordinateRicci Gamma x) d/2=0 ↔ _
 58665    constructor <;> intro h <;> nlinarith only [h]
 58666  
 58667  theorem amplitude_balance_from_matching (b : SummableAmplitude) (frequency rate eta : ℝ)
 58668      (area heat : ℝ → ℝ)
 58669      (hheat : Tendsto (fun t => amplitudeHeatDefect b frequency rate heat t/t^2) (𝓝[<] 0) (𝓝 0))
 58670      (harea : Tendsto (fun t => amplitudeAreaDefect b frequency eta area t/t^2) (𝓝[<] 0) (𝓝 0)) :
 58671      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0) (𝓝 0) := by
 58672    have h := (hheat.add (harea.const_mul (rate/(2*Real.pi)))).add
 58673      ((amplitude_relative_quadratic_limit b frequency).const_mul (rate/(2*Real.pi)))
 58674    have he : (fun t => horizonBalancePrimitive rate eta area heat t/t^2)=
 58675        (fun t => amplitudeHeatDefect b frequency rate heat t/t^2+
 58676          rate/(2*Real.pi)*(amplitudeAreaDefect b frequency eta area t/t^2)+
 58677          rate/(2*Real.pi)*(amplitudeRelativeEntropy b (frequency*t)/t^2)) := by
 58678      funext t
 58679      unfold horizonBalancePrimitive amplitudeHeatDefect amplitudeAreaDefect amplitudeEntropyIncrement
 58680      ring
 58681    rw [he]
 58682    simpa only [mul_zero,add_zero] using h
 58683  
 58684  theorem einstein_from_summable_area_matching
 58685      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 58686      (A B : TensorField4) (w : CovectorField4) (b : SummableAmplitude)
 58687      (rate eta : ℝ) (hrate : rate≠0) (heta : eta≠0)
 58688      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 58689      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w)
 58690      (hclosed : ClosedCovectorOn U w)
 58691      (hwave : CovectorWaveOn U (inverseFrameMetricField B) (frameLeviCivita A B) w)
 58692      (harea : ∀ x (hx : x∈U) d (hd : d≠0) (hn : tensorQuad (frameMetricField A x) d=0),
 58693        let P := localEquilibriumScreen U hU A B hAB hBA hA hB x d hx hd hn
 58694        Tendsto (fun t => amplitudeAreaDefect b (covectorRead (w x) d) eta
 58695          (inducedArea (frameMetricField A) P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 58696      ∃ cosmological : ℝ, ∀ x∈U, frameEinsteinTensor A B x+cosmological • frameMetricField A x=
 58697        (2*Real.pi/eta) • frameCovectorStress A B w (amplitudeCoupling b) x := by
 58698    let T := frameCovectorStress A B w (amplitudeCoupling b)
 58699    have hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U :=
 58700      covector_stress_field_differentiable U _ _ w _ (frame_metric_smooth U A hA)
 58701        (inverse_frame_metric_smooth U B hB) hw
 58702    have hsT : ∀ x∈U, (T x)ᵀ=T x :=
 58703      fun x _ => covector_stress_symmetric _ _ _ _ (frame_metric_symmetric A x)
 58704    apply einstein_from_constructed_clausius U hU A B hAB hBA hA hB T hT rate eta hconn hrate heta hsT
 58705      (frame_covector_stress_conserved U hU A B w _ hAB hBA hA hB hw hclosed hwave)
 58706    intro x hx d hd hn
 58707    let P := localEquilibriumScreen U hU A B hAB hBA hA hB x d hx hd hn
 58708    exact amplitude_balance_from_matching b (covectorRead (w x) d) rate eta
 58709      (inducedArea (frameMetricField A) P.curve P.screen.vectors)
 58710      (constructedHeat P T rate hU (frame_metric_smooth U A hA) hT)
 58711      (amplitude_heat_matching P (inverseFrameMetricField B) w b rate hU (frame_metric_smooth U A hA) hT hn)
 58712      (harea x hx d hd hn)
 58713  
 58714  #print axioms amplitude_coupling_nonnegative
 58715  #print axioms amplitude_response_null_stress
 58716  #print axioms amplitude_heat_defect_limit
 58717  #print axioms amplitude_heat_matching
 58718  #print axioms amplitude_area_defect_limit
 58719  #print axioms amplitude_area_matching_iff_ricci
 58720  #print axioms amplitude_balance_from_matching
 58721  #print axioms einstein_from_summable_area_matching
 58722  end
 58723  end ChatgptAudit.Response028
 58724  ''',
 58725      "TGLExt/SummableGravityControls.lean":
 58726  r'''-- ---------------------------------------------------------------------
 58727  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58728  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58729  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58730  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58731  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58732  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58733  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58734  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58735  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58736  --   assinatura e globalizacao seguem INPUT/OPEN.
 58737  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58738  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58739  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58740  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58741  -- ---------------------------------------------------------------------
 58742  import TGLExt.SummableGravityBridge
 58743  
 58744  set_option autoImplicit false
 58745  set_option maxHeartbeats 6000000
 58746  namespace ChatgptAudit.Response028
 58747  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Coherent023
 58748    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Screen014
 58749    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 58750  open scoped ContDiff Matrix.Norms.Elementwise
 58751  noncomputable section
 58752  
 58753  def geometricAmplitude : SummableAmplitude where
 58754    value n := (1/24)*(1/2)^n
 58755    nonnegative n := by positivity
 58756    bound n := by
 58757      have hp : (1/2:ℝ)^n≤1 := pow_le_one₀ (by norm_num) (by norm_num)
 58758      nlinarith
 58759    summable := (summable_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/2) (by norm_num)).mul_left (1/24)
 58760  
 58761  def zeroAmplitude : SummableAmplitude where
 58762    value _ := 0
 58763    nonnegative _ := le_rfl
 58764    bound _ := by norm_num
 58765    summable := summable_zero
 58766  
 58767  theorem geometric_amplitude_positive (n : ℕ) : 0<geometricAmplitude.value n := by
 58768    change 0<(1/24:ℝ)*(1/2)^n
 58769    positivity
 58770  
 58771  theorem geometric_amplitude_mass : amplitudeMass geometricAmplitude=1/12 := by
 58772    change (∑' n : ℕ, (1/24:ℝ)*(1/2)^n)=1/12
 58773    rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/2) (by norm_num)]
 58774    norm_num
 58775  
 58776  theorem geometric_amplitude_square_mass : amplitudeSquareMass geometricAmplitude=1/432 := by
 58777    change (∑' n : ℕ, ((1/24:ℝ)*(1/2)^n)^2)=1/432
 58778    have he : ∀ n : ℕ, ((1/24:ℝ)*(1/2)^n)^2=(1/576)*(1/4)^n := by
 58779      intro n
 58780      rw [mul_pow,←pow_mul,Nat.mul_comm n 2,pow_mul]
 58781      norm_num
 58782    simp_rw [he]
 58783    rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num : (0:ℝ)≤1/4) (by norm_num)]
 58784    norm_num
 58785  
 58786  theorem geometric_coupling : amplitudeCoupling geometricAmplitude=Real.log 2/(12*Real.pi) := by
 58787    rw [amplitudeCoupling,geometric_amplitude_mass]
 58788    ring
 58789  
 58790  theorem geometric_coupling_positive : 0<amplitudeCoupling geometricAmplitude := by
 58791    rw [geometric_coupling]
 58792    exact div_pos (Real.log_pos (by norm_num)) (by positivity)
 58793  
 58794  theorem geometric_profile_changes_every_site (t : ℝ) (ht : t≠0) (n : ℕ) :
 58795      (amplitudeProfile geometricAmplitude t).w n≠thirdThermalReference.w n := by
 58796    have h : (amplitudeProfile geometricAmplitude t).w n-1/3<0 := by
 58797      rw [amplitude_profile_deviation]
 58798      exact mul_neg_of_neg_of_pos (neg_neg_of_pos (regular_parameter_positive t ht)) (geometric_amplitude_positive n)
 58799    exact ne_of_lt (sub_neg.mp h)
 58800  
 58801  theorem geometric_state_not_reference (t : ℝ) (ht : t≠0) :
 58802      amplitudeState geometricAmplitude t≠omegaState thirdThermalReference := by
 58803    intro he
 58804    have h := congrArg Complex.re (congrFun he
 58805      (towerPi thirdThermalReference (N := 0) (Matrix.single 0 0 (1:ℂ))))
 58806    rw [amplitude_state_local,omegaState_pi,tState_single_diag,tState_single_diag] at h
 58807    exact geometric_profile_changes_every_site t ht 0 h
 58808  
 58809  theorem geometric_joint_entropy {α : Type} {l : Filter α} (frequency : ℝ)
 58810      (cutoff : α → ℕ) (time : α → ℝ) (hN : Tendsto cutoff l atTop)
 58811      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 58812      Tendsto (fun x => prefixEntropyIncrement thirdThermalReference
 58813        (amplitudeProfile geometricAmplitude (frequency*time x)) (cutoff x)/(time x)^2) l
 58814        (𝓝 (-(Real.log 2/12)*frequency^2)) := by
 58815    have h := amplitude_prefix_entropy_joint geometricAmplitude frequency cutoff time hN ht hne
 58816    have he : amplitudeResponse geometricAmplitude frequency= -(Real.log 2/12)*frequency^2 := by
 58817      rw [amplitudeResponse,geometric_amplitude_mass]
 58818      ring
 58819    rwa [he] at h
 58820  
 58821  theorem site_profiles_eq_of_weights (P Q : SiteProfile) (h : P.w=Q.w) : P=Q := by
 58822    cases P
 58823    cases Q
 58824    cases h
 58825    rfl
 58826  
 58827  theorem zero_amplitude_profile (t : ℝ) : amplitudeProfile zeroAmplitude t=thirdThermalReference := by
 58828    apply site_profiles_eq_of_weights
 58829    funext n
 58830    simp only [amplitudeProfile,zeroAmplitude,thirdThermalReference,zero_mul,sub_zero]
 58831  
 58832  theorem zero_amplitude_state (t : ℝ)
 58833      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) :
 58834      amplitudeState zeroAmplitude t A=omegaState thirdThermalReference A := by
 58835    have h : ∀ (Q : SiteProfile) (hp : 0<profileAffinityLimit thirdThermalReference Q),
 58836        Q=thirdThermalReference → globalProfileState thirdThermalReference Q hp A=omegaState thirdThermalReference A := by
 58837      intro Q hp hQ
 58838      subst Q
 58839      unfold globalProfileState
 58840      rw [global_profile_vector_same]
 58841      rfl
 58842    exact h _ _ (zero_amplitude_profile t)
 58843  
 58844  theorem zero_amplitude_response (frequency : ℝ) : amplitudeResponse zeroAmplitude frequency=0 := by
 58845    simp [amplitudeResponse,amplitudeMass,zeroAmplitude]
 58846  
 58847  theorem zero_amplitude_entropy (t : ℝ) : amplitudeEntropyIncrement zeroAmplitude t=0 := by
 58848    have hD : amplitudeRelativeEntropy zeroAmplitude t=0 := by
 58849      unfold amplitudeRelativeEntropy
 58850      rw [zero_amplitude_profile]
 58851      simp [profileRelativeTotal,siteRelativeEntropy,relative_entropy_self]
 58852    rw [amplitudeEntropyIncrement,hD,sub_zero]
 58853    simp [amplitudeModularIncrement,amplitudeMass,zeroAmplitude]
 58854  
 58855  def amplitudeFlatMatter (b : SummableAmplitude) : TensorField4 :=
 58856    frameCovectorStress flatSolder flatSolder constantTimeCovector (amplitudeCoupling b)
 58857  
 58858  theorem amplitude_flat_matter_smooth (b : SummableAmplitude) : SmoothMatrixOn univ (amplitudeFlatMatter b) :=
 58859    frame_covector_stress_smooth univ flatSolder flatSolder constantTimeCovector (amplitudeCoupling b)
 58860      flat_solder_smooth flat_solder_smooth constant_time_smooth
 58861  
 58862  theorem amplitude_flat_matter_conserved (b : SummableAmplitude) : ∀ x∈(univ : Set Coordinate4), ∀ j,
 58863      tensorFieldDivergence (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder)
 58864        (amplitudeFlatMatter b) x j=0 :=
 58865    frame_covector_stress_conserved univ isOpen_univ flatSolder flatSolder constantTimeCovector
 58866      (amplitudeCoupling b) flat_solder_inverse flat_solder_inverse flat_solder_smooth
 58867      flat_solder_smooth constant_time_smooth constant_time_closed constant_time_wave
 58868  
 58869  theorem amplitude_flat_null_value (b : SummableAmplitude) :
 58870      tensorQuad (amplitudeFlatMatter b 0) horizonControlDirection=amplitudeCoupling b := by
 58871    change tensorQuad (covectorStress _ _ _ _) horizonControlDirection=_
 58872    rw [covector_stress_null _ _ _ _ _ flat_control_null]
 58873    norm_num [covectorRead,constantTimeCovector,timeCovector,horizonControlDirection,dotProduct,
 58874      Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 58875  
 58876  theorem amplitude_flat_heat_matching (b : SummableAmplitude) :
 58877      Tendsto (fun t => amplitudeHeatDefect b (covectorRead (constantTimeCovector 0) horizonControlDirection)
 58878        1 (constructedHeat flatConstructedScreen (amplitudeFlatMatter b) 1 isOpen_univ
 58879          (frame_metric_smooth univ flatSolder flat_solder_smooth)
 58880          (fun i j => (amplitude_flat_matter_smooth b i j).differentiableOn (by simp))) t/t^2)
 58881        (𝓝[<] 0) (𝓝 0) :=
 58882    amplitude_heat_matching flatConstructedScreen (inverseFrameMetricField flatSolder) constantTimeCovector
 58883      b 1 isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 58884      (fun i j => (amplitude_flat_matter_smooth b i j).differentiableOn (by simp)) flat_control_null
 58885  
 58886  theorem geometric_flat_area_not_matching (eta : ℝ) :
 58887      ¬Tendsto (fun t => amplitudeAreaDefect geometricAmplitude
 58888        (covectorRead (constantTimeCovector 0) horizonControlDirection) eta
 58889        (inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 58890          flatConstructedScreen.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 58891    have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 58892      rw [flat_connection_zero]
 58893      exact fun _ _ _ => contDiffOn_const
 58894    have ht : ∀ i j k, frameLeviCivita flatSolder flatSolder 0 i k j=
 58895        frameLeviCivita flatSolder flatSolder 0 j k i := by
 58896      simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 58897    intro hh
 58898    have he := (amplitude_area_matching_iff_ricci flatConstructedScreen
 58899      (inverseFrameMetricField flatSolder) constantTimeCovector geometricAmplitude eta isOpen_univ
 58900      (frame_metric_smooth univ flatSolder flat_solder_smooth) hG ht flat_control_null).mp hh
 58901    change eta*tensorQuad (coordinateRicci (frameLeviCivita flatSolder flatSolder) 0)
 58902      horizonControlDirection=2*Real.pi*tensorQuad (amplitudeFlatMatter geometricAmplitude 0) horizonControlDirection at he
 58903    rw [flat_ricci_zero,amplitude_flat_null_value] at he
 58904    have hp : 0<2*Real.pi*amplitudeCoupling geometricAmplitude := by
 58905      exact mul_pos (mul_pos (by norm_num) Real.pi_pos) geometric_coupling_positive
 58906    have hz : tensorQuad (0 : Tensor4) horizonControlDirection=0 := by simp [tensorQuad]
 58907    rw [hz,mul_zero] at he
 58908    linarith only [he,hp]
 58909  
 58910  #print axioms geometricAmplitude
 58911  #print axioms zeroAmplitude
 58912  #print axioms geometric_amplitude_positive
 58913  #print axioms geometric_amplitude_mass
 58914  #print axioms geometric_amplitude_square_mass
 58915  #print axioms geometric_coupling
 58916  #print axioms geometric_coupling_positive
 58917  #print axioms geometric_profile_changes_every_site
 58918  #print axioms geometric_state_not_reference
 58919  #print axioms geometric_joint_entropy
 58920  #print axioms site_profiles_eq_of_weights
 58921  #print axioms zero_amplitude_profile
 58922  #print axioms zero_amplitude_state
 58923  #print axioms zero_amplitude_response
 58924  #print axioms zero_amplitude_entropy
 58925  #print axioms amplitude_flat_matter_smooth
 58926  #print axioms amplitude_flat_matter_conserved
 58927  #print axioms amplitude_flat_null_value
 58928  #print axioms amplitude_flat_heat_matching
 58929  #print axioms geometric_flat_area_not_matching
 58930  end
 58931  end ChatgptAudit.Response028
 58932  ''',
 58933      "TGLExt/SummableProfileCurve.lean":
 58934  r'''-- ---------------------------------------------------------------------
 58935  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58936  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58937  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58938  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58939  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58940  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58941  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58942  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58943  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58944  --   assinatura e globalizacao seguem INPUT/OPEN.
 58945  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58946  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58947  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58948  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58949  -- ---------------------------------------------------------------------
 58950  import TGLExt.HarmonicEnergyObstruction
 58951  
 58952  set_option autoImplicit false
 58953  set_option maxHeartbeats 4000000
 58954  namespace ChatgptAudit.Response028
 58955  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 58956    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 58957  noncomputable section
 58958  
 58959  structure SummableAmplitude where
 58960    value : ℕ → ℝ
 58961    nonnegative : ∀ n, 0 ≤ value n
 58962    bound : ∀ n, value n≤1/12
 58963    summable : Summable value
 58964  
 58965  def amplitudeMass (b : SummableAmplitude) : ℝ := ∑' n, b.value n
 58966  def amplitudeSquareMass (b : SummableAmplitude) : ℝ := ∑' n, (b.value n)^2
 58967  def regularParameter (t : ℝ) : ℝ := t^2/(1+t^2)
 58968  
 58969  theorem amplitude_square_summable (b : SummableAmplitude) :
 58970      Summable (fun n => (b.value n)^2) := by
 58971    apply Summable.of_nonneg_of_le (fun _ => sq_nonneg _) _ b.summable
 58972    intro n
 58973    have hn := b.nonnegative n
 58974    have hb := b.bound n
 58975    nlinarith
 58976  
 58977  theorem amplitude_mass_nonnegative (b : SummableAmplitude) : 0 ≤ amplitudeMass b :=
 58978    tsum_nonneg b.nonnegative
 58979  
 58980  theorem amplitude_square_mass_nonnegative (b : SummableAmplitude) : 0 ≤ amplitudeSquareMass b :=
 58981    tsum_nonneg (fun _ => sq_nonneg _)
 58982  
 58983  theorem amplitude_prefix_le_mass (b : SummableAmplitude) (N : ℕ) :
 58984      (∑ n∈Finset.range (N+1), b.value n)≤amplitudeMass b :=
 58985    b.summable.sum_le_tsum _ (fun n _ => b.nonnegative n)
 58986  
 58987  theorem amplitude_square_prefix_le_mass (b : SummableAmplitude) (N : ℕ) :
 58988      (∑ n∈Finset.range (N+1), (b.value n)^2)≤amplitudeSquareMass b :=
 58989    (amplitude_square_summable b).sum_le_tsum _ (fun _ _ => sq_nonneg _)
 58990  
 58991  theorem amplitude_prefix_tendsto (b : SummableAmplitude) :
 58992      Tendsto (fun N => ∑ n∈Finset.range (N+1), b.value n) atTop (𝓝 (amplitudeMass b)) :=
 58993    b.summable.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
 58994  
 58995  theorem regular_parameter_nonnegative (t : ℝ) : 0 ≤ regularParameter t := by
 58996    unfold regularParameter
 58997    positivity
 58998  
 58999  theorem regular_parameter_lt_one (t : ℝ) : regularParameter t<1 := by
 59000    unfold regularParameter
 59001    apply (div_lt_one (by positivity : 0<1+t^2)).mpr
 59002    linarith
 59003  
 59004  theorem regular_parameter_le_square (t : ℝ) : regularParameter t≤t^2 := by
 59005    unfold regularParameter
 59006    apply (div_le_iff₀ (by positivity : 0<1+t^2)).mpr
 59007    nlinarith [sq_nonneg (t^2)]
 59008  
 59009  theorem regular_parameter_zero : regularParameter 0=0 := by norm_num [regularParameter]
 59010  
 59011  theorem regular_parameter_positive (t : ℝ) (ht : t≠0) : 0<regularParameter t := by
 59012    exact div_pos (sq_pos_of_ne_zero ht) (by positivity)
 59013  
 59014  def amplitudeProfile (b : SummableAmplitude) (t : ℝ) : SiteProfile where
 59015    w n := 1/3-b.value n*regularParameter t
 59016    pos n := by
 59017      have hm := mul_le_of_le_one_right (b.nonnegative n) (regular_parameter_lt_one t).le
 59018      have hb := b.bound n
 59019      linarith
 59020    lt_one n := by
 59021      have hn := mul_nonneg (b.nonnegative n) (regular_parameter_nonnegative t)
 59022      linarith
 59023  
 59024  theorem amplitude_profile_deviation (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 59025      (amplitudeProfile b t).w n-1/3= -regularParameter t*b.value n := by
 59026    change 1/3-b.value n*regularParameter t-1/3=_
 59027    ring
 59028  
 59029  theorem amplitude_profile_square_summable (b : SummableAmplitude) (t : ℝ) :
 59030      Summable (fun n => ((amplitudeProfile b t).w n-1/3)^2) := by
 59031    apply ((amplitude_square_summable b).mul_left ((regularParameter t)^2)).congr
 59032    intro n
 59033    rw [amplitude_profile_deviation]
 59034    ring
 59035  
 59036  theorem amplitude_profile_affinity_positive (b : SummableAmplitude) (t : ℝ) :
 59037      0<profileAffinityLimit thirdThermalReference (amplitudeProfile b t) := by
 59038    apply profile_square_summable_positive _ _ (9/4)
 59039    · intro n
 59040      exact binary_third_affinity_bound _ ((amplitudeProfile b t).pos n) ((amplitudeProfile b t).lt_one n)
 59041    · apply (amplitude_profile_square_summable b t).congr
 59042      intro n
 59043      change ((amplitudeProfile b t).w n-1/3)^2=(1/3-(amplitudeProfile b t).w n)^2
 59044      ring
 59045  
 59046  def amplitudeVector (b : SummableAmplitude) (t : ℝ) : TowerHilbert thirdThermalReference :=
 59047    globalProfileVector _ _ (amplitude_profile_affinity_positive b t)
 59048  
 59049  def amplitudeState (b : SummableAmplitude) (t : ℝ)
 59050      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) : ℂ :=
 59051    globalProfileState _ _ (amplitude_profile_affinity_positive b t) A
 59052  
 59053  def amplitudeUnitary (b : SummableAmplitude) (t : ℝ) :
 59054      TowerHilbert (amplitudeProfile b t) ≃ₗᵢ[ℂ] TowerHilbert thirdThermalReference :=
 59055    profileGNSUnitary _ _ (amplitude_profile_affinity_positive b t)
 59056  
 59057  theorem amplitude_vector_norm (b : SummableAmplitude) (t : ℝ) : ‖amplitudeVector b t‖=1 :=
 59058    global_profile_vector_norm _ _ _
 59059  
 59060  theorem amplitude_state_local (b : SummableAmplitude) (t : ℝ) (N : ℕ)
 59061      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 59062      amplitudeState b t (towerPi thirdThermalReference a)=tState (amplitudeProfile b t) N a :=
 59063    global_profile_state_local _ _ _ N a
 59064  
 59065  theorem amplitude_state_faithful (b : SummableAmplitude) (t : ℝ)
 59066      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 59067      (hA : A∈theFactorObject thirdThermalReference) (hz : amplitudeState b t (star A*A)=0) : A=0 :=
 59068    global_profile_state_faithful _ _ _ A hA hz
 59069  
 59070  theorem amplitude_unitary_omega (b : SummableAmplitude) (t : ℝ) :
 59071      amplitudeUnitary b t (hOmega (amplitudeProfile b t))=amplitudeVector b t :=
 59072    profile_gns_unitary_omega _ _ _
 59073  
 59074  #print axioms amplitude_square_summable
 59075  #print axioms amplitude_mass_nonnegative
 59076  #print axioms amplitude_square_mass_nonnegative
 59077  #print axioms amplitude_prefix_le_mass
 59078  #print axioms amplitude_square_prefix_le_mass
 59079  #print axioms amplitude_prefix_tendsto
 59080  #print axioms regular_parameter_nonnegative
 59081  #print axioms regular_parameter_lt_one
 59082  #print axioms regular_parameter_le_square
 59083  #print axioms regular_parameter_zero
 59084  #print axioms regular_parameter_positive
 59085  #print axioms amplitudeProfile
 59086  #print axioms amplitude_profile_deviation
 59087  #print axioms amplitude_profile_square_summable
 59088  #print axioms amplitude_profile_affinity_positive
 59089  #print axioms amplitudeVector
 59090  #print axioms amplitudeState
 59091  #print axioms amplitudeUnitary
 59092  #print axioms amplitude_vector_norm
 59093  #print axioms amplitude_state_local
 59094  #print axioms amplitude_state_faithful
 59095  #print axioms amplitude_unitary_omega
 59096  end
 59097  end ChatgptAudit.Response028
 59098  ''',
 59099      "TGLExt/SummableStateThermodynamics.lean":
 59100  r'''-- ---------------------------------------------------------------------
 59101  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 59102  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 59103  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 59104  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 59105  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 59106  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 59107  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 59108  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 59109  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 59110  --   assinatura e globalizacao seguem INPUT/OPEN.
 59111  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 59112  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 59113  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59114  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59115  -- ---------------------------------------------------------------------
 59116  import TGLExt.SummableProfileCurve
 59117  
 59118  set_option autoImplicit false
 59119  set_option maxHeartbeats 4000000
 59120  namespace ChatgptAudit.Response028
 59121  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 59122    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 59123  noncomputable section
 59124  
 59125  def amplitudeModularIncrement (b : SummableAmplitude) (t : ℝ) : ℝ :=
 59126    -Real.log 2*amplitudeMass b*regularParameter t
 59127  
 59128  def amplitudeRelativeEntropy (b : SummableAmplitude) (t : ℝ) : ℝ :=
 59129    profileRelativeTotal thirdThermalReference (amplitudeProfile b t)
 59130  
 59131  def amplitudeEntropyIncrement (b : SummableAmplitude) (t : ℝ) : ℝ :=
 59132    amplitudeModularIncrement b t-amplitudeRelativeEntropy b t
 59133  
 59134  def amplitudeReadWeights (b : SummableAmplitude) (t : ℝ) (N : ℕ) (i : chainIdx N) : ℝ :=
 59135    (amplitudeState b t (towerPi thirdThermalReference (Matrix.single i i (1:ℂ)))).re
 59136  
 59137  theorem amplitude_read_weights (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59138      amplitudeReadWeights b t N=towerW (amplitudeProfile b t) N := by
 59139    funext i
 59140    rw [amplitudeReadWeights,amplitude_state_local,tState_single_diag]
 59141    rfl
 59142  
 59143  theorem amplitude_read_entropy (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59144      finiteEntropy (amplitudeReadWeights b t N)-finiteEntropy (towerW thirdThermalReference N)=
 59145        prefixEntropyIncrement thirdThermalReference (amplitudeProfile b t) N := by
 59146    rw [amplitude_read_weights]
 59147    rfl
 59148  
 59149  theorem amplitude_state_generator (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59150      amplitudeState b t (towerPi thirdThermalReference (diagonalModularGenerator (towerW thirdThermalReference N)))=
 59151        (referenceEnergy (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N):ℂ) := by
 59152    rw [amplitude_state_local]
 59153    simp only [tState,diagonalModularGenerator,Matrix.diagonal_apply_eq,referenceEnergy,
 59154      Complex.ofReal_sum,Complex.ofReal_mul]
 59155  
 59156  theorem reference_state_generator (P : SiteProfile) (N : ℕ) :
 59157      omegaState P (towerPi P (diagonalModularGenerator (towerW P N)))=(finiteEntropy (towerW P N):ℂ) := by
 59158    rw [omegaState_pi]
 59159    exact (entropy_diagonal_modular_expectation _).symm
 59160  
 59161  theorem amplitude_read_modular_increment (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59162      (amplitudeState b t (towerPi thirdThermalReference (diagonalModularGenerator (towerW thirdThermalReference N)))-
 59163        omegaState thirdThermalReference (towerPi thirdThermalReference
 59164          (diagonalModularGenerator (towerW thirdThermalReference N)))).re=
 59165        prefixModularIncrement thirdThermalReference (amplitudeProfile b t) N := by
 59166    rw [amplitude_state_generator,reference_state_generator,Complex.sub_re]
 59167    exact (modular_increment_energy _ _).symm
 59168  
 59169  theorem amplitude_deviation_summable (b : SummableAmplitude) (t : ℝ) :
 59170      Summable (fun n => (amplitudeProfile b t).w n-1/3) := by
 59171    simpa only [amplitude_profile_deviation] using b.summable.mul_left (-regularParameter t)
 59172  
 59173  theorem amplitude_relative_summable (b : SummableAmplitude) (t : ℝ) :
 59174      Summable (siteRelativeEntropy thirdThermalReference (amplitudeProfile b t)) :=
 59175    third_relative_sites_summable _ (amplitude_profile_square_summable b t)
 59176  
 59177  theorem amplitude_prefix_modular_formula (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59178      prefixModularIncrement thirdThermalReference (amplitudeProfile b t) N=
 59179        -Real.log 2*(∑ n∈Finset.range (N+1), b.value n)*regularParameter t := by
 59180    rw [third_prefix_modular_formula]
 59181    simp only [amplitude_profile_deviation,←Finset.mul_sum]
 59182    ring
 59183  
 59184  theorem amplitude_modular_tendsto (b : SummableAmplitude) (t : ℝ) :
 59185      Tendsto (prefixModularIncrement thirdThermalReference (amplitudeProfile b t)) atTop
 59186        (𝓝 (amplitudeModularIncrement b t)) := by
 59187    have h := third_prefix_modular_tendsto (amplitudeProfile b t) (amplitude_deviation_summable b t)
 59188    have he : Real.log 2*(∑' n, ((amplitudeProfile b t).w n-1/3))=amplitudeModularIncrement b t := by
 59189      simp only [amplitude_profile_deviation,tsum_mul_left,amplitudeModularIncrement,amplitudeMass]
 59190      ring
 59191    rwa [he] at h
 59192  
 59193  theorem amplitude_relative_tendsto (b : SummableAmplitude) (t : ℝ) :
 59194      Tendsto (prefixRelativeEntropy thirdThermalReference (amplitudeProfile b t)) atTop
 59195        (𝓝 (amplitudeRelativeEntropy b t)) :=
 59196    prefix_relative_tendsto _ _ (amplitude_relative_summable b t)
 59197  
 59198  theorem amplitude_entropy_tendsto (b : SummableAmplitude) (t : ℝ) :
 59199      Tendsto (prefixEntropyIncrement thirdThermalReference (amplitudeProfile b t)) atTop
 59200        (𝓝 (amplitudeEntropyIncrement b t)) :=
 59201    prefix_entropy_tendsto _ _ _ (amplitude_modular_tendsto b t) (amplitude_relative_summable b t)
 59202  
 59203  theorem amplitude_relative_nonnegative (b : SummableAmplitude) (t : ℝ) :
 59204      0 ≤ amplitudeRelativeEntropy b t := profile_relative_total_nonnegative _ _
 59205  
 59206  theorem amplitude_relative_bound (b : SummableAmplitude) (t : ℝ) :
 59207      amplitudeRelativeEntropy b t≤(9/2)*(regularParameter t)^2*amplitudeSquareMass b := by
 59208    have h := third_relative_total_bound (amplitudeProfile b t) (amplitude_profile_square_summable b t)
 59209    have he : (∑' n, ((amplitudeProfile b t).w n-1/3)^2)=
 59210        (regularParameter t)^2*amplitudeSquareMass b := by
 59211      simp only [amplitude_profile_deviation,mul_pow,neg_sq,tsum_mul_left,amplitudeSquareMass]
 59212    rw [he] at h
 59213    simpa only [amplitudeRelativeEntropy,mul_assoc] using h
 59214  
 59215  theorem amplitude_prefix_relative_bound (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 59216      0 ≤ prefixRelativeEntropy thirdThermalReference (amplitudeProfile b t) N ∧
 59217        prefixRelativeEntropy thirdThermalReference (amplitudeProfile b t) N≤
 59218          (9/2)*(regularParameter t)^2*amplitudeSquareMass b :=
 59219    ⟨prefix_relative_nonnegative _ _ _,
 59220      (prefix_relative_le_total _ _ (amplitude_relative_summable b t) N).trans (amplitude_relative_bound b t)⟩
 59221  
 59222  theorem amplitude_modular_zero (b : SummableAmplitude) : amplitudeModularIncrement b 0=0 := by
 59223    rw [amplitudeModularIncrement,regular_parameter_zero,mul_zero]
 59224  
 59225  theorem amplitude_relative_zero (b : SummableAmplitude) : amplitudeRelativeEntropy b 0=0 := by
 59226    have h := amplitude_relative_bound b 0
 59227    rw [regular_parameter_zero] at h
 59228    norm_num at h
 59229    exact le_antisymm h (amplitude_relative_nonnegative b 0)
 59230  
 59231  theorem amplitude_entropy_zero (b : SummableAmplitude) : amplitudeEntropyIncrement b 0=0 := by
 59232    rw [amplitudeEntropyIncrement,amplitude_modular_zero,amplitude_relative_zero,sub_self]
 59233  
 59234  theorem amplitude_read_entropy_tendsto (b : SummableAmplitude) (t : ℝ) :
 59235      Tendsto (fun N => finiteEntropy (amplitudeReadWeights b t N)-finiteEntropy (towerW thirdThermalReference N))
 59236        atTop (𝓝 (amplitudeEntropyIncrement b t)) := by
 59237    simpa only [amplitude_read_entropy] using amplitude_entropy_tendsto b t
 59238  
 59239  #print axioms amplitude_read_weights
 59240  #print axioms amplitude_read_entropy
 59241  #print axioms amplitude_state_generator
 59242  #print axioms reference_state_generator
 59243  #print axioms amplitude_read_modular_increment
 59244  #print axioms amplitude_deviation_summable
 59245  #print axioms amplitude_relative_summable
 59246  #print axioms amplitude_prefix_modular_formula
 59247  #print axioms amplitude_modular_tendsto
 59248  #print axioms amplitude_relative_tendsto
 59249  #print axioms amplitude_entropy_tendsto
 59250  #print axioms amplitude_relative_nonnegative
 59251  #print axioms amplitude_relative_bound
 59252  #print axioms amplitude_prefix_relative_bound
 59253  #print axioms amplitude_modular_zero
 59254  #print axioms amplitude_relative_zero
 59255  #print axioms amplitude_entropy_zero
 59256  #print axioms amplitude_read_entropy_tendsto
 59257  end
 59258  end ChatgptAudit.Response028
 59259  ''',
 59260      "TGLExt/UniformQuadraticResponse.lean":
 59261  r'''-- ---------------------------------------------------------------------
 59262  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 59263  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 59264  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 59265  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 59266  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 59267  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 59268  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 59269  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 59270  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 59271  --   assinatura e globalizacao seguem INPUT/OPEN.
 59272  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 59273  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 59274  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59275  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59276  -- ---------------------------------------------------------------------
 59277  import TGLExt.SummableStateThermodynamics
 59278  
 59279  set_option autoImplicit false
 59280  set_option maxHeartbeats 4000000
 59281  namespace ChatgptAudit.Response028
 59282  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 59283    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 59284  noncomputable section
 59285  
 59286  def amplitudeResponse (b : SummableAmplitude) (frequency : ℝ) : ℝ :=
 59287    -Real.log 2*amplitudeMass b*frequency^2
 59288  
 59289  theorem regular_parameter_ratio (frequency t : ℝ) (ht : t≠0) :
 59290      regularParameter (frequency*t)/t^2=frequency^2/(1+(frequency*t)^2) := by
 59291    unfold regularParameter
 59292    field_simp
 59293  
 59294  theorem amplitude_relative_scaled_bound (b : SummableAmplitude) (frequency t : ℝ) :
 59295      0 ≤ amplitudeRelativeEntropy b (frequency*t)/t^2 ∧
 59296        amplitudeRelativeEntropy b (frequency*t)/t^2≤
 59297          (9/2)*frequency^4*t^2*amplitudeSquareMass b := by
 59298    constructor
 59299    · exact div_nonneg (amplitude_relative_nonnegative b _) (sq_nonneg t)
 59300    · by_cases ht : t=0
 59301      · simp [ht]
 59302      have hp : (regularParameter (frequency*t))^2≤(frequency*t)^4 := by
 59303        have hn := regular_parameter_nonnegative (frequency*t)
 59304        have hb := regular_parameter_le_square (frequency*t)
 59305        nlinarith only [mul_nonneg (sub_nonneg.mpr hb) (add_nonneg (sq_nonneg (frequency*t)) hn)]
 59306      have hc := mul_le_mul_of_nonneg_right
 59307        (mul_le_mul_of_nonneg_left hp (by norm_num : (0:ℝ)≤9/2)) (amplitude_square_mass_nonnegative b)
 59308      have h := div_le_div_of_nonneg_right ((amplitude_relative_bound b _).trans hc) (sq_nonneg t)
 59309      have he : ((9/2)*(frequency*t)^4*amplitudeSquareMass b)/t^2=
 59310          (9/2)*frequency^4*t^2*amplitudeSquareMass b := by
 59311        field_simp
 59312      rwa [he] at h
 59313  
 59314  theorem amplitude_prefix_relative_scaled_bound (b : SummableAmplitude) (frequency t : ℝ) (N : ℕ) :
 59315      0 ≤ prefixRelativeEntropy thirdThermalReference (amplitudeProfile b (frequency*t)) N/t^2 ∧
 59316        prefixRelativeEntropy thirdThermalReference (amplitudeProfile b (frequency*t)) N/t^2≤
 59317          (9/2)*frequency^4*t^2*amplitudeSquareMass b :=
 59318    ⟨div_nonneg (prefix_relative_nonnegative _ _ _) (sq_nonneg t),
 59319      (div_le_div_of_nonneg_right
 59320        (prefix_relative_le_total _ _ (amplitude_relative_summable b _) N) (sq_nonneg t)).trans
 59321        (amplitude_relative_scaled_bound b frequency t).2⟩
 59322  
 59323  variable {α : Type} {l : Filter α}
 59324  
 59325  theorem regular_parameter_ratio_along (frequency : ℝ) (time : α → ℝ)
 59326      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 59327      Tendsto (fun x => regularParameter (frequency*time x)/(time x)^2) l (𝓝 (frequency^2)) := by
 59328    have hd := ((ht.const_mul frequency).pow 2).const_add 1
 59329    have h : Tendsto (fun x => frequency^2/(1+(frequency*time x)^2)) l (𝓝 (frequency^2)) := by
 59330      have hc : Tendsto (fun _ : α => frequency^2) l (𝓝 (frequency^2)) := tendsto_const_nhds
 59331      have hr := hc.div hd (by norm_num : (1:ℝ)+(frequency*0)^2≠0)
 59332      change Tendsto (fun x => frequency^2/(1+(frequency*time x)^2)) l
 59333        (𝓝 (frequency^2/(1+(frequency*0)^2))) at hr
 59334      simpa only [mul_zero,zero_pow (by decide : 2≠0),add_zero,div_one] using hr
 59335    apply h.congr'
 59336    filter_upwards [hne] with x hx
 59337    exact (regular_parameter_ratio frequency (time x) hx).symm
 59338  
 59339  theorem quadratic_error_bound_tendsto (b : SummableAmplitude) (frequency : ℝ) (time : α → ℝ)
 59340      (ht : Tendsto time l (𝓝 0)) :
 59341      Tendsto (fun x => (9/2)*frequency^4*(time x)^2*amplitudeSquareMass b) l (𝓝 0) := by
 59342    simpa only [zero_pow (by decide : 2≠0),mul_zero,zero_mul] using
 59343      (((ht.pow 2).const_mul ((9/2)*frequency^4)).mul_const (amplitudeSquareMass b))
 59344  
 59345  theorem amplitude_relative_quadratic_along (b : SummableAmplitude) (frequency : ℝ) (time : α → ℝ)
 59346      (ht : Tendsto time l (𝓝 0)) :
 59347      Tendsto (fun x => amplitudeRelativeEntropy b (frequency*time x)/(time x)^2) l (𝓝 0) :=
 59348    squeeze_zero (fun x => (amplitude_relative_scaled_bound b frequency (time x)).1)
 59349      (fun x => (amplitude_relative_scaled_bound b frequency (time x)).2)
 59350      (quadratic_error_bound_tendsto b frequency time ht)
 59351  
 59352  theorem amplitude_prefix_relative_quadratic_along (b : SummableAmplitude) (frequency : ℝ)
 59353      (cutoff : α → ℕ) (time : α → ℝ) (ht : Tendsto time l (𝓝 0)) :
 59354      Tendsto (fun x => prefixRelativeEntropy thirdThermalReference
 59355        (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2) l (𝓝 0) :=
 59356    squeeze_zero (fun x => (amplitude_prefix_relative_scaled_bound b frequency (time x) (cutoff x)).1)
 59357      (fun x => (amplitude_prefix_relative_scaled_bound b frequency (time x) (cutoff x)).2)
 59358      (quadratic_error_bound_tendsto b frequency time ht)
 59359  
 59360  theorem amplitude_modular_quadratic_along (b : SummableAmplitude) (frequency : ℝ) (time : α → ℝ)
 59361      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 59362      Tendsto (fun x => amplitudeModularIncrement b (frequency*time x)/(time x)^2) l
 59363        (𝓝 (amplitudeResponse b frequency)) := by
 59364    have h := (regular_parameter_ratio_along frequency time ht hne).const_mul (-Real.log 2*amplitudeMass b)
 59365    have he : (fun x => amplitudeModularIncrement b (frequency*time x)/(time x)^2)=
 59366        (fun x => (-Real.log 2*amplitudeMass b)*(regularParameter (frequency*time x)/(time x)^2)) := by
 59367      funext x
 59368      unfold amplitudeModularIncrement
 59369      ring
 59370    rw [he]
 59371    exact h
 59372  
 59373  theorem amplitude_entropy_quadratic_along (b : SummableAmplitude) (frequency : ℝ) (time : α → ℝ)
 59374      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 59375      Tendsto (fun x => amplitudeEntropyIncrement b (frequency*time x)/(time x)^2) l
 59376        (𝓝 (amplitudeResponse b frequency)) := by
 59377    have h := (amplitude_modular_quadratic_along b frequency time ht hne).sub
 59378      (amplitude_relative_quadratic_along b frequency time ht)
 59379    have he : (fun x => amplitudeEntropyIncrement b (frequency*time x)/(time x)^2)=
 59380        (fun x => amplitudeModularIncrement b (frequency*time x)/(time x)^2-
 59381          amplitudeRelativeEntropy b (frequency*time x)/(time x)^2) := by
 59382      funext x
 59383      unfold amplitudeEntropyIncrement
 59384      ring
 59385    rw [he]
 59386    simpa only [sub_zero] using h
 59387  
 59388  theorem amplitude_prefix_modular_joint (b : SummableAmplitude) (frequency : ℝ)
 59389      (cutoff : α → ℕ) (time : α → ℝ) (hN : Tendsto cutoff l atTop)
 59390      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 59391      Tendsto (fun x => prefixModularIncrement thirdThermalReference
 59392        (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2) l
 59393        (𝓝 (amplitudeResponse b frequency)) := by
 59394    have h := (((amplitude_prefix_tendsto b).comp hN).const_mul (-Real.log 2)).mul
 59395      (regular_parameter_ratio_along frequency time ht hne)
 59396    have he : (fun x => prefixModularIncrement thirdThermalReference
 59397        (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2)=
 59398        (fun x => (-Real.log 2*(∑ n∈Finset.range (cutoff x+1), b.value n))*
 59399          (regularParameter (frequency*time x)/(time x)^2)) := by
 59400      funext x
 59401      rw [amplitude_prefix_modular_formula]
 59402      ring
 59403    rw [he]
 59404    exact h
 59405  
 59406  theorem amplitude_prefix_entropy_joint (b : SummableAmplitude) (frequency : ℝ)
 59407      (cutoff : α → ℕ) (time : α → ℝ) (hN : Tendsto cutoff l atTop)
 59408      (ht : Tendsto time l (𝓝 0)) (hne : ∀ᶠ x in l, time x≠0) :
 59409      Tendsto (fun x => prefixEntropyIncrement thirdThermalReference
 59410        (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2) l
 59411        (𝓝 (amplitudeResponse b frequency)) := by
 59412    have h := (amplitude_prefix_modular_joint b frequency cutoff time hN ht hne).sub
 59413      (amplitude_prefix_relative_quadratic_along b frequency cutoff time ht)
 59414    have he : (fun x => prefixEntropyIncrement thirdThermalReference
 59415        (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2)=
 59416        (fun x => prefixModularIncrement thirdThermalReference
 59417          (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2-
 59418          prefixRelativeEntropy thirdThermalReference
 59419            (amplitudeProfile b (frequency*time x)) (cutoff x)/(time x)^2) := by
 59420      funext x
 59421      rw [prefix_entropy_identity]
 59422      ring
 59423    rw [he]
 59424    simpa only [sub_zero] using h
 59425  
 59426  theorem past_time_nonzero : ∀ᶠ t : ℝ in 𝓝[<] 0, t≠0 := by
 59427    filter_upwards [self_mem_nhdsWithin] with t ht
 59428    exact ne_of_lt ht
 59429  
 59430  theorem amplitude_modular_quadratic_limit (b : SummableAmplitude) (frequency : ℝ) :
 59431      Tendsto (fun t => amplitudeModularIncrement b (frequency*t)/t^2) (𝓝[<] 0)
 59432        (𝓝 (amplitudeResponse b frequency)) :=
 59433    amplitude_modular_quadratic_along b frequency id
 59434      (tendsto_id'.mpr nhdsWithin_le_nhds) past_time_nonzero
 59435  
 59436  theorem amplitude_relative_quadratic_limit (b : SummableAmplitude) (frequency : ℝ) :
 59437      Tendsto (fun t => amplitudeRelativeEntropy b (frequency*t)/t^2) (𝓝[<] 0) (𝓝 0) :=
 59438    amplitude_relative_quadratic_along b frequency id (tendsto_id'.mpr nhdsWithin_le_nhds)
 59439  
 59440  theorem amplitude_entropy_quadratic_limit (b : SummableAmplitude) (frequency : ℝ) :
 59441      Tendsto (fun t => amplitudeEntropyIncrement b (frequency*t)/t^2) (𝓝[<] 0)
 59442        (𝓝 (amplitudeResponse b frequency)) :=
 59443    amplitude_entropy_quadratic_along b frequency id
 59444      (tendsto_id'.mpr nhdsWithin_le_nhds) past_time_nonzero
 59445  
 59446  #print axioms regular_parameter_ratio
 59447  #print axioms amplitude_relative_scaled_bound
 59448  #print axioms amplitude_prefix_relative_scaled_bound
 59449  #print axioms regular_parameter_ratio_along
 59450  #print axioms quadratic_error_bound_tendsto
 59451  #print axioms amplitude_relative_quadratic_along
 59452  #print axioms amplitude_prefix_relative_quadratic_along
 59453  #print axioms amplitude_modular_quadratic_along
 59454  #print axioms amplitude_entropy_quadratic_along
 59455  #print axioms amplitude_prefix_modular_joint
 59456  #print axioms amplitude_prefix_entropy_joint
 59457  #print axioms past_time_nonzero
 59458  #print axioms amplitude_modular_quadratic_limit
 59459  #print axioms amplitude_relative_quadratic_limit
 59460  #print axioms amplitude_entropy_quadratic_limit
 59461  end
 59462  end ChatgptAudit.Response028
 59463  ''',
 59464      # ===== v318: ENTREGAS 024..026 DA BANCADA CHATGPT (06/09/2026) — 22 pedras =====
 59465      # 024: perturbacao de GIBBS no mesmo Hilbert da torre (fiel, normalizada, distinta da orbita modular;
 59466      # resposta quadratica; gibbs_heat_matching; einstein_from_gibbs_area_matching). 025: LIMITE TERMICO —
 59467      # perfil constante nao tracial: a preparacao NAO tem limite em norma (thermal_vectors_not_cauchy),
 59468      # acoplamento ilimitado (tower_coupling_unbounded); corte com escala escolhida. 026: AFINIDADE —
 59469      # profile_vectors_cauchy_iff / limit_iff (Cauchy <=> afinidade-limite > 0), estado global no Hilbert
 59470      # original fiel e ciclico (global_profile_state_faithful, global_profile_vector_cyclic), perfil gradual.
 59471      # [REAL/INPUT/OPEN]: selecao fisica, area, H3 dinamico, assinatura, globalizacao, disjuncao geral.
 59472      # Auditoria: hashes 100%; 3/3 auditores; recompilacao independente 22/22 trio; guarda de colisao.
 59473      "TGLExt/CanonicalModularStationarity.lean":
 59474  r'''-- ---------------------------------------------------------------------
 59475  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 59476  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 59477  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 59478  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 59479  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 59480  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 59481  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 59482  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 59483  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 59484  --   geral de disjuncao nem importou Kakutani.
 59485  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 59486  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 59487  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59488  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59489  -- ---------------------------------------------------------------------
 59490  import TGLExt.CoherentMatterControls
 59491  import TGLExt.ModularPower
 59492  
 59493  set_option autoImplicit false
 59494  set_option maxHeartbeats 7000000
 59495  namespace ChatgptAudit.Thermal024
 59496  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 59497  noncomputable section
 59498  
 59499  def modularLocalState (P : SiteProfile) (N : ℕ) (t : ℝ)
 59500      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℂ :=
 59501    omegaState P (modularConjugation P t (towerPi P a))
 59502  
 59503  def modularLocalWeights (P : SiteProfile) (N : ℕ) (t : ℝ) (i : chainIdx N) : ℝ :=
 59504    (modularLocalState P N t (Matrix.diagonal (Pi.single i (1:ℂ)))).re
 59505  
 59506  theorem modular_local_state_constant (P : SiteProfile) (N : ℕ) (t : ℝ)
 59507      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 59508      modularLocalState P N t a=tState P N a := by
 59509    rw [modularLocalState,modularConjugation_preserves_state,omegaState_pi]
 59510  
 59511  theorem modular_local_weights_constant (P : SiteProfile) (N : ℕ) (t : ℝ) (i : chainIdx N) :
 59512      modularLocalWeights P N t i=towerW P N i := by
 59513    simp [modularLocalWeights,modular_local_state_constant,tState,Pi.single_apply]
 59514  
 59515  theorem modular_local_weights_eq (P : SiteProfile) (N : ℕ) (t : ℝ) :
 59516      modularLocalWeights P N t=towerW P N := funext (modular_local_weights_constant P N t)
 59517  
 59518  def canonicalModularStateCurve (P : SiteProfile) (N : ℕ) : DiagonalStateCurve (towerW P N) where
 59519    weights := modularLocalWeights P N
 59520    tangent := fun _ _ => 0
 59521    at_zero := modular_local_weights_constant P N 0
 59522    trace_one := by intro t; simp only [modular_local_weights_constant,towerW_sum]
 59523    derivative_zero := by
 59524      intro i
 59525      simpa only [modular_local_weights_constant] using hasDerivAt_const (0:ℝ) (towerW P N i)
 59526    derivative_past := by
 59527      filter_upwards [] with t
 59528      intro i
 59529      simpa only [modular_local_weights_constant] using hasDerivAt_const t (towerW P N i)
 59530    tangent_continuous := fun _ => continuousAt_const
 59531  
 59532  theorem canonical_modular_entropy_constant (P : SiteProfile) (N : ℕ) (t : ℝ) :
 59533      finiteEntropy ((canonicalModularStateCurve P N).weights t)=towerEntropy P N := by
 59534    simp only [canonicalModularStateCurve,modular_local_weights_eq,towerEntropy]
 59535  
 59536  theorem canonical_modular_increment_zero (P : SiteProfile) (N : ℕ) (t : ℝ) :
 59537      modularIncrement (towerW P N) ((canonicalModularStateCurve P N).weights t)=0 := by
 59538    simp only [canonicalModularStateCurve,modular_local_weights_eq,modular_increment_self]
 59539  
 59540  theorem canonical_modular_relative_entropy_zero (P : SiteProfile) (N : ℕ) (t : ℝ) :
 59541      diagonalRelativeEntropy ((canonicalModularStateCurve P N).weights t) (towerW P N)=0 := by
 59542    simp only [canonicalModularStateCurve,modular_local_weights_eq,relative_entropy_self]
 59543  
 59544  theorem canonical_modular_generator_constant (P : SiteProfile) (N : ℕ) (t : ℝ) :
 59545      modularLocalState P N t (diagonalModularGenerator (towerW P N))=(towerEntropy P N : ℂ) := by
 59546    rw [modular_local_state_constant,←tower_entropy_modular_expectation]
 59547  
 59548  #print axioms modular_local_state_constant
 59549  #print axioms modular_local_weights_constant
 59550  #print axioms modular_local_weights_eq
 59551  #print axioms canonicalModularStateCurve
 59552  #print axioms canonical_modular_entropy_constant
 59553  #print axioms canonical_modular_increment_zero
 59554  #print axioms canonical_modular_relative_entropy_zero
 59555  #print axioms canonical_modular_generator_constant
 59556  end
 59557  end ChatgptAudit.Thermal024
 59558  ''',
 59559      "TGLExt/GibbsGravityControls.lean":
 59560  r'''-- ---------------------------------------------------------------------
 59561  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 59562  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 59563  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 59564  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 59565  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 59566  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 59567  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 59568  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 59569  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 59570  --   geral de disjuncao nem importou Kakutani.
 59571  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 59572  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 59573  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59574  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59575  -- ---------------------------------------------------------------------
 59576  import TGLExt.GibbsMatterBridge
 59577  
 59578  set_option autoImplicit false
 59579  set_option maxHeartbeats 12000000
 59580  namespace ChatgptAudit.Thermal024
 59581  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Coherent023
 59582    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Screen014
 59583  open scoped ContDiff Matrix.Norms.Elementwise
 59584  noncomputable section
 59585  variable {ι : Type} [Fintype ι] [Nonempty ι]
 59586  
 59587  omit [Nonempty ι] in
 59588  theorem gibbs_weights_tracial (p : ι → ℝ) (hs : ∑ i, p i=1)
 59589      (ht : ∀ i j, p i=p j) (s : ℝ) (i : ι) : gibbsWeights p s i=p i := by
 59590    have he : ∀ j, modularScore p j=modularScore p i :=
 59591      fun j => congrArg (fun r => -Real.log r) (ht j i)
 59592    have hZ : gibbsPartition p s=Real.exp (-s*modularScore p i) := by
 59593      simp only [gibbsPartition,gibbsAtom,he,←Finset.sum_mul,hs,one_mul]
 59594    unfold gibbsWeights gibbsAtom
 59595    rw [hZ]
 59596    exact mul_div_cancel_right₀ _ (Real.exp_ne_zero _)
 59597  
 59598  theorem binary_gibbs_variance_positive (q : ℝ) (h0 : 0<q) (h1 : q<1) (hne : q≠1/2) :
 59599      0 < modularVariance (siteW q) := by
 59600    apply modular_variance_positive _ (siteW_pos h0 h1) (siteW_sum q)
 59601    refine ⟨0,1,?_⟩
 59602    change q≠1-q
 59603    intro he
 59604    apply hne
 59605    linarith
 59606  
 59607  theorem tower_first_site_variance_positive (P : SiteProfile) (hne : P.w 0≠1/2) :
 59608      0 < modularVariance (towerW P 0) :=
 59609    binary_gibbs_variance_positive (P.w 0) (P.pos 0) (P.lt_one 0) hne
 59610  
 59611  def towerGibbsReadWeights (P : SiteProfile) (N : ℕ) (s : ℝ) (i : chainIdx N) : ℝ :=
 59612    (towerGibbsState P N s (towerPi P (Matrix.diagonal (Pi.single i (1:ℂ))))).re
 59613  
 59614  theorem tower_gibbs_read_weights (P : SiteProfile) (N : ℕ) (s : ℝ) :
 59615      towerGibbsReadWeights P N s=gibbsWeights (towerW P N) s := by
 59616    funext i
 59617    simp only [towerGibbsReadWeights,tower_gibbs_local_projection,Complex.ofReal_re]
 59618  
 59619  theorem tower_gibbs_entropy_quadratic (P : SiteProfile) (N : ℕ) (frequency : ℝ) :
 59620      Tendsto (fun t => (finiteEntropy (towerGibbsReadWeights P N ((frequency*t)^2))-
 59621        finiteEntropy (towerGibbsReadWeights P N 0))/t^2) (𝓝[<] 0)
 59622        (𝓝 (-frequency^2*modularVariance (towerW P N))) := by
 59623    have h0 : gibbsWeights (towerW P N) 0=towerW P N := funext (gibbs_weights_zero _ (towerW_sum P N))
 59624    simpa only [tower_gibbs_read_weights,h0,quadraticGibbsWeights] using
 59625      quadratic_gibbs_entropy_limit (towerW P N) (towerW_pos P N) (towerW_sum P N) frequency
 59626  
 59627  theorem tower_gibbs_modular_quadratic (P : SiteProfile) (N : ℕ) (frequency : ℝ) :
 59628      Tendsto (fun t =>
 59629        ((towerGibbsState P N ((frequency*t)^2) (towerPi P (diagonalModularGenerator (towerW P N)))).re-
 59630         (towerGibbsState P N 0 (towerPi P (diagonalModularGenerator (towerW P N)))).re)/t^2)
 59631        (𝓝[<] 0) (𝓝 (-frequency^2*modularVariance (towerW P N))) := by
 59632    have he : ∀ s, gibbsMean (towerW P N) s-gibbsMean (towerW P N) 0=
 59633        modularIncrement (towerW P N) (gibbsWeights (towerW P N) s) := by
 59634      intro s
 59635      rw [gibbs_mean_zero _ (towerW_sum P N)]
 59636      simp only [gibbsMean,modularMean,modularIncrement,modularScore,sub_mul,Finset.sum_sub_distrib]
 59637    simpa only [tower_gibbs_local_generator,Complex.ofReal_re,he,quadraticGibbsWeights] using
 59638      quadratic_gibbs_modular_limit (towerW P N) (towerW_pos P N) (towerW_sum P N) frequency
 59639  
 59640  theorem gibbs_weights_not_modular_orbit (P : SiteProfile) (N : ℕ) (frequency : ℝ)
 59641      (hf : frequency≠0) (hv : 0 < modularVariance (towerW P N)) :
 59642      ¬∀ t, quadraticGibbsWeights (towerW P N) frequency t=modularLocalWeights P N t := by
 59643    intro he
 59644    have hl := quadratic_gibbs_entropy_limit (towerW P N) (towerW_pos P N) (towerW_sum P N) frequency
 59645    simp only [he,modular_local_weights_eq,sub_self,zero_div] at hl
 59646    have hz : -frequency^2*modularVariance (towerW P N)=0 :=
 59647      tendsto_nhds_unique hl tendsto_const_nhds
 59648    exact (mul_ne_zero (neg_ne_zero.mpr (pow_ne_zero 2 hf)) (ne_of_gt hv)) hz
 59649  
 59650  theorem tower_gibbs_not_modular_orbit (P : SiteProfile) (N : ℕ) (frequency : ℝ)
 59651      (hf : frequency≠0) (hv : 0 < modularVariance (towerW P N)) :
 59652      ¬∀ t (a : Matrix (chainIdx N) (chainIdx N) ℂ),
 59653        towerGibbsState P N ((frequency*t)^2) (towerPi P a)=modularLocalState P N t a := by
 59654    intro he
 59655    apply gibbs_weights_not_modular_orbit P N frequency hf hv
 59656    intro t
 59657    funext i
 59658    have hh := congrArg Complex.re (he t (Matrix.diagonal (Pi.single i (1:ℂ))))
 59659    simpa only [tower_gibbs_local_projection,Complex.ofReal_re,modularLocalWeights,
 59660      quadraticGibbsWeights] using hh
 59661  
 59662  def gibbsFlatMatter (p : ι → ℝ) : TensorField4 :=
 59663    frameCovectorStress flatSolder flatSolder constantTimeCovector (gibbsCoupling p)
 59664  
 59665  omit [Nonempty ι] in
 59666  theorem gibbs_flat_matter_smooth (p : ι → ℝ) : SmoothMatrixOn univ (gibbsFlatMatter p) :=
 59667    frame_covector_stress_smooth univ flatSolder flatSolder constantTimeCovector (gibbsCoupling p)
 59668      flat_solder_smooth flat_solder_smooth constant_time_smooth
 59669  
 59670  omit [Nonempty ι] in
 59671  theorem gibbs_flat_matter_conserved (p : ι → ℝ) : ∀ x∈(univ : Set Coordinate4), ∀ j,
 59672      tensorFieldDivergence (inverseFrameMetricField flatSolder) (frameLeviCivita flatSolder flatSolder)
 59673        (gibbsFlatMatter p) x j=0 :=
 59674    frame_covector_stress_conserved univ isOpen_univ flatSolder flatSolder constantTimeCovector
 59675      (gibbsCoupling p) flat_solder_inverse flat_solder_inverse flat_solder_smooth
 59676      flat_solder_smooth constant_time_smooth constant_time_closed constant_time_wave
 59677  
 59678  omit [Nonempty ι] in
 59679  theorem gibbs_flat_null_value (p : ι → ℝ) :
 59680      tensorQuad (gibbsFlatMatter p 0) horizonControlDirection=gibbsCoupling p := by
 59681    change tensorQuad (covectorStress _ _ _ _) horizonControlDirection=_
 59682    rw [covector_stress_null _ _ _ _ _ flat_control_null]
 59683    norm_num [covectorRead,constantTimeCovector,timeCovector,horizonControlDirection,dotProduct,
 59684      Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 59685  
 59686  theorem gibbs_flat_heat_matching (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 59687      Tendsto (fun t => microscopicHeatError
 59688        (quadraticGibbsCurve p hp hs (covectorRead (constantTimeCovector 0) horizonControlDirection))
 59689        1 (constructedHeat flatConstructedScreen (gibbsFlatMatter p) 1 isOpen_univ
 59690          (frame_metric_smooth univ flatSolder flat_solder_smooth)
 59691          (fun i j => (gibbs_flat_matter_smooth p i j).differentiableOn (by simp))) t/t^2)
 59692        (𝓝[<] 0) (𝓝 0) :=
 59693    gibbs_heat_matching flatConstructedScreen (inverseFrameMetricField flatSolder) constantTimeCovector
 59694      p hp hs 1 isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 59695      (fun i j => (gibbs_flat_matter_smooth p i j).differentiableOn (by simp)) flat_control_null
 59696  
 59697  theorem gibbs_flat_area_not_matching (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 59698      (hv : 0 < modularVariance p) (eta : ℝ) :
 59699      ¬Tendsto (fun t => microscopicAreaError
 59700        (quadraticGibbsCurve p hp hs (covectorRead (constantTimeCovector 0) horizonControlDirection))
 59701        eta (inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 59702          flatConstructedScreen.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 59703    have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 59704      rw [flat_connection_zero]
 59705      exact fun _ _ _ => contDiffOn_const
 59706    have ht : ∀ i j k, frameLeviCivita flatSolder flatSolder 0 i k j=
 59707        frameLeviCivita flatSolder flatSolder 0 j k i := by
 59708      simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 59709    intro hh
 59710    have he := (gibbs_area_matching_iff_ricci flatConstructedScreen
 59711      (inverseFrameMetricField flatSolder) constantTimeCovector p hp hs eta isOpen_univ
 59712      (frame_metric_smooth univ flatSolder flat_solder_smooth) hG ht flat_control_null).mp hh
 59713    change eta*tensorQuad (coordinateRicci (frameLeviCivita flatSolder flatSolder) 0)
 59714      horizonControlDirection=2*Real.pi*tensorQuad (gibbsFlatMatter p 0) horizonControlDirection at he
 59715    rw [flat_ricci_zero,gibbs_flat_null_value] at he
 59716    have hpC : 0<gibbsCoupling p := div_pos hv Real.pi_pos
 59717    have hpos : 0<2*Real.pi*gibbsCoupling p := by positivity
 59718    have hz : tensorQuad (0 : Tensor4) horizonControlDirection=0 := by simp [tensorQuad]
 59719    rw [hz,mul_zero] at he
 59720    linarith
 59721  
 59722  #print axioms gibbs_weights_tracial
 59723  #print axioms binary_gibbs_variance_positive
 59724  #print axioms tower_first_site_variance_positive
 59725  #print axioms tower_gibbs_read_weights
 59726  #print axioms tower_gibbs_entropy_quadratic
 59727  #print axioms tower_gibbs_modular_quadratic
 59728  #print axioms gibbs_weights_not_modular_orbit
 59729  #print axioms tower_gibbs_not_modular_orbit
 59730  #print axioms gibbs_flat_matter_smooth
 59731  #print axioms gibbs_flat_matter_conserved
 59732  #print axioms gibbs_flat_null_value
 59733  #print axioms gibbs_flat_heat_matching
 59734  #print axioms gibbs_flat_area_not_matching
 59735  end
 59736  end ChatgptAudit.Thermal024
 59737  ''',
 59738      "TGLExt/GibbsMatterBridge.lean":
 59739  r'''-- ---------------------------------------------------------------------
 59740  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 59741  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 59742  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 59743  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 59744  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 59745  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 59746  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 59747  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 59748  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 59749  --   geral de disjuncao nem importou Kakutani.
 59750  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 59751  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 59752  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59753  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59754  -- ---------------------------------------------------------------------
 59755  import TGLExt.TowerGibbsPerturbation
 59756  
 59757  set_option autoImplicit false
 59758  set_option maxHeartbeats 12000000
 59759  namespace ChatgptAudit.Thermal024
 59760  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.Coherent023
 59761    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 59762  open scoped ContDiff Matrix.Norms.Elementwise
 59763  noncomputable section
 59764  variable {ι : Type} [Fintype ι]
 59765  
 59766  def gibbsCoupling (p : ι → ℝ) : ℝ := modularVariance p/Real.pi
 59767  def gibbsResponse (p : ι → ℝ) (frequency : ℝ) : ℝ := -frequency^2*modularVariance p
 59768  
 59769  theorem gibbs_coupling_nonnegative (p : ι → ℝ) (hp : ∀ i, 0<p i) : 0 ≤ gibbsCoupling p :=
 59770    div_nonneg (modular_variance_nonnegative p hp) (le_of_lt Real.pi_pos)
 59771  
 59772  theorem gibbs_response_null_stress (p : ι → ℝ) (g gInv : Tensor4) (w d : Coordinate4)
 59773      (hn : tensorQuad g d=0) :
 59774      gibbsResponse p (covectorRead w d)= -Real.pi*tensorQuad (covectorStress g gInv w (gibbsCoupling p)) d := by
 59775    rw [covector_stress_null _ _ _ _ _ hn]
 59776    unfold gibbsResponse gibbsCoupling
 59777    field_simp [Real.pi_ne_zero]
 59778  
 59779  variable [Nonempty ι]
 59780  
 59781  theorem gibbs_heat_error_limit (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 59782      (frequency rate : ℝ) (heat : ℝ → ℝ) (coefficient : ℝ)
 59783      (hq : Tendsto (fun t => heat t/t^2) (𝓝[<] 0) (𝓝 coefficient)) :
 59784      Tendsto (fun t => microscopicHeatError (quadraticGibbsCurve p hp hs frequency) rate heat t/t^2)
 59785        (𝓝[<] 0) (𝓝 (coefficient-rate/(2*Real.pi)*gibbsResponse p frequency)) := by
 59786    have hl := hq.sub ((quadratic_gibbs_modular_limit p hp hs frequency).const_mul (rate/(2*Real.pi)))
 59787    have he : (fun t => microscopicHeatError (quadraticGibbsCurve p hp hs frequency) rate heat t/t^2)=
 59788        (fun t => heat t/t^2-rate/(2*Real.pi)*(modularIncrement p (quadraticGibbsWeights p frequency t)/t^2)) := by
 59789      funext t
 59790      unfold microscopicHeatError quadraticGibbsCurve
 59791      ring
 59792    rw [he]
 59793    exact hl
 59794  
 59795  theorem gibbs_heat_matching
 59796      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 59797      (P : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 59798      (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (rate : ℝ)
 59799      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 59800      (hT : ∀ i j, DifferentiableOn ℝ (fun y => covectorStressField g gInv w (gibbsCoupling p) y i j) U)
 59801      (hn : tensorQuad (g x) d=0) :
 59802      Tendsto (fun t => microscopicHeatError (quadraticGibbsCurve p hp hs (covectorRead (w x) d)) rate
 59803        (constructedHeat P (covectorStressField g gInv w (gibbsCoupling p)) rate hU hg hT) t/t^2)
 59804        (𝓝[<] 0) (𝓝 0) := by
 59805    let T := covectorStressField g gInv w (gibbsCoupling p)
 59806    have he : gibbsResponse p (covectorRead (w x) d)= -Real.pi*tensorQuad (T x) d :=
 59807      gibbs_response_null_stress p (g x) (gInv x) (w x) d hn
 59808    have hl := gibbs_heat_error_limit p hp hs (covectorRead (w x) d) rate
 59809      (constructedHeat P T rate hU hg hT) (-rate*tensorQuad (T x) d/2)
 59810      (constructed_heat_quadratic_limit P T rate hU hg hT)
 59811    rw [he] at hl
 59812    have hz : -rate*tensorQuad (T x) d/2-rate/(2*Real.pi)*(-Real.pi*tensorQuad (T x) d)=0 := by
 59813      field_simp [Real.pi_ne_zero]
 59814      ring
 59815    rwa [hz] at hl
 59816  
 59817  theorem gibbs_area_error_limit
 59818      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 59819      (P : EquilibriumScreenData U g Gamma x d) (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 59820      (frequency eta : ℝ) (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 59821      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) :
 59822      Tendsto (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs frequency) eta
 59823        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0)
 59824        (𝓝 (gibbsResponse p frequency+eta*tensorQuad (coordinateRicci Gamma x) d/2)) := by
 59825    let A := inducedArea g P.curve P.screen.vectors
 59826    have hA0 : A 0=1 := equilibrium_screen_area_initial _ _ _ _ _ P
 59827    have hA : Tendsto (fun t => (A t-A 0)/t^2) (𝓝[<] 0)
 59828        (𝓝 (-tensorQuad (coordinateRicci Gamma x) d/2)) := by
 59829      rw [hA0]
 59830      exact screen_area_quadratic_limit U hU g Gamma hg hG x d P ht
 59831    have hl := (quadratic_gibbs_entropy_limit p hp hs frequency).sub (hA.const_mul eta)
 59832    have he : (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs frequency) eta A t/t^2)=
 59833        (fun t => (finiteEntropy (quadraticGibbsWeights p frequency t)-finiteEntropy p)/t^2-
 59834          eta*((A t-A 0)/t^2)) := by
 59835      funext t
 59836      unfold microscopicAreaError quadraticGibbsCurve
 59837      ring
 59838    have hc : -frequency^2*modularVariance p-eta*(-tensorQuad (coordinateRicci Gamma x) d/2)=
 59839        gibbsResponse p frequency+eta*tensorQuad (coordinateRicci Gamma x) d/2 := by
 59840      unfold gibbsResponse
 59841      ring
 59842    rw [hc] at hl
 59843    change Tendsto (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs frequency) eta A t/t^2) _ _
 59844    rw [he]
 59845    exact hl
 59846  
 59847  theorem gibbs_area_matching_iff_ricci
 59848      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 59849      (P : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 59850      (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (eta : ℝ)
 59851      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 59852      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) (hn : tensorQuad (g x) d=0) :
 59853      Tendsto (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs (covectorRead (w x) d)) eta
 59854        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 59855        eta*tensorQuad (coordinateRicci Gamma x) d=
 59856          2*Real.pi*tensorQuad (covectorStressField g gInv w (gibbsCoupling p) x) d := by
 59857    rw [past_zero_limit_iff _ _ (gibbs_area_error_limit P p hp hs (covectorRead (w x) d) eta hU hg hG ht),
 59858      gibbs_response_null_stress p (g x) (gInv x) (w x) d hn]
 59859    change -Real.pi*tensorQuad (covectorStressField g gInv w (gibbsCoupling p) x) d+
 59860      eta*tensorQuad (coordinateRicci Gamma x) d/2=0 ↔ _
 59861    constructor <;> intro hh <;> nlinarith only [hh]
 59862  
 59863  theorem gibbs_matching_produces_clausius
 59864      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 59865      (P : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 59866      (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (rate eta : ℝ)
 59867      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 59868      (hT : ∀ i j, DifferentiableOn ℝ (fun y => covectorStressField g gInv w (gibbsCoupling p) y i j) U)
 59869      (hn : tensorQuad (g x) d=0)
 59870      (harea : Tendsto (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs (covectorRead (w x) d)) eta
 59871        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 59872      Tendsto (fun t => horizonBalancePrimitive rate eta (inducedArea g P.curve P.screen.vectors)
 59873        (constructedHeat P (covectorStressField g gInv w (gibbsCoupling p)) rate hU hg hT) t/t^2)
 59874        (𝓝[<] 0) (𝓝 0) := by
 59875    have hh := microscopic_residual_coefficient (quadraticGibbsCurve p hp hs (covectorRead (w x) d))
 59876      hp rate eta (inducedArea g P.curve P.screen.vectors)
 59877      (constructedHeat P (covectorStressField g gInv w (gibbsCoupling p)) rate hU hg hT)
 59878      (gibbs_heat_matching P gInv w p hp hs rate hU hg hT hn) harea
 59879    simpa [quadratic_gibbs_tangent_zero,diagonalFisher] using hh
 59880  
 59881  theorem einstein_from_gibbs_area_matching
 59882      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 59883      (A B : TensorField4) (w : CovectorField4) (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 59884      (rate eta : ℝ) (hrate : rate≠0) (heta : eta≠0)
 59885      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 59886      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) (hw : SmoothVectorOn U w)
 59887      (hclosed : ClosedCovectorOn U w)
 59888      (hwave : CovectorWaveOn U (inverseFrameMetricField B) (frameLeviCivita A B) w)
 59889      (harea : ∀ x (hx : x∈U) d (hd : d≠0) (hn : tensorQuad (frameMetricField A x) d=0),
 59890        let P := localEquilibriumScreen U hU A B hAB hBA hA hB x d hx hd hn
 59891        Tendsto (fun t => microscopicAreaError (quadraticGibbsCurve p hp hs (covectorRead (w x) d)) eta
 59892          (inducedArea (frameMetricField A) P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 59893      ∃ cosmological : ℝ, ∀ x∈U, frameEinsteinTensor A B x+cosmological • frameMetricField A x=
 59894        (2*Real.pi/eta) • frameCovectorStress A B w (gibbsCoupling p) x := by
 59895    let T := frameCovectorStress A B w (gibbsCoupling p)
 59896    have hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U :=
 59897      covector_stress_field_differentiable U _ _ w _ (frame_metric_smooth U A hA)
 59898        (inverse_frame_metric_smooth U B hB) hw
 59899    have hsT : ∀ x∈U, (T x)ᵀ=T x :=
 59900      fun x _ => covector_stress_symmetric _ _ _ _ (frame_metric_symmetric A x)
 59901    apply einstein_from_constructed_clausius U hU A B hAB hBA hA hB T hT rate eta hconn hrate heta hsT
 59902      (frame_covector_stress_conserved U hU A B w _ hAB hBA hA hB hw hclosed hwave)
 59903    intro x hx d hd hn
 59904    exact gibbs_matching_produces_clausius
 59905      (localEquilibriumScreen U hU A B hAB hBA hA hB x d hx hd hn)
 59906      (inverseFrameMetricField B) w p hp hs rate eta hU (frame_metric_smooth U A hA)
 59907      hT hn (harea x hx d hd hn)
 59908  
 59909  #print axioms gibbs_coupling_nonnegative
 59910  #print axioms gibbs_response_null_stress
 59911  #print axioms gibbs_heat_error_limit
 59912  #print axioms gibbs_heat_matching
 59913  #print axioms gibbs_area_error_limit
````
