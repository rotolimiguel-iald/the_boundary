<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 18 de 484 · reading edition, part 18 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 20.322 a 21.570 do um.py; bytes [1293370, 1364570) da fonte (o original exato desta faixa: `curl -L -r 1293370-1364569 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0017.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0019.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0018.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 20322      SmoothVectorOn U (fun x =>
 20323        calibrationCovector (traceReverse (g x) (metricInverse g x) (T x)) j) :=
 20324    calibration_covector_smooth U _ (trace_reverse_field_smooth U g (metricInverse g) T hg
 20325      (constructed_metric_inverse_smooth U g hg hLor) hT) j
 20326  
 20327  #print axioms positiveCoupling
 20328  #print axioms negativeCoupling
 20329  #print axioms positive_coupling_positive
 20330  #print axioms negative_coupling_negative
 20331  #print axioms positiveScale
 20332  #print axioms negativeScale
 20333  #print axioms positive_scale_squared
 20334  #print axioms negative_scale_squared
 20335  #print axioms positive_scale_identity
 20336  #print axioms negative_scale_identity
 20337  #print axioms covector_stress_vector_smul
 20338  #print axioms weighted_scaled_stress
 20339  #print axioms positive_calibration
 20340  #print axioms negative_calibration
 20341  #print axioms CalibrationIndex
 20342  #print axioms calibrationAxisA
 20343  #print axioms calibrationAxisB
 20344  #print axioms calibrationCovector
 20345  #print axioms calibratedStress
 20346  #print axioms calibration_axes_normalized
 20347  #print axioms calibration_weights_positive
 20348  #print axioms calibration_weights_normalized
 20349  #print axioms calibrated_stress_is_signed_stress
 20350  #print axioms every_symmetric_source_has_unitary_calibration
 20351  #print axioms calibration_covector_smooth
 20352  #print axioms general_source_unitary_covectors_smooth
 20353  end
 20354  end ChatgptAudit.UnitaryCalibration
 20355  ''',
 20356      "TGLExt/JointCoherentGravitation.lean":
 20357  r'''-- ---------------------------------------------------------------------
 20358  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 20359  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 20360  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 20361  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 20362  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 20363  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 20364  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 20365  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 20366  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 20367  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 20368  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 20369  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 20370  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 20371  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 20372  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 20373  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 20374  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 20375  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 20376  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 20377  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 20378  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 20379  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 20380  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 20381  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 20382  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 20383  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 20384  -- ---------------------------------------------------------------------
 20385  import TGLExt.GeneralMetricClausius
 20386  import TGLExt.FiniteCoherentSources
 20387  import TGLExt.JointUnitaryPreparation
 20388  
 20389  set_option autoImplicit false
 20390  set_option maxHeartbeats 300000
 20391  namespace ChatgptAudit.JointGravitation
 20392  open Matrix Filter Topology Set TGLExt ChatgptAudit.GeneralMetric
 20393    ChatgptAudit.GeneralClausius ChatgptAudit.FiniteCoherentSource ChatgptAudit.JointUnitary
 20394    ChatgptAudit.Coherent023 ChatgptAudit.Unitary022 ChatgptAudit.Micro021
 20395    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 20396  open scoped ContDiff Matrix.Norms.Elementwise
 20397  noncomputable section
 20398  variable {ι : Type} [Fintype ι]
 20399  
 20400  def jointMatter (C : UnitaryLabelData ι) (g : TensorField4) (w : ι → CovectorField4) :
 20401      TensorField4 :=
 20402    finiteCoherentStressField g (metricInverse g) w C.weight C.axisA C.axisB C.initialU C.initialV
 20403  
 20404  def jointPreparation (C : UnitaryLabelData ι) (w : ι → CovectorField4)
 20405      (x direction : Coordinate4) : DiagonalStateCurve (jointBase C) :=
 20406    jointCovectorCurve C (fun j => w j x) direction
 20407  
 20408  theorem joint_matter_smooth (U : Set Coordinate4) (C : UnitaryLabelData ι)
 20409      (g : TensorField4) (w : ι → CovectorField4)
 20410      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20411      (hw : ∀ j, SmoothVectorOn U (w j)) : SmoothMatrixOn U (jointMatter C g w) :=
 20412    finite_coherent_stress_smooth U g (metricInverse g) w C.weight C.axisA C.axisB
 20413      C.initialU C.initialV hg (constructed_metric_inverse_smooth U g hg hLor) hw
 20414  
 20415  theorem joint_matter_differentiable (U : Set Coordinate4) (C : UnitaryLabelData ι)
 20416      (g : TensorField4) (w : ι → CovectorField4)
 20417      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20418      (hw : ∀ j, SmoothVectorOn U (w j)) :
 20419      ∀ i j, DifferentiableOn ℝ (fun x => jointMatter C g w x i j) U := by
 20420    intro i j
 20421    exact (joint_matter_smooth U C g w hg hLor hw i j).differentiableOn (by simp)
 20422  
 20423  theorem joint_matter_symmetric (C : UnitaryLabelData ι)
 20424      (g : TensorField4) (w : ι → CovectorField4) (x : Coordinate4)
 20425      (hg : (g x)ᵀ = g x) : (jointMatter C g w x)ᵀ = jointMatter C g w x :=
 20426    finite_coherent_stress_symmetric g (metricInverse g) w C.weight C.axisA C.axisB
 20427      C.initialU C.initialV x hg
 20428  
 20429  theorem joint_response_matches_matter (C : UnitaryLabelData ι)
 20430      (g : TensorField4) (w : ι → CovectorField4) (x direction : Coordinate4)
 20431      (hn : tensorQuad (g x) direction = 0) :
 20432      jointResponse C (fun j => covectorRead (w j x) direction) =
 20433        -Real.pi * tensorQuad (jointMatter C g w x) direction :=
 20434    finite_response_matches_null_source g (metricInverse g) w C.weight C.axisA C.axisB
 20435      C.initialU C.initialV x direction hn
 20436  
 20437  theorem joint_heat_matching
 20438      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 20439      (P : EquilibriumScreenData U g Gamma x direction)
 20440      (C : UnitaryLabelData ι) (w : ι → CovectorField4) (rate : ℝ)
 20441      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 20442      (hT : ∀ i j, DifferentiableOn ℝ (fun y => jointMatter C g w y i j) U)
 20443      (hn : tensorQuad (g x) direction = 0) :
 20444      Tendsto (fun t => microscopicHeatError (jointPreparation C w x direction) rate
 20445        (constructedHeat P (jointMatter C g w) rate hU hg hT) t / t^2)
 20446        (𝓝[<] 0) (𝓝 0) := by
 20447    let X := jointPreparation C w x direction
 20448    let heat := constructedHeat P (jointMatter C g w) rate hU hg hT
 20449    have hQ := constructed_heat_quadratic_limit P (jointMatter C g w) rate hU hg hT
 20450    have hK : Tendsto (fun t => modularIncrement (jointBase C) (X.weights t) / t^2)
 20451        (𝓝[<] 0) (𝓝 (jointResponse C (fun j => covectorRead (w j x) direction))) :=
 20452      joint_modular_quadratic_limit C (fun j => covectorRead (w j x) direction)
 20453    have hl := hQ.sub (hK.const_mul (rate / (2*Real.pi)))
 20454    have he : (fun t => microscopicHeatError X rate heat t / t^2) =
 20455        (fun t => heat t / t^2 - rate / (2*Real.pi) *
 20456          (modularIncrement (jointBase C) (X.weights t) / t^2)) := by
 20457      funext t
 20458      unfold microscopicHeatError
 20459      ring
 20460    change Tendsto (fun t => microscopicHeatError X rate heat t / t^2) _ _
 20461    rw [he]
 20462    rw [joint_response_matches_matter C g w x direction hn] at hl
 20463    have cancel (matter : ℝ) :
 20464        -rate * matter / 2 - rate / (2*Real.pi) * (-Real.pi * matter) = 0 := by
 20465      field_simp [Real.pi_ne_zero]
 20466      ring
 20467    rw [cancel] at hl
 20468    exact hl
 20469  
 20470  theorem joint_area_error_limit
 20471      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 20472      (P : EquilibriumScreenData U g Gamma x direction)
 20473      (C : UnitaryLabelData ι) (w : ι → CovectorField4) (eta : ℝ)
 20474      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 20475      (ht : ∀ i j k, Gamma x i k j = Gamma x j k i) :
 20476      Tendsto (fun t => microscopicAreaError (jointPreparation C w x direction) eta
 20477        (inducedArea g P.curve P.screen.vectors) t / t^2) (𝓝[<] 0)
 20478        (𝓝 (jointResponse C (fun j => covectorRead (w j x) direction) +
 20479          eta * tensorQuad (coordinateRicci Gamma x) direction / 2)) := by
 20480    let X := jointPreparation C w x direction
 20481    let A := inducedArea g P.curve P.screen.vectors
 20482    have hS : Tendsto (fun t => (finiteEntropy (X.weights t) - finiteEntropy (jointBase C)) / t^2)
 20483        (𝓝[<] 0) (𝓝 (jointResponse C (fun j => covectorRead (w j x) direction))) :=
 20484      joint_entropy_quadratic_limit C (fun j => covectorRead (w j x) direction)
 20485    have hA0 : A 0 = 1 := equilibrium_screen_area_initial _ _ _ _ _ P
 20486    have hA : Tendsto (fun t => (A t-A 0) / t^2) (𝓝[<] 0)
 20487        (𝓝 (-tensorQuad (coordinateRicci Gamma x) direction / 2)) := by
 20488      rw [hA0]
 20489      exact screen_area_quadratic_limit U hU g Gamma hg hG x direction P ht
 20490    have hl := hS.sub (hA.const_mul eta)
 20491    have he : (fun t => microscopicAreaError X eta A t / t^2) =
 20492        (fun t => (finiteEntropy (X.weights t) - finiteEntropy (jointBase C)) / t^2 -
 20493          eta * ((A t-A 0) / t^2)) := by
 20494      funext t
 20495      unfold microscopicAreaError
 20496      ring
 20497    change Tendsto (fun t => microscopicAreaError X eta A t / t^2) _ _
 20498    rw [he]
 20499    have coefficient (response ricci : ℝ) :
 20500        response - eta * (-ricci / 2) = response + eta * ricci / 2 := by ring
 20501    rw [coefficient] at hl
 20502    exact hl
 20503  
 20504  theorem joint_area_matching_iff_ricci
 20505      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 20506      (P : EquilibriumScreenData U g Gamma x direction)
 20507      (C : UnitaryLabelData ι) (w : ι → CovectorField4) (eta : ℝ)
 20508      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 20509      (ht : ∀ i j k, Gamma x i k j = Gamma x j k i)
 20510      (hn : tensorQuad (g x) direction = 0) :
 20511      Tendsto (fun t => microscopicAreaError (jointPreparation C w x direction) eta
 20512        (inducedArea g P.curve P.screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0) ↔
 20513        eta * tensorQuad (coordinateRicci Gamma x) direction =
 20514          2*Real.pi * tensorQuad (jointMatter C g w x) direction := by
 20515    rw [past_zero_limit_iff _ _ (joint_area_error_limit P C w eta hU hg hG ht),
 20516      joint_response_matches_matter C g w x direction hn]
 20517    have scalar_balance (ricci matter : ℝ) :
 20518        -Real.pi * matter + eta * ricci / 2 = 0 ↔ eta * ricci = 2*Real.pi*matter := by
 20519      constructor <;> intro hh <;> nlinarith only [hh]
 20520    exact scalar_balance _ _
 20521  
 20522  theorem joint_area_implies_clausius
 20523      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 20524      (P : EquilibriumScreenData U g Gamma x direction)
 20525      (C : UnitaryLabelData ι) (w : ι → CovectorField4) (rate eta : ℝ)
 20526      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 20527      (hT : ∀ i j, DifferentiableOn ℝ (fun y => jointMatter C g w y i j) U)
 20528      (hn : tensorQuad (g x) direction = 0)
 20529      (harea : Tendsto (fun t => microscopicAreaError (jointPreparation C w x direction) eta
 20530        (inducedArea g P.curve P.screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0)) :
 20531      Tendsto (fun t => horizonBalancePrimitive rate eta (inducedArea g P.curve P.screen.vectors)
 20532        (constructedHeat P (jointMatter C g w) rate hU hg hT) t / t^2) (𝓝[<] 0) (𝓝 0) := by
 20533    have hl := microscopic_residual_coefficient (jointPreparation C w x direction)
 20534      (joint_base_positive C) rate eta _ _
 20535      (joint_heat_matching P C w rate hU hg hT hn) harea
 20536    have hz : (jointPreparation C w x direction).tangent 0 = 0 :=
 20537      joint_curve_tangent_zero C (fun j => covectorRead (w j x) direction)
 20538    rw [hz] at hl
 20539    have hf : diagonalFisher (jointBase C) (0 : ι × Fin 2 → ℝ) = 0 := by
 20540      simp only [diagonalFisher, Pi.zero_apply, zero_pow (by decide : 2 ≠ 0),
 20541        zero_div, Finset.sum_const_zero]
 20542    simpa only [hf, zero_div, mul_zero] using hl
 20543  
 20544  theorem joint_matter_conserved_of_sectors
 20545      (U : Set Coordinate4) (hU : IsOpen U) (C : UnitaryLabelData ι)
 20546      (g : TensorField4) (w : ι → CovectorField4)
 20547      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20548      (hw : ∀ j, SmoothVectorOn U (w j))
 20549      (hsector : ∀ q, ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g)
 20550        (leviCivitaField g (metricInverse g))
 20551        (covectorStressField g (metricInverse g) (w q)
 20552          (coherentCoupling (C.axisA q) (C.axisB q) (C.initialU q) (C.initialV q))) x j = 0) :
 20553      ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g)
 20554        (leviCivitaField g (metricInverse g)) (jointMatter C g w) x j = 0 := by
 20555    intro x hx j
 20556    rw [jointMatter, finiteCoherentStressField,
 20557      finite_covector_stress_divergence U hU g (metricInverse g)
 20558        (leviCivitaField g (metricInverse g)) w C.weight _
 20559        hg (constructed_metric_inverse_smooth U g hg hLor) hw x hx j]
 20560    apply Finset.sum_eq_zero
 20561    intro q _
 20562    rw [hsector q x hx j, mul_zero]
 20563  
 20564  theorem joint_matter_conserved_of_closed_wave
 20565      (U : Set Coordinate4) (hU : IsOpen U) (C : UnitaryLabelData ι)
 20566      (g : TensorField4) (w : ι → CovectorField4)
 20567      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20568      (hw : ∀ j, SmoothVectorOn U (w j))
 20569      (hclosed : ∀ j, ClosedCovectorOn U (w j))
 20570      (hwave : ∀ j, CovectorWaveOn U (metricInverse g) (leviCivitaField g (metricInverse g)) (w j)) :
 20571      ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g)
 20572        (leviCivitaField g (metricInverse g)) (jointMatter C g w) x j = 0 := by
 20573    have hs : ∀ x ∈ U, (g x)ᵀ = g x :=
 20574      fun x hx => lorentz_metric_symmetric (g x) (hLor x hx)
 20575    have hl : ∀ x ∈ U, metricInverse g x * g x = 1 :=
 20576      fun x hx => constructed_metric_inverse_left g x (hLor x hx)
 20577    have hr : ∀ x ∈ U, g x * metricInverse g x = 1 :=
 20578      fun x hx => constructed_metric_inverse_right g x (hLor x hx)
 20579    exact finite_coherent_stress_conserved U hU g (metricInverse g)
 20580      (leviCivitaField g (metricInverse g)) w C.weight C.axisA C.axisB C.initialU C.initialV
 20581      hg (constructed_metric_inverse_smooth U g hg hLor) hw
 20582      (levi_civita_field_metric_compatible U hU g (metricInverse g) hs hl hr) hs hl hr
 20583      (levi_civita_field_torsion_free U hU g (metricInverse g) hs) hclosed hwave
 20584  
 20585  theorem joint_einstein_from_area
 20586      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 20587      (C : UnitaryLabelData ι) (g : TensorField4) (w : ι → CovectorField4)
 20588      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20589      (hw : ∀ j, SmoothVectorOn U (w j))
 20590      (screens : MetricScreenFamily U g) (eta : ℝ) (heta : eta ≠ 0)
 20591      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g)
 20592        (leviCivitaField g (metricInverse g)) (jointMatter C g w) x j = 0)
 20593      (harea : ∀ x (hx : x ∈ U) direction (hv : direction ≠ 0)
 20594        (hn : tensorQuad (g x) direction = 0),
 20595        Tendsto (fun t => microscopicAreaError (jointPreparation C w x direction) eta
 20596          (inducedArea g (screens x hx direction hv hn).curve
 20597            (screens x hx direction hv hn).screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0)) :
 20598      ∃ cosmological : ℝ, ∀ x ∈ U,
 20599        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 20600          cosmological • g x = (2*Real.pi/eta) • jointMatter C g w x := by
 20601    have divide_balance (ricci matter : ℝ) (h : eta * ricci = 2*Real.pi*matter) :
 20602        ricci - (2*Real.pi/eta)*matter = 0 := by
 20603      apply (mul_left_cancel₀ heta)
 20604      field_simp [heta]
 20605      nlinarith only [h]
 20606    apply metric_only_einstein_equation U hU hconn g (jointMatter C g w) (2*Real.pi/eta)
 20607      hLor hg (joint_matter_differentiable U C g w hg hLor hw)
 20608      (fun x hx => joint_matter_symmetric C g w x (lorentz_metric_symmetric (g x) (hLor x hx)))
 20609    · intro x hx direction hn
 20610      by_cases hv : direction = 0
 20611      · subst direction
 20612        simp [tensorQuad]
 20613      · have hG := levi_civita_field_smooth U hU g (metricInverse g) hg
 20614          (constructed_metric_inverse_smooth U g hg hLor)
 20615        have ht := levi_civita_field_torsion_free U hU g (metricInverse g)
 20616          (fun y hy => lorentz_metric_symmetric (g y) (hLor y hy))
 20617        have hb := (joint_area_matching_iff_ricci (screens x hx direction hv hn)
 20618          C w eta hU hg hG (ht x hx) hn).mp (harea x hx direction hv hn)
 20619        rw [tensorQuad_sub_smul]
 20620        exact divide_balance _ _ hb
 20621    · exact hd
 20622  
 20623  theorem joint_einstein_from_area_and_closed_wave
 20624      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 20625      (C : UnitaryLabelData ι) (g : TensorField4) (w : ι → CovectorField4)
 20626      (hg : SmoothMatrixOn U g) (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 20627      (hw : ∀ j, SmoothVectorOn U (w j))
 20628      (hclosed : ∀ j, ClosedCovectorOn U (w j))
 20629      (hwave : ∀ j, CovectorWaveOn U (metricInverse g) (leviCivitaField g (metricInverse g)) (w j))
 20630      (screens : MetricScreenFamily U g) (eta : ℝ) (heta : eta ≠ 0)
 20631      (harea : ∀ x (hx : x ∈ U) direction (hv : direction ≠ 0)
 20632        (hn : tensorQuad (g x) direction = 0),
 20633        Tendsto (fun t => microscopicAreaError (jointPreparation C w x direction) eta
 20634          (inducedArea g (screens x hx direction hv hn).curve
 20635            (screens x hx direction hv hn).screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0)) :
 20636      ∃ cosmological : ℝ, ∀ x ∈ U,
 20637        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 20638          cosmological • g x = (2*Real.pi/eta) • jointMatter C g w x :=
 20639    joint_einstein_from_area U hU hconn C g w hg hLor hw screens eta heta
 20640      (joint_matter_conserved_of_closed_wave U hU C g w hg hLor hw hclosed hwave) harea
 20641  
 20642  #print axioms jointMatter
 20643  #print axioms jointPreparation
 20644  #print axioms joint_matter_smooth
 20645  #print axioms joint_matter_differentiable
 20646  #print axioms joint_matter_symmetric
 20647  #print axioms joint_response_matches_matter
 20648  #print axioms joint_heat_matching
 20649  #print axioms joint_area_error_limit
 20650  #print axioms joint_area_matching_iff_ricci
 20651  #print axioms joint_area_implies_clausius
 20652  #print axioms joint_matter_conserved_of_sectors
 20653  #print axioms joint_matter_conserved_of_closed_wave
 20654  #print axioms joint_einstein_from_area
 20655  #print axioms joint_einstein_from_area_and_closed_wave
 20656  
 20657  end
 20658  end ChatgptAudit.JointGravitation
 20659  ''',
 20660      "TGLExt/StaticDynamicUnitary.lean":
 20661  r'''-- ---------------------------------------------------------------------
 20662  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 20663  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 20664  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 20665  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 20666  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 20667  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 20668  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 20669  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 20670  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 20671  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 20672  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 20673  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 20674  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 20675  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 20676  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 20677  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 20678  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 20679  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 20680  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 20681  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 20682  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 20683  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 20684  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 20685  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 20686  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 20687  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 20688  -- ---------------------------------------------------------------------
 20689  import TGLExt.StaticDynamicMixture
 20690  
 20691  set_option autoImplicit false
 20692  set_option maxHeartbeats 600000
 20693  namespace ChatgptAudit.StaticDynamicUnitary
 20694  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.JointUnitary
 20695    ChatgptAudit.StaticDynamic ChatgptAudit.Unitary022
 20696  noncomputable section
 20697  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 20698  
 20699  def mixedLabelEquiv : (ι ⊕ (Fin 2 × κ)) ≃ (ι ⊕ (κ × Fin 2)) :=
 20700    Equiv.sumCongr (Equiv.refl ι) (Equiv.prodComm (Fin 2) κ)
 20701  
 20702  def mixedBlockFlow [DecidableEq ι] [DecidableEq κ]
 20703      (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ) :
 20704      Matrix (ι ⊕ (Fin 2 × κ)) (ι ⊕ (Fin 2 × κ)) ℂ :=
 20705    Matrix.fromBlocks 1 0 0 (jointBlockFlow C frequency (Real.sqrt 2*t))
 20706  
 20707  theorem mixed_block_flow_unitary [DecidableEq ι] [DecidableEq κ]
 20708      (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ) :
 20709      (mixedBlockFlow (ι := ι) C frequency t)ᴴ * mixedBlockFlow C frequency t = 1 ∧
 20710        mixedBlockFlow (ι := ι) C frequency t * (mixedBlockFlow C frequency t)ᴴ = 1 := by
 20711    have h := joint_block_flow_unitary C frequency (Real.sqrt 2*t)
 20712    constructor
 20713    · simp only [mixedBlockFlow, Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_one,
 20714        Matrix.conjTranspose_zero, Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_zero,
 20715        Matrix.zero_mul, add_zero, zero_add, h.1, Matrix.fromBlocks_one]
 20716    · simp only [mixedBlockFlow, Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_one,
 20717        Matrix.conjTranspose_zero, Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_zero,
 20718        Matrix.zero_mul, add_zero, zero_add, h.2, Matrix.fromBlocks_one]
 20719  
 20720  omit [Fintype ι] in
 20721  theorem mixed_block_flow_zero [DecidableEq ι] [DecidableEq κ]
 20722      (C : UnitaryLabelData κ) (frequency : κ → ℝ) :
 20723      mixedBlockFlow (ι := ι) C frequency 0 = 1 := by
 20724    simp only [mixedBlockFlow, jointBlockFlow, mul_zero, pair_flow_zero]
 20725    have h : Matrix.blockDiagonal (fun _ : κ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 :=
 20726      Matrix.blockDiagonal_one
 20727    rw [h]
 20728    exact Matrix.fromBlocks_one
 20729  
 20730  def mixedInitialAmplitude (q : ι → ℝ) (C : UnitaryLabelData κ) :
 20731      ι ⊕ (Fin 2 × κ) → ℂ :=
 20732    Sum.elim
 20733      (fun i => (Real.sqrt (1/2 : ℝ) : ℂ) * (Real.sqrt (q i) : ℂ))
 20734      (fun k => (Real.sqrt (1/2 : ℝ) : ℂ) * jointInitialAmplitude C k)
 20735  
 20736  def mixedBlockAmplitude (q : ι → ℝ) (C : UnitaryLabelData κ)
 20737      (frequency : κ → ℝ) (t : ℝ) : ι ⊕ (Fin 2 × κ) → ℂ :=
 20738    Sum.elim
 20739      (fun i => (Real.sqrt (1/2 : ℝ) : ℂ) * (Real.sqrt (q i) : ℂ))
 20740      (fun k => (Real.sqrt (1/2 : ℝ) : ℂ) *
 20741        jointBlockAmplitude C frequency (Real.sqrt 2*t) k)
 20742  
 20743  theorem mixed_block_flow_prepares_amplitude [DecidableEq ι] [DecidableEq κ]
 20744      (q : ι → ℝ) (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ) :
 20745      mixedBlockFlow C frequency t *ᵥ mixedInitialAmplitude q C =
 20746        mixedBlockAmplitude q C frequency t := by
 20747    unfold mixedBlockFlow
 20748    rw [Matrix.fromBlocks_mulVec]
 20749    have hl : mixedInitialAmplitude q C ∘ Sum.inl =
 20750        (fun i => (Real.sqrt (1/2 : ℝ) : ℂ) * (Real.sqrt (q i) : ℂ)) := rfl
 20751    have hr : mixedInitialAmplitude q C ∘ Sum.inr =
 20752        (Real.sqrt (1/2 : ℝ) : ℂ) • jointInitialAmplitude C := rfl
 20753    rw [hl, hr, Matrix.one_mulVec, Matrix.zero_mulVec, add_zero,
 20754      Matrix.zero_mulVec, zero_add, Matrix.mulVec_smul, joint_block_flow_prepares_amplitude]
 20755    rfl
 20756  
 20757  theorem mixed_block_amplitude_zero [DecidableEq ι] [DecidableEq κ]
 20758      (q : ι → ℝ) (C : UnitaryLabelData κ) (frequency : κ → ℝ) :
 20759      mixedBlockAmplitude q C frequency 0 = mixedInitialAmplitude q C := by
 20760    have h := mixed_block_flow_prepares_amplitude q C frequency 0
 20761    rw [mixed_block_flow_zero, Matrix.one_mulVec] at h
 20762    exact h.symm
 20763  
 20764  theorem sqrt_half_amplitude_weight (z : ℂ) :
 20765      ((Real.sqrt (1/2 : ℝ) : ℂ)*z) * star ((Real.sqrt (1/2 : ℝ) : ℂ)*z) =
 20766        ((1/2 : ℝ) : ℂ)*(z*star z) := by
 20767    have hs : (Real.sqrt (1/2 : ℝ) : ℂ)^2 = ((1/2 : ℝ) : ℂ) := by
 20768      exact_mod_cast Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 1/2)
 20769    calc
 20770      _ = (Real.sqrt (1/2 : ℝ) : ℂ)^2*(z*star z) := by
 20771        simp only [star_mul, Complex.star_def, Complex.conj_ofReal]
 20772        ring
 20773      _ = _ := by rw [hs]
 20774  
 20775  theorem mixed_block_amplitude_weights
 20776      (q : ι → ℝ) (hq : ∑ i, q i = 1) (hqp : ∀ i, 0 ≤ q i)
 20777      (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ)
 20778      (k : ι ⊕ (Fin 2 × κ)) :
 20779      mixedBlockAmplitude q C frequency t k * star (mixedBlockAmplitude q C frequency t k) =
 20780        (((mixedCurve q hq (jointUnitaryCurve C frequency)).weights t
 20781          (mixedLabelEquiv k)) : ℂ) := by
 20782    cases k with
 20783    | inl i =>
 20784      have hs : (Real.sqrt (q i) : ℂ)^2 = (q i : ℂ) := by
 20785        exact_mod_cast Real.sq_sqrt (hqp i)
 20786      change ((Real.sqrt (1/2 : ℝ) : ℂ)*(Real.sqrt (q i) : ℂ)) *
 20787        star ((Real.sqrt (1/2 : ℝ) : ℂ)*(Real.sqrt (q i) : ℂ)) =
 20788          (((1/2 : ℝ)*q i : ℝ) : ℂ)
 20789      rw [sqrt_half_amplitude_weight]
 20790      simp only [Complex.star_def, Complex.conj_ofReal, ← pow_two, hs, Complex.ofReal_mul]
 20791    | inr k =>
 20792      change ((Real.sqrt (1/2 : ℝ) : ℂ)*jointBlockAmplitude C frequency (Real.sqrt 2*t) k) *
 20793        star ((Real.sqrt (1/2 : ℝ) : ℂ)*jointBlockAmplitude C frequency (Real.sqrt 2*t) k) =
 20794          (((1/2 : ℝ)*jointWeights C frequency (Real.sqrt 2*t) (k.2,k.1) : ℝ) : ℂ)
 20795      rw [sqrt_half_amplitude_weight, joint_block_amplitude_weights]
 20796      exact (Complex.ofReal_mul _ _).symm
 20797  
 20798  theorem mixed_block_amplitude_normalized
 20799      (q : ι → ℝ) (hq : ∑ i, q i = 1) (hqp : ∀ i, 0 ≤ q i)
 20800      (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ) :
 20801      ∑ k, mixedBlockAmplitude q C frequency t k * star (mixedBlockAmplitude q C frequency t k) =
 20802        (1 : ℂ) := by
 20803    calc
 20804      _ = ∑ k, (((mixedCurve q hq (jointUnitaryCurve C frequency)).weights t k) : ℂ) := by
 20805        exact Fintype.sum_equiv mixedLabelEquiv _ _
 20806          (fun k => mixed_block_amplitude_weights q hq hqp C frequency t k)
 20807      _ = 1 := by
 20808        exact_mod_cast (mixedCurve q hq (jointUnitaryCurve C frequency)).trace_one t
 20809  
 20810  theorem mixed_initial_amplitude_normalized [DecidableEq ι] [DecidableEq κ]
 20811      (q : ι → ℝ) (hq : ∑ i, q i = 1) (hqp : ∀ i, 0 ≤ q i)
 20812      (C : UnitaryLabelData κ) (frequency : κ → ℝ) :
 20813      ∑ k, mixedInitialAmplitude q C k * star (mixedInitialAmplitude q C k) = (1 : ℂ) := by
 20814    rw [← mixed_block_amplitude_zero q C frequency]
 20815    exact mixed_block_amplitude_normalized q hq hqp C frequency 0
 20816  
 20817  theorem mixed_flow_diagonal_readout [DecidableEq ι] [DecidableEq κ]
 20818      (q : ι → ℝ) (hq : ∑ i, q i = 1) (hqp : ∀ i, 0 ≤ q i)
 20819      (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ)
 20820      (k : ι ⊕ (Fin 2 × κ)) :
 20821      (mixedBlockFlow C frequency t *ᵥ mixedInitialAmplitude q C) k *
 20822        star ((mixedBlockFlow C frequency t *ᵥ mixedInitialAmplitude q C) k) =
 20823        (((mixedCurve q hq (jointUnitaryCurve C frequency)).weights t (mixedLabelEquiv k)) : ℂ) := by
 20824    rw [mixed_block_flow_prepares_amplitude]
 20825    exact mixed_block_amplitude_weights q hq hqp C frequency t k
 20826  
 20827  #print axioms mixedLabelEquiv
 20828  #print axioms mixedBlockFlow
 20829  #print axioms mixed_block_flow_unitary
 20830  #print axioms mixed_block_flow_zero
 20831  #print axioms mixedInitialAmplitude
 20832  #print axioms mixedBlockAmplitude
 20833  #print axioms mixed_block_flow_prepares_amplitude
 20834  #print axioms mixed_block_amplitude_zero
 20835  #print axioms sqrt_half_amplitude_weight
 20836  #print axioms mixed_block_amplitude_weights
 20837  #print axioms mixed_block_amplitude_normalized
 20838  #print axioms mixed_initial_amplitude_normalized
 20839  #print axioms mixed_flow_diagonal_readout
 20840  end
 20841  end ChatgptAudit.StaticDynamicUnitary
 20842  ''',
 20843      "TGLExt/MetricRicciVariation.lean":
 20844  r'''-- ---------------------------------------------------------------------
 20845  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 20846  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 20847  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 20848  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 20849  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 20850  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 20851  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 20852  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 20853  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 20854  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 20855  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 20856  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 20857  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 20858  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 20859  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 20860  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 20861  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 20862  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 20863  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 20864  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 20865  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 20866  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 20867  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 20868  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 20869  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 20870  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 20871  -- ---------------------------------------------------------------------
 20872  import TGLExt.JointCurvatureVariation
 20873  import TGLExt.LeviCivitaMetricVariation
 20874  
 20875  set_option autoImplicit false
 20876  set_option maxHeartbeats 600000
 20877  namespace ChatgptAudit.MetricRicci
 20878  open Matrix Filter Topology Set ChatgptAudit.CurvedConnection
 20879    ChatgptAudit.JointCurvature ChatgptAudit.MetricVariation
 20880  open scoped ContDiff
 20881  noncomputable section
 20882  
 20883  def JointSmoothMatrixOn (W : Set ParameterSpace) (A : ParameterSpace → Tensor4) : Prop :=
 20884    ∀ i j, ContDiffOn ℝ ∞ (fun z => A z i j) W
 20885  
 20886  #print axioms JointSmoothMatrixOn
 20887  
 20888  def metricJointField (g h : TensorField4) (z : ParameterSpace) : Tensor4 :=
 20889    g z.2 + z.1 • h z.2
 20890  
 20891  #print axioms metricJointField
 20892  
 20893  def metricNonsingularDomain (U : Set Coordinate4) (g h : TensorField4) : Set ParameterSpace :=
 20894    {z | z.2∈U ∧ (metricJointField g h z).det≠0}
 20895  
 20896  #print axioms metricNonsingularDomain
 20897  
 20898  theorem joint_matrix_determinant_smooth
 20899      (W : Set ParameterSpace) (A : ParameterSpace → Tensor4) (hA : JointSmoothMatrixOn W A) :
 20900      ContDiffOn ℝ ∞ (fun z => (A z).det) W := by
 20901    simp_rw [Matrix.det_apply']
 20902    unfold JointSmoothMatrixOn at hA
 20903    fun_prop
 20904  
 20905  #print axioms joint_matrix_determinant_smooth
 20906  
 20907  theorem joint_matrix_adjugate_smooth
 20908      (W : Set ParameterSpace) (A : ParameterSpace → Tensor4) (hA : JointSmoothMatrixOn W A) :
 20909      JointSmoothMatrixOn W (fun z => (A z).adjugate) := by
 20910    intro i j
 20911    simp_rw [Matrix.adjugate_apply]
 20912    apply joint_matrix_determinant_smooth W (fun z => (A z).updateRow j (Pi.single i 1))
 20913    intro a b
 20914    by_cases he : a=j
 20915    · simp only [Matrix.updateRow_apply, he, if_true]
 20916      exact contDiffOn_const
 20917    · simp only [Matrix.updateRow_apply, he, if_false]
 20918      exact hA a b
 20919  
 20920  #print axioms joint_matrix_adjugate_smooth
 20921  
 20922  theorem joint_matrix_inverse_smooth
 20923      (W : Set ParameterSpace) (A : ParameterSpace → Tensor4) (hA : JointSmoothMatrixOn W A)
 20924      (hdet : ∀ z∈W, (A z).det≠0) :
 20925      JointSmoothMatrixOn W (fun z => (A z)⁻¹) := by
 20926    have hd := (joint_matrix_determinant_smooth W A hA).inv hdet
 20927    have ha := joint_matrix_adjugate_smooth W A hA
 20928    intro i j
 20929    simpa only [Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul] using
 20930      hd.mul (ha i j)
 20931  
 20932  #print axioms joint_matrix_inverse_smooth
 20933  
 20934  theorem metric_joint_field_smooth (U : Set Coordinate4) (g h : TensorField4)
 20935      (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h) :
 20936      JointSmoothMatrixOn {z : ParameterSpace | z.2∈U} (metricJointField g h) := by
 20937    intro i j
 20938    change ContDiffOn ℝ ∞ (fun z : ParameterSpace => g z.2 i j + z.1*h z.2 i j) _
 20939    exact ((hg i j).comp contDiffOn_snd (fun z hz => hz)).add
 20940      (contDiffOn_fst.mul ((hh i j).comp contDiffOn_snd (fun z hz => hz)))
 20941  
 20942  #print axioms metric_joint_field_smooth
 20943  
 20944  theorem metric_nonsingular_domain_open (U : Set Coordinate4) (hU : IsOpen U)
 20945      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h) :
 20946      IsOpen (metricNonsingularDomain U g h) := by
 20947    let V : Set ParameterSpace := {z | z.2∈U}
 20948    have hV : IsOpen V := hU.preimage continuous_snd
 20949    have hD := joint_matrix_determinant_smooth V (metricJointField g h)
 20950      (metric_joint_field_smooth U g h hg hh)
 20951    apply isOpen_iff_mem_nhds.mpr
 20952    intro z hz
 20953    have hcont : ContinuousAt (fun w => (metricJointField g h w).det) z :=
 20954      hD.continuousOn.continuousAt (hV.mem_nhds hz.1)
 20955    have hne : {r : ℝ | r≠0} ∈ 𝓝 ((metricJointField g h z).det) :=
 20956      isOpen_ne.mem_nhds hz.2
 20957    filter_upwards [hV.mem_nhds hz.1, hcont.eventually hne] with y hy hd
 20958    exact ⟨hy,hd⟩
 20959  
 20960  #print axioms metric_nonsingular_domain_open
 20961  
 20962  theorem metric_zero_in_domain (U : Set Coordinate4) (g h : TensorField4)
 20963      (x : Coordinate4) (hx : x∈U) (hi : IsUnit (g x)) :
 20964      (0,x)∈metricNonsingularDomain U g h := by
 20965    change x∈U ∧ (g x+(0:ℝ) • h x).det≠0
 20966    simpa only [zero_smul, add_zero] using
 20967      And.intro hx (isUnit_iff_ne_zero.mp ((Matrix.isUnit_iff_isUnit_det (g x)).mp hi))
 20968  
 20969  #print axioms metric_zero_in_domain
 20970  
 20971  theorem lower_metric_jet_smooth (U : Set Coordinate4) (hU : IsOpen U)
 20972      (g : TensorField4) (hg : SmoothMatrixOn U g) (i a b : Fin 4) :
 20973      ContDiffOn ℝ ∞ (fun x => lowerChristoffelJet (tensorFieldJet g x) i a b) U :=
 20974    (((tensorFieldJet_smooth U hU g hg i a b).add
 20975      (tensorFieldJet_smooth U hU g hg b i a)).sub
 20976        (tensorFieldJet_smooth U hU g hg a i b)).div_const 2
 20977  
 20978  #print axioms lower_metric_jet_smooth
 20979  
 20980  theorem perturbed_levi_civita_joint_smooth (U : Set Coordinate4) (hU : IsOpen U)
 20981      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h) :
 20982      JointSmoothConnectionOn (metricNonsingularDomain U g h) (perturbedLeviCivita g h) := by
 20983    let W := metricNonsingularDomain U g h
 20984    have hA : JointSmoothMatrixOn W (metricJointField g h) := by
 20985      intro i j
 20986      exact (metric_joint_field_smooth U g h hg hh i j).mono (fun z hz => hz.1)
 20987    have hInv := joint_matrix_inverse_smooth W (metricJointField g h) hA (fun z hz => hz.2)
 20988    have hLg (i a b : Fin 4) :
 20989        ContDiffOn ℝ ∞ (fun z : ParameterSpace =>
 20990          lowerChristoffelJet (tensorFieldJet g z.2) i a b) W :=
 20991      (lower_metric_jet_smooth U hU g hg i a b).comp contDiffOn_snd (fun z hz => hz.1)
 20992    have hLh (i a b : Fin 4) :
 20993        ContDiffOn ℝ ∞ (fun z : ParameterSpace =>
 20994          lowerChristoffelJet (tensorFieldJet h z.2) i a b) W :=
 20995      (lower_metric_jet_smooth U hU h hh i a b).comp contDiffOn_snd (fun z hz => hz.1)
 20996    intro i a b
 20997    have hRhs : ContDiffOn ℝ ∞ (fun z : ParameterSpace =>
 20998        ∑ k : Fin 4, (metricJointField g h z)⁻¹ a k *
 20999          (lowerChristoffelJet (tensorFieldJet g z.2) i k b +
 21000            z.1*lowerChristoffelJet (tensorFieldJet h z.2) i k b)) W := by
 21001      apply ContDiffOn.sum
 21002      intro k _
 21003      exact (hInv a k).mul ((hLg i k b).add (contDiffOn_fst.mul (hLh i k b)))
 21004    apply hRhs.congr
 21005    intro z hz
 21006    exact congrArg (fun M : Tensor4 => M a b)
 21007      (perturbed_levi_civita_jet_formula U hU g h hg hh z.2 hz.1 z.1 i)
 21008  
 21009  #print axioms perturbed_levi_civita_joint_smooth
 21010  
 21011  theorem perturbed_levi_civita_at_zero (g h : TensorField4) :
 21012      perturbedLeviCivita g h 0 = leviCivitaField g (fun x => (g x)⁻¹) := by
 21013    unfold perturbedLeviCivita perturbedMetricInverse metricPerturbation
 21014    simp only [zero_smul, add_zero]
 21015  
 21016  #print axioms perturbed_levi_civita_at_zero
 21017  
 21018  theorem metric_time_derivative_eq_on (U : Set Coordinate4) (hU : IsOpen U)
 21019      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 21020      (hi : ∀ x∈U, IsUnit (g x)) :
 21021      EqOn (connectionTimeDerivative (perturbedLeviCivita g h) 0)
 21022        (metricConnectionVariation g h) U := by
 21023    intro x hx
 21024    funext i a b
 21025    have H := connection_parameter_derivative (metricNonsingularDomain U g h)
 21026      (metric_nonsingular_domain_open U hU g h hg hh) (perturbedLeviCivita g h)
 21027      (perturbed_levi_civita_joint_smooth U hU g h hg hh) 0 x
 21028      (metric_zero_in_domain U g h x hx (hi x hx)) i a b
 21029    have M := levi_civita_metric_first_variation U hU g h hg hh x hx (hi x hx) i
 21030    exact H.unique ((hasDerivAt_pi.mp (hasDerivAt_pi.mp M a)) b)
 21031  
 21032  #print axioms metric_time_derivative_eq_on
 21033  
 21034  theorem ricci_variation_congr_on (U : Set Coordinate4) (hU : IsOpen U)
 21035      (Gamma C D : ConnectionField4) (hCD : EqOn C D U) (x : Coordinate4) (hx : x∈U) :
 21036      ricciVariation Gamma C x=ricciVariation Gamma D x := by
 21037    have hJ (i j : Fin 4) : connectionFirstJet C x i j=connectionFirstJet D x i j :=
 21038      congrArg (fun J => J i) (tensorFieldJet_congr_on U hU
 21039        (fun y => C y j) (fun y => D y j)
 21040        (fun y hy => congrFun (hCD hy) j) x hx)
 21041    ext b j
 21042    simp only [ricciVariation]
 21043    apply Finset.sum_congr rfl
 21044    intro a _
 21045    unfold curvatureVariation
 21046    rw [hJ a j, hJ j a, hCD hx]
 21047  
 21048  #print axioms ricci_variation_congr_on
 21049  
 21050  /-- The derivative is of the actual metric-induced Levi-Civita family, with no jet hypothesis. -/
 21051  theorem metric_ricci_first_variation
 21052      (U : Set Coordinate4) (hU : IsOpen U) (g h : TensorField4)
 21053      (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h) (hi : ∀ x∈U, IsUnit (g x))
 21054      (x : Coordinate4) (hx : x∈U) (b j : Fin 4) :
 21055      HasDerivAt (fun t => coordinateRicci (perturbedLeviCivita g h t) x b j)
 21056        (ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 21057          (metricConnectionVariation g h) x b j) 0 := by
 21058    have H := ricci_of_joint_family_derivative (metricNonsingularDomain U g h)
 21059      (metric_nonsingular_domain_open U hU g h hg hh) (perturbedLeviCivita g h)
 21060      (perturbed_levi_civita_joint_smooth U hU g h hg hh) 0 x
 21061      (metric_zero_in_domain U g h x hx (hi x hx)) b j
 21062    rw [perturbed_levi_civita_at_zero] at H
 21063    rw [ricci_variation_congr_on U hU _ _ _
 21064      (metric_time_derivative_eq_on U hU g h hg hh hi) x hx] at H
 21065    exact H
 21066  
 21067  #print axioms metric_ricci_first_variation
 21068  
 21069  end
 21070  end ChatgptAudit.MetricRicci
 21071  ''',
 21072      "TGLExt/AdmissiblePauliInteraction.lean":
 21073  r'''-- ---------------------------------------------------------------------
 21074  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21075  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21076  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21077  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21078  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21079  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21080  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21081  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21082  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21083  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21084  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21085  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21086  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21087  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21088  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21089  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21090  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21091  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21092  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 21093  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21094  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21095  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21096  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21097  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21098  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21099  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21100  -- ---------------------------------------------------------------------
 21101  import TGLExt.PauliInteractionWitness
 21102  
 21103  set_option autoImplicit false
 21104  set_option maxHeartbeats 600000
 21105  
 21106  namespace ChatgptAudit.AdmissibleInteraction
 21107  open TGLExt ChatgptAudit ChatgptAudit.Observable035
 21108    ChatgptAudit.SummableInteraction ChatgptAudit.InteractionWitness Filter Topology
 21109  noncomputable section
 21110  
 21111  /-- Admissible coefficients carry the actual summability proof. -/
 21112  structure SummableCouplingData where
 21113    value : ℕ → ℝ
 21114    norm_summable : Summable (fun j => |value j|)
 21115  
 21116  def certifiedInteraction (P : SiteProfile) (c : SummableCouplingData) :
 21117      InteractionOperator P := interactionLimit P c.value
 21118  
 21119  def certifiedPrefix (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 21120      InteractionOperator P := interactionPrefix P c.value N
 21121  
 21122  def singleBondData : SummableCouplingData where
 21123    value := singleBondCoupling
 21124    norm_summable := single_bond_coupling_summable
 21125  
 21126  theorem certified_interaction_selfadjoint (P : SiteProfile) (c : SummableCouplingData) :
 21127      IsSelfAdjoint (certifiedInteraction P c) :=
 21128    interaction_limit_selfadjoint P c.value
 21129  
 21130  theorem certified_interaction_mem_factor (P : SiteProfile) (c : SummableCouplingData) :
 21131      certifiedInteraction P c ∈ theFactorObject P :=
 21132    interaction_limit_mem_factor P c.value
 21133  
 21134  theorem certified_prefix_converges (P : SiteProfile) (c : SummableCouplingData) :
 21135      Tendsto (certifiedPrefix P c) atTop (𝓝 (certifiedInteraction P c)) :=
 21136    interaction_prefix_tendsto P c.value c.norm_summable
 21137  
 21138  theorem certified_interaction_bound (P : SiteProfile) (c : SummableCouplingData) :
 21139      ‖certifiedInteraction P c‖≤∑' j, |c.value j| :=
 21140    interaction_limit_norm_bound P c.value c.norm_summable
 21141  
 21142  theorem certified_cutoff_uniform_bound (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 21143      ‖certifiedPrefix P c N‖≤∑' j, |c.value j| :=
 21144    interaction_prefix_uniform_bound P c.value c.norm_summable N
 21145  
 21146  theorem certified_cutoff_error (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 21147      ‖certifiedInteraction P c-certifiedPrefix P c N‖≤couplingTail c.value N :=
 21148    interaction_tail_bound P c.value c.norm_summable N
 21149  
 21150  theorem certified_tail_vanishes (c : SummableCouplingData) :
 21151      Tendsto (couplingTail c.value) atTop (𝓝 0) :=
 21152    coupling_tail_tendsto_zero c.value c.norm_summable
 21153  
 21154  theorem certified_single_bond (P : SiteProfile) :
 21155      certifiedInteraction P singleBondData=pauliBond P 0 :=
 21156    single_bond_limit P
 21157  
 21158  theorem certified_single_bond_not_centralizer (P : SiteProfile) (hp : P.w 0≠1/2) :
 21159      certifiedInteraction P singleBondData ∉ omegaCentralizer P :=
 21160    single_bond_limit_not_in_centralizer P hp
 21161  
 21162  theorem certified_single_bond_interacts (P : SiteProfile) :
 21163      (certifiedInteraction P singleBondData * sitePauliZ P 0 -
 21164          sitePauliZ P 0 * certifiedInteraction P singleBondData) * sitePauliZ P 1 -
 21165        sitePauliZ P 1 * (certifiedInteraction P singleBondData * sitePauliZ P 0 -
 21166          sitePauliZ P 0 * certifiedInteraction P singleBondData) ≠ 0 :=
 21167    single_bond_limit_interacts P
 21168  
 21169  #print axioms SummableCouplingData
 21170  #print axioms certifiedInteraction
 21171  #print axioms certifiedPrefix
 21172  #print axioms singleBondData
 21173  #print axioms certified_interaction_selfadjoint
 21174  #print axioms certified_interaction_mem_factor
 21175  #print axioms certified_prefix_converges
 21176  #print axioms certified_interaction_bound
 21177  #print axioms certified_cutoff_uniform_bound
 21178  #print axioms certified_cutoff_error
 21179  #print axioms certified_tail_vanishes
 21180  #print axioms certified_single_bond
 21181  #print axioms certified_single_bond_not_centralizer
 21182  #print axioms certified_single_bond_interacts
 21183  end
 21184  end ChatgptAudit.AdmissibleInteraction
 21185  ''',
 21186      "TGLExt/SpectatorCancellation.lean":
 21187  r'''-- ---------------------------------------------------------------------
 21188  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21189  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21190  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21191  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21192  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21193  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21194  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21195  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21196  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21197  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21198  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21199  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21200  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21201  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21202  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21203  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21204  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21205  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21206  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 21207  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21208  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21209  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21210  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21211  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21212  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21213  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21214  -- ---------------------------------------------------------------------
 21215  import TGLExt.BoundedPerturbationCocycle
 21216  
 21217  set_option autoImplicit false
 21218  set_option maxHeartbeats 900000
 21219  namespace ChatgptAudit.SpectatorCancellation
 21220  open TGLExt Filter Topology Set ChatgptAudit.UnitaryDuhamel ChatgptAudit.BoundedPerturbation
 21221  noncomputable section
 21222  
 21223  local instance operatorRationalAlgebra (P : SiteProfile) :
 21224      NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 21225    NormedAlgebra.restrictScalars ℚ ℂ _
 21226  
 21227  local instance operatorRationalTower (P : SiteProfile) :
 21228      IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 21229    IsScalarTower.restrictScalars ℚ ℂ _
 21230  
 21231  theorem evolution_commuting_sum {P : SiteProfile} (H K : Operator P)
 21232      (hHK : Commute H K) (t : ℝ) :
 21233      evolution (H+K) t = evolution H t * evolution K t := by
 21234    unfold evolution
 21235    rw [smul_add, NormedSpace.exp_add_of_commute
 21236      ((hHK.smul_left (((t : ℂ)*Complex.I))).smul_right (((t : ℂ)*Complex.I)))]
 21237  
 21238  /-- A commuting spectator cancels from the relative evolution exactly. -/
 21239  theorem bounded_cocycle_spectator {P : SiteProfile} (H K V : Operator P)
 21240      (hKH : Commute K H) (hKV : Commute K V) (t : ℝ) :
 21241      boundedCocycle (H+K) V t = boundedCocycle H V t := by
 21242    have hKVH : Commute (H+V) K := (hKH.add_right hKV).symm
 21243    have he : evolution (H+K) (-t) = evolution K (-t) * evolution H (-t) := by
 21244      rw [add_comm H K]
 21245      exact evolution_commuting_sum K H hKH (-t)
 21246    calc
 21247      boundedCocycle (H+K) V t =
 21248          (evolution (H+V) t * evolution K t) *
 21249            (evolution K (-t) * evolution H (-t)) := by
 21250        unfold boundedCocycle
 21251        rw [show H+K+V = (H+V)+K by abel,
 21252          evolution_commuting_sum (H+V) K hKVH t, he]
 21253      _ = evolution (H+V) t * (evolution K t * evolution K (-t)) *
 21254          evolution H (-t) := by simp only [mul_assoc]
 21255      _ = boundedCocycle H V t := by
 21256        rw [evolution_mul_neg, mul_one]
 21257        rfl
 21258  
 21259  theorem bounded_cocycle_background_extension {P : SiteProfile} (H G V : Operator P)
 21260      (hGH : Commute (G-H) H) (hGV : Commute (G-H) V) (t : ℝ) :
 21261      boundedCocycle G V t = boundedCocycle H V t := by
 21262    have h := bounded_cocycle_spectator H (G-H) V hGH hGV t
 21263    rw [show H + (G-H) = G by abel] at h
 21264    exact h
 21265  
 21266  /-- Only the spectator part of the background must commute with the old potential. -/
 21267  theorem varying_background_duhamel {P : SiteProfile} (H G V W : Operator P)
 21268      (hG : IsSelfAdjoint G) (hV : IsSelfAdjoint V) (hW : IsSelfAdjoint W)
 21269      (hGH : Commute (G-H) H) (hGV : Commute (G-H) V) (t : ℝ) :
 21270      ‖boundedCocycle H V t - boundedCocycle G W t‖ ≤ ‖V-W‖ * |t| := by
 21271    rw [← bounded_cocycle_background_extension H G V hGH hGV t]
 21272    exact bounded_cocycle_perturbation_bound G V W hG hV hW t
 21273  
 21274  theorem varying_background_bound_on_interval {P : SiteProfile} (H G V W : Operator P)
 21275      (hG : IsSelfAdjoint G) (hV : IsSelfAdjoint V) (hW : IsSelfAdjoint W)
 21276      (hGH : Commute (G-H) H) (hGV : Commute (G-H) V) (T t : ℝ) (ht : |t| ≤ T) :
 21277      ‖boundedCocycle H V t - boundedCocycle G W t‖ ≤ ‖V-W‖ * T :=
 21278    (varying_background_duhamel H G V W hG hV hW hGH hGV t).trans
 21279      (mul_le_mul_of_nonneg_left ht (norm_nonneg _))
 21280  
 21281  #print axioms operatorRationalAlgebra
 21282  #print axioms operatorRationalTower
 21283  #print axioms evolution_commuting_sum
 21284  #print axioms bounded_cocycle_spectator
 21285  #print axioms bounded_cocycle_background_extension
 21286  #print axioms varying_background_duhamel
 21287  #print axioms varying_background_bound_on_interval
 21288  end
 21289  end ChatgptAudit.SpectatorCancellation
 21290  ''',
 21291      "TGLExt/GeneralSourceUnitaryRealization.lean":
 21292  r'''-- ---------------------------------------------------------------------
 21293  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21294  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21295  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21296  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21297  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21298  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21299  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21300  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21301  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21302  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21303  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21304  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21305  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21306  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21307  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21308  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21309  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21310  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21311  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 21312  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21313  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21314  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21315  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21316  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21317  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21318  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21319  -- ---------------------------------------------------------------------
 21320  import TGLExt.UnitarySourceCalibration
 21321  import TGLExt.FiniteCoherentSources
 21322  import TGLExt.JointUnitaryPreparation
 21323  
 21324  set_option autoImplicit false
 21325  set_option maxHeartbeats 600000
 21326  namespace ChatgptAudit.GeneralSourceUnitary
 21327  open Matrix Filter Topology Set TGLExt ChatgptAudit.GeneralMetric
 21328    ChatgptAudit.Coherent023 ChatgptAudit.Unitary022 ChatgptAudit.SignedCoverage
 21329    ChatgptAudit.UnitaryCalibration ChatgptAudit.FiniteCoherentSource
 21330    ChatgptAudit.JointUnitary ChatgptAudit.Micro021
 21331  open scoped ContDiff
 21332  noncomputable section
 21333  
 21334  
 21335  def calibrationLabelData : UnitaryLabelData CalibrationIndex where
 21336    weight := fun _ => 1/8
 21337    weight_pos := calibration_weights_positive
 21338    weight_sum := calibration_weights_normalized
 21339    axisA := calibrationAxisA
 21340    axisB := calibrationAxisB
 21341    initialU := fun _ => 3/5
 21342    initialV := fun _ => 4/5
 21343    axis_normalized := calibration_axes_normalized
 21344    initial_normalized := by intro j; norm_num
 21345    positive_u := by intro j; norm_num
 21346    positive_v := by intro j; norm_num
 21347  
 21348  #print axioms calibrationLabelData
 21349  
 21350  def calibrationSourceCovectors (g T : TensorField4) : CalibrationIndex → CovectorField4 :=
 21351    fun j x => calibrationCovector (traceReverse (g x) (metricInverse g x) (T x)) j
 21352  
 21353  #print axioms calibrationSourceCovectors
 21354  
 21355  def realizedSourceField (g T : TensorField4) : TensorField4 :=
 21356    finiteCoherentStressField g (metricInverse g) (calibrationSourceCovectors g T)
 21357      calibrationLabelData.weight calibrationLabelData.axisA calibrationLabelData.axisB
 21358      calibrationLabelData.initialU calibrationLabelData.initialV
 21359  
 21360  #print axioms realizedSourceField
 21361  
 21362  def calibrationSourceCurve (g T : TensorField4) (x d : Coordinate4) :
 21363      DiagonalStateCurve (jointBase calibrationLabelData) :=
 21364    jointCovectorCurve calibrationLabelData (fun j => calibrationSourceCovectors g T j x) d
 21365  
 21366  #print axioms calibrationSourceCurve
 21367  
 21368  def calibrationSourceResponse (g T : TensorField4) (x d : Coordinate4) : ℝ :=
 21369    jointResponse calibrationLabelData
 21370      (fun j => covectorRead (calibrationSourceCovectors g T j x) d)
 21371  
 21372  #print axioms calibrationSourceResponse
 21373  
 21374  theorem calibration_base_positive :
 21375      ∀ k, 0 < jointBase calibrationLabelData k :=
 21376    joint_base_positive calibrationLabelData
 21377  
 21378  #print axioms calibration_base_positive
 21379  
 21380  theorem calibration_base_normalized :
 21381      (∑ k, jointBase calibrationLabelData k) = 1 := by
 21382    calc
 21383      _ = ∑ k, jointWeights calibrationLabelData (fun _ => 0) 0 k := by
 21384        apply Finset.sum_congr rfl
 21385        intro k _
 21386        exact ((jointUnitaryCurve calibrationLabelData (fun _ => 0)).at_zero k).symm
 21387      _ = 1 := joint_weights_normalized calibrationLabelData (fun _ => 0) 0
 21388  
 21389  #print axioms calibration_base_normalized
 21390  
 21391  theorem calibration_source_covectors_smooth (U : Set Coordinate4) (g T : TensorField4)
 21392      (hg : SmoothMatrixOn U g) (hT : SmoothMatrixOn U T)
 21393      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) (j : CalibrationIndex) :
 21394      SmoothVectorOn U (calibrationSourceCovectors g T j) :=
 21395    general_source_unitary_covectors_smooth U g T hg hT hLor j
 21396  
 21397  #print axioms calibration_source_covectors_smooth
 21398  
 21399  theorem realized_source_eq (g T : TensorField4) (x : Coordinate4)
 21400      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x) :
 21401      realizedSourceField g T x = T x := by
 21402    change calibratedStress (g x) (metricInverse g x)
 21403      (traceReverse (g x) (metricInverse g x) (T x)) = T x
 21404    exact every_symmetric_source_has_unitary_calibration _ _ _
 21405      (constructed_metric_inverse_left g x hLor) (lorentz_metric_symmetric _ hLor) hT
 21406  
 21407  #print axioms realized_source_eq
 21408  
 21409  theorem realized_source_eq_on (U : Set Coordinate4) (g T : TensorField4)
 21410      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) (hT : ∀ x ∈ U, (T x)ᵀ = T x) :
 21411      EqOn (realizedSourceField g T) T U := by
 21412    intro x hx
 21413    exact realized_source_eq g T x (hLor x hx) (hT x hx)
 21414  
 21415  #print axioms realized_source_eq_on
 21416  
 21417  theorem realized_source_symmetric (g T : TensorField4) (x : Coordinate4)
 21418      (hLor : LorentzByCongruence (g x)) :
 21419      (realizedSourceField g T x)ᵀ = realizedSourceField g T x :=
 21420    finite_coherent_stress_symmetric g (metricInverse g) _ _ _ _ _ _ x
 21421      (lorentz_metric_symmetric _ hLor)
 21422  
 21423  #print axioms realized_source_symmetric
 21424  
 21425  theorem realized_source_smooth (U : Set Coordinate4) (g T : TensorField4)
 21426      (hg : SmoothMatrixOn U g) (hT : SmoothMatrixOn U T)
 21427      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) :
 21428      SmoothMatrixOn U (realizedSourceField g T) :=
 21429    finite_coherent_stress_smooth U g (metricInverse g) _ _ _ _ _ _ hg
 21430      (constructed_metric_inverse_smooth U g hg hLor)
 21431      (calibration_source_covectors_smooth U g T hg hT hLor)
 21432  
 21433  #print axioms realized_source_smooth
 21434  
 21435  theorem realized_source_divergence_eq (U : Set Coordinate4) (hU : IsOpen U)
 21436      (g T : TensorField4) (Gamma : ConnectionField4)
 21437      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) (hT : ∀ x ∈ U, (T x)ᵀ = T x)
 21438      (x : Coordinate4) (hx : x ∈ U) :
 21439      tensorFieldDivergence (metricInverse g) Gamma (realizedSourceField g T) x =
 21440        tensorFieldDivergence (metricInverse g) Gamma T x :=
 21441    tensorFieldDivergence_congr_on U hU (metricInverse g) Gamma _ _
 21442      (realized_source_eq_on U g T hLor hT) x hx
 21443  
 21444  
 21445  #print axioms realized_source_divergence_eq
 21446  
 21447  theorem realized_source_conserved (U : Set Coordinate4) (hU : IsOpen U)
 21448      (g T : TensorField4) (Gamma : ConnectionField4)
 21449      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) (hT : ∀ x ∈ U, (T x)ᵀ = T x)
 21450      (hc : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g) Gamma T x j = 0) :
 21451      ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g) Gamma
 21452        (realizedSourceField g T) x j = 0 := by
 21453    intro x hx j
 21454    rw [realized_source_divergence_eq U hU g T Gamma hLor hT x hx]
 21455    exact hc x hx j
 21456  
 21457  #print axioms realized_source_conserved
 21458  
 21459  theorem calibration_source_weights_nonnegative (g T : TensorField4) (x d : Coordinate4)
 21460      (t : ℝ) : ∀ k, 0 ≤ (calibrationSourceCurve g T x d).weights t k :=
 21461    joint_weights_nonnegative calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d) t
 21462  
 21463  #print axioms calibration_source_weights_nonnegative
 21464  
 21465  theorem calibration_source_weights_normalized (g T : TensorField4) (x d : Coordinate4)
 21466      (t : ℝ) : ∑ k, (calibrationSourceCurve g T x d).weights t k = 1 :=
 21467    (calibrationSourceCurve g T x d).trace_one t
 21468  
 21469  #print axioms calibration_source_weights_normalized
 21470  
 21471  theorem calibration_source_curve_tangent_zero (g T : TensorField4) (x d : Coordinate4) :
 21472      (calibrationSourceCurve g T x d).tangent 0 = 0 :=
 21473    joint_curve_tangent_zero calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d)
 21474  
 21475  #print axioms calibration_source_curve_tangent_zero
 21476  
 21477  theorem calibration_source_entropy_quadratic_limit (g T : TensorField4) (x d : Coordinate4) :
 21478      Tendsto (fun t => (finiteEntropy ((calibrationSourceCurve g T x d).weights t) -
 21479        finiteEntropy (jointBase calibrationLabelData)) / t^2)
 21480        (𝓝[<] (0 : ℝ)) (𝓝 (calibrationSourceResponse g T x d)) :=
 21481    joint_entropy_quadratic_limit calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d)
 21482  
 21483  #print axioms calibration_source_entropy_quadratic_limit
 21484  
 21485  theorem calibration_source_modular_quadratic_limit (g T : TensorField4) (x d : Coordinate4) :
 21486      Tendsto (fun t => modularIncrement (jointBase calibrationLabelData)
 21487        ((calibrationSourceCurve g T x d).weights t) / t^2)
 21488        (𝓝[<] (0 : ℝ)) (𝓝 (calibrationSourceResponse g T x d)) :=
 21489    joint_modular_quadratic_limit calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d)
 21490  
 21491  #print axioms calibration_source_modular_quadratic_limit
 21492  
 21493  theorem calibration_source_response_null (g T : TensorField4) (x d : Coordinate4)
 21494      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x)
 21495      (hn : tensorQuad (g x) d = 0) :
 21496      calibrationSourceResponse g T x d = -Real.pi * tensorQuad (T x) d := by
 21497    have h := finite_response_matches_null_source g (metricInverse g)
 21498      (calibrationSourceCovectors g T) calibrationLabelData.weight
 21499      calibrationLabelData.axisA calibrationLabelData.axisB calibrationLabelData.initialU
 21500      calibrationLabelData.initialV x d hn
 21501    change calibrationSourceResponse g T x d =
 21502      -Real.pi * tensorQuad (realizedSourceField g T x) d at h
 21503    rw [realized_source_eq g T x hLor hT] at h
 21504    exact h
 21505  
 21506  #print axioms calibration_source_response_null
 21507  
 21508  theorem calibration_source_entropy_null_limit (g T : TensorField4) (x d : Coordinate4)
 21509      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x)
 21510      (hn : tensorQuad (g x) d = 0) :
 21511      Tendsto (fun t => (finiteEntropy ((calibrationSourceCurve g T x d).weights t) -
 21512        finiteEntropy (jointBase calibrationLabelData)) / t^2)
 21513        (𝓝[<] (0 : ℝ)) (𝓝 (-Real.pi * tensorQuad (T x) d)) := by
 21514    rw [← calibration_source_response_null g T x d hLor hT hn]
 21515    exact calibration_source_entropy_quadratic_limit g T x d
 21516  
 21517  #print axioms calibration_source_entropy_null_limit
 21518  
 21519  theorem calibration_source_modular_null_limit (g T : TensorField4) (x d : Coordinate4)
 21520      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x)
 21521      (hn : tensorQuad (g x) d = 0) :
 21522      Tendsto (fun t => modularIncrement (jointBase calibrationLabelData)
 21523        ((calibrationSourceCurve g T x d).weights t) / t^2)
 21524        (𝓝[<] (0 : ℝ)) (𝓝 (-Real.pi * tensorQuad (T x) d)) := by
 21525    rw [← calibration_source_response_null g T x d hLor hT hn]
 21526    exact calibration_source_modular_quadratic_limit g T x d
 21527  
 21528  #print axioms calibration_source_modular_null_limit
 21529  
 21530  theorem calibration_source_block_unitary (g T : TensorField4) (x d : Coordinate4) (t : ℝ) :
 21531      let F := jointBlockFlow calibrationLabelData
 21532        (fun j => covectorRead (calibrationSourceCovectors g T j x) d) t
 21533      Fᴴ * F = 1 ∧ F * Fᴴ = 1 :=
 21534    joint_block_flow_unitary calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d) t
 21535  
 21536  #print axioms calibration_source_block_unitary
 21537  
 21538  theorem calibration_source_amplitude_weights (g T : TensorField4)
 21539      (x d : Coordinate4) (t : ℝ) (k : Fin 2 × CalibrationIndex) :
 21540      let A := jointBlockAmplitude calibrationLabelData
 21541        (fun j => covectorRead (calibrationSourceCovectors g T j x) d) t
 21542      A k * star (A k) = ((calibrationSourceCurve g T x d).weights t (k.2,k.1) : ℂ) :=
 21543    joint_block_amplitude_weights calibrationLabelData (fun j => covectorRead (calibrationSourceCovectors g T j x) d) t k
 21544  
 21545  #print axioms calibration_source_amplitude_weights
 21546  
 21547  end
 21548  end ChatgptAudit.GeneralSourceUnitary
 21549  ''',
 21550      "TGLExt/LieMetricJets.lean":
 21551  r'''-- ---------------------------------------------------------------------
 21552  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21553  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21554  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21555  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21556  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21557  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21558  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21559  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21560  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21561  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21562  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21563  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21564  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21565  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21566  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21567  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21568  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21569  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21570  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
````
