<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 12 de 484 · reading edition, part 12 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 12.425 a 13.685 do um.py; bytes [868775, 939927) da fonte (o original exato desta faixa: `curl -L -r 868775-939926 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0011.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0013.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0012.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 12425      (fun x hx => ne_of_gt (conditional_probability_positive P hsel j x hx))
 12426  
 12427  theorem sigma_covectors_smooth (P : SelectedProbabilityData (Option J) U)
 12428      (hsel : P.selected=none) (hU : IsOpen U) (j : J) :
 12429      SmoothVectorOn U (sigmaCovectors P j) :=
 12430    potential_family_smooth U hU (sigmaPotential P) (sigma_potential_smooth P hsel) j
 12431  
 12432  theorem sigma_covectors_closed (P : SelectedProbabilityData (Option J) U)
 12433      (hsel : P.selected=none) (hU : IsOpen U) (j : J) :
 12434      ClosedCovectorOn U (sigmaCovectors P j) :=
 12435    potential_family_closed U hU (sigmaPotential P) (sigma_potential_smooth P hsel) j
 12436  
 12437  theorem sigma_tangent_constraint (P : SelectedProbabilityData (Option J) U)
 12438      (hsel : P.selected=none) (hU : IsOpen U) (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 12439      ∑ j, sigmaPotential P j x * sigmaCovectors P j x i=0 :=
 12440    sphere_constraint_tangent U hU (sigmaPotential P) (sigma_potential_smooth P hsel)
 12441      (sigma_potential_normalized P hsel) x hx i
 12442  
 12443  /-- Geometry and sigma probes are both derived from P before imposing field/area equations. -/
 12444  def selectedSigmaRecord (P : SelectedProbabilityData (Option J) U)
 12445      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) : GravitationalResponseRecord U :=
 12446    sigmaGibbsRecord hU (selectedLorentzRecord P hU)
 12447      (sigmaPotential P) (sigma_potential_smooth P hsel) k
 12448  
 12449  theorem selected_sigma_metric (P : SelectedProbabilityData (Option J) U)
 12450      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) :
 12451      recordMetric (selectedSigmaRecord P hsel hU k)=selectedMetric P :=
 12452    selected_record_decodes_derived_metric P hU
 12453  
 12454  theorem selected_sigma_source (P : SelectedProbabilityData (Option J) U)
 12455      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) (hk : 0<k) :
 12456      recordSource (selectedSigmaRecord P hsel hU k)=
 12457        finiteCovectorStressField (selectedMetric P) (metricInverse (selectedMetric P))
 12458          (sigmaCovectors P) (fun _ => 1) (fun _ => k/(Real.pi*Real.cosh k^2)) := by
 12459    have h := sigma_gibbs_source hU (selectedLorentzRecord P hU)
 12460      (sigmaPotential P) (sigma_potential_smooth P hsel) k hk
 12461    simpa only [selectedSigmaRecord,sigmaCovectors,selected_record_decodes_derived_metric] using h
 12462  
 12463  theorem selected_sigma_entropy_null_limit (P : SelectedProbabilityData (Option J) U)
 12464      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) (hk : 0<k)
 12465      (x v : Coordinate4) (hn : tensorQuad (selectedMetric P x) v=0) :
 12466      Tendsto (fun t => gibbsEntropyIncrement (fun _ : J => k) (fun j => sigmaCovectors P j x) v t/t^2)
 12467        (𝓝[<] (0:ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (selectedSigmaRecord P hsel hU k) x) v)) := by
 12468    apply gibbs_entropy_null_limit (selectedLorentzRecord P hU) (fun _ : J => k) (fun _ => hk)
 12469      (sigmaCovectors P) (sigma_covectors_smooth P hsel hU) x v
 12470    simpa only [gibbs_record_metric,selected_record_decodes_derived_metric] using hn
 12471  
 12472  theorem selected_sigma_modular_null_limit (P : SelectedProbabilityData (Option J) U)
 12473      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) (hk : 0<k)
 12474      (x v : Coordinate4) (hn : tensorQuad (selectedMetric P x) v=0) :
 12475      Tendsto (fun t => gibbsModularIncrement (fun _ : J => k) (fun j => sigmaCovectors P j x) v t/t^2)
 12476        (𝓝[<] (0:ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (selectedSigmaRecord P hsel hU k) x) v)) := by
 12477    apply gibbs_modular_null_limit (selectedLorentzRecord P hU) (fun _ : J => k) (fun _ => hk)
 12478      (sigmaCovectors P) (sigma_covectors_smooth P hsel hU) x v
 12479    simpa only [gibbs_record_metric,selected_record_decodes_derived_metric] using hn
 12480  
 12481  /-- The sigma equations are a condition on P; conservation is derived, not a second input. -/
 12482  theorem selected_sigma_conserved (P : SelectedProbabilityData (Option J) U)
 12483      (hsel : P.selected=none) (hU : IsOpen U) (k : ℝ) (hk : 0<k)
 12484      (lambda : Coordinate4 → ℝ)
 12485      (heigen : ∀ j, ∀ x∈U, covectorDivergence (metricInverse (selectedMetric P))
 12486        (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P)))
 12487        (sigmaCovectors P j) x=lambda x*sigmaPotential P j x) :
 12488      ∀ x∈U, ∀ i, tensorFieldDivergence (metricInverse (selectedMetric P))
 12489        (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P)))
 12490        (recordSource (selectedSigmaRecord P hsel hU k)) x i=0 := by
 12491    have hh : ∀ j, ∀ x∈U, covectorDivergence
 12492        (metricInverse (decodeRecord (selectedLorentzRecord P hU).data))
 12493        (leviCivitaField (decodeRecord (selectedLorentzRecord P hU).data)
 12494          (metricInverse (decodeRecord (selectedLorentzRecord P hU).data)))
 12495        (potentialFamily (sigmaPotential P) j) x=lambda x*sigmaPotential P j x := by
 12496      simpa only [selected_record_decodes_derived_metric,sigmaCovectors] using heigen
 12497    have h := sigma_gibbs_conserved hU (selectedLorentzRecord P hU)
 12498      (sigmaPotential P) (sigma_potential_smooth P hsel)
 12499      (sigma_potential_normalized P hsel) lambda k hk hh
 12500    simpa only [selectedSigmaRecord,selected_record_decodes_derived_metric] using h
 12501  
 12502  /-- Area matching remains an explicit postulate of physical correspondence. -/
 12503  theorem selected_sigma_einstein_from_area
 12504      (P : SelectedProbabilityData (Option J) U) (hsel : P.selected=none)
 12505      (hU : IsOpen U) (hconn : IsPreconnected U) (k : ℝ) (hk : 0<k)
 12506      (lambda : Coordinate4 → ℝ)
 12507      (heigen : ∀ j, ∀ x∈U, covectorDivergence (metricInverse (selectedMetric P))
 12508        (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P)))
 12509        (sigmaCovectors P j) x=lambda x*sigmaPotential P j x)
 12510      (screens : MetricScreenFamily U (recordMetric (selectedSigmaRecord P hsel hU k)))
 12511      (eta : ℝ) (heta : eta≠0)
 12512      (harea : ∀ x (hx : x∈U) v (hv : v≠0)
 12513        (hn : tensorQuad (recordMetric (selectedSigmaRecord P hsel hU k) x) v=0),
 12514        Tendsto (fun t => (gibbsEntropyIncrement (fun _ : J => k) (fun j => sigmaCovectors P j x) v t-eta*
 12515          (inducedArea (recordMetric (selectedSigmaRecord P hsel hU k)) (screens x hx v hv hn).curve
 12516            (screens x hx v hv hn).screen.vectors t-
 12517           inducedArea (recordMetric (selectedSigmaRecord P hsel hU k)) (screens x hx v hv hn).curve
 12518            (screens x hx v hv hn).screen.vectors 0))/t^2) (𝓝[<] (0:ℝ)) (𝓝 0)) :
 12519      ∃ cosmological : ℝ, ∀ x∈U,
 12520        geometricEinsteinTensor (selectedMetric P) (metricInverse (selectedMetric P))
 12521          (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P))) x +
 12522          cosmological • selectedMetric P x =
 12523            (2*Real.pi/eta) • recordSource (selectedSigmaRecord P hsel hU k) x := by
 12524    have h : ∃ cosmological : ℝ, ∀ x∈U,
 12525        geometricEinsteinTensor (recordMetric (selectedSigmaRecord P hsel hU k))
 12526          (metricInverse (recordMetric (selectedSigmaRecord P hsel hU k)))
 12527          (leviCivitaField (recordMetric (selectedSigmaRecord P hsel hU k))
 12528            (metricInverse (recordMetric (selectedSigmaRecord P hsel hU k)))) x +
 12529          cosmological • recordMetric (selectedSigmaRecord P hsel hU k) x =
 12530            (2*Real.pi/eta) • recordSource (selectedSigmaRecord P hsel hU k) x := by
 12531      apply sigma_gibbs_einstein_from_area hU hconn (selectedLorentzRecord P hU)
 12532        (sigmaPotential P) (sigma_potential_smooth P hsel) (sigma_potential_normalized P hsel)
 12533        lambda k hk ?_ screens eta heta harea
 12534      simpa only [selected_record_decodes_derived_metric,sigmaCovectors] using heigen
 12535    simpa only [selected_sigma_metric] using h
 12536  
 12537  #print axioms selectedComplement
 12538  #print axioms conditionalProbability
 12539  #print axioms sigmaPotential
 12540  #print axioms sigmaCovectors
 12541  #print axioms conditional_probability_none
 12542  #print axioms selected_complement_sum
 12543  #print axioms selected_complement_positive
 12544  #print axioms conditional_probability_positive
 12545  #print axioms conditional_probability_normalized
 12546  #print axioms conditional_probability_smooth
 12547  #print axioms sigma_potential_positive
 12548  #print axioms sigma_potential_square
 12549  #print axioms sigma_potential_normalized
 12550  #print axioms sigma_potential_smooth
 12551  #print axioms sigma_covectors_smooth
 12552  #print axioms sigma_covectors_closed
 12553  #print axioms sigma_tangent_constraint
 12554  #print axioms selectedSigmaRecord
 12555  #print axioms selected_sigma_metric
 12556  #print axioms selected_sigma_source
 12557  #print axioms selected_sigma_entropy_null_limit
 12558  #print axioms selected_sigma_modular_null_limit
 12559  #print axioms selected_sigma_conserved
 12560  #print axioms selected_sigma_einstein_from_area
 12561  end
 12562  end ChatgptAudit.SelectedSigma
 12563  ''',
 12564      "TGLExt/SignedGibbsResponse.lean":
 12565  r'''-- ---------------------------------------------------------------------
 12566  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12567  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12568  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12569  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12570  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12571  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12572  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12573  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12574  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12575  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12576  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12577  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12578  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12579  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12580  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12581  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12582  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12583  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12584  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12585  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12586  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12587  -- ---------------------------------------------------------------------
 12588  import TGLExt.MixedQuadraticGibbsResponse
 12589  import TGLExt.MixedGibbsGravitationalBridge
 12590  
 12591  set_option autoImplicit false
 12592  set_option maxHeartbeats 1800000
 12593  namespace ChatgptAudit.SignedGibbs
 12594  open Matrix Filter Topology Set TGLExt ChatgptAudit
 12595    ChatgptAudit.MixedQuadraticGibbs ChatgptAudit.Micro021
 12596    ChatgptAudit.Observable035 ChatgptAudit.Coherent023
 12597  noncomputable section
 12598  open scoped ContDiff
 12599  variable {J : Type} [Fintype J]
 12600  
 12601  /-- A signed control parameter changes the Gibbs preparation, not the sign of a probability. -/
 12602  def signedWeights (k amplitude velocity t : ℝ) : Fin 2 → ℝ :=
 12603    mixedWeights k (amplitude*velocity^2*t^2)
 12604  
 12605  theorem derivative_signed_clock_limit (f : ℝ → ℝ) (b amplitude velocity : ℝ)
 12606      (hf : HasDerivAt f b 0) :
 12607      Tendsto (fun t => (f (amplitude*velocity^2*t^2)-f 0)/t^2)
 12608        (𝓝[<] (0:ℝ)) (𝓝 (b*amplitude*velocity^2)) := by
 12609    have ho : HasDerivAt f b (amplitude*(0:ℝ)) := by simpa using hf
 12610    have hcomp := ho.comp 0 ((hasDerivAt_id (0:ℝ)).const_mul amplitude)
 12611    have hh : HasDerivAt (fun s => f (amplitude*s)) (b*amplitude) 0 := by
 12612      convert! hcomp using 1
 12613      simp
 12614    simpa only [mul_assoc,mul_zero] using
 12615      derivative_quadratic_clock_limit (fun s => f (amplitude*s)) (b*amplitude) velocity hh
 12616  
 12617  theorem signed_weights_normalized (k amplitude velocity t : ℝ) :
 12618      ∑ i, signedWeights k amplitude velocity t i=1 :=
 12619    mixed_weights_normalized k _
 12620  
 12621  theorem signed_weights_interior {k : ℝ} (hk : 0<k) (amplitude velocity t : ℝ) (i : Fin 2) :
 12622      0<signedWeights k amplitude velocity t i ∧ signedWeights k amplitude velocity t i<1 :=
 12623    mixed_weights_interior hk _ i
 12624  
 12625  theorem signed_weights_at_zero {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12626      signedWeights k amplitude velocity 0=mixedBase k := by
 12627    funext i
 12628    simpa [signedWeights] using mixed_weights_zero hk i
 12629  
 12630  theorem signed_weights_smooth {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) (i : Fin 2) :
 12631      ContDiff ℝ ∞ (fun t => signedWeights k amplitude velocity t i) :=
 12632    (mixed_weights_smooth hk i).comp (contDiff_const.mul (contDiff_id.pow 2))
 12633  
 12634  theorem signed_weights_first_jet {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) (i : Fin 2) :
 12635      HasDerivAt (fun t => signedWeights k amplitude velocity t i) 0 0 := by
 12636    have ho : HasDerivAt (fun s => mixedWeights k s i)
 12637        (signOutcome i/(2*Real.cosh k^2)) ((amplitude*velocity^2)*(0:ℝ)^2) := by
 12638      simpa using mixed_weights_first_jet hk i
 12639    have h := ho.comp 0 (((hasDerivAt_id (0:ℝ)).pow 2).const_mul (amplitude*velocity^2))
 12640    convert! h using 1
 12641    simp
 12642  
 12643  def signedCurve (k : ℝ) (hk : 0<k) (amplitude velocity : ℝ) :
 12644      DiagonalStateCurve (mixedBase k) where
 12645    weights := signedWeights k amplitude velocity
 12646    tangent := fun t i => deriv (fun s => signedWeights k amplitude velocity s i) t
 12647    at_zero := fun i => congrFun (signed_weights_at_zero hk amplitude velocity) i
 12648    trace_one := fun t => signed_weights_normalized k amplitude velocity t
 12649    derivative_zero := fun i =>
 12650      ((signed_weights_smooth hk amplitude velocity i).differentiable (by simp) 0).hasDerivAt
 12651    derivative_past := Filter.Eventually.of_forall (fun t i =>
 12652      ((signed_weights_smooth hk amplitude velocity i).differentiable (by simp) t).hasDerivAt)
 12653    tangent_continuous := fun i =>
 12654      ((signed_weights_smooth hk amplitude velocity i).continuous_deriv (by simp)).continuousAt
 12655  
 12656  theorem signed_tangent_zero {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12657      (signedCurve k hk amplitude velocity).tangent 0=0 := by
 12658    funext i
 12659    exact (signed_weights_first_jet hk amplitude velocity i).deriv
 12660  
 12661  theorem signed_fisher_zero {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12662      diagonalFisher (mixedBase k) ((signedCurve k hk amplitude velocity).tangent 0)=0 := by
 12663    simp [signed_tangent_zero,diagonalFisher]
 12664  
 12665  theorem signed_relative_entropy_limit {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12666      Tendsto (fun t => diagonalRelativeEntropy (signedWeights k amplitude velocity t) (mixedBase k)/t^2)
 12667        (𝓝[<] (0:ℝ)) (𝓝 0) := by
 12668    have h := relative_entropy_curve_quadratic_limit (signedCurve k hk amplitude velocity)
 12669      (fun i => (mixed_base_interior k i).1)
 12670    rw [signed_fisher_zero,zero_div] at h
 12671    exact h
 12672  
 12673  theorem signed_entropy_limit {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12674      Tendsto (fun t => (finiteEntropy (signedWeights k amplitude velocity t)-
 12675        finiteEntropy (mixedBase k))/t^2) (𝓝[<] (0:ℝ))
 12676        (𝓝 (-k/Real.cosh k^2*amplitude*velocity^2)) := by
 12677    have h := derivative_signed_clock_limit (fun s => finiteEntropy (mixedWeights k s))
 12678      (-k/Real.cosh k^2) amplitude velocity (mixed_entropy_first_jet hk)
 12679    have hz : mixedWeights k 0=mixedBase k := funext (mixed_weights_zero hk)
 12680    simpa only [signedWeights,hz] using h
 12681  
 12682  theorem signed_modular_limit {k : ℝ} (hk : 0<k) (amplitude velocity : ℝ) :
 12683      Tendsto (fun t => modularIncrement (mixedBase k) (signedWeights k amplitude velocity t)/t^2)
 12684        (𝓝[<] (0:ℝ)) (𝓝 (-k/Real.cosh k^2*amplitude*velocity^2)) := by
 12685    have h := (signed_relative_entropy_limit hk amplitude velocity).add
 12686      (signed_entropy_limit hk amplitude velocity)
 12687    simp only [zero_add] at h
 12688    apply Filter.Tendsto.congr' (Filter.Eventually.of_forall (fun t => ?_)) h
 12689    rw [relative_entropy_identity]
 12690    ring
 12691  
 12692  /-- This is a reconstructed response coefficient, not an assumption about a physical kinetic term. -/
 12693  def signedCoupling (k amplitude : ℝ) : ℝ := amplitude*k/(Real.pi*Real.cosh k^2)
 12694  
 12695  theorem signed_response_coefficient (k amplitude velocity : ℝ) :
 12696      -k/Real.cosh k^2*amplitude*velocity^2 = -Real.pi*signedCoupling k amplitude*velocity^2 := by
 12697    unfold signedCoupling
 12698    field_simp
 12699  
 12700  theorem signed_coupling_negative {k amplitude : ℝ} (hk : 0<k) (ha : amplitude<0) :
 12701      signedCoupling k amplitude<0 :=
 12702    div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos ha hk)
 12703      (mul_pos Real.pi_pos (sq_pos_of_pos (Real.cosh_pos k)))
 12704  
 12705  theorem signed_coupling_positive {k amplitude : ℝ} (hk : 0<k) (ha : 0<amplitude) :
 12706      0<signedCoupling k amplitude :=
 12707    div_pos (mul_pos ha hk) (mul_pos Real.pi_pos (sq_pos_of_pos (Real.cosh_pos k)))
 12708  
 12709  theorem negative_clock_positive_entropy_response {k amplitude velocity : ℝ}
 12710      (hk : 0<k) (ha : amplitude<0) (hv : velocity≠0) :
 12711      0 < -k/Real.cosh k^2*amplitude*velocity^2 := by
 12712    exact mul_pos (mul_pos_of_neg_of_neg (mixed_response_coefficient_negative hk) ha)
 12713      (sq_pos_of_ne_zero hv)
 12714  
 12715  def signedEntropyIncrement (k amplitude : J → ℝ) (w : J → Coordinate4)
 12716      (d : Coordinate4) (t : ℝ) : ℝ :=
 12717    ∑ j, (finiteEntropy (signedWeights (k j) (amplitude j) (covectorRead (w j) d) t)-
 12718      finiteEntropy (mixedBase (k j)))
 12719  
 12720  def signedModularIncrement (k amplitude : J → ℝ) (w : J → Coordinate4)
 12721      (d : Coordinate4) (t : ℝ) : ℝ :=
 12722    ∑ j, modularIncrement (mixedBase (k j))
 12723      (signedWeights (k j) (amplitude j) (covectorRead (w j) d) t)
 12724  
 12725  theorem finite_signed_entropy_limit (k amplitude : J → ℝ) (hk : ∀ j, 0<k j)
 12726      (w : J → Coordinate4) (d : Coordinate4) :
 12727      Tendsto (fun t => signedEntropyIncrement k amplitude w d t/t^2)
 12728        (𝓝[<] (0:ℝ))
 12729        (𝓝 (∑ j, -Real.pi*signedCoupling (k j) (amplitude j)*(covectorRead (w j) d)^2)) := by
 12730    have h := tendsto_finsetSum Finset.univ (fun j _ =>
 12731      signed_entropy_limit (hk j) (amplitude j) (covectorRead (w j) d))
 12732    simpa only [signedEntropyIncrement,Finset.sum_div,signed_response_coefficient] using h
 12733  
 12734  theorem finite_signed_modular_limit (k amplitude : J → ℝ) (hk : ∀ j, 0<k j)
 12735      (w : J → Coordinate4) (d : Coordinate4) :
 12736      Tendsto (fun t => signedModularIncrement k amplitude w d t/t^2)
 12737        (𝓝[<] (0:ℝ))
 12738        (𝓝 (∑ j, -Real.pi*signedCoupling (k j) (amplitude j)*(covectorRead (w j) d)^2)) := by
 12739    have h := tendsto_finsetSum Finset.univ (fun j _ =>
 12740      signed_modular_limit (hk j) (amplitude j) (covectorRead (w j) d))
 12741    simpa only [signedModularIncrement,Finset.sum_div,signed_response_coefficient] using h
 12742  
 12743  theorem signed_entropy_modular_difference (k amplitude : J → ℝ) (hk : ∀ j, 0<k j)
 12744      (w : J → Coordinate4) (d : Coordinate4) :
 12745      Tendsto (fun t => (signedEntropyIncrement k amplitude w d t-
 12746        signedModularIncrement k amplitude w d t)/t^2) (𝓝[<] (0:ℝ)) (𝓝 0) := by
 12747    simpa only [sub_self,←sub_div] using
 12748      (finite_signed_entropy_limit k amplitude hk w d).sub (finite_signed_modular_limit k amplitude hk w d)
 12749  
 12750  #print axioms signedWeights
 12751  #print axioms derivative_signed_clock_limit
 12752  #print axioms signed_weights_normalized
 12753  #print axioms signed_weights_interior
 12754  #print axioms signed_weights_at_zero
 12755  #print axioms signed_weights_smooth
 12756  #print axioms signed_weights_first_jet
 12757  #print axioms signedCurve
 12758  #print axioms signed_tangent_zero
 12759  #print axioms signed_fisher_zero
 12760  #print axioms signed_relative_entropy_limit
 12761  #print axioms signed_entropy_limit
 12762  #print axioms signed_modular_limit
 12763  #print axioms signedCoupling
 12764  #print axioms signed_response_coefficient
 12765  #print axioms signed_coupling_negative
 12766  #print axioms signed_coupling_positive
 12767  #print axioms negative_clock_positive_entropy_response
 12768  #print axioms signedEntropyIncrement
 12769  #print axioms signedModularIncrement
 12770  #print axioms finite_signed_entropy_limit
 12771  #print axioms finite_signed_modular_limit
 12772  #print axioms signed_entropy_modular_difference
 12773  end
 12774  end ChatgptAudit.SignedGibbs
 12775  ''',
 12776      "TGLExt/RenormalizedNegativeExpectation.lean":
 12777  r'''-- ---------------------------------------------------------------------
 12778  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12779  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12780  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12781  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12782  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12783  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12784  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12785  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12786  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12787  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12788  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12789  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12790  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12791  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12792  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12793  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12794  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12795  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12796  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12797  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12798  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12799  -- ---------------------------------------------------------------------
 12800  import TGLExt.FiniteCoherentSources
 12801  import TGLExt.MixedGibbsGravitationalBridge
 12802  import Mathlib.Analysis.InnerProductSpace.PiL2
 12803  import Mathlib.LinearAlgebra.Matrix.PosDef
 12804  
 12805  set_option autoImplicit false
 12806  set_option maxHeartbeats 2000000
 12807  namespace ChatgptAudit.RenormalizedExpectation
 12808  open Matrix Filter Topology Set TGLExt ChatgptAudit
 12809    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
 12810    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
 12811    ChatgptAudit.AngularTensorCodec ChatgptAudit.MixedGibbsGravity
 12812  open scoped ComplexOrder
 12813  noncomputable section
 12814  
 12815  def oscillatorAmplitudes : Fin 2 → ℝ := ![2*Real.sqrt 2/3,-1/3]
 12816  
 12817  def oscillatorVector : EuclideanSpace ℂ (Fin 2) :=
 12818    WithLp.toLp 2 (fun i => (oscillatorAmplitudes i : ℂ))
 12819  
 12820  def oscillatorDensity : Matrix (Fin 2) (Fin 2) ℂ :=
 12821    Matrix.vecMulVec (fun i => (oscillatorAmplitudes i : ℂ))
 12822      (star (fun i => (oscillatorAmplitudes i : ℂ)))
 12823  
 12824  def normalOrderedSquare : Matrix (Fin 2) (Fin 2) ℂ :=
 12825    !![0,(Real.sqrt 2 : ℂ);(Real.sqrt 2 : ℂ),4]
 12826  
 12827  def shiftedSquareFactor : Matrix (Fin 2) (Fin 2) ℂ :=
 12828    !![1,(Real.sqrt 2 : ℂ);0,(Real.sqrt 3 : ℂ)]
 12829  
 12830  theorem amplitudes_square_sum : ∑ i, (oscillatorAmplitudes i)^2=1 := by
 12831    have hs : (Real.sqrt 2)^2=2 := Real.sq_sqrt (by norm_num)
 12832    norm_num [oscillatorAmplitudes,Fin.sum_univ_two]
 12833    nlinarith
 12834  
 12835  theorem oscillator_vector_normalized : ‖oscillatorVector‖=1 := by
 12836    have hs : ‖oscillatorVector‖^2=1 := by
 12837      rw [EuclideanSpace.norm_sq_eq]
 12838      simpa only [oscillatorVector,Complex.norm_real,Real.norm_eq_abs,sq_abs]
 12839        using amplitudes_square_sum
 12840    nlinarith [norm_nonneg oscillatorVector]
 12841  
 12842  theorem oscillator_density_positive : oscillatorDensity.PosSemidef :=
 12843    Matrix.posSemidef_vecMulVec_self_star (fun i => (oscillatorAmplitudes i : ℂ))
 12844  
 12845  theorem oscillator_density_entries :
 12846      oscillatorDensity=!![(8/9:ℂ),-(2*(Real.sqrt 2:ℂ))/9;
 12847        -(2*(Real.sqrt 2:ℂ))/9,(1/9:ℂ)] := by
 12848    have hs : (Real.sqrt 2 : ℂ)^2=2 := by
 12849      exact_mod_cast (Real.sq_sqrt (by norm_num : (0:ℝ)≤2))
 12850    ext i j
 12851    fin_cases i <;> fin_cases j
 12852    all_goals norm_num [oscillatorDensity,oscillatorAmplitudes,Matrix.vecMulVec,Pi.star_apply]
 12853    all_goals ring_nf
 12854    all_goals simp_all
 12855    all_goals norm_num
 12856  
 12857  theorem oscillator_density_trace : Matrix.trace oscillatorDensity=1 := by
 12858    rw [oscillator_density_entries]
 12859    norm_num [Matrix.trace,Fin.sum_univ_two]
 12860  
 12861  theorem oscillator_diagonal_probabilities :
 12862      (oscillatorDensity 0 0).re=8/9 ∧ (oscillatorDensity 1 1).re=1/9 := by
 12863    rw [oscillator_density_entries]
 12864    norm_num
 12865  
 12866  theorem negative_normal_ordered_expectation :
 12867      Matrix.trace (oscillatorDensity*normalOrderedSquare)=(-4/9:ℂ) := by
 12868    have hs : (Real.sqrt 2 : ℂ)^2=2 := by
 12869      exact_mod_cast (Real.sq_sqrt (by norm_num : (0:ℝ)≤2))
 12870    rw [oscillator_density_entries]
 12871    norm_num [normalOrderedSquare,Matrix.trace,Matrix.mul_apply,Fin.sum_univ_two]
 12872    ring_nf
 12873    simp_all
 12874    norm_num
 12875  
 12876  theorem positive_shifted_expectation :
 12877      Matrix.trace (oscillatorDensity*(normalOrderedSquare+1))=(5/9:ℂ) := by
 12878    rw [Matrix.mul_add,Matrix.trace_add,Matrix.mul_one,
 12879      negative_normal_ordered_expectation,oscillator_density_trace]
 12880    norm_num
 12881  
 12882  theorem shifted_square_gram :
 12883      normalOrderedSquare+1=shiftedSquareFactor.conjTranspose*shiftedSquareFactor := by
 12884    have h2 : (Real.sqrt 2 : ℂ)^2=2 := by
 12885      exact_mod_cast (Real.sq_sqrt (by norm_num : (0:ℝ)≤2))
 12886    have h3 : (Real.sqrt 3 : ℂ)^2=3 := by
 12887      exact_mod_cast (Real.sq_sqrt (by norm_num : (0:ℝ)≤3))
 12888    ext i j
 12889    fin_cases i <;> fin_cases j
 12890    all_goals norm_num [normalOrderedSquare,shiftedSquareFactor,Matrix.conjTranspose,
 12891      Matrix.mul_apply,Fin.sum_univ_two]
 12892    all_goals ring_nf
 12893    all_goals simp_all
 12894    all_goals norm_num
 12895  
 12896  theorem shifted_square_positive : (normalOrderedSquare+1).PosSemidef := by
 12897    rw [shifted_square_gram]
 12898    exact Matrix.posSemidef_conjTranspose_mul_self shiftedSquareFactor
 12899  
 12900  theorem normal_ordered_square_hermitian : normalOrderedSquare.IsHermitian := by
 12901    simpa only [add_sub_cancel_right] using
 12902      shifted_square_positive.isHermitian.sub (Matrix.isHermitian_one (n := Fin 2) (α := ℂ))
 12903  
 12904  theorem negative_expectation_real :
 12905      (Matrix.trace (oscillatorDensity*normalOrderedSquare)).re=(-4/9:ℝ) := by
 12906    rw [negative_normal_ordered_expectation]
 12907    norm_num
 12908  
 12909  variable {J : Type} [Fintype J]
 12910  
 12911  /-- Nonnegative weights and positive Gibbs parameters force nonnegative null source. -/
 12912  theorem unsigned_gibbs_null_nonnegative (g gi : TensorField4) (w : J → CovectorField4)
 12913      (weight k : J → ℝ) (hweight : ∀ j, 0≤weight j) (hk : ∀ j, 0<k j)
 12914      (x v : Coordinate4) (hn : tensorQuad (g x) v=0) :
 12915      0≤tensorQuad (finiteCovectorStressField g gi w weight
 12916        (fun j => k j/(Real.pi*Real.cosh (k j)^2)) x) v := by
 12917    apply finite_covector_stress_null_nonnegative g gi w weight _ x v hn
 12918    intro j
 12919    exact mul_nonneg (hweight j) (le_of_lt (div_pos (hk j)
 12920      (mul_pos Real.pi_pos (sq_pos_of_pos (Real.cosh_pos (k j))))))
 12921  
 12922  theorem unsigned_gibbs_excludes_negative_value (g gi : TensorField4) (w : J → CovectorField4)
 12923      (weight k : J → ℝ) (hweight : ∀ j, 0≤weight j) (hk : ∀ j, 0<k j)
 12924      (x v : Coordinate4) (hn : tensorQuad (g x) v=0) :
 12925      tensorQuad (finiteCovectorStressField g gi w weight
 12926        (fun j => k j/(Real.pi*Real.cosh (k j)^2)) x) v ≠ (-4/9:ℝ) := by
 12927    have h := unsigned_gibbs_null_nonnegative g gi w weight k hweight hk x v hn
 12928    intro he
 12929    rw [he] at h
 12930    norm_num at h
 12931  
 12932  theorem unsigned_gibbs_record_null_nonnegative {U : Set Coordinate4}
 12933      (metric : LorentzProbabilityRecord U) (k : J → ℝ) (hk : ∀ j, 0<k j)
 12934      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 12935      (x v : Coordinate4) (hn : tensorQuad (decodeRecord metric.data x) v=0) :
 12936      0≤tensorQuad (recordSource (gibbsRecord metric k w hw) x) v := by
 12937    rw [gibbs_record_source metric k hk w hw]
 12938    exact unsigned_gibbs_null_nonnegative _ _ w (fun _ => 1) k (fun _ => by norm_num) hk x v hn
 12939  
 12940  #print axioms oscillatorAmplitudes
 12941  #print axioms oscillatorVector
 12942  #print axioms oscillatorDensity
 12943  #print axioms normalOrderedSquare
 12944  #print axioms shiftedSquareFactor
 12945  #print axioms amplitudes_square_sum
 12946  #print axioms oscillator_vector_normalized
 12947  #print axioms oscillator_density_positive
 12948  #print axioms oscillator_density_entries
 12949  #print axioms oscillator_density_trace
 12950  #print axioms oscillator_diagonal_probabilities
 12951  #print axioms normal_ordered_square_hermitian
 12952  #print axioms negative_normal_ordered_expectation
 12953  #print axioms positive_shifted_expectation
 12954  #print axioms shifted_square_gram
 12955  #print axioms shifted_square_positive
 12956  #print axioms negative_expectation_real
 12957  #print axioms unsigned_gibbs_null_nonnegative
 12958  #print axioms unsigned_gibbs_excludes_negative_value
 12959  #print axioms unsigned_gibbs_record_null_nonnegative
 12960  end
 12961  end ChatgptAudit.RenormalizedExpectation
 12962  ''',
 12963      "TGLExt/SignedGibbsCoverage.lean":
 12964  r'''-- ---------------------------------------------------------------------
 12965  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12966  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12967  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12968  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12969  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12970  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12971  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12972  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12973  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12974  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12975  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12976  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12977  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12978  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12979  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12980  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12981  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12982  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12983  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12984  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12985  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12986  -- ---------------------------------------------------------------------
 12987  import TGLExt.SignedGibbsResponse
 12988  import TGLExt.GeneralSourceResponseReconstruction
 12989  
 12990  set_option autoImplicit false
 12991  set_option maxHeartbeats 2200000
 12992  namespace ChatgptAudit.SignedGibbsCoverage
 12993  open Matrix Filter Topology Set TGLExt ChatgptAudit
 12994    ChatgptAudit.SignedGibbs ChatgptAudit.SignedCoverage
 12995    ChatgptAudit.Coherent023 ChatgptAudit.FullSourceResponse
 12996    ChatgptAudit.FiniteResponseRecord ChatgptAudit.GeneralMetric
 12997  noncomputable section
 12998  
 12999  abbrev ProbeIndex := Fin 4 × Fin 2
 13000  
 13001  def calibratedAmplitude (k c : ℝ) : ℝ := c*Real.pi*Real.cosh k^2/k
 13002  
 13003  def probeSign (j : ProbeIndex) : ℝ := if j.2=0 then 1 else -1
 13004  
 13005  def probeCovector (A : Tensor4) (j : ProbeIndex) : Coordinate4 :=
 13006    if j.2=0 then plusCovector A j.1 else minusCovector A j.1
 13007  
 13008  def entropyProbe (k : ℝ) (A : Tensor4) (d : Coordinate4) (t : ℝ) : ℝ :=
 13009    signedEntropyIncrement (fun _ : ProbeIndex => k)
 13010      (fun j => calibratedAmplitude k (probeSign j)) (probeCovector A) d t
 13011  
 13012  def modularProbe (k : ℝ) (A : Tensor4) (d : Coordinate4) (t : ℝ) : ℝ :=
 13013    signedModularIncrement (fun _ : ProbeIndex => k)
 13014      (fun j => calibratedAmplitude k (probeSign j)) (probeCovector A) d t
 13015  
 13016  theorem calibrated_coupling {k : ℝ} (hk : 0<k) (c : ℝ) :
 13017      signedCoupling k (calibratedAmplitude k c)=c := by
 13018    unfold signedCoupling calibratedAmplitude
 13019    field_simp [ne_of_gt hk,Real.pi_ne_zero,ne_of_gt (Real.cosh_pos k)]
 13020  
 13021  theorem all_probe_probabilities_positive {k : ℝ} (hk : 0<k)
 13022      (A : Tensor4) (d : Coordinate4) (t : ℝ) (j : ProbeIndex) (i : Fin 2) :
 13023      0<signedWeights k (calibratedAmplitude k (probeSign j))
 13024        (covectorRead (probeCovector A j) d) t i ∧
 13025      signedWeights k (calibratedAmplitude k (probeSign j))
 13026        (covectorRead (probeCovector A j) d) t i<1 :=
 13027    signed_weights_interior hk _ _ _ i
 13028  
 13029  theorem all_probe_probabilities_normalized (k : ℝ) (A : Tensor4)
 13030      (d : Coordinate4) (t : ℝ) (j : ProbeIndex) :
 13031      ∑ i, signedWeights k (calibratedAmplitude k (probeSign j))
 13032        (covectorRead (probeCovector A j) d) t i=1 :=
 13033    signed_weights_normalized _ _ _ _
 13034  
 13035  theorem outer_quadratic (w d : Coordinate4) :
 13036      tensorQuad (Matrix.vecMulVec w w) d=(covectorRead w d)^2 := by
 13037    simp only [tensorQuad,Matrix.vecMulVec,Matrix.of_apply,Matrix.mulVec,
 13038      dotProduct,covectorRead,Fin.sum_univ_four]
 13039    ring
 13040  
 13041  theorem quadratic_sub (A B : Tensor4) (d : Coordinate4) :
 13042      tensorQuad (A-B) d=tensorQuad A d-tensorQuad B d := by
 13043    simp only [tensorQuad,Matrix.sub_mulVec,dotProduct_sub]
 13044  
 13045  theorem quadratic_sum (A : Fin 4 → Tensor4) (d : Coordinate4) :
 13046      tensorQuad (∑ i,A i) d=∑ i,tensorQuad (A i) d := by
 13047    simp only [tensorQuad,Matrix.sum_mulVec,dotProduct_sum]
 13048  
 13049  theorem eight_probe_quadratic (A : Tensor4) (hs : Aᵀ=A) (d : Coordinate4) :
 13050      (∑ j : ProbeIndex, probeSign j*(covectorRead (probeCovector A j) d)^2)=
 13051        tensorQuad A d := by
 13052    rw [Fintype.sum_prod_type]
 13053    simp only [Fin.sum_univ_two,probeSign,probeCovector]
 13054    have h10 : (1 : Fin 2)≠0 := by decide
 13055    simp only [if_true,h10,if_false,one_mul,neg_one_mul,←sub_eq_add_neg]
 13056    conv_rhs => rw [←signed_polarization A hs,quadratic_sum]
 13057    apply Finset.sum_congr rfl
 13058    intro i _
 13059    rw [quadratic_sub,outer_quadratic,outer_quadratic]
 13060  
 13061  theorem eight_probe_response (A : Tensor4) (hs : Aᵀ=A) (d : Coordinate4) :
 13062      (∑ j : ProbeIndex, -Real.pi*probeSign j*(covectorRead (probeCovector A j) d)^2)=
 13063        -Real.pi*tensorQuad A d := by
 13064    simp only [mul_assoc,←Finset.mul_sum,eight_probe_quadratic A hs d]
 13065  
 13066  theorem entropy_probe_limit {k : ℝ} (hk : 0<k) (A : Tensor4)
 13067      (hs : Aᵀ=A) (d : Coordinate4) :
 13068      Tendsto (fun t => entropyProbe k A d t/t^2) (𝓝[<] (0:ℝ))
 13069        (𝓝 (-Real.pi*tensorQuad A d)) := by
 13070    have h := finite_signed_entropy_limit (fun _ : ProbeIndex => k)
 13071      (fun j => calibratedAmplitude k (probeSign j)) (fun _ => hk) (probeCovector A) d
 13072    simpa only [entropyProbe,calibrated_coupling hk,eight_probe_response A hs d] using h
 13073  
 13074  theorem modular_probe_limit {k : ℝ} (hk : 0<k) (A : Tensor4)
 13075      (hs : Aᵀ=A) (d : Coordinate4) :
 13076      Tendsto (fun t => modularProbe k A d t/t^2) (𝓝[<] (0:ℝ))
 13077        (𝓝 (-Real.pi*tensorQuad A d)) := by
 13078    have h := finite_signed_modular_limit (fun _ : ProbeIndex => k)
 13079      (fun j => calibratedAmplitude k (probeSign j)) (fun _ => hk) (probeCovector A) d
 13080    simpa only [modularProbe,calibrated_coupling hk,eight_probe_response A hs d] using h
 13081  
 13082  theorem source_entropy_limit {k : ℝ} (hk : 0<k) (g gi T : Tensor4)
 13083      (hg : gᵀ=g) (hT : Tᵀ=T) (d : Coordinate4) :
 13084      Tendsto (fun t => entropyProbe k (traceReverse g gi T) d t/t^2)
 13085        (𝓝[<] (0:ℝ)) (𝓝 (calibratedPointResponse g gi T d)) := by
 13086    rw [calibrated_point_response_all_directions g gi T d hg hT]
 13087    exact entropy_probe_limit hk _ (trace_reverse_symmetric g gi T hg hT) d
 13088  
 13089  theorem source_modular_limit {k : ℝ} (hk : 0<k) (g gi T : Tensor4)
 13090      (hg : gᵀ=g) (hT : Tᵀ=T) (d : Coordinate4) :
 13091      Tendsto (fun t => modularProbe k (traceReverse g gi T) d t/t^2)
 13092        (𝓝[<] (0:ℝ)) (𝓝 (calibratedPointResponse g gi T d)) := by
 13093    rw [calibrated_point_response_all_directions g gi T d hg hT]
 13094    exact modular_probe_limit hk _ (trace_reverse_symmetric g gi T hg hT) d
 13095  
 13096  /-- Ten observed limits reconstruct a calibrated input source; no matter dynamics is inferred. -/
 13097  theorem measured_gibbs_limits_reconstruct_source {k : ℝ} (hk : 0<k)
 13098      (g gi T : Tensor4) (hi : gi*g=1) (hg : gᵀ=g) (hT : Tᵀ=T)
 13099      (q : Coordinate4 → ℝ)
 13100      (hlim : ∀ d,Tendsto (fun t => entropyProbe k (traceReverse g gi T) d t/t^2)
 13101        (𝓝[<] (0:ℝ)) (𝓝 (q d))) :
 13102      decodeSource g gi (sampleResponse q)=T := by
 13103    have he : q=calibratedPointResponse g gi T := by
 13104      funext d
 13105      exact tendsto_nhds_unique (hlim d) (source_entropy_limit hk g gi T hg hT d)
 13106    rw [he]
 13107    exact ten_responses_reconstruct_source g gi T hi hg hT
 13108  
 13109  #print axioms ProbeIndex
 13110  #print axioms calibratedAmplitude
 13111  #print axioms probeSign
 13112  #print axioms probeCovector
 13113  #print axioms entropyProbe
 13114  #print axioms modularProbe
 13115  #print axioms calibrated_coupling
 13116  #print axioms all_probe_probabilities_positive
 13117  #print axioms all_probe_probabilities_normalized
 13118  #print axioms outer_quadratic
 13119  #print axioms quadratic_sub
 13120  #print axioms quadratic_sum
 13121  #print axioms eight_probe_quadratic
 13122  #print axioms eight_probe_response
 13123  #print axioms entropy_probe_limit
 13124  #print axioms modular_probe_limit
 13125  #print axioms source_entropy_limit
 13126  #print axioms source_modular_limit
 13127  #print axioms measured_gibbs_limits_reconstruct_source
 13128  end
 13129  end ChatgptAudit.SignedGibbsCoverage
 13130  ''',
 13131      "TGLExt/SignedGibbsFiniteRecord.lean":
 13132  r'''-- ---------------------------------------------------------------------
 13133  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 13134  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 13135  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 13136  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 13137  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 13138  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 13139  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 13140  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 13141  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 13142  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 13143  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 13144  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 13145  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 13146  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 13147  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 13148  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 13149  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 13150  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 13151  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 13152  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 13153  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 13154  -- ---------------------------------------------------------------------
 13155  import TGLExt.SignedGibbsCoverage
 13156  
 13157  set_option autoImplicit false
 13158  set_option maxHeartbeats 800000
 13159  namespace ChatgptAudit.SignedGibbsFinite
 13160  open Matrix Filter Topology Set TGLExt ChatgptAudit
 13161    ChatgptAudit.SignedGibbsCoverage ChatgptAudit.FullSourceResponse
 13162    ChatgptAudit.FiniteResponseRecord ChatgptAudit.GeneralMetric ChatgptAudit.SignedCoverage
 13163  noncomputable section
 13164  
 13165  /-- Exactly ten entropy limits suffice; no response function on all directions is an input. -/
 13166  theorem ten_entropy_limits_reconstruct_source {k : ℝ} (hk : 0<k)
 13167      (g gi T : Tensor4) (hi : gi*g=1) (hg : gᵀ=g) (hT : Tᵀ=T)
 13168      (s : ResponseSamples)
 13169      (hlim : ∀ i : Fin 10,
 13170        Tendsto (fun t => entropyProbe k (traceReverse g gi T) (probeDirections i) t/t^2)
 13171          (𝓝[<] (0:ℝ)) (𝓝 (s i))) :
 13172      decodeSource g gi s=T := by
 13173    have hs : s=sampleResponse (calibratedPointResponse g gi T) := by
 13174      funext i
 13175      exact tendsto_nhds_unique (hlim i)
 13176        (source_entropy_limit hk g gi T hg hT (probeDirections i))
 13177    rw [hs]
 13178    exact ten_responses_reconstruct_source g gi T hi hg hT
 13179  
 13180  /-- The same finite readout is sufficient for ten modular limits. -/
 13181  theorem ten_modular_limits_reconstruct_source {k : ℝ} (hk : 0<k)
 13182      (g gi T : Tensor4) (hi : gi*g=1) (hg : gᵀ=g) (hT : Tᵀ=T)
 13183      (s : ResponseSamples)
 13184      (hlim : ∀ i : Fin 10,
 13185        Tendsto (fun t => modularProbe k (traceReverse g gi T) (probeDirections i) t/t^2)
 13186          (𝓝[<] (0:ℝ)) (𝓝 (s i))) :
 13187      decodeSource g gi s=T := by
 13188    have hs : s=sampleResponse (calibratedPointResponse g gi T) := by
 13189      funext i
 13190      exact tendsto_nhds_unique (hlim i)
 13191        (source_modular_limit hk g gi T hg hT (probeDirections i))
 13192    rw [hs]
 13193    exact ten_responses_reconstruct_source g gi T hi hg hT
 13194  
 13195  #print axioms ten_entropy_limits_reconstruct_source
 13196  #print axioms ten_modular_limits_reconstruct_source
 13197  end
 13198  end ChatgptAudit.SignedGibbsFinite
 13199  ''',
 13200      # ===== v338: ENTREGAS 058..062 (77 modulos) DA BANCADA CHATGPT (09/09/2026) — 77 pedras =====
 13201      # 058: atlas gravitacional selecionado (o caracter reconstroi g, T, Einstein do registro; instancia IALDState e o Nome);
 13202      # 059: colagem com Lambda unico; naturalidade de Ricci/Einstein em carta curva; potencial XX somavel; 060: COCICLO
 13203      # unitario infinito da interacao na acao modular, grupo beta_t que preserva o fator, lei de transformacao de Einstein;
 13204      # 061: interacao local nao comutativa, unicidade potencial<->cociclo, fase central, colagem suave -> Lambda global;
 13205      # Araki [DERIVED+KNOWN]; 062: seletor canonico/Born, reconstrucao do registro, fase relativa por interferencia.
 13206      # [OPEN]: correspondencia fisica seletor-registro, atlas fisico compativel, anomalias/UV. Nada move o gate.
 13207      # Auditoria: 77/77 hashes da cadeia de recibos; recompilacao independente 77/77 trio; guarda; regra 3.
 13208      "TGLExt/SelectionAngleReconstruction.lean":
 13209  r'''-- ---------------------------------------------------------------------
 13210  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 13211  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 13212  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 13213  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 13214  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 13215  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 13216  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 13217  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 13218  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 13219  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 13220  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 13221  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 13222  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 13223  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 13224  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 13225  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 13226  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 13227  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 13228  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 13229  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 13230  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 13231  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 13232  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 13233  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 13234  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 13235  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 13236  -- ---------------------------------------------------------------------
 13237  import TGLExt.TheObserverReadsTheAngle
 13238  import TGLExt.TheVerbalCoupling
 13239  
 13240  set_option autoImplicit false
 13241  set_option maxHeartbeats 400000
 13242  
 13243  namespace ChatgptAudit.SelectionAngle
 13244  open Matrix Complex TGLExt
 13245  noncomputable section
 13246  
 13247  /-- Complex phase read from the known nonzero entry of the selected face. -/
 13248  def phaseReading (A : Matrix (Fin 2) (Fin 2) ℂ) : ℂ :=
 13249    2 * (projPlus * A) 0 0
 13250  
 13251  /-- Decoder for the prescribed angular family with reciprocal phases. -/
 13252  def angularDecoder (z : ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
 13253    z • projPlus + z⁻¹ • projMinus
 13254  
 13255  theorem phase_reading_is_the_angular_phase (θ : ℝ) :
 13256      phaseReading (angFamily θ) = Complex.exp ((θ : ℂ) * Complex.I) := by
 13257    unfold phaseReading
 13258    rw [the_observer_reads_the_angle]
 13259    simp [Matrix.smul_apply, projPlus, genK]
 13260    ring
 13261  
 13262  theorem angular_family_reconstructed_from_one_selected_face (θ : ℝ) :
 13263      angularDecoder (phaseReading (angFamily θ)) = angFamily θ := by
 13264    rw [phase_reading_is_the_angular_phase]
 13265    unfold angularDecoder
 13266    rw [the_angle_is_the_projection]
 13267    have hi : (Complex.exp ((θ : ℂ) * Complex.I))⁻¹ =
 13268        Complex.exp (-(θ : ℂ) * Complex.I) := by
 13269      rw [← Complex.exp_neg]
 13270      congr 1
 13271      ring
 13272    rw [hi]
 13273  
 13274  theorem one_selected_face_separates_angular_forms (θ φ : ℝ)
 13275      (h : projPlus * angFamily θ = projPlus * angFamily φ) :
 13276      angFamily θ = angFamily φ := by
 13277    have hp : phaseReading (angFamily θ) = phaseReading (angFamily φ) := by
 13278      unfold phaseReading
 13279      rw [h]
 13280    calc
 13281      angFamily θ = angularDecoder (phaseReading (angFamily θ)) :=
 13282        (angular_family_reconstructed_from_one_selected_face θ).symm
 13283      _ = angularDecoder (phaseReading (angFamily φ)) := congrArg angularDecoder hp
 13284      _ = angFamily φ := angular_family_reconstructed_from_one_selected_face φ
 13285  
 13286  /-- Explicit bridge between the two separately named complex matrix families. -/
 13287  theorem angular_form_is_the_boundary_s_matrix (θ : ℝ) :
 13288      angFamily θ = Smat θ := by
 13289    rfl
 13290  
 13291  theorem miguel_boundary_reconstructed_from_its_selected_face (β : ℝ) :
 13292      angularDecoder (phaseReading (Smat (thetaMiguel β))) =
 13293        Smat (thetaMiguel β) := by
 13294    simpa only [angular_form_is_the_boundary_s_matrix] using
 13295      angular_family_reconstructed_from_one_selected_face (thetaMiguel β)
 13296  
 13297  /-- Selection is not injective on the ambient matrix space. -/
 13298  theorem ambient_selection_has_distinct_inputs :
 13299      projPlus ≠ (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
 13300      projPlus * projPlus = projPlus * 1 := by
 13301    constructor
 13302    · intro h
 13303      have h00 := congrFun (congrFun h 0) 0
 13304      norm_num [projPlus, genK, Matrix.one_apply] at h00
 13305    · rw [(spectral_projections_are_idempotent).1, Matrix.mul_one]
 13306  
 13307  /-- A decoder on all inputs would force injectivity on those inputs. -/
 13308  theorem reconstruction_on_all_inputs_forces_injectivity
 13309      {X Y : Type} (encode : X → Y) (decode : Y → X)
 13310      (h : ∀ x, decode (encode x) = x) : Function.Injective encode := by
 13311    intro x y hxy
 13312    calc
 13313      x = decode (encode x) := (h x).symm
 13314      _ = decode (encode y) := congrArg decode hxy
 13315      _ = y := h y
 13316  
 13317  #print axioms phaseReading
 13318  #print axioms angularDecoder
 13319  #print axioms phase_reading_is_the_angular_phase
 13320  #print axioms angular_family_reconstructed_from_one_selected_face
 13321  #print axioms one_selected_face_separates_angular_forms
 13322  #print axioms angular_form_is_the_boundary_s_matrix
 13323  #print axioms miguel_boundary_reconstructed_from_its_selected_face
 13324  #print axioms ambient_selection_has_distinct_inputs
 13325  #print axioms reconstruction_on_all_inputs_forces_injectivity
 13326  
 13327  end
 13328  end ChatgptAudit.SelectionAngle
 13329  ''',
 13330      "TGLExt/SelectedAmplitudeGeometry.lean":
 13331  r'''-- ---------------------------------------------------------------------
 13332  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 13333  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 13334  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 13335  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 13336  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 13337  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 13338  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 13339  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 13340  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 13341  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 13342  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 13343  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 13344  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 13345  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 13346  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 13347  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 13348  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 13349  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 13350  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 13351  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 13352  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 13353  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 13354  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 13355  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 13356  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 13357  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 13358  -- ---------------------------------------------------------------------
 13359  import TGLExt.StateClockObstruction
 13360  import TGLExt.TheSelectionIsTheBallast
 13361  import TGLExt.PlaneWaveReconstructionControls
 13362  
 13363  set_option autoImplicit false
 13364  set_option maxHeartbeats 4000000
 13365  set_option maxRecDepth 4096
 13366  
 13367  namespace ChatgptAudit.SelectedGeometry
 13368  open Matrix Filter Topology Set TGLExt ChatgptAudit
 13369    ChatgptAudit.Response028 ChatgptAudit.Thermal025 ChatgptAudit.Clock040
 13370    ChatgptAudit.Wave029 ChatgptAudit.Coherent023 ChatgptAudit.Flow019
 13371    ChatgptAudit.Flow020 ChatgptAudit.Micro021 ChatgptAudit.Profile026
 13372  noncomputable section
 13373  
 13374  /-- Probability read on the common reference Hilbert space. -/
 13375  def selectedSiteProbability (b : SummableAmplitude) (t : ℝ) (n : ℕ) : ℝ :=
 13376    (amplitudeState b t (siteMark thirdThermalReference n)).re
 13377  
 13378  theorem selected_site_probability_formula (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 13379      selectedSiteProbability b t n = 1/3-b.value n*regularParameter t := by
 13380    simp only [selectedSiteProbability, amplitude_state_site_mark, Complex.ofReal_re]
 13381  
 13382  theorem selected_site_probability_bounds (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 13383      0 < selectedSiteProbability b t n ∧ selectedSiteProbability b t n < 1 := by
 13384    rw [selected_site_probability_formula]
 13385    exact ⟨(amplitudeProfile b t).pos n, (amplitudeProfile b t).lt_one n⟩
 13386  
 13387  def selectedSiteAngle (b : SummableAmplitude) (t : ℝ) (n : ℕ) : ℝ :=
 13388    selectionAngle (selectedSiteProbability b t n)
 13389  
 13390  theorem selected_angle_recovers_probability (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 13391      Real.sin (selectedSiteAngle b t n)^2 = selectedSiteProbability b t n :=
 13392    selection_angle_reflection (selected_site_probability_bounds b t n).1.le
 13393      (selected_site_probability_bounds b t n).2.le
 13394  
 13395  def recoveredSiteAmplitude (t : ℝ) (angles : ℕ → ℝ) (n : ℕ) : ℝ :=
 13396    (1/3-Real.sin (angles n)^2)/regularParameter t
 13397  
 13398  theorem selected_angle_recovers_amplitude (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0)
 13399      (n : ℕ) : recoveredSiteAmplitude t (selectedSiteAngle b t) n = b.value n := by
 13400    unfold recoveredSiteAmplitude
 13401    rw [selected_angle_recovers_probability, selected_site_probability_formula]
 13402    have hr : regularParameter t ≠ 0 := (regular_parameter_positive t ht).ne'
 13403    field_simp
 13404    ring
 13405  
 13406  /-- Admissibility concerns the decoded amplitude, not a gravitational equation. -/
 13407  structure AngularAmplitudeRecord where
 13408    preparation : ℝ
 13409    preparation_ne_zero : preparation ≠ 0
 13410    angles : ℕ → ℝ
 13411    nonnegative : ∀ n, 0 ≤ recoveredSiteAmplitude preparation angles n
 13412    bounded : ∀ n, recoveredSiteAmplitude preparation angles n ≤ 1/12
 13413    summable : Summable (recoveredSiteAmplitude preparation angles)
 13414  
 13415  def decodeAmplitude (R : AngularAmplitudeRecord) : SummableAmplitude where
 13416    value := recoveredSiteAmplitude R.preparation R.angles
 13417    nonnegative := R.nonnegative
 13418    bound := R.bounded
 13419    summable := R.summable
 13420  
 13421  def encodeAmplitude (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0) : AngularAmplitudeRecord where
 13422    preparation := t
 13423    preparation_ne_zero := ht
 13424    angles := selectedSiteAngle b t
 13425    nonnegative := by
 13426      intro n
 13427      rw [selected_angle_recovers_amplitude b t ht]
 13428      exact b.nonnegative n
 13429    bounded := by
 13430      intro n
 13431      rw [selected_angle_recovers_amplitude b t ht]
 13432      exact b.bound n
 13433    summable := by
 13434      have h : recoveredSiteAmplitude t (selectedSiteAngle b t) = b.value := by
 13435        funext n
 13436        exact selected_angle_recovers_amplitude b t ht n
 13437      rw [h]
 13438      exact b.summable
 13439  
 13440  theorem decoded_amplitude_round_trip (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0) :
 13441      decodeAmplitude (encodeAmplitude b t ht) = b := by
 13442    have hv : (decodeAmplitude (encodeAmplitude b t ht)).value = b.value := by
 13443      funext n
 13444      exact selected_angle_recovers_amplitude b t ht n
 13445    have hext : ∀ a c : SummableAmplitude, a.value = c.value → a = c := by
 13446      rintro ⟨av, an, ab, asum⟩ ⟨cv, cn, cb, csum⟩ h
 13447      cases h
 13448      rfl
 13449    exact hext _ _ hv
 13450  
 13451  /-- Every admissible record is realized at the probability level, without fixing an angle branch. -/
 13452  theorem decoded_probability_realizes_record (R : AngularAmplitudeRecord) (n : ℕ) :
 13453      selectedSiteProbability (decodeAmplitude R) R.preparation n = Real.sin (R.angles n)^2 := by
 13454    rw [selected_site_probability_formula]
 13455    change 1/3-((1/3-Real.sin (R.angles n)^2)/regularParameter R.preparation)*
 13456      regularParameter R.preparation = _
 13457    have hr : regularParameter R.preparation ≠ 0 :=
 13458      (regular_parameter_positive R.preparation R.preparation_ne_zero).ne'
 13459    field_simp
 13460    ring
 13461  
 13462  def recoveredMass (R : AngularAmplitudeRecord) : ℝ :=
 13463    ∑' n, recoveredSiteAmplitude R.preparation R.angles n
 13464  
 13465  theorem recovered_mass_is_amplitude_mass (R : AngularAmplitudeRecord) :
 13466      recoveredMass R = amplitudeMass (decodeAmplitude R) := rfl
 13467  
 13468  theorem recovered_mass_round_trip (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0) :
 13469      recoveredMass (encodeAmplitude b t ht) = amplitudeMass b := by
 13470    rw [recovered_mass_is_amplitude_mass, decoded_amplitude_round_trip]
 13471  
 13472  theorem recovered_mass_prefix_converges (R : AngularAmplitudeRecord) :
 13473      Tendsto (fun N => ∑ n ∈ Finset.range (N+1), recoveredSiteAmplitude R.preparation R.angles n)
 13474        atTop (𝓝 (recoveredMass R)) :=
 13475    amplitude_prefix_tendsto (decodeAmplitude R)
 13476  
 13477  /-- eta and shear are explicit additional data in the fixed chart and frame. -/
 13478  def selectedWaveSolder (R : AngularAmplitudeRecord) (eta shear : ℝ) : TensorField4 :=
 13479    matchedSolder (decodeAmplitude R) eta shear
 13480  
 13481  def selectedWaveInverse (R : AngularAmplitudeRecord) (eta shear : ℝ) : TensorField4 :=
 13482    matchedInverseSolder (decodeAmplitude R) eta shear
 13483  
 13484  def selectedWaveMatter (R : AngularAmplitudeRecord) (eta shear : ℝ) : TensorField4 :=
 13485    frameCovectorStress (selectedWaveSolder R eta shear) (selectedWaveInverse R eta shear)
 13486      waveCovectorField (amplitudeCoupling (decodeAmplitude R))
 13487  
 13488  theorem selected_source_is_read_mass (R : AngularAmplitudeRecord) :
 13489      amplitudeCoupling (decodeAmplitude R) = Real.log 2*recoveredMass R/Real.pi := rfl
 13490  
 13491  theorem selected_wave_reconstruction (b : SummableAmplitude) (t : ℝ) (ht : t ≠ 0)
 13492      (eta shear : ℝ) :
 13493      selectedWaveSolder (encodeAmplitude b t ht) eta shear = matchedSolder b eta shear ∧
 13494      selectedWaveInverse (encodeAmplitude b t ht) eta shear = matchedInverseSolder b eta shear := by
 13495    simp only [selectedWaveSolder, selectedWaveInverse, decoded_amplitude_round_trip, and_self]
 13496  
 13497  theorem selected_wave_einstein (R : AngularAmplitudeRecord) (eta shear : ℝ) (heta : eta ≠ 0) :
 13498      ∃ cosmological : ℝ, ∀ x ∈ (univ : Set Coordinate4),
 13499        frameEinsteinTensor (selectedWaveSolder R eta shear) (selectedWaveInverse R eta shear) x +
 13500          cosmological • frameMetricField (selectedWaveSolder R eta shear) x =
 13501          (2*Real.pi/eta) • selectedWaveMatter R eta shear x :=
 13502    matched_wave_einstein_from_area (decodeAmplitude R) eta shear heta
 13503  
 13504  theorem selected_wave_area_matching (R : AngularAmplitudeRecord) (eta shear : ℝ)
 13505      (heta : eta ≠ 0) (x d : Coordinate4) (hd : d ≠ 0)
 13506      (hn : tensorQuad (frameMetricField (selectedWaveSolder R eta shear) x) d = 0) :
 13507      let P := matchedScreen (decodeAmplitude R) eta shear x d hd hn
 13508      Tendsto (fun t => amplitudeAreaDefect (decodeAmplitude R) (covectorRead waveCovector d) eta
 13509        (inducedArea (frameMetricField (selectedWaveSolder R eta shear)) P.curve P.screen.vectors) t/t^2)
 13510        (𝓝[<] 0) (𝓝 0) :=
 13511    matched_constructed_area (decodeAmplitude R) eta shear heta x d hd hn
 13512  
 13513  theorem equal_read_mass_same_solder (R Q : AngularAmplitudeRecord) (eta shear : ℝ)
 13514      (hm : recoveredMass R = recoveredMass Q) :
 13515      selectedWaveSolder R eta shear = selectedWaveSolder Q eta shear := by
 13516    have hc : amplitudeCoupling (decodeAmplitude R) = amplitudeCoupling (decodeAmplitude Q) := by
 13517      rw [selected_source_is_read_mass, selected_source_is_read_mass, hm]
 13518    unfold selectedWaveSolder matchedSolder matchedLeft matchedRight waveRicciScale
 13519    rw [hc]
 13520  
 13521  theorem omitted_shear_changes_curvature (R : AngularAmplitudeRecord) (eta s s' : ℝ)
 13522      (hs : s ≠ s') (x : Coordinate4) :
 13523      coordinateCurvature (frameLeviCivita (selectedWaveSolder R eta s)
 13524        (selectedWaveInverse R eta s)) x 1 0 1 0 ≠
 13525      coordinateCurvature (frameLeviCivita (selectedWaveSolder R eta s')
 13526        (selectedWaveInverse R eta s')) x 1 0 1 0 :=
 13527    matched_curvature_distinguishes (decodeAmplitude R) eta s s' hs x
 13528  
 13529  /-- General criterion: only the target geometry, not the whole state, must descend. -/
 13530  theorem geometry_decoder_exists_iff {S R G : Type} (read : S → R) (geom : S → G) :
 13531      (∃ decode : Set.range read → G,
 13532        ∀ x, decode ⟨read x, ⟨x, rfl⟩⟩ = geom x) ↔
 13533      (∀ x y, read x = read y → geom x = geom y) := by
 13534    constructor
 13535    · rintro ⟨decode, hd⟩ x y hxy
 13536      have hs : (⟨read x, ⟨x, rfl⟩⟩ : Set.range read) = ⟨read y, ⟨y, rfl⟩⟩ :=
 13537        Subtype.ext hxy
 13538      rw [← hd x, ← hd y, hs]
 13539    · intro hf
 13540      classical
 13541      let decode : Set.range read → G := fun r => geom (Classical.choose r.property)
 13542      refine ⟨decode, ?_⟩
 13543      intro x
 13544      exact hf _ x (Classical.choose_spec (show ∃ y, read y = read x from ⟨x, rfl⟩))
 13545  
 13546  /-- The decoder is unique on the image, with no assertion of effective or stable computation. -/
 13547  theorem geometry_decoder_unique {S R G : Type} (read : S → R) (geom : S → G)
 13548      (d e : Set.range read → G)
 13549      (hd : ∀ x, d ⟨read x, ⟨x, rfl⟩⟩ = geom x)
 13550      (he : ∀ x, e ⟨read x, ⟨x, rfl⟩⟩ = geom x) : d = e := by
 13551    funext r
 13552    rcases r with ⟨r, x, rfl⟩
 13553    exact (hd x).trans (he x).symm
 13554  
 13555  #print axioms decoded_probability_realizes_record
 13556  #print axioms selected_wave_area_matching
 13557  #print axioms geometry_decoder_unique
 13558  #print axioms selectedSiteProbability
 13559  #print axioms selected_site_probability_formula
 13560  #print axioms selected_site_probability_bounds
 13561  #print axioms selectedSiteAngle
 13562  #print axioms selected_angle_recovers_probability
 13563  #print axioms recoveredSiteAmplitude
 13564  #print axioms selected_angle_recovers_amplitude
 13565  #print axioms AngularAmplitudeRecord
 13566  #print axioms decodeAmplitude
 13567  #print axioms encodeAmplitude
 13568  #print axioms decoded_amplitude_round_trip
 13569  #print axioms recoveredMass
 13570  #print axioms recovered_mass_is_amplitude_mass
 13571  #print axioms recovered_mass_round_trip
 13572  #print axioms recovered_mass_prefix_converges
 13573  #print axioms selectedWaveSolder
 13574  #print axioms selectedWaveInverse
 13575  #print axioms selectedWaveMatter
 13576  #print axioms selected_source_is_read_mass
 13577  #print axioms selected_wave_reconstruction
 13578  #print axioms selected_wave_einstein
 13579  #print axioms equal_read_mass_same_solder
 13580  #print axioms omitted_shear_changes_curvature
 13581  #print axioms geometry_decoder_exists_iff
 13582  
 13583  end
 13584  end ChatgptAudit.SelectedGeometry
 13585  ''',
 13586      "TGLExt/ModularOpticalIdentity.lean":
 13587  r'''-- ---------------------------------------------------------------------
 13588  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 13589  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 13590  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 13591  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 13592  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 13593  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 13594  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 13595  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 13596  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 13597  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 13598  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 13599  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 13600  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 13601  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 13602  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 13603  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 13604  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 13605  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 13606  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 13607  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 13608  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 13609  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 13610  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 13611  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 13612  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 13613  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 13614  -- ---------------------------------------------------------------------
 13615  import TGLExt.SMatrix
 13616  import TGLExt.UnitaryStateDerivative
 13617  import TGLExt.SitePauliObservables
 13618  
 13619  set_option autoImplicit false
 13620  set_option maxHeartbeats 1800000
 13621  
 13622  namespace ChatgptAudit.OpticalS
 13623  
 13624  open Matrix TGLExt ChatgptAudit.Observable035
 13625  noncomputable section
 13626  
 13627  /-- Exact displacement from identity; no small-parameter expansion. -/
 13628  def displacement {R : Type*} [Ring R] (S : R) : R := S - 1
 13629  
 13630  /-- The optical balance in displacement convention. -/
 13631  def opticalBalance {R : Type*} [Ring R] [StarRing R] (S : R) : R :=
 13632    displacement S + star (displacement S) + star (displacement S) * displacement S
 13633  
 13634  theorem optical_balance_eq {R : Type*} [Ring R] [StarRing R] (S : R) :
 13635      opticalBalance S = star S * S - 1 := by
 13636    simp only [opticalBalance, displacement, star_sub, star_one]
 13637    noncomm_ring
 13638  
 13639  theorem optical_balance_zero_iff {R : Type*} [Ring R] [StarRing R] (S : R) :
 13640      opticalBalance S = 0 ↔ star S * S = 1 := by
 13641    rw [optical_balance_eq, sub_eq_zero]
 13642  
 13643  theorem unitary_optical_balance {R : Type*} [Ring R] [StarRing R]
 13644      (S : R) (hS : S ∈ unitary R) : opticalBalance S = 0 :=
 13645    (optical_balance_zero_iff S).2 ((Unitary.mem_iff.mp hS).1)
 13646  
 13647  theorem displacement_product {R : Type*} [Ring R] (S V : R) :
 13648      displacement (S * V) =
 13649        displacement S + displacement V + displacement S * displacement V := by
 13650    unfold displacement
 13651    noncomm_ring
 13652  
 13653  /-- Order sensitivity survives in the exact quadratic term. -/
 13654  theorem displacement_order_difference {R : Type*} [Ring R] (S V : R) :
 13655      displacement (S * V) - displacement (V * S) =
 13656        displacement S * displacement V - displacement V * displacement S := by
 13657    unfold displacement
 13658    noncomm_ring
 13659  
 13660  /-- Standard convention S = 1 + i T. -/
 13661  def transition {R : Type*} [Ring R] [Algebra ℂ R] (S : R) : R :=
 13662    (-Complex.I) • displacement S
 13663  
 13664  theorem transition_reconstructs {R : Type*} [Ring R] [Algebra ℂ R] (S : R) :
 13665      1 + Complex.I • transition S = S := by
 13666    simp [transition, smul_smul, displacement]
 13667  
 13668  theorem transition_star {R : Type*} [Ring R] [StarRing R] [Algebra ℂ R]
 13669      [StarModule ℂ R] (S : R) :
 13670      star (transition S) = Complex.I • star (displacement S) := by
 13671    simp [transition, star_smul]
 13672  
 13673  theorem transition_positive_product {R : Type*} [Ring R] [StarRing R]
 13674      [Algebra ℂ R] [StarModule ℂ R] (S : R) :
 13675      star (transition S) * transition S =
 13676        star (displacement S) * displacement S := by
 13677    rw [transition_star]
 13678    simp only [transition, smul_mul_assoc, mul_smul_comm, smul_smul]
 13679    norm_num
 13680  
 13681  /-- Exact optical identity, retaining the quadratic transition contribution. -/
 13682  theorem exact_optical_identity {R : Type*} [Ring R] [StarRing R]
 13683      [Algebra ℂ R] [StarModule ℂ R] (S : R) (hS : S ∈ unitary R) :
 13684      (-Complex.I) • (transition S - star (transition S)) =
 13685        star (transition S) * transition S := by
````
