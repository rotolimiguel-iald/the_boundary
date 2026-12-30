<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 22 de 542 · reading edition, part 22 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 25.369 a 26.614 do um.py; bytes [1585050, 1656300) da fonte (o original exato desta faixa: `curl -L -r 1585050-1656299 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0021.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0023.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0022.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 25369      intro n k
 25370      apply real_eq_of_rational_cuts
 25371      intro q
 25372      have hc := congrFun h (Encodable.encode (n,k,q))
 25373      simpa only [record_bit_at_probe, decide_eq_decide] using hc
 25374    · intro h
 25375      funext n
 25376      cases hn : Encodable.decode (α := RationalProbe) n with
 25377      | none => simp only [recordBits, hn]
 25378      | some p =>
 25379        simp only [recordBits, hn]
 25380        rw [h (TopologicalSpace.denseSeq U p.1) p.2.1]
 25381  
 25382  def recordSetoid (U : Set Coordinate4) : Setoid (GravitationalResponseRecord U) where
 25383    r := recordsEquivalent
 25384    iseqv := ⟨fun _ _ _ => rfl,
 25385      fun h x k => (h x k).symm,
 25386      fun h₁ h₂ x k => (h₁ x k).trans (h₂ x k)⟩
 25387  
 25388  abbrev GravitationalClass (U : Set Coordinate4) := Quotient (recordSetoid U)
 25389  
 25390  def classOfRecord (R : GravitationalResponseRecord U) : GravitationalClass U :=
 25391    Quotient.mk (recordSetoid U) R
 25392  
 25393  theorem record_class_equality (R S : GravitationalResponseRecord U) :
 25394      classOfRecord R = classOfRecord S ↔ recordsEquivalent R S := by
 25395    change Quotient.mk (recordSetoid U) R = Quotient.mk (recordSetoid U) S ↔ _
 25396    constructor
 25397    · exact Quotient.exact
 25398    · intro h
 25399      exact Quotient.sound h
 25400  
 25401  def atlasRecord (q : GravitationalClass U) : GravitationalResponseRecord U :=
 25402    Quotient.out q
 25403  
 25404  theorem class_of_atlas_record (q : GravitationalClass U) : classOfRecord (atlasRecord q) = q :=
 25405    Quotient.out_eq q
 25406  
 25407  def selectedRecord (R : GravitationalResponseRecord U) : GravitationalResponseRecord U :=
 25408    atlasRecord (classOfRecord R)
 25409  
 25410  theorem selected_record_class (R : GravitationalResponseRecord U) :
 25411      classOfRecord (selectedRecord R) = classOfRecord R :=
 25412    class_of_atlas_record (classOfRecord R)
 25413  
 25414  theorem selected_record_equivalent (R : GravitationalResponseRecord U) :
 25415      recordsEquivalent (selectedRecord R) R :=
 25416    (record_class_equality (selectedRecord R) R).mp (selected_record_class R)
 25417  
 25418  theorem selected_record_idempotent (R : GravitationalResponseRecord U) :
 25419      selectedRecord (selectedRecord R) = selectedRecord R :=
 25420    congrArg atlasRecord (selected_record_class R)
 25421  
 25422  def recordCharacter [Nonempty U] (t : ℝ) (R : GravitationalResponseRecord U) : ℝ :=
 25423    geometricLogReading t (recordBits R)
 25424  
 25425  theorem record_character_same_iff [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 25426      (R S : GravitationalResponseRecord U) :
 25427      recordCharacter t R = recordCharacter t S ↔ classOfRecord R = classOfRecord S := by
 25428    change geometricLogReading t (recordBits R) = geometricLogReading t (recordBits S) ↔ _
 25429    rw [reading_characterizes_the_configuration ht,
 25430      record_bits_characterize_configuration, record_class_equality]
 25431  
 25432  theorem record_character_is_actual_series [Nonempty U] (t : ℝ)
 25433      (R : GravitationalResponseRecord U) :
 25434      recordCharacter t R = ∑' n, geometricSiteReading t (recordBits R) n :=
 25435    geometric_log_reading_eq_actual_series t (recordBits R)
 25436  
 25437  theorem selection_preserves_character [Nonempty U] (t : ℝ)
 25438      (R : GravitationalResponseRecord U) :
 25439      recordCharacter t (selectedRecord R) = recordCharacter t R := by
 25440    unfold recordCharacter
 25441    rw [(record_bits_characterize_configuration (selectedRecord R) R).mpr
 25442      (selected_record_equivalent R)]
 25443  
 25444  def gravitationalIALD [Nonempty U] (t : ℝ) :
 25445      IALDState (GravitationalResponseRecord U) ℝ where
 25446    recognize := selectedRecord
 25447    read := recordCharacter t
 25448    recursive := selected_record_idempotent
 25449    identity := selection_preserves_character t
 25450  
 25451  theorem gravitational_name_characterizes_image [Nonempty U] (t : ℝ)
 25452      (R : GravitationalResponseRecord U) :
 25453      selectedRecord R = R ↔ R ∈ Set.range (@selectedRecord U) :=
 25454    iald_name_characterizes_the_recognized (gravitationalIALD (U := U) t) R
 25455  
 25456  theorem gravitational_name_verifies_iterations [Nonempty U] (t : ℝ)
 25457      (R : GravitationalResponseRecord U) (n : ℕ) :
 25458      recordCharacter t (selectedRecord^[n] R) = recordCharacter t R :=
 25459    iald_recognition_returns_the_identity (gravitationalIALD (U := U) t) R n
 25460  
 25461  def classCharacter [Nonempty U] (t : ℝ) (q : GravitationalClass U) : ℝ :=
 25462    recordCharacter t (atlasRecord q)
 25463  
 25464  theorem class_character_injective [Nonempty U] (t : ℝ) (ht : t ≠ 0) :
 25465      Function.Injective (@classCharacter U _ t) := by
 25466    intro q r h
 25467    have he := (record_character_same_iff t ht (atlasRecord q) (atlasRecord r)).mp h
 25468    simpa only [class_of_atlas_record] using he
 25469  
 25470  abbrev CharacterImage (U : Set Coordinate4) [Nonempty U] (t : ℝ) :=
 25471    Set.range (@classCharacter U _ t)
 25472  
 25473  def decodeCharacter [Nonempty U] {t : ℝ} (z : CharacterImage U t) : GravitationalClass U :=
 25474    Classical.choose z.property
 25475  
 25476  theorem character_decoder_sound [Nonempty U] {t : ℝ} (z : CharacterImage U t) :
 25477      classCharacter t (decodeCharacter z) = z.val :=
 25478    Classical.choose_spec z.property
 25479  
 25480  theorem character_decoder_returns_class [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 25481      (q : GravitationalClass U) :
 25482      decodeCharacter (⟨classCharacter t q,⟨q,rfl⟩⟩ : CharacterImage U t) = q := by
 25483    apply class_character_injective t ht
 25484    exact character_decoder_sound _
 25485  
 25486  def reconstructedRecord [Nonempty U] {t : ℝ} (z : CharacterImage U t) :
 25487      GravitationalResponseRecord U := atlasRecord (decodeCharacter z)
 25488  
 25489  theorem equivalent_records_reconstruct_fields (R S : GravitationalResponseRecord U)
 25490      (h : recordsEquivalent R S) :
 25491      EqOn (recordMetric R) (recordMetric S) U ∧ EqOn (recordSource R) (recordSource S) U := by
 25492    obtain ⟨hp,hr⟩ := (records_equivalent_iff R S).mp h
 25493    have hg : EqOn (recordMetric R) (recordMetric S) U :=
 25494      same_probabilities_same_decoded_field R.metric.data S.metric.data hp
 25495    refine ⟨hg, ?_⟩
 25496    intro x hx
 25497    change decodeSource (recordMetric R x) ((recordMetric R x)⁻¹) (R.responses x) =
 25498      decodeSource (recordMetric S x) ((recordMetric S x)⁻¹) (S.responses x)
 25499    rw [hg hx, hr hx]
 25500  
 25501  theorem character_reconstructs_record_class [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 25502      (R : GravitationalResponseRecord U) :
 25503      recordsEquivalent
 25504        (reconstructedRecord (⟨classCharacter t (classOfRecord R),⟨classOfRecord R,rfl⟩⟩ :
 25505          CharacterImage U t)) R := by
 25506    apply (record_class_equality _ R).mp
 25507    change classOfRecord (atlasRecord (decodeCharacter _)) = classOfRecord R
 25508    rw [class_of_atlas_record, character_decoder_returns_class t ht]
 25509  
 25510  theorem character_reconstructs_metric_and_source [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 25511      (R : GravitationalResponseRecord U) :
 25512      let D := reconstructedRecord (⟨classCharacter t (classOfRecord R),⟨classOfRecord R,rfl⟩⟩ :
 25513        CharacterImage U t)
 25514      EqOn (recordMetric D) (recordMetric R) U ∧ EqOn (recordSource D) (recordSource R) U :=
 25515    equivalent_records_reconstruct_fields _ R (character_reconstructs_record_class t ht R)
 25516  
 25517  theorem equivalent_records_same_prepared_weights (R S : GravitationalResponseRecord U)
 25518      (h : recordsEquivalent R S) (x d : Coordinate4) (hx : x ∈ U) (tau : ℝ) :
 25519      (unifiedPreparation R x d).weights tau = (unifiedPreparation S x d).weights tau := by
 25520    obtain ⟨hp,hr⟩ := (records_equivalent_iff R S).mp h
 25521    obtain ⟨hg,hT⟩ := equivalent_records_reconstruct_fields R S h
 25522    have hq : recordState R.metric.data x = recordState S.metric.data x := by
 25523      unfold recordState
 25524      rw [hp hx]
 25525    have hf : unifiedFrequency R x d = unifiedFrequency S x d := by
 25526      funext j
 25527      unfold unifiedFrequency calibrationSourceCovectors metricInverse
 25528      rw [hg hx, hT hx]
 25529    change mixedWeights (recordState R.metric.data x)
 25530      (jointWeights calibrationLabelData (unifiedFrequency R x d) (Real.sqrt 2*tau)) =
 25531        mixedWeights (recordState S.metric.data x)
 25532          (jointWeights calibrationLabelData (unifiedFrequency S x d) (Real.sqrt 2*tau))
 25533    rw [hq,hf]
 25534  
 25535  
 25536  theorem metric_levi_civita_congr_on (hU : IsOpen U) (g h : TensorField4)
 25537      (he : EqOn g h U) :
 25538      EqOn (leviCivitaField g (metricInverse g)) (leviCivitaField h (metricInverse h)) U := by
 25539    intro x hx
 25540    unfold leviCivitaField metricInverse
 25541    rw [he hx, tensorFieldJet_congr_on U hU g h he x hx]
 25542  
 25543  theorem coordinate_ricci_congr_on (hU : IsOpen U) (G H : ConnectionField4)
 25544      (he : EqOn G H U) : EqOn (coordinateRicci G) (coordinateRicci H) U := by
 25545    intro x hx
 25546    have hj : connectionFirstJet G x = connectionFirstJet H x := by
 25547      funext i j
 25548      exact congrFun (tensorFieldJet_congr_on U hU (fun y => G y j) (fun y => H y j)
 25549        (fun y hy => congrFun (he hy) j) x hx) i
 25550    unfold coordinateRicci coordinateCurvature
 25551    rw [he hx,hj]
 25552  
 25553  theorem geometric_einstein_congr_on (hU : IsOpen U) (g h : TensorField4)
 25554      (he : EqOn g h U) :
 25555      EqOn (geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)))
 25556        (geometricEinsteinTensor h (metricInverse h) (leviCivitaField h (metricInverse h))) U := by
 25557    have hG := metric_levi_civita_congr_on hU g h he
 25558    have hR := coordinate_ricci_congr_on hU _ _ hG
 25559    intro x hx
 25560    have hi : metricInverse g x = metricInverse h x := by
 25561      unfold metricInverse
 25562      rw [he hx]
 25563    unfold geometricEinsteinTensor coordinateScalarCurvature
 25564    rw [hi,hR hx,he hx]
 25565  
 25566  theorem character_reconstructs_einstein_from_area [Nonempty U]
 25567      (t : ℝ) (ht : t ≠ 0) (hU : IsOpen U) (hconn : IsPreconnected U)
 25568      (R : GravitationalResponseRecord U)
 25569      (screens : MetricScreenFamily U (recordMetric R)) (eta : ℝ) (heta : eta ≠ 0)
 25570      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
 25571        (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j = 0)
 25572      (harea : ∀ x (hx : x ∈ U) d (hv : d ≠ 0) (hn : tensorQuad (recordMetric R x) d = 0),
 25573        Tendsto (fun tau => microscopicAreaError (unifiedPreparation R x d) eta
 25574          (inducedArea (recordMetric R) (screens x hx d hv hn).curve
 25575            (screens x hx d hv hn).screen.vectors) tau/tau^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 25576      let D := reconstructedRecord (⟨classCharacter t (classOfRecord R),⟨classOfRecord R,rfl⟩⟩ :
 25577        CharacterImage U t)
 25578      ∃ cosmological : ℝ, ∀ x ∈ U,
 25579        geometricEinsteinTensor (recordMetric D) (metricInverse (recordMetric D))
 25580          (leviCivitaField (recordMetric D) (metricInverse (recordMetric D))) x +
 25581          cosmological • recordMetric D x = (2*Real.pi/eta) • recordSource D x := by
 25582    dsimp only
 25583    obtain ⟨hg,hT⟩ := character_reconstructs_metric_and_source t ht R
 25584    have hE := geometric_einstein_congr_on hU _ _ hg
 25585    obtain ⟨c,hc⟩ := unified_einstein_from_area U hU hconn R screens eta heta hd harea
 25586    refine ⟨c, ?_⟩
 25587    intro x hx
 25588    rw [hE hx,hg hx,hT hx]
 25589    exact hc x hx
 25590  
 25591  #print axioms RecordComponent
 25592  #print axioms RationalProbe
 25593  #print axioms recordValue
 25594  #print axioms recordsEquivalent
 25595  #print axioms records_equivalent_iff
 25596  #print axioms record_value_continuous
 25597  #print axioms dense_observations_complete
 25598  #print axioms real_eq_of_rational_cuts
 25599  #print axioms recordBits
 25600  #print axioms record_bit_at_probe
 25601  #print axioms record_bits_characterize_configuration
 25602  #print axioms recordSetoid
 25603  #print axioms GravitationalClass
 25604  #print axioms classOfRecord
 25605  #print axioms record_class_equality
 25606  #print axioms atlasRecord
 25607  #print axioms class_of_atlas_record
 25608  #print axioms selectedRecord
 25609  #print axioms selected_record_class
 25610  #print axioms selected_record_equivalent
 25611  #print axioms selected_record_idempotent
 25612  #print axioms recordCharacter
 25613  #print axioms record_character_same_iff
 25614  #print axioms record_character_is_actual_series
 25615  #print axioms selection_preserves_character
 25616  #print axioms gravitationalIALD
 25617  #print axioms gravitational_name_characterizes_image
 25618  #print axioms gravitational_name_verifies_iterations
 25619  #print axioms classCharacter
 25620  #print axioms class_character_injective
 25621  #print axioms CharacterImage
 25622  #print axioms decodeCharacter
 25623  #print axioms character_decoder_sound
 25624  #print axioms character_decoder_returns_class
 25625  #print axioms reconstructedRecord
 25626  #print axioms equivalent_records_reconstruct_fields
 25627  #print axioms character_reconstructs_record_class
 25628  #print axioms character_reconstructs_metric_and_source
 25629  #print axioms equivalent_records_same_prepared_weights
 25630  #print axioms metric_levi_civita_congr_on
 25631  #print axioms coordinate_ricci_congr_on
 25632  #print axioms geometric_einstein_congr_on
 25633  #print axioms character_reconstructs_einstein_from_area
 25634  end
 25635  end ChatgptAudit.SelectedAtlas
 25636  ''',
 25637      "TGLExt/FiniteCurvatureAlgebra.lean":
 25638  r'''-- ---------------------------------------------------------------------
 25639  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 25640  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 25641  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 25642  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 25643  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 25644  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 25645  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 25646  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 25647  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 25648  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 25649  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 25650  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 25651  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 25652  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 25653  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 25654  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 25655  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 25656  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 25657  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 25658  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 25659  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 25660  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 25661  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 25662  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 25663  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 25664  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 25665  -- ---------------------------------------------------------------------
 25666  import TGLExt.FiniteLeviCivita
 25667  
 25668  set_option autoImplicit false
 25669  set_option maxHeartbeats 1400000
 25670  namespace ChatgptAudit.FiniteCurvatureAlgebra
 25671  open Matrix TGLExt ChatgptAudit.FiniteLeviCivita
 25672  noncomputable section
 25673  
 25674  def coordinateConnectionJet (J : Tensor4) (Gamma : ConnectionMatrix4)
 25675      (i : Fin 4) : Tensor4 := ∑ a : Fin 4, J a i • Gamma a
 25676  
 25677  def coordinateConnectionDerivative (J : Tensor4) (H Gamma : ConnectionMatrix4)
 25678      (dGamma : ConnectionDerivative4) (i j : Fin 4) : Tensor4 :=
 25679    (∑ a : Fin 4, H i a j • Gamma a) +
 25680      ∑ a : Fin 4, ∑ b : Fin 4, (J a j * J b i) • dGamma b a
 25681  
 25682  def gaugeConnectionJet (J D : Tensor4) (A H : ConnectionMatrix4)
 25683      (i : Fin 4) : Tensor4 := D*(A i*J+H i)
 25684  
 25685  def gaugeConnectionDerivative (J D : Tensor4) (A H : ConnectionMatrix4)
 25686      (dA dH : ConnectionDerivative4) (i j : Fin 4) : Tensor4 :=
 25687    (-D*H i*D)*(A j*J+H j) + D*(dA i j*J+A j*H i+dH i j)
 25688  
 25689  def pulledCurvatureJet (J : Tensor4) (R : Fin 4 → Fin 4 → Tensor4)
 25690      (i j : Fin 4) : Tensor4 :=
 25691    ∑ a : Fin 4, ∑ b : Fin 4, (J a i * J b j) • R a b
 25692  
 25693  theorem swapped_weighted_sum (J : Tensor4) (F : Fin 4 → Fin 4 → Tensor4)
 25694      (i j : Fin 4) :
 25695      (∑ a : Fin 4, ∑ b : Fin 4, (J a j*J b i) • F b a) =
 25696        ∑ a : Fin 4, ∑ b : Fin 4, (J a i*J b j) • F a b := by
 25697    rw [Finset.sum_comm]
 25698    apply Finset.sum_congr rfl
 25699    intro a _
 25700    apply Finset.sum_congr rfl
 25701    intro b _
 25702    rw [mul_comm]
 25703  
 25704  theorem coordinate_connection_product (J : Tensor4) (Gamma : ConnectionMatrix4)
 25705      (i j : Fin 4) :
 25706      coordinateConnectionJet J Gamma i * coordinateConnectionJet J Gamma j =
 25707        ∑ a : Fin 4, ∑ b : Fin 4, (J a i*J b j) • (Gamma a*Gamma b) := by
 25708    simp only [coordinateConnectionJet,Matrix.sum_mul,Matrix.mul_sum,
 25709      Matrix.smul_mul,Matrix.mul_smul,Finset.smul_sum,smul_smul]
 25710    rw [Finset.sum_comm]
 25711    apply Finset.sum_congr rfl
 25712    intro a _
 25713    apply Finset.sum_congr rfl
 25714    intro b _
 25715    rw [mul_comm]
 25716  
 25717  theorem coordinate_curvature_jet_pullback (J : Tensor4) (H Gamma : ConnectionMatrix4)
 25718      (dGamma : ConnectionDerivative4) (hH : ∀ i a j, H i a j = H j a i)
 25719      (i j : Fin 4) :
 25720      connectionCurvatureJet (coordinateConnectionJet J Gamma)
 25721        (coordinateConnectionDerivative J H Gamma dGamma) i j =
 25722        pulledCurvatureJet J (connectionCurvatureJet Gamma dGamma) i j := by
 25723    have hswap :
 25724        (∑ a : Fin 4, ∑ b : Fin 4, (J a j*J b i) • (Gamma a*Gamma b)) =
 25725          ∑ a : Fin 4, ∑ b : Fin 4, (J a i*J b j) • (Gamma b*Gamma a) :=
 25726      swapped_weighted_sum J (fun a b => Gamma b*Gamma a) i j
 25727    unfold connectionCurvatureJet
 25728    rw [coordinate_connection_product J Gamma i j,coordinate_connection_product J Gamma j i]
 25729    unfold coordinateConnectionDerivative
 25730    simp_rw [hH i]
 25731    rw [swapped_weighted_sum J dGamma i j,hswap]
 25732    simp only [pulledCurvatureJet,smul_add,smul_sub,
 25733      Finset.sum_add_distrib,Finset.sum_sub_distrib]
 25734    abel
 25735  
 25736  theorem gauge_curvature_jet_identity (J D : Tensor4) (A H : ConnectionMatrix4)
 25737      (dA dH : ConnectionDerivative4) (hJD : J*D = 1)
 25738      (hH : ∀ i j, dH i j = dH j i) (i j : Fin 4) :
 25739      connectionCurvatureJet (gaugeConnectionJet J D A H)
 25740        (gaugeConnectionDerivative J D A H dA dH) i j =
 25741        D*connectionCurvatureJet A dA i j*J := by
 25742    have hc (X : Tensor4) : J*(D*X) = X := by rw [← Matrix.mul_assoc,hJD,one_mul]
 25743    unfold connectionCurvatureJet gaugeConnectionJet gaugeConnectionDerivative
 25744    rw [hH i j]
 25745    noncomm_ring [hc]
 25746  
 25747  theorem finite_curvature_jet_identity (J D : Tensor4) (H Gamma : ConnectionMatrix4)
 25748      (dGamma dH : ConnectionDerivative4) (hJD : J*D = 1)
 25749      (hH : ∀ i a j, H i a j = H j a i)
 25750      (hdH : ∀ i j, dH i j = dH j i) (i j : Fin 4) :
 25751      connectionCurvatureJet
 25752        (gaugeConnectionJet J D (coordinateConnectionJet J Gamma) H)
 25753        (gaugeConnectionDerivative J D (coordinateConnectionJet J Gamma) H
 25754          (coordinateConnectionDerivative J H Gamma dGamma) dH) i j =
 25755        D*pulledCurvatureJet J (connectionCurvatureJet Gamma dGamma) i j*J := by
 25756    rw [gauge_curvature_jet_identity J D _ H _ dH hJD hdH i j,
 25757      coordinate_curvature_jet_pullback J H Gamma dGamma hH i j]
 25758  
 25759  #print axioms coordinateConnectionJet
 25760  #print axioms coordinateConnectionDerivative
 25761  #print axioms gaugeConnectionJet
 25762  #print axioms gaugeConnectionDerivative
 25763  #print axioms pulledCurvatureJet
 25764  #print axioms swapped_weighted_sum
 25765  #print axioms coordinate_connection_product
 25766  #print axioms coordinate_curvature_jet_pullback
 25767  #print axioms gauge_curvature_jet_identity
 25768  #print axioms finite_curvature_jet_identity
 25769  end
 25770  end ChatgptAudit.FiniteCurvatureAlgebra
 25771  ''',
 25772      "TGLExt/TopologicalAtlasGluing.lean":
 25773  r'''-- ---------------------------------------------------------------------
 25774  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 25775  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 25776  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 25777  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 25778  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 25779  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 25780  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 25781  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 25782  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 25783  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 25784  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 25785  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 25786  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 25787  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 25788  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 25789  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 25790  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 25791  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 25792  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 25793  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 25794  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 25795  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 25796  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 25797  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 25798  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 25799  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 25800  -- ---------------------------------------------------------------------
 25801  import TGLExt.GravitationalChartGluing
 25802  import Mathlib.Topology.Connected.Basic
 25803  
 25804  set_option autoImplicit false
 25805  set_option maxHeartbeats 600000
 25806  namespace ChatgptAudit.TopologicalGluing
 25807  open Set TGLExt ChatgptAudit.ChartGluing
 25808    ChatgptAudit.JointCovariance ChatgptAudit.GravitationalRecord
 25809  noncomputable section
 25810  
 25811  /-- In a connected covered space, overlap chains are a conclusion. No graph
 25812  connectivity hypothesis is supplied. Empty charts are excluded explicitly. -/
 25813  theorem open_cover_overlap_chains {X ι : Type} [TopologicalSpace X] [PreconnectedSpace X]
 25814      (S : ι → Set X) (hopen : ∀ i, IsOpen (S i))
 25815      (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
 25816      (edge : ι → ι → Prop)
 25817      (hmeet : ∀ i j x, x ∈ S i → x ∈ S j → edge i j)
 25818      (anchor target : ι) : Relation.EqvGen edge anchor target := by
 25819    classical
 25820    let reachable : Set X := ⋃ i, ⋃ (_ : Relation.EqvGen edge anchor i), S i
 25821    let other : Set X := ⋃ i, ⋃ (_ : ¬ Relation.EqvGen edge anchor i), S i
 25822    have hrOpen : IsOpen reachable := isOpen_iUnion fun i => isOpen_iUnion fun _ => hopen i
 25823    have hoOpen : IsOpen other := isOpen_iUnion fun i => isOpen_iUnion fun _ => hopen i
 25824    have hd : Disjoint reachable other := by
 25825      apply Set.disjoint_left.mpr
 25826      intro x hr ho
 25827      rcases Set.mem_iUnion.mp hr with ⟨i, hi⟩
 25828      rcases Set.mem_iUnion.mp hi with ⟨hi, hxi⟩
 25829      rcases Set.mem_iUnion.mp ho with ⟨j, hj⟩
 25830      rcases Set.mem_iUnion.mp hj with ⟨hj, hxj⟩
 25831      exact hj (Relation.EqvGen.trans _ _ _ hi (Relation.EqvGen.rel _ _ (hmeet i j x hxi hxj)))
 25832    have hc : (Set.univ : Set X) ⊆ reachable ∪ other := by
 25833      intro x _
 25834      rcases hcover x with ⟨i, hi⟩
 25835      by_cases hr : Relation.EqvGen edge anchor i
 25836      · exact Or.inl (Set.mem_iUnion.mpr ⟨i, Set.mem_iUnion.mpr ⟨hr, hi⟩⟩)
 25837      · exact Or.inr (Set.mem_iUnion.mpr ⟨i, Set.mem_iUnion.mpr ⟨hr, hi⟩⟩)
 25838    have hanchor : ((Set.univ : Set X) ∩ reachable).Nonempty := by
 25839      rcases hne anchor with ⟨x, hx⟩
 25840      exact ⟨x, Set.mem_univ _, Set.mem_iUnion.mpr
 25841        ⟨anchor, Set.mem_iUnion.mpr ⟨Relation.EqvGen.refl anchor, hx⟩⟩⟩
 25842    have hall : (Set.univ : Set X) ⊆ reachable :=
 25843      isPreconnected_univ.subset_left_of_subset_union hrOpen hoOpen hd hc hanchor
 25844    rcases hne target with ⟨x, hx⟩
 25845    rcases Set.mem_iUnion.mp (hall (Set.mem_univ x)) with ⟨i, hi⟩
 25846    rcases Set.mem_iUnion.mp hi with ⟨hi, hxi⟩
 25847    exact Relation.EqvGen.trans _ _ _ hi (Relation.EqvGen.rel _ _ (hmeet i target x hxi hx))
 25848  
 25849  /-- The chart maps are actual homeomorphisms of open domains. The three tensor
 25850  transformation laws remain explicit; the geometric one is the naturality obligation. -/
 25851  theorem connected_chart_cover_einstein {X ι : Type}
 25852      [TopologicalSpace X] [PreconnectedSpace X]
 25853      (eta : ℝ) (heta : eta ≠ 0) (C : ι → AreaChart eta) (anchor : ι)
 25854      (S : ι → Set X) (hopen : ∀ i, IsOpen (S i))
 25855      (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
 25856      (chart : ∀ i, S i ≃ₜ (C i).domain)
 25857      (hmatch : ∀ i j p (hi : p ∈ S i) (hj : p ∈ S j), ∃ F : Tensor4,
 25858        F.det ≠ 0 ∧
 25859        recordMetric (C j).record (chart j ⟨p, hj⟩) =
 25860          frameMetric F (recordMetric (C i).record (chart i ⟨p, hi⟩)) ∧
 25861        recordSource (C j).record (chart j ⟨p, hj⟩) =
 25862          frameMetric F (recordSource (C i).record (chart i ⟨p, hi⟩)) ∧
 25863        recordEinstein (C j).record (chart j ⟨p, hj⟩) =
 25864          frameMetric F (recordEinstein (C i).record (chart i ⟨p, hi⟩))) :
 25865      ∃! a : ℝ, ∀ i x, x ∈ (C i).domain →
 25866        recordEinstein (C i).record x + a • recordMetric (C i).record x =
 25867          (2*Real.pi/eta) • recordSource (C i).record x := by
 25868    have hstep : ∀ i j p, p ∈ S i → p ∈ S j →
 25869        RecordOverlap (fun i => (C i).domain) (fun i => (C i).record) i j := by
 25870      intro i j p hi hj
 25871      rcases hmatch i j p hi hj with ⟨F, hF, hg, hT, hE⟩
 25872      exact ⟨chart i ⟨p, hi⟩, (chart i ⟨p, hi⟩).property,
 25873        chart j ⟨p, hj⟩, (chart j ⟨p, hj⟩).property, F, hF, hg, hT, hE⟩
 25874    have hc : ∀ i, Relation.EqvGen
 25875        (RecordOverlap (fun i => (C i).domain) (fun i => (C i).record)) anchor i :=
 25876      fun i => open_cover_overlap_chains S hopen hcover hne _ hstep anchor i
 25877    have hd : ∃ i, (C i).domain.Nonempty := by
 25878      rcases hne anchor with ⟨p, hp⟩
 25879      exact ⟨anchor, chart anchor ⟨p, hp⟩, (chart anchor ⟨p, hp⟩).property⟩
 25880    exact area_atlas_unique_global_einstein eta heta C anchor hd hc
 25881  
 25882  #print axioms open_cover_overlap_chains
 25883  #print axioms connected_chart_cover_einstein
 25884  end
 25885  end ChatgptAudit.TopologicalGluing
 25886  ''',
 25887      "TGLExt/FiniteCoordinateCurvature.lean":
 25888  r'''-- ---------------------------------------------------------------------
 25889  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 25890  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 25891  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 25892  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 25893  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 25894  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 25895  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 25896  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 25897  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 25898  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 25899  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 25900  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 25901  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 25902  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 25903  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 25904  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 25905  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 25906  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 25907  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 25908  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 25909  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 25910  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 25911  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 25912  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 25913  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 25914  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 25915  -- ---------------------------------------------------------------------
 25916  import TGLExt.FiniteCurvatureAlgebra
 25917  
 25918  set_option autoImplicit false
 25919  set_option maxHeartbeats 1600000
 25920  namespace ChatgptAudit.FiniteCoordinateCurvature
 25921  open Matrix Filter Topology Set TGLExt ChatgptAudit.FiniteCoordinates
 25922    ChatgptAudit.FiniteLeviCivita ChatgptAudit.FiniteCurvatureAlgebra
 25923    ChatgptAudit.GeneralMetric ChatgptAudit.MetricLie
 25924  open scoped ContDiff Matrix.Norms.Elementwise
 25925  noncomputable section
 25926  variable {U W : Set Coordinate4}
 25927  
 25928  def coordinateConnection (C : SmoothCoordinateChange U W) (Gamma : ConnectionField4) :
 25929      ConnectionField4 :=
 25930    fun x => coordinateConnectionJet (changeJacobian C x) (Gamma (C.forward x))
 25931  
 25932  theorem inverse_change_jacobian_jet (C : SmoothCoordinateChange U W)
 25933      (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
 25934      tensorFieldJet (inverseChangeJacobian C) x i =
 25935        -inverseChangeJacobian C x * tensorFieldJet (changeJacobian C) x i *
 25936          inverseChangeJacobian C x := by
 25937    have hdiff (A : TensorField4) (hA : SmoothMatrixOn U A) :=
 25938      smooth_matrix_differentiableAt U C.source_open A hA x hx
 25939    have he : EqOn (fun y => inverseChangeJacobian C y * changeJacobian C y)
 25940        (fun _ => (1 : Tensor4)) U :=
 25941      fun y hy => inverse_jacobian_mul_jacobian C y hy
 25942    have hd := congrFun (tensorFieldJet_congr_on U C.source_open _ _ he x hx) i
 25943    have hz : tensorFieldJet (fun _ : Coordinate4 => (1 : Tensor4)) x i = 0 := by
 25944      ext a b
 25945      simp [tensorFieldJet,coordinatePartial]
 25946    rw [tensorFieldJet_mul _ _ x (hdiff _ (inverse_change_jacobian_smooth C))
 25947      (hdiff _ (change_jacobian_smooth C)) i,hz] at hd
 25948    have hh := congrArg (fun M : Tensor4 => M * inverseChangeJacobian C x) hd
 25949    have hc (X : Tensor4) : X * changeJacobian C x * inverseChangeJacobian C x = X := by
 25950      rw [Matrix.mul_assoc,jacobian_mul_inverse_jacobian C x hx,mul_one]
 25951    have heq : tensorFieldJet (inverseChangeJacobian C) x i +
 25952        inverseChangeJacobian C x * tensorFieldJet (changeJacobian C) x i *
 25953          inverseChangeJacobian C x = 0 := by
 25954      simpa only [Matrix.add_mul,hc,zero_mul] using hh
 25955    calc
 25956      _ = -(inverseChangeJacobian C x * tensorFieldJet (changeJacobian C) x i *
 25957        inverseChangeJacobian C x) := eq_neg_of_add_eq_zero_left heq
 25958      _ = _ := by simp only [neg_mul]
 25959  
 25960  theorem coordinate_connection_smooth (C : SmoothCoordinateChange U W)
 25961      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma) :
 25962      SmoothConnectionOn U (coordinateConnection C Gamma) := by
 25963    intro i a b
 25964    change ContDiffOn ℝ ∞
 25965      (fun y => ∑ k : Fin 4, changeJacobian C y k i * Gamma (C.forward y) k a b) U
 25966    exact ContDiffOn.sum (fun k _ =>
 25967      (change_jacobian_smooth C k i).mul (matrix_composition_smooth C
 25968        (fun y => Gamma y k) (hGamma k) a b))
 25969  
 25970  theorem coordinate_connection_first_jet (C : SmoothCoordinateChange U W)
 25971      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma)
 25972      (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
 25973      connectionFirstJet (coordinateConnection C Gamma) x i j =
 25974        coordinateConnectionDerivative (changeJacobian C x)
 25975          (tensorFieldJet (changeJacobian C) x) (Gamma (C.forward x))
 25976          (connectionFirstJet Gamma (C.forward x)) i j := by
 25977    have hcomp (a : Fin 4) := matrix_composition_smooth C
 25978      (fun y => Gamma y a) (hGamma a)
 25979    have hterm (a : Fin 4) :
 25980        SmoothMatrixOn U (fun y => changeJacobian C y a j • Gamma (C.forward y) a) := by
 25981      intro b c
 25982      exact (change_jacobian_smooth C a j).mul (hcomp a b c)
 25983    change tensorFieldJet
 25984      (fun y => ∑ a : Fin 4, changeJacobian C y a j • Gamma (C.forward y) a) x i = _
 25985    rw [tensor_jet_sum U C.source_open _ hterm x hx i]
 25986    have he (a : Fin 4) :
 25987        tensorFieldJet (fun y => changeJacobian C y a j • Gamma (C.forward y) a) x i =
 25988          tensorFieldJet (changeJacobian C) x i a j • Gamma (C.forward x) a +
 25989            ∑ b : Fin 4, (changeJacobian C x a j * changeJacobian C x b i) •
 25990              connectionFirstJet Gamma (C.forward x) b a := by
 25991      rw [tensor_jet_scalar_product U C.source_open _ _
 25992        (change_jacobian_smooth C a j) (hcomp a) x hx i,
 25993        tensor_jet_composition C (fun y => Gamma y a) (hGamma a) x hx i]
 25994      simp only [Finset.smul_sum,smul_smul]
 25995      rfl
 25996    simp_rw [he]
 25997    rw [Finset.sum_add_distrib]
 25998    rfl
 25999  
 26000  theorem pullback_connection_smooth (C : SmoothCoordinateChange U W)
 26001      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma) :
 26002      SmoothConnectionOn U (pullbackConnection C Gamma) := by
 26003    intro i
 26004    exact SmoothMatrixOn.mul U _ _ (inverse_change_jacobian_smooth C)
 26005      (SmoothMatrixOn.add U _ _
 26006        (SmoothMatrixOn.mul U _ _ (coordinate_connection_smooth C Gamma hGamma i)
 26007          (change_jacobian_smooth C))
 26008        (tensorFieldJet_smooth U C.source_open _ (change_jacobian_smooth C) i))
 26009  
 26010  theorem pullback_connection_first_jet (C : SmoothCoordinateChange U W)
 26011      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma)
 26012      (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
 26013      connectionFirstJet (pullbackConnection C Gamma) x i j =
 26014        gaugeConnectionDerivative (changeJacobian C x) (inverseChangeJacobian C x)
 26015          (coordinateConnection C Gamma x) (tensorFieldJet (changeJacobian C) x)
 26016          (connectionFirstJet (coordinateConnection C Gamma) x)
 26017          (connectionFirstJet (fun y => tensorFieldJet (changeJacobian C) y) x) i j := by
 26018    have hJ := change_jacobian_smooth C
 26019    have hD := inverse_change_jacobian_smooth C
 26020    have hA := coordinate_connection_smooth C Gamma hGamma j
 26021    have hH := tensorFieldJet_smooth U C.source_open _ hJ j
 26022    have hAJ := SmoothMatrixOn.mul U _ _ hA hJ
 26023    have hdiff (A : TensorField4) (h : SmoothMatrixOn U A) :=
 26024      smooth_matrix_differentiableAt U C.source_open A h x hx
 26025    change tensorFieldJet (fun y =>
 26026      inverseChangeJacobian C y *
 26027        (coordinateConnection C Gamma y j * changeJacobian C y +
 26028          tensorFieldJet (changeJacobian C) y j)) x i = _
 26029    rw [tensorFieldJet_mul _ _ x (hdiff _ hD)
 26030      (hdiff _ (SmoothMatrixOn.add U _ _ hAJ hH)) i]
 26031    rw [tensorFieldJet_add _ _ x (hdiff _ hAJ) (hdiff _ hH)]
 26032    simp only [Pi.add_apply]
 26033    rw [tensorFieldJet_mul _ _ x (hdiff _ hA) (hdiff _ hJ) i,
 26034      inverse_change_jacobian_jet C x hx i]
 26035    rfl
 26036  
 26037  theorem coordinate_curvature_finite_transformation (C : SmoothCoordinateChange U W)
 26038      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma)
 26039      (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
 26040      coordinateCurvature (pullbackConnection C Gamma) x i j =
 26041        inverseChangeJacobian C x *
 26042          pulledCurvatureJet (changeJacobian C x) (coordinateCurvature Gamma (C.forward x)) i j *
 26043            changeJacobian C x := by
 26044    have heA : connectionFirstJet (coordinateConnection C Gamma) x =
 26045        coordinateConnectionDerivative (changeJacobian C x)
 26046          (tensorFieldJet (changeJacobian C) x) (Gamma (C.forward x))
 26047          (connectionFirstJet Gamma (C.forward x)) := by
 26048      funext a b
 26049      exact coordinate_connection_first_jet C Gamma hGamma x hx a b
 26050    have heG : connectionFirstJet (pullbackConnection C Gamma) x =
 26051        gaugeConnectionDerivative (changeJacobian C x) (inverseChangeJacobian C x)
 26052          (coordinateConnection C Gamma x) (tensorFieldJet (changeJacobian C) x)
 26053          (connectionFirstJet (coordinateConnection C Gamma) x)
 26054          (connectionFirstJet (fun y => tensorFieldJet (changeJacobian C) y) x) := by
 26055      funext a b
 26056      exact pullback_connection_first_jet C Gamma hGamma x hx a b
 26057    have hh (a b : Fin 4) :
 26058        connectionFirstJet (fun y => tensorFieldJet (changeJacobian C) y) x a b =
 26059          connectionFirstJet (fun y => tensorFieldJet (changeJacobian C) y) x b a :=
 26060      tensorFieldJet_commute U C.source_open _ (change_jacobian_smooth C) x hx a b
 26061    unfold coordinateCurvature
 26062    rw [heG,heA]
 26063    exact finite_curvature_jet_identity _ _ _ _ _ _
 26064      (jacobian_mul_inverse_jacobian C x hx)
 26065      (change_jacobian_hessian_symmetry C x hx) hh i j
 26066  
 26067  #print axioms coordinateConnection
 26068  #print axioms inverse_change_jacobian_jet
 26069  #print axioms coordinate_connection_smooth
 26070  #print axioms coordinate_connection_first_jet
 26071  #print axioms pullback_connection_smooth
 26072  #print axioms pullback_connection_first_jet
 26073  #print axioms coordinate_curvature_finite_transformation
 26074  end
 26075  end ChatgptAudit.FiniteCoordinateCurvature
 26076  ''',
 26077      "TGLExt/SelectedAtlasGluing.lean":
 26078  r'''-- ---------------------------------------------------------------------
 26079  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26080  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26081  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26082  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26083  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26084  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26085  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26086  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26087  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26088  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26089  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26090  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26091  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26092  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26093  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26094  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26095  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26096  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26097  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26098  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26099  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26100  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26101  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26102  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26103  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26104  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26105  -- ---------------------------------------------------------------------
 26106  import TGLExt.TopologicalAtlasGluing
 26107  import TGLExt.SelectedGravitationalAtlas
 26108  
 26109  set_option autoImplicit false
 26110  set_option maxHeartbeats 600000
 26111  namespace ChatgptAudit.SelectedAtlasGluing
 26112  open Set TGLExt ChatgptAudit.ChartGluing ChatgptAudit.TopologicalGluing
 26113    ChatgptAudit.SelectedAtlas ChatgptAudit.GravitationalRecord
 26114    ChatgptAudit.JointCovariance
 26115  noncomputable section
 26116  
 26117  def decodedFromCharacter {U : Set Coordinate4} [Nonempty U] (t : ℝ)
 26118      (R : GravitationalResponseRecord U) : GravitationalResponseRecord U :=
 26119    reconstructedRecord (⟨classCharacter t (classOfRecord R),
 26120      ⟨classOfRecord R, rfl⟩⟩ : CharacterImage U t)
 26121  
 26122  theorem selected_equation_iff {U : Set Coordinate4} [Nonempty U]
 26123      (hU : IsOpen U) (t : ℝ) (ht : t ≠ 0) (R : GravitationalResponseRecord U)
 26124      (a k : ℝ) (x : Coordinate4) (hx : x ∈ U) :
 26125      (recordEinstein (decodedFromCharacter t R) x +
 26126        a • recordMetric (decodedFromCharacter t R) x =
 26127        k • recordSource (decodedFromCharacter t R) x) ↔
 26128      (recordEinstein R x + a • recordMetric R x = k • recordSource R x) := by
 26129    have hf := character_reconstructs_metric_and_source t ht R
 26130    change EqOn (recordMetric (decodedFromCharacter t R)) (recordMetric R) U ∧
 26131      EqOn (recordSource (decodedFromCharacter t R)) (recordSource R) U at hf
 26132    have he := geometric_einstein_congr_on hU _ _ hf.1
 26133    change EqOn (recordEinstein (decodedFromCharacter t R)) (recordEinstein R) U at he
 26134    rw [he hx, hf.1 hx, hf.2 hx]
 26135  
 26136  /-- The exact character of each chart reconstructs the same global equations.
 26137  The area/conservation laws are required only on the original records. -/
 26138  theorem selected_connected_atlas_einstein {X ι : Type}
 26139      [TopologicalSpace X] [PreconnectedSpace X]
 26140      (eta : ℝ) (heta : eta ≠ 0) (C : ι → AreaChart eta)
 26141      [∀ i, Nonempty (C i).domain]
 26142      (t : ℝ) (ht : t ≠ 0) (anchor : ι)
 26143      (S : ι → Set X) (hopen : ∀ i, IsOpen (S i))
 26144      (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
 26145      (chart : ∀ i, S i ≃ₜ (C i).domain)
 26146      (hmatch : ∀ i j p (hi : p ∈ S i) (hj : p ∈ S j), ∃ F : Tensor4,
 26147        F.det ≠ 0 ∧
 26148        recordMetric (C j).record (chart j ⟨p, hj⟩) =
 26149          frameMetric F (recordMetric (C i).record (chart i ⟨p, hi⟩)) ∧
 26150        recordSource (C j).record (chart j ⟨p, hj⟩) =
 26151          frameMetric F (recordSource (C i).record (chart i ⟨p, hi⟩)) ∧
 26152        recordEinstein (C j).record (chart j ⟨p, hj⟩) =
 26153          frameMetric F (recordEinstein (C i).record (chart i ⟨p, hi⟩))) :
 26154      ∃! a : ℝ, ∀ i x, x ∈ (C i).domain →
 26155        recordEinstein (decodedFromCharacter t (C i).record) x +
 26156          a • recordMetric (decodedFromCharacter t (C i).record) x =
 26157          (2*Real.pi/eta) • recordSource (decodedFromCharacter t (C i).record) x := by
 26158    obtain ⟨a, ha, hu⟩ := connected_chart_cover_einstein eta heta C anchor
 26159      S hopen hcover hne chart hmatch
 26160    have he (b : ℝ) :
 26161        (∀ i x, x ∈ (C i).domain →
 26162          recordEinstein (decodedFromCharacter t (C i).record) x +
 26163            b • recordMetric (decodedFromCharacter t (C i).record) x =
 26164            (2*Real.pi/eta) • recordSource (decodedFromCharacter t (C i).record) x) ↔
 26165        (∀ i x, x ∈ (C i).domain →
 26166          recordEinstein (C i).record x + b • recordMetric (C i).record x =
 26167            (2*Real.pi/eta) • recordSource (C i).record x) := by
 26168      constructor <;> intro hb i x hx
 26169      · exact (selected_equation_iff (C i).open_domain t ht (C i).record
 26170          b (2*Real.pi/eta) x hx).mp (hb i x hx)
 26171      · exact (selected_equation_iff (C i).open_domain t ht (C i).record
 26172          b (2*Real.pi/eta) x hx).mpr (hb i x hx)
 26173    exact ⟨a, (he a).mpr ha, fun b hb => hu b ((he b).mp hb)⟩
 26174  
 26175  #print axioms decodedFromCharacter
 26176  #print axioms selected_equation_iff
 26177  #print axioms selected_connected_atlas_einstein
 26178  end
 26179  end ChatgptAudit.SelectedAtlasGluing
 26180  ''',
 26181      "TGLExt/FiniteRicciContraction.lean":
 26182  r'''-- ---------------------------------------------------------------------
 26183  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26184  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26185  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26186  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26187  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26188  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26189  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26190  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26191  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26192  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26193  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26194  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26195  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26196  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26197  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26198  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26199  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26200  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26201  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26202  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26203  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26204  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26205  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26206  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26207  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26208  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26209  -- ---------------------------------------------------------------------
 26210  import TGLExt.FiniteCoordinateCurvature
 26211  
 26212  set_option autoImplicit false
 26213  set_option maxHeartbeats 1600000
 26214  namespace ChatgptAudit.FiniteRicciContraction
 26215  open Matrix TGLExt ChatgptAudit.FiniteCurvatureAlgebra
 26216  noncomputable section
 26217  
 26218  theorem weighted_diagonal_contraction (J D : Tensor4) (B : Fin 4 → Tensor4)
 26219      (hJD : J*D = 1) (b : Fin 4) :
 26220      (∑ a : Fin 4, (D*(∑ p : Fin 4, J p a • B p)) a b) =
 26221        ∑ p : Fin 4, B p p b := by
 26222    let M : Tensor4 := fun l p => B p l b
 26223    have he :
 26224        (∑ a : Fin 4, (D*(∑ p : Fin 4, J p a • B p)) a b) =
 26225          Matrix.trace (D*M*J) := by
 26226      change (∑ a : Fin 4, _) = ∑ a : Fin 4, (D*M*J) a a
 26227      apply Finset.sum_congr rfl
 26228      intro a _
 26229      simp only [Matrix.mul_apply,Matrix.sum_apply,Matrix.smul_apply,smul_eq_mul,
 26230        Finset.mul_sum,Finset.sum_mul]
 26231      rw [Finset.sum_comm]
 26232      apply Finset.sum_congr rfl
 26233      intro p _
 26234      apply Finset.sum_congr rfl
 26235      intro l _
 26236      dsimp [M]
 26237      ring
 26238    rw [he,Matrix.trace_mul_comm (D*M) J,← Matrix.mul_assoc,hJD,one_mul]
 26239    rfl
 26240  
 26241  theorem finite_ricci_contraction (J D : Tensor4) (R : Fin 4 → Fin 4 → Tensor4)
 26242      (hJD : J*D = 1) :
 26243      Matrix.of (fun b j => ∑ a : Fin 4, (D*pulledCurvatureJet J R a j*J) a b) =
 26244        Jᵀ * Matrix.of (fun b j => ∑ a : Fin 4, R a j a b) * J := by
 26245    apply Matrix.ext
 26246    intro b j
 26247    change (∑ a : Fin 4, (D*pulledCurvatureJet J R a j*J) a b) =
 26248      (Jᵀ * Matrix.of (fun b j => ∑ a : Fin 4, R a j a b) * J) b j
 26249    have he (a : Fin 4) :
 26250        D*pulledCurvatureJet J R a j*J =
 26251          D*(∑ p : Fin 4, J p a • ((∑ q : Fin 4, J q j • R p q)*J)) := by
 26252      rw [Matrix.mul_assoc]
 26253      congr 1
 26254      simp only [pulledCurvatureJet,Matrix.sum_mul,Matrix.smul_mul,
 26255        Finset.smul_sum,smul_smul]
 26256    simp_rw [he]
 26257    rw [weighted_diagonal_contraction J D _ hJD b]
 26258    simp only [Matrix.mul_apply,Matrix.sum_apply,Matrix.smul_apply,smul_eq_mul,
 26259      Matrix.transpose_apply,Matrix.of_apply,Finset.sum_mul,Finset.mul_sum]
 26260    calc
 26261      (∑ p : Fin 4, ∑ r : Fin 4, ∑ q : Fin 4, (J q j * R p q p r) * J r b) =
 26262          ∑ r : Fin 4, ∑ q : Fin 4, ∑ p : Fin 4, (J q j * R p q p r) * J r b := by
 26263        rw [Finset.sum_comm]
 26264        apply Finset.sum_congr rfl
 26265        intro r _
 26266        rw [Finset.sum_comm]
 26267      _ = ∑ q : Fin 4, ∑ r : Fin 4, ∑ p : Fin 4,
 26268          (J r b * R p q p r) * J q j := by
 26269        rw [Finset.sum_comm]
 26270        apply Finset.sum_congr rfl
 26271        intro q _
 26272        apply Finset.sum_congr rfl
 26273        intro r _
 26274        apply Finset.sum_congr rfl
 26275        intro p _
 26276        ring
 26277  
 26278  theorem finite_scalar_contraction (J D gi R : Tensor4)
 26279      (hJD : J*D = 1) (hs : giᵀ = gi) :
 26280      (∑ i : Fin 4, ∑ j : Fin 4, (D*gi*Dᵀ) i j * (Jᵀ*R*J) i j) =
 26281        ∑ i : Fin 4, ∑ j : Fin 4, gi i j * R i j := by
 26282    have ht : Dᵀ*Jᵀ = 1 := by rw [← Matrix.transpose_mul,hJD,Matrix.transpose_one]
 26283    have hd : (D*gi*Dᵀ)ᵀ = D*gi*Dᵀ := by
 26284      simp only [Matrix.transpose_mul,Matrix.transpose_transpose,hs,Matrix.mul_assoc]
 26285    rw [matrix_contraction_eq_trace _ _ hd,matrix_contraction_eq_trace _ _ hs]
 26286    have hm : (D*gi*Dᵀ)*(Jᵀ*R*J) = (D*(gi*R))*J := by
 26287      calc
 26288        _ = D*gi*(Dᵀ*Jᵀ)*R*J := by noncomm_ring
 26289        _ = _ := by rw [ht]; noncomm_ring
 26290    rw [hm,Matrix.trace_mul_comm _ J,← Matrix.mul_assoc,hJD,one_mul]
 26291  
 26292  theorem finite_einstein_congruence (J g R : Tensor4) (s : ℝ) :
 26293      Jᵀ*R*J - (s/2) • (Jᵀ*g*J) =
 26294        Jᵀ*(R-(s/2) • g)*J := by
 26295    simp only [Matrix.mul_sub,Matrix.sub_mul,Matrix.mul_smul,Matrix.smul_mul]
 26296  
 26297  #print axioms weighted_diagonal_contraction
 26298  #print axioms finite_ricci_contraction
 26299  #print axioms finite_scalar_contraction
 26300  #print axioms finite_einstein_congruence
 26301  end
 26302  end ChatgptAudit.FiniteRicciContraction
 26303  ''',
 26304      "TGLExt/FiniteEinsteinNaturality.lean":
 26305  r'''-- ---------------------------------------------------------------------
 26306  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26307  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26308  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26309  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26310  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26311  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26312  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26313  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26314  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26315  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26316  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26317  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26318  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26319  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26320  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26321  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26322  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26323  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26324  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26325  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26326  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26327  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26328  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26329  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26330  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26331  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26332  -- ---------------------------------------------------------------------
 26333  import TGLExt.FiniteRicciContraction
 26334  import TGLExt.SelectedGravitationalAtlas
 26335  
 26336  set_option autoImplicit false
 26337  set_option maxHeartbeats 1600000
 26338  namespace ChatgptAudit.FiniteEinsteinNaturality
 26339  open Matrix Set TGLExt ChatgptAudit.FiniteCoordinates ChatgptAudit.FiniteLeviCivita
 26340    ChatgptAudit.FiniteCoordinateCurvature ChatgptAudit.FiniteRicciContraction
 26341    ChatgptAudit.GeneralMetric ChatgptAudit.SelectedAtlas
 26342  noncomputable section
 26343  variable {U W : Set Coordinate4}
 26344  
 26345  theorem ricci_finite_coordinate_transformation (C : SmoothCoordinateChange U W)
 26346      (Gamma : ConnectionField4) (hGamma : SmoothConnectionOn W Gamma)
 26347      (x : Coordinate4) (hx : x ∈ U) :
 26348      coordinateRicci (pullbackConnection C Gamma) x =
 26349        (changeJacobian C x)ᵀ * coordinateRicci Gamma (C.forward x) * changeJacobian C x := by
 26350    unfold coordinateRicci
 26351    simp_rw [coordinate_curvature_finite_transformation C Gamma hGamma x hx]
 26352    exact finite_ricci_contraction _ _ _ (jacobian_mul_inverse_jacobian C x hx)
 26353  
 26354  theorem levi_civita_ricci_finite_transformation (C : SmoothCoordinateChange U W)
 26355      (g : TensorField4) (hg : SmoothMatrixOn W g)
 26356      (hl : ∀ y ∈ W, LorentzByCongruence (g y))
 26357      (x : Coordinate4) (hx : x ∈ U) :
 26358      coordinateRicci (leviCivitaField (pullbackMetric C g)
 26359        (metricInverse (pullbackMetric C g))) x =
 26360          (changeJacobian C x)ᵀ *
 26361            coordinateRicci (leviCivitaField g (metricInverse g)) (C.forward x) *
 26362              changeJacobian C x := by
 26363    have he : EqOn (leviCivitaField (pullbackMetric C g) (metricInverse (pullbackMetric C g)))
 26364        (pullbackConnection C (leviCivitaField g (metricInverse g))) U :=
 26365      fun y hy => levi_civita_finite_coordinate_transformation C g hg hl y hy
 26366    rw [coordinate_ricci_congr_on C.source_open _ _ he hx]
 26367    exact ricci_finite_coordinate_transformation C _ (levi_civita_field_smooth W C.target_open
 26368      g (metricInverse g) hg (constructed_metric_inverse_smooth W g hg hl)) x hx
 26369  
 26370  theorem scalar_curvature_finite_coordinate_transformation (C : SmoothCoordinateChange U W)
 26371      (g : TensorField4) (hg : SmoothMatrixOn W g)
 26372      (hl : ∀ y ∈ W, LorentzByCongruence (g y))
 26373      (x : Coordinate4) (hx : x ∈ U) :
 26374      coordinateScalarCurvature (metricInverse (pullbackMetric C g))
 26375        (leviCivitaField (pullbackMetric C g) (metricInverse (pullbackMetric C g))) x =
 26376          coordinateScalarCurvature (metricInverse g)
 26377            (leviCivitaField g (metricInverse g)) (C.forward x) := by
 26378    have hlor := hl (C.forward x) (C.forward_maps hx)
 26379    have hs := inverse_symmetric_of_symmetric (g (C.forward x)) (metricInverse g (C.forward x))
 26380      (lorentz_metric_symmetric _ hlor) (constructed_metric_inverse_left g _ hlor)
 26381    unfold coordinateScalarCurvature
 26382    rw [constructed_pullback_inverse C g x hx hlor,
 26383      levi_civita_ricci_finite_transformation C g hg hl x hx]
 26384    exact finite_scalar_contraction _ _ _ _ (jacobian_mul_inverse_jacobian C x hx) hs
 26385  
 26386  theorem einstein_finite_coordinate_transformation (C : SmoothCoordinateChange U W)
 26387      (g : TensorField4) (hg : SmoothMatrixOn W g)
 26388      (hl : ∀ y ∈ W, LorentzByCongruence (g y))
 26389      (x : Coordinate4) (hx : x ∈ U) :
 26390      geometricEinsteinTensor (pullbackMetric C g) (metricInverse (pullbackMetric C g))
 26391        (leviCivitaField (pullbackMetric C g) (metricInverse (pullbackMetric C g))) x =
 26392          (changeJacobian C x)ᵀ *
 26393            geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g))
 26394              (C.forward x) * changeJacobian C x := by
 26395    unfold geometricEinsteinTensor
 26396    rw [levi_civita_ricci_finite_transformation C g hg hl x hx,
 26397      scalar_curvature_finite_coordinate_transformation C g hg hl x hx]
 26398    exact finite_einstein_congruence _ _ _ _
 26399  
 26400  /-- Agreement on the open source, rather than agreement at a single point,
 26401  is what identifies all the derivatives entering the Einstein tensor. -/
 26402  theorem einstein_finite_overlap_transformation (C : SmoothCoordinateChange U W)
 26403      (g h : TensorField4) (hg : SmoothMatrixOn W g)
 26404      (hl : ∀ y ∈ W, LorentzByCongruence (g y))
 26405      (hmetric : EqOn h (pullbackMetric C g) U)
 26406      (x : Coordinate4) (hx : x ∈ U) :
 26407      geometricEinsteinTensor h (metricInverse h) (leviCivitaField h (metricInverse h)) x =
 26408        (changeJacobian C x)ᵀ *
 26409          geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g))
 26410            (C.forward x) * changeJacobian C x := by
 26411    rw [geometric_einstein_congr_on C.source_open h (pullbackMetric C g) hmetric hx]
 26412    exact einstein_finite_coordinate_transformation C g hg hl x hx
 26413  
 26414  #print axioms ricci_finite_coordinate_transformation
 26415  #print axioms levi_civita_ricci_finite_transformation
 26416  #print axioms scalar_curvature_finite_coordinate_transformation
 26417  #print axioms einstein_finite_coordinate_transformation
 26418  #print axioms einstein_finite_overlap_transformation
 26419  end
 26420  end ChatgptAudit.FiniteEinsteinNaturality
 26421  ''',
 26422      "TGLExt/LocalInteractionData.lean":
 26423  r'''-- ---------------------------------------------------------------------
 26424  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26425  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26426  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26427  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26428  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26429  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26430  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26431  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26432  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26433  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26434  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26435  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26436  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26437  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26438  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26439  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26440  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26441  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26442  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26443  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26444  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26445  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26446  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26447  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26448  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26449  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26450  -- ---------------------------------------------------------------------
 26451  import TGLExt.FiniteLevelExponentials
 26452  import TGLExt.SummableInteractionModularOrbit
 26453  
 26454  set_option autoImplicit false
 26455  set_option maxHeartbeats 1000000
 26456  namespace ChatgptAudit.LocalInteraction
 26457  open TGLExt Filter Topology Set ChatgptAudit ChatgptAudit.FiniteLevel
 26458    ChatgptAudit.SummableInteraction ChatgptAudit.InteractionOrbit ChatgptAudit.Cocycle030
 26459  noncomputable section
 26460  
 26461  /-- Absolute norm summability and finite support, with no pairwise commutation requirement. -/
 26462  structure LocalInteractionData (P : SiteProfile) where
 26463    term : ℕ → (TowerHilbert P →L[ℂ] TowerHilbert P)
 26464    selfadjoint : ∀ j, IsSelfAdjoint (term j)
 26465    support : ∀ j, term j ∈ levelOperatorAlgebra P (j+1)
 26466    norm_summable : Summable (fun j => ‖term j‖)
 26467  
 26468  def localPrefix (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26469      InteractionOperator P := ∑ j ∈ Finset.range N, D.term j
 26470  
 26471  def localPotential (P : SiteProfile) (D : LocalInteractionData P) : InteractionOperator P :=
 26472    ∑' j, D.term j
 26473  
 26474  def normTail (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) : ℝ :=
 26475    ∑' j, ‖D.term (j+N)‖
 26476  
 26477  theorem local_term_summable (P : SiteProfile) (D : LocalInteractionData P) :
 26478      Summable D.term := D.norm_summable.of_norm
 26479  
 26480  theorem local_prefix_mem_level (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26481      localPrefix P D N ∈ levelOperatorAlgebra P N := by
 26482    unfold localPrefix
 26483    apply (levelOperatorAlgebra P N).sum_mem
 26484    intro j hj
 26485    exact finite_level_mono P (Nat.succ_le_of_lt (Finset.mem_range.mp hj)) (D.support j)
 26486  
 26487  theorem local_prefix_selfadjoint (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26488      IsSelfAdjoint (localPrefix P D N) := by
 26489    change star (∑ j ∈ Finset.range N, D.term j) = _
 26490    simp only [star_sum, (D.selfadjoint _).star_eq]
 26491    rfl
 26492  
 26493  theorem local_term_mem_factor (P : SiteProfile) (D : LocalInteractionData P) (j : ℕ) :
 26494      D.term j ∈ theFactorObject P := by
 26495    obtain ⟨a,ha⟩ := D.support j
 26496    rw [←ha]
 26497    exact towerPi_mem_factor a
 26498  
 26499  theorem local_prefix_mem_factor (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26500      localPrefix P D N ∈ theFactorObject P :=
 26501    sum_mem (fun j _ => local_term_mem_factor P D j)
 26502  
 26503  theorem local_prefix_tendsto (P : SiteProfile) (D : LocalInteractionData P) :
 26504      Tendsto (localPrefix P D) atTop (𝓝 (localPotential P D)) :=
 26505    (local_term_summable P D).hasSum.tendsto_sum_nat
 26506  
 26507  theorem local_potential_selfadjoint (P : SiteProfile) (D : LocalInteractionData P) :
 26508      IsSelfAdjoint (localPotential P D) := by
 26509    change star (∑' j, D.term j) = _
 26510    rw [tsum_star]
 26511    simp only [(D.selfadjoint _).star_eq]
 26512    rfl
 26513  
 26514  theorem local_potential_mem_factor (P : SiteProfile) (D : LocalInteractionData P) :
 26515      localPotential P D ∈ theFactorObject P :=
 26516    tsum_mem (factor_norm_closed P) (fun j => local_term_mem_factor P D j)
 26517  
 26518  theorem local_potential_norm_bound (P : SiteProfile) (D : LocalInteractionData P) :
 26519      ‖localPotential P D‖ ≤ ∑' j, ‖D.term j‖ :=
 26520    tsum_of_norm_bounded D.norm_summable.hasSum (fun _ => le_rfl)
 26521  
 26522  theorem local_prefix_uniform_bound (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26523      ‖localPrefix P D N‖ ≤ ∑' j, ‖D.term j‖ :=
 26524    (norm_sum_le _ _).trans (D.norm_summable.sum_le_tsum _ (fun _ _ => norm_nonneg _))
 26525  
 26526  theorem norm_tail_nonnegative (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26527      0 ≤ normTail P D N := tsum_nonneg (fun _ => norm_nonneg _)
 26528  
 26529  theorem local_prefix_add_tail (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26530      localPrefix P D N + (∑' j, D.term (j+N)) = localPotential P D :=
 26531    (local_term_summable P D).sum_add_tsum_nat_add N
 26532  
 26533  theorem local_potential_sub_prefix (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26534      localPotential P D - localPrefix P D N = ∑' j, D.term (j+N) := by
 26535    rw [←local_prefix_add_tail P D N]
 26536    abel
 26537  
 26538  theorem local_cutoff_error (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26539      ‖localPotential P D - localPrefix P D N‖ ≤ normTail P D N := by
 26540    rw [local_potential_sub_prefix]
 26541    exact tsum_of_norm_bounded ((summable_nat_add_iff N).mpr D.norm_summable).hasSum
 26542      (fun _ => le_rfl)
 26543  
 26544  theorem norm_tail_as_remainder (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26545      normTail P D N = (∑' j, ‖D.term j‖) - ∑ j ∈ Finset.range N, ‖D.term j‖ := by
 26546    have h := D.norm_summable.sum_add_tsum_nat_add N
 26547    change (∑ j ∈ Finset.range N, ‖D.term j‖) + normTail P D N = _ at h
 26548    linarith
 26549  
 26550  theorem norm_tail_antitone (P : SiteProfile) (D : LocalInteractionData P) :
 26551      Antitone (normTail P D) := by
 26552    intro N M hNM
 26553    rw [norm_tail_as_remainder,norm_tail_as_remainder]
 26554    apply sub_le_sub_left
 26555    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hNM)
 26556      (fun j _ _ => norm_nonneg (D.term j))
 26557  
 26558  theorem norm_tail_tendsto (P : SiteProfile) (D : LocalInteractionData P) :
 26559      Tendsto (normTail P D) atTop (𝓝 0) := by
 26560    have heq : normTail P D =
 26561        (fun N => (∑' j, ‖D.term j‖) - ∑ j ∈ Finset.range N, ‖D.term j‖) :=
 26562      funext (norm_tail_as_remainder P D)
 26563    rw [heq]
 26564    have ht : Tendsto (fun _ : ℕ => (∑' j, ‖D.term j‖)) atTop (𝓝 (∑' j, ‖D.term j‖)) :=
 26565      tendsto_const_nhds
 26566    simpa using ht.sub D.norm_summable.hasSum.tendsto_sum_nat
 26567  
 26568  theorem local_prefix_difference (P : SiteProfile) (D : LocalInteractionData P)
 26569      (N M : ℕ) (hNM : N ≤ M) :
 26570      ‖localPrefix P D N - localPrefix P D M‖ ≤ 2 * normTail P D N := by
 26571    have hn : ‖localPrefix P D N - localPotential P D‖ ≤ normTail P D N := by
 26572      rw [norm_sub_rev]
 26573      exact local_cutoff_error P D N
 26574    have hm := local_cutoff_error P D M
 26575    have ht := norm_tail_antitone P D hNM
 26576    have he : localPrefix P D N - localPrefix P D M =
 26577        (localPrefix P D N - localPotential P D) +
 26578          (localPotential P D - localPrefix P D M) := by abel
 26579    rw [he]
 26580    exact (norm_add_le _ _).trans (by linarith)
 26581  
 26582  def localOrbit (P : SiteProfile) (D : LocalInteractionData P) (t : ℝ) :
 26583      InteractionOperator P := modularConjugation P t (localPotential P D)
 26584  
 26585  def localPrefixOrbit (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 26586      InteractionOperator P := modularConjugation P t (localPrefix P D N)
 26587  
 26588  theorem local_prefix_orbit_continuous (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) :
 26589      Continuous (localPrefixOrbit P D N) := by
 26590    obtain ⟨a,ha⟩ := local_prefix_mem_level P D N
 26591    unfold localPrefixOrbit
 26592    rw [←ha]
 26593    exact local_modular_orbit_norm_continuous P N a
 26594  
 26595  theorem local_orbit_cutoff_error (P : SiteProfile) (D : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 26596      ‖localOrbit P D t - localPrefixOrbit P D N t‖ ≤ normTail P D N := by
 26597    unfold localOrbit localPrefixOrbit
 26598    rw [←map_sub,canonical_conjugation_norm]
 26599    exact local_cutoff_error P D N
 26600  
 26601  theorem local_orbit_continuous (P : SiteProfile) (D : LocalInteractionData P) :
 26602      Continuous (localOrbit P D) := by
 26603    apply continuous_iff_continuousAt.mpr
 26604    intro s
 26605    rw [Metric.continuousAt_iff]
 26606    intro ε hε
 26607    obtain ⟨N,hN⟩ := Metric.tendsto_atTop.mp (local_prefix_tendsto P D)
 26608      (ε/3) (by positivity)
 26609    have hnear : dist (localPrefix P D N) (localPotential P D) < ε/3 := hN N le_rfl
 26610    obtain ⟨δ,hδ,hloc⟩ := Metric.continuousAt_iff.mp
 26611      (local_prefix_orbit_continuous P D N).continuousAt (ε/3) (by positivity)
 26612    refine ⟨δ,hδ,fun t ht => ?_⟩
 26613    have h1 : dist (localOrbit P D t) (localPrefixOrbit P D N t) =
 26614        dist (localPrefix P D N) (localPotential P D) := by
````
