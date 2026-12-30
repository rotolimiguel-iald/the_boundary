<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 16 de 542 · reading edition, part 16 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 17.707 a 19.020 do um.py; bytes [1158879, 1229670) da fonte (o original exato desta faixa: `curl -L -r 1158879-1229669 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0015.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0017.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0016.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 17707    ⟨encode_occurrence_injective, qubit_reduction_no_inverse⟩
 17708  
 17709  
 17710  /-- Compatibility between a record and the weight of a specified modeled branch. -/
 17711  def recordMatchesBranch (A : QubitMatrix) (r : WeightedPhaseRecord) : Prop :=
 17712    branchWeight A r.outcome = (r.weight : ℂ)
 17713  
 17714  theorem matching_record_reconstructs_unnormalized_branch (A : QubitMatrix)
 17715      (r : WeightedPhaseRecord) (h : recordMatchesBranch A r) :
 17716      (r.weight : ℂ) • recordReadout r = unnormalizedBranch A r.outcome := by
 17717    rw [selective_branch_formula, h]
 17718    rfl
 17719  
 17720  theorem matching_nonzero_record_reconstructs_normalized_branch (A : QubitMatrix)
 17721      (r : WeightedPhaseRecord) (h : recordMatchesBranch A r) (hw : r.weight ≠ 0) :
 17722      (branchWeight A r.outcome)⁻¹ • unnormalizedBranch A r.outcome = recordReadout r := by
 17723    apply normalized_branch_requires_nonzero_weight
 17724    rw [h]
 17725    exact_mod_cast hw
 17726  
 17727  theorem matching_zero_record_has_zero_branch (A : QubitMatrix)
 17728      (r : WeightedPhaseRecord) (h : recordMatchesBranch A r) (hw : r.weight = 0) :
 17729      unnormalizedBranch A r.outcome = 0 := by
 17730    apply zero_weight_is_no_normalized_branch
 17731    rw [h, hw]
 17732    norm_num
 17733  
 17734  #print axioms AngularForm
 17735  #print axioms AngularOccurrence
 17736  #print axioms WeightedPhaseRecord
 17737  #print axioms reflectionWeight
 17738  #print axioms readRecord
 17739  #print axioms encodeOccurrence
 17740  #print axioms decodeRecord
 17741  #print axioms recordReadout
 17742  #print axioms encode_records_weight
 17743  #print axioms encode_records_phase
 17744  #print axioms encode_records_outcome
 17745  #print axioms decode_encode_occurrence
 17746  #print axioms decode_encode_form
 17747  #print axioms decode_encode_outcome
 17748  #print axioms encode_occurrence_injective
 17749  #print axioms decoded_form_is_admissible
 17750  #print axioms record_round_trip_on_admissible_image
 17751  #print axioms selectionRecord
 17752  #print axioms selection_record_has_correct_weight
 17753  #print axioms selection_record_reconstructs_boundary
 17754  #print axioms selection_record_is_admissible
 17755  #print axioms fairRecord
 17756  #print axioms fair_records_share_weight_and_phase
 17757  #print axioms fair_records_share_angle
 17758  #print axioms fair_records_are_distinct
 17759  #print axioms fair_record_readouts_are_distinct
 17760  #print axioms fair_record_has_canonical_branch_weight
 17761  #print axioms fair_record_reconstructs_canonical_unnormalized_branch
 17762  #print axioms fair_record_reconstructs_normalized_readout
 17763  #print axioms forgetting_fair_record_outcome_loses_distinction
 17764  #print axioms angular_record_exactness_does_not_invert_reduction
 17765  #print axioms recordMatchesBranch
 17766  #print axioms matching_record_reconstructs_unnormalized_branch
 17767  #print axioms matching_nonzero_record_reconstructs_normalized_branch
 17768  #print axioms matching_zero_record_has_zero_branch
 17769  
 17770  end
 17771  end ChatgptAudit.SelectionRecord
 17772  ''',
 17773      "TGLExt/GeneralMetricClausius.lean":
 17774  r'''-- ---------------------------------------------------------------------
 17775  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17776  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17777  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17778  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17779  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17780  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17781  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17782  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17783  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17784  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17785  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17786  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17787  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17788  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17789  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17790  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17791  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17792  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17793  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17794  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17795  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17796  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17797  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17798  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17799  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17800  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17801  -- ---------------------------------------------------------------------
 17802  import TGLExt.GeneralMetricEinstein
 17803  import TGLExt.UnitaryClausiusBridge
 17804  
 17805  set_option autoImplicit false
 17806  set_option maxHeartbeats 8500000
 17807  
 17808  namespace ChatgptAudit.GeneralClausius
 17809  open Matrix Filter Topology Set TGLExt ChatgptAudit.GeneralMetric
 17810    ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Unitary022
 17811  open scoped ContDiff Matrix.Norms.Elementwise
 17812  noncomputable section
 17813  
 17814  def MetricScreenFamily (U : Set Coordinate4) (g : TensorField4) :=
 17815    ∀ p, p ∈ U → ∀ v, v ≠ 0 → tensorQuad (g p) v = 0 →
 17816      EquilibriumScreenData U g (leviCivitaField g (metricInverse g)) p v
 17817  
 17818  def MetricScreenClausius
 17819      {U : Set Coordinate4} {g : TensorField4} {p v : Coordinate4}
 17820      (P : EquilibriumScreenData U g (leviCivitaField g (metricInverse g)) p v)
 17821      (T : TensorField4) (rate eta : ℝ) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 17822      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U) : Prop :=
 17823    Tendsto (fun t => horizonBalancePrimitive rate eta
 17824      (inducedArea g P.curve P.screen.vectors) (constructedHeat P T rate hU hg hT) t / t^2)
 17825      (𝓝[<] 0) (𝓝 0)
 17826  
 17827  theorem metric_screen_clausius_iff_null_balance
 17828      (U : Set Coordinate4) (hU : IsOpen U) (g T : TensorField4)
 17829      (hLor : ∀ x∈U, LorentzByCongruence (g x)) (hg : SmoothMatrixOn U g)
 17830      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 17831      (p v : Coordinate4) (hp : p∈U)
 17832      (P : EquilibriumScreenData U g (leviCivitaField g (metricInverse g)) p v)
 17833      (rate eta : ℝ) (hrate : rate ≠ 0) (heta : eta ≠ 0) :
 17834      MetricScreenClausius P T rate eta hU hg hT ↔
 17835        tensorQuad (coordinateRicci (leviCivitaField g (metricInverse g)) p) v =
 17836          (2*Real.pi/eta) * tensorQuad (T p) v := by
 17837    have hG := levi_civita_field_smooth U hU g (metricInverse g) hg
 17838      (constructed_metric_inverse_smooth U g hg hLor)
 17839    have ht := levi_civita_field_torsion_free U hU g (metricInverse g)
 17840      (fun x hx => lorentz_metric_symmetric (g x) (hLor x hx))
 17841    exact constructed_clausius_iff_null_balance P T rate eta hU hg hG hT
 17842      (ht p hp) hrate heta
 17843  
 17844  theorem metric_screen_clausius_independent_of_screen
 17845      (U : Set Coordinate4) (hU : IsOpen U) (g T : TensorField4)
 17846      (hLor : ∀ x∈U, LorentzByCongruence (g x)) (hg : SmoothMatrixOn U g)
 17847      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 17848      (p v : Coordinate4) (hp : p∈U)
 17849      (P Q : EquilibriumScreenData U g (leviCivitaField g (metricInverse g)) p v)
 17850      (rate eta : ℝ) (hrate : rate ≠ 0) (heta : eta ≠ 0) :
 17851      MetricScreenClausius P T rate eta hU hg hT ↔
 17852        MetricScreenClausius Q T rate eta hU hg hT :=
 17853    (metric_screen_clausius_iff_null_balance U hU g T hLor hg hT p v hp P rate eta hrate heta).trans
 17854      (metric_screen_clausius_iff_null_balance U hU g T hLor hg hT p v hp Q rate eta hrate heta).symm
 17855  
 17856  theorem metric_einstein_from_screen_clausius
 17857      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 17858      (g T : TensorField4) (hLor : ∀ x∈U, LorentzByCongruence (g x))
 17859      (hg : SmoothMatrixOn U g)
 17860      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 17861      (hsT : ∀ x∈U, (T x)ᵀ = T x)
 17862      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g)
 17863        (leviCivitaField g (metricInverse g)) T x j = 0)
 17864      (screens : MetricScreenFamily U g)
 17865      (rate eta : ℝ) (hrate : rate ≠ 0) (heta : eta ≠ 0)
 17866      (hclausius : ∀ p (hp : p∈U) v (hv : v ≠ 0) (hn : tensorQuad (g p) v = 0),
 17867        MetricScreenClausius (screens p hp v hv hn) T rate eta hU hg hT) :
 17868      ∃ cosmological : ℝ, ∀ x∈U,
 17869        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 17870        cosmological • g x = (2*Real.pi/eta) • T x := by
 17871    apply metric_only_einstein_equation U hU hconn g T (2*Real.pi/eta) hLor hg hT hsT
 17872    · intro p hp v hn
 17873      by_cases hv : v = 0
 17874      · subst v
 17875        simp [tensorQuad]
 17876      · have hb := (metric_screen_clausius_iff_null_balance U hU g T hLor hg hT p v hp
 17877          (screens p hp v hv hn) rate eta hrate heta).mp (hclausius p hp v hv hn)
 17878        rw [tensorQuad_sub_smul, hb, sub_self]
 17879    · exact hdT
 17880  
 17881  theorem metric_unitary_matching_produces_clausius
 17882      {U : Set Coordinate4} {g : TensorField4} {p v : Coordinate4}
 17883      (P : EquilibriumScreenData U g (leviCivitaField g (metricInverse g)) p v)
 17884      (T : TensorField4) (rate eta : ℝ) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 17885      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 17886      (M : UnitaryScreenMatching P T rate eta hU hg hT) :
 17887      MetricScreenClausius P T rate eta hU hg hT :=
 17888    unitary_screen_matching_produces_clausius P T rate eta hU hg hT M
 17889  
 17890  theorem metric_einstein_from_unitary_matching
 17891      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 17892      (g T : TensorField4) (hLor : ∀ x∈U, LorentzByCongruence (g x))
 17893      (hg : SmoothMatrixOn U g)
 17894      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 17895      (hsT : ∀ x∈U, (T x)ᵀ = T x)
 17896      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g)
 17897        (leviCivitaField g (metricInverse g)) T x j = 0)
 17898      (screens : MetricScreenFamily U g)
 17899      (rate eta : ℝ) (hrate : rate ≠ 0) (heta : eta ≠ 0)
 17900      (hmatch : ∀ p (hp : p∈U) v (hv : v ≠ 0) (hn : tensorQuad (g p) v = 0),
 17901        Nonempty (UnitaryScreenMatching (screens p hp v hv hn) T rate eta hU hg hT)) :
 17902      ∃ cosmological : ℝ, ∀ x∈U,
 17903        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 17904        cosmological • g x = (2*Real.pi/eta) • T x := by
 17905    apply metric_einstein_from_screen_clausius U hU hconn g T hLor hg hT hsT hdT
 17906      screens rate eta hrate heta
 17907    intro p hp v hv hn
 17908    obtain ⟨M⟩ := hmatch p hp v hv hn
 17909    exact metric_unitary_matching_produces_clausius (screens p hp v hv hn) T rate eta hU hg hT M
 17910  
 17911  /-- A nonzero source cannot be matched by a zero Einstein tensor through a scalar multiple of eta. -/
 17912  def pureTimeTensor : Tensor4 :=
 17913    !![1,0,0,0; 0,0,0,0; 0,0,0,0; 0,0,0,0]
 17914  
 17915  theorem nonzero_pure_time_source_has_no_scalar_metric_balance (coupling : ℝ)
 17916      (hc : coupling ≠ 0) :
 17917      ¬ ∃ cosmological : ℝ,
 17918        (0 : Tensor4) + cosmological • eta4 = coupling • pureTimeTensor := by
 17919    rintro ⟨cosmological, he⟩
 17920    have hspace := congrArg (fun A : Tensor4 => A 1 1) he
 17921    have htime := congrArg (fun A : Tensor4 => A 0 0) he
 17922    norm_num [eta4, pureTimeTensor] at hspace htime
 17923    exact hc (by linarith)
 17924  
 17925  #print axioms MetricScreenFamily
 17926  #print axioms MetricScreenClausius
 17927  #print axioms metric_screen_clausius_iff_null_balance
 17928  #print axioms metric_screen_clausius_independent_of_screen
 17929  #print axioms metric_einstein_from_screen_clausius
 17930  #print axioms metric_unitary_matching_produces_clausius
 17931  #print axioms metric_einstein_from_unitary_matching
 17932  #print axioms pureTimeTensor
 17933  #print axioms nonzero_pure_time_source_has_no_scalar_metric_balance
 17934  
 17935  end
 17936  end ChatgptAudit.GeneralClausius
 17937  ''',
 17938      "TGLExt/ProbabilityRecordState.lean":
 17939  r'''-- ---------------------------------------------------------------------
 17940  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17941  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17942  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17943  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17944  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17945  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17946  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17947  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17948  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17949  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17950  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17951  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17952  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17953  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17954  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17955  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17956  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17957  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17958  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17959  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17960  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17961  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17962  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17963  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17964  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17965  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17966  -- ---------------------------------------------------------------------
 17967  import TGLExt.GeneralAngularTensorCodec
 17968  import TGLExt.DiagonalStateCurve
 17969  
 17970  set_option autoImplicit false
 17971  set_option maxHeartbeats 1000000
 17972  namespace ChatgptAudit.ProbabilityRecordState
 17973  open Matrix Set TGLExt ChatgptAudit.AngularTensorCodec ChatgptAudit.Micro021
 17974  open scoped ContDiff
 17975  noncomputable section
 17976  
 17977  abbrev StateIndex := (Fin 4 × Fin 4) × Fin 2
 17978  
 17979  /-- Uniformly labelled Bernoulli components; branch one is reflection. -/
 17980  def labelledState (p : Tensor4) (k : StateIndex) : ℝ :=
 17981    if k.2 = 1 then p k.1.1 k.1.2 / 16 else (1 - p k.1.1 k.1.2) / 16
 17982  
 17983  def recordState {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 17984      Coordinate4 → StateIndex → ℝ :=
 17985    fun x => labelledState (R.probabilities x)
 17986  
 17987  theorem labelled_state_reflection (p : Tensor4) (i j : Fin 4) :
 17988      labelledState p ((i,j),1) = p i j / 16 := by
 17989    simp [labelledState]
 17990  
 17991  theorem labelled_state_transmission (p : Tensor4) (i j : Fin 4) :
 17992      labelledState p ((i,j),0) = (1-p i j) / 16 := by
 17993    simp [labelledState]
 17994  
 17995  theorem labelled_state_pair_mass (p : Tensor4) (a : Fin 4 × Fin 4) :
 17996      (∑ b : Fin 2, labelledState p (a,b)) = 1/16 := by
 17997    simp only [Fin.sum_univ_two]
 17998    rw [labelled_state_transmission, labelled_state_reflection]
 17999    ring
 18000  
 18001  theorem labelled_state_normalized (p : Tensor4) :
 18002      ∑ k : StateIndex, labelledState p k = 1 := by
 18003    rw [Fintype.sum_prod_type]
 18004    simp only [labelled_state_pair_mass]
 18005    norm_num
 18006  
 18007  theorem record_state_normalized {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 18008      ∀ x, ∑ k : StateIndex, recordState R x k = 1 := by
 18009    intro x
 18010    exact labelled_state_normalized (R.probabilities x)
 18011  
 18012  theorem record_state_positive {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 18013      ∀ x ∈ U, ∀ k : StateIndex, 0 < recordState R x k := by
 18014    intro x hx k
 18015    obtain ⟨hp, hq⟩ := R.interior x hx k.1.1 k.1.2
 18016    unfold recordState labelledState
 18017    split_ifs <;> positivity
 18018  
 18019  theorem record_state_smooth {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 18020      ∀ k : StateIndex, ContDiffOn ℝ ∞ (fun x => recordState R x k) U := by
 18021    intro k
 18022    unfold recordState labelledState
 18023    split_ifs
 18024    · exact (R.smooth k.1.1 k.1.2).div_const 16
 18025    · exact (contDiffOn_const.sub (R.smooth k.1.1 k.1.2)).div_const 16
 18026  
 18027  theorem record_state_recovers_probability {U : Set Coordinate4}
 18028      (R : ProbabilityFieldRecord U) (x : Coordinate4) (i j : Fin 4) :
 18029      16 * recordState R x ((i,j),1) = R.probabilities x i j := by
 18030    unfold recordState
 18031    rw [labelled_state_reflection]
 18032    ring
 18033  
 18034  /-- The inverse reads only the reflected weight of each labelled pair. -/
 18035  def stateProbabilities (Q : StateIndex → ℝ) : Tensor4 :=
 18036    fun i j => 16 * Q ((i,j),1)
 18037  
 18038  theorem state_probabilities_of_labelled_state (p : Tensor4) :
 18039      stateProbabilities (labelledState p) = p := by
 18040    funext i j
 18041    unfold stateProbabilities
 18042    rw [labelled_state_reflection]
 18043    ring
 18044  
 18045  theorem labelled_state_of_state_probabilities (Q : StateIndex → ℝ)
 18046      (hpair : ∀ a : Fin 4 × Fin 4, Q (a,0) + Q (a,1) = 1/16) :
 18047      labelledState (stateProbabilities Q) = Q := by
 18048    funext k
 18049    obtain ⟨⟨i,j⟩,b⟩ := k
 18050    by_cases hb : b = 1
 18051    · subst b
 18052      rw [labelled_state_reflection]
 18053      unfold stateProbabilities
 18054      ring
 18055    · have hb0 : b = 0 := by omega
 18056      subst b
 18057      rw [labelled_state_transmission]
 18058      unfold stateProbabilities
 18059      have h := hpair (i,j)
 18060      linarith
 18061  
 18062  theorem labelled_state_injective : Function.Injective labelledState := by
 18063    intro p q h
 18064    simpa only [state_probabilities_of_labelled_state] using congrArg stateProbabilities h
 18065  
 18066  theorem record_state_equality_iff {U : Set Coordinate4} (R S : ProbabilityFieldRecord U) :
 18067      recordState R = recordState S ↔ R.probabilities = S.probabilities := by
 18068    constructor
 18069    · intro h
 18070      funext x
 18071      apply labelled_state_injective
 18072      exact congrFun h x
 18073    · intro h
 18074      unfold recordState
 18075      rw [h]
 18076  
 18077  theorem record_state_eqOn_iff {U : Set Coordinate4} (R S : ProbabilityFieldRecord U) :
 18078      Set.EqOn (recordState R) (recordState S) U ↔
 18079        Set.EqOn R.probabilities S.probabilities U := by
 18080    constructor
 18081    · intro h x hx
 18082      exact labelled_state_injective (h hx)
 18083    · intro h x hx
 18084      exact congrArg labelledState (h hx)
 18085  
 18086  theorem record_state_injective {U : Set Coordinate4} :
 18087      Function.Injective (@recordState U) := by
 18088    intro R S h
 18089    have hp := (record_state_equality_iff R S).mp h
 18090    cases R
 18091    cases S
 18092    cases hp
 18093    rfl
 18094  
 18095  def stateProbabilityField (Q : Coordinate4 → StateIndex → ℝ) : TensorField4 :=
 18096    fun x => stateProbabilities (Q x)
 18097  
 18098  theorem state_probability_field_of_record {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 18099      stateProbabilityField (recordState R) = R.probabilities := by
 18100    funext x
 18101    exact state_probabilities_of_labelled_state (R.probabilities x)
 18102  
 18103  theorem decode_record_from_state {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 18104      decodeTensorField (stateProbabilityField (recordState R)) = decodeRecord R := by
 18105    rw [state_probability_field_of_record]
 18106    rfl
 18107  
 18108  theorem same_state_same_decoded_metric_on {U : Set Coordinate4}
 18109      (R S : ProbabilityFieldRecord U) (h : Set.EqOn (recordState R) (recordState S) U) :
 18110      Set.EqOn (decodeRecord R) (decodeRecord S) U :=
 18111    same_probabilities_same_decoded_field R S ((record_state_eqOn_iff R S).mp h)
 18112  
 18113  /-- The differential of the labelled state applies the same fixed normalization. -/
 18114  def labelledTangent (w : Tensor4) (k : StateIndex) : ℝ :=
 18115    if k.2 = 1 then w k.1.1 k.1.2 / 16 else -(w k.1.1 k.1.2) / 16
 18116  
 18117  theorem labelled_state_derivative (p : ℝ → Tensor4) (w : Tensor4) (t : ℝ)
 18118      (h : ∀ i j, HasDerivAt (fun s => p s i j) (w i j) t) :
 18119      ∀ k : StateIndex, HasDerivAt
 18120        (fun s => labelledState (p s) k) (labelledTangent w k) t := by
 18121    intro k
 18122    by_cases hk : k.2 = 1
 18123    · simpa only [labelledState, labelledTangent, hk, if_true] using
 18124        (h k.1.1 k.1.2).div_const 16
 18125    · simpa only [labelledState, labelledTangent, hk, if_false] using
 18126        ((h k.1.1 k.1.2).const_sub 1).div_const 16
 18127  
 18128  /-- Fisher is the mean of the sixteen Bernoulli contributions, not their unscaled sum. -/
 18129  theorem labelled_state_fisher_average (p w : Tensor4)
 18130      (hp : ∀ i j, 0 < p i j ∧ p i j < 1) :
 18131      diagonalFisher (labelledState p) (labelledTangent w) =
 18132        (1/16) * ∑ a : Fin 4 × Fin 4, (w a.1 a.2)^2 /
 18133          (p a.1 a.2 * (1 - p a.1 a.2)) := by
 18134    unfold diagonalFisher
 18135    rw [Fintype.sum_prod_type, Finset.mul_sum]
 18136    apply Finset.sum_congr rfl
 18137    intro a _
 18138    simp only [Fin.sum_univ_two, labelledState, labelledTangent]
 18139    norm_num
 18140    have hpn : p a.1 a.2 ≠ 0 := ne_of_gt (hp a.1 a.2).1
 18141    have hqn : 1 - p a.1 a.2 ≠ 0 := ne_of_gt (sub_pos.mpr (hp a.1 a.2).2)
 18142    field_simp [hpn, hqn]
 18143    ring
 18144  
 18145  #print axioms StateIndex
 18146  #print axioms labelledState
 18147  #print axioms recordState
 18148  #print axioms labelled_state_reflection
 18149  #print axioms labelled_state_transmission
 18150  #print axioms labelled_state_pair_mass
 18151  #print axioms labelled_state_normalized
 18152  #print axioms record_state_normalized
 18153  #print axioms record_state_positive
 18154  #print axioms record_state_smooth
 18155  #print axioms record_state_recovers_probability
 18156  #print axioms stateProbabilities
 18157  #print axioms state_probabilities_of_labelled_state
 18158  #print axioms labelled_state_of_state_probabilities
 18159  #print axioms labelled_state_injective
 18160  #print axioms record_state_equality_iff
 18161  #print axioms record_state_eqOn_iff
 18162  #print axioms record_state_injective
 18163  #print axioms stateProbabilityField
 18164  #print axioms state_probability_field_of_record
 18165  #print axioms decode_record_from_state
 18166  #print axioms same_state_same_decoded_metric_on
 18167  #print axioms labelledTangent
 18168  #print axioms labelled_state_derivative
 18169  #print axioms labelled_state_fisher_average
 18170  
 18171  end
 18172  end ChatgptAudit.ProbabilityRecordState
 18173  ''',
 18174      "TGLExt/AffineSamplingObstruction.lean":
 18175  r'''-- ---------------------------------------------------------------------
 18176  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 18177  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 18178  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 18179  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 18180  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 18181  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 18182  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 18183  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 18184  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 18185  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 18186  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 18187  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 18188  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 18189  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 18190  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 18191  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 18192  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 18193  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 18194  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 18195  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 18196  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 18197  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 18198  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 18199  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 18200  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 18201  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 18202  -- ---------------------------------------------------------------------
 18203  import TGLExt.FisherInformationTensor
 18204  
 18205  set_option autoImplicit false
 18206  set_option maxHeartbeats 8000000
 18207  namespace ChatgptAudit.AffineObstruction
 18208  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023
 18209  open ChatgptAudit.Micro021 ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.FisherField
 18210  open scoped ContDiff
 18211  noncomputable section
 18212  
 18213  /-- A covector is fixed by its values on the Minkowski null cone. -/
 18214  theorem linear_map_zero_of_eta_null
 18215      (L : Coordinate4 →ₗ[ℝ] ℝ)
 18216      (hL : ∀ v, tensorQuad eta4 v = 0 → L v = 0) : L = 0 := by
 18217    let e (i : Fin 4) : Coordinate4 := Pi.single i 1
 18218    have hp (i : Fin 4) (hi : i ≠ 0) : tensorQuad eta4 (e 0 + e i) = 0 := by
 18219      fin_cases i <;> simp [e, tensorQuad, eta4, Matrix.mulVec, dotProduct,
 18220        Pi.single_apply, Fin.sum_univ_four] at *
 18221    have hm (i : Fin 4) (hi : i ≠ 0) : tensorQuad eta4 (e 0 - e i) = 0 := by
 18222      fin_cases i <;> simp [e, tensorQuad, eta4, Matrix.mulVec, dotProduct,
 18223        Pi.single_apply, Fin.sum_univ_four] at *
 18224    have he0 : L (e 0) = 0 := by
 18225      have h1 := hL (e 0 + e 1) (hp 1 (by decide))
 18226      have h2 := hL (e 0 - e 1) (hm 1 (by decide))
 18227      simp only [map_add, map_sub] at h1 h2
 18228      linarith
 18229    have he (i : Fin 4) : L (e i) = 0 := by
 18230      by_cases hi : i = 0
 18231      · simpa only [hi] using he0
 18232      · have hh := hL (e 0 + e i) (hp i hi)
 18233        simpa only [map_add, he0, zero_add] using hh
 18234    apply LinearMap.ext
 18235    intro v
 18236    have hv : v = ∑ i : Fin 4, v i • e i := by
 18237      ext j
 18238      simp [e, Pi.single_apply]
 18239    rw [hv, map_sum]
 18240    simp only [map_smul, he, smul_zero, Finset.sum_const_zero, LinearMap.zero_apply]
 18241  
 18242  /-- The null generators are used pointwise; no smooth tetrad is required. -/
 18243  theorem linear_map_zero_of_lorentz_null (g : Tensor4) (hg : LorentzByCongruence g)
 18244      (L : Coordinate4 →ₗ[ℝ] ℝ)
 18245      (hL : ∀ v, tensorQuad g v = 0 → L v = 0) : L = 0 := by
 18246    obtain ⟨E, hE, hg⟩ := hg
 18247    let D := E⁻¹
 18248    have hED : E*D = 1 := Matrix.mul_nonsing_inv E hE
 18249    have hDE : D*E = 1 := Matrix.nonsing_inv_mul E hE
 18250    let K : Coordinate4 →ₗ[ℝ] ℝ := L.comp (Matrix.mulVecLin D)
 18251    have hK : K = 0 := linear_map_zero_of_eta_null K (by
 18252      intro v hv
 18253      change L (D *ᵥ v) = 0
 18254      apply hL
 18255      rw [hg, tensorQuad_congruence, Matrix.mulVec_mulVec, hED, Matrix.one_mulVec]
 18256      exact hv)
 18257    apply LinearMap.ext
 18258    intro v
 18259    have hh := congrArg (fun f : Coordinate4 →ₗ[ℝ] ℝ => f (E *ᵥ v)) hK
 18260    simpa only [K, LinearMap.comp_apply, Matrix.mulVecLin_apply,
 18261      Matrix.mulVec_mulVec, hDE, Matrix.one_mulVec, LinearMap.zero_apply] using hh
 18262  
 18263  theorem quadratic_limit_forces_zero_derivative (f : ℝ → ℝ) (d c : ℝ)
 18264      (hd : HasDerivAt f d 0)
 18265      (hq : Tendsto (fun t => (f t - f 0)/t^2) (𝓝[<] 0) (𝓝 c)) : d = 0 := by
 18266    have ht : Tendsto (fun t : ℝ => t) (𝓝[<] 0) (𝓝 0) :=
 18267      continuousAt_id.tendsto.mono_left nhdsWithin_le_nhds
 18268    have he : (fun t => ((f t - f 0)/t^2)*t) =ᶠ[𝓝[<] (0 : ℝ)]
 18269        (fun t => (f t - f 0)/t) := by
 18270      filter_upwards [self_mem_nhdsWithin] with t ht
 18271      have hn : t ≠ 0 := ne_of_lt ht
 18272      field_simp
 18273    have hz : Tendsto (fun t => (f t - f 0)/t) (𝓝[<] 0) (𝓝 0) := by
 18274      simpa using (hq.mul ht).congr' he
 18275    have hder : Tendsto (fun t => (f t - f 0)/t) (𝓝[<] 0) (𝓝 d) := by
 18276      simpa only [zero_add, smul_eq_mul, div_eq_mul_inv, mul_comm] using hd.tendsto_slope_zero_left
 18277    exact tendsto_nhds_unique hder hz
 18278  
 18279  variable {ι : Type} [Fintype ι]
 18280  
 18281  def probabilityEntropyField (P : Coordinate4 → ι → ℝ) : Coordinate4 → ℝ :=
 18282    fun x => finiteEntropy (P x)
 18283  
 18284  theorem probability_entropy_smooth (U : Set Coordinate4)
 18285      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18286      (hp : ∀ x ∈ U, ∀ i, 0 < P x i) :
 18287      ContDiffOn ℝ ∞ (probabilityEntropyField P) U := by
 18288    unfold probabilityEntropyField finiteEntropy entropyAtom
 18289    apply ContDiffOn.sum
 18290    intro i _
 18291    exact ((hP i).mul ((hP i).log (fun x hx => ne_of_gt (hp x hx i)))).neg
 18292  
 18293  theorem affine_area_matching_entropy_quadratic_limit
 18294      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 18295      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18296      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18297      (htrace : ∀ y, ∑ i, P y i = 1)
 18298      (x v : Coordinate4) (hx : x ∈ U) (screen : EquilibriumScreenData U g Gamma x v)
 18299      (ht : ∀ i j a, Gamma x i a j = Gamma x j a i) (eta : ℝ)
 18300      (harea : Tendsto (fun t => microscopicAreaError
 18301        (probabilityFieldCurve U hU P hP htrace x v hx) eta
 18302        (inducedArea g screen.curve screen.screen.vectors) t / t^2)
 18303        (𝓝[<] 0) (𝓝 0)) :
 18304      Tendsto (fun t => (probabilityEntropyField P (x + t • v) -
 18305        probabilityEntropyField P x)/t^2) (𝓝[<] 0)
 18306        (𝓝 (eta * (-tensorQuad (coordinateRicci Gamma x) v / 2))) := by
 18307    have hA := screen_area_quadratic_limit U hU g Gamma hg hG x v screen ht
 18308    have hh := harea.add (hA.const_mul eta)
 18309    have he : (fun t => microscopicAreaError
 18310        (probabilityFieldCurve U hU P hP htrace x v hx) eta
 18311        (inducedArea g screen.curve screen.screen.vectors) t / t^2 +
 18312        eta * ((inducedArea g screen.curve screen.screen.vectors t - 1)/t^2)) =
 18313        (fun t => (probabilityEntropyField P (x + t • v) - probabilityEntropyField P x)/t^2) := by
 18314      funext t
 18315      dsimp [microscopicAreaError, probabilityFieldCurve, probabilityEntropyField]
 18316      rw [equilibrium_screen_area_initial U g Gamma x v screen]
 18317      ring
 18318    simpa only [he, zero_add] using hh
 18319  
 18320  theorem affine_area_matching_entropy_derivative_zero
 18321      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 18322      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18323      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18324      (htrace : ∀ y, ∑ i, P y i = 1) (hp : ∀ x ∈ U, ∀ i, 0 < P x i)
 18325      (x v : Coordinate4) (hx : x ∈ U) (screen : EquilibriumScreenData U g Gamma x v)
 18326      (ht : ∀ i j a, Gamma x i a j = Gamma x j a i) (eta : ℝ)
 18327      (harea : Tendsto (fun t => microscopicAreaError
 18328        (probabilityFieldCurve U hU P hP htrace x v hx) eta
 18329        (inducedArea g screen.curve screen.screen.vectors) t / t^2)
 18330        (𝓝[<] 0) (𝓝 0)) :
 18331      fderiv ℝ (probabilityEntropyField P) x v = 0 := by
 18332    have hq := affine_area_matching_entropy_quadratic_limit U hU g Gamma hg hG
 18333      P hP htrace x v hx screen ht eta harea
 18334    have hd := ((probability_entropy_smooth U P hP hp).differentiableOn
 18335      (by simp)).differentiableAt (hU.mem_nhds hx)
 18336    have hl : HasDerivAt (fun t : ℝ => probabilityEntropyField P (x + t • v))
 18337        (fderiv ℝ (probabilityEntropyField P) x v) 0 :=
 18338      hd.hasFDerivAt.comp_hasDerivAt_of_eq 0 (probability_line_derivative x v 0) (by simp)
 18339    apply quadratic_limit_forces_zero_derivative _ _ _ hl
 18340    simpa only [zero_smul, add_zero] using hq
 18341  
 18342  /-- Matching of the same affine probability sampling on every null pencil. -/
 18343  def UniversalAffineAreaMatching
 18344      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 18345      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18346      (htrace : ∀ y, ∑ i, P y i = 1) (eta : ℝ) : Prop :=
 18347    ∀ x (hx : x ∈ U) v, v ≠ 0 → tensorQuad (g x) v = 0 →
 18348      ∃ screen : EquilibriumScreenData U g Gamma x v,
 18349        Tendsto (fun t => microscopicAreaError
 18350          (probabilityFieldCurve U hU P hP htrace x v hx) eta
 18351          (inducedArea g screen.curve screen.screen.vectors) t / t^2)
 18352          (𝓝[<] 0) (𝓝 0)
 18353  
 18354  theorem universal_affine_area_matching_entropy_fderiv_zero
 18355      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 18356      (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 18357      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18358      (ht : ∀ x ∈ U, ∀ i j a, Gamma x i a j = Gamma x j a i)
 18359      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18360      (htrace : ∀ y, ∑ i, P y i = 1) (hp : ∀ x ∈ U, ∀ i, 0 < P x i)
 18361      (eta : ℝ) (hmatch : UniversalAffineAreaMatching U hU g Gamma P hP htrace eta) :
 18362      ∀ x ∈ U, fderiv ℝ (probabilityEntropyField P) x = 0 := by
 18363    intro x hx
 18364    have hL := linear_map_zero_of_lorentz_null (g x) (hLor x hx)
 18365      (fderiv ℝ (probabilityEntropyField P) x).toLinearMap (by
 18366        intro v hn
 18367        by_cases hv : v = 0
 18368        · simp [hv]
 18369        · obtain ⟨screen, harea⟩ := hmatch x hx v hv hn
 18370          exact affine_area_matching_entropy_derivative_zero U hU g Gamma hg hG
 18371            P hP htrace hp x v hx screen (ht x hx) eta harea)
 18372    apply ContinuousLinearMap.ext
 18373    intro v
 18374    exact congrArg (fun L : Coordinate4 →ₗ[ℝ] ℝ => L v) hL
 18375  
 18376  theorem universal_affine_area_matching_entropy_constant
 18377      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 18378      (g : TensorField4) (Gamma : ConnectionField4)
 18379      (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 18380      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18381      (ht : ∀ x ∈ U, ∀ i j a, Gamma x i a j = Gamma x j a i)
 18382      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18383      (htrace : ∀ y, ∑ i, P y i = 1) (hp : ∀ x ∈ U, ∀ i, 0 < P x i)
 18384      (eta : ℝ) (hmatch : UniversalAffineAreaMatching U hU g Gamma P hP htrace eta) :
 18385      ∃ entropy : ℝ, ∀ x ∈ U, probabilityEntropyField P x = entropy := by
 18386    apply hU.exists_is_const_of_fderiv_eq_zero hconn
 18387      ((probability_entropy_smooth U P hP hp).differentiableOn (by simp))
 18388    exact universal_affine_area_matching_entropy_fderiv_zero U hU g Gamma hLor hg hG ht
 18389      P hP htrace hp eta hmatch
 18390  
 18391  
 18392  
 18393  theorem constant_entropy_affine_area_matching_ricci_null_zero
 18394      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (Gamma : ConnectionField4)
 18395      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18396      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18397      (htrace : ∀ y, ∑ i, P y i = 1)
 18398      (hconst : ∃ entropy : ℝ, ∀ y ∈ U, probabilityEntropyField P y = entropy)
 18399      (x v : Coordinate4) (hx : x ∈ U) (screen : EquilibriumScreenData U g Gamma x v)
 18400      (ht : ∀ i j a, Gamma x i a j = Gamma x j a i) (eta : ℝ) (heta : eta ≠ 0)
 18401      (harea : Tendsto (fun t => microscopicAreaError
 18402        (probabilityFieldCurve U hU P hP htrace x v hx) eta
 18403        (inducedArea g screen.curve screen.screen.vectors) t / t^2)
 18404        (𝓝[<] 0) (𝓝 0)) :
 18405      tensorQuad (coordinateRicci Gamma x) v = 0 := by
 18406    obtain ⟨entropy, he⟩ := hconst
 18407    have hq := affine_area_matching_entropy_quadratic_limit U hU g Gamma hg hG
 18408      P hP htrace x v hx screen ht eta harea
 18409    have hzfun : (fun t => (probabilityEntropyField P (x + t • v) -
 18410        probabilityEntropyField P x)/t^2) =ᶠ[𝓝[<] (0 : ℝ)] (fun _ => 0) := by
 18411      filter_upwards [(probability_line_eventually U hU x v hx).filter_mono nhdsWithin_le_nhds]
 18412        with t ht
 18413      rw [he _ ht, he x hx, sub_self, zero_div]
 18414    have hz : Tendsto (fun t => (probabilityEntropyField P (x + t • v) -
 18415        probabilityEntropyField P x)/t^2) (𝓝[<] 0) (𝓝 0) :=
 18416      tendsto_const_nhds.congr' hzfun.symm
 18417    have hh := tendsto_nhds_unique hq hz
 18418    have hr := (mul_eq_zero.mp hh).resolve_left heta
 18419    linarith
 18420  
 18421  theorem universal_affine_area_matching_ricci_null_zero
 18422      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 18423      (g : TensorField4) (Gamma : ConnectionField4)
 18424      (hLor : ∀ x ∈ U, LorentzByCongruence (g x))
 18425      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 18426      (ht : ∀ x ∈ U, ∀ i j a, Gamma x i a j = Gamma x j a i)
 18427      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 18428      (htrace : ∀ y, ∑ i, P y i = 1) (hp : ∀ x ∈ U, ∀ i, 0 < P x i)
 18429      (eta : ℝ) (heta : eta ≠ 0)
 18430      (hmatch : UniversalAffineAreaMatching U hU g Gamma P hP htrace eta) :
 18431      ∀ x ∈ U, ∀ v, tensorQuad (g x) v = 0 →
 18432        tensorQuad (coordinateRicci Gamma x) v = 0 := by
 18433    have hconst := universal_affine_area_matching_entropy_constant U hU hconn g Gamma
 18434      hLor hg hG ht P hP htrace hp eta hmatch
 18435    intro x hx v hn
 18436    by_cases hv : v = 0
 18437    · simp [hv, tensorQuad]
 18438    · obtain ⟨screen, harea⟩ := hmatch x hx v hv hn
 18439      exact constant_entropy_affine_area_matching_ricci_null_zero U hU g Gamma hg hG
 18440        P hP htrace hconst x v hx screen (ht x hx) eta heta harea
 18441  
 18442  /-- At zero Ricci contraction, nonnegative matter cannot compensate positive Fisher. -/
 18443  theorem zero_ricci_nonnegative_matter_forces_zero_variation
 18444      (p : ι → ℝ) (dp : ι → Coordinate4) (hp : ∀ i, 0 < p i)
 18445      (v : Coordinate4) (eta ricci matter : ℝ)
 18446      (hr : ricci = 0) (hm : 0 ≤ matter)
 18447      (hbalance : eta * ricci =
 18448        2*Real.pi*matter + tensorQuad (fisherTensorAt p dp) v) :
 18449      matter = 0 ∧ (fun i => covectorRead (dp i) v) = 0 := by
 18450    have hf := fisher_tensor_nonnegative p dp hp v
 18451    have hprod : 0 ≤ 2*Real.pi*matter := mul_nonneg (by positivity) hm
 18452    rw [hr, mul_zero] at hbalance
 18453    have hfzero : tensorQuad (fisherTensorAt p dp) v = 0 := by linarith
 18454    have hmzero : matter = 0 := by nlinarith [Real.pi_pos]
 18455    exact ⟨hmzero, (fisher_tensor_null_iff p dp hp v).mp hfzero⟩
 18456  
 18457  
 18458  #print axioms linear_map_zero_of_eta_null
 18459  #print axioms linear_map_zero_of_lorentz_null
 18460  #print axioms quadratic_limit_forces_zero_derivative
 18461  #print axioms probabilityEntropyField
 18462  #print axioms probability_entropy_smooth
 18463  #print axioms affine_area_matching_entropy_quadratic_limit
 18464  #print axioms affine_area_matching_entropy_derivative_zero
 18465  #print axioms UniversalAffineAreaMatching
 18466  #print axioms universal_affine_area_matching_entropy_fderiv_zero
 18467  #print axioms universal_affine_area_matching_entropy_constant
 18468  #print axioms constant_entropy_affine_area_matching_ricci_null_zero
 18469  #print axioms universal_affine_area_matching_ricci_null_zero
 18470  #print axioms zero_ricci_nonnegative_matter_forces_zero_variation
 18471  end
 18472  end ChatgptAudit.AffineObstruction
 18473  ''',
 18474      "TGLExt/SignedCovectorCoverage.lean":
 18475  r'''-- ---------------------------------------------------------------------
 18476  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 18477  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 18478  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 18479  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 18480  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 18481  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 18482  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 18483  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 18484  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 18485  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 18486  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 18487  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 18488  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 18489  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 18490  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 18491  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 18492  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 18493  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 18494  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 18495  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 18496  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 18497  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 18498  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 18499  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 18500  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 18501  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 18502  -- ---------------------------------------------------------------------
 18503  import TGLExt.GeneralMetricEinstein
 18504  import TGLExt.CoherentScalarStress
 18505  
 18506  set_option autoImplicit false
 18507  set_option maxHeartbeats 3500000
 18508  namespace ChatgptAudit.SignedCoverage
 18509  open Matrix Set TGLExt ChatgptAudit.GeneralMetric ChatgptAudit.Coherent023
 18510  open scoped ContDiff
 18511  noncomputable section
 18512  
 18513  def traceReverse (g gi A : Tensor4) : Tensor4 :=
 18514    A - (Matrix.trace (gi * A) / 2) • g
 18515  
 18516  def plusCovector (A : Tensor4) (i : Fin 4) : Coordinate4 :=
 18517    fun j => (A i j + if i = j then 1 else 0) / 2
 18518  
 18519  def minusCovector (A : Tensor4) (i : Fin 4) : Coordinate4 :=
 18520    fun j => (A i j - if i = j then 1 else 0) / 2
 18521  
 18522  theorem polarization_pair_entry (A : Tensor4) (i j k : Fin 4) :
 18523      (Matrix.vecMulVec (plusCovector A i) (plusCovector A i) -
 18524        Matrix.vecMulVec (minusCovector A i) (minusCovector A i)) j k =
 18525      (A i j * (if i=k then 1 else 0) + (if i=j then 1 else 0) * A i k) / 2 := by
 18526    simp only [Matrix.sub_apply, Matrix.vecMulVec, Matrix.of_apply, plusCovector, minusCovector]
 18527    ring
 18528  
 18529  theorem signed_polarization (A : Tensor4) (hs : Aᵀ=A) :
 18530      (∑ i : Fin 4, (Matrix.vecMulVec (plusCovector A i) (plusCovector A i) -
 18531        Matrix.vecMulVec (minusCovector A i) (minusCovector A i))) = A := by
 18532    ext j k
 18533    simp only [Matrix.sum_apply, polarization_pair_entry, add_div, Finset.sum_add_distrib]
 18534    simp only [mul_ite, ite_mul, mul_one, mul_zero, one_mul, zero_mul]
 18535    rw [← Finset.sum_div, ← Finset.sum_div]
 18536    simp only [Finset.sum_ite_eq', Finset.mem_univ, if_true]
 18537    have h := congrArg (fun M : Tensor4 => M j k) hs
 18538    simp only [Matrix.transpose_apply] at h
 18539    rw [h]
 18540    ring
 18541  
 18542  theorem trace_reverse_symmetric (g gi A : Tensor4) (hg : gᵀ=g) (hA : Aᵀ=A) :
 18543      (traceReverse g gi A)ᵀ=traceReverse g gi A := by
 18544    simp only [traceReverse, Matrix.transpose_sub, Matrix.transpose_smul, hg, hA]
 18545  
 18546  theorem trace_reverse_add (g gi A B : Tensor4) :
 18547      traceReverse g gi (A+B)=traceReverse g gi A+traceReverse g gi B := by
 18548    simp only [traceReverse, Matrix.mul_add, Matrix.trace_add, add_div, add_smul]
 18549    abel
 18550  
 18551  theorem trace_reverse_sub (g gi A B : Tensor4) :
 18552      traceReverse g gi (A-B)=traceReverse g gi A-traceReverse g gi B := by
 18553    simp only [traceReverse, Matrix.mul_sub, Matrix.trace_sub, sub_div, sub_smul]
 18554    abel
 18555  
 18556  theorem trace_reverse_sum {ι : Type} [Fintype ι] (g gi : Tensor4) (A : ι → Tensor4) :
 18557      traceReverse g gi (∑ i, A i)=∑ i, traceReverse g gi (A i) := by
 18558    simp only [traceReverse, Matrix.mul_sum, Matrix.trace_sum, Finset.sum_div,
 18559      Finset.sum_smul, Finset.sum_sub_distrib]
 18560  
 18561  theorem trace_reverse_trace (g gi A : Tensor4) (hi : gi*g=1) :
 18562      Matrix.trace (gi*traceReverse g gi A) = -Matrix.trace (gi*A) := by
 18563    simp only [traceReverse, Matrix.mul_sub, Matrix.mul_smul, Matrix.trace_sub,
 18564      Matrix.trace_smul, hi]
 18565    norm_num
 18566    ring
 18567  
 18568  theorem trace_reverse_involutive (g gi A : Tensor4) (hi : gi*g=1) :
 18569      traceReverse g gi (traceReverse g gi A)=A := by
 18570    rw [traceReverse, trace_reverse_trace g gi A hi]
 18571    simp only [traceReverse, neg_div, neg_smul]
 18572    abel
 18573  
 18574  theorem trace_outer_is_quad (gi : Tensor4) (w : Coordinate4) :
 18575      Matrix.trace (gi*Matrix.vecMulVec w w)=tensorQuad gi w := by
 18576    rw [Matrix.mul_vecMulVec, Matrix.trace_vecMulVec, dotProduct_comm]
 18577    rfl
 18578  
 18579  theorem trace_reverse_outer (g gi : Tensor4) (w : Coordinate4) :
 18580      traceReverse g gi (Matrix.vecMulVec w w)=covectorStress g gi w 1 := by
 18581    simp only [traceReverse, trace_outer_is_quad, covectorStress, one_smul]
 18582  
 18583  theorem signed_pair_stress (g gi A : Tensor4) (i : Fin 4) :
 18584      covectorStress g gi (plusCovector A i) 1 +
 18585        covectorStress g gi (minusCovector A i) (-1) =
 18586      traceReverse g gi (Matrix.vecMulVec (plusCovector A i) (plusCovector A i) -
 18587        Matrix.vecMulVec (minusCovector A i) (minusCovector A i)) := by
 18588    rw [trace_reverse_sub, trace_reverse_outer, trace_reverse_outer]
 18589    simp only [covectorStress, one_smul, neg_one_smul, sub_eq_add_neg]
 18590  
 18591  def signedStress (g gi A : Tensor4) : Tensor4 :=
 18592    ∑ i : Fin 4, (covectorStress g gi (plusCovector A i) 1 +
 18593      covectorStress g gi (minusCovector A i) (-1))
 18594  
 18595  theorem signed_stress_is_trace_reverse (g gi A : Tensor4) (hA : Aᵀ=A) :
 18596      signedStress g gi A=traceReverse g gi A := by
 18597    unfold signedStress
 18598    simp only [signed_pair_stress]
 18599    rw [← trace_reverse_sum, signed_polarization A hA]
 18600  
 18601  theorem every_symmetric_source_has_eight_covectors (g gi T : Tensor4)
 18602      (hi : gi*g=1) (hg : gᵀ=g) (hT : Tᵀ=T) :
 18603      signedStress g gi (traceReverse g gi T)=T := by
 18604    rw [signed_stress_is_trace_reverse g gi _ (trace_reverse_symmetric g gi T hg hT),
 18605      trace_reverse_involutive g gi T hi]
 18606  
 18607  theorem plus_covector_smooth (U : Set Coordinate4) (A : TensorField4)
 18608      (hA : SmoothMatrixOn U A) (i : Fin 4) :
 18609      SmoothVectorOn U (fun x => plusCovector (A x) i) := by
 18610    intro j
 18611    exact ((hA i j).add contDiffOn_const).div_const 2
 18612  
 18613  theorem minus_covector_smooth (U : Set Coordinate4) (A : TensorField4)
 18614      (hA : SmoothMatrixOn U A) (i : Fin 4) :
 18615      SmoothVectorOn U (fun x => minusCovector (A x) i) := by
 18616    intro j
 18617    exact ((hA i j).sub contDiffOn_const).div_const 2
 18618  
 18619  theorem trace_reverse_field_smooth (U : Set Coordinate4) (g gi A : TensorField4)
 18620      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gi) (hA : SmoothMatrixOn U A) :
 18621      SmoothMatrixOn U (fun x => traceReverse (g x) (gi x) (A x)) := by
 18622    have hprod := SmoothMatrixOn.mul U gi A hgi hA
 18623    have hsum : ContDiffOn ℝ ∞ (fun x => ∑ i : Fin 4, (gi x*A x) i i) U := by
 18624      apply ContDiffOn.sum
 18625      intro i _
 18626      exact hprod i i
 18627    have ht : ContDiffOn ℝ ∞ (fun x => Matrix.trace (gi x*A x)/2) U := by
 18628      simpa only [Matrix.trace, Matrix.diag] using hsum.div_const 2
 18629    intro i j
 18630    exact (hA i j).sub (ht.mul (hg i j))
 18631  
 18632  theorem smooth_metric_source_has_smooth_eight_covectors
 18633      (U : Set Coordinate4) (g T : TensorField4)
 18634      (hg : SmoothMatrixOn U g) (hT : SmoothMatrixOn U T)
 18635      (hLor : ∀ x∈U, LorentzByCongruence (g x)) :
 18636      (∀ i, SmoothVectorOn U
 18637        (fun x => plusCovector (traceReverse (g x) (metricInverse g x) (T x)) i)) ∧
 18638      (∀ i, SmoothVectorOn U
 18639        (fun x => minusCovector (traceReverse (g x) (metricInverse g x) (T x)) i)) := by
 18640    have hf := trace_reverse_field_smooth U g (metricInverse g) T hg
 18641      (constructed_metric_inverse_smooth U g hg hLor) hT
 18642    exact ⟨fun i => plus_covector_smooth U _ hf i, fun i => minus_covector_smooth U _ hf i⟩
 18643  
 18644  theorem every_smooth_lorentz_source_is_represented
 18645      (U : Set Coordinate4) (g T : TensorField4)
 18646      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 18647      (hT : ∀ x∈U, (T x)ᵀ=T x) :
 18648      ∀ x∈U, signedStress (g x) (metricInverse g x)
 18649        (traceReverse (g x) (metricInverse g x) (T x))=T x := by
 18650    intro x hx
 18651    exact every_symmetric_source_has_eight_covectors (g x) (metricInverse g x) (T x)
 18652      (constructed_metric_inverse_left g x (hLor x hx))
 18653      (lorentz_metric_symmetric (g x) (hLor x hx)) (hT x hx)
 18654  
 18655  #print axioms traceReverse
 18656  #print axioms plusCovector
 18657  #print axioms minusCovector
 18658  #print axioms polarization_pair_entry
 18659  #print axioms signed_polarization
 18660  #print axioms trace_reverse_symmetric
 18661  #print axioms trace_reverse_add
 18662  #print axioms trace_reverse_sub
 18663  #print axioms trace_reverse_sum
 18664  #print axioms trace_reverse_trace
 18665  #print axioms trace_reverse_involutive
 18666  #print axioms trace_outer_is_quad
 18667  #print axioms trace_reverse_outer
 18668  #print axioms signed_pair_stress
 18669  #print axioms signedStress
 18670  #print axioms signed_stress_is_trace_reverse
 18671  #print axioms every_symmetric_source_has_eight_covectors
 18672  #print axioms plus_covector_smooth
 18673  #print axioms minus_covector_smooth
 18674  #print axioms trace_reverse_field_smooth
 18675  #print axioms smooth_metric_source_has_smooth_eight_covectors
 18676  #print axioms every_smooth_lorentz_source_is_represented
 18677  end
 18678  end ChatgptAudit.SignedCoverage
 18679  ''',
 18680      "TGLExt/JointPreparationCovariance.lean":
 18681  r'''-- ---------------------------------------------------------------------
 18682  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 18683  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 18684  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 18685  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 18686  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 18687  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 18688  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 18689  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 18690  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 18691  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 18692  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 18693  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 18694  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 18695  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 18696  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 18697  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 18698  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 18699  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 18700  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 18701  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 18702  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 18703  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 18704  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 18705  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 18706  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 18707  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 18708  -- ---------------------------------------------------------------------
 18709  import TGLExt.JointUnitaryPreparation
 18710  import TGLExt.CoherentScalarStress
 18711  
 18712  set_option autoImplicit false
 18713  set_option maxHeartbeats 2800000
 18714  namespace ChatgptAudit.JointCovariance
 18715  open Matrix Set TGLExt ChatgptAudit.JointUnitary ChatgptAudit.Coherent023
 18716  noncomputable section
 18717  
 18718  def frameMetric (E g : Tensor4) : Tensor4 := Eᵀ*g*E
 18719  def frameInverse (D gi : Tensor4) : Tensor4 := D*gi*Dᵀ
 18720  def frameCovectors {ι : Type} (E : Tensor4) (w : ι → Coordinate4) : ι → Coordinate4 :=
 18721    fun j => Eᵀ *ᵥ w j
 18722  
 18723  theorem frame_covectors_identity {ι : Type} (w : ι → Coordinate4) :
 18724      frameCovectors 1 w=w := by
 18725    funext j
 18726    simp [frameCovectors]
 18727  
 18728  theorem frame_covectors_composition {ι : Type} (E F : Tensor4) (w : ι → Coordinate4) :
 18729      frameCovectors F (frameCovectors E w)=frameCovectors (E*F) w := by
 18730    funext j
 18731    simp only [frameCovectors, Matrix.mulVec_mulVec, Matrix.transpose_mul]
 18732  
 18733  theorem frame_covectors_recovered {ι : Type} (E D : Tensor4) (hED : E*D=1)
 18734      (w : ι → Coordinate4) : frameCovectors D (frameCovectors E w)=w := by
 18735    rw [frame_covectors_composition, hED, frame_covectors_identity]
 18736  
 18737  theorem transported_frequency {ι : Type} (E : Tensor4) (w : ι → Coordinate4)
 18738      (d : Coordinate4) (j : ι) :
 18739      covectorRead (frameCovectors E w j) d=covectorRead (w j) (E *ᵥ d) :=
 18740    covector_read_change_basis E (w j) d
 18741  
 18742  theorem transported_null_direction (E g : Tensor4) (d : Coordinate4) :
 18743      tensorQuad (frameMetric E g) d=0 ↔ tensorQuad g (E *ᵥ d)=0 := by
 18744    rw [frameMetric, tensorQuad_congruence]
 18745  
 18746  theorem transported_inverse_is_inverse (E D g gi : Tensor4)
 18747      (hED : E*D=1) (hDE : D*E=1) (hgi : gi*g=1) :
 18748      frameInverse D gi * frameMetric E g=1 := by
 18749    unfold frameInverse frameMetric
 18750    have ht : Dᵀ*Eᵀ=1 := by rw [← Matrix.transpose_mul, hED, Matrix.transpose_one]
 18751    calc
 18752      (D*gi*Dᵀ)*(Eᵀ*g*E)=D*gi*(Dᵀ*Eᵀ)*g*E := by noncomm_ring
 18753      _ = 1 := by rw [ht, mul_one, mul_assoc D gi g, hgi, mul_one, hDE]
 18754  
 18755  theorem transported_inverse_quad (E D gi : Tensor4) (hED : E*D=1) (w : Coordinate4) :
 18756      tensorQuad (frameInverse D gi) (Eᵀ *ᵥ w)=tensorQuad gi w := by
 18757    have he : frameInverse D gi=(Dᵀ)ᵀ*gi*Dᵀ := by simp [frameInverse]
 18758    rw [he, tensorQuad_congruence, Matrix.mulVec_mulVec, ← Matrix.transpose_mul,
 18759      hED, Matrix.transpose_one, Matrix.one_mulVec]
 18760  
 18761  theorem transported_covector_stress (E D g gi : Tensor4) (hED : E*D=1)
 18762      (w : Coordinate4) (coupling : ℝ) :
 18763      covectorStress (frameMetric E g) (frameInverse D gi) (Eᵀ *ᵥ w) coupling =
 18764        Eᵀ * covectorStress g gi w coupling * E := by
 18765    simp only [covectorStress, transported_inverse_quad E D gi hED w,
 18766      outer_tensor_change_basis, frameMetric, Matrix.mul_smul, Matrix.smul_mul,
 18767      Matrix.mul_sub, Matrix.sub_mul]
 18768  
 18769  variable {ι : Type} [Fintype ι]
 18770  
 18771  theorem transported_finite_source (E D g gi : Tensor4) (hED : E*D=1)
 18772      (w : ι → Coordinate4) (weight coupling : ι → ℝ) :
 18773      (∑ j, weight j • covectorStress (frameMetric E g) (frameInverse D gi)
 18774        (frameCovectors E w j) (coupling j)) =
 18775        Eᵀ * (∑ j, weight j • covectorStress g gi (w j) (coupling j)) * E := by
 18776    simp only [frameCovectors, transported_covector_stress E D g gi hED,
 18777      Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul]
 18778  
 18779  theorem joint_curve_frame_covariance (C : UnitaryLabelData ι) (E : Tensor4)
 18780      (w : ι → Coordinate4) (d : Coordinate4) :
 18781      jointCovectorCurve C (frameCovectors E w) d=jointCovectorCurve C w (E *ᵥ d) := by
 18782    unfold jointCovectorCurve
 18783    congr 1
 18784    funext j
 18785    exact transported_frequency E w d j
 18786  
 18787  theorem joint_weights_frame_covariance (C : UnitaryLabelData ι) (E : Tensor4)
 18788      (w : ι → Coordinate4) (d : Coordinate4) (t : ℝ) :
 18789      (jointCovectorCurve C (frameCovectors E w) d).weights t =
 18790        (jointCovectorCurve C w (E *ᵥ d)).weights t := by
 18791    rw [joint_curve_frame_covariance]
 18792  
 18793  theorem joint_response_frame_covariance (C : UnitaryLabelData ι) (E : Tensor4)
 18794      (w : ι → Coordinate4) (d : Coordinate4) :
 18795      jointResponse C (fun j => covectorRead (frameCovectors E w j) d) =
 18796        jointResponse C (fun j => covectorRead (w j) (E *ᵥ d)) := by
 18797    congr 1
 18798    funext j
 18799    exact transported_frequency E w d j
 18800  
 18801  theorem joint_flow_frame_covariance [DecidableEq ι] (C : UnitaryLabelData ι)
 18802      (E : Tensor4) (w : ι → Coordinate4) (d : Coordinate4) (t : ℝ) :
 18803      jointBlockFlow C (fun j => covectorRead (frameCovectors E w j) d) t =
 18804        jointBlockFlow C (fun j => covectorRead (w j) (E *ᵥ d)) t := by
 18805    congr 1
 18806    funext j
 18807    exact transported_frequency E w d j
 18808  
 18809  theorem joint_amplitude_frame_covariance (C : UnitaryLabelData ι)
 18810      (E : Tensor4) (w : ι → Coordinate4) (d : Coordinate4) (t : ℝ) :
 18811      jointBlockAmplitude C (fun j => covectorRead (frameCovectors E w j) d) t =
 18812        jointBlockAmplitude C (fun j => covectorRead (w j) (E *ᵥ d)) t := by
 18813    congr 1
 18814    funext j
 18815    exact transported_frequency E w d j
 18816  
 18817  #print axioms frameMetric
 18818  #print axioms frameInverse
 18819  #print axioms frameCovectors
 18820  #print axioms frame_covectors_identity
 18821  #print axioms frame_covectors_composition
 18822  #print axioms frame_covectors_recovered
 18823  #print axioms transported_frequency
 18824  #print axioms transported_null_direction
 18825  #print axioms transported_inverse_is_inverse
 18826  #print axioms transported_inverse_quad
 18827  #print axioms transported_covector_stress
 18828  #print axioms transported_finite_source
 18829  #print axioms joint_curve_frame_covariance
 18830  #print axioms joint_weights_frame_covariance
 18831  #print axioms joint_response_frame_covariance
 18832  #print axioms joint_flow_frame_covariance
 18833  #print axioms joint_amplitude_frame_covariance
 18834  end
 18835  end ChatgptAudit.JointCovariance
 18836  ''',
 18837      "TGLExt/StaticDynamicMixture.lean":
 18838  r'''-- ---------------------------------------------------------------------
 18839  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 18840  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 18841  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 18842  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 18843  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 18844  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 18845  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 18846  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 18847  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 18848  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 18849  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 18850  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 18851  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 18852  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 18853  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 18854  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 18855  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 18856  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 18857  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 18858  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 18859  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 18860  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 18861  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 18862  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 18863  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 18864  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 18865  -- ---------------------------------------------------------------------
 18866  import TGLExt.JointUnitaryPreparation
 18867  
 18868  set_option autoImplicit false
 18869  set_option maxHeartbeats 600000
 18870  namespace ChatgptAudit.StaticDynamic
 18871  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.JointUnitary
 18872  noncomputable section
 18873  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 18874  
 18875  def mixedWeights (q : ι → ℝ) (r : κ → ℝ) : ι ⊕ κ → ℝ :=
 18876    Sum.elim (fun i => (1/2 : ℝ) * q i) (fun j => (1/2 : ℝ) * r j)
 18877  
 18878  theorem mixed_weights_normalized (q : ι → ℝ) (r : κ → ℝ)
 18879      (hq : ∑ i, q i = 1) (hr : ∑ j, r j = 1) :
 18880      ∑ k, mixedWeights q r k = 1 := by
 18881    simp only [mixedWeights, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
 18882      ← Finset.mul_sum, hq, hr]
 18883    norm_num
 18884  
 18885  omit [Fintype ι] [Fintype κ] in
 18886  theorem mixed_weights_positive (q : ι → ℝ) (r : κ → ℝ)
 18887      (hq : ∀ i, 0 < q i) (hr : ∀ j, 0 < r j) :
 18888      ∀ k, 0 < mixedWeights q r k := by
 18889    intro k
 18890    cases k with
 18891    | inl i => exact mul_pos (by norm_num) (hq i)
 18892    | inr j => exact mul_pos (by norm_num) (hr j)
 18893  
 18894  omit [Fintype ι] [Fintype κ] in
 18895  theorem mixed_static_readout (q : ι → ℝ) (r : κ → ℝ) (i : ι) :
 18896      2 * mixedWeights q r (Sum.inl i) = q i := by
 18897    simp only [mixedWeights, Sum.elim_inl]
 18898    ring
 18899  
 18900  omit [Fintype ι] [Fintype κ] in
 18901  theorem mixed_dynamic_readout (q : ι → ℝ) (r : κ → ℝ) (j : κ) :
 18902      2 * mixedWeights q r (Sum.inr j) = r j := by
 18903    simp only [mixedWeights, Sum.elim_inr]
 18904    ring
 18905  
 18906  theorem dilation_tendsto_past :
 18907      Tendsto (fun t : ℝ => Real.sqrt 2 * t) (𝓝[<] 0) (𝓝[<] 0) := by
 18908    apply tendsto_nhdsWithin_iff.mpr
 18909    constructor
 18910    · have h : Tendsto (fun t : ℝ => Real.sqrt 2 * t) (𝓝 0) (𝓝 (Real.sqrt 2 * 0)) :=
 18911        tendsto_const_nhds.mul tendsto_id
 18912      simpa only [mul_zero] using h.mono_left nhdsWithin_le_nhds
 18913    · filter_upwards [self_mem_nhdsWithin] with t ht
 18914      exact mul_neg_of_pos_of_neg (Real.sqrt_pos.2 (by norm_num)) ht
 18915  
 18916  theorem dilated_weight_derivative {p : κ → ℝ} (X : DiagonalStateCurve p)
 18917      (t : ℝ) (j : κ)
 18918      (hd : HasDerivAt (fun s => X.weights s j) (X.tangent (Real.sqrt 2*t) j) (Real.sqrt 2*t)) :
 18919      HasDerivAt (fun s => (1/2 : ℝ) * X.weights (Real.sqrt 2*s) j)
 18920        ((1/2 : ℝ) * (X.tangent (Real.sqrt 2*t) j * Real.sqrt 2)) t := by
 18921    have hc : HasDerivAt (fun s => X.weights (Real.sqrt 2*s) j)
 18922        (X.tangent (Real.sqrt 2*t) j * Real.sqrt 2) t := by
 18923      simpa only [Function.comp_def, mul_one, one_mul, smul_eq_mul, mul_comm] using
 18924        hd.scomp t ((hasDerivAt_id t).const_mul (Real.sqrt 2))
 18925    exact hc.const_mul (1/2 : ℝ)
 18926  
 18927  def mixedCurve (q : ι → ℝ) (hq : ∑ i, q i = 1)
 18928      {p : κ → ℝ} (X : DiagonalStateCurve p) : DiagonalStateCurve (mixedWeights q p) where
 18929    weights := fun t => mixedWeights q (X.weights (Real.sqrt 2*t))
 18930    tangent := fun t => Sum.elim (fun _ => 0)
 18931      (fun j => (1/2 : ℝ) * (X.tangent (Real.sqrt 2*t) j * Real.sqrt 2))
 18932    at_zero := by
 18933      intro k
 18934      cases k <;> simp only [mixedWeights, Sum.elim_inl, Sum.elim_inr, mul_zero, X.at_zero]
 18935    trace_one := fun t => mixed_weights_normalized q _ hq (X.trace_one _)
 18936    derivative_zero := by
 18937      intro k
 18938      cases k with
 18939      | inl i => exact hasDerivAt_const 0 _
 18940      | inr j =>
 18941        exact dilated_weight_derivative X 0 j
 18942          (by simpa only [mul_zero] using X.derivative_zero j)
 18943    derivative_past := by
 18944      filter_upwards [dilation_tendsto_past.eventually X.derivative_past] with t ht
 18945      intro k
 18946      cases k with
 18947      | inl i => exact hasDerivAt_const t _
 18948      | inr j => exact dilated_weight_derivative X t j (ht j)
 18949    tangent_continuous := by
 18950      intro k
 18951      cases k with
 18952      | inl i => exact continuousAt_const
 18953      | inr j =>
 18954        have h : ContinuousAt (fun t : ℝ => Real.sqrt 2*t) 0 :=
 18955          continuousAt_const.mul continuousAt_id
 18956        have ht : ContinuousAt (fun t => X.tangent t j) (Real.sqrt 2*0) := by
 18957          simpa only [mul_zero] using X.tangent_continuous j
 18958        exact continuousAt_const.mul ((ht.comp h).mul continuousAt_const)
 18959  
 18960  theorem mixed_curve_positive_near (q : ι → ℝ) (hq : ∑ i, q i = 1)
 18961      {p : κ → ℝ} (X : DiagonalStateCurve p)
 18962      (hqp : ∀ i, 0 < q i) (hpp : ∀ j, 0 < p j) :
 18963      ∀ᶠ t in 𝓝 (0 : ℝ), ∀ k, 0 < (mixedCurve q hq X).weights t k :=
 18964    state_curve_positive_near (mixedCurve q hq X) (mixed_weights_positive q p hqp hpp)
 18965  
 18966  theorem mixed_tangent_zero (q : ι → ℝ) (hq : ∑ i, q i = 1)
 18967      {p : κ → ℝ} (X : DiagonalStateCurve p) (hz : X.tangent 0 = 0) :
 18968      (mixedCurve q hq X).tangent 0 = 0 := by
 18969    funext k
 18970    cases k <;> simp only [mixedCurve, Sum.elim_inl, Sum.elim_inr, mul_zero, hz,
 18971      Pi.zero_apply, zero_mul]
 18972  
 18973  theorem finite_entropy_scaled {ν : Type} [Fintype ν]
 18974      (r : ν → ℝ) (hr : ∑ j, r j = 1) (a : ℝ) :
 18975      finiteEntropy (fun j => a*r j) = a*finiteEntropy r - a*Real.log a := by
 18976    simp only [finiteEntropy, entropy_atom_scaled, Finset.sum_sub_distrib,
 18977      ← Finset.mul_sum, ← Finset.sum_mul, hr, mul_one]
 18978  
 18979  theorem mixed_entropy (q : ι → ℝ) (r : κ → ℝ)
 18980      (hq : ∑ i, q i = 1) (hr : ∑ j, r j = 1) :
 18981      finiteEntropy (mixedWeights q r) =
 18982        (1/2 : ℝ)*finiteEntropy q + (1/2 : ℝ)*finiteEntropy r - Real.log (1/2 : ℝ) := by
 18983    have he : finiteEntropy (mixedWeights q r) =
 18984        finiteEntropy (fun i => (1/2 : ℝ)*q i) + finiteEntropy (fun j => (1/2 : ℝ)*r j) := by
 18985      simp only [finiteEntropy, mixedWeights, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]
 18986    rw [he, finite_entropy_scaled q hq, finite_entropy_scaled r hr]
 18987    ring
 18988  
 18989  theorem mixed_entropy_increment (q : ι → ℝ) (hq : ∑ i, q i = 1)
 18990      {p : κ → ℝ} (X : DiagonalStateCurve p) (t : ℝ) :
 18991      finiteEntropy ((mixedCurve q hq X).weights t) - finiteEntropy (mixedWeights q p) =
 18992        (1/2 : ℝ)*(finiteEntropy (X.weights (Real.sqrt 2*t)) - finiteEntropy p) := by
 18993    change finiteEntropy (mixedWeights q (X.weights (Real.sqrt 2*t))) - _ = _
 18994    rw [mixed_entropy q _ hq (X.trace_one _),
 18995      mixed_entropy q p hq (state_curve_base_normalized X)]
 18996    ring
 18997  
 18998  theorem modular_scaled {ν : Type} [Fintype ν]
 18999      (p r : ν → ℝ) (hp : ∀ j, 0 < p j)
 19000      (hnp : ∑ j, p j = 1) (hnr : ∑ j, r j = 1) :
 19001      modularIncrement (fun j => (1/2 : ℝ)*p j) (fun j => (1/2 : ℝ)*r j) =
 19002        (1/2 : ℝ)*modularIncrement p r := by
 19003    have term (j : ν) :
 19004        ((1/2 : ℝ)*r j-(1/2 : ℝ)*p j)*(-Real.log ((1/2 : ℝ)*p j)) =
 19005        (1/2 : ℝ)*((r j-p j)*(-Real.log (p j))) -
 19006          (1/2 : ℝ)*(r j-p j)*Real.log (1/2 : ℝ) := by
 19007      rw [Real.log_mul (by norm_num : (1/2 : ℝ) ≠ 0) (ne_of_gt (hp j))]
 19008      ring
 19009    simp only [modularIncrement, term, Finset.sum_sub_distrib, ← Finset.mul_sum,
 19010      ← Finset.sum_mul, hnr, hnp, sub_self, mul_zero, zero_mul, sub_zero]
 19011  
 19012  theorem mixed_modular_increment (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19013      {p : κ → ℝ} (X : DiagonalStateCurve p) (hp : ∀ j, 0 < p j) (t : ℝ) :
 19014      modularIncrement (mixedWeights q p) ((mixedCurve q hq X).weights t) =
 19015        (1/2 : ℝ)*modularIncrement p (X.weights (Real.sqrt 2*t)) := by
 19016    have he : modularIncrement (mixedWeights q p) ((mixedCurve q hq X).weights t) =
 19017        modularIncrement (fun j => (1/2 : ℝ)*p j)
 19018          (fun j => (1/2 : ℝ)*X.weights (Real.sqrt 2*t) j) := by
 19019      simp only [modularIncrement, mixedCurve, mixedWeights, Fintype.sum_sum_type,
 19020        Sum.elim_inl, Sum.elim_inr, sub_self, zero_mul, Finset.sum_const_zero, zero_add]
````
