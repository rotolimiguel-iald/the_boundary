<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 23 de 542 · reading edition, part 23 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 26.615 a 27.883 do um.py; bytes [1656300, 1727335) da fonte (o original exato desta faixa: `curl -L -r 1656300-1727334 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0022.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0024.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0023.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 26615      exact ((canonical_conjugation_isometry P t).dist_eq _ _).trans (dist_comm _ _)
 26616    have h2 : dist (localPrefixOrbit P D N s) (localOrbit P D s) =
 26617        dist (localPrefix P D N) (localPotential P D) :=
 26618      (canonical_conjugation_isometry P s).dist_eq _ _
 26619    have h3 := dist_triangle (localOrbit P D t) (localPrefixOrbit P D N t) (localOrbit P D s)
 26620    have h4 := dist_triangle (localPrefixOrbit P D N t) (localPrefixOrbit P D N s) (localOrbit P D s)
 26621    have h5 := hloc ht
 26622    rw [h1] at h3
 26623    rw [h2] at h4
 26624    linarith
 26625  
 26626  #print axioms LocalInteractionData
 26627  #print axioms localPrefix
 26628  #print axioms localPotential
 26629  #print axioms normTail
 26630  #print axioms local_term_summable
 26631  #print axioms local_prefix_mem_level
 26632  #print axioms local_prefix_selfadjoint
 26633  #print axioms local_term_mem_factor
 26634  #print axioms local_prefix_mem_factor
 26635  #print axioms local_prefix_tendsto
 26636  #print axioms local_potential_selfadjoint
 26637  #print axioms local_potential_mem_factor
 26638  #print axioms local_potential_norm_bound
 26639  #print axioms local_prefix_uniform_bound
 26640  #print axioms norm_tail_nonnegative
 26641  #print axioms local_prefix_add_tail
 26642  #print axioms local_potential_sub_prefix
 26643  #print axioms local_cutoff_error
 26644  #print axioms norm_tail_as_remainder
 26645  #print axioms norm_tail_antitone
 26646  #print axioms norm_tail_tendsto
 26647  #print axioms local_prefix_difference
 26648  #print axioms localOrbit
 26649  #print axioms localPrefixOrbit
 26650  #print axioms local_prefix_orbit_continuous
 26651  #print axioms local_orbit_cutoff_error
 26652  #print axioms local_orbit_continuous
 26653  end
 26654  end ChatgptAudit.LocalInteraction
 26655  ''',
 26656      "TGLExt/SmoothSelectedAtlasGluing.lean":
 26657  r'''-- ---------------------------------------------------------------------
 26658  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26659  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26660  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26661  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26662  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26663  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26664  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26665  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26666  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26667  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26668  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26669  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26670  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26671  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26672  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26673  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26674  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26675  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26676  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26677  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26678  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26679  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26680  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26681  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26682  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26683  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26684  -- ---------------------------------------------------------------------
 26685  import TGLExt.FiniteEinsteinNaturality
 26686  import TGLExt.SelectedAtlasGluing
 26687  
 26688  set_option autoImplicit false
 26689  set_option maxHeartbeats 1000000
 26690  namespace ChatgptAudit.SmoothAtlasGluing
 26691  open Matrix Set TGLExt ChatgptAudit.FiniteCoordinates
 26692    ChatgptAudit.FiniteEinsteinNaturality ChatgptAudit.GeneralMetric
 26693    ChatgptAudit.GravitationalRecord ChatgptAudit.ChartGluing
 26694    ChatgptAudit.TopologicalGluing ChatgptAudit.SelectedAtlasGluing
 26695    ChatgptAudit.SelectedAtlas ChatgptAudit.JointCovariance
 26696  noncomputable section
 26697  
 26698  /-- A transition from chart j to chart i on actual open subdomains.
 26699  All points, not only the distinguished overlap point, agree in the underlying space.
 26700  The Einstein transformation is deliberately not a field of this structure. -/
 26701  structure SmoothRecordTransition {X ι : Type} [TopologicalSpace X]
 26702      (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
 26703      (S : ι → Set X) (chart : ∀ i, S i ≃ₜ U i) (i j : ι) where
 26704    source : Set Coordinate4
 26705    target : Set Coordinate4
 26706    change : SmoothCoordinateChange source target
 26707    source_subset : source ⊆ U j
 26708    target_subset : target ⊆ U i
 26709    same_point : ∀ x (hx : x ∈ source),
 26710      ((chart i).symm ⟨change.forward x, target_subset (change.forward_maps hx)⟩).val =
 26711        ((chart j).symm ⟨x, source_subset hx⟩).val
 26712    metric : EqOn (recordMetric (R j)) (pullbackMetric change (recordMetric (R i))) source
 26713    matter : EqOn (recordSource (R j)) (pullbackMetric change (recordSource (R i))) source
 26714  
 26715  theorem transition_same_coordinates {X ι : Type} [TopologicalSpace X]
 26716      (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
 26717      (S : ι → Set X) (chart : ∀ i, S i ≃ₜ U i) (i j : ι)
 26718      (D : SmoothRecordTransition U R S chart i j)
 26719      (p : X) (hi : p ∈ S i) (hj : p ∈ S j)
 26720      (hp : (chart j ⟨p,hj⟩).val ∈ D.source) :
 26721      D.change.forward (chart j ⟨p,hj⟩) = (chart i ⟨p,hi⟩).val := by
 26722    have he : (chart i).symm
 26723        ⟨D.change.forward (chart j ⟨p,hj⟩), D.target_subset (D.change.forward_maps hp)⟩ =
 26724          (⟨p,hi⟩ : S i) := by
 26725      apply Subtype.ext
 26726      have h := D.same_point (chart j ⟨p,hj⟩) hp
 26727      simpa using h
 26728    have h := congrArg (fun z : S i => (chart i z).val) he
 26729    simpa using h
 26730  
 26731  theorem transition_einstein {X ι : Type} [TopologicalSpace X]
 26732      (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
 26733      (S : ι → Set X) (chart : ∀ i, S i ≃ₜ U i) (i j : ι)
 26734      (D : SmoothRecordTransition U R S chart i j)
 26735      (x : Coordinate4) (hx : x ∈ D.source) :
 26736      recordEinstein (R j) x = frameMetric (changeJacobian D.change x)
 26737        (recordEinstein (R i) (D.change.forward x)) := by
 26738    have hg : SmoothMatrixOn D.target (recordMetric (R i)) :=
 26739      fun a b => (record_metric_smooth (R i) a b).mono D.target_subset
 26740    have hl : ∀ y ∈ D.target, LorentzByCongruence (recordMetric (R i) y) :=
 26741      fun y hy => record_metric_lorentz (R i) y (D.target_subset hy)
 26742    exact einstein_finite_overlap_transformation D.change (recordMetric (R i))
 26743      (recordMetric (R j)) hg hl D.metric x hx
 26744  
 26745  theorem transition_supplies_tensor_match {X ι : Type} [TopologicalSpace X]
 26746      (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
 26747      (S : ι → Set X) (chart : ∀ i, S i ≃ₜ U i) (i j : ι)
 26748      (D : SmoothRecordTransition U R S chart i j)
 26749      (p : X) (hi : p ∈ S i) (hj : p ∈ S j)
 26750      (hp : (chart j ⟨p,hj⟩).val ∈ D.source) :
 26751      ∃ F : Tensor4, F.det ≠ 0 ∧
 26752        recordMetric (R j) (chart j ⟨p,hj⟩) =
 26753          frameMetric F (recordMetric (R i) (chart i ⟨p,hi⟩)) ∧
 26754        recordSource (R j) (chart j ⟨p,hj⟩) =
 26755          frameMetric F (recordSource (R i) (chart i ⟨p,hi⟩)) ∧
 26756        recordEinstein (R j) (chart j ⟨p,hj⟩) =
 26757          frameMetric F (recordEinstein (R i) (chart i ⟨p,hi⟩)) := by
 26758    have hcoord := transition_same_coordinates U R S chart i j D p hi hj hp
 26759    refine ⟨changeJacobian D.change (chart j ⟨p,hj⟩),
 26760      change_jacobian_det_ne_zero D.change _ hp, ?_, ?_, ?_⟩
 26761    · have h := D.metric hp
 26762      change recordMetric (R j) (chart j ⟨p,hj⟩) =
 26763        frameMetric (changeJacobian D.change (chart j ⟨p,hj⟩))
 26764          (recordMetric (R i) (D.change.forward (chart j ⟨p,hj⟩))) at h
 26765      rwa [hcoord] at h
 26766    · have h := D.matter hp
 26767      change recordSource (R j) (chart j ⟨p,hj⟩) =
 26768        frameMetric (changeJacobian D.change (chart j ⟨p,hj⟩))
 26769          (recordSource (R i) (D.change.forward (chart j ⟨p,hj⟩))) at h
 26770      rwa [hcoord] at h
 26771    · have h := transition_einstein U R S chart i j D _ hp
 26772      rwa [hcoord] at h
 26773  
 26774  /-- Decoding preserves the same geometric transition because the decoded fields
 26775  agree on each chart domain. No new physical laws are imposed on representatives. -/
 26776  def decodedTransition {X ι : Type} [TopologicalSpace X]
 26777      (U : ι → Set Coordinate4) [∀ i, Nonempty (U i)]
 26778      (R : ∀ i, GravitationalResponseRecord (U i))
 26779      (S : ι → Set X) (chart : ∀ i, S i ≃ₜ U i) (i j : ι)
 26780      (D : SmoothRecordTransition U R S chart i j) (t : ℝ) (ht : t ≠ 0) :
 26781      SmoothRecordTransition U (fun i => decodedFromCharacter t (R i)) S chart i j where
 26782    source := D.source
 26783    target := D.target
 26784    change := D.change
 26785    source_subset := D.source_subset
 26786    target_subset := D.target_subset
 26787    same_point := D.same_point
 26788    metric := by
 26789      intro x hx
 26790      have hi := character_reconstructs_metric_and_source t ht (R i)
 26791      have hj := character_reconstructs_metric_and_source t ht (R j)
 26792      change EqOn (recordMetric (decodedFromCharacter t (R i))) (recordMetric (R i)) (U i) ∧
 26793        EqOn (recordSource (decodedFromCharacter t (R i))) (recordSource (R i)) (U i) at hi
 26794      change EqOn (recordMetric (decodedFromCharacter t (R j))) (recordMetric (R j)) (U j) ∧
 26795        EqOn (recordSource (decodedFromCharacter t (R j))) (recordSource (R j)) (U j) at hj
 26796      change recordMetric (decodedFromCharacter t (R j)) x =
 26797        (changeJacobian D.change x)ᵀ *
 26798          recordMetric (decodedFromCharacter t (R i)) (D.change.forward x) *
 26799            changeJacobian D.change x
 26800      rw [hj.1 (D.source_subset hx),hi.1 (D.target_subset (D.change.forward_maps hx))]
 26801      exact D.metric hx
 26802    matter := by
 26803      intro x hx
 26804      have hi := character_reconstructs_metric_and_source t ht (R i)
 26805      have hj := character_reconstructs_metric_and_source t ht (R j)
 26806      change EqOn (recordMetric (decodedFromCharacter t (R i))) (recordMetric (R i)) (U i) ∧
 26807        EqOn (recordSource (decodedFromCharacter t (R i))) (recordSource (R i)) (U i) at hi
 26808      change EqOn (recordMetric (decodedFromCharacter t (R j))) (recordMetric (R j)) (U j) ∧
 26809        EqOn (recordSource (decodedFromCharacter t (R j))) (recordSource (R j)) (U j) at hj
 26810      change recordSource (decodedFromCharacter t (R j)) x =
 26811        (changeJacobian D.change x)ᵀ *
 26812          recordSource (decodedFromCharacter t (R i)) (D.change.forward x) *
 26813            changeJacobian D.change x
 26814      rw [hj.2 (D.source_subset hx),hi.2 (D.target_subset (D.change.forward_maps hx))]
 26815      exact D.matter hx
 26816  
 26817  theorem connected_smooth_atlas_einstein {X ι : Type}
 26818      [TopologicalSpace X] [PreconnectedSpace X]
 26819      (eta : ℝ) (heta : eta ≠ 0) (C : ι → AreaChart eta) (anchor : ι)
 26820      (S : ι → Set X) (hopen : ∀ i, IsOpen (S i))
 26821      (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
 26822      (chart : ∀ i, S i ≃ₜ (C i).domain)
 26823      (htransitions : ∀ i j p (_hi : p ∈ S i) (hj : p ∈ S j),
 26824        ∃ D : SmoothRecordTransition (fun i => (C i).domain)
 26825          (fun i => (C i).record) S chart i j, (chart j ⟨p,hj⟩).val ∈ D.source) :
 26826      ∃! a : ℝ, ∀ i x, x ∈ (C i).domain →
 26827        recordEinstein (C i).record x + a • recordMetric (C i).record x =
 26828          (2*Real.pi/eta) • recordSource (C i).record x := by
 26829    apply connected_chart_cover_einstein eta heta C anchor S hopen hcover hne chart
 26830    intro i j p hi hj
 26831    obtain ⟨D,hD⟩ := htransitions i j p hi hj
 26832    exact transition_supplies_tensor_match _ _ S chart i j D p hi hj hD
 26833  
 26834  theorem selected_connected_smooth_atlas_einstein {X ι : Type}
 26835      [TopologicalSpace X] [PreconnectedSpace X]
 26836      (eta : ℝ) (heta : eta ≠ 0) (C : ι → AreaChart eta)
 26837      [∀ i, Nonempty (C i).domain]
 26838      (t : ℝ) (ht : t ≠ 0) (anchor : ι)
 26839      (S : ι → Set X) (hopen : ∀ i, IsOpen (S i))
 26840      (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
 26841      (chart : ∀ i, S i ≃ₜ (C i).domain)
 26842      (htransitions : ∀ i j p (_hi : p ∈ S i) (hj : p ∈ S j),
 26843        ∃ D : SmoothRecordTransition (fun i => (C i).domain)
 26844          (fun i => (C i).record) S chart i j, (chart j ⟨p,hj⟩).val ∈ D.source) :
 26845      ∃! a : ℝ, ∀ i x, x ∈ (C i).domain →
 26846        recordEinstein (decodedFromCharacter t (C i).record) x +
 26847          a • recordMetric (decodedFromCharacter t (C i).record) x =
 26848            (2*Real.pi/eta) • recordSource (decodedFromCharacter t (C i).record) x := by
 26849    apply selected_connected_atlas_einstein eta heta C t ht anchor S hopen hcover hne chart
 26850    intro i j p hi hj
 26851    obtain ⟨D,hD⟩ := htransitions i j p hi hj
 26852    exact transition_supplies_tensor_match _ _ S chart i j D p hi hj hD
 26853  
 26854  #print axioms SmoothRecordTransition
 26855  #print axioms transition_same_coordinates
 26856  #print axioms transition_einstein
 26857  #print axioms transition_supplies_tensor_match
 26858  #print axioms decodedTransition
 26859  #print axioms connected_smooth_atlas_einstein
 26860  #print axioms selected_connected_smooth_atlas_einstein
 26861  end
 26862  end ChatgptAudit.SmoothAtlasGluing
 26863  ''',
 26864      "TGLExt/CentralScalarPhase.lean":
 26865  r'''-- ---------------------------------------------------------------------
 26866  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 26867  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 26868  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 26869  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 26870  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 26871  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 26872  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 26873  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 26874  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 26875  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 26876  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 26877  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 26878  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 26879  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 26880  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 26881  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 26882  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 26883  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 26884  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 26885  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 26886  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 26887  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 26888  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 26889  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 26890  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 26891  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 26892  -- ---------------------------------------------------------------------
 26893  import TGLExt.UnitaryDuhamel
 26894  import TGLExt.CanonicalCocycleDerivative
 26895  import Mathlib.Analysis.Complex.RealDeriv
 26896  import Mathlib.Analysis.SpecialFunctions.Pow.Complex
 26897  
 26898  set_option autoImplicit false
 26899  set_option maxHeartbeats 1000000
 26900  namespace ChatgptAudit.CentralPhase
 26901  open TGLExt Filter Topology ChatgptAudit.UnitaryDuhamel ChatgptAudit.CocycleDerivative
 26902  noncomputable section
 26903  
 26904  def scalarPhase (a t : ℝ) : ℂ := Complex.exp (((-t*a : ℝ) : ℂ)*Complex.I)
 26905  
 26906  def shifted {P : SiteProfile} (u : ℝ → Operator P) (a t : ℝ) : Operator P :=
 26907    scalarPhase a t • u t
 26908  
 26909  def normalizedShift {P : SiteProfile} (u : ℝ → Operator P) (Z t : ℝ) : Operator P :=
 26910    shifted u (Real.log Z) t
 26911  
 26912  theorem scalar_phase_zero (a : ℝ) : scalarPhase a 0 = 1 := by simp [scalarPhase]
 26913  
 26914  theorem scalar_phase_add (a s t : ℝ) :
 26915      scalarPhase a (s+t) = scalarPhase a s * scalarPhase a t := by
 26916    unfold scalarPhase
 26917    rw [← Complex.exp_add]
 26918    congr 1
 26919    push_cast
 26920    ring
 26921  
 26922  theorem scalar_phase_star (a t : ℝ) :
 26923      star (scalarPhase a t) = scalarPhase a (-t) := by
 26924    unfold scalarPhase
 26925    simp only [Complex.star_def,← Complex.exp_conj,map_mul,Complex.conj_ofReal,Complex.conj_I]
 26926    congr 1
 26927    push_cast
 26928    ring
 26929  
 26930  theorem scalar_phase_unitary (a t : ℝ) : scalarPhase a t ∈ unitary ℂ := by
 26931    rw [Unitary.mem_iff,scalar_phase_star]
 26932    constructor
 26933    · rw [← scalar_phase_add,neg_add_cancel,scalar_phase_zero]
 26934    · rw [← scalar_phase_add,add_neg_cancel,scalar_phase_zero]
 26935  
 26936  theorem scalar_phase_continuous (a : ℝ) : Continuous (scalarPhase a) := by
 26937    unfold scalarPhase
 26938    fun_prop
 26939  
 26940  theorem scalar_phase_derivative (a t : ℝ) :
 26941      HasDerivAt (scalarPhase a)
 26942        (scalarPhase a t * (-(a : ℂ)*Complex.I)) t := by
 26943    have h := ((((hasDerivAt_id t).neg.mul_const a).ofReal_comp).mul_const Complex.I).cexp
 26944    convert! h using 1
 26945    simp [scalarPhase,Pi.neg_apply]
 26946  
 26947  theorem shifted_zero {P : SiteProfile} (u : ℝ → Operator P) (a : ℝ)
 26948      (h0 : u 0 = 1) : shifted u a 0 = 1 := by
 26949    simp only [shifted,scalar_phase_zero,h0,one_smul]
 26950  
 26951  theorem shifted_unitary {P : SiteProfile} (u : ℝ → Operator P) (a t : ℝ)
 26952      (hu : u t ∈ unitary _) : shifted u a t ∈ unitary _ :=
 26953    Unitary.smul_mem_of_mem (scalar_phase_unitary a t) hu
 26954  
 26955  theorem shifted_continuous {P : SiteProfile} (u : ℝ → Operator P) (a : ℝ)
 26956      (hu : Continuous u) : Continuous (shifted u a) :=
 26957    (scalar_phase_continuous a).smul hu
 26958  
 26959  theorem shifted_twisted (P : SiteProfile) (u : ℝ → Operator P) (a : ℝ)
 26960      (hu : ∀ s t : ℝ, u (s+t) = u s * modularConjugation P s (u t)) (s t : ℝ) :
 26961      shifted u a (s+t) =
 26962        shifted u a s * modularConjugation P s (shifted u a t) := by
 26963    simp only [shifted,scalar_phase_add,hu s t,map_smul,smul_mul_assoc,
 26964      mul_smul_comm,smul_smul]
 26965    rw [mul_comm (scalarPhase a s) (scalarPhase a t)]
 26966  
 26967  theorem shifted_adjoint_action {P : SiteProfile} (u : ℝ → Operator P) (a t : ℝ)
 26968      (A : Operator P) :
 26969      shifted u a t * A * star (shifted u a t) = u t * A * star (u t) := by
 26970    have h := (Unitary.mem_iff.mp (scalar_phase_unitary a t)).1
 26971    simp only [shifted,star_smul,smul_mul_assoc,mul_smul_comm,smul_smul,h,one_smul]
 26972  
 26973  theorem shifted_modular_action (P : SiteProfile) (u : ℝ → Operator P)
 26974      (a t : ℝ) (A : Operator P) :
 26975      shifted u a t * modularConjugation P t A * star (shifted u a t) =
 26976        u t * modularConjugation P t A * star (u t) :=
 26977    shifted_adjoint_action u a t _
 26978  
 26979  theorem shifted_generator {P : SiteProfile} (u : ℝ → Operator P)
 26980      (V : Operator P) (a : ℝ) (h0 : u 0 = 1)
 26981      (hd : HasDerivAt u (Complex.I • V) 0) :
 26982      HasDerivAt (shifted u a) (Complex.I • (V-(a : ℂ) • 1)) 0 := by
 26983    have h := (scalar_phase_derivative a 0).smul hd
 26984    have he : Complex.I • V + (-(a : ℂ)*Complex.I) • (1 : Operator P) =
 26985        Complex.I • (V-(a : ℂ) • 1) := by
 26986      simp only [smul_sub,smul_smul,neg_mul,neg_smul]
 26987      rw [mul_comm (a : ℂ) Complex.I]
 26988      abel
 26989    convert! h using 1
 26990    simp only [scalar_phase_zero,h0,one_mul,one_smul,he]
 26991  
 26992  theorem shifted_generator_equation (P : SiteProfile) (u : ℝ → Operator P)
 26993      (V : Operator P) (a : ℝ) (h0 : u 0 = 1)
 26994      (hu : ∀ s t : ℝ, u (s+t) = u s * modularConjugation P s (u t))
 26995      (hd : HasDerivAt u (Complex.I • V) 0) (t : ℝ) :
 26996      HasDerivAt (shifted u a)
 26997        (shifted u a t * (Complex.I • modularConjugation P t (V-(a : ℂ) • 1))) t :=
 26998    canonical_cocycle_generator_equation P (shifted u a) (V-(a : ℂ) • 1)
 26999      (shifted_twisted P u a hu) (shifted_generator u V a h0 hd) t
 27000  
 27001  theorem scalar_phase_log_cpow (Z : ℝ) (hZ : 0 < Z) (t : ℝ) :
 27002      scalarPhase (Real.log Z) t = (Z : ℂ)^(-(t : ℂ)*Complex.I) := by
 27003    rw [Complex.cpow_def_of_ne_zero (Complex.ofReal_ne_zero.mpr (ne_of_gt hZ)),
 27004      ← Complex.ofReal_log (le_of_lt hZ)]
 27005    unfold scalarPhase
 27006    congr 1
 27007    push_cast
 27008    ring
 27009  
 27010  theorem normalized_shift_formula {P : SiteProfile} (u : ℝ → Operator P)
 27011      (Z : ℝ) (hZ : 0 < Z) (t : ℝ) :
 27012      normalizedShift u Z t = (Z : ℂ)^(-(t : ℂ)*Complex.I) • u t := by
 27013    rw [normalizedShift,shifted,scalar_phase_log_cpow Z hZ t]
 27014  
 27015  theorem normalized_shift_generator {P : SiteProfile} (u : ℝ → Operator P)
 27016      (V : Operator P) (Z : ℝ) (h0 : u 0 = 1)
 27017      (hd : HasDerivAt u (Complex.I • V) 0) :
 27018      HasDerivAt (normalizedShift u Z)
 27019        (Complex.I • (V-(Real.log Z : ℂ) • 1)) 0 :=
 27020    shifted_generator u V (Real.log Z) h0 hd
 27021  
 27022  theorem normalized_shift_modular_action (P : SiteProfile) (u : ℝ → Operator P)
 27023      (Z t : ℝ) (A : Operator P) :
 27024      normalizedShift u Z t * modularConjugation P t A * star (normalizedShift u Z t) =
 27025        u t * modularConjugation P t A * star (u t) :=
 27026    shifted_modular_action P u (Real.log Z) t A
 27027  
 27028  #print axioms scalarPhase
 27029  #print axioms shifted
 27030  #print axioms normalizedShift
 27031  #print axioms scalar_phase_zero
 27032  #print axioms scalar_phase_add
 27033  #print axioms scalar_phase_star
 27034  #print axioms scalar_phase_unitary
 27035  #print axioms scalar_phase_continuous
 27036  #print axioms scalar_phase_derivative
 27037  #print axioms shifted_zero
 27038  #print axioms shifted_unitary
 27039  #print axioms shifted_continuous
 27040  #print axioms shifted_twisted
 27041  #print axioms shifted_adjoint_action
 27042  #print axioms shifted_modular_action
 27043  #print axioms shifted_generator
 27044  #print axioms shifted_generator_equation
 27045  #print axioms scalar_phase_log_cpow
 27046  #print axioms normalized_shift_formula
 27047  #print axioms normalized_shift_generator
 27048  #print axioms normalized_shift_modular_action
 27049  end
 27050  end ChatgptAudit.CentralPhase
 27051  ''',
 27052      "TGLExt/UnitaryCocycleUniqueness.lean":
 27053  r'''-- ---------------------------------------------------------------------
 27054  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27055  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27056  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27057  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27058  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27059  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27060  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27061  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27062  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27063  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27064  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27065  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27066  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27067  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27068  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27069  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27070  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27071  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27072  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27073  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27074  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27075  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27076  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27077  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27078  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27079  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27080  -- ---------------------------------------------------------------------
 27081  import TGLExt.UnitaryDuhamel
 27082  import TGLExt.CanonicalCocycleDerivative
 27083  import Mathlib.Analysis.Calculus.Deriv.Star
 27084  import Mathlib.Analysis.Calculus.MeanValue
 27085  
 27086  set_option autoImplicit false
 27087  set_option maxHeartbeats 1000000
 27088  namespace ChatgptAudit.CocycleUniqueness
 27089  open TGLExt ChatgptAudit.UnitaryDuhamel ChatgptAudit.CocycleDerivative
 27090  noncomputable section
 27091  
 27092  theorem same_generator_product_derivative (P : SiteProfile)
 27093      (u v A : ℝ → Operator P) (hA : ∀ t, star (A t) = -A t)
 27094      (hu : ∀ t, HasDerivAt u (u t * A t) t)
 27095      (hv : ∀ t, HasDerivAt v (v t * A t) t) (t : ℝ) :
 27096      HasDerivAt (fun s => u s * star (v s)) 0 t := by
 27097    have hd := (hu t).mul ((hv t).star)
 27098    convert! hd using 1;
 27099      simp only [star_mul, hA t, neg_mul, mul_neg, mul_assoc, add_neg_cancel]
 27100  
 27101  theorem same_generator_product_constant (P : SiteProfile)
 27102      (u v A : ℝ → Operator P) (hA : ∀ t, star (A t) = -A t)
 27103      (hu : ∀ t, HasDerivAt u (u t * A t) t)
 27104      (hv : ∀ t, HasDerivAt v (v t * A t) t) (t : ℝ) :
 27105      u t * star (v t) = u 0 * star (v 0) := by
 27106    have hd := same_generator_product_derivative P u v A hA hu hv
 27107    exact is_const_of_deriv_eq_zero (fun s => (hd s).differentiableAt)
 27108      (fun s => (hd s).deriv) t 0
 27109  
 27110  theorem unitary_right_generator_unique (P : SiteProfile)
 27111      (u v A : ℝ → Operator P) (hA : ∀ t, star (A t) = -A t)
 27112      (hu : ∀ t, HasDerivAt u (u t * A t) t)
 27113      (hv : ∀ t, HasDerivAt v (v t * A t) t)
 27114      (hu0 : u 0 = 1) (hv0 : v 0 = 1)
 27115      (hvu : ∀ t, v t ∈ unitary _) : u = v := by
 27116    funext t
 27117    have he := same_generator_product_constant P u v A hA hu hv t
 27118    rw [hu0, hv0, star_one, mul_one] at he
 27119    have hc := congrArg (fun B : Operator P => B * v t) he
 27120    simpa only [mul_assoc, Unitary.star_mul_self_of_mem (hvu t), mul_one,
 27121      one_mul] using hc
 27122  
 27123  theorem canonical_generator_skew (P : SiteProfile) (V : Operator P)
 27124      (hV : IsSelfAdjoint V) (t : ℝ) :
 27125      star (Complex.I • modularConjugation P t V) =
 27126        -(Complex.I • modularConjugation P t V) := by
 27127    rw [star_smul, ← map_star, hV.star_eq]
 27128    simp only [Complex.star_def, Complex.conj_I, neg_smul]
 27129  
 27130  theorem canonical_right_generator_unique (P : SiteProfile)
 27131      (u v : ℝ → Operator P) (V : Operator P) (hV : IsSelfAdjoint V)
 27132      (hu : ∀ t, HasDerivAt u (u t * (Complex.I • modularConjugation P t V)) t)
 27133      (hv : ∀ t, HasDerivAt v (v t * (Complex.I • modularConjugation P t V)) t)
 27134      (hu0 : u 0 = 1) (hv0 : v 0 = 1)
 27135      (hvu : ∀ t, v t ∈ unitary _) : u = v :=
 27136    unitary_right_generator_unique P u v _ (canonical_generator_skew P V hV)
 27137      hu hv hu0 hv0 hvu
 27138  
 27139  theorem canonical_cocycle_unique_from_derivative (P : SiteProfile)
 27140      (u v : ℝ → Operator P) (V : Operator P) (hV : IsSelfAdjoint V)
 27141      (huc : ∀ s t, u (s+t) = u s * modularConjugation P s (u t))
 27142      (hvc : ∀ s t, v (s+t) = v s * modularConjugation P s (v t))
 27143      (hud : HasDerivAt u (Complex.I • V) 0)
 27144      (hvd : HasDerivAt v (Complex.I • V) 0)
 27145      (hu0 : u 0 = 1) (hv0 : v 0 = 1)
 27146      (hvu : ∀ t, v t ∈ unitary _) : u = v :=
 27147    canonical_right_generator_unique P u v V hV
 27148      (canonical_cocycle_generator_equation P u V huc hud)
 27149      (canonical_cocycle_generator_equation P v V hvc hvd) hu0 hv0 hvu
 27150  
 27151  #print axioms same_generator_product_derivative
 27152  #print axioms same_generator_product_constant
 27153  #print axioms unitary_right_generator_unique
 27154  #print axioms canonical_generator_skew
 27155  #print axioms canonical_right_generator_unique
 27156  #print axioms canonical_cocycle_unique_from_derivative
 27157  end
 27158  end ChatgptAudit.CocycleUniqueness
 27159  ''',
 27160      "TGLExt/LocalInteractionCocycle.lean":
 27161  r'''-- ---------------------------------------------------------------------
 27162  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27163  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27164  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27165  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27166  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27167  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27168  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27169  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27170  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27171  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27172  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27173  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27174  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27175  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27176  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27177  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27178  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27179  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27180  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27181  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27182  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27183  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27184  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27185  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27186  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27187  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27188  -- ---------------------------------------------------------------------
 27189  import TGLExt.LocalInteractionData
 27190  import TGLExt.SpectatorCancellation
 27191  import TGLExt.FiniteModularHamiltonian
 27192  import TGLExt.FiniteLevelExponentials
 27193  import TGLExt.CocycleNormLimit
 27194  
 27195  set_option autoImplicit false
 27196  set_option maxHeartbeats 1200000
 27197  namespace ChatgptAudit.LocalCocycle
 27198  open TGLExt Matrix Filter Topology Set ChatgptAudit ChatgptAudit.Observable035
 27199    ChatgptAudit.UnitaryDuhamel ChatgptAudit.BoundedPerturbation
 27200    ChatgptAudit.SpectatorCancellation ChatgptAudit.FiniteModular ChatgptAudit.FiniteLevel
 27201    ChatgptAudit.SummableInteraction ChatgptAudit.LocalInteraction
 27202    ChatgptAudit.InteractionOrbit ChatgptAudit.CocycleLimit
 27203  noncomputable section
 27204  
 27205  def localCutoffCocycle (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27206      Operator P := boundedCocycle (finiteModularHamiltonian P N) (localPrefix P c N) t
 27207  
 27208  theorem local_cutoff_zero (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) :
 27209      localCutoffCocycle P c N 0 = 1 := bounded_cocycle_zero _ _
 27210  
 27211  theorem local_cutoff_unitary (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27212      localCutoffCocycle P c N t ∈ unitary _ :=
 27213    bounded_cocycle_unitary _ _ (finite_hamiltonian_selfadjoint P N)
 27214      (local_prefix_selfadjoint P c N) t
 27215  
 27216  theorem local_cutoff_continuous (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) :
 27217      Continuous (localCutoffCocycle P c N) := bounded_cocycle_continuous _ _
 27218  
 27219  theorem local_cutoff_mem_level (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27220      localCutoffCocycle P c N t ∈ levelOperatorAlgebra P N := by
 27221    simpa only [localCutoffCocycle, boundedCocycle, evolution, Complex.ofReal_neg] using
 27222      finite_level_cocycle_mem P N _ _ (finite_hamiltonian_mem_level P N)
 27223        (local_prefix_mem_level P c N) t
 27224  
 27225  theorem local_cutoff_mem_factor (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27226      localCutoffCocycle P c N t ∈ theFactorObject P := by
 27227    obtain ⟨a,ha⟩ := local_cutoff_mem_level P c N t
 27228    rw [← ha]
 27229    exact towerPi_mem_factor a
 27230  
 27231  theorem finite_inner_action_is_canonical (P : SiteProfile) (N : ℕ) (t : ℝ)
 27232      (A : Operator P) (hA : A ∈ levelOperatorAlgebra P N) :
 27233      innerAction (finiteModularHamiltonian P N) t A = modularConjugation P t A :=
 27234    finite_modular_action_eq_canonical P N t A hA
 27235  
 27236  /-- The finite certificate uses the canonical modular action, not a substituted action. -/
 27237  theorem local_cutoff_twisted (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (s t : ℝ) :
 27238      localCutoffCocycle P c N (s+t) =
 27239        localCutoffCocycle P c N s * modularConjugation P s (localCutoffCocycle P c N t) := by
 27240    calc
 27241      _ = localCutoffCocycle P c N s *
 27242          innerAction (finiteModularHamiltonian P N) s (localCutoffCocycle P c N t) :=
 27243        bounded_cocycle_twisted _ _ s t
 27244      _ = _ := by rw [finite_inner_action_is_canonical P N s _ (local_cutoff_mem_level P c N t)]
 27245  
 27246  theorem local_cutoff_derivative (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27247      HasDerivAt (localCutoffCocycle P c N)
 27248        (localCutoffCocycle P c N t *
 27249          modularConjugation P t (Complex.I • localPrefix P c N)) t := by
 27250    have h := bounded_cocycle_derivative_right (finiteModularHamiltonian P N)
 27251      (localPrefix P c N) t
 27252    rw [finite_inner_action_is_canonical P N t _
 27253      ((levelOperatorAlgebra P N).smul_mem (local_prefix_mem_level P c N) Complex.I)] at h
 27254    exact h
 27255  
 27256  theorem local_cutoff_generator (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) :
 27257      HasDerivAt (localCutoffCocycle P c N) (Complex.I • localPrefix P c N) 0 :=
 27258    bounded_cocycle_generator _ _
 27259  
 27260  theorem local_cutoff_ordered_bound (P : SiteProfile) (c : LocalInteractionData P)
 27261      (N M : ℕ) (hNM : N ≤ M) (t : ℝ) :
 27262      ‖localCutoffCocycle P c N t - localCutoffCocycle P c M t‖ ≤
 27263        (2 * normTail P c N) * |t| := by
 27264    have h := varying_background_duhamel
 27265      (finiteModularHamiltonian P N) (finiteModularHamiltonian P M)
 27266      (localPrefix P c N) (localPrefix P c M)
 27267      (finite_hamiltonian_selfadjoint P M) (local_prefix_selfadjoint P c N)
 27268      (local_prefix_selfadjoint P c M) (finite_spectator_commutes_base P hNM)
 27269      (finite_spectator_commutes P hNM _ (local_prefix_mem_level P c N)) t
 27270    exact h.trans (mul_le_mul_of_nonneg_right (local_prefix_difference P c N M hNM)
 27271      (abs_nonneg t))
 27272  
 27273  def localCutoffError (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) : ℝ := 2 * normTail P c N
 27274  
 27275  theorem local_cutoff_error_nonnegative (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) :
 27276      0 ≤ localCutoffError P c N := mul_nonneg (by norm_num) (norm_tail_nonnegative P c N)
 27277  
 27278  theorem local_cutoff_error_tendsto (P : SiteProfile) (c : LocalInteractionData P) :
 27279      Tendsto (localCutoffError P c) atTop (𝓝 0) := by
 27280    change Tendsto (fun N : ℕ => (2 : ℝ) * normTail P c N) atTop (𝓝 0)
 27281    convert! (norm_tail_tendsto P c).const_mul (2 : ℝ) using 1
 27282    norm_num
 27283  
 27284  theorem local_cutoff_difference_bound (P : SiteProfile) (c : LocalInteractionData P)
 27285      (N M : ℕ) (t : ℝ) :
 27286      ‖localCutoffCocycle P c N t - localCutoffCocycle P c M t‖ ≤
 27287        |t| * localCutoffError P c (min N M) := by
 27288    rcases le_total N M with h | h
 27289    · simpa only [min_eq_left h, localCutoffError, mul_comm] using
 27290        local_cutoff_ordered_bound P c N M h t
 27291    · rw [norm_sub_rev, min_eq_right h]
 27292      simpa only [localCutoffError, mul_comm] using local_cutoff_ordered_bound P c M N h t
 27293  
 27294  /-- Every finite hypothesis is discharged by the general local self-adjoint norm-summable construction. -/
 27295  def localApproximation (P : SiteProfile) (c : LocalInteractionData P) : CocycleApproximation P where
 27296    cutoff := localCutoffCocycle P c
 27297    error := localCutoffError P c
 27298    error_nonnegative := local_cutoff_error_nonnegative P c
 27299    error_tendsto := local_cutoff_error_tendsto P c
 27300    difference_bound := local_cutoff_difference_bound P c
 27301    cutoff_continuous := local_cutoff_continuous P c
 27302    cutoff_unitary := local_cutoff_unitary P c
 27303    cutoff_factor := local_cutoff_mem_factor P c
 27304    cutoff_twisted := local_cutoff_twisted P c
 27305  
 27306  def localCocycle (P : SiteProfile) (c : LocalInteractionData P) : ℝ → Operator P :=
 27307    limitCocycle (localApproximation P c)
 27308  
 27309  theorem local_cocycle_zero (P : SiteProfile) (c : LocalInteractionData P) :
 27310      localCocycle P c 0 = 1 := limit_cocycle_zero (localApproximation P c)
 27311  
 27312  theorem local_cocycle_unitary (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27313      localCocycle P c t ∈ unitary _ := limit_cocycle_unitary (localApproximation P c) t
 27314  
 27315  theorem local_cocycle_mem_factor (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27316      localCocycle P c t ∈ theFactorObject P := limit_cocycle_factor (localApproximation P c) t
 27317  
 27318  theorem local_cocycle_continuous (P : SiteProfile) (c : LocalInteractionData P) :
 27319      Continuous (localCocycle P c) := limit_cocycle_continuous (localApproximation P c)
 27320  
 27321  theorem local_cocycle_twisted (P : SiteProfile) (c : LocalInteractionData P) (s t : ℝ) :
 27322      localCocycle P c (s+t) = localCocycle P c s * modularConjugation P s (localCocycle P c t) :=
 27323    limit_cocycle_twisted (localApproximation P c) s t
 27324  
 27325  theorem local_cutoff_tendsto (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27326      Tendsto (fun N => localCutoffCocycle P c N t) atTop (𝓝 (localCocycle P c t)) :=
 27327    cutoff_tendsto_limit (localApproximation P c) t
 27328  
 27329  theorem local_cutoff_uniform_on_compact (P : SiteProfile) (c : LocalInteractionData P)
 27330      (K : Set ℝ) (hK : IsCompact K) :
 27331      TendstoUniformlyOn (localCutoffCocycle P c) (localCocycle P c) atTop K :=
 27332    cutoff_uniform_on_compact (localApproximation P c) K hK
 27333  
 27334  theorem local_cocycle_cutoff_bound (P : SiteProfile) (c : LocalInteractionData P) (N : ℕ) (t : ℝ) :
 27335      ‖localCocycle P c t - localCutoffCocycle P c N t‖ ≤ |t| * localCutoffError P c N :=
 27336    limit_cutoff_bound (localApproximation P c) N t
 27337  
 27338  
 27339  #print axioms localCutoffCocycle
 27340  #print axioms local_cutoff_zero
 27341  #print axioms local_cutoff_unitary
 27342  #print axioms local_cutoff_continuous
 27343  #print axioms local_cutoff_mem_level
 27344  #print axioms local_cutoff_mem_factor
 27345  #print axioms finite_inner_action_is_canonical
 27346  #print axioms local_cutoff_twisted
 27347  #print axioms local_cutoff_derivative
 27348  #print axioms local_cutoff_generator
 27349  #print axioms local_cutoff_ordered_bound
 27350  #print axioms localCutoffError
 27351  #print axioms local_cutoff_error_nonnegative
 27352  #print axioms local_cutoff_error_tendsto
 27353  #print axioms local_cutoff_difference_bound
 27354  #print axioms localApproximation
 27355  #print axioms localCocycle
 27356  #print axioms local_cocycle_zero
 27357  #print axioms local_cocycle_unitary
 27358  #print axioms local_cocycle_mem_factor
 27359  #print axioms local_cocycle_continuous
 27360  #print axioms local_cocycle_twisted
 27361  #print axioms local_cutoff_tendsto
 27362  #print axioms local_cutoff_uniform_on_compact
 27363  #print axioms local_cocycle_cutoff_bound
 27364  end
 27365  end ChatgptAudit.LocalCocycle
 27366  ''',
 27367      "TGLExt/LocalInteractionGenerator.lean":
 27368  r'''-- ---------------------------------------------------------------------
 27369  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27370  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27371  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27372  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27373  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27374  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27375  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27376  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27377  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27378  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27379  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27380  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27381  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27382  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27383  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27384  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27385  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27386  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27387  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27388  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27389  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27390  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27391  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27392  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27393  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27394  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27395  -- ---------------------------------------------------------------------
 27396  import TGLExt.LocalInteractionCocycle
 27397  import TGLExt.DerivativeFromLinearCutoffError
 27398  import TGLExt.CanonicalCocycleDerivative
 27399  
 27400  set_option autoImplicit false
 27401  set_option maxHeartbeats 700000
 27402  namespace ChatgptAudit.LocalGenerator
 27403  open TGLExt Filter Topology Set ChatgptAudit ChatgptAudit.UnitaryDuhamel
 27404    ChatgptAudit.SummableInteraction ChatgptAudit.LocalInteraction
 27405    ChatgptAudit.LocalCocycle ChatgptAudit.CutoffDerivative ChatgptAudit.CocycleDerivative
 27406  noncomputable section
 27407  
 27408  theorem local_cutoff_generators_tendsto (P : SiteProfile) (c : LocalInteractionData P) :
 27409      Tendsto (fun N => Complex.I • localPrefix P c N) atTop
 27410        (𝓝 (Complex.I • localPotential P c)) :=
 27411    tendsto_const_nhds.smul (local_prefix_tendsto P c)
 27412  
 27413  /-- The derivative of the infinite cocycle is derived from its linear cutoff error. -/
 27414  theorem local_cocycle_generator_zero (P : SiteProfile) (c : LocalInteractionData P) :
 27415      HasDerivAt (localCocycle P c) (Complex.I • localPotential P c) 0 :=
 27416    hasDerivAt_of_linear_cutoff_error_auto_base
 27417      (localCocycle P c) (localCutoffCocycle P c)
 27418      (fun N => Complex.I • localPrefix P c N) (Complex.I • localPotential P c)
 27419      (localCutoffError P c) (local_cutoff_generator P c) (local_cutoff_generators_tendsto P c)
 27420      (local_cutoff_error_nonnegative P c) (local_cutoff_error_tendsto P c)
 27421      (local_cocycle_cutoff_bound P c)
 27422  
 27423  theorem local_cocycle_generator_equation (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27424      HasDerivAt (localCocycle P c)
 27425        (localCocycle P c t * (Complex.I • modularConjugation P t (localPotential P c))) t :=
 27426    canonical_cocycle_generator_equation P (localCocycle P c) (localPotential P c)
 27427      (local_cocycle_twisted P c) (local_cocycle_generator_zero P c) t
 27428  
 27429  theorem local_cocycle_differentiable (P : SiteProfile) (c : LocalInteractionData P) :
 27430      Differentiable ℝ (localCocycle P c) :=
 27431    fun t => (local_cocycle_generator_equation P c t).differentiableAt
 27432  
 27433  theorem constant_local_cocycle_forces_zero_potential (P : SiteProfile) (c : LocalInteractionData P)
 27434      (h : ∀ t, localCocycle P c t = 1) : localPotential P c = 0 := by
 27435    have he : localCocycle P c = (fun _ : ℝ => (1 : Operator P)) := funext h
 27436    have hd := local_cocycle_generator_zero P c
 27437    rw [he] at hd
 27438    have hz := hd.unique (hasDerivAt_const (0 : ℝ) (1 : Operator P))
 27439    have hn := congrArg norm hz
 27440    simp only [norm_smul, Complex.norm_I, one_mul, norm_zero] at hn
 27441    exact norm_eq_zero.mp hn
 27442  
 27443  
 27444  theorem nonzero_local_potential_has_nontrivial_cocycle (P : SiteProfile) (c : LocalInteractionData P)
 27445      (h : localPotential P c ≠ 0) : ¬ ∀ t : ℝ, localCocycle P c t = 1 := by
 27446    intro ht
 27447    exact h (constant_local_cocycle_forces_zero_potential P c ht)
 27448  
 27449  #print axioms local_cutoff_generators_tendsto
 27450  #print axioms local_cocycle_generator_zero
 27451  #print axioms local_cocycle_generator_equation
 27452  #print axioms local_cocycle_differentiable
 27453  #print axioms constant_local_cocycle_forces_zero_potential
 27454  #print axioms nonzero_local_potential_has_nontrivial_cocycle
 27455  end
 27456  end ChatgptAudit.LocalGenerator
 27457  ''',
 27458      "TGLExt/LocalInteractionDynamics.lean":
 27459  r'''-- ---------------------------------------------------------------------
 27460  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27461  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27462  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27463  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27464  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27465  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27466  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27467  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27468  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27469  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27470  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27471  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27472  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27473  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27474  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27475  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27476  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27477  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27478  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27479  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27480  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27481  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27482  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27483  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27484  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27485  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27486  -- ---------------------------------------------------------------------
 27487  import TGLExt.LocalInteractionCocycle
 27488  import Mathlib.Algebra.Star.UnitaryStarAlgAut
 27489  
 27490  set_option autoImplicit false
 27491  set_option maxHeartbeats 800000
 27492  namespace ChatgptAudit.LocalDynamics
 27493  open TGLExt Filter Topology Set ChatgptAudit
 27494    ChatgptAudit.UnitaryDuhamel ChatgptAudit.LocalCocycle
 27495    ChatgptAudit.SummableInteraction ChatgptAudit.LocalInteraction
 27496    ChatgptAudit.InteractionOrbit
 27497  noncomputable section
 27498  
 27499  def localCocycleUnitary (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27500      unitary (Operator P) := ⟨localCocycle P c t,local_cocycle_unitary P c t⟩
 27501  
 27502  def localDynamics (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27503      Operator P ≃⋆ₐ[ℂ] Operator P :=
 27504    (modularConjugation P t).trans
 27505      (Unitary.conjStarAlgAut ℂ (Operator P) (localCocycleUnitary P c t))
 27506  
 27507  theorem local_dynamics_formula (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27508      (A : Operator P) :
 27509      localDynamics P c t A =
 27510        localCocycle P c t * modularConjugation P t A * star (localCocycle P c t) := rfl
 27511  
 27512  theorem local_dynamics_zero (P : SiteProfile) (c : LocalInteractionData P) (A : Operator P) :
 27513      localDynamics P c 0 A=A := by
 27514    rw [local_dynamics_formula,local_cocycle_zero,canonical_conjugation_zero,star_one,
 27515      one_mul,mul_one]
 27516  
 27517  theorem local_dynamics_zero_equiv (P : SiteProfile) (c : LocalInteractionData P) :
 27518      localDynamics P c 0=(StarAlgEquiv.refl : Operator P ≃⋆ₐ[ℂ] Operator P) := by
 27519    apply StarAlgEquiv.ext
 27520    intro A
 27521    exact local_dynamics_zero P c A
 27522  
 27523  theorem local_dynamics_group (P : SiteProfile) (c : LocalInteractionData P) (s t : ℝ)
 27524      (A : Operator P) :
 27525      localDynamics P c s (localDynamics P c t A)=localDynamics P c (s+t) A := by
 27526    change localCocycle P c s *
 27527      modularConjugation P s (localCocycle P c t * modularConjugation P t A *
 27528        star (localCocycle P c t)) * star (localCocycle P c s) =
 27529      localCocycle P c (s+t) * modularConjugation P (s+t) A * star (localCocycle P c (s+t))
 27530    rw [map_mul,map_mul,map_star,canonical_conjugation_group]
 27531    rw [local_cocycle_twisted P c s t]
 27532    simp only [star_mul,mul_assoc]
 27533  
 27534  theorem local_dynamics_inverse_left (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27535      (A : Operator P) :
 27536      localDynamics P c (-t) (localDynamics P c t A)=A := by
 27537    rw [local_dynamics_group,neg_add_cancel,local_dynamics_zero]
 27538  
 27539  theorem local_dynamics_inverse_right (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27540      (A : Operator P) :
 27541      localDynamics P c t (localDynamics P c (-t) A)=A := by
 27542    rw [local_dynamics_group,add_neg_cancel,local_dynamics_zero]
 27543  
 27544  theorem local_dynamics_symm (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27545      (localDynamics P c t).symm=localDynamics P c (-t) := by
 27546    apply StarAlgEquiv.ext
 27547    intro A
 27548    apply (localDynamics P c t).injective
 27549    change localDynamics P c t ((localDynamics P c t).symm A)=
 27550      localDynamics P c t (localDynamics P c (-t) A)
 27551    rw [StarAlgEquiv.apply_symm_apply,local_dynamics_inverse_right]
 27552  
 27553  theorem local_dynamics_mul (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27554      (A B : Operator P) :
 27555      localDynamics P c t (A*B)=localDynamics P c t A*localDynamics P c t B :=
 27556    map_mul _ A B
 27557  
 27558  theorem local_dynamics_star (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27559      (A : Operator P) :
 27560      localDynamics P c t (star A)=star (localDynamics P c t A) :=
 27561    map_star _ A
 27562  
 27563  theorem local_dynamics_mem_factor (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27564      (A : Operator P) (hA : A∈theFactorObject P) :
 27565      localDynamics P c t A∈theFactorObject P := by
 27566    rw [local_dynamics_formula]
 27567    exact (theFactorObject P).mul_mem
 27568      ((theFactorObject P).mul_mem (local_cocycle_mem_factor P c t)
 27569        ((modularConjugation_preserves_factor P t A).mp hA))
 27570      ((theFactorObject P).toStarSubalgebra.star_mem' (local_cocycle_mem_factor P c t))
 27571  
 27572  theorem local_dynamics_factor_iff (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27573      (A : Operator P) :
 27574      A∈theFactorObject P ↔ localDynamics P c t A∈theFactorObject P := by
 27575    constructor
 27576    · exact local_dynamics_mem_factor P c t A
 27577    · intro h
 27578      have hb := local_dynamics_mem_factor P c (-t) (localDynamics P c t A) h
 27579      rwa [local_dynamics_inverse_left] at hb
 27580  
 27581  theorem local_dynamics_norm (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ)
 27582      (A : Operator P) :
 27583      ‖localDynamics P c t A‖=‖A‖ := by
 27584    rw [local_dynamics_formula,
 27585      CStarRing.norm_mul_mem_unitary _ (Unitary.star_mem (local_cocycle_unitary P c t)),
 27586      CStarRing.norm_mem_unitary_mul _ (local_cocycle_unitary P c t),
 27587      canonical_conjugation_norm]
 27588  
 27589  theorem local_dynamics_isometry (P : SiteProfile) (c : LocalInteractionData P) (t : ℝ) :
 27590      Isometry (localDynamics P c t) := by
 27591    apply isometry_iff_dist_eq.mpr
 27592    intro A B
 27593    rw [dist_eq_norm,dist_eq_norm,←map_sub,local_dynamics_norm]
 27594  
 27595  theorem local_dynamics_operator_continuous (P : SiteProfile) (c : LocalInteractionData P)
 27596      (t : ℝ) : Continuous (localDynamics P c t) :=
 27597    (local_dynamics_isometry P c t).continuous
 27598  
 27599  theorem local_dynamics_orbit_continuous (P : SiteProfile) (c : LocalInteractionData P)
 27600      (A : Operator P) (hA : Continuous (fun t : ℝ => modularConjugation P t A)) :
 27601      Continuous (fun t : ℝ => localDynamics P c t A) := by
 27602    simp only [local_dynamics_formula]
 27603    exact ((local_cocycle_continuous P c).mul hA).mul
 27604      (local_cocycle_continuous P c).star
 27605  
 27606  theorem local_dynamics_potential_orbit_continuous (P : SiteProfile) (c : LocalInteractionData P) :
 27607      Continuous (fun t : ℝ => localDynamics P c t (localPotential P c)) :=
 27608    local_dynamics_orbit_continuous P c _ (local_orbit_continuous P c)
 27609  
 27610  
 27611  
 27612  #print axioms localCocycleUnitary
 27613  #print axioms localDynamics
 27614  #print axioms local_dynamics_formula
 27615  #print axioms local_dynamics_zero
 27616  #print axioms local_dynamics_zero_equiv
 27617  #print axioms local_dynamics_group
 27618  #print axioms local_dynamics_inverse_left
 27619  #print axioms local_dynamics_inverse_right
 27620  #print axioms local_dynamics_symm
 27621  #print axioms local_dynamics_mul
 27622  #print axioms local_dynamics_star
 27623  #print axioms local_dynamics_mem_factor
 27624  #print axioms local_dynamics_factor_iff
 27625  #print axioms local_dynamics_norm
 27626  #print axioms local_dynamics_isometry
 27627  #print axioms local_dynamics_operator_continuous
 27628  #print axioms local_dynamics_orbit_continuous
 27629  #print axioms local_dynamics_potential_orbit_continuous
 27630  end
 27631  end ChatgptAudit.LocalDynamics
 27632  ''',
 27633      "TGLExt/NoncommutingLocalWitness.lean":
 27634  r'''-- ---------------------------------------------------------------------
 27635  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27636  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27637  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27638  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27639  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27640  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27641  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27642  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27643  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27644  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27645  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27646  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27647  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27648  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27649  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27650  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27651  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27652  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27653  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27654  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27655  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27656  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27657  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27658  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27659  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27660  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27661  -- ---------------------------------------------------------------------
 27662  import TGLExt.LocalInteractionData
 27663  import TGLExt.LocalInteractionGenerator
 27664  
 27665  set_option autoImplicit false
 27666  set_option maxHeartbeats 1400000
 27667  namespace ChatgptAudit.NoncommutingLocal
 27668  open TGLExt Matrix Filter Topology Set ChatgptAudit
 27669    ChatgptAudit.LocalInteraction ChatgptAudit.LocalGenerator ChatgptAudit.LocalCocycle
 27670    ChatgptAudit.Observable035 ChatgptAudit.SummableInteraction ChatgptAudit.InteractionWitness
 27671  noncomputable section
 27672  
 27673  def firstBond (P : SiteProfile) : InteractionOperator P := sitePauliX P 0 * sitePauliX P 1
 27674  
 27675  def secondBond (P : SiteProfile) : InteractionOperator P := sitePauliZ P 1 * sitePauliZ P 2
 27676  
 27677  def threeSiteWitness (P : SiteProfile) : InteractionOperator P :=
 27678    sitePauliX P 0 * sitePauliY P 1 * sitePauliZ P 2
 27679  
 27680  theorem operator_site_mem_level (P : SiteProfile) {j N : ℕ} (h : j ≤ N)
 27681      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 27682      siteOperator P j a ∈ levelOperatorAlgebra P N := by
 27683    refine ⟨tPush h (lastSiteMatrix j a), ?_⟩
 27684    exact towerPi_compat h (lastSiteMatrix j a)
 27685  
 27686  theorem first_bond_support (P : SiteProfile) :
 27687      firstBond P ∈ levelOperatorAlgebra P 1 :=
 27688    (levelOperatorAlgebra P 1).mul_mem
 27689      (operator_site_mem_level P (by omega : 0 ≤ 1) _)
 27690      (operator_site_mem_level P (by omega : 1 ≤ 1) _)
 27691  
 27692  theorem second_bond_support (P : SiteProfile) :
 27693      secondBond P ∈ levelOperatorAlgebra P 2 :=
 27694    (levelOperatorAlgebra P 2).mul_mem
 27695      (operator_site_mem_level P (by omega : 1 ≤ 2) _)
 27696      (operator_site_mem_level P (by omega : 2 ≤ 2) _)
 27697  
 27698  theorem first_bond_selfadjoint (P : SiteProfile) : IsSelfAdjoint (firstBond P) :=
 27699    pauli_bond_selfadjoint P 0
 27700  
 27701  theorem second_bond_selfadjoint (P : SiteProfile) : IsSelfAdjoint (secondBond P) := by
 27702    change star (sitePauliZ P 1 * sitePauliZ P 2) = _
 27703    rw [star_mul,(site_pauli_z_selfadjoint P 1).star_eq,(site_pauli_z_selfadjoint P 2).star_eq]
 27704    exact siteOperators_commute (by omega : (2 : ℕ) ≠ 1) _ _
 27705  
 27706  theorem first_times_second (P : SiteProfile) :
 27707      firstBond P * secondBond P = (-Complex.I) • threeSiteWitness P := by
 27708    unfold firstBond secondBond threeSiteWitness
 27709    calc
 27710      _ = sitePauliX P 0 * (sitePauliX P 1 * sitePauliZ P 1) * sitePauliZ P 2 := by noncomm_ring
 27711      _ = _ := by rw [interaction_site_xz,mul_smul_comm,smul_mul_assoc]
 27712  
 27713  theorem second_times_first (P : SiteProfile) :
 27714      secondBond P * firstBond P = Complex.I • threeSiteWitness P := by
 27715    have h20 : sitePauliZ P 2 * sitePauliX P 0 = sitePauliX P 0 * sitePauliZ P 2 :=
 27716      siteOperators_commute (by omega : (2 : ℕ) ≠ 0) _ _
 27717    have h10 : sitePauliZ P 1 * sitePauliX P 0 = sitePauliX P 0 * sitePauliZ P 1 :=
 27718      siteOperators_commute (by omega : (1 : ℕ) ≠ 0) _ _
 27719    have h21 : sitePauliZ P 2 * sitePauliX P 1 = sitePauliX P 1 * sitePauliZ P 2 :=
 27720      siteOperators_commute (by omega : (2 : ℕ) ≠ 1) _ _
 27721    unfold firstBond secondBond threeSiteWitness
 27722    calc
 27723      _ = sitePauliZ P 1 * (sitePauliZ P 2 * sitePauliX P 0) * sitePauliX P 1 := by noncomm_ring
 27724      _ = sitePauliZ P 1 * (sitePauliX P 0 * sitePauliZ P 2) * sitePauliX P 1 := by rw [h20]
 27725      _ = (sitePauliZ P 1 * sitePauliX P 0) * (sitePauliZ P 2 * sitePauliX P 1) := by noncomm_ring
 27726      _ = (sitePauliX P 0 * sitePauliZ P 1) * (sitePauliX P 1 * sitePauliZ P 2) := by rw [h10,h21]
 27727      _ = sitePauliX P 0 * (sitePauliZ P 1 * sitePauliX P 1) * sitePauliZ P 2 := by noncomm_ring
 27728      _ = _ := by rw [interaction_site_zx,mul_smul_comm,smul_mul_assoc]
 27729  
 27730  theorem three_site_witness_ne_zero (P : SiteProfile) : threeSiteWitness P ≠ 0 := by
 27731    intro h
 27732    have hi : (sitePauliZ P 2 * sitePauliY P 1 * sitePauliX P 0) * threeSiteWitness P = 1 := by
 27733      unfold threeSiteWitness
 27734      calc
 27735        _ = sitePauliZ P 2 * (sitePauliY P 1 * (sitePauliX P 0 * sitePauliX P 0) *
 27736            sitePauliY P 1) * sitePauliZ P 2 := by noncomm_ring
 27737        _ = 1 := by rw [site_pauli_x_square,mul_one,site_pauli_y_square,mul_one,site_pauli_z_square]
 27738    rw [h,mul_zero] at hi
 27739    exact tower_operator_one_ne_zero P hi.symm
 27740  
 27741  theorem two_bonds_commutator (P : SiteProfile) :
 27742      firstBond P * secondBond P - secondBond P * firstBond P =
 27743        (-2 * Complex.I) • threeSiteWitness P := by
 27744    rw [first_times_second,second_times_first,←sub_smul]
 27745    congr 1
 27746    ring
 27747  
 27748  theorem two_bonds_do_not_commute (P : SiteProfile) :
 27749      ¬ Commute (firstBond P) (secondBond P) := by
 27750    intro h
 27751    have hz : firstBond P * secondBond P - secondBond P * firstBond P = 0 :=
 27752      sub_eq_zero.mpr h.eq
 27753    rw [two_bonds_commutator] at hz
 27754    exact three_site_witness_ne_zero P ((smul_eq_zero.mp hz).resolve_left (by norm_num))
 27755  
 27756  def twoBondTerm (P : SiteProfile) (j : ℕ) : InteractionOperator P :=
 27757    if j=0 then firstBond P else if j=1 then secondBond P else 0
 27758  
 27759  theorem two_bond_term_selfadjoint (P : SiteProfile) (j : ℕ) :
 27760      IsSelfAdjoint (twoBondTerm P j) := by
 27761    by_cases h0 : j=0
 27762    · subst j
 27763      simpa [twoBondTerm] using first_bond_selfadjoint P
 27764    · by_cases h1 : j=1
 27765      · subst j
 27766        simpa [twoBondTerm] using second_bond_selfadjoint P
 27767      · simp only [twoBondTerm,h0,h1,ite_false]
 27768        change star (0 : InteractionOperator P) = 0
 27769        exact star_zero _
 27770  
 27771  theorem two_bond_term_support (P : SiteProfile) (j : ℕ) :
 27772      twoBondTerm P j ∈ levelOperatorAlgebra P (j+1) := by
 27773    by_cases h0 : j=0
 27774    · subst j
 27775      simpa only [twoBondTerm,ite_true,Nat.zero_add] using first_bond_support P
 27776    · by_cases h1 : j=1
 27777      · subst j
 27778        simpa [twoBondTerm] using second_bond_support P
 27779      · simp only [twoBondTerm,h0,h1,ite_false]
 27780        exact ⟨0,(towerPiLinear P (j+1)).map_zero⟩
 27781  
 27782  theorem two_bond_norm_summable (P : SiteProfile) :
 27783      Summable (fun j => ‖twoBondTerm P j‖) := by
 27784    have he : (fun j => ‖twoBondTerm P j‖) =
 27785        (fun j => (if j=0 then ‖firstBond P‖ else 0) + (if j=1 then ‖secondBond P‖ else 0)) := by
 27786      funext j
 27787      by_cases h0 : j=0
 27788      · subst j
 27789        simp [twoBondTerm]
 27790      · by_cases h1 : j=1
 27791        · subst j
 27792          simp [twoBondTerm]
 27793        · simp [twoBondTerm,h0,h1]
 27794    rw [he]
 27795    exact (hasSum_ite_eq (0 : ℕ) ‖firstBond P‖).summable.add
 27796      (hasSum_ite_eq (1 : ℕ) ‖secondBond P‖).summable
 27797  
 27798  def noncommutingLocalData (P : SiteProfile) : LocalInteractionData P where
 27799    term := twoBondTerm P
 27800    selfadjoint := two_bond_term_selfadjoint P
 27801    support := two_bond_term_support P
 27802    norm_summable := two_bond_norm_summable P
 27803  
 27804  theorem certified_terms_do_not_commute (P : SiteProfile) :
 27805      ¬ Commute ((noncommutingLocalData P).term 0) ((noncommutingLocalData P).term 1) := by
 27806    simpa [noncommutingLocalData,twoBondTerm] using two_bonds_do_not_commute P
 27807  
 27808  theorem noncommuting_data_potential (P : SiteProfile) :
 27809      localPotential P (noncommutingLocalData P) = firstBond P + secondBond P := by
 27810    have he : twoBondTerm P =
 27811        (fun j => (if j=0 then firstBond P else 0) + (if j=1 then secondBond P else 0)) := by
 27812      funext j
 27813      by_cases h0 : j=0
 27814      · subst j
 27815        simp [twoBondTerm]
 27816      · by_cases h1 : j=1
 27817        · subst j
 27818          simp [twoBondTerm]
 27819        · simp [twoBondTerm,h0,h1]
 27820    change (∑' j, twoBondTerm P j) = _
 27821    rw [he]
 27822    exact ((hasSum_ite_eq (0 : ℕ) (firstBond P)).add
 27823      (hasSum_ite_eq (1 : ℕ) (secondBond P))).tsum_eq
 27824  
 27825  theorem noncommuting_data_has_actual_cocycle (P : SiteProfile) (s t : ℝ) :
 27826      localCocycle P (noncommutingLocalData P) (s+t) =
 27827        localCocycle P (noncommutingLocalData P) s *
 27828          modularConjugation P s (localCocycle P (noncommutingLocalData P) t) :=
 27829    local_cocycle_twisted P (noncommutingLocalData P) s t
 27830  
 27831  theorem noncommuting_potential_ne_zero (P : SiteProfile) :
 27832      localPotential P (noncommutingLocalData P) ≠ 0 := by
 27833    rw [noncommuting_data_potential]
 27834    intro h
 27835    apply two_bonds_do_not_commute P
 27836    change firstBond P * secondBond P = secondBond P * firstBond P
 27837    have hb : secondBond P = -firstBond P := by
 27838      calc
 27839        _ = (firstBond P + secondBond P) - firstBond P := by abel
 27840        _ = -firstBond P := by rw [h,zero_sub]
 27841    rw [hb]
 27842    noncomm_ring
 27843  
 27844  theorem noncommuting_cocycle_nontrivial (P : SiteProfile) :
 27845      ¬ ∀ t : ℝ, localCocycle P (noncommutingLocalData P) t = 1 :=
 27846    nonzero_local_potential_has_nontrivial_cocycle P _ (noncommuting_potential_ne_zero P)
 27847  
 27848  
 27849  #print axioms firstBond
 27850  #print axioms secondBond
 27851  #print axioms threeSiteWitness
 27852  #print axioms operator_site_mem_level
 27853  #print axioms first_bond_support
 27854  #print axioms second_bond_support
 27855  #print axioms first_bond_selfadjoint
 27856  #print axioms second_bond_selfadjoint
 27857  #print axioms first_times_second
 27858  #print axioms second_times_first
 27859  #print axioms three_site_witness_ne_zero
 27860  #print axioms two_bonds_commutator
 27861  #print axioms two_bonds_do_not_commute
 27862  #print axioms twoBondTerm
 27863  #print axioms two_bond_term_selfadjoint
 27864  #print axioms two_bond_term_support
 27865  #print axioms two_bond_norm_summable
 27866  #print axioms noncommutingLocalData
 27867  #print axioms certified_terms_do_not_commute
 27868  #print axioms noncommuting_data_potential
 27869  #print axioms noncommuting_data_has_actual_cocycle
 27870  #print axioms noncommuting_potential_ne_zero
 27871  #print axioms noncommuting_cocycle_nontrivial
 27872  end
 27873  end ChatgptAudit.NoncommutingLocal
 27874  ''',
 27875      "TGLExt/LocalInteractionUniqueness.lean":
 27876  r'''-- ---------------------------------------------------------------------
 27877  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27878  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27879  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27880  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27881  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27882  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27883  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
````
