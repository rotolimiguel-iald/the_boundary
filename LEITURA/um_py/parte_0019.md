<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 19 de 542 · reading edition, part 19 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 21.571 a 22.841 do um.py; bytes [1371729, 1442811) da fonte (o original exato desta faixa: `curl -L -r 1371729-1442810 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0018.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0020.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0019.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 21571  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21572  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21573  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21574  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21575  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21576  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21577  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21578  -- ---------------------------------------------------------------------
 21579  import TGLExt.MetricRicciVariation
 21580  import TGLExt.BoostMetricPullback
 21581  
 21582  set_option autoImplicit false
 21583  set_option maxHeartbeats 1200000
 21584  namespace ChatgptAudit.MetricLie
 21585  open Matrix Filter Topology Set ChatgptAudit.Boost044
 21586    ChatgptAudit.MetricVariation ChatgptAudit.MetricRicci
 21587  noncomputable section
 21588  open scoped ContDiff
 21589  
 21590  def vectorJacobian (V : VectorField4) : TensorField4 :=
 21591    fun x a b => vectorPartial V x b a
 21592  
 21593  #print axioms vectorJacobian
 21594  
 21595  def matrixTransport (V : VectorField4) (g : TensorField4) : TensorField4 :=
 21596    fun x => ∑ k : Fin 4, V x k • tensorFieldJet g x k
 21597  
 21598  #print axioms matrixTransport
 21599  
 21600  def lieMetricJetDerivative (g : Tensor4) (dg : Fin 4 → Tensor4)
 21601      (ddg : Fin 4 → Fin 4 → Tensor4) (v : Coordinate4)
 21602      (P : Tensor4) (H : Fin 4 → Tensor4) (i : Fin 4) : Tensor4 :=
 21603    (∑ k : Fin 4, P k i • dg k) + (∑ k : Fin 4, v k • ddg i k) +
 21604      (H i)ᵀ*g + Pᵀ*dg i + dg i*P + g*H i
 21605  
 21606  #print axioms lieMetricJetDerivative
 21607  
 21608  theorem vector_jacobian_smooth (U : Set Coordinate4) (hU : IsOpen U)
 21609      (V : VectorField4) (hV : SmoothVectorOn U V) :
 21610      SmoothMatrixOn U (vectorJacobian V) := by
 21611    intro a b
 21612    exact vectorPartial_smooth U hU V hV b a
 21613  
 21614  #print axioms vector_jacobian_smooth
 21615  
 21616  theorem vector_jacobian_hessian_symmetry (U : Set Coordinate4) (hU : IsOpen U)
 21617      (V : VectorField4) (hV : SmoothVectorOn U V) (x : Coordinate4) (hx : x∈U)
 21618      (i a b : Fin 4) :
 21619      tensorFieldJet (vectorJacobian V) x i a b =
 21620        tensorFieldJet (vectorJacobian V) x b a i := by
 21621    exact congrFun (vectorPartial_commute U hU V hV x hx i b) a
 21622  
 21623  #print axioms vector_jacobian_hessian_symmetry
 21624  
 21625  theorem matrix_transport_smooth (U : Set Coordinate4) (hU : IsOpen U)
 21626      (V : VectorField4) (g : TensorField4)
 21627      (hV : SmoothVectorOn U V) (hg : SmoothMatrixOn U g) :
 21628      SmoothMatrixOn U (matrixTransport V g) := by
 21629    intro a b
 21630    change ContDiffOn ℝ ∞ (fun x => ∑ k : Fin 4, V x k*tensorFieldJet g x k a b) U
 21631    exact ContDiffOn.sum (fun k _ => (hV k).mul (tensorFieldJet_smooth U hU g hg k a b))
 21632  
 21633  #print axioms matrix_transport_smooth
 21634  
 21635  theorem coordinate_metric_lie_matrix_formula (g : TensorField4) (V : VectorField4)
 21636      (x : Coordinate4) :
 21637      coordinateMetricLie g V x = matrixTransport V g x +
 21638        (vectorJacobian V x)ᵀ*g x + g x*vectorJacobian V x := by
 21639    ext a b
 21640    simp only [coordinateMetricLie,scalarAlong,matrixTransport,vectorJacobian,
 21641      Matrix.add_apply,Matrix.mul_apply,Matrix.transpose_apply,
 21642      ]
 21643    congr 1
 21644    congr 1
 21645    apply Finset.sum_congr rfl
 21646    intro k _
 21647    ring
 21648  
 21649  #print axioms coordinate_metric_lie_matrix_formula
 21650  
 21651  theorem coordinate_metric_lie_smooth (U : Set Coordinate4) (hU : IsOpen U)
 21652      (V : VectorField4) (g : TensorField4)
 21653      (hV : SmoothVectorOn U V) (hg : SmoothMatrixOn U g) :
 21654      SmoothMatrixOn U (coordinateMetricLie g V) := by
 21655    have he : coordinateMetricLie g V = fun x => matrixTransport V g x +
 21656        (vectorJacobian V x)ᵀ*g x + g x*vectorJacobian V x := by
 21657      funext x
 21658      exact coordinate_metric_lie_matrix_formula g V x
 21659    rw [he]
 21660    exact SmoothMatrixOn.add U _ _
 21661      (SmoothMatrixOn.add U _ _ (matrix_transport_smooth U hU V g hV hg)
 21662        (SmoothMatrixOn.mul U _ _
 21663          (SmoothMatrixOn.transpose U _ (vector_jacobian_smooth U hU V hV)) hg))
 21664      (SmoothMatrixOn.mul U _ _ hg (vector_jacobian_smooth U hU V hV))
 21665  
 21666  #print axioms coordinate_metric_lie_smooth
 21667  
 21668  theorem tensor_jet_sum (U : Set Coordinate4) (hU : IsOpen U)
 21669      (A : Fin 4 → TensorField4) (hA : ∀ k, SmoothMatrixOn U (A k))
 21670      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 21671      tensorFieldJet (fun y => ∑ k : Fin 4, A k y) x i =
 21672        ∑ k : Fin 4, tensorFieldJet (A k) x i := by
 21673    ext a b
 21674    change coordinatePartial (fun y => ∑ k : Fin 4, A k y a b) x i = _
 21675    rw [coordinatePartial_sum _ x
 21676      (fun k => smooth_matrix_differentiableAt U hU (A k) (hA k) x hx a b) i]
 21677    rfl
 21678  
 21679  #print axioms tensor_jet_sum
 21680  
 21681  theorem tensor_jet_scalar_product (U : Set Coordinate4) (hU : IsOpen U)
 21682      (f : Coordinate4 → ℝ) (A : TensorField4)
 21683      (hf : ContDiffOn ℝ ∞ f U) (hA : SmoothMatrixOn U A)
 21684      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 21685      tensorFieldJet (fun y => f y • A y) x i =
 21686        coordinatePartial f x i • A x + f x • tensorFieldJet A x i := by
 21687    ext a b
 21688    exact coordinatePartial_mul f (fun y => A y a b) x
 21689      ((hf.differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx))
 21690      (smooth_matrix_differentiableAt U hU A hA x hx a b) i
 21691  
 21692  #print axioms tensor_jet_scalar_product
 21693  
 21694  theorem matrix_transport_jet (U : Set Coordinate4) (hU : IsOpen U)
 21695      (V : VectorField4) (g : TensorField4)
 21696      (hV : SmoothVectorOn U V) (hg : SmoothMatrixOn U g)
 21697      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 21698      tensorFieldJet (matrixTransport V g) x i =
 21699        (∑ k : Fin 4, vectorJacobian V x k i • tensorFieldJet g x k) +
 21700        ∑ k : Fin 4, V x k • tensorFieldJet (fun y => tensorFieldJet g y k) x i := by
 21701    unfold matrixTransport
 21702    have hterm (k : Fin 4) :
 21703        SmoothMatrixOn U (fun y => V y k • tensorFieldJet g y k) := by
 21704      intro a b
 21705      exact (hV k).mul (tensorFieldJet_smooth U hU g hg k a b)
 21706    rw [tensor_jet_sum U hU (fun k y => V y k • tensorFieldJet g y k) hterm x hx i]
 21707    simp only [tensor_jet_scalar_product U hU _ _ (hV _)
 21708      (tensorFieldJet_smooth U hU g hg _) x hx i,Finset.sum_add_distrib,
 21709      vectorJacobian,vectorPartial]
 21710  
 21711  #print axioms matrix_transport_jet
 21712  
 21713  theorem coordinate_metric_lie_jet (U : Set Coordinate4) (hU : IsOpen U)
 21714      (V : VectorField4) (g : TensorField4)
 21715      (hV : SmoothVectorOn U V) (hg : SmoothMatrixOn U g)
 21716      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 21717      tensorFieldJet (coordinateMetricLie g V) x i =
 21718        lieMetricJetDerivative (g x) (tensorFieldJet g x)
 21719          (fun i k => tensorFieldJet (fun y => tensorFieldJet g y k) x i)
 21720          (V x) (vectorJacobian V x) (tensorFieldJet (vectorJacobian V) x) i := by
 21721    have he : coordinateMetricLie g V = fun y => matrixTransport V g y +
 21722        (vectorJacobian V y)ᵀ*g y + g y*vectorJacobian V y := by
 21723      funext y
 21724      exact coordinate_metric_lie_matrix_formula g V y
 21725    have hP := vector_jacobian_smooth U hU V hV
 21726    have hd (A : TensorField4) (hA : SmoothMatrixOn U A) :=
 21727      smooth_matrix_differentiableAt U hU A hA x hx
 21728    rw [he]
 21729    rw [tensorFieldJet_add _ _ x
 21730      (hd _ (SmoothMatrixOn.add U _ _ (matrix_transport_smooth U hU V g hV hg)
 21731        (SmoothMatrixOn.mul U _ _ (SmoothMatrixOn.transpose U _ hP) hg)))
 21732      (hd _ (SmoothMatrixOn.mul U _ _ hg hP))]
 21733    simp only [Pi.add_apply]
 21734    rw [tensorFieldJet_add _ _ x (hd _ (matrix_transport_smooth U hU V g hV hg))
 21735      (hd _ (SmoothMatrixOn.mul U _ _ (SmoothMatrixOn.transpose U _ hP) hg))]
 21736    simp only [Pi.add_apply]
 21737    rw [tensorFieldJet_mul _ _ x (hd _ (SmoothMatrixOn.transpose U _ hP)) (hd _ hg) i,
 21738      tensorFieldJet_mul _ _ x (hd _ hg) (hd _ hP) i,
 21739      tensorFieldJet_transpose,matrix_transport_jet U hU V g hV hg x hx i]
 21740    unfold lieMetricJetDerivative
 21741    abel
 21742  
 21743  #print axioms coordinate_metric_lie_jet
 21744  
 21745  theorem lower_lie_jet_identity (g : Tensor4) (dg : Fin 4 → Tensor4)
 21746      (ddg : Fin 4 → Fin 4 → Tensor4) (v : Coordinate4)
 21747      (P : Tensor4) (H : Fin 4 → Tensor4)
 21748      (hg : ∀ a b, g a b=g b a)
 21749      (hdg : ∀ i a b, dg i a b=dg i b a)
 21750      (hddg : ∀ i k, ddg i k=ddg k i)
 21751      (hH : ∀ i a b, H i a b=H b a i) (i : Fin 4) :
 21752      lowerChristoffelJet (lieMetricJetDerivative g dg ddg v P H) i =
 21753        (∑ k : Fin 4, v k • lowerChristoffelJet (ddg k) i) +
 21754        (∑ k : Fin 4, P k i • lowerChristoffelJet dg k) +
 21755        Pᵀ*lowerChristoffelJet dg i + lowerChristoffelJet dg i*P + g*H i := by
 21756    ext a b
 21757    have hdd (i k a b : Fin 4) : ddg i k a b=ddg k i a b :=
 21758      congrFun (congrFun (hddg i k) a) b
 21759    simp only [lowerChristoffelJet,lieMetricJetDerivative,Matrix.add_apply,Matrix.mul_apply,
 21760      Matrix.transpose_apply,Matrix.smul_apply,smul_eq_mul,
 21761      Fin.sum_univ_four]
 21762    simp only [hg,hdg,hdd,hH]
 21763    ring
 21764  
 21765  #print axioms lower_lie_jet_identity
 21766  
 21767  end
 21768  end ChatgptAudit.MetricLie
 21769  ''',
 21770      "TGLExt/MetricEinsteinVariation.lean":
 21771  r'''-- ---------------------------------------------------------------------
 21772  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21773  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21774  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21775  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21776  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21777  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21778  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21779  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21780  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21781  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21782  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21783  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21784  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21785  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21786  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21787  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21788  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21789  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21790  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 21791  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21792  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21793  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21794  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21795  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21796  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21797  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21798  -- ---------------------------------------------------------------------
 21799  import TGLExt.MetricRicciVariation
 21800  
 21801  set_option autoImplicit false
 21802  set_option maxHeartbeats 600000
 21803  namespace ChatgptAudit.MetricEinsteinVariation
 21804  open Matrix Filter Topology Set
 21805    ChatgptAudit.MetricVariation ChatgptAudit.MetricRicci
 21806    ChatgptAudit.CurvedConnection
 21807  noncomputable section
 21808  open scoped ContDiff
 21809  
 21810  def scalarMetricVariation (g h : TensorField4) (x : Coordinate4) : ℝ :=
 21811    ∑ i : Fin 4, ∑ j : Fin 4, (
 21812      (-(g x)⁻¹*h x*(g x)⁻¹) i j *
 21813        coordinateRicci (leviCivitaField g (fun y => (g y)⁻¹)) x i j +
 21814      (g x)⁻¹ i j * ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 21815        (metricConnectionVariation g h) x i j)
 21816  
 21817  def einsteinMetricVariation (g h : TensorField4) (x : Coordinate4) : Tensor4 :=
 21818    ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 21819      (metricConnectionVariation g h) x -
 21820    (scalarMetricVariation g h x / 2) • g x -
 21821    (coordinateScalarCurvature (fun y => (g y)⁻¹)
 21822      (leviCivitaField g (fun y => (g y)⁻¹)) x / 2) • h x
 21823  
 21824  theorem metric_scalar_first_variation
 21825      (U : Set Coordinate4) (hU : IsOpen U) (g h : TensorField4)
 21826      (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 21827      (hi : ∀ x ∈ U, IsUnit (g x)) (x : Coordinate4) (hx : x ∈ U) :
 21828      HasDerivAt (fun t => coordinateScalarCurvature
 21829        (perturbedMetricInverse g h t) (perturbedLeviCivita g h t) x)
 21830        (scalarMetricVariation g h x) 0 := by
 21831    have hinv := matrix_inverse_first_variation (g x) (h x) (hi x hx)
 21832    have hterm (i j : Fin 4) :=
 21833      ((hasDerivAt_pi.mp (hasDerivAt_pi.mp hinv i)) j).mul
 21834        (metric_ricci_first_variation U hU g h hg hh hi x hx i j)
 21835    have hall := HasDerivAt.fun_sum fun i (_ : i ∈ (Finset.univ : Finset (Fin 4))) =>
 21836      HasDerivAt.fun_sum fun j (_ : j ∈ (Finset.univ : Finset (Fin 4))) => hterm i j
 21837    convert! hall using 1
 21838    simp only [scalarMetricVariation, zero_smul, add_zero,
 21839      perturbed_levi_civita_at_zero, neg_mul]
 21840  
 21841  theorem metric_einstein_first_variation_component
 21842      (U : Set Coordinate4) (hU : IsOpen U) (g h : TensorField4)
 21843      (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 21844      (hi : ∀ x ∈ U, IsUnit (g x)) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
 21845      HasDerivAt (fun t => geometricEinsteinTensor (metricPerturbation g h t)
 21846        (perturbedMetricInverse g h t) (perturbedLeviCivita g h t) x i j)
 21847        (einsteinMetricVariation g h x i j) 0 := by
 21848    have hsc := (metric_scalar_first_variation U hU g h hg hh hi x hx).div_const 2
 21849    have hmetric := (hasDerivAt_pi.mp
 21850      (hasDerivAt_pi.mp (matrix_affine_derivative (g x) (h x)) i)) j
 21851    have H := (metric_ricci_first_variation U hU g h hg hh hi x hx i j).sub
 21852      (hsc.mul hmetric)
 21853    convert! H using 1
 21854    simp only [einsteinMetricVariation, Matrix.sub_apply, Matrix.smul_apply,
 21855        smul_eq_mul, coordinateScalarCurvature, perturbedMetricInverse, metricPerturbation,
 21856        perturbed_levi_civita_at_zero, zero_smul, add_zero]
 21857    ring
 21858  
 21859  theorem metric_einstein_first_variation
 21860      (U : Set Coordinate4) (hU : IsOpen U) (g h : TensorField4)
 21861      (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 21862      (hi : ∀ x ∈ U, IsUnit (g x)) (x : Coordinate4) (hx : x ∈ U) :
 21863      HasDerivAt (fun t => geometricEinsteinTensor (metricPerturbation g h t)
 21864        (perturbedMetricInverse g h t) (perturbedLeviCivita g h t) x)
 21865        (einsteinMetricVariation g h x) 0 := by
 21866    apply hasDerivAt_pi.mpr
 21867    intro i
 21868    apply hasDerivAt_pi.mpr
 21869    intro j
 21870    exact metric_einstein_first_variation_component U hU g h hg hh hi x hx i j
 21871  
 21872  #print axioms scalarMetricVariation
 21873  #print axioms einsteinMetricVariation
 21874  #print axioms metric_scalar_first_variation
 21875  #print axioms metric_einstein_first_variation_component
 21876  #print axioms metric_einstein_first_variation
 21877  end
 21878  end ChatgptAudit.MetricEinsteinVariation
 21879  ''',
 21880      "TGLExt/SummableInteractionModularOrbit.lean":
 21881  r'''-- ---------------------------------------------------------------------
 21882  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 21883  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 21884  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 21885  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 21886  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 21887  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 21888  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 21889  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 21890  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 21891  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 21892  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 21893  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 21894  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 21895  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 21896  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 21897  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 21898  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 21899  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 21900  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 21901  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 21902  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 21903  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 21904  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 21905  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 21906  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 21907  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 21908  -- ---------------------------------------------------------------------
 21909  import TGLExt.AdmissiblePauliInteraction
 21910  
 21911  set_option autoImplicit false
 21912  set_option maxHeartbeats 1200000
 21913  namespace ChatgptAudit.InteractionOrbit
 21914  open TGLExt Matrix Filter Topology
 21915    ChatgptAudit ChatgptAudit.Observable035 ChatgptAudit.SummableInteraction
 21916    ChatgptAudit.AdmissibleInteraction
 21917  noncomputable section
 21918  
 21919  def interactionOrbit (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 21920      InteractionOperator P := modularConjugation P t (certifiedInteraction P c)
 21921  
 21922  def prefixOrbit (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 21923      InteractionOperator P := modularConjugation P t (certifiedPrefix P c N)
 21924  
 21925  def interactionCoefficient (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 21926      InteractionOperator P := Complex.I • interactionOrbit P c t
 21927  
 21928  theorem canonical_conjugation_group (P : SiteProfile) (s t : ℝ) (A : InteractionOperator P) :
 21929      modularConjugation P s (modularConjugation P t A)=modularConjugation P (s+t) A := by
 21930    ext x
 21931    change modularFlow P s (modularFlow P t
 21932      (A (modularFlow P (-t) (modularFlow P (-s) x)))) =
 21933        modularFlow P (s+t) (A (modularFlow P (-(s+t)) x))
 21934    rw [modularFlow_group,modularFlow_group]
 21935    rw [show -t+-s=-(s+t) by ring]
 21936  
 21937  theorem canonical_conjugation_zero (P : SiteProfile) (A : InteractionOperator P) :
 21938      modularConjugation P 0 A=A := by
 21939    ext x
 21940    change modularFlow P 0 (A (modularFlow P (-0) x))=A x
 21941    rw [neg_zero,modularFlow_zero_time,modularFlow_zero_time]
 21942  
 21943  theorem canonical_conjugation_norm_le (P : SiteProfile) (t : ℝ) (A : InteractionOperator P) :
 21944      ‖modularConjugation P t A‖≤‖A‖ := by
 21945    apply ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg A)
 21946    intro x
 21947    change ‖modularFlow P t (A (modularFlow P (-t) x))‖≤‖A‖*‖x‖
 21948    rw [modularFlow_norm]
 21949    simpa only [modularFlow_norm] using A.le_opNorm (modularFlow P (-t) x)
 21950  
 21951  theorem canonical_conjugation_norm (P : SiteProfile) (t : ℝ) (A : InteractionOperator P) :
 21952      ‖modularConjugation P t A‖=‖A‖ := by
 21953    apply le_antisymm (canonical_conjugation_norm_le P t A)
 21954    have h:=canonical_conjugation_norm_le P (-t) (modularConjugation P t A)
 21955    rw [canonical_conjugation_group,neg_add_cancel,canonical_conjugation_zero] at h
 21956    exact h
 21957  
 21958  theorem canonical_conjugation_isometry (P : SiteProfile) (t : ℝ) :
 21959      Isometry (modularConjugation P t) := by
 21960    apply isometry_iff_dist_eq.mpr
 21961    intro A B
 21962    rw [dist_eq_norm,dist_eq_norm,←map_sub]
 21963    exact canonical_conjugation_norm P t (A-B)
 21964  
 21965  theorem local_modular_orbit_norm_continuous (P : SiteProfile) (N : ℕ)
 21966      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 21967      Continuous (fun t : ℝ => modularConjugation P t (towerPi P a)) := by
 21968    have h := (towerPiLinear P N).continuous_of_finiteDimensional.comp
 21969      (flowLevel_continuous (P:=P) N a)
 21970    change Continuous (fun t : ℝ => towerPi P (flowLevel P t N a)) at h
 21971    simpa only [modularConjugation_local] using h
 21972  
 21973  theorem site_modular_orbit_norm_continuous (P : SiteProfile) (j : ℕ)
 21974      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 21975      Continuous (fun t : ℝ => modularConjugation P t (siteOperator P j a)) :=
 21976    local_modular_orbit_norm_continuous P j (lastSiteMatrix j a)
 21977  
 21978  theorem bond_modular_orbit_norm_continuous (P : SiteProfile) (j : ℕ) :
 21979      Continuous (fun t : ℝ => modularConjugation P t (pauliBond P j)) := by
 21980    simp only [pauliBond,map_mul,sitePauliX]
 21981    exact (site_modular_orbit_norm_continuous P j pauliXMatrix).mul
 21982      (site_modular_orbit_norm_continuous P (j+1) pauliXMatrix)
 21983  
 21984  theorem prefix_orbit_continuous (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) :
 21985      Continuous (prefixOrbit P c N) := by
 21986    unfold prefixOrbit certifiedPrefix interactionPrefix interactionTerm
 21987    simp only [map_sum,map_smul]
 21988    exact continuous_finsetSum _ (fun j _ =>
 21989      continuous_const.smul (bond_modular_orbit_norm_continuous P j))
 21990  
 21991  theorem interaction_orbit_zero (P : SiteProfile) (c : SummableCouplingData) :
 21992      interactionOrbit P c 0=certifiedInteraction P c :=
 21993    canonical_conjugation_zero P _
 21994  
 21995  theorem interaction_orbit_covariant (P : SiteProfile) (c : SummableCouplingData) (s t : ℝ) :
 21996      modularConjugation P s (interactionOrbit P c t)=interactionOrbit P c (s+t) :=
 21997    canonical_conjugation_group P s t _
 21998  
 21999  theorem interaction_orbit_selfadjoint (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22000      IsSelfAdjoint (interactionOrbit P c t) := by
 22001    change star (modularConjugation P t (certifiedInteraction P c))=
 22002      modularConjugation P t (certifiedInteraction P c)
 22003    rw [←map_star,(certified_interaction_selfadjoint P c).star_eq]
 22004  
 22005  theorem interaction_orbit_mem_factor (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22006      interactionOrbit P c t ∈ theFactorObject P :=
 22007    (modularConjugation_preserves_factor P t _).mp (certified_interaction_mem_factor P c)
 22008  
 22009  theorem interaction_orbit_norm (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22010      ‖interactionOrbit P c t‖=‖certifiedInteraction P c‖ :=
 22011    canonical_conjugation_norm P t _
 22012  
 22013  theorem interaction_orbit_bound (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22014      ‖interactionOrbit P c t‖≤∑' j, |c.value j| := by
 22015    rw [interaction_orbit_norm]
 22016    exact certified_interaction_bound P c
 22017  
 22018  theorem orbit_cutoff_error_exact (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 22019      ‖interactionOrbit P c t-prefixOrbit P c N t‖=
 22020        ‖certifiedInteraction P c-certifiedPrefix P c N‖ := by
 22021    unfold interactionOrbit prefixOrbit
 22022    rw [←map_sub,canonical_conjugation_norm]
 22023  
 22024  theorem interaction_orbit_tail_bound (P : SiteProfile) (c : SummableCouplingData) (N : ℕ) (t : ℝ) :
 22025      ‖interactionOrbit P c t-prefixOrbit P c N t‖≤couplingTail c.value N := by
 22026    rw [orbit_cutoff_error_exact]
 22027    exact certified_cutoff_error P c N
 22028  
 22029  theorem interaction_orbit_continuous (P : SiteProfile) (c : SummableCouplingData) :
 22030      Continuous (interactionOrbit P c) := by
 22031    apply continuous_iff_continuousAt.mpr
 22032    intro s
 22033    rw [Metric.continuousAt_iff]
 22034    intro ε hε
 22035    obtain ⟨N,hN⟩ := Metric.tendsto_atTop.mp (certified_prefix_converges P c)
 22036      (ε/3) (by positivity)
 22037    have hnear : dist (certifiedPrefix P c N) (certifiedInteraction P c)<ε/3 :=
 22038      hN N le_rfl
 22039    obtain ⟨δ,hδ,hloc⟩ := Metric.continuousAt_iff.mp
 22040      (prefix_orbit_continuous P c N).continuousAt (ε/3) (by positivity)
 22041    refine ⟨δ,hδ,fun t ht => ?_⟩
 22042    have h1 : dist (interactionOrbit P c t) (prefixOrbit P c N t) =
 22043        dist (certifiedPrefix P c N) (certifiedInteraction P c) := by
 22044      exact ((canonical_conjugation_isometry P t).dist_eq _ _).trans (dist_comm _ _)
 22045    have h2 : dist (prefixOrbit P c N s) (interactionOrbit P c s) =
 22046        dist (certifiedPrefix P c N) (certifiedInteraction P c) :=
 22047      (canonical_conjugation_isometry P s).dist_eq _ _
 22048    have h3 := dist_triangle (interactionOrbit P c t) (prefixOrbit P c N t)
 22049      (interactionOrbit P c s)
 22050    have h4 := dist_triangle (prefixOrbit P c N t) (prefixOrbit P c N s)
 22051      (interactionOrbit P c s)
 22052    have h5 := hloc ht
 22053    rw [h1] at h3
 22054    rw [h2] at h4
 22055    linarith
 22056  
 22057  theorem orbit_uniform_cutoff (P : SiteProfile) (c : SummableCouplingData)
 22058      (ε : ℝ) (hε : 0<ε) :
 22059      ∃ N : ℕ, ∀ n≥N, ∀ t : ℝ,
 22060        ‖interactionOrbit P c t-prefixOrbit P c n t‖<ε := by
 22061    obtain ⟨N,hN⟩ := Metric.tendsto_atTop.mp (certified_prefix_converges P c) ε hε
 22062    refine ⟨N,fun n hn t => ?_⟩
 22063    rw [orbit_cutoff_error_exact,←dist_eq_norm,dist_comm]
 22064    exact hN n hn
 22065  
 22066  theorem interaction_coefficient_continuous (P : SiteProfile) (c : SummableCouplingData) :
 22067      Continuous (interactionCoefficient P c) :=
 22068    continuous_const.smul (interaction_orbit_continuous P c)
 22069  
 22070  theorem interaction_coefficient_skewadjoint (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22071      star (interactionCoefficient P c t)=-interactionCoefficient P c t := by
 22072    simp only [interactionCoefficient,star_smul,Complex.star_def,Complex.conj_I,
 22073      (interaction_orbit_selfadjoint P c t).star_eq,neg_smul]
 22074  
 22075  theorem interaction_coefficient_mem_factor (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22076      interactionCoefficient P c t ∈ theFactorObject P :=
 22077    (theFactorObject P).toStarSubalgebra.smul_mem (interaction_orbit_mem_factor P c t) _
 22078  
 22079  theorem interaction_coefficient_norm (P : SiteProfile) (c : SummableCouplingData) (t : ℝ) :
 22080      ‖interactionCoefficient P c t‖=‖certifiedInteraction P c‖ := by
 22081    rw [interactionCoefficient,norm_smul,Complex.norm_I,one_mul,interaction_orbit_norm]
 22082  
 22083  theorem interaction_coefficient_covariant (P : SiteProfile) (c : SummableCouplingData) (s t : ℝ) :
 22084      modularConjugation P s (interactionCoefficient P c t)=interactionCoefficient P c (s+t) := by
 22085    unfold interactionCoefficient
 22086    rw [map_smul,interaction_orbit_covariant]
 22087  
 22088  
 22089  #print axioms interactionOrbit
 22090  #print axioms prefixOrbit
 22091  #print axioms interactionCoefficient
 22092  #print axioms canonical_conjugation_group
 22093  #print axioms canonical_conjugation_zero
 22094  #print axioms canonical_conjugation_norm_le
 22095  #print axioms canonical_conjugation_norm
 22096  #print axioms canonical_conjugation_isometry
 22097  #print axioms local_modular_orbit_norm_continuous
 22098  #print axioms site_modular_orbit_norm_continuous
 22099  #print axioms bond_modular_orbit_norm_continuous
 22100  #print axioms prefix_orbit_continuous
 22101  #print axioms interaction_orbit_zero
 22102  #print axioms interaction_orbit_covariant
 22103  #print axioms interaction_orbit_selfadjoint
 22104  #print axioms interaction_orbit_mem_factor
 22105  #print axioms interaction_orbit_norm
 22106  #print axioms interaction_orbit_bound
 22107  #print axioms orbit_cutoff_error_exact
 22108  #print axioms interaction_orbit_tail_bound
 22109  #print axioms interaction_orbit_continuous
 22110  #print axioms orbit_uniform_cutoff
 22111  #print axioms interaction_coefficient_continuous
 22112  #print axioms interaction_coefficient_skewadjoint
 22113  #print axioms interaction_coefficient_mem_factor
 22114  #print axioms interaction_coefficient_norm
 22115  #print axioms interaction_coefficient_covariant
 22116  end
 22117  end ChatgptAudit.InteractionOrbit
 22118  ''',
 22119      "TGLExt/GeneralSourceEinsteinBridge.lean":
 22120  r'''-- ---------------------------------------------------------------------
 22121  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 22122  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 22123  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 22124  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 22125  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 22126  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 22127  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 22128  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 22129  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 22130  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 22131  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 22132  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 22133  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 22134  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 22135  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 22136  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 22137  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 22138  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 22139  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 22140  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 22141  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 22142  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 22143  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 22144  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 22145  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 22146  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 22147  -- ---------------------------------------------------------------------
 22148  import TGLExt.GeneralSourceUnitaryRealization
 22149  import TGLExt.JointCoherentGravitation
 22150  
 22151  set_option autoImplicit false
 22152  set_option maxHeartbeats 3000000
 22153  namespace ChatgptAudit.GeneralSourceEinstein
 22154  open Matrix Filter Topology Set TGLExt ChatgptAudit.GeneralMetric
 22155    ChatgptAudit.GeneralClausius ChatgptAudit.Coherent023 ChatgptAudit.Unitary022
 22156    ChatgptAudit.Micro021 ChatgptAudit.Flow019 ChatgptAudit.Flow020
 22157    ChatgptAudit.JointUnitary ChatgptAudit.JointGravitation
 22158    ChatgptAudit.GeneralSourceUnitary
 22159  noncomputable section
 22160  
 22161  /-- Heat is built from the supplied total source, not from a sectorwise conservation assumption. -/
 22162  theorem general_source_heat_matching
 22163      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4}
 22164      {x direction : Coordinate4}
 22165      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4) (rate : ℝ)
 22166      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 22167      (hTd : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 22168      (hLor : LorentzByCongruence (g x)) (hTs : (T x)ᵀ = T x)
 22169      (hn : tensorQuad (g x) direction = 0) :
 22170      Tendsto (fun t => microscopicHeatError (calibrationSourceCurve g T x direction) rate
 22171        (constructedHeat P T rate hU hg hTd) t / t^2) (𝓝[<] 0) (𝓝 0) := by
 22172    have hQ := constructed_heat_quadratic_limit P T rate hU hg hTd
 22173    have hK := calibration_source_modular_null_limit g T x direction hLor hTs hn
 22174    have hl := hQ.sub (hK.const_mul (rate / (2*Real.pi)))
 22175    have he : (fun t => microscopicHeatError (calibrationSourceCurve g T x direction) rate
 22176        (constructedHeat P T rate hU hg hTd) t / t^2) =
 22177        (fun t => constructedHeat P T rate hU hg hTd t / t^2 -
 22178          rate / (2*Real.pi) * (modularIncrement (jointBase calibrationLabelData)
 22179            ((calibrationSourceCurve g T x direction).weights t) / t^2)) := by
 22180      funext t
 22181      unfold microscopicHeatError
 22182      ring
 22183    rw [he]
 22184    have hz : -rate * tensorQuad (T x) direction / 2 -
 22185        rate / (2*Real.pi) * (-Real.pi * tensorQuad (T x) direction) = 0 := by
 22186      field_simp [Real.pi_ne_zero]
 22187      ring
 22188    rw [hz] at hl
 22189    exact hl
 22190  
 22191  /-- The remaining area law is equivalent to null Ricci balance for the supplied T. -/
 22192  theorem general_source_area_matching_iff_ricci
 22193      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4}
 22194      {x direction : Coordinate4}
 22195      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4) (eta : ℝ)
 22196      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 22197      (ht : ∀ i j k, Gamma x i k j = Gamma x j k i)
 22198      (hLor : LorentzByCongruence (g x)) (hTs : (T x)ᵀ = T x)
 22199      (hn : tensorQuad (g x) direction = 0) :
 22200      Tendsto (fun t => microscopicAreaError (calibrationSourceCurve g T x direction) eta
 22201        (inducedArea g P.curve P.screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0) ↔
 22202        eta * tensorQuad (coordinateRicci Gamma x) direction =
 22203          2*Real.pi * tensorQuad (T x) direction := by
 22204    have h := joint_area_matching_iff_ricci P calibrationLabelData
 22205      (calibrationSourceCovectors g T) eta hU hg hG ht hn
 22206    change Tendsto (fun t => microscopicAreaError (calibrationSourceCurve g T x direction) eta
 22207      (inducedArea g P.curve P.screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0) ↔
 22208        eta * tensorQuad (coordinateRicci Gamma x) direction =
 22209          2*Real.pi * tensorQuad (realizedSourceField g T x) direction at h
 22210    rw [realized_source_eq g T x hLor hTs] at h
 22211    exact h
 22212  
 22213  /-- Representation is general; area matching and total conservation remain explicit physical inputs. -/
 22214  theorem general_source_einstein_from_area
 22215      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 22216      (g T : TensorField4) (hg : SmoothMatrixOn U g) (hT : SmoothMatrixOn U T)
 22217      (hLor : ∀ x ∈ U, LorentzByCongruence (g x)) (hTs : ∀ x ∈ U, (T x)ᵀ = T x)
 22218      (screens : MetricScreenFamily U g) (eta : ℝ) (heta : eta ≠ 0)
 22219      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse g)
 22220        (leviCivitaField g (metricInverse g)) T x j = 0)
 22221      (harea : ∀ x (hx : x ∈ U) direction (hv : direction ≠ 0)
 22222        (hn : tensorQuad (g x) direction = 0),
 22223        Tendsto (fun t => microscopicAreaError (calibrationSourceCurve g T x direction) eta
 22224          (inducedArea g (screens x hx direction hv hn).curve
 22225            (screens x hx direction hv hn).screen.vectors) t / t^2) (𝓝[<] 0) (𝓝 0)) :
 22226      ∃ cosmological : ℝ, ∀ x ∈ U,
 22227        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 22228          cosmological • g x = (2*Real.pi/eta) • T x := by
 22229    have hw := calibration_source_covectors_smooth U g T hg hT hLor
 22230    have hc := realized_source_conserved U hU g T
 22231      (leviCivitaField g (metricInverse g)) hLor hTs hd
 22232    obtain ⟨cosmological, hcos⟩ := joint_einstein_from_area U hU hconn calibrationLabelData
 22233      g (calibrationSourceCovectors g T) hg hLor hw screens eta heta hc harea
 22234    refine ⟨cosmological, ?_⟩
 22235    intro x hx
 22236    have h := hcos x hx
 22237    change geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 22238      cosmological • g x = (2*Real.pi/eta) • realizedSourceField g T x at h
 22239    rw [realized_source_eq g T x (hLor x hx) (hTs x hx)] at h
 22240    exact h
 22241  
 22242  #print axioms general_source_heat_matching
 22243  #print axioms general_source_area_matching_iff_ricci
 22244  #print axioms general_source_einstein_from_area
 22245  end
 22246  end ChatgptAudit.GeneralSourceEinstein
 22247  ''',
 22248      "TGLExt/GeneralSourceResponseReconstruction.lean":
 22249  r'''-- ---------------------------------------------------------------------
 22250  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 22251  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 22252  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 22253  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 22254  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 22255  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 22256  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 22257  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 22258  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 22259  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 22260  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 22261  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 22262  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 22263  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 22264  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 22265  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 22266  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 22267  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 22268  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 22269  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 22270  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 22271  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 22272  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 22273  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 22274  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 22275  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 22276  -- ---------------------------------------------------------------------
 22277  import TGLExt.GeneralSourceUnitaryRealization
 22278  import TGLExt.FiniteResponseReconstruction
 22279  
 22280  set_option autoImplicit false
 22281  set_option maxHeartbeats 800000
 22282  namespace ChatgptAudit.FullSourceResponse
 22283  open Matrix Set TGLExt ChatgptAudit.GeneralMetric ChatgptAudit.Coherent023
 22284    ChatgptAudit.SignedCoverage ChatgptAudit.UnitaryCalibration
 22285    ChatgptAudit.FiniteCoherentSource ChatgptAudit.JointUnitary
 22286    ChatgptAudit.GeneralSourceUnitary ChatgptAudit.FiniteResponseRecord
 22287  noncomputable section
 22288  
 22289  def calibratedPointResponse (g gi T : Tensor4) (d : Coordinate4) : ℝ :=
 22290    jointResponse calibrationLabelData
 22291      (fun j => covectorRead (calibrationCovector (traceReverse g gi T) j) d)
 22292  
 22293  def normalizedSamples (s : ResponseSamples) : ResponseSamples :=
 22294    fun i => s i / (-Real.pi)
 22295  
 22296  def decodeSource (g gi : Tensor4) (s : ResponseSamples) : Tensor4 :=
 22297    traceReverse g gi (decodeResponse (normalizedSamples s))
 22298  
 22299  theorem calibrated_point_response_all_directions (g gi T : Tensor4) (d : Coordinate4)
 22300      (hg : gᵀ = g) (hT : Tᵀ = T) :
 22301      calibratedPointResponse g gi T d = -Real.pi * tensorQuad (traceReverse g gi T) d := by
 22302    let F := traceReverse g gi T
 22303    have hs : Fᵀ = F := trace_reverse_symmetric g gi T hg hT
 22304    have hn : tensorQuad (0 : Tensor4) d = 0 := by simp [tensorQuad]
 22305    have h := finite_response_matches_null_source (fun _ => (0 : Tensor4))
 22306      (fun _ => (0 : Tensor4)) (fun j _ => calibrationCovector F j)
 22307      calibrationLabelData.weight calibrationLabelData.axisA calibrationLabelData.axisB
 22308      calibrationLabelData.initialU calibrationLabelData.initialV (0 : Coordinate4) d hn
 22309    change calibratedPointResponse g gi T d =
 22310      -Real.pi * tensorQuad (calibratedStress 0 0 F) d at h
 22311    have hz : traceReverse (0 : Tensor4) 0 F = F := by simp [traceReverse]
 22312    rw [calibrated_stress_is_signed_stress, signed_stress_is_trace_reverse 0 0 F hs, hz] at h
 22313    exact h
 22314  
 22315  theorem normalized_point_response (g gi T : Tensor4) (d : Coordinate4)
 22316      (hg : gᵀ = g) (hT : Tᵀ = T) :
 22317      calibratedPointResponse g gi T d / (-Real.pi) = tensorQuad (traceReverse g gi T) d := by
 22318    rw [calibrated_point_response_all_directions g gi T d hg hT]
 22319    field_simp [Real.pi_ne_zero]
 22320  
 22321  theorem source_field_response_all_directions (g T : TensorField4) (x d : Coordinate4)
 22322      (hg : (g x)ᵀ = g x) (hT : (T x)ᵀ = T x) :
 22323      calibrationSourceResponse g T x d =
 22324        -Real.pi * tensorQuad (traceReverse (g x) (metricInverse g x) (T x)) d :=
 22325    calibrated_point_response_all_directions (g x) (metricInverse g x) (T x) d hg hT
 22326  
 22327  theorem normalized_sample_response (q : Coordinate4 → ℝ) :
 22328      normalizedSamples (sampleResponse q) = sampleResponse (fun d => q d / (-Real.pi)) :=
 22329    rfl
 22330  
 22331  theorem ten_responses_reconstruct_source (g gi T : Tensor4)
 22332      (hi : gi*g = 1) (hg : gᵀ = g) (hT : Tᵀ = T) :
 22333      decodeSource g gi (sampleResponse (calibratedPointResponse g gi T)) = T := by
 22334    have hs := trace_reverse_symmetric g gi T hg hT
 22335    have hq := finite_response_reconstructs_given_tensor
 22336      (fun d => calibratedPointResponse g gi T d / (-Real.pi)) (traceReverse g gi T) hs
 22337      (fun d => normalized_point_response g gi T d hg hT)
 22338    unfold decodeSource
 22339    rw [normalized_sample_response, hq, trace_reverse_involutive g gi T hi]
 22340  
 22341  theorem ten_responses_determine_source (g gi T A : Tensor4)
 22342      (hi : gi*g = 1) (hg : gᵀ = g) (hT : Tᵀ = T) (hA : Aᵀ = A)
 22343      (hs : sampleResponse (calibratedPointResponse g gi T) =
 22344        sampleResponse (calibratedPointResponse g gi A)) :
 22345      T = A := by
 22346    rw [← ten_responses_reconstruct_source g gi T hi hg hT, hs,
 22347      ten_responses_reconstruct_source g gi A hi hg hA]
 22348  
 22349  theorem ten_responses_reconstruct_source_field (g T : TensorField4) (x : Coordinate4)
 22350      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x) :
 22351      decodeSource (g x) (metricInverse g x)
 22352        (sampleResponse (calibrationSourceResponse g T x)) = T x :=
 22353    ten_responses_reconstruct_source (g x) (metricInverse g x) (T x)
 22354      (constructed_metric_inverse_left g x hLor) (lorentz_metric_symmetric (g x) hLor) hT
 22355  
 22356  theorem ten_responses_determine_source_field (g T A : TensorField4) (x : Coordinate4)
 22357      (hLor : LorentzByCongruence (g x)) (hT : (T x)ᵀ = T x) (hA : (A x)ᵀ = A x)
 22358      (hs : sampleResponse (calibrationSourceResponse g T x) =
 22359        sampleResponse (calibrationSourceResponse g A x)) :
 22360      T x = A x :=
 22361    ten_responses_determine_source (g x) (metricInverse g x) (T x) (A x)
 22362      (constructed_metric_inverse_left g x hLor) (lorentz_metric_symmetric (g x) hLor) hT hA hs
 22363  
 22364  theorem decode_source_injective (g gi : Tensor4) (hi : gi*g = 1) :
 22365      Function.Injective (decodeSource g gi) := by
 22366    intro s t h
 22367    have ht := congrArg (traceReverse g gi) h
 22368    change traceReverse g gi (traceReverse g gi (decodeResponse (normalizedSamples s))) =
 22369      traceReverse g gi (traceReverse g gi (decodeResponse (normalizedSamples t))) at ht
 22370    rw [trace_reverse_involutive g gi _ hi, trace_reverse_involutive g gi _ hi] at ht
 22371    have hn := decoded_response_injective ht
 22372    funext i
 22373    have he : s i / (-Real.pi) = t i / (-Real.pi) := congrFun hn i
 22374    have hm := congrArg (fun a : ℝ => a * (-Real.pi)) he
 22375    simpa only [div_mul_cancel₀ _ (neg_ne_zero.mpr Real.pi_ne_zero)] using hm
 22376  
 22377  theorem source_response_samples_roundtrip (g gi : Tensor4)
 22378      (hi : gi*g = 1) (hg : gᵀ = g) (s : ResponseSamples) :
 22379      sampleResponse (calibratedPointResponse g gi (decodeSource g gi s)) = s := by
 22380    apply decode_source_injective g gi hi
 22381    exact ten_responses_reconstruct_source g gi (decodeSource g gi s) hi hg
 22382      (trace_reverse_symmetric g gi (decodeResponse (normalizedSamples s)) hg
 22383        (decoded_response_symmetric (normalizedSamples s)))
 22384  
 22385  #print axioms calibratedPointResponse
 22386  #print axioms normalizedSamples
 22387  #print axioms decodeSource
 22388  #print axioms calibrated_point_response_all_directions
 22389  #print axioms normalized_point_response
 22390  #print axioms source_field_response_all_directions
 22391  #print axioms normalized_sample_response
 22392  #print axioms ten_responses_reconstruct_source
 22393  #print axioms ten_responses_determine_source
 22394  #print axioms ten_responses_reconstruct_source_field
 22395  #print axioms ten_responses_determine_source_field
 22396  #print axioms decode_source_injective
 22397  #print axioms source_response_samples_roundtrip
 22398  end
 22399  end ChatgptAudit.FullSourceResponse
 22400  ''',
 22401      "TGLExt/LeviCivitaLieVariation.lean":
 22402  r'''-- ---------------------------------------------------------------------
 22403  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 22404  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 22405  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 22406  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 22407  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 22408  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 22409  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 22410  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 22411  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 22412  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 22413  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 22414  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 22415  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 22416  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 22417  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 22418  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 22419  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 22420  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 22421  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 22422  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 22423  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 22424  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 22425  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 22426  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 22427  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 22428  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 22429  -- ---------------------------------------------------------------------
 22430  import TGLExt.LieMetricJets
 22431  
 22432  set_option autoImplicit false
 22433  set_option maxHeartbeats 1800000
 22434  namespace ChatgptAudit.MetricLieConnection
 22435  open Matrix Filter Topology Set ChatgptAudit.Boost044
 22436    ChatgptAudit.MetricVariation ChatgptAudit.MetricRicci ChatgptAudit.MetricLie
 22437    ChatgptAudit.CurvedConnection ChatgptAudit.JointCurvature
 22438  noncomputable section
 22439  open scoped ContDiff
 22440  
 22441  def coordinateConnectionLie (Gamma : ConnectionField4) (V : VectorField4) :
 22442      ConnectionField4 := fun x i =>
 22443    matrixTransport V (fun y => Gamma y i) x +
 22444      (∑ k : Fin 4, vectorJacobian V x k i • Gamma x k) +
 22445      Gamma x i*vectorJacobian V x - vectorJacobian V x*Gamma x i +
 22446      tensorFieldJet (vectorJacobian V) x i
 22447  
 22448  #print axioms coordinateConnectionLie
 22449  
 22450  theorem smooth_matrix_inverse (U : Set Coordinate4) (g : TensorField4)
 22451      (hg : SmoothMatrixOn U g) (hi : ∀ x∈U, IsUnit (g x)) :
 22452      SmoothMatrixOn U (fun x => (g x)⁻¹) := by
 22453    let W : Set ParameterSpace := {z | z.2∈U}
 22454    have hA : JointSmoothMatrixOn W (fun z => g z.2) := by
 22455      intro a b
 22456      exact (hg a b).comp contDiffOn_snd (fun z hz => hz)
 22457    have hI := joint_matrix_inverse_smooth W (fun z => g z.2) hA
 22458      (fun z hz => isUnit_iff_ne_zero.mp ((Matrix.isUnit_iff_isUnit_det (g z.2)).mp (hi z.2 hz)))
 22459    intro a b
 22460    have hE : ContDiffOn ℝ ∞ (fun x : Coordinate4 => ((0:ℝ),x)) U :=
 22461      contDiffOn_const.prodMk contDiffOn_id
 22462    exact (hI a b).comp hE (fun x hx => hx)
 22463  
 22464  #print axioms smooth_matrix_inverse
 22465  
 22466  theorem actual_inverse_left (g : Tensor4) (hi : IsUnit g) : g⁻¹*g=1 :=
 22467    Matrix.nonsing_inv_mul g ((Matrix.isUnit_iff_isUnit_det g).mp hi)
 22468  
 22469  #print axioms actual_inverse_left
 22470  
 22471  theorem actual_inverse_right (g : Tensor4) (hi : IsUnit g) : g*g⁻¹=1 :=
 22472    Matrix.mul_nonsing_inv g ((Matrix.isUnit_iff_isUnit_det g).mp hi)
 22473  
 22474  #print axioms actual_inverse_right
 22475  
 22476  theorem matrix_inverse_spatial_jet (U : Set Coordinate4) (hU : IsOpen U)
 22477      (g : TensorField4) (hg : SmoothMatrixOn U g) (hi : ∀ x∈U, IsUnit (g x))
 22478      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 22479      tensorFieldJet (fun y => (g y)⁻¹) x i =
 22480        -(g x)⁻¹*tensorFieldJet g x i*(g x)⁻¹ := by
 22481    have hgi := smooth_matrix_inverse U g hg hi
 22482    have hEq : EqOn (fun y => (g y)⁻¹*g y) (fun _ => (1:Tensor4)) U :=
 22483      fun y hy => actual_inverse_left (g y) (hi y hy)
 22484    have hJ := congrArg (fun J => J i)
 22485      (tensorFieldJet_congr_on U hU _ _ hEq x hx)
 22486    rw [tensorFieldJet_mul _ _ x
 22487      (smooth_matrix_differentiableAt U hU _ hgi x hx)
 22488      (smooth_matrix_differentiableAt U hU g hg x hx) i] at hJ
 22489    have hz : tensorFieldJet (fun _ : Coordinate4 => (1:Tensor4)) x i=0 := by
 22490      ext a b
 22491      simp [tensorFieldJet,coordinatePartial]
 22492    rw [hz] at hJ
 22493    have hd := congrArg (fun M : Tensor4 => M*(g x)⁻¹) hJ
 22494    simp only [Matrix.add_mul,mul_assoc,actual_inverse_right (g x) (hi x hx),
 22495      mul_one,zero_mul] at hd
 22496    simpa only [neg_mul,mul_assoc] using eq_neg_of_add_eq_zero_left hd
 22497  
 22498  #print axioms matrix_inverse_spatial_jet
 22499  
 22500  theorem lower_metric_spatial_jet (U : Set Coordinate4) (hU : IsOpen U)
 22501      (g : TensorField4) (hg : SmoothMatrixOn U g)
 22502      (x : Coordinate4) (hx : x∈U) (r i : Fin 4) :
 22503      tensorFieldJet (fun y => lowerChristoffelJet (tensorFieldJet g y) i) x r =
 22504        lowerChristoffelJet (fun k => tensorFieldJet (fun y => tensorFieldJet g y k) x r) i := by
 22505    ext a b
 22506    have hd (k c d : Fin 4) :=
 22507      smooth_matrix_differentiableAt U hU _
 22508        (tensorFieldJet_smooth U hU g hg k) x hx c d
 22509    change coordinatePartial (fun y =>
 22510      (tensorFieldJet g y i a b + tensorFieldJet g y b i a -
 22511        tensorFieldJet g y a i b) / 2) x r =
 22512      (coordinatePartial (fun y => tensorFieldJet g y i a b) x r +
 22513        coordinatePartial (fun y => tensorFieldJet g y b i a) x r -
 22514        coordinatePartial (fun y => tensorFieldJet g y a i b) x r) / 2
 22515    simp only [div_eq_mul_inv]
 22516    rw [coordinatePartial_mul
 22517      (fun y => tensorFieldJet g y i a b + tensorFieldJet g y b i a - tensorFieldJet g y a i b)
 22518      (fun _ => (2:ℝ)⁻¹) x
 22519      (((hd i a b).add (hd b i a)).sub (hd a i b)) (differentiableAt_const _) r,
 22520      coordinatePartial_sub
 22521        (fun y => tensorFieldJet g y i a b + tensorFieldJet g y b i a)
 22522        (fun y => tensorFieldJet g y a i b) x ((hd i a b).add (hd b i a)) (hd a i b) r,
 22523      coordinatePartial_add (fun y => tensorFieldJet g y i a b)
 22524        (fun y => tensorFieldJet g y b i a) x (hd i a b) (hd b i a) r]
 22525    have hc : coordinatePartial (fun _ : Coordinate4 => (2:ℝ)⁻¹) x r=0 := by
 22526      unfold coordinatePartial
 22527      rw [(hasFDerivAt_const ((2:ℝ)⁻¹) x).fderiv]
 22528      rfl
 22529    rw [hc,mul_zero,add_zero]
 22530  
 22531  #print axioms lower_metric_spatial_jet
 22532  
 22533  theorem levi_civita_spatial_jet (U : Set Coordinate4) (hU : IsOpen U)
 22534      (g : TensorField4) (hg : SmoothMatrixOn U g) (hi : ∀ x∈U, IsUnit (g x))
 22535      (x : Coordinate4) (hx : x∈U) (r i : Fin 4) :
 22536      connectionFirstJet (leviCivitaField g (fun y => (g y)⁻¹)) x r i =
 22537        (-(g x)⁻¹*tensorFieldJet g x r*(g x)⁻¹)*
 22538          lowerChristoffelJet (tensorFieldJet g x) i +
 22539        (g x)⁻¹*lowerChristoffelJet
 22540          (fun k => tensorFieldJet (fun y => tensorFieldJet g y k) x r) i := by
 22541    change tensorFieldJet (fun y => (g y)⁻¹*lowerChristoffelJet (tensorFieldJet g y) i) x r = _
 22542    rw [tensorFieldJet_mul _ _ x
 22543      (smooth_matrix_differentiableAt U hU _ (smooth_matrix_inverse U g hg hi) x hx)
 22544      (smooth_matrix_differentiableAt U hU _
 22545        (fun a b => lower_metric_jet_smooth U hU g hg i a b) x hx) r,
 22546      matrix_inverse_spatial_jet U hU g hg hi x hx r,
 22547      lower_metric_spatial_jet U hU g hg x hx r i]
 22548  
 22549  #print axioms levi_civita_spatial_jet
 22550  
 22551  theorem metric_jet_symmetric (U : Set Coordinate4) (hU : IsOpen U)
 22552      (g : TensorField4) (hs : ∀ x∈U, (g x)ᵀ=g x)
 22553      (x : Coordinate4) (hx : x∈U) (i a b : Fin 4) :
 22554      tensorFieldJet g x i a b=tensorFieldJet g x i b a := by
 22555    have h := congrArg (fun J => J i a b)
 22556      (tensorFieldJet_congr_on U hU (fun y => (g y)ᵀ) g (fun y hy => hs y hy) x hx)
 22557    exact h.symm
 22558  
 22559  #print axioms metric_jet_symmetric
 22560  
 22561  theorem metric_lie_connection_variation (U : Set Coordinate4) (hU : IsOpen U)
 22562      (g : TensorField4) (V : VectorField4)
 22563      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 22564      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 22565      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 22566      metricConnectionVariation g (coordinateMetricLie g V) x i =
 22567        coordinateConnectionLie (leviCivitaField g (fun y => (g y)⁻¹)) V x i := by
 22568    have hsym (a b : Fin 4) : g x a b=g x b a :=
 22569      (congrFun (congrFun (hs x hx) a) b).symm
 22570    have hdd (r k : Fin 4) :
 22571        (fun j => tensorFieldJet (fun y => tensorFieldJet g y j) x r) k =
 22572          (fun j => tensorFieldJet (fun y => tensorFieldJet g y j) x k) r :=
 22573      tensorFieldJet_commute U hU g hg x hx r k
 22574    have hlow := lower_lie_jet_identity (g x) (tensorFieldJet g x)
 22575      (fun r k => tensorFieldJet (fun y => tensorFieldJet g y k) x r)
 22576      (V x) (vectorJacobian V x) (tensorFieldJet (vectorJacobian V) x)
 22577      hsym (metric_jet_symmetric U hU g hs x hx) hdd
 22578      (vector_jacobian_hessian_symmetry U hU V hV x hx) i
 22579    have hj : tensorFieldJet (coordinateMetricLie g V) x =
 22580        lieMetricJetDerivative (g x) (tensorFieldJet g x)
 22581          (fun r k => tensorFieldJet (fun y => tensorFieldJet g y k) x r)
 22582          (V x) (vectorJacobian V x) (tensorFieldJet (vectorJacobian V) x) := by
 22583      funext r
 22584      exact coordinate_metric_lie_jet U hU V g hV hg x hx r
 22585    unfold metricConnectionVariation coordinateConnectionLie matrixTransport
 22586    rw [hj,hlow,coordinate_metric_lie_matrix_formula]
 22587    have hJ (k : Fin 4) := levi_civita_spatial_jet U hU g hg hi x hx k i
 22588    simp only [connectionFirstJet] at hJ
 22589    simp_rw [hJ]
 22590    simp only [leviCivitaField,leviCivitaJet,matrixTransport,Fin.sum_univ_four,
 22591      Matrix.add_mul,Matrix.mul_add,Matrix.smul_mul,Matrix.mul_smul,neg_mul,mul_assoc]
 22592    have hleft (M : Tensor4) : (g x)⁻¹*(g x*M)=M := by
 22593      rw [← mul_assoc,actual_inverse_left (g x) (hi x hx),one_mul]
 22594    have hright (M : Tensor4) : g x*((g x)⁻¹*M)=M := by
 22595      rw [← mul_assoc,actual_inverse_right (g x) (hi x hx),one_mul]
 22596    simp only [hleft,hright]
 22597    module
 22598  
 22599  #print axioms metric_lie_connection_variation
 22600  
 22601  theorem metric_lie_connection_first_derivative
 22602      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (V : VectorField4)
 22603      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 22604      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 22605      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 22606      HasDerivAt (fun t => perturbedLeviCivita g (coordinateMetricLie g V) t x i)
 22607        (coordinateConnectionLie (leviCivitaField g (fun y => (g y)⁻¹)) V x i) 0 := by
 22608    rw [← metric_lie_connection_variation U hU g V hg hV hs hi x hx i]
 22609    exact levi_civita_metric_first_variation U hU g (coordinateMetricLie g V)
 22610      hg (coordinate_metric_lie_smooth U hU V g hV hg) x hx (hi x hx) i
 22611  
 22612  #print axioms metric_lie_connection_first_derivative
 22613  
 22614  theorem metric_lie_ricci_reduced_to_connection
 22615      (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (V : VectorField4)
 22616      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 22617      (hs : ∀ x∈U, (g x)ᵀ=g x) (hi : ∀ x∈U, IsUnit (g x))
 22618      (x : Coordinate4) (hx : x∈U) (b j : Fin 4) :
 22619      HasDerivAt (fun t => coordinateRicci
 22620        (perturbedLeviCivita g (coordinateMetricLie g V) t) x b j)
 22621        (ricciVariation (leviCivitaField g (fun y => (g y)⁻¹))
 22622          (coordinateConnectionLie (leviCivitaField g (fun y => (g y)⁻¹)) V) x b j) 0 := by
 22623    have he : EqOn (metricConnectionVariation g (coordinateMetricLie g V))
 22624        (coordinateConnectionLie (leviCivitaField g (fun y => (g y)⁻¹)) V) U := by
 22625      intro y hy
 22626      funext i
 22627      exact metric_lie_connection_variation U hU g V hg hV hs hi y hy i
 22628    have H := metric_ricci_first_variation U hU g (coordinateMetricLie g V)
 22629      hg (coordinate_metric_lie_smooth U hU V g hV hg) hi x hx b j
 22630    rw [ricci_variation_congr_on U hU _ _ _ he x hx] at H
 22631    exact H
 22632  
 22633  #print axioms metric_lie_ricci_reduced_to_connection
 22634  
 22635  end
 22636  end ChatgptAudit.MetricLieConnection
 22637  ''',
 22638      "TGLExt/EulerMetricPullback.lean":
 22639  r'''-- ---------------------------------------------------------------------
 22640  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 22641  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 22642  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 22643  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 22644  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 22645  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 22646  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 22647  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 22648  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 22649  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 22650  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 22651  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 22652  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 22653  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 22654  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 22655  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 22656  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 22657  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 22658  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 22659  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 22660  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 22661  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 22662  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 22663  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 22664  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 22665  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 22666  -- ---------------------------------------------------------------------
 22667  import TGLExt.LieMetricJets
 22668  import Mathlib.Topology.Instances.Matrix
 22669  
 22670  set_option autoImplicit false
 22671  set_option maxHeartbeats 800000
 22672  namespace ChatgptAudit.EulerPullback
 22673  open Matrix Filter Topology Set ChatgptAudit.Boost044 ChatgptAudit.MetricLie
 22674  open scoped ContDiff Matrix.Norms.Elementwise
 22675  noncomputable section
 22676  
 22677  def eulerMap (V : VectorField4) (t : ℝ) (x : Coordinate4) : Coordinate4 :=
 22678    x + t • V x
 22679  
 22680  def eulerJacobian (V : VectorField4) (t : ℝ) (x : Coordinate4) : Tensor4 :=
 22681    1 + t • vectorJacobian V x
 22682  
 22683  def eulerMetricPullback (g : TensorField4) (V : VectorField4) (t : ℝ)
 22684      (x : Coordinate4) : Tensor4 :=
 22685    (eulerJacobian V t x)ᵀ * g (eulerMap V t x) * eulerJacobian V t x
 22686  
 22687  theorem euler_map_zero (V : VectorField4) (x : Coordinate4) : eulerMap V 0 x = x := by
 22688    simp only [eulerMap,zero_smul,add_zero]
 22689  
 22690  theorem euler_jacobian_zero (V : VectorField4) (x : Coordinate4) :
 22691      eulerJacobian V 0 x = 1 := by
 22692    simp only [eulerJacobian,zero_smul,add_zero]
 22693  
 22694  theorem euler_pullback_zero (g : TensorField4) (V : VectorField4) (x : Coordinate4) :
 22695      eulerMetricPullback g V 0 x = g x := by
 22696    simp only [eulerMetricPullback,euler_map_zero,euler_jacobian_zero,
 22697      Matrix.transpose_one,one_mul,mul_one]
 22698  
 22699  theorem vector_fderiv_is_jacobian (V : VectorField4) (x : Coordinate4)
 22700      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) :
 22701      fderiv ℝ V x = boostMatrixAction (vectorJacobian V x) := by
 22702    have hv : DifferentiableAt ℝ V x := differentiableAt_pi.mpr hV
 22703    ext v a
 22704    have ha := (hasFDerivAt_pi'.mp hv.hasFDerivAt a).fderiv
 22705    change (fderiv ℝ V x v) a = (boostMatrixAction (vectorJacobian V x) v) a
 22706    rw [boost_matrix_action_apply]
 22707    calc
 22708      (fderiv ℝ V x v) a = fderiv ℝ (fun y => V y a) x v :=
 22709        (congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L v) ha).symm
 22710      _ = scalarAlong (fun _ => v) (fun y => V y a) x :=
 22711        (scalarAlong_eq_fderiv (fun _ => v) (fun y => V y a) x).symm
 22712      _ = (vectorJacobian V x *ᵥ v) a := by
 22713        simp only [scalarAlong,vectorJacobian,vectorPartial,Matrix.mulVec,dotProduct]
 22714        apply Finset.sum_congr rfl
 22715        intro i _
 22716        ring
 22717  
 22718  theorem euler_map_hasFDerivAt (V : VectorField4) (x : Coordinate4) (t : ℝ)
 22719      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) :
 22720      HasFDerivAt (eulerMap V t) (boostMatrixAction (eulerJacobian V t x)) x := by
 22721    have hv : DifferentiableAt ℝ V x := differentiableAt_pi.mpr hV
 22722    have hd := (hasFDerivAt_id x).add (hv.hasFDerivAt.const_smul t)
 22723    have he : ContinuousLinearMap.id ℝ Coordinate4 + t • fderiv ℝ V x =
 22724        boostMatrixAction (eulerJacobian V t x) := by
 22725      rw [vector_fderiv_is_jacobian V x hV]
 22726      ext v
 22727      simp only [_root_.add_apply,_root_.smul_apply,
 22728        ContinuousLinearMap.id_apply,boost_matrix_action_apply,eulerJacobian,
 22729        Matrix.add_mulVec,Matrix.one_mulVec,Matrix.smul_mulVec]
 22730    rw [he] at hd
 22731    exact hd
 22732  
 22733  theorem euler_jacobian_is_spatial_derivative (V : VectorField4) (x : Coordinate4)
 22734      (t : ℝ) (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) :
 22735      vectorJacobian (eulerMap V t) x = eulerJacobian V t x := by
 22736    ext a b
 22737    have hd := hasFDerivAt_pi'.mp (euler_map_hasFDerivAt V x t hV) a
 22738    change fderiv ℝ (fun y => eulerMap V t y a) x (Pi.single b 1) =
 22739      eulerJacobian V t x a b
 22740    rw [hd.fderiv]
 22741    change (boostMatrixAction (eulerJacobian V t x) (Pi.single b 1)) a = _
 22742    rw [boost_matrix_action_apply,Matrix.mulVec_single_one]
 22743    rfl
 22744  
 22745  theorem euler_map_hasDerivAt (V : VectorField4) (x : Coordinate4) (t : ℝ) :
 22746      HasDerivAt (fun s => eulerMap V s x) (V x) t := by
 22747    apply hasDerivAt_pi.mpr
 22748    intro a
 22749    change HasDerivAt (fun s : ℝ => x a + s * V x a) (V x a) t
 22750    exact (hasDerivAt_mul_const (V x a)).const_add (x a)
 22751  
 22752  theorem euler_jacobian_hasDerivAt (V : VectorField4) (x : Coordinate4) (t : ℝ) :
 22753      HasDerivAt (fun s => eulerJacobian V s x) (vectorJacobian V x) t := by
 22754    apply hasDerivAt_pi.mpr
 22755    intro a
 22756    apply hasDerivAt_pi.mpr
 22757    intro b
 22758    change HasDerivAt (fun s : ℝ => (1 : Tensor4) a b + s * vectorJacobian V x a b)
 22759      (vectorJacobian V x a b) t
 22760    exact (hasDerivAt_mul_const (vectorJacobian V x a b)).const_add ((1 : Tensor4) a b)
 22761  
 22762  theorem euler_metric_transport_derivative (g : TensorField4) (V : VectorField4)
 22763      (x : Coordinate4) (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x) :
 22764      HasMatrixDerivAt (fun t => g (eulerMap V t x)) (matrixTransport V g x) 0 := by
 22765    intro a b
 22766    have hga : DifferentiableAt ℝ (fun y => g y a b) (eulerMap V 0 x) := by
 22767      rw [euler_map_zero]
 22768      exact hg a b
 22769    have hd := hga.hasFDerivAt.comp_hasDerivAt 0 (euler_map_hasDerivAt V x 0)
 22770    have he : fderiv ℝ (fun y => g y a b) (eulerMap V 0 x) (V x) =
 22771        matrixTransport V g x a b := by
 22772      rw [euler_map_zero,← scalarAlong_eq_fderiv V (fun y => g y a b) x]
 22773      rfl
 22774    rw [he] at hd
 22775    exact hd
 22776  
 22777  theorem euler_metric_pullback_matrix_derivative (g : TensorField4) (V : VectorField4)
 22778      (x : Coordinate4) (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x) :
 22779      HasMatrixDerivAt (fun t => eulerMetricPullback g V t x)
 22780        (coordinateMetricLie g V x) 0 := by
 22781    have hJ : HasMatrixDerivAt (fun t => eulerJacobian V t x) (vectorJacobian V x) 0 := by
 22782      intro a b
 22783      exact hasDerivAt_pi.mp (hasDerivAt_pi.mp (euler_jacobian_hasDerivAt V x 0) a) b
 22784    have hG := euler_metric_transport_derivative g V x hg
 22785    have hJG := matrix_curve_deriv_mul (fun t => (eulerJacobian V t x)ᵀ)
 22786      (fun t => g (eulerMap V t x)) (vectorJacobian V x)ᵀ (matrixTransport V g x) 0
 22787      (matrix_curve_deriv_transpose _ _ 0 hJ) hG
 22788    have hd := matrix_curve_deriv_mul
 22789      (fun t => (eulerJacobian V t x)ᵀ * g (eulerMap V t x))
 22790      (fun t => eulerJacobian V t x)
 22791      ((vectorJacobian V x)ᵀ * g (eulerMap V 0 x) +
 22792        (eulerJacobian V 0 x)ᵀ * matrixTransport V g x)
 22793      (vectorJacobian V x) 0 hJG hJ
 22794    have he :
 22795        (((vectorJacobian V x)ᵀ * g (eulerMap V 0 x) +
 22796          (eulerJacobian V 0 x)ᵀ * matrixTransport V g x) * eulerJacobian V 0 x +
 22797          ((eulerJacobian V 0 x)ᵀ * g (eulerMap V 0 x)) * vectorJacobian V x) =
 22798        coordinateMetricLie g V x := by
 22799      rw [euler_map_zero,euler_jacobian_zero,Matrix.transpose_one,one_mul,mul_one,one_mul,
 22800        coordinate_metric_lie_matrix_formula]
 22801      abel
 22802    rw [he] at hd
 22803    exact hd
 22804  
 22805  theorem euler_metric_pullback_hasDerivAt (g : TensorField4) (V : VectorField4)
 22806      (x : Coordinate4) (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x) :
 22807      HasDerivAt (fun t => eulerMetricPullback g V t x) (coordinateMetricLie g V x) 0 := by
 22808    apply hasDerivAt_pi.mpr
 22809    intro a
 22810    apply hasDerivAt_pi.mpr
 22811    exact euler_metric_pullback_matrix_derivative g V x hg a
 22812  
 22813  theorem euler_jacobian_det_positive_near (V : VectorField4) (x : Coordinate4) :
 22814      ∀ᶠ t in 𝓝 (0 : ℝ), 0 < (eulerJacobian V t x).det := by
 22815    have hc : Continuous (fun t : ℝ => eulerJacobian V t x) :=
 22816      continuous_const.add (continuous_id.smul continuous_const)
 22817    exact (isOpen_lt continuous_const hc.matrix_det).mem_nhds
 22818      (by
 22819        change 0 < (eulerJacobian V 0 x).det
 22820        rw [euler_jacobian_zero,Matrix.det_one]
 22821        norm_num)
 22822  
 22823  theorem euler_map_mem_near (U : Set Coordinate4) (hU : IsOpen U)
 22824      (V : VectorField4) (x : Coordinate4) (hx : x ∈ U) :
 22825      ∀ᶠ t in 𝓝 (0 : ℝ), eulerMap V t x ∈ U := by
 22826    have hc : Continuous (fun t : ℝ => eulerMap V t x) :=
 22827      continuous_const.add (continuous_id.smul continuous_const)
 22828    exact hc.continuousAt.eventually (hU.mem_nhds (by
 22829      change eulerMap V 0 x ∈ U
 22830      rwa [euler_map_zero]))
 22831  
 22832  theorem smooth_euler_pullback_realizes_lie (U : Set Coordinate4) (hU : IsOpen U)
 22833      (g : TensorField4) (V : VectorField4)
 22834      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 22835      (x : Coordinate4) (hx : x ∈ U) :
 22836      (∀ t, HasFDerivAt (eulerMap V t) (boostMatrixAction (eulerJacobian V t x)) x) ∧
 22837        HasDerivAt (fun t => eulerMetricPullback g V t x) (coordinateMetricLie g V x) 0 := by
 22838    exact ⟨fun t => euler_map_hasFDerivAt V x t (smooth_vector_differentiableAt U hU V hV x hx),
 22839      euler_metric_pullback_hasDerivAt g V x (smooth_matrix_differentiableAt U hU g hg x hx)⟩
 22840  
 22841  theorem smooth_euler_local_certificate (U : Set Coordinate4) (hU : IsOpen U)
````
