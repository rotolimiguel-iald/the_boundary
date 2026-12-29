<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 14 de 484 · reading edition, part 14 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 15.055 a 16.373 do um.py; bytes [1010336, 1081064) da fonte (o original exato desta faixa: `curl -L -r 1010336-1081063 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0013.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0015.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0014.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 15055      (probabilityFieldCurve U hU P hP htrace x v hx).tangent 0 =
 15056        directionalVariation P x v := by
 15057    simp [probabilityFieldCurve]
 15058  
 15059  theorem probability_field_curve_fisher (U : Set Coordinate4) (hU : IsOpen U)
 15060      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15061      (htrace : ∀ y, ∑ i, P y i = 1) (x v : Coordinate4) (hx : x ∈ U) :
 15062      diagonalFisher (P x) ((probabilityFieldCurve U hU P hP htrace x v hx).tangent 0) =
 15063        tensorQuad (fisherTensorField P x) v := by
 15064    rw [probability_field_curve_tangent, fisher_field_directional]
 15065  
 15066  
 15067  
 15068  /-- The derivative data of a Bernoulli field at a point. -/
 15069  theorem bernoulli_tensor (p : ℝ) (w : Coordinate4) (hp : p ≠ 0) (hq : 1 - p ≠ 0) :
 15070      fisherTensorAt ![1-p, p] ![-w, w] =
 15071        (p*(1-p))⁻¹ • Matrix.vecMulVec w w := by
 15072    ext a b
 15073    simp only [fisher_tensor_entries, Fin.sum_univ_two, Matrix.cons_val_zero,
 15074      Matrix.cons_val_one, Pi.neg_apply, Matrix.smul_apply, Matrix.vecMulVec,
 15075      Matrix.of_apply, smul_eq_mul]
 15076    field_simp
 15077    ring
 15078  
 15079  /-- The pullback coefficient for p=sin²(theta), away from the zero-probability endpoints. -/
 15080  theorem angular_bernoulli_tensor (theta : ℝ) (w : Coordinate4)
 15081      (hs : Real.sin theta ≠ 0) (hc : Real.cos theta ≠ 0) :
 15082      fisherTensorAt ![(Real.cos theta)^2, (Real.sin theta)^2]
 15083        ![-((2*Real.sin theta*Real.cos theta) • w),
 15084          (2*Real.sin theta*Real.cos theta) • w] =
 15085        (4 : ℝ) • Matrix.vecMulVec w w := by
 15086    ext a b
 15087    simp only [fisher_tensor_entries, Fin.sum_univ_two, Matrix.cons_val_zero,
 15088      Matrix.cons_val_one, Pi.neg_apply, Pi.smul_apply, Matrix.smul_apply,
 15089      Matrix.vecMulVec, Matrix.of_apply, smul_eq_mul]
 15090    have hfirst : (-(2*Real.sin theta*Real.cos theta*w a)) *
 15091        (-(2*Real.sin theta*Real.cos theta*w b)) / (Real.cos theta)^2 =
 15092        4*(Real.sin theta)^2*w a*w b := by
 15093      field_simp
 15094      ring
 15095    have hsecond : (2*Real.sin theta*Real.cos theta*w a) *
 15096        (2*Real.sin theta*Real.cos theta*w b) / (Real.sin theta)^2 =
 15097        4*(Real.cos theta)^2*w a*w b := by
 15098      field_simp
 15099      ring
 15100    rw [hfirst, hsecond]
 15101    have hunit := congrArg (fun z : ℝ => 4*z*w a*w b) (Real.sin_sq_add_cos_sq theta)
 15102    nlinarith only [hunit]
 15103  
 15104  theorem angular_bernoulli_directional (theta : ℝ) (w v : Coordinate4)
 15105      (hs : Real.sin theta ≠ 0) (hc : Real.cos theta ≠ 0) :
 15106      tensorQuad (fisherTensorAt ![(Real.cos theta)^2, (Real.sin theta)^2]
 15107        ![-((2*Real.sin theta*Real.cos theta) • w),
 15108          (2*Real.sin theta*Real.cos theta) • w]) v =
 15109        4*(covectorRead w v)^2 := by
 15110    rw [angular_bernoulli_tensor theta w hs hc]
 15111    simp only [tensorQuad, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
 15112    change 4*tensorQuad (Matrix.vecMulVec w w) v = _
 15113    rw [outer_tensor_quad]
 15114  
 15115  
 15116  
 15117  /-- Microscopic matching retains a field-derived Fisher tensor, without zero tangent. -/
 15118  theorem probability_field_geometric_compatibility
 15119      (U : Set Coordinate4) (hU : IsOpen U)
 15120      (g : TensorField4) (Gamma : ConnectionField4) (T : TensorField4)
 15121      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 15122      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 15123      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15124      (htrace : ∀ y, ∑ i, P y i = 1)
 15125      (x v : Coordinate4) (hx : x ∈ U)
 15126      (screen : ChatgptAudit.Flow019.EquilibriumScreenData U g Gamma x v)
 15127      (ht : ∀ i j a, Gamma x i a j = Gamma x j a i)
 15128      (hp : ∀ i, 0 < P x i) (rate eta : ℝ) (hrate : rate ≠ 0)
 15129      (hheat : Tendsto (fun t => microscopicHeatError
 15130        (probabilityFieldCurve U hU P hP htrace x v hx) rate
 15131        (ChatgptAudit.Flow020.constructedHeat screen T rate hU hg hT) t / t^2)
 15132        (𝓝[<] 0) (𝓝 0))
 15133      (harea : Tendsto (fun t => microscopicAreaError
 15134        (probabilityFieldCurve U hU P hP htrace x v hx) eta
 15135        (inducedArea g screen.curve screen.screen.vectors) t / t^2)
 15136        (𝓝[<] 0) (𝓝 0)) :
 15137      eta * tensorQuad (coordinateRicci Gamma x) v =
 15138        2*Real.pi*tensorQuad (T x) v + tensorQuad (fisherTensorField P x) v := by
 15139    have hh := geometric_microscopic_compatibility
 15140      (probabilityFieldCurve U hU P hP htrace x v hx) U hU g Gamma T hg hG hT
 15141      x v screen ht hp rate eta hrate hheat harea
 15142    simpa only [probability_field_curve_fisher] using hh
 15143  
 15144  
 15145  #print axioms fisherTensorAt
 15146  #print axioms probabilityDifferential
 15147  #print axioms directionalVariation
 15148  #print axioms fisherTensorField
 15149  #print axioms fisher_tensor_entries
 15150  #print axioms fisher_tensor_symmetric
 15151  #print axioms fisher_tensor_directional
 15152  #print axioms fisher_tensor_nonnegative
 15153  #print axioms fisher_tensor_null_iff
 15154  #print axioms fisher_tensor_positive_iff
 15155  #print axioms fisher_field_entries
 15156  #print axioms fisher_field_symmetric
 15157  #print axioms fisher_field_directional
 15158  #print axioms fisher_field_nonnegative
 15159  #print axioms directional_variation_fderiv
 15160  #print axioms fisher_field_smooth
 15161  #print axioms probability_line_derivative
 15162  #print axioms probability_line_eventually
 15163  #print axioms probability_weights_derivative
 15164  #print axioms directional_variation_continuous
 15165  #print axioms probabilityFieldCurve
 15166  #print axioms probability_field_curve_tangent
 15167  #print axioms probability_field_curve_fisher
 15168  #print axioms bernoulli_tensor
 15169  #print axioms angular_bernoulli_tensor
 15170  #print axioms angular_bernoulli_directional
 15171  #print axioms probability_field_geometric_compatibility
 15172  end
 15173  end ChatgptAudit.FisherField
 15174  ''',
 15175      "TGLExt/FiniteCoherentSources.lean":
 15176  r'''-- ---------------------------------------------------------------------
 15177  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 15178  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 15179  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 15180  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 15181  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 15182  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 15183  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 15184  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 15185  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 15186  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 15187  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 15188  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 15189  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 15190  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 15191  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 15192  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 15193  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 15194  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 15195  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 15196  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 15197  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 15198  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 15199  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 15200  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 15201  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 15202  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 15203  -- ---------------------------------------------------------------------
 15204  import TGLExt.ScalarStressConservation
 15205  
 15206  set_option autoImplicit false
 15207  set_option maxHeartbeats 10000000
 15208  namespace ChatgptAudit.FiniteCoherentSource
 15209  open Matrix Filter Topology Set ChatgptAudit.Coherent023 ChatgptAudit.Unitary022
 15210  open scoped ContDiff
 15211  noncomputable section
 15212  variable {J : Type} [Fintype J]
 15213  
 15214  theorem tensor_field_jet_finite_sum (A : J → TensorField4) (x : Coordinate4)
 15215      (hA : ∀ q a b, DifferentiableAt ℝ (fun y => A q y a b) x) :
 15216      tensorFieldJet (fun y => ∑ q, A q y) x = ∑ q, tensorFieldJet (A q) x := by
 15217    funext i
 15218    ext a b
 15219    simp only [tensorFieldJet, Matrix.sum_apply, Finset.sum_apply]
 15220    unfold coordinatePartial
 15221    rw [fderiv_fun_sum (fun q _ => hA q a b)]
 15222    simp
 15223  
 15224  theorem covariant_tensor_jet_finite_sum (A : J → Tensor4)
 15225      (dA : J → Fin 4 → Tensor4) (Gamma : Fin 4 → Tensor4) (i : Fin 4) :
 15226      covariantTensorJet (∑ q, A q) (∑ q, dA q) Gamma i =
 15227        ∑ q, covariantTensorJet (A q) (dA q) Gamma i := by
 15228    simp only [covariantTensorJet, Finset.sum_apply, Matrix.mul_sum, Matrix.sum_mul,
 15229      Finset.sum_sub_distrib]
 15230  
 15231  theorem tensor_field_divergence_finite_sum (gInv : TensorField4) (Gamma : ConnectionField4)
 15232      (A : J → TensorField4) (x : Coordinate4)
 15233      (hA : ∀ q a b, DifferentiableAt ℝ (fun y => A q y a b) x) (j : Fin 4) :
 15234      tensorFieldDivergence gInv Gamma (fun y => ∑ q, A q y) x j =
 15235        ∑ q, tensorFieldDivergence gInv Gamma (A q) x j := by
 15236    simp only [tensorFieldDivergence, tensor_field_jet_finite_sum A x hA,
 15237      tensorJetDivergence, covariant_tensor_jet_finite_sum, Matrix.sum_apply, Finset.mul_sum]
 15238    calc
 15239      _ = ∑ i : Fin 4, ∑ q : J, ∑ k : Fin 4,
 15240          gInv x i k * covariantTensorJet (A q x) (tensorFieldJet (A q) x) (Gamma x) i k j := by
 15241        apply Finset.sum_congr rfl
 15242        intro i _
 15243        exact Finset.sum_comm
 15244      _ = _ := Finset.sum_comm
 15245  
 15246  /-- Constant weights: spatially varying weights would contribute derivative terms. -/
 15247  def finiteCovectorStressField (g gInv : TensorField4) (w : J → CovectorField4)
 15248      (weight coupling : J → ℝ) : TensorField4 :=
 15249    fun x => ∑ q, weight q • covectorStressField g gInv (w q) (coupling q) x
 15250  
 15251  def finiteCoherentStressField (g gInv : TensorField4) (w : J → CovectorField4)
 15252      (weight a b u v : J → ℝ) : TensorField4 :=
 15253    finiteCovectorStressField g gInv w weight (fun q => coherentCoupling (a q) (b q) (u q) (v q))
 15254  
 15255  theorem finite_covector_stress_symmetric (g gInv : TensorField4)
 15256      (w : J → CovectorField4) (weight coupling : J → ℝ) (x : Coordinate4)
 15257      (hg : (g x)ᵀ = g x) :
 15258      (finiteCovectorStressField g gInv w weight coupling x)ᵀ =
 15259        finiteCovectorStressField g gInv w weight coupling x := by
 15260    simp only [finiteCovectorStressField, Matrix.transpose_sum, Matrix.transpose_smul]
 15261    apply Finset.sum_congr rfl
 15262    intro q _
 15263    rw [covectorStressField, covector_stress_symmetric _ _ _ _ hg]
 15264  
 15265  theorem finite_covector_stress_quad (g gInv : TensorField4) (w : J → CovectorField4)
 15266      (weight coupling : J → ℝ) (x d : Coordinate4) :
 15267      tensorQuad (finiteCovectorStressField g gInv w weight coupling x) d =
 15268        ∑ q, weight q * coupling q *
 15269          ((covectorRead (w q x) d)^2 -
 15270            (tensorQuad (gInv x) (w q x)/2)*tensorQuad (g x) d) := by
 15271    simp only [finiteCovectorStressField, tensorQuad, Matrix.sum_mulVec, dotProduct_sum,
 15272      Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
 15273    change (∑ q, weight q * tensorQuad
 15274      (covectorStress (g x) (gInv x) (w q x) (coupling q)) d) = _
 15275    simp only [covector_stress_quad]
 15276    apply Finset.sum_congr rfl
 15277    intro q _
 15278    dsimp only [tensorQuad]
 15279    ring
 15280  
 15281  theorem finite_covector_stress_null (g gInv : TensorField4) (w : J → CovectorField4)
 15282      (weight coupling : J → ℝ) (x d : Coordinate4)
 15283      (hn : tensorQuad (g x) d = 0) :
 15284      tensorQuad (finiteCovectorStressField g gInv w weight coupling x) d =
 15285        ∑ q, weight q * coupling q * (covectorRead (w q x) d)^2 := by
 15286    rw [finite_covector_stress_quad]
 15287    simp only [hn, mul_zero, sub_zero]
 15288  
 15289  theorem finite_covector_stress_null_nonnegative (g gInv : TensorField4)
 15290      (w : J → CovectorField4) (weight coupling : J → ℝ) (x d : Coordinate4)
 15291      (hn : tensorQuad (g x) d = 0) (hcoef : ∀ q, 0 ≤ weight q * coupling q) :
 15292      0 ≤ tensorQuad (finiteCovectorStressField g gInv w weight coupling x) d := by
 15293    rw [finite_covector_stress_null g gInv w weight coupling x d hn]
 15294    exact Finset.sum_nonneg (fun q _ => mul_nonneg (hcoef q) (sq_nonneg _))
 15295  
 15296  theorem finite_covector_stress_smooth (U : Set Coordinate4) (g gInv : TensorField4)
 15297      (w : J → CovectorField4) (weight coupling : J → ℝ)
 15298      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 15299      (hw : ∀ q, SmoothVectorOn U (w q)) :
 15300      SmoothMatrixOn U (finiteCovectorStressField g gInv w weight coupling) := by
 15301    intro a b
 15302    simp only [finiteCovectorStressField, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
 15303    apply ContDiffOn.sum
 15304    intro q _
 15305    exact contDiffOn_const.mul
 15306      ((covector_stress_field_smooth U g gInv (w q) (coupling q) hg hgi (hw q)) a b)
 15307  
 15308  theorem finite_covector_stress_divergence (U : Set Coordinate4) (hU : IsOpen U)
 15309      (g gInv : TensorField4) (Gamma : ConnectionField4) (w : J → CovectorField4)
 15310      (weight coupling : J → ℝ) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 15311      (hw : ∀ q, SmoothVectorOn U (w q)) (x : Coordinate4) (hx : x ∈ U) (j : Fin 4) :
 15312      tensorFieldDivergence gInv Gamma (finiteCovectorStressField g gInv w weight coupling) x j =
 15313        ∑ q, weight q * tensorFieldDivergence gInv Gamma
 15314          (covectorStressField g gInv (w q) (coupling q)) x j := by
 15315    have hd (q : J) (a b : Fin 4) :
 15316        DifferentiableAt ℝ (fun y => covectorStressField g gInv (w q) (coupling q) y a b) x :=
 15317      smooth_matrix_differentiableAt U hU _ (covector_stress_field_smooth U g gInv
 15318        (w q) (coupling q) hg hgi (hw q)) x hx a b
 15319    unfold finiteCovectorStressField
 15320    rw [tensor_field_divergence_finite_sum gInv Gamma
 15321      (fun q y => weight q • covectorStressField g gInv (w q) (coupling q) y) x
 15322      (fun q a b => (hd q a b).const_mul (weight q)) j]
 15323    apply Finset.sum_congr rfl
 15324    intro q _
 15325    exact tensorFieldDivergence_const_smul gInv Gamma (weight q)
 15326      (covectorStressField g gInv (w q) (coupling q)) x (hd q) j
 15327  
 15328  /-- Closedness and the covector wave equation are sufficient for each sector's conservation. -/
 15329  theorem finite_covector_stress_conserved (U : Set Coordinate4) (hU : IsOpen U)
 15330      (g gInv : TensorField4) (Gamma : ConnectionField4) (w : J → CovectorField4)
 15331      (weight coupling : J → ℝ) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 15332      (hw : ∀ q, SmoothVectorOn U (w q))
 15333      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x ∈ U, (g x)ᵀ = g x)
 15334      (hl : ∀ x ∈ U, gInv x * g x = 1) (hr : ∀ x ∈ U, g x * gInv x = 1)
 15335      (ht : ∀ x ∈ U, ∀ i j k, Gamma x i k j = Gamma x j k i)
 15336      (hclosed : ∀ q, ClosedCovectorOn U (w q))
 15337      (hwave : ∀ q, CovectorWaveOn U gInv Gamma (w q)) :
 15338      ∀ x ∈ U, ∀ j, tensorFieldDivergence gInv Gamma
 15339        (finiteCovectorStressField g gInv w weight coupling) x j = 0 := by
 15340    intro x hx j
 15341    rw [finite_covector_stress_divergence U hU g gInv Gamma w weight coupling hg hgi hw x hx j]
 15342    apply Finset.sum_eq_zero
 15343    intro q _
 15344    rw [covector_stress_conserved_on U hU g gInv Gamma (w q) (coupling q)
 15345      hg hgi (hw q) hm hs hl hr ht (hclosed q) (hwave q) x hx j, mul_zero]
 15346  
 15347  theorem finite_coherent_stress_null (g gInv : TensorField4) (w : J → CovectorField4)
 15348      (weight a b u v : J → ℝ) (x d : Coordinate4) (hn : tensorQuad (g x) d = 0) :
 15349      tensorQuad (finiteCoherentStressField g gInv w weight a b u v x) d =
 15350        ∑ q, weight q * coherentCoupling (a q) (b q) (u q) (v q) *
 15351          (covectorRead (w q x) d)^2 :=
 15352    finite_covector_stress_null g gInv w weight _ x d hn
 15353  
 15354  theorem finite_response_matches_null_source (g gInv : TensorField4) (w : J → CovectorField4)
 15355      (weight a b u v : J → ℝ) (x d : Coordinate4) (hn : tensorQuad (g x) d = 0) :
 15356      (∑ q, weight q * unitaryResponse (a q) (b q) (covectorRead (w q x) d) (u q) (v q)) =
 15357        -Real.pi * tensorQuad (finiteCoherentStressField g gInv w weight a b u v x) d := by
 15358    rw [finite_coherent_stress_null g gInv w weight a b u v x d hn, Finset.mul_sum]
 15359    apply Finset.sum_congr rfl
 15360    intro q _
 15361    rw [response_coupling_identity]
 15362    ring
 15363  
 15364  theorem finite_coherent_stress_symmetric (g gInv : TensorField4)
 15365      (w : J → CovectorField4) (weight a b u v : J → ℝ) (x : Coordinate4)
 15366      (hg : (g x)ᵀ = g x) :
 15367      (finiteCoherentStressField g gInv w weight a b u v x)ᵀ =
 15368        finiteCoherentStressField g gInv w weight a b u v x :=
 15369    finite_covector_stress_symmetric g gInv w weight _ x hg
 15370  
 15371  theorem finite_coherent_stress_smooth (U : Set Coordinate4) (g gInv : TensorField4)
 15372      (w : J → CovectorField4) (weight a b u v : J → ℝ)
 15373      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 15374      (hw : ∀ q, SmoothVectorOn U (w q)) :
 15375      SmoothMatrixOn U (finiteCoherentStressField g gInv w weight a b u v) :=
 15376    finite_covector_stress_smooth U g gInv w weight _ hg hgi hw
 15377  
 15378  theorem finite_coherent_stress_conserved (U : Set Coordinate4) (hU : IsOpen U)
 15379      (g gInv : TensorField4) (Gamma : ConnectionField4) (w : J → CovectorField4)
 15380      (weight a b u v : J → ℝ) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 15381      (hw : ∀ q, SmoothVectorOn U (w q))
 15382      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x ∈ U, (g x)ᵀ = g x)
 15383      (hl : ∀ x ∈ U, gInv x * g x = 1) (hr : ∀ x ∈ U, g x * gInv x = 1)
 15384      (ht : ∀ x ∈ U, ∀ i j k, Gamma x i k j = Gamma x j k i)
 15385      (hclosed : ∀ q, ClosedCovectorOn U (w q))
 15386      (hwave : ∀ q, CovectorWaveOn U gInv Gamma (w q)) :
 15387      ∀ x ∈ U, ∀ j, tensorFieldDivergence gInv Gamma
 15388        (finiteCoherentStressField g gInv w weight a b u v) x j = 0 :=
 15389    finite_covector_stress_conserved U hU g gInv Gamma w weight _ hg hgi hw
 15390      hm hs hl hr ht hclosed hwave
 15391  
 15392  /-- A vector of directional frequencies remains linear; the responses are summed after squaring. -/
 15393  def finiteDirectionalFrequencies (w : J → CovectorField4) (x d : Coordinate4) : J → ℝ :=
 15394    fun q => covectorRead (w q x) d
 15395  
 15396  omit [Fintype J] in
 15397  theorem finite_directional_frequencies_add (w : J → CovectorField4) (x d e : Coordinate4) :
 15398      finiteDirectionalFrequencies w x (d+e) =
 15399        finiteDirectionalFrequencies w x d + finiteDirectionalFrequencies w x e := by
 15400    funext q
 15401    exact covector_read_add _ _ _
 15402  
 15403  omit [Fintype J] in
 15404  theorem finite_directional_frequencies_smul (w : J → CovectorField4) (x d : Coordinate4) (c : ℝ) :
 15405      finiteDirectionalFrequencies w x (c • d) = c • finiteDirectionalFrequencies w x d := by
 15406    funext q
 15407    exact covector_read_smul _ _ _
 15408  
 15409  /-- Two independent squares cannot be replaced by one covector square. -/
 15410  theorem two_covector_squares_not_one :
 15411      ¬ ∃ w : Coordinate4, ∀ d : Coordinate4,
 15412        d 0 ^ 2 + d 1 ^ 2 = (covectorRead w d)^2 := by
 15413    rintro ⟨w, hw⟩
 15414    have h0 := hw ![1,0,0,0]
 15415    have h1 := hw ![0,1,0,0]
 15416    have h2 := hw ![1,1,0,0]
 15417    simp only [covectorRead, dotProduct, Fin.sum_univ_four, Matrix.cons_val_zero,
 15418      Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three,
 15419      mul_zero, mul_one, add_zero, zero_add] at h0 h1 h2
 15420    norm_num at h0 h1 h2
 15421    have hp : w 0 * w 1 = 0 := by nlinarith
 15422    have hn0 : w 0 ≠ 0 := by intro hz; rw [hz] at h0; norm_num at h0
 15423    have hn1 : w 1 ≠ 0 := by intro hz; rw [hz] at h1; norm_num at h1
 15424    exact (mul_ne_zero hn0 hn1) hp
 15425  
 15426  
 15427  
 15428  /-- A concrete inhabited family: arbitrary constant covectors on the flat metric. -/
 15429  theorem finite_constant_covectors_flat_conserved (w : J → Coordinate4)
 15430      (weight coupling : J → ℝ) (x : Coordinate4) (j : Fin 4) :
 15431      tensorFieldDivergence (fun _ => TGLExt.eta4) (fun _ => 0)
 15432        (finiteCovectorStressField (fun _ => TGLExt.eta4) (fun _ => TGLExt.eta4)
 15433          (fun q _ => w q) weight coupling) x j = 0 := by
 15434    simp [tensorFieldDivergence, tensorJetDivergence, covariantTensorJet,
 15435      tensorFieldJet, coordinatePartial, finiteCovectorStressField, covectorStressField]
 15436  
 15437  
 15438  #print axioms tensor_field_jet_finite_sum
 15439  #print axioms covariant_tensor_jet_finite_sum
 15440  #print axioms tensor_field_divergence_finite_sum
 15441  #print axioms finiteCovectorStressField
 15442  #print axioms finiteCoherentStressField
 15443  #print axioms finite_covector_stress_symmetric
 15444  #print axioms finite_covector_stress_quad
 15445  #print axioms finite_covector_stress_null
 15446  #print axioms finite_covector_stress_null_nonnegative
 15447  #print axioms finite_covector_stress_smooth
 15448  #print axioms finite_covector_stress_divergence
 15449  #print axioms finite_covector_stress_conserved
 15450  #print axioms finite_coherent_stress_null
 15451  #print axioms finite_response_matches_null_source
 15452  #print axioms finite_coherent_stress_symmetric
 15453  #print axioms finite_coherent_stress_smooth
 15454  #print axioms finite_coherent_stress_conserved
 15455  #print axioms finiteDirectionalFrequencies
 15456  #print axioms finite_directional_frequencies_add
 15457  #print axioms finite_directional_frequencies_smul
 15458  #print axioms two_covector_squares_not_one
 15459  #print axioms finite_constant_covectors_flat_conserved
 15460  end
 15461  end ChatgptAudit.FiniteCoherentSource
 15462  ''',
 15463      "TGLExt/JointUnitaryPreparation.lean":
 15464  r'''-- ---------------------------------------------------------------------
 15465  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 15466  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 15467  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 15468  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 15469  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 15470  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 15471  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 15472  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 15473  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 15474  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 15475  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 15476  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 15477  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 15478  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 15479  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 15480  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 15481  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 15482  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 15483  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 15484  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 15485  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 15486  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 15487  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 15488  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 15489  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 15490  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 15491  -- ---------------------------------------------------------------------
 15492  import TGLExt.UnitaryEntropyResponse
 15493  import TGLExt.DirectionalUnitaryFamily
 15494  import Mathlib.Data.Matrix.Block
 15495  
 15496  set_option autoImplicit false
 15497  set_option maxHeartbeats 1500000
 15498  namespace ChatgptAudit.JointUnitary
 15499  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.Unitary022
 15500    ChatgptAudit.Coherent023
 15501  noncomputable section
 15502  variable {ι : Type} [Fintype ι]
 15503  
 15504  structure UnitaryLabelData (ι : Type) [Fintype ι] where
 15505    weight : ι → ℝ
 15506    weight_pos : ∀ j, 0 < weight j
 15507    weight_sum : ∑ j, weight j = 1
 15508    axisA : ι → ℝ
 15509    axisB : ι → ℝ
 15510    initialU : ι → ℝ
 15511    initialV : ι → ℝ
 15512    axis_normalized : ∀ j, (axisA j)^2 + (axisB j)^2 = 1
 15513    initial_normalized : ∀ j, (initialU j)^2 + (initialV j)^2 = 1
 15514    positive_u : ∀ j, 0 < initialU j
 15515    positive_v : ∀ j, 0 < initialV j
 15516  
 15517  def labelledWeights (weight : ι → ℝ) (p : ι → Fin 2 → ℝ) :
 15518      ι × Fin 2 → ℝ := fun k => weight k.1 * p k.1 k.2
 15519  
 15520  def jointBase (C : UnitaryLabelData ι) : ι × Fin 2 → ℝ :=
 15521    labelledWeights C.weight (fun j => baseWeights (C.initialU j) (C.initialV j))
 15522  
 15523  def jointWeights (C : UnitaryLabelData ι) (frequency : ι → ℝ) (t : ℝ) :
 15524      ι × Fin 2 → ℝ :=
 15525    labelledWeights C.weight (fun j => pairWeights (C.axisA j) (C.axisB j)
 15526      (frequency j) (C.initialU j) (C.initialV j) t)
 15527  
 15528  theorem joint_weights_normalized (C : UnitaryLabelData ι)
 15529      (frequency : ι → ℝ) (t : ℝ) : ∑ k, jointWeights C frequency t k = 1 := by
 15530    unfold jointWeights labelledWeights
 15531    rw [Fintype.sum_prod_type]
 15532    simp only [← Finset.mul_sum, pair_weights_normalized _ _ _ _ _ _ (C.initial_normalized _),
 15533      mul_one]
 15534    exact C.weight_sum
 15535  
 15536  theorem joint_weights_nonnegative (C : UnitaryLabelData ι)
 15537      (frequency : ι → ℝ) (t : ℝ) : ∀ k, 0 ≤ jointWeights C frequency t k := by
 15538    intro k
 15539    exact mul_nonneg (C.weight_pos k.1).le
 15540      (pair_weights_nonnegative _ _ _ _ _ _ (C.axis_normalized k.1) k.2)
 15541  
 15542  theorem joint_base_positive (C : UnitaryLabelData ι) : ∀ k, 0 < jointBase C k := by
 15543    intro k
 15544    exact mul_pos (C.weight_pos k.1)
 15545      (base_weights_positive _ _ (C.positive_u k.1) (C.positive_v k.1) k.2)
 15546  
 15547  def jointUnitaryCurve (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15548      DiagonalStateCurve (jointBase C) where
 15549    weights := jointWeights C frequency
 15550    tangent := fun t k => C.weight k.1 * pairTangent (C.axisA k.1) (C.axisB k.1)
 15551      (frequency k.1) (C.initialU k.1) (C.initialV k.1) t k.2
 15552    at_zero := by
 15553      intro k
 15554      dsimp only [jointWeights, jointBase, labelledWeights]
 15555      rw [pair_weights_at_zero]
 15556    trace_one := joint_weights_normalized C frequency
 15557    derivative_zero := fun k => (pair_weights_derivative _ _ _ _ _ 0 k.2).const_mul (C.weight k.1)
 15558    derivative_past := by
 15559      filter_upwards [] with t
 15560      intro k
 15561      exact (pair_weights_derivative _ _ _ _ _ t k.2).const_mul (C.weight k.1)
 15562    tangent_continuous := by
 15563      intro k
 15564      exact continuousAt_const.mul
 15565        ((unitaryStateCurve (C.axisA k.1) (C.axisB k.1) (frequency k.1)
 15566          (C.initialU k.1) (C.initialV k.1) (C.initial_normalized k.1)).tangent_continuous k.2)
 15567  
 15568  theorem joint_curve_tangent_zero (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15569      (jointUnitaryCurve C frequency).tangent 0 = 0 := by
 15570    funext k
 15571    simp only [jointUnitaryCurve, pair_tangent_at_zero, Pi.zero_apply, mul_zero]
 15572  
 15573  theorem joint_weights_positive_near (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15574      ∀ᶠ t in 𝓝 (0 : ℝ), ∀ k, 0 < jointWeights C frequency t k :=
 15575    state_curve_positive_near (jointUnitaryCurve C frequency) (joint_base_positive C)
 15576  
 15577  theorem entropy_atom_scaled (weight q : ℝ) :
 15578      entropyAtom (weight*q) = weight * entropyAtom q - weight*q*Real.log weight := by
 15579    by_cases hw : weight = 0
 15580    · simp [hw, entropyAtom]
 15581    by_cases hq : q = 0
 15582    · simp [hq, entropyAtom]
 15583    unfold entropyAtom
 15584    rw [Real.log_mul hw hq]
 15585    ring
 15586  
 15587  theorem entropy_labelled_decomposition (weight : ι → ℝ) (p : ι → Fin 2 → ℝ)
 15588      (hn : ∀ j, ∑ b, p j b = 1) :
 15589      finiteEntropy (labelledWeights weight p) =
 15590        finiteEntropy weight + ∑ j, weight j * finiteEntropy (p j) := by
 15591    unfold finiteEntropy
 15592    rw [Fintype.sum_prod_type, ← Finset.sum_add_distrib]
 15593    apply Finset.sum_congr rfl
 15594    intro j _
 15595    simp only [labelledWeights, Fin.sum_univ_two, entropy_atom_scaled]
 15596    have hp : p j 1 = 1 - p j 0 := by
 15597      have h := hn j
 15598      simp only [Fin.sum_univ_two] at h
 15599      linarith
 15600    rw [hp]
 15601    unfold entropyAtom
 15602    ring
 15603  
 15604  theorem modular_labelled_decomposition (weight : ι → ℝ)
 15605      (hw : ∀ j, 0 < weight j) (p r : ι → Fin 2 → ℝ)
 15606      (hp : ∀ j b, 0 < p j b) (hnp : ∀ j, ∑ b, p j b = 1)
 15607      (hnr : ∀ j, ∑ b, r j b = 1) :
 15608      modularIncrement (labelledWeights weight p) (labelledWeights weight r) =
 15609        ∑ j, weight j * modularIncrement (p j) (r j) := by
 15610    unfold modularIncrement
 15611    rw [Fintype.sum_prod_type]
 15612    apply Finset.sum_congr rfl
 15613    intro j _
 15614    simp only [labelledWeights, Fin.sum_univ_two]
 15615    rw [Real.log_mul (ne_of_gt (hw j)) (ne_of_gt (hp j 0)),
 15616      Real.log_mul (ne_of_gt (hw j)) (ne_of_gt (hp j 1))]
 15617    have hp1 : p j 1 = 1 - p j 0 := by
 15618      have h := hnp j
 15619      simp only [Fin.sum_univ_two] at h
 15620      linarith
 15621    have hr1 : r j 1 = 1 - r j 0 := by
 15622      have h := hnr j
 15623      simp only [Fin.sum_univ_two] at h
 15624      linarith
 15625    rw [hp1, hr1]
 15626    ring
 15627  
 15628  theorem joint_entropy_decomposition (C : UnitaryLabelData ι)
 15629      (frequency : ι → ℝ) (t : ℝ) :
 15630      finiteEntropy (jointWeights C frequency t) = finiteEntropy C.weight +
 15631        ∑ j, C.weight j * finiteEntropy
 15632          (pairWeights (C.axisA j) (C.axisB j) (frequency j) (C.initialU j) (C.initialV j) t) := by
 15633    apply entropy_labelled_decomposition
 15634    intro j
 15635    exact pair_weights_normalized _ _ _ _ _ _ (C.initial_normalized j)
 15636  
 15637  theorem joint_base_entropy_decomposition (C : UnitaryLabelData ι) :
 15638      finiteEntropy (jointBase C) = finiteEntropy C.weight +
 15639        ∑ j, C.weight j * finiteEntropy (baseWeights (C.initialU j) (C.initialV j)) := by
 15640    apply entropy_labelled_decomposition
 15641    intro j
 15642    simpa only [baseWeights, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
 15643      using C.initial_normalized j
 15644  
 15645  theorem joint_entropy_increment (C : UnitaryLabelData ι)
 15646      (frequency : ι → ℝ) (t : ℝ) :
 15647      finiteEntropy (jointWeights C frequency t) - finiteEntropy (jointBase C) =
 15648        ∑ j, C.weight j * (finiteEntropy
 15649          (pairWeights (C.axisA j) (C.axisB j) (frequency j) (C.initialU j) (C.initialV j) t) -
 15650            finiteEntropy (baseWeights (C.initialU j) (C.initialV j))) := by
 15651    rw [joint_entropy_decomposition, joint_base_entropy_decomposition]
 15652    simp only [mul_sub, Finset.sum_sub_distrib]
 15653    ring
 15654  
 15655  theorem joint_modular_increment (C : UnitaryLabelData ι)
 15656      (frequency : ι → ℝ) (t : ℝ) :
 15657      modularIncrement (jointBase C) (jointWeights C frequency t) =
 15658        ∑ j, C.weight j * modularIncrement (baseWeights (C.initialU j) (C.initialV j))
 15659          (pairWeights (C.axisA j) (C.axisB j) (frequency j) (C.initialU j) (C.initialV j) t) := by
 15660    apply modular_labelled_decomposition _ C.weight_pos
 15661    · intro j
 15662      exact base_weights_positive _ _ (C.positive_u j) (C.positive_v j)
 15663    · intro j
 15664      simpa only [baseWeights, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
 15665        using C.initial_normalized j
 15666    · intro j
 15667      exact pair_weights_normalized _ _ _ _ _ _ (C.initial_normalized j)
 15668  
 15669  def jointResponse (C : UnitaryLabelData ι) (frequency : ι → ℝ) : ℝ :=
 15670    ∑ j, C.weight j * unitaryResponse (C.axisA j) (C.axisB j)
 15671      (frequency j) (C.initialU j) (C.initialV j)
 15672  
 15673  theorem joint_modular_quadratic_limit (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15674      Tendsto (fun t => modularIncrement (jointBase C) (jointWeights C frequency t) / t^2)
 15675        (𝓝[<] (0 : ℝ)) (𝓝 (jointResponse C frequency)) := by
 15676    have hl := tendsto_finsetSum Finset.univ (fun j _ =>
 15677      (unitary_modular_quadratic_limit (C.axisA j) (C.axisB j) (frequency j)
 15678        (C.initialU j) (C.initialV j) (C.positive_u j) (C.positive_v j)).const_mul (C.weight j))
 15679    have he : (fun t => modularIncrement (jointBase C) (jointWeights C frequency t) / t^2) =
 15680        (fun t => ∑ j, C.weight j *
 15681          (modularIncrement (baseWeights (C.initialU j) (C.initialV j))
 15682            (pairWeights (C.axisA j) (C.axisB j) (frequency j) (C.initialU j) (C.initialV j) t) / t^2)) := by
 15683      funext t
 15684      rw [joint_modular_increment, Finset.sum_div]
 15685      apply Finset.sum_congr rfl
 15686      intro j _
 15687      ring
 15688    rw [he]
 15689    exact hl
 15690  
 15691  theorem joint_entropy_quadratic_limit (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15692      Tendsto (fun t => (finiteEntropy (jointWeights C frequency t) - finiteEntropy (jointBase C)) / t^2)
 15693        (𝓝[<] (0 : ℝ)) (𝓝 (jointResponse C frequency)) := by
 15694    have hl := tendsto_finsetSum Finset.univ (fun j _ =>
 15695      (unitary_entropy_quadratic_limit (C.axisA j) (C.axisB j) (frequency j)
 15696        (C.initialU j) (C.initialV j) (C.initial_normalized j)
 15697        (C.positive_u j) (C.positive_v j)).const_mul (C.weight j))
 15698    have he : (fun t => (finiteEntropy (jointWeights C frequency t) - finiteEntropy (jointBase C)) / t^2) =
 15699        (fun t => ∑ j, C.weight j *
 15700          ((finiteEntropy (pairWeights (C.axisA j) (C.axisB j) (frequency j)
 15701            (C.initialU j) (C.initialV j) t) -
 15702            finiteEntropy (baseWeights (C.initialU j) (C.initialV j))) / t^2)) := by
 15703      funext t
 15704      rw [joint_entropy_increment, Finset.sum_div]
 15705      apply Finset.sum_congr rfl
 15706      intro j _
 15707      ring
 15708    rw [he]
 15709    exact hl
 15710  
 15711  theorem joint_relative_entropy_quadratic_zero (C : UnitaryLabelData ι) (frequency : ι → ℝ) :
 15712      Tendsto (fun t => diagonalRelativeEntropy (jointWeights C frequency t) (jointBase C) / t^2)
 15713        (𝓝[<] (0 : ℝ)) (𝓝 0) := by
 15714    apply (relative_entropy_quadratic_zero_iff (jointUnitaryCurve C frequency)
 15715      (joint_base_positive C)).mpr
 15716    exact joint_curve_tangent_zero C frequency
 15717  
 15718  def jointCovectorCurve (C : UnitaryLabelData ι) (w : ι → Coordinate4) (direction : Coordinate4) :
 15719      DiagonalStateCurve (jointBase C) :=
 15720    jointUnitaryCurve C (fun j => covectorRead (w j) direction)
 15721  
 15722  theorem joint_covector_response (C : UnitaryLabelData ι)
 15723      (w : ι → Coordinate4) (direction : Coordinate4) :
 15724      jointResponse C (fun j => covectorRead (w j) direction) =
 15725        ∑ j, C.weight j * unitaryResponse (C.axisA j) (C.axisB j)
 15726          1 (C.initialU j) (C.initialV j) * (covectorRead (w j) direction)^2 := by
 15727    unfold jointResponse
 15728    apply Finset.sum_congr rfl
 15729    intro j _
 15730    unfold unitaryResponse
 15731    ring
 15732  
 15733  /-- Matrix.blockDiagonal uses (branch,label); probabilities explicitly use (label,branch). -/
 15734  def jointBlockFlow [DecidableEq ι] (C : UnitaryLabelData ι) (frequency : ι → ℝ) (t : ℝ) :
 15735      Matrix (Fin 2 × ι) (Fin 2 × ι) ℂ :=
 15736    Matrix.blockDiagonal (fun j => pairFlow (C.axisA j) (C.axisB j) (frequency j) t)
 15737  
 15738  theorem joint_block_flow_unitary [DecidableEq ι] (C : UnitaryLabelData ι)
 15739      (frequency : ι → ℝ) (t : ℝ) :
 15740      (jointBlockFlow C frequency t)ᴴ * jointBlockFlow C frequency t = 1 ∧
 15741        jointBlockFlow C frequency t * (jointBlockFlow C frequency t)ᴴ = 1 := by
 15742    unfold jointBlockFlow
 15743    constructor
 15744    · rw [Matrix.blockDiagonal_conjTranspose, ← Matrix.blockDiagonal_mul]
 15745      simp only [pair_flow_adjoint_mul _ _ _ _ (C.axis_normalized _)]
 15746      exact Matrix.blockDiagonal_one
 15747    · rw [Matrix.blockDiagonal_conjTranspose, ← Matrix.blockDiagonal_mul]
 15748      simp only [pair_flow_mul_adjoint _ _ _ _ (C.axis_normalized _)]
 15749      exact Matrix.blockDiagonal_one
 15750  
 15751  def jointInitialAmplitude (C : UnitaryLabelData ι) (k : Fin 2 × ι) : ℂ :=
 15752    (Real.sqrt (C.weight k.2) : ℂ) * initialPair (C.initialU k.2) (C.initialV k.2) k.1
 15753  
 15754  def jointBlockAmplitude (C : UnitaryLabelData ι) (frequency : ι → ℝ) (t : ℝ)
 15755      (k : Fin 2 × ι) : ℂ :=
 15756    (Real.sqrt (C.weight k.2) : ℂ) * evolvedPair (C.axisA k.2) (C.axisB k.2)
 15757      (frequency k.2) (C.initialU k.2) (C.initialV k.2) t k.1
 15758  
 15759  theorem joint_block_amplitude_weights (C : UnitaryLabelData ι)
 15760      (frequency : ι → ℝ) (t : ℝ) (k : Fin 2 × ι) :
 15761      jointBlockAmplitude C frequency t k * star (jointBlockAmplitude C frequency t k) =
 15762        (jointWeights C frequency t (k.2,k.1) : ℂ) := by
 15763    have hs : (Real.sqrt (C.weight k.2) : ℂ)^2 = (C.weight k.2 : ℂ) := by
 15764      exact_mod_cast Real.sq_sqrt (C.weight_pos k.2).le
 15765    calc
 15766      jointBlockAmplitude C frequency t k * star (jointBlockAmplitude C frequency t k) =
 15767          (Real.sqrt (C.weight k.2) : ℂ)^2 *
 15768            (evolvedPair (C.axisA k.2) (C.axisB k.2) (frequency k.2)
 15769              (C.initialU k.2) (C.initialV k.2) t k.1 *
 15770              star (evolvedPair (C.axisA k.2) (C.axisB k.2) (frequency k.2)
 15771                (C.initialU k.2) (C.initialV k.2) t k.1)) := by
 15772        simp only [jointBlockAmplitude, star_mul, Complex.star_def, Complex.conj_ofReal]
 15773        ring
 15774      _ = (C.weight k.2 : ℂ) *
 15775          (pairWeights (C.axisA k.2) (C.axisB k.2) (frequency k.2)
 15776            (C.initialU k.2) (C.initialV k.2) t k.1 : ℂ) := by
 15777        rw [hs, pair_amplitude_weights _ _ _ _ _ _ (C.axis_normalized k.2)]
 15778      _ = (jointWeights C frequency t (k.2,k.1) : ℂ) := by
 15779        simp only [jointWeights, labelledWeights, Complex.ofReal_mul]
 15780  
 15781  theorem joint_block_flow_prepares_amplitude [DecidableEq ι]
 15782      (C : UnitaryLabelData ι) (frequency : ι → ℝ) (t : ℝ) :
 15783      jointBlockFlow C frequency t *ᵥ jointInitialAmplitude C = jointBlockAmplitude C frequency t := by
 15784    ext ⟨b,j⟩
 15785    simp only [jointBlockFlow, jointInitialAmplitude, jointBlockAmplitude,
 15786      Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Matrix.blockDiagonal_apply,
 15787      ite_mul, zero_mul]
 15788    simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true]
 15789    simp only [evolvedPair, Matrix.mulVec, dotProduct, Finset.mul_sum]
 15790    apply Finset.sum_congr rfl
 15791    intro a _
 15792    ring
 15793  
 15794  /-- A concrete two-label preparation with faithful diagonal base. -/
 15795  def twoLabelData : UnitaryLabelData (Fin 2) where
 15796    weight := fun _ => 1/2
 15797    weight_pos := by intro j; norm_num
 15798    weight_sum := by norm_num [Fin.sum_univ_two]
 15799    axisA := fun _ => 0
 15800    axisB := fun _ => 1
 15801    initialU := fun _ => 3/5
 15802    initialV := fun _ => 4/5
 15803    axis_normalized := by intro j; norm_num
 15804    initial_normalized := by intro j; norm_num
 15805    positive_u := by intro j; norm_num
 15806    positive_v := by intro j; norm_num
 15807  
 15808  theorem two_label_positive_response : 0 < jointResponse twoLabelData (fun _ => 1) := by
 15809    unfold jointResponse
 15810    rw [Fin.sum_univ_two]
 15811    dsimp only [twoLabelData]
 15812    nlinarith only [positive_control_response_strict]
 15813  
 15814  theorem two_label_zero_tangent_positive_response :
 15815      (jointUnitaryCurve twoLabelData (fun _ => 1)).tangent 0 = 0 ∧
 15816        0 < jointResponse twoLabelData (fun _ => 1) :=
 15817    ⟨joint_curve_tangent_zero _ _, two_label_positive_response⟩
 15818  
 15819  #print axioms UnitaryLabelData
 15820  #print axioms labelledWeights
 15821  #print axioms jointBase
 15822  #print axioms jointWeights
 15823  #print axioms joint_weights_normalized
 15824  #print axioms joint_weights_nonnegative
 15825  #print axioms joint_base_positive
 15826  #print axioms jointUnitaryCurve
 15827  #print axioms joint_curve_tangent_zero
 15828  #print axioms joint_weights_positive_near
 15829  #print axioms entropy_atom_scaled
 15830  #print axioms entropy_labelled_decomposition
 15831  #print axioms modular_labelled_decomposition
 15832  #print axioms joint_entropy_decomposition
 15833  #print axioms joint_base_entropy_decomposition
 15834  #print axioms joint_entropy_increment
 15835  #print axioms joint_modular_increment
 15836  #print axioms jointResponse
 15837  #print axioms joint_modular_quadratic_limit
 15838  #print axioms joint_entropy_quadratic_limit
 15839  #print axioms joint_relative_entropy_quadratic_zero
 15840  #print axioms jointCovectorCurve
 15841  #print axioms joint_covector_response
 15842  #print axioms jointBlockFlow
 15843  #print axioms joint_block_flow_unitary
 15844  #print axioms jointInitialAmplitude
 15845  #print axioms jointBlockAmplitude
 15846  #print axioms joint_block_amplitude_weights
 15847  #print axioms joint_block_flow_prepares_amplitude
 15848  #print axioms twoLabelData
 15849  #print axioms two_label_positive_response
 15850  #print axioms two_label_zero_tangent_positive_response
 15851  
 15852  end
 15853  end ChatgptAudit.JointUnitary
 15854  ''',
 15855      "TGLExt/CurvatureNonlinearVariation.lean":
 15856  r'''-- ---------------------------------------------------------------------
 15857  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 15858  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 15859  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 15860  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 15861  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 15862  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 15863  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 15864  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 15865  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 15866  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 15867  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 15868  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 15869  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 15870  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 15871  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 15872  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 15873  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 15874  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 15875  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 15876  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 15877  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 15878  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 15879  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 15880  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 15881  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 15882  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 15883  -- ---------------------------------------------------------------------
 15884  import TGLExt.VectorCurvatureCommutator
 15885  import TGLExt.MetricCurvatureSymmetries
 15886  
 15887  set_option autoImplicit false
 15888  set_option maxHeartbeats 5000000
 15889  namespace ChatgptAudit.CurvedConnection
 15890  open Matrix Filter Topology Set
 15891  open scoped ContDiff
 15892  noncomputable section
 15893  
 15894  def affineConnection (Gamma C : ConnectionField4) (t : ℝ) : ConnectionField4 :=
 15895    fun x i => Gamma x i + t • C x i
 15896  
 15897  def curvatureVariation (Gamma C : ConnectionField4) (x : Coordinate4)
 15898      (i j : Fin 4) : Tensor4 :=
 15899    connectionFirstJet C x i j - connectionFirstJet C x j i +
 15900      Gamma x i * C x j + C x i * Gamma x j -
 15901      Gamma x j * C x i - C x j * Gamma x i
 15902  
 15903  def curvatureQuadratic (C : ConnectionField4) (x : Coordinate4)
 15904      (i j : Fin 4) : Tensor4 := C x i * C x j - C x j * C x i
 15905  
 15906  def ricciVariation (Gamma C : ConnectionField4) (x : Coordinate4) : Tensor4 :=
 15907    fun b j => ∑ a, curvatureVariation Gamma C x a j a b
 15908  
 15909  def ricciQuadratic (C : ConnectionField4) (x : Coordinate4) : Tensor4 :=
 15910    fun b j => ∑ a, curvatureQuadratic C x a j a b
 15911  
 15912  def connectionGaugeDirection (Gamma : ConnectionField4) (B : TensorField4) :
 15913      ConnectionField4 := fun x i => mixedCovariantDerivative Gamma B x i
 15914  
 15915  theorem affine_connection_smooth (U : Set Coordinate4) (Gamma C : ConnectionField4)
 15916      (hG : SmoothConnectionOn U Gamma) (hC : SmoothConnectionOn U C) (t : ℝ) :
 15917      SmoothConnectionOn U (affineConnection Gamma C t) := by
 15918    intro i a b
 15919    exact (hG i a b).add ((hC i a b).const_smul t)
 15920  
 15921  theorem affine_connection_first_jet (U : Set Coordinate4) (hU : IsOpen U)
 15922      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15923      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U)
 15924      (t : ℝ) (i j : Fin 4) :
 15925      connectionFirstJet (affineConnection Gamma C t) x i j =
 15926        connectionFirstJet Gamma x i j + t • connectionFirstJet C x i j := by
 15927    have hGi := smooth_matrix_differentiableAt U hU _ (hG j) x hx
 15928    have hCi := smooth_matrix_differentiableAt U hU _ (hC j) x hx
 15929    change tensorFieldJet (fun y => Gamma y j + t • C y j) x i = _
 15930    have hScaled : ∀ a b, DifferentiableAt ℝ (fun y => (t • C y j) a b) x := by
 15931      intro a b
 15932      exact (hCi a b).const_mul t
 15933    rw [tensorFieldJet_add (fun y => Gamma y j) (fun y => t • C y j) x hGi hScaled,
 15934      tensorFieldJet_const_smul t (fun y => C y j) x hCi]
 15935    rfl
 15936  
 15937  theorem curvature_exact_expansion (U : Set Coordinate4) (hU : IsOpen U)
 15938      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15939      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U)
 15940      (t : ℝ) (i j : Fin 4) :
 15941      coordinateCurvature (affineConnection Gamma C t) x i j =
 15942        coordinateCurvature Gamma x i j +
 15943          t • curvatureVariation Gamma C x i j + t^2 • curvatureQuadratic C x i j := by
 15944    unfold coordinateCurvature connectionCurvatureJet
 15945    rw [affine_connection_first_jet U hU Gamma C hG hC x hx t i j,
 15946      affine_connection_first_jet U hU Gamma C hG hC x hx t j i]
 15947    simp only [affineConnection,curvatureVariation,curvatureQuadratic,
 15948      Matrix.add_mul,Matrix.mul_add,Matrix.smul_mul,Matrix.mul_smul]
 15949    module
 15950  
 15951  theorem curvature_exact_remainder (U : Set Coordinate4) (hU : IsOpen U)
 15952      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15953      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U)
 15954      (t : ℝ) (i j : Fin 4) :
 15955      coordinateCurvature (affineConnection Gamma C t) x i j -
 15956        coordinateCurvature Gamma x i j - t • curvatureVariation Gamma C x i j =
 15957          t^2 • curvatureQuadratic C x i j := by
 15958    rw [curvature_exact_expansion U hU Gamma C hG hC x hx t i j]
 15959    abel
 15960  
 15961  theorem curvature_parameter_derivative (U : Set Coordinate4) (hU : IsOpen U)
 15962      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15963      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U)
 15964      (t : ℝ) (i j a b : Fin 4) :
 15965      HasDerivAt (fun s => coordinateCurvature (affineConnection Gamma C s) x i j a b)
 15966        (curvatureVariation Gamma C x i j a b +
 15967          2*t*curvatureQuadratic C x i j a b) t := by
 15968    have he : (fun s => coordinateCurvature (affineConnection Gamma C s) x i j a b) =
 15969        (fun s => coordinateCurvature Gamma x i j a b +
 15970          s*curvatureVariation Gamma C x i j a b + s^2*curvatureQuadratic C x i j a b) := by
 15971      funext s
 15972      rw [curvature_exact_expansion U hU Gamma C hG hC x hx s i j]
 15973      rfl
 15974    rw [he]
 15975    convert ((hasDerivAt_const t (coordinateCurvature Gamma x i j a b)).add
 15976      ((hasDerivAt_id t).mul_const (curvatureVariation Gamma C x i j a b))).add
 15977        (((hasDerivAt_id t).pow 2).mul_const (curvatureQuadratic C x i j a b)) using 1 <;> first | rfl | norm_num [id_eq]
 15978  
 15979  theorem curvature_first_variation (U : Set Coordinate4) (hU : IsOpen U)
 15980      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15981      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U)
 15982      (i j a b : Fin 4) :
 15983      HasDerivAt (fun s => coordinateCurvature (affineConnection Gamma C s) x i j a b)
 15984        (curvatureVariation Gamma C x i j a b) 0 := by
 15985    simpa using curvature_parameter_derivative U hU Gamma C hG hC x hx 0 i j a b
 15986  
 15987  theorem ricci_exact_expansion (U : Set Coordinate4) (hU : IsOpen U)
 15988      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15989      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U) (t : ℝ) :
 15990      coordinateRicci (affineConnection Gamma C t) x =
 15991        coordinateRicci Gamma x + t • ricciVariation Gamma C x + t^2 • ricciQuadratic C x := by
 15992    ext b j
 15993    simp only [coordinateRicci,curvature_exact_expansion U hU Gamma C hG hC x hx,
 15994      Matrix.add_apply,Matrix.smul_apply,smul_eq_mul,Finset.sum_add_distrib,
 15995      Finset.mul_sum,ricciVariation,ricciQuadratic]
 15996  
 15997  theorem ricci_first_variation (U : Set Coordinate4) (hU : IsOpen U)
 15998      (Gamma C : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 15999      (hC : SmoothConnectionOn U C) (x : Coordinate4) (hx : x∈U) (b j : Fin 4) :
 16000      HasDerivAt (fun t => coordinateRicci (affineConnection Gamma C t) x b j)
 16001        (ricciVariation Gamma C x b j) 0 := by
 16002    simpa only [coordinateRicci,ricciVariation] using
 16003      HasDerivAt.fun_sum (u := Finset.univ)
 16004        (fun a _ => curvature_first_variation U hU Gamma C hG hC x hx a j a b)
 16005  
 16006  theorem gauge_direction_smooth (U : Set Coordinate4) (hU : IsOpen U)
 16007      (Gamma : ConnectionField4) (B : TensorField4)
 16008      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B) :
 16009      SmoothConnectionOn U (connectionGaugeDirection Gamma B) := by
 16010    intro i
 16011    exact SmoothMatrixOn.sub U _ _
 16012      (SmoothMatrixOn.add U _ _ (tensorFieldJet_smooth U hU B hB i)
 16013        (SmoothMatrixOn.mul U _ _ (hG i) hB))
 16014      (SmoothMatrixOn.mul U _ _ hB (hG i))
 16015  
 16016  theorem gauge_direction_first_jet (U : Set Coordinate4) (hU : IsOpen U)
 16017      (Gamma : ConnectionField4) (B : TensorField4)
 16018      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16019      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 16020      connectionFirstJet (connectionGaugeDirection Gamma B) x i j =
 16021        tensorFieldJet (fun y => tensorFieldJet B y j) x i +
 16022          connectionFirstJet Gamma x i j * B x + Gamma x j * tensorFieldJet B x i -
 16023          tensorFieldJet B x i * Gamma x j - B x * connectionFirstJet Gamma x i j := by
 16024    have hdiff (A : TensorField4) (hA : SmoothMatrixOn U A) :=
 16025      smooth_matrix_differentiableAt U hU A hA x hx
 16026    change tensorFieldJet (fun y => tensorFieldJet B y j + Gamma y j * B y - B y * Gamma y j) x i = _
 16027    rw [tensorFieldJet_sub _ _ x
 16028        (hdiff _ (SmoothMatrixOn.add U _ _ (tensorFieldJet_smooth U hU B hB j)
 16029          (SmoothMatrixOn.mul U _ _ (hG j) hB)))
 16030        (hdiff _ (SmoothMatrixOn.mul U _ _ hB (hG j))),
 16031      tensorFieldJet_add _ _ x (hdiff _ (tensorFieldJet_smooth U hU B hB j))
 16032        (hdiff _ (SmoothMatrixOn.mul U _ _ (hG j) hB))]
 16033    simp only [Pi.sub_apply,Pi.add_apply]
 16034    rw [tensorFieldJet_mul _ _ x (hdiff _ (hG j)) (hdiff _ hB) i,
 16035      tensorFieldJet_mul _ _ x (hdiff _ hB) (hdiff _ (hG j)) i]
 16036    simp only [connectionFirstJet]
 16037    abel
 16038  
 16039  theorem curvature_gauge_variation (U : Set Coordinate4) (hU : IsOpen U)
 16040      (Gamma : ConnectionField4) (B : TensorField4)
 16041      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16042      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 16043      curvatureVariation Gamma (connectionGaugeDirection Gamma B) x i j =
 16044        coordinateCurvature Gamma x i j * B x - B x * coordinateCurvature Gamma x i j := by
 16045    unfold curvatureVariation
 16046    rw [gauge_direction_first_jet U hU Gamma B hG hB x hx i j,
 16047      gauge_direction_first_jet U hU Gamma B hG hB x hx j i,
 16048      tensorFieldJet_commute U hU B hB x hx i j]
 16049    simp only [connectionGaugeDirection,mixedCovariantDerivative,coordinateCurvature,connectionCurvatureJet]
 16050    noncomm_ring
 16051  
 16052  theorem curvature_gauge_derivative (U : Set Coordinate4) (hU : IsOpen U)
 16053      (Gamma : ConnectionField4) (B : TensorField4)
 16054      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16055      (x : Coordinate4) (hx : x∈U) (i j a b : Fin 4) :
 16056      HasDerivAt
 16057        (fun t => coordinateCurvature (affineConnection Gamma (connectionGaugeDirection Gamma B) t) x i j a b)
 16058        ((coordinateCurvature Gamma x i j * B x - B x * coordinateCurvature Gamma x i j) a b) 0 := by
 16059    rw [← curvature_gauge_variation U hU Gamma B hG hB x hx i j]
 16060    exact curvature_first_variation U hU Gamma _ hG (gauge_direction_smooth U hU Gamma B hG hB) x hx i j a b
 16061  
 16062  theorem curvature_gauge_trace_zero (U : Set Coordinate4) (hU : IsOpen U)
 16063      (Gamma : ConnectionField4) (B : TensorField4)
 16064      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16065      (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 16066      Matrix.trace (curvatureVariation Gamma (connectionGaugeDirection Gamma B) x i j) = 0 := by
 16067    rw [curvature_gauge_variation U hU Gamma B hG hB x hx i j,Matrix.trace_sub,
 16068      Matrix.trace_mul_comm]
 16069    ring
 16070  
 16071  theorem flat_curvature_gauge_variation_zero (U : Set Coordinate4) (hU : IsOpen U)
 16072      (Gamma : ConnectionField4) (B : TensorField4)
 16073      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16074      (x : Coordinate4) (hx : x∈U) (i j : Fin 4)
 16075      (hflat : coordinateCurvature Gamma x i j = 0) :
 16076      curvatureVariation Gamma (connectionGaugeDirection Gamma B) x i j = 0 := by
 16077    rw [curvature_gauge_variation U hU Gamma B hG hB x hx i j,hflat,zero_mul,mul_zero,sub_self]
 16078  
 16079  
 16080  /-- Constant matrix connections can have nonzero curvature through their commutator. -/
 16081  theorem constant_connection_curvature (G : ConnectionMatrix4) (x : Coordinate4) (i j : Fin 4) :
 16082      coordinateCurvature (fun _ => G) x i j = G i * G j - G j * G i := by
 16083    have hz (a b : Fin 4) : connectionFirstJet (fun _ => G) x a b = 0 := by
 16084      ext k l
 16085      simp [connectionFirstJet,tensorFieldJet,coordinatePartial]
 16086    simp only [coordinateCurvature,connectionCurvatureJet,hz,sub_self,zero_add]
 16087  
 16088  /-- The quadratic term is nonzero for an explicit connection direction. -/
 16089  theorem nonzero_quadratic_control :
 16090      curvatureQuadratic
 16091        (fun _ i => if i=0 then Matrix.single 0 1 (1:ℝ) else Matrix.single 1 0 (1:ℝ))
 16092        0 0 1 0 0 = 1 := by
 16093    norm_num [curvatureQuadratic,Matrix.mul_apply,Fin.sum_univ_four,Matrix.single_apply]
 16094  
 16095  /-- Even a constant curved background need not have zero infinitesimal gauge variation. -/
 16096  theorem nonzero_curved_gauge_control :
 16097      ∃ (Gamma : ConnectionField4) (B : TensorField4),
 16098        SmoothConnectionOn univ Gamma ∧ SmoothMatrixOn univ B ∧
 16099          curvatureVariation Gamma (connectionGaugeDirection Gamma B) 0 0 1 0 1 = -1 := by
 16100    let Gamma : ConnectionField4 :=
 16101      fun _ i => if i=0 then Matrix.single 0 0 (1:ℝ) else Matrix.single 0 1 (1:ℝ)
 16102    let B : TensorField4 := fun _ => Matrix.single 0 0 (1:ℝ)
 16103    have hG : SmoothConnectionOn univ Gamma := fun _ _ _ => contDiffOn_const
 16104    have hB : SmoothMatrixOn univ B := fun _ _ => contDiffOn_const
 16105    refine ⟨Gamma,B,hG,hB,?_⟩
 16106    rw [curvature_gauge_variation univ isOpen_univ Gamma B hG hB 0 (mem_univ 0) 0 1,
 16107      constant_connection_curvature]
 16108    norm_num [Gamma,B,Matrix.sub_apply,Matrix.mul_apply,Fin.sum_univ_four,Matrix.single_apply]
 16109  
 16110  
 16111  /-- The first variation is the covariant exterior derivative of the connection direction. -/
 16112  theorem curvature_variation_covariant_exterior (Gamma C : ConnectionField4)
 16113      (x : Coordinate4) (i j : Fin 4) :
 16114      curvatureVariation Gamma C x i j =
 16115        mixedCovariantDerivative Gamma (fun y => C y j) x i -
 16116          mixedCovariantDerivative Gamma (fun y => C y i) x j := by
 16117    simp only [curvatureVariation,mixedCovariantDerivative,connectionFirstJet]
 16118    abel
 16119  
 16120  /-- Ricci contracts a base and a vector index; it is not the matrix trace used above. -/
 16121  theorem ricci_gauge_variation (U : Set Coordinate4) (hU : IsOpen U)
 16122      (Gamma : ConnectionField4) (B : TensorField4)
 16123      (hG : SmoothConnectionOn U Gamma) (hB : SmoothMatrixOn U B)
 16124      (x : Coordinate4) (hx : x∈U) (b j : Fin 4) :
 16125      ricciVariation Gamma (connectionGaugeDirection Gamma B) x b j =
 16126        ∑ a, (coordinateCurvature Gamma x a j * B x -
 16127          B x * coordinateCurvature Gamma x a j) a b := by
 16128    unfold ricciVariation
 16129    simp only [curvature_gauge_variation U hU Gamma B hG hB x hx]
 16130  
 16131  #print axioms affineConnection
 16132  #print axioms curvatureVariation
 16133  #print axioms curvatureQuadratic
 16134  #print axioms ricciVariation
 16135  #print axioms ricciQuadratic
 16136  #print axioms connectionGaugeDirection
 16137  #print axioms affine_connection_smooth
 16138  #print axioms affine_connection_first_jet
 16139  #print axioms curvature_exact_expansion
 16140  #print axioms curvature_exact_remainder
 16141  #print axioms curvature_parameter_derivative
 16142  #print axioms curvature_first_variation
 16143  #print axioms ricci_exact_expansion
 16144  #print axioms ricci_first_variation
 16145  #print axioms gauge_direction_smooth
 16146  #print axioms gauge_direction_first_jet
 16147  #print axioms curvature_gauge_variation
 16148  #print axioms curvature_gauge_derivative
 16149  #print axioms curvature_gauge_trace_zero
 16150  #print axioms flat_curvature_gauge_variation_zero
 16151  #print axioms constant_connection_curvature
 16152  #print axioms nonzero_quadratic_control
 16153  #print axioms nonzero_curved_gauge_control
 16154  #print axioms curvature_variation_covariant_exterior
 16155  #print axioms ricci_gauge_variation
 16156  end
 16157  end ChatgptAudit.CurvedConnection
 16158  ''',
 16159      "TGLExt/LeviCivitaMetricVariation.lean":
 16160  r'''-- ---------------------------------------------------------------------
 16161  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 16162  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 16163  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 16164  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 16165  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 16166  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 16167  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 16168  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 16169  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 16170  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 16171  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 16172  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 16173  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 16174  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 16175  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 16176  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 16177  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 16178  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 16179  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 16180  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 16181  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 16182  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 16183  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 16184  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 16185  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 16186  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 16187  -- ---------------------------------------------------------------------
 16188  import TGLExt.MetricFieldConnection
 16189  import TGLExt.TensorNullCone
 16190  import TGLExt.SmoothMatrixCalculus
 16191  import Mathlib.Analysis.Matrix.Normed
 16192  import Mathlib.Analysis.Calculus.FDeriv.Mul
 16193  
 16194  set_option autoImplicit false
 16195  set_option maxHeartbeats 5000000
 16196  namespace ChatgptAudit.MetricVariation
 16197  open Matrix Filter Topology Set
 16198  open scoped ContDiff Matrix.Norms.Operator
 16199  noncomputable section
 16200  
 16201  def metricPerturbation (g h : TensorField4) (t : ℝ) : TensorField4 :=
 16202    fun x => g x + t • h x
 16203  
 16204  def perturbedMetricInverse (g h : TensorField4) (t : ℝ) : TensorField4 :=
 16205    fun x => (metricPerturbation g h t x)⁻¹
 16206  
 16207  def perturbedLeviCivita (g h : TensorField4) (t : ℝ) :=
 16208    leviCivitaField (metricPerturbation g h t) (perturbedMetricInverse g h t)
 16209  
 16210  def metricConnectionVariation (g h : TensorField4) (x : Coordinate4) (i : Fin 4) : Tensor4 :=
 16211    (-((g x)⁻¹ * h x * (g x)⁻¹)) * lowerChristoffelJet (tensorFieldJet g x) i +
 16212      (g x)⁻¹ * lowerChristoffelJet (tensorFieldJet h x) i
 16213  
 16214  theorem matrix_affine_derivative (g h : Tensor4) :
 16215      HasDerivAt (fun t : ℝ => g+t • h) h 0 := by
 16216    convert! (hasDerivAt_const (0:ℝ) g).add ((hasDerivAt_id (0:ℝ)).smul_const h) using 1
 16217    simp
 16218  
 16219  theorem matrix_inverse_first_variation (g h : Tensor4) (hg : IsUnit g) :
 16220      HasDerivAt (fun t : ℝ => (g+t • h)⁻¹) (-(g⁻¹*h*g⁻¹)) 0 := by
 16221    rcases hg with ⟨u,rfl⟩
 16222    have hd := (hasFDerivAt_ringInverse (𝕜 := ℝ) u).comp_hasDerivAt_of_eq
 16223      (0:ℝ) (matrix_affine_derivative (u:Tensor4) h) (by simp)
 16224    have he : ((u⁻¹ : Tensor4ˣ) : Tensor4) = (u:Tensor4)⁻¹ := by
 16225      rw [Matrix.nonsing_inv_eq_ringInverse,Ring.inverse_unit]
 16226    simp only [Function.comp_def, _root_.neg_apply,
 16227      ContinuousLinearMap.mulLeftRight_apply, he] at hd
 16228    convert! hd using 1
 16229    simp only [Matrix.nonsing_inv_eq_ringInverse]
 16230  
 16231  theorem lower_christoffel_add (dg dh : Fin 4 → Tensor4) (i : Fin 4) :
 16232      lowerChristoffelJet (dg+dh) i = lowerChristoffelJet dg i + lowerChristoffelJet dh i := by
 16233    ext a b
 16234    simp only [lowerChristoffelJet,Pi.add_apply,Matrix.add_apply]
 16235    ring
 16236  
 16237  theorem lower_christoffel_smul (t : ℝ) (dh : Fin 4 → Tensor4) (i : Fin 4) :
 16238      lowerChristoffelJet (t • dh) i = t • lowerChristoffelJet dh i := by
 16239    ext a b
 16240    simp only [lowerChristoffelJet,Pi.smul_apply,Matrix.smul_apply,smul_eq_mul]
 16241    ring
 16242  
 16243  theorem metric_perturbation_jet (U : Set Coordinate4) (hU : IsOpen U)
 16244      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 16245      (x : Coordinate4) (hx : x∈U) (t : ℝ) :
 16246      tensorFieldJet (metricPerturbation g h t) x =
 16247        tensorFieldJet g x + t • tensorFieldJet h x := by
 16248    have hgd := smooth_matrix_differentiableAt U hU g hg x hx
 16249    have hhd := smooth_matrix_differentiableAt U hU h hh x hx
 16250    have hScaled : ∀ a b, DifferentiableAt ℝ (fun y => (t • h y) a b) x :=
 16251      fun a b => (hhd a b).const_mul t
 16252    exact (tensorFieldJet_add g (fun y => t • h y) x hgd hScaled).trans
 16253      (by rw [tensorFieldJet_const_smul t h x hhd])
 16254  
 16255  theorem perturbed_levi_civita_jet_formula (U : Set Coordinate4) (hU : IsOpen U)
 16256      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 16257      (x : Coordinate4) (hx : x∈U) (t : ℝ) (i : Fin 4) :
 16258      perturbedLeviCivita g h t x i =
 16259        (g x+t • h x)⁻¹ *
 16260          (lowerChristoffelJet (tensorFieldJet g x) i +
 16261            t • lowerChristoffelJet (tensorFieldJet h x) i) := by
 16262    unfold perturbedLeviCivita leviCivitaField leviCivitaJet
 16263    rw [metric_perturbation_jet U hU g h hg hh x hx t,lower_christoffel_add,lower_christoffel_smul]
 16264    rfl
 16265  
 16266  theorem levi_civita_metric_first_variation (U : Set Coordinate4) (hU : IsOpen U)
 16267      (g h : TensorField4) (hg : SmoothMatrixOn U g) (hh : SmoothMatrixOn U h)
 16268      (x : Coordinate4) (hx : x∈U) (hunit : IsUnit (g x)) (i : Fin 4) :
 16269      HasDerivAt (fun t : ℝ => perturbedLeviCivita g h t x i)
 16270        (metricConnectionVariation g h x i) 0 := by
 16271    have he : (fun t : ℝ => perturbedLeviCivita g h t x i) =
 16272        (fun t => (g x+t • h x)⁻¹ *
 16273          (lowerChristoffelJet (tensorFieldJet g x) i +
 16274            t • lowerChristoffelJet (tensorFieldJet h x) i)) := by
 16275      funext t
 16276      exact perturbed_levi_civita_jet_formula U hU g h hg hh x hx t i
 16277    rw [he]
 16278    have hd := (matrix_inverse_first_variation (g x) (h x) hunit).mul
 16279      (matrix_affine_derivative (lowerChristoffelJet (tensorFieldJet g x) i)
 16280        (lowerChristoffelJet (tensorFieldJet h x) i))
 16281    convert! hd using 1
 16282    simp [metricConnectionVariation]
 16283  
 16284  theorem metric_connection_variation_formula (g h : TensorField4)
 16285      (x : Coordinate4) (i : Fin 4) :
 16286      metricConnectionVariation g h x i =
 16287        -(g x)⁻¹ * h x * leviCivitaField g (fun y => (g y)⁻¹) x i +
 16288          (g x)⁻¹ * lowerChristoffelJet (tensorFieldJet h x) i := by
 16289    simp only [metricConnectionVariation,leviCivitaField,leviCivitaJet]
 16290    noncomm_ring
 16291  
 16292  
 16293  theorem metric_perturbation_symmetric (g h : TensorField4) (t : ℝ)
 16294      (x : Coordinate4) (hg : (g x)ᵀ=g x) (hh : (h x)ᵀ=h x) :
 16295      (metricPerturbation g h t x)ᵀ=metricPerturbation g h t x := by
 16296    simp only [metricPerturbation,Matrix.transpose_add,Matrix.transpose_smul,hg,hh]
 16297  
 16298  theorem matrix_perturbation_eventually_invertible (g h : Tensor4) (hg : IsUnit g) :
 16299      ∀ᶠ t : ℝ in 𝓝 0, IsUnit (g+t • h) := by
 16300    have hcont := (matrix_affine_derivative g h).continuousAt
 16301    have hnb : {M : Tensor4 | IsUnit M} ∈ 𝓝 (g+(0:ℝ) • h) := by
 16302      convert! (Units.isOpen (R := Tensor4)).mem_nhds hg using 1
 16303      simp
 16304      rfl
 16305    exact hcont.eventually hnb
 16306  
 16307  theorem perturbed_levi_civita_torsion_free (U : Set Coordinate4) (hU : IsOpen U)
 16308      (g h : TensorField4) (hg : ∀ x∈U, (g x)ᵀ=g x) (hh : ∀ x∈U, (h x)ᵀ=h x)
 16309      (t : ℝ) :
 16310      ∀ x∈U, ∀ i j a, perturbedLeviCivita g h t x i a j =
 16311        perturbedLeviCivita g h t x j a i :=
 16312    levi_civita_field_torsion_free U hU (metricPerturbation g h t)
 16313      (perturbedMetricInverse g h t)
 16314      (fun x hx => metric_perturbation_symmetric g h t x (hg x hx) (hh x hx))
 16315  
 16316  
 16317  theorem perturbed_levi_civita_metric_compatible (U : Set Coordinate4) (hU : IsOpen U)
 16318      (g h : TensorField4) (hg : ∀ x∈U, (g x)ᵀ=g x) (hh : ∀ x∈U, (h x)ᵀ=h x)
 16319      (t : ℝ) (hi : ∀ x∈U, IsUnit (metricPerturbation g h t x)) :
 16320      ∀ x∈U, ∀ i, covariantTensorJet (metricPerturbation g h t x)
 16321        (tensorFieldJet (metricPerturbation g h t) x) (perturbedLeviCivita g h t x) i=0 := by
 16322    exact levi_civita_field_metric_compatible U hU (metricPerturbation g h t)
 16323      (perturbedMetricInverse g h t)
 16324      (fun x hx => metric_perturbation_symmetric g h t x (hg x hx) (hh x hx))
 16325      (fun x hx => Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).mp (hi x hx)))
 16326      (fun x hx => Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp (hi x hx)))
 16327  
 16328  theorem constant_metric_jet (G : Tensor4) (x : Coordinate4) :
 16329      tensorFieldJet (fun _ => G) x=0 := by
 16330    ext i a b
 16331    simp [tensorFieldJet, coordinatePartial]
 16332  
 16333  theorem constant_background_metric_variation (G : Tensor4) (h : TensorField4)
 16334      (x : Coordinate4) (i : Fin 4) :
 16335      metricConnectionVariation (fun _ => G) h x i =
 16336        G⁻¹ * lowerChristoffelJet (tensorFieldJet h x) i := by
 16337    have hz : lowerChristoffelJet (0 : Fin 4 → Tensor4) i=0 := by
 16338      ext a b
 16339      simp [lowerChristoffelJet]
 16340    simp only [metricConnectionVariation, constant_metric_jet, hz, mul_zero, zero_add]
 16341  
 16342  #print axioms metricPerturbation
 16343  #print axioms perturbedMetricInverse
 16344  #print axioms perturbedLeviCivita
 16345  #print axioms metricConnectionVariation
 16346  #print axioms matrix_affine_derivative
 16347  #print axioms matrix_inverse_first_variation
 16348  #print axioms lower_christoffel_add
 16349  #print axioms lower_christoffel_smul
 16350  #print axioms metric_perturbation_jet
 16351  #print axioms perturbed_levi_civita_jet_formula
 16352  #print axioms levi_civita_metric_first_variation
 16353  #print axioms metric_connection_variation_formula
 16354  #print axioms metric_perturbation_symmetric
 16355  #print axioms matrix_perturbation_eventually_invertible
 16356  #print axioms perturbed_levi_civita_torsion_free
 16357  #print axioms perturbed_levi_civita_metric_compatible
 16358  #print axioms constant_metric_jet
 16359  #print axioms constant_background_metric_variation
 16360  end
 16361  end ChatgptAudit.MetricVariation
 16362  ''',
 16363      "TGLExt/FiniteResponseReconstruction.lean":
 16364  r'''-- ---------------------------------------------------------------------
 16365  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 16366  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 16367  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 16368  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 16369  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 16370  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 16371  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 16372  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 16373  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
````
