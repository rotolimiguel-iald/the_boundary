<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 52 de 484 · reading edition, part 52 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 65.232 a 66.564 do um.py; bytes [3697503, 3768138) da fonte (o original exato desta faixa: `curl -L -r 3697503-3768137 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0051.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0053.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0052.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 65232  theorem coordinatePartial_trace (A : TensorField4) (x : Coordinate4)
 65233      (hA : ∀ i j, DifferentiableAt ℝ (fun y => A y i j) x) (k : Fin 4) :
 65234      coordinatePartial (fun y => Matrix.trace (A y)) x k=Matrix.trace (tensorFieldJet A x k) :=
 65235    coordinatePartial_sum (fun i y => A y i i) x (fun i => hA i i) k
 65236  
 65237  theorem matrix_contraction_eq_trace (A B : Matrix (Fin 4) (Fin 4) ℝ) (hA : Aᵀ=A) :
 65238      (∑ i, ∑ j, A i j*B i j)=Matrix.trace (A*B) := by
 65239    change (∑ i, ∑ j, A i j*B i j)=∑ i, ∑ j, A i j*B j i
 65240    rw [Finset.sum_comm]
 65241    apply Finset.sum_congr rfl
 65242    intro i hi
 65243    apply Finset.sum_congr rfl
 65244    intro j hj
 65245    have he : A j i=A i j := congrArg (fun C : Matrix (Fin 4) (Fin 4) ℝ => C i j) hA
 65246    rw [he]
 65247  
 65248  theorem scalar_curvature_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65249      (gInv : TensorField4) (Gamma : ConnectionField4)
 65250      (hgi : SmoothMatrixOn U gInv) (hG : SmoothConnectionOn U Gamma) :
 65251      ContDiffOn ℝ ∞ (coordinateScalarCurvature gInv Gamma) U := by
 65252    have hR := coordinate_ricci_smooth U hU Gamma hG
 65253    unfold SmoothMatrixOn at hgi hR
 65254    unfold coordinateScalarCurvature
 65255    fun_prop
 65256  
 65257  theorem scalar_curvature_derivative (U : Set Coordinate4) (hU : IsOpen U)
 65258      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65259      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) (hG : SmoothConnectionOn U Gamma)
 65260      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 65261      (hl : ∀ x∈U, gInv x*g x=1) (hr : ∀ x∈U, g x*gInv x=1)
 65262      (x : Coordinate4) (hx : x∈U) (k : Fin 4) :
 65263      coordinatePartial (coordinateScalarCurvature gInv Gamma) x k =
 65264        Matrix.trace (gInv x*covariantTensorJet (coordinateRicci Gamma x)
 65265          (tensorFieldJet (coordinateRicci Gamma) x) (Gamma x) k) := by
 65266    have heq : coordinateScalarCurvature gInv Gamma =ᶠ[𝓝 x]
 65267        (fun y => Matrix.trace (gInv y*coordinateRicci Gamma y)) := by
 65268      filter_upwards [hU.mem_nhds hx] with y hy
 65269      exact matrix_contraction_eq_trace (gInv y) (coordinateRicci Gamma y)
 65270        (inverse_symmetric_of_symmetric (g y) (gInv y) (hs y hy) (hl y hy))
 65271    have hp : coordinatePartial (coordinateScalarCurvature gInv Gamma) x k=
 65272        coordinatePartial (fun y => Matrix.trace (gInv y*coordinateRicci Gamma y)) x k :=
 65273      congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single k 1)) heq.fderiv_eq
 65274    rw [hp,coordinatePartial_trace _ x
 65275      (smooth_matrix_differentiableAt U hU _ (SmoothMatrixOn.mul U _ _ hgi
 65276        (coordinate_ricci_smooth U hU Gamma hG)) x hx) k,
 65277      tensorFieldJet_mul _ _ x (smooth_matrix_differentiableAt U hU gInv hgi x hx)
 65278        (smooth_matrix_differentiableAt U hU _ (coordinate_ricci_smooth U hU Gamma hG) x hx),
 65279      inverse_metric_derivative U hU g gInv Gamma hg hgi hm hl hr x hx k]
 65280    simp only [covariantTensorJet,Matrix.sub_mul,Matrix.neg_mul,Matrix.mul_sub,
 65281      Matrix.trace_add,Matrix.trace_sub,Matrix.trace_neg]
 65282    rw [← Matrix.trace_mul_cycle (gInv x) (coordinateRicci Gamma x) (Gamma x k)]
 65283    simp only [Matrix.mul_assoc]
 65284    abel
 65285  
 65286  theorem geometric_contracted_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 65287      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65288      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) (hG : SmoothConnectionOn U Gamma)
 65289      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 65290      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65291      (hl : ∀ x∈U, gInv x*g x=1) (hr : ∀ x∈U, g x*gInv x=1)
 65292      (x : Coordinate4) (hx : x∈U) (j : Fin 4) :
 65293      2*tensorFieldDivergence gInv Gamma (coordinateRicci Gamma) x j=
 65294        coordinatePartial (coordinateScalarCurvature gInv Gamma) x j := by
 65295    have he := contracted_bianchi_algebra (gInv x) (lowerCovariantCurvatureDerivative g Gamma x)
 65296      (lower_covariant_first_skew U hU g Gamma hg hG hm hs x hx)
 65297      (lower_covariant_last_skew g Gamma x)
 65298      (lower_second_bianchi U hU g Gamma hG ht x hx) j
 65299    have hR := lower_covariant_ricci_contraction U hU g gInv Gamma hG x hx (hl x hx)
 65300    simp only [← hR] at he
 65301    rw [scalar_curvature_derivative U hU g gInv Gamma hg hgi hG hm hs hl hr x hx j]
 65302    simpa only [tensorFieldDivergence,tensorJetDivergence,Matrix.trace,Matrix.diag,Matrix.mul_apply] using he
 65303  
 65304  theorem geometric_einstein_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65305      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65306      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) (hG : SmoothConnectionOn U Gamma) :
 65307      SmoothMatrixOn U (geometricEinsteinTensor g gInv Gamma) := by
 65308    intro i j
 65309    exact (coordinate_ricci_smooth U hU Gamma hG i j).sub
 65310      (((scalar_curvature_smooth U hU gInv Gamma hgi hG).div_const 2).mul (hg i j))
 65311  
 65312  theorem geometric_einstein_conserved (U : Set Coordinate4) (hU : IsOpen U)
 65313      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65314      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) (hG : SmoothConnectionOn U Gamma)
 65315      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 65316      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65317      (hl : ∀ x∈U, gInv x*g x=1) (hr : ∀ x∈U, g x*gInv x=1)
 65318      (x : Coordinate4) (hx : x∈U) (j : Fin 4) :
 65319      tensorFieldDivergence gInv Gamma (geometricEinsteinTensor g gInv Gamma) x j=0 := by
 65320    have hS : DifferentiableAt ℝ (coordinateScalarCurvature gInv Gamma) x :=
 65321      ((scalar_curvature_smooth U hU gInv Gamma hgi hG).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 65322    have hf : DifferentiableAt ℝ (fun y => coordinateScalarCurvature gInv Gamma y/2) x :=
 65323      (((scalar_curvature_smooth U hU gInv Gamma hgi hG).div_const (2:ℝ)).differentiableOn
 65324        (by simp)).differentiableAt (hU.mem_nhds hx)
 65325    have hga := smooth_matrix_differentiableAt U hU g hg x hx
 65326    have hRa := smooth_matrix_differentiableAt U hU _ (coordinate_ricci_smooth U hU Gamma hG) x hx
 65327    have hp : coordinatePartial (fun y => coordinateScalarCurvature gInv Gamma y/2) x j =
 65328        coordinatePartial (coordinateScalarCurvature gInv Gamma) x j/2 := by
 65329      simp only [div_eq_mul_inv]
 65330      rw [coordinatePartial_mul (coordinateScalarCurvature gInv Gamma) (fun _ => (2:ℝ)⁻¹) x hS
 65331        (differentiableAt_const _) j]
 65332      simp [coordinatePartial]
 65333    change tensorFieldDivergence gInv Gamma
 65334      (fun y => coordinateRicci Gamma y-(coordinateScalarCurvature gInv Gamma y/2) • g y) x j=0
 65335    rw [tensorFieldDivergence_sub gInv Gamma (coordinateRicci Gamma)
 65336      (fun y => (coordinateScalarCurvature gInv Gamma y/2) • g y) x hRa (fun a b => hf.mul (hga a b)) j,
 65337      pure_trace_field_divergence g gInv Gamma (fun y => coordinateScalarCurvature gInv Gamma y/2)
 65338        x hf hga (hl x hx) (hm x hx) j,hp]
 65339    linarith [geometric_contracted_bianchi U hU g gInv Gamma hg hgi hG hm hs ht hl hr x hx j]
 65340  
 65341  
 65342  def frameLeviCivita (E D : TensorField4) : ConnectionField4 :=
 65343    leviCivitaField (frameMetricField E) (inverseFrameMetricField D)
 65344  
 65345  def frameEinsteinTensor (E D : TensorField4) : TensorField4 :=
 65346    geometricEinsteinTensor (frameMetricField E) (inverseFrameMetricField D) (frameLeviCivita E D)
 65347  
 65348  theorem frame_metric_smooth (U : Set Coordinate4) (E : TensorField4) (hE : SmoothMatrixOn U E) :
 65349      SmoothMatrixOn U (frameMetricField E) := by
 65350    have hEta : SmoothMatrixOn U (fun _ => TGLExt.eta4) := by
 65351      intro i j
 65352      exact contDiffOn_const
 65353    exact SmoothMatrixOn.mul U _ _
 65354      (SmoothMatrixOn.mul U _ _ (SmoothMatrixOn.transpose U E hE) hEta) hE
 65355  
 65356  theorem inverse_frame_metric_smooth (U : Set Coordinate4) (D : TensorField4) (hD : SmoothMatrixOn U D) :
 65357      SmoothMatrixOn U (inverseFrameMetricField D) := by
 65358    have hEta : SmoothMatrixOn U (fun _ => TGLExt.eta4) := by
 65359      intro i j
 65360      exact contDiffOn_const
 65361    exact SmoothMatrixOn.mul U _ _
 65362      (SmoothMatrixOn.mul U _ _ hD hEta) (SmoothMatrixOn.transpose U D hD)
 65363  
 65364  theorem levi_civita_field_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65365      (g gInv : TensorField4) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv) :
 65366      SmoothConnectionOn U (leviCivitaField g gInv) := by
 65367    have hd : ∀ k a b, ContDiffOn ℝ ∞ (fun y => tensorFieldJet g y k a b) U :=
 65368      fun k => tensorFieldJet_smooth U hU g hg k
 65369    intro i a b
 65370    unfold leviCivitaField leviCivitaJet
 65371    simp only [Matrix.mul_apply,lowerChristoffelJet]
 65372    unfold SmoothMatrixOn at hgi
 65373    fun_prop
 65374  
 65375  theorem tensorQuad_sub_smul (A B : Tensor4) (c : ℝ) (v : SpacetimeVector) :
 65376      tensorQuad (A-c • B) v=tensorQuad A v-c*tensorQuad B v := by
 65377    simp only [tensorQuad,Matrix.sub_mulVec,Matrix.smul_mulVec,dotProduct_sub,dotProduct_smul,smul_eq_mul]
 65378  
 65379  theorem geometric_einstein_equation_from_ricci_null_balance
 65380      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 65381      (E D T : TensorField4) (coupling : ℝ)
 65382      (hED : ∀ x∈U, E x*D x=1) (hDE : ∀ x∈U, D x*E x=1)
 65383      (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
 65384      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 65385      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 65386      (hn : ∀ x∈U, ∀ v, tensorQuad (frameMetricField E x) v=0 →
 65387        tensorQuad (coordinateRicci (frameLeviCivita E D) x-coupling • T x) v=0)
 65388      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 65389        (frameLeviCivita E D) T x j=0) :
 65390      ∃ cosmological : ℝ, ∀ x∈U,
 65391        frameEinsteinTensor E D x+cosmological • frameMetricField E x=coupling • T x := by
 65392    let g := frameMetricField E
 65393    let gi := inverseFrameMetricField D
 65394    let Gamma := frameLeviCivita E D
 65395    have hg : SmoothMatrixOn U g := frame_metric_smooth U E hE
 65396    have hgi : SmoothMatrixOn U gi := inverse_frame_metric_smooth U D hD
 65397    have hG : SmoothConnectionOn U Gamma := levi_civita_field_smooth U hU g gi hg hgi
 65398    have hgs : ∀ x∈U, (g x)ᵀ=g x := fun x _ => frame_metric_symmetric E x
 65399    have hl : ∀ x∈U, gi x*g x=1 := fun x hx => inverse_frame_metric_left E D x (hED x hx) (hDE x hx)
 65400    have hr : ∀ x∈U, g x*gi x=1 := fun x hx => inverse_frame_metric_right E D x (hED x hx) (hDE x hx)
 65401    have hm : MetricCompatibleOn U g Gamma := levi_civita_field_metric_compatible U hU g gi hgs hl hr
 65402    have ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i :=
 65403      levi_civita_field_torsion_free U hU g gi hgs
 65404    have hEin : ∀ i j, DifferentiableOn ℝ (fun x => frameEinsteinTensor E D x i j) U :=
 65405      fun i j => (geometric_einstein_smooth U hU g gi Gamma hg hgi hG i j).differentiableOn (by simp)
 65406    have hsEin : ∀ x∈U, (frameEinsteinTensor E D x)ᵀ=frameEinsteinTensor E D x :=
 65407      fun x hx => geometric_einstein_symmetric U hU g gi Gamma hg hG hm ht x hx (hgs x hx) (hl x hx)
 65408    have hdEin : ∀ x∈U, ∀ j, tensorFieldDivergence gi Gamma (frameEinsteinTensor E D) x j=0 :=
 65409      fun x hx j => geometric_einstein_conserved U hU g gi Gamma hg hgi hG hm hgs ht hl hr x hx j
 65410    have hnEin : ∀ x∈U, ∀ v, tensorQuad (frameMetricField E x) v=0 →
 65411        tensorQuad (frameEinsteinTensor E D x-coupling • T x) v=0 := by
 65412      intro x hx v hv
 65413      have he : frameEinsteinTensor E D x-coupling • T x =
 65414          (coordinateRicci Gamma x-coupling • T x)-
 65415            (coordinateScalarCurvature gi Gamma x/2) • g x := by
 65416        unfold frameEinsteinTensor geometricEinsteinTensor
 65417        change (coordinateRicci Gamma x-(coordinateScalarCurvature gi Gamma x/2) • g x)-coupling • T x = _
 65418        abel
 65419      rw [he,tensorQuad_sub_smul]
 65420      change tensorQuad (coordinateRicci Gamma x-coupling • T x) v-
 65421        (coordinateScalarCurvature gi Gamma x/2)*tensorQuad (frameMetricField E x) v=0
 65422      rw [hv,mul_zero,sub_zero]
 65423      exact hn x hx v hv
 65424    exact conserved_null_balance_has_constant_term U hU hconn E D (frameEinsteinTensor E D) T coupling
 65425      hED hDE (fun i j => (hE i j).differentiableOn (by simp))
 65426      (fun i j => (hD i j).differentiableOn (by simp)) hEin hT hsEin hsT hnEin hdEin hdT
 65427  
 65428  #print axioms frameLeviCivita
 65429  #print axioms frameEinsteinTensor
 65430  #print axioms frame_metric_smooth
 65431  #print axioms inverse_frame_metric_smooth
 65432  #print axioms levi_civita_field_smooth
 65433  #print axioms tensorQuad_sub_smul
 65434  #print axioms geometric_einstein_equation_from_ricci_null_balance
 65435  
 65436  #print axioms inverse_metric_derivative
 65437  #print axioms coordinatePartial_trace
 65438  #print axioms matrix_contraction_eq_trace
 65439  #print axioms scalar_curvature_smooth
 65440  #print axioms scalar_curvature_derivative
 65441  #print axioms geometric_contracted_bianchi
 65442  #print axioms geometric_einstein_smooth
 65443  #print axioms geometric_einstein_conserved
 65444  end
 65445  end ChatgptAudit
 65446  ''',
 65447      "TGLExt/MetricCurvatureSymmetries.lean":
 65448  r'''-- ---------------------------------------------------------------------
 65449  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 65450  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65451  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65452  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65453  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65454  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65455  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65456  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65457  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65458  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65459  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65460  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65461  -- ---------------------------------------------------------------------
 65462  import TGLExt.CoordinateCurvature
 65463  import TGLExt.MetricFieldConnection
 65464  
 65465  set_option autoImplicit false
 65466  set_option maxHeartbeats 1800000
 65467  namespace ChatgptAudit
 65468  open Matrix
 65469  open scoped ContDiff
 65470  noncomputable section
 65471  
 65472  def MetricCompatibleOn (U : Set Coordinate4) (g : TensorField4) (Gamma : ConnectionField4) : Prop :=
 65473    ∀ x∈U, ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0
 65474  
 65475  def lowerCoordinateCurvature (g : TensorField4) (Gamma : ConnectionField4)
 65476      (x : Coordinate4) (a b i j : Fin 4) : ℝ := (g x*coordinateCurvature Gamma x i j) a b
 65477  
 65478  def coordinateRicci (Gamma : ConnectionField4) (x : Coordinate4) : Matrix (Fin 4) (Fin 4) ℝ :=
 65479    fun b j => ∑ a, coordinateCurvature Gamma x a j a b
 65480  
 65481  def coordinateScalarCurvature (gInv : TensorField4) (Gamma : ConnectionField4) (x : Coordinate4) : ℝ :=
 65482    ∑ i, ∑ j, gInv x i j*coordinateRicci Gamma x i j
 65483  
 65484  def geometricEinsteinTensor (g gInv : TensorField4) (Gamma : ConnectionField4) (x : Coordinate4) :
 65485      Matrix (Fin 4) (Fin 4) ℝ :=
 65486    coordinateRicci Gamma x-(coordinateScalarCurvature gInv Gamma x/2) • g x
 65487  
 65488  theorem metric_compatibility_formula (U : Set Coordinate4) (g : TensorField4)
 65489      (Gamma : ConnectionField4) (hm : MetricCompatibleOn U g Gamma)
 65490      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 65491      tensorFieldJet g x i=(Gamma x i)ᵀ*g x+g x*Gamma x i := by
 65492    have he := hm x hx i
 65493    rw [covariantTensorJet,sub_sub] at he
 65494    exact sub_eq_zero.mp he
 65495  
 65496  theorem metric_compatibility_derivative (U : Set Coordinate4) (hU : IsOpen U)
 65497      (g : TensorField4) (Gamma : ConnectionField4)
 65498      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65499      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U) (k i : Fin 4) :
 65500      tensorFieldJet (fun y => tensorFieldJet g y i) x k=
 65501        (connectionFirstJet Gamma x k i)ᵀ*g x+(Gamma x i)ᵀ*tensorFieldJet g x k+
 65502          tensorFieldJet g x k*Gamma x i+g x*connectionFirstJet Gamma x k i := by
 65503    have heq : Set.EqOn (fun y => tensorFieldJet g y i)
 65504        (fun y => (Gamma y i)ᵀ*g y+g y*Gamma y i) U := by
 65505      intro y hy
 65506      exact metric_compatibility_formula U g Gamma hm y hy i
 65507    have hdiff (A : TensorField4) (hA : SmoothMatrixOn U A) :
 65508        ∀ a b, DifferentiableAt ℝ (fun y => A y a b) x :=
 65509      smooth_matrix_differentiableAt U hU A hA x hx
 65510    have hT := SmoothMatrixOn.transpose U _ (hG i)
 65511    rw [show tensorFieldJet (fun y => tensorFieldJet g y i) x k =
 65512        tensorFieldJet (fun y => (Gamma y i)ᵀ*g y+g y*Gamma y i) x k from
 65513      congrArg (fun J => J k) (tensorFieldJet_congr_on U hU _ _ heq x hx)]
 65514    rw [tensorFieldJet_add _ _ x (hdiff _ (SmoothMatrixOn.mul U _ _ hT hg))
 65515      (hdiff _ (SmoothMatrixOn.mul U _ _ hg (hG i)))]
 65516    simp only [Pi.add_apply,tensorFieldJet_mul _ _ x (hdiff _ hT) (hdiff _ hg),
 65517      tensorFieldJet_mul _ _ x (hdiff _ hg) (hdiff _ (hG i)),tensorFieldJet_transpose,connectionFirstJet]
 65518    abel
 65519  
 65520  theorem coordinate_curvature_metric_skew (U : Set Coordinate4) (hU : IsOpen U)
 65521      (g : TensorField4) (Gamma : ConnectionField4)
 65522      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65523      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 65524      (coordinateCurvature Gamma x i j)ᵀ*g x+g x*coordinateCurvature Gamma x i j=0 := by
 65525    exact curvature_jet_metric_skew (g x) (tensorFieldJet g x)
 65526      (fun a b => tensorFieldJet (fun y => tensorFieldJet g y b) x a)
 65527      (Gamma x) (connectionFirstJet Gamma x)
 65528      (metric_compatibility_formula U g Gamma hm x hx)
 65529      (metric_compatibility_derivative U hU g Gamma hg hG hm x hx)
 65530      (tensorFieldJet_commute U hU g hg x hx) i j
 65531  
 65532  theorem lower_curvature_first_skew (U : Set Coordinate4) (hU : IsOpen U)
 65533      (g : TensorField4) (Gamma : ConnectionField4)
 65534      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65535      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U) (hgs : (g x)ᵀ=g x)
 65536      (a b i j : Fin 4) : lowerCoordinateCurvature g Gamma x a b i j= -lowerCoordinateCurvature g Gamma x b a i j := by
 65537    have he : (g x*coordinateCurvature Gamma x i j)ᵀ= -(g x*coordinateCurvature Gamma x i j) := by
 65538      rw [Matrix.transpose_mul,hgs]
 65539      exact eq_neg_of_add_eq_zero_left (coordinate_curvature_metric_skew U hU g Gamma hg hG hm x hx i j)
 65540    exact congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A b a) he
 65541  
 65542  theorem lower_curvature_last_skew (g : TensorField4) (Gamma : ConnectionField4)
 65543      (x : Coordinate4) (a b i j : Fin 4) :
 65544      lowerCoordinateCurvature g Gamma x a b i j= -lowerCoordinateCurvature g Gamma x a b j i := by
 65545    unfold lowerCoordinateCurvature
 65546    rw [coordinate_curvature_antisymmetric Gamma x i j,Matrix.mul_neg]
 65547    rfl
 65548  
 65549  theorem lower_curvature_first_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 65550      (g : TensorField4) (Gamma : ConnectionField4)
 65551      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65552      (x : Coordinate4) (hx : x∈U) (a b i j : Fin 4) :
 65553      lowerCoordinateCurvature g Gamma x a b i j+lowerCoordinateCurvature g Gamma x a i j b+
 65554        lowerCoordinateCurvature g Gamma x a j b i=0 := by
 65555    simp only [lowerCoordinateCurvature,Matrix.mul_apply]
 65556    rw [← Finset.sum_add_distrib,← Finset.sum_add_distrib]
 65557    apply Finset.sum_eq_zero
 65558    intro c hc
 65559    rw [← mul_add,← mul_add,coordinate_first_bianchi U hU Gamma ht x hx i j b c,mul_zero]
 65560  
 65561  theorem lower_curvature_pair_symmetry (U : Set Coordinate4) (hU : IsOpen U)
 65562      (g : TensorField4) (Gamma : ConnectionField4)
 65563      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65564      (hm : MetricCompatibleOn U g Gamma)
 65565      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65566      (x : Coordinate4) (hx : x∈U) (hgs : (g x)ᵀ=g x) (a b i j : Fin 4) :
 65567      lowerCoordinateCurvature g Gamma x a b i j=lowerCoordinateCurvature g Gamma x i j a b := by
 65568    exact curvature_pair_symmetry_from_identities (lowerCoordinateCurvature g Gamma x)
 65569      (lower_curvature_first_skew U hU g Gamma hg hG hm x hx hgs)
 65570      (lower_curvature_last_skew g Gamma x)
 65571      (lower_curvature_first_bianchi U hU g Gamma ht x hx) a b i j
 65572  
 65573  theorem ricci_lower_expression (g gInv : TensorField4) (Gamma : ConnectionField4)
 65574      (x : Coordinate4) (hinv : gInv x*g x=1) (b j : Fin 4) :
 65575      coordinateRicci Gamma x b j=∑ a, ∑ c, gInv x a c*lowerCoordinateCurvature g Gamma x c b a j := by
 65576    unfold coordinateRicci
 65577    apply Finset.sum_congr rfl
 65578    intro a ha
 65579    change coordinateCurvature Gamma x a j a b = (gInv x*(g x*coordinateCurvature Gamma x a j)) a b
 65580    rw [← Matrix.mul_assoc,hinv,one_mul]
 65581  
 65582  theorem coordinate_ricci_symmetric (U : Set Coordinate4) (hU : IsOpen U)
 65583      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65584      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65585      (hm : MetricCompatibleOn U g Gamma)
 65586      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65587      (x : Coordinate4) (hx : x∈U) (hgs : (g x)ᵀ=g x) (hinv : gInv x*g x=1) :
 65588      (coordinateRicci Gamma x)ᵀ=coordinateRicci Gamma x := by
 65589    ext b j
 65590    change coordinateRicci Gamma x j b=coordinateRicci Gamma x b j
 65591    rw [ricci_lower_expression g gInv Gamma x hinv j b,ricci_lower_expression g gInv Gamma x hinv b j,
 65592      Finset.sum_comm]
 65593    apply Finset.sum_congr rfl
 65594    intro a ha
 65595    apply Finset.sum_congr rfl
 65596    intro c hc
 65597    have hi : gInv x c a=gInv x a c := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A a c)
 65598      (inverse_symmetric_of_symmetric (g x) (gInv x) hgs hinv)
 65599    rw [hi,lower_curvature_pair_symmetry U hU g Gamma hg hG hm ht x hx hgs a j c b]
 65600  
 65601  theorem geometric_einstein_symmetric (U : Set Coordinate4) (hU : IsOpen U)
 65602      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65603      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 65604      (hm : MetricCompatibleOn U g Gamma)
 65605      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 65606      (x : Coordinate4) (hx : x∈U) (hgs : (g x)ᵀ=g x) (hinv : gInv x*g x=1) :
 65607      (geometricEinsteinTensor g gInv Gamma x)ᵀ=geometricEinsteinTensor g gInv Gamma x := by
 65608    simp only [geometricEinsteinTensor,Matrix.transpose_sub,Matrix.transpose_smul,hgs,
 65609      coordinate_ricci_symmetric U hU g gInv Gamma hg hG hm ht x hx hgs hinv]
 65610  
 65611  #print axioms metric_compatibility_formula
 65612  #print axioms metric_compatibility_derivative
 65613  #print axioms coordinate_curvature_metric_skew
 65614  #print axioms lower_curvature_first_skew
 65615  #print axioms lower_curvature_last_skew
 65616  #print axioms lower_curvature_first_bianchi
 65617  #print axioms lower_curvature_pair_symmetry
 65618  #print axioms ricci_lower_expression
 65619  #print axioms coordinate_ricci_symmetric
 65620  #print axioms geometric_einstein_symmetric
 65621  end
 65622  end ChatgptAudit
 65623  ''',
 65624      "TGLExt/SmoothMatrixCalculus.lean":
 65625  r'''-- ---------------------------------------------------------------------
 65626  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 65627  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65628  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65629  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65630  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65631  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65632  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65633  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65634  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65635  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65636  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65637  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65638  -- ---------------------------------------------------------------------
 65639  import TGLExt.TensorFieldLinearity
 65640  import Mathlib.Analysis.Calculus.FDeriv.Symmetric
 65641  
 65642  set_option autoImplicit false
 65643  set_option maxHeartbeats 1800000
 65644  namespace ChatgptAudit
 65645  open Matrix Filter Topology
 65646  open scoped ContDiff
 65647  noncomputable section
 65648  
 65649  def SmoothMatrixOn (U : Set Coordinate4) (A : TensorField4) : Prop :=
 65650    ∀ j k, ContDiffOn ℝ ∞ (fun x => A x j k) U
 65651  
 65652  theorem coordinatePartial_add (f g : Coordinate4 → ℝ) (x : Coordinate4)
 65653      (hf : DifferentiableAt ℝ f x) (hg : DifferentiableAt ℝ g x) (i : Fin 4) :
 65654      coordinatePartial (fun y => f y+g y) x i = coordinatePartial f x i+coordinatePartial g x i := by
 65655    unfold coordinatePartial
 65656    rw [fderiv_fun_add hf hg]
 65657    rfl
 65658  
 65659  theorem coordinatePartial_sub (f g : Coordinate4 → ℝ) (x : Coordinate4)
 65660      (hf : DifferentiableAt ℝ f x) (hg : DifferentiableAt ℝ g x) (i : Fin 4) :
 65661      coordinatePartial (fun y => f y-g y) x i = coordinatePartial f x i-coordinatePartial g x i := by
 65662    unfold coordinatePartial
 65663    rw [fderiv_fun_sub hf hg]
 65664    rfl
 65665  
 65666  theorem coordinatePartial_sum (f : Fin 4 → Coordinate4 → ℝ) (x : Coordinate4)
 65667      (hf : ∀ k, DifferentiableAt ℝ (f k) x) (i : Fin 4) :
 65668      coordinatePartial (fun y => ∑ k, f k y) x i=∑ k, coordinatePartial (f k) x i := by
 65669    unfold coordinatePartial
 65670    rw [fderiv_fun_sum (fun k _ => hf k)]
 65671    simp
 65672  
 65673  theorem coordinatePartial_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65674      (f : Coordinate4 → ℝ) (hf : ContDiffOn ℝ ∞ f U) (i : Fin 4) :
 65675      ContDiffOn ℝ ∞ (fun x => coordinatePartial f x i) U := by
 65676    have hd : ContDiffOn ℝ ∞ (fderiv ℝ f) U := hf.fderiv_of_isOpen hU (by simp)
 65677    exact hd.clm_apply contDiffOn_const
 65678  
 65679  theorem coordinatePartial_second_eq (f : Coordinate4 → ℝ) (x : Coordinate4)
 65680      (hf : ContDiffAt ℝ ∞ f x) (i j : Fin 4) :
 65681      coordinatePartial (fun y => coordinatePartial f y j) x i =
 65682        fderiv ℝ (fderiv ℝ f) x (Pi.single i 1) (Pi.single j 1) := by
 65683    have hd : DifferentiableAt ℝ (fderiv ℝ f) x :=
 65684      (hf.fderiv_right (m := 1) (by exact WithTop.coe_le_coe.mpr (show (2 : ℕ∞) ≤ ⊤ from le_top))).differentiableAt (by norm_num)
 65685    unfold coordinatePartial
 65686    rw [fderiv_clm_apply hd (differentiableAt_const (Pi.single j 1))]
 65687    simp
 65688  
 65689  theorem coordinate_partials_commute (f : Coordinate4 → ℝ) (x : Coordinate4)
 65690      (hf : ContDiffAt ℝ ∞ f x) (i j : Fin 4) :
 65691      coordinatePartial (fun y => coordinatePartial f y j) x i =
 65692        coordinatePartial (fun y => coordinatePartial f y i) x j := by
 65693    rw [coordinatePartial_second_eq f x hf i j,coordinatePartial_second_eq f x hf j i]
 65694    exact (hf.isSymmSndFDerivAt (by
 65695      simp only [minSmoothness_of_isRCLikeNormedField]
 65696      exact WithTop.coe_le_coe.mpr le_top)).eq _ _
 65697  
 65698  theorem smooth_matrix_differentiableAt (U : Set Coordinate4) (hU : IsOpen U)
 65699      (A : TensorField4) (hA : SmoothMatrixOn U A) (x : Coordinate4) (hx : x∈U) :
 65700      ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x := by
 65701    intro j k
 65702    exact ((hA j k).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 65703  
 65704  theorem tensorFieldJet_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65705      (A : TensorField4) (hA : SmoothMatrixOn U A) (i : Fin 4) :
 65706      SmoothMatrixOn U (fun x => tensorFieldJet A x i) := by
 65707    intro j k
 65708    exact coordinatePartial_smooth U hU (fun x => A x j k) (hA j k) i
 65709  
 65710  theorem tensorFieldJet_add (A B : TensorField4) (x : Coordinate4)
 65711      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x)
 65712      (hB : ∀ j k, DifferentiableAt ℝ (fun y => B y j k) x) :
 65713      tensorFieldJet (fun y => A y+B y) x=tensorFieldJet A x+tensorFieldJet B x := by
 65714    funext i
 65715    ext j k
 65716    exact coordinatePartial_add (fun y => A y j k) (fun y => B y j k) x (hA j k) (hB j k) i
 65717  
 65718  theorem tensorFieldJet_transpose (A : TensorField4) (x : Coordinate4) (i : Fin 4) :
 65719      tensorFieldJet (fun y => (A y)ᵀ) x i=(tensorFieldJet A x i)ᵀ := rfl
 65720  
 65721  theorem tensorFieldJet_mul (A B : TensorField4) (x : Coordinate4)
 65722      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x)
 65723      (hB : ∀ j k, DifferentiableAt ℝ (fun y => B y j k) x) (i : Fin 4) :
 65724      tensorFieldJet (fun y => A y*B y) x i=tensorFieldJet A x i*B x+A x*tensorFieldJet B x i := by
 65725    ext j k
 65726    change coordinatePartial (fun y => ∑ l, A y j l*B y l k) x i = _
 65727    rw [coordinatePartial_sum (fun l y => A y j l*B y l k) x (fun l => (hA j l).mul (hB l k)) i]
 65728    simp only [coordinatePartial_mul _ _ x (hA _ _) (hB _ _) i,Matrix.add_apply,
 65729      Matrix.mul_apply,Finset.sum_add_distrib,tensorFieldJet]
 65730  
 65731  theorem tensorFieldJet_commute (U : Set Coordinate4) (hU : IsOpen U)
 65732      (A : TensorField4) (hA : SmoothMatrixOn U A) (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 65733      tensorFieldJet (fun y => tensorFieldJet A y j) x i=
 65734        tensorFieldJet (fun y => tensorFieldJet A y i) x j := by
 65735    ext k l
 65736    exact coordinate_partials_commute (fun y => A y k l) x
 65737      ((hA k l x hx).contDiffAt (hU.mem_nhds hx)) i j
 65738  
 65739  
 65740  theorem SmoothMatrixOn.add (U : Set Coordinate4) (A B : TensorField4)
 65741      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) :
 65742      SmoothMatrixOn U (fun x => A x+B x) := by
 65743    intro i j
 65744    exact (hA i j).add (hB i j)
 65745  
 65746  theorem SmoothMatrixOn.sub (U : Set Coordinate4) (A B : TensorField4)
 65747      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) :
 65748      SmoothMatrixOn U (fun x => A x-B x) := by
 65749    intro i j
 65750    exact (hA i j).sub (hB i j)
 65751  
 65752  theorem SmoothMatrixOn.mul (U : Set Coordinate4) (A B : TensorField4)
 65753      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B) :
 65754      SmoothMatrixOn U (fun x => A x*B x) := by
 65755    intro i j
 65756    change ContDiffOn ℝ ∞ (fun x => ∑ k, A x i k*B x k j) U
 65757    unfold SmoothMatrixOn at hA hB
 65758    fun_prop
 65759  
 65760  theorem SmoothMatrixOn.transpose (U : Set Coordinate4) (A : TensorField4)
 65761      (hA : SmoothMatrixOn U A) : SmoothMatrixOn U (fun x => (A x)ᵀ) := by
 65762    intro i j
 65763    exact hA j i
 65764  
 65765  #print axioms SmoothMatrixOn.add
 65766  #print axioms SmoothMatrixOn.sub
 65767  #print axioms SmoothMatrixOn.mul
 65768  #print axioms SmoothMatrixOn.transpose
 65769  
 65770  #print axioms coordinatePartial_add
 65771  #print axioms coordinatePartial_sub
 65772  #print axioms coordinatePartial_sum
 65773  #print axioms coordinatePartial_smooth
 65774  #print axioms coordinatePartial_second_eq
 65775  #print axioms coordinate_partials_commute
 65776  #print axioms smooth_matrix_differentiableAt
 65777  #print axioms tensorFieldJet_smooth
 65778  #print axioms tensorFieldJet_add
 65779  #print axioms tensorFieldJet_transpose
 65780  #print axioms tensorFieldJet_mul
 65781  #print axioms tensorFieldJet_commute
 65782  end
 65783  end ChatgptAudit
 65784  ''',
 65785      "TGLExt/CoordinateRaychaudhuri.lean":
 65786  r'''-- ---------------------------------------------------------------------
 65787  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 65788  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65789  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65790  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65791  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65792  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65793  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65794  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65795  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65796  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65797  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65798  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65799  -- ---------------------------------------------------------------------
 65800  import TGLExt.VectorCurvatureCommutator
 65801  
 65802  set_option autoImplicit false
 65803  set_option maxHeartbeats 3600000
 65804  namespace ChatgptAudit
 65805  open Matrix Filter Topology
 65806  open scoped ContDiff
 65807  noncomputable section
 65808  
 65809  theorem sum_three_reverse (f : Fin 4 → Fin 4 → Fin 4 → ℝ) :
 65810      (∑ a, ∑ i, ∑ b, f a i b)=∑ b, ∑ i, ∑ a, f a i b := by
 65811    calc
 65812      _=∑ a, ∑ b, ∑ i, f a i b := by
 65813        apply Finset.sum_congr rfl
 65814        intro a _
 65815        exact Finset.sum_comm
 65816      _=∑ b, ∑ a, ∑ i, f a i b := Finset.sum_comm
 65817      _=∑ b, ∑ i, ∑ a, f a i b := by
 65818        apply Finset.sum_congr rfl
 65819        intro b _
 65820        exact Finset.sum_comm
 65821  
 65822  theorem curvature_vector_contraction (Gamma : ConnectionField4) (x : Coordinate4)
 65823      (v : Coordinate4) (C : Fin 4 → Tensor4)
 65824      (hC : ∀ i j a, C i a j-C j a i=(coordinateCurvature Gamma x i j).mulVec v a) :
 65825      (∑ a, ∑ i, C a a i*v i)-(∑ i, v i*Matrix.trace (C i))=
 65826        tensorQuad (coordinateRicci Gamma x) v := by
 65827    have hs : (∑ i, v i*Matrix.trace (C i))=∑ a, ∑ i, C i a a*v i := by
 65828      simp only [Matrix.trace,Matrix.diag,Finset.mul_sum]
 65829      rw [Finset.sum_comm]
 65830      apply Finset.sum_congr rfl
 65831      intro a _
 65832      apply Finset.sum_congr rfl
 65833      intro i _
 65834      ring
 65835    calc
 65836      _=∑ a, ∑ i, (C a a i-C i a a)*v i := by
 65837        rw [hs,← Finset.sum_sub_distrib]
 65838        apply Finset.sum_congr rfl
 65839        intro a _
 65840        rw [← Finset.sum_sub_distrib]
 65841        apply Finset.sum_congr rfl
 65842        intro i _
 65843        ring
 65844      _=∑ a, ∑ i, (coordinateCurvature Gamma x a i).mulVec v a*v i := by
 65845        simp only [hC]
 65846      _=tensorQuad (coordinateRicci Gamma x) v := by
 65847        simp only [tensorQuad,coordinateRicci,Matrix.mulVec,dotProduct,Finset.sum_mul,Finset.mul_sum]
 65848        rw [sum_three_reverse]
 65849        apply Finset.sum_congr rfl
 65850        intro b _
 65851        apply Finset.sum_congr rfl
 65852        intro i _
 65853        apply Finset.sum_congr rfl
 65854        intro a _
 65855        ring
 65856  
 65857  theorem expansion_of_acceleration (U : Set Coordinate4) (hU : IsOpen U)
 65858      (Gamma : ConnectionField4) (V : VectorField4)
 65859      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 65860      (x : Coordinate4) (hx : x∈U) :
 65861      vectorExpansion Gamma (vectorAcceleration Gamma V) x=
 65862        (∑ a, ∑ i, mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x a a i*V x i)+
 65863        Matrix.trace (covariantVectorGradient Gamma V x*covariantVectorGradient Gamma V x) := by
 65864    have hdB := smooth_matrix_differentiableAt U hU _ (covariantVectorGradient_smooth U hU Gamma V hG hV) x hx
 65865    have hdV := smooth_vector_differentiableAt U hU V hV x hx
 65866    change (∑ a, covariantVectorDerivative Gamma
 65867        (fun y => (covariantVectorGradient Gamma V y).mulVec (V y)) x a a)=_
 65868    simp only [covariant_vector_matrix_product Gamma _ V x hdB hdV,Pi.add_apply,Finset.sum_add_distrib]
 65869    congr 1
 65870  
 65871  theorem along_expansion_eq_mixed_trace (U : Set Coordinate4) (hU : IsOpen U)
 65872      (Gamma : ConnectionField4) (V : VectorField4)
 65873      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 65874      (x : Coordinate4) (hx : x∈U) :
 65875      scalarAlong V (vectorExpansion Gamma V) x=
 65876        ∑ i, V x i*Matrix.trace (mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x i) := by
 65877    have hdB := smooth_matrix_differentiableAt U hU _ (covariantVectorGradient_smooth U hU Gamma V hG hV) x hx
 65878    unfold scalarAlong vectorExpansion
 65879    simp only [mixed_covariant_trace Gamma _ x hdB]
 65880  
 65881  theorem coordinate_raychaudhuri (U : Set Coordinate4) (hU : IsOpen U)
 65882      (Gamma : ConnectionField4) (V : VectorField4)
 65883      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 65884      (x : Coordinate4) (hx : x∈U) (ht : ∀ i j a, Gamma x i a j=Gamma x j a i) :
 65885      scalarAlong V (vectorExpansion Gamma V) x=
 65886        vectorExpansion Gamma (vectorAcceleration Gamma V) x-
 65887        Matrix.trace (covariantVectorGradient Gamma V x*covariantVectorGradient Gamma V x)-
 65888        tensorQuad (coordinateRicci Gamma x) (V x) := by
 65889    have hc := curvature_vector_contraction Gamma x (V x)
 65890      (mixedCovariantDerivative Gamma (covariantVectorGradient Gamma V) x)
 65891      (mixed_gradient_commutator U hU Gamma V hG hV x hx ht)
 65892    rw [expansion_of_acceleration U hU Gamma V hG hV x hx,
 65893      along_expansion_eq_mixed_trace U hU Gamma V hG hV x hx]
 65894    linarith
 65895  
 65896  theorem vector_expansion_zero_on (U : Set Coordinate4) (hU : IsOpen U)
 65897      (Gamma : ConnectionField4) (V : VectorField4)
 65898      (hz : Set.EqOn V (fun _ => 0) U) (x : Coordinate4) (hx : x∈U) :
 65899      vectorExpansion Gamma V x=0 := by
 65900    have hd (i : Fin 4) : vectorPartial V x i=0 := by
 65901      rw [vectorPartial_congr_on U hU V (fun _ => 0) hz x hx i]
 65902      funext a
 65903      simp [vectorPartial,coordinatePartial]
 65904    simp [vectorExpansion,Matrix.trace,covariantVectorGradient,covariantVectorDerivative,hz hx,hd]
 65905  
 65906  theorem equilibrium_ricci_focusing (U : Set Coordinate4) (hU : IsOpen U)
 65907      (Gamma : ConnectionField4) (V : VectorField4)
 65908      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 65909      (ha : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 65910      (x : Coordinate4) (hx : x∈U) (ht : ∀ i j a, Gamma x i a j=Gamma x j a i)
 65911      (hB : covariantVectorGradient Gamma V x=0) :
 65912      scalarAlong V (vectorExpansion Gamma V) x= -tensorQuad (coordinateRicci Gamma x) (V x) := by
 65913    rw [coordinate_raychaudhuri U hU Gamma V hG hV x hx ht,
 65914      vector_expansion_zero_on U hU Gamma (vectorAcceleration Gamma V) ha x hx,hB]
 65915    simp
 65916  
 65917  #print axioms sum_three_reverse
 65918  #print axioms curvature_vector_contraction
 65919  #print axioms expansion_of_acceleration
 65920  #print axioms along_expansion_eq_mixed_trace
 65921  #print axioms coordinate_raychaudhuri
 65922  #print axioms vector_expansion_zero_on
 65923  #print axioms equilibrium_ricci_focusing
 65924  end
 65925  end ChatgptAudit
 65926  ''',
 65927      "TGLExt/CovariantVectorCalculus.lean":
 65928  r'''-- ---------------------------------------------------------------------
 65929  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 65930  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65931  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65932  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65933  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65934  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65935  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65936  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65937  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65938  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65939  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65940  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65941  -- ---------------------------------------------------------------------
 65942  import TGLExt.GeometricEinsteinReconstruction
 65943  
 65944  set_option autoImplicit false
 65945  set_option maxHeartbeats 2400000
 65946  namespace ChatgptAudit
 65947  open Matrix Filter Topology
 65948  open scoped ContDiff
 65949  noncomputable section
 65950  
 65951  abbrev VectorField4 := Coordinate4 → Coordinate4
 65952  
 65953  def SmoothVectorOn (U : Set Coordinate4) (V : VectorField4) : Prop :=
 65954    ∀ a, ContDiffOn ℝ ∞ (fun x => V x a) U
 65955  
 65956  def vectorPartial (V : VectorField4) (x : Coordinate4) (i : Fin 4) : Coordinate4 :=
 65957    fun a => coordinatePartial (fun y => V y a) x i
 65958  
 65959  def covariantVectorDerivative (Gamma : ConnectionField4) (V : VectorField4)
 65960      (x : Coordinate4) (i : Fin 4) : Coordinate4 :=
 65961    vectorPartial V x i+(Gamma x i).mulVec (V x)
 65962  
 65963  def covariantVectorGradient (Gamma : ConnectionField4) (V : VectorField4)
 65964      (x : Coordinate4) : Tensor4 :=
 65965    fun a i => covariantVectorDerivative Gamma V x i a
 65966  
 65967  def mixedCovariantDerivative (Gamma : ConnectionField4) (B : TensorField4)
 65968      (x : Coordinate4) (i : Fin 4) : Tensor4 :=
 65969    tensorFieldJet B x i+Gamma x i*B x-B x*Gamma x i
 65970  
 65971  def vectorExpansion (Gamma : ConnectionField4) (V : VectorField4) (x : Coordinate4) : ℝ :=
 65972    Matrix.trace (covariantVectorGradient Gamma V x)
 65973  
 65974  def vectorAcceleration (Gamma : ConnectionField4) (V : VectorField4) (x : Coordinate4) : Coordinate4 :=
 65975    (covariantVectorGradient Gamma V x).mulVec (V x)
 65976  
 65977  def scalarAlong (V : VectorField4) (f : Coordinate4 → ℝ) (x : Coordinate4) : ℝ :=
 65978    ∑ i, V x i*coordinatePartial f x i
 65979  
 65980  theorem smooth_vector_differentiableAt (U : Set Coordinate4) (hU : IsOpen U)
 65981      (V : VectorField4) (hV : SmoothVectorOn U V) (x : Coordinate4) (hx : x∈U) :
 65982      ∀ a, DifferentiableAt ℝ (fun y => V y a) x := by
 65983    intro a
 65984    exact ((hV a).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 65985  
 65986  theorem vectorPartial_smooth (U : Set Coordinate4) (hU : IsOpen U)
 65987      (V : VectorField4) (hV : SmoothVectorOn U V) (i : Fin 4) :
 65988      SmoothVectorOn U (fun x => vectorPartial V x i) := by
 65989    intro a
 65990    exact coordinatePartial_smooth U hU (fun x => V x a) (hV a) i
 65991  
 65992  theorem vectorPartial_add (V W : VectorField4) (x : Coordinate4)
 65993      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x)
 65994      (hW : ∀ a, DifferentiableAt ℝ (fun y => W y a) x) (i : Fin 4) :
 65995      vectorPartial (fun y => V y+W y) x i=vectorPartial V x i+vectorPartial W x i := by
 65996    funext a
 65997    exact coordinatePartial_add (fun y => V y a) (fun y => W y a) x (hV a) (hW a) i
 65998  
 65999  theorem vectorPartial_mulVec (A : TensorField4) (V : VectorField4) (x : Coordinate4)
 66000      (hA : ∀ a b, DifferentiableAt ℝ (fun y => A y a b) x)
 66001      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) (i : Fin 4) :
 66002      vectorPartial (fun y => (A y).mulVec (V y)) x i=
 66003        (tensorFieldJet A x i).mulVec (V x)+(A x).mulVec (vectorPartial V x i) := by
 66004    funext a
 66005    change coordinatePartial (fun y => ∑ b, A y a b*V y b) x i=_
 66006    rw [coordinatePartial_sum (fun b y => A y a b*V y b) x (fun b => (hA a b).mul (hV b)) i]
 66007    simp only [coordinatePartial_mul _ _ x (hA _ _) (hV _) i,Matrix.mulVec,
 66008      dotProduct,Pi.add_apply,Finset.sum_add_distrib,tensorFieldJet,vectorPartial]
 66009  
 66010  theorem matrix_mulVec_smooth (U : Set Coordinate4) (A : TensorField4) (V : VectorField4)
 66011      (hA : SmoothMatrixOn U A) (hV : SmoothVectorOn U V) :
 66012      SmoothVectorOn U (fun x => (A x).mulVec (V x)) := by
 66013    intro a
 66014    change ContDiffOn ℝ ∞ (fun x => ∑ b, A x a b*V x b) U
 66015    unfold SmoothMatrixOn at hA
 66016    unfold SmoothVectorOn at hV
 66017    fun_prop
 66018  
 66019  theorem covariantVectorDerivative_smooth (U : Set Coordinate4) (hU : IsOpen U)
 66020      (Gamma : ConnectionField4) (V : VectorField4)
 66021      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V) (i : Fin 4) :
 66022      SmoothVectorOn U (fun x => covariantVectorDerivative Gamma V x i) := by
 66023    intro a
 66024    exact (vectorPartial_smooth U hU V hV i a).add
 66025      (matrix_mulVec_smooth U (fun x => Gamma x i) V (hG i) hV a)
 66026  
 66027  theorem covariantVectorGradient_smooth (U : Set Coordinate4) (hU : IsOpen U)
 66028      (Gamma : ConnectionField4) (V : VectorField4)
 66029      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V) :
 66030      SmoothMatrixOn U (covariantVectorGradient Gamma V) := by
 66031    intro a i
 66032    exact covariantVectorDerivative_smooth U hU Gamma V hG hV i a
 66033  
 66034  theorem vectorPartial_commute (U : Set Coordinate4) (hU : IsOpen U)
 66035      (V : VectorField4) (hV : SmoothVectorOn U V) (x : Coordinate4) (hx : x∈U) (i j : Fin 4) :
 66036      vectorPartial (fun y => vectorPartial V y j) x i=
 66037        vectorPartial (fun y => vectorPartial V y i) x j := by
 66038    funext a
 66039    exact coordinate_partials_commute (fun y => V y a) x
 66040      ((hV a x hx).contDiffAt (hU.mem_nhds hx)) i j
 66041  
 66042  theorem scalarAlong_eq_fderiv (V : VectorField4) (f : Coordinate4 → ℝ) (x : Coordinate4) :
 66043      scalarAlong V f x=fderiv ℝ f x (V x) := by
 66044    have hv : V x=∑ i : Fin 4, V x i • Pi.single i (1:ℝ) := by
 66045      ext j
 66046      simp [Pi.single_apply]
 66047    rw [hv,map_sum]
 66048    simp only [map_smul,smul_eq_mul]
 66049    rfl
 66050  
 66051  theorem vectorPartial_congr_on (U : Set Coordinate4) (hU : IsOpen U)
 66052      (V W : VectorField4) (hVW : Set.EqOn V W U) (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 66053      vectorPartial V x i=vectorPartial W x i := by
 66054    funext a
 66055    have he : (fun y => V y a) =ᶠ[𝓝 x] (fun y => W y a) := by
 66056      filter_upwards [hU.mem_nhds hx] with y hy
 66057      rw [hVW hy]
 66058    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single i 1)) he.fderiv_eq
 66059  
 66060  #print axioms smooth_vector_differentiableAt
 66061  #print axioms vectorPartial_smooth
 66062  #print axioms vectorPartial_add
 66063  #print axioms vectorPartial_mulVec
 66064  #print axioms matrix_mulVec_smooth
 66065  #print axioms covariantVectorDerivative_smooth
 66066  #print axioms covariantVectorGradient_smooth
 66067  #print axioms vectorPartial_commute
 66068  #print axioms scalarAlong_eq_fderiv
 66069  #print axioms vectorPartial_congr_on
 66070  end
 66071  end ChatgptAudit
 66072  ''',
 66073      "TGLExt/HorizonBalanceControls.lean":
 66074  r'''-- ---------------------------------------------------------------------
 66075  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 66076  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66077  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66078  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66079  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66080  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66081  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66082  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66083  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66084  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66085  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66086  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66087  -- ---------------------------------------------------------------------
 66088  import TGLExt.HorizonEinsteinReconstruction
 66089  import TGLExt.CurvatureControls
 66090  import TGLExt.TheImportedEquilibrium
 66091  
 66092  set_option autoImplicit false
 66093  set_option maxHeartbeats 3600000
 66094  set_option maxRecDepth 4096
 66095  namespace ChatgptAudit
 66096  open Matrix TGLExt Filter Topology
 66097  open scoped ContDiff
 66098  noncomputable section
 66099  
 66100  def horizonControlDirection : Coordinate4 := ![1,1,0,0]
 66101  def horizonControlArea (t : ℝ) : ℝ := Real.exp (-(t^2)/2)
 66102  
 66103  theorem balanced_flux_control (t : ℝ) :
 66104      horizonFluxResidual 1 (2*Real.pi) (fun s => -s) horizonControlArea (fun _ => 1) t=0 := by
 66105    unfold horizonFluxResidual
 66106    field_simp [Real.pi_ne_zero]
 66107    ring
 66108  
 66109  theorem balanced_local_control :
 66110      LocalClausiusPast 1 (2*Real.pi) (fun s => -s) horizonControlArea (fun _ => 1) := by
 66111    unfold LocalClausiusPast
 66112    simp only [balanced_flux_control,zero_div]
 66113    exact tendsto_const_nhds
 66114  
 66115  theorem curved_control_direction_null :
 66116      tensorQuad (controlConformalMetric (0:Coordinate4)) horizonControlDirection=0 := by
 66117    norm_num [controlConformalMetric,controlConformalFactor,horizonControlDirection,tensorQuad,
 66118      eta4,Matrix.mulVec,dotProduct,Fin.sum_univ_four,Fin.isValue,Matrix.cons_val_zero,
 66119      Matrix.cons_val_one,Matrix.cons_val_two,Matrix.cons_val_three,Matrix.vecHead,Matrix.vecTail]
 66120  
 66121  theorem curved_control_no_vacuum_pencil (eta : ℝ) (heta : eta≠0) :
 66122      ¬ Nonempty (LocalHorizonPencil Set.univ controlConformalMetric
 66123        (leviCivitaField controlConformalMetric controlConformalInverse) (fun _ => 0)
 66124        eta (0:Coordinate4) horizonControlDirection) := by
 66125    rintro ⟨P⟩
 66126    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection := by
 66127      funext x
 66128      exact control_conformal_levi_civita x
 66129    have hG : SmoothConnectionOn Set.univ
 66130        (leviCivitaField controlConformalMetric controlConformalInverse) := by
 66131      rw [he]
 66132      intro i a b
 66133      exact contDiffOn_const
 66134    have hg : ∀ x∈(Set.univ : Set Coordinate4), (controlConformalMetric x)ᵀ=controlConformalMetric x := by
 66135      intro x _
 66136      simp [controlConformalMetric,eta4,Matrix.transpose_smul]
 66137    have ht := levi_civita_field_torsion_free Set.univ isOpen_univ
 66138      controlConformalMetric controlConformalInverse hg
 66139    have hT : ∀ a b : Fin 4, DifferentiableOn ℝ (fun _ : Coordinate4 => (0:Tensor4) a b) Set.univ :=
 66140      fun _ _ => differentiableOn_const _
 66141    have hr := pencil_ricci_balance Set.univ isOpen_univ controlConformalMetric
 66142      (leviCivitaField controlConformalMetric controlConformalInverse) (fun _ => 0) eta heta hG hT
 66143      (0:Coordinate4) horizonControlDirection (ht 0 (Set.mem_univ _)) P
 66144    rw [control_conformal_ricci] at hr
 66145    norm_num [horizonControlDirection,tensorQuad,Matrix.mulVec,dotProduct,Fin.sum_univ_four,
 66146      Fin.isValue,Matrix.diagonal_apply,Matrix.cons_val_zero,Matrix.cons_val_one,Matrix.cons_val_two,
 66147      Matrix.cons_val_three,Matrix.vecHead,Matrix.vecTail] at hr
 66148  
 66149  theorem kms_with_incompatible_geometric_data (l : ℝ) (hl : 0<l) (N : ℕ) (eta : ℝ) (heta : eta≠0) :
 66150      ((towerEquilibriumInput l hl N).flow 1=1) ∧
 66151      (∀ a b : Matrix (chainIdx N) (chainIdx N) ℂ,
 66152        (towerEquilibriumInput l hl N).state (a*b)=
 66153          (towerEquilibriumInput l hl N).state (b*(towerEquilibriumInput l hl N).flow a)) ∧
 66154      ¬ Nonempty (LocalHorizonPencil Set.univ controlConformalMetric
 66155        (leviCivitaField controlConformalMetric controlConformalInverse) (fun _ => 0)
 66156        eta (0:Coordinate4) horizonControlDirection) := by
 66157    have he := qgImport_H3_localHorizonEquilibrium_bridged l hl N
 66158    exact ⟨he.1,he.2,curved_control_no_vacuum_pencil eta heta⟩
 66159  
 66160  
 66161  theorem flat_constant_gradient (v y : Coordinate4) :
 66162      covariantVectorGradient (fun _ _ => 0) (fun _ => v) y=0 := by
 66163    ext a i
 66164    simp [covariantVectorGradient,covariantVectorDerivative,vectorPartial,coordinatePartial]
 66165  
 66166  theorem flat_constant_expansion (v y : Coordinate4) :
 66167      vectorExpansion (fun _ _ => 0) (fun _ => v) y=0 := by
 66168    rw [vectorExpansion,flat_constant_gradient]
 66169    simp
 66170  
 66171  def flatHorizonPencil (eta : ℝ) (v : Coordinate4) (hv : tensorQuad eta4 v=0) :
 66172      LocalHorizonPencil Set.univ (fun _ => eta4) (fun _ _ => 0) (fun _ => 0) eta 0 v where
 66173    neighborhood := Set.univ
 66174    neighborhood_open := isOpen_univ
 66175    neighborhood_subset := Set.Subset.refl _
 66176    point_mem := Set.mem_univ _
 66177    velocity := fun _ => v
 66178    velocity_smooth := fun _ => contDiffOn_const
 66179    velocity_at_point := rfl
 66180    velocity_null := fun _ _ => hv
 66181    geodesic := by
 66182      intro y _
 66183      simp [vectorAcceleration,flat_constant_gradient]
 66184    equilibrium_gradient := flat_constant_gradient v 0
 66185    curve := fun t => t • v
 66186    curve_zero := zero_smul ℝ v
 66187    curve_tangent := by
 66188      simpa using (hasDerivAt_id (0:ℝ)).smul_const v
 66189    rate := 1
 66190    rate_nonzero := one_ne_zero
 66191    area := fun _ => 1
 66192    area_continuous := continuousAt_const
 66193    area_nonzero := one_ne_zero
 66194    heat := fun _ => 0
 66195    heat_continuous := continuousAt_const
 66196    heat_zero := rfl
 66197    area_rate := by
 66198      filter_upwards [] with t
 66199      simp only [flat_constant_expansion,zero_mul]
 66200      exact hasDerivAt_const t (1:ℝ)
 66201    heat_rate := by
 66202      filter_upwards [] with t
 66203      simp only [tensorQuad,Matrix.zero_mulVec,dotProduct_zero,mul_zero,zero_mul]
 66204      exact hasDerivAt_const t (0:ℝ)
 66205    clausius_to_second_order := by
 66206      simp only [horizonBalancePrimitive,sub_self,mul_zero,zero_div]
 66207      exact tendsto_const_nhds
 66208  
 66209  theorem flat_nonzero_pencil_exists (eta : ℝ) :
 66210      horizonControlDirection≠0 ∧
 66211      Nonempty (LocalHorizonPencil Set.univ (fun _ => eta4) (fun _ _ => 0)
 66212        (fun _ => 0) eta 0 horizonControlDirection) := by
 66213    have hv : tensorQuad eta4 horizonControlDirection=0 := by
 66214      simpa [controlConformalMetric,controlConformalFactor] using curved_control_direction_null
 66215    refine ⟨?_,⟨flatHorizonPencil eta horizonControlDirection hv⟩⟩
 66216    intro hz
 66217    have h0 := congrArg (fun v : Coordinate4 => v 0) hz
 66218    norm_num [horizonControlDirection] at h0
 66219  
 66220  #print axioms flat_constant_gradient
 66221  #print axioms flat_constant_expansion
 66222  #print axioms flatHorizonPencil
 66223  #print axioms flat_nonzero_pencil_exists
 66224  
 66225  #print axioms balanced_flux_control
 66226  #print axioms balanced_local_control
 66227  #print axioms curved_control_direction_null
 66228  #print axioms curved_control_no_vacuum_pencil
 66229  #print axioms kms_with_incompatible_geometric_data
 66230  end
 66231  end ChatgptAudit
 66232  ''',
 66233      "TGLExt/HorizonEinsteinReconstruction.lean":
 66234  r'''-- ---------------------------------------------------------------------
 66235  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 66236  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66237  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66238  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66239  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66240  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66241  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66242  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66243  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66244  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66245  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66246  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66247  -- ---------------------------------------------------------------------
 66248  import TGLExt.LocalHorizonBalance
 66249  
 66250  set_option autoImplicit false
 66251  set_option maxHeartbeats 3600000
 66252  namespace ChatgptAudit
 66253  open Matrix Filter Topology
 66254  open scoped ContDiff
 66255  noncomputable section
 66256  
 66257  /-- Explicit local geometric and thermodynamic inputs. Existence is not asserted here. -/
 66258  structure LocalHorizonPencil (U : Set Coordinate4) (g : TensorField4)
 66259      (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ) (x v : Coordinate4) where
 66260    neighborhood : Set Coordinate4
 66261    neighborhood_open : IsOpen neighborhood
 66262    neighborhood_subset : neighborhood ⊆ U
 66263    point_mem : x∈neighborhood
 66264    velocity : VectorField4
 66265    velocity_smooth : SmoothVectorOn neighborhood velocity
 66266    velocity_at_point : velocity x=v
 66267    velocity_null : ∀ y∈neighborhood, tensorQuad (g y) (velocity y)=0
 66268    geodesic : Set.EqOn (vectorAcceleration Gamma velocity) (fun _ => 0) neighborhood
 66269    equilibrium_gradient : covariantVectorGradient Gamma velocity x=0
 66270    curve : ℝ → Coordinate4
 66271    curve_zero : curve 0=x
 66272    curve_tangent : HasDerivAt curve v 0
 66273    rate : ℝ
 66274    rate_nonzero : rate≠0
 66275    area : ℝ → ℝ
 66276    area_continuous : ContinuousAt area 0
 66277    area_nonzero : area 0≠0
 66278    heat : ℝ → ℝ
 66279    heat_continuous : ContinuousAt heat 0
 66280    heat_zero : heat 0=0
 66281    area_rate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt area
 66282      (vectorExpansion Gamma velocity (curve t)*area t) t
 66283    heat_rate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt heat
 66284      (-rate*t*tensorQuad (T (curve t)) (velocity (curve t))*area t) t
 66285    clausius_to_second_order : Tendsto
 66286      (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0) (𝓝 0)
 66287  
 66288  theorem tensor_quad_field_continuous (T : TensorField4) (V : VectorField4) (x : Coordinate4)
 66289      (hT : ∀ a b, ContinuousAt (fun y => T y a b) x)
 66290      (hV : ∀ a, ContinuousAt (fun y => V y a) x) :
 66291      ContinuousAt (fun y => tensorQuad (T y) (V y)) x := by
 66292    unfold tensorQuad Matrix.mulVec dotProduct
 66293    fun_prop
 66294  
 66295  theorem pencil_ricci_balance (U : Set Coordinate4) (hU : IsOpen U)
 66296      (g : TensorField4) (Gamma : ConnectionField4) (T : TensorField4) (eta : ℝ) (heta : eta≠0)
 66297      (hG : SmoothConnectionOn U Gamma)
 66298      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 66299      (x v : Coordinate4) (ht : ∀ i j a, Gamma x i a j=Gamma x j a i)
 66300      (P : LocalHorizonPencil U g Gamma T eta x v) :
 66301      tensorQuad (coordinateRicci Gamma x) v=(2*Real.pi/eta)*tensorQuad (T x) v := by
 66302    have hx : x∈U := P.neighborhood_subset P.point_mem
 66303    have hGn : SmoothConnectionOn P.neighborhood Gamma :=
 66304      fun i a b => (hG i a b).mono P.neighborhood_subset
 66305    have hdV := smooth_vector_differentiableAt P.neighborhood P.neighborhood_open
 66306      P.velocity P.velocity_smooth x P.point_mem
 66307    have hqt := tensor_quad_field_continuous T P.velocity x
 66308      (fun a b => ((hT a b).differentiableAt (hU.mem_nhds hx)).continuousAt)
 66309      (fun a => (hdV a).continuousAt)
 66310    have hqtc : ContinuousAt (fun t => tensorQuad (T (P.curve t)) (P.velocity (P.curve t))) 0 := by
 66311      have he : ContinuousAt (fun y => tensorQuad (T y) (P.velocity y)) (P.curve 0) := by
 66312        simpa only [P.curve_zero] using hqt
 66313      exact he.comp P.curve_tangent.continuousAt
 66314    have hcv : HasDerivAt P.curve (P.velocity x) 0 := by
 66315      rw [P.velocity_at_point]
 66316      exact P.curve_tangent
 66317    have htheta := curve_expansion_focusing P.neighborhood P.neighborhood_open
 66318      Gamma P.velocity hGn P.velocity_smooth P.geodesic x P.point_mem ht
 66319      P.equilibrium_gradient P.curve P.curve_zero hcv
 66320    have hz : vectorExpansion Gamma P.velocity (P.curve 0)=0 := by
 66321      rw [P.curve_zero,vectorExpansion,P.equilibrium_gradient]
 66322      simp
 66323    have hb := heat_area_clausius_implies_local P.rate eta _
 66324      (fun t => vectorExpansion Gamma P.velocity (P.curve t)) P.area
 66325      (fun t => tensorQuad (T (P.curve t)) (P.velocity (P.curve t))) P.heat
 66326      htheta hz P.area_continuous hqtc P.heat_continuous P.heat_zero
 66327      P.area_rate P.heat_rate P.clausius_to_second_order
 66328    have hr := local_clausius_forces_ricci P.rate eta _
 66329      (fun t => vectorExpansion Gamma P.velocity (P.curve t)) P.area
 66330      (fun t => tensorQuad (T (P.curve t)) (P.velocity (P.curve t)))
 66331      P.rate_nonzero heta P.area_nonzero htheta hz P.area_continuous hqtc hb
 66332    simpa only [P.curve_zero,P.velocity_at_point] using hr
 66333  
 66334  theorem horizon_einstein_reconstruction (U : Set Coordinate4) (hU : IsOpen U)
 66335      (hconn : IsPreconnected U) (E D T : TensorField4) (eta : ℝ) (heta : eta≠0)
 66336      (hED : ∀ x∈U, E x*D x=1) (hDE : ∀ x∈U, D x*E x=1)
 66337      (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
 66338      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 66339      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 66340      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 66341        (frameLeviCivita E D) T x j=0)
 66342      (pencils : ∀ x∈U, ∀ v, tensorQuad (frameMetricField E x) v=0 →
 66343        Nonempty (LocalHorizonPencil U (frameMetricField E) (frameLeviCivita E D) T eta x v)) :
 66344      ∃ cosmological : ℝ, ∀ x∈U,
 66345        frameEinsteinTensor E D x+cosmological • frameMetricField E x=(2*Real.pi/eta) • T x := by
 66346    have hG := levi_civita_field_smooth U hU (frameMetricField E) (inverseFrameMetricField D)
 66347      (frame_metric_smooth U E hE) (inverse_frame_metric_smooth U D hD)
 66348    have ht := levi_civita_field_torsion_free U hU (frameMetricField E) (inverseFrameMetricField D)
 66349      (fun x _ => frame_metric_symmetric E x)
 66350    apply geometric_einstein_equation_from_ricci_null_balance U hU hconn E D T (2*Real.pi/eta)
 66351      hED hDE hE hD hT hsT
 66352    · intro x hx v hv
 66353      obtain ⟨P⟩ := pencils x hx v hv
 66354      have hr := pencil_ricci_balance U hU (frameMetricField E) (frameLeviCivita E D) T
 66355        eta heta hG hT x v (ht x hx) P
 66356      rw [tensorQuad_sub_smul,hr]
 66357      ring
 66358    · exact hdT
 66359  
 66360  theorem entropy_density_einstein_coefficient (newton : ℝ) (hG : newton≠0) :
 66361      2*Real.pi/((4*newton)⁻¹)=8*Real.pi*newton := by
 66362    field_simp
 66363    ring
 66364  
 66365  #print axioms tensor_quad_field_continuous
 66366  #print axioms pencil_ricci_balance
 66367  #print axioms horizon_einstein_reconstruction
 66368  #print axioms entropy_density_einstein_coefficient
 66369  end
 66370  end ChatgptAudit
 66371  ''',
 66372      "TGLExt/LocalHorizonBalance.lean":
 66373  r'''-- ---------------------------------------------------------------------
 66374  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 66375  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66376  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66377  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66378  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 66379  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 66380  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 66381  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 66382  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 66383  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 66384  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 66385  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 66386  -- ---------------------------------------------------------------------
 66387  import TGLExt.CoordinateRaychaudhuri
 66388  import Mathlib.Analysis.Calculus.Deriv.Slope
 66389  import Mathlib.Analysis.Calculus.LHopital
 66390  
 66391  set_option autoImplicit false
 66392  set_option maxHeartbeats 3000000
 66393  namespace ChatgptAudit
 66394  open Matrix Filter Topology
 66395  open scoped ContDiff
 66396  noncomputable section
 66397  
 66398  def horizonFluxResidual (rate eta : ℝ) (theta area matter : ℝ → ℝ) (t : ℝ) : ℝ :=
 66399    -rate*t*matter t*area t-(rate/(2*Real.pi))*eta*theta t*area t
 66400  
 66401  def LocalClausiusPast (rate eta : ℝ) (theta area matter : ℝ → ℝ) : Prop :=
 66402    Tendsto (fun t => horizonFluxResidual rate eta theta area matter t/t) (𝓝[<] 0) (𝓝 0)
 66403  
 66404  theorem curve_expansion_focusing (U : Set Coordinate4) (hU : IsOpen U)
 66405      (Gamma : ConnectionField4) (V : VectorField4)
 66406      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V)
 66407      (ha : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 66408      (x : Coordinate4) (hx : x∈U) (ht : ∀ i j a, Gamma x i a j=Gamma x j a i)
 66409      (hB : covariantVectorGradient Gamma V x=0)
 66410      (curve : ℝ → Coordinate4) (hc : curve 0=x) (hv : HasDerivAt curve (V x) 0) :
 66411      HasDerivAt (fun t => vectorExpansion Gamma V (curve t))
 66412        (-tensorQuad (coordinateRicci Gamma x) (V x)) 0 := by
 66413    have hs : ContDiffOn ℝ ∞ (vectorExpansion Gamma V) U := by
 66414      have hBsm := covariantVectorGradient_smooth U hU Gamma V hG hV
 66415      unfold SmoothMatrixOn at hBsm
 66416      unfold vectorExpansion Matrix.trace Matrix.diag
 66417      fun_prop
 66418    have hd : DifferentiableAt ℝ (vectorExpansion Gamma V) x :=
 66419      (hs.differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 66420    have hcomp := hd.hasFDerivAt.comp_hasDerivAt_of_eq 0 hv hc.symm
 66421    have he := equilibrium_ricci_focusing U hU Gamma V hG hV ha x hx ht hB
 66422    rw [scalarAlong_eq_fderiv] at he
 66423    simpa only [Function.comp_def,he] using hcomp
 66424  
 66425  theorem horizon_flux_residual_limit (rate eta thetaPrime : ℝ) (theta area matter : ℝ → ℝ)
 66426      (htheta : HasDerivAt theta thetaPrime 0) (htheta0 : theta 0=0)
 66427      (harea : ContinuousAt area 0) (hmatter : ContinuousAt matter 0) :
 66428      Tendsto (fun t => horizonFluxResidual rate eta theta area matter t/t) (𝓝[<] 0)
 66429        (𝓝 (-rate*matter 0*area 0-(rate/(2*Real.pi))*eta*thetaPrime*area 0)) := by
 66430    have hs : Tendsto (fun t => theta t/t) (𝓝[<] 0) (𝓝 thetaPrime) := by
 66431      simpa only [zero_add,htheta0,sub_zero,smul_eq_mul,div_eq_mul_inv,mul_comm]
 66432        using htheta.tendsto_slope_zero_left
 66433    have hA : Tendsto area (𝓝[<] 0) (𝓝 (area 0)) := harea.tendsto.mono_left nhdsWithin_le_nhds
 66434    have hM : Tendsto matter (𝓝[<] 0) (𝓝 (matter 0)) := hmatter.tendsto.mono_left nhdsWithin_le_nhds
 66435    have hl : Tendsto (fun t => -rate*matter t*area t-((rate/(2*Real.pi))*eta)*(theta t/t)*area t)
 66436        (𝓝[<] 0) (𝓝 (-rate*matter 0*area 0-(rate/(2*Real.pi))*eta*thetaPrime*area 0)) :=
 66437      ((tendsto_const_nhds.mul hM).mul hA).sub ((tendsto_const_nhds.mul hs).mul hA)
 66438    have he : (fun t => horizonFluxResidual rate eta theta area matter t/t) =ᶠ[𝓝[<] (0:ℝ)]
 66439        (fun t => -rate*matter t*area t-((rate/(2*Real.pi))*eta)*(theta t/t)*area t) := by
 66440      filter_upwards [self_mem_nhdsWithin] with t ht
 66441      have hn : t≠0 := ne_of_lt ht
 66442      unfold horizonFluxResidual
 66443      field_simp [hn]
 66444    exact hl.congr' he.symm
 66445  
 66446  theorem local_clausius_forces_ricci (rate eta ricci : ℝ) (theta area matter : ℝ → ℝ)
 66447      (hrate : rate≠0) (heta : eta≠0) (hA0 : area 0≠0)
 66448      (htheta : HasDerivAt theta (-ricci) 0) (htheta0 : theta 0=0)
 66449      (harea : ContinuousAt area 0) (hmatter : ContinuousAt matter 0)
 66450      (hbalance : LocalClausiusPast rate eta theta area matter) :
 66451      ricci=(2*Real.pi/eta)*matter 0 := by
 66452    have he := tendsto_nhds_unique
 66453      (horizon_flux_residual_limit rate eta (-ricci) theta area matter htheta htheta0 harea hmatter)
 66454      hbalance
 66455    have hp : rate*area 0*(eta*ricci-2*Real.pi*matter 0)=0 := by
 66456      field_simp [Real.pi_ne_zero] at he
 66457      nlinarith only [he]
 66458    have hz : eta*ricci-2*Real.pi*matter 0=0 :=
 66459      (mul_eq_zero.mp hp).resolve_left (mul_ne_zero hrate hA0)
 66460    rw [div_mul_eq_mul_div]
 66461    apply (eq_div_iff heta).mpr
 66462    nlinarith only [hz]
 66463  
 66464  theorem primitive_quadratic_limit (flux primitive : ℝ → ℝ) (coefficient : ℝ)
 66465      (hderiv : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt primitive (flux t) t)
 66466      (hcontinuous : ContinuousAt primitive 0) (hzero : primitive 0=0)
 66467      (hflux : Tendsto (fun t => flux t/t) (𝓝[<] 0) (𝓝 coefficient)) :
 66468      Tendsto (fun t => primitive t/t^2) (𝓝[<] 0) (𝓝 (coefficient/2)) := by
 66469    have hg : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt (fun s : ℝ => s^2) (2*t) t := by
 66470      filter_upwards [] with t
 66471      have hd := (hasDerivAt_id t).pow 2
 66472      have he : (id ^ 2 : ℝ → ℝ)=(fun s : ℝ => s^2) := by
 66473        funext s
 66474        rfl
 66475      rw [he] at hd
 66476      simpa using hd
 66477    have hgn : ∀ᶠ t in 𝓝[<] (0:ℝ), 2*t≠0 := by
 66478      filter_upwards [self_mem_nhdsWithin] with t ht
 66479      exact mul_ne_zero (by norm_num) (ne_of_lt ht)
 66480    have hfzero : Tendsto primitive (𝓝[<] 0) (𝓝 0) := by
 66481      simpa only [hzero] using hcontinuous.tendsto.mono_left nhdsWithin_le_nhds
 66482    have hgzero : Tendsto (fun t : ℝ => t^2) (𝓝[<] 0) (𝓝 0) := by
 66483      simpa using ((continuousAt_id : ContinuousAt (fun t : ℝ => t) 0).pow 2).tendsto.mono_left nhdsWithin_le_nhds
 66484    have hratio : Tendsto (fun t => flux t/(2*t)) (𝓝[<] 0) (𝓝 (coefficient/2)) := by
 66485      simpa only [mul_comm (2:ℝ),div_mul_eq_div_div] using hflux.div_const (2:ℝ)
 66486    exact HasDerivAt.lhopital_zero_nhdsLT hderiv hg hgn hfzero hgzero hratio
 66487  
 66488  theorem integrated_clausius_implies_local (rate eta thetaPrime : ℝ) (theta area matter primitive : ℝ → ℝ)
 66489      (htheta : HasDerivAt theta thetaPrime 0) (htheta0 : theta 0=0)
 66490      (harea : ContinuousAt area 0) (hmatter : ContinuousAt matter 0)
 66491      (hderiv : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt primitive (horizonFluxResidual rate eta theta area matter t) t)
 66492      (hcontinuous : ContinuousAt primitive 0) (hzero : primitive 0=0)
 66493      (hbalance : Tendsto (fun t => primitive t/t^2) (𝓝[<] 0) (𝓝 0)) :
 66494      LocalClausiusPast rate eta theta area matter := by
 66495    have hl := horizon_flux_residual_limit rate eta thetaPrime theta area matter htheta htheta0 harea hmatter
 66496    have hi := primitive_quadratic_limit _ primitive _ hderiv hcontinuous hzero hl
 66497    have he := tendsto_nhds_unique hi hbalance
 66498    have hz : -rate*matter 0*area 0-(rate/(2*Real.pi))*eta*thetaPrime*area 0=0 := by
 66499      linarith
 66500    unfold LocalClausiusPast
 66501    simpa only [hz] using hl
 66502  
 66503  
 66504  def horizonBalancePrimitive (rate eta : ℝ) (area heat : ℝ → ℝ) (t : ℝ) : ℝ :=
 66505    heat t-((rate/(2*Real.pi))*eta)*(area t-area 0)
 66506  
 66507  theorem horizon_primitive_flux (rate eta t : ℝ) (theta area matter heat : ℝ → ℝ)
 66508      (harea : HasDerivAt area (theta t*area t) t)
 66509      (hheat : HasDerivAt heat (-rate*t*matter t*area t) t) :
 66510      HasDerivAt (horizonBalancePrimitive rate eta area heat)
 66511        (horizonFluxResidual rate eta theta area matter t) t := by
 66512    have hd := hheat.sub ((harea.sub_const (area 0)).const_mul ((rate/(2*Real.pi))*eta))
 66513    have hf : (heat-(fun y => ((rate/(2*Real.pi))*eta)*(area y-area 0)))=
 66514        horizonBalancePrimitive rate eta area heat := by
 66515      funext y
 66516      rfl
 66517    rw [hf] at hd
 66518    have he : horizonFluxResidual rate eta theta area matter t=
 66519        -rate*t*matter t*area t-((rate/(2*Real.pi))*eta)*(theta t*area t) := by
 66520      unfold horizonFluxResidual
 66521      ring
 66522    rw [he]
 66523    exact hd
 66524  
 66525  theorem horizon_primitive_zero (rate eta : ℝ) (area heat : ℝ → ℝ) (hheat : heat 0=0) :
 66526      horizonBalancePrimitive rate eta area heat 0=0 := by
 66527    simp [horizonBalancePrimitive,hheat]
 66528  
 66529  theorem heat_area_clausius_implies_local (rate eta thetaPrime : ℝ) (theta area matter heat : ℝ → ℝ)
 66530      (htheta : HasDerivAt theta thetaPrime 0) (htheta0 : theta 0=0)
 66531      (harea : ContinuousAt area 0) (hmatter : ContinuousAt matter 0)
 66532      (hheat : ContinuousAt heat 0) (hheat0 : heat 0=0)
 66533      (harea_rate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt area (theta t*area t) t)
 66534      (hheat_rate : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt heat (-rate*t*matter t*area t) t)
 66535      (hbalance : Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2)
 66536        (𝓝[<] 0) (𝓝 0)) :
 66537      LocalClausiusPast rate eta theta area matter := by
 66538    apply integrated_clausius_implies_local rate eta thetaPrime theta area matter
 66539      (horizonBalancePrimitive rate eta area heat) htheta htheta0 harea hmatter
 66540    · filter_upwards [harea_rate,hheat_rate] with t hAt hQt
 66541      exact horizon_primitive_flux rate eta t theta area matter heat hAt hQt
 66542    · exact hheat.sub ((harea.sub continuousAt_const).const_mul ((rate/(2*Real.pi))*eta))
 66543    · exact horizon_primitive_zero rate eta area heat hheat0
 66544    · exact hbalance
 66545  
 66546  #print axioms horizon_primitive_flux
 66547  #print axioms horizon_primitive_zero
 66548  #print axioms heat_area_clausius_implies_local
 66549  
 66550  #print axioms curve_expansion_focusing
 66551  #print axioms horizon_flux_residual_limit
 66552  #print axioms local_clausius_forces_ricci
 66553  #print axioms primitive_quadratic_limit
 66554  #print axioms integrated_clausius_implies_local
 66555  end
 66556  end ChatgptAudit
 66557  ''',
 66558      "TGLExt/VectorCurvatureCommutator.lean":
 66559  r'''-- ---------------------------------------------------------------------
 66560  -- PEDRA DA BANCADA CHATGPT — ENTREGA_010 (05-06/09/2026), transposta em 06/09/2026
 66561  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 66562  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 66563  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 66564  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
````
