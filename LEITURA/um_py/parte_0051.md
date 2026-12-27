<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 51 de 484 · reading edition, part 51 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 63.890 a 65.231 do um.py; bytes [3626969, 3697503) da fonte (o original exato desta faixa: `curl -L -r 3626969-3697502 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0050.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0052.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0051.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 63890  -- ---------------------------------------------------------------------
 63891  import TGLExt.TensorNullCone
 63892  import TGLExt.CovariantScalarConservation
 63893  import TGLExt.PoincareGroup
 63894  
 63895  set_option autoImplicit false
 63896  set_option maxHeartbeats 1800000
 63897  namespace ChatgptAudit
 63898  open Matrix TGLExt
 63899  noncomputable section
 63900  
 63901  def frameMetricField (E : TensorField4) (x : Coordinate4) : Tensor4 :=
 63902    (E x)ᵀ*eta4*E x
 63903  
 63904  def inverseFrameMetricField (D : TensorField4) (x : Coordinate4) : Tensor4 :=
 63905    D x*eta4*(D x)ᵀ
 63906  
 63907  def frameScalar (D A : TensorField4) (x : Coordinate4) : ℝ :=
 63908    ((D x)ᵀ*A x*D x) 0 0
 63909  
 63910  theorem frame_metric_symmetric (E : TensorField4) (x : Coordinate4) :
 63911      (frameMetricField E x)ᵀ=frameMetricField E x :=
 63912    congruence_symmetric (E x) eta4 eta4_symm
 63913  
 63914  theorem inverse_frame_metric_left (E D : TensorField4) (x : Coordinate4)
 63915      (hED : E x*D x=1) (hDE : D x*E x=1) :
 63916      inverseFrameMetricField D x*frameMetricField E x=1 := by
 63917    unfold inverseFrameMetricField frameMetricField
 63918    calc
 63919      (D x*eta4*(D x)ᵀ)*((E x)ᵀ*eta4*E x) =
 63920          D x*eta4*(E x*D x)ᵀ*eta4*E x := by rw [Matrix.transpose_mul]; noncomm_ring
 63921      _ = D x*E x := by rw [hED,Matrix.transpose_one,mul_one,Matrix.mul_assoc (D x),eta4_mul_self,mul_one]
 63922      _ = 1 := hDE
 63923  
 63924  theorem inverse_frame_metric_right (E D : TensorField4) (x : Coordinate4)
 63925      (hED : E x*D x=1) (hDE : D x*E x=1) :
 63926      frameMetricField E x*inverseFrameMetricField D x=1 := by
 63927    unfold inverseFrameMetricField frameMetricField
 63928    calc
 63929      ((E x)ᵀ*eta4*E x)*(D x*eta4*(D x)ᵀ) =
 63930          (E x)ᵀ*eta4*(E x*D x)*eta4*(D x)ᵀ := by noncomm_ring
 63931      _ = (D x*E x)ᵀ := by
 63932        rw [hED,mul_one,Matrix.mul_assoc ((E x)ᵀ),eta4_mul_self,mul_one,Matrix.transpose_mul]
 63933      _ = 1 := by rw [hDE,Matrix.transpose_one]
 63934  
 63935  theorem frame_metric_differentiableOn (U : Set Coordinate4) (E : TensorField4)
 63936      (hE : ∀ i j, DifferentiableOn ℝ (fun x => E x i j) U) (j k : Fin 4) :
 63937      DifferentiableOn ℝ (fun x => frameMetricField E x j k) U := by
 63938    unfold frameMetricField
 63939    simp only [Matrix.mul_apply,Matrix.transpose_apply]
 63940    fun_prop
 63941  
 63942  theorem frame_scalar_differentiableOn (U : Set Coordinate4) (D A : TensorField4)
 63943      (hD : ∀ i j, DifferentiableOn ℝ (fun x => D x i j) U)
 63944      (hA : ∀ i j, DifferentiableOn ℝ (fun x => A x i j) U) :
 63945      DifferentiableOn ℝ (frameScalar D A) U := by
 63946    unfold frameScalar
 63947    simp only [Matrix.mul_apply,Matrix.transpose_apply]
 63948    fun_prop
 63949  
 63950  theorem null_tensor_eq_frame_scalar (E D A : TensorField4) (x : Coordinate4)
 63951      (hED : E x*D x=1) (hDE : D x*E x=1) (hs : (A x)ᵀ=A x)
 63952      (hn : ∀ v, tensorQuad (frameMetricField E x) v=0 → tensorQuad (A x) v=0) :
 63953      A x=frameScalar D A x • frameMetricField E x := by
 63954    have hp : ∀ v, tensorQuad eta4 v=0 → tensorQuad ((D x)ᵀ*A x*D x) v=0 := by
 63955      intro v hv
 63956      rw [tensorQuad_congruence]
 63957      apply hn
 63958      rw [frameMetricField,tensorQuad_congruence,Matrix.mulVec_mulVec,hED,Matrix.one_mulVec]
 63959      exact hv
 63960    have hr := minkowski_tensor_null_rigidity ((D x)ᵀ*A x*D x)
 63961      (congruence_symmetric (D x) (A x) hs) hp
 63962    have ht := congrArg (fun C : Tensor4 => (E x)ᵀ*C*E x) hr
 63963    rw [congruence_undo (D x) (E x) (A x) hDE] at ht
 63964    simpa only [Matrix.mul_smul,Matrix.smul_mul,frameScalar,frameMetricField] using ht
 63965  
 63966  #print axioms frame_metric_symmetric
 63967  #print axioms inverse_frame_metric_left
 63968  #print axioms inverse_frame_metric_right
 63969  #print axioms frame_metric_differentiableOn
 63970  #print axioms frame_scalar_differentiableOn
 63971  #print axioms null_tensor_eq_frame_scalar
 63972  end
 63973  end ChatgptAudit
 63974  ''',
 63975      "TGLExt/MetricCompatibleJet.lean":
 63976  r'''-- ---------------------------------------------------------------------
 63977  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 63978  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63979  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63980  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63981  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63982  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63983  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63984  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63985  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63986  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63987  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63988  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63989  -- ---------------------------------------------------------------------
 63990  import TGLExt.EmergenceTriad
 63991  
 63992  set_option autoImplicit false
 63993  set_option maxHeartbeats 1400000
 63994  namespace ChatgptAudit
 63995  open Matrix TGLExt
 63996  noncomputable section
 63997  
 63998  def covariantTensorJet (A : Matrix (Fin 4) (Fin 4) ℝ)
 63999      (dA Gamma : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 64000    dA i - (Gamma i)ᵀ*A - A*Gamma i
 64001  
 64002  def tensorJetDivergence (gInv A : Matrix (Fin 4) (Fin 4) ℝ)
 64003      (dA Gamma : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (j : Fin 4) : ℝ :=
 64004    ∑ i, ∑ k, gInv i k * covariantTensorJet A dA Gamma i k j
 64005  
 64006  def lowerChristoffelJet (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (i : Fin 4) :
 64007      Matrix (Fin 4) (Fin 4) ℝ := fun j k => (dg i j k + dg k i j - dg j i k)/2
 64008  
 64009  def leviCivitaJet (gInv : Matrix (Fin 4) (Fin 4) ℝ)
 64010      (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 64011    gInv * lowerChristoffelJet dg i
 64012  
 64013  theorem lower_christoffel_metric_identity (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 64014      (hs : ∀ i, (dg i)ᵀ=dg i) (i : Fin 4) :
 64015      (lowerChristoffelJet dg i)ᵀ + lowerChristoffelJet dg i = dg i := by
 64016    ext j k
 64017    have he : dg i k j=dg i j k := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A j k) (hs i)
 64018    simp only [lowerChristoffelJet,Matrix.transpose_apply,Matrix.add_apply]
 64019    linarith
 64020  
 64021  theorem levi_civita_jet_metric_compatible
 64022      (g gInv : Matrix (Fin 4) (Fin 4) ℝ) (hgInv : gInvᵀ=gInv)
 64023      (hleft : gInv*g=1) (hright : g*gInv=1)
 64024      (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (hs : ∀ i, (dg i)ᵀ=dg i) :
 64025      ∀ i, covariantTensorJet g dg (leviCivitaJet gInv dg) i=0 := by
 64026    intro i
 64027    have h1 : (leviCivitaJet gInv dg i)ᵀ*g=(lowerChristoffelJet dg i)ᵀ := by
 64028      rw [leviCivitaJet,Matrix.transpose_mul,hgInv,Matrix.mul_assoc,hleft,mul_one]
 64029    have h2 : g*leviCivitaJet gInv dg i=lowerChristoffelJet dg i := by
 64030      rw [leviCivitaJet,← Matrix.mul_assoc,hright,one_mul]
 64031    rw [covariantTensorJet,h1,h2,← lower_christoffel_metric_identity dg hs i]
 64032    abel
 64033  
 64034  theorem levi_civita_jet_torsion_free (gInv : Matrix (Fin 4) (Fin 4) ℝ)
 64035      (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (hs : ∀ i, (dg i)ᵀ=dg i)
 64036      (i j l : Fin 4) : leviCivitaJet gInv dg i l j=leviCivitaJet gInv dg j l i := by
 64037    simp only [leviCivitaJet,Matrix.mul_apply]
 64038    apply Finset.sum_congr rfl
 64039    intro k hk
 64040    have he (a b c : Fin 4) : dg a c b=dg a b c :=
 64041      congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A b c) (hs a)
 64042    unfold lowerChristoffelJet
 64043    rw [he i j k,he j i k,he k i j]
 64044    ring
 64045  
 64046  theorem covariant_pure_trace_jet
 64047      (g : Matrix (Fin 4) (Fin 4) ℝ) (dg Gamma : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 64048      (hc : ∀ i, covariantTensorJet g dg Gamma i=0) (c : ℝ) (dc : Fin 4 → ℝ) (i : Fin 4) :
 64049      covariantTensorJet (c • g) (fun i => dc i • g+c • dg i) Gamma i=dc i • g := by
 64050    have he : covariantTensorJet (c • g) (fun i => dc i • g+c • dg i) Gamma i =
 64051        dc i • g + c • covariantTensorJet g dg Gamma i := by
 64052      simp only [covariantTensorJet,Matrix.mul_smul,Matrix.smul_mul,smul_sub]
 64053      abel
 64054    rw [he,hc,smul_zero,add_zero]
 64055  
 64056  theorem divergence_pure_trace_jet
 64057      (g gInv : Matrix (Fin 4) (Fin 4) ℝ) (hInv : gInv*g=1)
 64058      (dg Gamma : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 64059      (hc : ∀ i, covariantTensorJet g dg Gamma i=0) (c : ℝ) (dc : Fin 4 → ℝ) (j : Fin 4) :
 64060      tensorJetDivergence gInv (c • g) (fun i => dc i • g+c • dg i) Gamma j=dc j := by
 64061    simp only [tensorJetDivergence,covariant_pure_trace_jet g dg Gamma hc,
 64062      Matrix.smul_apply,smul_eq_mul]
 64063    calc
 64064      (∑ i, ∑ k, gInv i k*(dc i*g k j)) = ∑ i, dc i*(gInv*g) i j := by
 64065        apply Finset.sum_congr rfl
 64066        intro i hi
 64067        rw [Matrix.mul_apply,Finset.mul_sum]
 64068        apply Finset.sum_congr rfl
 64069        intro k hk
 64070        ring
 64071      _ = dc j := by simp [hInv,Matrix.one_apply]
 64072  
 64073  #print axioms lower_christoffel_metric_identity
 64074  #print axioms levi_civita_jet_metric_compatible
 64075  #print axioms levi_civita_jet_torsion_free
 64076  #print axioms covariant_pure_trace_jet
 64077  #print axioms divergence_pure_trace_jet
 64078  end
 64079  end ChatgptAudit
 64080  ''',
 64081      "TGLExt/MetricFieldConnection.lean":
 64082  r'''-- ---------------------------------------------------------------------
 64083  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 64084  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64085  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64086  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64087  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64088  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64089  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64090  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64091  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64092  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64093  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64094  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64095  -- ---------------------------------------------------------------------
 64096  import TGLExt.CovariantScalarConservation
 64097  
 64098  set_option autoImplicit false
 64099  namespace ChatgptAudit
 64100  open Matrix
 64101  noncomputable section
 64102  
 64103  def leviCivitaField (g gInv : TensorField4) (x : Coordinate4) :
 64104      Fin 4 → Matrix (Fin 4) (Fin 4) ℝ :=
 64105    leviCivitaJet (gInv x) (tensorFieldJet g x)
 64106  
 64107  theorem inverse_symmetric_of_symmetric
 64108      (g gInv : Matrix (Fin 4) (Fin 4) ℝ) (hg : gᵀ=g) (hleft : gInv*g=1) : gInvᵀ=gInv := by
 64109    calc
 64110      gInvᵀ = (gInv*g)*gInvᵀ := by rw [hleft,one_mul]
 64111      _ = gInv*(g*gInvᵀ) := Matrix.mul_assoc _ _ _
 64112      _ = gInv*(gInv*g)ᵀ := by rw [Matrix.transpose_mul,hg]
 64113      _ = gInv := by rw [hleft,Matrix.transpose_one,mul_one]
 64114  
 64115  theorem levi_civita_field_metric_compatible (U : Set Coordinate4) (hU : IsOpen U)
 64116      (g gInv : TensorField4) (hs : ∀ x∈U, (g x)ᵀ=g x)
 64117      (hleft : ∀ x∈U, gInv x*g x=1) (hright : ∀ x∈U, g x*gInv x=1) :
 64118      ∀ x∈U, ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (leviCivitaField g gInv x) i=0 := by
 64119    intro x hx
 64120    exact levi_civita_jet_metric_compatible (g x) (gInv x)
 64121      (inverse_symmetric_of_symmetric (g x) (gInv x) (hs x hx) (hleft x hx))
 64122      (hleft x hx) (hright x hx) (tensorFieldJet g x)
 64123      (tensorFieldJet_symmetric_on U hU g hs x hx)
 64124  
 64125  theorem levi_civita_field_torsion_free (U : Set Coordinate4) (hU : IsOpen U)
 64126      (g gInv : TensorField4) (hs : ∀ x∈U, (g x)ᵀ=g x) :
 64127      ∀ x∈U, ∀ i j l, leviCivitaField g gInv x i l j=leviCivitaField g gInv x j l i := by
 64128    intro x hx i j l
 64129    exact levi_civita_jet_torsion_free (gInv x) (tensorFieldJet g x)
 64130      (tensorFieldJet_symmetric_on U hU g hs x hx) i j l
 64131  
 64132  theorem levi_civita_conserved_scalar_is_constant (U : Set Coordinate4) (hU : IsOpen U)
 64133      (hconn : IsPreconnected U) (g gInv : TensorField4)
 64134      (hs : ∀ x∈U, (g x)ᵀ=g x)
 64135      (hleft : ∀ x∈U, gInv x*g x=1) (hright : ∀ x∈U, g x*gInv x=1)
 64136      (f : Coordinate4 → ℝ) (hf : DifferentiableOn ℝ f U)
 64137      (hg : ∀ j k, DifferentiableOn ℝ (fun y => g y j k) U)
 64138      (hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence gInv (leviCivitaField g gInv)
 64139        (fun y => f y • g y) x j=0) : ∃ c : ℝ, ∀ x∈U, f x=c := by
 64140    exact conserved_pure_trace_is_constant U hU hconn g gInv (leviCivitaField g gInv) f hf hg
 64141      hleft (levi_civita_field_metric_compatible U hU g gInv hs hleft hright) hdiv
 64142  
 64143  #print axioms inverse_symmetric_of_symmetric
 64144  #print axioms levi_civita_field_metric_compatible
 64145  #print axioms levi_civita_field_torsion_free
 64146  #print axioms levi_civita_conserved_scalar_is_constant
 64147  end
 64148  end ChatgptAudit
 64149  ''',
 64150      "TGLExt/TensorFieldLinearity.lean":
 64151  r'''-- ---------------------------------------------------------------------
 64152  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 64153  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64154  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64155  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64156  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64157  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64158  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64159  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64160  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64161  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64162  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64163  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64164  -- ---------------------------------------------------------------------
 64165  import TGLExt.CovariantScalarConservation
 64166  
 64167  set_option autoImplicit false
 64168  namespace ChatgptAudit
 64169  open Matrix
 64170  noncomputable section
 64171  
 64172  theorem tensorFieldJet_sub (A B : TensorField4) (x : Coordinate4)
 64173      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x)
 64174      (hB : ∀ j k, DifferentiableAt ℝ (fun y => B y j k) x) :
 64175      tensorFieldJet (fun y => A y-B y) x = tensorFieldJet A x-tensorFieldJet B x := by
 64176    funext i
 64177    ext j k
 64178    change (fderiv ℝ (fun y => A y j k-B y j k) x) (Pi.single i 1) = _
 64179    rw [fderiv_fun_sub (hA j k) (hB j k)]
 64180    rfl
 64181  
 64182  theorem tensorFieldJet_const_smul (c : ℝ) (A : TensorField4) (x : Coordinate4)
 64183      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x) :
 64184      tensorFieldJet (fun y => c • A y) x=c • tensorFieldJet A x := by
 64185    rw [tensorFieldJet_smul (fun _ => c) A x (differentiableAt_const c) hA]
 64186    funext i
 64187    simp [coordinatePartial]
 64188  
 64189  theorem tensorFieldDivergence_sub (gInv : TensorField4)
 64190      (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 64191      (A B : TensorField4) (x : Coordinate4)
 64192      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x)
 64193      (hB : ∀ j k, DifferentiableAt ℝ (fun y => B y j k) x) (j : Fin 4) :
 64194      tensorFieldDivergence gInv Gamma (fun y => A y-B y) x j =
 64195        tensorFieldDivergence gInv Gamma A x j-tensorFieldDivergence gInv Gamma B x j := by
 64196    have hc (i : Fin 4) :
 64197        covariantTensorJet (A x-B x) (tensorFieldJet A x-tensorFieldJet B x) (Gamma x) i =
 64198          covariantTensorJet (A x) (tensorFieldJet A x) (Gamma x) i-
 64199            covariantTensorJet (B x) (tensorFieldJet B x) (Gamma x) i := by
 64200      simp only [covariantTensorJet,Pi.sub_apply,Matrix.mul_sub,Matrix.sub_mul]
 64201      abel
 64202    simp only [tensorFieldDivergence,tensorFieldJet_sub A B x hA hB,tensorJetDivergence,hc,
 64203      Matrix.sub_apply,mul_sub,Finset.sum_sub_distrib]
 64204  
 64205  theorem tensorFieldDivergence_const_smul (gInv : TensorField4)
 64206      (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 64207      (c : ℝ) (A : TensorField4) (x : Coordinate4)
 64208      (hA : ∀ j k, DifferentiableAt ℝ (fun y => A y j k) x) (j : Fin 4) :
 64209      tensorFieldDivergence gInv Gamma (fun y => c • A y) x j =
 64210        c*tensorFieldDivergence gInv Gamma A x j := by
 64211    have hc (i : Fin 4) :
 64212        covariantTensorJet (c • A x) (c • tensorFieldJet A x) (Gamma x) i =
 64213          c • covariantTensorJet (A x) (tensorFieldJet A x) (Gamma x) i := by
 64214      simp only [covariantTensorJet,Pi.smul_apply,Matrix.mul_smul,Matrix.smul_mul,smul_sub]
 64215    simp only [tensorFieldDivergence,tensorFieldJet_const_smul c A x hA,tensorJetDivergence,hc,
 64216      Matrix.smul_apply,smul_eq_mul,Finset.mul_sum]
 64217    apply Finset.sum_congr rfl
 64218    intro i hi
 64219    apply Finset.sum_congr rfl
 64220    intro k hk
 64221    ring
 64222  
 64223  #print axioms tensorFieldJet_sub
 64224  #print axioms tensorFieldJet_const_smul
 64225  #print axioms tensorFieldDivergence_sub
 64226  #print axioms tensorFieldDivergence_const_smul
 64227  end
 64228  end ChatgptAudit
 64229  ''',
 64230      "TGLExt/TensorNullCone.lean":
 64231  r'''-- ---------------------------------------------------------------------
 64232  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 64233  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64234  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64235  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64236  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64237  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64238  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64239  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64240  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64241  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64242  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64243  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64244  -- ---------------------------------------------------------------------
 64245  import TGLExt.GeneralNullCone
 64246  import TGLExt.EmergenceTriad
 64247  
 64248  set_option autoImplicit false
 64249  set_option maxHeartbeats 1800000
 64250  namespace ChatgptAudit
 64251  open Matrix TGLExt
 64252  noncomputable section
 64253  
 64254  abbrev SpacetimeVector := Fin 4 → ℝ
 64255  abbrev Tensor4 := Matrix (Fin 4) (Fin 4) ℝ
 64256  
 64257  def tensorQuad (A : Tensor4) (v : SpacetimeVector) : ℝ := v ⬝ᵥ (A *ᵥ v)
 64258  
 64259  theorem tensorQuad_single (A : Tensor4) (i : Fin 4) :
 64260      tensorQuad A (Pi.single i 1) = A i i := by
 64261    simp [tensorQuad,Matrix.mulVec,dotProduct,Pi.single_apply]
 64262  
 64263  theorem tensorQuad_single_add (A : Tensor4) (i j : Fin 4) :
 64264      tensorQuad A (Pi.single i 1+Pi.single j 1) = A i i+A i j+A j i+A j j := by
 64265    simp only [tensorQuad,Matrix.mulVec_add,dotProduct_add,add_dotProduct]
 64266    simp [Matrix.mulVec,dotProduct,Pi.single_apply]
 64267    ring
 64268  
 64269  theorem symmetric_tensor_ext {A B : Tensor4} (hA : Aᵀ=A) (hB : Bᵀ=B)
 64270      (hq : ∀ v, tensorQuad A v=tensorQuad B v) : A=B := by
 64271    ext i j
 64272    have hi := hq (Pi.single i 1)
 64273    have hj := hq (Pi.single j 1)
 64274    have hij := hq (Pi.single i 1+Pi.single j 1)
 64275    rw [tensorQuad_single,tensorQuad_single] at hi hj
 64276    rw [tensorQuad_single_add,tensorQuad_single_add] at hij
 64277    have ha : A j i=A i j := congrArg (fun C : Tensor4 => C i j) hA
 64278    have hb : B j i=B i j := congrArg (fun C : Tensor4 => C i j) hB
 64279    linarith
 64280  
 64281  theorem tensorQuad_congruence (E A : Tensor4) (v : SpacetimeVector) :
 64282      tensorQuad (Eᵀ*A*E) v=tensorQuad A (E*ᵥv) := by
 64283    unfold tensorQuad
 64284    rw [← Matrix.mulVec_mulVec,← Matrix.mulVec_mulVec,dotProduct_mulVec,
 64285      ← Matrix.mulVec_transpose,Matrix.transpose_transpose]
 64286  
 64287  theorem tensorQuad_eta (t x y z : ℝ) :
 64288      tensorQuad eta4 ![t,x,y,z]=t^2-x^2-y^2-z^2 := by
 64289    simp [tensorQuad,eta4,Matrix.mulVec,dotProduct,Fin.sum_univ_four]
 64290    ring
 64291  
 64292  theorem tensorQuad_components (A : Tensor4) (hA : Aᵀ=A) (t x y z : ℝ) :
 64293      tensorQuad A ![t,x,y,z] = symmetricForm4
 64294        (A 0 0) (A 1 1) (A 2 2) (A 3 3) (A 0 1) (A 0 2) (A 0 3) (A 1 2) (A 1 3) (A 2 3)
 64295        t x y z := by
 64296    have hs (i j : Fin 4) : A j i=A i j := congrArg (fun C : Tensor4 => C i j) hA
 64297    simp [tensorQuad,Matrix.mulVec,dotProduct,Fin.sum_univ_four,symmetricForm4,
 64298      hs 0 1,hs 0 2,hs 0 3,hs 1 2,hs 1 3,hs 2 3]
 64299    ring
 64300  
 64301  theorem minkowski_tensor_null_rigidity (A : Tensor4) (hA : Aᵀ=A)
 64302      (hc : ∀ v, tensorQuad eta4 v=0 → tensorQuad A v=0) : A=(A 0 0) • eta4 := by
 64303    have h := general_null_cone_rigidity (A 0 0) (A 1 1) (A 2 2) (A 3 3)
 64304      (A 0 1) (A 0 2) (A 0 3) (A 1 2) (A 1 3) (A 2 3) (by
 64305        intro t x y z he
 64306        rw [← tensorQuad_components A hA]
 64307        apply hc
 64308        rw [tensorQuad_eta]
 64309        linarith)
 64310    apply symmetric_tensor_ext hA (by simp [eta4,Matrix.diagonal_transpose])
 64311    intro v
 64312    have hv : v=![v 0,v 1,v 2,v 3] := by ext i; fin_cases i <;> rfl
 64313    rw [hv,tensorQuad_components A hA,h]
 64314    have hs : tensorQuad ((A 0 0) • eta4) ![v 0,v 1,v 2,v 3] =
 64315        (A 0 0)*tensorQuad eta4 ![v 0,v 1,v 2,v 3] := by
 64316      simp [tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 64317    rw [hs,tensorQuad_eta]
 64318  
 64319  theorem congruence_symmetric (D A : Tensor4) (hA : Aᵀ=A) : (Dᵀ*A*D)ᵀ=Dᵀ*A*D := by
 64320    simp only [Matrix.transpose_mul,Matrix.transpose_transpose,hA,Matrix.mul_assoc]
 64321  
 64322  theorem congruence_undo (D E A : Tensor4) (hDE : D*E=1) : Eᵀ*(Dᵀ*A*D)*E=A := by
 64323    calc
 64324      Eᵀ*(Dᵀ*A*D)*E=(D*E)ᵀ*A*(D*E) := by rw [Matrix.transpose_mul]; noncomm_ring
 64325      _ = A := by rw [hDE,Matrix.transpose_one,one_mul,mul_one]
 64326  
 64327  theorem lorentz_tensor_null_rigidity (A g : Tensor4) (hA : Aᵀ=A)
 64328      (hg : LorentzByCongruence g)
 64329      (hc : ∀ v, tensorQuad g v=0 → tensorQuad A v=0) : ∃ c : ℝ, A=c • g := by
 64330    obtain ⟨E,hE,hg⟩ := hg
 64331    let D := E⁻¹
 64332    have hDE : D*E=1 := Matrix.nonsing_inv_mul E hE
 64333    have hED : E*D=1 := Matrix.mul_nonsing_inv E hE
 64334    have hp : ∀ v, tensorQuad eta4 v=0 → tensorQuad (Dᵀ*A*D) v=0 := by
 64335      intro v hv
 64336      rw [tensorQuad_congruence]
 64337      apply hc
 64338      rw [hg,tensorQuad_congruence,Matrix.mulVec_mulVec,hED,Matrix.one_mulVec]
 64339      exact hv
 64340    have hr := minkowski_tensor_null_rigidity (Dᵀ*A*D) (congruence_symmetric D A hA) hp
 64341    refine ⟨(Dᵀ*A*D) 0 0,?_⟩
 64342    have ht := congrArg (fun C : Tensor4 => Eᵀ*C*E) hr
 64343    rw [congruence_undo D E A hDE] at ht
 64344    simpa only [Matrix.mul_smul,Matrix.smul_mul,hg] using ht
 64345  
 64346  #print axioms tensorQuad_single
 64347  #print axioms tensorQuad_single_add
 64348  #print axioms symmetric_tensor_ext
 64349  #print axioms tensorQuad_congruence
 64350  #print axioms tensorQuad_eta
 64351  #print axioms tensorQuad_components
 64352  #print axioms minkowski_tensor_null_rigidity
 64353  #print axioms congruence_symmetric
 64354  #print axioms congruence_undo
 64355  #print axioms lorentz_tensor_null_rigidity
 64356  end
 64357  end ChatgptAudit
 64358  ''',
 64359      "TGLExt/TensorReconstructionControls.lean":
 64360  r'''-- ---------------------------------------------------------------------
 64361  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 64362  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64363  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64364  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64365  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64366  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64367  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64368  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64369  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64370  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64371  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64372  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64373  -- ---------------------------------------------------------------------
 64374  import TGLExt.LorentzMetricField
 64375  
 64376  set_option autoImplicit false
 64377  namespace ChatgptAudit
 64378  open Matrix TGLExt
 64379  noncomputable section
 64380  
 64381  def linearTraceField (x : Coordinate4) : Tensor4 := x 0 • eta4
 64382  
 64383  theorem linear_trace_annihilates_null_cone (x : Coordinate4) (v : SpacetimeVector)
 64384      (hv : tensorQuad eta4 v=0) : tensorQuad (linearTraceField x) v=0 := by
 64385    have he : tensorQuad (linearTraceField x) v=x 0*tensorQuad eta4 v := by
 64386      simp only [linearTraceField,tensorQuad,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
 64387    rw [he,hv,mul_zero]
 64388  
 64389  theorem linear_trace_has_no_constant_coefficient :
 64390      ¬ ∃ c : ℝ, ∀ x : Coordinate4, linearTraceField x=c • eta4 := by
 64391    rintro ⟨c,hc⟩
 64392    have h0 := congrArg (fun A : Tensor4 => A 0 0) (hc 0)
 64393    have h1 := congrArg (fun A : Tensor4 => A 0 0) (hc (Pi.single 0 1))
 64394    norm_num [linearTraceField,eta4,Pi.single_apply] at h0 h1
 64395    linarith
 64396  
 64397  theorem linear_trace_divergence (x : Coordinate4) (j : Fin 4) :
 64398      tensorFieldDivergence (fun _ => eta4) (fun _ _ => 0) linearTraceField x j =
 64399        (Pi.single j (1:ℝ) : Coordinate4) 0 := by
 64400    have hf : DifferentiableAt ℝ (fun y : Coordinate4 => y 0) x :=
 64401      (hasFDerivAt_apply 0 x).differentiableAt
 64402    have hg : ∀ i k : Fin 4, DifferentiableAt ℝ (fun _ : Coordinate4 => eta4 i k) x :=
 64403      fun i k => differentiableAt_const _
 64404    have hm : ∀ i, covariantTensorJet eta4 (tensorFieldJet (fun _ => eta4) x) (fun _ => 0) i=0 := by
 64405      intro i
 64406      ext k l
 64407      simp [covariantTensorJet,tensorFieldJet,coordinatePartial]
 64408    change tensorFieldDivergence (fun _ => eta4) (fun _ _ => 0)
 64409      (fun y => y 0 • eta4) x j = _
 64410    rw [pure_trace_field_divergence (fun _ => eta4) (fun _ => eta4) (fun _ _ => 0)
 64411      (fun y => y 0) x hf hg eta4_mul_self hm j,coordinatePartial,
 64412      (hasFDerivAt_apply 0 x).fderiv]
 64413    rfl
 64414  
 64415  #print axioms linear_trace_annihilates_null_cone
 64416  #print axioms linear_trace_has_no_constant_coefficient
 64417  #print axioms linear_trace_divergence
 64418  end
 64419  end ChatgptAudit
 64420  ''',
 64421      "TGLExt/ContractedBianchi.lean":
 64422  r'''-- ---------------------------------------------------------------------
 64423  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 64424  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64425  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64426  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64427  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64428  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64429  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64430  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64431  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64432  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64433  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64434  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64435  -- ---------------------------------------------------------------------
 64436  import TGLExt.CovariantCurvatureBianchi
 64437  
 64438  set_option autoImplicit false
 64439  set_option maxHeartbeats 2400000
 64440  namespace ChatgptAudit
 64441  open Matrix
 64442  open scoped ContDiff
 64443  noncomputable section
 64444  
 64445  def ricciDerivativeContraction (gInv : Matrix (Fin 4) (Fin 4) ℝ)
 64446      (Q : Fin 4 → Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ) (k b j : Fin 4) : ℝ :=
 64447    ∑ a, ∑ c, gInv a c*Q k c b a j
 64448  
 64449  theorem sum_four_exchange_pairs (f : Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ) :
 64450      (∑ i, ∑ j, ∑ k, ∑ l, f i j k l)=∑ k, ∑ l, ∑ i, ∑ j, f i j k l := by
 64451    let F : (Fin 4 × Fin 4) → (Fin 4 × Fin 4) → ℝ := fun p q => f p.1 p.2 q.1 q.2
 64452    have he : (∑ p : Fin 4 × Fin 4, ∑ q : Fin 4 × Fin 4, F p q)=
 64453        ∑ q : Fin 4 × Fin 4, ∑ p : Fin 4 × Fin 4, F p q := Finset.sum_comm
 64454    simpa only [F,Fintype.sum_prod_type] using he
 64455  
 64456  theorem contracted_bianchi_algebra (gInv : Matrix (Fin 4) (Fin 4) ℝ)
 64457      (Q : Fin 4 → Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ)
 64458      (hfirst : ∀ k a b i j, Q k a b i j= -Q k b a i j)
 64459      (hlast : ∀ k a b i j, Q k a b i j= -Q k a b j i)
 64460      (hcyclic : ∀ a b i j k, Q i a b j k+Q j a b k i+Q k a b i j=0) (j : Fin 4) :
 64461      2*(∑ i, ∑ k, gInv i k*ricciDerivativeContraction gInv Q i k j)=
 64462        ∑ i, ∑ k, gInv i k*ricciDerivativeContraction gInv Q j k i := by
 64463    have hz : (∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*
 64464        (Q i c k a j+Q a c k j i+Q j c k i a))=0 := by
 64465      apply Finset.sum_eq_zero
 64466      intro i hi
 64467      apply Finset.sum_eq_zero
 64468      intro k hk
 64469      apply Finset.sum_eq_zero
 64470      intro a ha
 64471      apply Finset.sum_eq_zero
 64472      intro c hc
 64473      rw [hcyclic c k i a j,mul_zero]
 64474    have ht : (∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q a c k j i)=
 64475        ∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q i c k a j := by
 64476      rw [sum_four_exchange_pairs]
 64477      apply Finset.sum_congr rfl
 64478      intro i hi
 64479      apply Finset.sum_congr rfl
 64480      intro k hk
 64481      apply Finset.sum_congr rfl
 64482      intro a ha
 64483      apply Finset.sum_congr rfl
 64484      intro c hc
 64485      rw [hfirst i k c j a,hlast i c k j a,neg_neg]
 64486      ring
 64487    have hn : (∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q j c k i a)=
 64488        -(∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q j c k a i) := by
 64489      simp only [← Finset.sum_neg_distrib]
 64490      apply Finset.sum_congr rfl
 64491      intro i hi
 64492      apply Finset.sum_congr rfl
 64493      intro k hk
 64494      apply Finset.sum_congr rfl
 64495      intro a ha
 64496      apply Finset.sum_congr rfl
 64497      intro c hc
 64498      rw [hlast j c k i a,mul_neg]
 64499    simp only [mul_add,Finset.sum_add_distrib] at hz
 64500    rw [ht,hn] at hz
 64501    have hL : (∑ i, ∑ k, gInv i k*ricciDerivativeContraction gInv Q i k j)=
 64502        ∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q i c k a j := by
 64503      simp only [ricciDerivativeContraction,Finset.mul_sum,← mul_assoc]
 64504    have hR : (∑ i, ∑ k, gInv i k*ricciDerivativeContraction gInv Q j k i)=
 64505        ∑ i, ∑ k, ∑ a, ∑ c, gInv i k*gInv a c*Q j c k a i := by
 64506      simp only [ricciDerivativeContraction,Finset.mul_sum,← mul_assoc]
 64507    rw [hL,hR]
 64508    linarith
 64509  
 64510  theorem coordinate_ricci_smooth (U : Set Coordinate4) (hU : IsOpen U)
 64511      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma) :
 64512      SmoothMatrixOn U (coordinateRicci Gamma) := by
 64513    have hc : ∀ i j a b, ContDiffOn ℝ ∞ (fun x => coordinateCurvature Gamma x i j a b) U :=
 64514      fun i j => coordinate_curvature_smooth U hU Gamma hG i j
 64515    intro b j
 64516    unfold coordinateRicci
 64517    fun_prop
 64518  
 64519  theorem ricci_derivative_trace (U : Set Coordinate4) (hU : IsOpen U)
 64520      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64521      (x : Coordinate4) (hx : x∈U) (k b j : Fin 4) :
 64522      tensorFieldJet (coordinateRicci Gamma) x k b j=
 64523        ∑ a, tensorFieldJet (fun y => coordinateCurvature Gamma y a j) x k a b := by
 64524    change coordinatePartial (fun y => ∑ a, coordinateCurvature Gamma y a j a b) x k = _
 64525    exact coordinatePartial_sum (fun a y => coordinateCurvature Gamma y a j a b) x
 64526      (fun a => smooth_matrix_differentiableAt U hU _ (coordinate_curvature_smooth U hU Gamma hG a j) x hx a b) k
 64527  
 64528  theorem covariant_ricci_contraction (U : Set Coordinate4) (hU : IsOpen U)
 64529      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64530      (x : Coordinate4) (hx : x∈U) (k b j : Fin 4) :
 64531      (∑ a, covariantCurvatureDerivative Gamma x k a j a b)=
 64532        covariantTensorJet (coordinateRicci Gamma x) (tensorFieldJet (coordinateRicci Gamma) x) (Gamma x) k b j := by
 64533    have hs : (∑ a, ∑ l, Gamma x k a l*coordinateCurvature Gamma x a j l b)=
 64534        ∑ a, ∑ l, Gamma x k l a*coordinateCurvature Gamma x l j a b := Finset.sum_comm
 64535    have hB : (∑ a, ∑ l, coordinateCurvature Gamma x a j a l*Gamma x k l b)=
 64536        ∑ l, Gamma x k l b*(∑ a, coordinateCurvature Gamma x a j a l) := by
 64537      rw [Finset.sum_comm]
 64538      apply Finset.sum_congr rfl
 64539      intro l hl
 64540      rw [Finset.mul_sum]
 64541      apply Finset.sum_congr rfl
 64542      intro a ha
 64543      ring
 64544    have hC : (∑ a, ∑ l, Gamma x k l j*coordinateCurvature Gamma x a l a b)=
 64545        ∑ l, (∑ a, coordinateCurvature Gamma x a l a b)*Gamma x k l j := by
 64546      rw [Finset.sum_comm]
 64547      apply Finset.sum_congr rfl
 64548      intro l hl
 64549      rw [Finset.sum_mul]
 64550      apply Finset.sum_congr rfl
 64551      intro a ha
 64552      ring
 64553    simp only [covariantCurvatureDerivative,exteriorCovariantCurvatureDerivative,
 64554      Matrix.sub_apply,Matrix.add_apply,Matrix.mul_apply,Matrix.sum_apply,Matrix.smul_apply,smul_eq_mul,
 64555      Finset.sum_add_distrib,Finset.sum_sub_distrib,covariantTensorJet,
 64556      ricci_derivative_trace U hU Gamma hG x hx,Matrix.transpose_apply,coordinateRicci]
 64557    rw [hs,hB,hC]
 64558    ring
 64559  
 64560  theorem lower_covariant_ricci_contraction (U : Set Coordinate4) (hU : IsOpen U)
 64561      (g gInv : TensorField4) (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64562      (x : Coordinate4) (hx : x∈U) (hinv : gInv x*g x=1) (k b j : Fin 4) :
 64563      covariantTensorJet (coordinateRicci Gamma x) (tensorFieldJet (coordinateRicci Gamma) x) (Gamma x) k b j=
 64564        ricciDerivativeContraction (gInv x) (lowerCovariantCurvatureDerivative g Gamma x) k b j := by
 64565    rw [← covariant_ricci_contraction U hU Gamma hG x hx k b j]
 64566    unfold ricciDerivativeContraction
 64567    apply Finset.sum_congr rfl
 64568    intro a ha
 64569    change covariantCurvatureDerivative Gamma x k a j a b =
 64570      (gInv x*(g x*covariantCurvatureDerivative Gamma x k a j)) a b
 64571    rw [← Matrix.mul_assoc,hinv,one_mul]
 64572  
 64573  #print axioms sum_four_exchange_pairs
 64574  #print axioms contracted_bianchi_algebra
 64575  #print axioms coordinate_ricci_smooth
 64576  #print axioms ricci_derivative_trace
 64577  #print axioms covariant_ricci_contraction
 64578  #print axioms lower_covariant_ricci_contraction
 64579  end
 64580  end ChatgptAudit
 64581  ''',
 64582      "TGLExt/CoordinateCurvature.lean":
 64583  r'''-- ---------------------------------------------------------------------
 64584  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 64585  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64586  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64587  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64588  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64589  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64590  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64591  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64592  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64593  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64594  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64595  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64596  -- ---------------------------------------------------------------------
 64597  import TGLExt.SmoothMatrixCalculus
 64598  import TGLExt.CurvatureJetAlgebra
 64599  
 64600  set_option autoImplicit false
 64601  set_option maxHeartbeats 1800000
 64602  namespace ChatgptAudit
 64603  open Matrix Filter Topology
 64604  open scoped ContDiff
 64605  noncomputable section
 64606  
 64607  abbrev ConnectionField4 := Coordinate4 → ConnectionMatrix4
 64608  
 64609  def SmoothConnectionOn (U : Set Coordinate4) (Gamma : ConnectionField4) : Prop :=
 64610    ∀ i, SmoothMatrixOn U (fun x => Gamma x i)
 64611  
 64612  def connectionFirstJet (Gamma : ConnectionField4) (x : Coordinate4) : ConnectionDerivative4 :=
 64613    fun i j => tensorFieldJet (fun y => Gamma y j) x i
 64614  
 64615  def connectionSecondJet (Gamma : ConnectionField4) (x : Coordinate4) : ConnectionSecondDerivative4 :=
 64616    fun k i j => tensorFieldJet (fun y => connectionFirstJet Gamma y i j) x k
 64617  
 64618  def coordinateCurvature (Gamma : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
 64619      Matrix (Fin 4) (Fin 4) ℝ := connectionCurvatureJet (Gamma x) (connectionFirstJet Gamma x) i j
 64620  
 64621  def exteriorCovariantCurvatureDerivative (Gamma : ConnectionField4) (x : Coordinate4)
 64622      (k i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 64623    tensorFieldJet (fun y => coordinateCurvature Gamma y i j) x k+
 64624      Gamma x k*coordinateCurvature Gamma x i j-coordinateCurvature Gamma x i j*Gamma x k
 64625  
 64626  theorem coordinate_curvature_antisymmetric (Gamma : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
 64627      coordinateCurvature Gamma x i j= -coordinateCurvature Gamma x j i :=
 64628    curvature_jet_antisymmetric (Gamma x) (connectionFirstJet Gamma x) i j
 64629  
 64630  theorem connection_first_jet_smooth (U : Set Coordinate4) (hU : IsOpen U)
 64631      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma) (i j : Fin 4) :
 64632      SmoothMatrixOn U (fun x => connectionFirstJet Gamma x i j) :=
 64633    tensorFieldJet_smooth U hU (fun x => Gamma x j) (hG j) i
 64634  
 64635  theorem coordinate_curvature_smooth (U : Set Coordinate4) (hU : IsOpen U)
 64636      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma) (i j : Fin 4) :
 64637      SmoothMatrixOn U (fun x => coordinateCurvature Gamma x i j) := by
 64638    exact SmoothMatrixOn.sub U _ _
 64639      (SmoothMatrixOn.add U _ _
 64640        (SmoothMatrixOn.sub U _ _ (connection_first_jet_smooth U hU Gamma hG i j)
 64641          (connection_first_jet_smooth U hU Gamma hG j i))
 64642        (SmoothMatrixOn.mul U _ _ (hG i) (hG j)))
 64643      (SmoothMatrixOn.mul U _ _ (hG j) (hG i))
 64644  
 64645  theorem coordinate_curvature_derivative (U : Set Coordinate4) (hU : IsOpen U)
 64646      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64647      (x : Coordinate4) (hx : x∈U) (k i j : Fin 4) :
 64648      tensorFieldJet (fun y => coordinateCurvature Gamma y i j) x k =
 64649        curvatureDerivativeJet (Gamma x) (connectionFirstJet Gamma x) (connectionSecondJet Gamma x) k i j := by
 64650    have hdiff (A : TensorField4) (hA : SmoothMatrixOn U A) :
 64651        ∀ a b, DifferentiableAt ℝ (fun y => A y a b) x :=
 64652      smooth_matrix_differentiableAt U hU A hA x hx
 64653    have hGi := hdiff _ (hG i)
 64654    have hGj := hdiff _ (hG j)
 64655    have hA := connection_first_jet_smooth U hU Gamma hG i j
 64656    have hB := connection_first_jet_smooth U hU Gamma hG j i
 64657    have hAB := SmoothMatrixOn.sub U _ _ hA hB
 64658    have hC := SmoothMatrixOn.mul U _ _ (hG i) (hG j)
 64659    have hD := SmoothMatrixOn.mul U _ _ (hG j) (hG i)
 64660    have hABC := SmoothMatrixOn.add U _ _ hAB hC
 64661    change tensorFieldJet (fun y =>
 64662      connectionFirstJet Gamma y i j-connectionFirstJet Gamma y j i+
 64663        Gamma y i*Gamma y j-Gamma y j*Gamma y i) x k = _
 64664    rw [tensorFieldJet_sub _ _ x (hdiff _ hABC) (hdiff _ hD),
 64665      tensorFieldJet_add _ _ x (hdiff _ hAB) (hdiff _ hC),
 64666      tensorFieldJet_sub _ _ x (hdiff _ hA) (hdiff _ hB)]
 64667    simp only [Pi.sub_apply,Pi.add_apply,tensorFieldJet_mul _ _ x hGi hGj,
 64668      tensorFieldJet_mul _ _ x hGj hGi,curvatureDerivativeJet,connectionFirstJet,connectionSecondJet]
 64669    abel
 64670  
 64671  theorem coordinate_exterior_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 64672      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64673      (x : Coordinate4) (hx : x∈U) (i j k : Fin 4) :
 64674      exteriorCovariantCurvatureDerivative Gamma x i j k+
 64675      exteriorCovariantCurvatureDerivative Gamma x j k i+
 64676      exteriorCovariantCurvatureDerivative Gamma x k i j=0 := by
 64677    have he (a b c : Fin 4) : exteriorCovariantCurvatureDerivative Gamma x a b c =
 64678        exteriorCurvatureDerivativeJet (Gamma x) (connectionFirstJet Gamma x)
 64679          (connectionSecondJet Gamma x) a b c := by
 64680      rw [exteriorCovariantCurvatureDerivative,coordinate_curvature_derivative U hU Gamma hG x hx]
 64681      rfl
 64682    rw [he,he,he]
 64683    apply exterior_bianchi_jet
 64684    intro a b c
 64685    exact tensorFieldJet_commute U hU (fun y => Gamma y c) (hG c) x hx a b
 64686  
 64687  theorem torsion_free_first_jet (U : Set Coordinate4) (hU : IsOpen U)
 64688      (Gamma : ConnectionField4) (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 64689      (x : Coordinate4) (hx : x∈U) (k i j l : Fin 4) :
 64690      connectionFirstJet Gamma x k i l j=connectionFirstJet Gamma x k j l i := by
 64691    have he : (fun y => Gamma y i l j) =ᶠ[𝓝 x] (fun y => Gamma y j l i) := by
 64692      filter_upwards [hU.mem_nhds hx] with y hy
 64693      exact ht y hy i j l
 64694    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single k 1)) he.fderiv_eq
 64695  
 64696  theorem coordinate_first_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 64697      (Gamma : ConnectionField4) (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 64698      (x : Coordinate4) (hx : x∈U) (i j k a : Fin 4) :
 64699      coordinateCurvature Gamma x i j a k+
 64700      coordinateCurvature Gamma x j k a i+
 64701      coordinateCurvature Gamma x k i a j=0 :=
 64702    first_bianchi_jet (Gamma x) (connectionFirstJet Gamma x) (ht x hx)
 64703      (torsion_free_first_jet U hU Gamma ht x hx) i j k a
 64704  
 64705  #print axioms coordinate_curvature_antisymmetric
 64706  #print axioms connection_first_jet_smooth
 64707  #print axioms coordinate_curvature_smooth
 64708  #print axioms coordinate_curvature_derivative
 64709  #print axioms coordinate_exterior_bianchi
 64710  #print axioms torsion_free_first_jet
 64711  #print axioms coordinate_first_bianchi
 64712  end
 64713  end ChatgptAudit
 64714  ''',
 64715      "TGLExt/CovariantCurvatureBianchi.lean":
 64716  r'''-- ---------------------------------------------------------------------
 64717  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 64718  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64719  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64720  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64721  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64722  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64723  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64724  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64725  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64726  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64727  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64728  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64729  -- ---------------------------------------------------------------------
 64730  import TGLExt.MetricCurvatureSymmetries
 64731  
 64732  set_option autoImplicit false
 64733  set_option maxHeartbeats 2400000
 64734  namespace ChatgptAudit
 64735  open Matrix
 64736  noncomputable section
 64737  
 64738  def covariantCurvatureDerivative (Gamma : ConnectionField4) (x : Coordinate4) (k i j : Fin 4) :
 64739      Matrix (Fin 4) (Fin 4) ℝ :=
 64740    exteriorCovariantCurvatureDerivative Gamma x k i j-
 64741      ∑ l, Gamma x k l i • coordinateCurvature Gamma x l j-
 64742      ∑ l, Gamma x k l j • coordinateCurvature Gamma x i l
 64743  
 64744  def lowerCovariantCurvatureDerivative (g : TensorField4) (Gamma : ConnectionField4)
 64745      (x : Coordinate4) (k a b i j : Fin 4) : ℝ :=
 64746    (g x*covariantCurvatureDerivative Gamma x k i j) a b
 64747  
 64748  theorem tensorFieldJet_neg (A : TensorField4) (x : Coordinate4) (i : Fin 4) :
 64749      tensorFieldJet (fun y => -A y) x i= -tensorFieldJet A x i := by
 64750    ext j k
 64751    simp [tensorFieldJet,coordinatePartial,fderiv_fun_neg]
 64752  
 64753  theorem covariant_tensor_skew (U : Set Coordinate4) (hU : IsOpen U)
 64754      (A : TensorField4) (Gamma : ConnectionField4) (hA : ∀ x∈U, (A x)ᵀ= -A x)
 64755      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 64756      (covariantTensorJet (A x) (tensorFieldJet A x) (Gamma x) i)ᵀ=
 64757        -covariantTensorJet (A x) (tensorFieldJet A x) (Gamma x) i := by
 64758    have heq : Set.EqOn (fun y => (A y)ᵀ) (fun y => -A y) U := by
 64759      intro y hy
 64760      exact hA y hy
 64761    have hj : (tensorFieldJet A x i)ᵀ= -tensorFieldJet A x i := by
 64762      rw [← tensorFieldJet_transpose]
 64763      have he := congrArg (fun J => J i) (tensorFieldJet_congr_on U hU _ _ heq x hx)
 64764      exact he.trans (tensorFieldJet_neg A x i)
 64765    simp only [covariantTensorJet,Matrix.transpose_sub,Matrix.transpose_mul,Matrix.transpose_transpose,
 64766      hj,hA x hx,Matrix.neg_mul,Matrix.mul_neg]
 64767    abel
 64768  
 64769  theorem coordinate_second_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 64770      (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64771      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 64772      (x : Coordinate4) (hx : x∈U) (i j k : Fin 4) :
 64773      covariantCurvatureDerivative Gamma x i j k+covariantCurvatureDerivative Gamma x j k i+
 64774        covariantCurvatureDerivative Gamma x k i j=0 := by
 64775    have hp (l : Fin 4) : Gamma x i l j • coordinateCurvature Gamma x l k+
 64776        Gamma x i l k • coordinateCurvature Gamma x j l+
 64777        Gamma x j l k • coordinateCurvature Gamma x l i+
 64778        Gamma x j l i • coordinateCurvature Gamma x k l+
 64779        Gamma x k l i • coordinateCurvature Gamma x l j+
 64780        Gamma x k l j • coordinateCurvature Gamma x i l=0 := by
 64781      rw [ht x hx i j l,ht x hx i k l,ht x hx j k l,
 64782        coordinate_curvature_antisymmetric Gamma x k l,
 64783        coordinate_curvature_antisymmetric Gamma x l j,
 64784        coordinate_curvature_antisymmetric Gamma x i l]
 64785      simp only [smul_neg]
 64786      abel
 64787    have he : covariantCurvatureDerivative Gamma x i j k+covariantCurvatureDerivative Gamma x j k i+
 64788        covariantCurvatureDerivative Gamma x k i j =
 64789        (exteriorCovariantCurvatureDerivative Gamma x i j k+exteriorCovariantCurvatureDerivative Gamma x j k i+
 64790          exteriorCovariantCurvatureDerivative Gamma x k i j)-
 64791        ∑ l, (Gamma x i l j • coordinateCurvature Gamma x l k+
 64792          Gamma x i l k • coordinateCurvature Gamma x j l+
 64793          Gamma x j l k • coordinateCurvature Gamma x l i+
 64794          Gamma x j l i • coordinateCurvature Gamma x k l+
 64795          Gamma x k l i • coordinateCurvature Gamma x l j+
 64796          Gamma x k l j • coordinateCurvature Gamma x i l) := by
 64797      simp only [covariantCurvatureDerivative,Finset.sum_add_distrib]
 64798      abel
 64799    rw [he,coordinate_exterior_bianchi U hU Gamma hG x hx]
 64800    simp only [hp,Finset.sum_const_zero,sub_zero]
 64801  
 64802  theorem lower_second_bianchi (U : Set Coordinate4) (hU : IsOpen U)
 64803      (g : TensorField4) (Gamma : ConnectionField4) (hG : SmoothConnectionOn U Gamma)
 64804      (ht : ∀ x∈U, ∀ i j l, Gamma x i l j=Gamma x j l i)
 64805      (x : Coordinate4) (hx : x∈U) (a b i j k : Fin 4) :
 64806      lowerCovariantCurvatureDerivative g Gamma x i a b j k+
 64807      lowerCovariantCurvatureDerivative g Gamma x j a b k i+
 64808      lowerCovariantCurvatureDerivative g Gamma x k a b i j=0 := by
 64809    have he := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => (g x*A) a b)
 64810      (coordinate_second_bianchi U hU Gamma hG ht x hx i j k)
 64811    simpa only [Matrix.mul_add,Matrix.add_apply,mul_zero,Matrix.zero_apply,lowerCovariantCurvatureDerivative] using he
 64812  
 64813  theorem lower_exterior_derivative_formula (U : Set Coordinate4) (hU : IsOpen U)
 64814      (g : TensorField4) (Gamma : ConnectionField4)
 64815      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 64816      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U) (k i j : Fin 4) :
 64817      covariantTensorJet (g x*coordinateCurvature Gamma x i j)
 64818        (tensorFieldJet (fun y => g y*coordinateCurvature Gamma y i j) x) (Gamma x) k =
 64819          g x*exteriorCovariantCurvatureDerivative Gamma x k i j := by
 64820    rw [covariantTensorJet,tensorFieldJet_mul _ _ x
 64821      (smooth_matrix_differentiableAt U hU g hg x hx)
 64822      (smooth_matrix_differentiableAt U hU _ (coordinate_curvature_smooth U hU Gamma hG i j) x hx),
 64823      metric_compatibility_formula U g Gamma hm x hx k]
 64824    unfold exteriorCovariantCurvatureDerivative
 64825    noncomm_ring
 64826  
 64827  theorem lower_covariant_derivative_formula (U : Set Coordinate4) (hU : IsOpen U)
 64828      (g : TensorField4) (Gamma : ConnectionField4)
 64829      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 64830      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U) (k i j : Fin 4) :
 64831      g x*covariantCurvatureDerivative Gamma x k i j =
 64832        covariantTensorJet (g x*coordinateCurvature Gamma x i j)
 64833          (tensorFieldJet (fun y => g y*coordinateCurvature Gamma y i j) x) (Gamma x) k-
 64834        ∑ l, Gamma x k l i • (g x*coordinateCurvature Gamma x l j)-
 64835        ∑ l, Gamma x k l j • (g x*coordinateCurvature Gamma x i l) := by
 64836    rw [lower_exterior_derivative_formula U hU g Gamma hg hG hm x hx]
 64837    simp only [covariantCurvatureDerivative,Matrix.mul_sub,Matrix.mul_sum,Matrix.mul_smul]
 64838  
 64839  theorem lower_covariant_first_skew (U : Set Coordinate4) (hU : IsOpen U)
 64840      (g : TensorField4) (Gamma : ConnectionField4)
 64841      (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 64842      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ x∈U, (g x)ᵀ=g x)
 64843      (x : Coordinate4) (hx : x∈U) (k a b i j : Fin 4) :
 64844      lowerCovariantCurvatureDerivative g Gamma x k a b i j=
 64845        -lowerCovariantCurvatureDerivative g Gamma x k b a i j := by
 64846    have hs (i j : Fin 4) : ∀ y∈U, (g y*coordinateCurvature Gamma y i j)ᵀ=
 64847        -(g y*coordinateCurvature Gamma y i j) := by
 64848      intro y hy
 64849      rw [Matrix.transpose_mul,hgs y hy]
 64850      exact eq_neg_of_add_eq_zero_left (coordinate_curvature_metric_skew U hU g Gamma hg hG hm y hy i j)
 64851    have he : (g x*covariantCurvatureDerivative Gamma x k i j)ᵀ=
 64852        -(g x*covariantCurvatureDerivative Gamma x k i j) := by
 64853      rw [lower_covariant_derivative_formula U hU g Gamma hg hG hm x hx k i j]
 64854      simp only [Matrix.transpose_sub,Matrix.transpose_sum,Matrix.transpose_smul,
 64855        covariant_tensor_skew U hU _ Gamma (hs i j) x hx k,hs _ _ x hx,smul_neg,
 64856        Finset.sum_neg_distrib]
 64857      abel
 64858    exact congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A b a) he
 64859  
 64860  theorem exterior_derivative_last_skew (Gamma : ConnectionField4) (x : Coordinate4) (k i j : Fin 4) :
 64861      exteriorCovariantCurvatureDerivative Gamma x k i j=
 64862        -exteriorCovariantCurvatureDerivative Gamma x k j i := by
 64863    have heq : (fun y => coordinateCurvature Gamma y i j)=(fun y => -coordinateCurvature Gamma y j i) := by
 64864      funext y
 64865      exact coordinate_curvature_antisymmetric Gamma y i j
 64866    have hd : tensorFieldJet (fun y => coordinateCurvature Gamma y i j) x k=
 64867        -tensorFieldJet (fun y => coordinateCurvature Gamma y j i) x k := by
 64868      rw [heq,tensorFieldJet_neg]
 64869    simp only [exteriorCovariantCurvatureDerivative,hd,coordinate_curvature_antisymmetric Gamma x i j,
 64870      Matrix.mul_neg,Matrix.neg_mul]
 64871    abel
 64872  
 64873  theorem covariant_derivative_last_skew (Gamma : ConnectionField4) (x : Coordinate4) (k i j : Fin 4) :
 64874      covariantCurvatureDerivative Gamma x k i j= -covariantCurvatureDerivative Gamma x k j i := by
 64875    have h1 : (∑ l, Gamma x k l i • coordinateCurvature Gamma x l j)=
 64876        -(∑ l, Gamma x k l i • coordinateCurvature Gamma x j l) := by
 64877      rw [← Finset.sum_neg_distrib]
 64878      apply Finset.sum_congr rfl
 64879      intro l hl
 64880      rw [coordinate_curvature_antisymmetric Gamma x l j,smul_neg]
 64881    have h2 : (∑ l, Gamma x k l j • coordinateCurvature Gamma x i l)=
 64882        -(∑ l, Gamma x k l j • coordinateCurvature Gamma x l i) := by
 64883      rw [← Finset.sum_neg_distrib]
 64884      apply Finset.sum_congr rfl
 64885      intro l hl
 64886      rw [coordinate_curvature_antisymmetric Gamma x i l,smul_neg]
 64887    rw [covariantCurvatureDerivative,covariantCurvatureDerivative,exterior_derivative_last_skew Gamma x k i j,h1,h2]
 64888    abel
 64889  
 64890  theorem lower_covariant_last_skew (g : TensorField4) (Gamma : ConnectionField4)
 64891      (x : Coordinate4) (k a b i j : Fin 4) :
 64892      lowerCovariantCurvatureDerivative g Gamma x k a b i j=
 64893        -lowerCovariantCurvatureDerivative g Gamma x k a b j i := by
 64894    unfold lowerCovariantCurvatureDerivative
 64895    rw [covariant_derivative_last_skew Gamma x k i j,Matrix.mul_neg]
 64896    rfl
 64897  
 64898  #print axioms tensorFieldJet_neg
 64899  #print axioms covariant_tensor_skew
 64900  #print axioms coordinate_second_bianchi
 64901  #print axioms lower_second_bianchi
 64902  #print axioms lower_exterior_derivative_formula
 64903  #print axioms lower_covariant_derivative_formula
 64904  #print axioms lower_covariant_first_skew
 64905  #print axioms exterior_derivative_last_skew
 64906  #print axioms covariant_derivative_last_skew
 64907  #print axioms lower_covariant_last_skew
 64908  end
 64909  end ChatgptAudit
 64910  ''',
 64911      "TGLExt/CurvatureControls.lean":
 64912  r'''-- ---------------------------------------------------------------------
 64913  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 64914  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 64915  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 64916  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 64917  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 64918  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 64919  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 64920  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 64921  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 64922  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 64923  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 64924  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 64925  -- ---------------------------------------------------------------------
 64926  import TGLExt.GeometricEinsteinReconstruction
 64927  
 64928  set_option autoImplicit false
 64929  set_option maxHeartbeats 3600000
 64930  set_option maxRecDepth 4096
 64931  namespace ChatgptAudit
 64932  open Matrix TGLExt
 64933  noncomputable section
 64934  
 64935  def controlConformalFactor (x : Coordinate4) : ℝ := Real.exp (2*x 0)
 64936  def controlConformalMetric (x : Coordinate4) : Tensor4 := controlConformalFactor x • eta4
 64937  def controlConformalInverse (x : Coordinate4) : Tensor4 := (controlConformalFactor x)⁻¹ • eta4
 64938  def controlConformalConnection (_x : Coordinate4) : ConnectionMatrix4 :=
 64939    fun i a b => if i=0 then (if a=b then 1 else 0)
 64940      else if (a=0 ∧ b=i) ∨ (a=i ∧ b=0) then 1 else 0
 64941  
 64942  theorem control_factor_partial (x : Coordinate4) (i : Fin 4) :
 64943      coordinatePartial controlConformalFactor x i=
 64944        2*controlConformalFactor x*(Pi.single i (1:ℝ) : Coordinate4) 0 := by
 64945    have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul (2:ℝ)).exp
 64946    unfold coordinatePartial controlConformalFactor
 64947    rw [hf.fderiv]
 64948    simp only [_root_.smul_apply,smul_eq_mul,ContinuousLinearMap.proj_apply]
 64949    ring
 64950  
 64951  theorem control_conformal_metric_jet (x : Coordinate4) (i : Fin 4) :
 64952      tensorFieldJet controlConformalMetric x i=
 64953        (2*controlConformalFactor x*(Pi.single i (1:ℝ) : Coordinate4) 0) • eta4 := by
 64954    have hf : DifferentiableAt ℝ controlConformalFactor x :=
 64955      (((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul (2:ℝ)).exp).differentiableAt
 64956    have hz : tensorFieldJet (fun _ => eta4) x i=0 := by
 64957      ext a b
 64958      simp [tensorFieldJet,coordinatePartial]
 64959    change tensorFieldJet (fun y => controlConformalFactor y • eta4) x i = _
 64960    rw [tensorFieldJet_smul controlConformalFactor (fun _ => eta4) x hf
 64961      (fun a b => differentiableAt_const (eta4 a b))]
 64962    change coordinatePartial controlConformalFactor x i • eta4+
 64963      controlConformalFactor x • tensorFieldJet (fun _ => eta4) x i = _
 64964    rw [hz,smul_zero,add_zero,control_factor_partial]
 64965  
 64966  theorem control_conformal_levi_civita (x : Coordinate4) :
 64967      leviCivitaField controlConformalMetric controlConformalInverse x=controlConformalConnection x := by
 64968    have hf : controlConformalFactor x≠0 := Real.exp_ne_zero _
 64969    funext i
 64970    ext a b
 64971    simp only [leviCivitaField,leviCivitaJet,Matrix.mul_apply,lowerChristoffelJet,control_conformal_metric_jet]
 64972    fin_cases i <;> fin_cases a <;> fin_cases b <;>
 64973      norm_num [controlConformalInverse,controlConformalConnection,eta4,
 64974        Fin.sum_univ_four,Pi.single_apply,Matrix.diagonal_apply] <;>
 64975      field_simp [hf]
 64976  
 64977  theorem control_conformal_curvature_nonzero (x : Coordinate4) :
 64978      coordinateCurvature (leviCivitaField controlConformalMetric controlConformalInverse) x 1 2 1 2=1 := by
 64979    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection := by
 64980      funext y
 64981      exact control_conformal_levi_civita y
 64982    rw [he]
 64983    norm_num [coordinateCurvature,connectionCurvatureJet,connectionFirstJet,tensorFieldJet,coordinatePartial,
 64984      controlConformalConnection,Matrix.mul_apply,Fin.sum_univ_four,Fin.isValue,
 64985        show (0 : Fin 4) ≠ 1 from by decide,
 64986        show (0 : Fin 4) ≠ 2 from by decide,
 64987        show (0 : Fin 4) ≠ 3 from by decide,
 64988        show (1 : Fin 4) ≠ 0 from by decide,
 64989        show (1 : Fin 4) ≠ 2 from by decide,
 64990        show (1 : Fin 4) ≠ 3 from by decide,
 64991        show (2 : Fin 4) ≠ 0 from by decide,
 64992        show (2 : Fin 4) ≠ 1 from by decide,
 64993        show (2 : Fin 4) ≠ 3 from by decide,
 64994        show (3 : Fin 4) ≠ 0 from by decide,
 64995        show (3 : Fin 4) ≠ 1 from by decide,
 64996        show (3 : Fin 4) ≠ 2 from by decide]
 64997  
 64998  theorem control_conformal_ricci (x : Coordinate4) :
 64999      coordinateRicci (leviCivitaField controlConformalMetric controlConformalInverse) x=
 65000        Matrix.diagonal ![0,2,2,2] := by
 65001    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection := by
 65002      funext y
 65003      exact control_conformal_levi_civita y
 65004    rw [he]
 65005    ext a b
 65006    fin_cases a <;> fin_cases b <;>
 65007      norm_num [coordinateRicci,coordinateCurvature,connectionCurvatureJet,connectionFirstJet,
 65008        tensorFieldJet,coordinatePartial,controlConformalConnection,Matrix.mul_apply,
 65009        Fin.sum_univ_four,Matrix.diagonal_apply,Fin.isValue,Matrix.cons_val_zero,Matrix.cons_val_one,
 65010        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.head_cons,Matrix.vecHead,Matrix.vecTail,
 65011        show (0 : Fin 4) ≠ 1 from by decide,
 65012        show (0 : Fin 4) ≠ 2 from by decide,
 65013        show (0 : Fin 4) ≠ 3 from by decide,
 65014        show (1 : Fin 4) ≠ 0 from by decide,
 65015        show (1 : Fin 4) ≠ 2 from by decide,
 65016        show (1 : Fin 4) ≠ 3 from by decide,
 65017        show (2 : Fin 4) ≠ 0 from by decide,
 65018        show (2 : Fin 4) ≠ 1 from by decide,
 65019        show (2 : Fin 4) ≠ 3 from by decide,
 65020        show (3 : Fin 4) ≠ 0 from by decide,
 65021        show (3 : Fin 4) ≠ 1 from by decide,
 65022        show (3 : Fin 4) ≠ 2 from by decide] <;>
 65023      norm_num [Fin.ext_iff]
 65024  
 65025  theorem control_conformal_einstein (x : Coordinate4) :
 65026      geometricEinsteinTensor controlConformalMetric controlConformalInverse
 65027        (leviCivitaField controlConformalMetric controlConformalInverse) x=Matrix.diagonal ![3,-1,-1,-1] := by
 65028    have hf : controlConformalFactor x≠0 := Real.exp_ne_zero _
 65029    have he : leviCivitaField controlConformalMetric controlConformalInverse=controlConformalConnection := by
 65030      funext y
 65031      exact control_conformal_levi_civita y
 65032    simp only [geometricEinsteinTensor,coordinateScalarCurvature,control_conformal_ricci]
 65033    ext a b
 65034    fin_cases a <;> fin_cases b <;>
 65035      norm_num [controlConformalMetric,controlConformalInverse,eta4,Fin.sum_univ_four,
 65036        Matrix.diagonal_apply,Fin.isValue,Matrix.cons_val_zero,Matrix.cons_val_one,
 65037        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.head_cons,Matrix.vecHead,Matrix.vecTail] <;>
 65038      field_simp [hf] <;> norm_num
 65039  
 65040  theorem control_conformal_not_pure_trace (x : Coordinate4) :
 65041      ¬ ∃ c : ℝ, geometricEinsteinTensor controlConformalMetric controlConformalInverse
 65042        (leviCivitaField controlConformalMetric controlConformalInverse) x=c • controlConformalMetric x := by
 65043    rintro ⟨c,hc⟩
 65044    rw [control_conformal_einstein] at hc
 65045    have h0 := congrArg (fun A : Tensor4 => A 0 0) hc
 65046    have h1 := congrArg (fun A : Tensor4 => A 1 1) hc
 65047    norm_num [controlConformalMetric,eta4] at h0 h1
 65048    nlinarith
 65049  
 65050  #print axioms control_factor_partial
 65051  #print axioms control_conformal_metric_jet
 65052  #print axioms control_conformal_levi_civita
 65053  #print axioms control_conformal_curvature_nonzero
 65054  #print axioms control_conformal_ricci
 65055  #print axioms control_conformal_einstein
 65056  #print axioms control_conformal_not_pure_trace
 65057  end
 65058  end ChatgptAudit
 65059  ''',
 65060      "TGLExt/CurvatureJetAlgebra.lean":
 65061  r'''-- ---------------------------------------------------------------------
 65062  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 65063  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65064  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65065  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65066  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65067  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65068  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65069  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65070  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65071  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65072  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65073  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65074  -- ---------------------------------------------------------------------
 65075  import TGLExt.MetricCompatibleJet
 65076  
 65077  set_option autoImplicit false
 65078  set_option maxHeartbeats 1800000
 65079  namespace ChatgptAudit
 65080  open Matrix
 65081  noncomputable section
 65082  
 65083  abbrev ConnectionMatrix4 := Fin 4 → Matrix (Fin 4) (Fin 4) ℝ
 65084  abbrev ConnectionDerivative4 := Fin 4 → ConnectionMatrix4
 65085  abbrev ConnectionSecondDerivative4 := Fin 4 → ConnectionDerivative4
 65086  
 65087  def connectionCurvatureJet (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65088      (i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 65089    dGamma i j-dGamma j i+Gamma i*Gamma j-Gamma j*Gamma i
 65090  
 65091  def curvatureDerivativeJet (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65092      (ddGamma : ConnectionSecondDerivative4) (k i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 65093    ddGamma k i j-ddGamma k j i+dGamma k i*Gamma j+Gamma i*dGamma k j-
 65094      dGamma k j*Gamma i-Gamma j*dGamma k i
 65095  
 65096  def exteriorCurvatureDerivativeJet (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65097      (ddGamma : ConnectionSecondDerivative4) (k i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 65098    curvatureDerivativeJet Gamma dGamma ddGamma k i j+
 65099      Gamma k*connectionCurvatureJet Gamma dGamma i j-
 65100      connectionCurvatureJet Gamma dGamma i j*Gamma k
 65101  
 65102  theorem curvature_jet_antisymmetric (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65103      (i j : Fin 4) : connectionCurvatureJet Gamma dGamma i j = -connectionCurvatureJet Gamma dGamma j i := by
 65104    unfold connectionCurvatureJet
 65105    abel
 65106  
 65107  theorem exterior_bianchi_jet (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65108      (ddGamma : ConnectionSecondDerivative4) (hs : ∀ i j k, ddGamma i j k=ddGamma j i k)
 65109      (i j k : Fin 4) :
 65110      exteriorCurvatureDerivativeJet Gamma dGamma ddGamma i j k+
 65111      exteriorCurvatureDerivativeJet Gamma dGamma ddGamma j k i+
 65112      exteriorCurvatureDerivativeJet Gamma dGamma ddGamma k i j=0 := by
 65113    simp only [exteriorCurvatureDerivativeJet,curvatureDerivativeJet,connectionCurvatureJet]
 65114    rw [hs i j k,hs i k j,hs j k i]
 65115    noncomm_ring
 65116  
 65117  theorem first_bianchi_jet (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65118      (ht : ∀ i j l, Gamma i l j=Gamma j l i)
 65119      (hdt : ∀ k i j l, dGamma k i l j=dGamma k j l i) (i j k a : Fin 4) :
 65120      connectionCurvatureJet Gamma dGamma i j a k+
 65121      connectionCurvatureJet Gamma dGamma j k a i+
 65122      connectionCurvatureJet Gamma dGamma k i a j=0 := by
 65123    have hd : dGamma i j a k-dGamma j i a k+dGamma j k a i-dGamma k j a i+
 65124        dGamma k i a j-dGamma i k a j=0 := by
 65125      rw [hdt i j k a,hdt j i k a,hdt k j i a]
 65126      abel
 65127    have hp (l : Fin 4) : Gamma i a l*Gamma j l k-Gamma j a l*Gamma i l k+
 65128        Gamma j a l*Gamma k l i-Gamma k a l*Gamma j l i+
 65129        Gamma k a l*Gamma i l j-Gamma i a l*Gamma k l j=0 := by
 65130      rw [ht j k l,ht i k l,ht j i l]
 65131      ring
 65132    have hs : (∑ l : Fin 4, (Gamma i a l*Gamma j l k-Gamma j a l*Gamma i l k+
 65133        Gamma j a l*Gamma k l i-Gamma k a l*Gamma j l i+
 65134        Gamma k a l*Gamma i l j-Gamma i a l*Gamma k l j))=0 := by
 65135      simp only [hp,Finset.sum_const_zero]
 65136    simp only [Finset.sum_add_distrib,Finset.sum_sub_distrib] at hs
 65137    simp only [connectionCurvatureJet,Matrix.sub_apply,Matrix.add_apply,Matrix.mul_apply]
 65138    linarith
 65139  
 65140  theorem curvature_jet_metric_skew
 65141      (g : Matrix (Fin 4) (Fin 4) ℝ) (dg : ConnectionMatrix4)
 65142      (ddg : ConnectionDerivative4) (Gamma : ConnectionMatrix4) (dGamma : ConnectionDerivative4)
 65143      (hm : ∀ i, dg i=(Gamma i)ᵀ*g+g*Gamma i)
 65144      (hdm : ∀ k i, ddg k i=(dGamma k i)ᵀ*g+(Gamma i)ᵀ*dg k+dg k*Gamma i+g*dGamma k i)
 65145      (hdd : ∀ i j, ddg i j=ddg j i) (i j : Fin 4) :
 65146      (connectionCurvatureJet Gamma dGamma i j)ᵀ*g+g*connectionCurvatureJet Gamma dGamma i j=0 := by
 65147    have he := (hdm i j).symm.trans ((hdd i j).trans (hdm j i))
 65148    rw [hm i,hm j] at he
 65149    calc
 65150      (connectionCurvatureJet Gamma dGamma i j)ᵀ*g+g*connectionCurvatureJet Gamma dGamma i j =
 65151        ((dGamma i j)ᵀ*g+(Gamma j)ᵀ*((Gamma i)ᵀ*g+g*Gamma i)+
 65152          ((Gamma i)ᵀ*g+g*Gamma i)*Gamma j+g*dGamma i j)-
 65153        ((dGamma j i)ᵀ*g+(Gamma i)ᵀ*((Gamma j)ᵀ*g+g*Gamma j)+
 65154          ((Gamma j)ᵀ*g+g*Gamma j)*Gamma i+g*dGamma j i) := by
 65155            simp only [connectionCurvatureJet,Matrix.transpose_sub,Matrix.transpose_add,Matrix.transpose_mul]
 65156            noncomm_ring
 65157      _ = 0 := sub_eq_zero.mpr he
 65158  
 65159  theorem curvature_pair_symmetry_from_identities (R : Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ)
 65160      (hfirst : ∀ a b c d, R a b c d= -R b a c d)
 65161      (hlast : ∀ a b c d, R a b c d= -R a b d c)
 65162      (hcyclic : ∀ a b c d, R a b c d+R a c d b+R a d b c=0)
 65163      (a b c d : Fin 4) : R a b c d=R c d a b := by
 65164    linarith only [hcyclic a b c d,hcyclic b a c d,hcyclic c d a b,hcyclic d c a b,
 65165      hfirst b a c d,hfirst c a b d,hfirst c b d a,hfirst d c a b,hfirst d a b c,hfirst d b c a,
 65166      hlast a c d b,hlast b c d a,hlast b d c a]
 65167  
 65168  #print axioms curvature_jet_antisymmetric
 65169  #print axioms exterior_bianchi_jet
 65170  #print axioms first_bianchi_jet
 65171  #print axioms curvature_jet_metric_skew
 65172  #print axioms curvature_pair_symmetry_from_identities
 65173  end
 65174  end ChatgptAudit
 65175  ''',
 65176      "TGLExt/GeometricEinsteinReconstruction.lean":
 65177  r'''-- ---------------------------------------------------------------------
 65178  -- PEDRA DA BANCADA CHATGPT — ENTREGA_009 (05-06/09/2026), transposta em 06/09/2026
 65179  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 65180  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 65181  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 65182  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 65183  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 65184  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 65185  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 65186  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 65187  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 65188  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 65189  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 65190  -- ---------------------------------------------------------------------
 65191  import TGLExt.ContractedBianchi
 65192  import TGLExt.GeneralTensorReconstruction
 65193  
 65194  set_option autoImplicit false
 65195  set_option maxHeartbeats 2400000
 65196  namespace ChatgptAudit
 65197  open Matrix Filter Topology
 65198  open scoped ContDiff
 65199  noncomputable section
 65200  
 65201  theorem inverse_metric_derivative (U : Set Coordinate4) (hU : IsOpen U)
 65202      (g gInv : TensorField4) (Gamma : ConnectionField4)
 65203      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 65204      (hm : MetricCompatibleOn U g Gamma)
 65205      (hl : ∀ x∈U, gInv x*g x=1) (hr : ∀ x∈U, g x*gInv x=1)
 65206      (x : Coordinate4) (hx : x∈U) (k : Fin 4) :
 65207      tensorFieldJet gInv x k= -Gamma x k*gInv x-gInv x*(Gamma x k)ᵀ := by
 65208    have heq : Set.EqOn (fun y => gInv y*g y) (fun _ => 1) U := by
 65209      intro y hy
 65210      exact hl y hy
 65211    have he := congrArg (fun J => J k) (tensorFieldJet_congr_on U hU _ _ heq x hx)
 65212    rw [tensorFieldJet_mul _ _ x (smooth_matrix_differentiableAt U hU gInv hgi x hx)
 65213      (smooth_matrix_differentiableAt U hU g hg x hx)] at he
 65214    have hz : tensorFieldJet (fun _ => (1 : Matrix (Fin 4) (Fin 4) ℝ)) x k=0 := by
 65215      ext a b
 65216      simp [tensorFieldJet,coordinatePartial]
 65217    rw [hz,metric_compatibility_formula U g Gamma hm x hx k] at he
 65218    have he' := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A*gInv x) he
 65219    have hre : (tensorFieldJet gInv x k*g x+gInv x*((Gamma x k)ᵀ*g x+g x*Gamma x k))*gInv x =
 65220        tensorFieldJet gInv x k+gInv x*(Gamma x k)ᵀ+Gamma x k*gInv x := by
 65221      calc
 65222        _ = tensorFieldJet gInv x k*(g x*gInv x)+
 65223            (gInv x*(Gamma x k)ᵀ)*(g x*gInv x)+(gInv x*g x)*Gamma x k*gInv x := by noncomm_ring
 65224        _ = _ := by rw [hl x hx,hr x hx,mul_one,mul_one,one_mul]
 65225    rw [hre,zero_mul] at he'
 65226    apply sub_eq_zero.mp
 65227    calc
 65228      tensorFieldJet gInv x k-(-Gamma x k*gInv x-gInv x*(Gamma x k)ᵀ) =
 65229          tensorFieldJet gInv x k+gInv x*(Gamma x k)ᵀ+Gamma x k*gInv x := by rw [neg_mul]; abel
 65230      _ = 0 := he'
 65231  
````
