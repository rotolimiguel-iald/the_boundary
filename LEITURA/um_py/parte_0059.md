<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 59 de 542 · reading edition, part 59 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 74.519 a 75.847 do um.py; bytes [4199449, 4270133) da fonte (o original exato desta faixa: `curl -L -r 4199449-4270132 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0058.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0060.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0059.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 74519  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74520  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74521  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74522  -- ---------------------------------------------------------------------
 74523  import TGLExt.MicroscopicClausiusBridge
 74524  
 74525  set_option autoImplicit false
 74526  set_option maxHeartbeats 8000000
 74527  namespace ChatgptAudit.Micro021
 74528  open Matrix Filter Topology Set ChatgptAudit.Flow019 ChatgptAudit.Flow020
 74529  open scoped ContDiff Matrix.Norms.Elementwise
 74530  noncomputable section
 74531  
 74532  structure QuadraticScreenMatching (ι : Type) [Fintype ι]
 74533      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x v : Coordinate4}
 74534      (P : EquilibriumScreenData U g Gamma x v) (T : TensorField4) (rate eta : ℝ)
 74535      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 74536      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U) where
 74537    reference : ι → ℝ
 74538    response : ι → ℝ
 74539    positive : ∀ i, 0<reference i
 74540    normalized : ∑ i, reference i=1
 74541    trace_response : ∑ i, response i=0
 74542    heat_matching : Tendsto (fun t => microscopicHeatError
 74543        (quadraticStateCurve reference response normalized trace_response) rate
 74544        (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0)
 74545    area_matching : Tendsto (fun t => microscopicAreaError
 74546        (quadraticStateCurve reference response normalized trace_response) eta
 74547        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)
 74548  
 74549  theorem matching_produces_clausius {ι : Type} [Fintype ι]
 74550      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x v : Coordinate4}
 74551      (P : EquilibriumScreenData U g Gamma x v) (T : TensorField4) (rate eta : ℝ)
 74552      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 74553      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74554      (M : QuadraticScreenMatching ι P T rate eta hU hg hT) :
 74555      Tendsto (fun t => horizonBalancePrimitive rate eta
 74556        (inducedArea g P.curve P.screen.vectors) (constructedHeat P T rate hU hg hT) t/t^2)
 74557        (𝓝[<] 0) (𝓝 0) :=
 74558    quadratic_matching_gives_clausius M.reference M.response M.normalized M.trace_response M.positive
 74559      rate eta _ _ M.heat_matching M.area_matching
 74560  
 74561  theorem einstein_from_quadratic_microscopic_matching (ι : Type) [Fintype ι]
 74562      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 74563      (A B T : TensorField4) (rate eta : ℝ) (hrate : rate≠0) (heta : eta≠0)
 74564      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 74565      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 74566      (hT : ∀ a b, DifferentiableOn ℝ (fun y => T y a b) U)
 74567      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 74568      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField B)
 74569        (frameLeviCivita A B) T x j=0)
 74570      (hmatch : ∀ x (hx : x∈U) v (hv : v≠0) (hn : tensorQuad (frameMetricField A x) v=0),
 74571        Nonempty (QuadraticScreenMatching ι
 74572          (localEquilibriumScreen U hU A B hAB hBA hA hB x v hx hv hn)
 74573          T rate eta hU (frame_metric_smooth U A hA) hT)) :
 74574      ∃ cosmological : ℝ, ∀ x∈U,
 74575        frameEinsteinTensor A B x+cosmological • frameMetricField A x=(2*Real.pi/eta) • T x := by
 74576    apply einstein_from_constructed_clausius U hU A B hAB hBA hA hB T hT rate eta
 74577      hconn hrate heta hsT hdT
 74578    intro x hx v hv hn
 74579    obtain ⟨M⟩ := hmatch x hx v hv hn
 74580    exact matching_produces_clausius
 74581      (localEquilibriumScreen U hU A B hAB hBA hA hB x v hx hv hn)
 74582      T rate eta hU (frame_metric_smooth U A hA) hT M
 74583  
 74584  #print axioms matching_produces_clausius
 74585  #print axioms einstein_from_quadratic_microscopic_matching
 74586  end
 74587  end ChatgptAudit.Micro021
 74588  ''',
 74589      "TGLExt/QuadraticStateResponse.lean":
 74590  r'''-- ---------------------------------------------------------------------
 74591  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74592  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74593  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74594  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74595  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74596  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74597  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74598  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74599  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74600  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74601  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74602  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74603  -- ---------------------------------------------------------------------
 74604  import TGLExt.RelativeEntropyFisherLimit
 74605  
 74606  set_option autoImplicit false
 74607  set_option maxHeartbeats 6000000
 74608  namespace ChatgptAudit.Micro021
 74609  open Matrix Filter Topology Set
 74610  noncomputable section
 74611  variable {ι : Type} [Fintype ι]
 74612  
 74613  def affineStateCurve (p q : ι → ℝ) (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) :
 74614      DiagonalStateCurve p where
 74615    weights := fun t i => p i+t*q i
 74616    tangent := fun _ => q
 74617    at_zero := by intro i; simp
 74618    trace_one := by
 74619      intro t
 74620      simp only [Finset.sum_add_distrib,←Finset.mul_sum,hq,mul_zero,add_zero,hs]
 74621    derivative_zero := by
 74622      intro i
 74623      simpa using ((hasDerivAt_id (0:ℝ)).mul_const (q i)).const_add (p i)
 74624    derivative_past := by
 74625      filter_upwards [] with t
 74626      intro i
 74627      simpa using ((hasDerivAt_id t).mul_const (q i)).const_add (p i)
 74628    tangent_continuous := fun _ => continuousAt_const
 74629  
 74630  def quadraticStateCurve (p q : ι → ℝ) (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) :
 74631      DiagonalStateCurve p where
 74632    weights := fun t i => p i+t^2*q i
 74633    tangent := fun t i => 2*t*q i
 74634    at_zero := by intro i; simp
 74635    trace_one := by
 74636      intro t
 74637      simp only [Finset.sum_add_distrib,←Finset.mul_sum,hq,mul_zero,add_zero,hs]
 74638    derivative_zero := by
 74639      intro i
 74640      simpa using (((hasDerivAt_id (0:ℝ)).pow 2).mul_const (q i)).const_add (p i)
 74641    derivative_past := by
 74642      filter_upwards [] with t
 74643      intro i
 74644      simpa using (((hasDerivAt_id t).pow 2).mul_const (q i)).const_add (p i)
 74645    tangent_continuous := by
 74646      intro i
 74647      fun_prop
 74648  
 74649  theorem modular_increment_affine (p q : ι → ℝ) (t : ℝ) :
 74650      modularIncrement p (fun i => p i+t*q i)=t*(∑ i, q i*(-Real.log (p i))) := by
 74651    unfold modularIncrement
 74652    rw [Finset.mul_sum]
 74653    apply Finset.sum_congr rfl
 74654    intro i _
 74655    ring
 74656  
 74657  theorem modular_increment_quadratic (p q : ι → ℝ) (t : ℝ) :
 74658      modularIncrement p (fun i => p i+t^2*q i)=t^2*(∑ i, q i*(-Real.log (p i))) :=
 74659    modular_increment_affine p q (t^2)
 74660  
 74661  theorem affine_relative_entropy_quadratic_limit (p q : ι → ℝ)
 74662      (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) (hp : ∀ i, 0<p i) :
 74663      Tendsto (fun t => diagonalRelativeEntropy ((affineStateCurve p q hs hq).weights t) p/t^2)
 74664        (𝓝[<] 0) (𝓝 (diagonalFisher p q/2)) :=
 74665    relative_entropy_curve_quadratic_limit (affineStateCurve p q hs hq) hp
 74666  
 74667  theorem quadratic_relative_entropy_zero (p q : ι → ℝ)
 74668      (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) (hp : ∀ i, 0<p i) :
 74669      Tendsto (fun t => diagonalRelativeEntropy ((quadraticStateCurve p q hs hq).weights t) p/t^2)
 74670        (𝓝[<] 0) (𝓝 0) := by
 74671    apply (relative_entropy_quadratic_zero_iff (quadraticStateCurve p q hs hq) hp).mpr
 74672    ext i
 74673    simp [quadraticStateCurve]
 74674  
 74675  theorem quadratic_modular_limit (p q : ι → ℝ) (hs : ∑ i, p i=1) (hq : ∑ i, q i=0) :
 74676      Tendsto (fun t => modularIncrement p ((quadraticStateCurve p q hs hq).weights t)/t^2)
 74677        (𝓝[<] 0) (𝓝 (∑ i, q i*(-Real.log (p i)))) := by
 74678    have he : (fun t => modularIncrement p ((quadraticStateCurve p q hs hq).weights t)/t^2)
 74679        =ᶠ[𝓝[<] (0:ℝ)] (fun _ => ∑ i, q i*(-Real.log (p i))) := by
 74680      filter_upwards [self_mem_nhdsWithin] with t ht
 74681      change modularIncrement p (fun i => p i+t^2*q i)/t^2=_
 74682      rw [modular_increment_quadratic]
 74683      change t<0 at ht
 74684      have hn : t≠0 := ne_of_lt ht
 74685      field_simp [hn]
 74686    have hc : Tendsto (fun _ : ℝ => ∑ i, q i*(-Real.log (p i)))
 74687        (𝓝[<] 0) (𝓝 (∑ i, q i*(-Real.log (p i)))) := tendsto_const_nhds
 74688    exact hc.congr' he.symm
 74689  
 74690  theorem quadratic_entropy_limit (p q : ι → ℝ) (hs : ∑ i, p i=1) (hq : ∑ i, q i=0)
 74691      (hp : ∀ i, 0<p i) :
 74692      Tendsto (fun t => (finiteEntropy ((quadraticStateCurve p q hs hq).weights t)-finiteEntropy p)/t^2)
 74693        (𝓝[<] 0) (𝓝 (∑ i, q i*(-Real.log (p i)))) := by
 74694    let X := quadraticStateCurve p q hs hq
 74695    have hl := (quadratic_modular_limit p q hs hq).sub (quadratic_relative_entropy_zero p q hs hq hp)
 74696    have hf : (fun t => (finiteEntropy (X.weights t)-finiteEntropy p)/t^2)=
 74697        (fun t => modularIncrement p (X.weights t)/t^2-diagonalRelativeEntropy (X.weights t) p/t^2) := by
 74698      funext t
 74699      rw [relative_entropy_identity]
 74700      ring
 74701    change Tendsto (fun t => (finiteEntropy (X.weights t)-finiteEntropy p)/t^2) _ _
 74702    rw [hf]
 74703    simpa only [sub_zero] using hl
 74704  
 74705  #print axioms affineStateCurve
 74706  #print axioms quadraticStateCurve
 74707  #print axioms modular_increment_affine
 74708  #print axioms modular_increment_quadratic
 74709  #print axioms affine_relative_entropy_quadratic_limit
 74710  #print axioms quadratic_relative_entropy_zero
 74711  #print axioms quadratic_modular_limit
 74712  #print axioms quadratic_entropy_limit
 74713  end
 74714  end ChatgptAudit.Micro021
 74715  ''',
 74716      "TGLExt/RelativeEntropyFisherLimit.lean":
 74717  r'''-- ---------------------------------------------------------------------
 74718  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74719  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74720  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74721  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74722  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74723  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74724  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74725  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74726  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74727  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74728  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74729  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74730  -- ---------------------------------------------------------------------
 74731  import TGLExt.DiagonalStateCurve
 74732  
 74733  set_option autoImplicit false
 74734  set_option maxHeartbeats 5500000
 74735  namespace ChatgptAudit.Micro021
 74736  open Matrix Filter Topology Set ChatgptAudit.Flow020
 74737  noncomputable section
 74738  variable {ι : Type} [Fintype ι] {p : ι → ℝ} (X : DiagonalStateCurve p)
 74739  
 74740  theorem state_log_ratio_slope (hp : ∀ i, 0<p i) (i : ι) :
 74741      Tendsto (fun t => (Real.log (X.weights t i)-Real.log (p i))/t)
 74742        (𝓝[<] 0) (𝓝 (X.tangent 0 i/p i)) := by
 74743    have hn : X.weights 0 i≠0 := by rw [X.at_zero]; exact ne_of_gt (hp i)
 74744    have hd : HasDerivAt (fun t => Real.log (X.weights t i)-Real.log (p i))
 74745        (X.tangent 0 i/p i) 0 := by
 74746      simpa only [X.at_zero] using ((X.derivative_zero i).log hn).sub_const (Real.log (p i))
 74747    simpa only [zero_add,X.at_zero,sub_self,sub_zero,smul_eq_mul,div_eq_mul_inv,mul_comm]
 74748      using hd.tendsto_slope_zero_left
 74749  
 74750  theorem relative_entropy_rate_slope (hp : ∀ i, 0<p i) :
 74751      Tendsto (fun t => relativeEntropyRate X t/t) (𝓝[<] 0)
 74752        (𝓝 (diagonalFisher p (X.tangent 0))) := by
 74753    have hi (i : ι) : Tendsto
 74754        (fun t => X.tangent t i*((Real.log (X.weights t i)-Real.log (p i))/t))
 74755        (𝓝[<] 0) (𝓝 (X.tangent 0 i*(X.tangent 0 i/p i))) := by
 74756      have hq : Tendsto (fun t => X.tangent t i) (𝓝[<] (0:ℝ)) (𝓝 (X.tangent 0 i)) :=
 74757        (X.tangent_continuous i).tendsto.mono_left nhdsWithin_le_nhds
 74758      exact hq.mul (state_log_ratio_slope X hp i)
 74759    have hs := tendsto_finsetSum Finset.univ (fun i _ => hi i)
 74760    have hf : (fun t => relativeEntropyRate X t/t)=
 74761        (fun t => ∑ i, X.tangent t i*((Real.log (X.weights t i)-Real.log (p i))/t)) := by
 74762      funext t
 74763      unfold relativeEntropyRate
 74764      rw [Finset.sum_div]
 74765      apply Finset.sum_congr rfl
 74766      intro i _
 74767      ring
 74768    have hc : (∑ i, X.tangent 0 i*(X.tangent 0 i/p i))=diagonalFisher p (X.tangent 0) := by
 74769      unfold diagonalFisher
 74770      apply Finset.sum_congr rfl
 74771      intro i _
 74772      ring
 74773    rwa [←hf,hc] at hs
 74774  
 74775  theorem relative_entropy_curve_quadratic_limit (hp : ∀ i, 0<p i) :
 74776      Tendsto (fun t => diagonalRelativeEntropy (X.weights t) p/t^2)
 74777        (𝓝[<] 0) (𝓝 (diagonalFisher p (X.tangent 0)/2)) := by
 74778    apply primitive_quadratic_limit (relativeEntropyRate X)
 74779      (fun t => diagonalRelativeEntropy (X.weights t) p) (diagonalFisher p (X.tangent 0))
 74780    · exact relative_curve_derivative_past X hp
 74781    · exact relative_curve_continuous_zero X hp
 74782    · have hw : X.weights 0=p := funext X.at_zero
 74783      rw [hw,relative_entropy_self]
 74784    · exact relative_entropy_rate_slope X hp
 74785  
 74786  theorem relative_entropy_quadratic_zero_iff (hp : ∀ i, 0<p i) :
 74787      Tendsto (fun t => diagonalRelativeEntropy (X.weights t) p/t^2)
 74788        (𝓝[<] 0) (𝓝 0) ↔ X.tangent 0=0 := by
 74789    rw [past_zero_limit_iff _ _ (relative_entropy_curve_quadratic_limit X hp)]
 74790    constructor
 74791    · intro h
 74792      apply (diagonal_fisher_zero_iff p (X.tangent 0) hp).mp
 74793      linarith
 74794    · intro h
 74795      rw [(diagonal_fisher_zero_iff p (X.tangent 0) hp).mpr h]
 74796      norm_num
 74797  
 74798  theorem relative_entropy_first_order_zero (hp : ∀ i, 0<p i) :
 74799      Tendsto (fun t => diagonalRelativeEntropy (X.weights t) p/t) (𝓝[<] 0) (𝓝 0) := by
 74800    have hd := relative_curve_derivative_zero X hp
 74801    have hw : X.weights 0=p := funext X.at_zero
 74802    simpa only [zero_add,hw,relative_entropy_self,sub_zero,smul_eq_mul,div_eq_mul_inv,mul_comm]
 74803      using hd.tendsto_slope_zero_left
 74804  
 74805  #print axioms state_log_ratio_slope
 74806  #print axioms relative_entropy_rate_slope
 74807  #print axioms relative_entropy_curve_quadratic_limit
 74808  #print axioms relative_entropy_quadratic_zero_iff
 74809  #print axioms relative_entropy_first_order_zero
 74810  end
 74811  end ChatgptAudit.Micro021
 74812  ''',
 74813      "TGLExt/RelativeEntropyGravityControls.lean":
 74814  r'''-- ---------------------------------------------------------------------
 74815  -- PEDRA DA BANCADA CHATGPT — ENTREGA_021 (05-06/09/2026), transposta em 06/09/2026
 74816  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 74817  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 74818  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 74819  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 74820  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 74821  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 74822  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 74823  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 74824  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 74825  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 74826  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 74827  -- ---------------------------------------------------------------------
 74828  import TGLExt.MicroscopicEinsteinBridge
 74829  
 74830  set_option autoImplicit false
 74831  set_option maxHeartbeats 7500000
 74832  namespace ChatgptAudit.Micro021
 74833  open Matrix Filter Topology Set TGLExt ChatgptAudit.Flow020
 74834  open scoped ComplexOrder
 74835  noncomputable section
 74836  
 74837  def halfWeights (_i : Fin 2) : ℝ := 1/2
 74838  def signedResponse : Fin 2 → ℝ := ![1,-1]
 74839  def thirdWeights : Fin 2 → ℝ := ![1/3,2/3]
 74840  
 74841  theorem half_weights_positive : ∀ i, 0<halfWeights i := by
 74842    intro i
 74843    norm_num [halfWeights]
 74844  
 74845  theorem half_weights_normalized : ∑ i, halfWeights i=1 := by
 74846    norm_num [halfWeights,Fin.sum_univ_two]
 74847  
 74848  theorem signed_response_trace_zero : ∑ i, signedResponse i=0 := by
 74849    norm_num [signedResponse,Fin.sum_univ_two]
 74850  
 74851  theorem half_response_fisher : diagonalFisher halfWeights signedResponse=4 := by
 74852    norm_num [diagonalFisher,halfWeights,signedResponse,Fin.sum_univ_two]
 74853  
 74854  def halfAffine := affineStateCurve halfWeights signedResponse half_weights_normalized signed_response_trace_zero
 74855  def halfQuadratic := quadraticStateCurve halfWeights signedResponse half_weights_normalized signed_response_trace_zero
 74856  
 74857  theorem half_affine_entropy_derivative :
 74858      HasDerivAt (fun t => finiteEntropy (halfAffine.weights t)) 0 0 := by
 74859    have hd := finite_entropy_first_law halfWeights signedResponse half_weights_positive signed_response_trace_zero
 74860    have he : (∑ i, signedResponse i*(-Real.log (halfWeights i)))=0 := by
 74861      norm_num [signedResponse,halfWeights,Fin.sum_univ_two]
 74862    rw [he] at hd
 74863    exact hd
 74864  
 74865  theorem half_affine_relative_coefficient :
 74866      Tendsto (fun t => diagonalRelativeEntropy (halfAffine.weights t) halfWeights/t^2)
 74867        (𝓝[<] 0) (𝓝 2) := by
 74868    have hh := affine_relative_entropy_quadratic_limit halfWeights signedResponse
 74869      half_weights_normalized signed_response_trace_zero half_weights_positive
 74870    simpa only [halfAffine,half_response_fisher,show (4:ℝ)/2=2 from by norm_num] using hh
 74871  
 74872  theorem first_order_does_not_imply_second_order :
 74873      HasDerivAt (fun t => finiteEntropy (halfAffine.weights t)) 0 0 ∧
 74874      Tendsto (fun t => diagonalRelativeEntropy (halfAffine.weights t) halfWeights/t) (𝓝[<] 0) (𝓝 0) ∧
 74875      ¬ Tendsto (fun t => diagonalRelativeEntropy (halfAffine.weights t) halfWeights/t^2)
 74876        (𝓝[<] 0) (𝓝 0) := by
 74877    refine ⟨half_affine_entropy_derivative,relative_entropy_first_order_zero halfAffine half_weights_positive,?_⟩
 74878    intro hh
 74879    have he := tendsto_nhds_unique half_affine_relative_coefficient hh
 74880    norm_num at he
 74881  
 74882  theorem quadratic_response_is_not_frozen (t : ℝ) (ht : t≠0) :
 74883      halfQuadratic.weights t≠halfWeights := by
 74884    intro he
 74885    have hh := congrArg (fun w : Fin 2 → ℝ => w 0) he
 74886    norm_num [halfQuadratic,quadraticStateCurve,halfWeights,signedResponse] at hh
 74887    exact ht hh
 74888  
 74889  theorem half_quadratic_relative_zero :
 74890      Tendsto (fun t => diagonalRelativeEntropy (halfQuadratic.weights t) halfWeights/t^2)
 74891        (𝓝[<] 0) (𝓝 0) :=
 74892    quadratic_relative_entropy_zero halfWeights signedResponse half_weights_normalized
 74893      signed_response_trace_zero half_weights_positive
 74894  
 74895  theorem third_weights_positive : ∀ i, 0<thirdWeights i := by
 74896    intro i
 74897    fin_cases i <;> norm_num [thirdWeights]
 74898  
 74899  theorem third_weights_normalized : ∑ i, thirdWeights i=1 := by
 74900    norm_num [thirdWeights,Fin.sum_univ_two]
 74901  
 74902  theorem third_modular_response :
 74903      (∑ i, signedResponse i*(-Real.log (thirdWeights i)))=Real.log 2 := by
 74904    calc
 74905      _=Real.log ((2:ℝ)/3)-Real.log ((1:ℝ)/3) := by
 74906        norm_num [signedResponse,thirdWeights,Fin.sum_univ_two]
 74907        ring
 74908      _=Real.log (((2:ℝ)/3)/((1:ℝ)/3)) :=
 74909        (Real.log_div (by norm_num : (2:ℝ)/3≠0) (by norm_num : (1:ℝ)/3≠0)).symm
 74910      _=Real.log 2 := by norm_num
 74911  
 74912  def thirdQuadratic := quadraticStateCurve thirdWeights signedResponse
 74913    third_weights_normalized signed_response_trace_zero
 74914  
 74915  theorem nontracial_quadratic_response :
 74916      Tendsto (fun t => (finiteEntropy (thirdQuadratic.weights t)-finiteEntropy thirdWeights)/t^2)
 74917        (𝓝[<] 0) (𝓝 (Real.log 2)) ∧
 74918      Tendsto (fun t => modularIncrement thirdWeights (thirdQuadratic.weights t)/t^2)
 74919        (𝓝[<] 0) (𝓝 (Real.log 2)) ∧
 74920      Tendsto (fun t => diagonalRelativeEntropy (thirdQuadratic.weights t) thirdWeights/t^2)
 74921        (𝓝[<] 0) (𝓝 0) ∧ 0<Real.log 2 := by
 74922    refine ⟨?_,?_,?_,Real.log_pos (by norm_num)⟩
 74923    · simpa only [thirdQuadratic,third_modular_response] using
 74924        quadratic_entropy_limit thirdWeights signedResponse third_weights_normalized
 74925          signed_response_trace_zero third_weights_positive
 74926    · simpa only [thirdQuadratic,third_modular_response] using
 74927        quadratic_modular_limit thirdWeights signedResponse third_weights_normalized signed_response_trace_zero
 74928    · exact quadratic_relative_entropy_zero thirdWeights signedResponse third_weights_normalized
 74929        signed_response_trace_zero third_weights_positive
 74930  
 74931  theorem state_curve_purification_near {ι : Type} [Fintype ι] [DecidableEq ι]
 74932      {p : ι → ℝ} (X : DiagonalStateCurve p) (hp : ∀ i, 0<p i) :
 74933      ∀ᶠ t in 𝓝 (0:ℝ),
 74934        (pureCutDensity (X.weights t)).PosSemidef ∧
 74935        Matrix.trace (pureCutDensity (X.weights t))=1 ∧
 74936        pureCutDensity (X.weights t)*pureCutDensity (X.weights t)=pureCutDensity (X.weights t) ∧
 74937        partialTraceRight (pureCutDensity (X.weights t))=
 74938          Matrix.diagonal (fun i => (X.weights t i:ℂ)) := by
 74939    filter_upwards [state_curve_positive_near X hp] with t ht
 74940    have hn := fun i => le_of_lt (ht i)
 74941    exact ⟨pure_cut_positive _,pure_cut_trace_one _ hn (X.trace_one t),
 74942      pure_cut_idempotent _ hn (X.trace_one t),pure_cut_right_reduction _ hn⟩
 74943  
 74944  theorem tower_quadratic_relative_zero (P : SiteProfile) (N : ℕ)
 74945      (q : chainIdx N → ℝ) (hq : ∑ i, q i=0) :
 74946      Tendsto (fun t => diagonalRelativeEntropy
 74947        ((quadraticStateCurve (towerW P N) q (towerW_sum P N) hq).weights t) (towerW P N)/t^2)
 74948        (𝓝[<] 0) (𝓝 0) :=
 74949    quadratic_relative_entropy_zero (towerW P N) q (towerW_sum P N) hq (towerW_pos P N)
 74950  
 74951  theorem half_modular_response_zero :
 74952      (∑ i, signedResponse i*(-Real.log (halfWeights i)))=0 := by
 74953    norm_num [signedResponse,halfWeights,Fin.sum_univ_two]
 74954  
 74955  def flatVacuumMatching : QuadraticScreenMatching (Fin 2) flatConstructedScreen (fun _ => 0)
 74956      1 (2*Real.pi) isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 74957      (fun _ _ => differentiableOn_const _) where
 74958    reference := halfWeights
 74959    response := signedResponse
 74960    positive := half_weights_positive
 74961    normalized := half_weights_normalized
 74962    trace_response := signed_response_trace_zero
 74963    heat_matching := by
 74964      let Q := constructedHeat flatConstructedScreen (fun _ => 0) 1 isOpen_univ
 74965        (frame_metric_smooth univ flatSolder flat_solder_smooth) (fun _ _ => differentiableOn_const _)
 74966      have hQ : Tendsto (fun t => Q t/t^2) (𝓝[<] 0) (𝓝 0) := by
 74967        simpa [Q,tensorQuad] using constructed_heat_quadratic_limit flatConstructedScreen (fun _ => 0)
 74968          1 isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 74969          (fun _ _ => differentiableOn_const _)
 74970      have hK : Tendsto (fun t => modularIncrement halfWeights (halfQuadratic.weights t)/t^2)
 74971          (𝓝[<] 0) (𝓝 0) := by
 74972        simpa only [halfQuadratic,half_modular_response_zero] using quadratic_modular_limit halfWeights signedResponse
 74973          half_weights_normalized signed_response_trace_zero
 74974      have hc : Tendsto (fun _ : ℝ => (1:ℝ)/(2*Real.pi)) (𝓝[<] 0) (𝓝 ((1:ℝ)/(2*Real.pi))) :=
 74975        tendsto_const_nhds
 74976      change Tendsto (fun t => microscopicHeatError halfQuadratic 1 Q t/t^2) _ _
 74977      have hf : (fun t => microscopicHeatError halfQuadratic 1 Q t/t^2)=
 74978          (fun t => Q t/t^2-(1/(2*Real.pi))*(modularIncrement halfWeights (halfQuadratic.weights t)/t^2)) := by
 74979        funext t
 74980        unfold microscopicHeatError
 74981        ring
 74982      rw [hf]
 74983      simpa only [mul_zero,sub_zero] using hQ.sub (hc.mul hK)
 74984    area_matching := by
 74985      let A := inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 74986        flatConstructedScreen.screen.vectors
 74987      have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 74988        rw [flat_connection_zero]
 74989        exact fun _ _ _ => contDiffOn_const
 74990      have ht : ∀ i j a, (frameLeviCivita flatSolder flatSolder) 0 i a j=
 74991          (frameLeviCivita flatSolder flatSolder) 0 j a i := by
 74992        simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 74993      have hA0 : A 0=1 :=
 74994        ChatgptAudit.Flow019.equilibrium_screen_area_initial _ _ _ _ _ flatConstructedScreen
 74995      have hA : Tendsto (fun t => (A t-A 0)/t^2) (𝓝[<] 0) (𝓝 0) := by
 74996        rw [hA0]
 74997        have hh := screen_area_quadratic_limit univ isOpen_univ (frameMetricField flatSolder)
 74998          (frameLeviCivita flatSolder flatSolder) (frame_metric_smooth univ flatSolder flat_solder_smooth)
 74999          hG 0 horizonControlDirection flatConstructedScreen ht
 75000        simpa only [flat_ricci_zero,tensorQuad,Matrix.zero_mulVec,dotProduct_zero,neg_zero,zero_div] using hh
 75001      have hS : Tendsto (fun t => (finiteEntropy (halfQuadratic.weights t)-finiteEntropy halfWeights)/t^2)
 75002          (𝓝[<] 0) (𝓝 0) := by
 75003        simpa only [halfQuadratic,half_modular_response_zero] using quadratic_entropy_limit halfWeights signedResponse
 75004          half_weights_normalized signed_response_trace_zero half_weights_positive
 75005      have hc : Tendsto (fun _ : ℝ => 2*Real.pi) (𝓝[<] 0) (𝓝 (2*Real.pi)) := tendsto_const_nhds
 75006      change Tendsto (fun t => microscopicAreaError halfQuadratic (2*Real.pi) A t/t^2) _ _
 75007      have hf : (fun t => microscopicAreaError halfQuadratic (2*Real.pi) A t/t^2)=
 75008          (fun t => (finiteEntropy (halfQuadratic.weights t)-finiteEntropy halfWeights)/t^2-
 75009            (2*Real.pi)*((A t-A 0)/t^2)) := by
 75010        funext t
 75011        unfold microscopicAreaError
 75012        ring
 75013      rw [hf]
 75014      simpa only [mul_zero,sub_zero] using hS.sub (hc.mul hA)
 75015  
 75016  theorem flat_nonzero_matter_has_no_quadratic_matching (ι : Type) [Fintype ι] :
 75017      ¬ Nonempty (QuadraticScreenMatching ι flatConstructedScreen controlMatter 1 (2*Real.pi)
 75018        isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth) control_matter_differentiable) := by
 75019    rintro ⟨M⟩
 75020    have hh := matching_produces_clausius flatConstructedScreen controlMatter 1 (2*Real.pi)
 75021      isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth) control_matter_differentiable M
 75022    exact flat_nonzero_matter_not_clausius hh
 75023  
 75024  theorem modular_increment_is_generator_trace {ι : Type} [Fintype ι] [DecidableEq ι]
 75025      (p r : ι → ℝ) :
 75026      (modularIncrement p r : ℂ)=Matrix.trace
 75027        (Matrix.diagonal (fun i => ((r i-p i : ℝ):ℂ))*diagonalModularGenerator p) := by
 75028    unfold modularIncrement diagonalModularGenerator
 75029    rw [Matrix.diagonal_mul_diagonal,Matrix.trace_diagonal]
 75030    simp only [Complex.ofReal_sum]
 75031    apply Finset.sum_congr rfl
 75032    intro i _
 75033    exact Complex.ofReal_mul _ _
 75034  
 75035  #print axioms modular_increment_is_generator_trace
 75036  
 75037  #print axioms half_modular_response_zero
 75038  #print axioms flatVacuumMatching
 75039  #print axioms flat_nonzero_matter_has_no_quadratic_matching
 75040  
 75041  #print axioms half_weights_positive
 75042  #print axioms half_weights_normalized
 75043  #print axioms signed_response_trace_zero
 75044  #print axioms half_response_fisher
 75045  #print axioms half_affine_entropy_derivative
 75046  #print axioms half_affine_relative_coefficient
 75047  #print axioms first_order_does_not_imply_second_order
 75048  #print axioms quadratic_response_is_not_frozen
 75049  #print axioms half_quadratic_relative_zero
 75050  #print axioms third_weights_positive
 75051  #print axioms third_weights_normalized
 75052  #print axioms third_modular_response
 75053  #print axioms nontracial_quadratic_response
 75054  #print axioms state_curve_purification_near
 75055  #print axioms tower_quadratic_relative_zero
 75056  end
 75057  end ChatgptAudit.Micro021
 75058  ''',
 75059      "TGLExt/CorrelatedUnitaryState.lean":
 75060  r'''-- ---------------------------------------------------------------------
 75061  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75062  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75063  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75064  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75065  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75066  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75067  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75068  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75069  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75070  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75071  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75072  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75073  -- ---------------------------------------------------------------------
 75074  import TGLExt.TwoLevelSchrodinger
 75075  
 75076  set_option autoImplicit false
 75077  set_option maxHeartbeats 8500000
 75078  namespace ChatgptAudit.Unitary022
 75079  open Matrix Filter Topology Set
 75080  open scoped ComplexOrder
 75081  noncomputable section
 75082  
 75083  def baseWeights (u v : ℝ) : Fin 2 → ℝ := ![u^2,v^2]
 75084  def transferCoefficient (a b u v : ℝ) : ℝ := (a*u+b*v)^2-u^2
 75085  def pairWeights (a b frequency u v t : ℝ) : Fin 2 → ℝ :=
 75086    ![u^2+transferCoefficient a b u v*Real.sin (frequency*t)^2,
 75087      v^2-transferCoefficient a b u v*Real.sin (frequency*t)^2]
 75088  
 75089  theorem cartesian_amplitude_square (x y : ℝ) :
 75090      ((x:ℂ)-Complex.I*(y:ℂ))*star ((x:ℂ)-Complex.I*(y:ℂ))=(x^2+y^2:ℝ) := by
 75091    simp only [Complex.star_def,map_sub,map_mul,Complex.conj_ofReal,Complex.conj_I,
 75092      Complex.ofReal_add,Complex.ofReal_pow]
 75093    linear_combination -(y:ℂ)^2*Complex.I_sq
 75094  
 75095  theorem first_weight_square (a b frequency u v t : ℝ) :
 75096      (u*Real.cos (frequency*t))^2+((a*u+b*v)*Real.sin (frequency*t))^2=
 75097        pairWeights a b frequency u v t 0 := by
 75098    simp only [pairWeights,Matrix.cons_val_zero,transferCoefficient]
 75099    linear_combination u^2*(Real.sin_sq_add_cos_sq (frequency*t))
 75100  
 75101  theorem second_weight_square (a b frequency u v t : ℝ) (h : a^2+b^2=1) :
 75102      (v*Real.cos (frequency*t))^2+((b*u-a*v)*Real.sin (frequency*t))^2=
 75103        pairWeights a b frequency u v t 1 := by
 75104    simp only [pairWeights,Matrix.cons_val_one,Matrix.cons_val_zero,transferCoefficient]
 75105    linear_combination (u^2+v^2)*Real.sin (frequency*t)^2*h+
 75106      v^2*(Real.sin_sq_add_cos_sq (frequency*t))
 75107  
 75108  theorem pair_amplitude_weights (a b frequency u v t : ℝ) (h : a^2+b^2=1) (i : Fin 2) :
 75109      evolvedPair a b frequency u v t i*star (evolvedPair a b frequency u v t i)=
 75110        (pairWeights a b frequency u v t i:ℂ) := by
 75111    fin_cases i
 75112    · change evolvedPair a b frequency u v t 0*star (evolvedPair a b frequency u v t 0)=
 75113        (pairWeights a b frequency u v t 0:ℂ)
 75114      rw [evolved_pair_first]
 75115      have hh := cartesian_amplitude_square (u*Real.cos (frequency*t)) ((a*u+b*v)*Real.sin (frequency*t))
 75116      rw [first_weight_square] at hh
 75117      simpa only [Complex.ofReal_mul,Complex.ofReal_add] using hh
 75118    · change evolvedPair a b frequency u v t 1*star (evolvedPair a b frequency u v t 1)=
 75119        (pairWeights a b frequency u v t 1:ℂ)
 75120      rw [evolved_pair_second]
 75121      have hh := cartesian_amplitude_square (v*Real.cos (frequency*t)) ((b*u-a*v)*Real.sin (frequency*t))
 75122      rw [second_weight_square a b frequency u v t h] at hh
 75123      simpa only [Complex.ofReal_mul,Complex.ofReal_sub] using hh
 75124  
 75125  theorem pair_weights_nonnegative (a b frequency u v t : ℝ) (h : a^2+b^2=1) :
 75126      ∀ i, 0≤pairWeights a b frequency u v t i := by
 75127    intro i
 75128    fin_cases i
 75129    · change 0≤pairWeights a b frequency u v t 0
 75130      rw [←first_weight_square]
 75131      positivity
 75132    · change 0≤pairWeights a b frequency u v t 1
 75133      rw [←second_weight_square a b frequency u v t h]
 75134      positivity
 75135  
 75136  theorem pair_weights_normalized (a b frequency u v t : ℝ) (hs : u^2+v^2=1) :
 75137      ∑ i, pairWeights a b frequency u v t i=1 := by
 75138    simp only [Fin.sum_univ_two,pairWeights,Matrix.cons_val_zero,Matrix.cons_val_one]
 75139    linear_combination hs
 75140  
 75141  def correlatedAmplitude (z : Fin 2 → ℂ) : Fin 2 × Fin 2 → ℂ :=
 75142    fun x => if x.1=x.2 then z x.1 else 0
 75143  def correlatedDensity (z : Fin 2 → ℂ) : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
 75144    Matrix.vecMulVec (correlatedAmplitude z) (star (correlatedAmplitude z))
 75145  
 75146  def correlatedExtension (A : PairMatrix) : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
 75147    fun x y => if x.1=x.2 then (if y.1=y.2 then A x.1 y.1 else 0)
 75148      else if x=y then 1 else 0
 75149  
 75150  theorem correlated_extension_one : correlatedExtension 1=1 := by
 75151    ext ⟨i,j⟩ ⟨k,l⟩
 75152    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 75153      simp [correlatedExtension]
 75154  
 75155  theorem correlated_extension_product (A B : PairMatrix) :
 75156      correlatedExtension A*correlatedExtension B=correlatedExtension (A*B) := by
 75157    ext ⟨i,j⟩ ⟨k,l⟩
 75158    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 75159      simp [correlatedExtension,Matrix.mul_apply,Fintype.sum_prod_type,Fin.sum_univ_two]
 75160  
 75161  theorem correlated_extension_adjoint (A : PairMatrix) :
 75162      (correlatedExtension A)ᴴ=correlatedExtension Aᴴ := by
 75163    ext ⟨i,j⟩ ⟨k,l⟩
 75164    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 75165      simp [correlatedExtension,Matrix.conjTranspose_apply]
 75166  
 75167  theorem correlated_flow_unitary (a b frequency t : ℝ) (h : a^2+b^2=1) :
 75168      (correlatedExtension (pairFlow a b frequency t))ᴴ*
 75169        correlatedExtension (pairFlow a b frequency t)=1 ∧
 75170      correlatedExtension (pairFlow a b frequency t)*
 75171        (correlatedExtension (pairFlow a b frequency t))ᴴ=1 := by
 75172    constructor
 75173    · rw [correlated_extension_adjoint,correlated_extension_product,
 75174        pair_flow_adjoint_mul a b frequency t h,correlated_extension_one]
 75175    · rw [correlated_extension_adjoint,correlated_extension_product,
 75176        pair_flow_mul_adjoint a b frequency t h,correlated_extension_one]
 75177  
 75178  theorem correlated_extension_action (A : PairMatrix) (z : Fin 2 → ℂ) :
 75179      correlatedExtension A *ᵥ correlatedAmplitude z=correlatedAmplitude (A *ᵥ z) := by
 75180    ext ⟨i,j⟩
 75181    fin_cases i <;> fin_cases j <;>
 75182      simp [correlatedExtension,correlatedAmplitude,Matrix.mulVec,dotProduct,
 75183        Fintype.sum_prod_type,Fin.sum_univ_two]
 75184  
 75185  theorem correlated_state_is_evolved (a b frequency u v t : ℝ) :
 75186      correlatedAmplitude (evolvedPair a b frequency u v t)=
 75187        correlatedExtension (pairFlow a b frequency t) *ᵥ correlatedAmplitude (initialPair u v) := by
 75188    rw [correlated_extension_action]
 75189    rfl
 75190  
 75191  theorem correlated_density_positive (z : Fin 2 → ℂ) : (correlatedDensity z).PosSemidef :=
 75192    Matrix.posSemidef_vecMulVec_self_star _
 75193  
 75194  theorem correlated_amplitude_normalized (z : Fin 2 → ℂ) (r : Fin 2 → ℝ)
 75195      (hz : ∀ i, z i*star (z i)=(r i:ℂ)) (hs : ∑ i, r i=1) :
 75196      ∑ x, correlatedAmplitude z x*star (correlatedAmplitude z x)=1 := by
 75197    rw [Fintype.sum_prod_type]
 75198    have he : ∀ i j, correlatedAmplitude z (i,j)*star (correlatedAmplitude z (i,j))=
 75199        if i=j then (r i:ℂ) else 0 := by
 75200      intro i j
 75201      by_cases h : i=j
 75202      · subst j
 75203        simpa only [correlatedAmplitude,ite_true] using hz i
 75204      · simp [correlatedAmplitude,h]
 75205    simp only [he]
 75206    simpa [eq_comm,←Complex.ofReal_sum] using congrArg (fun x : ℝ => (x:ℂ)) hs
 75207  
 75208  theorem correlated_density_trace (z : Fin 2 → ℂ) (r : Fin 2 → ℝ)
 75209      (hz : ∀ i, z i*star (z i)=(r i:ℂ)) (hs : ∑ i, r i=1) :
 75210      Matrix.trace (correlatedDensity z)=1 := by
 75211    exact correlated_amplitude_normalized z r hz hs
 75212  
 75213  theorem correlated_density_idempotent (z : Fin 2 → ℂ) (r : Fin 2 → ℝ)
 75214      (hz : ∀ i, z i*star (z i)=(r i:ℂ)) (hs : ∑ i, r i=1) :
 75215      correlatedDensity z*correlatedDensity z=correlatedDensity z := by
 75216    ext x y
 75217    change (∑ k, (correlatedAmplitude z x*star (correlatedAmplitude z k))*
 75218      (correlatedAmplitude z k*star (correlatedAmplitude z y)))=
 75219        correlatedAmplitude z x*star (correlatedAmplitude z y)
 75220    calc
 75221      _=correlatedAmplitude z x*(∑ k, correlatedAmplitude z k*star (correlatedAmplitude z k))*
 75222          star (correlatedAmplitude z y) := by
 75223        simp only [Finset.mul_sum,Finset.sum_mul]
 75224        apply Finset.sum_congr rfl
 75225        intro k _
 75226        ring
 75227      _=_ := by rw [correlated_amplitude_normalized z r hz hs]; ring
 75228  
 75229  theorem correlated_right_reduction (z : Fin 2 → ℂ) (r : Fin 2 → ℝ)
 75230      (hz : ∀ i, z i*star (z i)=(r i:ℂ)) :
 75231      partialTraceRight (correlatedDensity z)=Matrix.diagonal (fun i => (r i:ℂ)) := by
 75232    ext i k
 75233    fin_cases i <;> fin_cases k <;>
 75234      simp [partialTraceRight,correlatedDensity,correlatedAmplitude,Matrix.vecMulVec] <;>
 75235        first | exact hz 0 | exact hz 1
 75236  
 75237  theorem evolved_state_valid (a b frequency u v t : ℝ) (h : a^2+b^2=1) (hs : u^2+v^2=1) :
 75238      let z := evolvedPair a b frequency u v t
 75239      let r := pairWeights a b frequency u v t
 75240      (correlatedDensity z).PosSemidef ∧ Matrix.trace (correlatedDensity z)=1 ∧
 75241      correlatedDensity z*correlatedDensity z=correlatedDensity z ∧
 75242      partialTraceRight (correlatedDensity z)=Matrix.diagonal (fun i => (r i:ℂ)) := by
 75243    dsimp only
 75244    exact ⟨correlated_density_positive _,correlated_density_trace _ _
 75245      (pair_amplitude_weights a b frequency u v t h) (pair_weights_normalized a b frequency u v t hs),
 75246      correlated_density_idempotent _ _ (pair_amplitude_weights a b frequency u v t h)
 75247        (pair_weights_normalized a b frequency u v t hs),
 75248      correlated_right_reduction _ _ (pair_amplitude_weights a b frequency u v t h)⟩
 75249  
 75250  #print axioms cartesian_amplitude_square
 75251  #print axioms first_weight_square
 75252  #print axioms second_weight_square
 75253  #print axioms pair_amplitude_weights
 75254  #print axioms pair_weights_nonnegative
 75255  #print axioms pair_weights_normalized
 75256  #print axioms correlated_extension_one
 75257  #print axioms correlated_extension_product
 75258  #print axioms correlated_extension_adjoint
 75259  #print axioms correlated_flow_unitary
 75260  #print axioms correlated_extension_action
 75261  #print axioms correlated_state_is_evolved
 75262  #print axioms correlated_density_positive
 75263  #print axioms correlated_amplitude_normalized
 75264  #print axioms correlated_density_trace
 75265  #print axioms correlated_density_idempotent
 75266  #print axioms correlated_right_reduction
 75267  #print axioms evolved_state_valid
 75268  end
 75269  end ChatgptAudit.Unitary022
 75270  ''',
 75271      "TGLExt/HermitianTwoLevelFlow.lean":
 75272  r'''-- ---------------------------------------------------------------------
 75273  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75274  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75275  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75276  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75277  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75278  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75279  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75280  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75281  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75282  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75283  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75284  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75285  -- ---------------------------------------------------------------------
 75286  import TGLExt.RelativeEntropyGravityControls
 75287  
 75288  set_option autoImplicit false
 75289  set_option maxHeartbeats 7500000
 75290  namespace ChatgptAudit.Unitary022
 75291  open Matrix Filter Topology Set
 75292  noncomputable section
 75293  
 75294  abbrev PairMatrix := Matrix (Fin 2) (Fin 2) ℂ
 75295  
 75296  def axisHamiltonian (a b : ℝ) : PairMatrix := !![(a:ℂ),(b:ℂ);(b:ℂ),(-a:ℂ)]
 75297  def pairHamiltonian (a b frequency : ℝ) : PairMatrix := (frequency:ℂ) • axisHamiltonian a b
 75298  def pairFlow (a b frequency t : ℝ) : PairMatrix :=
 75299    (Real.cos (frequency*t):ℂ) • 1+
 75300      (-Complex.I*(Real.sin (frequency*t):ℂ)) • axisHamiltonian a b
 75301  
 75302  theorem axis_hermitian (a b : ℝ) : (axisHamiltonian a b)ᴴ=axisHamiltonian a b := by
 75303    ext i j
 75304    fin_cases i <;> fin_cases j <;>
 75305      simp [axisHamiltonian,Matrix.conjTranspose_apply]
 75306  
 75307  theorem axis_square (a b : ℝ) (h : a^2+b^2=1) :
 75308      axisHamiltonian a b*axisHamiltonian a b=1 := by
 75309    have hc : (a:ℂ)*(a:ℂ)+(b:ℂ)*(b:ℂ)=1 := by
 75310      exact_mod_cast (show a*a+b*b=1 by nlinarith [h])
 75311    ext i j
 75312    fin_cases i <;> fin_cases j <;>
 75313      simp [axisHamiltonian,Matrix.mul_apply,Fin.sum_univ_two,hc,add_comm] <;> ring
 75314  
 75315  theorem pair_hamiltonian_hermitian (a b frequency : ℝ) :
 75316      (pairHamiltonian a b frequency)ᴴ=pairHamiltonian a b frequency := by
 75317    simp [pairHamiltonian,Matrix.conjTranspose_smul,axis_hermitian]
 75318  
 75319  theorem axis_polynomial_product (A : PairMatrix) (hA : A*A=1) (x y z w : ℂ) :
 75320      (x • (1:PairMatrix)+y • A)*(z • (1:PairMatrix)+w • A)=
 75321        (x*z+y*w) • (1:PairMatrix)+(x*w+y*z) • A := by
 75322    simp only [add_mul,mul_add,smul_mul_assoc,mul_smul_comm,one_mul,mul_one,hA]
 75323    ext i j
 75324    simp only [Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 75325    ring
 75326  
 75327  theorem pair_flow_zero (a b frequency : ℝ) : pairFlow a b frequency 0=1 := by
 75328    simp [pairFlow]
 75329  
 75330  theorem pair_flow_group (a b frequency s t : ℝ) (h : a^2+b^2=1) :
 75331      pairFlow a b frequency s*pairFlow a b frequency t=pairFlow a b frequency (s+t) := by
 75332    unfold pairFlow
 75333    rw [axis_polynomial_product _ (axis_square a b h)]
 75334    have hc : (Real.cos (frequency*s):ℂ)*(Real.cos (frequency*t):ℂ)+
 75335        (-Complex.I*(Real.sin (frequency*s):ℂ))*(-Complex.I*(Real.sin (frequency*t):ℂ))=
 75336        (Real.cos (frequency*(s+t)):ℂ) := by
 75337      simp only [mul_add,Real.cos_add,Complex.ofReal_sub,Complex.ofReal_mul]
 75338      linear_combination ((Real.sin (frequency*s):ℂ)*(Real.sin (frequency*t):ℂ))*Complex.I_sq
 75339    have hs : (Real.cos (frequency*s):ℂ)*(-Complex.I*(Real.sin (frequency*t):ℂ))+
 75340        (-Complex.I*(Real.sin (frequency*s):ℂ))*(Real.cos (frequency*t):ℂ)=
 75341        -Complex.I*(Real.sin (frequency*(s+t)):ℂ) := by
 75342      simp only [mul_add,Real.sin_add,Complex.ofReal_add,Complex.ofReal_mul]
 75343      ring
 75344    rw [hc,hs]
 75345  
 75346  theorem pair_flow_adjoint (a b frequency t : ℝ) :
 75347      (pairFlow a b frequency t)ᴴ=pairFlow a b frequency (-t) := by
 75348    unfold pairFlow
 75349    rw [Matrix.conjTranspose_add,Matrix.conjTranspose_smul,Matrix.conjTranspose_smul,
 75350      Matrix.conjTranspose_one,axis_hermitian]
 75351    simp only [Complex.star_def,map_mul,map_neg,Complex.conj_I,Complex.conj_ofReal,mul_neg,
 75352      Real.cos_neg,Real.sin_neg,Complex.ofReal_neg,neg_mul,neg_neg]
 75353  
 75354  theorem pair_flow_adjoint_mul (a b frequency t : ℝ) (h : a^2+b^2=1) :
 75355      (pairFlow a b frequency t)ᴴ*pairFlow a b frequency t=1 := by
 75356    rw [pair_flow_adjoint,pair_flow_group a b frequency (-t) t h,neg_add_cancel,pair_flow_zero]
 75357  
 75358  theorem pair_flow_mul_adjoint (a b frequency t : ℝ) (h : a^2+b^2=1) :
 75359      pairFlow a b frequency t*(pairFlow a b frequency t)ᴴ=1 := by
 75360    rw [pair_flow_adjoint,pair_flow_group a b frequency t (-t) h,add_neg_cancel,pair_flow_zero]
 75361  
 75362  theorem pair_hamiltonian_commutes (a b frequency t : ℝ) :
 75363      pairHamiltonian a b frequency*pairFlow a b frequency t=
 75364        pairFlow a b frequency t*pairHamiltonian a b frequency := by
 75365    simp only [pairHamiltonian,pairFlow,mul_add,add_mul,smul_mul_assoc,mul_smul_comm,
 75366      smul_smul,one_mul,mul_one]
 75367    ext i j
 75368    simp only [Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 75369    ring
 75370  
 75371  theorem pair_energy_conserved (a b frequency t : ℝ) (h : a^2+b^2=1) :
 75372      (pairFlow a b frequency t)ᴴ*pairHamiltonian a b frequency*pairFlow a b frequency t=
 75373        pairHamiltonian a b frequency := by
 75374    rw [Matrix.mul_assoc,pair_hamiltonian_commutes,←Matrix.mul_assoc,pair_flow_adjoint_mul a b frequency t h,one_mul]
 75375  
 75376  #print axioms axis_hermitian
 75377  #print axioms axis_square
 75378  #print axioms pair_hamiltonian_hermitian
 75379  #print axioms axis_polynomial_product
 75380  #print axioms pair_flow_zero
 75381  #print axioms pair_flow_group
 75382  #print axioms pair_flow_adjoint
 75383  #print axioms pair_flow_adjoint_mul
 75384  #print axioms pair_flow_mul_adjoint
 75385  #print axioms pair_hamiltonian_commutes
 75386  #print axioms pair_energy_conserved
 75387  end
 75388  end ChatgptAudit.Unitary022
 75389  ''',
 75390      "TGLExt/TwoLevelSchrodinger.lean":
 75391  r'''-- ---------------------------------------------------------------------
 75392  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75393  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75394  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75395  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75396  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75397  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75398  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75399  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75400  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75401  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75402  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75403  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75404  -- ---------------------------------------------------------------------
 75405  import TGLExt.HermitianTwoLevelFlow
 75406  import Mathlib.Analysis.Complex.RealDeriv
 75407  
 75408  set_option autoImplicit false
 75409  set_option maxHeartbeats 7500000
 75410  namespace ChatgptAudit.Unitary022
 75411  open Matrix Filter Topology Set
 75412  noncomputable section
 75413  
 75414  def flowVelocity (a b frequency t : ℝ) : PairMatrix :=
 75415    (-frequency*Real.sin (frequency*t):ℂ) • 1+
 75416      (-Complex.I*(frequency*Real.cos (frequency*t):ℂ)) • axisHamiltonian a b
 75417  
 75418  theorem frequency_cos_derivative (frequency t : ℝ) :
 75419      HasDerivAt (fun s => Real.cos (frequency*s)) (-frequency*Real.sin (frequency*t)) t := by
 75420    convert ((hasDerivAt_id t).const_mul frequency).cos using 1 <;> first | rfl | (dsimp; ring)
 75421  
 75422  theorem frequency_sin_derivative (frequency t : ℝ) :
 75423      HasDerivAt (fun s => Real.sin (frequency*s)) (frequency*Real.cos (frequency*t)) t := by
 75424    convert ((hasDerivAt_id t).const_mul frequency).sin using 1 <;> first | rfl | (dsimp; ring)
 75425  
 75426  theorem pair_flow_derivative (a b frequency t : ℝ) (i j : Fin 2) :
 75427      HasDerivAt (fun s => pairFlow a b frequency s i j) (flowVelocity a b frequency t i j) t := by
 75428    have hh :=
 75429      (((frequency_cos_derivative frequency t).ofReal_comp.mul_const ((1:PairMatrix) i j)).add
 75430        (((frequency_sin_derivative frequency t).ofReal_comp.const_mul (-Complex.I)).mul_const
 75431          (axisHamiltonian a b i j)))
 75432    convert hh using 1 <;> first | rfl | (simp [flowVelocity])
 75433  
 75434  theorem velocity_is_schrodinger (a b frequency t : ℝ) (h : a^2+b^2=1) :
 75435      flowVelocity a b frequency t=
 75436        (-Complex.I) • (pairHamiltonian a b frequency*pairFlow a b frequency t) := by
 75437    simp only [flowVelocity,pairHamiltonian,pairFlow,mul_add,smul_mul_assoc,mul_smul_comm,
 75438      mul_one,axis_square a b h,smul_smul,smul_add]
 75439    ext i j
 75440    simp only [Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 75441    linear_combination -(frequency:ℂ)*(Real.sin (frequency*t):ℂ)*(1:PairMatrix) i j*Complex.I_sq
 75442  
 75443  theorem pair_flow_schrodinger (a b frequency t : ℝ) (h : a^2+b^2=1) (i j : Fin 2) :
 75444      HasDerivAt (fun s => pairFlow a b frequency s i j)
 75445        (((-Complex.I) • (pairHamiltonian a b frequency*pairFlow a b frequency t)) i j) t := by
 75446    rw [← velocity_is_schrodinger a b frequency t h]
 75447    exact pair_flow_derivative a b frequency t i j
 75448  
 75449  def initialPair (u v : ℝ) : Fin 2 → ℂ := ![(u:ℂ),(v:ℂ)]
 75450  def evolvedPair (a b frequency u v t : ℝ) : Fin 2 → ℂ :=
 75451    pairFlow a b frequency t *ᵥ initialPair u v
 75452  
 75453  theorem evolved_pair_zero (a b frequency u v : ℝ) :
 75454      evolvedPair a b frequency u v 0=initialPair u v := by
 75455    simp [evolvedPair,pair_flow_zero]
 75456  
 75457  theorem evolved_pair_first (a b frequency u v t : ℝ) :
 75458      evolvedPair a b frequency u v t 0=
 75459        (u*Real.cos (frequency*t):ℂ)-Complex.I*((a*u+b*v)*Real.sin (frequency*t):ℂ) := by
 75460    simp [evolvedPair,pairFlow,axisHamiltonian,initialPair,Matrix.mulVec,dotProduct,Fin.sum_univ_two]
 75461    ring
 75462  
 75463  theorem evolved_pair_second (a b frequency u v t : ℝ) :
 75464      evolvedPair a b frequency u v t 1=
 75465        (v*Real.cos (frequency*t):ℂ)-Complex.I*((b*u-a*v)*Real.sin (frequency*t):ℂ) := by
 75466    simp [evolvedPair,pairFlow,axisHamiltonian,initialPair,Matrix.mulVec,dotProduct,Fin.sum_univ_two]
 75467    ring
 75468  
 75469  #print axioms frequency_cos_derivative
 75470  #print axioms frequency_sin_derivative
 75471  #print axioms pair_flow_derivative
 75472  #print axioms velocity_is_schrodinger
 75473  #print axioms pair_flow_schrodinger
 75474  #print axioms evolved_pair_zero
 75475  #print axioms evolved_pair_first
 75476  #print axioms evolved_pair_second
 75477  end
 75478  end ChatgptAudit.Unitary022
 75479  ''',
 75480      "TGLExt/UnitaryClausiusBridge.lean":
 75481  r'''-- ---------------------------------------------------------------------
 75482  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75483  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75484  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75485  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75486  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75487  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75488  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75489  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75490  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75491  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75492  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75493  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75494  -- ---------------------------------------------------------------------
 75495  import TGLExt.UnitaryEntropyResponse
 75496  
 75497  set_option autoImplicit false
 75498  set_option maxHeartbeats 8500000
 75499  namespace ChatgptAudit.Unitary022
 75500  open Matrix Filter Topology Set ChatgptAudit.Micro021 ChatgptAudit.Flow019 ChatgptAudit.Flow020
 75501  open scoped ContDiff Matrix.Norms.Elementwise
 75502  noncomputable section
 75503  
 75504  theorem unitary_matching_gives_clausius (a b frequency u v : ℝ)
 75505      (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) (rate eta : ℝ) (area heat : ℝ → ℝ)
 75506      (hheat : Tendsto (fun t => microscopicHeatError (unitaryStateCurve a b frequency u v hs)
 75507        rate heat t/t^2) (𝓝[<] 0) (𝓝 0))
 75508      (harea : Tendsto (fun t => microscopicAreaError (unitaryStateCurve a b frequency u v hs)
 75509        eta area t/t^2) (𝓝[<] 0) (𝓝 0)) :
 75510      Tendsto (fun t => horizonBalancePrimitive rate eta area heat t/t^2) (𝓝[<] 0) (𝓝 0) := by
 75511    have hh := microscopic_residual_coefficient (unitaryStateCurve a b frequency u v hs)
 75512      (base_weights_positive u v hu hv) rate eta area heat hheat harea
 75513    have hf : diagonalFisher (baseWeights u v) ((unitaryStateCurve a b frequency u v hs).tangent 0)=0 := by
 75514      simp [unitaryStateCurve,pairTangent,diagonalFisher]
 75515    rw [hf] at hh
 75516    simpa only [zero_div,mul_zero] using hh
 75517  
 75518  theorem unitary_heat_matching_requires_matter
 75519      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 75520      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4)
 75521      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 75522      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 75523      (a b frequency u v rate : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) (hrate : rate≠0)
 75524      (hheat : Tendsto (fun t => microscopicHeatError (unitaryStateCurve a b frequency u v hs)
 75525        rate (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0)) :
 75526      tensorQuad (T x) direction= -unitaryResponse a b frequency u v/Real.pi := by
 75527    have hl := unitary_heat_error_limit a b frequency u v rate hs hu hv
 75528      (constructedHeat P T rate hU hg hT) (-rate*tensorQuad (T x) direction/2)
 75529      (constructed_heat_quadratic_limit P T rate hU hg hT)
 75530    have he := tendsto_nhds_unique hl hheat
 75531    have hx : rate*(Real.pi*tensorQuad (T x) direction+unitaryResponse a b frequency u v)=0 := by
 75532      field_simp [Real.pi_ne_zero] at he
 75533      nlinarith only [he]
 75534    have hh := (mul_eq_zero.mp hx).resolve_left hrate
 75535    apply (eq_div_iff Real.pi_ne_zero).mpr
 75536    nlinarith only [hh]
 75537  
 75538  theorem positive_response_blocks_nonnegative_heat_matching
 75539      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 75540      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4)
 75541      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 75542      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 75543      (a b frequency u v rate : ℝ) (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) (hrate : rate≠0)
 75544      (hL : 0<unitaryResponse a b frequency u v) (hTnull : 0≤tensorQuad (T x) direction) :
 75545      ¬Tendsto (fun t => microscopicHeatError (unitaryStateCurve a b frequency u v hs)
 75546        rate (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 75547    intro hh
 75548    have he := unitary_heat_matching_requires_matter P T hU hg hT a b frequency u v rate
 75549      hs hu hv hrate hh
 75550    have hn : -unitaryResponse a b frequency u v/Real.pi<0 :=
 75551      div_neg_of_neg_of_pos (neg_lt_zero.mpr hL) Real.pi_pos
 75552    rw [←he] at hn
 75553    exact (not_lt_of_ge hTnull) hn
 75554  
 75555  structure UnitaryScreenMatching
 75556      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 75557      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4) (rate eta : ℝ)
 75558      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 75559      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U) where
 75560    axis_a : ℝ
 75561    axis_b : ℝ
 75562    frequency : ℝ
 75563    initial_u : ℝ
 75564    initial_v : ℝ
 75565    axis_normalized : axis_a^2+axis_b^2=1
 75566    initial_normalized : initial_u^2+initial_v^2=1
 75567    positive_u : 0 < initial_u
 75568    positive_v : 0 < initial_v
 75569    heat_matching : Tendsto (fun t => microscopicHeatError
 75570      (unitaryStateCurve axis_a axis_b frequency initial_u initial_v initial_normalized) rate
 75571      (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0)
 75572    area_matching : Tendsto (fun t => microscopicAreaError
 75573      (unitaryStateCurve axis_a axis_b frequency initial_u initial_v initial_normalized) eta
 75574      (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0)
 75575  
 75576  theorem unitary_screen_matching_produces_clausius
 75577      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x direction : Coordinate4}
 75578      (P : EquilibriumScreenData U g Gamma x direction) (T : TensorField4) (rate eta : ℝ)
 75579      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 75580      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 75581      (M : UnitaryScreenMatching P T rate eta hU hg hT) :
 75582      Tendsto (fun t => horizonBalancePrimitive rate eta (inducedArea g P.curve P.screen.vectors)
 75583        (constructedHeat P T rate hU hg hT) t/t^2) (𝓝[<] 0) (𝓝 0) :=
 75584    unitary_matching_gives_clausius M.axis_a M.axis_b M.frequency M.initial_u M.initial_v
 75585      M.initial_normalized M.positive_u M.positive_v rate eta _ _ M.heat_matching M.area_matching
 75586  
 75587  theorem einstein_from_unitary_microscopic_matching
 75588      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 75589      (A B T : TensorField4) (rate eta : ℝ) (hrate : rate≠0) (heta : eta≠0)
 75590      (hAB : ∀ x∈U, A x*B x=1) (hBA : ∀ x∈U, B x*A x=1)
 75591      (hA : SmoothMatrixOn U A) (hB : SmoothMatrixOn U B)
 75592      (hT : ∀ i j, DifferentiableOn ℝ (fun y => T y i j) U)
 75593      (hsT : ∀ x∈U, (T x)ᵀ=T x)
 75594      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField B)
 75595        (frameLeviCivita A B) T x j=0)
 75596      (hmatch : ∀ x (hx : x∈U) direction (hv : direction≠0)
 75597        (hn : tensorQuad (frameMetricField A x) direction=0),
 75598        Nonempty (UnitaryScreenMatching
 75599          (localEquilibriumScreen U hU A B hAB hBA hA hB x direction hx hv hn)
 75600          T rate eta hU (frame_metric_smooth U A hA) hT)) :
 75601      ∃ cosmological : ℝ, ∀ x∈U,
 75602        frameEinsteinTensor A B x+cosmological • frameMetricField A x=(2*Real.pi/eta) • T x := by
 75603    apply einstein_from_constructed_clausius U hU A B hAB hBA hA hB T hT rate eta
 75604      hconn hrate heta hsT hdT
 75605    intro x hx direction hv hn
 75606    obtain ⟨M⟩ := hmatch x hx direction hv hn
 75607    exact unitary_screen_matching_produces_clausius
 75608      (localEquilibriumScreen U hU A B hAB hBA hA hB x direction hx hv hn)
 75609      T rate eta hU (frame_metric_smooth U A hA) hT M
 75610  
 75611  #print axioms unitary_matching_gives_clausius
 75612  #print axioms unitary_heat_matching_requires_matter
 75613  #print axioms positive_response_blocks_nonnegative_heat_matching
 75614  #print axioms unitary_screen_matching_produces_clausius
 75615  #print axioms einstein_from_unitary_microscopic_matching
 75616  end
 75617  end ChatgptAudit.Unitary022
 75618  ''',
 75619      "TGLExt/UnitaryEntropyResponse.lean":
 75620  r'''-- ---------------------------------------------------------------------
 75621  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75622  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75623  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75624  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75625  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75626  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75627  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75628  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75629  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75630  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75631  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75632  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75633  -- ---------------------------------------------------------------------
 75634  import TGLExt.UnitaryMarginalDynamics
 75635  
 75636  set_option autoImplicit false
 75637  set_option maxHeartbeats 7000000
 75638  namespace ChatgptAudit.Unitary022
 75639  open Matrix Filter Topology Set ChatgptAudit.Micro021
 75640  noncomputable section
 75641  
 75642  def unitaryResponse (a b frequency u v : ℝ) : ℝ :=
 75643    frequency^2*transferCoefficient a b u v*Real.log (v^2/u^2)
 75644  
 75645  theorem unitary_modular_increment (a b frequency u v t : ℝ) (hu : 0<u) (hv : 0<v) :
 75646      modularIncrement (baseWeights u v) (pairWeights a b frequency u v t)=
 75647        transferCoefficient a b u v*Real.sin (frequency*t)^2*Real.log (v^2/u^2) := by
 75648    rw [Real.log_div (pow_ne_zero 2 (ne_of_gt hv)) (pow_ne_zero 2 (ne_of_gt hu))]
 75649    simp only [modularIncrement,Fin.sum_univ_two,baseWeights,pairWeights,
 75650      Matrix.cons_val_zero,Matrix.cons_val_one]
 75651    ring
 75652  
 75653  theorem unitary_modular_quadratic_limit (a b frequency u v : ℝ) (hu : 0<u) (hv : 0<v) :
 75654      Tendsto (fun t => modularIncrement (baseWeights u v) (pairWeights a b frequency u v t)/t^2)
 75655        (𝓝[<] (0:ℝ)) (𝓝 (unitaryResponse a b frequency u v)) := by
 75656    have hl := ((frequency_sin_square_limit frequency).const_mul
 75657      (transferCoefficient a b u v)).mul_const (Real.log (v^2/u^2))
 75658    have he : (fun t => modularIncrement (baseWeights u v) (pairWeights a b frequency u v t)/t^2)=
 75659        (fun t => (transferCoefficient a b u v*(Real.sin (frequency*t)^2/t^2))*Real.log (v^2/u^2)) := by
 75660      funext t
 75661      rw [unitary_modular_increment a b frequency u v t hu hv]
 75662      ring
 75663    rw [he]
 75664    simpa only [unitaryResponse,mul_comm] using hl
 75665  
 75666  theorem unitary_entropy_quadratic_limit (a b frequency u v : ℝ)
 75667      (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) :
 75668      Tendsto (fun t => (finiteEntropy (pairWeights a b frequency u v t)-finiteEntropy (baseWeights u v))/t^2)
 75669        (𝓝[<] (0:ℝ)) (𝓝 (unitaryResponse a b frequency u v)) := by
 75670    have hl := (unitary_modular_quadratic_limit a b frequency u v hu hv).sub
 75671      (unitary_relative_entropy_quadratic_zero a b frequency u v hs hu hv)
 75672    have he : (fun t => (finiteEntropy (pairWeights a b frequency u v t)-finiteEntropy (baseWeights u v))/t^2)=
 75673        (fun t => modularIncrement (baseWeights u v) (pairWeights a b frequency u v t)/t^2-
 75674          diagonalRelativeEntropy (pairWeights a b frequency u v t) (baseWeights u v)/t^2) := by
 75675      funext t
 75676      rw [relative_entropy_identity]
 75677      ring
 75678    rw [he]
 75679    simpa only [sub_zero] using hl
 75680  
 75681  theorem unitary_marginal_modular_trace (a b frequency u v t : ℝ) (h : a^2+b^2=1) :
 75682      (modularIncrement (baseWeights u v) (pairWeights a b frequency u v t):ℂ)=
 75683        Matrix.trace ((partialTraceRight (correlatedDensity (evolvedPair a b frequency u v t))-
 75684          Matrix.diagonal (fun i => (baseWeights u v i:ℂ)))*diagonalModularGenerator (baseWeights u v)) := by
 75685    rw [correlated_right_reduction _ _ (pair_amplitude_weights a b frequency u v t h)]
 75686    have hm := modular_increment_is_generator_trace (baseWeights u v) (pairWeights a b frequency u v t)
 75687    have he : Matrix.diagonal (fun i => ((pairWeights a b frequency u v t i-baseWeights u v i:ℝ):ℂ))=
 75688        Matrix.diagonal (fun i => (pairWeights a b frequency u v t i:ℂ))-
 75689          Matrix.diagonal (fun i => (baseWeights u v i:ℂ)) := by
 75690      ext i j
 75691      by_cases hij : i=j
 75692      · subst j
 75693        simp
 75694      · simp [Matrix.diagonal_apply_ne _ hij]
 75695    rw [he] at hm
 75696    exact hm
 75697  
 75698  theorem unitary_heat_error_limit (a b frequency u v rate : ℝ)
 75699      (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) (heat : ℝ → ℝ) (coefficient : ℝ)
 75700      (hq : Tendsto (fun t => heat t/t^2) (𝓝[<] (0:ℝ)) (𝓝 coefficient)) :
 75701      Tendsto (fun t => microscopicHeatError (unitaryStateCurve a b frequency u v hs) rate heat t/t^2)
 75702        (𝓝[<] (0:ℝ)) (𝓝 (coefficient-rate/(2*Real.pi)*unitaryResponse a b frequency u v)) := by
 75703    have hl := hq.sub ((unitary_modular_quadratic_limit a b frequency u v hu hv).const_mul
 75704      (rate/(2*Real.pi)))
 75705    have he : (fun t => microscopicHeatError (unitaryStateCurve a b frequency u v hs) rate heat t/t^2)=
 75706        (fun t => heat t/t^2-rate/(2*Real.pi)*
 75707          (modularIncrement (baseWeights u v) (pairWeights a b frequency u v t)/t^2)) := by
 75708      funext t
 75709      dsimp [microscopicHeatError,unitaryStateCurve]
 75710      ring
 75711    rw [he]
 75712    exact hl
 75713  
 75714  #print axioms unitary_modular_increment
 75715  #print axioms unitary_modular_quadratic_limit
 75716  #print axioms unitary_entropy_quadratic_limit
 75717  #print axioms unitary_marginal_modular_trace
 75718  #print axioms unitary_heat_error_limit
 75719  end
 75720  end ChatgptAudit.Unitary022
 75721  ''',
 75722      "TGLExt/UnitaryMarginalDynamics.lean":
 75723  r'''-- ---------------------------------------------------------------------
 75724  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75725  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75726  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75727  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75728  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75729  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75730  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75731  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75732  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75733  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 75734  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 75735  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 75736  -- ---------------------------------------------------------------------
 75737  import TGLExt.CorrelatedUnitaryState
 75738  
 75739  set_option autoImplicit false
 75740  set_option maxHeartbeats 7000000
 75741  namespace ChatgptAudit.Unitary022
 75742  open Matrix Filter Topology Set ChatgptAudit.Micro021
 75743  noncomputable section
 75744  
 75745  def pairTangent (a b frequency u v t : ℝ) : Fin 2 → ℝ :=
 75746    ![2*frequency*transferCoefficient a b u v*Real.sin (frequency*t)*Real.cos (frequency*t),
 75747      -(2*frequency*transferCoefficient a b u v*Real.sin (frequency*t)*Real.cos (frequency*t))]
 75748  
 75749  theorem pair_weights_derivative (a b frequency u v t : ℝ) (i : Fin 2) :
 75750      HasDerivAt (fun s => pairWeights a b frequency u v s i) (pairTangent a b frequency u v t i) t := by
 75751    fin_cases i
 75752    · have hh := (((frequency_sin_derivative frequency t).pow 2).const_mul
 75753        (transferCoefficient a b u v)).const_add (u^2)
 75754      convert hh using 1 <;> first | rfl | (dsimp [pairWeights,pairTangent]; ring)
 75755    · have hh := (hasDerivAt_const t (v^2)).sub
 75756        (((frequency_sin_derivative frequency t).pow 2).const_mul (transferCoefficient a b u v))
 75757      convert hh using 1 <;> first | rfl | (dsimp [pairWeights,pairTangent]; ring)
 75758  
 75759  theorem pair_weights_at_zero (a b frequency u v : ℝ) :
 75760      pairWeights a b frequency u v 0=baseWeights u v := by
 75761    simp [pairWeights,baseWeights]
 75762  
 75763  theorem pair_tangent_at_zero (a b frequency u v : ℝ) :
 75764      pairTangent a b frequency u v 0=0 := by
 75765    ext i
 75766    fin_cases i <;> simp [pairTangent]
 75767  
 75768  def unitaryStateCurve (a b frequency u v : ℝ) (hs : u^2+v^2=1) :
 75769      DiagonalStateCurve (baseWeights u v) where
 75770    weights := pairWeights a b frequency u v
 75771    tangent := pairTangent a b frequency u v
 75772    at_zero := fun i => congrFun (pair_weights_at_zero a b frequency u v) i
 75773    trace_one := fun t => pair_weights_normalized a b frequency u v t hs
 75774    derivative_zero := fun i => pair_weights_derivative a b frequency u v 0 i
 75775    derivative_past := by
 75776      filter_upwards [] with t
 75777      exact pair_weights_derivative a b frequency u v t
 75778    tangent_continuous := by
 75779      intro i
 75780      fin_cases i <;> dsimp [pairTangent] <;> fun_prop
 75781  
 75782  theorem base_weights_positive (u v : ℝ) (hu : 0<u) (hv : 0<v) :
 75783      ∀ i, 0<baseWeights u v i := by
 75784    intro i
 75785    fin_cases i <;> dsimp [baseWeights] <;> positivity
 75786  
 75787  theorem unitary_weights_positive_near (a b frequency u v : ℝ)
 75788      (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) :
 75789      ∀ᶠ t in 𝓝 (0:ℝ), ∀ i, 0<pairWeights a b frequency u v t i :=
 75790    state_curve_positive_near (unitaryStateCurve a b frequency u v hs) (base_weights_positive u v hu hv)
 75791  
 75792  theorem unitary_relative_entropy_quadratic_zero (a b frequency u v : ℝ)
 75793      (hs : u^2+v^2=1) (hu : 0<u) (hv : 0<v) :
 75794      Tendsto (fun t => diagonalRelativeEntropy (pairWeights a b frequency u v t) (baseWeights u v)/t^2)
 75795        (𝓝[<] 0) (𝓝 0) := by
 75796    apply (relative_entropy_quadratic_zero_iff (unitaryStateCurve a b frequency u v hs)
 75797      (base_weights_positive u v hu hv)).mpr
 75798    exact pair_tangent_at_zero a b frequency u v
 75799  
 75800  theorem frequency_sin_slope (frequency : ℝ) :
 75801      Tendsto (fun t => Real.sin (frequency*t)/t) (𝓝[<] (0:ℝ)) (𝓝 frequency) := by
 75802    have hd : HasDerivAt (fun t => Real.sin (frequency*t)) frequency 0 := by
 75803      simpa using frequency_sin_derivative frequency 0
 75804    simpa only [zero_add,mul_zero,Real.sin_zero,sub_zero,smul_eq_mul,div_eq_mul_inv,mul_comm]
 75805      using hd.tendsto_slope_zero_left
 75806  
 75807  theorem frequency_sin_square_limit (frequency : ℝ) :
 75808      Tendsto (fun t => Real.sin (frequency*t)^2/t^2) (𝓝[<] (0:ℝ)) (𝓝 (frequency^2)) := by
 75809    simpa only [div_pow] using (frequency_sin_slope frequency).pow 2
 75810  
 75811  theorem unitary_first_weight_response (a b frequency u v : ℝ) :
 75812      Tendsto (fun t => (pairWeights a b frequency u v t 0-u^2)/t^2)
 75813        (𝓝[<] (0:ℝ)) (𝓝 (frequency^2*transferCoefficient a b u v)) := by
 75814    have hl := (frequency_sin_square_limit frequency).const_mul (transferCoefficient a b u v)
 75815    have he : (fun t => (pairWeights a b frequency u v t 0-u^2)/t^2)=
 75816        (fun t => transferCoefficient a b u v*(Real.sin (frequency*t)^2/t^2)) := by
 75817      funext t
 75818      dsimp [pairWeights]
 75819      ring
 75820    rw [he]
 75821    simpa only [mul_comm] using hl
 75822  
 75823  #print axioms pair_weights_derivative
 75824  #print axioms pair_weights_at_zero
 75825  #print axioms pair_tangent_at_zero
 75826  #print axioms unitaryStateCurve
 75827  #print axioms base_weights_positive
 75828  #print axioms unitary_weights_positive_near
 75829  #print axioms unitary_relative_entropy_quadratic_zero
 75830  #print axioms frequency_sin_slope
 75831  #print axioms frequency_sin_square_limit
 75832  #print axioms unitary_first_weight_response
 75833  end
 75834  end ChatgptAudit.Unitary022
 75835  ''',
 75836      "TGLExt/UnitaryResponseControls.lean":
 75837  r'''-- ---------------------------------------------------------------------
 75838  -- PEDRA DA BANCADA CHATGPT — ENTREGA_022 (05-06/09/2026), transposta em 06/09/2026
 75839  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 75840  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 75841  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 75842  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 75843  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 75844  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 75845  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 75846  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 75847  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
````
