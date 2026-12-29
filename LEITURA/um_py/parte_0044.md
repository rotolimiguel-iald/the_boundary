<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 44 de 484 · reading edition, part 44 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 54.733 a 56.089 do um.py; bytes [3131327, 3201757) da fonte (o original exato desta faixa: `curl -L -r 3131327-3201756 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0043.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0045.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0044.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 54733  r'''-- ---------------------------------------------------------------------
 54734  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 54735  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 54736  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 54737  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 54738  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 54739  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 54740  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 54741  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 54742  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 54743  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 54744  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 54745  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 54746  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54747  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54748  -- ---------------------------------------------------------------------
 54749  import TGLExt.SummableLikelihoodGenerator
 54750  
 54751  set_option autoImplicit false
 54752  set_option maxHeartbeats 1600000
 54753  namespace ChatgptAudit.Cocycle030
 54754  open Matrix Filter Topology Set TGLExt ChatgptAudit.Response028
 54755    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 54756  noncomputable section
 54757  
 54758  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 54759    NormedAlgebra.restrictScalars ℚ ℂ _
 54760  
 54761  local instance (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 54762    IsScalarTower.restrictScalars ℚ ℂ _
 54763  
 54764  def likelihoodCocycle (b : SummableAmplitude) (t s : ℝ) :
 54765      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 54766    NormedSpace.exp (((s : ℂ)*Complex.I) • likelihoodGenerator b t)
 54767  
 54768  def likelihoodPrefixCocycle (b : SummableAmplitude) (t s : ℝ) (N : ℕ) :
 54769      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 54770    NormedSpace.exp (((s : ℂ)*Complex.I) • likelihoodPrefix b t N)
 54771  
 54772  def likelihoodFilter (b : SummableAmplitude) (t : ℝ) :
 54773      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 54774    NormedSpace.exp ((1/2 : ℂ) • likelihoodGenerator b t)
 54775  
 54776  theorem likelihood_prefix_selfadjoint (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 54777      IsSelfAdjoint (likelihoodPrefix b t N) := by
 54778    change star (∑ n∈Finset.range (N+1), likelihoodTerm b t n)=_
 54779    simp only [star_sum,(likelihood_term_selfadjoint b t _).star_eq]
 54780    rfl
 54781  
 54782  theorem likelihood_cocycle_unitary (b : SummableAmplitude) (t s : ℝ) :
 54783      likelihoodCocycle b t s∈unitary _ :=
 54784    NormedSpace.exp_mem_unitary_of_mem_skewAdjoint
 54785      ((likelihood_generator_selfadjoint b t).smul_mem_skewAdjoint
 54786        (by simp : star ((s : ℂ)*Complex.I)= -((s : ℂ)*Complex.I)))
 54787  
 54788  theorem likelihood_cocycle_zero (b : SummableAmplitude) (t : ℝ) :
 54789      likelihoodCocycle b t 0=1 := by simp [likelihoodCocycle]
 54790  
 54791  theorem likelihood_cocycle_reference (b : SummableAmplitude) (s : ℝ) :
 54792      likelihoodCocycle b 0 s=1 := by simp [likelihoodCocycle,likelihood_generator_zero]
 54793  
 54794  theorem likelihood_cocycle_group (b : SummableAmplitude) (t s r : ℝ) :
 54795      likelihoodCocycle b t (s+r)=likelihoodCocycle b t s*likelihoodCocycle b t r := by
 54796    have h : Commute (((s : ℂ)*Complex.I) • likelihoodGenerator b t)
 54797        (((r : ℂ)*Complex.I) • likelihoodGenerator b t) :=
 54798      ((Commute.refl _).smul_left _).smul_right _
 54799    unfold likelihoodCocycle
 54800    rw [←NormedSpace.exp_add_of_commute h,←add_smul]
 54801    congr 2
 54802    push_cast
 54803    ring
 54804  
 54805  theorem likelihood_cocycle_star (b : SummableAmplitude) (t s : ℝ) :
 54806      star (likelihoodCocycle b t s)=likelihoodCocycle b t (-s) := by
 54807    simp only [likelihoodCocycle,NormedSpace.star_exp,star_smul,
 54808      (likelihood_generator_selfadjoint b t).star_eq,star_mul,Complex.star_def,
 54809      Complex.conj_ofReal,Complex.conj_I,Complex.ofReal_neg,neg_mul]
 54810    congr 1
 54811    congr 1
 54812    ring
 54813  
 54814  theorem likelihood_cocycle_inverse (b : SummableAmplitude) (t s : ℝ) :
 54815      likelihoodCocycle b t s*likelihoodCocycle b t (-s)=1 := by
 54816    rw [←likelihood_cocycle_group,add_neg_cancel,likelihood_cocycle_zero]
 54817  
 54818  theorem likelihood_cocycle_continuous (b : SummableAmplitude) (t : ℝ) :
 54819      Continuous (likelihoodCocycle b t) := by
 54820    unfold likelihoodCocycle
 54821    fun_prop
 54822  
 54823  theorem likelihood_cocycle_mem_factor (b : SummableAmplitude) (t s : ℝ) :
 54824      likelihoodCocycle b t s∈theFactorObject thirdThermalReference := by
 54825    apply NormedSpace.exp_mem (R := ℂ) (s := (theFactorObject thirdThermalReference).toStarSubalgebra)
 54826      (factor_norm_closed _)
 54827    exact (theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem
 54828      (likelihood_generator_mem_factor b t) _
 54829  
 54830  theorem likelihood_cocycle_modular_fixed (b : SummableAmplitude) (t s r : ℝ) :
 54831      modularConjugation thirdThermalReference r (likelihoodCocycle b t s)=likelihoodCocycle b t s := by
 54832    unfold likelihoodCocycle
 54833    rw [NormedSpace.map_exp (modularConjugation thirdThermalReference r)
 54834      (modular_conjugation_continuous _ r),map_smul,likelihood_generator_modular_fixed]
 54835  
 54836  theorem likelihood_cocycle_twisted (b : SummableAmplitude) (t s r : ℝ) :
 54837      likelihoodCocycle b t (s+r)=likelihoodCocycle b t s*
 54838        modularConjugation thirdThermalReference s (likelihoodCocycle b t r) := by
 54839    rw [likelihood_cocycle_modular_fixed,likelihood_cocycle_group]
 54840  
 54841  theorem likelihood_prefix_cocycle_limit (b : SummableAmplitude) (t s : ℝ) :
 54842      Tendsto (likelihoodPrefixCocycle b t s) atTop (𝓝 (likelihoodCocycle b t s)) := by
 54843    exact NormedSpace.exp_continuous.continuousAt.tendsto.comp
 54844      (tendsto_const_nhds.smul (likelihood_prefix_tendsto b t))
 54845  
 54846  theorem likelihood_filter_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 54847      IsSelfAdjoint (likelihoodFilter b t) := by
 54848    change star (likelihoodFilter b t)=likelihoodFilter b t
 54849    simp [likelihoodFilter,NormedSpace.star_exp,star_smul,(likelihood_generator_selfadjoint b t).star_eq]
 54850  
 54851  theorem likelihood_filter_mem_factor (b : SummableAmplitude) (t : ℝ) :
 54852      likelihoodFilter b t∈theFactorObject thirdThermalReference := by
 54853    apply NormedSpace.exp_mem (R := ℂ) (s := (theFactorObject thirdThermalReference).toStarSubalgebra)
 54854      (factor_norm_closed _)
 54855    exact (theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem
 54856      (likelihood_generator_mem_factor b t) _
 54857  
 54858  theorem likelihood_filter_modular_fixed (b : SummableAmplitude) (t s : ℝ) :
 54859      modularConjugation thirdThermalReference s (likelihoodFilter b t)=likelihoodFilter b t := by
 54860    unfold likelihoodFilter
 54861    rw [NormedSpace.map_exp (modularConjugation thirdThermalReference s)
 54862      (modular_conjugation_continuous _ s),map_smul,likelihood_generator_modular_fixed]
 54863  
 54864  theorem likelihood_filter_prefix_limit (b : SummableAmplitude) (t : ℝ) :
 54865      Tendsto (fun N => NormedSpace.exp ((1/2 : ℂ) • likelihoodPrefix b t N)) atTop
 54866        (𝓝 (likelihoodFilter b t)) :=
 54867    NormedSpace.exp_continuous.continuousAt.tendsto.comp
 54868      (tendsto_const_nhds.smul (likelihood_prefix_tendsto b t))
 54869  
 54870  theorem likelihood_filter_square (b : SummableAmplitude) (t : ℝ) :
 54871      likelihoodFilter b t*likelihoodFilter b t=NormedSpace.exp (likelihoodGenerator b t) := by
 54872    unfold likelihoodFilter
 54873    rw [←NormedSpace.exp_add_of_commute (Commute.refl _),←add_smul]
 54874    norm_num
 54875  
 54876  theorem likelihood_filter_zero (b : SummableAmplitude) : likelihoodFilter b 0=1 := by
 54877    simp [likelihoodFilter,likelihood_generator_zero]
 54878  
 54879  #print axioms likelihoodCocycle
 54880  #print axioms likelihoodFilter
 54881  #print axioms likelihood_prefix_selfadjoint
 54882  #print axioms likelihood_cocycle_unitary
 54883  #print axioms likelihood_cocycle_zero
 54884  #print axioms likelihood_cocycle_reference
 54885  #print axioms likelihood_cocycle_group
 54886  #print axioms likelihood_cocycle_star
 54887  #print axioms likelihood_cocycle_inverse
 54888  #print axioms likelihood_cocycle_continuous
 54889  #print axioms likelihood_cocycle_mem_factor
 54890  #print axioms likelihood_cocycle_modular_fixed
 54891  #print axioms likelihood_cocycle_twisted
 54892  #print axioms likelihood_prefix_cocycle_limit
 54893  #print axioms likelihood_filter_selfadjoint
 54894  #print axioms likelihood_filter_mem_factor
 54895  #print axioms likelihood_filter_modular_fixed
 54896  #print axioms likelihood_filter_prefix_limit
 54897  #print axioms likelihood_filter_square
 54898  #print axioms likelihood_filter_zero
 54899  end
 54900  end ChatgptAudit.Cocycle030
 54901  ''',
 54902      "TGLExt/LikelihoodCocycleControls.lean":
 54903  r'''-- ---------------------------------------------------------------------
 54904  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 54905  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 54906  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 54907  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 54908  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 54909  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 54910  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 54911  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 54912  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 54913  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 54914  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 54915  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 54916  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54917  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54918  -- ---------------------------------------------------------------------
 54919  import TGLExt.LikelihoodStateCovariance
 54920  import TGLExt.SummableGravityControls
 54921  import Mathlib.Analysis.InnerProductSpace.Positive
 54922  import Mathlib.Analysis.SpecialFunctions.Exponential
 54923  import Mathlib.Analysis.Calculus.Deriv.Slope
 54924  import Mathlib.Analysis.Calculus.MeanValue
 54925  
 54926  set_option autoImplicit false
 54927  set_option maxHeartbeats 600000
 54928  namespace ChatgptAudit.Cocycle030
 54929  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Response028
 54930    ChatgptAudit.Micro021 ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 54931  noncomputable section
 54932  
 54933  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 54934    NormedAlgebra.restrictScalars ℚ ℂ _
 54935  
 54936  theorem amplitude_state_norm_continuous (b : SummableAmplitude) (t : ℝ) :
 54937      Continuous (amplitudeState b t) := by
 54938    unfold amplitudeState globalProfileState
 54939    fun_prop
 54940  
 54941  theorem likelihood_prefix_entropy (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 54942      amplitudeState b t (likelihoodPrefix b t N)=
 54943        (prefixRelativeEntropy thirdThermalReference (amplitudeProfile b t) N : ℂ) := by
 54944    rw [likelihood_prefix_local,amplitude_state_local]
 54945    simp only [tState,matrixLogRatio,Matrix.diagonal_apply_eq,prefixRelativeEntropy,
 54946      diagonalRelativeEntropy,Complex.ofReal_sum,Complex.ofReal_mul]
 54947  
 54948  theorem likelihood_generator_entropy (b : SummableAmplitude) (t : ℝ) :
 54949      amplitudeState b t (likelihoodGenerator b t)=(amplitudeRelativeEntropy b t : ℂ) := by
 54950    have ht := (amplitude_state_norm_continuous b t).continuousAt.tendsto.comp
 54951      (likelihood_prefix_tendsto b t)
 54952    have hr := Complex.continuous_ofReal.continuousAt.tendsto.comp (amplitude_relative_tendsto b t)
 54953    have h : Tendsto (fun N => (prefixRelativeEntropy thirdThermalReference
 54954        (amplitudeProfile b t) N : ℂ)) atTop
 54955          (𝓝 (amplitudeState b t (likelihoodGenerator b t))) := by
 54956      simpa only [Function.comp_def,likelihood_prefix_entropy] using ht
 54957    exact tendsto_nhds_unique h hr
 54958  
 54959  theorem likelihood_entropy_nonnegative (b : SummableAmplitude) (t : ℝ) :
 54960      0≤(amplitudeState b t (likelihoodGenerator b t)).re := by
 54961    rw [likelihood_generator_entropy,Complex.ofReal_re]
 54962    exact amplitude_relative_nonnegative b t
 54963  
 54964  theorem likelihood_entropy_bound (b : SummableAmplitude) (t : ℝ) :
 54965      (amplitudeState b t (likelihoodGenerator b t)).re≤
 54966        (9/2)*(regularParameter t)^2*amplitudeSquareMass b := by
 54967    rw [likelihood_generator_entropy,Complex.ofReal_re]
 54968    exact amplitude_relative_bound b t
 54969  
 54970  theorem likelihood_filter_positive (b : SummableAmplitude) (t : ℝ) :
 54971      (likelihoodFilter b t).IsPositive := by
 54972    let Q := NormedSpace.exp ((1/4 : ℂ) • likelihoodGenerator b t)
 54973    have hQ : star Q=Q := by
 54974      simp [Q,NormedSpace.star_exp,star_smul,(likelihood_generator_selfadjoint b t).star_eq]
 54975    have he : star Q*Q=likelihoodFilter b t := by
 54976      rw [hQ]
 54977      dsimp [Q,likelihoodFilter]
 54978      rw [←NormedSpace.exp_add_of_commute (Commute.refl _),←add_smul]
 54979      norm_num
 54980    rw [←he]
 54981    exact ContinuousLinearMap.isPositive_adjoint_comp_self Q
 54982  
 54983  theorem likelihood_filter_invertible (b : SummableAmplitude) (t : ℝ) :
 54984      IsUnit (likelihoodFilter b t) :=
 54985    NormedSpace.isUnit_exp _
 54986  
 54987  theorem zero_amplitude_generator (t : ℝ) : likelihoodGenerator zeroAmplitude t=0 := by
 54988    simp [likelihoodGenerator,likelihoodTerm,zeroAmplitude,site_likelihood_zero]
 54989  
 54990  theorem zero_amplitude_cocycle (t s : ℝ) : likelihoodCocycle zeroAmplitude t s=1 := by
 54991    simp [likelihoodCocycle,zero_amplitude_generator]
 54992  
 54993  theorem generator_zero_forces_reference (b : SummableAmplitude) (t : ℝ)
 54994      (h : likelihoodGenerator b t=0) : amplitudeState b t=omegaState thirdThermalReference := by
 54995    funext A
 54996    rw [likelihood_filter_state]
 54997    have hr : likelihoodFilter b t=1 := by simp [likelihoodFilter,h]
 54998    rw [hr,one_mul,mul_one]
 54999  
 55000  theorem geometric_generator_nonzero (t : ℝ) (ht : t≠0) :
 55001      likelihoodGenerator geometricAmplitude t≠0 := by
 55002    intro h
 55003    exact geometric_state_not_reference t ht (generator_zero_forces_reference _ _ h)
 55004  
 55005  
 55006  def phaseQuadratic (b : SummableAmplitude) (t s : ℝ) :
 55007      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 55008    star (likelihoodCocycle b t s-1)*(likelihoodCocycle b t s-1)
 55009  
 55010  theorem phase_quadratic_positive (b : SummableAmplitude) (t s : ℝ) :
 55011      (phaseQuadratic b t s).IsPositive :=
 55012    ContinuousLinearMap.isPositive_adjoint_comp_self _
 55013  
 55014  theorem phase_quadratic_formula (b : SummableAmplitude) (t s : ℝ) :
 55015      phaseQuadratic b t s=2*1-likelihoodCocycle b t s-star (likelihoodCocycle b t s) := by
 55016    have h := (Unitary.mem_iff.mp (likelihood_cocycle_unitary b t s)).1
 55017    rw [two_mul]
 55018    simp only [phaseQuadratic,star_sub,star_one,sub_mul,mul_sub,one_mul,mul_one,h]
 55019    abel
 55020  
 55021  theorem phase_quadratic_read (b : SummableAmplitude) (t s : ℝ)
 55022      (x : TowerHilbert thirdThermalReference) :
 55023      (inner ℂ x (phaseQuadratic b t s x)).re=‖(likelihoodCocycle b t s-1) x‖^2 := by
 55024    rw [phaseQuadratic,mul_apply_eq_comp,ContinuousLinearMap.star_eq_adjoint,
 55025      ContinuousLinearMap.adjoint_inner_right]
 55026    exact (norm_sq_eq_re_inner (𝕜 := ℂ) ((likelihoodCocycle b t s-1) x)).symm
 55027  
 55028  theorem phase_quadratic_zero (b : SummableAmplitude) (t : ℝ) : phaseQuadratic b t 0=0 := by
 55029    simp [phaseQuadratic,likelihood_cocycle_zero]
 55030  
 55031  theorem phase_quadratic_reference (b : SummableAmplitude) (s : ℝ) : phaseQuadratic b 0 s=0 := by
 55032    simp [phaseQuadratic,likelihood_cocycle_reference]
 55033  
 55034  theorem likelihood_cocycle_derivative_zero (b : SummableAmplitude) (t : ℝ) :
 55035      HasDerivAt (likelihoodCocycle b t) (Complex.I • likelihoodGenerator b t) 0 := by
 55036    have h := hasDerivAt_exp_smul_const
 55037      (Complex.I • likelihoodGenerator b t) (0 : ℝ)
 55038    have he : (fun s : ℝ => NormedSpace.exp (s • (Complex.I • likelihoodGenerator b t)))=
 55039        likelihoodCocycle b t := by
 55040      funext s
 55041      rw [←smul_assoc,Complex.real_smul]
 55042      rfl
 55043    rw [he] at h
 55044    simpa only [zero_smul,NormedSpace.exp_zero,one_mul] using h
 55045  
 55046  theorem phase_quadratic_modular_limit (b : SummableAmplitude) (t : ℝ) :
 55047      Tendsto (fun s : ℝ => (s^2)⁻¹ • phaseQuadratic b t s) (𝓝[≠] 0)
 55048        (𝓝 (likelihoodGenerator b t*likelihoodGenerator b t)) := by
 55049    have h : Tendsto (fun s : ℝ => s⁻¹ • (likelihoodCocycle b t s-1)) (𝓝[≠] 0)
 55050        (𝓝 (Complex.I • likelihoodGenerator b t)) := by
 55051      have he : (fun s : ℝ => s⁻¹ • (likelihoodCocycle b t s-1))=
 55052          slope (likelihoodCocycle b t) 0 := by
 55053        funext s
 55054        simp [slope,likelihood_cocycle_zero]
 55055      rw [he]
 55056      exact hasDerivAt_iff_tendsto_slope.mp (likelihood_cocycle_derivative_zero b t)
 55057    have hh := h.star.mul h
 55058    have he (s : ℝ) :
 55059        star (s⁻¹ • (likelihoodCocycle b t s-1))*(s⁻¹ • (likelihoodCocycle b t s-1))=
 55060          (s^2)⁻¹ • phaseQuadratic b t s := by
 55061      simp [phaseQuadratic,star_smul,smul_smul,pow_two,_root_.mul_inv_rev]
 55062    have hz : star (Complex.I • likelihoodGenerator b t)*(Complex.I • likelihoodGenerator b t)=
 55063        likelihoodGenerator b t*likelihoodGenerator b t := by
 55064      simp [star_smul,(likelihood_generator_selfadjoint b t).star_eq,smul_smul,Complex.I_mul_I]
 55065    simpa only [he,hz] using hh
 55066  
 55067  
 55068  theorem likelihood_cocycle_derivative (b : SummableAmplitude) (t s : ℝ) :
 55069      HasDerivAt (likelihoodCocycle b t)
 55070        (likelihoodCocycle b t s*(Complex.I • likelihoodGenerator b t)) s := by
 55071    have h := hasDerivAt_exp_smul_const (Complex.I • likelihoodGenerator b t) s
 55072    have he : (fun r : ℝ => NormedSpace.exp (r • (Complex.I • likelihoodGenerator b t)))=
 55073        likelihoodCocycle b t := by
 55074      funext r
 55075      rw [←smul_assoc,Complex.real_smul]
 55076      rfl
 55077    rw [he,congrFun he s] at h
 55078    exact h
 55079  
 55080  theorem likelihood_phase_norm_bound (b : SummableAmplitude) (t s : ℝ) :
 55081      ‖likelihoodCocycle b t s-1‖≤‖likelihoodGenerator b t‖*|s| := by
 55082    have hd (r : ℝ) (_ : r∈(Set.univ : Set ℝ)) :=
 55083      (likelihood_cocycle_derivative b t r).hasDerivWithinAt (s := Set.univ)
 55084    have hn (r : ℝ) (_ : r∈(Set.univ : Set ℝ)) :
 55085        ‖likelihoodCocycle b t r*(Complex.I • likelihoodGenerator b t)‖≤
 55086          ‖likelihoodGenerator b t‖ := by
 55087      rw [CStarRing.norm_mem_unitary_mul _ (likelihood_cocycle_unitary b t r),
 55088        norm_smul,Complex.norm_I,one_mul]
 55089    have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hd hn (convex_univ : Convex ℝ (Set.univ : Set ℝ))
 55090      (Set.mem_univ (0 : ℝ)) (Set.mem_univ s)
 55091    simpa only [likelihood_cocycle_zero,sub_zero,Real.norm_eq_abs] using h
 55092  
 55093  theorem phase_quadratic_norm_bound (b : SummableAmplitude) (t s : ℝ) :
 55094      ‖phaseQuadratic b t s‖ ≤ s^2*‖likelihoodGenerator b t‖^2 := by
 55095    have h := likelihood_phase_norm_bound b t s
 55096    calc
 55097      ‖phaseQuadratic b t s‖=‖likelihoodCocycle b t s-1‖^2 := by
 55098        simpa only [phaseQuadratic,pow_two] using
 55099          (CStarRing.norm_star_mul_self (x := likelihoodCocycle b t s-1))
 55100      _≤(‖likelihoodGenerator b t‖*|s|)^2 := by
 55101        nlinarith [norm_nonneg (likelihoodCocycle b t s-1),
 55102          mul_nonneg (norm_nonneg (likelihoodGenerator b t)) (abs_nonneg s)]
 55103      _=s^2*‖likelihoodGenerator b t‖^2 := by rw [mul_pow,sq_abs]; ring
 55104  
 55105  theorem phase_quadratic_fourth_order_bound (b : SummableAmplitude) (t s : ℝ) :
 55106      ‖phaseQuadratic b t s‖≤36*s^2*(amplitudeMass b)^2*t^4 := by
 55107    have hL : ‖likelihoodGenerator b t‖≤6*t^2*amplitudeMass b :=
 55108      (likelihood_generator_bound b t).trans
 55109        (mul_le_mul_of_nonneg_right
 55110          (mul_le_mul_of_nonneg_left (regular_parameter_le_square t) (by norm_num))
 55111            (amplitude_mass_nonnegative b))
 55112    calc
 55113      ‖phaseQuadratic b t s‖ ≤ s^2*‖likelihoodGenerator b t‖^2 := phase_quadratic_norm_bound b t s
 55114      _ ≤ s^2*(6*t^2*amplitudeMass b)^2 := by
 55115        apply mul_le_mul_of_nonneg_left _ (sq_nonneg s)
 55116        nlinarith [norm_nonneg (likelihoodGenerator b t),
 55117          mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ)≤6) (sq_nonneg t))
 55118            (amplitude_mass_nonnegative b)]
 55119      _=36*s^2*(amplitudeMass b)^2*t^4 := by ring
 55120  
 55121  #print axioms likelihood_cocycle_derivative
 55122  #print axioms likelihood_phase_norm_bound
 55123  #print axioms phase_quadratic_norm_bound
 55124  #print axioms phase_quadratic_fourth_order_bound
 55125  
 55126  #print axioms phaseQuadratic
 55127  #print axioms phase_quadratic_positive
 55128  #print axioms phase_quadratic_formula
 55129  #print axioms phase_quadratic_read
 55130  #print axioms phase_quadratic_zero
 55131  #print axioms phase_quadratic_reference
 55132  #print axioms likelihood_cocycle_derivative_zero
 55133  #print axioms phase_quadratic_modular_limit
 55134  
 55135  #print axioms amplitude_state_norm_continuous
 55136  #print axioms likelihood_prefix_entropy
 55137  #print axioms likelihood_generator_entropy
 55138  #print axioms likelihood_entropy_nonnegative
 55139  #print axioms likelihood_entropy_bound
 55140  #print axioms likelihood_filter_positive
 55141  #print axioms likelihood_filter_invertible
 55142  #print axioms zero_amplitude_generator
 55143  #print axioms zero_amplitude_cocycle
 55144  #print axioms generator_zero_forces_reference
 55145  #print axioms geometric_generator_nonzero
 55146  end
 55147  end ChatgptAudit.Cocycle030
 55148  ''',
 55149      "TGLExt/LikelihoodPreparedState.lean":
 55150  r'''-- ---------------------------------------------------------------------
 55151  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 55152  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 55153  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 55154  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 55155  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 55156  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 55157  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 55158  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 55159  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 55160  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 55161  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 55162  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 55163  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 55164  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 55165  -- ---------------------------------------------------------------------
 55166  import TGLExt.LikelihoodCocycle
 55167  import TGLExt.Cocycle
 55168  import TGLExt.ChainPrefix
 55169  
 55170  set_option autoImplicit false
 55171  set_option maxHeartbeats 4000000
 55172  namespace ChatgptAudit.Cocycle030
 55173  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Response028
 55174    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 55175  open scoped Matrix.Norms.Operator Kronecker
 55176  noncomputable section
 55177  
 55178  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 55179    NormedAlgebra.restrictScalars ℚ ℂ _
 55180  
 55181  def towerPiAlgHom (P : SiteProfile) (N : ℕ) :
 55182      Matrix (chainIdx N) (chainIdx N) ℂ →ₐ[ℂ]
 55183        (TowerHilbert P →L[ℂ] TowerHilbert P) where
 55184    toFun := towerPi P
 55185    map_one' := towerPi_one N
 55186    map_mul' := towerPi_mul N
 55187    map_zero' := (towerPiLinear P N).map_zero
 55188    map_add' := towerPi_add
 55189    commutes' := by
 55190      intro c
 55191      simp only [Algebra.algebraMap_eq_smul_one,towerPi_smul,towerPi_one]
 55192  
 55193  theorem tower_pi_exp (P : SiteProfile) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 55194      towerPi P (NormedSpace.exp a)=NormedSpace.exp (towerPi P a) :=
 55195    NormedSpace.map_exp (towerPiAlgHom P N)
 55196      (towerPiAlgHom P N).toLinearMap.continuous_of_finiteDimensional a
 55197  
 55198  def lastSiteLinear (n : ℕ) :
 55199      Matrix (Fin 2) (Fin 2) ℂ →ₗ[ℂ] Matrix (chainIdx n) (chainIdx n) ℂ where
 55200    toFun := lastSiteMatrix n
 55201    map_add' := by
 55202      intro a b
 55203      cases n with
 55204      | zero => rfl
 55205      | succ n =>
 55206        ext i j
 55207        simp [lastSiteMatrix,mul_add]
 55208    map_smul' := by
 55209      intro c a
 55210      cases n with
 55211      | zero => rfl
 55212      | succ n =>
 55213        ext i j
 55214        simp only [lastSiteMatrix,Matrix.kroneckerMap_apply,Matrix.smul_apply,smul_eq_mul,RingHom.id_apply]
 55215        ring
 55216  
 55217  theorem last_site_add (n : ℕ) (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 55218      lastSiteMatrix n (a+b)=lastSiteMatrix n a+lastSiteMatrix n b :=
 55219    (lastSiteLinear n).map_add a b
 55220  
 55221  theorem last_site_sub (n : ℕ) (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 55222      lastSiteMatrix n (a-b)=lastSiteMatrix n a-lastSiteMatrix n b :=
 55223    (lastSiteLinear n).map_sub a b
 55224  
 55225  theorem last_site_smul (n : ℕ) (c : ℂ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 55226      lastSiteMatrix n (c • a)=c • lastSiteMatrix n a :=
 55227    (lastSiteLinear n).map_smul c a
 55228  
 55229  def matrixLogRatio {ι : Type} [DecidableEq ι] (p q : ι → ℝ) : Matrix ι ι ℂ :=
 55230    Matrix.diagonal (fun i => ((Real.log (q i)-Real.log (p i) : ℝ) : ℂ))
 55231  
 55232  theorem binary_log_matrix (p q : ℝ) :
 55233      matrixLogRatio (siteW p) (siteW q)=
 55234        ((Real.log q-Real.log p : ℝ) : ℂ) • (Matrix.single 0 0 1 : Matrix (Fin 2) (Fin 2) ℂ)+
 55235        ((Real.log (1-q)-Real.log (1-p) : ℝ) : ℂ) • (1-Matrix.single 0 0 1) := by
 55236    ext i j
 55237    fin_cases i <;> fin_cases j <;>
 55238      norm_num [matrixLogRatio,siteW,Matrix.diagonal_apply,Matrix.single_apply,Matrix.one_apply]
 55239  
 55240  theorem third_log_coefficients (x : ℝ) (hx : 0 ≤ x) (hb : x≤1/12) :
 55241      Real.log (1/3-x)-Real.log (1/3)=logZeroRatio x ∧
 55242        Real.log (1-(1/3-x))-Real.log (1-1/3)=logOneRatio x := by
 55243    have hp : (1/3-x : ℝ)≠0 := ne_of_gt (by linarith)
 55244    constructor
 55245    · rw [←Real.log_div hp (by norm_num : (1/3 : ℝ)≠0)]
 55246      unfold logZeroRatio
 55247      congr 1
 55248      ring
 55249    · have he : (1 : ℝ)-(1/3-x)=2/3+x := by ring
 55250      rw [he,show (1 : ℝ)-1/3=2/3 by norm_num]
 55251      rw [←Real.log_div (by positivity : (2/3+x : ℝ)≠0) (by norm_num : (2/3 : ℝ)≠0)]
 55252      unfold logOneRatio
 55253      congr 1
 55254      ring
 55255  
 55256  theorem likelihood_term_local (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 55257      likelihoodTerm b t n=siteOperator thirdThermalReference n
 55258        (matrixLogRatio (siteW (1/3)) (siteW ((amplitudeProfile b t).w n))) := by
 55259    have hh := third_log_coefficients (b.value n*regularParameter t)
 55260      (likelihood_argument_bounds b t n).1 (likelihood_argument_bounds b t n).2
 55261    rw [binary_log_matrix]
 55262    change likelihoodTerm b t n=siteOperator thirdThermalReference n
 55263      (((Real.log (1/3-b.value n*regularParameter t)-Real.log (1/3) : ℝ) : ℂ) • Matrix.single 0 0 1+
 55264        ((Real.log (1-(1/3-b.value n*regularParameter t))-Real.log (1-1/3) : ℝ) : ℂ) • (1-Matrix.single 0 0 1))
 55265    rw [hh.1,hh.2]
 55266    unfold siteOperator
 55267    rw [last_site_add,last_site_smul,last_site_smul,last_site_sub,last_site_one,
 55268      towerPi_add,towerPi_smul,towerPi_smul]
 55269    have hs : towerPi thirdThermalReference (1-lastSiteMatrix n (Matrix.single 0 0 1))=
 55270        towerPi thirdThermalReference (1 : Matrix (chainIdx n) (chainIdx n) ℂ)-
 55271          towerPi thirdThermalReference (lastSiteMatrix n (Matrix.single 0 0 1)) :=
 55272      (towerPiLinear thirdThermalReference n).map_sub _ _
 55273    rw [hs,towerPi_one]
 55274    rfl
 55275  
 55276  theorem matrix_log_product {ι κ : Type} [Fintype ι] [Fintype κ]
 55277      [DecidableEq ι] [DecidableEq κ] (p q : ι → ℝ) (r z : κ → ℝ)
 55278      (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) (hr : ∀ j, 0<r j) (hz : ∀ j, 0<z j) :
 55279      matrixLogRatio (productWeights p r) (productWeights q z)=
 55280        matrixLogRatio p q ⊗ₖ 1+1 ⊗ₖ matrixLogRatio r z := by
 55281    unfold matrixLogRatio
 55282    rw [←Matrix.diagonal_one,←Matrix.diagonal_one,
 55283      Matrix.diagonal_kronecker_diagonal,Matrix.diagonal_kronecker_diagonal]
 55284    rw [Matrix.diagonal_add]
 55285    congr 1
 55286    funext i
 55287    simp only [productWeights,Real.log_mul (ne_of_gt (hp _)) (ne_of_gt (hr _)),
 55288      Real.log_mul (ne_of_gt (hq _)) (ne_of_gt (hz _)),mul_one,one_mul]
 55289    push_cast
 55290    ring
 55291  
 55292  theorem likelihood_prefix_local (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 55293      likelihoodPrefix b t N=towerPi thirdThermalReference
 55294        (matrixLogRatio (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)) := by
 55295    induction N with
 55296    | zero =>
 55297      simpa [likelihoodPrefix,towerW,siteOperator,lastSiteMatrix,thirdThermalReference] using
 55298        likelihood_term_local b t 0
 55299    | succ N ih =>
 55300      rw [likelihoodPrefix,Finset.sum_range_succ]
 55301      rw [show (∑ x∈Finset.range (N+1), likelihoodTerm b t x)=likelihoodPrefix b t N from rfl]
 55302      rw [ih,likelihood_term_local]
 55303      have hp : towerW thirdThermalReference (N+1)=
 55304          productWeights (towerW thirdThermalReference N) (siteW (1/3)) := rfl
 55305      have hq : towerW (amplitudeProfile b t) (N+1)=
 55306          productWeights (towerW (amplitudeProfile b t) N) (siteW ((amplitudeProfile b t).w (N+1))) := rfl
 55307      rw [hp,hq]
 55308      rw [matrix_log_product _ _ _ _ (towerW_pos _ _) (towerW_pos _ _)
 55309        (siteW_pos (by norm_num) (by norm_num))
 55310        (siteW_pos ((amplitudeProfile b t).pos _) ((amplitudeProfile b t).lt_one _)),towerPi_add]
 55311      change _=towerPi thirdThermalReference (towerStep _)+
 55312        siteOperator thirdThermalReference (N+1) _
 55313      rw [towerPi_step]
 55314  
 55315  theorem matrix_half_log_filter {ι : Type} [Fintype ι] [DecidableEq ι]
 55316      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) :
 55317      NormedSpace.exp ((1/2 : ℂ) • matrixLogRatio p q)=relativeFilter p q := by
 55318    rw [matrixLogRatio,←Matrix.diagonal_smul,Matrix.exp_diagonal,relativeFilter]
 55319    congr 1
 55320    funext i
 55321    simp only [Pi.coe_exp,Pi.smul_apply,smul_eq_mul,←Complex.exp_eq_exp_ℂ]
 55322    have he : (1/2 : ℂ)*((Real.log (q i)-Real.log (p i) : ℝ) : ℂ)=
 55323        ((Real.log (q i/p i)/2 : ℝ) : ℂ) := by
 55324      rw [Real.log_div (ne_of_gt (hq i)) (ne_of_gt (hp i))]
 55325      push_cast
 55326      ring
 55327    rw [he,←Complex.ofReal_exp,←Real.log_sqrt (div_pos (hq i) (hp i)).le,
 55328      Real.exp_log (Real.sqrt_pos.mpr (div_pos (hq i) (hp i)))]
 55329  
 55330  theorem likelihood_prefix_filter (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 55331      NormedSpace.exp ((1/2 : ℂ) • likelihoodPrefix b t N)=
 55332        towerPi thirdThermalReference
 55333          (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)) := by
 55334    rw [likelihood_prefix_local,←towerPi_smul,←tower_pi_exp,
 55335      matrix_half_log_filter _ _ (towerW_pos _ _) (towerW_pos _ _)]
 55336  
 55337  
 55338  theorem likelihood_filter_vector (b : SummableAmplitude) (t : ℝ) :
 55339      likelihoodFilter b t (hOmega thirdThermalReference)=amplitudeVector b t := by
 55340    have hc : Continuous (fun A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference =>
 55341        A (hOmega thirdThermalReference)) := by fun_prop
 55342    have ht := hc.continuousAt.tendsto.comp (likelihood_filter_prefix_limit b t)
 55343    have hp : Tendsto (profileVector thirdThermalReference (amplitudeProfile b t)) atTop
 55344        (𝓝 (likelihoodFilter b t (hOmega thirdThermalReference))) := by
 55345      change Tendsto (fun N => towerPi thirdThermalReference
 55346        (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N))
 55347          (hOmega thirdThermalReference)) atTop _
 55348      simpa only [Function.comp_def,likelihood_prefix_filter] using ht
 55349    exact tendsto_nhds_unique hp
 55350      (global_profile_vector_tendsto _ _ (amplitude_profile_affinity_positive b t))
 55351  
 55352  theorem likelihood_filter_state (b : SummableAmplitude) (t : ℝ)
 55353      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) :
 55354      amplitudeState b t A=omegaState thirdThermalReference
 55355        (likelihoodFilter b t*A*likelihoodFilter b t) := by
 55356    have hs : ContinuousLinearMap.adjoint (likelihoodFilter b t)=likelihoodFilter b t :=
 55357      (likelihood_filter_selfadjoint b t).star_eq
 55358    change inner ℂ (amplitudeVector b t) (A (amplitudeVector b t))=
 55359      inner ℂ (hOmega thirdThermalReference)
 55360        (likelihoodFilter b t (A (likelihoodFilter b t (hOmega thirdThermalReference))))
 55361    rw [←likelihood_filter_vector b t]
 55362    conv_rhs => rw [←hs]
 55363    rw [ContinuousLinearMap.adjoint_inner_right,hs]
 55364  
 55365  theorem likelihood_exponential_normalized (b : SummableAmplitude) (t : ℝ) :
 55366      omegaState thirdThermalReference (NormedSpace.exp (likelihoodGenerator b t))=1 := by
 55367    have h := (likelihood_filter_state b t 1).symm
 55368    have h1 : amplitudeState b t 1=1 := global_profile_state_one _ _ _
 55369    simpa only [h1,mul_one,likelihood_filter_square] using h
 55370  
 55371  #print axioms likelihood_filter_vector
 55372  #print axioms likelihood_filter_state
 55373  #print axioms likelihood_exponential_normalized
 55374  
 55375  #print axioms towerPiAlgHom
 55376  #print axioms tower_pi_exp
 55377  #print axioms last_site_add
 55378  #print axioms last_site_sub
 55379  #print axioms last_site_smul
 55380  #print axioms binary_log_matrix
 55381  #print axioms third_log_coefficients
 55382  #print axioms likelihood_term_local
 55383  #print axioms matrix_log_product
 55384  #print axioms likelihood_prefix_local
 55385  #print axioms matrix_half_log_filter
 55386  #print axioms likelihood_prefix_filter
 55387  end
 55388  end ChatgptAudit.Cocycle030
 55389  ''',
 55390      "TGLExt/LikelihoodStateCovariance.lean":
 55391  r'''-- ---------------------------------------------------------------------
 55392  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 55393  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 55394  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 55395  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 55396  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 55397  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 55398  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 55399  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 55400  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 55401  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 55402  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 55403  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 55404  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 55405  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 55406  -- ---------------------------------------------------------------------
 55407  import TGLExt.LikelihoodPreparedState
 55408  import TGLExt.Ergodicity
 55409  
 55410  set_option autoImplicit false
 55411  set_option maxHeartbeats 2400000
 55412  namespace ChatgptAudit.Cocycle030
 55413  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Response028
 55414    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 55415  open scoped Matrix.Norms.Operator
 55416  noncomputable section
 55417  
 55418  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 55419    NormedAlgebra.restrictScalars ℚ ℂ _
 55420  
 55421  theorem matrix_cocycle_log {ι : Type} [Fintype ι] [DecidableEq ι]
 55422      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) (s : ℝ) :
 55423      cocycle (rhoD q) (rhoD p) s=NormedSpace.exp (((s : ℂ)*Complex.I) • matrixLogRatio p q) := by
 55424    rw [cocycle_of_commute _ _ (by
 55425      rw [logRho_diagonal q hq,logRho_diagonal p hp]
 55426      exact Matrix.commute_diagonal _ _) s,logRho_diagonal q hq,logRho_diagonal p hp]
 55427    congr 2
 55428    ext i j
 55429    by_cases hij : i=j
 55430    · subst j; simp [matrixLogRatio]
 55431    · simp [matrixLogRatio,hij]
 55432  
 55433  theorem likelihood_prefix_is_finite_cocycle (b : SummableAmplitude) (t s : ℝ) (N : ℕ) :
 55434      likelihoodPrefixCocycle b t s N=towerPi thirdThermalReference
 55435        (cocycle (rhoD (towerW (amplitudeProfile b t) N)) (rhoD (towerW thirdThermalReference N)) s) := by
 55436    rw [likelihoodPrefixCocycle,likelihood_prefix_local,←towerPi_smul,←tower_pi_exp,
 55437      ←matrix_cocycle_log _ _ (towerW_pos _ _) (towerW_pos _ _)]
 55438  
 55439  theorem finite_cocycle_intertwines {ι : Type} [Fintype ι] [DecidableEq ι]
 55440      (q p a : Matrix ι ι ℂ) (s : ℝ) :
 55441      cocycle q p s*sigma p s a*star (cocycle q p s)=sigma q s a := by
 55442    change cocycle q p s*sigma p s a*(cocycle q p s)ᴴ=sigma q s a
 55443    rw [cocycle_conjTranspose]
 55444    simp only [cocycle,sigma]
 55445    calc
 55446      modPow q s*modPow p (-s)*(modPow p s*a*modPow p (-s))*
 55447          (modPow p s*modPow q (-s))=
 55448        modPow q s*((modPow p (-s)*modPow p s)*a*
 55449          (modPow p (-s)*modPow p s))*modPow q (-s) := by simp only [mul_assoc]
 55450      _=modPow q s*a*modPow q (-s) := by simp only [modPow_neg_mul,one_mul,mul_one]
 55451  
 55452  theorem flow_level_is_sigma (P : SiteProfile) (s : ℝ) (N : ℕ)
 55453      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 55454      flowLevel P s N a=sigma (rhoD (towerW P N)) s a := by
 55455    ext i j
 55456    rw [sigma_diagonal_apply _ (towerW_pos _ _)]
 55457    unfold flowLevel modularPhase
 55458    congr 2
 55459    push_cast
 55460    ring
 55461  
 55462  theorem likelihood_prefix_local_covariance (b : SummableAmplitude) (t s : ℝ)
 55463      {L N : ℕ} (h : L≤N) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 55464      likelihoodPrefixCocycle b t s N*
 55465        modularConjugation thirdThermalReference s (towerPi thirdThermalReference a)*
 55466          star (likelihoodPrefixCocycle b t s N)=
 55467        towerPi thirdThermalReference (flowLevel (amplitudeProfile b t) s L a) := by
 55468    rw [←towerPi_compat (P := thirdThermalReference) h a,modularConjugation_local,
 55469      likelihood_prefix_is_finite_cocycle,flow_level_is_sigma]
 55470    change towerPi thirdThermalReference _*towerPi thirdThermalReference _*
 55471      ContinuousLinearMap.adjoint (towerPi thirdThermalReference _)=_
 55472    rw [←towerPi_star,←towerPi_mul,←towerPi_mul]
 55473    change towerPi thirdThermalReference
 55474      (cocycle _ _ s*sigma _ s (tPush h a)*star (cocycle _ _ s))=_
 55475    rw [finite_cocycle_intertwines,←flow_level_is_sigma,flowLevel_push,towerPi_compat]
 55476  
 55477  theorem likelihood_local_covariance (b : SummableAmplitude) (t s : ℝ)
 55478      (L : ℕ) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 55479      likelihoodCocycle b t s*
 55480        modularConjugation thirdThermalReference s (towerPi thirdThermalReference a)*
 55481          star (likelihoodCocycle b t s)=
 55482        towerPi thirdThermalReference (flowLevel (amplitudeProfile b t) s L a) := by
 55483    have hc := likelihood_prefix_cocycle_limit b t s
 55484    have ht := (hc.mul (tendsto_const_nhds
 55485      (x := modularConjugation thirdThermalReference s (towerPi thirdThermalReference a)))).mul hc.star
 55486    have he : (fun N => likelihoodPrefixCocycle b t s N*
 55487        modularConjugation thirdThermalReference s (towerPi thirdThermalReference a)*
 55488          star (likelihoodPrefixCocycle b t s N)) =ᶠ[atTop]
 55489        fun _ => towerPi thirdThermalReference (flowLevel (amplitudeProfile b t) s L a) := by
 55490      filter_upwards [eventually_ge_atTop L] with N hN
 55491      exact likelihood_prefix_local_covariance b t s hN a
 55492    exact tendsto_nhds_unique ht (tendsto_const_nhds.congr' he.symm)
 55493  
 55494  theorem conjugations_eq_on_factor (P : SiteProfile)
 55495      (U Ui V Vi : TowerHilbert P →L[ℂ] TowerHilbert P)
 55496      (hUUi : U*Ui=1) (hUiU : Ui*U=1)
 55497      (hVVi : V*Vi=1) (hViV : Vi*V=1)
 55498      (hloc : ∀ (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
 55499        U*towerPi P a*Ui=V*towerPi P a*Vi)
 55500      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x∈theFactorObject P) :
 55501      U*x*Ui=V*x*Vi := by
 55502    have hc (y : TowerHilbert P →L[ℂ] TowerHilbert P) (hy : y∈towerImage P) :
 55503        y*(Vi*U)=(Vi*U)*y := by
 55504      obtain ⟨N,a,rfl⟩ := hy
 55505      symm
 55506      calc
 55507        Vi*U*towerPi P a=Vi*(U*towerPi P a*Ui)*U := by
 55508          simp only [mul_assoc,hUiU,mul_one]
 55509        _=Vi*(V*towerPi P a*Vi)*U := by rw [hloc]
 55510        _=towerPi P a*(Vi*U) := by simp only [←mul_assoc,hViV,one_mul]
 55511    have hm : Vi*U∈StarSubalgebra.centralizer ℂ (towerImage P) := by
 55512      rw [StarSubalgebra.mem_centralizer_iff]
 55513      intro y hy
 55514      exact ⟨hc y hy,hc (star y) (towerImage_star_closed hy)⟩
 55515    have hx' : x∈StarSubalgebra.centralizer ℂ
 55516        ((StarSubalgebra.centralizer ℂ (towerImage P) :
 55517          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 55518            Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := hx
 55519    rw [StarSubalgebra.mem_centralizer_iff] at hx'
 55520    have he : (Vi*U)*x=x*(Vi*U) := (hx' (Vi*U) hm).1
 55521    calc
 55522      U*x*Ui=V*((Vi*U)*x)*Ui := by simp only [←mul_assoc,hVVi,one_mul]
 55523      _=V*(x*(Vi*U))*Ui := by rw [he]
 55524      _=V*x*Vi := by simp only [mul_assoc,hUUi,mul_one]
 55525  
 55526  
 55527  theorem isometry_conjugation_mul (P : SiteProfile)
 55528      (e : TowerHilbert P ≃ₗᵢ[ℂ] TowerHilbert P)
 55529      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 55530      e.conjStarAlgEquiv A=e.toContinuousLinearEquiv.toContinuousLinearMap*A*
 55531        e.symm.toContinuousLinearEquiv.toContinuousLinearMap := rfl
 55532  
 55533  theorem conjugations_eq_on_factor_unitary (P : SiteProfile)
 55534      (e f : TowerHilbert P ≃ₗᵢ[ℂ] TowerHilbert P)
 55535      (u : TowerHilbert P →L[ℂ] TowerHilbert P) (hu : u∈unitary _)
 55536      (hloc : ∀ (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
 55537        u*e.conjStarAlgEquiv (towerPi P a)*star u=f.conjStarAlgEquiv (towerPi P a))
 55538      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P) :
 55539      u*e.conjStarAlgEquiv A*star u=f.conjStarAlgEquiv A := by
 55540    let E := e.toContinuousLinearEquiv.toContinuousLinearMap
 55541    let Ei := e.symm.toContinuousLinearEquiv.toContinuousLinearMap
 55542    let F := f.toContinuousLinearEquiv.toContinuousLinearMap
 55543    let Fi := f.symm.toContinuousLinearEquiv.toContinuousLinearMap
 55544    have hEEi : E*Ei=1 := by
 55545      ext x
 55546      exact e.apply_symm_apply x
 55547    have hEiE : Ei*E=1 := by
 55548      ext x
 55549      exact e.symm_apply_apply x
 55550    have hFFi : F*Fi=1 := by
 55551      ext x
 55552      exact f.apply_symm_apply x
 55553    have hFiF : Fi*F=1 := by
 55554      ext x
 55555      exact f.symm_apply_apply x
 55556    have hu1 : star u*u=1 := (Unitary.mem_iff.mp hu).1
 55557    have hu2 : u*star u=1 := (Unitary.mem_iff.mp hu).2
 55558    have hleft : (u*E)*(Ei*star u)=1 := by
 55559      calc
 55560        (u*E)*(Ei*star u)=u*(E*Ei)*star u := by simp only [mul_assoc]
 55561        _=1 := by rw [hEEi,mul_one,hu2]
 55562    have hright : (Ei*star u)*(u*E)=1 := by
 55563      calc
 55564        (Ei*star u)*(u*E)=Ei*(star u*u)*E := by simp only [mul_assoc]
 55565        _=1 := by rw [hu1,mul_one,hEiE]
 55566    have hl (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 55567        (u*E)*towerPi P a*(Ei*star u)=F*towerPi P a*Fi := by
 55568      have h := hloc N a
 55569      simp only [isometry_conjugation_mul,mul_assoc] at h
 55570      exact h
 55571    have h := conjugations_eq_on_factor P (u*E) (Ei*star u) F Fi
 55572      hleft hright hFFi hFiF hl A hA
 55573    simpa only [isometry_conjugation_mul,mul_assoc] using h
 55574  
 55575  theorem likelihood_global_covariance (b : SummableAmplitude) (t s : ℝ)
 55576      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 55577      (hA : A∈theFactorObject thirdThermalReference) :
 55578      likelihoodCocycle b t s*modularConjugation thirdThermalReference s A*
 55579        star (likelihoodCocycle b t s)=
 55580      profileFlowConjugation thirdThermalReference (amplitudeProfile b t)
 55581        (amplitude_profile_affinity_positive b t) s A := by
 55582    apply conjugations_eq_on_factor_unitary thirdThermalReference
 55583      (modularFlowUnitary thirdThermalReference s)
 55584      (profileModularFlow thirdThermalReference (amplitudeProfile b t)
 55585        (amplitude_profile_affinity_positive b t) s)
 55586      (likelihoodCocycle b t s) (likelihood_cocycle_unitary b t s) _ A hA
 55587    intro N a
 55588    change likelihoodCocycle b t s*
 55589        modularConjugation thirdThermalReference s (towerPi thirdThermalReference a)*
 55590          star (likelihoodCocycle b t s)=
 55591      profileFlowConjugation thirdThermalReference (amplitudeProfile b t)
 55592        (amplitude_profile_affinity_positive b t) s (towerPi thirdThermalReference a)
 55593    rw [likelihood_local_covariance,profile_flow_local_conjugation]
 55594  
 55595  #print axioms isometry_conjugation_mul
 55596  #print axioms conjugations_eq_on_factor_unitary
 55597  #print axioms likelihood_global_covariance
 55598  
 55599  #print axioms matrix_cocycle_log
 55600  #print axioms likelihood_prefix_is_finite_cocycle
 55601  #print axioms finite_cocycle_intertwines
 55602  #print axioms flow_level_is_sigma
 55603  #print axioms likelihood_prefix_local_covariance
 55604  #print axioms likelihood_local_covariance
 55605  #print axioms conjugations_eq_on_factor
 55606  end
 55607  end ChatgptAudit.Cocycle030
 55608  ''',
 55609      "TGLExt/SiteLogLikelihood.lean":
 55610  r'''-- ---------------------------------------------------------------------
 55611  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 55612  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 55613  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 55614  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 55615  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 55616  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 55617  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 55618  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 55619  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 55620  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 55621  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 55622  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 55623  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 55624  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 55625  -- ---------------------------------------------------------------------
 55626  import TGLExt.SummableStateThermodynamics
 55627  import TGLExt.CentralizerLocal
 55628  import Mathlib.Analysis.CStarAlgebra.Exponential
 55629  
 55630  set_option autoImplicit false
 55631  set_option maxHeartbeats 1600000
 55632  namespace ChatgptAudit.Cocycle030
 55633  open Matrix Filter Topology Set TGLExt ChatgptAudit.Response028
 55634    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 55635  noncomputable section
 55636  
 55637  def siteZeroProjection (P : SiteProfile) (n : ℕ) :
 55638      TowerHilbert P →L[ℂ] TowerHilbert P :=
 55639    siteOperator P n (Matrix.single 0 0 1)
 55640  
 55641  theorem last_site_mul (n : ℕ) (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 55642      lastSiteMatrix n (a*b)=lastSiteMatrix n a*lastSiteMatrix n b := by
 55643    cases n with
 55644    | zero => rfl
 55645    | succ n => simp only [lastSiteMatrix,←Matrix.mul_kronecker_mul,one_mul]
 55646  
 55647  theorem last_site_one (n : ℕ) :
 55648      lastSiteMatrix n (1 : Matrix (Fin 2) (Fin 2) ℂ)=1 := by
 55649    cases n with
 55650    | zero => rfl
 55651    | succ n => simp [lastSiteMatrix]
 55652  
 55653  theorem site_zero_projection (P : SiteProfile) (n : ℕ) :
 55654      IsStarProjection (siteZeroProjection P n) := by
 55655    constructor
 55656    · change siteOperator P n (Matrix.single 0 0 1)*siteOperator P n (Matrix.single 0 0 1)=_
 55657      unfold siteOperator
 55658      rw [←towerPi_mul,←last_site_mul]
 55659      congr 2
 55660      ext i j
 55661      fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply,Matrix.single_apply,Fin.sum_univ_two]
 55662    · change star (siteOperator P n (Matrix.single 0 0 1))=siteOperator P n (Matrix.single 0 0 1)
 55663      rw [←siteOperator_star]
 55664      simp [Matrix.conjTranspose_single]
 55665  
 55666  theorem site_zero_norm (P : SiteProfile) (n : ℕ) : ‖siteZeroProjection P n‖≤1 :=
 55667    IsStarProjection.norm_le _ (site_zero_projection P n)
 55668  
 55669  theorem site_one_norm (P : SiteProfile) (n : ℕ) : ‖1-siteZeroProjection P n‖≤1 :=
 55670    IsStarProjection.norm_le _ (site_zero_projection P n).one_sub
 55671  
 55672  theorem site_zero_commute (P : SiteProfile) (n m : ℕ) :
 55673      Commute (siteZeroProjection P n) (siteZeroProjection P m) := by
 55674    by_cases h : n=m
 55675    · subst m; exact Commute.refl _
 55676    · exact siteOperators_commute h _ _
 55677  
 55678  theorem last_site_diagonal (n : ℕ) (d : Fin 2 → ℂ) :
 55679      ∃ v : chainIdx n → ℂ, lastSiteMatrix n (Matrix.diagonal d)=Matrix.diagonal v := by
 55680    cases n with
 55681    | zero => exact ⟨d,rfl⟩
 55682    | succ n =>
 55683      refine ⟨fun i => d i.2,?_⟩
 55684      simp only [lastSiteMatrix,←Matrix.diagonal_one,Matrix.diagonal_kronecker_diagonal,one_mul]
 55685  
 55686  theorem site_zero_modular_fixed (P : SiteProfile) (n : ℕ) (s : ℝ) :
 55687      modularConjugation P s (siteZeroProjection P n)=siteZeroProjection P n := by
 55688    have hdiag : (Matrix.single 0 0 (1 : ℂ) : Matrix (Fin 2) (Fin 2) ℂ)=
 55689        Matrix.diagonal ![1,0] := by
 55690      ext i j
 55691      fin_cases i <;> fin_cases j <;> norm_num [Matrix.single_apply,Matrix.diagonal_apply]
 55692    unfold siteZeroProjection siteOperator
 55693    rw [modularConjugation_local,hdiag]
 55694    obtain ⟨v,hv⟩ := last_site_diagonal n ![1,0]
 55695    rw [hv]
 55696    congr 1
 55697    ext i j
 55698    by_cases h : i=j
 55699    · subst j
 55700      simp [flowLevel,modularPhase]
 55701    · simp [flowLevel,Matrix.diagonal_apply_ne _ h]
 55702  
 55703  theorem site_zero_mem_centralizer (P : SiteProfile) (n : ℕ) :
 55704      siteZeroProjection P n∈omegaCentralizer P := by
 55705    have hdiag : (Matrix.single 0 0 (1 : ℂ) : Matrix (Fin 2) (Fin 2) ℂ)=
 55706        Matrix.diagonal ![1,0] := by
 55707      ext i j
 55708      fin_cases i <;> fin_cases j <;> norm_num [Matrix.single_apply,Matrix.diagonal_apply]
 55709    unfold siteZeroProjection siteOperator
 55710    rw [hdiag]
 55711    obtain ⟨v,hv⟩ := last_site_diagonal n ![1,0]
 55712    rw [hv]
 55713    apply density_commuting_local_is_global_centralizer
 55714    change Matrix.diagonal _*Matrix.diagonal _=Matrix.diagonal _*Matrix.diagonal _
 55715    simp only [Matrix.diagonal_mul_diagonal]
 55716    congr 1
 55717    funext i
 55718    exact mul_comm _ _
 55719  
 55720  def logZeroRatio (x : ℝ) : ℝ := Real.log (1-3*x)
 55721  def logOneRatio (x : ℝ) : ℝ := Real.log (1+(3/2)*x)
 55722  
 55723  theorem log_zero_ratio_bounds (x : ℝ) (hx : 0 ≤ x) (hb : x≤1/12) :
 55724      -4*x≤logZeroRatio x ∧ logZeroRatio x≤0 := by
 55725    have hy : 0<1-3*x := by linarith
 55726    have hi : (1-3*x)⁻¹≤1+4*x := by
 55727      rw [inv_eq_one_div,div_le_iff₀ hy]
 55728      nlinarith [mul_nonneg hx (sub_nonneg.mpr hb)]
 55729    constructor
 55730    · have h := Real.one_sub_inv_le_log_of_pos hy
 55731      change -4*x≤Real.log (1-3*x)
 55732      linarith
 55733    · have h := Real.log_le_sub_one_of_pos hy
 55734      change Real.log (1-3*x)≤0
 55735      linarith
 55736  
 55737  theorem log_one_ratio_bounds (x : ℝ) (hx : 0 ≤ x) :
 55738      0 ≤ logOneRatio x ∧ logOneRatio x≤2*x := by
 55739    constructor
 55740    · change 0 ≤ Real.log (1+(3/2)*x)
 55741      exact Real.log_nonneg (by linarith)
 55742    · have h := Real.log_le_sub_one_of_pos (by positivity : 0<1+(3/2)*x)
 55743      change Real.log (1+(3/2)*x)≤2*x
 55744      linarith
 55745  
 55746  theorem log_ratio_abs_bound (x : ℝ) (hx : 0 ≤ x) (hb : x≤1/12) :
 55747      |logZeroRatio x|+|logOneRatio x|≤6*x := by
 55748    obtain ⟨h0l,h0u⟩ := log_zero_ratio_bounds x hx hb
 55749    obtain ⟨h1l,h1u⟩ := log_one_ratio_bounds x hx
 55750    rw [abs_of_nonpos h0u,abs_of_nonneg h1l]
 55751    linarith
 55752  
 55753  def siteLikelihood (P : SiteProfile) (n : ℕ) (x : ℝ) :
 55754      TowerHilbert P →L[ℂ] TowerHilbert P :=
 55755    (logZeroRatio x : ℂ) • siteZeroProjection P n+
 55756      (logOneRatio x : ℂ) • (1-siteZeroProjection P n)
 55757  
 55758  theorem site_likelihood_selfadjoint (P : SiteProfile) (n : ℕ) (x : ℝ) :
 55759      IsSelfAdjoint (siteLikelihood P n x) := by
 55760    change star (siteLikelihood P n x)=siteLikelihood P n x
 55761    simp only [siteLikelihood,star_add,star_smul,star_sub,star_one,
 55762      (site_zero_projection P n).isSelfAdjoint.star_eq,Complex.star_def,Complex.conj_ofReal]
 55763  
 55764  theorem site_likelihood_bound (P : SiteProfile) (n : ℕ) (x : ℝ)
 55765      (hx : 0 ≤ x) (hb : x≤1/12) : ‖siteLikelihood P n x‖≤6*x := by
 55766    calc
 55767      ‖siteLikelihood P n x‖≤
 55768          ‖(logZeroRatio x : ℂ) • siteZeroProjection P n‖+
 55769          ‖(logOneRatio x : ℂ) • (1-siteZeroProjection P n)‖ := norm_add_le _ _
 55770      _≤|logZeroRatio x|+|logOneRatio x| := by
 55771        simp only [norm_smul,Complex.norm_real,Real.norm_eq_abs]
 55772        exact add_le_add (mul_le_of_le_one_right (abs_nonneg _) (site_zero_norm P n))
 55773          (mul_le_of_le_one_right (abs_nonneg _) (site_one_norm P n))
 55774      _≤6*x := log_ratio_abs_bound x hx hb
 55775  
 55776  theorem site_likelihood_modular_fixed (P : SiteProfile) (n : ℕ) (x s : ℝ) :
 55777      modularConjugation P s (siteLikelihood P n x)=siteLikelihood P n x := by
 55778    simp only [siteLikelihood,map_add,map_smul,map_sub,map_one,site_zero_modular_fixed]
 55779  
 55780  theorem site_likelihood_mem_factor (P : SiteProfile) (n : ℕ) (x : ℝ) :
 55781      siteLikelihood P n x∈theFactorObject P := by
 55782    have hp := (site_zero_mem_centralizer P n).1
 55783    exact add_mem ((theFactorObject P).toStarSubalgebra.smul_mem hp _)
 55784      ((theFactorObject P).toStarSubalgebra.smul_mem (sub_mem (one_mem _) hp) _)
 55785  
 55786  theorem site_likelihood_zero (P : SiteProfile) (n : ℕ) : siteLikelihood P n 0=0 := by
 55787    simp [siteLikelihood,logZeroRatio,logOneRatio]
 55788  
 55789  #print axioms last_site_mul
 55790  #print axioms last_site_one
 55791  #print axioms site_zero_projection
 55792  #print axioms site_zero_norm
 55793  #print axioms site_one_norm
 55794  #print axioms site_zero_commute
 55795  #print axioms last_site_diagonal
 55796  #print axioms site_zero_modular_fixed
 55797  #print axioms site_zero_mem_centralizer
 55798  #print axioms log_zero_ratio_bounds
 55799  #print axioms log_one_ratio_bounds
 55800  #print axioms log_ratio_abs_bound
 55801  #print axioms site_likelihood_selfadjoint
 55802  #print axioms site_likelihood_bound
 55803  #print axioms site_likelihood_modular_fixed
 55804  #print axioms site_likelihood_mem_factor
 55805  #print axioms site_likelihood_zero
 55806  end
 55807  end ChatgptAudit.Cocycle030
 55808  ''',
 55809      "TGLExt/SummableLikelihoodGenerator.lean":
 55810  r'''-- ---------------------------------------------------------------------
 55811  -- PEDRA DA BANCADA CHATGPT — ENTREGA_030 (06/09/2026), transposta em 06/09/2026
 55812  -- Lote 030: o COCICLO GLOBAL — gerador de log-verossimilhanca somavel (auto-adjunto, no fator), o cociclo
 55813  --   unitario u(t,s) com a identidade TORCIDA u(s+r) = u(s)·sigma_s(u(r)) (Connes, para a perturbacao
 55814  --   comutante), cortes efetivos e limite dos prefixos, estado preparado reproduzido (filtro positivo e
 55815  --   invertivel), covariancia no fator inteiro (duplo comutante, sem postular WOT), leitura entropica no
 55816  --   limite dos prefixos, e a LEITURA ANGULAR QUADRATICA (objeto positivo; coeficiente de ordem t² nulo;
 55817  --   cota de 4a ordem). ERRATA NOMINAL 001 (ao lado): `likelihood_terms_summable` le-se `likelihood_summable`.
 55818  --   Estatuto [REAL / INPUT / OPEN]: familia comutante especificada (referencia 1/3,2/3; b somavel), nao
 55819  --   teorema sobre todo par de estados fieis; operador de Tomita RELATIVO nao limitado, Connes-RN e
 55820  --   entropia de Araki gerais NAO reclamados; area geometrica e H3 geral seguem OPEN.
 55821  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto 260/260; auditor da
 55822  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 55823  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 55824  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 55825  -- ---------------------------------------------------------------------
 55826  import TGLExt.SiteLogLikelihood
 55827  import Mathlib.Analysis.Normed.Group.InfiniteSum
 55828  
 55829  set_option autoImplicit false
 55830  set_option maxHeartbeats 1600000
 55831  namespace ChatgptAudit.Cocycle030
 55832  open Matrix Filter Topology Set TGLExt ChatgptAudit.Response028
 55833    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 55834  noncomputable section
 55835  
 55836  theorem factor_norm_closed (P : SiteProfile) :
 55837      IsClosed (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 55838    have he : Set.centralizer (Set.centralizer (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))=
 55839        (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 55840      (theFactorObject P).centralizer_centralizer'
 55841    rw [←he]
 55842    exact Set.isClosed_centralizer _
 55843  
 55844  theorem modular_conjugation_continuous (P : SiteProfile) (s : ℝ) :
 55845      Continuous (modularConjugation P s) := by
 55846    change Continuous (fun A : TowerHilbert P →L[ℂ] TowerHilbert P =>
 55847      (modularFlowUnitary P s).toContinuousLinearEquiv.toContinuousLinearMap.comp
 55848        (A.comp (modularFlowUnitary P s).symm.toContinuousLinearEquiv.toContinuousLinearMap))
 55849    fun_prop
 55850  
 55851  theorem state_norm_continuous (P : SiteProfile) : Continuous (omegaState P) := by
 55852    unfold omegaState
 55853    fun_prop
 55854  
 55855  theorem centralizer_norm_closed (P : SiteProfile) :
 55856      IsClosed (omegaCentralizer P) := by
 55857    have hz : IsClosed (⋂ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 55858        ⋂ (_ : B∈theFactorObject P), {A | omegaState P (A*B)=omegaState P (B*A)}) := by
 55859      apply isClosed_iInter
 55860      intro B
 55861      apply isClosed_iInter
 55862      intro _
 55863      exact isClosed_eq ((state_norm_continuous P).comp (continuous_id.mul continuous_const))
 55864        ((state_norm_continuous P).comp (continuous_const.mul continuous_id))
 55865    convert (factor_norm_closed P).inter hz using 1
 55866    ext A
 55867    simp [omegaCentralizer]
 55868  
 55869  theorem site_likelihood_mem_centralizer (P : SiteProfile) (n : ℕ) (x : ℝ) :
 55870      siteLikelihood P n x∈omegaCentralizer P := by
 55871    refine ⟨site_likelihood_mem_factor P n x,?_⟩
 55872    intro B hB
 55873    have h := (site_zero_mem_centralizer P n).2 B hB
 55874    simp only [siteLikelihood,add_mul,mul_add,smul_mul_assoc,mul_smul_comm,sub_mul,mul_sub,one_mul,mul_one]
 55875    simp only [omegaState,_root_.add_apply,_root_.sub_apply,
 55876      _root_.smul_apply,inner_add_right,inner_sub_right,inner_smul_right]
 55877    change inner ℂ (hOmega P) ((siteZeroProjection P n*B) (hOmega P))=
 55878      inner ℂ (hOmega P) ((B*siteZeroProjection P n) (hOmega P)) at h
 55879    rw [h]
 55880  
 55881  def likelihoodTerm (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 55882      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 55883    siteLikelihood thirdThermalReference n (b.value n*regularParameter t)
 55884  
 55885  def likelihoodPrefix (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 55886      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 55887    ∑ n∈Finset.range (N+1), likelihoodTerm b t n
 55888  
 55889  def likelihoodGenerator (b : SummableAmplitude) (t : ℝ) :
 55890      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 55891    ∑' n, likelihoodTerm b t n
 55892  
 55893  theorem likelihood_argument_bounds (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 55894      0 ≤ b.value n*regularParameter t ∧ b.value n*regularParameter t≤1/12 :=
 55895    ⟨mul_nonneg (b.nonnegative n) (regular_parameter_nonnegative t),
 55896      (mul_le_of_le_one_right (b.nonnegative n) (regular_parameter_lt_one t).le).trans (b.bound n)⟩
 55897  
 55898  theorem likelihood_term_bound (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 55899      ‖likelihoodTerm b t n‖≤(6*regularParameter t)*b.value n := by
 55900    have h := site_likelihood_bound thirdThermalReference n (b.value n*regularParameter t)
 55901      (likelihood_argument_bounds b t n).1 (likelihood_argument_bounds b t n).2
 55902    simpa only [likelihoodTerm,mul_comm,mul_left_comm,mul_assoc] using h
 55903  
 55904  theorem likelihood_norm_summable (b : SummableAmplitude) (t : ℝ) :
 55905      Summable (fun n => ‖likelihoodTerm b t n‖) :=
 55906    Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (likelihood_term_bound b t)
 55907      (b.summable.mul_left (6*regularParameter t))
 55908  
 55909  theorem likelihood_summable (b : SummableAmplitude) (t : ℝ) :
 55910      Summable (likelihoodTerm b t) :=
 55911    (likelihood_norm_summable b t).of_norm
 55912  
 55913  theorem likelihood_prefix_tendsto (b : SummableAmplitude) (t : ℝ) :
 55914      Tendsto (likelihoodPrefix b t) atTop (𝓝 (likelihoodGenerator b t)) :=
 55915    (likelihood_summable b t).hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
 55916  
 55917  theorem likelihood_generator_bound (b : SummableAmplitude) (t : ℝ) :
 55918      ‖likelihoodGenerator b t‖≤6*regularParameter t*amplitudeMass b :=
 55919    tsum_of_norm_bounded (b.summable.hasSum.mul_left (6*regularParameter t)) (likelihood_term_bound b t)
 55920  
 55921  theorem likelihood_term_selfadjoint (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 55922      IsSelfAdjoint (likelihoodTerm b t n) := site_likelihood_selfadjoint _ _ _
 55923  
 55924  theorem likelihood_generator_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 55925      IsSelfAdjoint (likelihoodGenerator b t) := by
 55926    change star (∑' n, likelihoodTerm b t n)=_
 55927    rw [tsum_star]
 55928    simp only [(likelihood_term_selfadjoint b t _).star_eq]
 55929    rfl
 55930  
 55931  theorem likelihood_prefix_mem_factor (b : SummableAmplitude) (t : ℝ) (N : ℕ) :
 55932      likelihoodPrefix b t N∈theFactorObject thirdThermalReference :=
 55933    sum_mem (fun n _ => site_likelihood_mem_factor _ n _)
 55934  
 55935  theorem likelihood_generator_mem_factor (b : SummableAmplitude) (t : ℝ) :
 55936      likelihoodGenerator b t∈theFactorObject thirdThermalReference :=
 55937    tsum_mem (factor_norm_closed _) (fun n => site_likelihood_mem_factor _ n _)
 55938  
 55939  theorem likelihood_term_modular_fixed (b : SummableAmplitude) (t s : ℝ) (n : ℕ) :
 55940      modularConjugation thirdThermalReference s (likelihoodTerm b t n)=likelihoodTerm b t n :=
 55941    site_likelihood_modular_fixed _ _ _ _
 55942  
 55943  theorem likelihood_prefix_modular_fixed (b : SummableAmplitude) (t s : ℝ) (N : ℕ) :
 55944      modularConjugation thirdThermalReference s (likelihoodPrefix b t N)=likelihoodPrefix b t N := by
 55945    simp only [likelihoodPrefix,map_sum,likelihood_term_modular_fixed]
 55946  
 55947  theorem likelihood_generator_modular_fixed (b : SummableAmplitude) (t s : ℝ) :
 55948      modularConjugation thirdThermalReference s (likelihoodGenerator b t)=likelihoodGenerator b t := by
 55949    apply tendsto_nhds_unique
 55950      ((modular_conjugation_continuous _ s).tendsto _ |>.comp (likelihood_prefix_tendsto b t))
 55951    simpa only [Function.comp_def,likelihood_prefix_modular_fixed] using likelihood_prefix_tendsto b t
 55952  
 55953  theorem likelihood_generator_zero (b : SummableAmplitude) : likelihoodGenerator b 0=0 := by
 55954    simp [likelihoodGenerator,likelihoodTerm,regular_parameter_zero,site_likelihood_zero]
 55955  
 55956  #print axioms factor_norm_closed
 55957  #print axioms modular_conjugation_continuous
 55958  #print axioms state_norm_continuous
 55959  #print axioms centralizer_norm_closed
 55960  #print axioms site_likelihood_mem_centralizer
 55961  #print axioms likelihood_argument_bounds
 55962  #print axioms likelihood_term_bound
 55963  #print axioms likelihood_norm_summable
 55964  #print axioms likelihood_summable
 55965  #print axioms likelihood_prefix_tendsto
 55966  #print axioms likelihood_generator_bound
 55967  #print axioms likelihood_term_selfadjoint
 55968  #print axioms likelihood_generator_selfadjoint
 55969  #print axioms likelihood_prefix_mem_factor
 55970  #print axioms likelihood_generator_mem_factor
 55971  #print axioms likelihood_term_modular_fixed
 55972  #print axioms likelihood_prefix_modular_fixed
 55973  #print axioms likelihood_generator_modular_fixed
 55974  #print axioms likelihood_generator_zero
 55975  end
 55976  end ChatgptAudit.Cocycle030
 55977  ''',
 55978      # ===== v320: ENTREGA 029 DA BANCADA CHATGPT (06/09/2026) — 6 pedras =====
 55979      # 029: geometria CURVA construida — familia de soldas de onda plana com Levi-Civita e curvatura CALCULADAS
 55980      # (wave_einstein = (a+c) w(x)w), materia escalar conservada, habitante curvo do casamento de area
 55981      # (matched_wave_einstein_from_area) e a LIBERDADE RESIDUAL (shear livre: entropia/Ricci/materia iguais nao
 55982      # selecionam a coordenada de curvatura). [REAL/INPUT/OPEN]: existencia num ansatz, nao derivacao geral;
 55983      # lei de area geral e selecao da liberdade radiativa OPEN.
 55984      # Auditoria: hashes 100%; auditor exit 0; recompilacao independente 6/6 trio; guarda de colisao.
 55985      "TGLExt/PlaneWaveConnection.lean":
 55986  r'''-- ---------------------------------------------------------------------
 55987  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 55988  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 55989  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
 55990  --   conservada, habitante CURVO do casamento de area na familia (matched_wave_area; matched_wave_einstein
 55991  --   _from_area) e a LIBERDADE RESIDUAL: a soma dos coeficientes transversais e escolhida para casar a area;
 55992  --   a diferenca (shear) fica LIVRE — entropia, Ricci e materia iguais NAO selecionam a coordenada de
 55993  --   curvatura (matched_curvature_distinguishes; state_alone_not_curvature_coordinate); controles:
 55994  --   wave_wrong_trace_refused, zero_eta_nonzero_source_refused, zero_wave_vacuum/nonflat.
 55995  --   Estatuto [REAL / INPUT / OPEN]: construcao de EXISTENCIA dentro de um ansatz — nao e derivacao da
 55996  --   geometria geral a partir de omega(I)=1; lei de area geral e selecao da liberdade radiativa OPEN.
 55997  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16; manifesto conferido; auditor da
 55998  --   bancada exit 0; recompilacao INDEPENDENTE 6/6, axiomas no trio; guarda de colisao estatica no ROOT;
 55999  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 56000  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 56001  -- ---------------------------------------------------------------------
 56002  import TGLExt.PlaneWaveSolder
 56003  
 56004  set_option autoImplicit false
 56005  set_option maxHeartbeats 8000000
 56006  set_option maxRecDepth 4096
 56007  namespace ChatgptAudit.Wave029
 56008  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 56009  open scoped ContDiff Matrix.Norms.Elementwise
 56010  noncomputable section
 56011  
 56012  def waveTransverse (a c : ℝ) (x : Coordinate4) : Coordinate4 := ![0,a*x 1,c*x 2,0]
 56013  def waveConnection (a c : ℝ) (x : Coordinate4) : ConnectionMatrix4 :=
 56014    fun i r j => waveRaised r*(waveCovector j*waveTransverse a c x i+
 56015      waveCovector i*waveTransverse a c x j)+
 56016      waveTransverse a c x r*waveCovector i*waveCovector j
 56017  
 56018  theorem wave_metric_jet (a c : ℝ) (x : Coordinate4) (i : Fin 4) :
 56019      tensorFieldJet (frameMetricField (waveSolder a c)) x i=
 56020        (2*waveTransverse a c x i) • Matrix.vecMulVec waveCovector waveCovector := by
 56021    have he : frameMetricField (waveSolder a c)=
 56022        fun y => eta4+waveProfile a c y • Matrix.vecMulVec waveCovector waveCovector := by
 56023      funext y
 56024      exact wave_metric_formula a c y
 56025    rw [he]
 56026    have hf : DifferentiableAt ℝ (waveProfile a c) x :=
 56027      (wave_profile_smooth a c).differentiable (by simp) x
 56028    rw [tensorFieldJet_add (fun _ => eta4)
 56029      (fun y => waveProfile a c y • Matrix.vecMulVec waveCovector waveCovector) x
 56030      (fun j k => differentiableAt_const (eta4 j k))
 56031      (fun j k => hf.mul_const (Matrix.vecMulVec waveCovector waveCovector j k)),
 56032      tensorFieldJet_smul (waveProfile a c) (fun _ => Matrix.vecMulVec waveCovector waveCovector)
 56033        x hf (fun j k => differentiableAt_const (Matrix.vecMulVec waveCovector waveCovector j k))]
 56034    have hz (M : Tensor4) : tensorFieldJet (fun _ => M) x=0 := by
 56035      ext i j k
 56036      simp [tensorFieldJet,coordinatePartial]
 56037    simp only [hz,zero_add]
 56038    rw [wave_profile_partial]
 56039    fin_cases i <;> norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,waveTransverse,Pi.single_apply] <;> norm_num [Fin.ext_iff] <;> ring
 56040  
 56041  theorem wave_levi_civita (a c : ℝ) :
 56042      frameLeviCivita (waveSolder a c) (waveInverseSolder a c)=waveConnection a c := by
 56043    funext x i r j
 56044    change (inverseFrameMetricField (waveInverseSolder a c) x *
 56045      lowerChristoffelJet (tensorFieldJet (frameMetricField (waveSolder a c)) x) i) r j=_
 56046    simp only [wave_inverse_metric_formula,Matrix.mul_apply,lowerChristoffelJet,wave_metric_jet]
 56047    fin_cases i <;> fin_cases r <;> fin_cases j <;>
 56048      norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,waveConnection,waveTransverse,waveCovector,waveRaised,
 56049        eta4,Matrix.vecMulVec,Fin.sum_univ_four] <;> norm_num [Fin.ext_iff] <;> ring
 56050  
 56051  theorem wave_connection_smooth (a c : ℝ) : SmoothConnectionOn univ (waveConnection a c) := by
 56052    intro i r j
 56053    unfold waveConnection waveTransverse
 56054    fin_cases i <;> fin_cases r <;> fin_cases j <;> dsimp <;> fun_prop
 56055  
 56056  theorem wave_connection_torsion_free (a c : ℝ) (x : Coordinate4) (i j r : Fin 4) :
 56057      waveConnection a c x i r j=waveConnection a c x j r i := by
 56058    unfold waveConnection
 56059    ring
 56060  
 56061  theorem wave_transverse_partial (a c : ℝ) (x : Coordinate4) (i j : Fin 4) :
 56062      coordinatePartial (fun y => waveTransverse a c y j) x i=
 56063        if i=j then (if j=1 then a else if j=2 then c else 0) else 0 := by
 56064    fin_cases j
 56065    · simp [waveTransverse,coordinatePartial]
 56066    · have hf := (hasFDerivAt_apply (𝕜 := ℝ) 1 x).const_mul a
 56067      change fderiv ℝ (fun y : Coordinate4 => a*y 1) x (Pi.single i 1)=_
 56068      rw [hf.fderiv]
 56069      fin_cases i <;> norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,Pi.single_apply]
 56070    · have hf := (hasFDerivAt_apply (𝕜 := ℝ) 2 x).const_mul c
 56071      change fderiv ℝ (fun y : Coordinate4 => c*y 2) x (Pi.single i 1)=_
 56072      rw [hf.fderiv]
 56073      fin_cases i <;> norm_num [Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Matrix.one_apply,Fin.isValue,Pi.single_apply] <;> norm_num [Fin.ext_iff]
 56074    · simp [waveTransverse,coordinatePartial]
 56075  
 56076  #print axioms waveConnection
 56077  #print axioms wave_metric_jet
 56078  #print axioms wave_levi_civita
 56079  #print axioms wave_connection_smooth
 56080  #print axioms wave_connection_torsion_free
 56081  #print axioms wave_transverse_partial
 56082  end
 56083  end ChatgptAudit.Wave029
 56084  ''',
 56085      "TGLExt/PlaneWaveCurvature.lean":
 56086  r'''-- ---------------------------------------------------------------------
 56087  -- PEDRA DA BANCADA CHATGPT — ENTREGA_029 (06/09/2026), transposta em 06/09/2026
 56088  -- Lote 029: GEOMETRIA CURVA CONSTRUIDA — familia de soldas de onda plana (metrica e inversa reais,
 56089  --   Levi-Civita e curvatura CALCULADAS: wave_ricci, wave_einstein = (a+c) w (x) w), materia escalar
````
