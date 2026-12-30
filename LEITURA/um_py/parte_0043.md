<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 43 de 542 · reading edition, part 43 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 53.410 a 54.732 do um.py; bytes [3067776, 3138486) da fonte (o original exato desta faixa: `curl -L -r 3067776-3138485 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0042.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0044.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0043.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 53410  #print axioms likelihood_density_positive
 53411  #print axioms likelihood_density_selfadjoint
 53412  #print axioms likelihood_density_invertible
 53413  #print axioms likelihood_density_mem_factor
 53414  #print axioms likelihood_density_normalized
 53415  #print axioms likelihood_density_log
 53416  #print axioms likelihood_filter_log
 53417  #print axioms likelihood_density_log_unique
 53418  #print axioms bounded_density_power_eq_cocycle
 53419  #print axioms bounded_density_power_unitary
 53420  #print axioms likelihood_density_reference
 53421  #print axioms phase_quadratic_time_even
 53422  end
 53423  end ChatgptAudit.Density033
 53424  ''',
 53425      # ===== v323: ENTREGAS 031..032 DA BANCADA CHATGPT (06/09/2026) — 8 pedras =====
 53426      # 031: operador modular RELATIVO com dominio e fecho (S_rel, adjunto antilinear maximal, Delta_rel positivo
 53427      # auto-adjunto fechado). 032: COMUTACAO MODULAR — separacao de frequencias, grafico de Delta por testes fracos,
 53428      # B auto-adjunto comutante preserva o dominio; filtro/inverso idem; IGUALDADE dos dominios e dos operadores
 53429      # parciais (Delta_rel = verossimilhanca x Delta_omega como LinearPMap). [REAL/INPUT/OPEN]: familia comutante
 53430      # especificada; calculo funcional relativo, Connes/Araki completos, area e reconstrucao geral NAO pagos.
 53431      # Auditoria: hashes 100%; 2/2 auditores; recompilacao independente 8/8 trio; guarda de colisao.
 53432      "TGLExt/BoundedPositiveCongruence.lean":
 53433  r'''-- ---------------------------------------------------------------------
 53434  -- PEDRA DA BANCADA CHATGPT — ENTREGA_031 (06/09/2026), transposta em 06/09/2026
 53435  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 53436  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 53437  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 53438  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 53439  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 53440  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 53441  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 53442  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 53443  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 53444  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 53445  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 53446  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 53447  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 53448  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53449  -- ---------------------------------------------------------------------
 53450  import TGLExt.UnitaryPartialTransport
 53451  
 53452  set_option autoImplicit false
 53453  set_option maxHeartbeats 2000000
 53454  
 53455  namespace ChatgptAudit.Relative031
 53456  open Filter Topology Set ChatgptAudit.Transport027
 53457  noncomputable section
 53458  variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
 53459  
 53460  def boundedCongruenceDomain (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) : Submodule ℂ E :=
 53461    T.domain.comap e.toLinearMap
 53462  
 53463  def boundedCongruenceInput (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) :
 53464      boundedCongruenceDomain e T →ₗ[ℂ] T.domain where
 53465    toFun x := ⟨e (x : E),x.property⟩
 53466    map_add' x y := Subtype.ext (e.map_add (x : E) (y : E))
 53467    map_smul' c x := Subtype.ext (e.map_smul c (x : E))
 53468  
 53469  def boundedCongruence (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) : E →ₗ.[ℂ] E where
 53470    domain := boundedCongruenceDomain e T
 53471    toFun := e.toLinearMap.comp (T.toFun.comp (boundedCongruenceInput e T))
 53472  
 53473  theorem bounded_congruence_domain_iff (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x : E) :
 53474      x∈(boundedCongruence e T).domain ↔ e x∈T.domain := Iff.rfl
 53475  
 53476  theorem bounded_congruence_apply (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E)
 53477      (x : (boundedCongruence e T).domain) :
 53478      boundedCongruence e T x=e (T (boundedCongruenceInput e T x)) := rfl
 53479  
 53480  theorem bounded_congruence_input_coe (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E)
 53481      (x : (boundedCongruence e T).domain) :
 53482      (boundedCongruenceInput e T x : E)=e (x : E) := rfl
 53483  
 53484  def boundedCongruenceLift (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 53485      (boundedCongruence e T).domain :=
 53486    ⟨e.symm (x : E),by
 53487      change e (e.symm (x : E))∈T.domain
 53488      rw [e.apply_symm_apply]
 53489      exact x.property⟩
 53490  
 53491  theorem bounded_congruence_lift_coe (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 53492      (boundedCongruenceLift e T x : E)=e.symm (x : E) := rfl
 53493  
 53494  theorem bounded_congruence_input_lift (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 53495      boundedCongruenceInput e T (boundedCongruenceLift e T x)=x := by
 53496    apply Subtype.ext
 53497    exact e.apply_symm_apply (x : E)
 53498  
 53499  theorem bounded_congruence_lift_apply (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 53500      boundedCongruence e T (boundedCongruenceLift e T x)=e (T x) := by
 53501    rw [bounded_congruence_apply,bounded_congruence_input_lift]
 53502  
 53503  theorem bounded_congruence_graph_iff (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E) (x y : E) :
 53504      (x,y)∈(boundedCongruence e T).graph ↔ (e x,e.symm y)∈T.graph := by
 53505    rw [LinearPMap.mem_graph_iff,LinearPMap.mem_graph_iff]
 53506    constructor
 53507    · rintro ⟨z,hx,hy⟩
 53508      refine ⟨boundedCongruenceInput e T z,?_,?_⟩
 53509      · rw [bounded_congruence_input_coe,hx]
 53510      · change T (boundedCongruenceInput e T z)=e.symm y
 53511        exact (e.symm_apply_apply _).symm.trans (congrArg e.symm hy)
 53512    · rintro ⟨z,hx,hy⟩
 53513      refine ⟨boundedCongruenceLift e T z,?_,?_⟩
 53514      · rw [bounded_congruence_lift_coe,hx,e.symm_apply_apply]
 53515      · rw [bounded_congruence_lift_apply,hy,e.apply_symm_apply]
 53516  
 53517  theorem bounded_congruence_domain_dense (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E)
 53518      (hD : Dense (T.domain : Set E)) : Dense ((boundedCongruence e T).domain : Set E) := by
 53519    have hl : (T.domain : Set E) ⊆ e.symm ⁻¹' closure ((boundedCongruence e T).domain : Set E) := by
 53520      intro x hx
 53521      apply subset_closure
 53522      change e (e.symm x)∈T.domain
 53523      rw [e.apply_symm_apply]
 53524      exact hx
 53525    have hc := closure_minimal hl (isClosed_closure.preimage e.symm.continuous)
 53526    rw [hD.closure_eq] at hc
 53527    intro x
 53528    have hh := hc (mem_univ (e x))
 53529    simpa only [mem_preimage,e.symm_apply_apply] using hh
 53530  
 53531  theorem bounded_congruence_closed (e : E ≃L[ℂ] E) (T : E →ₗ.[ℂ] E)
 53532      (hT : T.IsClosed) : (boundedCongruence e T).IsClosed := by
 53533    have hg : ((boundedCongruence e T).graph : Set (E×E))=
 53534        (fun p : E×E => (e p.1,e.symm p.2)) ⁻¹' (T.graph : Set (E×E)) := by
 53535      ext p
 53536      exact bounded_congruence_graph_iff e T p.1 p.2
 53537    change IsClosed ((boundedCongruence e T).graph : Set (E×E))
 53538    rw [hg]
 53539    exact hT.preimage ((e.continuous.comp continuous_fst).prodMk
 53540      (e.symm.continuous.comp continuous_snd))
 53541  
 53542  variable [CompleteSpace E]
 53543  
 53544  theorem bounded_equiv_inner (e : E ≃L[ℂ] E)
 53545      (he : IsSelfAdjoint e.toContinuousLinearMap) (x y : E) :
 53546      inner ℂ (e x) y=inner ℂ x (e y) := by
 53547    have hs : ContinuousLinearMap.adjoint e.toContinuousLinearMap=e.toContinuousLinearMap :=
 53548      he.star_eq
 53549    change inner ℂ (e.toContinuousLinearMap x) y=
 53550      inner ℂ x (e.toContinuousLinearMap y)
 53551    rw [←ContinuousLinearMap.adjoint_inner_right,hs]
 53552  
 53553  theorem bounded_congruence_formal_adjoint (e : E ≃L[ℂ] E)
 53554      (he : IsSelfAdjoint e.toContinuousLinearMap) (T R : E →ₗ.[ℂ] E)
 53555      (hTR : T.IsFormalAdjoint R) :
 53556      (boundedCongruence e T).IsFormalAdjoint (boundedCongruence e R) := by
 53557    intro x y
 53558    change inner ℂ (e (T (boundedCongruenceInput e T x))) (y : E)=
 53559      inner ℂ (x : E) (e (R (boundedCongruenceInput e R y)))
 53560    calc
 53561      _=inner ℂ (T (boundedCongruenceInput e T x)) (e (y : E)) :=
 53562        bounded_equiv_inner e he _ _
 53563      _=inner ℂ (e (x : E)) (R (boundedCongruenceInput e R y)) :=
 53564        hTR (boundedCongruenceInput e T x) (boundedCongruenceInput e R y)
 53565      _=_ := bounded_equiv_inner e he _ _
 53566  
 53567  theorem bounded_congruence_selfadjoint (e : E ≃L[ℂ] E)
 53568      (he : IsSelfAdjoint e.toContinuousLinearMap)
 53569      (hi : IsSelfAdjoint e.symm.toContinuousLinearMap)
 53570      (T : E →ₗ.[ℂ] E) (hD : Dense (T.domain : Set E)) (hT : IsSelfAdjoint T) :
 53571      IsSelfAdjoint (boundedCongruence e T) := by
 53572    have hd := bounded_congruence_domain_dense e T hD
 53573    have hs : T.IsFormalAdjoint T := by
 53574      simpa only [LinearPMap.isSelfAdjoint_def.mp hT] using
 53575        (LinearPMap.adjoint_isFormalAdjoint (T := T) hD)
 53576    have hs' := bounded_congruence_formal_adjoint e he T T hs
 53577    have ha : LinearPMap.adjoint (boundedCongruence e T)≤boundedCongruence e T := by
 53578      apply LinearPMap.le_of_le_graph
 53579      rintro ⟨x,y⟩ hp
 53580      rw [LinearPMap.mem_graph_iff] at hp
 53581      obtain ⟨u,hu,hv⟩ := hp
 53582      apply (bounded_congruence_graph_iff e T x y).mpr
 53583      apply selfadjoint_weak_graph T hD hT
 53584      intro z
 53585      have hh := LinearPMap.adjoint_isFormalAdjoint (T := boundedCongruence e T) hd u
 53586        (boundedCongruenceLift e T z)
 53587      have hh' : inner ℂ y (e.symm (z : E))=inner ℂ x (e (T z)) := by
 53588        simpa only [bounded_congruence_lift_coe,bounded_congruence_lift_apply,hu,hv] using hh
 53589      calc
 53590        inner ℂ (e.symm y) (z : E)=inner ℂ y (e.symm (z : E)) :=
 53591          bounded_equiv_inner e.symm hi y (z : E)
 53592        _=inner ℂ x (e (T z)) := hh'
 53593        _=inner ℂ (e x) (T z) := (bounded_equiv_inner e he x (T z)).symm
 53594    rw [LinearPMap.isSelfAdjoint_def]
 53595    exact le_antisymm ha (hs'.le_adjoint hd)
 53596  
 53597  theorem bounded_congruence_quadratic (e : E ≃L[ℂ] E)
 53598      (he : IsSelfAdjoint e.toContinuousLinearMap) (T : E →ₗ.[ℂ] E)
 53599      (x : (boundedCongruence e T).domain) :
 53600      inner ℂ (x : E) (boundedCongruence e T x)=
 53601        inner ℂ (boundedCongruenceInput e T x : E) (T (boundedCongruenceInput e T x)) :=
 53602    (bounded_equiv_inner e he (x : E) (T (boundedCongruenceInput e T x))).symm
 53603  
 53604  theorem bounded_congruence_positive (e : E ≃L[ℂ] E)
 53605      (he : IsSelfAdjoint e.toContinuousLinearMap) (T : E →ₗ.[ℂ] E)
 53606      (hT : ∀ z : T.domain, 0≤(inner ℂ (z : E) (T z)).re)
 53607      (x : (boundedCongruence e T).domain) :
 53608      0≤(inner ℂ (x : E) (boundedCongruence e T x)).re := by
 53609    rw [bounded_congruence_quadratic e he T x]
 53610    exact hT (boundedCongruenceInput e T x)
 53611  
 53612  #print axioms boundedCongruenceDomain
 53613  #print axioms boundedCongruenceInput
 53614  #print axioms boundedCongruence
 53615  #print axioms bounded_congruence_domain_iff
 53616  #print axioms bounded_congruence_apply
 53617  #print axioms bounded_congruence_input_coe
 53618  #print axioms boundedCongruenceLift
 53619  #print axioms bounded_congruence_lift_coe
 53620  #print axioms bounded_congruence_input_lift
 53621  #print axioms bounded_congruence_lift_apply
 53622  #print axioms bounded_congruence_graph_iff
 53623  #print axioms bounded_congruence_domain_dense
 53624  #print axioms bounded_congruence_closed
 53625  #print axioms bounded_equiv_inner
 53626  #print axioms bounded_congruence_formal_adjoint
 53627  #print axioms bounded_congruence_selfadjoint
 53628  #print axioms bounded_congruence_quadratic
 53629  #print axioms bounded_congruence_positive
 53630  
 53631  end
 53632  end ChatgptAudit.Relative031
 53633  ''',
 53634      "TGLExt/RelativeFilterInverse.lean":
 53635  r'''-- ---------------------------------------------------------------------
 53636  -- PEDRA DA BANCADA CHATGPT — ENTREGA_031 (06/09/2026), transposta em 06/09/2026
 53637  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 53638  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 53639  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 53640  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 53641  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 53642  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 53643  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 53644  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 53645  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 53646  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 53647  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 53648  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 53649  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 53650  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53651  -- ---------------------------------------------------------------------
 53652  import TGLExt.LikelihoodCocycleControls
 53653  
 53654  set_option autoImplicit false
 53655  set_option maxHeartbeats 1000000
 53656  namespace ChatgptAudit.Relative031
 53657  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 53658    ChatgptAudit.Response028 ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 53659  noncomputable section
 53660  
 53661  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 53662    NormedAlgebra.restrictScalars ℚ ℂ _
 53663  local instance (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 53664    IsScalarTower.restrictScalars ℚ ℂ _
 53665  
 53666  def inverseLikelihoodFilter (b : SummableAmplitude) (t : ℝ) :
 53667      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 53668    NormedSpace.exp ((-1/2 : ℂ) • likelihoodGenerator b t)
 53669  
 53670  theorem filter_mul_inverse (b : SummableAmplitude) (t : ℝ) :
 53671      likelihoodFilter b t*inverseLikelihoodFilter b t=1 := by
 53672    have h : Commute ((1/2 : ℂ) • likelihoodGenerator b t)
 53673        ((-1/2 : ℂ) • likelihoodGenerator b t) :=
 53674      ((Commute.refl _).smul_left _).smul_right _
 53675    unfold likelihoodFilter inverseLikelihoodFilter
 53676    rw [←NormedSpace.exp_add_of_commute h,←add_smul]
 53677    norm_num
 53678  
 53679  theorem inverse_mul_filter (b : SummableAmplitude) (t : ℝ) :
 53680      inverseLikelihoodFilter b t*likelihoodFilter b t=1 := by
 53681    have h : Commute ((-1/2 : ℂ) • likelihoodGenerator b t)
 53682        ((1/2 : ℂ) • likelihoodGenerator b t) :=
 53683      ((Commute.refl _).smul_left _).smul_right _
 53684    unfold likelihoodFilter inverseLikelihoodFilter
 53685    rw [←NormedSpace.exp_add_of_commute h,←add_smul]
 53686    norm_num
 53687  
 53688  theorem inverse_filter_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 53689      IsSelfAdjoint (inverseLikelihoodFilter b t) := by
 53690    change star (inverseLikelihoodFilter b t)=inverseLikelihoodFilter b t
 53691    simp [inverseLikelihoodFilter,NormedSpace.star_exp,star_smul,
 53692      (likelihood_generator_selfadjoint b t).star_eq]
 53693  
 53694  theorem inverse_filter_mem_factor (b : SummableAmplitude) (t : ℝ) :
 53695      inverseLikelihoodFilter b t∈theFactorObject thirdThermalReference := by
 53696    apply NormedSpace.exp_mem (R := ℂ) (s := (theFactorObject thirdThermalReference).toStarSubalgebra)
 53697      (factor_norm_closed _)
 53698    exact (theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem
 53699      (likelihood_generator_mem_factor b t) _
 53700  
 53701  def likelihoodFilterEquiv (b : SummableAmplitude) (t : ℝ) :
 53702      TowerHilbert thirdThermalReference ≃L[ℂ] TowerHilbert thirdThermalReference where
 53703    toLinearEquiv :=
 53704      { toFun := likelihoodFilter b t
 53705        invFun := inverseLikelihoodFilter b t
 53706        map_add' := (likelihoodFilter b t).map_add
 53707        map_smul' := (likelihoodFilter b t).map_smul
 53708        left_inv := by
 53709          intro x
 53710          change (inverseLikelihoodFilter b t*likelihoodFilter b t) x=x
 53711          rw [inverse_mul_filter]
 53712          rfl
 53713        right_inv := by
 53714          intro x
 53715          change (likelihoodFilter b t*inverseLikelihoodFilter b t) x=x
 53716          rw [filter_mul_inverse]
 53717          rfl }
 53718    continuous_toFun := (likelihoodFilter b t).continuous
 53719    continuous_invFun := (inverseLikelihoodFilter b t).continuous
 53720  
 53721  theorem filter_equiv_apply (b : SummableAmplitude) (t : ℝ)
 53722      (x : TowerHilbert thirdThermalReference) :
 53723      likelihoodFilterEquiv b t x=likelihoodFilter b t x := rfl
 53724  
 53725  theorem inverse_filter_equiv_apply (b : SummableAmplitude) (t : ℝ)
 53726      (x : TowerHilbert thirdThermalReference) :
 53727      (likelihoodFilterEquiv b t).symm x=inverseLikelihoodFilter b t x := rfl
 53728  
 53729  theorem inverse_filter_vector (b : SummableAmplitude) (t : ℝ) :
 53730      inverseLikelihoodFilter b t (amplitudeVector b t)=hOmega thirdThermalReference := by
 53731    rw [←likelihood_filter_vector b t,←mul_apply_eq_comp,inverse_mul_filter]
 53732    rfl
 53733  
 53734  #print axioms inverseLikelihoodFilter
 53735  #print axioms likelihoodFilterEquiv
 53736  #print axioms filter_mul_inverse
 53737  #print axioms inverse_mul_filter
 53738  #print axioms inverse_filter_selfadjoint
 53739  #print axioms inverse_filter_mem_factor
 53740  #print axioms filter_equiv_apply
 53741  #print axioms inverse_filter_equiv_apply
 53742  #print axioms inverse_filter_vector
 53743  end
 53744  end ChatgptAudit.Relative031
 53745  ''',
 53746      "TGLExt/RelativeModularOperator.lean":
 53747  r'''-- ---------------------------------------------------------------------
 53748  -- PEDRA DA BANCADA CHATGPT — ENTREGA_031 (06/09/2026), transposta em 06/09/2026
 53749  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 53750  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 53751  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 53752  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 53753  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 53754  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 53755  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 53756  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 53757  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 53758  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 53759  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 53760  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 53761  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 53762  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53763  -- ---------------------------------------------------------------------
 53764  import TGLExt.RelativeTomitaClosure
 53765  import TGLExt.BoundedPositiveCongruence
 53766  import TGLExt.TomitaAdjoint
 53767  
 53768  set_option autoImplicit false
 53769  set_option maxHeartbeats 300000
 53770  namespace ChatgptAudit.Relative031
 53771  open Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 53772    ChatgptAudit.Response028 ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 53773  noncomputable section
 53774  
 53775  def relativeTomitaLift (b : SummableAmplitude) (t : ℝ)
 53776      (x : closedTomitaDomain thirdThermalReference) : relativeTomitaDomain b t :=
 53777    boundedCongruenceLift (likelihoodFilterEquiv b t) (closedModulatorCandidate thirdThermalReference) x
 53778  
 53779  theorem relative_tomita_input_lift (b : SummableAmplitude) (t : ℝ)
 53780      (x : closedTomitaDomain thirdThermalReference) :
 53781      relativeTomitaInput b t (relativeTomitaLift b t x)=x :=
 53782    bounded_congruence_input_lift (likelihoodFilterEquiv b t)
 53783      (closedModulatorCandidate thirdThermalReference) x
 53784  
 53785  theorem relative_tomita_lift_apply (b : SummableAmplitude) (t : ℝ)
 53786      (x : closedTomitaDomain thirdThermalReference) :
 53787      relativeTomita b t (relativeTomitaLift b t x)=closedTomita thirdThermalReference x := by
 53788    rw [relative_tomita_apply,relative_tomita_input_lift]
 53789  
 53790  def relativeTomitaAdjoint (b : SummableAmplitude) (t : ℝ) :
 53791      TowerHilbert thirdThermalReference →ₛₗ.[starRingEnd ℂ] TowerHilbert thirdThermalReference where
 53792    domain := tomitaAdjointDomain thirdThermalReference
 53793    toFun := (likelihoodFilter b t).toLinearMap.comp (closedTomitaAdjoint thirdThermalReference).toFun
 53794  
 53795  theorem relative_tomita_adjoint_apply (b : SummableAmplitude) (t : ℝ)
 53796      (y : tomitaAdjointDomain thirdThermalReference) :
 53797      relativeTomitaAdjoint b t y=likelihoodFilter b t (closedTomitaAdjoint thirdThermalReference y) := rfl
 53798  
 53799  theorem relative_tomita_adjoint_pairing (b : SummableAmplitude) (t : ℝ)
 53800      (x : relativeTomitaDomain b t) (y : tomitaAdjointDomain thirdThermalReference) :
 53801      inner ℂ (relativeTomita b t x) (y : TowerHilbert thirdThermalReference)=
 53802        inner ℂ (relativeTomitaAdjoint b t y) (x : TowerHilbert thirdThermalReference) := by
 53803    rw [relative_tomita_apply,tomita_adjoint_pairing]
 53804    exact (bounded_equiv_inner (likelihoodFilterEquiv b t)
 53805      (likelihood_filter_selfadjoint b t) _ _).symm
 53806  
 53807  theorem relative_tomita_adjoint_maximal (b : SummableAmplitude) (t : ℝ)
 53808      {y w : TowerHilbert thirdThermalReference}
 53809      (h : ∀ x : relativeTomitaDomain b t,
 53810        inner ℂ (relativeTomita b t x) y=inner ℂ w (x : TowerHilbert thirdThermalReference)) :
 53811      ∃ hy : y∈(relativeTomitaAdjoint b t).domain, relativeTomitaAdjoint b t ⟨y,hy⟩=w := by
 53812    have hh : ∀ z : closedTomitaDomain thirdThermalReference,
 53813        inner ℂ (closedTomita thirdThermalReference z) y=
 53814          inner ℂ (inverseLikelihoodFilter b t w) (z : TowerHilbert thirdThermalReference) := by
 53815      intro z
 53816      calc
 53817        _=inner ℂ (relativeTomita b t (relativeTomitaLift b t z)) y := by
 53818          rw [relative_tomita_lift_apply]
 53819        _=inner ℂ w ((likelihoodFilterEquiv b t).symm (z : TowerHilbert thirdThermalReference)) :=
 53820          h (relativeTomitaLift b t z)
 53821        _=_ := (bounded_equiv_inner (likelihoodFilterEquiv b t).symm
 53822          (inverse_filter_selfadjoint b t) _ _).symm
 53823    obtain ⟨hy,hz⟩ := tomita_adjoint_maximal hh
 53824    refine ⟨hy,?_⟩
 53825    exact (congrArg (likelihoodFilter b t) hz).trans
 53826      ((likelihoodFilterEquiv b t).apply_symm_apply w)
 53827  
 53828  theorem relative_tomita_adjoint_domain_iff (b : SummableAmplitude) (t : ℝ)
 53829      (y : TowerHilbert thirdThermalReference) :
 53830      y∈(relativeTomitaAdjoint b t).domain ↔
 53831        ∃ w : TowerHilbert thirdThermalReference, ∀ x : relativeTomitaDomain b t,
 53832          inner ℂ (relativeTomita b t x) y=inner ℂ w (x : TowerHilbert thirdThermalReference) := by
 53833    constructor
 53834    · intro hy
 53835      exact ⟨relativeTomitaAdjoint b t ⟨y,hy⟩,fun x => relative_tomita_adjoint_pairing b t x ⟨y,hy⟩⟩
 53836    · rintro ⟨w,hw⟩
 53837      exact (relative_tomita_adjoint_maximal b t hw).choose
 53838  
 53839  def relativeDelta (b : SummableAmplitude) (t : ℝ) :
 53840      TowerHilbert thirdThermalReference →ₗ.[ℂ] TowerHilbert thirdThermalReference :=
 53841    boundedCongruence (likelihoodFilterEquiv b t) (towerDeltaClosed thirdThermalReference)
 53842  
 53843  theorem relative_delta_domain_iff (b : SummableAmplitude) (t : ℝ)
 53844      (x : TowerHilbert thirdThermalReference) :
 53845      x∈(relativeDelta b t).domain ↔ likelihoodFilter b t x∈modularSquareDomain thirdThermalReference := Iff.rfl
 53846  
 53847  theorem relative_delta_apply (b : SummableAmplitude) (t : ℝ)
 53848      (x : (relativeDelta b t).domain) :
 53849      relativeDelta b t x=likelihoodFilter b t
 53850        (towerDeltaClosed thirdThermalReference
 53851          (boundedCongruenceInput (likelihoodFilterEquiv b t) (towerDeltaClosed thirdThermalReference) x)) := rfl
 53852  
 53853  theorem relative_delta_domain_dense (b : SummableAmplitude) (t : ℝ) :
 53854      Dense ((relativeDelta b t).domain : Set (TowerHilbert thirdThermalReference)) :=
 53855    bounded_congruence_domain_dense _ _ squareDomain_dense
 53856  
 53857  theorem relative_delta_closed (b : SummableAmplitude) (t : ℝ) :
 53858      (relativeDelta b t).IsClosed :=
 53859    bounded_congruence_closed _ _ delta_closed
 53860  
 53861  theorem relative_delta_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 53862      IsSelfAdjoint (relativeDelta b t) :=
 53863    bounded_congruence_selfadjoint (likelihoodFilterEquiv b t) (likelihood_filter_selfadjoint b t)
 53864      (inverse_filter_selfadjoint b t) (towerDeltaClosed thirdThermalReference)
 53865      (squareDomain_dense (P := thirdThermalReference)) (delta_selfadjoint (P := thirdThermalReference))
 53866  
 53867  theorem relative_delta_positive (b : SummableAmplitude) (t : ℝ)
 53868      (x : (relativeDelta b t).domain) :
 53869      0≤(inner ℂ (x : TowerHilbert thirdThermalReference) (relativeDelta b t x)).re :=
 53870    bounded_congruence_positive (likelihoodFilterEquiv b t) (likelihood_filter_selfadjoint b t)
 53871      (towerDeltaClosed thirdThermalReference) delta_positive x
 53872  
 53873  theorem relative_composition_domain (b : SummableAmplitude) (t : ℝ)
 53874      (x : relativeTomitaDomain b t) :
 53875      relativeTomita b t x∈(relativeTomitaAdjoint b t).domain ↔
 53876        (x : TowerHilbert thirdThermalReference)∈(relativeDelta b t).domain := by
 53877    change closedTomita thirdThermalReference (relativeTomitaInput b t x)∈
 53878      tomitaAdjointDomain thirdThermalReference ↔ _
 53879    rw [tomita_composition_domain,relative_delta_domain_iff,squareDomain_iff]
 53880    constructor
 53881    · intro hx
 53882      exact ⟨(relativeTomitaInput b t x).property,hx⟩
 53883    · rintro ⟨_,hx⟩
 53884      exact hx
 53885  
 53886  theorem relative_delta_domain_le (b : SummableAmplitude) (t : ℝ) :
 53887      (relativeDelta b t).domain≤relativeTomitaDomain b t := by
 53888    intro x hx
 53889    exact squareDomain_le hx
 53890  
 53891  def relativeDeltaTomitaInput (b : SummableAmplitude) (t : ℝ) :
 53892      (relativeDelta b t).domain →ₗ[ℂ] relativeTomitaDomain b t :=
 53893    Submodule.inclusion (relative_delta_domain_le b t)
 53894  
 53895  theorem relative_delta_tomita_mem_adjoint (b : SummableAmplitude) (t : ℝ)
 53896      (x : (relativeDelta b t).domain) :
 53897      relativeTomita b t (relativeDeltaTomitaInput b t x)∈(relativeTomitaAdjoint b t).domain :=
 53898    (relative_composition_domain b t (relativeDeltaTomitaInput b t x)).mpr x.property
 53899  
 53900  theorem relative_tomita_adjoint_comp_is_delta (b : SummableAmplitude) (t : ℝ)
 53901      (x : (relativeDelta b t).domain) :
 53902      relativeTomitaAdjoint b t
 53903        ⟨relativeTomita b t (relativeDeltaTomitaInput b t x),relative_delta_tomita_mem_adjoint b t x⟩=
 53904          relativeDelta b t x := by
 53905    exact congrArg (likelihoodFilter b t)
 53906      (tomita_adjoint_comp_is_delta
 53907        (boundedCongruenceInput (likelihoodFilterEquiv b t) (towerDeltaClosed thirdThermalReference) x))
 53908  
 53909  theorem relative_delta_quadratic_is_tomita_norm (b : SummableAmplitude) (t : ℝ)
 53910      (x : (relativeDelta b t).domain) :
 53911      (inner ℂ (x : TowerHilbert thirdThermalReference) (relativeDelta b t x)).re=
 53912        ‖relativeTomita b t (relativeDeltaTomitaInput b t x)‖^2 := by
 53913    exact (congrArg Complex.re (bounded_congruence_quadratic
 53914      (likelihoodFilterEquiv b t) (likelihood_filter_selfadjoint b t)
 53915      (towerDeltaClosed thirdThermalReference) x)).trans
 53916        (delta_quadratic_is_tomita_norm
 53917          (boundedCongruenceInput (likelihoodFilterEquiv b t) (towerDeltaClosed thirdThermalReference) x))
 53918  
 53919  #print axioms relativeTomitaLift
 53920  #print axioms relative_tomita_input_lift
 53921  #print axioms relative_tomita_lift_apply
 53922  #print axioms relativeTomitaAdjoint
 53923  #print axioms relative_tomita_adjoint_apply
 53924  #print axioms relative_tomita_adjoint_pairing
 53925  #print axioms relative_tomita_adjoint_maximal
 53926  #print axioms relative_tomita_adjoint_domain_iff
 53927  #print axioms relativeDelta
 53928  #print axioms relative_delta_domain_iff
 53929  #print axioms relative_delta_apply
 53930  #print axioms relative_delta_domain_dense
 53931  #print axioms relative_delta_closed
 53932  #print axioms relative_delta_selfadjoint
 53933  #print axioms relative_delta_positive
 53934  #print axioms relative_composition_domain
 53935  #print axioms relative_delta_domain_le
 53936  #print axioms relativeDeltaTomitaInput
 53937  #print axioms relative_delta_tomita_mem_adjoint
 53938  #print axioms relative_tomita_adjoint_comp_is_delta
 53939  #print axioms relative_delta_quadratic_is_tomita_norm
 53940  end
 53941  end ChatgptAudit.Relative031
 53942  ''',
 53943      "TGLExt/RelativeTomitaClosure.lean":
 53944  r'''-- ---------------------------------------------------------------------
 53945  -- PEDRA DA BANCADA CHATGPT — ENTREGA_031 (06/09/2026), transposta em 06/09/2026
 53946  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 53947  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 53948  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 53949  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 53950  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 53951  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 53952  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 53953  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 53954  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 53955  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 53956  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 53957  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 53958  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 53959  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 53960  -- ---------------------------------------------------------------------
 53961  import TGLExt.RelativeFilterInverse
 53962  import TGLExt.BoundedPositiveCongruence
 53963  
 53964  set_option autoImplicit false
 53965  set_option maxHeartbeats 1800000
 53966  namespace ChatgptAudit.Relative031
 53967  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 53968    ChatgptAudit.Response028 ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 53969  noncomputable section
 53970  
 53971  def relativePairHomeomorph (b : SummableAmplitude) (t : ℝ) :
 53972      (TowerHilbert thirdThermalReference×TowerHilbert thirdThermalReference) ≃ₜ
 53973        (TowerHilbert thirdThermalReference×TowerHilbert thirdThermalReference) :=
 53974    (likelihoodFilterEquiv b t).symm.toHomeomorph.prodCongr (Homeomorph.refl _)
 53975  
 53976  def relativeTomitaGraph (b : SummableAmplitude) (t : ℝ) :
 53977      Set (TowerHilbert thirdThermalReference×TowerHilbert thirdThermalReference) :=
 53978    {p | ∃ A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference,
 53979      A∈theFactorObject thirdThermalReference ∧
 53980        p=(A (hOmega thirdThermalReference),(star A) (amplitudeVector b t))}
 53981  
 53982  theorem relative_tomita_graph_image (b : SummableAmplitude) (t : ℝ) :
 53983      relativePairHomeomorph b t '' tomitaGraph thirdThermalReference=relativeTomitaGraph b t := by
 53984    ext p
 53985    constructor
 53986    · rintro ⟨q,⟨A,hA,rfl⟩,rfl⟩
 53987      refine ⟨inverseLikelihoodFilter b t*A,
 53988        (theFactorObject thirdThermalReference).mul_mem (inverse_filter_mem_factor b t) hA,?_⟩
 53989      change (inverseLikelihoodFilter b t (A (hOmega thirdThermalReference)),
 53990        (star A) (hOmega thirdThermalReference))=_
 53991      apply Prod.ext
 53992      · rfl
 53993      · change (star A) (hOmega thirdThermalReference)=
 53994          (star (inverseLikelihoodFilter b t*A)) (amplitudeVector b t)
 53995        rw [star_mul,(inverse_filter_selfadjoint b t).star_eq]
 53996        change (star A) (hOmega thirdThermalReference)=
 53997          (star A) (inverseLikelihoodFilter b t (amplitudeVector b t))
 53998        rw [inverse_filter_vector]
 53999    · rintro ⟨A,hA,rfl⟩
 54000      refine ⟨((likelihoodFilter b t*A) (hOmega thirdThermalReference),
 54001        (star (likelihoodFilter b t*A)) (hOmega thirdThermalReference)),
 54002        ⟨likelihoodFilter b t*A,
 54003          (theFactorObject thirdThermalReference).mul_mem (likelihood_filter_mem_factor b t) hA,rfl⟩,?_⟩
 54004      change (inverseLikelihoodFilter b t ((likelihoodFilter b t*A) (hOmega thirdThermalReference)),
 54005        (star (likelihoodFilter b t*A)) (hOmega thirdThermalReference))=_
 54006      apply Prod.ext
 54007      · change ((inverseLikelihoodFilter b t*likelihoodFilter b t)*A) (hOmega thirdThermalReference)=_
 54008        rw [inverse_mul_filter,one_mul]
 54009      · change (star (likelihoodFilter b t*A)) (hOmega thirdThermalReference)=
 54010          (star A) (amplitudeVector b t)
 54011        rw [star_mul,(likelihood_filter_selfadjoint b t).star_eq]
 54012        change (star A) (likelihoodFilter b t (hOmega thirdThermalReference))=
 54013          (star A) (amplitudeVector b t)
 54014        rw [likelihood_filter_vector]
 54015  
 54016  theorem relative_tomita_closed_graph_image (b : SummableAmplitude) (t : ℝ) :
 54017      relativePairHomeomorph b t '' closure (tomitaGraph thirdThermalReference)=
 54018        closure (relativeTomitaGraph b t) := by
 54019    rw [(relativePairHomeomorph b t).image_closure,relative_tomita_graph_image]
 54020  
 54021  theorem relative_tomita_closed_graph_iff (b : SummableAmplitude) (t : ℝ)
 54022      (x y : TowerHilbert thirdThermalReference) :
 54023      (x,y)∈closure (relativeTomitaGraph b t) ↔
 54024        (likelihoodFilter b t x,y)∈closure (tomitaGraph thirdThermalReference) := by
 54025    rw [←relative_tomita_closed_graph_image]
 54026    change (x,y)∈relativePairHomeomorph b t '' closure (tomitaGraph thirdThermalReference) ↔
 54027      (relativePairHomeomorph b t).symm (x,y)∈closure (tomitaGraph thirdThermalReference)
 54028    constructor
 54029    · rintro ⟨p,hp,hp'⟩
 54030      rw [←hp',(relativePairHomeomorph b t).symm_apply_apply]
 54031      exact hp
 54032    · intro hp
 54033      exact ⟨(relativePairHomeomorph b t).symm (x,y),hp,
 54034        (relativePairHomeomorph b t).apply_symm_apply (x,y)⟩
 54035  
 54036  def relativeTomitaDomain (b : SummableAmplitude) (t : ℝ) :
 54037      Submodule ℂ (TowerHilbert thirdThermalReference) :=
 54038    (closedTomitaDomain thirdThermalReference).comap (likelihoodFilter b t).toLinearMap
 54039  
 54040  def relativeTomitaInput (b : SummableAmplitude) (t : ℝ) :
 54041      relativeTomitaDomain b t →ₗ[ℂ] closedTomitaDomain thirdThermalReference where
 54042    toFun x := ⟨likelihoodFilter b t (x : TowerHilbert thirdThermalReference),x.property⟩
 54043    map_add' x y := Subtype.ext ((likelihoodFilter b t).map_add
 54044      (x : TowerHilbert thirdThermalReference) (y : TowerHilbert thirdThermalReference))
 54045    map_smul' c x := Subtype.ext ((likelihoodFilter b t).map_smul c (x : TowerHilbert thirdThermalReference))
 54046  
 54047  def relativeTomita (b : SummableAmplitude) (t : ℝ) :
 54048      relativeTomitaDomain b t →ₛₗ[starRingEnd ℂ] TowerHilbert thirdThermalReference :=
 54049    (closedTomita thirdThermalReference).comp (relativeTomitaInput b t)
 54050  
 54051  theorem relative_tomita_apply (b : SummableAmplitude) (t : ℝ)
 54052      (x : relativeTomitaDomain b t) :
 54053      relativeTomita b t x=closedTomita thirdThermalReference (relativeTomitaInput b t x) := rfl
 54054  
 54055  theorem relative_tomita_graph (b : SummableAmplitude) (t : ℝ)
 54056      (x : relativeTomitaDomain b t) :
 54057      ((x : TowerHilbert thirdThermalReference),relativeTomita b t x)∈closure (relativeTomitaGraph b t) := by
 54058    apply (relative_tomita_closed_graph_iff b t _ _).mpr
 54059    exact closedTomita_graph (relativeTomitaInput b t x)
 54060  
 54061  theorem relative_tomita_domain_iff (b : SummableAmplitude) (t : ℝ)
 54062      (x : TowerHilbert thirdThermalReference) :
 54063      x∈relativeTomitaDomain b t ↔ ∃ y, (x,y)∈closure (relativeTomitaGraph b t) := by
 54064    constructor
 54065    · intro hx
 54066      exact ⟨relativeTomita b t ⟨x,hx⟩,relative_tomita_graph b t ⟨x,hx⟩⟩
 54067    · rintro ⟨y,hxy⟩
 54068      exact ⟨y,(relative_tomita_closed_graph_iff b t x y).mp hxy⟩
 54069  
 54070  theorem relative_tomita_single_valued (b : SummableAmplitude) (t : ℝ)
 54071      (x y z : TowerHilbert thirdThermalReference)
 54072      (hy : (x,y)∈closure (relativeTomitaGraph b t))
 54073      (hz : (x,z)∈closure (relativeTomitaGraph b t)) : y=z :=
 54074    tomita_graph_closure_single_valued _ _ _
 54075      ((relative_tomita_closed_graph_iff b t x y).mp hy)
 54076      ((relative_tomita_closed_graph_iff b t x z).mp hz)
 54077  
 54078  theorem unique_graph_range {E F : Type} (D : Set E) (G : Set (E×F)) (f : D→F)
 54079      (hd : ∀ x, x∈D ↔ ∃ y, (x,y)∈G)
 54080      (hf : ∀ x : D, ((x : E),f x)∈G)
 54081      (hu : ∀ x y z, (x,y)∈G → (x,z)∈G → y=z) :
 54082      range (fun x : D => ((x : E),f x))=G := by
 54083    apply Set.Subset.antisymm
 54084    · rintro _ ⟨x,rfl⟩
 54085      exact hf x
 54086    · rintro ⟨x,y⟩ hxy
 54087      have hx : x∈D := (hd x).mpr ⟨y,hxy⟩
 54088      have heq : f ⟨x,hx⟩=y := hu x _ y (hf ⟨x,hx⟩) hxy
 54089      exact ⟨⟨x,hx⟩,congrArg (fun z : F => (x,z)) heq⟩
 54090  
 54091  theorem relative_tomita_closed_graph_eq (b : SummableAmplitude) (t : ℝ) :
 54092      range (fun x : relativeTomitaDomain b t =>
 54093        ((x : TowerHilbert thirdThermalReference),relativeTomita b t x))=
 54094          closure (relativeTomitaGraph b t) :=
 54095    unique_graph_range (relativeTomitaDomain b t) (closure (relativeTomitaGraph b t))
 54096      (relativeTomita b t) (relative_tomita_domain_iff b t)
 54097      (relative_tomita_graph b t) (relative_tomita_single_valued b t)
 54098  
 54099  theorem relative_tomita_closed (b : SummableAmplitude) (t : ℝ) :
 54100      IsClosed (range (fun x : relativeTomitaDomain b t =>
 54101        ((x : TowerHilbert thirdThermalReference),relativeTomita b t x))) := by
 54102    rw [relative_tomita_closed_graph_eq]
 54103    exact isClosed_closure
 54104  
 54105  theorem relative_tomita_domain_dense (b : SummableAmplitude) (t : ℝ) :
 54106      Dense (relativeTomitaDomain b t : Set (TowerHilbert thirdThermalReference)) :=
 54107    bounded_congruence_domain_dense (likelihoodFilterEquiv b t)
 54108      (closedModulatorCandidate thirdThermalReference) closedTomita_domain_dense
 54109  
 54110  theorem relative_factor_vector_mem (b : SummableAmplitude) (t : ℝ)
 54111      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 54112      (hA : A∈theFactorObject thirdThermalReference) :
 54113      A (hOmega thirdThermalReference)∈relativeTomitaDomain b t := by
 54114    rw [relative_tomita_domain_iff]
 54115    exact ⟨(star A) (amplitudeVector b t),subset_closure ⟨A,hA,rfl⟩⟩
 54116  
 54117  theorem relative_tomita_extends_star (b : SummableAmplitude) (t : ℝ)
 54118      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 54119      (hA : A∈theFactorObject thirdThermalReference) :
 54120      relativeTomita b t ⟨A (hOmega thirdThermalReference),relative_factor_vector_mem b t A hA⟩=
 54121        (star A) (amplitudeVector b t) :=
 54122    relative_tomita_single_valued b t _ _ _
 54123      (relative_tomita_graph b t ⟨_,relative_factor_vector_mem b t A hA⟩)
 54124      (subset_closure ⟨A,hA,rfl⟩)
 54125  
 54126  #print axioms relativeTomitaGraph
 54127  #print axioms relativeTomitaDomain
 54128  #print axioms relativeTomita
 54129  #print axioms relative_tomita_graph_image
 54130  #print axioms relative_tomita_closed_graph_image
 54131  #print axioms relative_tomita_closed_graph_iff
 54132  #print axioms relative_tomita_apply
 54133  #print axioms relative_tomita_graph
 54134  #print axioms relative_tomita_domain_iff
 54135  #print axioms relative_tomita_single_valued
 54136  #print axioms unique_graph_range
 54137  #print axioms relative_tomita_closed_graph_eq
 54138  #print axioms relative_tomita_closed
 54139  #print axioms relative_tomita_domain_dense
 54140  #print axioms relative_factor_vector_mem
 54141  #print axioms relative_tomita_extends_star
 54142  end
 54143  end ChatgptAudit.Relative031
 54144  ''',
 54145      "TGLExt/ModularDomainCommutation.lean":
 54146  r'''-- ---------------------------------------------------------------------
 54147  -- PEDRA DA BANCADA CHATGPT — ENTREGA_032 (06/09/2026), transposta em 06/09/2026
 54148  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 54149  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 54150  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 54151  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 54152  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 54153  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 54154  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 54155  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 54156  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 54157  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 54158  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 54159  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 54160  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54161  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54162  -- ---------------------------------------------------------------------
 54163  import TGLExt.ModularEigenRecognition
 54164  
 54165  set_option autoImplicit false
 54166  set_option maxHeartbeats 1800000
 54167  
 54168  namespace ChatgptAudit.Commutation032
 54169  open TGLExt ChatgptAudit
 54170  noncomputable section
 54171  
 54172  theorem bounded_selfadjoint_inner (P : SiteProfile)
 54173      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsSelfAdjoint B)
 54174      (x y : TowerHilbert P) :
 54175      inner ℂ (B x) y=inner ℂ x (B y) := by
 54176    have hs : ContinuousLinearMap.adjoint B=B := hB.star_eq
 54177    rw [←ContinuousLinearMap.adjoint_inner_right,hs]
 54178  
 54179  theorem modular_fixed_commutes_with_flow (P : SiteProfile)
 54180      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 54181      (hfixed : ∀ s : ℝ, modularConjugation P s B=B)
 54182      (s : ℝ) (x : TowerHilbert P) :
 54183      modularFlow P s (B x)=B (modularFlow P s x) := by
 54184    have h := congrArg (fun A : TowerHilbert P →L[ℂ] TowerHilbert P =>
 54185      A (modularFlow P s x)) (hfixed s)
 54186    change modularFlow P s (B (modularFlow P (-s) (modularFlow P s x)))=
 54187      B (modularFlow P s x) at h
 54188    rw [modularFlow_inverse] at h
 54189    exact h
 54190  
 54191  theorem flow_commuting_modular_fixed (P : SiteProfile)
 54192      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 54193      (hcomm : ∀ (s : ℝ) (x : TowerHilbert P),
 54194        modularFlow P s (B x)=B (modularFlow P s x))
 54195      (s : ℝ) : modularConjugation P s B=B := by
 54196    ext x
 54197    change modularFlow P s (B (modularFlow P (-s) x))=B x
 54198    rw [hcomm,modularFlow_group,add_neg_cancel,modularFlow_zero_time]
 54199  
 54200  theorem commuting_operator_delta_eigen_graph (P : SiteProfile)
 54201      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 54202      (hcomm : ∀ (s : ℝ) (x : TowerHilbert P),
 54203        modularFlow P s (B x)=B (modularFlow P s x))
 54204      (N : ℕ) (i j : chainIdx N) :
 54205      (B (localEigenvector P N i j),
 54206        (localEigenvalue P N i j : ℂ) • B (localEigenvector P N i j))∈
 54207          (towerDeltaClosed P).graph := by
 54208    have hx (s : ℝ) :
 54209        modularFlow P s (B (localEigenvector P N i j))=
 54210          modularPhase s (Real.log (localEigenvalue P N i j)) •
 54211            B (localEigenvector P N i j) := by
 54212      rw [hcomm,modularFlow_eigenvector,map_smul]
 54213    have h := flow_eigen_implies_delta_graph P (Real.log (localEigenvalue P N i j))
 54214      (B (localEigenvector P N i j)) hx
 54215    simpa only [Real.exp_log (localEigenvalue_pos (P := P) N i j)] using h
 54216  
 54217  theorem commuting_operator_delta_graph (P : SiteProfile)
 54218      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsSelfAdjoint B)
 54219      (hcomm : ∀ (s : ℝ) (x : TowerHilbert P),
 54220        modularFlow P s (B x)=B (modularFlow P s x))
 54221      (x : (towerDeltaClosed P).domain) :
 54222      (B (x : TowerHilbert P),B (towerDeltaClosed P x))∈(towerDeltaClosed P).graph := by
 54223    apply weak_delta_mem_graph
 54224    apply weak_delta_of_eigen_tests (P := P)
 54225    intro N i j
 54226    let v := localEigenvector P N i j
 54227    let w := localEigenvalue P N i j
 54228    have hg := commuting_operator_delta_eigen_graph P B hcomm N i j
 54229    rw [LinearPMap.mem_graph_iff] at hg
 54230    obtain ⟨z,hz,hy⟩ := hg
 54231    change (z : TowerHilbert P)=B v at hz
 54232    change towerDeltaClosed P z=(w : ℂ) • B v at hy
 54233    change inner ℂ v (B (towerDeltaClosed P x))=
 54234      inner ℂ ((w : ℂ) • v) (B (x : TowerHilbert P))
 54235    calc
 54236      _=inner ℂ (B v) (towerDeltaClosed P x) :=
 54237        (bounded_selfadjoint_inner P B hB v (towerDeltaClosed P x)).symm
 54238      _=inner ℂ (z : TowerHilbert P) (towerDeltaClosed P x) := by rw [hz]
 54239      _=inner ℂ (towerDeltaClosed P z) (x : TowerHilbert P) :=
 54240        (delta_is_symmetric (P := P) z x).symm
 54241      _=inner ℂ ((w : ℂ) • B v) (x : TowerHilbert P) := by rw [hy]
 54242      _=inner ℂ (B ((w : ℂ) • v)) (x : TowerHilbert P) := by rw [map_smul]
 54243      _=_ := bounded_selfadjoint_inner P B hB ((w : ℂ) • v) (x : TowerHilbert P)
 54244  
 54245  theorem commuting_operator_preserves_delta_domain (P : SiteProfile)
 54246      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsSelfAdjoint B)
 54247      (hcomm : ∀ (s : ℝ) (x : TowerHilbert P),
 54248        modularFlow P s (B x)=B (modularFlow P s x))
 54249      (x : TowerHilbert P) (hx : x∈(towerDeltaClosed P).domain) :
 54250      B x∈(towerDeltaClosed P).domain :=
 54251    LinearPMap.mem_domain_of_mem_graph (commuting_operator_delta_graph P B hB hcomm ⟨x,hx⟩)
 54252  
 54253  theorem commuting_operator_delta_apply (P : SiteProfile)
 54254      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsSelfAdjoint B)
 54255      (hcomm : ∀ (s : ℝ) (x : TowerHilbert P),
 54256        modularFlow P s (B x)=B (modularFlow P s x))
 54257      (x : (towerDeltaClosed P).domain) :
 54258      towerDeltaClosed P
 54259        ⟨B (x : TowerHilbert P),
 54260          commuting_operator_preserves_delta_domain P B hB hcomm (x : TowerHilbert P) x.property⟩=
 54261        B (towerDeltaClosed P x) := by
 54262    have hg := commuting_operator_delta_graph P B hB hcomm x
 54263    rw [LinearPMap.mem_graph_iff] at hg
 54264    obtain ⟨z,hz,hy⟩ := hg
 54265    have he : z=
 54266        (⟨B (x : TowerHilbert P),
 54267          commuting_operator_preserves_delta_domain P B hB hcomm (x : TowerHilbert P) x.property⟩ :
 54268            (towerDeltaClosed P).domain) := Subtype.ext hz
 54269    rw [←he]
 54270    exact hy
 54271  
 54272  theorem modular_fixed_delta_graph (P : SiteProfile)
 54273      (B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : IsSelfAdjoint B)
 54274      (hfixed : ∀ s : ℝ, modularConjugation P s B=B)
 54275      (x : (towerDeltaClosed P).domain) :
 54276      (B (x : TowerHilbert P),B (towerDeltaClosed P x))∈(towerDeltaClosed P).graph :=
 54277    commuting_operator_delta_graph P B hB (modular_fixed_commutes_with_flow P B hfixed) x
 54278  
 54279  #print axioms bounded_selfadjoint_inner
 54280  #print axioms modular_fixed_commutes_with_flow
 54281  #print axioms flow_commuting_modular_fixed
 54282  #print axioms commuting_operator_delta_eigen_graph
 54283  #print axioms commuting_operator_delta_graph
 54284  #print axioms commuting_operator_preserves_delta_domain
 54285  #print axioms commuting_operator_delta_apply
 54286  #print axioms modular_fixed_delta_graph
 54287  
 54288  end
 54289  end ChatgptAudit.Commutation032
 54290  ''',
 54291      "TGLExt/ModularEigenRecognition.lean":
 54292  r'''-- ---------------------------------------------------------------------
 54293  -- PEDRA DA BANCADA CHATGPT — ENTREGA_032 (06/09/2026), transposta em 06/09/2026
 54294  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 54295  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 54296  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 54297  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 54298  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 54299  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 54300  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 54301  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 54302  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 54303  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 54304  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 54305  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 54306  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54307  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54308  -- ---------------------------------------------------------------------
 54309  import TGLExt.PhaseFrequencySeparation
 54310  import TGLExt.ExpectationProjection
 54311  
 54312  set_option autoImplicit false
 54313  set_option maxHeartbeats 400000
 54314  namespace ChatgptAudit.Commutation032
 54315  open Matrix Filter Topology Set TGLExt ChatgptAudit
 54316  noncomputable section
 54317  
 54318  theorem matrix_inner_test_ext {m n E : Type} [Fintype m] [Fintype n]
 54319      [DecidableEq m] [DecidableEq n] [NormedAddCommGroup E] [InnerProductSpace ℂ E]
 54320      (f g : Matrix m n ℂ →ₗ[ℂ] E) (y x : E)
 54321      (h : ∀ i j, inner ℂ (f (Matrix.single i j 1)) y=
 54322        inner ℂ (g (Matrix.single i j 1)) x)
 54323      (a : Matrix m n ℂ) :
 54324      inner ℂ (f a) y=inner ℂ (g a) x := by
 54325    rw [Matrix.matrix_eq_sum_single a]
 54326    simp only [map_sum,sum_inner]
 54327    apply Finset.sum_congr rfl
 54328    intro i _
 54329    apply Finset.sum_congr rfl
 54330    intro j _
 54331    have hs : Matrix.single i j (a i j)=(a i j) • Matrix.single i j (1 : ℂ) := by
 54332      ext k l
 54333      by_cases hij : i=k ∧ j=l <;> simp [hij]
 54334    rw [hs,map_smul,map_smul,inner_smul_left,inner_smul_left,h i j]
 54335  
 54336  def localDeltaInput (P : SiteProfile) (N : ℕ) :
 54337      Matrix (chainIdx N) (chainIdx N) ℂ →ₗ[ℂ] modularSquareDomain P :=
 54338    (levelEmbedding P N).codRestrict (modularSquareDomain P)
 54339      (fun a => levelSpace_mem_squareDomain (P := P) (N := N) ⟨a,rfl⟩)
 54340  
 54341  theorem local_delta_input_coe (P : SiteProfile) (N : ℕ)
 54342      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 54343      (localDeltaInput P N a : TowerHilbert P)=levelEmbedding P N a := rfl
 54344  
 54345  theorem local_delta_input_single (P : SiteProfile) (N : ℕ) (i j : chainIdx N) :
 54346      towerDeltaClosed P (localDeltaInput P N (Matrix.single i j 1))=
 54347        (localEigenvalue P N i j : ℂ) • localEigenvector P N i j :=
 54348    delta_eigenvector N i j
 54349  
 54350  theorem weak_delta_of_eigen_tests {P : SiteProfile} {x y : TowerHilbert P}
 54351      (h : ∀ (N : ℕ) (i j : chainIdx N),
 54352        inner ℂ (localEigenvector P N i j) y=
 54353          inner ℂ ((localEigenvalue P N i j : ℂ) • localEigenvector P N i j) x) :
 54354      WeakDeltaPair P x y := by
 54355    rintro N ⟨_,a,rfl⟩
 54356    apply matrix_inner_test_ext (levelEmbedding P N)
 54357      ((towerDeltaClosed P).toFun.comp (localDeltaInput P N)) y x
 54358    intro i j
 54359    change inner ℂ (localEigenvector P N i j) y=
 54360      inner ℂ (towerDeltaClosed P (localDeltaInput P N (Matrix.single i j 1))) x
 54361    rw [local_delta_input_single]
 54362    exact h N i j
 54363  
 54364  theorem delta_graph_of_eigen_tests {P : SiteProfile} {x y : TowerHilbert P}
 54365      (h : ∀ (N : ℕ) (i j : chainIdx N),
 54366        inner ℂ (localEigenvector P N i j) y=
 54367          inner ℂ ((localEigenvalue P N i j : ℂ) • localEigenvector P N i j) x) :
 54368      (x,y)∈(towerDeltaClosed P).graph :=
 54369    weak_delta_mem_graph (weak_delta_of_eigen_tests h)
 54370  
 54371  theorem modular_phase_star_neg (s r : ℝ) :
 54372      star (modularPhase (-s) r)=modularPhase s r := by
 54373    unfold modularPhase
 54374    rw [Complex.star_def,←Complex.exp_conj]
 54375    congr 1
 54376    simp only [map_mul,Complex.conj_ofReal,Complex.conj_I]
 54377    push_cast
 54378    ring
 54379  
 54380  theorem flow_eigen_inner_frequencies (P : SiteProfile) (r : ℝ) (x : TowerHilbert P)
 54381      (hx : ∀ s : ℝ, modularFlow P s x=modularPhase s r • x)
 54382      (N : ℕ) (i j : chainIdx N) (s : ℝ) :
 54383      modularPhase s r*inner ℂ (localEigenvector P N i j) x=
 54384        modularPhase s (Real.log (localEigenvalue P N i j))*
 54385          inner ℂ (localEigenvector P N i j) x := by
 54386    calc
 54387      _=inner ℂ (localEigenvector P N i j) (modularFlow P s x) := by
 54388        rw [hx,inner_smul_right]
 54389      _=inner ℂ (modularFlow P (-s) (localEigenvector P N i j)) x :=
 54390        flow_inner_transport s _ x
 54391      _=_ := by
 54392        rw [modularFlow_eigenvector,inner_smul_left]
 54393        change star (modularPhase (-s) (Real.log (localEigenvalue P N i j)))*
 54394          inner ℂ (localEigenvector P N i j) x=_
 54395        rw [modular_phase_star_neg]
 54396  
 54397  theorem flow_eigen_coefficient (P : SiteProfile) (r : ℝ) (x : TowerHilbert P)
 54398      (hx : ∀ s : ℝ, modularFlow P s x=modularPhase s r • x)
 54399      (N : ℕ) (i j : chainIdx N) :
 54400      inner ℂ (localEigenvector P N i j) x=0 ∨ r=Real.log (localEigenvalue P N i j) :=
 54401    modular_phase_frequency_zero_or_equal r (Real.log (localEigenvalue P N i j))
 54402      (inner ℂ (localEigenvector P N i j) x) (flow_eigen_inner_frequencies P r x hx N i j)
 54403  
 54404  theorem flow_eigen_implies_delta_graph (P : SiteProfile) (r : ℝ) (x : TowerHilbert P)
 54405      (hx : ∀ s : ℝ, modularFlow P s x=modularPhase s r • x) :
 54406      (x,(Real.exp r : ℂ) • x)∈(towerDeltaClosed P).graph := by
 54407    apply delta_graph_of_eigen_tests
 54408    intro N i j
 54409    rcases flow_eigen_coefficient P r x hx N i j with hc | hr
 54410    · simp only [inner_smul_right,inner_smul_left,hc,mul_zero]
 54411    · rw [hr,Real.exp_log (localEigenvalue_pos N i j)]
 54412      simp only [inner_smul_right,inner_smul_left,Complex.conj_ofReal]
 54413  
 54414  #print axioms matrix_inner_test_ext
 54415  #print axioms localDeltaInput
 54416  #print axioms local_delta_input_coe
 54417  #print axioms local_delta_input_single
 54418  #print axioms weak_delta_of_eigen_tests
 54419  #print axioms delta_graph_of_eigen_tests
 54420  #print axioms modular_phase_star_neg
 54421  #print axioms flow_eigen_inner_frequencies
 54422  #print axioms flow_eigen_coefficient
 54423  #print axioms flow_eigen_implies_delta_graph
 54424  end
 54425  end ChatgptAudit.Commutation032
 54426  ''',
 54427      "TGLExt/PhaseFrequencySeparation.lean":
 54428  r'''-- ---------------------------------------------------------------------
 54429  -- PEDRA DA BANCADA CHATGPT — ENTREGA_032 (06/09/2026), transposta em 06/09/2026
 54430  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 54431  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 54432  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 54433  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 54434  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 54435  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 54436  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 54437  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 54438  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 54439  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 54440  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 54441  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 54442  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54443  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54444  -- ---------------------------------------------------------------------
 54445  import TGLExt.ModularFlowSpectrum
 54446  import Mathlib.Analysis.SpecialFunctions.ExpDeriv
 54447  
 54448  set_option autoImplicit false
 54449  set_option maxHeartbeats 800000
 54450  
 54451  namespace ChatgptAudit.Commutation032
 54452  open ChatgptAudit
 54453  noncomputable section
 54454  
 54455  theorem phase_frequency_separation (a b : ℝ) (c : ℂ) (hc : c≠0)
 54456      (h : ∀ s : ℝ,
 54457        Complex.exp ((s : ℂ)*Complex.I*(a : ℂ))*c=
 54458        Complex.exp ((s : ℂ)*Complex.I*(b : ℂ))*c) :
 54459      a=b := by
 54460    have hd (r : ℝ) :
 54461        HasDerivAt
 54462          (fun s : ℝ => Complex.exp ((s : ℂ)*Complex.I*(r : ℂ))*c)
 54463          ((Complex.I*(r : ℂ))*c) 0 := by
 54464      have hr :=
 54465        (((((hasDerivAt_id (0 : ℝ)).ofReal_comp).mul_const Complex.I).mul_const
 54466          (r : ℂ)).cexp).mul_const c
 54467      simpa using hr
 54468    have hf :
 54469        (fun s : ℝ => Complex.exp ((s : ℂ)*Complex.I*(a : ℂ))*c)=
 54470        (fun s : ℝ => Complex.exp ((s : ℂ)*Complex.I*(b : ℂ))*c) :=
 54471      funext h
 54472    have ha := hd a
 54473    rw [hf] at ha
 54474    have hfreq := mul_right_cancel₀ hc (ha.unique (hd b))
 54475    exact Complex.ofReal_injective
 54476      (mul_left_cancel₀ Complex.I_ne_zero hfreq)
 54477  
 54478  theorem modular_phase_exponential (s a : ℝ) :
 54479      modularPhase s a=Complex.exp ((s : ℂ)*Complex.I*(a : ℂ)) := by
 54480    unfold modularPhase
 54481    congr 1
 54482    push_cast
 54483    ring
 54484  
 54485  theorem modular_phase_frequency_separation (a b : ℝ) (c : ℂ) (hc : c≠0)
 54486      (h : ∀ s : ℝ, modularPhase s a*c=modularPhase s b*c) :
 54487      a=b := by
 54488    apply phase_frequency_separation a b c hc
 54489    intro s
 54490    simpa only [modular_phase_exponential] using h s
 54491  
 54492  theorem phase_frequency_zero_or_equal (a b : ℝ) (c : ℂ)
 54493      (h : ∀ s : ℝ,
 54494        Complex.exp ((s : ℂ)*Complex.I*(a : ℂ))*c=
 54495        Complex.exp ((s : ℂ)*Complex.I*(b : ℂ))*c) :
 54496      c=0 ∨ a=b := by
 54497    by_cases hc : c=0
 54498    · exact Or.inl hc
 54499    · exact Or.inr (phase_frequency_separation a b c hc h)
 54500  
 54501  theorem modular_phase_frequency_zero_or_equal (a b : ℝ) (c : ℂ)
 54502      (h : ∀ s : ℝ, modularPhase s a*c=modularPhase s b*c) :
 54503      c=0 ∨ a=b := by
 54504    by_cases hc : c=0
 54505    · exact Or.inl hc
 54506    · exact Or.inr (modular_phase_frequency_separation a b c hc h)
 54507  
 54508  theorem modular_phase_frequency_iff (a b : ℝ) (c : ℂ) :
 54509      (∀ s : ℝ, modularPhase s a*c=modularPhase s b*c) ↔ c=0 ∨ a=b := by
 54510    constructor
 54511    · exact modular_phase_frequency_zero_or_equal a b c
 54512    · rintro (rfl | rfl) s <;> simp
 54513  
 54514  #print axioms phase_frequency_separation
 54515  #print axioms modular_phase_exponential
 54516  #print axioms modular_phase_frequency_separation
 54517  #print axioms phase_frequency_zero_or_equal
 54518  #print axioms modular_phase_frequency_zero_or_equal
 54519  #print axioms modular_phase_frequency_iff
 54520  
 54521  end
 54522  end ChatgptAudit.Commutation032
 54523  ''',
 54524      "TGLExt/RelativeModularProduct.lean":
 54525  r'''-- ---------------------------------------------------------------------
 54526  -- PEDRA DA BANCADA CHATGPT — ENTREGA_032 (06/09/2026), transposta em 06/09/2026
 54527  -- Lote 031..032: o OPERADOR MODULAR RELATIVO com dominio e fecho — S^0_{psi|omega}(A Omega) = A* Psi,
 54528  --   grafico relativo fechado por homeomorfismo dos graficos algebricos, dominio denso, adjunto antilinear
 54529  --   maximal, congruencia limitada (auto-adjunta, positiva) e Delta_rel = S*S com dominio, fecho,
 54530  --   auto-adjunticidade e positividade; e a COMUTACAO MODULAR: separacao de frequencias reais, reconhecimento
 54531  --   do grafico de Delta por testes fracos, B limitado auto-adjunto comutando com o fluxo preserva o dominio
 54532  --   de Delta e comuta; o filtro e o inverso preservam o dominio; IGUALDADE dos dominios de Delta relativo e
 54533  --   de referencia e igualdade dos operadores parciais (Delta_rel = produto de verossimilhanca x Delta_omega
 54534  --   como LinearPMap), positivo, auto-adjunto, fechado. Estatuto [REAL / INPUT / OPEN]: familia comutante
 54535  --   especificada (referencia 1/3,2/3; b somavel); calculo funcional/potencias relativas, identificacao
 54536  --   Connes/Araki completa, area geometrica e reconstrucao geral NAO pagos.
 54537  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 12/12 + 12/12; manifestos 254/259; 2/2
 54538  --   auditores exit 0; recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao estatica no ROOT;
 54539  --   enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 54540  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 54541  -- ---------------------------------------------------------------------
 54542  import TGLExt.RelativeModularOperator
 54543  import TGLExt.ModularDomainCommutation
 54544  
 54545  set_option autoImplicit false
 54546  set_option maxHeartbeats 400000
 54547  namespace ChatgptAudit.Commutation032
 54548  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 54549    ChatgptAudit.Relative031 ChatgptAudit.Response028 ChatgptAudit.Profile026
 54550    ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 54551  noncomputable section
 54552  
 54553  local instance (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 54554    NormedAlgebra.restrictScalars ℚ ℂ _
 54555  local instance (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 54556    IsScalarTower.restrictScalars ℚ ℂ _
 54557  
 54558  theorem inverse_filter_modular_fixed (b : SummableAmplitude) (t s : ℝ) :
 54559      modularConjugation thirdThermalReference s (inverseLikelihoodFilter b t)=
 54560        inverseLikelihoodFilter b t := by
 54561    unfold inverseLikelihoodFilter
 54562    rw [NormedSpace.map_exp (modularConjugation thirdThermalReference s)
 54563      (modular_conjugation_continuous _ s),map_smul,likelihood_generator_modular_fixed]
 54564  
 54565  theorem filter_flow_commutes (b : SummableAmplitude) (t s : ℝ)
 54566      (x : TowerHilbert thirdThermalReference) :
 54567      modularFlow thirdThermalReference s (likelihoodFilter b t x)=
 54568        likelihoodFilter b t (modularFlow thirdThermalReference s x) :=
 54569    modular_fixed_commutes_with_flow thirdThermalReference (likelihoodFilter b t)
 54570      (likelihood_filter_modular_fixed b t) s x
 54571  
 54572  theorem inverse_filter_flow_commutes (b : SummableAmplitude) (t s : ℝ)
 54573      (x : TowerHilbert thirdThermalReference) :
 54574      modularFlow thirdThermalReference s (inverseLikelihoodFilter b t x)=
 54575        inverseLikelihoodFilter b t (modularFlow thirdThermalReference s x) :=
 54576    modular_fixed_commutes_with_flow thirdThermalReference (inverseLikelihoodFilter b t)
 54577      (inverse_filter_modular_fixed b t) s x
 54578  
 54579  theorem filter_preserves_delta_domain (b : SummableAmplitude) (t : ℝ)
 54580      (x : TowerHilbert thirdThermalReference) (hx : x∈modularSquareDomain thirdThermalReference) :
 54581      likelihoodFilter b t x∈modularSquareDomain thirdThermalReference :=
 54582    commuting_operator_preserves_delta_domain thirdThermalReference (likelihoodFilter b t)
 54583      (likelihood_filter_selfadjoint b t) (filter_flow_commutes b t) x hx
 54584  
 54585  theorem inverse_filter_preserves_delta_domain (b : SummableAmplitude) (t : ℝ)
 54586      (x : TowerHilbert thirdThermalReference) (hx : x∈modularSquareDomain thirdThermalReference) :
 54587      inverseLikelihoodFilter b t x∈modularSquareDomain thirdThermalReference :=
 54588    commuting_operator_preserves_delta_domain thirdThermalReference (inverseLikelihoodFilter b t)
 54589      (inverse_filter_selfadjoint b t) (inverse_filter_flow_commutes b t) x hx
 54590  
 54591  theorem filter_delta_commutes (b : SummableAmplitude) (t : ℝ)
 54592      (x : modularSquareDomain thirdThermalReference) :
 54593      towerDeltaClosed thirdThermalReference
 54594        ⟨likelihoodFilter b t (x : TowerHilbert thirdThermalReference),
 54595          filter_preserves_delta_domain b t (x : TowerHilbert thirdThermalReference) x.property⟩=
 54596        likelihoodFilter b t (towerDeltaClosed thirdThermalReference x) :=
 54597    commuting_operator_delta_apply thirdThermalReference (likelihoodFilter b t)
 54598      (likelihood_filter_selfadjoint b t) (filter_flow_commutes b t) x
 54599  
 54600  theorem inverse_filter_delta_commutes (b : SummableAmplitude) (t : ℝ)
 54601      (x : modularSquareDomain thirdThermalReference) :
 54602      towerDeltaClosed thirdThermalReference
 54603        ⟨inverseLikelihoodFilter b t (x : TowerHilbert thirdThermalReference),
 54604          inverse_filter_preserves_delta_domain b t (x : TowerHilbert thirdThermalReference) x.property⟩=
 54605        inverseLikelihoodFilter b t (towerDeltaClosed thirdThermalReference x) :=
 54606    commuting_operator_delta_apply thirdThermalReference (inverseLikelihoodFilter b t)
 54607      (inverse_filter_selfadjoint b t) (inverse_filter_flow_commutes b t) x
 54608  
 54609  theorem filter_delta_domain_iff (b : SummableAmplitude) (t : ℝ)
 54610      (x : TowerHilbert thirdThermalReference) :
 54611      likelihoodFilter b t x∈modularSquareDomain thirdThermalReference ↔
 54612        x∈modularSquareDomain thirdThermalReference := by
 54613    constructor
 54614    · intro hx
 54615      have hv := inverse_filter_preserves_delta_domain b t (likelihoodFilter b t x) hx
 54616      have he : inverseLikelihoodFilter b t (likelihoodFilter b t x)=x :=
 54617        (likelihoodFilterEquiv b t).symm_apply_apply x
 54618      rwa [he] at hv
 54619    · exact filter_preserves_delta_domain b t x
 54620  
 54621  theorem relative_delta_original_domain (b : SummableAmplitude) (t : ℝ) :
 54622      (relativeDelta b t).domain=(towerDeltaClosed thirdThermalReference).domain := by
 54623    apply Submodule.ext
 54624    intro x
 54625    exact (relative_delta_domain_iff b t x).trans (filter_delta_domain_iff b t x)
 54626  
 54627  theorem relative_delta_product_value (b : SummableAmplitude) (t : ℝ)
 54628      (x : TowerHilbert thirdThermalReference)
 54629      (hx : x∈(towerDeltaClosed thirdThermalReference).domain)
 54630      (hr : x∈(relativeDelta b t).domain) :
 54631      relativeDelta b t ⟨x,hr⟩=
 54632        NormedSpace.exp (likelihoodGenerator b t) (towerDeltaClosed thirdThermalReference ⟨x,hx⟩) := by
 54633    calc
 54634      _=likelihoodFilter b t (likelihoodFilter b t
 54635          (towerDeltaClosed thirdThermalReference ⟨x,hx⟩)) :=
 54636        congrArg (likelihoodFilter b t) (filter_delta_commutes b t ⟨x,hx⟩)
 54637      _=(likelihoodFilter b t*likelihoodFilter b t)
 54638          (towerDeltaClosed thirdThermalReference ⟨x,hx⟩) := rfl
 54639      _=_ := congrArg (fun A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference =>
 54640        A (towerDeltaClosed thirdThermalReference ⟨x,hx⟩)) (likelihood_filter_square b t)
 54641  
 54642  def likelihoodModularProduct (b : SummableAmplitude) (t : ℝ) :
 54643      TowerHilbert thirdThermalReference →ₗ.[ℂ] TowerHilbert thirdThermalReference where
 54644    domain := (towerDeltaClosed thirdThermalReference).domain
 54645    toFun := (NormedSpace.exp (likelihoodGenerator b t)).toLinearMap.comp
 54646      (towerDeltaClosed thirdThermalReference).toFun
 54647  
 54648  theorem relative_delta_eq_likelihood_product (b : SummableAmplitude) (t : ℝ) :
 54649      relativeDelta b t=likelihoodModularProduct b t := by
 54650    apply LinearPMap.ext (f := relativeDelta b t) (g := likelihoodModularProduct b t)
 54651      (relative_delta_original_domain b t)
 54652    intro x hr hx
 54653    exact relative_delta_product_value b t x hx hr
 54654  
 54655  theorem likelihood_modular_product_selfadjoint (b : SummableAmplitude) (t : ℝ) :
 54656      IsSelfAdjoint (likelihoodModularProduct b t) := by
 54657    rw [←relative_delta_eq_likelihood_product]
 54658    exact relative_delta_selfadjoint b t
 54659  
 54660  theorem likelihood_modular_product_closed (b : SummableAmplitude) (t : ℝ) :
 54661      (likelihoodModularProduct b t).IsClosed := by
 54662    rw [←relative_delta_eq_likelihood_product]
 54663    exact relative_delta_closed b t
 54664  
 54665  theorem likelihood_modular_product_positive (b : SummableAmplitude) (t : ℝ)
 54666      (x : (likelihoodModularProduct b t).domain) :
 54667      0≤(inner ℂ (x : TowerHilbert thirdThermalReference) (likelihoodModularProduct b t x)).re := by
 54668    have hr : (x : TowerHilbert thirdThermalReference)∈(relativeDelta b t).domain :=
 54669      (relative_delta_original_domain b t).symm ▸ x.property
 54670    have hp := relative_delta_positive b t ⟨(x : TowerHilbert thirdThermalReference),hr⟩
 54671    rw [relative_delta_product_value b t (x : TowerHilbert thirdThermalReference) x.property hr] at hp
 54672    exact hp
 54673  
 54674  theorem generator_preserves_delta_domain (b : SummableAmplitude) (t : ℝ)
 54675      (x : TowerHilbert thirdThermalReference) (hx : x∈modularSquareDomain thirdThermalReference) :
 54676      likelihoodGenerator b t x∈modularSquareDomain thirdThermalReference :=
 54677    commuting_operator_preserves_delta_domain thirdThermalReference (likelihoodGenerator b t)
 54678      (likelihood_generator_selfadjoint b t)
 54679      (modular_fixed_commutes_with_flow thirdThermalReference (likelihoodGenerator b t)
 54680        (likelihood_generator_modular_fixed b t)) x hx
 54681  
 54682  theorem generator_delta_commutes (b : SummableAmplitude) (t : ℝ)
 54683      (x : modularSquareDomain thirdThermalReference) :
 54684      towerDeltaClosed thirdThermalReference
 54685        ⟨likelihoodGenerator b t (x : TowerHilbert thirdThermalReference),
 54686          generator_preserves_delta_domain b t (x : TowerHilbert thirdThermalReference) x.property⟩=
 54687        likelihoodGenerator b t (towerDeltaClosed thirdThermalReference x) :=
 54688    commuting_operator_delta_apply thirdThermalReference (likelihoodGenerator b t)
 54689      (likelihood_generator_selfadjoint b t)
 54690      (modular_fixed_commutes_with_flow thirdThermalReference (likelihoodGenerator b t)
 54691        (likelihood_generator_modular_fixed b t)) x
 54692  
 54693  theorem relative_delta_reference_control (b : SummableAmplitude) :
 54694      relativeDelta b 0=towerDeltaClosed thirdThermalReference := by
 54695    rw [relative_delta_eq_likelihood_product]
 54696    apply LinearPMap.ext (f := likelihoodModularProduct b 0)
 54697      (g := towerDeltaClosed thirdThermalReference) rfl
 54698    intro x hf hg
 54699    change NormedSpace.exp (likelihoodGenerator b 0)
 54700      (towerDeltaClosed thirdThermalReference ⟨x,hf⟩)=towerDeltaClosed thirdThermalReference ⟨x,hg⟩
 54701    rw [likelihood_generator_zero,NormedSpace.exp_zero]
 54702    rfl
 54703  
 54704  #print axioms inverse_filter_modular_fixed
 54705  #print axioms filter_flow_commutes
 54706  #print axioms inverse_filter_flow_commutes
 54707  #print axioms filter_preserves_delta_domain
 54708  #print axioms inverse_filter_preserves_delta_domain
 54709  #print axioms filter_delta_commutes
 54710  #print axioms inverse_filter_delta_commutes
 54711  #print axioms filter_delta_domain_iff
 54712  #print axioms relative_delta_original_domain
 54713  #print axioms relative_delta_product_value
 54714  #print axioms likelihoodModularProduct
 54715  #print axioms relative_delta_eq_likelihood_product
 54716  #print axioms likelihood_modular_product_selfadjoint
 54717  #print axioms likelihood_modular_product_closed
 54718  #print axioms likelihood_modular_product_positive
 54719  #print axioms generator_preserves_delta_domain
 54720  #print axioms generator_delta_commutes
 54721  #print axioms relative_delta_reference_control
 54722  end
 54723  end ChatgptAudit.Commutation032
 54724  ''',
 54725      # ===== v322: ENTREGA 030 DA BANCADA CHATGPT (06/09/2026) — 6 pedras =====
 54726      # 030: o COCICLO GLOBAL de uma perturbacao somavel — gerador auto-adjunto no fator, cociclo unitario com a
 54727      # identidade torcida u(s+r) = u(s) sigma_s(u(r)), cortes efetivos e limite dos prefixos, estado preparado
 54728      # reproduzido, covariancia no fator inteiro, leitura entropica; LEITURA ANGULAR QUADRATICA positiva com
 54729      # coeficiente t² nulo e cota de 4a ordem. Errata nominal 001 ao lado. [REAL/INPUT/OPEN]: familia comutante
 54730      # especificada; Tomita relativo nao limitado, Connes-RN e Araki gerais NAO reclamados; area e H3 OPEN.
 54731      # Auditoria: hashes 100%; auditor exit 0; recompilacao independente 6/6 trio; guarda de colisao.
 54732      "TGLExt/LikelihoodCocycle.lean":
````
