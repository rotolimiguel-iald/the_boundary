<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 29 de 484 · reading edition, part 29 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 34.351 a 35.697 do um.py; bytes [2074703, 2145182) da fonte (o original exato desta faixa: `curl -L -r 2074703-2145181 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0028.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0030.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0029.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 34351  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 34352  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 34353  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 34354  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 34355  --     da area (9/10 vs 1377/1250 no 2o par).
 34356  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 34357  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 34358  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 34359  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 34360  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 34361  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 34362  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 34363  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 34364  -- ---------------------------------------------------------------------
 34365  import TGLExt.ProductBorchersObstruction
 34366  import TGLExt.ProfileFlowTransport
 34367  
 34368  set_option autoImplicit false
 34369  
 34370  namespace ChatgptAudit.Geometry048
 34371  
 34372  open TGLExt ChatgptAudit.Profile026 ChatgptAudit.Transport027
 34373  
 34374  noncomputable section
 34375  
 34376  /-- A product-profile modular flow transported by the concrete GNS unitary027
 34377  still admits only the trivial norm-preserving Borchers family. No common period
 34378  is assumed. This does not rule out Bisognano-Wichmann for other modular data. -/
 34379  theorem profile_borchers_trivial
 34380      (P Q : SiteProfile) (hpos : 0 < profileAffinityLimit P Q)
 34381      (V : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 34382      (hcont : ∀ v, ContinuousAt (fun a => V a v) 0)
 34383      (hzero : V 0 = 1)
 34384      (hnorm : ∀ a v, ‖V a v‖ = ‖v‖)
 34385      (hborchers : ∀ t a, profileFlowConjugation P Q hpos t (V a) =
 34386        V (Real.exp (-2 * Real.pi * t) * a)) :
 34387      ∀ a, V a = 1 := by
 34388    let e := profileGNSUnitary P Q hpos
 34389    let C := profileFactorConjugation P Q hpos
 34390    let W : ℝ → (TowerHilbert Q →L[ℂ] TowerHilbert Q) := fun a => C.symm (V a)
 34391    have hWcont (v : TowerHilbert Q) : ContinuousAt (fun a => W a v) 0 := by
 34392      change ContinuousAt (fun a => e.symm (V a (e v))) 0
 34393      exact e.symm.continuous.continuousAt.comp (hcont (e v))
 34394    have hWzero : W 0 = 1 := by
 34395      dsimp only [W]
 34396      rw [hzero, map_one]
 34397    have hWnorm (a : ℝ) (v : TowerHilbert Q) : ‖W a v‖ = ‖v‖ := by
 34398      change ‖e.symm (V a (e v))‖ = ‖v‖
 34399      rw [e.symm.norm_map, hnorm, e.norm_map]
 34400    have hWborchers (t a : ℝ) : modularConjugation Q t (W a) =
 34401        W (Real.exp (-2 * Real.pi * t) * a) := by
 34402      have h := congrArg C.symm (hborchers t a)
 34403      rw [profile_flow_conjugation_eq] at h
 34404      simpa only [W, C, StarAlgEquiv.symm_apply_apply] using h
 34405    have hW := product_borchers_trivial (P := Q) W hWcont hWzero hWnorm hWborchers
 34406    intro a
 34407    have h := congrArg C (hW a)
 34408    simpa only [W, StarAlgEquiv.apply_symm_apply, map_one] using h
 34409  
 34410  #print axioms profile_borchers_trivial
 34411  
 34412  end
 34413  end ChatgptAudit.Geometry048
 34414  ''',
 34415      "TGLExt/FaithfulGeometricLocalization.lean":
 34416  r'''-- ---------------------------------------------------------------------
 34417  -- PEDRA DA BANCADA CHATGPT — ENTREGA_048 (06-07/09/2026), transposta em 07/09/2026
 34418  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 34419  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 34420  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 34421  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 34422  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 34423  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 34424  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 34425  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 34426  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 34427  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 34428  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 34429  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 34430  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 34431  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 34432  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 34433  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 34434  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 34435  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 34436  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 34437  --     da area (9/10 vs 1377/1250 no 2o par).
 34438  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 34439  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 34440  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 34441  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 34442  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 34443  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 34444  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 34445  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 34446  -- ---------------------------------------------------------------------
 34447  import TGLExt.StationaryModularPeriod
 34448  import TGLExt.ThermalLimitControls
 34449  import TGLExt.ApproximateBoostFlow
 34450  
 34451  set_option autoImplicit false
 34452  set_option maxHeartbeats 1200000
 34453  
 34454  namespace ChatgptAudit.Geometry048
 34455  
 34456  open TGLExt ChatgptAudit ChatgptAudit.Thermal025
 34457    ChatgptAudit.Optical036 ChatgptAudit.Optical043 ChatgptAudit.Boost044
 34458  noncomputable section
 34459  
 34460  /-- Faithfulness transfers an algebraic period to the labels of a covariant family. -/
 34461  theorem faithful_covariance_period_return {R X : Type*}
 34462      (localize : R → X) (hfaith : Function.Injective localize)
 34463      (Phi : ℝ → R → R) (sigma : ℝ → X → X) (T : ℝ)
 34464      (hperiod : ∀ x, sigma T x = x)
 34465      (hcov : ∀ s r, localize (Phi s r) = sigma s (localize r)) :
 34466      ∀ r, Phi T r = r := by
 34467    intro r
 34468    apply hfaith
 34469    exact (hcov T r).trans (hperiod (localize r))
 34470  
 34471  /-- A period of the modular unitary is a period on all bounded operators. -/
 34472  theorem modular_period_conjugation_eq (P : SiteProfile) (T : ℝ)
 34473      (hperiod : modularFlow P T = id)
 34474      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 34475      modularConjugation P T A = A := by
 34476    have hU (v : TowerHilbert P) : modularFlow P T v = v := congrFun hperiod v
 34477    have hm (v : TowerHilbert P) : modularFlow P (-T) v = v := by
 34478      have h := modularFlow_inverse (P := P) T v
 34479      rwa [hU] at h
 34480    ext v
 34481    change modularFlow P T (A (modularFlow P (-T) v)) = A v
 34482    rw [hU, hm]
 34483  
 34484  /-- At a modular period, the image of every set of operators is unchanged. -/
 34485  theorem modular_period_image_eq (P : SiteProfile) (T : ℝ)
 34486      (hperiod : modularFlow P T = id)
 34487      (C : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 34488      (modularConjugation P T) '' C = C := by
 34489    ext A
 34490    constructor
 34491    · rintro ⟨B, hB, rfl⟩
 34492      simpa only [modular_period_conjugation_eq P T hperiod] using hB
 34493    · intro hA
 34494      exact ⟨A, hA, modular_period_conjugation_eq P T hperiod A⟩
 34495  
 34496  /-- This conclusion needs faithfulness of the region family, not merely isotony. -/
 34497  theorem modular_period_geometric_return {R : Type*} (P : SiteProfile)
 34498      (localize : R → Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 34499      (hfaith : Function.Injective localize) (Phi : ℝ → R → R)
 34500      (T : ℝ) (hperiod : modularFlow P T = id)
 34501      (hcov : ∀ s r, (modularConjugation P s) '' localize r = localize (Phi s r)) :
 34502      ∀ r, Phi T r = r :=
 34503    faithful_covariance_period_return localize hfaith Phi
 34504      (fun s C => (modularConjugation P s) '' C) T
 34505      (modular_period_image_eq P T hperiod) (fun s r => (hcov s r).symm)
 34506  
 34507  /-- A global dilation-covariant family must identify these two labels at a period. -/
 34508  theorem modular_period_dilation_return (P : SiteProfile) (T : ℝ)
 34509      (hperiod : modularFlow P T = id)
 34510      (A : ℝ → Set (TowerHilbert P →L[ℂ] TowerHilbert P)) (rate : ℝ)
 34511      (hcov : ∀ s r, (modularConjugation P s) '' A r =
 34512        A (Real.exp (-rate * s) * r)) (r : ℝ) :
 34513      A (Real.exp (-rate * T) * r) = A r := by
 34514    calc
 34515      A (Real.exp (-rate * T) * r) = (modularConjugation P T) '' A r :=
 34516        (hcov T r).symm
 34517      _ = A r := modular_period_image_eq P T hperiod (A r)
 34518  
 34519  /-- Separation of just one pair of labels suffices; no injective net is postulated. -/
 34520  theorem modular_period_dilation_obstruction (P : SiteProfile) (T : ℝ)
 34521      (hperiod : modularFlow P T = id)
 34522      (A : ℝ → Set (TowerHilbert P →L[ℂ] TowerHilbert P)) (rate : ℝ)
 34523      (hseparates : A (Real.exp (-rate * T)) ≠ A 1) :
 34524      ¬ (∀ s r, (modularConjugation P s) '' A r =
 34525        A (Real.exp (-rate * s) * r)) := by
 34526    intro hcov
 34527    apply hseparates
 34528    simpa only [mul_one] using modular_period_dilation_return P T hperiod A rate hcov 1
 34529  
 34530  theorem dilation_factor_ne_one (rate T : ℝ) (hrate : rate ≠ 0) (hT : T ≠ 0) :
 34531      Real.exp (-rate * T) ≠ 1 := by
 34532    intro h
 34533    have hz : -rate * T = 0 := Real.exp_injective (by
 34534      simpa only [Real.exp_zero] using h)
 34535    exact (mul_ne_zero (neg_ne_zero.mpr hrate) hT) hz
 34536  
 34537  /-- A periodic modular flow cannot globally dilate a faithful family nontrivially. -/
 34538  theorem faithful_modular_dilation_localization_impossible (P : SiteProfile)
 34539      (T : ℝ) (hT : 0 < T) (hperiod : modularFlow P T = id)
 34540      (A : ℝ → Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 34541      (hfaith : Function.Injective A) (rate : ℝ) (hrate : rate ≠ 0) :
 34542      ¬ (∀ s r, (modularConjugation P s) '' A r =
 34543        A (Real.exp (-rate * s) * r)) := by
 34544    apply modular_period_dilation_obstruction P T hperiod A rate
 34545    intro h
 34546    exact dilation_factor_ne_one rate T hrate (ne_of_gt hT) (hfaith h)
 34547  
 34548  /-- The actual central null curve has an inverse coordinate on its image. -/
 34549  theorem central_null_curve_injective : Function.Injective centralNullCurve := by
 34550    intro r t h
 34551    have hp := congrArg opticalPhaseCoordinate h
 34552    simpa only [optical_phase_coordinate_central] using hp
 34553  
 34554  /-- The geometric flow044 really fails to return at a nonzero central point. -/
 34555  theorem central_boost_no_return (rate T r : ℝ)
 34556      (hrate : rate ≠ 0) (hT : T ≠ 0) (hr : r ≠ 0) :
 34557      boostFlow rate T (centralNullCurve r) ≠ centralNullCurve r := by
 34558    intro h
 34559    rw [boost_flow_central] at h
 34560    have hs := central_null_curve_injective h
 34561    apply dilation_factor_ne_one rate T hrate hT
 34562    apply mul_right_cancel₀ hr
 34563    simpa only [one_mul] using hs
 34564  
 34565  /-- Restricting the actual boost-covariant family to the ray gives the exact dilation. -/
 34566  theorem central_boost_covariance_to_dilation (P : SiteProfile)
 34567      (localize : Coordinate4 → Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 34568      (rate : ℝ)
 34569      (hcov : ∀ s x, (modularConjugation P s) '' localize x =
 34570        localize (boostFlow rate s x)) :
 34571      ∀ s r, (modularConjugation P s) '' localize (centralNullCurve r) =
 34572        localize (centralNullCurve (Real.exp (-rate * s) * r)) := by
 34573    intro s r
 34574    simpa only [boost_flow_central] using hcov s (centralNullCurve r)
 34575  
 34576  /-- Only faithfulness along the central ray is required, rather than across the chart. -/
 34577  theorem faithful_central_boost_localization_impossible (P : SiteProfile)
 34578      (T : ℝ) (hT : 0 < T) (hperiod : modularFlow P T = id)
 34579      (localize : Coordinate4 → Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 34580      (hfaith : Function.Injective (fun r : ℝ => localize (centralNullCurve r)))
 34581      (rate : ℝ) (hrate : rate ≠ 0) :
 34582      ¬ (∀ s x, (modularConjugation P s) '' localize x =
 34583        localize (boostFlow rate s x)) := by
 34584    intro hcov
 34585    exact faithful_modular_dilation_localization_impossible P T hT hperiod
 34586      (fun r => localize (centralNullCurve r)) hfaith rate hrate
 34587      (central_boost_covariance_to_dilation P localize rate hcov)
 34588  
 34589  /-- The previously constructed period of the nontracial reference profile. -/
 34590  def thirdModularPeriod : ℝ :=
 34591    2 * Real.pi / |Real.log (1 / 3 : ℝ) - Real.log (1 - (1 / 3 : ℝ))|
 34592  
 34593  theorem third_modular_period_positive : 0 < thirdModularPeriod := by
 34594    apply div_pos (mul_pos (by norm_num : (0 : ℝ) < 2) Real.pi_pos)
 34595    apply abs_pos.mpr
 34596    exact stationary_log_gap_ne_zero (P := thirdThermalReference)
 34597      (p := (1 / 3 : ℝ)) (fun _ => rfl) (by norm_num)
 34598  
 34599  theorem third_modular_flow_period :
 34600      modularFlow thirdThermalReference thirdModularPeriod = id := by
 34601    exact lattice_modular_period
 34602      (stationary_log_gap_ne_zero (P := thirdThermalReference)
 34603        (p := (1 / 3 : ℝ)) (fun _ => rfl) (by norm_num))
 34604      (stationary_site_log_lattice (P := thirdThermalReference)
 34605        (p := (1 / 3 : ℝ)) (fun _ => rfl))
 34606  
 34607  theorem third_faithful_dilation_localization_impossible
 34608      (A : ℝ → Set (TowerHilbert thirdThermalReference →L[ℂ]
 34609        TowerHilbert thirdThermalReference))
 34610      (hfaith : Function.Injective A) (rate : ℝ) (hrate : rate ≠ 0) :
 34611      ¬ (∀ s r, (modularConjugation thirdThermalReference s) '' A r =
 34612        A (Real.exp (-rate * s) * r)) :=
 34613    faithful_modular_dilation_localization_impossible thirdThermalReference
 34614      thirdModularPeriod third_modular_period_positive third_modular_flow_period
 34615      A hfaith rate hrate
 34616  
 34617  theorem third_faithful_central_boost_localization_impossible
 34618      (localize : Coordinate4 → Set (TowerHilbert thirdThermalReference →L[ℂ]
 34619        TowerHilbert thirdThermalReference))
 34620      (hfaith : Function.Injective (fun r : ℝ => localize (centralNullCurve r)))
 34621      (rate : ℝ) (hrate : rate ≠ 0) :
 34622      ¬ (∀ s x, (modularConjugation thirdThermalReference s) '' localize x =
 34623        localize (boostFlow rate s x)) :=
 34624    faithful_central_boost_localization_impossible thirdThermalReference
 34625      thirdModularPeriod third_modular_period_positive third_modular_flow_period
 34626      localize hfaith rate hrate
 34627  
 34628  /-- A constant family equal to the actual factor is covariant: faithfulness matters. -/
 34629  theorem constant_factor_localization_covariant (P : SiteProfile) (s : ℝ) :
 34630      (modularConjugation P s) '' (theFactorObject P :
 34631        Set (TowerHilbert P →L[ℂ] TowerHilbert P)) = theFactorObject P := by
 34632    ext A
 34633    constructor
 34634    · rintro ⟨B, hB, rfl⟩
 34635      exact (modularConjugation_preserves_factor P s B).mp hB
 34636    · intro hA
 34637      change A ∈ theFactorObject P at hA
 34638      refine ⟨(modularConjugation P s).symm A, ?_,
 34639        (modularConjugation P s).apply_symm_apply A⟩
 34640      apply (modularConjugation_preserves_factor P s _).mpr
 34641      rw [StarAlgEquiv.apply_symm_apply]
 34642      exact hA
 34643  
 34644  theorem constant_factor_localization_not_injective (P : SiteProfile) :
 34645      ¬ Function.Injective (fun _ : ℝ => (theFactorObject P :
 34646        Set (TowerHilbert P →L[ℂ] TowerHilbert P))) := by
 34647    intro h
 34648    have he : (0 : ℝ) = 1 := h rfl
 34649    norm_num at he
 34650  
 34651  #print axioms faithful_covariance_period_return
 34652  #print axioms modular_period_conjugation_eq
 34653  #print axioms modular_period_image_eq
 34654  #print axioms modular_period_geometric_return
 34655  #print axioms modular_period_dilation_return
 34656  #print axioms modular_period_dilation_obstruction
 34657  #print axioms dilation_factor_ne_one
 34658  #print axioms faithful_modular_dilation_localization_impossible
 34659  #print axioms central_null_curve_injective
 34660  #print axioms central_boost_no_return
 34661  #print axioms central_boost_covariance_to_dilation
 34662  #print axioms faithful_central_boost_localization_impossible
 34663  #print axioms thirdModularPeriod
 34664  #print axioms third_modular_period_positive
 34665  #print axioms third_modular_flow_period
 34666  #print axioms third_faithful_dilation_localization_impossible
 34667  #print axioms third_faithful_central_boost_localization_impossible
 34668  #print axioms constant_factor_localization_covariant
 34669  #print axioms constant_factor_localization_not_injective
 34670  
 34671  end
 34672  end ChatgptAudit.Geometry048
 34673  ''',
 34674      "TGLExt/BoundedGraphOperator.lean":
 34675  r'''-- ---------------------------------------------------------------------
 34676  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 34677  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 34678  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 34679  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 34680  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 34681  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 34682  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 34683  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 34684  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 34685  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 34686  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 34687  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 34688  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 34689  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 34690  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 34691  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 34692  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 34693  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 34694  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 34695  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 34696  --     da area (9/10 vs 1377/1250 no 2o par).
 34697  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 34698  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 34699  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 34700  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 34701  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 34702  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 34703  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 34704  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 34705  -- ---------------------------------------------------------------------
 34706  import Mathlib.Analysis.InnerProductSpace.LinearPMap
 34707  import Mathlib.Algebra.Module.Submodule.Equiv
 34708  
 34709  set_option autoImplicit false
 34710  set_option maxHeartbeats 1200000
 34711  
 34712  namespace ChatgptAudit.Continuous049
 34713  
 34714  open Set
 34715  noncomputable section
 34716  
 34717  variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
 34718  
 34719  /-- The inverse of A on its range is linear; continuity is not assumed. -/
 34720  def boundedGraphParameter (A : E →L[ℂ] E) (hAi : Function.Injective A) :
 34721      A.range →ₗ[ℂ] E :=
 34722    (LinearEquiv.ofInjective A.toLinearMap hAi).symm.toLinearMap
 34723  
 34724  theorem bounded_graph_parameter_apply (A : E →L[ℂ] E) (hAi : Function.Injective A)
 34725      (x : A.range) :
 34726      A (boundedGraphParameter A hAi x) = (x : E) :=
 34727    LinearEquiv.ofInjective_symm_apply A.toLinearMap x
 34728  
 34729  /-- The domain is exactly range A, which need not be the full Hilbert space. -/
 34730  def boundedGraphOperator (A B : E →L[ℂ] E) (hAi : Function.Injective A) :
 34731      E →ₗ.[ℂ] E where
 34732    domain := A.range
 34733    toFun := B.toLinearMap.comp (boundedGraphParameter A hAi)
 34734  
 34735  theorem bounded_graph_domain_iff (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34736      (x : E) :
 34737      x ∈ (boundedGraphOperator A B hAi).domain ↔ ∃ h, A h = x := Iff.rfl
 34738  
 34739  theorem bounded_graph_apply (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34740      (x : (boundedGraphOperator A B hAi).domain) :
 34741      boundedGraphOperator A B hAi x = B (boundedGraphParameter A hAi x) := rfl
 34742  
 34743  def boundedGraphLift (A B : E →L[ℂ] E) (hAi : Function.Injective A) (h : E) :
 34744      (boundedGraphOperator A B hAi).domain :=
 34745    ⟨A h, ⟨h, rfl⟩⟩
 34746  
 34747  theorem bounded_graph_lift_coe (A B : E →L[ℂ] E) (hAi : Function.Injective A) (h : E) :
 34748      (boundedGraphLift A B hAi h : E) = A h := rfl
 34749  
 34750  theorem bounded_graph_parameter_lift (A B : E →L[ℂ] E)
 34751      (hAi : Function.Injective A) (h : E) :
 34752      boundedGraphParameter A hAi (boundedGraphLift A B hAi h) = h := by
 34753    apply hAi
 34754    rw [bounded_graph_parameter_apply]
 34755    rfl
 34756  
 34757  theorem bounded_graph_lift_apply (A B : E →L[ℂ] E) (hAi : Function.Injective A) (h : E) :
 34758      boundedGraphOperator A B hAi (boundedGraphLift A B hAi h) = B h := by
 34759    rw [bounded_graph_apply, bounded_graph_parameter_lift]
 34760  
 34761  theorem bounded_graph_param_iff (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34762      (x y : E) :
 34763      (x,y) ∈ (boundedGraphOperator A B hAi).graph ↔ ∃ h, A h = x ∧ B h = y := by
 34764    rw [LinearPMap.mem_graph_iff]
 34765    constructor
 34766    · rintro ⟨z, hx, hy⟩
 34767      refine ⟨boundedGraphParameter A hAi z, ?_, hy⟩
 34768      exact (bounded_graph_parameter_apply A hAi z).trans hx
 34769    · rintro ⟨h, hx, hy⟩
 34770      refine ⟨boundedGraphLift A B hAi h, hx, ?_⟩
 34771      rw [bounded_graph_lift_apply]
 34772      exact hy
 34773  
 34774  /-- The reverse implication constructs its parameter as Ax+By. -/
 34775  theorem bounded_graph_equation_iff (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34776      (hcomm : A * B = B * A) (hsum : A * A + B * B = 1) (x y : E) :
 34777      (x,y) ∈ (boundedGraphOperator A B hAi).graph ↔ B x = A y := by
 34778    have hc (z : E) : A (B z) = B (A z) :=
 34779      congrArg (fun F : E →L[ℂ] E => F z) hcomm
 34780    have hs (z : E) : A (A z) + B (B z) = z :=
 34781      congrArg (fun F : E →L[ℂ] E => F z) hsum
 34782    rw [bounded_graph_param_iff]
 34783    constructor
 34784    · rintro ⟨h, rfl, rfl⟩
 34785      exact (hc h).symm
 34786    · intro hxy
 34787      refine ⟨A x + B y, ?_, ?_⟩
 34788      · rw [map_add, hc, ← hxy, hs]
 34789      · rw [map_add, ← hc, hxy, hs]
 34790  
 34791  /-- Density uses A*=A and injectivity, not a bounded inverse of A. -/
 34792  theorem bounded_graph_domain_dense [CompleteSpace E] (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34793      (hA : IsSelfAdjoint A) :
 34794      Dense ((boundedGraphOperator A B hAi).domain : Set E) := by
 34795    have hsa : A.adjoint = A := hA.star_eq
 34796    have hk : A.ker = ⊥ := LinearMap.ker_eq_bot.mpr hAi
 34797    have hc : A.range.topologicalClosure = ⊤ := by
 34798      rw [Submodule.topologicalClosure_eq_top_iff, A.orthogonal_range, hsa, hk]
 34799    intro x
 34800    change x ∈ (A.range.topologicalClosure : Set E)
 34801    rw [hc]
 34802    trivial
 34803  
 34804  /-- Closedness is a closed relation in the ordinary product topology. -/
 34805  theorem bounded_graph_closed (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34806      (hcomm : A * B = B * A) (hsum : A * A + B * B = 1) :
 34807      (boundedGraphOperator A B hAi).IsClosed := by
 34808    have hg : ((boundedGraphOperator A B hAi).graph : Set (E × E)) =
 34809        {p | B p.1 = A p.2} := by
 34810      ext p
 34811      exact bounded_graph_equation_iff A B hAi hcomm hsum p.1 p.2
 34812    change IsClosed ((boundedGraphOperator A B hAi).graph : Set (E × E))
 34813    rw [hg]
 34814    exact isClosed_eq (B.continuous.comp continuous_fst) (A.continuous.comp continuous_snd)
 34815  
 34816  theorem bounded_graph_selfadjoint_inner [CompleteSpace E] (A : E →L[ℂ] E)
 34817      (hA : IsSelfAdjoint A) (x y : E) :
 34818      inner ℂ (A x) y = inner ℂ x (A y) := by
 34819    have hs : A.adjoint = A := hA.star_eq
 34820    rw [← ContinuousLinearMap.adjoint_inner_right, hs]
 34821  
 34822  theorem bounded_graph_formal_adjoint [CompleteSpace E] (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34823      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B) (hcomm : A * B = B * A) :
 34824      (boundedGraphOperator A B hAi).IsFormalAdjoint (boundedGraphOperator A B hAi) := by
 34825    intro x y
 34826    obtain ⟨h, hx, hTx⟩ := (bounded_graph_param_iff A B hAi _ _).mp
 34827      ((boundedGraphOperator A B hAi).mem_graph x)
 34828    obtain ⟨k, hy, hTy⟩ := (bounded_graph_param_iff A B hAi _ _).mp
 34829      ((boundedGraphOperator A B hAi).mem_graph y)
 34830    have hc : A (B k) = B (A k) :=
 34831      congrArg (fun F : E →L[ℂ] E => F k) hcomm
 34832    calc
 34833      inner ℂ (boundedGraphOperator A B hAi x) (y : E) = inner ℂ (B h) (A k) := by
 34834        rw [hTx, hy]
 34835      _ = inner ℂ h (B (A k)) := bounded_graph_selfadjoint_inner B hB h (A k)
 34836      _ = inner ℂ h (A (B k)) := by rw [hc]
 34837      _ = inner ℂ (A h) (B k) := (bounded_graph_selfadjoint_inner A hA h (B k)).symm
 34838      _ = inner ℂ (x : E) (boundedGraphOperator A B hAi y) := by rw [hx, hTy]
 34839  
 34840  /-- Maximality is proved using the actual densely defined Mathlib adjoint. -/
 34841  theorem bounded_graph_selfadjoint [CompleteSpace E] (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34842      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B)
 34843      (hcomm : A * B = B * A) (hsum : A * A + B * B = 1) :
 34844      IsSelfAdjoint (boundedGraphOperator A B hAi) := by
 34845    have hd := bounded_graph_domain_dense A B hAi hA
 34846    have hf := bounded_graph_formal_adjoint A B hAi hA hB hcomm
 34847    have ha : LinearPMap.adjoint (boundedGraphOperator A B hAi) ≤
 34848        boundedGraphOperator A B hAi := by
 34849      apply LinearPMap.le_of_le_graph
 34850      rintro ⟨x,y⟩ hp
 34851      rw [LinearPMap.mem_graph_iff] at hp
 34852      obtain ⟨u, hu, hv⟩ := hp
 34853      apply (bounded_graph_equation_iff A B hAi hcomm hsum x y).mpr
 34854      apply ext_inner_right ℂ
 34855      intro h
 34856      have hh := LinearPMap.adjoint_isFormalAdjoint
 34857        (T := boundedGraphOperator A B hAi) hd u (boundedGraphLift A B hAi h)
 34858      have hh' : inner ℂ y (A h) = inner ℂ x (B h) := by
 34859        simpa only [bounded_graph_lift_coe, bounded_graph_lift_apply, hu, hv] using hh
 34860      calc
 34861        inner ℂ (B x) h = inner ℂ x (B h) := bounded_graph_selfadjoint_inner B hB x h
 34862        _ = inner ℂ y (A h) := hh'.symm
 34863        _ = inner ℂ (A y) h := (bounded_graph_selfadjoint_inner A hA y h).symm
 34864    rw [LinearPMap.isSelfAdjoint_def]
 34865    exact le_antisymm ha (hf.le_adjoint hd)
 34866  
 34867  /-- The bounded-pair inequality yields positivity on the constructed domain. -/
 34868  theorem bounded_graph_positive (A B : E →L[ℂ] E) (hAi : Function.Injective A)
 34869      (hpos : ∀ h : E, 0 ≤ (inner ℂ (A h) (B h)).re)
 34870      (x : (boundedGraphOperator A B hAi).domain) :
 34871      0 ≤ (inner ℂ (x : E) (boundedGraphOperator A B hAi x)).re := by
 34872    obtain ⟨h, hx, hy⟩ := (bounded_graph_param_iff A B hAi _ _).mp
 34873      ((boundedGraphOperator A B hAi).mem_graph x)
 34874    rw [← hx, ← hy]
 34875    exact hpos h
 34876  
 34877  #print axioms boundedGraphParameter
 34878  #print axioms bounded_graph_parameter_apply
 34879  #print axioms boundedGraphOperator
 34880  #print axioms bounded_graph_domain_iff
 34881  #print axioms bounded_graph_apply
 34882  #print axioms boundedGraphLift
 34883  #print axioms bounded_graph_lift_coe
 34884  #print axioms bounded_graph_parameter_lift
 34885  #print axioms bounded_graph_lift_apply
 34886  #print axioms bounded_graph_param_iff
 34887  #print axioms bounded_graph_equation_iff
 34888  #print axioms bounded_graph_domain_dense
 34889  #print axioms bounded_graph_closed
 34890  #print axioms bounded_graph_selfadjoint_inner
 34891  #print axioms bounded_graph_formal_adjoint
 34892  #print axioms bounded_graph_selfadjoint
 34893  #print axioms bounded_graph_positive
 34894  
 34895  end
 34896  end ChatgptAudit.Continuous049
 34897  ''',
 34898      "TGLExt/ClosedAntilinearStandardSubspace.lean":
 34899  r'''-- ---------------------------------------------------------------------
 34900  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 34901  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 34902  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 34903  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 34904  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 34905  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 34906  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 34907  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 34908  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 34909  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 34910  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 34911  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 34912  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 34913  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 34914  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 34915  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 34916  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 34917  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 34918  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 34919  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 34920  --     da area (9/10 vs 1377/1250 no 2o par).
 34921  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 34922  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 34923  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 34924  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 34925  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 34926  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 34927  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 34928  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 34929  -- ---------------------------------------------------------------------
 34930  import Mathlib.Analysis.InnerProductSpace.StandardSubspace
 34931  import Mathlib.LinearAlgebra.LinearPMap
 34932  import Mathlib.Tactic
 34933  
 34934  set_option autoImplicit false
 34935  set_option maxHeartbeats 800000
 34936  
 34937  open Complex ClosedSubmodule
 34938  open scoped ComplexInnerProductSpace
 34939  
 34940  namespace ChatgptAudit.Continuous049
 34941  noncomputable section
 34942  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 34943  variable (D : Submodule ℂ H) (S : D →ₛₗ[starRingEnd ℂ] H)
 34944  
 34945  /-- Fixed vectors of a partially defined antilinear map, as a real submodule. -/
 34946  def fixedRealSubmodule : Submodule ℝ H where
 34947    carrier := {x | ∃ hx : x ∈ D, S ⟨x, hx⟩ = x}
 34948    zero_mem' := ⟨D.zero_mem, map_zero S⟩
 34949    add_mem' := by
 34950      rintro x y ⟨hx, hSx⟩ ⟨hy, hSy⟩
 34951      refine ⟨D.add_mem hx hy, ?_⟩
 34952      change S (⟨x, hx⟩ + ⟨y, hy⟩) = x + y
 34953      rw [map_add, hSx, hSy]
 34954    smul_mem' := by
 34955      rintro c x ⟨hx, hSx⟩
 34956      refine ⟨D.smul_mem (c : ℂ) hx, ?_⟩
 34957      change S ((c : ℂ) • (⟨x, hx⟩ : D)) = c • x
 34958      rw [map_smulₛₗ, hSx]
 34959      simp
 34960  
 34961  theorem mem_fixedRealSubmodule_iff (x : H) :
 34962      x ∈ fixedRealSubmodule D S ↔ ∃ hx : x ∈ D, S ⟨x, hx⟩ = x := Iff.rfl
 34963  
 34964  theorem fixedRealSubmodule_closed
 34965      (hclosed : IsClosed (Set.range (fun x : D => ((x : H), S x)))) :
 34966      IsClosed (fixedRealSubmodule D S : Set H) := by
 34967    have heq : (fixedRealSubmodule D S : Set H) =
 34968        (fun x : H => (x, x)) ⁻¹' Set.range (fun x : D => ((x : H), S x)) := by
 34969      ext x
 34970      constructor
 34971      · rintro ⟨hx, hSx⟩
 34972        exact ⟨⟨x, hx⟩, Prod.ext rfl hSx⟩
 34973      · rintro ⟨y, hy⟩
 34974        have hxy : (y : H) = x := congrArg Prod.fst hy
 34975        subst x
 34976        exact ⟨y.property, congrArg Prod.snd hy⟩
 34977    rw [heq]
 34978    exact hclosed.preimage (continuous_id.prodMk continuous_id)
 34979  
 34980  /-- Closed real fixed space; only closedness of the partial graph is used here. -/
 34981  def fixedClosedSubmodule
 34982      (hclosed : IsClosed (Set.range (fun x : D => ((x : H), S x)))) :
 34983      ClosedSubmodule ℝ H :=
 34984    ⟨fixedRealSubmodule D S, fixedRealSubmodule_closed D S hclosed⟩
 34985  
 34986  /-- Regard S as a semilinear endomorphism of its invariant domain. -/
 34987  def domainConjugation (hmaps : ∀ x : D, S x ∈ D) : D →ₛₗ[starRingEnd ℂ] D where
 34988    toFun x := ⟨S x, hmaps x⟩
 34989    map_add' x y := Subtype.ext (map_add S x y)
 34990    map_smul' c x := Subtype.ext (map_smulₛₗ S c x)
 34991  
 34992  theorem domainConjugation_involutive
 34993      (hmaps : ∀ x : D, S x ∈ D)
 34994      (hinv : ∀ x : D, S ⟨S x, hmaps x⟩ = (x : H)) :
 34995      Function.Involutive (domainConjugation D S hmaps) := by
 34996    intro x
 34997    exact Subtype.ext (hinv x)
 34998  
 34999  theorem domain_fixed_decomposition
 35000      (hmaps : ∀ x : D, S x ∈ D)
 35001      (hinv : ∀ x : D, S ⟨S x, hmaps x⟩ = (x : H)) (x : D) :
 35002      ∃ h k : H, h ∈ fixedRealSubmodule D S ∧ k ∈ fixedRealSubmodule D S ∧
 35003        (x : H) = h + I • k ∧ S x = h - I • k := by
 35004    let R := domainConjugation D S hmaps
 35005    have hRR : R (R x) = x := domainConjugation_involutive D S hmaps hinv x
 35006    let h : D := (1 / 2 : ℂ) • (x + R x)
 35007    let k : D := (-I / 2 : ℂ) • (x - R x)
 35008    have hRh : R h = h := by
 35009      dsimp [h]
 35010      rw [map_smulₛₗ, map_add, hRR]
 35011      simp only [map_div₀, map_one, map_ofNat]
 35012      module
 35013    have hRk : R k = k := by
 35014      dsimp [k]
 35015      rw [map_smulₛₗ, map_sub, hRR]
 35016      have hc : (starRingEnd ℂ) (-I / 2) = I / 2 := by
 35017        simp only [map_div₀, map_neg, map_ofNat, Complex.conj_I, neg_neg]
 35018      rw [hc]
 35019      module
 35020    refine ⟨h, k, ⟨h.property, congrArg Subtype.val hRh⟩,
 35021      ⟨k.property, congrArg Subtype.val hRk⟩, ?_, ?_⟩
 35022    · change (x : H) = (1 / 2 : ℂ) • ((x : H) + S x) +
 35023        I • ((-I / 2 : ℂ) • ((x : H) - S x))
 35024      rw [smul_smul]
 35025      have hc : (I : ℂ) * (-I / 2) = 1 / 2 := by
 35026        ring_nf
 35027        norm_num
 35028      rw [hc]
 35029      module
 35030    · change S x = (1 / 2 : ℂ) • ((x : H) + S x) -
 35031        I • ((-I / 2 : ℂ) • ((x : H) - S x))
 35032      rw [smul_smul]
 35033      have hc : (I : ℂ) * (-I / 2) = 1 / 2 := by
 35034        ring_nf
 35035        norm_num
 35036      rw [hc]
 35037      module
 35038  
 35039  theorem mem_domain_iff_fixed_sum
 35040      (hmaps : ∀ x : D, S x ∈ D)
 35041      (hinv : ∀ x : D, S ⟨S x, hmaps x⟩ = (x : H)) (x : H) :
 35042      x ∈ D ↔ ∃ h k : H, h ∈ fixedRealSubmodule D S ∧
 35043        k ∈ fixedRealSubmodule D S ∧ x = h + I • k := by
 35044    constructor
 35045    · intro hx
 35046      obtain ⟨h, k, hh, hk, hsum, _⟩ := domain_fixed_decomposition D S hmaps hinv ⟨x, hx⟩
 35047      exact ⟨h, k, hh, hk, hsum⟩
 35048    · rintro ⟨h, k, ⟨hh, _⟩, ⟨hk, _⟩, rfl⟩
 35049      exact D.add_mem hh (D.smul_mem I hk)
 35050  
 35051  theorem fixed_sum_tomita (h k : H)
 35052      (hh : h ∈ fixedRealSubmodule D S) (hk : k ∈ fixedRealSubmodule D S) :
 35053      S ⟨h + I • k, D.add_mem hh.choose (D.smul_mem I hk.choose)⟩ = h - I • k := by
 35054    change S ((⟨h, hh.choose⟩ : D) + I • (⟨k, hk.choose⟩ : D)) = h - I • k
 35055    rw [map_add, map_smulₛₗ, hh.choose_spec, hk.choose_spec]
 35056    simp [sub_eq_add_neg]
 35057  
 35058  theorem fixed_subspace_separating
 35059      (hclosed : IsClosed (Set.range (fun x : D => ((x : H), S x)))) :
 35060      fixedClosedSubmodule D S hclosed ⊓ (fixedClosedSubmodule D S hclosed).mulI = ⊥ := by
 35061    apply le_antisymm
 35062    · intro x hx
 35063      obtain ⟨hxK, hxI⟩ := hx
 35064      change ∃ hx : x ∈ D, S ⟨x, hx⟩ = x at hxK
 35065      change x ∈ (fixedClosedSubmodule D S hclosed).mulI at hxI
 35066      rw [ClosedSubmodule.mem_mapEquiv_iff] at hxI
 35067      change ∃ hy : (-I) • x ∈ D, S ⟨(-I) • x, hy⟩ = (-I) • x at hxI
 35068      obtain ⟨hxD, hSx⟩ := hxK
 35069      obtain ⟨hyD, hSy⟩ := hxI
 35070      have he : (I : ℂ) • x = (-I : ℂ) • x := by
 35071        calc
 35072          (I : ℂ) • x = S ((-I : ℂ) • (⟨x, hxD⟩ : D)) := by
 35073            rw [map_smulₛₗ, hSx]
 35074            simp
 35075          _ = (-I : ℂ) • x := hSy
 35076      have hxzero : x = 0 := by
 35077        have hz : (2 * I : ℂ) • x = 0 := by
 35078          rw [mul_smul]
 35079          have he' : I • x = -(I • x) := by simpa only [neg_smul] using he
 35080          simpa only [two_smul] using (eq_neg_iff_add_eq_zero.mp he')
 35081        exact (smul_eq_zero.mp hz).resolve_left (by norm_num)
 35082      simpa only [ClosedSubmodule.mem_bot] using hxzero
 35083    · exact bot_le
 35084  
 35085  theorem fixed_subspace_cyclic
 35086      (hclosed : IsClosed (Set.range (fun x : D => ((x : H), S x))))
 35087      (hmaps : ∀ x : D, S x ∈ D)
 35088      (hinv : ∀ x : D, S ⟨S x, hmaps x⟩ = (x : H))
 35089      (hdense : Dense (D : Set H)) :
 35090      fixedClosedSubmodule D S hclosed ⊔ (fixedClosedSubmodule D S hclosed).mulI = ⊤ := by
 35091    let K := fixedClosedSubmodule D S hclosed
 35092    let L : ClosedSubmodule ℝ H := K ⊔ K.mulI
 35093    have hD : (D : Set H) ⊆ (L : Set H) := by
 35094      intro x hx
 35095      obtain ⟨h, k, hh, hk, rfl⟩ := (mem_domain_iff_fixed_sum D S hmaps hinv x).mp hx
 35096      have hh' : h ∈ K ⊔ K.mulI := (show K ≤ K ⊔ K.mulI from le_sup_left) hh
 35097      change h + I • k ∈ K ⊔ K.mulI
 35098      change k ∈ K at hk
 35099      have hkI : I • k ∈ K.mulI := by
 35100        rw [ClosedSubmodule.mem_mapEquiv_iff]
 35101        simpa [scalarSMulCLE_symm_apply, Units.smul_def, smul_smul] using hk
 35102      exact (K ⊔ K.mulI).toSubmodule.add_mem hh'
 35103        ((show K.mulI ≤ K ⊔ K.mulI from le_sup_right) hkI)
 35104    have htop : (Set.univ : Set H) ⊆ (L : Set H) := by
 35105      rw [← hdense.closure_eq]
 35106      exact closure_minimal hD L.isClosed
 35107    apply top_unique
 35108    intro x _
 35109    exact htop (Set.mem_univ x)
 35110  
 35111  /-- A closed, densely defined antilinear involution determines its real standard subspace. -/
 35112  def closedAntilinearStandardSubspace
 35113      (hclosed : IsClosed (Set.range (fun x : D => ((x : H), S x))))
 35114      (hmaps : ∀ x : D, S x ∈ D)
 35115      (hinv : ∀ x : D, S ⟨S x, hmaps x⟩ = (x : H))
 35116      (hdense : Dense (D : Set H)) : StandardSubspace H where
 35117    toClosedSubmodule := fixedClosedSubmodule D S hclosed
 35118    IsSeparating := fixed_subspace_separating D S hclosed
 35119    IsCyclic := fixed_subspace_cyclic D S hclosed hmaps hinv hdense
 35120  
 35121  #print axioms fixedRealSubmodule
 35122  #print axioms mem_fixedRealSubmodule_iff
 35123  #print axioms fixedRealSubmodule_closed
 35124  #print axioms fixedClosedSubmodule
 35125  #print axioms domainConjugation
 35126  #print axioms domainConjugation_involutive
 35127  #print axioms domain_fixed_decomposition
 35128  #print axioms mem_domain_iff_fixed_sum
 35129  #print axioms fixed_sum_tomita
 35130  #print axioms fixed_subspace_separating
 35131  #print axioms fixed_subspace_cyclic
 35132  #print axioms closedAntilinearStandardSubspace
 35133  
 35134  end
 35135  end ChatgptAudit.Continuous049
 35136  ''',
 35137      "TGLExt/ContinuousModularMultipliers.lean":
 35138  r'''-- ---------------------------------------------------------------------
 35139  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 35140  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 35141  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 35142  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 35143  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 35144  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 35145  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 35146  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 35147  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 35148  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 35149  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 35150  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 35151  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 35152  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 35153  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 35154  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 35155  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 35156  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 35157  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 35158  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 35159  --     da area (9/10 vs 1377/1250 no 2o par).
 35160  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 35161  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 35162  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 35163  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 35164  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 35165  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 35166  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 35167  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 35168  -- ---------------------------------------------------------------------
 35169  import Mathlib.MeasureTheory.Function.Holder
 35170  import Mathlib.MeasureTheory.Function.L2Space
 35171  import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
 35172  import Mathlib.MeasureTheory.Measure.Haar.Unique
 35173  import Mathlib.Analysis.InnerProductSpace.Adjoint
 35174  import Mathlib.Analysis.SpecialFunctions.ExpDeriv
 35175  import Mathlib.Analysis.SpecialFunctions.Sqrt
 35176  import Mathlib.Tactic
 35177  
 35178  /-! Concrete bounded multipliers on Lebesgue L².
 35179  No identification with a spacetime action or a functional-calculus modular phase is assumed. -/
 35180  
 35181  set_option autoImplicit false
 35182  
 35183  noncomputable section
 35184  open MeasureTheory Filter
 35185  open scoped ENNReal ComplexConjugate
 35186  
 35187  namespace ChatgptAudit.Continuous049
 35188  
 35189  abbrev SpectralHilbert := Lp ℂ 2 (volume : Measure ℝ)
 35190  
 35191  /-- The positive bounded graph coordinate. -/
 35192  def spectralWeightA (c x : ℝ) : ℝ :=
 35193    Real.exp (c * x / 2) / Real.sqrt (Real.exp (c * x) + Real.exp (-c * x))
 35194  
 35195  /-- The second bounded graph coordinate. -/
 35196  def spectralWeightB (c x : ℝ) : ℝ :=
 35197    Real.exp (-c * x / 2) / Real.sqrt (Real.exp (c * x) + Real.exp (-c * x))
 35198  
 35199  theorem spectral_weight_den_pos (c x : ℝ) :
 35200      0 < Real.sqrt (Real.exp (c * x) + Real.exp (-c * x)) :=
 35201    Real.sqrt_pos.2 (add_pos (Real.exp_pos _) (Real.exp_pos _))
 35202  
 35203  theorem spectral_weightA_pos (c x : ℝ) : 0 < spectralWeightA c x :=
 35204    div_pos (Real.exp_pos _) (spectral_weight_den_pos c x)
 35205  
 35206  theorem spectral_weightB_pos (c x : ℝ) : 0 < spectralWeightB c x :=
 35207    div_pos (Real.exp_pos _) (spectral_weight_den_pos c x)
 35208  
 35209  theorem spectral_weight_square_sum (c x : ℝ) :
 35210      spectralWeightA c x ^ 2 + spectralWeightB c x ^ 2 = 1 := by
 35211    have ha : Real.exp (c * x / 2) ^ 2 = Real.exp (c * x) := by
 35212      rw [pow_two, ← Real.exp_add]
 35213      congr 1
 35214      ring
 35215    have hb : Real.exp (-c * x / 2) ^ 2 = Real.exp (-c * x) := by
 35216      rw [pow_two, ← Real.exp_add]
 35217      congr 1
 35218      ring
 35219    have hd := Real.sq_sqrt (le_of_lt (add_pos (Real.exp_pos (c * x))
 35220      (Real.exp_pos (-c * x))))
 35221    unfold spectralWeightA spectralWeightB
 35222    rw [div_pow, div_pow, ← add_div, ha, hb, hd]
 35223    exact div_self (ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _)))
 35224  
 35225  theorem spectral_weightA_le_one (c x : ℝ) : spectralWeightA c x ≤ 1 := by
 35226    have := spectral_weight_square_sum c x
 35227    have := spectral_weightA_pos c x
 35228    nlinarith [sq_nonneg (spectralWeightB c x)]
 35229  
 35230  theorem spectral_weightB_le_one (c x : ℝ) : spectralWeightB c x ≤ 1 := by
 35231    have := spectral_weight_square_sum c x
 35232    have := spectral_weightB_pos c x
 35233    nlinarith [sq_nonneg (spectralWeightA c x)]
 35234  
 35235  theorem spectral_weightA_norm_le_one (c x : ℝ) : ‖spectralWeightA c x‖ ≤ 1 := by
 35236    simpa only [Real.norm_eq_abs, abs_of_pos (spectral_weightA_pos c x)] using
 35237      spectral_weightA_le_one c x
 35238  
 35239  theorem spectral_weightB_norm_le_one (c x : ℝ) : ‖spectralWeightB c x‖ ≤ 1 := by
 35240    simpa only [Real.norm_eq_abs, abs_of_pos (spectral_weightB_pos c x)] using
 35241      spectral_weightB_le_one c x
 35242  
 35243  theorem spectral_weightA_continuous (c : ℝ) : Continuous (spectralWeightA c) := by
 35244    unfold spectralWeightA
 35245    apply Continuous.div
 35246    · fun_prop
 35247    · fun_prop
 35248    · intro x
 35249      exact ne_of_gt (spectral_weight_den_pos c x)
 35250  
 35251  theorem spectral_weightB_continuous (c : ℝ) : Continuous (spectralWeightB c) := by
 35252    unfold spectralWeightB
 35253    apply Continuous.div
 35254    · fun_prop
 35255    · fun_prop
 35256    · intro x
 35257      exact ne_of_gt (spectral_weight_den_pos c x)
 35258  
 35259  theorem spectral_weight_reflection (c x : ℝ) :
 35260      spectralWeightA c (-x) = spectralWeightB c x := by
 35261    simp only [spectralWeightA, spectralWeightB, mul_neg, neg_mul, neg_neg, add_comm]
 35262  
 35263  theorem spectral_weightB_reflection (c x : ℝ) :
 35264      spectralWeightB c (-x) = spectralWeightA c x := by
 35265    simpa only [neg_neg] using (spectral_weight_reflection c (-x)).symm
 35266  
 35267  theorem spectral_weight_ratio (c x : ℝ) :
 35268      spectralWeightB c x = Real.exp (-c * x) * spectralWeightA c x := by
 35269    unfold spectralWeightA spectralWeightB
 35270    rw [← mul_div_assoc, ← Real.exp_add]
 35271    congr 2
 35272    ring
 35273  
 35274  /-- A bounded measurable weight regarded as an L∞ vector. -/
 35275  def boundedSpectralWeight (w : ℝ → ℝ) (hw : Continuous w) (hb : ∀ x, ‖w x‖ ≤ 1) :
 35276      Lp ℂ ∞ (volume : Measure ℝ) :=
 35277    (memLp_top_of_bound (Complex.continuous_ofReal.comp hw).aestronglyMeasurable 1
 35278      (Eventually.of_forall fun x => by simpa only [Function.comp_apply, Complex.norm_real] using hb x)).toLp _
 35279  
 35280  theorem bounded_spectral_weight_ae (w : ℝ → ℝ) (hw : Continuous w)
 35281      (hb : ∀ x, ‖w x‖ ≤ 1) :
 35282      boundedSpectralWeight w hw hb =ᵐ[volume] fun x => (w x : ℂ) :=
 35283    MemLp.coeFn_toLp _
 35284  
 35285  /-- Multiplication is constructed through the L∞ × L² Hölder map. -/
 35286  def boundedSpectralMultiplier (w : ℝ → ℝ) (hw : Continuous w)
 35287      (hb : ∀ x, ‖w x‖ ≤ 1) : SpectralHilbert →L[ℂ] SpectralHilbert :=
 35288    (ContinuousLinearMap.lsmul ℂ ℂ).holderL volume ∞ 2 2
 35289      (boundedSpectralWeight w hw hb)
 35290  
 35291  theorem bounded_spectral_multiplier_ae (w : ℝ → ℝ) (hw : Continuous w)
 35292      (hb : ∀ x, ‖w x‖ ≤ 1) (f : SpectralHilbert) :
 35293      boundedSpectralMultiplier w hw hb f =ᵐ[volume] fun x => (w x : ℂ) * f x := by
 35294    have h := (ContinuousLinearMap.lsmul ℂ ℂ).coeFn_holder
 35295      (r := 2) (boundedSpectralWeight w hw hb) f
 35296    filter_upwards [h, bounded_spectral_weight_ae w hw hb] with x hx hwx
 35297    simpa only [boundedSpectralMultiplier, ContinuousLinearMap.holderL_apply_apply,
 35298      ContinuousLinearMap.lsmul_apply, smul_eq_mul, hwx] using hx
 35299  
 35300  theorem bounded_spectral_multiplier_norm (w : ℝ → ℝ) (hw : Continuous w)
 35301      (hb : ∀ x, ‖w x‖ ≤ 1) (f : SpectralHilbert) :
 35302      ‖boundedSpectralMultiplier w hw hb f‖ ≤ ‖f‖ := by
 35303    apply Lp.norm_le_norm_of_ae_le
 35304    filter_upwards [bounded_spectral_multiplier_ae w hw hb f] with x hx
 35305    rw [hx, norm_mul, Complex.norm_real]
 35306    exact (mul_le_mul_of_nonneg_right (hb x) (norm_nonneg (f x))).trans_eq (one_mul _)
 35307  
 35308  theorem bounded_spectral_multiplier_selfadjoint (w : ℝ → ℝ) (hw : Continuous w)
 35309      (hb : ∀ x, ‖w x‖ ≤ 1) : IsSelfAdjoint (boundedSpectralMultiplier w hw hb) := by
 35310    apply ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric.2
 35311    intro f g
 35312    simp only [L2.inner_def]
 35313    apply integral_congr_ae
 35314    filter_upwards [bounded_spectral_multiplier_ae w hw hb f,
 35315      bounded_spectral_multiplier_ae w hw hb g] with x hf hg
 35316    change inner ℂ ((boundedSpectralMultiplier w hw hb f) x) (g x) =
 35317      inner ℂ (f x) ((boundedSpectralMultiplier w hw hb g) x)
 35318    rw [hf, hg]
 35319    simp [RCLike.inner_apply]
 35320    ring
 35321  
 35322  def spectralA (c : ℝ) : SpectralHilbert →L[ℂ] SpectralHilbert :=
 35323    boundedSpectralMultiplier (spectralWeightA c) (spectral_weightA_continuous c)
 35324      (spectral_weightA_norm_le_one c)
 35325  
 35326  def spectralB (c : ℝ) : SpectralHilbert →L[ℂ] SpectralHilbert :=
 35327    boundedSpectralMultiplier (spectralWeightB c) (spectral_weightB_continuous c)
 35328      (spectral_weightB_norm_le_one c)
 35329  
 35330  theorem spectralA_ae (c : ℝ) (f : SpectralHilbert) :
 35331      spectralA c f =ᵐ[volume] fun x => (spectralWeightA c x : ℂ) * f x :=
 35332    bounded_spectral_multiplier_ae _ _ _ f
 35333  
 35334  theorem spectralB_ae (c : ℝ) (f : SpectralHilbert) :
 35335      spectralB c f =ᵐ[volume] fun x => (spectralWeightB c x : ℂ) * f x :=
 35336    bounded_spectral_multiplier_ae _ _ _ f
 35337  
 35338  theorem spectralA_norm_le (c : ℝ) (f : SpectralHilbert) : ‖spectralA c f‖ ≤ ‖f‖ :=
 35339    bounded_spectral_multiplier_norm _ _ _ f
 35340  
 35341  theorem spectralB_norm_le (c : ℝ) (f : SpectralHilbert) : ‖spectralB c f‖ ≤ ‖f‖ :=
 35342    bounded_spectral_multiplier_norm _ _ _ f
 35343  
 35344  theorem spectralA_selfadjoint (c : ℝ) : IsSelfAdjoint (spectralA c) :=
 35345    bounded_spectral_multiplier_selfadjoint _ _ _
 35346  
 35347  theorem spectralB_selfadjoint (c : ℝ) : IsSelfAdjoint (spectralB c) :=
 35348    bounded_spectral_multiplier_selfadjoint _ _ _
 35349  
 35350  theorem spectralAB_commute (c : ℝ) : spectralA c * spectralB c = spectralB c * spectralA c := by
 35351    apply ContinuousLinearMap.ext
 35352    intro f
 35353    apply Lp.ext
 35354    filter_upwards [spectralA_ae c (spectralB c f), spectralB_ae c (spectralA c f),
 35355      spectralA_ae c f, spectralB_ae c f] with x hab hba ha hb
 35356    change (spectralA c (spectralB c f)) x = (spectralB c (spectralA c f)) x
 35357    rw [hab, hba, ha, hb]
 35358    ring
 35359  
 35360  theorem spectralAB_square_sum (c : ℝ) :
 35361      spectralA c * spectralA c + spectralB c * spectralB c = 1 := by
 35362    apply ContinuousLinearMap.ext
 35363    intro f
 35364    apply Lp.ext
 35365    filter_upwards [spectralA_ae c (spectralA c f), spectralB_ae c (spectralB c f),
 35366      spectralA_ae c f, spectralB_ae c f,
 35367      Lp.coeFn_add (spectralA c (spectralA c f)) (spectralB c (spectralB c f))]
 35368        with x haa hbb ha hb hadd
 35369    change (spectralA c (spectralA c f) + spectralB c (spectralB c f)) x = f x
 35370    rw [hadd]
 35371    change (spectralA c (spectralA c f)) x + (spectralB c (spectralB c f)) x = f x
 35372    rw [haa, hbb, ha, hb]
 35373    have hs : (spectralWeightA c x : ℂ) ^ 2 + (spectralWeightB c x : ℂ) ^ 2 = 1 := by
 35374      exact_mod_cast spectral_weight_square_sum c x
 35375    calc
 35376      _ = ((spectralWeightA c x : ℂ) ^ 2 + (spectralWeightB c x : ℂ) ^ 2) * f x := by ring
 35377      _ = f x := by rw [hs, one_mul]
 35378  
 35379  theorem spectralA_injective (c : ℝ) : Function.Injective (spectralA c) := by
 35380    intro f g hfg
 35381    apply Lp.ext
 35382    filter_upwards [spectralA_ae c f, spectralA_ae c g] with x hf hg
 35383    have he := congrArg (fun u : SpectralHilbert => u x) hfg
 35384    rw [hf, hg] at he
 35385    have hn : (spectralWeightA c x : ℂ) ≠ 0 := by
 35386      exact_mod_cast ne_of_gt (spectral_weightA_pos c x)
 35387    exact mul_left_cancel₀ hn he
 35388  
 35389  theorem spectralAB_quadratic_nonneg (c : ℝ) (h : SpectralHilbert) :
 35390      0 ≤ (inner ℂ (spectralA c h) (spectralB c h)).re := by
 35391    rw [L2.inner_def]
 35392    change 0 ≤ RCLike.re (∫ x : ℝ, inner ℂ ((spectralA c h) x) ((spectralB c h) x))
 35393    rw [← integral_re (L2.integrable_inner (𝕜 := ℂ) (spectralA c h) (spectralB c h))]
 35394    apply integral_nonneg_of_ae
 35395    filter_upwards [spectralA_ae c h, spectralB_ae c h] with x ha hb
 35396    rw [ha, hb]
 35397    change 0 ≤ (inner ℂ ((spectralWeightA c x : ℂ) * h x)
 35398      ((spectralWeightB c x : ℂ) * h x)).re
 35399    have he : (inner ℂ ((spectralWeightA c x : ℂ) * h x)
 35400        ((spectralWeightB c x : ℂ) * h x)).re =
 35401        spectralWeightA c x * spectralWeightB c x * ‖h x‖ ^ 2 := by
 35402      simp [RCLike.inner_apply, Complex.mul_re, Complex.normSq_apply,
 35403        Complex.sq_norm, mul_add]
 35404      ring
 35405    rw [he]
 35406    exact mul_nonneg (mul_nonneg (le_of_lt (spectral_weightA_pos c x))
 35407      (le_of_lt (spectral_weightB_pos c x))) (sq_nonneg ‖h x‖)
 35408  
 35409  /-- Scalar conjugation as a continuous semilinear map. -/
 35410  def spectralScalarConjugation : ℂ →SL[starRingEnd ℂ] ℂ where
 35411    toFun := star
 35412    map_add' := star_add
 35413    map_smul' a z := by simp [smul_eq_mul]
 35414    cont := continuous_star
 35415  
 35416  /-- Reflection on the real spectral variable preserves Lebesgue measure. -/
 35417  def spectralReflection : SpectralHilbert →ₗᵢ[ℂ] SpectralHilbert :=
 35418    Lp.compMeasurePreservingₗᵢ ℂ (fun x : ℝ => -x) (Measure.measurePreserving_neg volume)
 35419  
 35420  /-- Conjugation followed by reflection, before bundling its inverse. -/
 35421  def spectralJMap : SpectralHilbert →SL[starRingEnd ℂ] SpectralHilbert :=
 35422    (spectralScalarConjugation.compLpL 2 volume).comp spectralReflection.toContinuousLinearMap
 35423  
 35424  theorem spectralJMap_ae (f : SpectralHilbert) :
 35425      spectralJMap f =ᵐ[volume] fun x => star (f (-x)) := by
 35426    have hc := spectralScalarConjugation.coeFn_compLpL (spectralReflection f)
 35427    have hr := Lp.coeFn_compMeasurePreserving f (Measure.measurePreserving_neg volume)
 35428    filter_upwards [hc, hr] with x hx hrx
 35429    change (spectralScalarConjugation.compLpL 2 volume (spectralReflection f)) x =
 35430      star (f (-x))
 35431    rw [hx]
 35432    change star ((spectralReflection f) x) = _
 35433    change (spectralReflection f) x = f (-x) at hrx
 35434    rw [hrx]
 35435  
 35436  theorem spectralJMap_involutive : Function.Involutive spectralJMap := by
 35437    intro f
 35438    apply Lp.ext
 35439    have hr := (Measure.measurePreserving_neg (volume : Measure ℝ)).quasiMeasurePreserving.ae
 35440      (spectralJMap_ae f)
 35441    filter_upwards [spectralJMap_ae (spectralJMap f), hr] with x hx hy
 35442    rw [hx, hy, neg_neg, star_star]
 35443  
 35444  theorem spectralJMap_norm (f : SpectralHilbert) : ‖spectralJMap f‖ = ‖f‖ := by
 35445    have hbound : ∀ g : SpectralHilbert, ‖spectralJMap g‖ ≤ ‖g‖ := by
 35446      intro g
 35447      calc
 35448        ‖spectralJMap g‖ ≤ ‖spectralReflection g‖ := by
 35449          apply Lp.norm_le_norm_of_ae_le
 35450          filter_upwards [spectralScalarConjugation.coeFn_compLpL (spectralReflection g)]
 35451            with x hx
 35452          change ‖(spectralScalarConjugation.compLpL 2 volume (spectralReflection g)) x‖ ≤ _
 35453          rw [hx]
 35454          change ‖star ((spectralReflection g) x)‖ ≤ _
 35455          simp
 35456        _ = ‖g‖ := spectralReflection.norm_map g
 35457    exact le_antisymm (hbound f) (by simpa only [spectralJMap_involutive f] using hbound (spectralJMap f))
 35458  
 35459  /-- The concrete antiunitary Jf(ξ)=conj(f(-ξ)). -/
 35460  def spectralJ : SpectralHilbert ≃ₛₗᵢ[starRingEnd ℂ] SpectralHilbert where
 35461    toLinearEquiv :=
 35462      { spectralJMap.toLinearMap with
 35463        invFun := spectralJMap
 35464        left_inv := spectralJMap_involutive
 35465        right_inv := spectralJMap_involutive }
 35466    norm_map' := spectralJMap_norm
 35467  
 35468  theorem spectralJ_ae (f : SpectralHilbert) :
 35469      spectralJ f =ᵐ[volume] fun x => star (f (-x)) :=
 35470    spectralJMap_ae f
 35471  
 35472  theorem spectralJ_involutive : Function.Involutive spectralJ :=
 35473    spectralJMap_involutive
 35474  
 35475  theorem spectralJA_eq_BJ (c : ℝ) (f : SpectralHilbert) :
 35476      spectralJ (spectralA c f) = spectralB c (spectralJ f) := by
 35477    apply Lp.ext
 35478    have hr := (Measure.measurePreserving_neg (volume : Measure ℝ)).quasiMeasurePreserving.ae
 35479      (spectralA_ae c f)
 35480    filter_upwards [spectralJ_ae (spectralA c f), spectralB_ae c (spectralJ f),
 35481      spectralJ_ae f, hr] with x hj hb hf ha
 35482    rw [hj, hb, hf, ha, spectral_weight_reflection]
 35483    simp
 35484  
 35485  theorem spectralJB_eq_AJ (c : ℝ) (f : SpectralHilbert) :
 35486      spectralJ (spectralB c f) = spectralA c (spectralJ f) := by
 35487    have h := spectralJA_eq_BJ c (spectralJ f)
 35488    apply spectralJ.injective
 35489    simpa only [spectralJ_involutive f, spectralJ_involutive (spectralB c f)] using h.symm
 35490  
 35491  #print axioms SpectralHilbert
 35492  #print axioms spectralWeightA
 35493  #print axioms spectralWeightB
 35494  #print axioms spectral_weight_den_pos
 35495  #print axioms spectral_weightA_pos
 35496  #print axioms spectral_weightB_pos
 35497  #print axioms spectral_weight_square_sum
 35498  #print axioms spectral_weightA_le_one
 35499  #print axioms spectral_weightB_le_one
 35500  #print axioms spectral_weightA_norm_le_one
 35501  #print axioms spectral_weightB_norm_le_one
 35502  #print axioms spectral_weightA_continuous
 35503  #print axioms spectral_weightB_continuous
 35504  #print axioms spectral_weight_reflection
 35505  #print axioms spectral_weightB_reflection
 35506  #print axioms spectral_weight_ratio
 35507  #print axioms boundedSpectralWeight
 35508  #print axioms bounded_spectral_weight_ae
 35509  #print axioms boundedSpectralMultiplier
 35510  #print axioms bounded_spectral_multiplier_ae
 35511  #print axioms bounded_spectral_multiplier_norm
 35512  #print axioms bounded_spectral_multiplier_selfadjoint
 35513  #print axioms spectralA
 35514  #print axioms spectralB
 35515  #print axioms spectralA_ae
 35516  #print axioms spectralB_ae
 35517  #print axioms spectralA_norm_le
 35518  #print axioms spectralB_norm_le
 35519  #print axioms spectralA_selfadjoint
 35520  #print axioms spectralB_selfadjoint
 35521  #print axioms spectralAB_commute
 35522  #print axioms spectralAB_square_sum
 35523  #print axioms spectralA_injective
 35524  #print axioms spectralAB_quadratic_nonneg
 35525  #print axioms spectralScalarConjugation
 35526  #print axioms spectralReflection
 35527  #print axioms spectralJMap
 35528  #print axioms spectralJMap_ae
 35529  #print axioms spectralJMap_involutive
 35530  #print axioms spectralJMap_norm
 35531  #print axioms spectralJ
 35532  #print axioms spectralJ_ae
 35533  #print axioms spectralJ_involutive
 35534  #print axioms spectralJA_eq_BJ
 35535  #print axioms spectralJB_eq_AJ
 35536  
 35537  end ChatgptAudit.Continuous049
 35538  ''',
 35539      "TGLExt/BoundedGraphStandardSubspace.lean":
 35540  r'''-- ---------------------------------------------------------------------
 35541  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 35542  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 35543  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 35544  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 35545  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 35546  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 35547  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 35548  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 35549  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 35550  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 35551  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 35552  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 35553  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 35554  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 35555  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 35556  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 35557  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 35558  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 35559  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 35560  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 35561  --     da area (9/10 vs 1377/1250 no 2o par).
 35562  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 35563  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 35564  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 35565  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 35566  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 35567  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 35568  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 35569  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 35570  -- ---------------------------------------------------------------------
 35571  import TGLExt.BoundedGraphOperator
 35572  import TGLExt.ClosedAntilinearStandardSubspace
 35573  
 35574  set_option autoImplicit false
 35575  set_option maxHeartbeats 800000
 35576  
 35577  namespace ChatgptAudit.Continuous049
 35578  open Complex ClosedSubmodule
 35579  noncomputable section
 35580  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 35581  
 35582  /-- The anti-linear operator JT on the exact domain of the graph operator T. -/
 35583  def boundedGraphTomita (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35584      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) :
 35585      (boundedGraphOperator A B hAi).domain →ₛₗ[starRingEnd ℂ] H :=
 35586    J.toLinearEquiv.toLinearMap.comp (boundedGraphOperator A B hAi).toFun
 35587  
 35588  theorem bounded_graph_tomita_apply (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35589      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (x : (boundedGraphOperator A B hAi).domain) :
 35590      boundedGraphTomita A B hAi J x = J (B (boundedGraphParameter A hAi x)) := rfl
 35591  
 35592  theorem bounded_graph_tomita_lift (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35593      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJB : ∀ h, J (B h) = A (J h)) (h : H) :
 35594      boundedGraphTomita A B hAi J (boundedGraphLift A B hAi h) = A (J h) := by
 35595    rw [bounded_graph_tomita_apply, bounded_graph_parameter_lift, hJB]
 35596  
 35597  theorem bounded_graph_tomita_maps_domain (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35598      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJB : ∀ h, J (B h) = A (J h))
 35599      (x : (boundedGraphOperator A B hAi).domain) :
 35600      boundedGraphTomita A B hAi J x ∈ (boundedGraphOperator A B hAi).domain := by
 35601    refine ⟨J (boundedGraphParameter A hAi x), ?_⟩
 35602    rw [bounded_graph_tomita_apply, hJB]
 35603    rfl
 35604  
 35605  theorem bounded_graph_tomita_involutive (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35606      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J)
 35607      (hJB : ∀ h, J (B h) = A (J h)) (x : (boundedGraphOperator A B hAi).domain) :
 35608      boundedGraphTomita A B hAi J
 35609        ⟨boundedGraphTomita A B hAi J x, bounded_graph_tomita_maps_domain A B hAi J hJB x⟩
 35610          = (x : H) := by
 35611    have hy : (⟨boundedGraphTomita A B hAi J x,
 35612        bounded_graph_tomita_maps_domain A B hAi J hJB x⟩ :
 35613        (boundedGraphOperator A B hAi).domain) =
 35614        boundedGraphLift A B hAi (J (boundedGraphParameter A hAi x)) := by
 35615      apply Subtype.ext
 35616      exact hJB (boundedGraphParameter A hAi x)
 35617    rw [hy, bounded_graph_tomita_lift A B hAi J hJB, hJ, bounded_graph_parameter_apply]
 35618  
 35619  theorem bounded_graph_tomita_closed (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35620      (hcomm : A * B = B * A) (hsum : A * A + B * B = 1)
 35621      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J) :
 35622      IsClosed (Set.range (fun x : (boundedGraphOperator A B hAi).domain =>
 35623        ((x : H), boundedGraphTomita A B hAi J x))) := by
 35624    have heq : Set.range (fun x : (boundedGraphOperator A B hAi).domain =>
 35625        ((x : H), boundedGraphTomita A B hAi J x)) =
 35626        (fun p : H × H => (p.1, J p.2)) ⁻¹'
 35627          ((boundedGraphOperator A B hAi).graph : Set (H × H)) := by
 35628      ext p
 35629      constructor
 35630      · rintro ⟨x, rfl⟩
 35631        change ((x : H), J (J (boundedGraphOperator A B hAi x))) ∈
 35632          (boundedGraphOperator A B hAi).graph
 35633        rw [hJ]
 35634        exact (boundedGraphOperator A B hAi).mem_graph x
 35635      · intro hp
 35636        change (p.1, J p.2) ∈ (boundedGraphOperator A B hAi).graph at hp
 35637        rw [LinearPMap.mem_graph_iff] at hp
 35638        obtain ⟨x, hx, hy⟩ := hp
 35639        refine ⟨x, Prod.ext hx ?_⟩
 35640        change J (boundedGraphOperator A B hAi x) = p.2
 35641        rw [hy, hJ]
 35642    rw [heq]
 35643    exact (bounded_graph_closed A B hAi hcomm hsum).preimage
 35644      (continuous_fst.prodMk (J.continuous.comp continuous_snd))
 35645  
 35646  theorem bounded_graph_J_tomita (A B : H →L[ℂ] H) (hAi : Function.Injective A)
 35647      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J)
 35648      (x : (boundedGraphOperator A B hAi).domain) :
 35649      J (boundedGraphTomita A B hAi J x) = boundedGraphOperator A B hAi x :=
 35650    hJ (boundedGraphOperator A B hAi x)
 35651  
 35652  /-- A concrete standard subspace obtained from the bounded graph data. -/
 35653  def boundedGraphStandardSubspace [CompleteSpace H]
 35654      (A B : H →L[ℂ] H) (hAi : Function.Injective A) (hA : IsSelfAdjoint A)
 35655      (hcomm : A * B = B * A) (hsum : A * A + B * B = 1)
 35656      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J)
 35657      (hJB : ∀ h, J (B h) = A (J h)) : StandardSubspace H :=
 35658    closedAntilinearStandardSubspace
 35659      (boundedGraphOperator A B hAi).domain (boundedGraphTomita A B hAi J)
 35660      (bounded_graph_tomita_closed A B hAi hcomm hsum J hJ)
 35661      (bounded_graph_tomita_maps_domain A B hAi J hJB)
 35662      (bounded_graph_tomita_involutive A B hAi J hJ hJB)
 35663      (bounded_graph_domain_dense A B hAi hA)
 35664  
 35665  #print axioms boundedGraphTomita
 35666  #print axioms bounded_graph_tomita_apply
 35667  #print axioms bounded_graph_tomita_lift
 35668  #print axioms bounded_graph_tomita_maps_domain
 35669  #print axioms bounded_graph_tomita_involutive
 35670  #print axioms bounded_graph_tomita_closed
 35671  #print axioms bounded_graph_J_tomita
 35672  #print axioms boundedGraphStandardSubspace
 35673  
 35674  end
 35675  end ChatgptAudit.Continuous049
 35676  ''',
 35677      "TGLExt/ContinuousModularDomain.lean":
 35678  r'''-- ---------------------------------------------------------------------
 35679  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 35680  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 35681  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 35682  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 35683  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 35684  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 35685  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 35686  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 35687  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 35688  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 35689  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 35690  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 35691  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 35692  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 35693  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 35694  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 35695  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 35696  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 35697  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
````
