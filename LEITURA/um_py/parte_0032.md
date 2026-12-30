<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 32 de 542 · reading edition, part 32 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 38.339 a 39.736 do um.py; bytes [2293781, 2363951) da fonte (o original exato desta faixa: `curl -L -r 2293781-2363950 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0031.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0033.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0032.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 38339      orbitDotForm u v = u 0 * v 0 + u 1 * v 1 := rfl
 38340  
 38341  theorem orbit_bilinear_expansion
 38342      (b : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ) (u v : OrbitPlane) :
 38343      b u v =
 38344        u 0 * v 0 * b orbitBasisX orbitBasisX +
 38345        u 0 * v 1 * b orbitBasisX orbitBasisY +
 38346        u 1 * v 0 * b orbitBasisY orbitBasisX +
 38347        u 1 * v 1 * b orbitBasisY orbitBasisY := by
 38348    conv_lhs => rw [orbit_basis_decomposition u, orbit_basis_decomposition v]
 38349    simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
 38350    ring
 38351  
 38352  /-- A real symmetric form invariant under this actual quarter turn is isotropic. -/
 38353  theorem orbit_quarter_invariant_form
 38354      (b : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ)
 38355      (hsym : FormSymmetric b)
 38356      (hinv : ∀ u v, b (orbitQuarterTurn u) (orbitQuarterTurn v) = b u v) :
 38357      b = b orbitBasisX orbitBasisX • orbitDotForm := by
 38358    have hdiag : b orbitBasisY orbitBasisY = b orbitBasisX orbitBasisX := by
 38359      simpa only [orbit_quarter_basis_x] using hinv orbitBasisX orbitBasisX
 38360    have hc := hinv orbitBasisX orbitBasisY
 38361    rw [orbit_quarter_basis_x, orbit_quarter_basis_y, map_neg] at hc
 38362    have hcross : b orbitBasisX orbitBasisY = 0 := by
 38363      rw [hsym orbitBasisY orbitBasisX] at hc
 38364      linarith
 38365    apply LinearMap.ext
 38366    intro u
 38367    apply LinearMap.ext
 38368    intro v
 38369    rw [orbit_bilinear_expansion b u v]
 38370    change _ = b orbitBasisX orbitBasisX * (u 0 * v 0 + u 1 * v 1)
 38371    rw [hdiag, hsym orbitBasisY orbitBasisX, hcross]
 38372    ring
 38373  
 38374  theorem orbit_trace_one_selection
 38375      (b : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ)
 38376      (hsym : FormSymmetric b)
 38377      (hinv : ∀ u v, b (orbitQuarterTurn u) (orbitQuarterTurn v) = b u v)
 38378      (htrace : b orbitBasisX orbitBasisX + b orbitBasisY orbitBasisY = 1) :
 38379      b = (1 / 2 : ℝ) • orbitDotForm := by
 38380    have h := orbit_quarter_invariant_form b hsym hinv
 38381    have hdiag : b orbitBasisY orbitBasisY = b orbitBasisX orbitBasisX := by
 38382      simpa only [orbit_quarter_basis_x] using hinv orbitBasisX orbitBasisX
 38383    rw [hdiag] at htrace
 38384    have hc : b orbitBasisX orbitBasisX = (1 / 2 : ℝ) := by linarith
 38385    simpa only [hc] using h
 38386  
 38387  theorem orbit_scalar_gram (c : ℝ) :
 38388      formGram (c • orbitDotForm) orbitBasisX orbitBasisY = !![c, 0; 0, c] := by
 38389    ext i j
 38390    fin_cases i <;> fin_cases j <;>
 38391      simp [formGram, orbitDotForm, orbitBasisX, orbitBasisY]
 38392  
 38393  theorem orbit_scalar_area (c : ℝ) (hc : 0 ≤ c) :
 38394      formArea (c • orbitDotForm) orbitBasisX orbitBasisY = c := by
 38395    rw [formArea, orbit_scalar_gram]
 38396    change Real.sqrt ((!![c, 0; 0, c] : ScreenMatrix).det) = c
 38397    rw [Matrix.det_fin_two]
 38398    change Real.sqrt (c * c - 0 * 0) = c
 38399    rw [mul_zero, sub_zero, ← pow_two, Real.sqrt_sq_eq_abs, abs_of_nonneg hc]
 38400  
 38401  theorem orbit_trace_one_area
 38402      (b : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ)
 38403      (hsym : FormSymmetric b)
 38404      (hinv : ∀ u v, b (orbitQuarterTurn u) (orbitQuarterTurn v) = b u v)
 38405      (htrace : b orbitBasisX orbitBasisX + b orbitBasisY orbitBasisY = 1) :
 38406      formArea b orbitBasisX orbitBasisY = 1 / 2 := by
 38407    rw [orbit_trace_one_selection b hsym hinv htrace]
 38408    exact orbit_scalar_area (1 / 2) (by norm_num)
 38409  
 38410  /-- The diagonal sum for unit vectors; in particular for every orthonormal basis. -/
 38411  theorem orbit_selected_trace_in_orthonormal_pair (c : ℝ) (u v : OrbitPlane)
 38412      (hu : orbitDotForm u u = 1) (hv : orbitDotForm v v = 1) :
 38413      (c • orbitDotForm) u u + (c • orbitDotForm) v v = 2 * c := by
 38414    change c * orbitDotForm u u + c * orbitDotForm v v = 2 * c
 38415    rw [hu, hv]
 38416    ring
 38417  
 38418  theorem orbit_sign_times_self (r : ℝ) : Real.sign r * r = |r| := by
 38419    rcases lt_trichotomy r 0 with h | rfl | h
 38420    · rw [Real.sign_of_neg h, abs_of_neg h]
 38421      ring
 38422    · simp
 38423    · rw [Real.sign_of_pos h, abs_of_pos h, one_mul]
 38424  
 38425  theorem orbit_calibration_identity (r : ℝ) (u v : OrbitPlane) :
 38426      orbitSymplectic r u (orbitOrientedTurn r v) = orbitCalibratedForm r u v := by
 38427    change r * (u 0 * (Real.sign r * v 0) - u 1 * (Real.sign r * (-v 1))) =
 38428      |r| * (u 0 * v 0 + u 1 * v 1)
 38429    rw [← orbit_sign_times_self r]
 38430    ring
 38431  
 38432  theorem orbit_oriented_square (r : ℝ) (hr : r ≠ 0) (u : OrbitPlane) :
 38433      orbitOrientedTurn r (orbitOrientedTurn r u) = -u := by
 38434    rcases Real.sign_apply_eq_of_ne_zero r hr with hs | hs
 38435    · ext i
 38436      fin_cases i <;> simp [orbitOrientedTurn, orbitQuarterTurn, hs]
 38437    · ext i
 38438      fin_cases i <;> simp [orbitOrientedTurn, orbitQuarterTurn, hs]
 38439  
 38440  /-- With g(u,v)=Omega(u,Qv), compatibility has the negative sign on g(u,Qv). -/
 38441  theorem orbit_calibration_compatibility (r : ℝ) (hr : r ≠ 0) (u v : OrbitPlane) :
 38442      orbitSymplectic r u v = -orbitCalibratedForm r u (orbitOrientedTurn r v) := by
 38443    rw [← orbit_calibration_identity, orbit_oriented_square r hr]
 38444    unfold orbitSymplectic
 38445    simp only [Pi.neg_apply]
 38446    ring
 38447  
 38448  theorem orbit_calibrated_symmetric (r : ℝ) : FormSymmetric (orbitCalibratedForm r) := by
 38449    intro u v
 38450    change |r| * (u 0 * v 0 + u 1 * v 1) = |r| * (v 0 * u 0 + v 1 * u 1)
 38451    ring
 38452  
 38453  theorem orbit_calibrated_positive (r : ℝ) (hr : r ≠ 0) :
 38454      FormPositive (orbitCalibratedForm r) := by
 38455    intro u hu
 38456    have hsum : 0 < u 0 ^ 2 + u 1 ^ 2 := by
 38457      have hx := sq_nonneg (u 0)
 38458      have hy := sq_nonneg (u 1)
 38459      by_contra hn
 38460      have hx0 : u 0 = 0 := sq_eq_zero_iff.mp (by nlinarith)
 38461      have hy0 : u 1 = 0 := sq_eq_zero_iff.mp (by nlinarith)
 38462      apply hu
 38463      ext i
 38464      fin_cases i <;> assumption
 38465    change 0 < |r| * (u 0 * u 0 + u 1 * u 1)
 38466    exact mul_pos (abs_pos.mpr hr) (by simpa only [pow_two] using hsum)
 38467  
 38468  theorem orbit_calibrated_area (r : ℝ) :
 38469      formArea (orbitCalibratedForm r) orbitBasisX orbitBasisY = |r| :=
 38470    orbit_scalar_area |r| (abs_nonneg r)
 38471  
 38472  theorem orbit_zero_calibration :
 38473      orbitCalibratedForm 0 = 0 ∧ orbitOrientedTurn 0 = 0 := by
 38474    simp [orbitCalibratedForm, orbitOrientedTurn]
 38475  
 38476  #print axioms OrbitPlane
 38477  #print axioms orbitBasisX
 38478  #print axioms orbitBasisY
 38479  #print axioms orbitQuarterTurn
 38480  #print axioms orbitDotForm
 38481  #print axioms orbitSymplectic
 38482  #print axioms orbitOrientedTurn
 38483  #print axioms orbitCalibratedForm
 38484  #print axioms orbit_basis_decomposition
 38485  #print axioms orbit_quarter_basis_x
 38486  #print axioms orbit_quarter_basis_y
 38487  #print axioms orbit_quarter_square
 38488  #print axioms orbit_dot_apply
 38489  #print axioms orbit_bilinear_expansion
 38490  #print axioms orbit_quarter_invariant_form
 38491  #print axioms orbit_trace_one_selection
 38492  #print axioms orbit_scalar_gram
 38493  #print axioms orbit_scalar_area
 38494  #print axioms orbit_trace_one_area
 38495  #print axioms orbit_selected_trace_in_orthonormal_pair
 38496  #print axioms orbit_sign_times_self
 38497  #print axioms orbit_calibration_identity
 38498  #print axioms orbit_oriented_square
 38499  #print axioms orbit_calibration_compatibility
 38500  #print axioms orbit_calibrated_symmetric
 38501  #print axioms orbit_calibrated_positive
 38502  #print axioms orbit_calibrated_area
 38503  #print axioms orbit_zero_calibration
 38504  
 38505  end
 38506  end ChatgptAudit.Orbit052
 38507  ''',
 38508      "TGLExt/QuantumOrbitArea.lean":
 38509  r'''-- ---------------------------------------------------------------------
 38510  -- PEDRA DA BANCADA CHATGPT — ENTREGA_052 (06-07/09/2026), transposta em 07/09/2026
 38511  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 38512  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 38513  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 38514  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 38515  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 38516  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 38517  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 38518  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 38519  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 38520  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 38521  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 38522  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 38523  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 38524  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 38525  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 38526  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 38527  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 38528  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 38529  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 38530  --     da area (9/10 vs 1377/1250 no 2o par).
 38531  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 38532  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 38533  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 38534  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 38535  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 38536  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 38537  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 38538  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 38539  -- ---------------------------------------------------------------------
 38540  import TGLExt.LocalHorizontalPauli
 38541  import TGLExt.ModularHorizontalRotation
 38542  import TGLExt.HorizontalAreaSelection
 38543  
 38544  set_option autoImplicit false
 38545  set_option maxHeartbeats 1400000
 38546  
 38547  namespace ChatgptAudit.Orbit052
 38548  open TGLExt ChatgptAudit ChatgptAudit.Observable035 ChatgptAudit.Area045
 38549  noncomputable section
 38550  
 38551  theorem quantum_horizontal_re_pairing (P : SiteProfile) (u v : OrbitPlane) :
 38552      (omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v)).re =
 38553        orbitDotForm u v :=
 38554    pauli_horizontal_re_pairing P u v
 38555  
 38556  theorem quantum_horizontal_im_pairing (P : SiteProfile) (u v : OrbitPlane) :
 38557      (omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v)).im =
 38558        orbitSymplectic (2 * P.w 0 - 1) u v :=
 38559    pauli_horizontal_im_pairing P u v
 38560  
 38561  theorem quantum_horizontal_quarter_action (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38562      (v : OrbitPlane) :
 38563      adT (modularHorizon P (modularQuarterTurnTime P)) (pauliHorizontal P v) =
 38564        pauliHorizontal P (orbitQuarterTurn v) := by
 38565    have hx := modular_quarter_horizon_x P hp
 38566    have hy := modular_quarter_horizon_y P hp
 38567    rw [adT_modularHorizon] at hx hy ⊢
 38568    simp only [pauliHorizontal, map_add, map_smul, hx, hy]
 38569    simp [orbitQuarterTurn, neg_smul, smul_neg]
 38570    abel
 38571  
 38572  theorem quantum_horizontal_oriented_action (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38573      (v : OrbitPlane) :
 38574      adT (modularHorizon P (modularOrientedQuarterTime P)) (pauliHorizontal P v) =
 38575        pauliHorizontal P (orbitOrientedTurn (2 * P.w 0 - 1) v) := by
 38576    have hx := modular_oriented_horizon_x P hp
 38577    have hy := modular_oriented_horizon_y P hp
 38578    rw [adT_modularHorizon] at hx hy ⊢
 38579    simp only [pauliHorizontal, map_add, map_smul, hx, hy]
 38580    have hr : 2 * P.w 0 - 1 ≠ 0 := by intro h; apply hp; linarith
 38581    rcases Real.sign_apply_eq_of_ne_zero (2 * P.w 0 - 1) hr with hs | hs
 38582    · simp [hs, orbitOrientedTurn, orbitQuarterTurn, neg_smul, smul_neg]
 38583      abel
 38584    · simp [hs, orbitOrientedTurn, orbitQuarterTurn, neg_smul, smul_neg]
 38585      abel
 38586  
 38587  theorem quantum_horizontal_tracial_action (P : SiteProfile) (hp : P.w 0 = 1 / 2)
 38588      (t : ℝ) (v : OrbitPlane) :
 38589      adT (modularHorizon P t) (pauliHorizontal P v) = pauliHorizontal P v := by
 38590    have hx := modular_horizon_pauli_x_tracial P hp t
 38591    have hy := modular_horizon_pauli_y_tracial P hp t
 38592    rw [adT_modularHorizon] at hx hy ⊢
 38593    simp only [pauliHorizontal, map_add, map_smul, hx, hy]
 38594  
 38595  theorem quantum_orbit_asymmetry_ne_zero (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38596      2 * P.w 0 - 1 ≠ 0 := by
 38597    intro h
 38598    apply hp
 38599    linarith
 38600  
 38601  /-- The calibration is evaluated on the actual horizon and actual state of the tower. -/
 38602  def quantumOrbitPairing (P : SiteProfile) (u v : OrbitPlane) : ℝ :=
 38603    (omegaState P (star (pauliHorizontal P u) *
 38604      adT (modularHorizon P (modularOrientedQuarterTime P)) (pauliHorizontal P v))).im
 38605  
 38606  theorem quantum_orbit_pairing_eq (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38607      (u v : OrbitPlane) :
 38608      quantumOrbitPairing P u v = orbitCalibratedForm (2 * P.w 0 - 1) u v := by
 38609    unfold quantumOrbitPairing
 38610    rw [quantum_horizontal_oriented_action P hp, quantum_horizontal_im_pairing,
 38611      orbit_calibration_identity]
 38612  
 38613  /-- Bilinearity is proved for the state-and-horizon expression, not postulated. -/
 38614  def quantumOrbitForm (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38615      OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ where
 38616    toFun u :=
 38617      { toFun := quantumOrbitPairing P u
 38618        map_add' := by
 38619          intro v w
 38620          simp only [quantum_orbit_pairing_eq P hp, map_add]
 38621        map_smul' := by
 38622          intro a v
 38623          simp only [quantum_orbit_pairing_eq P hp, map_smul, RingHom.id_apply] }
 38624    map_add' := by
 38625      intro u v
 38626      apply LinearMap.ext
 38627      intro w
 38628      change quantumOrbitPairing P (u + v) w =
 38629        quantumOrbitPairing P u w + quantumOrbitPairing P v w
 38630      simp only [quantum_orbit_pairing_eq P hp, map_add, LinearMap.add_apply]
 38631    map_smul' := by
 38632      intro a u
 38633      apply LinearMap.ext
 38634      intro v
 38635      change quantumOrbitPairing P (a • u) v = a • quantumOrbitPairing P u v
 38636      simp only [quantum_orbit_pairing_eq P hp, map_smul, LinearMap.smul_apply]
 38637  
 38638  theorem quantum_orbit_form_apply (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38639      (u v : OrbitPlane) :
 38640      quantumOrbitForm P hp u v =
 38641        (omegaState P (star (pauliHorizontal P u) *
 38642          adT (modularHorizon P (modularOrientedQuarterTime P))
 38643            (pauliHorizontal P v))).im := rfl
 38644  
 38645  theorem quantum_orbit_form_eq (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38646      quantumOrbitForm P hp = orbitCalibratedForm (2 * P.w 0 - 1) := by
 38647    apply LinearMap.ext
 38648    intro u
 38649    apply LinearMap.ext
 38650    intro v
 38651    exact quantum_orbit_pairing_eq P hp u v
 38652  
 38653  theorem quantum_orbit_form_symmetric (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38654      FormSymmetric (quantumOrbitForm P hp) := by
 38655    rw [quantum_orbit_form_eq]
 38656    exact orbit_calibrated_symmetric _
 38657  
 38658  theorem quantum_orbit_form_positive (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38659      FormPositive (quantumOrbitForm P hp) := by
 38660    rw [quantum_orbit_form_eq]
 38661    exact orbit_calibrated_positive _ (quantum_orbit_asymmetry_ne_zero P hp)
 38662  
 38663  theorem quantum_orbit_form_nondegenerate (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38664      (u : OrbitPlane) (h : ∀ v, quantumOrbitForm P hp u v = 0) : u = 0 := by
 38665    by_contra hu
 38666    have hpos := quantum_orbit_form_positive P hp u hu
 38667    rw [h u] at hpos
 38668    exact (lt_irrefl 0) hpos
 38669  
 38670  theorem quantum_orbit_form_area (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38671      formArea (quantumOrbitForm P hp) orbitBasisX orbitBasisY = |2 * P.w 0 - 1| := by
 38672    rw [quantum_orbit_form_eq]
 38673    exact orbit_calibrated_area _
 38674  
 38675  theorem quantum_orbit_form_trace (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2) :
 38676      quantumOrbitForm P hp orbitBasisX orbitBasisX +
 38677        quantumOrbitForm P hp orbitBasisY orbitBasisY = 2 * |2 * P.w 0 - 1| := by
 38678    rw [quantum_orbit_form_eq]
 38679    exact orbit_selected_trace_in_orthonormal_pair _ _ _
 38680      (by norm_num [orbitDotForm, orbitBasisX])
 38681      (by norm_num [orbitDotForm, orbitBasisY])
 38682  
 38683  /-- The local modular action is identity here; only its imaginary pairing degenerates. -/
 38684  theorem quantum_orbit_pairing_tracial (P : SiteProfile) (hp : P.w 0 = 1 / 2)
 38685      (u v : OrbitPlane) : quantumOrbitPairing P u v = 0 := by
 38686    unfold quantumOrbitPairing
 38687    rw [quantum_horizontal_tracial_action P hp, quantum_horizontal_im_pairing]
 38688    simp [orbitSymplectic, hp]
 38689  
 38690  theorem quantum_orbit_directions_effective (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38691      (u : OrbitPlane) (hu : u ≠ 0) :
 38692      horizontalResponse P u ≠ horizontalResponse P 0 := by
 38693    intro h
 38694    exact hu (horizontal_response_injective P hp h)
 38695  
 38696  /-- Positive calibrated length is attached to distinguishable derivatives of state readings. -/
 38697  theorem quantum_orbit_effective_positive (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38698      (u : OrbitPlane) (hu : u ≠ 0) :
 38699      0 < quantumOrbitForm P hp u u ∧
 38700        horizontalResponse P u ≠ horizontalResponse P 0 :=
 38701    ⟨quantum_orbit_form_positive P hp u hu, quantum_orbit_directions_effective P hp u hu⟩
 38702  
 38703  theorem quantum_centralizer_imaginary_zero (P : SiteProfile)
 38704      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 38705      (hA : A ∈ omegaCentralizer P) (hAsa : IsSelfAdjoint A)
 38706      (hB : B ∈ theFactorObject P) (hBsa : IsSelfAdjoint B) :
 38707      (omegaState P (star A * B)).im = 0 := by
 38708    rw [hAsa.star_eq]
 38709    apply Complex.conj_eq_iff_im.mp
 38710    change star (omegaState P (A * B)) = omegaState P (A * B)
 38711    rw [← ChatgptAudit.Expectation047.omega_state_star, star_mul,
 38712      hBsa.star_eq, hAsa.star_eq]
 38713    exact (hA.2 B hB).symm
 38714  
 38715  /-- This is the density on the normalized Pauli pair, not the area of another screen. -/
 38716  theorem quantum_orbit_third_reference_area :
 38717      formArea (quantumOrbitForm ChatgptAudit.Thermal025.thirdThermalReference
 38718        (by norm_num [ChatgptAudit.Thermal025.thirdThermalReference]))
 38719        orbitBasisX orbitBasisY = 1 / 3 := by
 38720    rw [quantum_orbit_form_area]
 38721    norm_num [ChatgptAudit.Thermal025.thirdThermalReference]
 38722  
 38723  section Selection
 38724  
 38725  variable (P : SiteProfile) (hp : P.w 0 ≠ 1 / 2)
 38726  variable (F : (TowerHilbert P →L[ℂ] TowerHilbert P) →
 38727    (TowerHilbert P →L[ℂ] TowerHilbert P) → ℝ)
 38728  variable (b : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ)
 38729  variable (hrepr : ∀ u v, b u v = F (pauliHorizontal P u) (pauliHorizontal P v))
 38730  variable (hinv : ∀ u v,
 38731    F (adT (modularHorizon P (modularQuarterTurnTime P)) (pauliHorizontal P u))
 38732      (adT (modularHorizon P (modularQuarterTurnTime P)) (pauliHorizontal P v)) =
 38733    F (pauliHorizontal P u) (pauliHorizontal P v))
 38734  
 38735  include hp hrepr hinv
 38736  
 38737  /-- The invariance hypothesis mentions the actual horizon before passing to coordinates. -/
 38738  theorem quantum_candidate_quarter_invariant :
 38739      ∀ u v, b (orbitQuarterTurn u) (orbitQuarterTurn v) = b u v := by
 38740    intro u v
 38741    rw [hrepr, hrepr, ← quantum_horizontal_quarter_action P hp u,
 38742      ← quantum_horizontal_quarter_action P hp v]
 38743    exact hinv u v
 38744  
 38745  theorem quantum_candidate_isotropic (hsym : FormSymmetric b) :
 38746      b = b orbitBasisX orbitBasisX • orbitDotForm :=
 38747    orbit_quarter_invariant_form b hsym
 38748      (quantum_candidate_quarter_invariant P hp F b hrepr hinv)
 38749  
 38750  /-- Isotropy is relative to the real GNS pairing of the same tower state. -/
 38751  theorem quantum_candidate_gns_restriction (hsym : FormSymmetric b) (u v : OrbitPlane) :
 38752      F (pauliHorizontal P u) (pauliHorizontal P v) =
 38753        F (sitePauliX P 0) (sitePauliX P 0) *
 38754          (omegaState P (star (pauliHorizontal P u) * pauliHorizontal P v)).re := by
 38755    rw [quantum_horizontal_re_pairing]
 38756    have hc : b orbitBasisX orbitBasisX = F (sitePauliX P 0) (sitePauliX P 0) := by
 38757      simpa only [orbitBasisX, pauli_horizontal_basis_x] using hrepr orbitBasisX orbitBasisX
 38758    calc
 38759      F (pauliHorizontal P u) (pauliHorizontal P v) = b u v := (hrepr u v).symm
 38760      _ = (b orbitBasisX orbitBasisX • orbitDotForm) u v :=
 38761        congrArg (fun q : OrbitPlane →ₗ[ℝ] OrbitPlane →ₗ[ℝ] ℝ => q u v)
 38762          (quantum_candidate_isotropic P hp F b hrepr hinv hsym)
 38763      _ = F (sitePauliX P 0) (sitePauliX P 0) * orbitDotForm u v := by
 38764        change b orbitBasisX orbitBasisX * orbitDotForm u v = _
 38765        rw [hc]
 38766  
 38767  /-- Trace is measured on the existing GNS orthonormal Pauli pair. -/
 38768  theorem quantum_candidate_trace_one (hsym : FormSymmetric b)
 38769      (htrace : F (sitePauliX P 0) (sitePauliX P 0) +
 38770        F (sitePauliY P 0) (sitePauliY P 0) = 1) :
 38771      b = (1 / 2 : ℝ) • orbitDotForm := by
 38772    apply orbit_trace_one_selection b hsym
 38773      (quantum_candidate_quarter_invariant P hp F b hrepr hinv)
 38774    simpa only [hrepr, orbitBasisX, orbitBasisY,
 38775      pauli_horizontal_basis_x, pauli_horizontal_basis_y] using htrace
 38776  
 38777  theorem quantum_candidate_trace_one_area (hsym : FormSymmetric b)
 38778      (htrace : F (sitePauliX P 0) (sitePauliX P 0) +
 38779        F (sitePauliY P 0) (sitePauliY P 0) = 1) :
 38780      formArea b orbitBasisX orbitBasisY = 1 / 2 := by
 38781    rw [quantum_candidate_trace_one P hp F b hrepr hinv hsym htrace]
 38782    exact orbit_scalar_area (1 / 2) (by norm_num)
 38783  
 38784  end Selection
 38785  
 38786  #print axioms quantum_horizontal_re_pairing
 38787  #print axioms quantum_horizontal_im_pairing
 38788  #print axioms quantum_horizontal_quarter_action
 38789  #print axioms quantum_horizontal_oriented_action
 38790  #print axioms quantum_horizontal_tracial_action
 38791  #print axioms quantum_orbit_asymmetry_ne_zero
 38792  #print axioms quantumOrbitPairing
 38793  #print axioms quantum_orbit_pairing_eq
 38794  #print axioms quantumOrbitForm
 38795  #print axioms quantum_orbit_form_apply
 38796  #print axioms quantum_orbit_form_eq
 38797  #print axioms quantum_orbit_form_symmetric
 38798  #print axioms quantum_orbit_form_positive
 38799  #print axioms quantum_orbit_form_nondegenerate
 38800  #print axioms quantum_orbit_form_area
 38801  #print axioms quantum_orbit_form_trace
 38802  #print axioms quantum_orbit_pairing_tracial
 38803  #print axioms quantum_orbit_directions_effective
 38804  #print axioms quantum_orbit_effective_positive
 38805  #print axioms quantum_centralizer_imaginary_zero
 38806  #print axioms quantum_orbit_third_reference_area
 38807  #print axioms quantum_candidate_quarter_invariant
 38808  #print axioms quantum_candidate_isotropic
 38809  #print axioms quantum_candidate_gns_restriction
 38810  #print axioms quantum_candidate_trace_one
 38811  #print axioms quantum_candidate_trace_one_area
 38812  
 38813  end
 38814  end ChatgptAudit.Orbit052
 38815  ''',
 38816      "TGLExt/HorizonGNSImplementation.lean":
 38817  r'''-- ---------------------------------------------------------------------
 38818  -- PEDRA DA BANCADA CHATGPT — ENTREGA_053 (06-07/09/2026), transposta em 07/09/2026
 38819  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 38820  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 38821  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 38822  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 38823  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 38824  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 38825  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 38826  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 38827  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 38828  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 38829  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 38830  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 38831  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 38832  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 38833  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 38834  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 38835  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 38836  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 38837  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 38838  --     da area (9/10 vs 1377/1250 no 2o par).
 38839  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 38840  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 38841  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 38842  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 38843  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 38844  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 38845  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 38846  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 38847  -- ---------------------------------------------------------------------
 38848  import TGLExt.ExpectationContinuity
 38849  import Mathlib.Topology.Algebra.Module.Basic
 38850  
 38851  set_option autoImplicit false
 38852  set_option maxHeartbeats 1600000
 38853  
 38854  namespace ChatgptAudit.Covariant053
 38855  open TGLExt ChatgptAudit UniformSpace Filter
 38856  open scoped Topology
 38857  noncomputable section
 38858  
 38859  theorem horizon_ad_add (P : SiteProfile) (h : TowerHorizon P)
 38860      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 38861      adT h (A + B) = adT h A + adT h B := by
 38862    simp only [adT, mul_add, add_mul]
 38863  
 38864  theorem horizon_ad_smul (P : SiteProfile) (h : TowerHorizon P) (c : ℂ)
 38865      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 38866      adT h (c • A) = c • adT h A := by
 38867    simp only [adT, mul_smul_comm, smul_mul_assoc]
 38868  
 38869  theorem horizon_ad_one (P : SiteProfile) (h : TowerHorizon P) :
 38870      adT h (1 : TowerHilbert P →L[ℂ] TowerHilbert P) = 1 := by
 38871    simpa only [adT, mul_one] using h.unitary_right
 38872  
 38873  theorem horizon_gns_inner_factor (P : SiteProfile) (h : TowerHorizon P)
 38874      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 38875      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 38876      inner ℂ (adT h A (hOmega P)) (adT h B (hOmega P)) =
 38877        inner ℂ (A (hOmega P)) (B (hOmega P)) := by
 38878    have he := omega_adT h (mul_mem (star_mem hA) hB)
 38879    rw [adT_mul, adT_star, omega_product_inner, star_star,
 38880      omega_product_inner, star_star] at he
 38881    exact he
 38882  
 38883  theorem horizon_gns_norm_factor (P : SiteProfile) (h : TowerHorizon P)
 38884      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 38885      ‖adT h A (hOmega P)‖ = ‖A (hOmega P)‖ := by
 38886    have hs : ‖adT h A (hOmega P)‖ ^ 2 = ‖A (hOmega P)‖ ^ 2 := by
 38887      rw [norm_sq_eq_re_inner (𝕜 := ℂ), norm_sq_eq_re_inner (𝕜 := ℂ),
 38888        horizon_gns_inner_factor P h A A hA hA]
 38889    nlinarith [norm_nonneg (adT h A (hOmega P)), norm_nonneg (A (hOmega P))]
 38890  
 38891  theorem horizon_gns_dist_factor (P : SiteProfile) (h : TowerHorizon P)
 38892      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 38893      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 38894      dist (adT h A (hOmega P)) (adT h B (hOmega P)) =
 38895        dist (A (hOmega P)) (B (hOmega P)) := by
 38896    have hn := horizon_gns_norm_factor P h (A - B) (sub_mem hA hB)
 38897    simpa only [adT_sub, sub_apply, dist_eq_norm] using hn
 38898  
 38899  /-- The image of a local vector need not be local, so the codomain is the complete Hilbert space. -/
 38900  def horizonGNSPre (P : SiteProfile) (h : TowerHorizon P) :
 38901      TowerPre P → TowerHilbert P :=
 38902    Quotient.lift
 38903      (fun x : TowerPt => adT h (towerPi P x.2) (hOmega P))
 38904      (by
 38905        rintro x y ⟨K, hx, hy, heq⟩
 38906        have he : towerPi P x.2 = towerPi P y.2 := by
 38907          calc
 38908            towerPi P x.2 = towerPi P (tPush hx x.2) := (towerPi_compat hx x.2).symm
 38909            _ = towerPi P (tPush hy y.2) := congrArg (fun a => towerPi P a) heq
 38910            _ = towerPi P y.2 := towerPi_compat hy y.2
 38911        rw [he])
 38912  
 38913  theorem horizon_gns_pre_tof (P : SiteProfile) (h : TowerHorizon P)
 38914      (N : ℕ) (A : Matrix (chainIdx N) (chainIdx N) ℂ) :
 38915      horizonGNSPre P h (tof P N A) = adT h (towerPi P A) (hOmega P) := rfl
 38916  
 38917  theorem horizon_gns_pre_add (P : SiteProfile) (h : TowerHorizon P)
 38918      (x y : TowerPre P) :
 38919      horizonGNSPre P h (x + y) = horizonGNSPre P h x + horizonGNSPre P h y := by
 38920    obtain ⟨N, A, rfl⟩ := exists_tof x
 38921    obtain ⟨M, B, rfl⟩ := exists_tof y
 38922    rw [tof_add_hetero, horizon_gns_pre_tof, horizon_gns_pre_tof, horizon_gns_pre_tof,
 38923      towerPi_add, towerPi_compat, towerPi_compat, horizon_ad_add]
 38924    rfl
 38925  
 38926  theorem horizon_gns_pre_smul (P : SiteProfile) (h : TowerHorizon P)
 38927      (c : ℂ) (x : TowerPre P) :
 38928      horizonGNSPre P h (c • x) = c • horizonGNSPre P h x := by
 38929    obtain ⟨N, A, rfl⟩ := exists_tof x
 38930    rw [tof_smul, horizon_gns_pre_tof, horizon_gns_pre_tof,
 38931      towerPi_smul, horizon_ad_smul]
 38932    rfl
 38933  
 38934  def horizonGNSPreLinear (P : SiteProfile) (h : TowerHorizon P) :
 38935      TowerPre P →ₗ[ℂ] TowerHilbert P where
 38936    toFun := horizonGNSPre P h
 38937    map_add' := horizon_gns_pre_add P h
 38938    map_smul' := horizon_gns_pre_smul P h
 38939  
 38940  theorem horizon_gns_pre_norm (P : SiteProfile) (h : TowerHorizon P) (x : TowerPre P) :
 38941      ‖horizonGNSPre P h x‖ = ‖x‖ := by
 38942    obtain ⟨N, A, rfl⟩ := exists_tof x
 38943    rw [horizon_gns_pre_tof, horizon_gns_norm_factor P h _ (towerPi_mem_factor A),
 38944      towerPi_omega, Completion.norm_coe]
 38945  
 38946  theorem horizon_gns_pre_isometry (P : SiteProfile) (h : TowerHorizon P) :
 38947      Isometry (horizonGNSPre P h) := by
 38948    apply Isometry.of_dist_eq
 38949    intro x y
 38950    rw [dist_eq_norm, dist_eq_norm]
 38951    have hs := (horizonGNSPreLinear P h).map_sub x y
 38952    change horizonGNSPre P h (x - y) = horizonGNSPre P h x - horizonGNSPre P h y at hs
 38953    rw [← hs, horizon_gns_pre_norm]
 38954  
 38955  def horizonGNSMap (P : SiteProfile) (h : TowerHorizon P) :
 38956      TowerHilbert P → TowerHilbert P :=
 38957    Completion.extension (horizonGNSPre P h)
 38958  
 38959  theorem horizon_gns_map_continuous (P : SiteProfile) (h : TowerHorizon P) :
 38960      Continuous (horizonGNSMap P h) := Completion.continuous_extension
 38961  
 38962  theorem horizon_gns_map_coe (P : SiteProfile) (h : TowerHorizon P) (x : TowerPre P) :
 38963      horizonGNSMap P h (x : TowerHilbert P) = horizonGNSPre P h x :=
 38964    Completion.extension_coe (horizon_gns_pre_isometry P h).uniformContinuous x
 38965  
 38966  theorem horizon_gns_map_add (P : SiteProfile) (h : TowerHorizon P)
 38967      (x y : TowerHilbert P) :
 38968      horizonGNSMap P h (x + y) = horizonGNSMap P h x + horizonGNSMap P h y := by
 38969    refine Completion.induction_on₂ x y (isClosed_eq
 38970      ((horizon_gns_map_continuous P h).comp (continuous_fst.add continuous_snd))
 38971      (((horizon_gns_map_continuous P h).comp continuous_fst).add
 38972        ((horizon_gns_map_continuous P h).comp continuous_snd))) ?_
 38973    intro a b
 38974    rw [← Completion.coe_add, horizon_gns_map_coe, horizon_gns_pre_add,
 38975      horizon_gns_map_coe, horizon_gns_map_coe]
 38976  
 38977  theorem horizon_gns_map_smul (P : SiteProfile) (h : TowerHorizon P)
 38978      (c : ℂ) (x : TowerHilbert P) :
 38979      horizonGNSMap P h (c • x) = c • horizonGNSMap P h x := by
 38980    refine Completion.induction_on x (isClosed_eq
 38981      ((horizon_gns_map_continuous P h).comp (continuous_const.smul continuous_id))
 38982      (continuous_const.smul (horizon_gns_map_continuous P h))) ?_
 38983    intro a
 38984    rw [← Completion.coe_smul, horizon_gns_map_coe, horizon_gns_pre_smul, horizon_gns_map_coe]
 38985  
 38986  theorem horizon_gns_map_norm (P : SiteProfile) (h : TowerHorizon P) (x : TowerHilbert P) :
 38987      ‖horizonGNSMap P h x‖ = ‖x‖ := by
 38988    refine Completion.induction_on x (isClosed_eq
 38989      (continuous_norm.comp (horizon_gns_map_continuous P h)) continuous_norm) ?_
 38990    intro a
 38991    rw [horizon_gns_map_coe, horizon_gns_pre_norm, Completion.norm_coe]
 38992  
 38993  def horizonGNSIsometry (P : SiteProfile) (h : TowerHorizon P) :
 38994      TowerHilbert P →ₗᵢ[ℂ] TowerHilbert P where
 38995    toLinearMap :=
 38996      { toFun := horizonGNSMap P h
 38997        map_add' := horizon_gns_map_add P h
 38998        map_smul' := horizon_gns_map_smul P h }
 38999    norm_map' := horizon_gns_map_norm P h
 39000  
 39001  /-- Norm preservation of the state automorphism passes the local formula to every factor element. -/
 39002  theorem horizon_gns_map_apply_factor (P : SiteProfile) (h : TowerHorizon P)
 39003      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 39004      horizonGNSMap P h (A (hOmega P)) = adT h A (hOmega P) := by
 39005    have hl := (horizon_gns_map_continuous P h).continuousAt.tendsto.comp
 39006      (expectation_omega_limit (P := P) A)
 39007    have hlocal (N : ℕ) :
 39008        horizonGNSMap P h (towerExpectation P N A (hOmega P)) =
 39009          adT h (towerExpectation P N A) (hOmega P) := by
 39010      rw [towerExpectation, towerPi_omega, horizon_gns_map_coe, horizon_gns_pre_tof]
 39011    have hr : Tendsto (fun N => adT h (towerExpectation P N A) (hOmega P))
 39012        atTop (𝓝 (adT h A (hOmega P))) := by
 39013      have ht := expectation_omega_limit (P := P) A
 39014      rw [Metric.tendsto_nhds] at ht ⊢
 39015      intro ε hε
 39016      filter_upwards [ht ε hε] with N hN
 39017      rwa [horizon_gns_dist_factor P h _ A (expectation_mem_factor N A) hA]
 39018    simp only [Function.comp_def, hlocal] at hl
 39019    exact tendsto_nhds_unique hl hr
 39020  
 39021  theorem horizon_gns_map_inverse (P : SiteProfile) (h : TowerHorizon P)
 39022      (x : TowerHilbert P) :
 39023      horizonGNSMap P h.inv (horizonGNSMap P h x) = x := by
 39024    refine Completion.induction_on x (isClosed_eq
 39025      ((horizon_gns_map_continuous P h.inv).comp (horizon_gns_map_continuous P h))
 39026      continuous_id) ?_
 39027    intro a
 39028    obtain ⟨N, A, rfl⟩ := exists_tof a
 39029    rw [horizon_gns_map_coe, horizon_gns_pre_tof,
 39030      horizon_gns_map_apply_factor P h.inv _ (adT_mem h (towerPi_mem_factor A)),
 39031      adT_inv_eq, adTinv_adT, towerPi_omega]
 39032  
 39033  theorem horizon_gns_map_right_inverse (P : SiteProfile) (h : TowerHorizon P)
 39034      (x : TowerHilbert P) :
 39035      horizonGNSMap P h (horizonGNSMap P h.inv x) = x := by
 39036    refine Completion.induction_on x (isClosed_eq
 39037      ((horizon_gns_map_continuous P h).comp (horizon_gns_map_continuous P h.inv))
 39038      continuous_id) ?_
 39039    intro a
 39040    obtain ⟨N, A, rfl⟩ := exists_tof a
 39041    rw [horizon_gns_map_coe, horizon_gns_pre_tof,
 39042      horizon_gns_map_apply_factor P h _ (adT_mem h.inv (towerPi_mem_factor A)),
 39043      adT_inv_eq, adT_adTinv, towerPi_omega]
 39044  
 39045  def horizonGNSUnitary (P : SiteProfile) (h : TowerHorizon P) :
 39046      TowerHilbert P ≃ₗᵢ[ℂ] TowerHilbert P :=
 39047    { horizonGNSIsometry P h with
 39048      invFun := horizonGNSMap P h.inv
 39049      left_inv := horizon_gns_map_inverse P h
 39050      right_inv := horizon_gns_map_right_inverse P h }
 39051  
 39052  theorem horizon_gns_apply_factor (P : SiteProfile) (h : TowerHorizon P)
 39053      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 39054      horizonGNSUnitary P h (A (hOmega P)) = adT h A (hOmega P) :=
 39055    horizon_gns_map_apply_factor P h A hA
 39056  
 39057  theorem horizon_gns_symm_apply (P : SiteProfile) (h : TowerHorizon P)
 39058      (x : TowerHilbert P) :
 39059      (horizonGNSUnitary P h).symm x = horizonGNSUnitary P h.inv x := rfl
 39060  
 39061  theorem horizon_gns_omega (P : SiteProfile) (h : TowerHorizon P) :
 39062      horizonGNSUnitary P h (hOmega P) = hOmega P := by
 39063    have he := horizon_gns_apply_factor P h
 39064      (1 : TowerHilbert P →L[ℂ] TowerHilbert P) (one_mem (theFactorObject P))
 39065    simpa only [one_apply_eq_self, horizon_ad_one] using he
 39066  
 39067  theorem horizon_gns_inner (P : SiteProfile) (h : TowerHorizon P)
 39068      (x y : TowerHilbert P) :
 39069      inner ℂ (horizonGNSUnitary P h x) (horizonGNSUnitary P h y) = inner ℂ x y :=
 39070    (horizonGNSUnitary P h).inner_map_map x y
 39071  
 39072  def realStateGenerators (P : SiteProfile) : Set (TowerHilbert P) :=
 39073    {v | ∃ A : TowerHilbert P →L[ℂ] TowerHilbert P,
 39074      A ∈ theFactorObject P ∧ IsSelfAdjoint A ∧ v = A (hOmega P)}
 39075  
 39076  /-- The one shared real state subspace; no finite-level or abstract replacement is used. -/
 39077  def realStateSubspace (P : SiteProfile) : Submodule ℝ (TowerHilbert P) :=
 39078    (Submodule.span ℝ (realStateGenerators P)).topologicalClosure
 39079  
 39080  theorem real_state_generator_mem (P : SiteProfile)
 39081      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39082      (hA : A ∈ theFactorObject P) (hsa : IsSelfAdjoint A) :
 39083      A (hOmega P) ∈ realStateSubspace P :=
 39084    (Submodule.le_topologicalClosure _) (Submodule.subset_span ⟨A, hA, hsa, rfl⟩)
 39085  
 39086  theorem real_state_subspace_closed (P : SiteProfile) :
 39087      IsClosed (realStateSubspace P : Set (TowerHilbert P)) :=
 39088    Submodule.isClosed_topologicalClosure _
 39089  
 39090  instance instCompleteSpaceRealStateSubspace (P : SiteProfile) :
 39091      CompleteSpace (realStateSubspace P) :=
 39092    (real_state_subspace_closed P).completeSpace_coe
 39093  
 39094  theorem horizon_gns_real_mem (P : SiteProfile) (h : TowerHorizon P)
 39095      (x : TowerHilbert P) (hx : x ∈ realStateSubspace P) :
 39096      horizonGNSUnitary P h x ∈ realStateSubspace P := by
 39097    let L : TowerHilbert P →ₗ[ℝ] TowerHilbert P :=
 39098      (horizonGNSUnitary P h).toLinearEquiv.toLinearMap.restrictScalars ℝ
 39099    have hs : Submodule.span ℝ (realStateGenerators P) ≤
 39100        (realStateSubspace P).comap L := by
 39101      apply Submodule.span_le.mpr
 39102      rintro v ⟨A, hA, hsa, rfl⟩
 39103      change horizonGNSUnitary P h (A (hOmega P)) ∈ realStateSubspace P
 39104      rw [horizon_gns_apply_factor P h A hA]
 39105      apply real_state_generator_mem P _ (adT_mem h hA)
 39106      change star (adT h A) = adT h A
 39107      rw [← adT_star, hsa.star_eq]
 39108    have hc : IsClosed ((realStateSubspace P).comap L : Set (TowerHilbert P)) :=
 39109      (real_state_subspace_closed P).preimage (horizonGNSUnitary P h).continuous
 39110    exact Submodule.topologicalClosure_minimal _ hs hc hx
 39111  
 39112  theorem horizon_gns_real_image (P : SiteProfile) (h : TowerHorizon P) :
 39113      (horizonGNSUnitary P h) '' (realStateSubspace P : Set (TowerHilbert P)) =
 39114        (realStateSubspace P : Set (TowerHilbert P)) := by
 39115    apply Set.Subset.antisymm
 39116    · rintro y ⟨x, hx, rfl⟩
 39117      exact horizon_gns_real_mem P h x hx
 39118    · intro x hx
 39119      refine ⟨horizonGNSUnitary P h.inv x, horizon_gns_real_mem P h.inv x hx, ?_⟩
 39120      exact horizon_gns_map_right_inverse P h x
 39121  
 39122  /-- The same implementer restricted to the real closed state subspace. -/
 39123  def horizonGNSRealUnitary (P : SiteProfile) (h : TowerHorizon P) :
 39124      realStateSubspace P ≃ₗᵢ[ℝ] realStateSubspace P where
 39125    toFun x := ⟨horizonGNSUnitary P h x, horizon_gns_real_mem P h x x.property⟩
 39126    invFun x := ⟨horizonGNSUnitary P h.inv x, horizon_gns_real_mem P h.inv x x.property⟩
 39127    left_inv x := by
 39128      apply Subtype.ext
 39129      exact horizon_gns_map_inverse P h x
 39130    right_inv x := by
 39131      apply Subtype.ext
 39132      exact horizon_gns_map_right_inverse P h x
 39133    map_add' x y := by
 39134      apply Subtype.ext
 39135      exact map_add (horizonGNSUnitary P h) (x : TowerHilbert P) (y : TowerHilbert P)
 39136    map_smul' a x := by
 39137      apply Subtype.ext
 39138      exact ((horizonGNSUnitary P h).toLinearEquiv.toLinearMap.restrictScalars ℝ).map_smul a x
 39139    norm_map' x := (horizonGNSUnitary P h).norm_map x
 39140  
 39141  theorem horizon_gns_real_apply (P : SiteProfile) (h : TowerHorizon P)
 39142      (x : realStateSubspace P) :
 39143      (horizonGNSRealUnitary P h x : TowerHilbert P) =
 39144        horizonGNSUnitary P h (x : TowerHilbert P) := rfl
 39145  
 39146  #print axioms horizon_ad_add
 39147  #print axioms horizon_ad_smul
 39148  #print axioms horizon_ad_one
 39149  #print axioms horizon_gns_inner_factor
 39150  #print axioms horizon_gns_norm_factor
 39151  #print axioms horizon_gns_dist_factor
 39152  #print axioms horizonGNSPre
 39153  #print axioms horizon_gns_pre_tof
 39154  #print axioms horizon_gns_pre_add
 39155  #print axioms horizon_gns_pre_smul
 39156  #print axioms horizonGNSPreLinear
 39157  #print axioms horizon_gns_pre_norm
 39158  #print axioms horizon_gns_pre_isometry
 39159  #print axioms horizonGNSMap
 39160  #print axioms horizon_gns_map_continuous
 39161  #print axioms horizon_gns_map_coe
 39162  #print axioms horizon_gns_map_add
 39163  #print axioms horizon_gns_map_smul
 39164  #print axioms horizon_gns_map_norm
 39165  #print axioms horizonGNSIsometry
 39166  #print axioms horizon_gns_map_apply_factor
 39167  #print axioms horizon_gns_map_inverse
 39168  #print axioms horizon_gns_map_right_inverse
 39169  #print axioms horizonGNSUnitary
 39170  #print axioms horizon_gns_apply_factor
 39171  #print axioms horizon_gns_symm_apply
 39172  #print axioms horizon_gns_omega
 39173  #print axioms horizon_gns_inner
 39174  #print axioms realStateGenerators
 39175  #print axioms realStateSubspace
 39176  #print axioms real_state_generator_mem
 39177  #print axioms real_state_subspace_closed
 39178  #print axioms instCompleteSpaceRealStateSubspace
 39179  #print axioms horizon_gns_real_mem
 39180  #print axioms horizon_gns_real_image
 39181  #print axioms horizonGNSRealUnitary
 39182  #print axioms horizon_gns_real_apply
 39183  
 39184  end
 39185  end ChatgptAudit.Covariant053
 39186  ''',
 39187      "TGLExt/SymplecticPolarizer.lean":
 39188  r'''-- ---------------------------------------------------------------------
 39189  -- PEDRA DA BANCADA CHATGPT — ENTREGA_053 (06-07/09/2026), transposta em 07/09/2026
 39190  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 39191  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 39192  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 39193  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 39194  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 39195  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 39196  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 39197  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 39198  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 39199  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 39200  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 39201  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 39202  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 39203  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 39204  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 39205  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 39206  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 39207  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 39208  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 39209  --     da area (9/10 vs 1377/1250 no 2o par).
 39210  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 39211  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 39212  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 39213  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 39214  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 39215  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 39216  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 39217  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 39218  -- ---------------------------------------------------------------------
 39219  import Mathlib.Analysis.InnerProductSpace.Projection.Basic
 39220  import Mathlib.Analysis.InnerProductSpace.StandardSubspace
 39221  import Mathlib.Tactic
 39222  
 39223  set_option autoImplicit false
 39224  set_option maxHeartbeats 1200000
 39225  
 39226  namespace ChatgptAudit.Covariant053
 39227  
 39228  open ClosedSubmodule
 39229  
 39230  noncomputable section
 39231  
 39232  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 39233  variable (R : Submodule ℝ H) [CompleteSpace R]
 39234  
 39235  /-- The ambient real polarizer is the actual compression P_R (-i) P_R.
 39236  It is not a modular conjugation or a modular generator. -/
 39237  def symplecticPolarizer : H →L[ℝ] H :=
 39238    R.starProjection.comp
 39239      ((((-Complex.I) • ContinuousLinearMap.id ℂ H).restrictScalars ℝ).comp
 39240        R.starProjection)
 39241  
 39242  theorem polarizer_apply (x : H) :
 39243      symplecticPolarizer R x =
 39244        R.starProjection ((-Complex.I) • R.starProjection x) := rfl
 39245  
 39246  theorem polarizer_mem (x : H) : symplecticPolarizer R x ∈ R := by
 39247    rw [polarizer_apply]
 39248    exact R.starProjection_apply_mem _
 39249  
 39250  /-- On the ambient space the imaginary pairing is compressed in both variables. -/
 39251  theorem polarizer_pairing (x y : H) :
 39252      inner ℝ x (symplecticPolarizer R y) =
 39253        (inner ℂ (R.starProjection x) (R.starProjection y)).im := by
 39254    rw [polarizer_apply, ← R.inner_starProjection_left_eq_right,
 39255      ClosedSubmodule.inner_real_eq_re_inner, inner_smul_right]
 39256    simp [Complex.mul_re]
 39257  
 39258  theorem polarizer_duality {x y : H} (hx : x ∈ R) (hy : y ∈ R) :
 39259      (inner ℂ x (symplecticPolarizer R y)).re = (inner ℂ x y).im := by
 39260    rw [← ClosedSubmodule.inner_real_eq_re_inner, polarizer_pairing,
 39261      Submodule.starProjection_eq_self_iff.mpr hx,
 39262      Submodule.starProjection_eq_self_iff.mpr hy]
 39263  
 39264  theorem polarizer_norm_le (x : H) : ‖symplecticPolarizer R x‖ ≤ ‖x‖ := by
 39265    rw [polarizer_apply]
 39266    calc
 39267      ‖R.starProjection ((-Complex.I) • R.starProjection x)‖
 39268          ≤ ‖(-Complex.I) • R.starProjection x‖ := R.norm_starProjection_apply_le _
 39269      _ = ‖R.starProjection x‖ := by rw [norm_smul]; simp
 39270      _ ≤ ‖x‖ := R.norm_starProjection_apply_le _
 39271  
 39272  theorem polarizer_opNorm_le : ‖symplecticPolarizer R‖ ≤ 1 := by
 39273    apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
 39274    intro x
 39275    simpa only [one_mul] using polarizer_norm_le R x
 39276  
 39277  theorem polarizer_antisymmetric (x y : H) :
 39278      inner ℝ x (symplecticPolarizer R y) =
 39279        -inner ℝ (symplecticPolarizer R x) y := by
 39280    rw [real_inner_comm y (symplecticPolarizer R x),
 39281      polarizer_pairing, polarizer_pairing]
 39282    simpa only [RCLike.im_eq_complex_im] using
 39283      (inner_im_symm (𝕜 := ℂ) (R.starProjection x) (R.starProjection y))
 39284  
 39285  /-- Riesz uniqueness within the real subspace, with all domains explicit. -/
 39286  theorem polarizer_eq_of_pairing {y z : H} (hy : y ∈ R) (hz : z ∈ R)
 39287      (hp : ∀ x ∈ R, (inner ℂ x z).re = (inner ℂ x y).im) :
 39288      symplecticPolarizer R y = z := by
 39289    have hd : symplecticPolarizer R y - z ∈ R :=
 39290      R.sub_mem (polarizer_mem R y) hz
 39291    have hh : inner ℝ (symplecticPolarizer R y - z)
 39292        (symplecticPolarizer R y - z) = 0 := by
 39293      rw [inner_sub_right, ClosedSubmodule.inner_real_eq_re_inner, ClosedSubmodule.inner_real_eq_re_inner,
 39294        polarizer_duality R hd hy, hp _ hd, sub_self]
 39295    exact sub_eq_zero.mp (inner_self_eq_zero.mp hh)
 39296  
 39297  theorem polarizer_kernel_iff {y : H} (hy : y ∈ R) :
 39298      symplecticPolarizer R y = 0 ↔
 39299        ∀ x ∈ R, (inner ℂ x y).im = 0 := by
 39300    constructor
 39301    · intro h x hx
 39302      rw [← polarizer_duality R hx hy, h, inner_zero_right]
 39303      rfl
 39304    · intro h
 39305      apply polarizer_eq_of_pairing R hy R.zero_mem
 39306      intro x hx
 39307      simp only [inner_zero_right, Complex.zero_re, h x hx]
 39308  
 39309  /-- A quadratic family on the real ambient space. It can have a nontrivial radical. -/
 39310  def polarizerForm (epsilon : ℝ) (x y : H) : ℝ :=
 39311    inner ℝ (symplecticPolarizer R x) (symplecticPolarizer R y) +
 39312      epsilon * inner ℝ (symplecticPolarizer R (symplecticPolarizer R x))
 39313        (symplecticPolarizer R (symplecticPolarizer R y))
 39314  
 39315  theorem polarizer_form_re (epsilon : ℝ) (x y : H) :
 39316      polarizerForm R epsilon x y =
 39317        (inner ℂ (symplecticPolarizer R x) (symplecticPolarizer R y)).re +
 39318          epsilon * (inner ℂ (symplecticPolarizer R (symplecticPolarizer R x))
 39319            (symplecticPolarizer R (symplecticPolarizer R y))).re := by
 39320    simp only [polarizerForm, ClosedSubmodule.inner_real_eq_re_inner]
 39321  
 39322  /-- The bilinear bundle has the literal polarizer family as its evaluation. -/
 39323  def polarizerFormBilin (epsilon : ℝ) : H →ₗ[ℝ] H →ₗ[ℝ] ℝ where
 39324    toFun x :=
 39325      { toFun := polarizerForm R epsilon x
 39326        map_add' := by
 39327          intro y z
 39328          simp only [polarizerForm, map_add, inner_add_right]
 39329          ring
 39330        map_smul' := by
 39331          intro c y
 39332          change polarizerForm R epsilon x (c • y) = c * polarizerForm R epsilon x y
 39333          simp only [polarizerForm, map_smul, real_inner_smul_right]
 39334          ring }
 39335    map_add' := by
 39336      intro x y
 39337      ext z
 39338      change polarizerForm R epsilon (x+y) z =
 39339        polarizerForm R epsilon x z + polarizerForm R epsilon y z
 39340      simp only [polarizerForm, map_add, inner_add_left]
 39341      ring
 39342    map_smul' := by
 39343      intro c x
 39344      ext y
 39345      change polarizerForm R epsilon (c • x) y = c * polarizerForm R epsilon x y
 39346      simp only [polarizerForm, map_smul, real_inner_smul_left]
 39347      ring
 39348  
 39349  theorem polarizer_form_apply (epsilon : ℝ) (x y : H) :
 39350      polarizerFormBilin R epsilon x y = polarizerForm R epsilon x y := rfl
 39351  
 39352  theorem polarizer_form_symmetric (epsilon : ℝ) (x y : H) :
 39353      polarizerForm R epsilon x y = polarizerForm R epsilon y x := by
 39354    simp only [polarizerForm, real_inner_comm]
 39355  
 39356  theorem polarizer_form_diagonal (epsilon : ℝ) (x : H) :
 39357      polarizerForm R epsilon x x =
 39358        ‖symplecticPolarizer R x‖^2 +
 39359          epsilon * ‖symplecticPolarizer R (symplecticPolarizer R x)‖^2 := by
 39360    simp only [polarizerForm, real_inner_self_eq_norm_sq]
 39361  
 39362  theorem polarizer_form_nonneg (epsilon : ℝ) (he : 0 ≤ epsilon) (x : H) :
 39363      0 ≤ polarizerForm R epsilon x x := by
 39364    rw [polarizer_form_diagonal]
 39365    exact add_nonneg (sq_nonneg _) (mul_nonneg he (sq_nonneg _))
 39366  
 39367  theorem polarizer_form_zero_iff (epsilon : ℝ) (he : 0 ≤ epsilon) (x : H) :
 39368      polarizerForm R epsilon x x = 0 ↔ symplecticPolarizer R x = 0 := by
 39369    rw [polarizer_form_diagonal]
 39370    constructor
 39371    · intro h
 39372      have ht : 0 ≤ epsilon * ‖symplecticPolarizer R (symplecticPolarizer R x)‖^2 :=
 39373        mul_nonneg he (sq_nonneg _)
 39374      have hn : ‖symplecticPolarizer R x‖ = 0 := by nlinarith
 39375      exact norm_eq_zero.mp hn
 39376    · intro h
 39377      simp [h]
 39378  
 39379  /-- An ambient complex isometry preserving R also preserves its real projection. -/
 39380  theorem real_projection_covariant (W : H ≃ₗᵢ[ℂ] H)
 39381      (hWR : ∀ x : H, x ∈ R ↔ W x ∈ R) (x : H) :
 39382      R.starProjection (W x) = W (R.starProjection x) := by
 39383    apply Submodule.eq_starProjection_of_mem_of_inner_eq_zero
 39384      ((hWR _).mp (R.starProjection_apply_mem x))
 39385    intro y hy
 39386    have hy' : W.symm y ∈ R := (hWR _).mpr (by simpa only [W.apply_symm_apply] using hy)
 39387    calc
 39388      inner ℝ (W x - W (R.starProjection x)) y =
 39389          inner ℝ (W (x - R.starProjection x)) (W (W.symm y)) := by
 39390        rw [map_sub, W.apply_symm_apply]
 39391      _ = inner ℝ (x - R.starProjection x) (W.symm y) := by
 39392        simp only [ClosedSubmodule.inner_real_eq_re_inner, W.inner_map_map]
 39393      _ = 0 := Submodule.starProjection_inner_eq_zero x (W.symm y) hy'
 39394  
 39395  theorem polarizer_covariant (W : H ≃ₗᵢ[ℂ] H)
 39396      (hWR : ∀ x : H, x ∈ R ↔ W x ∈ R) (x : H) :
 39397      symplecticPolarizer R (W x) = W (symplecticPolarizer R x) := by
 39398    rw [polarizer_apply, real_projection_covariant R W hWR,
 39399      ← W.map_smul (-Complex.I) (R.starProjection x),
 39400      real_projection_covariant R W hWR]
 39401    rfl
 39402  
 39403  theorem polarizer_square_covariant (W : H ≃ₗᵢ[ℂ] H)
 39404      (hWR : ∀ x : H, x ∈ R ↔ W x ∈ R) (x : H) :
 39405      symplecticPolarizer R (symplecticPolarizer R (W x)) =
 39406        W (symplecticPolarizer R (symplecticPolarizer R x)) := by
 39407    rw [polarizer_covariant R W hWR, polarizer_covariant R W hWR]
 39408  
 39409  /-- Covariance requires a genuine complex isometry carrying R onto itself. -/
 39410  theorem polarizer_form_covariant (epsilon : ℝ) (W : H ≃ₗᵢ[ℂ] H)
 39411      (hWR : ∀ x : H, x ∈ R ↔ W x ∈ R) (x y : H) :
 39412      polarizerForm R epsilon (W x) (W y) = polarizerForm R epsilon x y := by
 39413    simp only [polarizerForm, polarizer_covariant R W hWR,
 39414      ClosedSubmodule.inner_real_eq_re_inner, W.inner_map_map]
 39415  
 39416  #print axioms symplecticPolarizer
 39417  #print axioms polarizer_apply
 39418  #print axioms polarizer_mem
 39419  #print axioms polarizer_pairing
 39420  #print axioms polarizer_duality
 39421  #print axioms polarizer_norm_le
 39422  #print axioms polarizer_opNorm_le
 39423  #print axioms polarizer_antisymmetric
 39424  #print axioms polarizer_eq_of_pairing
 39425  #print axioms polarizer_kernel_iff
 39426  #print axioms polarizerForm
 39427  #print axioms polarizer_form_re
 39428  #print axioms polarizerFormBilin
 39429  #print axioms polarizer_form_apply
 39430  #print axioms polarizer_form_symmetric
 39431  #print axioms polarizer_form_diagonal
 39432  #print axioms polarizer_form_nonneg
 39433  #print axioms polarizer_form_zero_iff
 39434  #print axioms real_projection_covariant
 39435  #print axioms polarizer_covariant
 39436  #print axioms polarizer_square_covariant
 39437  #print axioms polarizer_form_covariant
 39438  
 39439  end
 39440  end ChatgptAudit.Covariant053
 39441  ''',
 39442      "TGLExt/TowerStatePolarizer.lean":
 39443  r'''-- ---------------------------------------------------------------------
 39444  -- PEDRA DA BANCADA CHATGPT — ENTREGA_053 (06-07/09/2026), transposta em 07/09/2026
 39445  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 39446  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 39447  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 39448  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 39449  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 39450  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 39451  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 39452  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 39453  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 39454  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 39455  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 39456  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 39457  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 39458  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 39459  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 39460  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 39461  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 39462  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 39463  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 39464  --     da area (9/10 vs 1377/1250 no 2o par).
 39465  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 39466  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 39467  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 39468  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 39469  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 39470  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 39471  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 39472  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 39473  -- ---------------------------------------------------------------------
 39474  import TGLExt.HorizonGNSImplementation
 39475  import TGLExt.SymplecticPolarizer
 39476  import TGLExt.QuantumOrbitArea
 39477  
 39478  set_option autoImplicit false
 39479  set_option maxHeartbeats 1600000
 39480  
 39481  namespace ChatgptAudit.Covariant053
 39482  open TGLExt ChatgptAudit ChatgptAudit.Density033 ChatgptAudit.Expectation047
 39483    ChatgptAudit.Observable035 ChatgptAudit.Orbit052 ClosedSubmodule
 39484  noncomputable section
 39485  
 39486  /-- Real self-adjoint factor vectors separate the real closed state subspace. -/
 39487  theorem real_state_pairing_ext (P : SiteProfile) (u v : TowerHilbert P)
 39488      (hu : u ∈ realStateSubspace P) (hv : v ∈ realStateSubspace P)
 39489      (h : ∀ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 39490        B ∈ theFactorObject P → IsSelfAdjoint B →
 39491        (inner ℂ (B (hOmega P)) u).re = (inner ℂ (B (hOmega P)) v).re) :
 39492      u = v := by
 39493    let F : TowerHilbert P →L[ℝ] ℝ := innerSL ℝ (u-v)
 39494    have hs : Submodule.span ℝ (realStateGenerators P) ≤ F.ker := by
 39495      apply Submodule.span_le.mpr
 39496      rintro x ⟨B, hB, hsa, rfl⟩
 39497      change inner ℝ (u-v) (B (hOmega P)) = 0
 39498      rw [real_inner_comm, inner_sub_right,
 39499        ClosedSubmodule.inner_real_eq_re_inner, ClosedSubmodule.inner_real_eq_re_inner,
 39500        h B hB hsa, sub_self]
 39501    have hc : realStateSubspace P ≤ F.ker :=
 39502      Submodule.topologicalClosure_minimal _ hs F.isClosed_ker
 39503    have hz := hc ((realStateSubspace P).sub_mem hu hv)
 39504    change inner ℝ (u-v) (u-v) = 0 at hz
 39505    exact sub_eq_zero.mp (inner_self_eq_zero.mp hz)
 39506  
 39507  /-- The tower uses the previously constructed real compression, without a second operator. -/
 39508  def statePolarizer (P : SiteProfile) : TowerHilbert P →L[ℝ] TowerHilbert P :=
 39509    symplecticPolarizer (realStateSubspace P)
 39510  
 39511  theorem state_polarizer_pairing (P : SiteProfile)
 39512      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 39513      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A)
 39514      (hB : B ∈ theFactorObject P) (hBsa : IsSelfAdjoint B) :
 39515      (inner ℂ (A (hOmega P)) (statePolarizer P (B (hOmega P)))).re =
 39516        (omegaState P (star A * B)).im := by
 39517    rw [omega_product_inner, star_star]
 39518    exact polarizer_duality (realStateSubspace P)
 39519      (real_state_generator_mem P A hA hAsa) (real_state_generator_mem P B hB hBsa)
 39520  
 39521  theorem tower_polarizer_eq_of_pairing (P : SiteProfile)
 39522      (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 39523      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A)
 39524      (hC : C ∈ theFactorObject P) (hCsa : IsSelfAdjoint C)
 39525      (h : ∀ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 39526        B ∈ theFactorObject P → IsSelfAdjoint B →
 39527        (omegaState P (star B * C)).re = (omegaState P (star B * A)).im) :
 39528      statePolarizer P (A (hOmega P)) = C (hOmega P) := by
 39529    apply real_state_pairing_ext P _ _
 39530      (polarizer_mem (realStateSubspace P) _) (real_state_generator_mem P C hC hCsa)
 39531    intro B hB hBsa
 39532    change (inner ℂ (B (hOmega P)) (statePolarizer P (A (hOmega P)))).re =
 39533      (inner ℂ (B (hOmega P)) (C (hOmega P))).re
 39534    rw [state_polarizer_pairing P B A hB hBsa hA hAsa, ← h B hB hBsa,
 39535      omega_product_inner, star_star]
 39536  
 39537  /-- Testing both self-adjoint parts pays the full complex centralizer condition. -/
 39538  theorem state_centralizer_iff_imaginary (P : SiteProfile)
 39539      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39540      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39541      A ∈ omegaCentralizer P ↔
 39542        ∀ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 39543          B ∈ theFactorObject P → IsSelfAdjoint B → (omegaState P (B*A)).im = 0 := by
 39544    constructor
 39545    · intro hc B hB hBsa
 39546      have hz := quantum_centralizer_imaginary_zero P A B hc hAsa hB hBsa
 39547      rw [hAsa.star_eq, hc.2 B hB] at hz
 39548      exact hz
 39549    · intro ht
 39550      refine ⟨hA, ?_⟩
 39551      intro B hB
 39552      have hC : IsSelfAdjoint (B + star B) := by
 39553        change star (B + star B) = B + star B
 39554        simp only [star_add, star_star]
 39555        exact add_comm _ _
 39556      have hF : IsSelfAdjoint (Complex.I • (B - star B)) := by
 39557        change star (Complex.I • (B - star B)) = Complex.I • (B - star B)
 39558        simp only [star_smul, Complex.star_def, Complex.conj_I, star_sub, star_star]
 39559        rw [← neg_sub B (star B), smul_neg, neg_smul, neg_neg]
 39560      have hBm : star B ∈ theFactorObject P := star_mem hB
 39561      have hc := ht (B + star B) ((theFactorObject P).add_mem hB hBm) hC
 39562      have hf := ht (Complex.I • (B - star B))
 39563        ((theFactorObject P).toStarSubalgebra.smul_mem
 39564          ((theFactorObject P).sub_mem hB hBm) Complex.I) hF
 39565      have hconj : omegaState P (star B*A) = star (omegaState P (A*B)) := by
 39566        rw [← omega_state_star, star_mul, hAsa.star_eq]
 39567      simp only [add_mul, omega_state_add, hconj, Complex.add_im,
 39568        Complex.star_def, Complex.conj_im] at hc
 39569      simp only [smul_mul_assoc, sub_mul, omega_state_smul, omegaState_sub, hconj,
 39570        Complex.star_def, Complex.mul_im, Complex.I_re, Complex.I_im,
 39571        Complex.sub_re, Complex.conj_re, zero_mul, one_mul, zero_add] at hf
 39572      apply Complex.ext
 39573      · linarith
 39574      · linarith
 39575  
 39576  /-- The exact radical is the centralizer, including its converse. -/
 39577  theorem state_polarizer_zero_iff (P : SiteProfile)
 39578      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39579      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39580      statePolarizer P (A (hOmega P)) = 0 ↔ A ∈ omegaCentralizer P := by
 39581    rw [state_centralizer_iff_imaginary P A hA hAsa]
 39582    constructor
 39583    · intro hz B hB hBsa
 39584      have hp := state_polarizer_pairing P B A hB hBsa hA hAsa
 39585      rw [hz, inner_zero_right, hBsa.star_eq] at hp
 39586      exact hp.symm
 39587    · intro hz
 39588      apply real_state_pairing_ext P _ _
 39589        (polarizer_mem (realStateSubspace P) _) (realStateSubspace P).zero_mem
 39590      intro B hB hBsa
 39591      change (inner ℂ (B (hOmega P)) (statePolarizer P (A (hOmega P)))).re =
 39592        (inner ℂ (B (hOmega P)) 0).re
 39593      rw [state_polarizer_pairing P B A hB hBsa hA hAsa, hBsa.star_eq,
 39594        hz B hB hBsa, inner_zero_right]
 39595      rfl
 39596  
 39597  def stateVectorReal (P : SiteProfile) :
 39598      (TowerHilbert P →L[ℂ] TowerHilbert P) →ₗ[ℝ] TowerHilbert P where
 39599    toFun A := A (hOmega P)
 39600    map_add' _ _ := rfl
 39601    map_smul' _ _ := rfl
 39602  
 39603  /-- A global real bilinear form on bounded generators, prior to taking the radical quotient. -/
 39604  def stateCovariantBilinear (P : SiteProfile) (epsilon : ℝ) :
 39605      (TowerHilbert P →L[ℂ] TowerHilbert P) →ₗ[ℝ]
 39606        (TowerHilbert P →L[ℂ] TowerHilbert P) →ₗ[ℝ] ℝ where
 39607    toFun A := (polarizerFormBilin (realStateSubspace P) epsilon
 39608      (stateVectorReal P A)).comp (stateVectorReal P)
 39609    map_add' A B := by
 39610      ext C
 39611      exact (polarizerFormBilin (realStateSubspace P) epsilon).map_add
 39612        (stateVectorReal P A) (stateVectorReal P B) |> congrArg (fun L => L (stateVectorReal P C))
 39613    map_smul' c A := by
 39614      ext B
 39615      exact (polarizerFormBilin (realStateSubspace P) epsilon).map_smul c
 39616        (stateVectorReal P A) |> congrArg (fun L => L (stateVectorReal P B))
 39617  
 39618  theorem state_covariant_apply (P : SiteProfile) (epsilon : ℝ)
 39619      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 39620      stateCovariantBilinear P epsilon A B =
 39621        (inner ℂ (statePolarizer P (A (hOmega P)))
 39622          (statePolarizer P (B (hOmega P)))).re +
 39623        epsilon * (inner ℂ (statePolarizer P (statePolarizer P (A (hOmega P))))
 39624          (statePolarizer P (statePolarizer P (B (hOmega P))))).re :=
 39625    polarizer_form_re (realStateSubspace P) epsilon _ _
 39626  
 39627  theorem state_covariant_symmetric (P : SiteProfile) (epsilon : ℝ)
 39628      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 39629      stateCovariantBilinear P epsilon A B = stateCovariantBilinear P epsilon B A :=
 39630    polarizer_form_symmetric (realStateSubspace P) epsilon _ _
 39631  
 39632  theorem state_covariant_nonneg (P : SiteProfile) (epsilon : ℝ) (he : 0 ≤ epsilon)
 39633      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 39634      0 ≤ stateCovariantBilinear P epsilon A A :=
 39635    polarizer_form_nonneg (realStateSubspace P) epsilon he _
 39636  
 39637  theorem state_covariant_kernel (P : SiteProfile) (epsilon : ℝ) (he : 0 ≤ epsilon)
 39638      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39639      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39640      stateCovariantBilinear P epsilon A A = 0 ↔ A ∈ omegaCentralizer P :=
 39641    (polarizer_form_zero_iff (realStateSubspace P) epsilon he _).trans
 39642      (state_polarizer_zero_iff P A hA hAsa)
 39643  
 39644  theorem state_covariant_positive_iff (P : SiteProfile) (epsilon : ℝ) (he : 0 ≤ epsilon)
 39645      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39646      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39647      0 < stateCovariantBilinear P epsilon A A ↔ A ∉ omegaCentralizer P := by
 39648    have hn := state_covariant_nonneg P epsilon he A
 39649    have hk := state_covariant_kernel P epsilon he A hA hAsa
 39650    constructor
 39651    · intro hp hc
 39652      rw [hk.mpr hc] at hp
 39653      exact (lt_irrefl 0) hp
 39654    · intro hc
 39655      exact lt_of_le_of_ne hn (Ne.symm (mt hk.mp hc))
 39656  
 39657  theorem horizon_gns_real_iff (P : SiteProfile) (h : TowerHorizon P) (x : TowerHilbert P) :
 39658      x ∈ realStateSubspace P ↔ horizonGNSUnitary P h x ∈ realStateSubspace P := by
 39659    constructor
 39660    · exact horizon_gns_real_mem P h x
 39661    · intro hx
 39662      have hr := horizon_gns_real_mem P h.inv (horizonGNSUnitary P h x) hx
 39663      simpa only [← horizon_gns_symm_apply, LinearIsometryEquiv.symm_apply_apply] using hr
 39664  
 39665  theorem state_polarizer_covariant (P : SiteProfile) (h : TowerHorizon P)
 39666      (x : TowerHilbert P) :
 39667      statePolarizer P (horizonGNSUnitary P h x) =
 39668        horizonGNSUnitary P h (statePolarizer P x) :=
 39669    polarizer_covariant (realStateSubspace P) (horizonGNSUnitary P h)
 39670      (horizon_gns_real_iff P h) x
 39671  
 39672  /-- Covariance holds for every specified horizon and every bounded factor generator. -/
 39673  theorem state_covariant_factor_invariant (P : SiteProfile) (epsilon : ℝ) (h : TowerHorizon P)
 39674      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 39675      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 39676      stateCovariantBilinear P epsilon (adT h A) (adT h B) =
 39677        stateCovariantBilinear P epsilon A B := by
 39678    have hf := polarizer_form_covariant (realStateSubspace P) epsilon
 39679      (horizonGNSUnitary P h) (horizon_gns_real_iff P h) (A (hOmega P)) (B (hOmega P))
 39680    rw [horizon_gns_apply_factor P h A hA, horizon_gns_apply_factor P h B hB] at hf
 39681    exact hf
 39682  
 39683  theorem state_covariant_invariant (P : SiteProfile) (epsilon : ℝ) (h : TowerHorizon P)
 39684      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 39685      (hA : A ∈ theFactorObject P) (_hAsa : IsSelfAdjoint A)
 39686      (hB : B ∈ theFactorObject P) (_hBsa : IsSelfAdjoint B) :
 39687      stateCovariantBilinear P epsilon (adT h A) (adT h B) =
 39688        stateCovariantBilinear P epsilon A B :=
 39689    state_covariant_factor_invariant P epsilon h A B hA hB
 39690  
 39691  /-- Centralizing additions do not change the form; this pays descent in the first slot. -/
 39692  theorem state_covariant_add_centralizer (P : SiteProfile) (epsilon : ℝ)
 39693      (A B C : TowerHilbert P →L[ℂ] TowerHilbert P)
 39694      (hC : C ∈ omegaCentralizer P) (hCsa : IsSelfAdjoint C) :
 39695      stateCovariantBilinear P epsilon (A+C) B = stateCovariantBilinear P epsilon A B := by
 39696    have hz := (state_polarizer_zero_iff P C hC.1 hCsa).mpr hC
 39697    rw [state_covariant_apply, state_covariant_apply]
 39698    simp only [_root_.add_apply, map_add, hz, add_zero]
 39699  
 39700  theorem state_covariant_add_centralizer_right (P : SiteProfile) (epsilon : ℝ)
 39701      (A B C : TowerHilbert P →L[ℂ] TowerHilbert P)
 39702      (hC : C ∈ omegaCentralizer P) (hCsa : IsSelfAdjoint C) :
 39703      stateCovariantBilinear P epsilon A (B+C) = stateCovariantBilinear P epsilon A B := by
 39704    rw [state_covariant_symmetric P epsilon A (B+C),
 39705      state_covariant_add_centralizer P epsilon B A C hC hCsa,
 39706      state_covariant_symmetric P epsilon B A]
 39707  
 39708  /-- The response is the actual derivative of real state readings under bounded unitary motion. -/
 39709  def realStateResponse (P : SiteProfile)
 39710      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) : ℝ :=
 39711    deriv (fun t : ℝ => (omegaState P (unitaryConjugation P A B t)).re) 0
 39712  
 39713  theorem state_reading_real_hasDerivAt (P : SiteProfile)
 39714      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 39715      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B) :
 39716      HasDerivAt (fun t : ℝ => (omegaState P (unitaryConjugation P A B t)).re)
 39717        (-2 * (omegaState P (B * A)).im) 0 := by
 39718    have hs : omegaState P (A * B) = star (omegaState P (B * A)) := by
 39719      simpa only [star_mul, hA.star_eq, hB.star_eq] using
 39720        omega_state_star P (B * A)
 39721    have hc : (Complex.I * omegaState P (B * A - A * B)).re =
 39722        -2 * (omegaState P (B * A)).im := by
 39723      rw [omegaState_sub, hs]
 39724      simp only [Complex.mul_re, Complex.I_re, Complex.I_im,
 39725        Complex.sub_im, Complex.star_def, Complex.conj_im,
 39726        zero_mul, one_mul, zero_sub]
 39727      ring
 39728    have hd := unitary_expectation_derivative_zero P A B hA
 39729    have hr : HasDerivAt (fun t : ℝ =>
 39730        (omegaState P (unitaryConjugation P A B t)).re)
 39731        (Complex.I * omegaState P (B * A - A * B)).re 0 := by
 39732      convert (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd) using 1
 39733      all_goals rfl
 39734    rwa [hc] at hr
 39735  
 39736  theorem state_response_formula (P : SiteProfile)
````
