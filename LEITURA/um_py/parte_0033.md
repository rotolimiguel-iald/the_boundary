<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 33 de 484 · reading edition, part 33 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 39.737 a 41.056 do um.py; bytes [2356792, 2427521) da fonte (o original exato desta faixa: `curl -L -r 2356792-2427520 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0032.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0034.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0033.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 39737      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 39738      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B) :
 39739      realStateResponse P A B = -2 * (omegaState P (B*A)).im :=
 39740    (state_reading_real_hasDerivAt P A B hA hB).deriv
 39741  
 39742  theorem state_response_kernel (P : SiteProfile)
 39743      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39744      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39745      (∀ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 39746        B ∈ theFactorObject P → IsSelfAdjoint B → realStateResponse P A B = 0) ↔
 39747        A ∈ omegaCentralizer P := by
 39748    rw [state_centralizer_iff_imaginary P A hA hAsa]
 39749    constructor
 39750    · intro hr B hB hBsa
 39751      have hz := hr B hB hBsa
 39752      rw [state_response_formula P A B hAsa hBsa] at hz
 39753      linarith
 39754    · intro hr B hB hBsa
 39755      rw [state_response_formula P A B hAsa hBsa, hr B hB hBsa, mul_zero]
 39756  
 39757  theorem state_covariant_response_kernel (P : SiteProfile) (epsilon : ℝ) (he : 0 ≤ epsilon)
 39758      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 39759      (hA : A ∈ theFactorObject P) (hAsa : IsSelfAdjoint A) :
 39760      stateCovariantBilinear P epsilon A A = 0 ↔
 39761        ∀ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 39762          B ∈ theFactorObject P → IsSelfAdjoint B → realStateResponse P A B = 0 :=
 39763    (state_covariant_kernel P epsilon he A hA hAsa).trans
 39764      (state_response_kernel P A hA hAsa).symm
 39765  
 39766  #print axioms real_state_pairing_ext
 39767  #print axioms statePolarizer
 39768  #print axioms state_polarizer_pairing
 39769  #print axioms tower_polarizer_eq_of_pairing
 39770  #print axioms state_centralizer_iff_imaginary
 39771  #print axioms state_polarizer_zero_iff
 39772  #print axioms stateVectorReal
 39773  #print axioms stateCovariantBilinear
 39774  #print axioms state_covariant_apply
 39775  #print axioms state_covariant_symmetric
 39776  #print axioms state_covariant_nonneg
 39777  #print axioms state_covariant_kernel
 39778  #print axioms state_covariant_positive_iff
 39779  #print axioms horizon_gns_real_iff
 39780  #print axioms state_polarizer_covariant
 39781  #print axioms state_covariant_factor_invariant
 39782  #print axioms state_covariant_invariant
 39783  #print axioms state_covariant_add_centralizer
 39784  #print axioms state_covariant_add_centralizer_right
 39785  #print axioms realStateResponse
 39786  #print axioms state_reading_real_hasDerivAt
 39787  #print axioms state_response_formula
 39788  #print axioms state_response_kernel
 39789  #print axioms state_covariant_response_kernel
 39790  
 39791  end
 39792  end ChatgptAudit.Covariant053
 39793  ''',
 39794      "TGLExt/LocalPolarizerWitness.lean":
 39795  r'''-- ---------------------------------------------------------------------
 39796  -- PEDRA DA BANCADA CHATGPT — ENTREGA_053 (06-07/09/2026), transposta em 07/09/2026
 39797  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 39798  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 39799  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 39800  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 39801  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 39802  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 39803  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 39804  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 39805  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 39806  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 39807  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 39808  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 39809  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 39810  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 39811  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 39812  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 39813  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 39814  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 39815  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 39816  --     da area (9/10 vs 1377/1250 no 2o par).
 39817  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 39818  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 39819  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 39820  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 39821  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 39822  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 39823  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 39824  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 39825  -- ---------------------------------------------------------------------
 39826  import TGLExt.TowerStatePolarizer
 39827  import TGLExt.LocalHorizontalPauli
 39828  import TGLExt.HorizontalAreaSelection
 39829  
 39830  set_option autoImplicit false
 39831  set_option maxHeartbeats 2400000
 39832  
 39833  namespace ChatgptAudit.Covariant053
 39834  open Matrix TGLExt ChatgptAudit ChatgptAudit.Thermal025
 39835    ChatgptAudit.Observable035 ChatgptAudit.Orbit052 ChatgptAudit.Aperiodic046 ChatgptAudit.Density033
 39836  noncomputable section
 39837  
 39838  /-- The local representative of the real state polarizer. -/
 39839  def localPolarizerMatrix (P : SiteProfile) (N : ℕ)
 39840      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 39841    fun i j => Complex.I * (((towerW P N i - towerW P N j) /
 39842      (towerW P N i + towerW P N j) : ℝ) : ℂ) * a i j
 39843  
 39844  theorem local_polarizer_hermitian (P : SiteProfile) (N : ℕ)
 39845      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 39846      (localPolarizerMatrix P N a).IsHermitian := by
 39847    ext i j
 39848    have hij : star (a j i) = a i j := congrFun (congrFun ha i) j
 39849    have hr : (towerW P N j - towerW P N i) / (towerW P N j + towerW P N i) =
 39850        -((towerW P N i - towerW P N j) / (towerW P N i + towerW P N j)) := by
 39851      rw [add_comm (towerW P N j) (towerW P N i)]
 39852      ring
 39853    change star (Complex.I * (((towerW P N j - towerW P N i) /
 39854        (towerW P N j + towerW P N i) : ℝ) : ℂ) * a j i) = _
 39855    simp only [star_mul, Complex.star_def, Complex.conj_I, Complex.conj_ofReal]
 39856    change star (a j i) * (_ * -Complex.I) = _
 39857    rw [hij, hr]
 39858    simp only [localPolarizerMatrix, Complex.ofReal_neg]
 39859    ring
 39860  
 39861  theorem local_polarizer_sylvester (P : SiteProfile) (N : ℕ)
 39862      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39863      (diagonal fun i => (towerW P N i : ℂ)) * localPolarizerMatrix P N a +
 39864        localPolarizerMatrix P N a * (diagonal fun i => (towerW P N i : ℂ)) =
 39865      Complex.I • ((diagonal fun i => (towerW P N i : ℂ)) * a -
 39866        a * (diagonal fun i => (towerW P N i : ℂ))) := by
 39867    ext i j
 39868    have hd : ((towerW P N i + towerW P N j : ℝ) : ℂ) ≠ 0 :=
 39869      Complex.ofReal_ne_zero.mpr (ne_of_gt (add_pos (towerW_pos P N i) (towerW_pos P N j)))
 39870    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.diagonal_mul,
 39871      Matrix.mul_diagonal, localPolarizerMatrix, smul_eq_mul]
 39872    push_cast at hd ⊢
 39873    field_simp [hd]
 39874  
 39875  theorem local_state_star (P : SiteProfile) (N : ℕ)
 39876      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39877      star (tState P N a) = tState P N aᴴ := by
 39878    have hd : (diagonal fun i => (towerW P N i : ℂ))ᴴ =
 39879        diagonal fun i => (towerW P N i : ℂ) := by
 39880      ext i j
 39881      by_cases h : i = j
 39882      · subst j
 39883        simp [Matrix.diagonal]
 39884      · simp [Matrix.diagonal, h, Ne.symm h]
 39885    rw [tState_eq_trace, ← Matrix.trace_conjTranspose]
 39886    rw [Matrix.conjTranspose_mul, hd, Matrix.trace_mul_comm, tState_eq_trace]
 39887  
 39888  theorem local_polarizer_pairing (P : SiteProfile) (N : ℕ)
 39889      (a x : Matrix (chainIdx N) (chainIdx N) ℂ)
 39890      (ha : a.IsHermitian) (hx : x.IsHermitian) :
 39891      (tState P N (x * localPolarizerMatrix P N a)).re = (tState P N (x * a)).im := by
 39892    let rho : Matrix (chainIdx N) (chainIdx N) ℂ := diagonal fun i => (towerW P N i : ℂ)
 39893    have hl (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39894        (x * (rho * b)).trace = tState P N (b * x) := by
 39895      rw [Matrix.trace_mul_comm x (rho * b), Matrix.mul_assoc, tState_eq_trace]
 39896    have hr (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39897        (x * (b * rho)).trace = tState P N (x * b) := by
 39898      rw [← Matrix.mul_assoc, Matrix.trace_mul_comm (x * b) rho, tState_eq_trace]
 39899    have h := congrArg (fun z : Matrix (chainIdx N) (chainIdx N) ℂ => (x * z).trace)
 39900      (local_polarizer_sylvester P N a)
 39901    change (x * (rho * localPolarizerMatrix P N a + localPolarizerMatrix P N a * rho)).trace =
 39902      (x * (Complex.I • (rho * a - a * rho))).trace at h
 39903    simp only [Matrix.mul_add, Matrix.mul_sub, Matrix.mul_smul, Matrix.trace_add,
 39904      Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] at h
 39905    rw [hl, hr, hl, hr] at h
 39906    have hc (b : Matrix (chainIdx N) (chainIdx N) ℂ) (hb : b.IsHermitian) :
 39907        tState P N (b * x) = star (tState P N (x * b)) := by
 39908      rw [local_state_star, Matrix.conjTranspose_mul, hb, hx]
 39909    rw [hc _ (local_polarizer_hermitian P N a ha), hc _ ha] at h
 39910    have he := congrArg Complex.re h
 39911    simp only [Complex.add_re, Complex.mul_re, Complex.I_re, Complex.I_im, zero_mul,
 39912      one_mul, zero_sub, Complex.sub_im, Complex.star_def, Complex.conj_re,
 39913      Complex.conj_im] at he
 39914    linarith
 39915  
 39916  theorem tower_local_selfadjoint (P : SiteProfile) (N : ℕ)
 39917      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 39918      IsSelfAdjoint (towerPi P a) := by
 39919    change star (towerPi P a) = towerPi P a
 39920    rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, ha]
 39921  
 39922  /-- Equality with the global operator is tested against every self-adjoint factor element. -/
 39923  theorem state_polarizer_local (P : SiteProfile) (N : ℕ)
 39924      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 39925      statePolarizer P (towerPi P a (hOmega P)) =
 39926        towerPi P (localPolarizerMatrix P N a) (hOmega P) := by
 39927    apply tower_polarizer_eq_of_pairing P (towerPi P a)
 39928      (towerPi P (localPolarizerMatrix P N a))
 39929      (towerPi_mem_factor a) (tower_local_selfadjoint P N a ha)
 39930      (towerPi_mem_factor _) (tower_local_selfadjoint P N _ (local_polarizer_hermitian P N a ha))
 39931    intro B hB hBsa
 39932    rw [hBsa.star_eq, state_local_right, state_local_right]
 39933    exact local_polarizer_pairing P N a (expectationMatrix P N B) ha
 39934      (expectationMatrix_hermitian N B hB hBsa)
 39935    all_goals assumption
 39936  
 39937  theorem local_operator_pairing (P : SiteProfile) (N : ℕ)
 39938      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39939      inner ℂ (towerPi P a (hOmega P)) (towerPi P b (hOmega P)) =
 39940        tState P N (aᴴ * b) := by
 39941    have he := omega_product_inner (P := P) (star (towerPi P a)) (towerPi P b)
 39942    rw [star_star] at he
 39943    rw [← he, ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, ← towerPi_mul, omegaState_pi]
 39944  
 39945  /-- The second test is the raw 00-to-11 flip, with GNS square norm 5/9. -/
 39946  def doubleFlipXMatrix : Matrix (chainIdx 1) (chainIdx 1) ℂ :=
 39947    Matrix.single (0, 0) (1, 1) 1 + Matrix.single (1, 1) (0, 0) 1
 39948  
 39949  def doubleFlipYMatrix : Matrix (chainIdx 1) (chainIdx 1) ℂ :=
 39950    (-Complex.I) • Matrix.single (0, 0) (1, 1) 1 +
 39951      Complex.I • Matrix.single (1, 1) (0, 0) 1
 39952  
 39953  def doubleFlipX : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 39954    towerPi thirdThermalReference doubleFlipXMatrix
 39955  
 39956  def doubleFlipY : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 39957    towerPi thirdThermalReference doubleFlipYMatrix
 39958  
 39959  theorem double_flip_x_hermitian : doubleFlipXMatrix.IsHermitian := by
 39960    ext ⟨i, j⟩ ⟨k, l⟩
 39961    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 39962      norm_num [doubleFlipXMatrix, Matrix.single_apply, Matrix.conjTranspose_apply]
 39963  
 39964  theorem double_flip_y_hermitian : doubleFlipYMatrix.IsHermitian := by
 39965    ext ⟨i, j⟩ ⟨k, l⟩
 39966    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 39967      norm_num [doubleFlipYMatrix, Matrix.single_apply, Matrix.conjTranspose_apply,
 39968        Complex.star_def]
 39969  
 39970  theorem double_flip_x_mem_factor : doubleFlipX ∈ theFactorObject thirdThermalReference :=
 39971    towerPi_mem_factor doubleFlipXMatrix
 39972  
 39973  theorem double_flip_y_mem_factor : doubleFlipY ∈ theFactorObject thirdThermalReference :=
 39974    towerPi_mem_factor doubleFlipYMatrix
 39975  
 39976  theorem double_flip_x_selfadjoint : IsSelfAdjoint doubleFlipX :=
 39977    tower_local_selfadjoint _ _ _ double_flip_x_hermitian
 39978  
 39979  theorem double_flip_y_selfadjoint : IsSelfAdjoint doubleFlipY :=
 39980    tower_local_selfadjoint _ _ _ double_flip_y_hermitian
 39981  
 39982  theorem local_real_smul_action (P : SiteProfile) (N : ℕ) (c : ℝ)
 39983      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 39984      towerPi P ((c : ℂ) • a) (hOmega P) = c • towerPi P a (hOmega P) := by
 39985    change ((towerPiLinear P N) ((c : ℂ) • a)) (hOmega P) = _
 39986    rw [map_smul]
 39987    rfl
 39988  
 39989  theorem first_pauli_polarizer_x :
 39990      statePolarizer thirdThermalReference (sitePauliX thirdThermalReference 0 (hOmega _)) =
 39991        (1 / 3 : ℝ) • sitePauliY thirdThermalReference 0 (hOmega _) := by
 39992    change statePolarizer thirdThermalReference
 39993      (towerPi thirdThermalReference (N := 0) pauliXMatrix (hOmega _)) = _
 39994    rw [state_polarizer_local thirdThermalReference 0 pauliXMatrix pauli_x_conjTranspose]
 39995    have hm : localPolarizerMatrix thirdThermalReference 0 pauliXMatrix =
 39996        ((1 / 3 : ℝ) : ℂ) • pauliYMatrix := by
 39997      ext i j
 39998      fin_cases i <;> fin_cases j <;>
 39999        norm_num [localPolarizerMatrix, towerW, siteW, thirdThermalReference,
 40000          pauliXMatrix, pauliYMatrix, Complex.ext_iff, Complex.mul_re, Complex.mul_im]
 40001    rw [hm]
 40002    exact local_real_smul_action thirdThermalReference 0 (1 / 3) pauliYMatrix
 40003  
 40004  theorem first_pauli_polarizer_y :
 40005      statePolarizer thirdThermalReference (sitePauliY thirdThermalReference 0 (hOmega _)) =
 40006        (-1 / 3 : ℝ) • sitePauliX thirdThermalReference 0 (hOmega _) := by
 40007    change statePolarizer thirdThermalReference
 40008      (towerPi thirdThermalReference (N := 0) pauliYMatrix (hOmega _)) = _
 40009    rw [state_polarizer_local thirdThermalReference 0 pauliYMatrix pauli_y_conjTranspose]
 40010    have hm : localPolarizerMatrix thirdThermalReference 0 pauliYMatrix =
 40011        ((-1 / 3 : ℝ) : ℂ) • pauliXMatrix := by
 40012      ext i j
 40013      fin_cases i <;> fin_cases j <;>
 40014        norm_num [localPolarizerMatrix, towerW, siteW, thirdThermalReference,
 40015          pauliXMatrix, pauliYMatrix, Complex.ext_iff, Complex.mul_re, Complex.mul_im]
 40016    rw [hm]
 40017    exact local_real_smul_action thirdThermalReference 0 (-1 / 3) pauliXMatrix
 40018  
 40019  theorem double_flip_polarizer_x :
 40020      statePolarizer thirdThermalReference (doubleFlipX (hOmega _)) =
 40021        (3 / 5 : ℝ) • doubleFlipY (hOmega _) := by
 40022    rw [doubleFlipX, state_polarizer_local _ _ _ double_flip_x_hermitian]
 40023    have hm : localPolarizerMatrix thirdThermalReference 1 doubleFlipXMatrix =
 40024        ((3 / 5 : ℝ) : ℂ) • doubleFlipYMatrix := by
 40025      ext ⟨i, j⟩ ⟨k, l⟩
 40026      fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 40027        norm_num [localPolarizerMatrix, towerW, siteW, thirdThermalReference,
 40028          doubleFlipXMatrix, doubleFlipYMatrix, Matrix.single_apply,
 40029          Complex.ext_iff, Complex.mul_re, Complex.mul_im]
 40030    rw [hm]
 40031    exact local_real_smul_action thirdThermalReference 1 (3 / 5) doubleFlipYMatrix
 40032  
 40033  theorem double_flip_polarizer_y :
 40034      statePolarizer thirdThermalReference (doubleFlipY (hOmega _)) =
 40035        (-3 / 5 : ℝ) • doubleFlipX (hOmega _) := by
 40036    rw [doubleFlipY, state_polarizer_local _ _ _ double_flip_y_hermitian]
 40037    have hm : localPolarizerMatrix thirdThermalReference 1 doubleFlipYMatrix =
 40038        ((-3 / 5 : ℝ) : ℂ) • doubleFlipXMatrix := by
 40039      ext ⟨i, j⟩ ⟨k, l⟩
 40040      fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 40041        norm_num [localPolarizerMatrix, towerW, siteW, thirdThermalReference,
 40042          doubleFlipXMatrix, doubleFlipYMatrix, Matrix.single_apply,
 40043          Complex.ext_iff, Complex.mul_re, Complex.mul_im]
 40044    rw [hm]
 40045    exact local_real_smul_action thirdThermalReference 1 (-3 / 5) doubleFlipXMatrix
 40046  
 40047  theorem double_flip_x_expectation :
 40048      (aperiodicExpectationInput thirdThermalReference).E doubleFlipX = 0 := by
 40049    rw [doubleFlipX, aperiodic_expectation_local]
 40050    have hm : specExpect (towerW thirdThermalReference 1) doubleFlipXMatrix = 0 := by
 40051      ext ⟨i, j⟩ ⟨k, l⟩
 40052      fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 40053        norm_num [specExpect, towerW, siteW, thirdThermalReference,
 40054          doubleFlipXMatrix, Matrix.single_apply]
 40055    rw [hm]
 40056    exact (towerPiLinear thirdThermalReference 1).map_zero
 40057  
 40058  theorem double_flip_y_expectation :
 40059      (aperiodicExpectationInput thirdThermalReference).E doubleFlipY = 0 := by
 40060    rw [doubleFlipY, aperiodic_expectation_local]
 40061    have hm : specExpect (towerW thirdThermalReference 1) doubleFlipYMatrix = 0 := by
 40062      ext ⟨i, j⟩ ⟨k, l⟩
 40063      fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
 40064        norm_num [specExpect, towerW, siteW, thirdThermalReference,
 40065          doubleFlipYMatrix, Matrix.single_apply]
 40066    rw [hm]
 40067    exact (towerPiLinear thirdThermalReference 1).map_zero
 40068  
 40069  theorem double_flip_state_products :
 40070      omegaState thirdThermalReference (doubleFlipX * doubleFlipX) = (5 / 9 : ℂ) ∧
 40071      omegaState thirdThermalReference (doubleFlipY * doubleFlipY) = (5 / 9 : ℂ) ∧
 40072      omegaState thirdThermalReference (doubleFlipX * doubleFlipY) = -Complex.I / 3 ∧
 40073      omegaState thirdThermalReference (doubleFlipY * doubleFlipX) = Complex.I / 3 := by
 40074    refine ⟨?_, ?_, ?_, ?_⟩ <;>
 40075      simp only [doubleFlipX, doubleFlipY, ← towerPi_mul, omegaState_pi] <;>
 40076      norm_num [tState, towerW, siteW, thirdThermalReference, doubleFlipXMatrix,
 40077        doubleFlipYMatrix, Matrix.mul_apply, Matrix.single_apply,
 40078        Fintype.sum_prod_type, Fin.sum_univ_two, Complex.ext_iff,
 40079        Complex.mul_re, Complex.mul_im]
 40080  
 40081  theorem double_flip_real_gram :
 40082      (inner ℂ (doubleFlipX (hOmega _)) (doubleFlipX (hOmega _))).re = 5 / 9 ∧
 40083      (inner ℂ (doubleFlipY (hOmega _)) (doubleFlipY (hOmega _))).re = 5 / 9 ∧
 40084      (inner ℂ (doubleFlipX (hOmega _)) (doubleFlipY (hOmega _))).re = 0 ∧
 40085      (inner ℂ (doubleFlipY (hOmega _)) (doubleFlipX (hOmega _))).re = 0 := by
 40086    rcases double_flip_state_products with ⟨hxx, hyy, hxy, hyx⟩
 40087    rw [omega_product_inner, double_flip_x_selfadjoint.star_eq] at hxx hxy
 40088    rw [omega_product_inner, double_flip_y_selfadjoint.star_eq] at hyy hyx
 40089    rw [hxx, hyy, hxy, hyx]
 40090    norm_num
 40091  
 40092  theorem double_flip_norm_squares :
 40093      ‖doubleFlipX (hOmega thirdThermalReference)‖ ^ 2 = 5 / 9 ∧
 40094      ‖doubleFlipY (hOmega thirdThermalReference)‖ ^ 2 = 5 / 9 := by
 40095    simpa only [norm_sq_eq_re_inner (𝕜 := ℂ), RCLike.re_eq_complex_re] using
 40096      And.intro double_flip_real_gram.1 double_flip_real_gram.2.1
 40097  
 40098  /-- Two parameters in actual unitary state curves, with fixed measured observables. -/
 40099  def doubleFlipHorizontal (u : Fin 2 → ℝ) :
 40100      TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference :=
 40101    (u 0 : ℂ) • doubleFlipX + (u 1 : ℂ) • doubleFlipY
 40102  
 40103  theorem double_flip_horizontal_mem_factor (u : Fin 2 → ℝ) :
 40104      doubleFlipHorizontal u ∈ theFactorObject thirdThermalReference :=
 40105    add_mem
 40106      ((theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem double_flip_x_mem_factor _)
 40107      ((theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem double_flip_y_mem_factor _)
 40108  
 40109  theorem double_flip_horizontal_selfadjoint (u : Fin 2 → ℝ) :
 40110      IsSelfAdjoint (doubleFlipHorizontal u) := by
 40111    change star (doubleFlipHorizontal u) = doubleFlipHorizontal u
 40112    simp only [doubleFlipHorizontal, star_add, star_smul, Complex.star_def, Complex.conj_ofReal,
 40113      double_flip_x_selfadjoint.star_eq, double_flip_y_selfadjoint.star_eq]
 40114  
 40115  theorem double_flip_horizontal_expectation (u : Fin 2 → ℝ) :
 40116      (aperiodicExpectationInput thirdThermalReference).E (doubleFlipHorizontal u) = 0 := by
 40117    rw [doubleFlipHorizontal,
 40118      ChatgptAudit.Expectation047.expectation_add _ _ _ _
 40119        ((theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem double_flip_x_mem_factor _)
 40120        ((theFactorObject thirdThermalReference).toStarSubalgebra.smul_mem double_flip_y_mem_factor _),
 40121      ChatgptAudit.Expectation047.expectation_smul _ _ _ _ double_flip_x_mem_factor,
 40122      ChatgptAudit.Expectation047.expectation_smul _ _ _ _ double_flip_y_mem_factor,
 40123      double_flip_x_expectation, double_flip_y_expectation, smul_zero, smul_zero, add_zero]
 40124  
 40125  def doubleFlipReading (u : Fin 2 → ℝ)
 40126      (B : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 40127      (t : ℝ) : ℝ := (orbitExpectation thirdThermalReference (doubleFlipHorizontal u) 0 B t 0).re
 40128  
 40129  theorem double_flip_x_commutator (u : Fin 2 → ℝ) :
 40130      Complex.I * omegaState thirdThermalReference
 40131        (doubleFlipX * doubleFlipHorizontal u - doubleFlipHorizontal u * doubleFlipX) =
 40132        ((2 * u 1 / 3 : ℝ) : ℂ) := by
 40133    rcases double_flip_state_products with ⟨hxx, _, hxy, hyx⟩
 40134    simp only [doubleFlipHorizontal, mul_add, add_mul, mul_smul_comm, smul_mul_assoc,
 40135      omegaState_sub, omega_state_add, omega_state_smul, hxx, hxy, hyx]
 40136    push_cast
 40137    ring_nf
 40138    simp only [Complex.I_sq]
 40139    ring
 40140  
 40141  theorem double_flip_y_commutator (u : Fin 2 → ℝ) :
 40142      Complex.I * omegaState thirdThermalReference
 40143        (doubleFlipY * doubleFlipHorizontal u - doubleFlipHorizontal u * doubleFlipY) =
 40144        ((-2 * u 0 / 3 : ℝ) : ℂ) := by
 40145    rcases double_flip_state_products with ⟨_, hyy, hxy, hyx⟩
 40146    simp only [doubleFlipHorizontal, mul_add, add_mul, mul_smul_comm, smul_mul_assoc,
 40147      omegaState_sub, omega_state_add, omega_state_smul, hyy, hxy, hyx]
 40148    push_cast
 40149    ring_nf
 40150    simp only [Complex.I_sq]
 40151    ring
 40152  
 40153  theorem double_flip_x_reading_derivative (u : Fin 2 → ℝ) :
 40154      HasDerivAt (doubleFlipReading u doubleFlipX) (2 * u 1 / 3) 0 := by
 40155    have hd := orbit_expectation_first_derivative thirdThermalReference
 40156      (doubleFlipHorizontal u) 0 doubleFlipX (double_flip_horizontal_selfadjoint u)
 40157    rw [double_flip_x_commutator] at hd
 40158    convert (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd) using 1
 40159    all_goals rfl
 40160  
 40161  theorem double_flip_y_reading_derivative (u : Fin 2 → ℝ) :
 40162      HasDerivAt (doubleFlipReading u doubleFlipY) (-2 * u 0 / 3) 0 := by
 40163    have hd := orbit_expectation_first_derivative thirdThermalReference
 40164      (doubleFlipHorizontal u) 0 doubleFlipY (double_flip_horizontal_selfadjoint u)
 40165    rw [double_flip_y_commutator] at hd
 40166    convert (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd) using 1
 40167    all_goals rfl
 40168  
 40169  def doubleFlipResponse (u : Fin 2 → ℝ) : Fin 2 → ℝ :=
 40170    ![deriv (doubleFlipReading u doubleFlipX) 0, deriv (doubleFlipReading u doubleFlipY) 0]
 40171  
 40172  theorem double_flip_response_formula (u : Fin 2 → ℝ) :
 40173      doubleFlipResponse u = ![2 * u 1 / 3, -2 * u 0 / 3] := by
 40174    rw [doubleFlipResponse, (double_flip_x_reading_derivative u).deriv,
 40175      (double_flip_y_reading_derivative u).deriv]
 40176  
 40177  theorem double_flip_response_injective : Function.Injective doubleFlipResponse := by
 40178    intro u v h
 40179    have h0 := congrFun h 0
 40180    have h1 := congrFun h 1
 40181    simp only [double_flip_response_formula, Matrix.cons_val_zero, Matrix.cons_val_one] at h0 h1
 40182    funext i
 40183    fin_cases i
 40184    · change u 0 = v 0
 40185      linarith
 40186    · change u 1 = v 1
 40187      linarith
 40188  
 40189  /-- Zero response in all self-adjoint measurements forces a zero parameter direction. -/
 40190  theorem double_flip_effective_directions (u v : Fin 2 → ℝ)
 40191      (h : ∀ B ∈ theFactorObject thirdThermalReference, IsSelfAdjoint B →
 40192        deriv (doubleFlipReading u B) 0 = deriv (doubleFlipReading v B) 0) : u = v := by
 40193    apply double_flip_response_injective
 40194    have hx := h doubleFlipX double_flip_x_mem_factor double_flip_x_selfadjoint
 40195    have hy := h doubleFlipY double_flip_y_mem_factor double_flip_y_selfadjoint
 40196    simp only [doubleFlipResponse, hx, hy]
 40197  
 40198  #print axioms localPolarizerMatrix
 40199  #print axioms local_polarizer_hermitian
 40200  #print axioms local_polarizer_sylvester
 40201  #print axioms local_state_star
 40202  #print axioms local_polarizer_pairing
 40203  #print axioms tower_local_selfadjoint
 40204  #print axioms state_polarizer_local
 40205  #print axioms local_operator_pairing
 40206  #print axioms doubleFlipXMatrix
 40207  #print axioms doubleFlipYMatrix
 40208  #print axioms doubleFlipX
 40209  #print axioms doubleFlipY
 40210  #print axioms double_flip_x_hermitian
 40211  #print axioms double_flip_y_hermitian
 40212  #print axioms double_flip_x_mem_factor
 40213  #print axioms double_flip_y_mem_factor
 40214  #print axioms double_flip_x_selfadjoint
 40215  #print axioms double_flip_y_selfadjoint
 40216  #print axioms local_real_smul_action
 40217  #print axioms first_pauli_polarizer_x
 40218  #print axioms first_pauli_polarizer_y
 40219  #print axioms double_flip_polarizer_x
 40220  #print axioms double_flip_polarizer_y
 40221  #print axioms double_flip_x_expectation
 40222  #print axioms double_flip_y_expectation
 40223  #print axioms double_flip_state_products
 40224  #print axioms double_flip_real_gram
 40225  #print axioms double_flip_norm_squares
 40226  #print axioms doubleFlipHorizontal
 40227  #print axioms double_flip_horizontal_mem_factor
 40228  #print axioms double_flip_horizontal_selfadjoint
 40229  #print axioms double_flip_horizontal_expectation
 40230  #print axioms doubleFlipReading
 40231  #print axioms double_flip_x_commutator
 40232  #print axioms double_flip_y_commutator
 40233  #print axioms double_flip_x_reading_derivative
 40234  #print axioms double_flip_y_reading_derivative
 40235  #print axioms doubleFlipResponse
 40236  #print axioms double_flip_response_formula
 40237  #print axioms double_flip_response_injective
 40238  #print axioms double_flip_effective_directions
 40239  end
 40240  end ChatgptAudit.Covariant053
 40241  ''',
 40242      "TGLExt/CovariantAreaCounterexample.lean":
 40243  r'''-- ---------------------------------------------------------------------
 40244  -- PEDRA DA BANCADA CHATGPT — ENTREGA_053 (06-07/09/2026), transposta em 07/09/2026
 40245  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 40246  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 40247  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 40248  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 40249  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 40250  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 40251  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 40252  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 40253  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 40254  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 40255  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 40256  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 40257  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 40258  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 40259  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 40260  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 40261  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 40262  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 40263  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 40264  --     da area (9/10 vs 1377/1250 no 2o par).
 40265  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 40266  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 40267  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 40268  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 40269  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 40270  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 40271  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 40272  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 40273  -- ---------------------------------------------------------------------
 40274  import TGLExt.LocalPolarizerWitness
 40275  
 40276  set_option autoImplicit false
 40277  set_option maxHeartbeats 1800000
 40278  
 40279  namespace ChatgptAudit.Covariant053
 40280  open Matrix TGLExt ChatgptAudit ChatgptAudit.Thermal025 ChatgptAudit.Observable035
 40281    ChatgptAudit.Orbit052 ChatgptAudit.Area045 ChatgptAudit.Angular034 ClosedSubmodule
 40282  noncomputable section
 40283  
 40284  abbrev ReferenceOperator :=
 40285    TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference
 40286  
 40287  /-- Both forms are normalized on the same first-site GNS orthonormal pair. -/
 40288  def normalizedCovariantForm (epsilon : ℝ) :
 40289      ReferenceOperator →ₗ[ℝ] ReferenceOperator →ₗ[ℝ] ℝ :=
 40290    (2 * (1 / 9 + epsilon / 81))⁻¹ • stateCovariantBilinear thirdThermalReference epsilon
 40291  
 40292  theorem normalized_covariant_apply (epsilon : ℝ) (A B : ReferenceOperator) :
 40293      normalizedCovariantForm epsilon A B =
 40294        (2 * (1 / 9 + epsilon / 81))⁻¹ *
 40295          stateCovariantBilinear thirdThermalReference epsilon A B := rfl
 40296  
 40297  theorem normalization_positive (epsilon : ℝ) (he : 0 ≤ epsilon) :
 40298      0 < (2 * (1 / 9 + epsilon / 81))⁻¹ := by
 40299    apply inv_pos.mpr
 40300    linarith
 40301  
 40302  theorem normalized_covariant_symmetric (epsilon : ℝ) (A B : ReferenceOperator) :
 40303      normalizedCovariantForm epsilon A B = normalizedCovariantForm epsilon B A := by
 40304    rw [normalized_covariant_apply, normalized_covariant_apply,
 40305      state_covariant_symmetric]
 40306  
 40307  theorem normalized_covariant_nonneg (epsilon : ℝ) (he : 0 ≤ epsilon)
 40308      (A : ReferenceOperator) : 0 ≤ normalizedCovariantForm epsilon A A := by
 40309    rw [normalized_covariant_apply]
 40310    exact mul_nonneg (normalization_positive epsilon he).le (state_covariant_nonneg _ _ he A)
 40311  
 40312  /-- Covariance quantifies over every actual tower horizon, with the original adjoint action. -/
 40313  theorem normalized_covariant_invariant (epsilon : ℝ) (h : TowerHorizon thirdThermalReference)
 40314      (A B : ReferenceOperator) (hA : A ∈ theFactorObject thirdThermalReference)
 40315      (hAsa : IsSelfAdjoint A) (hB : B ∈ theFactorObject thirdThermalReference)
 40316      (hBsa : IsSelfAdjoint B) :
 40317      normalizedCovariantForm epsilon (adT h A) (adT h B) =
 40318        normalizedCovariantForm epsilon A B := by
 40319    rw [normalized_covariant_apply, normalized_covariant_apply,
 40320      state_covariant_invariant _ _ h A B hA hAsa hB hBsa]
 40321  
 40322  theorem normalized_covariant_kernel (epsilon : ℝ) (he : 0 ≤ epsilon)
 40323      (A : ReferenceOperator) (hA : A ∈ theFactorObject thirdThermalReference)
 40324      (hAsa : IsSelfAdjoint A) :
 40325      normalizedCovariantForm epsilon A A = 0 ↔ A ∈ omegaCentralizer thirdThermalReference := by
 40326    rw [normalized_covariant_apply, mul_eq_zero]
 40327    have hn := ne_of_gt (normalization_positive epsilon he)
 40328    simp only [hn, false_or]
 40329    exact state_covariant_kernel _ _ he A hA hAsa
 40330  
 40331  theorem normalized_covariant_positive_iff (epsilon : ℝ) (he : 0 ≤ epsilon)
 40332      (A : ReferenceOperator) (hA : A ∈ theFactorObject thirdThermalReference)
 40333      (hAsa : IsSelfAdjoint A) :
 40334      0 < normalizedCovariantForm epsilon A A ↔
 40335        A ∉ omegaCentralizer thirdThermalReference := by
 40336    have hn := normalized_covariant_nonneg epsilon he A
 40337    have hk := normalized_covariant_kernel epsilon he A hA hAsa
 40338    constructor
 40339    · intro hp hc
 40340      rw [hk.mpr hc] at hp
 40341      exact (lt_irrefl 0) hp
 40342    · intro hc
 40343      exact lt_of_le_of_ne hn (Ne.symm (mt hk.mp hc))
 40344  
 40345  /-- A calculation for any two vectors on which D acts as a real rotation times k. -/
 40346  theorem state_covariant_rotating_pair_gram (P : SiteProfile) (epsilon k n : ℝ)
 40347      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 40348      (hDA : statePolarizer P (A (hOmega P)) = k • B (hOmega P))
 40349      (hDB : statePolarizer P (B (hOmega P)) = (-k) • A (hOmega P))
 40350      (hAA : inner ℝ (A (hOmega P)) (A (hOmega P)) = n)
 40351      (hBB : inner ℝ (B (hOmega P)) (B (hOmega P)) = n)
 40352      (hAB : inner ℝ (A (hOmega P)) (B (hOmega P)) = 0)
 40353      (hBA : inner ℝ (B (hOmega P)) (A (hOmega P)) = 0) :
 40354      formGram (stateCovariantBilinear P epsilon) A B =
 40355        !![(k^2 + epsilon * k^4) * n, 0; 0, (k^2 + epsilon * k^4) * n] := by
 40356    have haa : stateCovariantBilinear P epsilon A A = (k^2 + epsilon * k^4) * n := by
 40357      simp only [state_covariant_apply, hDA, hDB, map_smul,
 40358        ← ClosedSubmodule.inner_real_eq_re_inner, real_inner_smul_left,
 40359        real_inner_smul_right, hAA, hBB]
 40360      ring
 40361    have hbb : stateCovariantBilinear P epsilon B B = (k^2 + epsilon * k^4) * n := by
 40362      simp only [state_covariant_apply, hDA, hDB, map_smul,
 40363        ← ClosedSubmodule.inner_real_eq_re_inner, real_inner_smul_left,
 40364        real_inner_smul_right, hAA, hBB]
 40365      ring
 40366    have hab : stateCovariantBilinear P epsilon A B = 0 := by
 40367      simp only [state_covariant_apply, hDA, hDB, map_smul,
 40368        ← ClosedSubmodule.inner_real_eq_re_inner, real_inner_smul_left,
 40369        real_inner_smul_right, hAB, hBA]
 40370      ring
 40371    have hba : stateCovariantBilinear P epsilon B A = 0 := by
 40372      simp only [state_covariant_apply, hDA, hDB, map_smul,
 40373        ← ClosedSubmodule.inner_real_eq_re_inner, real_inner_smul_left,
 40374        real_inner_smul_right, hAB, hBA]
 40375      ring
 40376    ext i j
 40377    fin_cases i <;> fin_cases j <;> norm_num [formGram, haa, hbb, hab, hba]
 40378  
 40379  theorem first_pair_real_gram :
 40380      inner ℝ (sitePauliX thirdThermalReference 0 (hOmega _))
 40381        (sitePauliX thirdThermalReference 0 (hOmega _)) = 1 ∧
 40382      inner ℝ (sitePauliY thirdThermalReference 0 (hOmega _))
 40383        (sitePauliY thirdThermalReference 0 (hOmega _)) = 1 ∧
 40384      inner ℝ (sitePauliX thirdThermalReference 0 (hOmega _))
 40385        (sitePauliY thirdThermalReference 0 (hOmega _)) = 0 ∧
 40386      inner ℝ (sitePauliY thirdThermalReference 0 (hOmega _))
 40387        (sitePauliX thirdThermalReference 0 (hOmega _)) = 0 := by
 40388    have hc : inner ℝ (sitePauliX thirdThermalReference 0 (hOmega _))
 40389        (sitePauliY thirdThermalReference 0 (hOmega _)) = 0 := by
 40390      rw [ClosedSubmodule.inner_real_eq_re_inner, pauli_xy_gns_pairing]
 40391      norm_num [thirdThermalReference]
 40392    refine ⟨?_, ?_, hc, ?_⟩
 40393    · rw [real_inner_self_eq_norm_sq, pauli_x_gns_norm, one_pow]
 40394    · rw [real_inner_self_eq_norm_sq, pauli_y_gns_norm, one_pow]
 40395    · rw [real_inner_comm]
 40396      exact hc
 40397  
 40398  theorem first_pair_unnormalized_gram (epsilon : ℝ) :
 40399      formGram (stateCovariantBilinear thirdThermalReference epsilon)
 40400        (sitePauliX thirdThermalReference 0) (sitePauliY thirdThermalReference 0) =
 40401        !![1 / 9 + epsilon / 81, 0; 0, 1 / 9 + epsilon / 81] := by
 40402    rcases first_pair_real_gram with ⟨hxx, hyy, hxy, hyx⟩
 40403    have h := state_covariant_rotating_pair_gram thirdThermalReference epsilon (1 / 3) 1
 40404      (sitePauliX _ 0) (sitePauliY _ 0) first_pauli_polarizer_x
 40405      (by simpa only [neg_div] using first_pauli_polarizer_y) hxx hyy hxy hyx
 40406    convert h using 1
 40407    ext i j
 40408    fin_cases i <;> fin_cases j <;> norm_num <;> ring
 40409  
 40410  theorem double_pair_unnormalized_gram (epsilon : ℝ) :
 40411      formGram (stateCovariantBilinear thirdThermalReference epsilon) doubleFlipX doubleFlipY =
 40412        !![1 / 5 + 9 * epsilon / 125, 0; 0, 1 / 5 + 9 * epsilon / 125] := by
 40413    rcases double_flip_real_gram with ⟨hxx, hyy, hxy, hyx⟩
 40414    have h := state_covariant_rotating_pair_gram thirdThermalReference epsilon (3 / 5) (5 / 9)
 40415      doubleFlipX doubleFlipY double_flip_polarizer_x
 40416      (by simpa only [neg_div] using double_flip_polarizer_y)
 40417      (by simpa only [ClosedSubmodule.inner_real_eq_re_inner] using hxx)
 40418      (by simpa only [ClosedSubmodule.inner_real_eq_re_inner] using hyy)
 40419      (by simpa only [ClosedSubmodule.inner_real_eq_re_inner] using hxy)
 40420      (by simpa only [ClosedSubmodule.inner_real_eq_re_inner] using hyx)
 40421    convert h using 1
 40422    ext i j
 40423    fin_cases i <;> fin_cases j <;> norm_num <;> ring
 40424  
 40425  /-- This fixed trace-one calibration is shared by the entire epsilon family. -/
 40426  theorem normalized_first_pair_gram (epsilon : ℝ) (he : 0 ≤ epsilon) :
 40427      formGram (normalizedCovariantForm epsilon)
 40428        (sitePauliX thirdThermalReference 0) (sitePauliY thirdThermalReference 0) =
 40429        !![1 / 2, 0; 0, 1 / 2] := by
 40430    rw [normalizedCovariantForm, form_gram_scale, first_pair_unnormalized_gram]
 40431    have hd : 2 * (1 / 9 + epsilon / 81) ≠ 0 := by
 40432      have hp : 0 < 2 * (1 / 9 + epsilon / 81) := by linarith
 40433      exact ne_of_gt hp
 40434    ext i j
 40435    fin_cases i <;> fin_cases j <;> norm_num [Matrix.smul_apply] <;>
 40436      field_simp [hd]
 40437  
 40438  theorem normalized_double_pair_gram_zero :
 40439      formGram (normalizedCovariantForm 0) doubleFlipX doubleFlipY =
 40440        !![9 / 10, 0; 0, 9 / 10] := by
 40441    rw [normalizedCovariantForm, form_gram_scale, double_pair_unnormalized_gram]
 40442    ext i j
 40443    fin_cases i <;> fin_cases j <;> norm_num
 40444  
 40445  theorem normalized_double_pair_gram_one :
 40446      formGram (normalizedCovariantForm 1) doubleFlipX doubleFlipY =
 40447        !![1377 / 1250, 0; 0, 1377 / 1250] := by
 40448    rw [normalizedCovariantForm, form_gram_scale, double_pair_unnormalized_gram]
 40449    ext i j
 40450    fin_cases i <;> fin_cases j <;> norm_num
 40451  
 40452  theorem normalized_double_pair_area_zero :
 40453      formArea (normalizedCovariantForm 0) doubleFlipX doubleFlipY = 9 / 10 := by
 40454    rw [formArea, normalized_double_pair_gram_zero]
 40455    change Real.sqrt ((!![(9 / 10 : ℝ), 0; 0, 9 / 10] : ScreenMatrix).det) = 9 / 10
 40456    rw [Matrix.det_fin_two]
 40457    change Real.sqrt ((9 / 10 : ℝ) * (9 / 10) - 0 * 0) = 9 / 10
 40458    rw [mul_zero, sub_zero, ← pow_two, Real.sqrt_sq_eq_abs]
 40459    norm_num
 40460  
 40461  theorem normalized_double_pair_area_one :
 40462      formArea (normalizedCovariantForm 1) doubleFlipX doubleFlipY = 1377 / 1250 := by
 40463    rw [formArea, normalized_double_pair_gram_one]
 40464    change Real.sqrt ((!![(1377 / 1250 : ℝ), 0; 0, 1377 / 1250] : ScreenMatrix).det) = 1377 / 1250
 40465    rw [Matrix.det_fin_two]
 40466    change Real.sqrt ((1377 / 1250 : ℝ) * (1377 / 1250) - 0 * 0) = 1377 / 1250
 40467    rw [mul_zero, sub_zero, ← pow_two, Real.sqrt_sq_eq_abs]
 40468    norm_num
 40469  
 40470  theorem normalized_area_gap :
 40471      formArea (normalizedCovariantForm 1) doubleFlipX doubleFlipY -
 40472        formArea (normalizedCovariantForm 0) doubleFlipX doubleFlipY = 126 / 625 := by
 40473    rw [normalized_double_pair_area_one, normalized_double_pair_area_zero]
 40474    norm_num
 40475  
 40476  theorem normalized_forms_distinct : normalizedCovariantForm 0 ≠ normalizedCovariantForm 1 := by
 40477    intro h
 40478    have he := congrArg (fun F => formArea F doubleFlipX doubleFlipY) h
 40479    rw [normalized_double_pair_area_zero, normalized_double_pair_area_one] at he
 40480    norm_num at he
 40481  
 40482  /-- The same calibration cannot make these two global forms scalar multiples. -/
 40483  theorem normalized_forms_not_global_rescaling (c : ℝ) :
 40484      normalizedCovariantForm 1 ≠ c • normalizedCovariantForm 0 := by
 40485    intro h
 40486    have hg := congrArg (fun F => formGram F (sitePauliX thirdThermalReference 0)
 40487      (sitePauliY thirdThermalReference 0)) h
 40488    rw [form_gram_scale, normalized_first_pair_gram 1 (by norm_num),
 40489      normalized_first_pair_gram 0 (by norm_num)] at hg
 40490    have he := congrArg (fun G : ScreenMatrix => G 0 0) hg
 40491    norm_num at he
 40492    have hc : c = 1 := by linarith
 40493    rw [hc, one_smul] at h
 40494    exact normalized_forms_distinct h.symm
 40495  
 40496  /-- Fixed state, factor, action, calibration and effective directions; two different areas. -/
 40497  theorem two_global_covariant_calibrated_forms :
 40498      ∃ F G : ReferenceOperator →ₗ[ℝ] ReferenceOperator →ₗ[ℝ] ℝ,
 40499        F ≠ G ∧
 40500        (∀ A B, F A B = F B A ∧ G A B = G B A) ∧
 40501        (∀ A, 0 ≤ F A A ∧ 0 ≤ G A A) ∧
 40502        (∀ h : TowerHorizon thirdThermalReference, ∀ A B,
 40503          A ∈ theFactorObject thirdThermalReference → IsSelfAdjoint A →
 40504          B ∈ theFactorObject thirdThermalReference → IsSelfAdjoint B →
 40505          F (adT h A) (adT h B) = F A B ∧ G (adT h A) (adT h B) = G A B) ∧
 40506        (∀ A, A ∈ theFactorObject thirdThermalReference → IsSelfAdjoint A →
 40507          (F A A = 0 ↔ A ∈ omegaCentralizer thirdThermalReference) ∧
 40508          (G A A = 0 ↔ A ∈ omegaCentralizer thirdThermalReference)) ∧
 40509        formGram F (sitePauliX thirdThermalReference 0) (sitePauliY thirdThermalReference 0) =
 40510          !![1 / 2, 0; 0, 1 / 2] ∧
 40511        formGram G (sitePauliX thirdThermalReference 0) (sitePauliY thirdThermalReference 0) =
 40512          !![1 / 2, 0; 0, 1 / 2] ∧
 40513        formArea F doubleFlipX doubleFlipY = 9 / 10 ∧
 40514        formArea G doubleFlipX doubleFlipY = 1377 / 1250 ∧
 40515        Function.Injective doubleFlipResponse := by
 40516    refine ⟨normalizedCovariantForm 0, normalizedCovariantForm 1,
 40517      normalized_forms_distinct, ?_, ?_, ?_, ?_,
 40518      normalized_first_pair_gram 0 (by norm_num), normalized_first_pair_gram 1 (by norm_num),
 40519      normalized_double_pair_area_zero, normalized_double_pair_area_one,
 40520      double_flip_response_injective⟩
 40521    · intro A B
 40522      exact ⟨normalized_covariant_symmetric 0 A B, normalized_covariant_symmetric 1 A B⟩
 40523    · intro A
 40524      exact ⟨normalized_covariant_nonneg 0 (by norm_num) A,
 40525        normalized_covariant_nonneg 1 (by norm_num) A⟩
 40526    · intro h A B hA hAsa hB hBsa
 40527      exact ⟨normalized_covariant_invariant 0 h A B hA hAsa hB hBsa,
 40528        normalized_covariant_invariant 1 h A B hA hAsa hB hBsa⟩
 40529    · intro A hA hAsa
 40530      exact ⟨normalized_covariant_kernel 0 (by norm_num) A hA hAsa,
 40531        normalized_covariant_kernel 1 (by norm_num) A hA hAsa⟩
 40532  
 40533  /-- Adding a self-adjoint stationary direction changes neither argument of the form. -/
 40534  theorem normalized_covariant_add_centralizer_left (epsilon : ℝ)
 40535      (A B C : ReferenceOperator) (hC : C ∈ omegaCentralizer thirdThermalReference)
 40536      (hCsa : IsSelfAdjoint C) :
 40537      normalizedCovariantForm epsilon (A + C) B = normalizedCovariantForm epsilon A B := by
 40538    rw [normalized_covariant_apply, normalized_covariant_apply,
 40539      state_covariant_add_centralizer _ epsilon A B C hC hCsa]
 40540  
 40541  theorem normalized_covariant_add_centralizer_right (epsilon : ℝ)
 40542      (A B C : ReferenceOperator) (hC : C ∈ omegaCentralizer thirdThermalReference)
 40543      (hCsa : IsSelfAdjoint C) :
 40544      normalizedCovariantForm epsilon A (B + C) = normalizedCovariantForm epsilon A B := by
 40545    rw [normalized_covariant_symmetric epsilon A (B + C),
 40546      normalized_covariant_add_centralizer_left epsilon B A C hC hCsa,
 40547      normalized_covariant_symmetric epsilon B A]
 40548  
 40549  /-- The radical is exactly the kernel of the already defined actual state response. -/
 40550  theorem normalized_covariant_response_kernel (epsilon : ℝ) (he : 0 ≤ epsilon)
 40551      (A : ReferenceOperator) (hA : A ∈ theFactorObject thirdThermalReference)
 40552      (hAsa : IsSelfAdjoint A) :
 40553      normalizedCovariantForm epsilon A A = 0 ↔
 40554        ∀ B : ReferenceOperator, B ∈ theFactorObject thirdThermalReference →
 40555          IsSelfAdjoint B → realStateResponse thirdThermalReference A B = 0 :=
 40556    (normalized_covariant_kernel epsilon he A hA hAsa).trans
 40557      (state_response_kernel thirdThermalReference A hA hAsa).symm
 40558  
 40559  #print axioms ReferenceOperator
 40560  #print axioms normalizedCovariantForm
 40561  #print axioms normalized_covariant_apply
 40562  #print axioms normalization_positive
 40563  #print axioms normalized_covariant_symmetric
 40564  #print axioms normalized_covariant_nonneg
 40565  #print axioms normalized_covariant_invariant
 40566  #print axioms normalized_covariant_kernel
 40567  #print axioms normalized_covariant_positive_iff
 40568  #print axioms state_covariant_rotating_pair_gram
 40569  #print axioms first_pair_real_gram
 40570  #print axioms first_pair_unnormalized_gram
 40571  #print axioms double_pair_unnormalized_gram
 40572  #print axioms normalized_first_pair_gram
 40573  #print axioms normalized_double_pair_gram_zero
 40574  #print axioms normalized_double_pair_gram_one
 40575  #print axioms normalized_double_pair_area_zero
 40576  #print axioms normalized_double_pair_area_one
 40577  #print axioms normalized_area_gap
 40578  #print axioms normalized_forms_distinct
 40579  #print axioms normalized_forms_not_global_rescaling
 40580  #print axioms two_global_covariant_calibrated_forms
 40581  #print axioms normalized_covariant_add_centralizer_left
 40582  #print axioms normalized_covariant_add_centralizer_right
 40583  #print axioms normalized_covariant_response_kernel
 40584  end
 40585  end ChatgptAudit.Covariant053
 40586  ''',
 40587      "TGLExt/PolarizerModularCost.lean":
 40588  r'''-- ---------------------------------------------------------------------
 40589  -- PEDRA DA BANCADA CHATGPT — ENTREGA_054 (06-07/09/2026), transposta em 07/09/2026
 40590  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 40591  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 40592  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 40593  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 40594  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 40595  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 40596  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 40597  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 40598  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 40599  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 40600  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 40601  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 40602  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 40603  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 40604  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 40605  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 40606  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 40607  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 40608  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 40609  --     da area (9/10 vs 1377/1250 no 2o par).
 40610  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 40611  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 40612  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 40613  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 40614  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 40615  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 40616  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 40617  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 40618  -- ---------------------------------------------------------------------
 40619  import Mathlib.Analysis.InnerProductSpace.Basic
 40620  import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap
 40621  import Mathlib.Topology.Semicontinuity.Basic
 40622  
 40623  set_option autoImplicit false
 40624  set_option maxHeartbeats 1200000
 40625  
 40626  namespace ChatgptAudit.Cost054
 40627  
 40628  open scoped ENNReal NNReal
 40629  noncomputable section
 40630  
 40631  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
 40632  
 40633  /-- The positive coefficients of the modular-cost series. -/
 40634  def polarizerCostWeight (n : ℕ) : ℝ := 2 / (2 * (n : ℝ) + 1)
 40635  
 40636  theorem polarizer_cost_weight_pos (n : ℕ) : 0 < polarizerCostWeight n := by
 40637    unfold polarizerCostWeight
 40638    positivity
 40639  
 40640  /-- Every summand is finite, even when the full cost is infinite. -/
 40641  def polarizerCostTerm (D : H →L[ℝ] H) (x : H) (n : ℕ) : ℝ≥0∞ :=
 40642    ENNReal.ofReal (polarizerCostWeight n * ‖(D ^ (n + 1)) x‖ ^ 2)
 40643  
 40644  /-- An extended cost: divergence is retained as infinity. -/
 40645  def polarizerModularCost (D : H →L[ℝ] H) (x : H) : ℝ≥0∞ :=
 40646    ∑' n : ℕ, polarizerCostTerm D x n
 40647  
 40648  theorem polarizer_modular_cost_eq_tsum (D : H →L[ℝ] H) (x : H) :
 40649      polarizerModularCost D x =
 40650        ∑' n : ℕ, ENNReal.ofReal ((2 : ℝ) / (2 * (n : ℝ) + 1) *
 40651          ‖(D ^ (n + 1)) x‖ ^ 2) := rfl
 40652  
 40653  theorem polarizer_cost_term_zero (D : H →L[ℝ] H) (n : ℕ) :
 40654      polarizerCostTerm D 0 n = 0 := by
 40655    simp [polarizerCostTerm]
 40656  
 40657  theorem polarizer_modular_cost_zero (D : H →L[ℝ] H) :
 40658      polarizerModularCost D 0 = 0 := by
 40659    simp [polarizerModularCost, polarizer_cost_term_zero]
 40660  
 40661  theorem polarizer_cost_term_smul (D : H →L[ℝ] H) (a : ℝ) (x : H) (n : ℕ) :
 40662      polarizerCostTerm D (a • x) n =
 40663        ENNReal.ofReal (a ^ 2) * polarizerCostTerm D x n := by
 40664    unfold polarizerCostTerm
 40665    rw [map_smul, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
 40666      ← ENNReal.ofReal_mul (sq_nonneg a)]
 40667    congr 1
 40668    ring
 40669  
 40670  theorem polarizer_modular_cost_smul (D : H →L[ℝ] H) (a : ℝ) (x : H) :
 40671      polarizerModularCost D (a • x) =
 40672        ENNReal.ofReal (a ^ 2) * polarizerModularCost D x := by
 40673    simp only [polarizerModularCost, polarizer_cost_term_smul, ENNReal.tsum_mul_left]
 40674  
 40675  theorem polarizer_cost_term_add_le (D : H →L[ℝ] H) (x y : H) (n : ℕ) :
 40676      polarizerCostTerm D (x + y) n ≤
 40677        2 * polarizerCostTerm D x n + 2 * polarizerCostTerm D y n := by
 40678    have hn : ‖(D ^ (n + 1)) x + (D ^ (n + 1)) y‖ ^ 2 ≤
 40679        2 * ‖(D ^ (n + 1)) x‖ ^ 2 + 2 * ‖(D ^ (n + 1)) y‖ ^ 2 := by
 40680      have hp := parallelogram_law_with_norm ℝ ((D ^ (n + 1)) x) ((D ^ (n + 1)) y)
 40681      nlinarith [sq_nonneg ‖(D ^ (n + 1)) x - (D ^ (n + 1)) y‖]
 40682    have hw := (polarizer_cost_weight_pos n).le
 40683    unfold polarizerCostTerm
 40684    rw [map_add]
 40685    calc
 40686      ENNReal.ofReal (polarizerCostWeight n *
 40687          ‖(D ^ (n + 1)) x + (D ^ (n + 1)) y‖ ^ 2) ≤
 40688        ENNReal.ofReal (2 * (polarizerCostWeight n * ‖(D ^ (n + 1)) x‖ ^ 2) +
 40689          2 * (polarizerCostWeight n * ‖(D ^ (n + 1)) y‖ ^ 2)) := by
 40690        apply ENNReal.ofReal_le_ofReal
 40691        nlinarith [mul_le_mul_of_nonneg_left hn hw]
 40692      _ = _ := by
 40693        rw [ENNReal.ofReal_add (by positivity) (by positivity),
 40694          ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2),
 40695          ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
 40696        norm_num
 40697  
 40698  theorem polarizer_modular_cost_add_le (D : H →L[ℝ] H) (x y : H) :
 40699      polarizerModularCost D (x + y) ≤
 40700        2 * polarizerModularCost D x + 2 * polarizerModularCost D y := by
 40701    unfold polarizerModularCost
 40702    calc
 40703      (∑' n : ℕ, polarizerCostTerm D (x + y) n) ≤
 40704          ∑' n : ℕ, (2 * polarizerCostTerm D x n + 2 * polarizerCostTerm D y n) :=
 40705        ENNReal.tsum_le_tsum (polarizer_cost_term_add_le D x y)
 40706      _ = _ := by rw [ENNReal.tsum_add, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left]
 40707  
 40708  /-- The first positive summand detects the entire radical. -/
 40709  theorem polarizer_modular_cost_first_le (D : H →L[ℝ] H) (x : H) :
 40710      ENNReal.ofReal (2 * ‖D x‖ ^ 2) ≤ polarizerModularCost D x := by
 40711    simpa only [polarizerModularCost, polarizerCostTerm, polarizerCostWeight, Nat.cast_zero, mul_zero,
 40712      zero_add, div_one, pow_one] using
 40713        (ENNReal.le_tsum (f := polarizerCostTerm D x) 0)
 40714  
 40715  theorem polarizer_modular_cost_zero_iff (D : H →L[ℝ] H) (x : H) :
 40716      polarizerModularCost D x = 0 ↔ D x = 0 := by
 40717    constructor
 40718    · intro hz
 40719      have ht : ENNReal.ofReal (2 * ‖D x‖ ^ 2) = 0 :=
 40720        le_antisymm (hz ▸ polarizer_modular_cost_first_le D x) bot_le
 40721      have hr := ENNReal.ofReal_eq_zero.mp ht
 40722      apply norm_eq_zero.mp
 40723      nlinarith [norm_nonneg (D x), sq_nonneg ‖D x‖]
 40724    · intro hx
 40725      have hp (n : ℕ) : (D ^ (n + 1)) x = 0 := by
 40726        rw [pow_succ]
 40727        change (D ^ n) (D x) = 0
 40728        rw [hx, map_zero]
 40729      simp [polarizerModularCost, polarizerCostTerm, hp]
 40730  
 40731  /-- The domain consists exactly of vectors with finite extended cost. -/
 40732  def polarizerCostDomain (D : H →L[ℝ] H) : Submodule ℝ H where
 40733    carrier := {x | polarizerModularCost D x < ∞}
 40734    zero_mem' := by
 40735      change polarizerModularCost D 0 < ∞
 40736      rw [polarizer_modular_cost_zero]
 40737      exact bot_lt_top
 40738    add_mem' := by
 40739      intro x y hx hy
 40740      exact lt_of_le_of_lt (polarizer_modular_cost_add_le D x y)
 40741        (ENNReal.add_lt_top.mpr
 40742          ⟨ENNReal.mul_lt_top (by norm_num) hx, ENNReal.mul_lt_top (by norm_num) hy⟩)
 40743    smul_mem' := by
 40744      intro a x hx
 40745      change polarizerModularCost D (a • x) < ∞
 40746      rw [polarizer_modular_cost_smul]
 40747      exact ENNReal.mul_lt_top ENNReal.ofReal_lt_top hx
 40748  
 40749  theorem mem_polarizerCostDomain (D : H →L[ℝ] H) (x : H) :
 40750      x ∈ polarizerCostDomain D ↔ polarizerModularCost D x < ∞ := Iff.rfl
 40751  
 40752  theorem polarizer_cost_kernel_mem_domain (D : H →L[ℝ] H) (x : H) (hx : D x = 0) :
 40753      x ∈ polarizerCostDomain D := by
 40754    rw [mem_polarizerCostDomain, (polarizer_modular_cost_zero_iff D x).mpr hx]
 40755    exact bot_lt_top
 40756  
 40757  theorem polarizer_power_covariant (D : H →L[ℝ] H) (W : H ≃ₗᵢ[ℝ] H)
 40758      (hW : ∀ x : H, D (W x) = W (D x)) (n : ℕ) (x : H) :
 40759      (D ^ n) (W x) = W ((D ^ n) x) := by
 40760    induction n with
 40761    | zero => simp
 40762    | succ n ih =>
 40763      rw [pow_succ', mul_apply_eq_comp, mul_apply_eq_comp, ih, hW]
 40764  
 40765  theorem polarizer_cost_term_covariant (D : H →L[ℝ] H) (W : H ≃ₗᵢ[ℝ] H)
 40766      (hW : ∀ x : H, D (W x) = W (D x)) (x : H) (n : ℕ) :
 40767      polarizerCostTerm D (W x) n = polarizerCostTerm D x n := by
 40768    unfold polarizerCostTerm
 40769    rw [polarizer_power_covariant D W hW, W.norm_map]
 40770  
 40771  theorem polarizer_modular_cost_covariant (D : H →L[ℝ] H) (W : H ≃ₗᵢ[ℝ] H)
 40772      (hW : ∀ x : H, D (W x) = W (D x)) (x : H) :
 40773      polarizerModularCost D (W x) = polarizerModularCost D x := by
 40774    simp only [polarizerModularCost, polarizer_cost_term_covariant D W hW]
 40775  
 40776  theorem polarizer_cost_domain_covariant (D : H →L[ℝ] H) (W : H ≃ₗᵢ[ℝ] H)
 40777      (hW : ∀ x : H, D (W x) = W (D x)) (x : H) :
 40778      W x ∈ polarizerCostDomain D ↔ x ∈ polarizerCostDomain D := by
 40779    rw [mem_polarizerCostDomain, mem_polarizerCostDomain,
 40780      polarizer_modular_cost_covariant D W hW]
 40781  
 40782  /-- A convergent real series can be transferred to the extended cost without losing divergence. -/
 40783  theorem polarizer_modular_cost_eq_of_hasSum (D : H →L[ℝ] H) (x : H) (c : ℝ)
 40784      (hs : HasSum (fun n : ℕ =>
 40785        (2 : ℝ) / (2 * (n : ℝ) + 1) * ‖(D ^ (n + 1)) x‖ ^ 2) c) :
 40786      polarizerModularCost D x = ENNReal.ofReal c := by
 40787    rw [polarizer_modular_cost_eq_tsum,
 40788      ← ENNReal.ofReal_tsum_of_nonneg (fun n : ℕ => by positivity) hs.summable,
 40789      hs.tsum_eq]
 40790  
 40791  theorem polarizer_cost_mem_domain_of_hasSum (D : H →L[ℝ] H) (x : H) (c : ℝ)
 40792      (hs : HasSum (fun n : ℕ =>
 40793        (2 : ℝ) / (2 * (n : ℝ) + 1) * ‖(D ^ (n + 1)) x‖ ^ 2) c) :
 40794      x ∈ polarizerCostDomain D := by
 40795    rw [mem_polarizerCostDomain, polarizer_modular_cost_eq_of_hasSum D x c hs]
 40796    exact ENNReal.ofReal_lt_top
 40797  
 40798  /-- The extended cost is lower semicontinuous, including at its infinite values. -/
 40799  theorem polarizer_modular_cost_lowerSemicontinuous (D : H →L[ℝ] H) :
 40800      LowerSemicontinuous (polarizerModularCost D) := by
 40801    unfold polarizerModularCost polarizerCostTerm
 40802    apply lowerSemicontinuous_tsum
 40803    intro n
 40804    exact (ENNReal.continuous_ofReal.comp
 40805      (continuous_const.mul (((D ^ (n + 1)).continuous.norm).pow 2))).lowerSemicontinuous
 40806  
 40807  #print axioms polarizerCostWeight
 40808  #print axioms polarizer_cost_weight_pos
 40809  #print axioms polarizerCostTerm
 40810  #print axioms polarizerModularCost
 40811  #print axioms polarizer_modular_cost_eq_tsum
 40812  #print axioms polarizer_cost_term_zero
 40813  #print axioms polarizer_modular_cost_zero
 40814  #print axioms polarizer_cost_term_smul
 40815  #print axioms polarizer_modular_cost_smul
 40816  #print axioms polarizer_cost_term_add_le
 40817  #print axioms polarizer_modular_cost_add_le
 40818  #print axioms polarizer_modular_cost_first_le
 40819  #print axioms polarizer_modular_cost_zero_iff
 40820  #print axioms polarizerCostDomain
 40821  #print axioms mem_polarizerCostDomain
 40822  #print axioms polarizer_cost_kernel_mem_domain
 40823  #print axioms polarizer_power_covariant
 40824  #print axioms polarizer_cost_term_covariant
 40825  #print axioms polarizer_modular_cost_covariant
 40826  #print axioms polarizer_cost_domain_covariant
 40827  #print axioms polarizer_modular_cost_eq_of_hasSum
 40828  #print axioms polarizer_cost_mem_domain_of_hasSum
 40829  #print axioms polarizer_modular_cost_lowerSemicontinuous
 40830  
 40831  end
 40832  end ChatgptAudit.Cost054
 40833  ''',
 40834      "TGLExt/PolarizerCostSeries.lean":
 40835  r'''-- ---------------------------------------------------------------------
 40836  -- PEDRA DA BANCADA CHATGPT — ENTREGA_054 (06-07/09/2026), transposta em 07/09/2026
 40837  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 40838  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 40839  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 40840  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 40841  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 40842  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 40843  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 40844  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 40845  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 40846  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 40847  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 40848  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 40849  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 40850  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 40851  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 40852  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 40853  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 40854  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 40855  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 40856  --     da area (9/10 vs 1377/1250 no 2o par).
 40857  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 40858  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 40859  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 40860  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 40861  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 40862  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 40863  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 40864  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 40865  -- ---------------------------------------------------------------------
 40866  import TGLExt.PolarizerModularCost
 40867  import Mathlib.Analysis.SpecialFunctions.Log.Deriv
 40868  import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
 40869  import Mathlib.Tactic
 40870  
 40871  set_option autoImplicit false
 40872  
 40873  namespace ChatgptAudit.Cost054
 40874  
 40875  noncomputable section
 40876  
 40877  /-- Every term is nonnegative, including for a negative transition ratio. -/
 40878  theorem polarizer_cost_series_term_nonneg (d : ℝ) (n : ℕ) :
 40879      0 ≤ (2 : ℝ) / (2 * (n : ℝ) + 1) * d ^ (2 * (n + 1)) := by
 40880    apply mul_nonneg
 40881    · positivity
 40882    · rw [pow_mul]
 40883      positivity
 40884  
 40885  /-- The scalar series gives the quadratic coefficient, not the second derivative. -/
 40886  theorem polarizer_cost_hasSum (d : ℝ) (hd : |d| < 1) :
 40887      HasSum (fun n : ℕ =>
 40888        (2 : ℝ) / (2 * (n : ℝ) + 1) * d ^ (2 * (n + 1)))
 40889        (d * (Real.log (1 + d) - Real.log (1 - d))) := by
 40890    have hs := (Real.hasSum_log_sub_log_of_abs_lt_one hd).mul_left d
 40891    apply hs.congr_fun
 40892    intro n
 40893    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by omega, pow_succ]
 40894    ring
 40895  
 40896  theorem polarizer_cost_log_ratio_hasSum (d : ℝ) (hd : |d| < 1) :
 40897      HasSum (fun n : ℕ =>
 40898        (2 : ℝ) / (2 * (n : ℝ) + 1) * d ^ (2 * (n + 1)))
 40899        (d * Real.log ((1 + d) / (1 - d))) := by
 40900    have hp : 0 < 1 + d := by
 40901      have hh := (abs_lt.mp hd).1
 40902      linarith
 40903    have hm : 0 < 1 - d := by
 40904      have hh := (abs_lt.mp hd).2
 40905      linarith
 40906    simpa only [Real.log_div (ne_of_gt hp) (ne_of_gt hm)] using
 40907      polarizer_cost_hasSum d hd
 40908  
 40909  theorem polarizer_weight_ratio_abs_lt_one (wi wj : ℝ)
 40910      (hi : 0 < wi) (hj : 0 < wj) :
 40911      |(wi - wj) / (wi + wj)| < 1 := by
 40912    rw [abs_lt]
 40913    constructor
 40914    · apply (lt_div_iff₀ (add_pos hi hj)).2
 40915      linarith
 40916    · apply (div_lt_iff₀ (add_pos hi hj)).2
 40917      linarith
 40918  
 40919  /-- This identity does not divide by the signed ratio, so equal weights are included. -/
 40920  theorem polarizer_weight_ratio_identity (wi wj : ℝ)
 40921      (hi : 0 < wi) (hj : 0 < wj) :
 40922      (1 + (wi - wj) / (wi + wj)) /
 40923        (1 - (wi - wj) / (wi + wj)) = wi / wj := by
 40924    have hsum : wi + wj ≠ 0 := ne_of_gt (add_pos hi hj)
 40925    have hden : 1 - (wi - wj) / (wi + wj) ≠ 0 := by
 40926      have hh := (abs_lt.mp (polarizer_weight_ratio_abs_lt_one wi wj hi hj)).2
 40927      linarith
 40928    field_simp [hsum, hden, ne_of_gt hj]
 40929    ring
 40930  
 40931  theorem polarizer_cost_weights_hasSum (wi wj : ℝ)
 40932      (hi : 0 < wi) (hj : 0 < wj) :
 40933      HasSum (fun n : ℕ =>
 40934        (2 : ℝ) / (2 * (n : ℝ) + 1) *
 40935          ((wi - wj) / (wi + wj)) ^ (2 * (n + 1)))
 40936        (((wi - wj) / (wi + wj)) * (Real.log wi - Real.log wj)) := by
 40937    have hs := polarizer_cost_log_ratio_hasSum ((wi - wj) / (wi + wj))
 40938      (polarizer_weight_ratio_abs_lt_one wi wj hi hj)
 40939    simpa only [polarizer_weight_ratio_identity wi wj hi hj,
 40940      Real.log_div (ne_of_gt hi) (ne_of_gt hj)] using hs
 40941  
 40942  theorem polarizer_cost_scalar_nonneg (d : ℝ) (hd : |d| < 1) :
 40943      0 ≤ d * (Real.log (1 + d) - Real.log (1 - d)) := by
 40944    rw [← (polarizer_cost_hasSum d hd).tsum_eq]
 40945    exact tsum_nonneg (polarizer_cost_series_term_nonneg d)
 40946  
 40947  /-- The extended sum is identified only after real summability has been proved. -/
 40948  theorem polarizer_cost_scalar_ennreal (d : ℝ) (hd : |d| < 1) :
 40949      (∑' n : ℕ, ENNReal.ofReal
 40950        ((2 : ℝ) / (2 * (n : ℝ) + 1) * d ^ (2 * (n + 1)))) =
 40951        ENNReal.ofReal (d * (Real.log (1 + d) - Real.log (1 - d))) := by
 40952    have hs := polarizer_cost_hasSum d hd
 40953    rw [← ENNReal.ofReal_tsum_of_nonneg
 40954      (polarizer_cost_series_term_nonneg d) hs.summable, hs.tsum_eq]
 40955  
 40956  theorem polarizer_cost_weights_ennreal (wi wj : ℝ)
 40957      (hi : 0 < wi) (hj : 0 < wj) :
 40958      (∑' n : ℕ, ENNReal.ofReal
 40959        ((2 : ℝ) / (2 * (n : ℝ) + 1) *
 40960          ((wi - wj) / (wi + wj)) ^ (2 * (n + 1)))) =
 40961        ENNReal.ofReal (((wi - wj) / (wi + wj)) *
 40962          (Real.log wi - Real.log wj)) := by
 40963    have hs := polarizer_cost_weights_hasSum wi wj hi hj
 40964    rw [← ENNReal.ofReal_tsum_of_nonneg
 40965      (polarizer_cost_series_term_nonneg ((wi - wj) / (wi + wj)))
 40966      hs.summable, hs.tsum_eq]
 40967  
 40968  section NormPowers
 40969  
 40970  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
 40971  
 40972  /-- A proved norm law evaluates the existing extended cost; no spectral law is assumed
 40973  for arbitrary vectors. -/
 40974  theorem polarizer_cost_of_norm_powers (D : H →L[ℝ] H) (x : H)
 40975      (d : ℝ) (hd : |d| < 1)
 40976      (hnorm : ∀ n : ℕ,
 40977        ‖(D ^ (n + 1)) x‖ ^ 2 = d ^ (2 * (n + 1)) * ‖x‖ ^ 2) :
 40978      polarizerModularCost D x =
 40979        ENNReal.ofReal (d * (Real.log (1 + d) - Real.log (1 - d)) * ‖x‖ ^ 2) := by
 40980    apply polarizer_modular_cost_eq_of_hasSum
 40981    have hs := (polarizer_cost_hasSum d hd).mul_right (‖x‖ ^ 2)
 40982    apply hs.congr_fun
 40983    intro n
 40984    rw [hnorm n]
 40985    ring
 40986  
 40987  theorem polarizer_cost_of_weight_norm_powers (D : H →L[ℝ] H) (x : H)
 40988      (wi wj : ℝ) (hi : 0 < wi) (hj : 0 < wj)
 40989      (hnorm : ∀ n : ℕ, ‖(D ^ (n + 1)) x‖ ^ 2 =
 40990        ((wi - wj) / (wi + wj)) ^ (2 * (n + 1)) * ‖x‖ ^ 2) :
 40991      polarizerModularCost D x =
 40992        ENNReal.ofReal (((wi - wj) / (wi + wj)) *
 40993          (Real.log wi - Real.log wj) * ‖x‖ ^ 2) := by
 40994    apply polarizer_modular_cost_eq_of_hasSum
 40995    have hs := (polarizer_cost_weights_hasSum wi wj hi hj).mul_right (‖x‖ ^ 2)
 40996    apply hs.congr_fun
 40997    intro n
 40998    rw [hnorm n]
 40999    ring
 41000  
 41001  theorem polarizer_cost_norm_powers_lt_top (D : H →L[ℝ] H) (x : H)
 41002      (d : ℝ) (hd : |d| < 1)
 41003      (hnorm : ∀ n : ℕ,
 41004        ‖(D ^ (n + 1)) x‖ ^ 2 = d ^ (2 * (n + 1)) * ‖x‖ ^ 2) :
 41005      polarizerModularCost D x < ⊤ := by
 41006    rw [polarizer_cost_of_norm_powers D x d hd hnorm]
 41007    exact ENNReal.ofReal_lt_top
 41008  
 41009  end NormPowers
 41010  
 41011  #print axioms polarizer_cost_series_term_nonneg
 41012  #print axioms polarizer_cost_hasSum
 41013  #print axioms polarizer_cost_log_ratio_hasSum
 41014  #print axioms polarizer_weight_ratio_abs_lt_one
 41015  #print axioms polarizer_weight_ratio_identity
 41016  #print axioms polarizer_cost_weights_hasSum
 41017  #print axioms polarizer_cost_scalar_nonneg
 41018  #print axioms polarizer_cost_scalar_ennreal
 41019  #print axioms polarizer_cost_weights_ennreal
 41020  #print axioms polarizer_cost_of_norm_powers
 41021  #print axioms polarizer_cost_of_weight_norm_powers
 41022  #print axioms polarizer_cost_norm_powers_lt_top
 41023  
 41024  end
 41025  end ChatgptAudit.Cost054
 41026  ''',
 41027      "TGLExt/TowerModularCost.lean":
 41028  r'''-- ---------------------------------------------------------------------
 41029  -- PEDRA DA BANCADA CHATGPT — ENTREGA_054 (06-07/09/2026), transposta em 07/09/2026
 41030  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 41031  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 41032  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 41033  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 41034  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 41035  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 41036  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 41037  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 41038  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 41039  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 41040  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 41041  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 41042  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 41043  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 41044  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 41045  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 41046  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 41047  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 41048  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 41049  --     da area (9/10 vs 1377/1250 no 2o par).
 41050  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 41051  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 41052  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 41053  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 41054  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 41055  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 41056  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
````
