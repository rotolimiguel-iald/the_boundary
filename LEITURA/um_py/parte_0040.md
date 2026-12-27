<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 40 de 484 · reading edition, part 40 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 49.271 a 50.676 do um.py; bytes [2849717, 2919790) da fonte (o original exato desta faixa: `curl -L -r 2849717-2919789 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0039.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0041.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0040.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 49271      (fun t : ℝ => (orbitExpectation P (sitePauliX P n) (sitePauliX P m)
 49272        (sitePauliY P n) 0 t).re) 0 0
 49273    simpa only [Function.comp_def, Complex.reCLM_apply, Complex.zero_re] using
 49274      (Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd)
 49275  
 49276  theorem pauli_observable_jacobian_diagonal (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 49277      pauliObservableJacobian P n m = !![2*(2*P.w n-1),0;0,2*(2*P.w m-1)] := by
 49278    simp only [pauliObservableJacobian,(pauli_y_first_axis_derivative P n m).deriv,
 49279      (pauli_y_second_axis_derivative P n m).deriv,
 49280      (pauli_y_first_cross_derivative P h).deriv,
 49281      (pauli_y_second_cross_derivative P h).deriv]
 49282  
 49283  theorem pauli_observable_jacobian_determinant (P : SiteProfile) {n m : ℕ} (h : n≠m) :
 49284      (pauliObservableJacobian P n m).det=4*(2*P.w n-1)*(2*P.w m-1) := by
 49285    rw [pauli_observable_jacobian_diagonal P h,Matrix.det_fin_two]
 49286    simp
 49287    ring
 49288  
 49289  /-- Nontracial axes ensure invertibility, not a prescribed orientation. -/
 49290  theorem pauli_observable_jacobian_nondegenerate (P : SiteProfile) {n m : ℕ} (h : n≠m)
 49291      (hn : P.w n≠1/2) (hm : P.w m≠1/2) :
 49292      (pauliObservableJacobian P n m).det≠0 := by
 49293    rw [pauli_observable_jacobian_determinant P h]
 49294    apply mul_ne_zero
 49295    · apply mul_ne_zero (by norm_num)
 49296      intro hz
 49297      apply hn
 49298      linarith
 49299    · intro hz
 49300      apply hm
 49301      linarith
 49302  
 49303  theorem pauli_observable_jacobian_squared_determinant_positive
 49304      (P : SiteProfile) {n m : ℕ} (h : n≠m)
 49305      (hn : P.w n≠1/2) (hm : P.w m≠1/2) :
 49306      0<((pauliObservableJacobian P n m).det)^2 :=
 49307    sq_pos_of_ne_zero (pauli_observable_jacobian_nondegenerate P h hn hm)
 49308  
 49309  theorem pauli_observable_jacobian_first_tracial (P : SiteProfile) {n m : ℕ} (h : n≠m)
 49310      (hn : P.w n=1/2) : (pauliObservableJacobian P n m).det=0 := by
 49311    rw [pauli_observable_jacobian_determinant P h,hn]
 49312    norm_num
 49313  
 49314  theorem pauli_observable_jacobian_second_tracial (P : SiteProfile) {n m : ℕ} (h : n≠m)
 49315      (hm : P.w m=1/2) : (pauliObservableJacobian P n m).det=0 := by
 49316    rw [pauli_observable_jacobian_determinant P h,hm]
 49317    norm_num
 49318  
 49319  theorem reference_pauli_observable_jacobian :
 49320      pauliObservableJacobian thirdThermalReference 0 1 = !![-2/3,0;0,-2/3] := by
 49321    rw [pauli_observable_jacobian_diagonal thirdThermalReference (by decide)]
 49322    norm_num [thirdThermalReference]
 49323  
 49324  theorem reference_pauli_observable_jacobian_determinant :
 49325      (pauliObservableJacobian thirdThermalReference 0 1).det=4/9 := by
 49326    rw [pauli_observable_jacobian_determinant thirdThermalReference (by decide)]
 49327    norm_num [thirdThermalReference]
 49328  
 49329  theorem tracial_pauli_observable_jacobian {n m : ℕ} (h : n≠m) :
 49330      pauliObservableJacobian halfThermalReference n m=0 := by
 49331    rw [pauli_observable_jacobian_diagonal halfThermalReference h]
 49332    ext i j
 49333    fin_cases i <;> fin_cases j <;> norm_num [halfThermalReference]
 49334  
 49335  #print axioms pauliOrbit
 49336  #print axioms pauliExpectation
 49337  #print axioms pauliYReading
 49338  #print axioms pauliObservableJacobian
 49339  #print axioms pauli_orbit_unitary
 49340  #print axioms pauli_orbit_mem_factor
 49341  #print axioms pauli_expectation_vector_state
 49342  #print axioms pauli_y_reading_origin
 49343  #print axioms pauli_y_first_axis_derivative
 49344  #print axioms pauli_y_second_axis_derivative
 49345  #print axioms pauli_y_first_cross_derivative
 49346  #print axioms pauli_y_second_cross_derivative
 49347  #print axioms pauli_observable_jacobian_diagonal
 49348  #print axioms pauli_observable_jacobian_determinant
 49349  #print axioms pauli_observable_jacobian_nondegenerate
 49350  #print axioms pauli_observable_jacobian_squared_determinant_positive
 49351  #print axioms pauli_observable_jacobian_first_tracial
 49352  #print axioms pauli_observable_jacobian_second_tracial
 49353  #print axioms reference_pauli_observable_jacobian
 49354  #print axioms reference_pauli_observable_jacobian_determinant
 49355  #print axioms tracial_pauli_observable_jacobian
 49356  
 49357  end
 49358  end ChatgptAudit.Observable035
 49359  ''',
 49360      "TGLExt/PauliProbabilityModel.lean":
 49361  r'''-- ---------------------------------------------------------------------
 49362  -- PEDRA DA BANCADA CHATGPT — ENTREGA_035 (06/09/2026), transposta em 06/09/2026
 49363  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 49364  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 49365  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 49366  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 49367  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 49368  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 49369  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 49370  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 49371  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 49372  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 49373  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 49374  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 49375  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 49376  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 49377  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 49378  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 49379  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 49380  -- ---------------------------------------------------------------------
 49381  import TGLExt.UnitaryStateDerivative
 49382  import TGLExt.SitePauliObservables
 49383  
 49384  set_option autoImplicit false
 49385  set_option maxHeartbeats 1800000
 49386  
 49387  namespace ChatgptAudit.Observable035
 49388  open Matrix TGLExt ChatgptAudit ChatgptAudit.Density033
 49389  noncomputable section
 49390  
 49391  def signOutcome (a : Fin 2) : ℝ := if a = 0 then 1 else -1
 49392  
 49393  @[simp]
 49394  theorem sign_outcome_zero : signOutcome 0 = 1 := by norm_num [signOutcome]
 49395  
 49396  @[simp]
 49397  theorem sign_outcome_one : signOutcome 1 = -1 := by norm_num [signOutcome]
 49398  
 49399  theorem sign_outcome_square (a : Fin 2) : signOutcome a ^ 2 = 1 := by
 49400    fin_cases a <;> norm_num [signOutcome]
 49401  
 49402  theorem sign_outcome_sum : ∑ a : Fin 2, signOutcome a = 0 := by
 49403    norm_num [Fin.sum_univ_two, signOutcome]
 49404  
 49405  def pauliYProjectionMatrix (a : Fin 2) : Matrix (Fin 2) (Fin 2) ℂ :=
 49406    (1 / 2 : ℂ) • (1 + (signOutcome a : ℂ) • pauliYMatrix)
 49407  
 49408  def pauliYProjection (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49409      TowerHilbert P →L[ℂ] TowerHilbert P :=
 49410    siteOperator P n (pauliYProjectionMatrix a)
 49411  
 49412  def pauliJointEffect (P : SiteProfile) (n m : ℕ) (z : Fin 2 × Fin 2) :
 49413      TowerHilbert P →L[ℂ] TowerHilbert P :=
 49414    pauliYProjection P n z.1 * pauliYProjection P m z.2
 49415  
 49416  def pauliProbability (P : SiteProfile) (n m : ℕ) (z : Fin 2 × Fin 2) (s t : ℝ) : ℝ :=
 49417    (orbitExpectation P (sitePauliX P n) (sitePauliX P m)
 49418      (pauliJointEffect P n m z) s t).re
 49419  
 49420  theorem pauli_y_matrix_square (a : Fin 2) :
 49421      pauliYProjectionMatrix a * pauliYProjectionMatrix a = pauliYProjectionMatrix a := by
 49422    fin_cases a <;> ext i j <;> fin_cases i <;> fin_cases j <;>
 49423      norm_num [pauliYProjectionMatrix, signOutcome, pauliYMatrix,
 49424        Matrix.mul_apply, Fin.sum_univ_two, Matrix.smul_apply,
 49425        Matrix.add_apply, Matrix.one_apply, smul_eq_mul]
 49426    all_goals ring_nf
 49427    all_goals norm_num [Complex.I_sq]
 49428  
 49429  theorem pauli_y_matrix_star (a : Fin 2) :
 49430      (pauliYProjectionMatrix a)ᴴ = pauliYProjectionMatrix a := by
 49431    fin_cases a <;> ext i j <;> fin_cases i <;> fin_cases j <;>
 49432      norm_num [pauliYProjectionMatrix, signOutcome, pauliYMatrix,
 49433        Matrix.conjTranspose_apply, Matrix.smul_apply,
 49434        Matrix.add_apply, Matrix.one_apply, smul_eq_mul]
 49435  
 49436  theorem pauli_y_matrix_orthogonal {a b : Fin 2} (h : a ≠ b) :
 49437      pauliYProjectionMatrix a * pauliYProjectionMatrix b = 0 := by
 49438    fin_cases a <;> fin_cases b
 49439    all_goals first
 49440      | exact (h rfl).elim
 49441      | (ext i j; fin_cases i <;> fin_cases j <;>
 49442          norm_num [pauliYProjectionMatrix, signOutcome, pauliYMatrix,
 49443            Matrix.mul_apply, Fin.sum_univ_two, Matrix.smul_apply,
 49444            Matrix.add_apply, Matrix.one_apply, Matrix.zero_apply, smul_eq_mul])
 49445    all_goals ring_nf
 49446    all_goals norm_num [Complex.I_sq]
 49447  
 49448  theorem pauli_y_matrix_sum :
 49449      ∑ a : Fin 2, pauliYProjectionMatrix a = 1 := by
 49450    rw [Fin.sum_univ_two]
 49451    ext i j
 49452    fin_cases i <;> fin_cases j <;>
 49453      norm_num [pauliYProjectionMatrix, signOutcome, pauliYMatrix,
 49454        Matrix.smul_apply, Matrix.add_apply, Matrix.one_apply, smul_eq_mul]
 49455  
 49456  theorem pauli_y_matrix_commutator (a : Fin 2) :
 49457      Complex.I • (pauliYProjectionMatrix a * pauliXMatrix -
 49458        pauliXMatrix * pauliYProjectionMatrix a) =
 49459          (signOutcome a : ℂ) • pauliZMatrix := by
 49460    fin_cases a <;> ext i j <;> fin_cases i <;> fin_cases j <;>
 49461      norm_num [pauliYProjectionMatrix, signOutcome, pauliXMatrix, pauliYMatrix, pauliZMatrix,
 49462        Matrix.mul_apply, Matrix.vecMul, dotProduct, Fin.sum_univ_two, Matrix.smul_apply,
 49463        Matrix.add_apply, Matrix.sub_apply, Matrix.one_apply, smul_eq_mul]
 49464    all_goals ring_nf
 49465    all_goals norm_num [Complex.I_sq]
 49466  
 49467  theorem pauli_y_projection_formula (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49468      pauliYProjection P n a =
 49469        (1 / 2 : ℂ) • (1 + (signOutcome a : ℂ) • sitePauliY P n) := by
 49470    unfold pauliYProjection pauliYProjectionMatrix
 49471    rw [site_operator_smul, site_operator_add, site_operator_one, site_operator_smul]
 49472    rfl
 49473  
 49474  theorem pauli_y_projection_isStarProjection (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49475      IsStarProjection (pauliYProjection P n a) := by
 49476    constructor
 49477    · change siteOperator P n (pauliYProjectionMatrix a) *
 49478        siteOperator P n (pauliYProjectionMatrix a) = siteOperator P n (pauliYProjectionMatrix a)
 49479      rw [← siteOperator_mul, pauli_y_matrix_square]
 49480    · change star (siteOperator P n (pauliYProjectionMatrix a)) =
 49481        siteOperator P n (pauliYProjectionMatrix a)
 49482      rw [← siteOperator_star, pauli_y_matrix_star]
 49483  
 49484  theorem pauli_y_projection_mem_factor (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49485      pauliYProjection P n a ∈ theFactorObject P :=
 49486    siteOperator_mem_factor n (pauliYProjectionMatrix a)
 49487  
 49488  theorem pauli_y_projection_orthogonal (P : SiteProfile) (n : ℕ)
 49489      {a b : Fin 2} (h : a ≠ b) :
 49490      pauliYProjection P n a * pauliYProjection P n b = 0 := by
 49491    change siteOperator P n (pauliYProjectionMatrix a) *
 49492      siteOperator P n (pauliYProjectionMatrix b) = 0
 49493    rw [← siteOperator_mul, pauli_y_matrix_orthogonal h]
 49494    exact (siteOperatorLinear P n).map_zero
 49495  
 49496  theorem pauli_y_projection_sum (P : SiteProfile) (n : ℕ) :
 49497      ∑ a : Fin 2, pauliYProjection P n a = 1 := by
 49498    rw [Fin.sum_univ_two]
 49499    change siteOperator P n (pauliYProjectionMatrix 0) +
 49500      siteOperator P n (pauliYProjectionMatrix 1) = 1
 49501    have hs : pauliYProjectionMatrix 0 + pauliYProjectionMatrix 1 = 1 := by
 49502      simpa only [Fin.sum_univ_two] using pauli_y_matrix_sum
 49503    rw [← site_operator_add, hs, site_operator_one]
 49504  
 49505  theorem pauli_y_projection_state (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49506      omegaState P (pauliYProjection P n a) = (1 / 2 : ℂ) := by
 49507    change omegaState P (siteOperator P n (pauliYProjectionMatrix a)) = _
 49508    rw [site_operator_state_diagonal]
 49509    fin_cases a <;>
 49510      norm_num [pauliYProjectionMatrix, signOutcome, pauliYMatrix,
 49511        Matrix.smul_apply, Matrix.add_apply, Matrix.one_apply, smul_eq_mul] <;> ring
 49512  
 49513  theorem pauli_y_projection_commute (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49514      (a b : Fin 2) :
 49515      Commute (pauliYProjection P n a) (pauliYProjection P m b) :=
 49516    siteOperators_commute h (pauliYProjectionMatrix a) (pauliYProjectionMatrix b)
 49517  
 49518  theorem pauli_y_projection_x_commute (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49519      (a : Fin 2) : Commute (pauliYProjection P n a) (sitePauliX P m) :=
 49520    siteOperators_commute h (pauliYProjectionMatrix a) pauliXMatrix
 49521  
 49522  theorem pauli_y_projection_commutator (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49523      Complex.I • (pauliYProjection P n a * sitePauliX P n -
 49524        sitePauliX P n * pauliYProjection P n a) =
 49525          (signOutcome a : ℂ) • sitePauliZ P n := by
 49526    change Complex.I • (siteOperator P n (pauliYProjectionMatrix a) *
 49527      siteOperator P n pauliXMatrix -
 49528      siteOperator P n pauliXMatrix * siteOperator P n (pauliYProjectionMatrix a)) =
 49529        (signOutcome a : ℂ) • siteOperator P n pauliZMatrix
 49530    rw [← siteOperator_mul, ← siteOperator_mul, ← site_operator_sub,
 49531      ← site_operator_smul, pauli_y_matrix_commutator, site_operator_smul]
 49532  
 49533  theorem pauli_y_projection_response (P : SiteProfile) (n : ℕ) (a : Fin 2) :
 49534      Complex.I * omegaState P (pauliYProjection P n a * sitePauliX P n -
 49535        sitePauliX P n * pauliYProjection P n a) =
 49536          ((signOutcome a * (2 * P.w n - 1) : ℝ) : ℂ) := by
 49537    rw [← omega_state_smul, pauli_y_projection_commutator,
 49538      omega_state_smul, site_pauli_z_state]
 49539    push_cast; ring
 49540  
 49541  theorem pauli_joint_effect_isStarProjection (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49542      (z : Fin 2 × Fin 2) : IsStarProjection (pauliJointEffect P n m z) :=
 49543    (pauli_y_projection_isStarProjection P n z.1).mul
 49544      (pauli_y_projection_isStarProjection P m z.2) (pauli_y_projection_commute P h z.1 z.2)
 49545  
 49546  theorem pauli_joint_effect_mem_factor (P : SiteProfile) (n m : ℕ)
 49547      (z : Fin 2 × Fin 2) : pauliJointEffect P n m z ∈ theFactorObject P :=
 49548    (theFactorObject P).mul_mem (pauli_y_projection_mem_factor P n z.1)
 49549      (pauli_y_projection_mem_factor P m z.2)
 49550  
 49551  theorem pauli_joint_effect_positive (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49552      (z : Fin 2 × Fin 2) : (pauliJointEffect P n m z).IsPositive :=
 49553    ContinuousLinearMap.IsPositive.of_isStarProjection (pauli_joint_effect_isStarProjection P h z)
 49554  
 49555  theorem pauli_joint_effect_swap (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49556      (z : Fin 2 × Fin 2) : pauliJointEffect P n m z = pauliJointEffect P m n (z.2, z.1) :=
 49557    (pauli_y_projection_commute P h z.1 z.2).eq
 49558  
 49559  theorem pauli_joint_effect_product (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49560      (z w : Fin 2 × Fin 2) :
 49561      pauliJointEffect P n m z * pauliJointEffect P n m w =
 49562        (pauliYProjection P n z.1 * pauliYProjection P n w.1) *
 49563          (pauliYProjection P m z.2 * pauliYProjection P m w.2) := by
 49564    unfold pauliJointEffect
 49565    calc
 49566      (pauliYProjection P n z.1 * pauliYProjection P m z.2) *
 49567          (pauliYProjection P n w.1 * pauliYProjection P m w.2) =
 49568        pauliYProjection P n z.1 *
 49569          (pauliYProjection P m z.2 * pauliYProjection P n w.1) *
 49570            pauliYProjection P m w.2 := by simp only [mul_assoc]
 49571      _ = pauliYProjection P n z.1 *
 49572          (pauliYProjection P n w.1 * pauliYProjection P m z.2) *
 49573            pauliYProjection P m w.2 := by
 49574        rw [(pauli_y_projection_commute P h.symm z.2 w.1).eq]
 49575      _ = _ := by simp only [mul_assoc]
 49576  
 49577  theorem pauli_joint_effect_orthogonal (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49578      {z w : Fin 2 × Fin 2} (hzw : z ≠ w) :
 49579      pauliJointEffect P n m z * pauliJointEffect P n m w = 0 := by
 49580    rw [pauli_joint_effect_product P h]
 49581    by_cases hfirst : z.1 = w.1
 49582    · have hsecond : z.2 ≠ w.2 := fun he => hzw (Prod.ext hfirst he)
 49583      rw [pauli_y_projection_orthogonal P m hsecond, mul_zero]
 49584    · rw [pauli_y_projection_orthogonal P n hfirst, zero_mul]
 49585  
 49586  theorem pauli_joint_effect_sum (P : SiteProfile) (n m : ℕ) :
 49587      ∑ z : Fin 2 × Fin 2, pauliJointEffect P n m z = 1 := by
 49588    calc
 49589      (∑ z : Fin 2 × Fin 2, pauliJointEffect P n m z) =
 49590          ∑ a : Fin 2, ∑ b : Fin 2, pauliYProjection P n a * pauliYProjection P m b := by
 49591        rw [Fintype.sum_prod_type]
 49592        rfl
 49593      _ = ∑ a : Fin 2, pauliYProjection P n a := by
 49594        apply Finset.sum_congr rfl
 49595        intro a _
 49596        rw [← Finset.mul_sum, pauli_y_projection_sum, mul_one]
 49597      _ = 1 := pauli_y_projection_sum P n
 49598  
 49599  theorem pauli_joint_effect_state (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49600      (z : Fin 2 × Fin 2) : omegaState P (pauliJointEffect P n m z) = (1 / 4 : ℂ) := by
 49601    calc
 49602      omegaState P (pauliJointEffect P n m z) =
 49603          omegaState P (pauliYProjection P n z.1) *
 49604            omegaState P (pauliYProjection P m z.2) :=
 49605        site_operator_product_state P h (pauliYProjectionMatrix z.1) (pauliYProjectionMatrix z.2)
 49606      _ = 1 / 4 := by rw [pauli_y_projection_state, pauli_y_projection_state]; norm_num
 49607  
 49608  theorem star_projection_inner_norm_sq (P : SiteProfile)
 49609      (E : TowerHilbert P →L[ℂ] TowerHilbert P) (hE : IsStarProjection E)
 49610      (v : TowerHilbert P) :
 49611      inner ℂ v (E v) = ((‖E v‖ ^ 2 : ℝ) : ℂ) := by
 49612    have hp := ContinuousLinearMap.adjoint_inner_right E v (E v)
 49613    rw [← ContinuousLinearMap.star_eq_adjoint, hE.isSelfAdjoint.star_eq] at hp
 49614    change inner ℂ v ((E * E) v) = inner ℂ (E v) (E v) at hp
 49615    rw [hE.isIdempotentElem] at hp
 49616    rw [hp, inner_self_eq_norm_sq_to_K, Complex.ofReal_pow]
 49617    rfl
 49618  
 49619  theorem pauli_expectation_norm_sq (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49620      (z : Fin 2 × Fin 2) (s t : ℝ) :
 49621      orbitExpectation P (sitePauliX P n) (sitePauliX P m) (pauliJointEffect P n m z) s t =
 49622        ((‖pauliJointEffect P n m z
 49623          (operatorOrbit P (sitePauliX P n) (sitePauliX P m) s t (hOmega P))‖ ^ 2 : ℝ) : ℂ) := by
 49624    rw [orbit_vector_state]
 49625    exact star_projection_inner_norm_sq P _ (pauli_joint_effect_isStarProjection P h z) _
 49626  
 49627  theorem pauli_probability_norm_sq (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49628      (z : Fin 2 × Fin 2) (s t : ℝ) :
 49629      pauliProbability P n m z s t =
 49630        ‖pauliJointEffect P n m z
 49631          (operatorOrbit P (sitePauliX P n) (sitePauliX P m) s t (hOmega P))‖ ^ 2 := by
 49632    unfold pauliProbability
 49633    rw [pauli_expectation_norm_sq P h]
 49634    rfl
 49635  
 49636  theorem pauli_probability_real (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49637      (z : Fin 2 × Fin 2) (s t : ℝ) :
 49638      orbitExpectation P (sitePauliX P n) (sitePauliX P m) (pauliJointEffect P n m z) s t =
 49639        (pauliProbability P n m z s t : ℂ) := by
 49640    rw [pauli_probability_norm_sq P h]
 49641    exact pauli_expectation_norm_sq P h z s t
 49642  
 49643  theorem pauli_probability_nonnegative (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49644      (z : Fin 2 × Fin 2) (s t : ℝ) : 0 ≤ pauliProbability P n m z s t := by
 49645    rw [pauli_probability_norm_sq P h]
 49646    exact sq_nonneg _
 49647  
 49648  theorem pauli_probability_sum (P : SiteProfile) {n m : ℕ} (_h : n ≠ m) (s t : ℝ) :
 49649      ∑ z : Fin 2 × Fin 2, pauliProbability P n m z s t = 1 := by
 49650    have hs := orbit_expectation_sum P (sitePauliX P n) (sitePauliX P m)
 49651      (pauliJointEffect P n m) s t
 49652    rw [pauli_joint_effect_sum,
 49653      orbit_expectation_one P _ _ (site_pauli_x_selfadjoint P n) (site_pauli_x_selfadjoint P m)] at hs
 49654    simpa only [pauliProbability, Fintype.sum_prod_type, Fin.sum_univ_two,
 49655      Complex.add_re, Complex.one_re] using congrArg Complex.re hs.symm
 49656  
 49657  theorem pauli_probability_origin (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49658      (z : Fin 2 × Fin 2) : pauliProbability P n m z 0 0 = 1 / 4 := by
 49659    rw [pauliProbability, orbit_expectation_origin, pauli_joint_effect_state P h]
 49660    norm_num
 49661  
 49662  theorem pauli_probability_origin_pos (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49663      (z : Fin 2 × Fin 2) : 0 < pauliProbability P n m z 0 0 := by
 49664    rw [pauli_probability_origin P h]
 49665    norm_num
 49666  
 49667  theorem pauli_joint_first_commutator (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49668      (z : Fin 2 × Fin 2) :
 49669      pauliJointEffect P n m z * sitePauliX P n -
 49670        sitePauliX P n * pauliJointEffect P n m z =
 49671          (pauliYProjection P n z.1 * sitePauliX P n -
 49672            sitePauliX P n * pauliYProjection P n z.1) * pauliYProjection P m z.2 := by
 49673    unfold pauliJointEffect
 49674    calc
 49675      (pauliYProjection P n z.1 * pauliYProjection P m z.2) * sitePauliX P n -
 49676          sitePauliX P n * (pauliYProjection P n z.1 * pauliYProjection P m z.2) =
 49677        pauliYProjection P n z.1 * (pauliYProjection P m z.2 * sitePauliX P n) -
 49678          (sitePauliX P n * pauliYProjection P n z.1) * pauliYProjection P m z.2 := by
 49679            simp only [mul_assoc]
 49680      _ = pauliYProjection P n z.1 * (sitePauliX P n * pauliYProjection P m z.2) -
 49681          (sitePauliX P n * pauliYProjection P n z.1) * pauliYProjection P m z.2 := by
 49682            rw [(pauli_y_projection_x_commute P h.symm z.2).eq]
 49683      _ = _ := by simp only [sub_mul, mul_assoc]
 49684  
 49685  theorem pauli_joint_first_response (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49686      (z : Fin 2 × Fin 2) :
 49687      Complex.I * omegaState P (pauliJointEffect P n m z * sitePauliX P n -
 49688        sitePauliX P n * pauliJointEffect P n m z) =
 49689          ((signOutcome z.1 * (2 * P.w n - 1) / 2 : ℝ) : ℂ) := by
 49690    rw [pauli_joint_first_commutator P h]
 49691    have hf := site_operator_product_state P h
 49692      (pauliYProjectionMatrix z.1 * pauliXMatrix - pauliXMatrix * pauliYProjectionMatrix z.1)
 49693      (pauliYProjectionMatrix z.2)
 49694    rw [site_operator_sub, siteOperator_mul, siteOperator_mul] at hf
 49695    change omegaState P
 49696        ((pauliYProjection P n z.1 * sitePauliX P n -
 49697          sitePauliX P n * pauliYProjection P n z.1) * pauliYProjection P m z.2) =
 49698      omegaState P (pauliYProjection P n z.1 * sitePauliX P n -
 49699        sitePauliX P n * pauliYProjection P n z.1) * omegaState P (pauliYProjection P m z.2) at hf
 49700    rw [hf, pauli_y_projection_state, ← mul_assoc, pauli_y_projection_response]
 49701    push_cast; ring
 49702  
 49703  theorem pauli_joint_second_response (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49704      (z : Fin 2 × Fin 2) :
 49705      Complex.I * omegaState P (pauliJointEffect P n m z * sitePauliX P m -
 49706        sitePauliX P m * pauliJointEffect P n m z) =
 49707          ((signOutcome z.2 * (2 * P.w m - 1) / 2 : ℝ) : ℂ) := by
 49708    rw [pauli_joint_effect_swap P h z]
 49709    exact pauli_joint_first_response P h.symm (z.2, z.1)
 49710  
 49711  theorem pauli_probability_first_derivative (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49712      (z : Fin 2 × Fin 2) :
 49713      HasDerivAt (fun s : ℝ => pauliProbability P n m z s 0)
 49714        (signOutcome z.1 * (2 * P.w n - 1) / 2) 0 := by
 49715    have hd := orbit_expectation_first_derivative P (sitePauliX P n) (sitePauliX P m)
 49716      (pauliJointEffect P n m z) (site_pauli_x_selfadjoint P n)
 49717    rw [pauli_joint_first_response P h z] at hd
 49718    have hr := Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd
 49719    simpa only [Function.comp_def, Complex.reCLM_apply, Complex.ofReal_re, pauliProbability] using hr
 49720  
 49721  theorem pauli_probability_second_derivative (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49722      (z : Fin 2 × Fin 2) :
 49723      HasDerivAt (fun t : ℝ => pauliProbability P n m z 0 t)
 49724        (signOutcome z.2 * (2 * P.w m - 1) / 2) 0 := by
 49725    have hd := orbit_expectation_second_derivative P (sitePauliX P n) (sitePauliX P m)
 49726      (pauliJointEffect P n m z) (site_pauli_x_selfadjoint P m)
 49727    rw [pauli_joint_second_response P h z] at hd
 49728    have hr := Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hd
 49729    simpa only [Function.comp_def, Complex.reCLM_apply, Complex.ofReal_re, pauliProbability] using hr
 49730  
 49731  #print axioms signOutcome
 49732  #print axioms sign_outcome_zero
 49733  #print axioms sign_outcome_one
 49734  #print axioms sign_outcome_square
 49735  #print axioms sign_outcome_sum
 49736  #print axioms pauliYProjectionMatrix
 49737  #print axioms pauliYProjection
 49738  #print axioms pauliJointEffect
 49739  #print axioms pauliProbability
 49740  #print axioms pauli_y_matrix_square
 49741  #print axioms pauli_y_matrix_star
 49742  #print axioms pauli_y_matrix_orthogonal
 49743  #print axioms pauli_y_matrix_sum
 49744  #print axioms pauli_y_matrix_commutator
 49745  #print axioms pauli_y_projection_formula
 49746  #print axioms pauli_y_projection_isStarProjection
 49747  #print axioms pauli_y_projection_mem_factor
 49748  #print axioms pauli_y_projection_orthogonal
 49749  #print axioms pauli_y_projection_sum
 49750  #print axioms pauli_y_projection_state
 49751  #print axioms pauli_y_projection_commute
 49752  #print axioms pauli_y_projection_x_commute
 49753  #print axioms pauli_y_projection_commutator
 49754  #print axioms pauli_y_projection_response
 49755  #print axioms pauli_joint_effect_isStarProjection
 49756  #print axioms pauli_joint_effect_mem_factor
 49757  #print axioms pauli_joint_effect_positive
 49758  #print axioms pauli_joint_effect_swap
 49759  #print axioms pauli_joint_effect_product
 49760  #print axioms pauli_joint_effect_orthogonal
 49761  #print axioms pauli_joint_effect_sum
 49762  #print axioms pauli_joint_effect_state
 49763  #print axioms star_projection_inner_norm_sq
 49764  #print axioms pauli_expectation_norm_sq
 49765  #print axioms pauli_probability_norm_sq
 49766  #print axioms pauli_probability_real
 49767  #print axioms pauli_probability_nonnegative
 49768  #print axioms pauli_probability_sum
 49769  #print axioms pauli_probability_origin
 49770  #print axioms pauli_probability_origin_pos
 49771  #print axioms pauli_joint_first_commutator
 49772  #print axioms pauli_joint_first_response
 49773  #print axioms pauli_joint_second_response
 49774  #print axioms pauli_probability_first_derivative
 49775  #print axioms pauli_probability_second_derivative
 49776  end
 49777  end ChatgptAudit.Observable035
 49778  ''',
 49779      "TGLExt/SitePauliObservables.lean":
 49780  r'''-- ---------------------------------------------------------------------
 49781  -- PEDRA DA BANCADA CHATGPT — ENTREGA_035 (06/09/2026), transposta em 06/09/2026
 49782  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 49783  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 49784  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 49785  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 49786  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 49787  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 49788  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 49789  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 49790  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 49791  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 49792  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 49793  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 49794  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 49795  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 49796  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 49797  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 49798  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 49799  -- ---------------------------------------------------------------------
 49800  import TGLExt.SitePhaseCovariance
 49801  import TGLExt.LikelihoodPreparedState
 49802  
 49803  set_option autoImplicit false
 49804  set_option maxHeartbeats 1400000
 49805  
 49806  namespace ChatgptAudit.Observable035
 49807  open Matrix TGLExt ChatgptAudit ChatgptAudit.Cocycle030 ChatgptAudit.Angular034
 49808  open scoped Kronecker
 49809  noncomputable section
 49810  
 49811  def pauliXMatrix : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
 49812  
 49813  def pauliYMatrix : Matrix (Fin 2) (Fin 2) ℂ := !![0, -Complex.I; Complex.I, 0]
 49814  
 49815  def pauliZMatrix : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
 49816  
 49817  def sitePauliX (P : SiteProfile) (n : ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 49818    siteOperator P n pauliXMatrix
 49819  
 49820  def sitePauliY (P : SiteProfile) (n : ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 49821    siteOperator P n pauliYMatrix
 49822  
 49823  def sitePauliZ (P : SiteProfile) (n : ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 49824    siteOperator P n pauliZMatrix
 49825  
 49826  def siteOperatorLinear (P : SiteProfile) (n : ℕ) :
 49827      Matrix (Fin 2) (Fin 2) ℂ →ₗ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 49828    (towerPiLinear P n).comp (lastSiteLinear n)
 49829  
 49830  theorem site_operator_one (P : SiteProfile) (n : ℕ) :
 49831      siteOperator P n (1 : Matrix (Fin 2) (Fin 2) ℂ) = 1 := by
 49832    unfold siteOperator
 49833    rw [last_site_one, towerPi_one]
 49834  
 49835  theorem site_operator_add (P : SiteProfile) (n : ℕ)
 49836      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 49837      siteOperator P n (a + b) = siteOperator P n a + siteOperator P n b :=
 49838    (siteOperatorLinear P n).map_add a b
 49839  
 49840  theorem site_operator_sub (P : SiteProfile) (n : ℕ)
 49841      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 49842      siteOperator P n (a - b) = siteOperator P n a - siteOperator P n b :=
 49843    (siteOperatorLinear P n).map_sub a b
 49844  
 49845  theorem site_operator_smul (P : SiteProfile) (n : ℕ) (c : ℂ)
 49846      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 49847      siteOperator P n (c • a) = c • siteOperator P n a :=
 49848    (siteOperatorLinear P n).map_smul c a
 49849  
 49850  theorem site_operator_state (P : SiteProfile) (n : ℕ)
 49851      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 49852      omegaState P (siteOperator P n a) =
 49853        ∑ i : Fin 2, (siteW (P.w n) i : ℂ) * a i i := by
 49854    cases n with
 49855    | zero =>
 49856      change omegaState P (towerPi P (N := 0) a) = _
 49857      rw [omegaState_pi]
 49858      rfl
 49859    | succ n =>
 49860      change omegaState P (towerPi P (N := n + 1)
 49861        ((1 : Matrix (chainIdx n) (chainIdx n) ℂ) ⊗ₖ a)) = _
 49862      rw [omegaState_pi (P := P) (N := n + 1)
 49863        ((1 : Matrix (chainIdx n) (chainIdx n) ℂ) ⊗ₖ a),
 49864        tState_kron_split P (N := n) (1 : Matrix (chainIdx n) (chainIdx n) ℂ) a,
 49865        tState_one P n, one_mul]
 49866  
 49867  theorem site_operator_state_diagonal (P : SiteProfile) (n : ℕ)
 49868      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 49869      omegaState P (siteOperator P n a) =
 49870        (P.w n : ℂ) * a 0 0 + ((1 - P.w n : ℝ) : ℂ) * a 1 1 := by
 49871    rw [site_operator_state, Fin.sum_univ_two]
 49872    simp only [siteW, ite_true, show (1 : Fin 2) ≠ 0 by decide, ite_false]
 49873  
 49874  theorem site_operator_mem_tail (P : SiteProfile) (N m : ℕ) (h : N ≤ m)
 49875      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 49876      siteOperator P m a ∈ chainTailClosure P N := by
 49877    have hlocal : siteOperator P m a ∈ chainLocalAlgebra P (Set.Ici N) := by
 49878      apply StarAlgebra.subset_adjoin
 49879      exact ⟨m, h, a, rfl⟩
 49880    change siteOperator P m a ∈ StarSubalgebra.centralizer ℂ
 49881      ((StarSubalgebra.centralizer ℂ
 49882        (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) :
 49883        Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 49884    rw [StarSubalgebra.mem_centralizer_iff]
 49885    intro A hA
 49886    have hstarA : star A ∈ StarSubalgebra.centralizer ℂ
 49887        (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 49888      star_mem hA
 49889    change A ∈ StarSubalgebra.centralizer ℂ
 49890      (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) at hA
 49891    rw [StarSubalgebra.mem_centralizer_iff] at hA hstarA
 49892    exact ⟨(hA _ hlocal).1.symm, (hstarA _ hlocal).1.symm⟩
 49893  
 49894  theorem site_operator_tail_factorization (P : SiteProfile) (n : ℕ)
 49895      (a : Matrix (Fin 2) (Fin 2) ℂ)
 49896      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 49897      (hA : A ∈ chainTailClosure P (n + 1)) :
 49898      omegaState P (siteOperator P n a * A) =
 49899        omegaState P (siteOperator P n a) * omegaState P A := by
 49900    have he := expectation_bimodular n (lastSiteMatrix n a) 1 A
 49901      (chain_tail_mem_factor _ hA)
 49902    simp only [towerPi_one, mul_one] at he
 49903    change towerExpectation P n (siteOperator P n a * A) =
 49904      siteOperator P n a * towerExpectation P n A at he
 49905    rw [← expectation_preserves_state n (siteOperator P n a * A), he,
 49906      tail_prefix_expectation_scalar n A hA, mul_smul_comm, mul_one]
 49907    change inner ℂ (hOmega P) (omegaState P A • siteOperator P n a (hOmega P)) = _
 49908    rw [inner_smul_right]
 49909    change omegaState P A * omegaState P (siteOperator P n a) = _
 49910    exact mul_comm _ _
 49911  
 49912  theorem site_operator_product_state_lt (P : SiteProfile) {n m : ℕ} (h : n < m)
 49913      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 49914      omegaState P (siteOperator P n a * siteOperator P m b) =
 49915        omegaState P (siteOperator P n a) * omegaState P (siteOperator P m b) :=
 49916    site_operator_tail_factorization P n a (siteOperator P m b)
 49917      (site_operator_mem_tail P (n + 1) m (Nat.succ_le_of_lt h) b)
 49918  
 49919  theorem site_operator_product_state (P : SiteProfile) {n m : ℕ} (h : n ≠ m)
 49920      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 49921      omegaState P (siteOperator P n a * siteOperator P m b) =
 49922        omegaState P (siteOperator P n a) * omegaState P (siteOperator P m b) := by
 49923    rcases lt_or_gt_of_ne h with hlt | hgt
 49924    · exact site_operator_product_state_lt P hlt a b
 49925    · rw [siteOperators_commute h a b, site_operator_product_state_lt P hgt b a, mul_comm]
 49926  
 49927  theorem pauli_x_conjTranspose : pauliXMatrixᴴ = pauliXMatrix := by
 49928    ext i j
 49929    fin_cases i <;> fin_cases j <;>
 49930      norm_num [pauliXMatrix, Matrix.conjTranspose_apply]
 49931  
 49932  theorem pauli_y_conjTranspose : pauliYMatrixᴴ = pauliYMatrix := by
 49933    ext i j
 49934    fin_cases i <;> fin_cases j <;>
 49935      norm_num [pauliYMatrix, Matrix.conjTranspose_apply]
 49936  
 49937  theorem pauli_z_conjTranspose : pauliZMatrixᴴ = pauliZMatrix := by
 49938    ext i j
 49939    fin_cases i <;> fin_cases j <;>
 49940      norm_num [pauliZMatrix, Matrix.conjTranspose_apply]
 49941  
 49942  theorem pauli_x_square : pauliXMatrix * pauliXMatrix = 1 := by
 49943    ext i j
 49944    fin_cases i <;> fin_cases j <;>
 49945      norm_num [pauliXMatrix, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]
 49946  
 49947  theorem pauli_y_square : pauliYMatrix * pauliYMatrix = 1 := by
 49948    ext i j
 49949    fin_cases i <;> fin_cases j <;>
 49950      norm_num [pauliYMatrix, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]
 49951  
 49952  theorem pauli_z_square : pauliZMatrix * pauliZMatrix = 1 := by
 49953    ext i j
 49954    fin_cases i <;> fin_cases j <;>
 49955      norm_num [pauliZMatrix, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]
 49956  
 49957  theorem pauli_xy : pauliXMatrix * pauliYMatrix = Complex.I • pauliZMatrix := by
 49958    ext i j
 49959    fin_cases i <;> fin_cases j <;>
 49960      norm_num [pauliXMatrix, pauliYMatrix, pauliZMatrix,
 49961        Matrix.mul_apply, Fin.sum_univ_two, Matrix.smul_apply, smul_eq_mul]
 49962  
 49963  theorem pauli_yx : pauliYMatrix * pauliXMatrix = (-Complex.I) • pauliZMatrix := by
 49964    ext i j
 49965    fin_cases i <;> fin_cases j <;>
 49966      norm_num [pauliXMatrix, pauliYMatrix, pauliZMatrix,
 49967        Matrix.mul_apply, Fin.sum_univ_two, Matrix.smul_apply, smul_eq_mul]
 49968  
 49969  theorem pauli_z_projection :
 49970      pauliZMatrix = (2 : ℂ) • Matrix.single (0 : Fin 2) 0 (1 : ℂ) - 1 := by
 49971    ext i j
 49972    fin_cases i <;> fin_cases j <;>
 49973      norm_num [pauliZMatrix, Matrix.single_apply, Matrix.smul_apply,
 49974        Matrix.sub_apply, Matrix.one_apply, smul_eq_mul]
 49975  
 49976  theorem site_pauli_x_mem_factor (P : SiteProfile) (n : ℕ) :
 49977      sitePauliX P n ∈ theFactorObject P := siteOperator_mem_factor n pauliXMatrix
 49978  
 49979  theorem site_pauli_y_mem_factor (P : SiteProfile) (n : ℕ) :
 49980      sitePauliY P n ∈ theFactorObject P := siteOperator_mem_factor n pauliYMatrix
 49981  
 49982  theorem site_pauli_z_mem_factor (P : SiteProfile) (n : ℕ) :
 49983      sitePauliZ P n ∈ theFactorObject P := siteOperator_mem_factor n pauliZMatrix
 49984  
 49985  theorem site_pauli_x_selfadjoint (P : SiteProfile) (n : ℕ) :
 49986      IsSelfAdjoint (sitePauliX P n) := by
 49987    change star (siteOperator P n pauliXMatrix) = siteOperator P n pauliXMatrix
 49988    rw [← siteOperator_star, pauli_x_conjTranspose]
 49989  
 49990  theorem site_pauli_y_selfadjoint (P : SiteProfile) (n : ℕ) :
 49991      IsSelfAdjoint (sitePauliY P n) := by
 49992    change star (siteOperator P n pauliYMatrix) = siteOperator P n pauliYMatrix
 49993    rw [← siteOperator_star, pauli_y_conjTranspose]
 49994  
 49995  theorem site_pauli_z_selfadjoint (P : SiteProfile) (n : ℕ) :
 49996      IsSelfAdjoint (sitePauliZ P n) := by
 49997    change star (siteOperator P n pauliZMatrix) = siteOperator P n pauliZMatrix
 49998    rw [← siteOperator_star, pauli_z_conjTranspose]
 49999  
 50000  theorem site_pauli_x_square (P : SiteProfile) (n : ℕ) :
 50001      sitePauliX P n * sitePauliX P n = 1 := by
 50002    change siteOperator P n pauliXMatrix * siteOperator P n pauliXMatrix = 1
 50003    rw [← siteOperator_mul, pauli_x_square, site_operator_one]
 50004  
 50005  theorem site_pauli_y_square (P : SiteProfile) (n : ℕ) :
 50006      sitePauliY P n * sitePauliY P n = 1 := by
 50007    change siteOperator P n pauliYMatrix * siteOperator P n pauliYMatrix = 1
 50008    rw [← siteOperator_mul, pauli_y_square, site_operator_one]
 50009  
 50010  theorem site_pauli_z_square (P : SiteProfile) (n : ℕ) :
 50011      sitePauliZ P n * sitePauliZ P n = 1 := by
 50012    change siteOperator P n pauliZMatrix * siteOperator P n pauliZMatrix = 1
 50013    rw [← siteOperator_mul, pauli_z_square, site_operator_one]
 50014  
 50015  theorem site_pauli_xy (P : SiteProfile) (n : ℕ) :
 50016      sitePauliX P n * sitePauliY P n = Complex.I • sitePauliZ P n := by
 50017    change siteOperator P n pauliXMatrix * siteOperator P n pauliYMatrix =
 50018      Complex.I • siteOperator P n pauliZMatrix
 50019    rw [← siteOperator_mul, pauli_xy, site_operator_smul]
 50020  
 50021  theorem site_pauli_yx (P : SiteProfile) (n : ℕ) :
 50022      sitePauliY P n * sitePauliX P n = (-Complex.I) • sitePauliZ P n := by
 50023    change siteOperator P n pauliYMatrix * siteOperator P n pauliXMatrix =
 50024      (-Complex.I) • siteOperator P n pauliZMatrix
 50025    rw [← siteOperator_mul, pauli_yx, site_operator_smul]
 50026  
 50027  theorem site_pauli_z_projection (P : SiteProfile) (n : ℕ) :
 50028      sitePauliZ P n = (2 : ℂ) • siteZeroProjection P n - 1 := by
 50029    unfold sitePauliZ
 50030    rw [pauli_z_projection, site_operator_sub, site_operator_smul, site_operator_one]
 50031    rfl
 50032  
 50033  theorem site_pauli_x_state (P : SiteProfile) (n : ℕ) :
 50034      omegaState P (sitePauliX P n) = 0 := by
 50035    rw [sitePauliX, site_operator_state_diagonal]
 50036    simp [pauliXMatrix]
 50037  
 50038  theorem site_pauli_y_state (P : SiteProfile) (n : ℕ) :
 50039      omegaState P (sitePauliY P n) = 0 := by
 50040    rw [sitePauliY, site_operator_state_diagonal]
 50041    simp [pauliYMatrix]
 50042  
 50043  theorem site_pauli_z_state (P : SiteProfile) (n : ℕ) :
 50044      omegaState P (sitePauliZ P n) = ((2 * P.w n - 1 : ℝ) : ℂ) := by
 50045    rw [sitePauliZ, site_operator_state_diagonal]
 50046    simp only [pauliZMatrix, Matrix.of_apply, Matrix.cons_val_zero,
 50047      Matrix.cons_val_one, mul_one, mul_neg]
 50048    push_cast
 50049    ring
 50050  
 50051  theorem site_pauli_yx_commutator (P : SiteProfile) (n : ℕ) :
 50052      Complex.I • (sitePauliY P n * sitePauliX P n -
 50053        sitePauliX P n * sitePauliY P n) = (2 : ℂ) • sitePauliZ P n := by
 50054    rw [site_pauli_yx, site_pauli_xy, ← sub_smul, smul_smul]
 50055    congr 1
 50056    norm_num [mul_sub]
 50057  
 50058  theorem site_pauli_y_response (P : SiteProfile) (n : ℕ) :
 50059      Complex.I * omegaState P (sitePauliY P n * sitePauliX P n -
 50060        sitePauliX P n * sitePauliY P n) = ((2 * (2 * P.w n - 1) : ℝ) : ℂ) := by
 50061    rw [← ChatgptAudit.Density033.omega_state_smul, site_pauli_yx_commutator,
 50062      ChatgptAudit.Density033.omega_state_smul, site_pauli_z_state]
 50063    push_cast; ring
 50064  
 50065  theorem site_pauli_xy_commute (P : SiteProfile) {n m : ℕ} (h : n ≠ m) :
 50066      Commute (sitePauliX P n) (sitePauliY P m) :=
 50067    siteOperators_commute h pauliXMatrix pauliYMatrix
 50068  
 50069  theorem site_pauli_xx_commute (P : SiteProfile) {n m : ℕ} (h : n ≠ m) :
 50070      Commute (sitePauliX P n) (sitePauliX P m) :=
 50071    siteOperators_commute h pauliXMatrix pauliXMatrix
 50072  
 50073  theorem site_pauli_yy_commute (P : SiteProfile) {n m : ℕ} (h : n ≠ m) :
 50074      Commute (sitePauliY P n) (sitePauliY P m) :=
 50075    siteOperators_commute h pauliYMatrix pauliYMatrix
 50076  
 50077  #print axioms pauliXMatrix
 50078  #print axioms pauliYMatrix
 50079  #print axioms pauliZMatrix
 50080  #print axioms sitePauliX
 50081  #print axioms sitePauliY
 50082  #print axioms sitePauliZ
 50083  #print axioms siteOperatorLinear
 50084  #print axioms site_operator_one
 50085  #print axioms site_operator_add
 50086  #print axioms site_operator_sub
 50087  #print axioms site_operator_smul
 50088  #print axioms site_operator_state
 50089  #print axioms site_operator_state_diagonal
 50090  #print axioms site_operator_mem_tail
 50091  #print axioms site_operator_tail_factorization
 50092  #print axioms site_operator_product_state_lt
 50093  #print axioms site_operator_product_state
 50094  #print axioms pauli_x_conjTranspose
 50095  #print axioms pauli_y_conjTranspose
 50096  #print axioms pauli_z_conjTranspose
 50097  #print axioms pauli_x_square
 50098  #print axioms pauli_y_square
 50099  #print axioms pauli_z_square
 50100  #print axioms pauli_xy
 50101  #print axioms pauli_yx
 50102  #print axioms pauli_z_projection
 50103  #print axioms site_pauli_x_mem_factor
 50104  #print axioms site_pauli_y_mem_factor
 50105  #print axioms site_pauli_z_mem_factor
 50106  #print axioms site_pauli_x_selfadjoint
 50107  #print axioms site_pauli_y_selfadjoint
 50108  #print axioms site_pauli_z_selfadjoint
 50109  #print axioms site_pauli_x_square
 50110  #print axioms site_pauli_y_square
 50111  #print axioms site_pauli_z_square
 50112  #print axioms site_pauli_xy
 50113  #print axioms site_pauli_yx
 50114  #print axioms site_pauli_z_projection
 50115  #print axioms site_pauli_x_state
 50116  #print axioms site_pauli_y_state
 50117  #print axioms site_pauli_z_state
 50118  #print axioms site_pauli_yx_commutator
 50119  #print axioms site_pauli_y_response
 50120  #print axioms site_pauli_xy_commute
 50121  #print axioms site_pauli_xx_commute
 50122  #print axioms site_pauli_yy_commute
 50123  end
 50124  end ChatgptAudit.Observable035
 50125  ''',
 50126      "TGLExt/UnitaryStateDerivative.lean":
 50127  r'''-- ---------------------------------------------------------------------
 50128  -- PEDRA DA BANCADA CHATGPT — ENTREGA_035 (06/09/2026), transposta em 06/09/2026
 50129  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 50130  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 50131  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 50132  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 50133  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 50134  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 50135  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 50136  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 50137  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 50138  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 50139  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 50140  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 50141  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 50142  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 50143  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 50144  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 50145  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 50146  -- ---------------------------------------------------------------------
 50147  import TGLExt.AngularAreaObservability
 50148  import Mathlib.Analysis.InnerProductSpace.Positive
 50149  
 50150  set_option autoImplicit false
 50151  set_option maxHeartbeats 1400000
 50152  namespace ChatgptAudit.Observable035
 50153  open TGLExt ChatgptAudit ChatgptAudit.Angular034 ChatgptAudit.Cocycle030
 50154    ChatgptAudit.Density033
 50155  noncomputable section
 50156  
 50157  local instance inst_UnitaryStateDerivative_normedAlgebra (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 50158    NormedAlgebra.restrictScalars ℚ ℂ _
 50159  
 50160  local instance inst_UnitaryStateDerivative_scalarTower (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 50161    IsScalarTower.restrictScalars ℚ ℂ _
 50162  
 50163  def omegaContinuous (P : SiteProfile) :
 50164      (TowerHilbert P →L[ℂ] TowerHilbert P) →L[ℂ] ℂ :=
 50165    (innerSL ℂ (hOmega P)).comp (ContinuousLinearMap.apply ℂ (TowerHilbert P) (hOmega P))
 50166  
 50167  theorem omega_continuous_apply (P : SiteProfile)
 50168      (B : TowerHilbert P →L[ℂ] TowerHilbert P) : omegaContinuous P B=omegaState P B := rfl
 50169  
 50170  theorem bounded_phase_star (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 50171      (hA : IsSelfAdjoint A) (s : ℝ) :
 50172      star (boundedPhase P A s)=boundedPhase P A (-s) := by
 50173    simp only [boundedPhase,NormedSpace.star_exp,star_smul,hA.star_eq,star_mul,Complex.star_def,
 50174      Complex.conj_ofReal,Complex.conj_I,Complex.ofReal_neg,neg_mul]
 50175    congr 1
 50176    congr 1
 50177    ring
 50178  
 50179  theorem bounded_phase_mem_factor (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 50180      (hA : A∈theFactorObject P) (s : ℝ) :
 50181      boundedPhase P A s∈theFactorObject P := by
 50182    apply NormedSpace.exp_mem (R := ℂ) (s := (theFactorObject P).toStarSubalgebra)
 50183      (factor_norm_closed P)
 50184    exact (theFactorObject P).toStarSubalgebra.smul_mem hA _
 50185  
 50186  def unitaryConjugation (P : SiteProfile) (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (s : ℝ) :
 50187      TowerHilbert P →L[ℂ] TowerHilbert P :=
 50188    star (boundedPhase P A s)*B*boundedPhase P A s
 50189  
 50190  theorem unitary_conjugation_derivative_zero (P : SiteProfile)
 50191      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) :
 50192      HasDerivAt (unitaryConjugation P A B) (Complex.I • (B*A-A*B)) 0 := by
 50193    have hp := bounded_phase_derivative_zero P A
 50194    have hn : HasDerivAt (fun s : ℝ => boundedPhase P A (-s)) (-(Complex.I • A)) 0 := by
 50195      have hf : boundedPhase P (-A)=(fun s : ℝ => boundedPhase P A (-s)) := by
 50196        funext s
 50197        simp only [boundedPhase,Complex.ofReal_neg,neg_mul,neg_smul,smul_neg]
 50198      simpa only [hf,smul_neg] using bounded_phase_derivative_zero P (-A)
 50199    have hh := (hn.mul_const B).mul hp
 50200    have hf : (fun s : ℝ => boundedPhase P A (-s)*B*boundedPhase P A s)=unitaryConjugation P A B := by
 50201      funext s
 50202      simp only [unitaryConjugation,bounded_phase_star P A hA]
 50203    change HasDerivAt (fun s : ℝ => boundedPhase P A (-s)*B*boundedPhase P A s) _ 0 at hh
 50204    rw [hf] at hh
 50205    simpa only [neg_zero,bounded_phase_zero,one_mul,mul_one,neg_mul,smul_mul_assoc,mul_smul_comm,
 50206      smul_sub,sub_eq_add_neg,smul_add,smul_neg,add_comm] using hh
 50207  
 50208  theorem unitary_expectation_derivative_zero (P : SiteProfile)
 50209      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) :
 50210      HasDerivAt (fun s : ℝ => omegaState P (unitaryConjugation P A B s))
 50211        (Complex.I*omegaState P (B*A-A*B)) 0 := by
 50212    have h := (omegaContinuous P).restrictScalars ℝ |>.hasFDerivAt.comp_hasDerivAt
 50213      0 (unitary_conjugation_derivative_zero P A B hA)
 50214    simpa only [ContinuousLinearMap.coe_comp,ContinuousLinearMap.coe_restrictScalars',
 50215      Function.comp_def,omega_continuous_apply,omega_state_smul] using h
 50216  
 50217  def operatorOrbit (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) :
 50218      TowerHilbert P →L[ℂ] TowerHilbert P :=
 50219    boundedPhase P A s*boundedPhase P C t
 50220  
 50221  def orbitExpectation (P : SiteProfile) (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) : ℂ :=
 50222    omegaState P (star (operatorOrbit P A C s t)*B*operatorOrbit P A C s t)
 50223  
 50224  theorem orbit_unitary (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 50225      (hA : IsSelfAdjoint A) (hC : IsSelfAdjoint C) (s t : ℝ) :
 50226      operatorOrbit P A C s t∈unitary _ :=
 50227    mul_mem (bounded_phase_unitary P A hA s) (bounded_phase_unitary P C hC t)
 50228  
 50229  theorem orbit_mem_factor (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 50230      (hA : A∈theFactorObject P) (hC : C∈theFactorObject P) (s t : ℝ) :
 50231      operatorOrbit P A C s t∈theFactorObject P :=
 50232    (theFactorObject P).mul_mem (bounded_phase_mem_factor P A hA s) (bounded_phase_mem_factor P C hC t)
 50233  
 50234  theorem orbit_origin (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P) :
 50235      operatorOrbit P A C 0 0=1 := by simp [operatorOrbit,bounded_phase_zero]
 50236  
 50237  theorem orbit_expectation_origin (P : SiteProfile)
 50238      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 50239      orbitExpectation P A C B 0 0=omegaState P B := by
 50240    simp [orbitExpectation,orbit_origin]
 50241  
 50242  theorem orbit_expectation_first_derivative (P : SiteProfile)
 50243      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) :
 50244      HasDerivAt (fun s : ℝ => orbitExpectation P A C B s 0)
 50245        (Complex.I*omegaState P (B*A-A*B)) 0 := by
 50246    simpa only [orbitExpectation,operatorOrbit,bounded_phase_zero,mul_one,unitaryConjugation] using
 50247      unitary_expectation_derivative_zero P A B hA
 50248  
 50249  theorem orbit_expectation_second_derivative (P : SiteProfile)
 50250      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (hC : IsSelfAdjoint C) :
 50251      HasDerivAt (fun t : ℝ => orbitExpectation P A C B 0 t)
 50252        (Complex.I*omegaState P (B*C-C*B)) 0 := by
 50253    simpa only [orbitExpectation,operatorOrbit,bounded_phase_zero,one_mul,unitaryConjugation] using
 50254      unitary_expectation_derivative_zero P C B hC
 50255  
 50256  theorem orbit_vector_state (P : SiteProfile)
 50257      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) :
 50258      orbitExpectation P A C B s t=
 50259        inner ℂ (operatorOrbit P A C s t (hOmega P)) (B (operatorOrbit P A C s t (hOmega P))) := by
 50260    rw [orbitExpectation,mul_assoc,omega_product_inner,star_star]
 50261    rfl
 50262  
 50263  theorem orbit_vector_norm (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 50264      (hA : IsSelfAdjoint A) (hC : IsSelfAdjoint C) (s t : ℝ) :
 50265      ‖operatorOrbit P A C s t (hOmega P)‖=1 := by
 50266    rw [ContinuousLinearMap.norm_map_of_mem_unitary (orbit_unitary P A C hA hC s t)]
 50267    exact hOmega_norm
 50268  
 50269  theorem orbit_expectation_one (P : SiteProfile) (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 50270      (hA : IsSelfAdjoint A) (hC : IsSelfAdjoint C) (s t : ℝ) :
 50271      orbitExpectation P A C 1 s t=1 := by
 50272    rw [orbit_vector_state]
 50273    simp only [one_apply_eq_self,inner_self_eq_norm_sq_to_K,orbit_vector_norm P A C hA hC]
 50274    norm_num
 50275  
 50276  theorem orbit_expectation_nonnegative (P : SiteProfile)
 50277      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (hB : B.IsPositive) (s t : ℝ) :
 50278      0≤(orbitExpectation P A C B s t).re := by
 50279    rw [orbit_vector_state]
 50280    exact hB.re_inner_nonneg_right _
 50281  
 50282  theorem orbit_expectation_add (P : SiteProfile)
 50283      (A C B D : TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) :
 50284      orbitExpectation P A C (B+D) s t=orbitExpectation P A C B s t+orbitExpectation P A C D s t := by
 50285    simp only [orbit_vector_state,_root_.add_apply,inner_add_right]
 50286  
 50287  theorem orbit_expectation_smul (P : SiteProfile)
 50288      (A C B : TowerHilbert P →L[ℂ] TowerHilbert P) (z : ℂ) (s t : ℝ) :
 50289      orbitExpectation P A C (z • B) s t=z*orbitExpectation P A C B s t := by
 50290    simp only [orbit_vector_state,_root_.smul_apply,inner_smul_right]
 50291  
 50292  theorem orbit_expectation_sum (P : SiteProfile)
 50293      (A C : TowerHilbert P →L[ℂ] TowerHilbert P) {ι : Type} [Fintype ι]
 50294      (B : ι → TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) :
 50295      orbitExpectation P A C (∑ i, B i) s t=∑ i, orbitExpectation P A C (B i) s t := by
 50296    simp only [orbit_vector_state,_root_.sum_apply,inner_sum]
 50297  
 50298  #print axioms omegaContinuous
 50299  #print axioms omega_continuous_apply
 50300  #print axioms bounded_phase_star
 50301  #print axioms bounded_phase_mem_factor
 50302  #print axioms unitaryConjugation
 50303  #print axioms unitary_conjugation_derivative_zero
 50304  #print axioms unitary_expectation_derivative_zero
 50305  #print axioms operatorOrbit
 50306  #print axioms orbitExpectation
 50307  #print axioms orbit_unitary
 50308  #print axioms orbit_mem_factor
 50309  #print axioms orbit_origin
 50310  #print axioms orbit_expectation_origin
 50311  #print axioms orbit_expectation_first_derivative
 50312  #print axioms orbit_expectation_second_derivative
 50313  #print axioms orbit_vector_state
 50314  #print axioms orbit_vector_norm
 50315  #print axioms orbit_expectation_one
 50316  #print axioms orbit_expectation_nonnegative
 50317  #print axioms orbit_expectation_add
 50318  #print axioms orbit_expectation_smul
 50319  #print axioms orbit_expectation_sum
 50320  end
 50321  end ChatgptAudit.Observable035
 50322  ''',
 50323      "TGLExt/OpticalTidalScreen.lean":
 50324  r'''-- ---------------------------------------------------------------------
 50325  -- PEDRA DA BANCADA CHATGPT — ENTREGA_036 (06/09/2026), transposta em 06/09/2026
 50326  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 50327  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 50328  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 50329  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 50330  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 50331  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 50332  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 50333  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 50334  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 50335  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 50336  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 50337  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 50338  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 50339  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 50340  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 50341  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 50342  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 50343  -- ---------------------------------------------------------------------
 50344  import TGLExt.PlaneWaveCurvature
 50345  
 50346  set_option autoImplicit false
 50347  set_option maxHeartbeats 8000000
 50348  set_option maxRecDepth 4096
 50349  
 50350  namespace ChatgptAudit.Optical036
 50351  open Matrix TGLExt ChatgptAudit ChatgptAudit.Wave029 ChatgptAudit.Screen015
 50352  noncomputable section
 50353  
 50354  /-- The affine normalization is waveCovector(d) = 1. -/
 50355  def centralNullDirection : Coordinate4 := ![1/2,0,0,1/2]
 50356  
 50357  def centralNullCurve (t : ℝ) : Coordinate4 := t • centralNullDirection
 50358  
 50359  def transverseScreenVector (i : Fin 2) : Coordinate4 :=
 50360    ![![0,1,0,0], ![0,0,1,0]] i
 50361  
 50362  def transverseScreenColumns : ScreenVectors :=
 50363    fun r i => transverseScreenVector i r
 50364  
 50365  /-- R(u,v)w, with R_ij = partial_i Gamma_j - partial_j Gamma_i + [Gamma_i,Gamma_j]. -/
 50366  def curvatureAction (Gamma : ConnectionField4) (x u v w : Coordinate4) : Coordinate4 :=
 50367    ∑ i, ∑ j, (u i * v j) • ((coordinateCurvature Gamma x i j).mulVec w)
 50368  
 50369  /-- K(e_j) = R(e_j,d)d. The minus sign uses the positive metric on the spacelike screen.
 50370  The associated Jacobi equation has the convention J'' + K J = 0. -/
 50371  def opticalTidalMatrix (a c : ℝ) (x : Coordinate4) : ScreenMatrix :=
 50372    fun i j => -tensorPair (frameMetricField (waveSolder a c) x)
 50373      (transverseScreenVector i)
 50374      (curvatureAction (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x
 50375        (transverseScreenVector j) centralNullDirection centralNullDirection)
 50376  
 50377  def opticalTidalTraceFree (a c : ℝ) (x : Coordinate4) : ScreenMatrix :=
 50378    opticalTidalMatrix a c x - (Matrix.trace (opticalTidalMatrix a c x)/2) • 1
 50379  
 50380  /-- Squared Frobenius norm in the displayed orthonormal screen. -/
 50381  def opticalTidalTraceFreeNormSq (a c : ℝ) (x : Coordinate4) : ℝ :=
 50382    Matrix.trace ((opticalTidalTraceFree a c x)ᵀ * opticalTidalTraceFree a c x)
 50383  
 50384  theorem central_direction_frequency :
 50385      dotProduct waveCovector centralNullDirection = 1 := by
 50386    norm_num [waveCovector,centralNullDirection,dotProduct,Fin.sum_univ_four,
 50387      Matrix.cons_val_two,Matrix.cons_val_three]
 50388  
 50389  theorem central_direction_nonzero : centralNullDirection ≠ 0 := by
 50390    intro h
 50391    have hh := congrArg (fun v : Coordinate4 => v 0) h
 50392    norm_num [centralNullDirection] at hh
 50393  
 50394  theorem central_curve_metric (a c t : ℝ) :
 50395      frameMetricField (waveSolder a c) (centralNullCurve t) = eta4 := by
 50396    rw [wave_metric_formula]
 50397    simp [waveProfile,centralNullCurve,centralNullDirection,Matrix.cons_val_two]
 50398  
 50399  theorem central_curve_null (a c t : ℝ) :
 50400      tensorQuad (frameMetricField (waveSolder a c) (centralNullCurve t))
 50401        centralNullDirection = 0 := by
 50402    rw [central_curve_metric]
 50403    norm_num [tensorQuad,centralNullDirection,eta4,Matrix.mulVec,dotProduct,
 50404      Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,
 50405      Fin.isValue]
 50406  
 50407  theorem central_curve_derivative (t : ℝ) :
 50408      HasDerivAt centralNullCurve centralNullDirection t := by
 50409    change HasDerivAt (fun s : ℝ => s • centralNullDirection) centralNullDirection t
 50410    simpa only [one_smul,id_eq] using
 50411      (hasDerivAt_id t).smul_const centralNullDirection
 50412  
 50413  theorem central_curve_connection_zero (a c t : ℝ) :
 50414      frameLeviCivita (waveSolder a c) (waveInverseSolder a c) (centralNullCurve t) = 0 := by
 50415    rw [wave_levi_civita]
 50416    ext i r j
 50417    fin_cases i <;> fin_cases r <;> fin_cases j <;>
 50418      norm_num [waveConnection,waveTransverse,waveCovector,waveRaised,
 50419        centralNullCurve,centralNullDirection,Matrix.cons_val_two,Matrix.cons_val_three,
 50420        Fin.isValue]
 50421  
 50422  theorem central_curve_acceleration_zero (a c t : ℝ) :
 50423      sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 50424        (centralNullCurve t) centralNullDirection = 0 := by
 50425    simp [sprayAcceleration,connectionAlong,central_curve_connection_zero]
 50426  
 50427  /-- The actual position and velocity equations for the Levi-Civita geodesic. -/
 50428  theorem central_curve_geodesic (a c t : ℝ) :
 50429      HasDerivAt centralNullCurve centralNullDirection t ∧
 50430      HasDerivAt (fun _ : ℝ => centralNullDirection)
 50431        (sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 50432          (centralNullCurve t) centralNullDirection) t := by
 50433    constructor
 50434    · exact central_curve_derivative t
 50435    · rw [central_curve_acceleration_zero]
 50436      exact hasDerivAt_const t centralNullDirection
 50437  
 50438  theorem transverse_screen_null_orthogonal (a c t : ℝ) (i : Fin 2) :
 50439      tensorPair (frameMetricField (waveSolder a c) (centralNullCurve t))
 50440        centralNullDirection (transverseScreenVector i) = 0 := by
 50441    rw [central_curve_metric]
 50442    fin_cases i <;>
 50443      norm_num [tensorPair,centralNullDirection,transverseScreenVector,eta4,
 50444        Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,
 50445        Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue]
 50446  
 50447  theorem transverse_screen_gram (a c : ℝ) (x : Coordinate4) :
 50448      screenGram (frameMetricField (waveSolder a c) x) transverseScreenColumns =
 50449        -(1 : ScreenMatrix) := by
 50450    rw [wave_metric_formula]
 50451    ext i j
 50452    fin_cases i <;> fin_cases j <;>
 50453      norm_num [screenGram,transverseScreenColumns,transverseScreenVector,
 50454        eta4,waveCovector,Matrix.vecMulVec,Matrix.mul_apply,Fin.sum_univ_four,
 50455        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,
 50456        Matrix.one_apply,Fin.isValue]
 50457  
 50458  /-- The contraction uses the full Riemann tensor of the existing Levi-Civita connection. -/
 50459  theorem optical_tidal_action (a c : ℝ) (x : Coordinate4) (i : Fin 2) :
 50460      curvatureAction (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x
 50461        (transverseScreenVector i) centralNullDirection centralNullDirection =
 50462          (if i=0 then a else c) • transverseScreenVector i := by
 50463    rw [wave_levi_civita]
 50464    ext r
 50465    fin_cases i <;> fin_cases r <;>
 50466      norm_num [curvatureAction,wave_curvature_formula,transverseScreenVector,
 50467        centralNullDirection,Matrix.mulVec,dotProduct,Fin.sum_univ_four,
 50468        waveConnection,waveTransverse,waveCovector,waveRaised,Pi.single_apply,
 50469        Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue] <;>
 50470      norm_num [Fin.ext_iff] <;> ring
 50471  
 50472  theorem optical_tidal_diagonal (a c : ℝ) (x : Coordinate4) :
 50473      opticalTidalMatrix a c x = !![a,0;0,c] := by
 50474    ext i j
 50475    simp only [opticalTidalMatrix,optical_tidal_action,wave_metric_formula]
 50476    fin_cases i <;> fin_cases j <;>
 50477      norm_num [tensorPair,transverseScreenVector,eta4,waveCovector,
 50478        Matrix.vecMulVec,Matrix.mulVec,dotProduct,Fin.sum_univ_four,
 50479        Matrix.cons_val_two,Matrix.cons_val_three,Matrix.diagonal_apply,Fin.isValue]
 50480  
 50481  theorem optical_tidal_trace (a c : ℝ) (x : Coordinate4) :
 50482      Matrix.trace (opticalTidalMatrix a c x) = a+c := by
 50483    rw [optical_tidal_diagonal]
 50484    simp [Matrix.trace]
 50485  
 50486  /-- The trace is the Ricci contraction in the same normalized null direction. -/
 50487  theorem optical_tidal_trace_eq_ricci (a c : ℝ) (x : Coordinate4) :
 50488      Matrix.trace (opticalTidalMatrix a c x) =
 50489        tensorQuad (coordinateRicci
 50490          (frameLeviCivita (waveSolder a c) (waveInverseSolder a c)) x)
 50491          centralNullDirection := by
 50492    rw [optical_tidal_trace,wave_ricci]
 50493    norm_num [tensorQuad,centralNullDirection,waveCovector,Matrix.vecMulVec,
 50494      Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 50495    ring
 50496  
 50497  theorem optical_tidal_tracefree_diagonal (a c : ℝ) (x : Coordinate4) :
 50498      opticalTidalTraceFree a c x = !![(a-c)/2,0;0,(c-a)/2] := by
 50499    unfold opticalTidalTraceFree
 50500    rw [optical_tidal_trace,optical_tidal_diagonal]
 50501    ext i j
 50502    fin_cases i <;> fin_cases j <;>
 50503      norm_num [Matrix.one_apply,Matrix.diagonal_apply,Fin.isValue] <;> ring
 50504  
 50505  theorem optical_tidal_tracefree_norm_sq (a c : ℝ) (x : Coordinate4) :
 50506      opticalTidalTraceFreeNormSq a c x = (a-c)^2/2 := by
 50507    unfold opticalTidalTraceFreeNormSq
 50508    rw [optical_tidal_tracefree_diagonal]
 50509    norm_num [Matrix.trace,Matrix.mul_apply,Fin.sum_univ_two]
 50510    ring
 50511  
 50512  theorem optical_tidal_tracefree_norm_sq_nonnegative (a c : ℝ) (x : Coordinate4) :
 50513      0 ≤ opticalTidalTraceFreeNormSq a c x := by
 50514    rw [optical_tidal_tracefree_norm_sq]
 50515    positivity
 50516  
 50517  theorem optical_tidal_tracefree_norm_sq_zero_iff (a c : ℝ) (x : Coordinate4) :
 50518      opticalTidalTraceFreeNormSq a c x = 0 ↔ a=c := by
 50519    rw [optical_tidal_tracefree_norm_sq]
 50520    constructor
 50521    · intro h
 50522      nlinarith [sq_nonneg (a-c)]
 50523    · intro h
 50524      simp [h]
 50525  
 50526  #print axioms centralNullDirection
 50527  #print axioms centralNullCurve
 50528  #print axioms transverseScreenVector
 50529  #print axioms transverseScreenColumns
 50530  #print axioms curvatureAction
 50531  #print axioms opticalTidalMatrix
 50532  #print axioms opticalTidalTraceFree
 50533  #print axioms opticalTidalTraceFreeNormSq
 50534  #print axioms central_direction_frequency
 50535  #print axioms central_direction_nonzero
 50536  #print axioms central_curve_metric
 50537  #print axioms central_curve_null
 50538  #print axioms central_curve_derivative
 50539  #print axioms central_curve_connection_zero
 50540  #print axioms central_curve_acceleration_zero
 50541  #print axioms central_curve_geodesic
 50542  #print axioms transverse_screen_null_orthogonal
 50543  #print axioms transverse_screen_gram
 50544  #print axioms optical_tidal_action
 50545  #print axioms optical_tidal_diagonal
 50546  #print axioms optical_tidal_trace
 50547  #print axioms optical_tidal_trace_eq_ricci
 50548  #print axioms optical_tidal_tracefree_diagonal
 50549  #print axioms optical_tidal_tracefree_norm_sq
 50550  #print axioms optical_tidal_tracefree_norm_sq_nonnegative
 50551  #print axioms optical_tidal_tracefree_norm_sq_zero_iff
 50552  
 50553  end
 50554  end ChatgptAudit.Optical036
 50555  ''',
 50556      "TGLExt/OpticalScreenInvariant.lean":
 50557  r'''-- ---------------------------------------------------------------------
 50558  -- PEDRA DA BANCADA CHATGPT — ENTREGA_036 (06/09/2026), transposta em 06/09/2026
 50559  -- Lote 035..037 (processo da ORDEM_008 cumprido pela bancada: zero instancias anonimas, lote compilado junto
 50560  --   num diretorio limpo). 035: DEFORMACOES OBSERVAVEIS e AREA DE FISHER — derivadas da conjugacao unitaria e
 50561  --   do estado, observaveis de Pauli por sitio na torre real, duas leituras independentes (jacobiano nao
 50562  --   degenerado), medicao conjunta efetiva (sitios distintos), probabilidades normalizadas e suas derivadas,
 50563  --   matriz de Fisher na origem, densidade de area de Fisher (4/9 como area de coordenadas). 036: AREA OPTICA e
 50564  --   LIBERDADE RADIATIVA — a area induzida dos campos de Jacobi da metrica 029 ligada a curvatura real
 50565  --   (A2(0) = -Ric(d,d); A4(0) = 2(tr K)^2 - 2 tr(K_TF^T K_TF)); germes de area distintos para shears
 50566  --   distintos. 037: QUARTA ORDEM, AREA e RELOGIO — limites entropicos e de area em 4a ordem; NEGATIVO
 50567  --   MEDIDO: o casamento adicional em 4a ordem com parametro comum fixo FALHA (delta4 >= (7/48) B > 0);
 50568  --   a reparametrizacao do relogio t + lambda t^3 cancela o defeito ate 4a ordem (controle do relogio relativo).
 50569  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: X, Y, sitios e normalizacao sao INPUT; a familia optica
 50570  --   lorentziana e INPUT; identificacao da inscricao angular com area fisica, retorno estabilizador, ponte
 50571  --   regiao-algebra, escala, assinatura, dinamica gravitacional e H3 geral NAO pagos.
 50572  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 14/14, 8/8 (via manifesto), 10/10; manifestos
 50573  --   1051/977; 3/3 auditores exit 0; recompilacao INDEPENDENTE 15/15, axiomas no trio; guarda de colisao;
 50574  --   enunciados lidos. Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 50575  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 50576  -- ---------------------------------------------------------------------
 50577  import TGLExt.OpticalTidalScreen
 50578  import Mathlib.LinearAlgebra.Matrix.Trace
 50579  
 50580  set_option autoImplicit false
 50581  set_option maxHeartbeats 800000
 50582  namespace ChatgptAudit.Optical036
 50583  open Matrix
 50584  noncomputable section
 50585  
 50586  def screenTraceFree (K : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
 50587    K - (Matrix.trace K / 2) • 1
 50588  
 50589  def screenAnisotropy (K : Matrix (Fin 2) (Fin 2) ℝ) : ℝ :=
 50590    Matrix.trace ((screenTraceFree K).transpose * screenTraceFree K)
 50591  
 50592  theorem orthogonal_trace_conjugation (K Q : Matrix (Fin 2) (Fin 2) ℝ)
 50593      (hR : Q * Q.transpose = 1) :
 50594      Matrix.trace (Q.transpose * K * Q) = Matrix.trace K := by
 50595    calc
 50596      Matrix.trace (Q.transpose * K * Q) =
 50597          Matrix.trace (Q * (Q.transpose * K)) := Matrix.trace_mul_comm _ _
 50598      _ = Matrix.trace ((Q * Q.transpose) * K) := by rw [Matrix.mul_assoc]
 50599      _ = Matrix.trace K := by rw [hR, one_mul]
 50600  
 50601  theorem screen_tracefree_conjugation (K Q : Matrix (Fin 2) (Fin 2) ℝ)
 50602      (hL : Q.transpose * Q = 1) (hR : Q * Q.transpose = 1) :
 50603      screenTraceFree (Q.transpose * K * Q) =
 50604        Q.transpose * screenTraceFree K * Q := by
 50605    rw [screenTraceFree, orthogonal_trace_conjugation K Q hR]
 50606    simp [screenTraceFree, mul_sub, sub_mul, hL]
 50607  
 50608  theorem screen_anisotropy_conjugation (K Q : Matrix (Fin 2) (Fin 2) ℝ)
 50609      (hL : Q.transpose * Q = 1) (hR : Q * Q.transpose = 1) :
 50610      screenAnisotropy (Q.transpose * K * Q) = screenAnisotropy K := by
 50611    unfold screenAnisotropy
 50612    rw [screen_tracefree_conjugation K Q hL hR]
 50613    have hm :
 50614        (Q.transpose * screenTraceFree K * Q).transpose *
 50615            (Q.transpose * screenTraceFree K * Q) =
 50616          Q.transpose * ((screenTraceFree K).transpose * screenTraceFree K) * Q := by
 50617      simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
 50618      calc
 50619        (Q.transpose * ((screenTraceFree K).transpose * Q)) *
 50620            (Q.transpose * screenTraceFree K * Q) =
 50621          Q.transpose * (screenTraceFree K).transpose * (Q * Q.transpose) *
 50622            screenTraceFree K * Q := by noncomm_ring
 50623        _ = Q.transpose * ((screenTraceFree K).transpose * screenTraceFree K) * Q := by
 50624          rw [hR]
 50625          simp only [mul_one, Matrix.mul_assoc]
 50626    rw [hm, orthogonal_trace_conjugation _ Q hR]
 50627  
 50628  theorem screen_anisotropy_diagonal (a c : ℝ) :
 50629      screenAnisotropy (Matrix.diagonal ![a,c]) = (a-c)^2/2 := by
 50630    norm_num [screenAnisotropy, screenTraceFree, Matrix.trace, Matrix.diag,
 50631      Fin.sum_univ_two, Matrix.mul_apply, Matrix.transpose_apply, Matrix.diagonal_apply]
 50632    ring
 50633  
 50634  theorem screen_anisotropy_matched (r s : ℝ) :
 50635      screenAnisotropy (Matrix.diagonal ![r/2+s,r/2-s]) = 2*s^2 := by
 50636    rw [screen_anisotropy_diagonal]
 50637    ring
 50638  
 50639  theorem optical_tidal_anisotropy_basis (a c t : ℝ)
 50640      (Q : Matrix (Fin 2) (Fin 2) ℝ)
 50641      (hL : Q.transpose * Q = 1) (hR : Q * Q.transpose = 1) :
 50642      screenAnisotropy (Q.transpose * opticalTidalMatrix a c (centralNullCurve t) * Q) =
 50643        (a-c)^2/2 := by
 50644    rw [screen_anisotropy_conjugation _ Q hL hR]
 50645    change opticalTidalTraceFreeNormSq a c (centralNullCurve t) = _
 50646    exact optical_tidal_tracefree_norm_sq a c (centralNullCurve t)
 50647  
 50648  theorem optical_tidal_no_orthogonal_match (r s u t : ℝ) (hne : s^2 ≠ u^2)
 50649      (Q : Matrix (Fin 2) (Fin 2) ℝ)
 50650      (hL : Q.transpose * Q = 1) (hR : Q * Q.transpose = 1) :
 50651      Q.transpose * opticalTidalMatrix (r/2+s) (r/2-s) (centralNullCurve t) * Q ≠
 50652        opticalTidalMatrix (r/2+u) (r/2-u) (centralNullCurve t) := by
 50653    intro heq
 50654    have hh := congrArg screenAnisotropy heq
 50655    rw [optical_tidal_anisotropy_basis _ _ t Q hL hR] at hh
 50656    change ((r/2+s)-(r/2-s))^2/2 =
 50657      opticalTidalTraceFreeNormSq (r/2+u) (r/2-u) (centralNullCurve t) at hh
 50658    rw [optical_tidal_tracefree_norm_sq] at hh
 50659    apply hne
 50660    nlinarith
 50661  
 50662  #print axioms optical_tidal_anisotropy_basis
 50663  #print axioms optical_tidal_no_orthogonal_match
 50664  
 50665  #print axioms screenTraceFree
 50666  #print axioms screenAnisotropy
 50667  #print axioms orthogonal_trace_conjugation
 50668  #print axioms screen_tracefree_conjugation
 50669  #print axioms screen_anisotropy_conjugation
 50670  #print axioms screen_anisotropy_diagonal
 50671  #print axioms screen_anisotropy_matched
 50672  end
 50673  end ChatgptAudit.Optical036
 50674  ''',
 50675      "TGLExt/OpticalJacobiArea.lean":
 50676  r'''-- ---------------------------------------------------------------------
````
